/-
# Plow.SpeechFusion — endpoint `speech_fusion.v1`.

Binds the hypotheses of `Plow.Speech`'s fusion equivalences to the instructions a packet
actually emits (`plow_asset::speech_fusion` derives the input).

* LayerNorm prologue (`DenseGemmF32` flag bit 5): `ln_prologue_eq` assumes the stats tensor
  holds LayerNormF32's statistics of every A row the GEMM reads. `LnSite.Contract` states the
  emitted facts that give it: the last earlier writer of `stats` is RowStatsF32 over the GEMM's
  own A tensor, in an earlier program, covering rows `[a_row0, a_row0 + M)` at width K, with no
  write of A or stats from that writer's program through the GEMM's. `ln_site_stats` derives
  the hypothesis from that contract plus the instruction semantics (RowStatsF32 writes the
  statistics of its input; a tensor no instruction writes keeps its contents), and
  `ln_site_gemm_eq` closes the GEMM equivalence.
* Conv1dF32 `row_scale`: `conv_row_scale_residual_eq` holds per element. `ConvSite.Contract`
  recomputes `out_rows` from the raw fields and checks the scale covers `[batch][out_rows]`, the
  output and residual cover `[batch][out_rows][out_channels]` (slab tensors may be larger), and
  neither aliases the scale; `conv_site_in_bounds` gives
  every `(b, t, c)` element's scale and residual index in bounds.
-/
import Lean.Data.Json
import Plow.Speech

namespace Plow.SpeechFusion

open Plow.Speech

/-! ## LayerNorm prologue -/

structure LnSite where
  writerProgram : Nat
  gemmProgram : Nat
  writerRowStats : Bool
  writerX : Nat
  gemmA : Nat
  writerRows : Nat
  writerFeat : Nat
  gemmK : Nat
  aRow0 : Nat
  m : Nat
  statsBytes : Nat
  gammaBytes : Nat
  betaBytes : Nat
  aWritesBetween : Nat
  statsWritesBetween : Nat
  deriving Repr

def LnSite.Contract (s : LnSite) : Prop :=
  s.writerRowStats = true ∧ s.writerProgram < s.gemmProgram ∧ s.writerX = s.gemmA ∧
  0 < s.m ∧ s.aRow0 + s.m ≤ s.writerRows ∧ s.writerFeat = s.gemmK ∧
  8 * s.writerRows ≤ s.statsBytes ∧
  (s.gammaBytes = 0 ∨ s.gammaBytes = 4 * s.gemmK) ∧ (s.betaBytes = 0 ∨ s.betaBytes = 4 * s.gemmK) ∧
  s.aWritesBetween = 0 ∧ s.statsWritesBetween = 0

instance (s : LnSite) : Decidable s.Contract := by unfold LnSite.Contract; infer_instance

/-- `rowStats` is LayerNormF32's statistics of one row (RowStatsF32 runs that code with the
    same eps/order flags). `xw`/`statsW` are A and stats right after the writer; `x`/`statsT`
    when the GEMM runs. The semantic premises: RowStatsF32 writes the statistics of its input
    rows, and a tensor with no intervening writer is unchanged. -/
theorem ln_site_stats {α : Type} (s : LnSite) (h : s.Contract)
    (rowStats : (Nat → α) → α × α) (xw x : Nat → Nat → α) (statsW statsT : Nat → α × α)
    (hwriter : ∀ r, r < s.writerRows → statsW r = rowStats (xw r))
    (haFrame : s.writerX = s.gemmA → s.aWritesBetween = 0 → xw = x)
    (hsFrame : s.statsWritesBetween = 0 → statsT = statsW) :
    ∀ r, r < s.m → statsT (s.aRow0 + r) = rowStats (x (s.aRow0 + r)) := by
  obtain ⟨_, _, hx, _, hrows, _, _, _, _, ha, hs⟩ := h
  intro r hr
  rw [hsFrame hs, hwriter _ (by omega), haFrame hx ha]

/-- The fused GEMM equals the GEMM over materialized LayerNormF32 output (with the writer's
    statistics and the prologue's rounding bit), for every accepted site. -/
theorem ln_site_gemm_eq {α β : Type} (A : Arith α) (s : LnSite) (h : s.Contract)
    (rowStats : (Nat → α) → α × α) (xw x : Nat → Nat → α) (statsW statsT : Nat → α × α)
    (hwriter : ∀ r, r < s.writerRows → statsW r = rowStats (xw r))
    (haFrame : s.writerX = s.gemmA → s.aWritesBetween = 0 → xw = x)
    (hsFrame : s.statsWritesBetween = 0 → statsT = statsW)
    (round : Bool) (gamma beta : Nat → Option α)
    (gemm : (Nat → Nat → α) → Nat → β) (hlocal : ∀ a a' : Nat → Nat → α,
      (∀ r k, r < s.m → a r k = a' r k) → ∀ n, gemm a n = gemm a' n) :
    ∀ n, gemm (prologueA A statsT round x gamma beta s.aRow0) n
      = gemm (fun r k => layerNorm A (fun r => rowStats (x r)) round x gamma beta (s.aRow0 + r) k) n :=
  ln_prologue_gemm_eq A (fun r => rowStats (x r)) statsT round round x gamma beta s.aRow0 s.m
    (ln_site_stats s h rowStats xw x statsW statsT hwriter haFrame hsFrame) rfl gemm hlocal

/-! ## Conv1dF32 row_scale -/

structure ConvSite where
  batch : Nat
  inRows : Nat
  outChannels : Nat
  kernel : Nat
  stride : Nat
  dilation : Nat
  padBefore : Nat
  padAfter : Nat
  outBytes : Nat
  residualBytes : Nat
  rowScaleBytes : Nat
  rowScaleIsOut : Bool
  rowScaleIsResidual : Bool
  deriving Repr

/-- `out_rows = (in_rows + pad_before + pad_after - dilation*(kernel-1) - 1) / stride + 1`. -/
def ConvSite.outRows (s : ConvSite) : Nat :=
  (s.inRows + s.padBefore + s.padAfter - s.dilation * (s.kernel - 1) - 1) / s.stride + 1

def ConvSite.Contract (s : ConvSite) : Prop :=
  0 < s.batch ∧ 0 < s.outChannels ∧ 0 < s.kernel ∧ 0 < s.stride ∧ 0 < s.dilation ∧
  s.dilation * (s.kernel - 1) + 1 ≤ s.inRows + s.padBefore + s.padAfter ∧
  4 * (s.batch * s.outRows) ≤ s.rowScaleBytes ∧
  4 * (s.batch * s.outRows * s.outChannels) ≤ s.outBytes ∧
  4 * (s.batch * s.outRows * s.outChannels) ≤ s.residualBytes ∧
  s.rowScaleIsOut = false ∧ s.rowScaleIsResidual = false

instance (s : ConvSite) : Decidable s.Contract := by unfold ConvSite.Contract; infer_instance

theorem row_lt {b t rows batch : Nat} (hb : b < batch) (ht : t < rows) : b * rows + t < batch * rows := by
  have : (b + 1) * rows ≤ batch * rows := Nat.mul_le_mul_right _ hb
  rw [Nat.succ_mul] at this
  omega

/-- Every output element `(b, t, c)` reads `row_scale[b][t]` and `residual[b][t][c]` in bounds. -/
theorem conv_site_in_bounds (s : ConvSite) (h : s.Contract) (b t c : Nat)
    (hb : b < s.batch) (ht : t < s.outRows) (hc : c < s.outChannels) :
    4 * (b * s.outRows + t) + 4 ≤ s.rowScaleBytes ∧
    4 * ((b * s.outRows + t) * s.outChannels + c) + 4 ≤ s.residualBytes := by
  obtain ⟨_, _, _, _, _, _, hscale, hout, hres, _, _⟩ := h
  have hrow := row_lt hb ht
  have hel := row_lt hrow hc
  constructor <;> omega

/-- The fused epilogue equals the unfused BinaryF32 mul then add, for every accepted site. -/
theorem conv_site_eq {α : Type} (A : Arith α) (s : ConvSite) (_h : s.Contract)
    (mulComm : ∀ a b, A.mul a b = A.mul b a) (addComm : ∀ a b, A.add a b = A.add b a)
    (post : α → α) (y : Nat → Nat → Nat → α) (scale : Nat → Nat → α) (residual : Nat → Nat → Nat → α) :
    ∀ b t c, convFused A post (y b t c) (scale b t) (residual b t c)
      = convUnfused A post (y b t c) (scale b t) (residual b t c) :=
  fun _ _ _ => conv_row_scale_residual_eq A mulComm addComm post _ _ _

/-! ## Inline BF16 fused LayerNorm GEMM (`Q8GemmF32` with `SPEECH_GEMM_PATH_FUSED_LN`) -/

structure Bf16FusedLnSite where
  m : Nat
  n : Nat
  k : Nat
  activation : Nat
  bf16 : Bool
  actIn : Bool
  actOut : Bool
  dynM : Bool
  xBytes : Nat
  wBytes : Nat
  biasBytes : Nat
  resBytes : Nat
  gammaBytes : Nat
  betaBytes : Nat
  outBytes : Nat
  outAliasesInput : Bool
  deriving Repr

def Bf16FusedLnSite.outElemBytes (s : Bf16FusedLnSite) : Nat :=
  if s.actOut then 2 else 4

def Bf16FusedLnSite.Contract (s : Bf16FusedLnSite) : Prop :=
  s.bf16 = true ∧ s.actIn = false ∧ s.dynM = false ∧
  s.k = 1024 ∧ 0 < s.m ∧ s.m ≤ 16 ∧ 0 < s.n ∧ s.n % 2 = 0 ∧ s.activation ≠ 3 ∧
  4 * (s.m * s.k) ≤ s.xBytes ∧
  2 * (s.n * s.k) ≤ s.wBytes ∧
  (s.biasBytes = 0 ∨ 4 * s.n ≤ s.biasBytes) ∧
  s.outElemBytes * (s.m * s.n) ≤ s.outBytes ∧
  (s.resBytes = 0 ∨ s.outElemBytes * (s.m * s.n) ≤ s.resBytes) ∧
  (s.gammaBytes = 0 ∨ 4 * s.k ≤ s.gammaBytes) ∧
  (s.betaBytes = 0 ∨ 4 * s.k ≤ s.betaBytes) ∧
  s.outAliasesInput = false

instance (s : Bf16FusedLnSite) : Decidable s.Contract := by
  unfold Bf16FusedLnSite.Contract; infer_instance

/-- Every `(r, k, n)` access to `x`, `w`, `out`, and optional `bias`/`res`/`gamma`/`beta`
    stays strictly within the tensor's byte capacity. -/
theorem bf16_fused_ln_in_bounds (s : Bf16FusedLnSite) (h : s.Contract) (r k n : Nat)
    (hr : r < s.m) (hk : k < s.k) (hn : n < s.n) :
    4 * (r * s.k + k) + 4 ≤ s.xBytes ∧
    2 * (n * s.k + k) + 2 ≤ s.wBytes ∧
    s.outElemBytes * (r * s.n + n) + s.outElemBytes ≤ s.outBytes ∧
    (s.biasBytes ≠ 0 → 4 * n + 4 ≤ s.biasBytes) ∧
    (s.resBytes ≠ 0 → s.outElemBytes * (r * s.n + n) + s.outElemBytes ≤ s.resBytes) ∧
    (s.gammaBytes ≠ 0 → 4 * k + 4 ≤ s.gammaBytes) ∧
    (s.betaBytes ≠ 0 → 4 * k + 4 ≤ s.betaBytes) := by
  obtain ⟨_, _, _, _, _, _, _, _, _, hx, hw, hbias, hout, hres, hgamma, hbeta, _⟩ := h
  have hxk := row_lt hr hk
  have hwk := row_lt hn hk
  have hrn := row_lt hr hn
  have hmul : s.outElemBytes * (r * s.n + n) + s.outElemBytes ≤ s.outElemBytes * (s.m * s.n) := by
    have : (r * s.n + n + 1) * s.outElemBytes ≤ (s.m * s.n) * s.outElemBytes :=
      Nat.mul_le_mul_right _ hrn
    rw [Nat.add_mul, Nat.one_mul] at this
    simpa [Nat.mul_comm] using this
  refine ⟨by omega, by omega, by omega, ?_, ?_, ?_, ?_⟩
  · intro hb; rcases hbias with h0 | hle; exact absurd h0 hb; omega
  · intro hrb; rcases hres with h0 | hle; exact absurd h0 hrb; omega
  · intro hg; rcases hgamma with h0 | hle; exact absurd h0 hg; omega
  · intro hbt; rcases hbeta with h0 | hle; exact absurd h0 hbt; omega

/-- The inline BF16 fused LayerNorm GEMM equals a materialized BF16-rounded `LayerNormF32`
    followed by the GEMM, for every accepted site. -/
theorem bf16_fused_ln_site_eq {α β : Type} (A : Arith α) (s : Bf16FusedLnSite) (_h : s.Contract)
    (stats fusedStats : Nat → α × α) (x : Nat → Nat → α) (gamma beta : Nat → Option α)
    (hstats : ∀ r, r < s.m → fusedStats r = stats r)
    (gemm : (Nat → Nat → α) → Nat → β)
    (hlocal : ∀ a a' : Nat → Nat → α,
      (∀ r k, r < s.m → a r k = a' r k) → ∀ n, gemm a n = gemm a' n) :
    ∀ n, gemm (bf16FusedLnA A fusedStats x gamma beta) n
      = gemm (fun r k => layerNorm A stats true x gamma beta r k) n :=
  bf16_fused_ln_gemm_eq A stats fusedStats x gamma beta s.m hstats gemm hlocal

/-! ## Ragged multi-token decoder self-attention (`SPEECH_ENCDEC_OP_DEC_SELF_ATTN`) -/

structure DecSelfAttnSite where
  batch : Nat
  layerIdx : Nat
  numLayers : Nat
  maxSlots : Nat
  maxDec : Nat
  qHeads : Nat
  kvHeads : Nat
  headDim : Nat
  ioBf16 : Bool
  inF16 : Bool
  fusedQkv : Bool
  outBytes : Nat
  qBytes : Nat
  kBytes : Nat
  vBytes : Nat
  selfKvBytes : Nat
  decMetaBytes : Nat
  qNormBytes : Nat
  kNormBytes : Nat
  deriving Repr

def DecSelfAttnSite.inElemBytes (s : DecSelfAttnSite) : Nat :=
  if s.ioBf16 || s.inF16 then 2 else 4

def DecSelfAttnSite.qRowElems (s : DecSelfAttnSite) : Nat :=
  if s.fusedQkv then (s.qHeads + 2 * s.kvHeads) * s.headDim else s.qHeads * s.headDim

def DecSelfAttnSite.outMinBytes (s : DecSelfAttnSite) : Nat :=
  if s.ioBf16 then 2 * (s.batch * s.qHeads * s.headDim)
  else s.batch * s.qHeads * s.headDim + 4 * (s.batch * s.qHeads)

def DecSelfAttnSite.Contract (s : DecSelfAttnSite) : Prop :=
  0 < s.batch ∧ s.batch ≤ s.maxSlots ∧ 0 < s.maxSlots ∧
  s.layerIdx < s.numLayers ∧ 0 < s.maxDec ∧
  s.qHeads = 8 ∧ (s.kvHeads = 4 ∨ s.kvHeads = 8) ∧ s.headDim = 128 ∧
  (s.ioBf16 = true → s.kvHeads = 8 → s.qNormBytes = 0 → s.kNormBytes = 0 → s.maxSlots = 256) ∧
  s.outMinBytes ≤ s.outBytes ∧
  s.inElemBytes * (s.batch * s.qRowElems) ≤ s.qBytes ∧
  (s.fusedQkv = true ∨
    (s.inElemBytes * (s.batch * (s.kvHeads * s.headDim)) ≤ s.kBytes ∧
     s.inElemBytes * (s.batch * (s.kvHeads * s.headDim)) ≤ s.vBytes)) ∧
  2 * (s.numLayers * s.maxSlots * 2 * s.kvHeads * s.maxDec * s.headDim) ≤ s.selfKvBytes ∧
  16 * s.batch ≤ s.decMetaBytes ∧
  (s.qNormBytes = 0 ∨ 4 * s.headDim ≤ s.qNormBytes) ∧
  (s.kNormBytes = 0 ∨ 4 * s.headDim ≤ s.kNormBytes)

instance (s : DecSelfAttnSite) : Decidable s.Contract := by
  unfold DecSelfAttnSite.Contract; infer_instance

/-- Every `self_kv` element in both layer-outer (`[layer][slot][2][kvh][maxDec][hd]`) and
    slot-outer (`[slot][layer][2][kvh][maxDec][hd]`) layouts, plus every `dec_meta[b]` 16-byte
    tuple, stays strictly inside its tensor bytes. -/
theorem dec_self_attn_in_bounds (s : DecSelfAttnSite) (h : s.Contract)
    (b slot plane head pos d : Nat)
    (hb : b < s.batch) (hs : slot < s.maxSlots) (hp : plane < 2)
    (hh : head < s.kvHeads) (ht : pos < s.maxDec) (hd : d < s.headDim) :
    2 * (((((s.layerIdx * s.maxSlots + slot) * 2 + plane) * s.kvHeads + head) * s.maxDec + pos) * s.headDim + d) + 2 ≤ s.selfKvBytes ∧
    2 * (((((slot * s.numLayers + s.layerIdx) * 2 + plane) * s.kvHeads + head) * s.maxDec + pos) * s.headDim + d) + 2 ≤ s.selfKvBytes ∧
    16 * b + 16 ≤ s.decMetaBytes := by
  obtain ⟨_, _, _, hlayer, _, _, _, _, _, _, _, _, hkv, hmeta, _, _⟩ := h
  have h1 := row_lt hlayer hs
  have h2 := row_lt h1 hp
  have h3 := row_lt h2 hh
  have h4 := row_lt h3 ht
  have h5 := row_lt h4 hd
  have g1 := row_lt hs hlayer
  have g2 := row_lt g1 hp
  have g3 := row_lt g2 hh
  have g4 := row_lt g3 ht
  have g5 := row_lt g4 hd
  have hcomm : s.maxSlots * s.numLayers * 2 * s.kvHeads * s.maxDec * s.headDim =
      s.numLayers * s.maxSlots * 2 * s.kvHeads * s.maxDec * s.headDim := by
    rw [Nat.mul_comm s.maxSlots s.numLayers]
  refine ⟨by omega, ?_, by omega⟩
  rw [hcomm] at g5
  omega

/-- Every ragged multi-token decode row `b < s.batch` partitions its causal context `[0, pos]`
    disjointly across `self_kv` (`[0, pos - runLen)`) and in-batch `QKV` (`[pos - runLen, pos]`),
    with every in-batch QKV lookup strictly below `s.batch`. -/
theorem dec_self_attn_ragged_causal (s : DecSelfAttnSite) (_h : s.Contract)
    (b pos runLen t : Nat)
    (hb : b < s.batch) (hrunB : runLen ≤ b) (hrunPos : runLen ≤ pos) (ht : t ≤ pos) :
    let p0 := pos - runLen
    (t < p0 ∨ (p0 ≤ t ∧ t ≤ pos)) ∧
    ¬ (t < p0 ∧ p0 ≤ t) ∧
    (p0 ≤ t → b - runLen + (t - p0) ≤ b ∧ b - runLen + (t - p0) < s.batch) :=
  ragged_causal_partition s.batch b pos runLen t hb hrunB hrunPos ht

/-! ## Checker -/

inductive Site where
  | ln (s : LnSite)
  | conv (s : ConvSite)
  | bf16FusedLn (s : Bf16FusedLnSite)
  | decSelfAttn (s : DecSelfAttnSite)
  deriving Repr

def Site.Contract : Site → Prop
  | .ln s => s.Contract
  | .conv s => s.Contract
  | .bf16FusedLn s => s.Contract
  | .decSelfAttn s => s.Contract

instance (s : Site) : Decidable s.Contract := by cases s <;> unfold Site.Contract <;> infer_instance

def check (sites : List Site) : Bool :=
  !sites.isEmpty && sites.all fun s => decide s.Contract

theorem check_sound (sites : List Site) (h : check sites = true) :
    sites ≠ [] ∧ ∀ s ∈ sites, s.Contract := by
  simp only [check, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false, List.all_eq_true,
    decide_eq_true_eq] at h
  exact ⟨by intro e; simp [e] at h, h.2⟩

/-! ## JSON -/

open Lean (Json)

def exactKeys (j : Json) (keys : List String) : Except String Unit := do
  let obj ← j.getObj?
  let present := obj.toArray.map (·.1) |>.toList
  for k in present do
    if !keys.contains k then throw s!"unknown field {k}"
  for k in keys do
    if !present.contains k then throw s!"missing field {k}"

def nat (j : Json) (k : String) : Except String Nat := j.getObjValAs? Nat k
def bool (j : Json) (k : String) : Except String Bool := j.getObjValAs? Bool k

def parseSite (j : Json) : Except String Site := do
  match ← j.getObjValAs? String "kind" with
  | "ln_prologue" =>
    exactKeys j ["kind", "writer_program", "gemm_program", "writer_row_stats", "writer_x", "gemm_a",
      "writer_rows", "writer_feat", "gemm_k", "a_row0", "m", "stats_bytes", "gamma_bytes",
      "beta_bytes", "a_writes_between", "stats_writes_between"]
    return .ln {
      writerProgram := ← nat j "writer_program", gemmProgram := ← nat j "gemm_program",
      writerRowStats := ← bool j "writer_row_stats", writerX := ← nat j "writer_x",
      gemmA := ← nat j "gemm_a", writerRows := ← nat j "writer_rows",
      writerFeat := ← nat j "writer_feat", gemmK := ← nat j "gemm_k", aRow0 := ← nat j "a_row0",
      m := ← nat j "m", statsBytes := ← nat j "stats_bytes", gammaBytes := ← nat j "gamma_bytes",
      betaBytes := ← nat j "beta_bytes", aWritesBetween := ← nat j "a_writes_between",
      statsWritesBetween := ← nat j "stats_writes_between" }
  | "conv_row_scale" =>
    exactKeys j ["kind", "batch", "in_rows", "out_channels", "kernel", "stride", "dilation",
      "pad_before", "pad_after", "out_bytes", "residual_bytes", "row_scale_bytes",
      "row_scale_is_out", "row_scale_is_residual"]
    return .conv {
      batch := ← nat j "batch", inRows := ← nat j "in_rows", outChannels := ← nat j "out_channels",
      kernel := ← nat j "kernel", stride := ← nat j "stride", dilation := ← nat j "dilation",
      padBefore := ← nat j "pad_before", padAfter := ← nat j "pad_after",
      outBytes := ← nat j "out_bytes", residualBytes := ← nat j "residual_bytes",
      rowScaleBytes := ← nat j "row_scale_bytes", rowScaleIsOut := ← bool j "row_scale_is_out",
      rowScaleIsResidual := ← bool j "row_scale_is_residual" }
  | "bf16_fused_ln" =>
    exactKeys j ["kind", "m", "n", "k", "activation", "bf16", "act_in", "act_out", "dyn_m",
      "x_bytes", "w_bytes", "bias_bytes", "res_bytes", "gamma_bytes", "beta_bytes", "out_bytes",
      "out_aliases_input"]
    return .bf16FusedLn {
      m := ← nat j "m", n := ← nat j "n", k := ← nat j "k", activation := ← nat j "activation",
      bf16 := ← bool j "bf16", actIn := ← bool j "act_in", actOut := ← bool j "act_out",
      dynM := ← bool j "dyn_m", xBytes := ← nat j "x_bytes", wBytes := ← nat j "w_bytes",
      biasBytes := ← nat j "bias_bytes", resBytes := ← nat j "res_bytes",
      gammaBytes := ← nat j "gamma_bytes", betaBytes := ← nat j "beta_bytes",
      outBytes := ← nat j "out_bytes", outAliasesInput := ← bool j "out_aliases_input" }
  | "dec_self_attn" =>
    exactKeys j ["kind", "batch", "layer_idx", "num_layers", "max_slots", "max_dec", "q_heads",
      "kv_heads", "head_dim", "io_bf16", "in_f16", "fused_qkv", "out_bytes", "q_bytes", "k_bytes",
      "v_bytes", "self_kv_bytes", "dec_meta_bytes", "q_norm_bytes", "k_norm_bytes"]
    return .decSelfAttn {
      batch := ← nat j "batch", layerIdx := ← nat j "layer_idx", numLayers := ← nat j "num_layers",
      maxSlots := ← nat j "max_slots", maxDec := ← nat j "max_dec", qHeads := ← nat j "q_heads",
      kvHeads := ← nat j "kv_heads", headDim := ← nat j "head_dim",
      ioBf16 := ← bool j "io_bf16", inF16 := ← bool j "in_f16", fusedQkv := ← bool j "fused_qkv",
      outBytes := ← nat j "out_bytes", qBytes := ← nat j "q_bytes", kBytes := ← nat j "k_bytes",
      vBytes := ← nat j "v_bytes", selfKvBytes := ← nat j "self_kv_bytes",
      decMetaBytes := ← nat j "dec_meta_bytes", qNormBytes := ← nat j "q_norm_bytes",
      kNormBytes := ← nat j "k_norm_bytes" }
  | other => throw s!"unknown fused site kind {other}"

def run (j : Json) : Except String String := do
  exactKeys j ["schema", "sites"]
  if (← nat j "schema") != 1 then throw "unsupported speech_fusion schema"
  let raw ← j.getObjValAs? (List Json) "sites"
  let sites ← raw.mapM parseSite
  for (s, i) in sites.zip (List.range sites.length) do
    if !decide s.Contract then throw s!"site {i} precondition violated: {repr s}"
  if !check sites then throw "no fused sites"
  return s!"check_sound + ln_site_gemm_eq / conv_site_eq / bf16_fused_ln_site_eq / dec_self_attn_ragged_causal: {sites.length} fused sites meet the Plow.Speech preconditions; instruction semantics and program order assumed"

end Plow.SpeechFusion
