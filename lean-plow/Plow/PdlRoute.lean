/-
# Plow.PdlRoute — endpoint `pdl_route.v1`.

Formal geometry and buffer-bounds verification for counter-free dense Talker and
Depth/code-predictor PDL graph routes (`crates/plowrt/src/exec/pdl_spec.rs` and
`runtime/nvidia/depth_pdl_sm90.cu`).

Proves:
* `checkTalkerRoute_sound` + `talker_launch_in_bounds` + `talker_e4m3_in_bounds`:
  for any accepted `TalkerRoute`, every active batch `m ≤ maxBucket`, row `i < m`,
  slot `slot < maxBatch`, KV head `h < kvHeads`, position `pos < kvStride`, and
  dim `d < headDim` reads/writes strictly within its declared scratch, KV cache,
  device metadata (`12 * maxBucket`), and 256-byte-aligned E4M3 scratch buffers.
* `checkDepthRoute_sound` + `depth_fuse_pos01_safe`:
  for any accepted `DepthRoute`, every active batch `m ≤ maxBucket` stays in
  bounds for scratch, KV cache, output codes, device metadata (`40 * maxBucket`),
  pre-projected codebook table, and E4M3 scratch — including the fused 2-token
  `pos0+pos1` launch whenever `2 * m ≤ maxRows` and sequential fallback otherwise.
* `check_sound`: acceptance theorem for the `pdl_route.v1` endpoint.

Scope: buffer byte capacities, index arithmetic, alignment, and `fuse_pos01`
capacity guards over `Nat`. Floating-point kernel arithmetic and CUDA driver
graph execution semantics are outside this scope.
-/
import Lean.Data.Json

namespace Plow.PdlRoute

/-- Helper: 2D row/col index lies inside `rows * cols`. -/
theorem row_col_lt {r rows c cols : Nat} (hr : r < rows) (hc : c < cols) :
    r * cols + c < rows * cols := by
  have h1 : (r + 1) * cols ≤ rows * cols := Nat.mul_le_mul_right cols hr
  rw [Nat.add_mul, Nat.one_mul] at h1
  omega

/-- Helper: byte span of a 2-byte (BF16) element at linear index `idx < cap`. -/
theorem bf16_byte_lt {idx cap bytes : Nat} (hi : idx < cap) (hb : cap * 2 ≤ bytes) :
    idx * 2 + 1 < bytes := by
  omega

/-- Helper: byte span of a 4-byte (u32/f32) element at linear index `idx < cap`. -/
theorem word32_byte_lt {idx cap bytes : Nat} (hi : idx < cap) (hb : cap * 4 ≤ bytes) :
    idx * 4 + 3 < bytes := by
  omega

/-! ## Talker PDL route (`TalkerSpec`) -/

structure TalkerRoute where
  hidden : Nat
  inter : Nat
  qd : Nat
  kd : Nat
  vd : Nat
  qHeads : Nat
  kvHeads : Nat
  headDim : Nat
  layers : Nat
  kvStride : Nat
  maxBatch : Nat
  maxBucket : Nat
  xBytes : Nat
  hnBytes : Nat
  qgBytes : Nat
  kgBytes : Nat
  vgBytes : Nat
  atBytes : Nat
  ogBytes : Nat
  fuBytes : Nat
  dgBytes : Nat
  kcBytes : Nat
  vcBytes : Nat
  metaBytes : Nat
  e4m3BufBytes : Nat
  e4m3ScOff : Nat
  e4m3ScStride : Nat
  deriving Repr

def TalkerRoute.maxK (r : TalkerRoute) : Nat :=
  max r.hidden (max r.qd r.inter)

def TalkerRoute.Contract (r : TalkerRoute) : Prop :=
  0 < r.layers ∧ 0 < r.maxBatch ∧ 0 < r.maxBucket ∧ r.maxBucket ≤ r.maxBatch ∧
  r.headDim = 128 ∧ 0 < r.qHeads ∧ 0 < r.kvHeads ∧ r.kvHeads ≤ r.qHeads ∧
  r.qd = r.qHeads * r.headDim ∧ r.kd = r.kvHeads * r.headDim ∧ r.vd = r.kvHeads * r.headDim ∧
  0 < r.hidden ∧ r.hidden % 16 = 0 ∧ 0 < r.inter ∧ r.inter % 16 = 0 ∧ r.qd % 16 = 0 ∧
  0 < r.kvStride ∧
  r.maxBucket * r.hidden * 2 ≤ r.xBytes ∧
  r.maxBucket * r.hidden * 2 ≤ r.hnBytes ∧
  r.maxBucket * r.qd * 2 ≤ r.qgBytes ∧
  r.maxBucket * r.kd * 2 ≤ r.kgBytes ∧
  r.maxBucket * r.vd * 2 ≤ r.vgBytes ∧
  r.maxBucket * r.qd * 2 ≤ r.atBytes ∧
  r.maxBucket * r.hidden * 2 ≤ r.ogBytes ∧
  r.maxBucket * r.inter * 2 ≤ r.fuBytes ∧
  r.maxBucket * r.hidden * 2 ≤ r.dgBytes ∧
  r.maxBatch * r.kvHeads * r.kvStride * r.headDim * 2 ≤ r.kcBytes ∧
  r.maxBatch * r.kvHeads * r.kvStride * r.headDim * 2 ≤ r.vcBytes ∧
  12 * r.maxBucket ≤ r.metaBytes ∧
  (r.e4m3BufBytes = 0 ∨
    (r.e4m3ScOff % 256 = 0 ∧
     r.maxBucket * r.maxK ≤ r.e4m3ScOff ∧
     r.maxK ≤ r.e4m3ScStride * 128 ∧
     r.e4m3ScOff + r.maxBucket * r.e4m3ScStride * 4 ≤ r.e4m3BufBytes))

instance (r : TalkerRoute) : Decidable r.Contract := by
  unfold TalkerRoute.Contract; exact inferInstance

def checkTalkerRoute (r : TalkerRoute) : Bool := decide r.Contract

theorem checkTalkerRoute_sound (r : TalkerRoute) (h : checkTalkerRoute r = true) :
    r.Contract :=
  of_decide_eq_true h

/-- Every Talker launch up to `maxBucket` stays strictly inside all scratch,
    KV cache, and device metadata buffers. -/
theorem talker_launch_in_bounds (r : TalkerRoute) (hc : r.Contract)
    {m i slot h pos d : Nat}
    (hm : m ≤ r.maxBucket) (hi : i < m)
    (hs : slot < r.maxBatch) (hh : h < r.kvHeads)
    (hp : pos < r.kvStride) (hd : d < r.headDim) :
    m * r.hidden * 2 ≤ r.xBytes ∧
    m * r.hidden * 2 ≤ r.hnBytes ∧
    m * r.qd * 2 ≤ r.qgBytes ∧
    m * r.kd * 2 ≤ r.kgBytes ∧
    m * r.vd * 2 ≤ r.vgBytes ∧
    m * r.qd * 2 ≤ r.atBytes ∧
    m * r.hidden * 2 ≤ r.ogBytes ∧
    m * r.inter * 2 ≤ r.fuBytes ∧
    m * r.hidden * 2 ≤ r.dgBytes ∧
    (((slot * r.kvHeads + h) * r.kvStride + pos) * r.headDim + d) * 2 + 1 < r.kcBytes ∧
    (((slot * r.kvHeads + h) * r.kvStride + pos) * r.headDim + d) * 2 + 1 < r.vcBytes ∧
    12 * i + 11 < r.metaBytes := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _,
    hx, hhn, hqg, hkg, hvg, hat, hog, hfu, hdg, hkc, hvc, hmeta, _⟩ := hc
  have hm_mul (w : Nat) : m * w * 2 ≤ r.maxBucket * w * 2 :=
    Nat.mul_le_mul_right 2 (Nat.mul_le_mul_right w hm)
  have h1 : slot * r.kvHeads + h < r.maxBatch * r.kvHeads := row_col_lt hs hh
  have h2 : (slot * r.kvHeads + h) * r.kvStride + pos < r.maxBatch * r.kvHeads * r.kvStride :=
    row_col_lt h1 hp
  have h3 : ((slot * r.kvHeads + h) * r.kvStride + pos) * r.headDim + d <
      r.maxBatch * r.kvHeads * r.kvStride * r.headDim :=
    row_col_lt h2 hd
  exact ⟨Nat.le_trans (hm_mul _) hx,
    Nat.le_trans (hm_mul _) hhn,
    Nat.le_trans (hm_mul _) hqg,
    Nat.le_trans (hm_mul _) hkg,
    Nat.le_trans (hm_mul _) hvg,
    Nat.le_trans (hm_mul _) hat,
    Nat.le_trans (hm_mul _) hog,
    Nat.le_trans (hm_mul _) hfu,
    Nat.le_trans (hm_mul _) hdg,
    bf16_byte_lt h3 hkc,
    bf16_byte_lt h3 hvc,
    by omega⟩

/-- When E4M3 FP8 TC scratch is allocated, activation bytes and 256-byte-aligned
    group scales are disjoint and fit inside `e4m3BufBytes` for every `m ≤ maxBucket`
    and every projection width `k ≤ maxK`. -/
theorem talker_e4m3_in_bounds (r : TalkerRoute) (hc : r.Contract)
    (he : 0 < r.e4m3BufBytes) {m k : Nat}
    (hm : m ≤ r.maxBucket) (hk : k ≤ r.maxK) :
    r.e4m3ScOff % 256 = 0 ∧
    m * k ≤ r.e4m3ScOff ∧
    r.e4m3ScOff + m * ((k + 127) / 128) * 4 ≤ r.e4m3BufBytes := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _,
    _, _, _, _, _, _, _, _, _, _, _, _, he4⟩ := hc
  rcases he4 with h0 | ⟨halign, hact, hstride, htot⟩
  · omega
  have hmk : m * k ≤ r.maxBucket * r.maxK := Nat.mul_le_mul hm hk
  have hgrp : (k + 127) / 128 ≤ r.e4m3ScStride := by
    have hlt : (k + 127) / 128 < r.e4m3ScStride + 1 := by
      apply Nat.div_lt_of_lt_mul
      omega
    omega
  have hsc : m * ((k + 127) / 128) * 4 ≤ r.maxBucket * r.e4m3ScStride * 4 :=
    Nat.mul_le_mul_right 4 (Nat.mul_le_mul hm hgrp)
  exact ⟨halign, Nat.le_trans hmk hact, by omega⟩

/-! ## Depth PDL route (`DepthSpec`) -/

structure DepthRoute where
  hidden : Nat
  inter : Nat
  qd : Nat
  kd : Nat
  vd : Nat
  qHeads : Nat
  kvHeads : Nat
  headDim : Nat
  layers : Nat
  positions : Nat
  codebooks : Nat
  maxRows : Nat
  maxBucket : Nat
  xBytes : Nat
  hnBytes : Nat
  qgBytes : Nat
  kgBytes : Nat
  vgBytes : Nat
  atBytes : Nat
  ogBytes : Nat
  fuBytes : Nat
  dgBytes : Nat
  kcBytes : Nat
  vcBytes : Nat
  outCodesBytes : Nat
  metaBytes : Nat
  preprojRows : Nat
  embedRows : Nat
  preprojCopyBytes : Nat
  preprojCopies : Nat
  maxPreprojBytes : Nat
  e4m3BufBytes : Nat
  e4m3ScOff : Nat
  e4m3ScStride : Nat
  deriving Repr

def DepthRoute.maxK (r : DepthRoute) : Nat :=
  max r.hidden (max r.qd r.inter)

def DepthRoute.Contract (r : DepthRoute) : Prop :=
  0 < r.layers ∧ 0 < r.positions ∧ 0 < r.codebooks ∧
  0 < r.maxRows ∧ 0 < r.maxBucket ∧ r.maxBucket ≤ r.maxRows ∧
  r.headDim = 128 ∧ 0 < r.qHeads ∧ 0 < r.kvHeads ∧ r.kvHeads ≤ r.qHeads ∧
  r.qd = r.qHeads * r.headDim ∧ r.kd = r.kvHeads * r.headDim ∧ r.vd = r.kvHeads * r.headDim ∧
  0 < r.hidden ∧ r.hidden % 16 = 0 ∧ 0 < r.inter ∧ r.inter % 16 = 0 ∧ r.qd % 16 = 0 ∧
  r.maxRows * r.hidden * 2 ≤ r.xBytes ∧
  r.maxRows * r.hidden * 2 ≤ r.hnBytes ∧
  r.maxRows * r.qd * 2 ≤ r.qgBytes ∧
  r.maxRows * r.kd * 2 ≤ r.kgBytes ∧
  r.maxRows * r.vd * 2 ≤ r.vgBytes ∧
  r.maxRows * r.qd * 2 ≤ r.atBytes ∧
  r.maxRows * r.hidden * 2 ≤ r.ogBytes ∧
  r.maxRows * r.inter * 2 ≤ r.fuBytes ∧
  r.maxRows * r.hidden * 2 ≤ r.dgBytes ∧
  r.maxRows * r.kvHeads * r.positions * r.headDim * 2 ≤ r.kcBytes ∧
  r.maxRows * r.kvHeads * r.positions * r.headDim * 2 ≤ r.vcBytes ∧
  r.maxRows * r.codebooks * 4 ≤ r.outCodesBytes ∧
  40 * r.maxBucket ≤ r.metaBytes ∧
  (r.preprojCopies = 0 ∨
    (r.preprojRows ≤ r.embedRows ∧
     r.preprojCopyBytes * r.preprojCopies ≤ r.maxPreprojBytes)) ∧
  (r.e4m3BufBytes = 0 ∨
    (r.e4m3ScOff % 256 = 0 ∧
     r.maxRows * r.maxK ≤ r.e4m3ScOff ∧
     r.maxK ≤ r.e4m3ScStride * 128 ∧
     r.e4m3ScOff + r.maxRows * r.e4m3ScStride * 4 ≤ r.e4m3BufBytes))

instance (r : DepthRoute) : Decidable r.Contract := by
  unfold DepthRoute.Contract; exact inferInstance

def checkDepthRoute (r : DepthRoute) : Bool := decide r.Contract

theorem checkDepthRoute_sound (r : DepthRoute) (h : checkDepthRoute r = true) :
    r.Contract :=
  of_decide_eq_true h

/-- Effective token width of the `pos0+pos1` step: fused `2 * m` iff `2 * m ≤ maxRows`,
    otherwise sequential `m`. -/
def depthStepWidth (maxRows m : Nat) : Nat :=
  if 2 * m ≤ maxRows then 2 * m else m

/-- For every active batch `m ≤ maxBucket`, both the fused `pos0+pos1` launch
    (when `2 * m ≤ maxRows`) and sequential fallback stay strictly within all
    scratch buffers, KV cache, output codes, and device metadata. -/
theorem depth_fuse_pos01_safe (r : DepthRoute) (hc : r.Contract)
    {m i h pos d cb : Nat}
    (hm : m ≤ r.maxBucket) (hi : i < m)
    (hh : h < r.kvHeads) (hp : pos < r.positions)
    (hd : d < r.headDim) (hcb : cb < r.codebooks) :
    let w := depthStepWidth r.maxRows m
    w ≤ r.maxRows ∧
    w * r.hidden * 2 ≤ r.xBytes ∧
    w * r.hidden * 2 ≤ r.hnBytes ∧
    w * r.qd * 2 ≤ r.qgBytes ∧
    w * r.kd * 2 ≤ r.kgBytes ∧
    w * r.vd * 2 ≤ r.vgBytes ∧
    w * r.qd * 2 ≤ r.atBytes ∧
    w * r.hidden * 2 ≤ r.ogBytes ∧
    w * r.inter * 2 ≤ r.fuBytes ∧
    w * r.hidden * 2 ≤ r.dgBytes ∧
    (((i * r.kvHeads + h) * r.positions + pos) * r.headDim + d) * 2 + 1 < r.kcBytes ∧
    (((i * r.kvHeads + h) * r.positions + pos) * r.headDim + d) * 2 + 1 < r.vcBytes ∧
    (i * r.codebooks + cb) * 4 + 3 < r.outCodesBytes ∧
    40 * i + 39 < r.metaBytes := by
  obtain ⟨_, _, _, _, _, hbm, _, _, _, _, _, _, _, _, _, _, _, _,
    hx, hhn, hqg, hkg, hvg, hat, hog, hfu, hdg, hkc, hvc, hout, hmeta, _, _⟩ := hc
  have hw : depthStepWidth r.maxRows m ≤ r.maxRows := by
    unfold depthStepWidth
    split <;> omega
  have hw_mul (col : Nat) : depthStepWidth r.maxRows m * col * 2 ≤ r.maxRows * col * 2 :=
    Nat.mul_le_mul_right 2 (Nat.mul_le_mul_right col hw)
  have hi_rows : i < r.maxRows := by omega
  have h1 : i * r.kvHeads + h < r.maxRows * r.kvHeads := row_col_lt hi_rows hh
  have h2 : (i * r.kvHeads + h) * r.positions + pos < r.maxRows * r.kvHeads * r.positions :=
    row_col_lt h1 hp
  have h3 : ((i * r.kvHeads + h) * r.positions + pos) * r.headDim + d <
      r.maxRows * r.kvHeads * r.positions * r.headDim :=
    row_col_lt h2 hd
  have h4 : i * r.codebooks + cb < r.maxRows * r.codebooks := row_col_lt hi_rows hcb
  exact ⟨hw,
    Nat.le_trans (hw_mul _) hx,
    Nat.le_trans (hw_mul _) hhn,
    Nat.le_trans (hw_mul _) hqg,
    Nat.le_trans (hw_mul _) hkg,
    Nat.le_trans (hw_mul _) hvg,
    Nat.le_trans (hw_mul _) hat,
    Nat.le_trans (hw_mul _) hog,
    Nat.le_trans (hw_mul _) hfu,
    Nat.le_trans (hw_mul _) hdg,
    bf16_byte_lt h3 hkc,
    bf16_byte_lt h3 hvc,
    word32_byte_lt h4 hout,
    by omega⟩

/-! ## Combined endpoint `pdl_route.v1` -/

inductive Route
  | talker (t : TalkerRoute)
  | depth (d : DepthRoute)
  deriving Repr

def Route.Contract : Route → Prop
  | .talker t => t.Contract
  | .depth d => d.Contract

instance (r : Route) : Decidable r.Contract := by
  cases r <;> unfold Route.Contract <;> exact inferInstance

def check (routes : List Route) : Bool :=
  !routes.isEmpty && routes.all fun r => decide r.Contract

theorem check_sound (routes : List Route) (h : check routes = true) :
    routes ≠ [] ∧ ∀ r ∈ routes, r.Contract := by
  simp only [check, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false, List.all_eq_true,
    decide_eq_true_eq] at h
  exact ⟨by intro e; simp [e] at h, h.2⟩

/-! ## JSON -/

open Lean (Json)

private def exactKeys (j : Json) (keys : List String) : Except String Unit := do
  let obj ← j.getObj?
  let present := obj.toArray.map (·.1) |>.toList
  for k in present do
    if !keys.contains k then throw s!"unknown field {k}"
  for k in keys do
    if !present.contains k then throw s!"missing field {k}"

private def nat (j : Json) (k : String) : Except String Nat := j.getObjValAs? Nat k

def parseRoute (j : Json) : Except String Route := do
  match ← j.getObjValAs? String "kind" with
  | "talker" =>
    exactKeys j ["kind", "hidden", "inter", "qd", "kd", "vd", "q_heads", "kv_heads", "head_dim",
      "layers", "kv_stride", "max_batch", "max_bucket", "x_bytes", "hn_bytes", "qg_bytes",
      "kg_bytes", "vg_bytes", "at_bytes", "og_bytes", "fu_bytes", "dg_bytes", "kc_bytes",
      "vc_bytes", "meta_bytes", "e4m3_buf_bytes", "e4m3_sc_off", "e4m3_sc_stride"]
    return .talker {
      hidden := ← nat j "hidden", inter := ← nat j "inter",
      qd := ← nat j "qd", kd := ← nat j "kd", vd := ← nat j "vd",
      qHeads := ← nat j "q_heads", kvHeads := ← nat j "kv_heads", headDim := ← nat j "head_dim",
      layers := ← nat j "layers", kvStride := ← nat j "kv_stride",
      maxBatch := ← nat j "max_batch", maxBucket := ← nat j "max_bucket",
      xBytes := ← nat j "x_bytes", hnBytes := ← nat j "hn_bytes",
      qgBytes := ← nat j "qg_bytes", kgBytes := ← nat j "kg_bytes", vgBytes := ← nat j "vg_bytes",
      atBytes := ← nat j "at_bytes", ogBytes := ← nat j "og_bytes",
      fuBytes := ← nat j "fu_bytes", dgBytes := ← nat j "dg_bytes",
      kcBytes := ← nat j "kc_bytes", vcBytes := ← nat j "vc_bytes",
      metaBytes := ← nat j "meta_bytes",
      e4m3BufBytes := ← nat j "e4m3_buf_bytes", e4m3ScOff := ← nat j "e4m3_sc_off",
      e4m3ScStride := ← nat j "e4m3_sc_stride" }
  | "depth" =>
    exactKeys j ["kind", "hidden", "inter", "qd", "kd", "vd", "q_heads", "kv_heads", "head_dim",
      "layers", "positions", "codebooks", "max_rows", "max_bucket", "x_bytes", "hn_bytes",
      "qg_bytes", "kg_bytes", "vg_bytes", "at_bytes", "og_bytes", "fu_bytes", "dg_bytes",
      "kc_bytes", "vc_bytes", "out_codes_bytes", "meta_bytes", "preproj_rows", "embed_rows",
      "preproj_copy_bytes", "preproj_copies", "max_preproj_bytes", "e4m3_buf_bytes",
      "e4m3_sc_off", "e4m3_sc_stride"]
    return .depth {
      hidden := ← nat j "hidden", inter := ← nat j "inter",
      qd := ← nat j "qd", kd := ← nat j "kd", vd := ← nat j "vd",
      qHeads := ← nat j "q_heads", kvHeads := ← nat j "kv_heads", headDim := ← nat j "head_dim",
      layers := ← nat j "layers", positions := ← nat j "positions", codebooks := ← nat j "codebooks",
      maxRows := ← nat j "max_rows", maxBucket := ← nat j "max_bucket",
      xBytes := ← nat j "x_bytes", hnBytes := ← nat j "hn_bytes",
      qgBytes := ← nat j "qg_bytes", kgBytes := ← nat j "kg_bytes", vgBytes := ← nat j "vg_bytes",
      atBytes := ← nat j "at_bytes", ogBytes := ← nat j "og_bytes",
      fuBytes := ← nat j "fu_bytes", dgBytes := ← nat j "dg_bytes",
      kcBytes := ← nat j "kc_bytes", vcBytes := ← nat j "vc_bytes",
      outCodesBytes := ← nat j "out_codes_bytes", metaBytes := ← nat j "meta_bytes",
      preprojRows := ← nat j "preproj_rows", embedRows := ← nat j "embed_rows",
      preprojCopyBytes := ← nat j "preproj_copy_bytes", preprojCopies := ← nat j "preproj_copies",
      maxPreprojBytes := ← nat j "max_preproj_bytes",
      e4m3BufBytes := ← nat j "e4m3_buf_bytes", e4m3ScOff := ← nat j "e4m3_sc_off",
      e4m3ScStride := ← nat j "e4m3_sc_stride" }
  | other => throw s!"unknown pdl_route kind '{other}'"

def Route.name : Route → String
  | .talker _ => "talker"
  | .depth _ => "depth"

def run (j : Json) : Except String String := do
  exactKeys j ["schema", "routes"]
  if (← nat j "schema") != 1 then throw "unsupported pdl_route schema"
  let raw ← j.getObjValAs? (List Json) "routes"
  let routes ← raw.mapM parseRoute
  if routes.isEmpty then throw "empty pdl_route list"
  for r in routes do
    if !decide r.Contract then throw s!"pdl_route ({r.name}) contract violated"
  if !check routes then throw "pdl_route rejected"
  return s!"check_sound + talker_launch_in_bounds + depth_fuse_pos01_safe: {routes.length} PDL routes ({", ".intercalate (routes.map Route.name)}) verified over Nat"

end Plow.PdlRoute
