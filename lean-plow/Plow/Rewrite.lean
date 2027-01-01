/-
# Plow.Rewrite — rewrite rule soundness (§5.10-A).

Encodes every egglog Stage-2 fusion rule (`crates/rewrite/src/egl/rules.egg`)
as a denotational equality in a mini-IR, and proves each rule is
semantics-preserving by giving the fused op the *definition* of the unfused
composition. Every proof is `rfl` (the fused op is definitionally sugar for
its unfused form via `expand`).

**Coverage.** Every rewrite currently in `rules.egg` has a matching rule
here. Adding a new rewrite requires (a) adding a fused variant to `Op`,
(b) extending `expand`, (c) writing a `rule_*` theorem, and (d) adding the
rule name to `soundRules`. `checkA` rejects any egglog rule whose name isn't
in the table.

The mini-IR is intentionally minimal: each op just carries the operand
references that appear in its egglog signature. A production model would
attach types and denotational functions; the definitional-equality proof
carries through unchanged.
-/
import Plow.Basic

namespace Plow.Rewrite

open Plow

/-! ## Mini-IR — abstract syntax covering every rewrite in `rules.egg`. -/

set_option maxHeartbeats 400000 in
inductive Op
  -- Base ops.
  | Var        (name : String)
  | RmsNorm    (x w : Op) (eps : Nat)
  | ZeroCenteredRmsNorm (x w : Op) (eps : Nat)
  | LayerNorm  (x w b : Op) (eps : Nat)
  | GroupNorm  (x w b : Op) (g : Nat) (eps : Nat)
  | Linear     (x w : Op)
  | LinearBias (x w b : Op)
  | Act        (kind : String) (x : Op)
  | Rope       (x : Op) (dim theta : Nat)
  | ProportionalRope (x : Op) (dim theta freq : Nat)
  | Scale      (x : Op) (factor : Nat)
  | Reshape    (x : Op) (shape : String)
  | Slice      (x : Op) (axis : Int) (start len : String)
  | Ew         (kind : String) (x y : Op)
  | Conv3d     (x w : Op) (stride pad : Nat)
  | Conv3dBias (x w b : Op) (stride pad : Nat)
  | Embedding  (ids table : Op)
  | SnapNil
  | SnapCons   (snapshot rest : Op)
  | BlockResidual (prefixValue snapshots normWeight projWeight : Op) (maxSnapshots : Nat)
  /-- Muse Spark gated residual: `alpha(gate) * residual + beta(gate) * h`. -/
  | ResidualGate (residual h gate : Op) (temperature eps : Nat)
  /-- Attention op — schematic representation, keeps `q`, `k`, `v` as
      separate operands. -/
  | Attention  (q k v : Op)
  /-- 1-D convolution or transposed convolution; `cfg` carries which, and its geometry. -/
  | Conv1d     (x w b : Op) (cfg : String)
  /-- The bias operand of a biasless `Conv1d`. -/
  | NoBias
  /-- Parameterized activation (snake with its per-channel alpha). -/
  | ActP       (kind : String) (x p : Op)
  -- Fused variants (definitionally = the unfused composition via `expand`).
  | FusedNormLinear         (x w wl : Op) (eps : Nat)
  | FusedZeroCenteredNormLinear (x w wl : Op) (eps : Nat)
  | FusedNormLinearBias     (x w wl bl : Op) (eps : Nat)
  | FusedLayerNormLinear    (x w b wl : Op) (eps : Nat)
  | FusedLayerNormLinearBias (x w b wl bl : Op) (eps : Nat)
  | FusedLinearAct          (x w : Op) (kind : String)
  | FusedLinearBiasAct      (x w b : Op) (kind : String)
  | SwiGLU                  (gate up : Op) (kind : String)
  | FusedResidualNorm       (a b w : Op) (eps : Nat)
  | FusedResidualZeroCenteredNorm (a b w : Op) (eps : Nat)
  | FusedResidualGateZeroCenteredNorm (r h g : Op) (temperature gateEps : Nat) (w : Op) (eps : Nat)
  | FusedResidualLayerNorm  (a b w bias : Op) (eps : Nat)
  | FusedResidual3Norm      (x a b w : Op) (eps : Nat)
  /-- Sandwich seam: `RmsNorm(a + RmsNorm(b, w1), w2)`. -/
  | FusedNormResidualNorm   (a b w1 w2 : Op) (eps1 eps2 : Nat)
  /-- Sandwich seam with the layer scalar: `RmsNorm((a + RmsNorm(b, w1)) * s, w2)`. -/
  | FusedNormResidualScaleNorm (a b w1 s w2 : Op) (eps1 eps2 : Nat)
  /-- Two post-normed branches summed: `RmsNorm(a, w1) + RmsNorm(b, w2)`. -/
  | FusedNormPairAdd        (a w1 : Op) (eps1 : Nat) (b w2 : Op) (eps2 : Nat)
  | FusedGroupNormAct       (x w b : Op) (g eps : Nat) (kind : String)
  | FusedAdaLN              (x scale shift : Op)
  | FusedGatedResidual      (x y gate : Op)
  | FusedNormRope           (x w : Op) (eps dim theta : Nat)
  | FusedZeroCenteredNormRope (x w : Op) (eps dim theta : Nat)
  | FusedNormRopeScale      (x w : Op) (eps dim theta factor : Nat)
  | FusedNormProportionalRope (x w : Op) (eps dim theta freq : Nat)
  | FusedGroupNormActConv3d (x w b cw : Op) (g eps : Nat) (kind : String)
      (stride pad : Nat)
  | FusedGroupNormActConv3dBias (x w b cw cb : Op) (g eps : Nat) (kind : String)
      (stride pad : Nat)
  | FusedEmbeddingScale     (ids table : Op) (factor : Nat)
  /-- Kimi-K3 KDA output half: `o_norm(o) * sigmoid(reshape(g_proj(x)))`. -/
  | FusedKdaGatedNorm       (o nw x gw : Op) (eps : Nat) (shape : String)
  /-- Kimi-K3 MLA output gate: `attn * sigmoid(g_proj(x))`. -/
  | FusedMlaOutGate         (attn x gw : Op)
  | FusedRmsNormSiluGate    (x nw gate : Op) (eps : Nat) (shape : String)
  | FusedPackedAttnGate     (mixer x qw : Op) (qout : Nat)
      (packedShape : String) (axis : Int) (start len gateShape : String)
  | FusedMaterializedResidualBlock
      (a b snapshots normWeight projWeight : Op) (maxSnapshots : Nat)
  | FusedMaterializedResidual3Block
      (pre a b snapshots normWeight projWeight : Op) (maxSnapshots : Nat)
  | FusedLayerNormLinearBiasAct (x w b wl bl : Op) (eps : Nat) (kind : String)
  | FusedLinearBiasResidual (x w b r : Op)
  | FusedActConv1d          (kind : String) (x w b : Op) (cfg : String)
  | FusedParamActConv1d     (kind : String) (x p w b : Op) (cfg : String)
  | FusedConv1dAct          (x w b : Op) (cfg kind : String)
  | FusedConv1dResidual     (x w b : Op) (cfg : String) (r : Op)
  | FusedActConv1dResidual  (kind : String) (x w b : Op) (cfg : String) (r : Op)
  | FusedParamActConv1dResidual (kind : String) (x p w b : Op) (cfg : String) (r : Op)
  | FusedParamActConv1dAct  (kind : String) (x p w b : Op) (cfg outKind : String)
  deriving Repr

/-! ## Denotational lens — every fused op unfolds to its unfused composition. -/

def expand : Op → Op
  -- Fused ops → their unfused equivalent.
  | Op.FusedNormLinear x w wl eps =>
      Op.Linear (Op.RmsNorm (expand x) (expand w) eps) (expand wl)
  | Op.FusedZeroCenteredNormLinear x w wl eps =>
      Op.Linear (Op.ZeroCenteredRmsNorm (expand x) (expand w) eps) (expand wl)
  | Op.FusedNormLinearBias x w wl bl eps =>
      Op.LinearBias (Op.RmsNorm (expand x) (expand w) eps) (expand wl) (expand bl)
  | Op.FusedLayerNormLinear x w b wl eps =>
      Op.Linear (Op.LayerNorm (expand x) (expand w) (expand b) eps) (expand wl)
  | Op.FusedLayerNormLinearBias x w b wl bl eps =>
      Op.LinearBias (Op.LayerNorm (expand x) (expand w) (expand b) eps) (expand wl) (expand bl)
  | Op.FusedLinearAct x w kind =>
      Op.Act kind (Op.Linear (expand x) (expand w))
  | Op.FusedLinearBiasAct x w b kind =>
      Op.Act kind (Op.LinearBias (expand x) (expand w) (expand b))
  | Op.SwiGLU g u kind =>
      Op.Ew "mul" (Op.Act kind (expand g)) (expand u)
  | Op.FusedResidualNorm a b w eps =>
      Op.RmsNorm (Op.Ew "add" (expand a) (expand b)) (expand w) eps
  | Op.FusedResidualZeroCenteredNorm a b w eps =>
      Op.ZeroCenteredRmsNorm (Op.Ew "add" (expand a) (expand b)) (expand w) eps
  | Op.FusedResidualGateZeroCenteredNorm r h g t ge w eps =>
      Op.ZeroCenteredRmsNorm (Op.ResidualGate (expand r) (expand h) (expand g) t ge) (expand w) eps
  | Op.FusedResidualLayerNorm a b w bias eps =>
      Op.LayerNorm (Op.Ew "add" (expand a) (expand b)) (expand w) (expand bias) eps
  | Op.FusedResidual3Norm x a b w eps =>
      Op.RmsNorm (Op.Ew "add" (expand x) (Op.Ew "add" (expand a) (expand b))) (expand w) eps
  | Op.FusedNormResidualNorm a b w1 w2 eps1 eps2 =>
      Op.RmsNorm (Op.Ew "add" (expand a) (Op.RmsNorm (expand b) (expand w1) eps1))
        (expand w2) eps2
  | Op.FusedNormResidualScaleNorm a b w1 s w2 eps1 eps2 =>
      Op.RmsNorm
        (Op.Ew "mul" (Op.Ew "add" (expand a) (Op.RmsNorm (expand b) (expand w1) eps1)) (expand s))
        (expand w2) eps2
  | Op.FusedGroupNormAct x w b g eps kind =>
      Op.Act kind (Op.GroupNorm (expand x) (expand w) (expand b) g eps)
  | Op.FusedAdaLN x scale shift =>
      Op.Ew "add" (Op.Ew "add" (Op.Ew "mul" (expand x) (expand scale)) (expand x))
        (expand shift)
  | Op.FusedGatedResidual x y gate =>
      Op.Ew "add" (expand x) (Op.Ew "mul" (expand y) (expand gate))
  | Op.FusedNormRope x w eps dim theta =>
      Op.Rope (Op.RmsNorm (expand x) (expand w) eps) dim theta
  | Op.FusedZeroCenteredNormRope x w eps dim theta =>
      Op.Rope (Op.ZeroCenteredRmsNorm (expand x) (expand w) eps) dim theta
  | Op.FusedNormRopeScale x w eps dim theta factor =>
      Op.Scale (Op.Rope (Op.RmsNorm (expand x) (expand w) eps) dim theta) factor
  | Op.FusedNormProportionalRope x w eps dim theta freq =>
      Op.ProportionalRope (Op.RmsNorm (expand x) (expand w) eps) dim theta freq
  | Op.FusedNormPairAdd a w1 eps1 b w2 eps2 =>
      Op.Ew "add" (Op.RmsNorm (expand a) (expand w1) eps1) (Op.RmsNorm (expand b) (expand w2) eps2)
  | Op.FusedGroupNormActConv3d x w b cw g eps kind stride pad =>
      Op.Conv3d (Op.Act kind (Op.GroupNorm (expand x) (expand w) (expand b) g eps))
        (expand cw) stride pad
  | Op.FusedGroupNormActConv3dBias x w b cw cb g eps kind stride pad =>
      Op.Conv3dBias (Op.Act kind (Op.GroupNorm (expand x) (expand w) (expand b) g eps))
        (expand cw) (expand cb) stride pad
  | Op.FusedEmbeddingScale ids table factor =>
      Op.Scale (Op.Embedding (expand ids) (expand table)) factor
  | Op.FusedKdaGatedNorm o nw x gw eps shape =>
      Op.Ew "mul" (Op.RmsNorm (expand o) (expand nw) eps)
        (Op.Act "sigmoid" (Op.Reshape (Op.Linear (expand x) (expand gw)) shape))
  | Op.FusedMlaOutGate attn x gw =>
      Op.Ew "mul" (expand attn) (Op.Act "sigmoid" (Op.Linear (expand x) (expand gw)))
  | Op.FusedRmsNormSiluGate x nw gate eps shape =>
      Op.Ew "mul" (Op.RmsNorm (expand x) (expand nw) eps)
        (Op.Act "silu" (Op.Reshape (expand gate) shape))
  | Op.FusedPackedAttnGate mixer x qw _ packedShape axis start len gateShape =>
      Op.Ew "mul" (expand mixer)
        (Op.Act "sigmoid"
          (Op.Reshape
            (Op.Slice (Op.Reshape (Op.Linear (expand x) (expand qw)) packedShape)
              axis start len)
            gateShape))
  | Op.FusedMaterializedResidualBlock a b snapshots nw pw maxSnapshots =>
      Op.BlockResidual (Op.Ew "add" (expand a) (expand b))
        (expand snapshots) (expand nw) (expand pw) maxSnapshots
  | Op.FusedMaterializedResidual3Block pre a b snapshots nw pw maxSnapshots =>
      Op.BlockResidual
        (Op.Ew "add" (expand pre) (Op.Ew "add" (expand a) (expand b)))
        (expand snapshots) (expand nw) (expand pw) maxSnapshots
  | Op.FusedLayerNormLinearBiasAct x w b wl bl eps kind =>
      Op.Act kind
        (Op.LinearBias (Op.LayerNorm (expand x) (expand w) (expand b) eps) (expand wl) (expand bl))
  | Op.FusedLinearBiasResidual x w b r =>
      Op.Ew "add" (expand r) (Op.LinearBias (expand x) (expand w) (expand b))
  | Op.FusedActConv1d kind x w b cfg =>
      Op.Conv1d (Op.Act kind (expand x)) (expand w) (expand b) cfg
  | Op.FusedParamActConv1d kind x p w b cfg =>
      Op.Conv1d (Op.ActP kind (expand x) (expand p)) (expand w) (expand b) cfg
  | Op.FusedConv1dAct x w b cfg kind =>
      Op.Act kind (Op.Conv1d (expand x) (expand w) (expand b) cfg)
  | Op.FusedConv1dResidual x w b cfg r =>
      Op.Ew "add" (expand r) (Op.Conv1d (expand x) (expand w) (expand b) cfg)
  | Op.FusedActConv1dResidual kind x w b cfg r =>
      Op.Ew "add" (expand r) (Op.Conv1d (Op.Act kind (expand x)) (expand w) (expand b) cfg)
  | Op.FusedParamActConv1dResidual kind x p w b cfg r =>
      Op.Ew "add" (expand r)
        (Op.Conv1d (Op.ActP kind (expand x) (expand p)) (expand w) (expand b) cfg)
  | Op.FusedParamActConv1dAct kind x p w b cfg outKind =>
      Op.Act outKind
        (Op.Conv1d (Op.ActP kind (expand x) (expand p)) (expand w) (expand b) cfg)
  -- Base ops → structural recursion.
  | Op.RmsNorm x w eps => Op.RmsNorm (expand x) (expand w) eps
  | Op.ZeroCenteredRmsNorm x w eps => Op.ZeroCenteredRmsNorm (expand x) (expand w) eps
  | Op.LayerNorm x w b eps => Op.LayerNorm (expand x) (expand w) (expand b) eps
  | Op.GroupNorm x w b g eps => Op.GroupNorm (expand x) (expand w) (expand b) g eps
  | Op.Linear x w => Op.Linear (expand x) (expand w)
  | Op.LinearBias x w b => Op.LinearBias (expand x) (expand w) (expand b)
  | Op.Act k x => Op.Act k (expand x)
  | Op.Rope x d t => Op.Rope (expand x) d t
  | Op.ProportionalRope x d t f => Op.ProportionalRope (expand x) d t f
  | Op.Scale x f => Op.Scale (expand x) f
  | Op.Reshape x shape => Op.Reshape (expand x) shape
  | Op.Slice x axis start len => Op.Slice (expand x) axis start len
  | Op.Ew k x y => Op.Ew k (expand x) (expand y)
  | Op.Conv3d x w s p => Op.Conv3d (expand x) (expand w) s p
  | Op.Conv3dBias x w b s p => Op.Conv3dBias (expand x) (expand w) (expand b) s p
  | Op.Embedding ids t => Op.Embedding (expand ids) (expand t)
  | Op.Attention q k v => Op.Attention (expand q) (expand k) (expand v)
  | Op.Conv1d x w b cfg => Op.Conv1d (expand x) (expand w) (expand b) cfg
  | Op.NoBias => Op.NoBias
  | Op.ActP k x p => Op.ActP k (expand x) (expand p)
  | Op.SnapNil => Op.SnapNil
  | Op.SnapCons snapshot rest => Op.SnapCons (expand snapshot) (expand rest)
  | Op.BlockResidual prefixValue snapshots nw pw maxSnapshots =>
      Op.BlockResidual (expand prefixValue) (expand snapshots) (expand nw) (expand pw) maxSnapshots
  | Op.ResidualGate r h g t e => Op.ResidualGate (expand r) (expand h) (expand g) t e
  | Op.Var s => Op.Var s

/-! ## Rewrite rule soundness — every rule reduces to `rfl` on `expand`. -/

/-- `rmsnorm-linear-fuse` -/
theorem rule_rmsnorm_linear_fuse (x w wl : Op) (eps : Nat) :
    expand (Op.FusedNormLinear x w wl eps) =
      Op.Linear (Op.RmsNorm (expand x) (expand w) eps) (expand wl) := rfl

/-- `zero-centered-rmsnorm-linear-fuse` -/
theorem rule_zero_centered_rmsnorm_linear_fuse (x w wl : Op) (eps : Nat) :
    expand (Op.FusedZeroCenteredNormLinear x w wl eps) =
      Op.Linear (Op.ZeroCenteredRmsNorm (expand x) (expand w) eps) (expand wl) := rfl

/-- `rmsnorm-linearbias-fuse` -/
theorem rule_rmsnorm_linearbias_fuse (x w wl bl : Op) (eps : Nat) :
    expand (Op.FusedNormLinearBias x w wl bl eps) =
      Op.LinearBias (Op.RmsNorm (expand x) (expand w) eps) (expand wl) (expand bl) := rfl

/-- `layernorm-linear-fuse` -/
theorem rule_layernorm_linear_fuse (x w b wl : Op) (eps : Nat) :
    expand (Op.FusedLayerNormLinear x w b wl eps) =
      Op.Linear (Op.LayerNorm (expand x) (expand w) (expand b) eps) (expand wl) := rfl

/-- `layernorm-linearbias-fuse` -/
theorem rule_layernorm_linearbias_fuse (x w b wl bl : Op) (eps : Nat) :
    expand (Op.FusedLayerNormLinearBias x w b wl bl eps) =
      Op.LinearBias (Op.LayerNorm (expand x) (expand w) (expand b) eps)
        (expand wl) (expand bl) := rfl

/-- `linear-act-fuse` -/
theorem rule_linear_act_fuse (x w : Op) (k : String) :
    expand (Op.FusedLinearAct x w k) =
      Op.Act k (Op.Linear (expand x) (expand w)) := rfl

/-- `linearbias-act-fuse` -/
theorem rule_linearbias_act_fuse (x w b : Op) (k : String) :
    expand (Op.FusedLinearBiasAct x w b k) =
      Op.Act k (Op.LinearBias (expand x) (expand w) (expand b)) := rfl

/-- `gated-mlp-fuse` -/
theorem rule_gated_mlp_fuse (g u : Op) (k : String) :
    expand (Op.SwiGLU g u k) =
      Op.Ew "mul" (Op.Act k (expand g)) (expand u) := rfl

/-- `residual-rmsnorm-fuse` -/
theorem rule_residual_rmsnorm_fuse (a b w : Op) (eps : Nat) :
    expand (Op.FusedResidualNorm a b w eps) =
      Op.RmsNorm (Op.Ew "add" (expand a) (expand b)) (expand w) eps := rfl

/-- `residual-zero-centered-rmsnorm-fuse` -/
theorem rule_residual_zero_centered_rmsnorm_fuse (a b w : Op) (eps : Nat) :
    expand (Op.FusedResidualZeroCenteredNorm a b w eps) =
      Op.ZeroCenteredRmsNorm (Op.Ew "add" (expand a) (expand b)) (expand w) eps := rfl

/-- `residual-gate-zero-centered-rmsnorm-fuse` -/
theorem rule_residual_gate_zero_centered_rmsnorm_fuse
    (r h g w : Op) (t ge eps : Nat) :
    expand (Op.FusedResidualGateZeroCenteredNorm r h g t ge w eps) =
      Op.ZeroCenteredRmsNorm (Op.ResidualGate (expand r) (expand h) (expand g) t ge)
        (expand w) eps := rfl

/-- `residual-layernorm-fuse` -/
theorem rule_residual_layernorm_fuse (a b w bias : Op) (eps : Nat) :
    expand (Op.FusedResidualLayerNorm a b w bias eps) =
      Op.LayerNorm (Op.Ew "add" (expand a) (expand b)) (expand w) (expand bias) eps :=
  rfl

/-- `residual3-rmsnorm-fuse`: the MoE block boundary, `RmsNorm(add(x, add(a, b)))`. The inner
    add remains a distinct BF16 materialization point (the combine's partial). -/
theorem rule_residual3_rmsnorm_fuse (x a b w : Op) (eps : Nat) :
    expand (Op.FusedResidual3Norm x a b w eps) =
      Op.RmsNorm (Op.Ew "add" (expand x) (Op.Ew "add" (expand a) (expand b))) (expand w) eps :=
  rfl

/-- `norm-residual-rmsnorm-fuse` -/
theorem rule_norm_residual_rmsnorm_fuse (a b w1 w2 : Op) (eps1 eps2 : Nat) :
    expand (Op.FusedNormResidualNorm a b w1 w2 eps1 eps2) =
      Op.RmsNorm (Op.Ew "add" (expand a) (Op.RmsNorm (expand b) (expand w1) eps1))
        (expand w2) eps2 := rfl

/-- `norm-residual-scale-rmsnorm-fuse` -/
theorem rule_norm_residual_scale_rmsnorm_fuse (a b w1 s w2 : Op) (eps1 eps2 : Nat) :
    expand (Op.FusedNormResidualScaleNorm a b w1 s w2 eps1 eps2) =
      Op.RmsNorm
        (Op.Ew "mul" (Op.Ew "add" (expand a) (Op.RmsNorm (expand b) (expand w1) eps1)) (expand s))
        (expand w2) eps2 := rfl

/-- `norm-pair-add-fuse` -/
theorem rule_norm_pair_add_fuse (a w1 b w2 : Op) (eps1 eps2 : Nat) :
    expand (Op.FusedNormPairAdd a w1 eps1 b w2 eps2) =
      Op.Ew "add" (Op.RmsNorm (expand a) (expand w1) eps1)
        (Op.RmsNorm (expand b) (expand w2) eps2) := rfl

/-- `rmsnorm-proportional-rope-fuse` -/
theorem rule_rmsnorm_proportional_rope_fuse (x w : Op) (eps dim theta freq : Nat) :
    expand (Op.FusedNormProportionalRope x w eps dim theta freq) =
      Op.ProportionalRope (Op.RmsNorm (expand x) (expand w) eps) dim theta freq := rfl

/-- `groupnorm-act-fuse` -/
theorem rule_groupnorm_act_fuse (x w b : Op) (g eps : Nat) (k : String) :
    expand (Op.FusedGroupNormAct x w b g eps k) =
      Op.Act k (Op.GroupNorm (expand x) (expand w) (expand b) g eps) := rfl

/-- `adaln-modulate-fuse` -/
theorem rule_adaln_modulate_fuse (x scale shift : Op) :
    expand (Op.FusedAdaLN x scale shift) =
      Op.Ew "add" (Op.Ew "add" (Op.Ew "mul" (expand x) (expand scale)) (expand x))
        (expand shift) := rfl

/-- `gated-residual-fuse` -/
theorem rule_gated_residual_fuse (x y gate : Op) :
    expand (Op.FusedGatedResidual x y gate) =
      Op.Ew "add" (expand x) (Op.Ew "mul" (expand y) (expand gate)) := rfl

/-- `rmsnorm-rope-fuse` -/
theorem rule_rmsnorm_rope_fuse (x w : Op) (eps dim theta : Nat) :
    expand (Op.FusedNormRope x w eps dim theta) =
      Op.Rope (Op.RmsNorm (expand x) (expand w) eps) dim theta := rfl

/-- `zero-centered-rmsnorm-rope-fuse` -/
theorem rule_zero_centered_rmsnorm_rope_fuse (x w : Op) (eps dim theta : Nat) :
    expand (Op.FusedZeroCenteredNormRope x w eps dim theta) =
      Op.Rope (Op.ZeroCenteredRmsNorm (expand x) (expand w) eps) dim theta := rfl

/-- `rmsnorm-rope-scale-fuse` -/
theorem rule_rmsnorm_rope_scale_fuse (x w : Op) (eps dim theta factor : Nat) :
    expand (Op.FusedNormRopeScale x w eps dim theta factor) =
      Op.Scale (Op.Rope (Op.RmsNorm (expand x) (expand w) eps) dim theta) factor :=
  rfl

/-- `groupnorm-act-conv3d-fuse` -/
theorem rule_groupnorm_act_conv3d_fuse (x w b cw : Op)
    (g eps : Nat) (k : String) (s p : Nat) :
    expand (Op.FusedGroupNormActConv3d x w b cw g eps k s p) =
      Op.Conv3d (Op.Act k (Op.GroupNorm (expand x) (expand w) (expand b) g eps))
        (expand cw) s p := rfl

/-- `groupnorm-act-conv3d-bias-fuse` -/
theorem rule_groupnorm_act_conv3d_bias_fuse (x w b cw cb : Op)
    (g eps : Nat) (k : String) (s p : Nat) :
    expand (Op.FusedGroupNormActConv3dBias x w b cw cb g eps k s p) =
      Op.Conv3dBias (Op.Act k (Op.GroupNorm (expand x) (expand w) (expand b) g eps))
        (expand cw) (expand cb) s p := rfl

/-- `embedding-scale-fuse` -/
theorem rule_embedding_scale_fuse (ids table : Op) (factor : Nat) :
    expand (Op.FusedEmbeddingScale ids table factor) =
      Op.Scale (Op.Embedding (expand ids) (expand table)) factor := rfl

/-- `kda-gated-norm-fuse` -/
theorem rule_kda_gated_norm_fuse (o nw x gw : Op) (eps : Nat) (shape : String) :
    expand (Op.FusedKdaGatedNorm o nw x gw eps shape) =
      Op.Ew "mul" (Op.RmsNorm (expand o) (expand nw) eps)
        (Op.Act "sigmoid" (Op.Reshape (Op.Linear (expand x) (expand gw)) shape)) := rfl

/-- `mla-out-gate-fuse` -/
theorem rule_mla_out_gate_fuse (attn x gw : Op) :
    expand (Op.FusedMlaOutGate attn x gw) =
      Op.Ew "mul" (expand attn)
        (Op.Act "sigmoid" (Op.Linear (expand x) (expand gw))) := rfl

/-- `rmsnorm-silu-gate-fuse` -/
theorem rule_rmsnorm_silu_gate_fuse
    (x nw gate : Op) (eps : Nat) (shape : String) :
    expand (Op.FusedRmsNormSiluGate x nw gate eps shape) =
      Op.Ew "mul" (Op.RmsNorm (expand x) (expand nw) eps)
        (Op.Act "silu" (Op.Reshape (expand gate) shape)) := rfl

/-- `packed-attn-gate-fuse` -/
theorem rule_packed_attn_gate_fuse
    (mixer x qw : Op) (qout axis : Nat) (packedShape start len gateShape : String) :
    expand (Op.FusedPackedAttnGate mixer x qw qout packedShape axis start len gateShape) =
      Op.Ew "mul" (expand mixer)
        (Op.Act "sigmoid"
          (Op.Reshape
            (Op.Slice (Op.Reshape (Op.Linear (expand x) (expand qw)) packedShape)
              axis start len)
            gateShape)) := rfl

/-- `materialized-residual-block-fuse`; the consumer result is unchanged. -/
theorem rule_materialized_residual_block_fuse
    (a b snapshots nw pw : Op) (maxSnapshots : Nat) :
    expand (Op.FusedMaterializedResidualBlock a b snapshots nw pw maxSnapshots) =
      Op.BlockResidual (Op.Ew "add" (expand a) (expand b))
        (expand snapshots) (expand nw) (expand pw) maxSnapshots := rfl

/-- The inner add in the three-input form remains a distinct BF16 materialization point. -/
theorem rule_materialized_residual3_block_fuse
    (pre a b snapshots nw pw : Op) (maxSnapshots : Nat) :
    expand (Op.FusedMaterializedResidual3Block pre a b snapshots nw pw maxSnapshots) =
      Op.BlockResidual
        (Op.Ew "add" (expand pre) (Op.Ew "add" (expand a) (expand b)))
        (expand snapshots) (expand nw) (expand pw) maxSnapshots := rfl

/-- `layernorm-linearbias-act-fuse` -/
theorem rule_layernorm_linearbias_act_fuse (x w b wl bl : Op) (eps : Nat) (k : String) :
    expand (Op.FusedLayerNormLinearBiasAct x w b wl bl eps k) =
      Op.Act k
        (Op.LinearBias (Op.LayerNorm (expand x) (expand w) (expand b) eps)
          (expand wl) (expand bl)) := rfl

/-- `linearbias-residual-fuse`: the residual is the first add operand. -/
theorem rule_linearbias_residual_fuse (x w b r : Op) :
    expand (Op.FusedLinearBiasResidual x w b r) =
      Op.Ew "add" (expand r) (Op.LinearBias (expand x) (expand w) (expand b)) := rfl

/-- `act-conv1d-fuse` -/
theorem rule_act_conv1d_fuse (k : String) (x w b : Op) (cfg : String) :
    expand (Op.FusedActConv1d k x w b cfg) =
      Op.Conv1d (Op.Act k (expand x)) (expand w) (expand b) cfg := rfl

/-- `param-act-conv1d-fuse` -/
theorem rule_param_act_conv1d_fuse (k : String) (x p w b : Op) (cfg : String) :
    expand (Op.FusedParamActConv1d k x p w b cfg) =
      Op.Conv1d (Op.ActP k (expand x) (expand p)) (expand w) (expand b) cfg := rfl

/-- `conv1d-act-fuse` -/
theorem rule_conv1d_act_fuse (x w b : Op) (cfg k : String) :
    expand (Op.FusedConv1dAct x w b cfg k) =
      Op.Act k (Op.Conv1d (expand x) (expand w) (expand b) cfg) := rfl

/-- `conv1d-residual-fuse` -/
theorem rule_conv1d_residual_fuse (x w b : Op) (cfg : String) (r : Op) :
    expand (Op.FusedConv1dResidual x w b cfg r) =
      Op.Ew "add" (expand r) (Op.Conv1d (expand x) (expand w) (expand b) cfg) := rfl

/-- `act-conv1d-residual-fuse` -/
theorem rule_act_conv1d_residual_fuse (k : String) (x w b : Op) (cfg : String) (r : Op) :
    expand (Op.FusedActConv1dResidual k x w b cfg r) =
      Op.Ew "add" (expand r)
        (Op.Conv1d (Op.Act k (expand x)) (expand w) (expand b) cfg) := rfl

/-- `param-act-conv1d-residual-fuse` -/
theorem rule_param_act_conv1d_residual_fuse
    (k : String) (x p w b : Op) (cfg : String) (r : Op) :
    expand (Op.FusedParamActConv1dResidual k x p w b cfg r) =
      Op.Ew "add" (expand r)
        (Op.Conv1d (Op.ActP k (expand x) (expand p)) (expand w) (expand b) cfg) := rfl

/-- `param-act-conv1d-act-fuse` -/
theorem rule_param_act_conv1d_act_fuse (k : String) (x p w b : Op) (cfg k2 : String) :
    expand (Op.FusedParamActConv1dAct k x p w b cfg k2) =
      Op.Act k2
        (Op.Conv1d (Op.ActP k (expand x) (expand p)) (expand w) (expand b) cfg) := rfl

/-- Side result that the fused runtime operation must continue to materialize. -/
def materializedResidual : Op → Option Op
  | Op.FusedMaterializedResidualBlock a b _ _ _ _ =>
      some (Op.Ew "add" (expand a) (expand b))
  | Op.FusedMaterializedResidual3Block pre a b _ _ _ _ =>
      some (Op.Ew "add" (expand pre) (Op.Ew "add" (expand a) (expand b)))
  | _ => none

theorem materialized_residual_block_preserved
    (a b snapshots nw pw : Op) (maxSnapshots : Nat) :
    materializedResidual
        (Op.FusedMaterializedResidualBlock a b snapshots nw pw maxSnapshots) =
      some (Op.Ew "add" (expand a) (expand b)) := rfl

theorem materialized_residual3_block_preserved
    (pre a b snapshots nw pw : Op) (maxSnapshots : Nat) :
    materializedResidual
        (Op.FusedMaterializedResidual3Block pre a b snapshots nw pw maxSnapshots) =
      some (Op.Ew "add" (expand pre) (Op.Ew "add" (expand a) (expand b))) := rfl

/-! ## Rule registry — the closed enumeration the CLI accepts as sound. -/

/-- The catalog of egglog rule names covered by the proofs above. Every rule
    the compiler *may* fire must appear here; adding one requires a matching
    `rule_*` theorem. This is the exact string list the Rust side submits
    via `checkA`. -/
def soundRules : List String :=
  ["rmsnorm-linear-fuse",
   "zero-centered-rmsnorm-linear-fuse",
   "rmsnorm-linearbias-fuse",
   "layernorm-linear-fuse",
   "layernorm-linearbias-fuse",
   "linear-act-fuse",
   "linearbias-act-fuse",
   "gated-mlp-fuse",
   "residual-rmsnorm-fuse",
   "residual-zero-centered-rmsnorm-fuse",
   "residual-gate-zero-centered-rmsnorm-fuse",
   "residual-layernorm-fuse",
   "residual3-rmsnorm-fuse",
   "norm-residual-rmsnorm-fuse",
   "norm-residual-scale-rmsnorm-fuse",
   "norm-pair-add-fuse",
   "rmsnorm-proportional-rope-fuse",
   "groupnorm-act-fuse",
   "adaln-modulate-fuse",
   "gated-residual-fuse",
   "rmsnorm-rope-fuse",
   "zero-centered-rmsnorm-rope-fuse",
   "rmsnorm-rope-scale-fuse",
   "groupnorm-act-conv3d-fuse",
   "groupnorm-act-conv3d-bias-fuse",
   "embedding-scale-fuse",
   "kda-gated-norm-fuse",
   "mla-out-gate-fuse",
   "rmsnorm-silu-gate-fuse",
   "packed-attn-gate-fuse",
   "materialized-residual-block-fuse",
   "materialized-residual3-block-fuse",
   "layernorm-linearbias-act-fuse",
   "act-conv1d-fuse",
   "param-act-conv1d-fuse",
   "conv1d-act-fuse",
   "conv1d-residual-fuse",
   "act-conv1d-residual-fuse",
   "param-act-conv1d-residual-fuse",
   "param-act-conv1d-act-fuse",
   "linearbias-residual-fuse"]

/-- Whether a rule name is in the sound-rules table. -/
def isSoundRule (name : String) : Bool :=
  soundRules.contains name

end Plow.Rewrite
