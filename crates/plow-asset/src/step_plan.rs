//! Trainium step plan: a whole program of one chip as the ordered list of its fused ops. `devgen` decides
//! the list, every shape and every checkpoint weight behind it; `runtime/aws/step_program.py` spells each
//! op in NKI and compiles one NEFF. All cores run it, each on its own slices of the tensors.

use hwspec::aws::isa::Dtype;
use serde::{Deserialize, Serialize};

use crate::tile_program::dtype_name;

pub const VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepPlan {
    pub version: u32,
    pub name: String,
    /// `IsaLevel::arch_flag()`.
    pub target: String,
    pub cores: u32,
    pub rows: u32,
    /// Positions the caches hold per row.
    pub context: u32,
    /// Weight loads that run ahead of the compute reading them, one buffer each.
    pub loads: u32,
    /// Most 128 x 128 FP8 tiles in one load.
    pub load_tiles: u32,
    pub shape: ModelShape,
    /// The executable's parameters, in order.
    pub args: Vec<Arg>,
    pub ops: Vec<StepOp>,
}

/// Per-core sizes, in tiles of 128 features unless named otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelShape {
    pub hidden: u32,
    /// Query heads of a core, and tiles per head, on sliding and on global layers.
    pub heads: u32,
    pub sliding_head: u32,
    pub global_head: u32,
    /// Blocks of 128 positions in a sliding layer's ring.
    pub ring_blocks: u32,
    /// Sealed blocks of 128 positions a core holds of a global layer, per row.
    pub global_blocks: u32,
    /// Hidden tiles of the dense MLP.
    pub mlp: u32,
    pub experts: u32,
    /// Routed experts a core runs, of the `2 x` its HBM stack runs.
    pub routed: u32,
    /// Hidden features of an expert on one HBM stack.
    pub expert_hidden: u32,
    /// Vocabulary chunks of 512 ids.
    pub vocab_chunks: u32,
    pub sliding_layers: u32,
    pub global_layers: u32,
    pub eps: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Arg {
    pub name: String,
    #[serde(with = "dtype_name")]
    pub dtype: Dtype,
    pub shape: Vec<u32>,
    /// The program writes it back to the same memory.
    pub in_place: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepOp {
    pub layer: Option<u32>,
    /// The rewrite's proof for this op: each fusion it relies on, at the checkpoint weight that names it.
    pub fused: Vec<Site>,
    #[serde(flatten)]
    pub op: Op,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Site {
    /// The `crates/rewrite` node.
    pub node: String,
    pub weight: String,
}

/// `n` columns of `constants` from column `at`: one FP32 value per partition each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Columns {
    pub at: u32,
    pub n: u32,
}

/// `outputs x inputs` FP8 tiles of `dense` from tile `at`, `[input feature, output feature]` each, the
/// input tile running fastest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tiles {
    pub at: u32,
    pub outputs: u32,
    pub inputs: u32,
}

/// One normed copy of a residual stream.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reader {
    pub gain: Columns,
    pub out: String,
}

/// An op on named SBUF values, `[128, tiles, rows]` unless said otherwise. `hidden` is the residual
/// stream; `branches` holds the dense MLP's output, then the experts'.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    /// Load what the host wrote for this position: `position`, `cache_row`, `rank`, `core`.
    StepInputs,
    /// `hidden = embedding[token] * scale`.
    Embedding {
        scale: f32,
    },
    /// Load a layer's small tensors ahead of their use: its `columns` of `constants`, the router matrix,
    /// and the scales and open block of its cache.
    LayerInputs {
        columns: Columns,
        router: u32,
        cache: Cache,
    },
    /// The same for the head: the final norm's gain and the first chunks of the vocabulary.
    HeadInputs {
        columns: Columns,
    },
    /// `out = rmsnorm(hidden) * gain`.
    Norm {
        reader: Reader,
    },
    /// `out = (x . weight) * scale`.
    Linear {
        x: String,
        weight: Tiles,
        scale: Columns,
        out: String,
    },
    /// `out = act(x . gate * s) * (x . up * s)`; `weight` and `scale` hold gate then up.
    GatedLinear {
        x: String,
        weight: Tiles,
        scale: Columns,
        act: String,
        out: String,
    },
    /// Norm and rotate the query heads and the key head of `qkv`, and norm its value head.
    NormRopeSliding {
        q_gain: Columns,
        k_gain: Columns,
    },
    /// The same where a key-value head spans the four cores of a half: they also exchange their tiles.
    NormRopeGlobal {
        q_gain: Columns,
        k_gain: Columns,
    },
    /// Attend over a ring of sealed FP8 blocks, the open block and the token itself.
    AttentionSliding {
        slot: u32,
        out: String,
    },
    /// Attend over this core's sealed blocks and the open block, then sum over the half.
    AttentionGlobal {
        slot: u32,
        out: String,
    },
    /// Write this token's keys and values.
    AppendSliding {
        slot: u32,
    },
    AppendGlobal {
        slot: u32,
    },
    /// Sum `x` over all cores.
    Exchange {
        x: String,
        out: String,
    },
    /// `hidden += rmsnorm(x) * post_gain`, then each reader's `rmsnorm(hidden) * gain`.
    NormResidualNorm {
        x: String,
        post_gain: Columns,
        readers: Vec<Reader>,
    },
    /// Score the experts, keep the best `2 x routed`, and start loading those this core runs.
    Router {
        x: String,
        layer: u32,
        expert_scale: Columns,
    },
    /// This core's routed experts, each on its HBM stack's share of the hidden features, added to `out`.
    Experts {
        x: String,
        act: String,
        out: String,
    },
    /// `out = rmsnorm(a) * a_gain + rmsnorm(b) * b_gain`.
    NormPairAdd {
        a: String,
        a_gain: Columns,
        b: String,
        b_gain: Columns,
        out: String,
    },
    /// `hidden = (hidden + rmsnorm(x) * post_gain) * scale`, then the reader's norm of it.
    NormResidualScaleNorm {
        x: String,
        post_gain: Columns,
        scale: Columns,
        reader: Reader,
    },
    /// The best eight ids of each chunk of this core's share of the vocabulary.
    Head {
        x: String,
    },
    /// The best id over all cores, for the host and for the next step.
    NextToken,
    /// Quantize a full open block of keys and zero the scale of the block the ring opens next.
    SealSliding {
        slot: u32,
    },
    /// Quantize a full open block of keys and values.
    SealGlobal {
        slot: u32,
    },
}

/// The cache of a layer, by its index among the layers of its kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cache {
    Sliding(u32),
    Global(u32),
}

impl StepPlan {
    pub fn arg(&self, name: &str) -> Option<&Arg> {
        self.args.iter().find(|a| a.name == name)
    }
}
