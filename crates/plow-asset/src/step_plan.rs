//! Trainium step plan: a whole program of one chip as the ordered list of its fused ops. `devgen` decides
//! the list, every shape and every checkpoint weight behind it; `runtime/aws/step_program.py` spells each
//! op in NKI and compiles one NEFF. All cores run it, each on its own slices of the tensors. A step too
//! long for one NEFF is several plans that hand their values on in HBM.

use hwspec::aws::isa::Dtype;
use serde::{Deserialize, Serialize};

use crate::tile_program::dtype_name;

pub const VERSION: u32 = 6;

fn one() -> u32 {
    1
}

fn is_one(block: &u32) -> bool {
    *block == 1
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepPlan {
    pub version: u32,
    pub name: String,
    /// `IsaLevel::arch_flag()`.
    pub target: String,
    pub cores: u32,
    /// Sequences the step runs. In a prefill, blocks of them.
    pub rows: u32,
    /// Positions of each: 1 unless it says so, in a prefill 128.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub block: u32,
    /// A prefill whose block `b` belongs to core `b % cores`: a core has the hidden values of its own blocks, and
    /// multiplies them by whole matrices. Only the heads and the experts are split over the cores as in every other
    /// program, and all cores exchange their rows around them. Then [`Tiles`] are those of `dense_by_row`, one copy
    /// for an HBM stack in the order of use, `[loads, 128, load_tiles x 128]`, and the scales behind them are
    /// [`Columns`] of `scales_by_row`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub by_row: bool,
    /// Positions the caches hold per row.
    pub context: u32,
    /// The compiler schedules a longer program badly; `step_program.py` refuses to build one.
    pub max_instructions: u32,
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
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
    /// Rows that attend over their sliding caches together.
    pub group: u32,
    /// Sequences the caches hold, and of those the ones that lie together in the sliding caches.
    pub slots: u32,
    pub slot_group: u32,
    /// Rows whose open global block a core attends over, from the row `rank` names.
    pub open_rows: u32,
    /// Hidden tiles of the dense MLP.
    pub mlp: u32,
    pub experts: u32,
    /// Of a row's best experts, those a core runs in a one-row step.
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
    /// The feature tiles in groups of so many: what reads `out` starts after the first. Empty: all at once.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub split: Vec<u32>,
}

/// Columns of `rank` before the places of the core's routed experts: its first column in the half's
/// exchanged queries, the same in its key tiles, and its first open row.
pub const RANK_COLUMNS: u32 = 3;

/// Elements of a cache that one sequence owns in each of `count` partitions: `width` of them from element
/// `at`, `step` apart, and moved by as many rows of the tensor as column `row` of `store_row` says.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Span {
    pub tensor: String,
    pub at: u32,
    pub step: u32,
    pub row: u32,
}

/// An op on named SBUF values, `[128, tiles, rows]` unless said otherwise. A prefill has `rows x block` rows:
/// each core norms, routes and sums its own share of them, and multiplies all. `Gather` and `Scatter` lead from
/// one to the other. With [`StepPlan::by_row`] it multiplies its own share too; the exchanges around attention and the
/// experts belong to those ops. `hidden` is the residual stream; `branches` holds the dense MLP's output, then the
/// experts'.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    /// Load what the host wrote for these positions, `position` and `cache_row`, and `rank`.
    /// `by_slot`: the rows are fewer than the slots, and the caches of each are where the host says.
    StepInputs {
        by_slot: bool,
    },
    /// Values of the stage before, and for the one after.
    Receive {
        values: Vec<String>,
    },
    Send {
        values: Vec<String>,
    },
    /// `hidden = embedding[token] * scale`.
    Embedding {
        scale: f32,
    },
    /// Load a layer's small tensors ahead of their use: its `columns` of `constants`, the router matrix,
    /// the scales of its cache, where `open` its open block, and where `expert_scales` those of all its
    /// experts, as `[expert, feature]` tiles to pick from by a product.
    LayerInputs {
        columns: Columns,
        router: u32,
        cache: Cache,
        open: bool,
        expert_scales: bool,
    },
    /// The constants of the norm that ends a stage.
    NormInputs {
        columns: Columns,
    },
    /// `core` and the first chunks of the vocabulary, and the same constants if the norm is in this stage.
    HeadInputs {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        columns: Option<Columns>,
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
    /// `out = act(x . gate * s) * (x . up * s)`; `weight` and `scale` hold gate then up. With
    /// [`StepPlan::by_row`] they hold the two in turns, an output tile of each.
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
    /// Each row's weight of every expert: zero below its best eight.
    Router {
        x: String,
        expert_scale: Columns,
    },
    /// Start loading the routed experts this core runs, by run-time ids. One row only.
    FetchExperts {
        experts: LayerExperts,
    },
    /// Those experts, each on its HBM stack's share of the hidden features, added to `out`.
    RoutedExperts {
        x: String,
        act: String,
        out: String,
    },
    /// List the distinct experts all rows chose and start the loads of this core's: it has `slots` for
    /// them, every second of its stack's. `ahead` pairs of slots load ahead of the compute. A batch that
    /// needs more than every slot of a stack gets a wrong result, and `NextToken` returns how many.
    ListExperts {
        experts: LayerExperts,
        slots: u32,
        ahead: u32,
    },
    /// Those experts, each on its HBM stack's share of the hidden features, added to `out`.
    ListedExperts {
        x: String,
        act: String,
        out: String,
    },
    /// `out = rmsnorm(a) * a_gain + rmsnorm(b) * b_gain` of the two halves of `x`.
    NormPairAdd {
        x: String,
        a_gain: Columns,
        b_gain: Columns,
        out: String,
    },
    /// `hidden = (hidden + rmsnorm(x) * post_gain) * scale`, then the reader's norm of it. `rms_scale` and
    /// `rms_bias` are one over the features of `x`, and `eps`, each over `scale^2`.
    NormResidualScaleNorm {
        x: String,
        post_gain: Columns,
        rms_scale: Columns,
        rms_bias: Columns,
        scale: Columns,
        reader: Reader,
    },
    /// The best eight ids of each chunk of this core's share of the vocabulary.
    Head {
        x: String,
    },
    /// An id per row over all cores, for the host and for the next step, by the row's draw
    /// (`neuron_packet::Kind::Draw`) from the softmax of `softcap * tanh(score / softcap)`. `counted`: after
    /// them the host gets the most experts that a layer and a core of this step needed. A row whose values
    /// are NaN gives the host `nan` instead.
    NextToken {
        softcap: f32,
        top_k: u32,
        counted: bool,
        nan: u32,
        /// A draw gives each of level scores its turn, the lower id first. The most likely token is always the
        /// lowest id of those level with it.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        ordered: bool,
    },
    /// Store `x` in `final` for a test that scores it. Changes nothing else.
    KeepHidden {
        x: String,
    },
    /// Quantize a sequence's full open block of keys and zero the scale of the block the ring opens next.
    SealSliding {
        slot: u32,
    },
    /// Quantize a sequence's full open block of keys and values.
    SealGlobal {
        slot: u32,
    },
    /// Forget the sealed global blocks of a sequence from a position on: `keep` has a factor and a new
    /// `ln(value scale)` per block.
    Truncate {
        slot: u32,
    },
    /// Load what the host wrote for the blocks of a run, and the tables of `PlanPieces`. `tile_index` says where
    /// each block reads and writes; writes of an unused one go past the end.
    TileInputs {},
    /// `Embedding` of this core's rows of `tokens`.
    EmbedTiles {
        scale: f32,
    },
    /// This core's rows of `values` become all rows of them. `parts`: in as many exchanges, by features.
    Gather {
        values: Vec<String>,
        parts: u32,
        /// `Reader::split`, for the copy that puts the rows of a single value side by side.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        split: Vec<u32>,
    },
    /// Put every core's rows of `x` into HBM for its `Scatter`, and free it.
    SendParts {
        x: String,
    },
    /// Sum all rows of `x` over the cores; each keeps its own. `groups`: in as many exchanges, by rows, so
    /// that the first leave while later ones are computed.
    Scatter {
        x: String,
        out: String,
        groups: u32,
    },
    /// Each block attends over its sequence's ring of sealed blocks, then over the earlier blocks of its
    /// sequence in this run and itself.
    AttendTilesSliding {
        slot: u32,
        out: String,
    },
    /// The same over the first `blocks` blocks that this core holds of a sequence, then sum over the half.
    AttendTilesGlobal {
        slot: u32,
        blocks: u32,
        out: String,
    },
    /// Quantize the blocks' keys and values and write them, open blocks unquantized too.
    KeepTilesSliding {
        slot: u32,
    },
    KeepTilesGlobal {
        slot: u32,
    },
    /// A power of two per row of `x` that keeps it inside FP8, and in `out` one over it.
    ScaleRows {
        x: String,
        out: String,
    },
    /// `Router`, but of level experts exactly as many as fit into eight, and none for a row behind the last
    /// token of its block.
    RouteTiles {
        x: String,
        expert_scale: Columns,
        out: String,
    },
    /// `out = x / from * to`: another reader's norm of the same residual stream.
    Regain {
        x: String,
        from: Columns,
        to: Columns,
        out: String,
    },
    /// Keys and values of head after head: each its key tiles, then its value tiles. Where a key-value head spans a
    /// half, one matrix gives both.
    KeysValues {
        x: String,
        weight: Tiles,
        scale: Columns,
        k_gain: Columns,
    },
    /// The cores' query heads, in rounds of one or of a part of one for each core.
    Queries {
        x: String,
        weight: Tiles,
        scale: Columns,
        q_gain: Columns,
    },
    /// Cut each expert's rows into pieces of 64 and deal them to `passes` passes in `lanes` lanes. The next
    /// piece of an expert comes behind the one before in its lane and needs no load. Rows without a place are
    /// counted in `refused`, per block. The experts read `x / row_scale` in FP8.
    PlanPieces {
        x: String,
        routing: String,
        row_scale: String,
        passes: u32,
        lanes: u32,
    },
    /// The same for a run that holds every routing: the rows of an expert are cut into pieces of 128, and a last one
    /// of at most 64. A core has `singles` turns for one piece each, then `pairs` of turns for two of the short ones.
    /// With `passes` a core has that many instead, each of them one piece of a whole expert, and a run can refuse rows.
    PlanTurns {
        x: String,
        routing: String,
        row_scale: String,
        singles: u32,
        pairs: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        passes: Option<u32>,
        lanes: u32,
    },
    ExpertTurns {
        experts: LayerExperts,
        act: String,
    },
    /// Those experts on those rows. `skip_empty`: a pass without rows does not run.
    ExpertPieces {
        experts: LayerExperts,
        passes: u32,
        lanes: u32,
        skip_empty: bool,
        act: String,
    },
    /// Add up what those experts gave each row, and put every core's rows into HBM for the `Scatter` of `out`, a
    /// block at a time.
    AddPieces {
        out: String,
    },
    /// Give the host the rows that all layers refused, per block.
    CountRefused {},
    /// The last row of each block that ends a prompt, on every core.
    LastRows {
        x: String,
        out: String,
    },
    /// Copy a part of a sequence between its caches and a copy beside them.
    CopySlot {
        from: Span,
        to: Span,
        count: u32,
        width: u32,
    },
}

/// Where a layer's experts start: in `experts_in_{tensor}` and `experts_out_{tensor}`, and among the
/// model's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerExperts {
    pub tensor: u32,
    pub at: u32,
    pub of_model: u32,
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
