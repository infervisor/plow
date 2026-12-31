//! Backend-neutral lowering for recurrent neural network transducer heads.

use packet::dev::DevOp;
use packet::devbuild::{Builder, Model, TensorDecl};
use packet::typed_abi::{
    speech_dwconv_upgrade_weight_to_f32, speech_gather_upgrade_f16_table_to_f32,
    speech_rnnt_decode_state_u32s, SpeechArgmaxArgs, SpeechBroadcastAddArgs, SpeechCopyColsArgs,
    SpeechDenseGemmArgs, SpeechDenseGemmView, SpeechEmbedF16Args, SpeechGatherRowsArgs,
    SpeechLstmCellArgs, SpeechQ8GemmArgs, SpeechQ8GemmView, SpeechReluArgs,
    SpeechRnntDecodeAdvanceArgs, SpeechRnntJointArgmaxPartArgs, SpeechRnntJointArgmaxPartView,
    SpeechRnntJointArgmaxReduceArgs, SpeechScaledAddArgs, SpeechStreamTailArgs,
};
use std::collections::BTreeMap;

use crate::asr::frontend::LogMelSpec;
use crate::pipeline::PacketPrefix;

#[derive(Clone, Copy)]
pub struct LinearWeights<'a> {
    pub weight: &'a str,
    pub bias: &'a str,
}

#[derive(Clone, Copy)]
pub struct LstmWeights<'a> {
    pub input: LinearWeights<'a>,
    pub recurrent: LinearWeights<'a>,
}

pub struct RnntWeights<'a> {
    pub prompt_in: LinearWeights<'a>,
    pub prompt_out: LinearWeights<'a>,
    pub encoder: LinearWeights<'a>,
    pub embedding: &'a str,
    pub lstm: &'a [LstmWeights<'a>],
    pub predictor: LinearWeights<'a>,
    pub output: LinearWeights<'a>,
}

#[derive(Clone, Copy)]
pub struct RnntSpec {
    pub frames: u32,
    pub encoder_width: u32,
    /// 0: no language prompt (the encoder output feeds the joint projection directly).
    pub prompt_count: u32,
    pub prompt_width: u32,
    /// Token logits, blank included.
    pub vocabulary: u32,
    /// TDT duration logits after the token logits (0 = plain RNNT).
    pub durations: u32,
    pub predictor_width: u32,
    pub joint_width: u32,
    pub joint_batch: u32,
}

struct EmbeddedLogMelFrontend {
    spec: LogMelSpec,
    tensor: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RnntJointPrograms {
    pub frames: u32,
    pub banks: [usize; 2],
}

pub struct RnntPackets {
    pub model: Model,
    pub encoder_programs: Vec<usize>,
    pub predictor_programs: [usize; 2],
    pub joint_programs: Vec<RnntJointPrograms>,
    spec: RnntSpec,
    input: u32,
    input_shape: Vec<u64>,
    host_prompt: bool,
    compiled_prompt_index: Option<u32>,
    frontend: Option<EmbeddedLogMelFrontend>,
    encoder_buckets: BTreeMap<u32, Vec<usize>>,
    stream: Option<StreamPrograms>,
    chunk: Option<ChunkPrograms>,
    upload: Option<ChunkPrograms>,
    batched: Option<BatchedDecode>,
    packed_upload: Option<PackedUpload>,
    /// Frames each TDT duration logit advances (`spec.durations` values).
    tdt_durations: Vec<u32>,
    /// Vocabulary, detokenizer and language (ASR contract 1); required by plowrt.
    output: Option<plow_asset::speech_contract::TokenOutput>,
    /// Canonical served model name embedded as `pipeline.strings["served_name"]`.
    served_name: Option<String>,
}

/// `index` selects a compiled prompt; an unprompted packet (`count == 0`) takes index 0.
fn prompt_valid(count: u32, index: u32) -> bool {
    index < count || (count == 0 && index == 0)
}

/// Geometry of a cache-aware encoder stream (see `conformer::append_stream_step`).
#[derive(Clone, Copy, Debug)]
pub struct StreamGeometry {
    /// New encoder frames per step (whole attention chunks).
    pub rows: u32,
    /// Attention left context in encoder frames.
    pub left_rows: u32,
    /// Input frames (mel) the first step reads; it keeps output rows `0..rows`.
    pub first_input_frames: u32,
    /// Input frames each later step reads: `history` frames already seen, then new ones.
    pub step_input_frames: u32,
    pub history_input_frames: u32,
    /// Output row of the later steps' subsampling where the new rows start.
    pub step_keep_row0: u32,
}

struct StreamPrograms {
    geometry: StreamGeometry,
    init: usize,
    first: Vec<usize>,
    step: Vec<usize>,
    input: String,
}

/// Geometry of a batched cache-aware stream (see [`RnntPackets::add_chunk_stream`]).
#[derive(Clone, Copy, Debug)]
pub struct ChunkGeometry {
    /// New encoder frames per stream per step (whole attention chunks).
    pub rows: u32,
    /// Attention left context in encoder frames.
    pub left_rows: u32,
    /// Cache-table rows: one per stream, the last a scratch row for padding items.
    pub slots: u32,
    /// Mel frames of a stream's first window (it keeps subsampled rows `0..rows`) and of its
    /// later windows, whose leading `history` frames repeat the previous window's.
    pub first_input_frames: u32,
    pub step_input_frames: u32,
    pub history_input_frames: u32,
    /// Subsampled row of a later window where its new rows start.
    pub step_keep_row0: u32,
    /// First `act.rnnt.batch.encoder` row of the steps' joint rows, and the batched decode's
    /// predictor slot for stream slot 0 (the slots below serve offline recordings).
    pub encoder_row0: u32,
    pub predictor_slot0: u32,
}

/// The programs of one batched stream width: `items` streams per launch.
pub struct ChunkRung {
    pub items: u32,
    /// Subsampling of `items` first windows and of `items` later windows
    /// (`asr_subsampling::lower_items`).
    pub first: crate::asr_subsampling::SubsamplingPackets,
    pub next: crate::asr_subsampling::SubsamplingPackets,
    /// The encoder layers over the `items` streams (`conformer::append_chunk_step` with
    /// [`CHUNK_INPUTS`]).
    pub step: PacketPrefix,
}

struct ChunkPrograms {
    geometry: ChunkGeometry,
    init: usize,
    /// (items, first-window, later-window and step program sequences), ascending.
    rungs: Vec<(u32, [Vec<usize>; 3])>,
}

const CHUNK_JOINT: &str = "act.chunk.joint";

/// Names of a batched stream step's per-step inputs.
pub const CHUNK_INPUTS: crate::conformer::ChunkInputs<'static> = crate::conformer::ChunkInputs {
    staging: "act.chunk.staging",
    index: "in.chunk.index",
    slot: "in.chunk.slot",
    pos: "in.chunk.pos",
    key_start: "in.chunk.key_start",
    shift: "in.chunk.shift",
    position: crate::conformer::STREAM_POSITION,
};

/// The upload geometry's: its own window inputs, row tables and positions; the staging table and
/// activations are the live streams' (their launches never overlap).
pub const UPLOAD_INPUTS: crate::conformer::ChunkInputs<'static> = crate::conformer::ChunkInputs {
    staging: "act.chunk.staging",
    index: "in.upload.index",
    slot: "in.upload.slot",
    pos: "in.upload.pos",
    key_start: "in.upload.key_start",
    shift: "in.upload.shift",
    position: "act.upload.position",
};

/// A batched stream geometry: the live streams' (`chunk.*` roles) or the uploads' (`upload.*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkKind {
    Live,
    Upload,
}

impl ChunkKind {
    fn role(self) -> &'static str {
        match self {
            Self::Live => "chunk",
            Self::Upload => "upload",
        }
    }

    pub fn inputs(self) -> crate::conformer::ChunkInputs<'static> {
        match self {
            Self::Live => CHUNK_INPUTS,
            Self::Upload => UPLOAD_INPUTS,
        }
    }

    /// The first and later mel windows.
    fn windows(self) -> [&'static str; 2] {
        match self {
            Self::Live => ["in.chunk.first", "in.chunk.next"],
            Self::Upload => ["in.upload.first", "in.upload.next"],
        }
    }
}

/// `Q8GemmF32` path `i7`: tiles at any row count.
const Q8_TILES: u32 = 2;

/// Every non-Ada (legacy non-planar/non-FP8/non-BF16) `Q8GemmF32` of `programs` takes `path`.
fn pin_q8(model: &mut Model, programs: &[usize], path: u32) {
    let ada_w_mask = packet::dev::SPEECH_GEMM_PATH_Q8_PLANAR
        | packet::dev::SPEECH_GEMM_PATH_FP8_ROW
        | packet::dev::SPEECH_GEMM_PATH_BF16
        | packet::dev::SPEECH_GEMM_PATH_F32;
    for &program in programs {
        for inst in &mut model.progs[program].insts {
            if let Some(view) = SpeechQ8GemmView::from_inst(inst) {
                if (view.path & ada_w_mask) == 0 {
                    SpeechQ8GemmView::set_path(inst, path);
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdaPrecision {
    PlanarQ8,
    Fp8Row,
    Bf16,
    Fp32,
}

/// Ada (`sm_89`) whole-model post-pass (Planar Q8_0).
pub fn optimize_for_ada(model: &mut Model) -> BTreeMap<String, (u32, u32)> {
    optimize_for_ada_inner(model, AdaPrecision::PlanarQ8)
}

/// Ada (`sm_89`) whole-model post-pass (Row-wise FP8 E4M3 weights + Per-Row/Block-128 FP8 activations).
pub fn optimize_for_ada_fp8(model: &mut Model) -> BTreeMap<String, (u32, u32)> {
    optimize_for_ada_inner(model, AdaPrecision::Fp8Row)
}

/// Ada (`sm_89`) whole-model post-pass (Native BF16 weights + BF16 activations).
pub fn optimize_for_ada_bf16(model: &mut Model) -> BTreeMap<String, (u32, u32)> {
    optimize_for_ada_inner(model, AdaPrecision::Bf16)
}

/// Ada (`sm_89`) whole-model post-pass (Full-precision IEEE FP32 weights + FP32 activations).
pub fn optimize_for_ada_f32(model: &mut Model) -> BTreeMap<String, (u32, u32)> {
    optimize_for_ada_inner(model, AdaPrecision::Fp32)
}

fn optimize_for_ada_inner(model: &mut Model, prec: AdaPrecision) -> BTreeMap<String, (u32, u32)> {
    let n_cu = model.n_cu;
    let max_blk = u16::try_from(n_cu).unwrap_or(u16::MAX).max(1);
    let mut q8_weights: BTreeMap<String, (u32, u32)> = BTreeMap::new();
    let keep_act_mask = if prec == AdaPrecision::Fp32 {
        packet::dev::SPEECH_GEMM_PATH_DYN_M
    } else {
        packet::dev::SPEECH_GEMM_PATH_ACT_IN
            | packet::dev::SPEECH_GEMM_PATH_ACT_OUT
            | packet::dev::SPEECH_GEMM_PATH_FP8_ROW_IN
            | packet::dev::SPEECH_GEMM_PATH_Q8_ROW_IN
            | packet::dev::SPEECH_GEMM_PATH_DYN_M
            | packet::dev::SPEECH_GEMM_PATH_OUT_F16
    };
    let w_flag = match prec {
        AdaPrecision::PlanarQ8 => packet::dev::SPEECH_GEMM_PATH_Q8_PLANAR,
        AdaPrecision::Fp8Row => packet::dev::SPEECH_GEMM_PATH_FP8_ROW,
        AdaPrecision::Bf16 => packet::dev::SPEECH_GEMM_PATH_BF16,
        AdaPrecision::Fp32 => packet::dev::SPEECH_GEMM_PATH_F32,
    };
    let weight_bytes = |n: u64, k: u64, name: &str| -> u64 {
        match prec {
            AdaPrecision::PlanarQ8 => {
                assert_eq!(k % 32, 0, "Ada Q8_0 requires K % 32 == 0 for {name}");
                n * (k / 32) * 34
            }
            AdaPrecision::Fp8Row => {
                assert_eq!(k % 128, 0, "Ada FP8 requires K % 128 == 0 for {name}");
                ((n * k + 15) & !15) + n * 4
            }
            AdaPrecision::Bf16 => {
                assert_eq!(k % 64, 0, "Ada BF16 requires K % 64 == 0 for {name}");
                n * k * 2
            }
            AdaPrecision::Fp32 => {
                assert_eq!(k % 32, 0, "Ada FP32 requires K % 32 == 0 for {name}");
                n * k * 4
            }
        }
    };
    for prog in &mut model.progs {
        for inst in &mut prog.insts {
            if let Some(view) = SpeechQ8GemmView::from_inst(inst) {
                let w_id = view.weight as usize;
                if let Some(t) = model.tensors.get_mut(w_id) {
                    SpeechQ8GemmView::set_path(inst, w_flag | (view.path & keep_act_mask));
                    t.bytes = weight_bytes(u64::from(view.n), u64::from(view.k), &t.name);
                    let prev = q8_weights.insert(t.name.clone(), (view.n, view.k));
                    if let Some(prev) = prev {
                        assert_eq!(
                            prev,
                            (view.n, view.k),
                            "weight shape mismatch for {}",
                            t.name
                        );
                    }
                }
            } else if let Some(view) = SpeechRnntJointArgmaxPartView::from_inst(inst) {
                let w_id = view.weight as usize;
                if let Some(t) = model.tensors.get_mut(w_id) {
                    t.bytes =
                        weight_bytes(u64::from(view.vocab), u64::from(view.joint_width), &t.name);
                    let prev = q8_weights.insert(t.name.clone(), (view.vocab, view.joint_width));
                    if let Some(prev) = prev {
                        assert_eq!(
                            prev,
                            (view.vocab, view.joint_width),
                            "joint weight shape mismatch for {}",
                            t.name
                        );
                    }
                }
            } else if prec == AdaPrecision::Fp32 {
                if let Some(view) = SpeechDenseGemmView::from_inst(inst) {
                    if view.flags == 0
                        && view.wstride == 0
                        && view.activation == 0
                        && view.k % 32 == 0
                    {
                        if let Some(t) = model.tensors.get_mut(view.weight as usize) {
                            SpeechQ8GemmArgs {
                                out: view.out,
                                x: view.x,
                                weight: view.weight,
                                bias: view.bias,
                                residual: None,
                                dyn_state: None,
                                m: view.m,
                                n: view.n,
                                k: view.k,
                                activation: 0,
                                a_row0: 0,
                                weight_stride: 0,
                                column_offset: 0,
                                path: w_flag,
                            }
                            .apply(inst);
                            t.bytes = weight_bytes(u64::from(view.n), u64::from(view.k), &t.name);
                            let prev = q8_weights.insert(t.name.clone(), (view.n, view.k));
                            if let Some(prev) = prev {
                                assert_eq!(
                                    prev,
                                    (view.n, view.k),
                                    "weight shape mismatch for {}",
                                    t.name
                                );
                            }
                        }
                    }
                } else if let Some((w_id, channels, kernel)) =
                    speech_dwconv_upgrade_weight_to_f32(inst)
                {
                    if let Some(t) = model.tensors.get_mut(w_id as usize) {
                        t.bytes = u64::from(channels) * u64::from(kernel) * 4;
                    }
                } else if let Some((tbl_id, rows, width)) =
                    speech_gather_upgrade_f16_table_to_f32(inst)
                {
                    if let Some(t) = model.tensors.get_mut(tbl_id as usize) {
                        t.bytes = u64::from(rows) * u64::from(width) * 4;
                    }
                } else if let Some((tbl_id, vocab, width)) =
                    SpeechEmbedF16Args::upgrade_to_f32_table(inst)
                {
                    if let Some(t) = model.tensors.get_mut(tbl_id as usize) {
                        t.bytes = u64::from(vocab) * u64::from(width) * 4;
                    }
                }
            } else if prec == AdaPrecision::Bf16 {
                if let Some(view) = SpeechDenseGemmView::from_inst(inst) {
                    if view.flags == 0 {
                        let stored_k = if view.wstride != 0 {
                            view.wstride
                        } else {
                            view.k
                        };
                        if view.wstride == 0 && view.activation == 0 && view.k % 64 == 0 {
                            if let Some(t) = model.tensors.get_mut(view.weight as usize) {
                                SpeechQ8GemmArgs {
                                    out: view.out,
                                    x: view.x,
                                    weight: view.weight,
                                    bias: view.bias,
                                    residual: None,
                                    dyn_state: None,
                                    m: view.m,
                                    n: view.n,
                                    k: view.k,
                                    activation: 0,
                                    a_row0: 0,
                                    weight_stride: 0,
                                    column_offset: 0,
                                    path: w_flag,
                                }
                                .apply(inst);
                                t.bytes =
                                    weight_bytes(u64::from(view.n), u64::from(view.k), &t.name);
                                let prev = q8_weights.insert(t.name.clone(), (view.n, view.k));
                                if let Some(prev) = prev {
                                    assert_eq!(
                                        prev,
                                        (view.n, view.k),
                                        "weight shape mismatch for {}",
                                        t.name
                                    );
                                }
                            }
                        } else if view.wstride != 0 && stored_k % 64 == 0 && view.k % 8 == 0 {
                            if let Some(t) = model.tensors.get_mut(view.weight as usize) {
                                // Native BF16 weight (4) + Tensor Core GEMM (8), preserving implicit one-hot + ReLU.
                                SpeechDenseGemmView::set_flags(inst, 4 | 8);
                                t.bytes =
                                    weight_bytes(u64::from(view.n), u64::from(stored_k), &t.name);
                                let prev = q8_weights.insert(t.name.clone(), (view.n, stored_k));
                                if let Some(prev) = prev {
                                    assert_eq!(
                                        prev,
                                        (view.n, stored_k),
                                        "weight shape mismatch for {}",
                                        t.name
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        // Cap blocks <= n_cu if any instruction exceeds n_cu (only valid on non-fine, non-hier programs).
        if prog.hier_base == 0 && prog.insts.iter().any(|i| i.blocks > max_blk) {
            let mut new_blocks = Vec::with_capacity(prog.insts.len());
            let mut counter_thresh: BTreeMap<u32, u32> = BTreeMap::new();
            for inst in &mut prog.insts {
                let nb = inst.blocks.min(max_blk).max(1);
                inst.blocks = nb;
                new_blocks.push(u32::from(nb));
                let s0 = inst.succ_ofs as usize;
                let s1 = s0 + inst.succ_len as usize;
                for &cid in &prog.succs[s0..s1] {
                    counter_thresh.insert(cid, u32::from(nb));
                }
            }
            for w in &mut prog.waits {
                if let Some(&t) = counter_thresh.get(&w.id) {
                    w.threshold = t;
                }
            }
            let mut new_stream = Vec::with_capacity(prog.stream.len());
            let mut new_ofs = Vec::with_capacity(prog.stream_ofs.len());
            let mut new_len = Vec::with_capacity(prog.stream_len.len());
            for cu in 0..prog.stream_ofs.len() {
                let o0 = prog.stream_ofs[cu] as usize;
                let o1 = o0 + prog.stream_len[cu] as usize;
                let start = new_stream.len() as u32;
                for &ent in &prog.stream[o0..o1] {
                    assert_eq!(
                        ent.flags & packet::dev::SE_FINE,
                        0,
                        "fine edges unsupported in cap_blocks"
                    );
                    if ent.slice < new_blocks[ent.inst as usize] {
                        new_stream.push(ent);
                    }
                }
                new_ofs.push(start);
                new_len.push(new_stream.len() as u32 - start);
            }
            prog.stream = new_stream;
            prog.stream_ofs = new_ofs;
            prog.stream_len = new_len;

            if !prog.gq_stream.is_empty() && prog.gq_seg_ofs.len() >= 2 {
                let n_seg = prog.gq_seg_ofs.len() - 1;
                let mut new_gq = Vec::with_capacity(prog.gq_stream.len());
                let mut new_seg_ofs = Vec::with_capacity(prog.gq_seg_ofs.len());
                for s in 0..n_seg {
                    new_seg_ofs.push(new_gq.len() as u32);
                    let o0 = prog.gq_seg_ofs[s] as usize;
                    let o1 = prog.gq_seg_ofs[s + 1] as usize;
                    for &ent in &prog.gq_stream[o0..o1] {
                        if ent.slice < new_blocks[ent.inst as usize] {
                            new_gq.push(ent);
                        }
                    }
                }
                new_seg_ofs.push(new_gq.len() as u32);
                prog.gq_stream = new_gq;
                prog.gq_seg_ofs = new_seg_ofs;
            }
        }
    }
    q8_weights
}

fn rename(model: &mut Model, from: &str, to: &str) -> Result<(), String> {
    model
        .tensors
        .iter_mut()
        .find(|t| t.name == from)
        .map(|t| t.name = to.into())
        .ok_or_else(|| format!("tensor {from} is missing"))
}

/// Greedy decode of many recordings per launch (see [`RnntPackets::add_batched_decode`]).
struct BatchedDecode {
    geometry: BatchGeometry,
    /// (recordings, program), ascending.
    predict: Vec<(u32, usize)>,
    /// (joint rows, program), ascending.
    joint: Vec<(u32, usize)>,
    /// Device-resident multi-step decode loop programs: (recordings, window_w, program), ascending.
    decode_loop: Vec<(u32, u32, usize)>,
    /// Max tokens buffered per clip per decode loop launch.
    decode_loop_max_toks: u32,
}

/// Fine-grained packed variable-length offline upload programs (`packed.sub.{B}.{T}` + `packed.enc.{M}`).
struct PackedUpload {
    max_sub_mel_frames: u32,
    max_sub_out_rows: u32,
    max_rows: u32,
    /// ((batch, mel_frames), program sequence)
    sub: Vec<((u32, u32), Vec<usize>)>,
    /// (rows, program sequence), ascending.
    enc: Vec<(u32, Vec<usize>)>,
}

const PACKED_SUB_INPUT: &str = "in.packed.sub";
const PACKED_SUB_OUTPUT: &str = "act.packed.sub.out";
const PACKED_ENC_INPUT: &str = "act.chunk.x";
const PACKED_ENC_BOUNDS: &str = "in.packed.bounds";

#[derive(Clone, Copy)]
struct BatchGeometry {
    /// Predictor state rows; the last is a scratch slot for padding lanes.
    slots: u32,
    encoder_rows: u32,
    /// The largest predictor and joint launches.
    items: u32,
    rows: u32,
}

const BATCH_TOKEN: &str = "in.rnnt.batch.token";
const BATCH_STATE_INDEX: &str = "in.rnnt.batch.state_index";
const BATCH_SLOT: &str = "in.rnnt.batch.slot";
const BATCH_ONES: &str = "in.rnnt.batch.ones";
const BATCH_ROW_INDEX: &str = "in.rnnt.batch.row_index";
const BATCH_ROW_SLOT: &str = "in.rnnt.batch.row_slot";
const BATCH_IDS: &str = "act.rnnt.batch.ids";
const BATCH_ENCODER: &str = "act.rnnt.batch.encoder";
const BATCH_PREDICTOR: &str = "state.batch.rnnt.predictor";
const BATCH_DEC_STATE: &str = "state.rnnt.dec_state";
const DEC_LOOP_MAX_TOKS: u32 = 24;

/// Append `programs` of `sub` to `main`, binding `sub`'s tensors to `main`'s by name (declared
/// sizes grow to the larger; initializers must agree). Returns the new program indices.
fn graft(main: &mut Model, sub: Model, programs: &[usize]) -> Result<Vec<usize>, String> {
    if sub.n_cu != main.n_cu || !sub.gen.is_empty() {
        return Err("grafted programs need the packet's CU count and no generated tensors".into());
    }
    let mut map = Vec::with_capacity(sub.tensors.len());
    for tensor in sub.tensors {
        let index = match main.tensors.iter().position(|t| t.name == tensor.name) {
            Some(index) => {
                let base = &mut main.tensors[index];
                match (&base.init, tensor.init) {
                    (_, None) => base.bytes = base.bytes.max(tensor.bytes),
                    (Some(existing), Some(init)) if *existing == init => {}
                    (None, Some(init)) if base.bytes == tensor.bytes => base.init = Some(init),
                    _ => {
                        return Err(format!(
                            "grafted tensor {:?} has a different initialization",
                            tensor.name
                        ))
                    }
                }
                index
            }
            None => {
                main.tensors.push(tensor);
                main.tensors.len() - 1
            }
        };
        map.push(u32::try_from(index).map_err(|_| "tensor index overflows")?);
    }
    let mut progs: Vec<_> = sub.progs.into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(programs.len());
    for &p in programs {
        let mut program = progs
            .get_mut(p)
            .and_then(Option::take)
            .ok_or("grafted program is missing")?;
        for inst in &mut program.insts {
            for t in &mut inst.t {
                if *t != packet::dev::TENSOR_NONE {
                    *t = *map
                        .get(*t as usize)
                        .ok_or("grafted instruction names a missing tensor")?;
                }
            }
        }
        out.push(main.progs.len());
        main.progs.push(program);
        main.prog_t.push(
            *sub.prog_t
                .get(p)
                .ok_or("grafted program shape is missing")?,
        );
    }
    Ok(out)
}

impl RnntPackets {
    /// Add a cache-aware encoder stream: `first` and `step` are the stream encoder prefixes (mel
    /// window -> `rows` encoder frames, see `conformer::append_stream_step`), `init` the program
    /// filling their constant tensors. Each gets this packet's encoder projection, so a step leaves
    /// its rows in `act.rnnt.encoder_joint` for the ordinary joint programs.
    pub fn add_stream(
        &mut self,
        geometry: StreamGeometry,
        init: Model,
        first: PacketPrefix,
        step: PacketPrefix,
        weights: &RnntWeights<'_>,
    ) -> Result<(), String> {
        let prompt_index = self
            .compiled_prompt_index
            .ok_or("a stream needs a compiled RNNT prompt")?;
        if self.stream.is_some()
            || geometry.rows == 0
            || geometry.rows > self.spec.frames
            || first.input != step.input
            || first.model.tensors[first.input as usize].name
                != step.model.tensors[step.input as usize].name
        {
            return Err("invalid RNNT encoder stream".into());
        }
        let input = first.model.tensors[first.input as usize].name.clone();
        let spec = RnntSpec {
            frames: geometry.rows,
            ..self.spec
        };
        let mut variant = |prefix: PacketPrefix| -> Result<Vec<usize>, String> {
            let mut b = builder(prefix.model.n_cu, prefix.model.tensors.clone());
            emit_encoder(
                &mut b,
                spec,
                weights,
                EncoderInput::Existing {
                    tensor: prefix.output,
                    prompt_index,
                },
            );
            let tensors = b.tensors();
            let program = b.finish();
            let mut model = prefix.model;
            model.tensors = tensors;
            let mut programs = prefix.programs;
            programs.push(model.progs.len());
            model.progs.push(program);
            model.prog_t.push(geometry.rows);
            graft(&mut self.model, model, &programs)
        };
        let first = variant(first)?;
        let step = variant(step)?;
        let init = graft(&mut self.model, init, &[0])?[0];
        self.stream = Some(StreamPrograms {
            geometry,
            init,
            first,
            step,
            input,
        });
        Ok(())
    }

    /// Batched cache-aware stream steps. Per rung of `items` streams: `chunk.first.{items}` and
    /// `chunk.next.{items}` subsample that many first windows (`in.chunk.first`) and later windows
    /// (`in.chunk.next`) into the two halves of the staging table, and `chunk.step.{items}` runs
    /// the encoder layers over `items` streams picked from it, then the joint encoder projection
    /// into `act.rnnt.batch.encoder` from `encoder_row0`. Every Q8 GEMM takes tiles, so a stream's
    /// rows do not depend on the batch. `chunk.init` fills the positions once.
    ///
    /// [`ChunkKind::Upload`] adds a second geometry after the live one (`upload.*` roles, inputs
    /// [`UPLOAD_INPUTS`]): more rows per step in the same cache slots, encoder-table rows and
    /// predictor slots.
    pub fn add_chunk_stream(
        &mut self,
        kind: ChunkKind,
        geometry: ChunkGeometry,
        init: Model,
        rungs: Vec<ChunkRung>,
        weights: &RnntWeights<'_>,
    ) -> Result<(), String> {
        let prompt_index = self
            .compiled_prompt_index
            .ok_or("a stream needs a compiled RNNT prompt")?;
        let max_items = rungs.last().map_or(0, |rung| rung.items);
        let shares_live = |live: &ChunkPrograms| {
            let l = live.geometry;
            (l.slots, l.left_rows, l.encoder_row0, l.predictor_slot0)
                == (
                    geometry.slots,
                    geometry.left_rows,
                    geometry.encoder_row0,
                    geometry.predictor_slot0,
                )
        };
        let placed = match kind {
            ChunkKind::Live => self.chunk.is_some(),
            ChunkKind::Upload => {
                self.upload.is_some() || !self.chunk.as_ref().is_some_and(shares_live)
            }
        };
        if placed
            || rungs.first().is_none_or(|rung| rung.items == 0)
            || !rungs.windows(2).all(|pair| pair[0].items < pair[1].items)
            || geometry.rows == 0
            || geometry.slots < 2
            || geometry.step_input_frames
                != geometry.first_input_frames + geometry.history_input_frames
        {
            return Err("invalid batched RNNT stream".into());
        }
        let (rows, width, joint_width) = (
            geometry.rows,
            self.spec.encoder_width,
            self.spec.joint_width,
        );
        let staging_rows = 2 * max_items * rows;
        let names = kind.inputs();
        let [first_input, next_input] = kind.windows();
        let n_cu = self.model.n_cu;
        let mut sequences = Vec::with_capacity(rungs.len());
        for rung in rungs {
            let items = rung.items;
            // A window kind's subsampling, then its items' new rows into its half of the staging.
            let mut windows = |sub: crate::asr_subsampling::SubsamplingPackets,
                               input: &str,
                               keep_row0: u32,
                               row0: u32|
             -> Result<Vec<usize>, String> {
                let frames = sub.output_frames;
                if sub.output_width != width || keep_row0 + rows > frames {
                    return Err("batched stream windows do not cover the step rows".into());
                }
                let source = sub.output;
                let mut prefix = sub.into_prefix();
                let conv_input = prefix.model.tensors[prefix.input as usize].name.clone();
                rename(&mut prefix.model, &conv_input, input)?;
                let mut b = builder(n_cu, prefix.model.tensors.clone());
                let staging = b.tensor(
                    names.staging,
                    u64::from(staging_rows) * u64::from(width) * 4,
                );
                b.emit(DevOp::CopyColsF32, b.all(), &[], |d| {
                    SpeechCopyColsArgs {
                        out: staging,
                        x: source,
                        batches: items,
                        rows,
                        cols: width,
                        src_stride: width,
                        src_col0: keep_row0 * width,
                        dst_stride: width,
                        dst_col0: row0 * width,
                        src_batch_stride: frames * width,
                        dst_batch_stride: rows * width,
                    }
                    .apply(d);
                });
                let mut model = prefix.model;
                model.tensors = b.tensors();
                let mut sequence = prefix.programs;
                sequence.push(model.progs.len());
                model.progs.push(b.finish());
                model.prog_t.push(items * rows);
                pin_q8(&mut model, &sequence, Q8_TILES);
                graft(&mut self.model, model, &sequence)
            };
            let first = windows(rung.first, first_input, 0, 0)?;
            let next = windows(
                rung.next,
                next_input,
                geometry.step_keep_row0,
                max_items * rows,
            )?;
            let prefix = rung.step;
            if prefix.model.tensors[prefix.output as usize].bytes
                != u64::from(items * rows) * u64::from(width) * 4
            {
                return Err("batched stream step rows do not match its rung".into());
            }
            let mut b = builder(n_cu, prefix.model.tensors.clone());
            let spec = RnntSpec {
                frames: items * rows,
                ..self.spec
            };
            emit_encoder(
                &mut b,
                spec,
                weights,
                EncoderInput::Existing {
                    tensor: prefix.output,
                    prompt_index,
                },
            );
            let mut model = prefix.model;
            model.tensors = b.tensors();
            let mut sequence = prefix.programs;
            sequence.push(model.progs.len());
            model.progs.push(b.finish());
            model.prog_t.push(items * rows);
            // Off the batch-1 encoder's tensors: the runtime sizes its frames by encoder_joint.
            for (from, to) in [
                ("act.rnnt.prompt_hidden", "act.chunk.prompt_hidden"),
                ("act.rnnt.encoded", "act.chunk.encoded"),
                ("act.rnnt.encoder_joint", CHUNK_JOINT),
            ] {
                rename(&mut model, from, to)?;
            }
            // The joint rows into the batched decode's encoder table (programs run in order).
            let mut b = builder(n_cu, model.tensors.clone());
            let joint = b.tensor(CHUNK_JOINT, bytes3(items * rows, joint_width, 4));
            let table = b.tensor(
                BATCH_ENCODER,
                bytes3(geometry.encoder_row0 + max_items * rows, joint_width, 4),
            );
            b.emit(DevOp::CopyColsF32, b.all(), &[], |d| {
                SpeechCopyColsArgs {
                    out: table,
                    x: joint,
                    batches: 1,
                    rows: items * rows,
                    cols: joint_width,
                    src_stride: joint_width,
                    src_col0: 0,
                    dst_stride: joint_width,
                    dst_col0: geometry.encoder_row0 * joint_width,
                    src_batch_stride: 0,
                    dst_batch_stride: 0,
                }
                .apply(d);
            });
            model.tensors = b.tensors();
            sequence.push(model.progs.len());
            model.progs.push(b.finish());
            model.prog_t.push(items * rows);
            pin_q8(&mut model, &sequence, Q8_TILES);
            let step = graft(&mut self.model, model, &sequence)?;
            sequences.push((items, [first, next, step]));
        }
        // The per-step inputs at the widest rung, whatever the steps declared.
        let mut b = builder(n_cu, Vec::new());
        b.tensor(names.index, u64::from(max_items * rows) * 4);
        for name in [names.slot, names.pos, names.key_start, names.shift] {
            b.tensor(name, u64::from(max_items) * 4);
        }
        let inputs = Model {
            n_cu,
            target: 0,
            tensors: b.tensors(),
            progs: Vec::new(),
            prog_t: Vec::new(),
            kv_row_insts: Vec::new(),
            gen: Vec::new(),
        };
        graft(&mut self.model, inputs, &[])?;
        let init = graft(&mut self.model, init, &[0])?[0];
        let shift = rows.to_ne_bytes();
        for tensor in self
            .model
            .tensors
            .iter_mut()
            .filter(|t| t.name == names.shift)
        {
            tensor.init = Some(shift.repeat(tensor.bytes as usize / 4));
        }
        let programs = Some(ChunkPrograms {
            geometry,
            init,
            rungs: sequences,
        });
        match kind {
            ChunkKind::Live => self.chunk = programs,
            ChunkKind::Upload => self.upload = programs,
        }
        Ok(())
    }

    /// Greedy decode of many recordings per launch, the packet's last programs (after every
    /// encoder bucket and the stream):
    /// - `batch.predict.{P}`: the predictor for `P` recordings (`items` rungs), each reading and
    ///   writing its slot of `slots` predictor-state rows (the last a scratch slot for padding);
    /// - `batch.joint.{N}`: the joint for `N` (recording slot, encoder row) pairs (`rows` rungs),
    ///   the rows read from `act.rnnt.batch.encoder` (`encoder_rows` rows the host fills).
    ///
    /// Every row computes exactly as in the batch-1 predictor and joint programs.
    pub fn add_batched_decode(
        &mut self,
        weights: &RnntWeights<'_>,
        slots: u32,
        encoder_rows: u32,
        items: &[u32],
        rows: &[u32],
    ) -> Result<(), String> {
        self.add_batched_decode_inner(weights, slots, encoder_rows, items, rows, None)
    }

    /// Ada (`sm_89`) FP8 variant: replaces the 5-op batched joint + `[rows, V]` FP32 logit write
    /// with the 58-SM FP8 Tensor Core fused joint+argmax (`SpeechRnntJointArgmaxPartArgs`).
    pub fn add_batched_decode_ada_fp8(
        &mut self,
        weights: &RnntWeights<'_>,
        slots: u32,
        encoder_rows: u32,
        items: &[u32],
        rows: &[u32],
    ) -> Result<(), String> {
        self.add_batched_decode_inner(
            weights,
            slots,
            encoder_rows,
            items,
            rows,
            Some(packet::dev::SPEECH_JOINT_WEIGHT_FP8),
        )
    }

    /// Ada (`sm_89`) Tensor Core fused joint+argmax for any precision (`PlanarQ8` / `Fp8Row` / `Bf16`).
    pub fn add_batched_decode_ada(
        &mut self,
        weights: &RnntWeights<'_>,
        slots: u32,
        encoder_rows: u32,
        items: &[u32],
        rows: &[u32],
        prec: AdaPrecision,
    ) -> Result<(), String> {
        let wfmt = match prec {
            AdaPrecision::Fp8Row => packet::dev::SPEECH_JOINT_WEIGHT_FP8,
            AdaPrecision::PlanarQ8 => packet::dev::SPEECH_JOINT_WEIGHT_Q8_PLANAR,
            AdaPrecision::Bf16 => packet::dev::SPEECH_JOINT_WEIGHT_BF16,
            AdaPrecision::Fp32 => packet::dev::SPEECH_JOINT_WEIGHT_F32,
        };
        self.add_batched_decode_inner(weights, slots, encoder_rows, items, rows, Some(wfmt))
    }

    /// Ada (`sm_89`) device-resident multi-step RNNT greedy decode loops (`batch.decode.loop.{B}`):
    /// chains `K=8..16` `[dyn_predict -> dyn_joint_argmax -> rnnt_decode_advance]` rounds in one
    /// persistent GPU launch, cutting host<->GPU sync round-trips by 8-16x.
    pub fn add_batched_decode_loop_ada(
        &mut self,
        weights: &RnntWeights<'_>,
        blank_id: u32,
        max_symbols_per_frame: u32,
        prec: AdaPrecision,
    ) -> Result<(), String> {
        let batched = self
            .batched
            .as_ref()
            .ok_or("batched decode loops require add_batched_decode_ada first")?;
        if !batched.decode_loop.is_empty() || max_symbols_per_frame == 0 {
            return Err("invalid batched decode loop configuration".into());
        }
        let geometry = batched.geometry;
        let items: Vec<u32> = batched.predict.iter().map(|&(p, _)| p).collect();
        let wfmt = match prec {
            AdaPrecision::Fp8Row => packet::dev::SPEECH_JOINT_WEIGHT_FP8,
            AdaPrecision::PlanarQ8 => packet::dev::SPEECH_JOINT_WEIGHT_Q8_PLANAR,
            AdaPrecision::Bf16 => packet::dev::SPEECH_JOINT_WEIGHT_BF16,
            AdaPrecision::Fp32 => packet::dev::SPEECH_JOINT_WEIGHT_F32,
        };
        let n_cu = self.model.n_cu;
        let spec = self.spec;
        let mut tensors = std::mem::take(&mut self.model.tensors);
        let mut loops = Vec::with_capacity(items.len());
        for p in items {
            let max_w = (geometry.rows / p).max(1);
            // Speculative window tuned to joint tile geometry:
            // BF16 BM=64 joint-argmax makes 16 rows identical to 8 rows at p=1 and ~4.6x faster
            // at p=16..64, so wider windows cut blank-only rounds without saturating joint cost.
            let (target_w, steps_k) = if prec == AdaPrecision::Bf16 {
                match p {
                    1..=2 => (16, 20),
                    3..=4 => (12, 16),
                    5..=32 => (8, 14),
                    33..=64 => (6, 12),
                    _ => (4, 12),
                }
            } else if p <= 8 {
                (8, 16)
            } else {
                (4, 12)
            };
            let window_w = target_w.min(max_w);
            let mut b = builder(n_cu, std::mem::take(&mut tensors));
            emit_batched_decode_loop_ada(
                &mut b,
                spec,
                weights,
                geometry,
                p,
                window_w,
                steps_k,
                blank_id,
                max_symbols_per_frame,
                wfmt,
            );
            let program = b.finish();
            tensors = program.tensors.clone();
            self.model.progs.push(program);
            self.model.prog_t.push(p);
            loops.push((p, window_w, self.model.progs.len() - 1));
        }
        for tensor in tensors.iter_mut().filter(|t| t.name == BATCH_ONES) {
            tensor.init = Some(1u32.to_ne_bytes().repeat(tensor.bytes as usize / 4));
        }
        self.model.tensors = tensors;
        let batched = self.batched.as_mut().unwrap();
        batched.decode_loop = loops;
        batched.decode_loop_max_toks = DEC_LOOP_MAX_TOKS;
        Ok(())
    }

    fn add_batched_decode_inner(
        &mut self,
        weights: &RnntWeights<'_>,
        slots: u32,
        encoder_rows: u32,
        items: &[u32],
        rows: &[u32],
        fused_joint_ada: Option<u32>,
    ) -> Result<(), String> {
        let ascending = |rungs: &[u32]| {
            !rungs.is_empty() && rungs[0] > 0 && rungs.is_sorted() && {
                let mut unique = rungs.to_vec();
                unique.dedup();
                unique.len() == rungs.len()
            }
        };
        if self.batched.is_some()
            || self.spec.durations != 0
            || slots < 2
            || encoder_rows == 0
            || !ascending(items)
            || !ascending(rows)
        {
            return Err("invalid batched RNNT decode".into());
        }
        let geometry = BatchGeometry {
            slots,
            encoder_rows,
            items: *items.last().unwrap(),
            rows: *rows.last().unwrap(),
        };
        let n_cu = self.model.n_cu;
        let mut tensors = self.model.tensors.clone();
        let mut add = |emit: &dyn Fn(&mut Builder), shape: u32, model: &mut Model| {
            let mut b = builder(n_cu, std::mem::take(&mut tensors));
            emit(&mut b);
            let program = b.finish();
            tensors = program.tensors.clone();
            model.progs.push(program);
            model.prog_t.push(shape);
            model.progs.len() - 1
        };
        let spec = self.spec;
        let predict: Vec<_> = items
            .iter()
            .map(|&p| {
                let emit = |b: &mut Builder| {
                    if fused_joint_ada.is_some() {
                        emit_batched_predictor_ada(b, spec, weights, geometry, p, None, None);
                    } else {
                        emit_batched_predictor(b, spec, weights, geometry, p);
                    }
                };
                (p, add(&emit, p, &mut self.model))
            })
            .collect();
        let joint: Vec<_> = rows
            .iter()
            .map(|&n| {
                let emit = |b: &mut Builder| {
                    if let Some(weight_fmt) = fused_joint_ada {
                        emit_batched_joint_ada(
                            b,
                            spec,
                            weights,
                            geometry,
                            n,
                            weight_fmt,
                            None,
                            &[],
                        );
                    } else {
                        emit_batched_joint(b, spec, weights, geometry, n);
                    }
                };
                (n, add(&emit, n, &mut self.model))
            })
            .collect();
        for tensor in tensors.iter_mut().filter(|t| t.name == BATCH_ONES) {
            tensor.init = Some(1u32.to_ne_bytes().repeat(tensor.bytes as usize / 4));
        }
        self.model.tensors = tensors;
        self.batched = Some(BatchedDecode {
            geometry,
            predict,
            joint,
            decode_loop: Vec::new(),
            decode_loop_max_toks: 0,
        });
        Ok(())
    }

    /// Ada (`sm_89`) fine-grained packed variable-length offline upload programs:
    /// - `packed.sub.{B}.{T}`: fused `conv0+conv2` subsampling + FP8 `pre_encode.out` into `act.packed.sub.out`
    /// - `packed.enc.{M}`: 24L packed varlen Conformer + F32 prompt + FP8 `joint.enc` into `batch.encoder[0..M]`.
    pub fn add_packed_upload(
        &mut self,
        max_rows: u32,
        encoder_rows: u32,
        sub_rungs: Vec<(u32, u32, crate::asr_subsampling::SubsamplingPackets)>,
        enc_rungs: Vec<(u32, PacketPrefix)>,
        weights: &RnntWeights<'_>,
    ) -> Result<(), String> {
        let prompt_index = self
            .compiled_prompt_index
            .ok_or("packed upload needs a compiled RNNT prompt")?;
        if self.packed_upload.is_some()
            || max_rows == 0
            || max_rows > encoder_rows
            || sub_rungs.is_empty()
            || enc_rungs.is_empty()
        {
            return Err("invalid packed upload configuration".into());
        }
        let n_cu = self.model.n_cu;
        let mut max_sub_mel_frames = 0u32;
        let mut max_sub_out_rows = 0u32;
        let mut sub_programs = Vec::with_capacity(sub_rungs.len());
        for (batch, mel_frames, sub) in sub_rungs {
            let out_rows = batch
                .checked_mul(sub.output_frames)
                .ok_or("packed subsampling rows overflow")?;
            max_sub_mel_frames = max_sub_mel_frames.max(batch * mel_frames);
            max_sub_out_rows = max_sub_out_rows.max(out_rows);
            let mut prefix = sub.into_prefix();
            let in_name = prefix.model.tensors[prefix.input as usize].name.clone();
            let out_name = prefix.model.tensors[prefix.output as usize].name.clone();
            rename(&mut prefix.model, &in_name, PACKED_SUB_INPUT)?;
            rename(&mut prefix.model, &out_name, PACKED_SUB_OUTPUT)?;
            pin_q8(&mut prefix.model, &prefix.programs, Q8_TILES);
            let seq = graft(&mut self.model, prefix.model, &prefix.programs)?;
            sub_programs.push(((batch, mel_frames), seq));
        }
        let mut enc_programs = Vec::with_capacity(enc_rungs.len());
        for (rows, prefix) in enc_rungs {
            let mut b = builder(n_cu, prefix.model.tensors.clone());
            let spec = RnntSpec {
                frames: rows,
                ..self.spec
            };
            emit_encoder(
                &mut b,
                spec,
                weights,
                EncoderInput::Existing {
                    tensor: prefix.output,
                    prompt_index,
                },
            );
            let mut model = prefix.model;
            model.tensors = b.tensors();
            let mut seq = prefix.programs;
            seq.push(model.progs.len());
            model.progs.push(b.finish());
            model.prog_t.push(rows);
            for (from, to) in [
                ("act.rnnt.prompt_hidden", "act.chunk.prompt_hidden"),
                ("act.rnnt.encoded", "act.chunk.encoded"),
                ("act.rnnt.encoder_joint", BATCH_ENCODER),
            ] {
                rename(&mut model, from, to)?;
            }
            pin_q8(&mut model, &seq, Q8_TILES);
            let grafted = graft(&mut self.model, model, &seq)?;
            enc_programs.push((rows, grafted));
        }
        enc_programs.sort_by_key(|(r, _)| *r);
        self.packed_upload = Some(PackedUpload {
            max_sub_mel_frames,
            max_sub_out_rows,
            max_rows,
            sub: sub_programs,
            enc: enc_programs,
        });
        Ok(())
    }

    pub fn set_served_name(&mut self, name: impl Into<String>) {
        let name = name.into();
        if !name.trim().is_empty() {
            self.served_name = Some(name);
        }
    }

    /// Vocabulary, detokenizer and language (ASR contract 1); ids past the pieces are dropped.
    pub fn set_output(
        &mut self,
        output: plow_asset::speech_contract::TokenOutput,
    ) -> Result<(), String> {
        if output.pieces.is_empty() || output.pieces.len() > self.spec.vocabulary as usize {
            return Err(format!(
                "output vocabulary has {} pieces for a joint of {}",
                output.pieces.len(),
                self.spec.vocabulary
            ));
        }
        self.output = Some(output);
        Ok(())
    }

    /// The `asr_vocabulary.json` section (after [`Self::set_output`]).
    pub fn vocabulary_section(&self) -> Result<packet::devbuild::SectionData, String> {
        let output = self
            .output
            .as_ref()
            .ok_or("RNNT output vocabulary is not set")?;
        Ok(packet::devbuild::SectionData {
            kind: packet::devbuild::SECT_METADATA,
            name: plow_asset::speech_contract::VOCABULARY_SECTION.into(),
            data: output.vocabulary_section(),
        })
    }

    /// The frames each TDT duration logit advances, in logit order (a TDT packet needs them).
    pub fn set_tdt_durations(&mut self, durations: &[u32]) -> Result<(), String> {
        if durations.len() != self.spec.durations as usize || durations.is_empty() {
            return Err("TDT duration values must match the packet's duration logits".into());
        }
        self.tdt_durations = durations.to_vec();
        Ok(())
    }

    pub fn merge_encoder_bucket(
        &mut self,
        input_frames: u32,
        mut bucket: RnntPackets,
    ) -> Result<(), String> {
        if input_frames == 0
            || self.encoder_buckets.contains_key(&input_frames)
            || bucket.spec.frames > self.spec.frames
            || bucket.spec.encoder_width != self.spec.encoder_width
            || bucket.spec.prompt_count != self.spec.prompt_count
            || bucket.spec.durations != self.spec.durations
            || bucket.spec.prompt_width != self.spec.prompt_width
            || bucket.spec.vocabulary != self.spec.vocabulary
            || bucket.spec.predictor_width != self.spec.predictor_width
            || bucket.spec.joint_width != self.spec.joint_width
            || bucket.spec.joint_batch != self.spec.joint_batch
            || bucket.host_prompt != self.host_prompt
            || bucket.compiled_prompt_index != self.compiled_prompt_index
            || bucket.frontend.is_some()
            || self.frontend.is_some()
            || bucket.model.n_cu != self.model.n_cu
            || bucket.model.target != self.model.target
            || !bucket.model.gen.is_empty()
            || bucket.model.tensors.len() != self.model.tensors.len()
        {
            return Err("incompatible RNNT encoder bucket".into());
        }
        for (base, candidate) in self.model.tensors.iter_mut().zip(&bucket.model.tensors) {
            if base.name != candidate.name || base.bytes < candidate.bytes {
                return Err(format!(
                    "RNNT encoder bucket tensor {:?} is incompatible",
                    candidate.name
                ));
            }
            if let Some(init) = &candidate.init {
                match &base.init {
                    Some(existing) if existing == init => {}
                    None if base.bytes == candidate.bytes => base.init = Some(init.clone()),
                    _ => {
                        return Err(format!(
                            "RNNT encoder bucket tensor {:?} has different initialization",
                            candidate.name
                        ))
                    }
                }
            }
        }
        let mut programs: Vec<_> = bucket.model.progs.drain(..).map(Some).collect();
        let mut merged = Vec::with_capacity(bucket.encoder_programs.len());
        for program in bucket.encoder_programs {
            let value = programs
                .get_mut(program)
                .and_then(Option::take)
                .ok_or("RNNT encoder bucket program is missing")?;
            let index = self.model.progs.len();
            self.model.progs.push(value);
            self.model.prog_t.push(
                *bucket
                    .model
                    .prog_t
                    .get(program)
                    .ok_or("RNNT encoder bucket program shape is missing")?,
            );
            merged.push(index);
        }
        self.encoder_buckets.insert(input_frames, merged);
        Ok(())
    }

    pub fn embed_log_mel_frontend(
        &mut self,
        spec: LogMelSpec,
        filterbank: &[f32],
    ) -> Result<(), String> {
        let spectrum_bins = spec.fft / 2 + 1;
        let elements = u64::from(spec.bins)
            .checked_mul(u64::from(spectrum_bins))
            .ok_or("log-mel filterbank size overflows")?;
        if self.frontend.is_some()
            || spec.sample_rate == 0
            || !spec.fft.is_power_of_two()
            || spec.window < 2
            || spec.window > spec.fft
            || spec.hop == 0
            || spec.bins == 0
            || spec.min_samples == 0
            || spec.min_samples > spec.max_samples
            || !spec.preemphasis.is_finite()
            || !spec.log_guard.is_finite()
            || spec.log_guard <= 0.0
            || filterbank.len() as u64 != elements
            || filterbank
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err("invalid embedded log-mel frontend".into());
        }
        let bytes: Vec<u8> = filterbank
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let tensor = self.model.tensors.len() as u32;
        self.model.tensors.push(TensorDecl {
            name: "const.audio.log_mel_filterbank".into(),
            bytes: bytes.len() as u64,
            init: Some(bytes),
        });
        self.frontend = Some(EmbeddedLogMelFrontend { spec, tensor });
        Ok(())
    }

    pub fn embed_weights(
        &mut self,
        mut resolve: impl FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> Result<(), String> {
        for tensor in &mut self.model.tensors {
            if packet::names::is_checkpoint_weight(&tensor.name) && tensor.init.is_none() {
                let bytes = resolve(&tensor.name)?;
                if bytes.len() as u64 != tensor.bytes {
                    return Err(format!(
                        "tensor {} has {} bytes, expected {}",
                        tensor.name,
                        bytes.len(),
                        tensor.bytes
                    ));
                }
                tensor.init = Some(bytes);
            }
        }
        Ok(())
    }

    pub fn pipeline_section(
        &self,
        blank_id: u32,
        max_symbols_per_frame: u32,
        prompt_index: u32,
    ) -> Result<packet::devbuild::SectionData, String> {
        self.pipeline_section_with_frame_transform(
            blank_id,
            max_symbols_per_frame,
            prompt_index,
            0,
            &[],
            0,
        )
    }

    pub fn pipeline_section_with_frame_transform(
        &self,
        blank_id: u32,
        max_symbols_per_frame: u32,
        prompt_index: u32,
        input_frames: u32,
        stages: &[[u32; 4]],
        trailing_frames: u32,
    ) -> Result<packet::devbuild::SectionData, String> {
        use plow_asset::packet_pipeline::{
            PacketPipeline, PacketPipelines, PipelineDType, PipelineTensor, SECTION, VERSION,
        };
        use std::collections::BTreeMap;

        if blank_id >= self.spec.vocabulary
            || max_symbols_per_frame == 0
            || !prompt_valid(self.spec.prompt_count, prompt_index)
            || self.tdt_durations.len() != self.spec.durations as usize
        {
            return Err(
                "invalid RNNT decode parameters (TDT packets need set_tdt_durations)".into(),
            );
        }
        if self
            .compiled_prompt_index
            .is_some_and(|compiled| compiled != prompt_index)
        {
            return Err("RNNT prompt differs from the compiled packet prompt".into());
        }
        let mut programs = BTreeMap::from([
            ("predictor.0".into(), self.predictor_programs[0] as u32),
            ("predictor.1".into(), self.predictor_programs[1] as u32),
        ]);
        for (stage, &program) in self.encoder_programs.iter().enumerate() {
            programs.insert(format!("encoder.{stage}"), program as u32);
            if input_frames != 0 {
                programs.insert(format!("encoder.{input_frames}.{stage}"), program as u32);
            }
        }
        for (&capacity, sequence) in &self.encoder_buckets {
            if capacity >= input_frames {
                return Err("RNNT encoder bucket exceeds primary capacity".into());
            }
            for (stage, &program) in sequence.iter().enumerate() {
                programs.insert(format!("encoder.{capacity}.{stage}"), program as u32);
            }
        }
        for rung in &self.joint_programs {
            programs.insert(format!("joint.0.{}", rung.frames), rung.banks[0] as u32);
            programs.insert(format!("joint.1.{}", rung.frames), rung.banks[1] as u32);
        }
        let mut tensors = BTreeMap::from([
            (
                "input".into(),
                PipelineTensor {
                    name: self.model.tensors[self.input as usize].name.clone(),
                    dtype: PipelineDType::F32,
                    shape: self.input_shape.clone(),
                },
            ),
            (
                "encoder.joint".into(),
                PipelineTensor {
                    name: "act.rnnt.encoder_joint".into(),
                    dtype: PipelineDType::F32,
                    shape: vec![self.spec.frames as u64, self.spec.joint_width as u64],
                },
            ),
            (
                "predictor.token".into(),
                PipelineTensor {
                    name: "in.rnnt.token".into(),
                    dtype: PipelineDType::U32,
                    shape: vec![1],
                },
            ),
            (
                "joint.encoder_window".into(),
                PipelineTensor {
                    name: "act.rnnt.encoder_window".into(),
                    dtype: PipelineDType::F32,
                    shape: vec![self.spec.joint_batch as u64, self.spec.joint_width as u64],
                },
            ),
            (
                "joint.ids".into(),
                PipelineTensor {
                    name: "act.rnnt.ids".into(),
                    dtype: PipelineDType::U32,
                    shape: vec![self.spec.joint_batch as u64],
                },
            ),
        ]);
        for (index, state) in self
            .model
            .tensors
            .iter()
            .filter(|tensor| tensor.name.starts_with("state.rnnt."))
            .enumerate()
        {
            if !state.bytes.is_multiple_of(4) {
                return Err(format!("RNNT state tensor {} is not FP32", state.name));
            }
            tensors.insert(
                format!("predictor.state.{index}"),
                PipelineTensor {
                    name: state.name.clone(),
                    dtype: PipelineDType::F32,
                    shape: vec![state.bytes / 4],
                },
            );
        }
        let mut parameters = BTreeMap::from([
            ("blank_id".into(), blank_id as u64),
            ("frames".into(), self.spec.frames as u64),
            ("encoder_width".into(), self.spec.encoder_width as u64),
            ("host_prompt".into(), self.host_prompt as u64),
            ("prompt_count".into(), self.spec.prompt_count as u64),
            ("prompt_index".into(), prompt_index as u64),
            ("joint_batch_max".into(), self.spec.joint_batch as u64),
            ("max_symbols_per_frame".into(), max_symbols_per_frame as u64),
        ]);
        if self
            .model
            .tensors
            .iter()
            .any(|t| t.name == crate::conformer::VALID_ROWS)
        {
            tensors.insert(
                "encoder.valid_rows".into(),
                PipelineTensor {
                    name: crate::conformer::VALID_ROWS.into(),
                    dtype: PipelineDType::U32,
                    shape: vec![1],
                },
            );
        }
        if self.spec.durations != 0 {
            tensors.insert(
                "joint.duration_ids".into(),
                PipelineTensor {
                    name: "act.rnnt.duration_ids".into(),
                    dtype: PipelineDType::U32,
                    shape: vec![self.spec.joint_batch as u64],
                },
            );
            parameters.insert("tdt.durations".into(), self.spec.durations as u64);
            for (index, &skip) in self.tdt_durations.iter().enumerate() {
                parameters.insert(format!("tdt.duration.{index}"), skip as u64);
            }
        }
        if let Some(frontend) = &self.frontend {
            let spec = frontend.spec;
            let tensor = &self.model.tensors[frontend.tensor as usize];
            tensors.insert(
                "audio.frontend.filterbank".into(),
                PipelineTensor {
                    name: tensor.name.clone(),
                    dtype: PipelineDType::F32,
                    shape: vec![u64::from(spec.bins), u64::from(spec.fft / 2 + 1)],
                },
            );
            for (name, value) in [
                ("audio.frontend.kind", 1),
                ("audio.sample_rate", u64::from(spec.sample_rate)),
                ("audio.min_samples", u64::from(spec.min_samples)),
                ("audio.max_samples", u64::from(spec.max_samples)),
                ("audio.frontend.fft", u64::from(spec.fft)),
                ("audio.frontend.window", u64::from(spec.window)),
                ("audio.frontend.hop", u64::from(spec.hop)),
                ("audio.frontend.bins", u64::from(spec.bins)),
                (
                    "audio.frontend.preemphasis_f32",
                    u64::from(spec.preemphasis.to_bits()),
                ),
                ("audio.frontend.center_window", spec.center_window as u64),
                ("audio.frontend.periodic_hann", spec.periodic_hann as u64),
                (
                    "audio.frontend.normalize_per_feature",
                    spec.normalize_per_feature as u64,
                ),
                (
                    "audio.frontend.mask_invalid_frames",
                    spec.mask_invalid_frames as u64,
                ),
                (
                    "audio.frontend.log_guard_f32",
                    u64::from(spec.log_guard.to_bits()),
                ),
            ] {
                parameters.insert(name.into(), value);
            }
        }
        if let Some(stream) = &self.stream {
            let g = stream.geometry;
            programs.insert("stream.init".into(), stream.init as u32);
            for (prefix, sequence) in [
                ("stream.first", &stream.first),
                ("stream.step", &stream.step),
            ] {
                for (stage, &program) in sequence.iter().enumerate() {
                    programs.insert(format!("{prefix}.{stage}"), program as u32);
                }
            }
            // The offline encoder input, shared: a step writes its window's leading frames.
            let bins = self.frontend.as_ref().map_or(0, |f| u64::from(f.spec.bins));
            let input = self
                .model
                .tensors
                .iter()
                .find(|t| t.name == stream.input)
                .ok_or("stream input is missing")?;
            if bins == 0
                || input.bytes % (4 * bins) != 0
                || input.bytes / (4 * bins)
                    < u64::from(g.step_input_frames.max(g.first_input_frames))
            {
                return Err("stream input does not hold the step windows".into());
            }
            tensors.insert(
                "stream.input".into(),
                PipelineTensor {
                    name: stream.input.clone(),
                    dtype: PipelineDType::F32,
                    shape: vec![input.bytes / (4 * bins), bins],
                },
            );
            tensors.insert(
                "stream.key_start".into(),
                PipelineTensor {
                    name: crate::conformer::STREAM_KEY_START.into(),
                    dtype: PipelineDType::U32,
                    shape: vec![1],
                },
            );
            for (index, state) in self
                .model
                .tensors
                .iter()
                .filter(|t| t.name.starts_with("state.stream."))
                .enumerate()
            {
                tensors.insert(
                    format!("stream.state.{index}"),
                    PipelineTensor {
                        name: state.name.clone(),
                        dtype: PipelineDType::F32,
                        shape: vec![state.bytes / 4],
                    },
                );
            }
            for (name, value) in [
                ("stream.rows", g.rows),
                ("stream.left_rows", g.left_rows),
                ("stream.first_input_frames", g.first_input_frames),
                ("stream.step_input_frames", g.step_input_frames),
                ("stream.history_input_frames", g.history_input_frames),
                ("stream.step_keep_row0", g.step_keep_row0),
            ] {
                parameters.insert(name.into(), u64::from(value));
            }
        }
        let chunks = [
            (ChunkKind::Live, &self.chunk),
            (ChunkKind::Upload, &self.upload),
        ];
        for (kind, chunk) in chunks
            .into_iter()
            .filter_map(|(k, c)| Some((k, c.as_ref()?)))
        {
            let (g, role, inputs) = (chunk.geometry, kind.role(), kind.inputs());
            programs.insert(format!("{role}.init"), chunk.init as u32);
            for (items, sequences) in &chunk.rungs {
                for (step, sequence) in ["first", "next", "step"].into_iter().zip(sequences) {
                    for (stage, &program) in sequence.iter().enumerate() {
                        programs.insert(format!("{role}.{step}.{items}.{stage}"), program as u32);
                    }
                }
            }
            let max_items = chunk.rungs.last().map_or(0, |rung| rung.0);
            let [first, next] = kind.windows();
            for (window, name, frames) in [
                ("first", first, g.first_input_frames),
                ("next", next, g.step_input_frames),
            ] {
                let windows = u64::from(max_items) * u64::from(frames) * 4;
                let bytes = self
                    .model
                    .tensors
                    .iter()
                    .find(|t| t.name == name)
                    .map_or(0, |t| t.bytes);
                if windows == 0 || bytes == 0 || bytes % windows != 0 {
                    return Err(format!("{name} does not hold {max_items} windows"));
                }
                tensors.insert(
                    format!("{role}.input.{window}"),
                    PipelineTensor {
                        name: name.into(),
                        dtype: PipelineDType::F32,
                        shape: vec![u64::from(max_items), u64::from(frames), bytes / windows],
                    },
                );
            }
            for (table, name, count) in [
                ("index", inputs.index, max_items * g.rows),
                ("slot", inputs.slot, max_items),
                ("pos", inputs.pos, max_items),
                ("key_start", inputs.key_start, max_items),
            ] {
                tensors.insert(
                    format!("{role}.{table}"),
                    PipelineTensor {
                        name: name.into(),
                        dtype: PipelineDType::U32,
                        shape: vec![u64::from(count)],
                    },
                );
            }
            // The upload geometry takes the live one's (`add_chunk_stream`); its later windows'
            // rows start at `max_items * rows` too.
            if kind == ChunkKind::Upload {
                continue;
            }
            // The rest follows from the tensors (pipelines hold at most 64 parameters): rows per
            // stream from `chunk.index` over `chunk.slot`, window frames from the inputs, and a
            // later window repeats the frames it has beyond a first one.
            for (name, value) in [
                ("chunk.left_rows", g.left_rows),
                ("chunk.slots", g.slots),
                ("chunk.next_row0", max_items * g.rows),
                ("chunk.encoder_row0", g.encoder_row0),
                ("chunk.predictor_slot0", g.predictor_slot0),
            ] {
                parameters.insert(name.into(), u64::from(value));
            }
        }
        if let Some(batched) = &self.batched {
            let g = batched.geometry;
            for &(items, program) in &batched.predict {
                programs.insert(format!("batch.predict.{items}"), program as u32);
            }
            for &(rows, program) in &batched.joint {
                programs.insert(format!("batch.joint.{rows}"), program as u32);
            }
            for &(items, window_w, program) in &batched.decode_loop {
                programs.insert(
                    format!("batch.decode.loop.{items}.{window_w}"),
                    program as u32,
                );
            }
            let u32s = |role: &str, name: &str, count: u32| {
                (
                    role.to_owned(),
                    PipelineTensor {
                        name: name.into(),
                        dtype: PipelineDType::U32,
                        shape: vec![u64::from(count)],
                    },
                )
            };
            tensors.extend([
                u32s("batch.token", BATCH_TOKEN, g.items),
                u32s("batch.state_index", BATCH_STATE_INDEX, g.items),
                u32s("batch.slot", BATCH_SLOT, g.items),
                u32s("batch.row_index", BATCH_ROW_INDEX, g.rows),
                u32s("batch.row_slot", BATCH_ROW_SLOT, g.rows),
                u32s("batch.ids", BATCH_IDS, g.rows),
            ]);
            if !batched.decode_loop.is_empty() {
                let dec_state_u32s = speech_rnnt_decode_state_u32s(
                    g.items as usize,
                    batched.decode_loop_max_toks as usize,
                ) as u32;
                let (role, tensor) = u32s("batch.dec_state", BATCH_DEC_STATE, dec_state_u32s);
                tensors.insert(role, tensor);
                parameters.insert(
                    "batch.decode.loop.max_toks".into(),
                    u64::from(batched.decode_loop_max_toks),
                );
            }
            tensors.insert(
                "batch.encoder".into(),
                PipelineTensor {
                    name: BATCH_ENCODER.into(),
                    dtype: PipelineDType::F32,
                    shape: vec![u64::from(g.encoder_rows), u64::from(self.spec.joint_width)],
                },
            );
            parameters.insert("batch.slots".into(), u64::from(g.slots));
            parameters.insert("batch.encoder_rows".into(), u64::from(g.encoder_rows));
        }
        if let Some(packed) = &self.packed_upload {
            for ((batch, mel_frames), seq) in &packed.sub {
                for (stage, &program) in seq.iter().enumerate() {
                    programs.insert(
                        format!("packed.sub.{batch}.{mel_frames}.{stage}"),
                        program as u32,
                    );
                }
            }
            for (rows, seq) in &packed.enc {
                for (stage, &program) in seq.iter().enumerate() {
                    programs.insert(format!("packed.enc.{rows}.{stage}"), program as u32);
                }
            }
            let bins = self
                .frontend
                .as_ref()
                .map_or(128, |f| u64::from(f.spec.bins));
            tensors.insert(
                "packed.sub.input".into(),
                PipelineTensor {
                    name: PACKED_SUB_INPUT.into(),
                    dtype: PipelineDType::F32,
                    shape: vec![u64::from(packed.max_sub_mel_frames), bins],
                },
            );
            tensors.insert(
                "packed.sub.output".into(),
                PipelineTensor {
                    name: PACKED_SUB_OUTPUT.into(),
                    dtype: PipelineDType::F32,
                    shape: vec![
                        u64::from(packed.max_sub_out_rows),
                        u64::from(self.spec.encoder_width),
                    ],
                },
            );
            tensors.insert(
                "packed.enc.input".into(),
                PipelineTensor {
                    name: PACKED_ENC_INPUT.into(),
                    dtype: PipelineDType::F32,
                    shape: vec![
                        u64::from(packed.max_rows),
                        u64::from(self.spec.encoder_width),
                    ],
                },
            );
            tensors.insert(
                "packed.enc.bounds".into(),
                PipelineTensor {
                    name: PACKED_ENC_BOUNDS.into(),
                    dtype: PipelineDType::U32,
                    shape: vec![u64::from(packed.max_rows), 2],
                },
            );
        }
        if !stages.is_empty() {
            if input_frames == 0 {
                return Err("RNNT frame transform input is empty".into());
            }
            let mut frames = input_frames;
            parameters.insert("input_frames".into(), input_frames as u64);
            parameters.insert("frame_transform.count".into(), stages.len() as u64);
            parameters.insert(
                "frame_transform.trailing_frames".into(),
                trailing_frames as u64,
            );
            for (index, &[kernel, stride, pad_before, pad_after]) in stages.iter().enumerate() {
                frames =
                    crate::conv2d::output_extent(frames, kernel, stride, pad_before, pad_after)?;
                for (field, value) in [
                    ("kernel", kernel),
                    ("stride", stride),
                    ("pad_before", pad_before),
                    ("pad_after", pad_after),
                ] {
                    parameters.insert(format!("frame_transform.{index}.{field}"), value as u64);
                }
            }
            if frames != self.spec.frames {
                return Err(format!(
                    "RNNT frame transform produces {frames}, expected {}",
                    self.spec.frames
                ));
            }
        } else if input_frames != 0 || trailing_frames != 0 {
            return Err("RNNT frame transform stages are empty".into());
        }
        let mut strings = BTreeMap::new();
        if let Some(served) = &self.served_name {
            strings.insert("served_name".into(), served.clone());
        }
        if let Some(output) = &self.output {
            output.apply(&mut parameters, &mut strings);
        }
        let pipeline = PacketPipeline {
            strings,
            name: "transcribe".into(),
            driver: "rnnt.greedy.v1".into(),
            programs,
            tensors,
            parameters,
        };
        let metadata = PacketPipelines {
            version: VERSION,
            pipelines: vec![pipeline],
        };
        metadata.validate(self.model.progs.len(), |name| {
            self.model
                .tensors
                .iter()
                .find(|tensor| tensor.name == name)
                .map(|tensor| tensor.bytes)
        })?;
        Ok(packet::devbuild::SectionData {
            kind: packet::devbuild::SECT_METADATA,
            name: SECTION.into(),
            data: serde_json::to_vec(&metadata).map_err(|error| error.to_string())?,
        })
    }
}

pub fn lower(spec: RnntSpec, weights: &RnntWeights<'_>, n_cu: u32) -> Result<RnntPackets, String> {
    lower_inner(spec, weights, n_cu, None, None)
}

pub fn append(
    spec: RnntSpec,
    weights: &RnntWeights<'_>,
    prefix: PacketPrefix,
    prompt_index: u32,
) -> Result<RnntPackets, String> {
    let n_cu = prefix.model.n_cu;
    lower_inner(spec, weights, n_cu, Some(prefix), Some(prompt_index))
}

fn lower_inner(
    spec: RnntSpec,
    weights: &RnntWeights<'_>,
    n_cu: u32,
    prefix: Option<PacketPrefix>,
    compiled_prompt_index: Option<u32>,
) -> Result<RnntPackets, String> {
    if n_cu == 0
        || spec.frames == 0
        || spec.encoder_width == 0
        || (spec.prompt_count != 0 && spec.prompt_width == 0)
        // Unprompted, the encoder output must come from a prefix.
        || (spec.prompt_count == 0 && (prefix.is_none() || compiled_prompt_index != Some(0)))
        || spec.vocabulary == 0
        || spec.predictor_width == 0
        || spec.joint_width == 0
        || spec.joint_batch == 0
        || spec.joint_batch > spec.frames
        || weights.lstm.is_empty()
        || spec.encoder_width % 32 != 0
        || spec.predictor_width % 32 != 0
        || spec.joint_width % 32 != 0
    {
        return Err("invalid RNNT geometry".into());
    }
    if compiled_prompt_index.is_some_and(|prompt| !prompt_valid(spec.prompt_count, prompt)) {
        return Err("invalid compiled RNNT prompt".into());
    }
    let (
        mut tensors,
        mut programs,
        mut program_t,
        mut encoder_programs,
        input,
        input_shape,
        source_output,
        target,
        kv_row_insts,
        gen,
    ) = if let Some(prefix) = prefix {
        let input_bytes = prefix
            .input_shape
            .iter()
            .try_fold(4u64, |bytes, &dim| bytes.checked_mul(dim));
        if prefix.model.n_cu != n_cu
            || prefix.programs.is_empty()
            || prefix
                .programs
                .iter()
                .any(|&program| program >= prefix.model.progs.len())
            || prefix.input as usize >= prefix.model.tensors.len()
            || prefix.output as usize >= prefix.model.tensors.len()
            || prefix.model.tensors[prefix.output as usize].bytes
                != bytes3(spec.frames, spec.encoder_width, 4)
            || prefix.input_shape.is_empty()
            || prefix.input_shape.contains(&0)
            || input_bytes != Some(prefix.model.tensors[prefix.input as usize].bytes)
        {
            return Err("invalid RNNT packet prefix".into());
        }
        let input = prefix.input;
        let output = prefix.output;
        let input_shape = prefix.input_shape;
        let Model {
            n_cu: _,
            target,
            tensors,
            progs,
            prog_t,
            kv_row_insts,
            gen,
        } = prefix.model;
        (
            tensors,
            progs,
            prog_t,
            prefix.programs,
            input,
            input_shape,
            output,
            target,
            kv_row_insts,
            gen,
        )
    } else {
        (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            u32::MAX,
            vec![
                spec.frames as u64,
                (spec.encoder_width + spec.prompt_count) as u64,
            ],
            u32::MAX,
            0,
            Vec::new(),
            Vec::new(),
        )
    };

    let mut encoder = builder(n_cu, tensors);
    let encoder_input = if let Some(prefix_prompt) = compiled_prompt_index {
        EncoderInput::Existing {
            tensor: source_output,
            prompt_index: prefix_prompt,
        }
    } else {
        EncoderInput::Prompted
    };
    let encoder_input_handle = emit_encoder(&mut encoder, spec, weights, encoder_input);
    let program = encoder.finish();
    tensors = program.tensors.clone();
    let encoder_program = programs.len();
    programs.push(program);
    program_t.push(spec.frames);
    encoder_programs.push(encoder_program);
    let input = if input == u32::MAX {
        encoder_input_handle
    } else {
        input
    };

    let predictor_programs = [programs.len(), programs.len() + 1];
    for source_bank in 0..2 {
        let mut predictor = builder(n_cu, tensors);
        emit_predictor(&mut predictor, spec, weights, source_bank);
        let program = predictor.finish();
        tensors = program.tensors.clone();
        programs.push(program);
        program_t.push(1);
    }

    let mut joint_programs = Vec::new();
    for frames in joint_batches(spec.joint_batch) {
        let banks = [programs.len(), programs.len() + 1];
        for bank in 0..2 {
            let mut joint = builder(n_cu, tensors);
            emit_joint(&mut joint, spec, weights, bank, frames);
            let program = joint.finish();
            tensors = program.tensors.clone();
            programs.push(program);
            program_t.push(frames);
        }
        joint_programs.push(RnntJointPrograms { frames, banks });
    }
    initialize_states(&mut tensors);
    Ok(RnntPackets {
        model: Model {
            n_cu,
            target,
            tensors,
            progs: programs,
            prog_t: program_t,
            kv_row_insts,
            gen,
        },
        encoder_programs,
        predictor_programs,
        joint_programs,
        spec,
        input,
        input_shape,
        host_prompt: compiled_prompt_index.is_none(),
        compiled_prompt_index,
        frontend: None,
        encoder_buckets: BTreeMap::new(),
        stream: None,
        chunk: None,
        upload: None,
        batched: None,
        packed_upload: None,
        tdt_durations: Vec::new(),
        output: None,
        served_name: None,
    })
}

fn builder(n_cu: u32, tensors: Vec<TensorDecl>) -> Builder {
    let mut builder = Builder::new(n_cu);
    builder.set_tensor_dedup(true);
    builder.adopt_tensors(tensors);
    builder
}

#[derive(Clone, Copy)]
enum EncoderInput {
    Prompted,
    Existing { tensor: u32, prompt_index: u32 },
}

fn emit_encoder(b: &mut Builder, s: RnntSpec, w: &RnntWeights<'_>, source: EncoderInput) -> u32 {
    if s.prompt_count == 0 {
        let EncoderInput::Existing { tensor, .. } = source else {
            unreachable!("validated: an unprompted encoder reads its prefix output");
        };
        let joint = b.tensor("act.rnnt.encoder_joint", bytes3(s.frames, s.joint_width, 4));
        q8(
            b,
            joint,
            tensor,
            w.encoder,
            s.frames,
            s.joint_width,
            s.encoder_width,
            Q8_BY_ROWS,
            None,
        );
        return tensor;
    }
    let full_input_width = s.encoder_width + s.prompt_count;
    let (input, input_width, implicit_onehot) = match source {
        EncoderInput::Prompted => (
            b.tensor("in.rnnt.prompted", bytes3(s.frames, full_input_width, 4)),
            full_input_width,
            None,
        ),
        EncoderInput::Existing {
            tensor,
            prompt_index,
        } => (
            tensor,
            s.encoder_width,
            Some(s.encoder_width + prompt_index),
        ),
    };
    let hidden = b.tensor(
        "act.rnnt.prompt_hidden",
        bytes3(s.frames, s.prompt_width, 4),
    );
    let encoded = b.tensor("act.rnnt.encoded", bytes3(s.frames, s.encoder_width, 4));
    let joint = b.tensor("act.rnnt.encoder_joint", bytes3(s.frames, s.joint_width, 4));
    let p0 = dense(
        b,
        hidden,
        input,
        w.prompt_in,
        s.frames,
        s.prompt_width,
        input_width,
        1,
        implicit_onehot.map(|column| (full_input_width, column)),
        None,
    );
    let p2 = dense(
        b,
        encoded,
        hidden,
        w.prompt_out,
        s.frames,
        s.encoder_width,
        s.prompt_width,
        0,
        None,
        Some(p0),
    );
    q8(
        b,
        joint,
        encoded,
        w.encoder,
        s.frames,
        s.joint_width,
        s.encoder_width,
        Q8_BY_ROWS,
        Some(p2),
    );
    input
}

fn emit_predictor(b: &mut Builder, s: RnntSpec, w: &RnntWeights<'_>, source: usize) {
    let target = source ^ 1;
    let token = b.tensor("in.rnnt.token", 4);
    let embedding_table = b.tensor(
        w.embedding,
        u64::from(s.vocabulary) * u64::from(s.predictor_width) * 2,
    );
    let embedding = b.tensor("act.rnnt.embedding", u64::from(s.predictor_width) * 4);
    let mut dep = b.emit(DevOp::EmbedF16F32, b.all(), &[], |d| {
        SpeechEmbedF16Args {
            out: embedding,
            table: embedding_table,
            token,
            vocab: s.vocabulary,
            width: s.predictor_width,
        }
        .apply(d);
    });
    let mut layer_input = embedding;
    for (layer, weights) in w.lstm.iter().enumerate() {
        let gates = b.tensor("act.rnnt.gates", u64::from(s.predictor_width) * 16);
        let recurrent = b.tensor("act.rnnt.recurrent", u64::from(s.predictor_width) * 16);
        let h_source = state(b, "h", source, layer, s.predictor_width);
        let c_source = state(b, "c", source, layer, s.predictor_width);
        let h_target = state(b, "h", target, layer, s.predictor_width);
        let c_target = state(b, "c", target, layer, s.predictor_width);
        let ih = q8(
            b,
            gates,
            layer_input,
            weights.input,
            1,
            s.predictor_width * 4,
            s.predictor_width,
            Q8_GEMV,
            Some(dep),
        );
        let hh = q8(
            b,
            recurrent,
            h_source,
            weights.recurrent,
            1,
            s.predictor_width * 4,
            s.predictor_width,
            Q8_GEMV,
            Some(dep),
        );
        let sum = b.emit(DevOp::ScaledAddF32, b.all(), &[ih, hh], |d| {
            SpeechScaledAddArgs {
                out: gates,
                a: gates,
                b: recurrent,
                count: s.predictor_width * 4,
                scale: 1.0,
            }
            .apply(d);
        });
        dep = b.emit(DevOp::LstmCellF32, b.all(), &[sum], |d| {
            SpeechLstmCellArgs {
                h_out: h_target,
                c_out: c_target,
                gates,
                c_prev: c_source,
                dyn_state: None,
                width: s.predictor_width,
                items: 0,
            }
            .apply(d);
        });
        layer_input = h_target;
    }
    let projected = b.tensor(
        &format!("act.rnnt.predictor_joint.{target}"),
        u64::from(s.joint_width) * 4,
    );
    q8(
        b,
        projected,
        layer_input,
        w.predictor,
        1,
        s.joint_width,
        s.predictor_width,
        Q8_GEMV,
        Some(dep),
    );
}

fn emit_joint(b: &mut Builder, s: RnntSpec, w: &RnntWeights<'_>, bank: usize, frames: u32) {
    let encoded = b.tensor(
        "act.rnnt.encoder_window",
        bytes3(s.joint_batch, s.joint_width, 4),
    );
    let predictor = b.tensor(
        &format!("act.rnnt.predictor_joint.{bank}"),
        u64::from(s.joint_width) * 4,
    );
    let outputs = s.vocabulary + s.durations;
    let activation = b.tensor("act.rnnt.joint", bytes3(s.joint_batch, s.joint_width, 4));
    let logits = b.tensor("act.rnnt.logits", bytes3(s.joint_batch, outputs, 4));
    let ids = b.tensor("act.rnnt.ids", u64::from(s.joint_batch) * 4);
    let add = b.emit(DevOp::BroadcastAddF32, b.all(), &[], |d| {
        SpeechBroadcastAddArgs {
            out: activation,
            a: encoded,
            b: predictor,
            rows: frames,
            width: s.joint_width,
        }
        .apply(d);
    });
    let relu = b.emit(DevOp::ReluF32, b.all(), &[add], |d| {
        SpeechReluArgs {
            out: activation,
            x: activation,
            count: frames * s.joint_width,
        }
        .apply(d);
    });
    // The GEMV walk at every window size: a frame's logits never depend on how many frames the
    // window holds, nor (batched decode) on how many recordings share the launch.
    let output = q8(
        b,
        logits,
        activation,
        w.output,
        frames,
        outputs,
        s.joint_width,
        Q8_GEMV,
        Some(relu),
    );
    if s.durations == 0 {
        argmax(b, ids, logits, frames, s.vocabulary, output);
        return;
    }
    // TDT: each row is `vocabulary` token logits then `durations` duration logits; split them
    // into contiguous rows for the two argmaxes.
    let tokens = b.tensor(
        "act.rnnt.token_logits",
        bytes3(s.joint_batch, s.vocabulary, 4),
    );
    let durations = b.tensor(
        "act.rnnt.duration_logits",
        bytes3(s.joint_batch, s.durations, 4),
    );
    let duration_ids = b.tensor("act.rnnt.duration_ids", u64::from(s.joint_batch) * 4);
    for (out, cols, offset, result) in [
        (tokens, s.vocabulary, 0, ids),
        (durations, s.durations, s.vocabulary, duration_ids),
    ] {
        let split = b.emit(DevOp::CopyColsF32, b.all(), &[output], |d| {
            SpeechCopyColsArgs {
                out,
                x: logits,
                batches: 1,
                rows: frames,
                cols,
                src_stride: outputs,
                src_col0: offset,
                dst_stride: cols,
                dst_col0: 0,
                src_batch_stride: 0,
                dst_batch_stride: 0,
            }
            .apply(d);
        });
        argmax(b, result, out, frames, cols, split);
    }
}

/// The batched predictor for `items` recordings: per recording `r`, the embedding of
/// `token[r]` through the LSTM layers from the state of slot `state_index[r]` (zeros past the
/// slots: a fresh recording), the new state and projected output then stored to slot `slot[r]`.
fn emit_batched_predictor(
    b: &mut Builder,
    s: RnntSpec,
    w: &RnntWeights<'_>,
    g: BatchGeometry,
    items: u32,
) {
    let pw = s.predictor_width;
    let lanes = |width: u32| bytes3(g.items, width, 4);
    let token = b.tensor(BATCH_TOKEN, u64::from(g.items) * 4);
    let state_index = b.tensor(BATCH_STATE_INDEX, u64::from(g.items) * 4);
    let slot = b.tensor(BATCH_SLOT, u64::from(g.items) * 4);
    let ones = b.tensor(BATCH_ONES, u64::from(g.items) * 4);
    let z = b.tensor("act.rnnt.batch.z", lanes(2 * pw.max(s.joint_width)));
    let table = b.tensor(w.embedding, u64::from(s.vocabulary) * u64::from(pw) * 2);
    let embedding = b.tensor("act.rnnt.batch.embedding", lanes(pw));
    let mut dep = gather(b, embedding, table, token, items, pw, s.vocabulary, 1, &[]);
    let mut stored = None;
    let mut input = embedding;
    for (layer, weights) in w.lstm.iter().enumerate() {
        let h_state = b.tensor(
            &format!("state.batch.rnnt.h.{layer}"),
            bytes3(g.slots, pw, 4),
        );
        let c_state = b.tensor(
            &format!("state.batch.rnnt.c.{layer}"),
            bytes3(g.slots, pw, 4),
        );
        let h_prev = b.tensor("act.rnnt.batch.h_prev", lanes(pw));
        let c_prev = b.tensor("act.rnnt.batch.c_prev", lanes(pw));
        let gates = b.tensor("act.rnnt.batch.gates", lanes(4 * pw));
        let recurrent = b.tensor("act.rnnt.batch.recurrent", lanes(4 * pw));
        let h_new = b.tensor(&format!("act.rnnt.batch.h.{layer}"), lanes(pw));
        let c_new = b.tensor(&format!("act.rnnt.batch.c.{layer}"), lanes(pw));
        // `dep` (the previous layer's cell) follows every reader of the shared lane tensors.
        let hp = gather(
            b,
            h_prev,
            h_state,
            state_index,
            items,
            pw,
            g.slots,
            0,
            &[dep],
        );
        let cp = gather(
            b,
            c_prev,
            c_state,
            state_index,
            items,
            pw,
            g.slots,
            0,
            &[dep],
        );
        let ih = q8(
            b,
            gates,
            input,
            weights.input,
            items,
            4 * pw,
            pw,
            Q8_GEMV,
            Some(dep),
        );
        let hh = q8(
            b,
            recurrent,
            h_prev,
            weights.recurrent,
            items,
            4 * pw,
            pw,
            Q8_GEMV,
            Some(hp),
        );
        let sum = b.emit(DevOp::ScaledAddF32, b.all(), &[ih, hh], |d| {
            SpeechScaledAddArgs {
                out: gates,
                a: gates,
                b: recurrent,
                count: items * 4 * pw,
                scale: 1.0,
            }
            .apply(d);
        });
        dep = b.emit(DevOp::LstmCellF32, b.all(), &[sum, cp], |d| {
            SpeechLstmCellArgs {
                h_out: h_new,
                c_out: c_new,
                gates,
                c_prev,
                dyn_state: None,
                width: pw,
                items,
            }
            .apply(d);
        });
        // The scratch `z` serializes the stores.
        let h = store_rows(
            b,
            z,
            h_state,
            h_new,
            slot,
            ones,
            items,
            pw,
            g.slots,
            &[dep],
            stored,
        );
        stored = Some(store_rows(
            b,
            z,
            c_state,
            c_new,
            slot,
            ones,
            items,
            pw,
            g.slots,
            &[h],
            None,
        ));
        input = h_new;
    }
    let projected = b.tensor("act.rnnt.batch.projected", lanes(s.joint_width));
    let proj = q8(
        b,
        projected,
        input,
        w.predictor,
        items,
        s.joint_width,
        pw,
        Q8_GEMV,
        Some(dep),
    );
    let predictor = b.tensor(BATCH_PREDICTOR, bytes3(g.slots, s.joint_width, 4));
    store_rows(
        b,
        z,
        predictor,
        projected,
        slot,
        ones,
        items,
        s.joint_width,
        g.slots,
        &[proj],
        stored,
    );
}

/// The batched joint for `rows` (recording, frame) pairs: encoder row `row_index[r]` plus the
/// predictor output of slot `row_slot[r]` (zeros past either table), then as [`emit_joint`].
fn emit_batched_joint(
    b: &mut Builder,
    s: RnntSpec,
    w: &RnntWeights<'_>,
    g: BatchGeometry,
    rows: u32,
) {
    let jw = s.joint_width;
    let row_index = b.tensor(BATCH_ROW_INDEX, u64::from(g.rows) * 4);
    let row_slot = b.tensor(BATCH_ROW_SLOT, u64::from(g.rows) * 4);
    let encoder = b.tensor(BATCH_ENCODER, bytes3(g.encoder_rows, jw, 4));
    let predictor = b.tensor(BATCH_PREDICTOR, bytes3(g.slots, jw, 4));
    let activation = b.tensor("act.rnnt.batch.joint", bytes3(g.rows, jw, 4));
    let logits = b.tensor("act.rnnt.batch.logits", bytes3(g.rows, s.vocabulary, 4));
    let ids = b.tensor(BATCH_IDS, u64::from(g.rows) * 4);
    let encoded = gather(
        b,
        activation,
        encoder,
        row_index,
        rows,
        jw,
        g.encoder_rows,
        0,
        &[],
    );
    // Accumulated onto the encoder row: the same sum BroadcastAddF32 forms.
    let add = gather(
        b,
        activation,
        predictor,
        row_slot,
        rows,
        jw,
        g.slots,
        2,
        &[encoded],
    );
    let relu = b.emit(DevOp::ReluF32, b.all(), &[add], |d| {
        SpeechReluArgs {
            out: activation,
            x: activation,
            count: rows * jw,
        }
        .apply(d);
    });
    let output = q8(
        b,
        logits,
        activation,
        w.output,
        rows,
        s.vocabulary,
        jw,
        Q8_GEMV,
        Some(relu),
    );
    argmax(b, ids, logits, rows, s.vocabulary, output);
}

/// Ada (`sm_89`) fused batched predictor:
/// - Fuses `hh` GEMM residual add onto `gates` (`t[4] = gates, res_scale = 1.0`), eliminating
///   `act.rnnt.batch.recurrent` and both `ScaledAddF32` ops.
/// - Replaces 2-op `store_rows` (`z` bounce) with 1-op `StreamTailF32` mode 4 direct scatter.
/// - Supports dynamic row count via `dyn_state` (`dec_state[1]`) when invoked inside `batch.decode.loop`.
#[allow(clippy::too_many_arguments)]
fn emit_batched_predictor_ada(
    b: &mut Builder,
    s: RnntSpec,
    w: &RnntWeights<'_>,
    g: BatchGeometry,
    items: u32,
    dyn_state: Option<u32>,
    init_dep: Option<u32>,
) -> Vec<u32> {
    let pw = s.predictor_width;
    let lanes = |width: u32| bytes3(g.items, width, 4);
    let token = b.tensor(BATCH_TOKEN, u64::from(g.items) * 4);
    let state_index = b.tensor(BATCH_STATE_INDEX, u64::from(g.items) * 4);
    let slot = b.tensor(BATCH_SLOT, u64::from(g.items) * 4);
    let ones = b.tensor(BATCH_ONES, u64::from(g.items) * 4);
    let table = b.tensor(w.embedding, u64::from(s.vocabulary) * u64::from(pw) * 2);
    let embedding = b.tensor("act.rnnt.batch.embedding", lanes(pw));
    let init_deps: Vec<u32> = init_dep.into_iter().collect();
    let mut dep = gather_dyn(
        b,
        embedding,
        table,
        token,
        items,
        pw,
        s.vocabulary,
        1,
        dyn_state,
        &init_deps,
    );
    let mut stores = Vec::with_capacity(w.lstm.len() * 2 + 1);
    let mut input = embedding;
    let dyn_flag = if dyn_state.is_some() {
        packet::dev::SPEECH_GEMM_PATH_DYN_M
    } else {
        0
    };
    for (layer, weights) in w.lstm.iter().enumerate() {
        let h_state = b.tensor(
            &format!("state.batch.rnnt.h.{layer}"),
            bytes3(g.slots, pw, 4),
        );
        let c_state = b.tensor(
            &format!("state.batch.rnnt.c.{layer}"),
            bytes3(g.slots, pw, 4),
        );
        let h_prev = b.tensor("act.rnnt.batch.h_prev", lanes(pw));
        let c_prev = b.tensor("act.rnnt.batch.c_prev", lanes(pw));
        let gates = b.tensor("act.rnnt.batch.gates", lanes(4 * pw));
        let h_new = b.tensor(&format!("act.rnnt.batch.h.{layer}"), lanes(pw));
        let c_new = b.tensor(&format!("act.rnnt.batch.c.{layer}"), lanes(pw));
        let hp = gather_dyn(
            b,
            h_prev,
            h_state,
            state_index,
            items,
            pw,
            g.slots,
            0,
            dyn_state,
            &[dep],
        );
        let cp = gather_dyn(
            b,
            c_prev,
            c_state,
            state_index,
            items,
            pw,
            g.slots,
            0,
            dyn_state,
            &[dep],
        );
        let ih = q8_dyn(
            b,
            gates,
            input,
            weights.input,
            None,
            items,
            4 * pw,
            pw,
            Q8_GEMV | dyn_flag,
            dyn_state,
            &[dep],
        );
        let hh = q8_dyn(
            b,
            gates,
            h_prev,
            weights.recurrent,
            Some((gates, 1.0)),
            items,
            4 * pw,
            pw,
            Q8_GEMV | dyn_flag,
            dyn_state,
            &[ih, hp],
        );
        dep = b.emit(DevOp::LstmCellF32, b.all(), &[hh, cp], |d| {
            SpeechLstmCellArgs {
                h_out: h_new,
                c_out: c_new,
                gates,
                c_prev,
                dyn_state,
                width: pw,
                items,
            }
            .apply(d);
        });
        stores.push(store_rows_direct(
            b,
            h_state,
            h_new,
            slot,
            ones,
            items,
            pw,
            g.slots,
            dyn_state,
            &[dep],
        ));
        stores.push(store_rows_direct(
            b,
            c_state,
            c_new,
            slot,
            ones,
            items,
            pw,
            g.slots,
            dyn_state,
            &[dep],
        ));
        input = h_new;
    }
    let projected = b.tensor("act.rnnt.batch.projected", lanes(s.joint_width));
    let proj = q8_dyn(
        b,
        projected,
        input,
        w.predictor,
        None,
        items,
        s.joint_width,
        pw,
        Q8_GEMV | dyn_flag,
        dyn_state,
        &[dep],
    );
    let predictor = b.tensor(BATCH_PREDICTOR, bytes3(g.slots, s.joint_width, 4));
    stores.push(store_rows_direct(
        b,
        predictor,
        projected,
        slot,
        ones,
        items,
        s.joint_width,
        g.slots,
        dyn_state,
        &[proj],
    ));
    stores
}

#[allow(clippy::too_many_arguments)]
fn gather_dyn(
    b: &mut Builder,
    out: u32,
    table: u32,
    index: u32,
    rows: u32,
    width: u32,
    vocab: u32,
    flags: u32,
    dyn_state: Option<u32>,
    deps: &[u32],
) -> u32 {
    b.emit(
        DevOp::GatherRowsF32,
        repeated(n_cu(b), (rows * width).div_ceil(1024)),
        deps,
        |d| {
            SpeechGatherRowsArgs {
                out,
                table,
                index,
                dyn_state,
                rows,
                width,
                table_rows: vocab,
                mode: 0,
                count_scale: 1,
                row_stride: 0,
                flags,
            }
            .apply(d);
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn q8_dyn(
    b: &mut Builder,
    out: u32,
    x: u32,
    linear: LinearWeights<'_>,
    res: Option<(u32, f32)>,
    m: u32,
    n: u32,
    k: u32,
    path: u32,
    dyn_state: Option<u32>,
    deps: &[u32],
) -> u32 {
    let w = b.tensor(linear.weight, u64::from(n) * u64::from(k / 32) * 34);
    let bias = b.tensor(linear.bias, u64::from(n) * 4);
    b.emit(DevOp::Q8GemmF32, b.all(), deps, |d| {
        SpeechQ8GemmArgs {
            out,
            x,
            weight: w,
            bias: Some(bias),
            residual: res,
            dyn_state,
            m,
            n,
            k,
            activation: 0,
            a_row0: 0,
            weight_stride: 0,
            column_offset: 0,
            path,
        }
        .apply(d);
    })
}

#[allow(clippy::too_many_arguments)]
fn store_rows_direct(
    b: &mut Builder,
    state: u32,
    rows: u32,
    slot: u32,
    ones: u32,
    items: u32,
    width: u32,
    slots: u32,
    dyn_state: Option<u32>,
    deps: &[u32],
) -> u32 {
    b.emit(
        DevOp::StreamTailF32,
        repeated(n_cu(b), (items * width).div_ceil(2048)),
        deps,
        |d| {
            SpeechStreamTailArgs {
                out: None,
                src: rows,
                cache: state,
                slot,
                shift: Some(ones),
                pos: Some(ones),
                dyn_state,
                items,
                tail: 1,
                rows: 1,
                width,
                src_stride: width,
                mode_flags: 0,
                dst_stride: width,
                mode: 4,
                slots,
            }
            .apply(d);
        },
    )
}

/// Ada (`sm_89`) device-resident multi-step RNNT greedy decode loop (`batch.decode.loop.{B}`):
/// unrolls `steps_k` chained `[dyn_predict -> dyn_joint_argmax -> rnnt_decode_advance]` steps
/// in one persistent GPU launch.
#[allow(clippy::too_many_arguments)]
fn emit_batched_decode_loop_ada(
    b: &mut Builder,
    s: RnntSpec,
    w: &RnntWeights<'_>,
    g: BatchGeometry,
    items: u32,
    window_w: u32,
    steps_k: u32,
    blank_id: u32,
    max_symbols_per_frame: u32,
    weight_fmt: u32,
) {
    let cu = n_cu(b);
    let dec_state_u32s =
        speech_rnnt_decode_state_u32s(g.items as usize, DEC_LOOP_MAX_TOKS as usize) as u32;
    let dec_state = b.tensor(BATCH_DEC_STATE, u64::from(dec_state_u32s) * 4);
    let token = b.tensor(BATCH_TOKEN, u64::from(g.items) * 4);
    let state_index = b.tensor(BATCH_STATE_INDEX, u64::from(g.items) * 4);
    let slot = b.tensor(BATCH_SLOT, u64::from(g.items) * 4);
    let row_index = b.tensor(BATCH_ROW_INDEX, u64::from(g.rows) * 4);
    let row_slot = b.tensor(BATCH_ROW_SLOT, u64::from(g.rows) * 4);
    let ids = b.tensor(BATCH_IDS, u64::from(g.rows) * 4);
    let max_joint_rows = (items * window_w).min(g.rows);

    let mut prev_dep = None;
    for _ in 0..steps_k {
        let pred_deps = emit_batched_predictor_ada(b, s, w, g, items, Some(dec_state), prev_dep);
        let joint_done = emit_batched_joint_ada(
            b,
            s,
            w,
            g,
            max_joint_rows,
            weight_fmt,
            Some(dec_state),
            &pred_deps,
        );
        let adv = b.emit(DevOp::ArgmaxF32, repeated(cu, 1), &[joint_done], |d| {
            SpeechRnntDecodeAdvanceArgs {
                dec_state,
                ids,
                pred_token: token,
                pred_state_idx: state_index,
                pred_slot: slot,
                row_index,
                row_slot,
                max_items: items,
                max_joint_rows,
                blank_id,
                max_sym: max_symbols_per_frame,
                window_w,
                scratch_slot: g.slots - 1,
                max_toks: DEC_LOOP_MAX_TOKS,
            }
            .apply(d);
        });
        prev_dep = Some(adv);
    }
}

/// Ada (`sm_89`) 58-SM Tensor Core fused batched joint + register argmax (zero logit HBM writes,
/// typed ABI emit via `SpeechRnntJointArgmaxPartArgs` + `SpeechRnntJointArgmaxReduceArgs`).
#[allow(clippy::too_many_arguments)]
fn emit_batched_joint_ada(
    b: &mut Builder,
    s: RnntSpec,
    w: &RnntWeights<'_>,
    g: BatchGeometry,
    rows: u32,
    weight_fmt: u32,
    dyn_state: Option<u32>,
    deps: &[u32],
) -> u32 {
    let jw = s.joint_width;
    let cu = n_cu(b);
    let encoder = b.tensor(BATCH_ENCODER, bytes3(g.encoder_rows, jw, 4));
    let predictor = b.tensor(BATCH_PREDICTOR, bytes3(g.slots, jw, 4));
    let row_index = b.tensor(BATCH_ROW_INDEX, u64::from(g.rows) * 4);
    let row_slot = b.tensor(BATCH_ROW_SLOT, u64::from(g.rows) * 4);
    let ids = b.tensor(BATCH_IDS, u64::from(g.rows) * 4);
    let w_bytes = match weight_fmt {
        packet::dev::SPEECH_JOINT_WEIGHT_Q8_PLANAR => {
            u64::from(s.vocabulary) * u64::from(jw / 32) * 34
        }
        packet::dev::SPEECH_JOINT_WEIGHT_BF16 => u64::from(s.vocabulary) * u64::from(jw) * 2,
        packet::dev::SPEECH_JOINT_WEIGHT_F32 => u64::from(s.vocabulary) * u64::from(jw) * 4,
        _ => ((u64::from(s.vocabulary) * u64::from(jw) + 15) & !15) + u64::from(s.vocabulary) * 4,
    };
    let w_out = b.tensor(w.output.weight, w_bytes);
    let b_out = b.tensor(w.output.bias, u64::from(s.vocabulary) * 4);
    let bm_large = if matches!(
        weight_fmt,
        packet::dev::SPEECH_JOINT_WEIGHT_BF16 | packet::dev::SPEECH_JOINT_WEIGHT_F32
    ) && jw <= 640
    {
        64
    } else {
        0
    };
    let bm = if bm_large > 16 && rows > 16 {
        bm_large
    } else {
        16
    };
    let bn = if bm == 64 && weight_fmt == packet::dev::SPEECH_JOINT_WEIGHT_BF16 {
        64
    } else {
        128
    };
    let tiles_m = rows.div_ceil(bm);
    let max_splits = s.vocabulary.div_ceil(bn).min(cu);
    let n_splits = if dyn_state.is_some() {
        max_splits
    } else if tiles_m < cu {
        (cu / tiles_m).clamp(1, max_splits)
    } else {
        1
    };
    let blocks = if dyn_state.is_some() {
        cu
    } else {
        (tiles_m * n_splits).clamp(1, cu)
    };
    if n_splits == 1 {
        b.emit(DevOp::ArgmaxF32, repeated(cu, blocks), deps, |d| {
            SpeechRnntJointArgmaxPartArgs {
                out: ids,
                encoder,
                predictor,
                row_index,
                row_slot,
                w_out_fp8: w_out,
                b_out,
                dyn_state,
                rows,
                vocab: s.vocabulary,
                joint_width: jw,
                n_splits: 1,
                enc_rows: g.encoder_rows,
                slots: g.slots,
                weight_fmt,
            }
            .apply(d);
        })
    } else {
        // Tiny partial argmax buffer: [g.rows, max_splits] x 8 B (~950 KB vs 107 MB FP32 logits!).
        let partials = b.tensor(
            "act.rnnt.batch.argmax_part",
            u64::from(g.rows) * u64::from(max_splits) * 8,
        );
        let part = b.emit(DevOp::ArgmaxF32, repeated(cu, blocks), deps, |d| {
            SpeechRnntJointArgmaxPartArgs {
                out: partials,
                encoder,
                predictor,
                row_index,
                row_slot,
                w_out_fp8: w_out,
                b_out,
                dyn_state,
                rows,
                vocab: s.vocabulary,
                joint_width: jw,
                n_splits,
                enc_rows: g.encoder_rows,
                slots: g.slots,
                weight_fmt,
            }
            .apply(d);
        });
        b.emit(
            DevOp::ArgmaxF32,
            repeated(cu, rows.div_ceil(256).max(1)),
            &[part],
            |d| {
                SpeechRnntJointArgmaxReduceArgs {
                    out_ids: ids,
                    partials,
                    dyn_state,
                    rows,
                    n_splits,
                    bm_large,
                }
                .apply(d);
            },
        )
    }
}

/// `out[r] = table[index[r]]` (zeros past `table_rows`) for `rows` rows of `width`; flags: 1 = f16
/// table, 2 = add to `out`.
#[allow(clippy::too_many_arguments)]
fn gather(
    b: &mut Builder,
    out: u32,
    table: u32,
    index: u32,
    rows: u32,
    width: u32,
    table_rows: u32,
    flags: u32,
    deps: &[u32],
) -> u32 {
    b.emit(
        DevOp::GatherRowsF32,
        repeated(n_cu(b), (rows * width).div_ceil(2048)),
        deps,
        |d| {
            SpeechGatherRowsArgs {
                out,
                table,
                index,
                dyn_state: None,
                rows,
                width,
                table_rows,
                mode: 1,
                count_scale: 1,
                row_stride: 1,
                flags,
            }
            .apply(d);
        },
    )
}

/// `state[slot[r]] = rows[r]` for `items` rows of `width`: a [`DevOp::StreamTailF32`] gather of
/// `[state row | new row]` into the scratch `z`, then its store of `z`'s second row.
#[allow(clippy::too_many_arguments)]
fn store_rows(
    b: &mut Builder,
    z: u32,
    state: u32,
    rows: u32,
    slot: u32,
    ones: u32,
    items: u32,
    width: u32,
    slots: u32,
    deps: &[u32],
    previous: Option<u32>,
) -> u32 {
    let deps: Vec<_> = deps.iter().copied().chain(previous).collect();
    let gathered = b.emit(
        DevOp::StreamTailF32,
        repeated(n_cu(b), (items * 2 * width).div_ceil(2048)),
        &deps,
        |d| {
            SpeechStreamTailArgs {
                out: Some(z),
                src: rows,
                cache: state,
                slot,
                shift: Some(ones),
                pos: Some(ones),
                dyn_state: None,
                items,
                tail: 1,
                rows: 1,
                width,
                src_stride: width,
                mode_flags: 0,
                dst_stride: width,
                mode: 0,
                slots,
            }
            .apply(d);
        },
    );
    b.emit(
        DevOp::StreamTailF32,
        repeated(n_cu(b), (items * width).div_ceil(2048)),
        &[gathered],
        |d| {
            SpeechStreamTailArgs {
                out: None,
                src: z,
                cache: state,
                slot,
                shift: Some(ones),
                pos: None,
                dyn_state: None,
                items,
                tail: 1,
                rows: 1,
                width,
                src_stride: width,
                mode_flags: 0,
                dst_stride: 0,
                mode: 1,
                slots,
            }
            .apply(d);
        },
    )
}

fn argmax(b: &mut Builder, ids: u32, logits: u32, rows: u32, width: u32, dep: u32) -> u32 {
    b.emit(DevOp::ArgmaxF32, repeated(n_cu(b), rows), &[dep], |d| {
        SpeechArgmaxArgs {
            out_ids: ids,
            logits,
            rows,
            width,
        }
        .apply(d);
    })
}

fn dense(
    b: &mut Builder,
    out: u32,
    input: u32,
    w: LinearWeights<'_>,
    m: u32,
    n: u32,
    k: u32,
    act: u32,
    implicit_onehot: Option<(u32, u32)>,
    dep: Option<u32>,
) -> u32 {
    let stored_k = implicit_onehot.map_or(k, |(weight_stride, _)| weight_stride);
    let weight = b.tensor(w.weight, bytes3(n, stored_k, 4));
    let bias = b.tensor(w.bias, u64::from(n) * 4);
    b.emit(
        DevOp::DenseGemmF32,
        b.all(),
        &dep.into_iter().collect::<Vec<_>>(),
        |d| {
            SpeechDenseGemmArgs {
                out,
                x: input,
                weight,
                bias: Some(bias),
                m,
                n,
                k,
                activation: act,
                implicit_onehot,
            }
            .apply(d);
        },
    )
}

/// `Q8GemmF32` kernel path (`i7`): by row count, or the GEMV walk at any row count.
const Q8_BY_ROWS: u32 = 0;
const Q8_GEMV: u32 = 1;

#[allow(clippy::too_many_arguments)]
fn q8(
    b: &mut Builder,
    out: u32,
    input: u32,
    w: LinearWeights<'_>,
    m: u32,
    n: u32,
    k: u32,
    path: u32,
    dep: Option<u32>,
) -> u32 {
    let weight = b.tensor(w.weight, u64::from(n) * u64::from(k / 32) * 34);
    let bias = b.tensor(w.bias, u64::from(n) * 4);
    b.emit(
        DevOp::Q8GemmF32,
        // The GEMV walk (at most 8 rows by row count) strides columns over warps: every CU takes a
        // share.
        repeated(
            n_cu(b),
            if path == Q8_GEMV || m <= 8 {
                n_cu(b)
            } else {
                m.div_ceil(64) * n.div_ceil(64)
            },
        ),
        &dep.into_iter().collect::<Vec<_>>(),
        |d| {
            SpeechQ8GemmArgs {
                out,
                x: input,
                weight,
                bias: Some(bias),
                residual: None,
                dyn_state: None,
                m,
                n,
                k,
                activation: 0,
                a_row0: 0,
                weight_stride: 0,
                column_offset: 0,
                path,
            }
            .apply(d);
        },
    )
}

fn state(b: &mut Builder, kind: &str, bank: usize, layer: usize, width: u32) -> u32 {
    b.tensor(
        &format!("state.rnnt.{kind}.{bank}.{layer}"),
        u64::from(width) * 4,
    )
}
fn initialize_states(tensors: &mut [TensorDecl]) {
    for t in tensors
        .iter_mut()
        .filter(|t| t.name.starts_with("state.rnnt."))
    {
        t.init = Some(vec![0; t.bytes as usize]);
    }
}
fn bytes3(a: u32, b: u32, c: u32) -> u64 {
    u64::from(a) * u64::from(b) * u64::from(c)
}
fn n_cu(b: &Builder) -> u32 {
    b.n_cu()
}
fn repeated(n_cu: u32, blocks: u32) -> Vec<u32> {
    (0..blocks.max(1)).map(|i| i % n_cu).collect()
}

fn joint_batches(maximum: u32) -> Vec<u32> {
    let mut batches = Vec::new();
    let mut batch = 1;
    while batch <= maximum {
        batches.push(batch);
        let Some(next) = batch.checked_mul(2) else {
            break;
        };
        batch = next;
    }
    if batches.last().copied() != Some(maximum) {
        batches.push(maximum);
    }
    batches
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowering_builds_encoder_two_bank_predictor_and_joint_programs() {
        let lstm = [
            LstmWeights {
                input: LinearWeights {
                    weight: "lstm.ih.0",
                    bias: "lstm.ib.0",
                },
                recurrent: LinearWeights {
                    weight: "lstm.hh.0",
                    bias: "lstm.hb.0",
                },
            },
            LstmWeights {
                input: LinearWeights {
                    weight: "lstm.ih.1",
                    bias: "lstm.ib.1",
                },
                recurrent: LinearWeights {
                    weight: "lstm.hh.1",
                    bias: "lstm.hb.1",
                },
            },
        ];
        let weights = RnntWeights {
            prompt_in: LinearWeights {
                weight: "prompt.in.weight",
                bias: "prompt.in.bias",
            },
            prompt_out: LinearWeights {
                weight: "prompt.out.weight",
                bias: "prompt.out.bias",
            },
            encoder: LinearWeights {
                weight: "joint.enc.weight",
                bias: "joint.enc.bias",
            },
            embedding: "embed.weight",
            lstm: &lstm,
            predictor: LinearWeights {
                weight: "joint.pred.weight",
                bias: "joint.pred.bias",
            },
            output: LinearWeights {
                weight: "joint.out.weight",
                bias: "joint.out.bias",
            },
        };
        let mut packets = lower(
            RnntSpec {
                frames: 3,
                encoder_width: 32,
                prompt_count: 4,
                prompt_width: 64,
                vocabulary: 64,
                durations: 0,
                predictor_width: 32,
                joint_width: 32,
                joint_batch: 3,
            },
            &weights,
            4,
        )
        .unwrap();
        assert_eq!(packets.model.progs.len(), 9);
        assert_eq!(packets.predictor_programs, [1, 2]);
        assert_eq!(
            packets.joint_programs,
            [
                RnntJointPrograms {
                    frames: 1,
                    banks: [3, 4]
                },
                RnntJointPrograms {
                    frames: 2,
                    banks: [5, 6]
                },
                RnntJointPrograms {
                    frames: 3,
                    banks: [7, 8]
                }
            ]
        );
        assert_eq!(
            packets
                .model
                .tensors
                .iter()
                .filter(|tensor| tensor.name.starts_with("state.rnnt."))
                .count(),
            8
        );
        assert!(packets
            .model
            .tensors
            .iter()
            .filter(|tensor| tensor.name.starts_with("state.rnnt."))
            .all(|tensor| tensor
                .init
                .as_ref()
                .is_some_and(|bytes| bytes.iter().all(|&b| b == 0))));
        assert!(packets
            .model
            .progs
            .iter()
            .flat_map(|program| &program.insts)
            .all(|inst| {
                matches!(
                    DevOp::from_u16(inst.op),
                    Some(
                        DevOp::DenseGemmF32
                            | DevOp::Q8GemmF32
                            | DevOp::EmbedF16F32
                            | DevOp::ScaledAddF32
                            | DevOp::LstmCellF32
                            | DevOp::BroadcastAddF32
                            | DevOp::ReluF32
                            | DevOp::ArgmaxF32
                    )
                )
            }));
        let bucket = lower(
            RnntSpec {
                frames: 3,
                encoder_width: 32,
                prompt_count: 4,
                prompt_width: 64,
                vocabulary: 64,
                durations: 0,
                predictor_width: 32,
                joint_width: 32,
                joint_batch: 3,
            },
            &weights,
            4,
        )
        .unwrap();
        let tensor_count = packets.model.tensors.len();
        packets.merge_encoder_bucket(6, bucket).unwrap();
        assert_eq!(packets.model.tensors.len(), tensor_count);
        assert_eq!(packets.model.progs.len(), 10);
        packets
            .embed_log_mel_frontend(
                LogMelSpec {
                    sample_rate: 16_000,
                    fft: 8,
                    window: 6,
                    hop: 4,
                    bins: 2,
                    preemphasis: 0.97,
                    center_window: true,
                    periodic_hann: false,
                    normalize_per_feature: true,
                    mask_invalid_frames: true,
                    log_guard: 0.25,
                    min_samples: 8,
                    max_samples: 39,
                },
                &[1.0; 10],
            )
            .unwrap();
        let section = packets
            .pipeline_section_with_frame_transform(63, 10, 0, 10, &[[3, 2, 1, 0], [3, 2, 1, 1]], 1)
            .unwrap();
        let metadata: plow_asset::packet_pipeline::PacketPipelines =
            serde_json::from_slice(&section.data).unwrap();
        assert_eq!(metadata.pipelines[0].driver, "rnnt.greedy.v1");
        assert_eq!(metadata.pipelines[0].programs["encoder.0"], 0);
        assert_eq!(metadata.pipelines[0].programs["joint.1.3"], 8);
        assert_eq!(metadata.pipelines[0].parameters["frames"], 3);
        assert_eq!(metadata.pipelines[0].parameters["audio.frontend.kind"], 1);
        assert_eq!(
            metadata.pipelines[0].tensors["audio.frontend.filterbank"].shape,
            [2, 5]
        );
        assert_eq!(
            metadata.pipelines[0]
                .tensors
                .keys()
                .filter(|role| role.starts_with("predictor.state."))
                .count(),
            8
        );
        assert_eq!(metadata.pipelines[0].parameters["input_frames"], 10);
        assert_eq!(metadata.pipelines[0].programs["encoder.6.0"], 9);
        assert_eq!(metadata.pipelines[0].programs["encoder.10.0"], 0);
        assert_eq!(metadata.pipelines[0].parameters["frame_transform.count"], 2);
        assert_eq!(
            metadata.pipelines[0].parameters["frame_transform.1.stride"],
            2
        );
        assert_eq!(
            metadata.pipelines[0].parameters["frame_transform.trailing_frames"],
            1
        );

        let mut prefix_builder = Builder::new(4);
        let prefix_io = prefix_builder.tensor("prefix.io", bytes3(3, 32, 4));
        let prefix_program = prefix_builder.finish();
        let prefix_tensors = prefix_program.tensors.clone();
        let appended = append(
            RnntSpec {
                frames: 3,
                encoder_width: 32,
                prompt_count: 4,
                prompt_width: 64,
                vocabulary: 64,
                durations: 0,
                predictor_width: 32,
                joint_width: 32,
                joint_batch: 3,
            },
            &weights,
            PacketPrefix {
                model: Model {
                    n_cu: 4,
                    target: 0,
                    tensors: prefix_tensors,
                    progs: vec![prefix_program],
                    prog_t: vec![3],
                    kv_row_insts: vec![],
                    gen: vec![],
                },
                programs: vec![0],
                input: prefix_io,
                output: prefix_io,
                input_shape: vec![3, 32],
            },
            2,
        )
        .unwrap();
        assert_eq!(appended.encoder_programs, [0, 1]);
        let fused = appended.model.progs[1]
            .insts
            .iter()
            .find(|inst| DevOp::from_u16(inst.op) == Some(DevOp::DenseGemmF32))
            .unwrap();
        assert_eq!(fused.i[2], 32);
        assert_eq!(fused.i[5], 36);
        assert_eq!(fused.i[6], 34);
        let section = appended.pipeline_section(63, 10, 2).unwrap();
        let metadata: plow_asset::packet_pipeline::PacketPipelines =
            serde_json::from_slice(&section.data).unwrap();
        assert_eq!(metadata.pipelines[0].programs["encoder.0"], 0);
        assert_eq!(metadata.pipelines[0].programs["encoder.1"], 1);
        assert_eq!(metadata.pipelines[0].tensors["input"].name, "prefix.io");
        assert_eq!(metadata.pipelines[0].parameters["host_prompt"], 0);
        assert!(appended.pipeline_section(63, 10, 1).is_err());

        // Unprompted TDT (Parakeet): the prefix output feeds the joint projection directly, and
        // the joint splits each row into token and duration logits with an argmax each.
        let prefix = || {
            let mut prefix_builder = Builder::new(4);
            let prefix_io = prefix_builder.tensor("prefix.io", bytes3(3, 32, 4));
            let prefix_program = prefix_builder.finish();
            PacketPrefix {
                model: Model {
                    n_cu: 4,
                    target: 0,
                    tensors: prefix_program.tensors.clone(),
                    progs: vec![prefix_program],
                    prog_t: vec![3],
                    kv_row_insts: vec![],
                    gen: vec![],
                },
                programs: vec![0],
                input: prefix_io,
                output: prefix_io,
                input_shape: vec![3, 32],
            }
        };
        let tdt = RnntSpec {
            prompt_count: 0,
            prompt_width: 0,
            durations: 5,
            ..appended.spec
        };
        assert!(append(tdt, &weights, prefix(), 1).is_err());
        let mut tdt_packets = append(tdt, &weights, prefix(), 0).unwrap();
        let encoder_ops: Vec<_> = tdt_packets.model.progs[1]
            .insts
            .iter()
            .map(|i| DevOp::from_u16(i.op).unwrap())
            .collect();
        assert_eq!(encoder_ops, [DevOp::Q8GemmF32]);
        let joint = &tdt_packets.model.progs[tdt_packets.joint_programs[2].banks[0]];
        let ops: Vec<_> = joint
            .insts
            .iter()
            .map(|i| DevOp::from_u16(i.op).unwrap())
            .collect();
        assert_eq!(
            ops,
            [
                DevOp::BroadcastAddF32,
                DevOp::ReluF32,
                DevOp::Q8GemmF32,
                DevOp::CopyColsF32,
                DevOp::ArgmaxF32,
                DevOp::CopyColsF32,
                DevOp::ArgmaxF32
            ]
        );
        assert_eq!(joint.insts[2].i[1], 64 + 5);
        assert_eq!(&joint.insts[5].i[..7], &[1, 3, 5, 69, 64, 5, 0]);
        assert!(
            tdt_packets.pipeline_section(63, 10, 0).is_err(),
            "durations must be set first"
        );
        assert!(tdt_packets.set_tdt_durations(&[0, 1, 2]).is_err());
        tdt_packets.set_tdt_durations(&[0, 1, 2, 3, 4]).unwrap();
        let section = tdt_packets.pipeline_section(63, 10, 0).unwrap();
        let metadata: plow_asset::packet_pipeline::PacketPipelines =
            serde_json::from_slice(&section.data).unwrap();
        let pipeline = &metadata.pipelines[0];
        assert_eq!(
            pipeline.tensors["joint.duration_ids"].name,
            "act.rnnt.duration_ids"
        );
        assert_eq!(pipeline.parameters["tdt.durations"], 5);
        assert_eq!(pipeline.parameters["tdt.duration.4"], 4);
        assert_eq!(pipeline.parameters["prompt_count"], 0);
    }

    fn linear(name: &'static str) -> LinearWeights<'static> {
        LinearWeights {
            weight: name,
            bias: name,
        }
    }

    static LSTM: [LstmWeights<'static>; 2] = [
        LstmWeights {
            input: LinearWeights {
                weight: "lstm.ih.0",
                bias: "lstm.ib.0",
            },
            recurrent: LinearWeights {
                weight: "lstm.hh.0",
                bias: "lstm.hb.0",
            },
        },
        LstmWeights {
            input: LinearWeights {
                weight: "lstm.ih.1",
                bias: "lstm.ib.1",
            },
            recurrent: LinearWeights {
                weight: "lstm.hh.1",
                bias: "lstm.hb.1",
            },
        },
    ];

    #[test]
    fn batched_decode_shares_the_batch_one_kernel_paths() {
        let weights = RnntWeights {
            prompt_in: linear("prompt.in"),
            prompt_out: linear("prompt.out"),
            encoder: linear("joint.enc"),
            embedding: "embed.weight",
            lstm: &LSTM,
            predictor: linear("joint.pred"),
            output: linear("joint.out"),
        };
        let spec = RnntSpec {
            frames: 3,
            encoder_width: 32,
            prompt_count: 4,
            prompt_width: 64,
            vocabulary: 64,
            durations: 0,
            predictor_width: 32,
            joint_width: 32,
            joint_batch: 3,
        };
        let mut packets = lower(spec, &weights, 4).unwrap();
        assert!(packets
            .add_batched_decode(&weights, 1, 6, &[1, 2], &[1, 4])
            .is_err());
        assert!(packets
            .add_batched_decode(&weights, 3, 6, &[2, 1], &[1, 4])
            .is_err());
        packets
            .add_batched_decode(&weights, 3, 6, &[1, 2], &[1, 4])
            .unwrap();
        assert!(packets
            .add_batched_decode(&weights, 3, 6, &[1, 2], &[1, 4])
            .is_err());
        assert_eq!(packets.model.progs.len(), 13);

        let ops = |program: usize| -> Vec<DevOp> {
            packets.model.progs[program]
                .insts
                .iter()
                .map(|inst| DevOp::from_u16(inst.op).unwrap())
                .collect()
        };
        let q8_paths = |program: usize| -> Vec<u32> {
            packets.model.progs[program]
                .insts
                .iter()
                .filter(|inst| DevOp::from_u16(inst.op) == Some(DevOp::Q8GemmF32))
                .map(|inst| inst.i[7])
                .collect()
        };
        assert_eq!(q8_paths(0), [Q8_BY_ROWS]);
        for program in 1..13 {
            assert!(q8_paths(program).iter().all(|&path| path == Q8_GEMV));
        }
        use DevOp::{GatherRowsF32 as Gather, StreamTailF32 as Tail};
        let layer = [
            Gather,
            Gather,
            DevOp::Q8GemmF32,
            DevOp::Q8GemmF32,
            DevOp::ScaledAddF32,
            DevOp::LstmCellF32,
            Tail,
            Tail,
            Tail,
            Tail,
        ];
        let predictor: Vec<_> = [Gather]
            .into_iter()
            .chain(layer)
            .chain(layer)
            .chain([DevOp::Q8GemmF32, Tail, Tail])
            .collect();
        assert_eq!(ops(9), predictor);
        assert_eq!(ops(10), predictor);
        assert_eq!(
            ops(12),
            [
                Gather,
                Gather,
                DevOp::ReluF32,
                DevOp::Q8GemmF32,
                DevOp::ArgmaxF32
            ]
        );
        let joint = &packets.model.progs[12].insts;
        // Encoder rows past the table and slots past the scratch slot read as zeros.
        assert_eq!(joint[0].i, [4, 32, 6, 1, 1, 1, 0, 0]);
        assert_eq!(joint[1].i, [4, 32, 3, 1, 1, 1, 0, 2]);
        let ones = packets
            .model
            .tensors
            .iter()
            .find(|t| t.name == BATCH_ONES)
            .unwrap();
        assert_eq!(
            ones.init.as_deref(),
            Some(&1u32.to_ne_bytes().repeat(2)[..])
        );
        let weights: Vec<_> = packets
            .model
            .tensors
            .iter()
            .filter(|t| packet::names::is_checkpoint_weight(&t.name))
            .map(|t| t.name.as_str())
            .collect();
        assert!(
            weights.iter().all(|name| !name.contains("batch")),
            "batched decode tensors are looked up in the checkpoint: {weights:?}"
        );

        let section = packets.pipeline_section(63, 10, 0).unwrap();
        let metadata: plow_asset::packet_pipeline::PacketPipelines =
            serde_json::from_slice(&section.data).unwrap();
        let pipeline = &metadata.pipelines[0];
        assert_eq!(pipeline.programs["batch.predict.2"], 10);
        assert_eq!(pipeline.programs["batch.joint.4"], 12);
        assert_eq!(pipeline.tensors["batch.token"].shape, [2]);
        assert_eq!(pipeline.tensors["batch.ids"].shape, [4]);
        assert_eq!(pipeline.tensors["batch.encoder"].shape, [6, 32]);
        assert_eq!(pipeline.parameters["batch.slots"], 3);
        assert_eq!(pipeline.parameters["batch.encoder_rows"], 6);
        assert_eq!(
            pipeline
                .tensors
                .keys()
                .filter(|role| role.starts_with("predictor.state."))
                .count(),
            8,
            "slot state stays out of the batch-1 predictor state"
        );
    }

    #[test]
    fn chunk_stream_pins_tiles_and_publishes_its_roles() {
        use crate::asr_subsampling::{
            lower_items, Conv2dStage, ConvActivation, ConvKind, ConvWeight, Projection,
            SubsamplingSpec,
        };
        use crate::conv2d::ConvLayout;
        let weights = RnntWeights {
            prompt_in: linear("prompt.in"),
            prompt_out: linear("prompt.out"),
            encoder: linear("joint.enc"),
            embedding: "embed.weight",
            lstm: &LSTM,
            predictor: linear("joint.pred"),
            output: linear("joint.out"),
        };
        let spec = RnntSpec {
            frames: 3,
            encoder_width: 32,
            prompt_count: 4,
            prompt_width: 64,
            vocabulary: 64,
            durations: 0,
            predictor_width: 32,
            joint_width: 32,
            joint_batch: 3,
        };
        // One ReLU standing in for an encoder program: `rows` x 32 from `input` to `output`.
        let stand_in = |input: &str, output: &str, rows: u32| -> PacketPrefix {
            let mut b = builder(4, Vec::new());
            let i = b.tensor(input, bytes3(rows, 32, 4));
            let o = b.tensor(output, bytes3(rows, 32, 4));
            b.emit(DevOp::ReluF32, b.all(), &[], |d| {
                d.t[..2].copy_from_slice(&[o, i]);
                d.i[0] = rows * 32;
            });
            let tensors = b.tensors();
            PacketPrefix {
                model: Model {
                    n_cu: 4,
                    target: 0,
                    tensors,
                    progs: vec![b.finish()],
                    prog_t: vec![rows],
                    kv_row_insts: Vec::new(),
                    gen: Vec::new(),
                },
                programs: vec![0],
                input: i,
                output: o,
                input_shape: vec![u64::from(rows), 32],
            }
        };
        let mut packets = append(spec, &weights, stand_in("in.test", "act.test.x", 3), 0).unwrap();
        let stage =
            |name, kernel, stride, pad: (u32, u32), channels: (u32, u32), layout| Conv2dStage {
                weight: name,
                bias: name,
                kernel,
                stride,
                width_stride: 0,
                pad_before: pad.0,
                pad_after: pad.1,
                input_channels: channels.0,
                output_channels: channels.1,
                kind: ConvKind::Standard,
                activation: ConvActivation::Relu,
                output_layout: layout,
                weight_type: ConvWeight::F16,
            };
        let stages = [
            stage("conv.0", 3, 2, (2, 1), (1, 32), ConvLayout::ChannelsLast),
            stage(
                "conv.1",
                1,
                1,
                (0, 0),
                (32, 32),
                ConvLayout::FrameChannelsWidth,
            ),
        ];
        // 8 mel frames subsample to 5 rows, 12 to 7; a step keeps 2 rows per stream.
        let subsample = |input_frames, items| {
            let spec = SubsamplingSpec {
                input_frames,
                input_width: 7,
            };
            let projection = Projection {
                weight: "projection.weight",
                bias: "projection.bias",
                output_width: 32,
            };
            lower_items(spec, &stages, projection, 4, items).unwrap()
        };
        let rung = |items| ChunkRung {
            items,
            first: subsample(8, items),
            next: subsample(12, items),
            step: stand_in(CHUNK_INPUTS.staging, "act.chunk.x", items * 2),
        };
        let geometry = ChunkGeometry {
            rows: 2,
            left_rows: 4,
            slots: 3,
            first_input_frames: 8,
            step_input_frames: 12,
            history_input_frames: 4,
            step_keep_row0: 2,
            encoder_row0: 6,
            predictor_slot0: 2,
        };
        let init = stand_in("act.test.table", "act.stream.position.0", 1).model;
        packets
            .add_chunk_stream(
                ChunkKind::Live,
                geometry,
                init,
                vec![rung(1), rung(2)],
                &weights,
            )
            .unwrap();
        // Uploads: 6 rows per step in the same slots; 12 mel frames subsample to 7 rows, 16 to 9.
        let upload = ChunkGeometry {
            rows: 6,
            first_input_frames: 12,
            step_input_frames: 16,
            ..geometry
        };
        let upload_rung = ChunkRung {
            items: 1,
            first: subsample(12, 1),
            next: subsample(16, 1),
            step: stand_in(UPLOAD_INPUTS.staging, "act.chunk.x", 6),
        };
        let upload_init = || stand_in("act.test.table", "act.upload.position.0", 1).model;
        assert!(packets
            .add_chunk_stream(
                ChunkKind::Upload,
                ChunkGeometry { slots: 4, ..upload },
                upload_init(),
                vec![upload_rung],
                &weights
            )
            .is_err());
        let upload_rung = ChunkRung {
            items: 1,
            first: subsample(12, 1),
            next: subsample(16, 1),
            step: stand_in(UPLOAD_INPUTS.staging, "act.chunk.x", 6),
        };
        packets
            .add_chunk_stream(
                ChunkKind::Upload,
                upload,
                upload_init(),
                vec![upload_rung],
                &weights,
            )
            .unwrap();

        let section = packets.pipeline_section(63, 10, 0).unwrap();
        let metadata: plow_asset::packet_pipeline::PacketPipelines =
            serde_json::from_slice(&section.data).unwrap();
        let pipeline = &metadata.pipelines[0];
        let program = |role: &str| &packets.model.progs[pipeline.programs[role] as usize];
        let name = |t: u32| packets.model.tensors[t as usize].name.as_str();
        let chunk: Vec<_> = pipeline
            .programs
            .keys()
            .filter(|role| role.starts_with("chunk.") && *role != "chunk.init")
            .collect();
        assert_eq!(chunk.len(), 2 * 3 * 3);
        let paths: Vec<_> = chunk
            .iter()
            .flat_map(|role| &program(role).insts)
            .filter(|inst| DevOp::from_u16(inst.op) == Some(DevOp::Q8GemmF32))
            .map(|inst| inst.i[7])
            .collect();
        // Each rung's two window projections and its joint encoder projection.
        assert_eq!(paths, [Q8_TILES; 6]);
        let [first_input, next_input] = ChunkKind::Live.windows();
        assert_eq!(name(program("chunk.first.2.0").insts[0].t[1]), first_input);
        assert_eq!(name(program("chunk.next.2.0").insts[0].t[1]), next_input);
        // First windows' rows 0.. into the staging's first half, later windows' rows 2.. into
        // the second.
        let first = &program("chunk.first.2.2").insts[0];
        assert_eq!(
            (first.i, first.j),
            ([2, 2, 32, 32, 0, 32, 0, 0], [5 * 32, 2 * 32])
        );
        let next = &program("chunk.next.2.2").insts[0];
        assert_eq!(
            (next.i, next.j),
            ([2, 2, 32, 32, 64, 32, 128, 0], [7 * 32, 2 * 32])
        );
        assert_eq!(name(next.t[0]), CHUNK_INPUTS.staging);
        // The joint rows go to the batched decode's table from row 6, off the batch-1 tensors.
        let copy = &program("chunk.step.2.2").insts[0];
        assert_eq!(copy.i, [1, 4, 32, 32, 0, 32, 6 * 32, 0]);
        assert_eq!(
            (name(copy.t[0]), name(copy.t[1])),
            (BATCH_ENCODER, CHUNK_JOINT)
        );
        let bytes = |n: &str| {
            packets
                .model
                .tensors
                .iter()
                .find(|t| t.name == n)
                .unwrap()
                .bytes
        };
        assert_eq!(bytes("act.rnnt.encoder_joint"), bytes3(3, 32, 4));
        // The upload step's 6 rows from row 6 outgrow the live streams' 4.
        assert_eq!(bytes(BATCH_ENCODER), bytes3(6 + 6, 32, 4));
        let shift = packets
            .model
            .tensors
            .iter()
            .find(|t| t.name == CHUNK_INPUTS.shift)
            .unwrap();
        assert_eq!(
            shift.init.as_deref(),
            Some(&2u32.to_ne_bytes().repeat(2)[..])
        );
        assert_eq!(pipeline.tensors["chunk.input.first"].shape, [2, 8, 7]);
        assert_eq!(pipeline.tensors["chunk.input.next"].shape, [2, 12, 7]);
        assert_eq!(pipeline.tensors["chunk.index"].shape, [4]);
        assert_eq!(pipeline.tensors["chunk.slot"].shape, [2]);
        assert_eq!(pipeline.parameters["chunk.next_row0"], 4);
        assert_eq!(pipeline.parameters["chunk.predictor_slot0"], 2);
        // The upload geometry: its own windows, row tables, shift and positions.
        let upload: Vec<_> = pipeline
            .programs
            .keys()
            .filter(|role| role.starts_with("upload."))
            .collect();
        assert_eq!(upload.len(), 3 * 3 + 1);
        let [first_input, next_input] = ChunkKind::Upload.windows();
        assert_eq!(name(program("upload.first.1.0").insts[0].t[1]), first_input);
        assert_eq!(name(program("upload.next.1.0").insts[0].t[1]), next_input);
        let next = &program("upload.next.1.2").insts[0];
        assert_eq!(next.i, [1, 6, 32, 32, 64, 32, 6 * 32, 0]);
        assert_eq!(pipeline.tensors["upload.input.first"].shape, [1, 12, 7]);
        assert_eq!(pipeline.tensors["upload.input.next"].shape, [1, 16, 7]);
        assert_eq!(pipeline.tensors["upload.index"].shape, [6]);
        assert_eq!(pipeline.tensors["upload.slot"].shape, [1]);
        let upload_shift = packets
            .model
            .tensors
            .iter()
            .find(|t| t.name == UPLOAD_INPUTS.shift)
            .unwrap();
        assert_eq!(upload_shift.init.as_deref(), Some(&6u32.to_ne_bytes()[..]));
        assert!(pipeline
            .parameters
            .keys()
            .all(|p| !p.starts_with("upload.")));
        let init = stand_in("act.test.table", "act.stream.position.0", 1).model;
        assert!(packets
            .add_chunk_stream(ChunkKind::Live, geometry, init, vec![rung(1)], &weights)
            .is_err());
    }
}
