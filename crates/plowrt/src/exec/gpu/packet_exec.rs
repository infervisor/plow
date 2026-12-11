//! A self-contained packet (weights embedded, no language-model step protocol) on the CUDA
//! interpreter: the `PacketRuntime` for forward pipelines such as the Qwen3-ASR audio encoder.
//! Every program runs as one cooperative launch per global-queue segment of the speech object
//! (`interp_sm90a_speech.cubin`, `interp_sm120_speech.cubin` or `interp_sm89_speech.cubin`, the
//! interpreter with the FP32 speech arms).

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use packet::dev::{DevProgram, CTR_STRIDE};

use super::{packet_pointwise, packet_rotary, pod_bytes, BLOCK};
use crate::asset::devblob::DevBlob;
use crate::device::cuda::lt::{Lt, Projection};
use crate::device::cuda::sdpa::{Dnn, Sdpa};
use crate::device::cuda::{CudaBackend, CudaEvent, CudaStream, GraphExec, KernelFn, PinnedHost};
use crate::device::{Backend, DeviceMem, Module};
use crate::exec::packet_runtime::{
    check_copy, check_region, check_transfer, PacketBuffer, PacketData, PacketRuntime,
    PacketTensor, PacketWrite,
};
use crate::{Result, RuntimeError};

/// The speech object and its entry symbol for a compute capability.
pub(super) fn speech_object(cc: (u32, u32)) -> (&'static str, &'static str) {
    match cc {
        (8, 9) => (
            "interp_sm89_speech.cubin",
            "_Z18interp_sm89_speech11PlowProgram",
        ),
        (10, _) | (12, _) => (
            "interp_sm120_speech.cubin",
            "_Z19interp_sm120_speech11PlowProgram",
        ),
        _ => (
            "interp_sm90a_speech.cubin",
            "_Z19interp_sm90a_speech11PlowProgram",
        ),
    }
}
fn in_range(mem: &DeviceMem, offset: usize, bytes: usize) -> Result<()> {
    if offset as u64 + bytes as u64 > mem.len {
        return Err(RuntimeError::Device(format!(
            "packet transfer out of range: off {offset} + {bytes} > {}",
            mem.len
        )));
    }
    Ok(())
}

/// FP32 speech ops are 163..=204, bit `op - 163` of `PLOW_SPEECH_OPS` (`op_speech_f32.cuh`).
const SPEECH_OP0: u32 = 163;

fn speech_ops(blob: &DevBlob) -> u64 {
    blob.progs
        .iter()
        .flat_map(|p| &p.insts)
        .map(|d| u32::from(d.op))
        .filter(|op| (SPEECH_OP0..=204).contains(op))
        .fold(0, |mask, op| mask | 1 << (op - SPEECH_OP0))
}

pub(super) fn missing_speech_ops(required: u64, compiled: u64) -> Vec<u32> {
    let missing = required & !compiled;
    (0..64)
        .filter(|b| missing >> b & 1 != 0)
        .map(|b| b + SPEECH_OP0)
        .collect()
}

#[cfg(test)]
#[test]
fn a_specialized_speech_object_must_cover_the_packet_ops() {
    assert!(missing_speech_ops(0b1011, 0b1111).is_empty());
    assert_eq!(missing_speech_ops(0b1011, 0b0011), vec![SPEECH_OP0 + 3]);
    assert_eq!(missing_speech_ops(1 << 41, 0), vec![204]);
}

#[cfg(test)]
#[test]
fn test_speech_object_resolution() {
    assert_eq!(speech_object((8, 9)).0, "interp_sm89_speech.cubin");
    assert_eq!(speech_object((9, 0)).0, "interp_sm90a_speech.cubin");
    assert_eq!(speech_object((10, 0)).0, "interp_sm120_speech.cubin");
    assert_eq!(speech_object((12, 0)).0, "interp_sm120_speech.cubin");
}

#[cfg(test)]
#[test]
fn speech_object_symbols_follow_the_cmake_mangling() {
    for cc in [(8, 9), (9, 0), (10, 0), (12, 0)] {
        let (file, symbol) = speech_object(cc);
        let stem = file.strip_suffix(".cubin").unwrap();
        assert_eq!(symbol, format!("_Z{}{stem}11PlowProgram", stem.len()));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeviceCopy {
    src: u64,
    dst: u64,
    bytes: u64,
}

fn contiguous_copy(
    insts: &[packet::dev::DevInst64],
    tensor: impl Fn(u16) -> Option<(u64, u64)>,
) -> Result<DeviceCopy> {
    let invalid =
        || RuntimeError::Rejected("invalid contiguous copy program or tensor extent".into());
    let [d] = insts else {
        return Err(invalid());
    };
    let [1, 1, cols, _, src_offset, _, dst_offset, 0] = d.i else {
        return Err(invalid());
    };
    if cols == 0
        || d.op != packet::dev::DevOp::CopyColsF32 as u16
        || d.t[0] == d.t[1]
        || d.t[2..] != [packet::dev::TENSOR_NONE16; 6]
    {
        return Err(invalid());
    }
    let bytes = u64::from(cols) * 4;
    let address = |id, col| {
        let (base, len) = tensor(id).ok_or_else(invalid)?;
        let offset = u64::from(col) * 4;
        if offset + bytes > len {
            return Err(invalid());
        }
        base.checked_add(offset).ok_or_else(invalid)
    };
    Ok(DeviceCopy {
        src: address(d.t[1], src_offset)?,
        dst: address(d.t[0], dst_offset)?,
        bytes,
    })
}

#[test]
fn copy_role_requires_disjoint_contiguous_in_bounds_spans() {
    use packet::dev::{DevInst64, DevOp, TENSOR_NONE16 as NONE};
    let d = DevInst64 {
        op: DevOp::CopyColsF32 as u16,
        blocks: 1,
        fj: [0; 3],
        t: [0, 1, NONE, NONE, NONE, NONE, NONE, NONE],
        i: [1, 1, 5, 123, 2, 98, 3, 0],
    };
    let check = |d| contiguous_copy(&[d], |i| [(500, 32), (100, 28)].get(i as usize).copied());
    assert_eq!(
        check(d).unwrap(),
        DeviceCopy {
            src: 108,
            dst: 512,
            bytes: 20
        }
    );
    for (index, value) in [(0, 2), (1, 2), (2, 0), (4, 3), (6, 4), (7, 1)] {
        let mut bad = d;
        bad.i[index] = value;
        assert!(check(bad).is_err());
    }
    let mut alias = d;
    alias.t[1] = alias.t[0];
    assert!(check(alias).is_err());
}

struct Linear {
    plan: Projection,
    x: u64,
    w: u64,
    y: u64,
}

fn projection_shape(
    insts: &[packet::dev::DevInst64],
    bytes: impl Fn(u16) -> Option<u64>,
) -> Result<(u32, u32, u32)> {
    let invalid =
        || RuntimeError::Rejected("invalid BF16 projection program or tensor extent".into());
    let [d] = insts else {
        return Err(invalid());
    };
    let [m, n, k, 0, 0, 0, 0, 12] = d.i else {
        return Err(invalid());
    };
    let [y, x, w, ..] = d.t;
    if d.op != packet::dev::DevOp::DenseGemmF32 as u16
        || d.t[3..] != [packet::dev::TENSOR_NONE16; 5]
        || m == 0
        || n == 0
        || k == 0
        || k % 8 != 0
        || n % 8 != 0
        || y == x
        || y == w
        || x == w
    {
        return Err(invalid());
    }
    for (tensor, rows, cols, size) in [(y, m, n, 4), (x, m, k, 4), (w, n, k, 2)] {
        let count = rows.checked_mul(cols).ok_or_else(invalid)?;
        if bytes(tensor).is_none_or(|len| len < u64::from(count) * size) {
            return Err(invalid());
        }
    }
    Ok((m, n, k))
}

#[cfg(test)]
#[test]
fn bf16_projection_checks_layout_aliasing_and_byte_extents() {
    use packet::dev::{DevInst64, DevOp, TENSOR_NONE16 as NONE};
    let d = DevInst64 {
        op: DevOp::DenseGemmF32 as u16,
        blocks: 1,
        fj: [0; 3],
        t: [0, 1, 2, NONE, NONE, NONE, NONE, NONE],
        i: [128, 64, 256, 0, 0, 0, 0, 12],
    };
    let sizes = [128 * 64 * 4, 128 * 256 * 4, 64 * 256 * 2];
    let check = |d: DevInst64, sizes: [u64; 3]| {
        projection_shape(&[d], |h| sizes.get(usize::from(h)).copied())
    };
    assert_eq!(check(d, sizes).unwrap(), (128, 64, 256));
    for operand in 0..3 {
        let mut short = sizes;
        short[operand] -= 1;
        assert!(check(d, short).is_err());
    }
    let mut alias = d;
    alias.t[0] = alias.t[1];
    assert!(check(alias, sizes).is_err());
    let mut fused = d;
    fused.i[7] |= 1;
    assert!(check(fused, sizes).is_err());
    let mut overflow = d;
    overflow.i[0] = u32::MAX;
    assert!(check(overflow, sizes).is_err());
    assert!(projection_shape(&[d, d], |_| Some(u64::MAX)).is_err());
}

fn sdpa_shape(
    insts: &[packet::dev::DevInst64],
    rectangular: bool,
    bytes: impl Fn(u16) -> Option<u64>,
) -> Result<([u32; 4], u64)> {
    let invalid =
        || RuntimeError::Rejected("invalid BF16 self-attention program or tensor extent".into());
    let [d] = insts else {
        return Err(invalid());
    };
    let [1, q, k, h, hd @ (80 | 128), 0, 0, 0] = d.i else {
        return Err(invalid());
    };
    if d.op != packet::dev::DevOp::AttentionF32 as u16
        || (if rectangular {
            k <= q || hd != 128
        } else {
            k != q
        })
        || q == 0
        || h == 0
        || d.t[4..] != [packet::dev::TENSOR_NONE16; 4]
        || d.t[1..4].contains(&d.t[0])
        || d.fj[1..] != [0, 0]
        || !f32::from_bits(d.fj[0]).is_finite()
    {
        return Err(invalid());
    }
    let elems = |rows: u32| {
        rows.checked_mul(h)
            .and_then(|n| n.checked_mul(hd))
            .ok_or_else(invalid)
    };
    let q_elems = u64::from(elems(q)?);
    let k_elems = u64::from(elems(k)?);
    for (&t, n) in d.t[..4].iter().zip([q_elems, q_elems, k_elems, k_elems]) {
        if bytes(t).is_none_or(|len| len < n * 4) {
            return Err(invalid());
        }
    }
    Ok(([q, k, h, hd], (q_elems + k_elems) * 4))
}

#[cfg(test)]
#[test]
fn bf16_sdpa_requires_plain_dense_self_attention() {
    use packet::dev::{DevInst64, DevOp, TENSOR_NONE16 as NONE};
    let good = DevInst64 {
        op: DevOp::AttentionF32 as u16,
        blocks: 132,
        i: [1, 8320, 8320, 24, 128, 0, 0, 0],
        t: [0, 1, 2, 3, NONE, NONE, NONE, NONE],
        fj: [(1.0 / 128f32.sqrt()).to_bits(), 0, 0],
    };
    let bytes = 8320 * 24 * 128 * 4;
    let check = |d: DevInst64, n| sdpa_shape(&[d], false, |h| (h < 4).then_some(n));
    assert_eq!(
        check(good, bytes).unwrap(),
        ([8320, 8320, 24, 128], bytes * 2)
    );
    assert!(check(good, bytes - 1).is_err());
    let mut vision = good;
    vision.i = [1, 784, 784, 16, 80, 0, 0, 0];
    let size = 784 * 16 * 80 * 4;
    assert_eq!(check(vision, size).unwrap().0, [784, 784, 16, 80]);
    assert!(check(vision, size - 1).is_err());
    let mut rect = good;
    rect.i[1] = 4096;
    let extent = |t: u16| match t {
        0 | 1 => Some(4096 * 24 * 128 * 4),
        2 | 3 => Some(bytes),
        _ => None,
    };
    assert_eq!(
        sdpa_shape(&[rect], true, extent).unwrap().0,
        [4096, 8320, 24, 128]
    );
    assert!(sdpa_shape(&[rect], false, extent).is_err());
    assert!(sdpa_shape(&[rect], true, |t| if t == 2 {
        Some(bytes - 1)
    } else {
        extent(t)
    })
    .is_err());
    let mut masked = good;
    masked.t[5] = 2;
    assert!(check(masked, bytes).is_err());
    let mut cached = good;
    cached.i[7] = 128;
    assert!(check(cached, bytes).is_err());
    let mut other = good;
    other.i[2] = 64;
    assert!(check(other, bytes).is_err());
    let mut overlap = good;
    overlap.t[0] = overlap.t[3];
    assert!(check(overlap, bytes).is_err());
}

// A group's omitted writes can share storage with another group's omitted writes. Once a
// group materializes any result, treat all of its temporaries as observable by its fallback.
fn retain_private_groups(groups: &mut HashMap<usize, Vec<u16>>, mut external: HashSet<u16>) {
    loop {
        let mut retained = true;
        groups.retain(|_, temps| {
            if temps.iter().any(|t| external.contains(t)) {
                external.extend(temps.iter().copied());
                retained = false;
                return false;
            }
            true
        });
        if retained {
            return;
        }
    }
}

struct Program {
    private_intermediates: bool,
    reuse_input: bool,
    pack_gelu: Option<KernelFn>,
    rotary: Option<packet_pointwise::Pointwise>,
    bias_gelu: Option<packet_pointwise::Pointwise>,
    swiglu: Option<packet_pointwise::Swiglu>,
    row_mod: Option<packet_pointwise::RowMod>,
    round_rms: Option<packet_pointwise::RoundRms>,
    qkv_norm: Option<packet_pointwise::QkvNorm>,
    layer_mod: Option<packet_pointwise::LayerMod>,
    copy: Option<DeviceCopy>,
    sdpa: Option<Sdpa>,
    contains_attention: bool,
    linear: Option<Linear>,
    kernarg: DevProgram,
    segments: usize,
    counters: u64,
    counter_bytes: usize,
    _tables: Vec<DeviceMem>,
}

type SequenceGraphs = [std::collections::HashMap<Vec<usize>, Option<GraphExec>>; 3];

#[derive(Default)]
struct AttentionPadding {
    sequence: Vec<usize>,
    slots: Vec<usize>,
    active: u32,
    rows: u32,
    variants: std::collections::HashMap<u32, (SequenceGraphs, Vec<Sdpa>)>,
}

pub struct CudaPacketRuntime {
    be: Arc<CudaBackend>,
    /// One CUDA graph per program sequence (every pointer is fixed at load, so a capture stays
    /// valid); `None` once capture failed for that sequence.
    graphs: SequenceGraphs,
    padding: AttentionPadding,
    events: (CudaEvent, CudaEvent),
    module: Module,
    function: KernelFn,
    grid: u32,
    smem: u32,
    names: Vec<String>,
    tensors: Vec<DeviceMem>,
    _table: DeviceMem,
    /// Every program's counters and cursors, in program order: a run of consecutive programs
    /// zeroes its counters with one memset.
    _counters: DeviceMem,
    programs: Vec<Program>,
    packed: Option<DeviceMem>,
    capped_at_zero: std::cell::Cell<bool>,
    instruction_capped: std::cell::Cell<bool>,
    private_temporaries: std::collections::HashSet<usize>,
    scratch_access: std::cell::Cell<packet_rotary::ScratchAccess>,
    // Destroy cuDNN handles and captured graphs before their stream.
    stream: CudaStream,
    last_us: f64,
    input_stage: Option<PinnedHost>,
    input_failed: bool,
    /// Last field: dropped after every allocation above, so [`resident_in`] turns false only once
    /// the device memory is back.
    _resident: Arc<()>,
}

type Residents = parking_lot::Mutex<Vec<(std::path::PathBuf, u8, std::sync::Weak<()>)>>;

/// Live runtimes by the asset directory their packet sits in and their device.
fn residents() -> &'static Residents {
    static R: std::sync::OnceLock<Residents> = std::sync::OnceLock::new();
    R.get_or_init(Default::default)
}

/// Whether a packet runtime loaded from `dir` onto `device` still holds device memory.
pub fn resident_in(dir: &Path, device: u8) -> bool {
    let mut r = residents().lock();
    r.retain(|(_, _, live)| live.strong_count() > 0);
    r.iter().any(|(d, o, _)| d == dir && *o == device)
}

// SAFETY: the runtime owns its stream, module and allocations and is used by one thread at a time
// (`PacketRuntime: Send`, every method takes the runtime by reference).
unsafe impl Send for CudaPacketRuntime {}

impl CudaPacketRuntime {
    pub fn load(path: &Path, device: u8) -> Result<Self> {
        let be = Arc::new(CudaBackend::new(device)?);
        Self::load_on(be, path)
    }

    pub fn load_on(be: Arc<CudaBackend>, path: &Path) -> Result<Self> {
        let image = crate::asset::packet_image::PacketImage::open(path)?;
        let asset = image
            .blob
            .reserved_metadata(&image.raw, plow_asset::packet_pipeline::SECTION)?
            .map(|_| crate::exec::packet_runtime::PacketAsset::from_parsed(&image.raw, &image.blob))
            .transpose()?;
        Self::from_parsed(
            be,
            path,
            &image.blob,
            asset.as_ref(),
            &mut |be, mem, range| be.upload(mem, 0, &image.blob.init[range]),
        )
    }

    pub(crate) fn load_streamed(
        path: &Path,
        device: u8,
    ) -> Result<(crate::exec::packet_runtime::PacketAsset, Self)> {
        let input = crate::asset::devblob::FilePacket::open(path)?;
        let asset =
            crate::exec::packet_runtime::PacketAsset::from_parsed(&input.layout, &input.blob)?;
        let be = Arc::new(CudaBackend::new(device)?);
        let max = input
            .blob
            .tensors
            .iter()
            .filter_map(|t| t.init.as_ref().map(|r| r.len()))
            .max()
            .unwrap_or(0);
        let mut stage = vec![0; max.min(8 << 20)];
        let rt = Self::from_parsed(
            be,
            path,
            &input.blob,
            Some(&asset),
            &mut |be, mem, range| {
                let mut copied = 0;
                while copied < range.len() {
                    let n = stage.len().min(range.len() - copied);
                    input.read_init(range.start + copied, &mut stage[..n])?;
                    be.upload(mem, copied as u64, &stage[..n])?;
                    copied += n;
                }
                Ok(())
            },
        )?;
        input.check_stamp()?;
        Ok((asset, rt))
    }

    fn from_parsed(
        be: Arc<CudaBackend>,
        path: &Path,
        blob: &DevBlob,
        asset: Option<&crate::exec::packet_runtime::PacketAsset>,
        upload_init: &mut dyn FnMut(&CudaBackend, &DeviceMem, std::ops::Range<usize>) -> Result<()>,
    ) -> Result<Self> {
        let ordinal = be.device_ordinal;
        blob.check_l2_dispatch(false)?;
        if !blob.gen.is_empty() || blob.tp.is_some() {
            return Err(RuntimeError::Rejected(format!(
                "{}: generated tensors or TP are not supported by the CUDA packet runtime",
                path.display()
            )));
        }
        let mut copies = std::collections::HashSet::new();
        let mut swiglu_shapes = std::collections::HashMap::new();
        let mut layer_mod_shapes = std::collections::HashMap::new();
        let mut row_mod_shapes = std::collections::HashMap::new();
        let mut round_rms_shapes = std::collections::HashMap::new();
        let mut qkv_shapes = std::collections::HashMap::new();
        let mut gelu_shapes = std::collections::HashMap::new();
        let mut private_roles = HashSet::new();
        let mut rotations = std::collections::HashMap::new();
        let mut visible = std::collections::HashSet::new();
        let mut packed_gelu_consumers = std::collections::HashSet::new();
        let mut reused_inputs = std::collections::HashSet::new();
        let mut projections = std::collections::HashSet::new();
        let mut attention = std::collections::HashMap::new();
        if let Some(asset) = asset {
            for pipeline in asset.pipelines() {
                visible.extend(pipeline.tensors.values().map(|t| t.name.clone()));
                for (role, &program) in &pipeline.programs {
                    let prefix = if role.starts_with("cuda.linear.") {
                        plow_asset::packet_pipeline::CUDA_LINEAR_BF16_F32
                    } else if role.starts_with("cuda.gelu_pack.") {
                        plow_asset::packet_pipeline::CUDA_GELU_PACK_BF16
                    } else if role.starts_with("cuda.reuse_input.") {
                        plow_asset::packet_pipeline::CUDA_LINEAR_REUSE_BF16
                    } else if role.starts_with("cuda.copy.") {
                        plow_asset::packet_pipeline::CUDA_COPY_F32
                    } else if role.starts_with("cuda.swiglu.") {
                        plow_asset::packet_pipeline::CUDA_SWIGLU_BF16
                    } else if role.starts_with("cuda.private_intermediates.") {
                        plow_asset::packet_pipeline::CUDA_PRIVATE_INTERMEDIATES
                    } else if role.starts_with("cuda.layer_mod3072.") {
                        plow_asset::packet_pipeline::CUDA_LAYER_MOD3072
                    } else if role.starts_with("cuda.row_mod4096.") {
                        plow_asset::packet_pipeline::CUDA_ROW_MOD4096
                    } else if role.starts_with("cuda.round_rms128.") {
                        plow_asset::packet_pipeline::CUDA_ROUND_RMS128
                    } else if role.starts_with("cuda.qkv_norm128.") {
                        plow_asset::packet_pipeline::CUDA_QKV_NORM128
                    } else if role.starts_with("cuda.bias_gelu.") {
                        plow_asset::packet_pipeline::CUDA_BIAS_GELU_BF16
                    } else if role.starts_with("cuda.rotary.") {
                        plow_asset::packet_pipeline::CUDA_ROTARY_PAIRS_F32
                    } else if role.starts_with(plow_asset::packet_pipeline::CUDA_SDPA_RECT_BF16) {
                        plow_asset::packet_pipeline::CUDA_SDPA_RECT_BF16
                    } else if role.starts_with("cuda.sdpa.") {
                        plow_asset::packet_pipeline::CUDA_SDPA_BF16
                    } else {
                        continue;
                    };
                    if role
                        .strip_prefix(prefix)
                        .and_then(|s| s.parse::<u32>().ok())
                        != Some(program)
                    {
                        return Err(RuntimeError::Rejected(format!(
                            "unsupported CUDA forward role {role}"
                        )));
                    }
                    let index = program as usize;
                    if prefix == plow_asset::packet_pipeline::CUDA_PRIVATE_INTERMEDIATES {
                        private_roles.insert(index);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_SWIGLU_BF16 {
                        let p = &blob.progs[index];
                        let shape = packet::dev::split_swiglu_shape(&p.insts)
                            .filter(|(handles, n, _)| {
                                handles.iter().zip([2, 1, 1, 1, 1]).all(|(&h, scale)| {
                                    blob.tensors
                                        .get(usize::from(h))
                                        .is_some_and(|t| t.bytes >= u64::from(*n) * 4 * scale)
                                }) && p.n_counter == 6
                                    && packet::dev::full_chain_schedule(
                                        p.insts.iter().map(|d| d.blocks),
                                        &p.gq_stream,
                                        &p.gq_seg_ofs,
                                        &p.waits,
                                        &p.succs,
                                    )
                            })
                            .ok_or_else(|| {
                                RuntimeError::Rejected("invalid split SwiGLU program".into())
                            })?;
                        swiglu_shapes.insert(index, shape);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_LAYER_MOD3072 {
                        let p = &blob.progs[index];
                        let shape = packet::dev::layer_mod3072_shape(&p.insts)
                            .filter(|s| {
                                s.handles.iter().zip(s.elements()).all(|(&h, n)| {
                                    blob.tensors
                                        .get(usize::from(h))
                                        .is_some_and(|t| t.bytes >= u64::from(n) * 4)
                                }) && p.n_counter == 4
                                    && packet::dev::full_chain_schedule(
                                        p.insts.iter().map(|d| d.blocks),
                                        &p.gq_stream,
                                        &p.gq_seg_ofs,
                                        &p.waits,
                                        &p.succs,
                                    )
                            })
                            .ok_or_else(|| {
                                RuntimeError::Rejected("invalid adaptive LayerNorm program".into())
                            })?;
                        layer_mod_shapes.insert(index, shape);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_ROW_MOD4096 {
                        let p = &blob.progs[index];
                        let shape = packet::dev::row_mod4096_shape(&p.insts)
                            .filter(|s| {
                                s.handles
                                    .iter()
                                    .filter(|&&h| h != packet::dev::TENSOR_NONE16)
                                    .all(|&h| {
                                        blob.tensors.get(usize::from(h)).is_some_and(|t| {
                                            t.bytes >= u64::from(s.rows) * 4096 * 4
                                        })
                                    })
                                    && p.n_counter as usize == p.insts.len()
                                    && packet::dev::full_chain_schedule(
                                        p.insts.iter().map(|d| d.blocks),
                                        &p.gq_stream,
                                        &p.gq_seg_ofs,
                                        &p.waits,
                                        &p.succs,
                                    )
                            })
                            .ok_or_else(|| {
                                RuntimeError::Rejected(
                                    "invalid gated residual or LayerNorm scale program".into(),
                                )
                            })?;
                        row_mod_shapes.insert(index, shape);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_ROUND_RMS128 {
                        let p = &blob.progs[index];
                        let shape = packet::dev::round_rms128_shape(&p.insts)
                            .filter(|s| {
                                s.handles.iter().zip(s.elements()).all(|(&h, n)| {
                                    blob.tensors
                                        .get(usize::from(h))
                                        .is_some_and(|t| t.bytes >= u64::from(n) * 4)
                                }) && p.n_counter == 3
                                    && packet::dev::full_chain_schedule(
                                        p.insts.iter().map(|d| d.blocks),
                                        &p.gq_stream,
                                        &p.gq_seg_ofs,
                                        &p.waits,
                                        &p.succs,
                                    )
                            })
                            .ok_or_else(|| {
                                RuntimeError::Rejected(
                                    "invalid rounded head normalization program".into(),
                                )
                            })?;
                        round_rms_shapes.insert(index, shape);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_QKV_NORM128 {
                        let p = &blob.progs[index];
                        let shape = packet::dev::qkv_norm128_shape(&p.insts)
                            .filter(|s| {
                                s.handles.iter().zip(s.elements()).all(|(&h, n)| {
                                    blob.tensors
                                        .get(usize::from(h))
                                        .is_some_and(|t| t.bytes >= u64::from(n) * 4)
                                }) && p.n_counter == 5
                                    && packet::dev::full_chain_schedule(
                                        p.insts.iter().map(|d| d.blocks),
                                        &p.gq_stream,
                                        &p.gq_seg_ofs,
                                        &p.waits,
                                        &p.succs,
                                    )
                            })
                            .ok_or_else(|| {
                                RuntimeError::Rejected(
                                    "invalid QKV head normalization program".into(),
                                )
                            })?;
                        qkv_shapes.insert(index, shape);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_BIAS_GELU_BF16 {
                        let p = &blob.progs[index];
                        let shape = packet::dev::bias_gelu_shape(&p.insts)
                            .filter(|(handles, n, width)| {
                                handles.iter().zip([*n, *n, *width]).all(|(&h, elems)| {
                                    blob.tensors
                                        .get(usize::from(h))
                                        .is_some_and(|t| t.bytes >= u64::from(elems) * 4)
                                }) && p.n_counter == 3
                                    && packet::dev::full_chain_schedule(
                                        p.insts.iter().map(|d| d.blocks),
                                        &p.gq_stream,
                                        &p.gq_seg_ofs,
                                        &p.waits,
                                        &p.succs,
                                    )
                            })
                            .ok_or_else(|| {
                                RuntimeError::Rejected("invalid BF16 bias GELU program".into())
                            })?;
                        gelu_shapes.insert(index, shape);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_ROTARY_PAIRS_F32 {
                        rotations.insert(
                            index,
                            packet_rotary::validate(&blob.progs[index].insts, |h| {
                                blob.tensors.get(usize::from(h)).map(|t| t.bytes)
                            })?,
                        );
                    } else if matches!(
                        prefix,
                        plow_asset::packet_pipeline::CUDA_SDPA_BF16
                            | plow_asset::packet_pipeline::CUDA_SDPA_RECT_BF16
                    ) {
                        let geometry = sdpa_shape(
                            &blob.progs[index].insts,
                            prefix == plow_asset::packet_pipeline::CUDA_SDPA_RECT_BF16,
                            |h| blob.tensors.get(usize::from(h)).map(|t| t.bytes),
                        )?;
                        attention.insert(index, geometry);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_GELU_PACK_BF16 {
                        packed_gelu_consumers.insert(index);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_LINEAR_REUSE_BF16 {
                        reused_inputs.insert(index);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_COPY_F32 {
                        copies.insert(index);
                    } else {
                        projections.insert(index);
                    }
                }
            }
        }
        for &consumer in &packed_gelu_consumers {
            let valid = consumer
                .checked_sub(1)
                .and_then(|s| gelu_shapes.get(&s))
                .is_some_and(|&shape| {
                    let [dst] = blob.progs[consumer].insts.as_slice() else {
                        return false;
                    };
                    projections.contains(&consumer)
                        && packet::dev::projection_uses_gelu_output(shape, dst)
                });
            if !valid {
                return Err(RuntimeError::Rejected(
                    "invalid BF16 GELU projection handoff".into(),
                ));
            }
        }
        for &next in &reused_inputs {
            let valid = next.checked_sub(2).is_some_and(|start| {
                let (a, b, c) = (
                    &blob.progs[start],
                    &blob.progs[start + 1],
                    &blob.progs[next],
                );
                let ([src], [bias], [dst]) =
                    (a.insts.as_slice(), b.insts.as_slice(), c.insts.as_slice())
                else {
                    return false;
                };
                projections.contains(&start)
                    && projections.contains(&next)
                    && packet::dev::reusable_projection_input(src, bias, dst)
                    && b.n_counter == 1
                    && packet::dev::full_chain_schedule(
                        [bias.blocks].into_iter(),
                        &b.gq_stream,
                        &b.gq_seg_ofs,
                        &b.waits,
                        &b.succs,
                    )
            });
            if !valid {
                return Err(RuntimeError::Rejected(
                    "invalid shared BF16 projection input".into(),
                ));
            }
        }
        let dir = path.parent().unwrap_or(Path::new("."));
        let (file, symbol) = speech_object(be.compute_capability());
        let object = dir.join(file);
        let image = std::fs::read(&object).map_err(|source| RuntimeError::Io {
            path: object.clone(),
            source,
        })?;
        let module = be.module_load(&image)?;
        let function = be.get_function(&module, symbol)?;
        let swiglu_kernel = if !swiglu_shapes.is_empty()
            && be.module_global_u32(&module, "plow_swiglu_bf16_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_swiglu_bf16_v1")?)
        } else {
            None
        };
        let layer_mod_kernel = if !layer_mod_shapes.is_empty()
            && be.module_global_u32(&module, "plow_layer_mod3072_abi")? == Some(2)
        {
            Some(be.get_function(&module, "plow_layer_mod3072_v2")?)
        } else {
            None
        };
        let row_mod_kernel = if !row_mod_shapes.is_empty()
            && be.module_global_u32(&module, "plow_row_mod4096_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_row_mod4096_v1")?)
        } else {
            None
        };
        let round_rms_kernel = if !round_rms_shapes.is_empty()
            && be.module_global_u32(&module, "plow_round_rms128_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_round_rms128_v1")?)
        } else {
            None
        };
        let qkv_kernel = if !qkv_shapes.is_empty()
            && be.module_global_u32(&module, "plow_qkv_norm128_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_qkv_norm128_v1")?)
        } else {
            None
        };
        let pack_gelu_kernel = if !packed_gelu_consumers.is_empty()
            && be.module_global_u32(&module, "plow_gelu_pack_bf16_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_gelu_pack_bf16_v1")?)
        } else {
            None
        };
        let gelu_kernel = if !gelu_shapes.is_empty()
            && be.module_global_u32(&module, "plow_bias_gelu_bf16_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_bias_gelu_bf16_v1")?)
        } else {
            None
        };
        let rotary_kernel = if !rotations.is_empty()
            && be.module_global_u32(&module, "plow_rotary_pairs_f32_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_rotary_pairs_f32_v1")?)
        } else {
            None
        };
        let mut groups: HashMap<usize, Vec<u16>> = HashMap::new();
        if rotary_kernel.is_some() {
            groups.extend(rotations.iter().map(|(&i, s)| (i, s.temporaries.to_vec())));
        }
        let qkv_private = if qkv_kernel.is_some()
            && !private_roles.is_empty()
            && be.module_global_u32(&module, "plow_qkv_norm128_private_abi")? == Some(1)
        {
            for (&i, s) in &qkv_shapes {
                if private_roles.contains(&i) {
                    groups.insert(i, vec![s.handles[3], s.handles[7]]);
                }
            }
            Some(be.get_function(&module, "plow_qkv_norm128_private_v1")?)
        } else {
            None
        };
        let layer_mod_private = if layer_mod_kernel.is_some()
            && !private_roles.is_empty()
            && be.module_global_u32(&module, "plow_layer_mod3072_private_abi")? == Some(1)
        {
            for (&i, s) in &layer_mod_shapes {
                if private_roles.contains(&i) {
                    groups.insert(i, vec![s.handles[1], s.handles[4], s.handles[5]]);
                }
            }
            Some(be.get_function(&module, "plow_layer_mod3072_private_v1")?)
        } else {
            None
        };
        if !groups.is_empty() {
            let mut external: HashSet<u16> = blob
                .tensors
                .iter()
                .enumerate()
                .filter(|(_, t)| visible.contains(&t.name))
                .filter_map(|(i, _)| u16::try_from(i).ok())
                .collect();
            for (i, p) in blob.progs.iter().enumerate() {
                let private = groups.get(&i).map(Vec::as_slice).unwrap_or_default();
                external.extend(
                    p.insts
                        .iter()
                        .flat_map(|d| d.t)
                        .filter(|h| !private.contains(h)),
                );
            }
            retain_private_groups(&mut groups, external);
        }
        rotations.retain(|i, _| groups.contains_key(i));
        if let (Some(lo), Some(hi)) = (
            be.module_global_u32(&module, "plow_speech_ops_lo_speech")?,
            be.module_global_u32(&module, "plow_speech_ops_hi_speech")?,
        ) {
            let ops = missing_speech_ops(speech_ops(&blob), u64::from(hi) << 32 | u64::from(lo));
            if !ops.is_empty() {
                return Err(RuntimeError::Rejected(format!(
                    "{}: {} lacks speech ops {ops:?}; rebuild it for this packet",
                    path.display(),
                    object.display()
                )));
            }
        }
        let smem = be
            .module_global_u32(&module, "plow_arena_bytes_speech")?
            .unwrap_or(49152);
        let mut capped_at_zero = false;
        if let Some(limit) = crate::config::RuntimeConfig::debug_max_inst() {
            if be.module_global_set_u32(&module, "plow_debug_max_inst_speech", limit)? {
                capped_at_zero = limit == 0;
                tracing::warn!(
                    limit,
                    "packet runtime: instructions at or past the limit are skipped"
                );
            }
        }
        be.set_max_dynamic_smem(function, smem)?;
        let capacity = be.occupancy_blocks_per_sm(function, BLOCK, smem as usize)? * be.sm_count();
        if blob.n_cu == 0 || blob.n_cu > capacity {
            return Err(RuntimeError::Rejected(format!(
                "{}: n_cu {} exceeds cooperative capacity {capacity}",
                path.display(),
                blob.n_cu
            )));
        }

        let mut tensors = Vec::with_capacity(blob.tensors.len());
        for t in &blob.tensors {
            let mem = be.alloc(0, t.bytes.max(4))?;
            match &t.init {
                Some(r) => upload_init(&be, &mem, r.clone())?,
                None => be.memset_d8(mem.base, 0, t.bytes as usize)?,
            }
            tensors.push(mem);
        }
        let ptrs: Vec<u64> = tensors.iter().map(|m| m.base).collect();
        let table = be.alloc(0, (ptrs.len() * 8).max(8) as u64)?;
        be.upload(&table, 0, pod_bytes(&ptrs))?;

        let regions: Vec<(usize, usize)> = blob
            .progs
            .iter()
            .map(|p| {
                let segments = p.gq_seg_ofs.len().saturating_sub(1);
                (
                    (p.n_counter as usize * CTR_STRIDE as usize * 4).max(4),
                    segments * CTR_STRIDE as usize * 4,
                )
            })
            .collect();
        let slab_bytes: usize = regions
            .iter()
            .map(|&(c, k)| (c + k).next_multiple_of(256))
            .sum();
        let counter_slab = be.alloc(0, slab_bytes.max(4) as u64)?;
        let mut slab_offset = 0u64;
        let mut programs = Vec::with_capacity(blob.progs.len());
        let stream = be.stream_create()?;
        let sdpa_context = attention
            .values()
            .map(|(_, bytes)| *bytes)
            .max()
            .map(|bytes| -> Result<_> {
                Ok((Dnn::load(&be, &stream)?, Arc::new(be.alloc(0, bytes)?)))
            })
            .transpose()?;
        let lt = if projections.is_empty() && attention.is_empty() {
            None
        } else {
            Some(Lt::load(&be, Some(dir))?)
        };
        let mut pack_bytes = 0;
        for (index, (p, &(counter_only, cursor_bytes))) in
            blob.progs.iter().zip(&regions).enumerate()
        {
            let sdpa = if let Some((shape, _)) = attention.get(&index) {
                let (dnn, scratch) = sdpa_context.as_ref().unwrap();
                let d = &p.insts[0];
                let [y, q, k, v, ..] = d.t;
                let addresses = [q, k, v, y].map(|h| tensors[usize::from(h)].base);
                Some(Sdpa::new(
                    dnn,
                    lt.as_ref().unwrap(),
                    scratch.clone(),
                    addresses,
                    *shape,
                    f32::from_bits(d.fj[0]),
                )?)
            } else {
                None
            };
            let linear = if projections.contains(&index) {
                let (m, n, k) = projection_shape(&p.insts, |h| {
                    blob.tensors.get(usize::from(h)).map(|t| t.bytes)
                })?;
                pack_bytes = pack_bytes.max(u64::from(m) * u64::from(k) * 2);
                let [y, x, w, ..] = p.insts[0].t;
                Some(Linear {
                    plan: Projection::new(lt.as_ref().unwrap(), m, n, k)?,
                    x: tensors[usize::from(x)].base,
                    w: tensors[usize::from(w)].base,
                    y: tensors[usize::from(y)].base,
                })
            } else {
                None
            };

            if p.gq_seg_ofs.len() < 2 || p.l2_domains != 0 {
                return Err(RuntimeError::Rejected(format!(
                    "{}: program needs an unplaced global-queue stream",
                    path.display()
                )));
            }
            let segments = p.gq_seg_ofs.len() - 1;
            let upload = |bytes: &[u8]| -> Result<DeviceMem> {
                let mem = be.alloc(0, bytes.len().max(4) as u64)?;
                if !bytes.is_empty() {
                    be.upload(&mem, 0, bytes)?;
                }
                Ok(mem)
            };
            let d_inst = upload(pod_bytes(&p.insts))?;
            let d_stream = upload(pod_bytes(&p.stream))?;
            let d_sofs = upload(pod_bytes(&p.stream_ofs))?;
            let d_slen = upload(pod_bytes(&p.stream_len))?;
            let d_waits = upload(pod_bytes(&p.waits))?;
            let d_succs = upload(pod_bytes(&p.succs))?;
            let d_gq_stream = upload(pod_bytes(&p.gq_stream))?;
            let d_gq_seg = upload(pod_bytes(&p.gq_seg_ofs))?;
            let counters = counter_slab.base + slab_offset;
            let cursors = counters + counter_only as u64;
            slab_offset += (counter_only + cursor_bytes).next_multiple_of(256) as u64;
            let kernarg = DevProgram {
                insts: d_inst.base,
                stream: d_stream.base,
                stream_ofs: d_sofs.base,
                stream_len: d_slen.base,
                waits: d_waits.base,
                succs: d_succs.base,
                counters,
                tensors: table.base,
                trace: 0,
                cur_seg: 0,
                l2_domains: 0,
                hier_base: 0,
                n_seg: 1,
                gq_stream: d_gq_stream.base,
                gq_seg_ofs: d_gq_seg.base,
                gq_cursor: cursors,
                xctr: 0,
                peer_scratch: 0,
                rank: 0,
                n_gpu: 1,
                seg_ofs: 0,
                prefill_spans: 0,
                prefill_parked: 0,
                n_prefill_spans: 0,
                n_prefill_rows: 0,
                token_batch: 0,
            };
            let copy = copies
                .contains(&index)
                .then(|| {
                    contiguous_copy(&p.insts, |handle| {
                        tensors.get(usize::from(handle)).map(|m| (m.base, m.len))
                    })
                })
                .transpose()?;
            let rotary = rotary_kernel
                .zip(rotations.get(&index))
                .map(|(kernel, shape)| packet_pointwise::Pointwise {
                    kernel,
                    pointers: shape.io.map(|h| tensors[usize::from(h)].base),
                    vectors: shape.pairs,
                    row_parameter: shape.heads,
                });
            let bias_gelu =
                gelu_kernel
                    .zip(gelu_shapes.get(&index))
                    .and_then(|(kernel, &shape)| {
                        packet_pointwise::bias_gelu(kernel, shape, |h| {
                            tensors.get(usize::from(h)).map(|m| (m.base, m.len))
                        })
                    });
            let swiglu = swiglu_kernel.zip(swiglu_shapes.get(&index)).and_then(
                |(kernel, (handles, n, width))| {
                    packet_pointwise::Swiglu::new(
                        kernel,
                        handles.map(|h| tensors[usize::from(h)].base),
                        *n,
                        *width,
                    )
                },
            );
            let row_mod =
                row_mod_kernel
                    .zip(row_mod_shapes.get(&index))
                    .and_then(|(kernel, shape)| {
                        packet_pointwise::RowMod::new(kernel, shape, |h| {
                            tensors[usize::from(h)].base
                        })
                    });
            let round_rms =
                round_rms_kernel
                    .zip(round_rms_shapes.get(&index))
                    .map(|(kernel, shape)| {
                        packet_pointwise::RoundRms::new(kernel, shape, |h| {
                            tensors[usize::from(h)].base
                        })
                    });
            let private_intermediates = groups.contains_key(&index);
            let qkv_norm = qkv_private
                .filter(|_| private_intermediates)
                .or(qkv_kernel)
                .zip(qkv_shapes.get(&index))
                .map(|(kernel, shape)| {
                    packet_pointwise::QkvNorm::new(kernel, shape, |h| tensors[usize::from(h)].base)
                });
            let layer_mod = layer_mod_private
                .filter(|_| private_intermediates)
                .or(layer_mod_kernel)
                .zip(layer_mod_shapes.get(&index))
                .map(|(kernel, shape)| {
                    packet_pointwise::LayerMod::new(kernel, shape, |h| tensors[usize::from(h)].base)
                });
            programs.push(Program {
                private_intermediates,
                reuse_input: reused_inputs.contains(&index),
                pack_gelu: pack_gelu_kernel.filter(|_| packed_gelu_consumers.contains(&index)),
                layer_mod,
                swiglu,
                row_mod,
                round_rms,
                qkv_norm,
                bias_gelu,
                rotary,
                copy,
                sdpa,
                contains_attention: p
                    .insts
                    .iter()
                    .any(|d| d.op == packet::dev::DevOp::AttentionF32 as u16),
                linear,
                kernarg,
                segments,
                counters,
                counter_bytes: counter_only + cursor_bytes,
                _tables: vec![
                    d_inst,
                    d_stream,
                    d_sofs,
                    d_slen,
                    d_waits,
                    d_succs,
                    d_gq_stream,
                    d_gq_seg,
                ],
            });
        }
        // The init copies and memsets ran on the legacy stream, which the non-blocking packet
        // stream does not wait for.
        be.synchronize()?;
        let events = (be.event_create(true)?, be.event_create(true)?);
        tracing::info!(packet = %path.display(), programs = programs.len(), tensors = tensors.len(), grid = blob.n_cu, smem, "cuda packet runtime loaded");
        let packed = (pack_bytes > 0)
            .then(|| be.alloc(0, pack_bytes))
            .transpose()?;
        Ok(CudaPacketRuntime {
            be,
            stream,
            events,
            module,
            function,
            grid: blob.n_cu,
            smem,
            names: blob.tensors.iter().map(|t| t.name.clone()).collect(),
            tensors,
            _table: table,
            _counters: counter_slab,
            programs,
            graphs: Default::default(),
            padding: Default::default(),
            packed,
            capped_at_zero: std::cell::Cell::new(capped_at_zero),
            scratch_access: Default::default(),
            private_temporaries: groups.into_values().flatten().map(usize::from).collect(),
            instruction_capped: std::cell::Cell::new(
                crate::config::RuntimeConfig::debug_max_inst().is_some_and(|n| n != u32::MAX),
            ),
            last_us: 0.0,
            input_stage: None,
            input_failed: false,
            _resident: {
                let token = Arc::new(());
                residents()
                    .lock()
                    .push((dir.to_path_buf(), ordinal, Arc::downgrade(&token)));
                token
            },
        })
    }

    /// Skip every instruction at or past `limit` (per-instruction cost by caps).
    pub fn set_debug_max_inst(&self, limit: u32) -> Result<bool> {
        let supported =
            self.be
                .module_global_set_u32(&self.module, "plow_debug_max_inst_speech", limit)?;
        if supported {
            self.capped_at_zero.set(limit == 0);
            self.instruction_capped.set(limit != u32::MAX);
        }
        Ok(supported)
    }

    pub fn uses_d2d_copy(&self, program: usize) -> bool {
        !self.capped_at_zero.get() && self.programs.get(program).is_some_and(|p| p.copy.is_some())
    }

    pub fn uses_gelu_packed_input(&self, sequence: &[usize], pos: usize) -> bool {
        self.packed_gelu_launch(sequence, pos).is_some()
    }

    fn packed_gelu_launch(&self, sequence: &[usize], pos: usize) -> Option<(KernelFn, u64)> {
        let [src, dst] = sequence.get(pos.checked_sub(1)?..=pos)? else {
            return None;
        };
        let consumer = self.programs.get(*dst)?;
        if src.checked_add(1)? != *dst
            || !self.fused_programs_enabled()
            || self.programs.get(*src)?.bias_gelu.is_none()
            || consumer.linear.is_none()
        {
            return None;
        }
        Some((consumer.pack_gelu?, self.packed.as_ref()?.base))
    }

    pub fn elides_intermediates(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.private_intermediates && p.rotary.is_none())
    }

    pub fn reuses_projection_input(&self, sequence: &[usize], pos: usize) -> bool {
        let Some(triple) = pos
            .checked_sub(2)
            .and_then(|start| sequence.get(start..=pos))
        else {
            return false;
        };
        let [a, b, c] = triple else { return false };
        a.checked_add(1) == Some(*b)
            && b.checked_add(1) == Some(*c)
            && self.fused_programs_enabled()
            && self
                .programs
                .get(*c)
                .is_some_and(|p| p.reuse_input && p.linear.is_some())
            && self.programs.get(*a).is_some_and(|p| p.linear.is_some())
    }

    pub fn uses_bf16_projection(&self, program: usize) -> bool {
        !self.capped_at_zero.get()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.linear.is_some())
    }

    fn fused_programs_enabled(&self) -> bool {
        !self.instruction_capped.get()
            && self.scratch_access.get() != packet_rotary::ScratchAccess::Inspect
    }

    fn observe_scratch(&self, handle: usize) -> bool {
        if !self.private_temporaries.contains(&handle) {
            return true;
        }
        let access = self.scratch_access.get().requested();
        self.scratch_access.set(access);
        access != packet_rotary::ScratchAccess::Elided
    }

    fn check_scratch_readback(&self, tensor: PacketTensor) -> Result<()> {
        if !self.observe_scratch(tensor.handle) {
            return Err(RuntimeError::Rejected(
                "private scratch was elided: resolve its tensor handle before the first execution"
                    .into(),
            ));
        }
        Ok(())
    }

    pub fn uses_swiglu(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.swiglu.is_some())
    }

    pub fn uses_layer_mod(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.layer_mod.is_some())
    }

    pub fn uses_row_mod(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.row_mod.is_some())
    }

    pub fn uses_round_rms(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.round_rms.is_some())
    }

    pub fn uses_qkv_norm(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.qkv_norm.is_some())
    }

    pub fn uses_bias_gelu(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.bias_gelu.is_some())
    }

    pub fn uses_rotary_pairs(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.rotary.is_some())
    }

    pub fn uses_bf16_sdpa(&self, program: usize) -> bool {
        !self.capped_at_zero.get() && self.programs.get(program).is_some_and(|p| p.sdpa.is_some())
    }

    pub fn backend(&self) -> &Arc<CudaBackend> {
        &self.be
    }

    /// Device address of a tensor, for device-to-device handoff to another engine on the same GPU.
    pub fn device_ptr(&self, tensor: PacketTensor) -> Option<u64> {
        if !self.observe_scratch(tensor.handle) {
            return None;
        }
        self.tensors.get(tensor.handle).map(|m| m.base)
    }

    fn enqueue(&self, programs: &[usize]) -> Result<()> {
        let consecutive = programs.windows(2).all(|w| w[1] == w[0] + 1);
        if let (true, Some(&first), Some(&last)) = (consecutive, programs.first(), programs.last())
        {
            let (first, last) = (&self.programs[first], &self.programs[last]);
            let bytes = (last.counters + last.counter_bytes as u64 - first.counters) as usize;
            self.be
                .memset_d8_async(first.counters, 0, bytes, &self.stream)?;
        }
        for (pos, &program) in programs.iter().enumerate() {
            let p = &self.programs[program];
            if !consecutive {
                self.be
                    .memset_d8_async(p.counters, 0, p.counter_bytes, &self.stream)?;
            }
            if let Some(copy) = p.copy {
                if !self.capped_at_zero.get() {
                    self.be
                        .memcpy_dtod_async(copy.dst, copy.src, copy.bytes, &self.stream)?;
                    continue;
                }
            }
            if let (Some(linear), Some(packed)) = (&p.linear, &self.packed) {
                if self.reuses_projection_input(programs, pos)
                    || self.uses_gelu_packed_input(programs, pos)
                {
                    linear
                        .plan
                        .run_packed(packed.base, linear.w, linear.y, &self.stream)?;
                    continue;
                }
                if !self.capped_at_zero.get() {
                    linear
                        .plan
                        .run(linear.x, linear.w, linear.y, packed.base, &self.stream)?;
                    continue;
                }
            }
            if p.private_intermediates && self.fused_programs_enabled() {
                self.scratch_access
                    .set(packet_rotary::ScratchAccess::Elided);
            }
            if let Some(rotary) = &p.rotary {
                if self.fused_programs_enabled() {
                    rotary.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(swiglu) = &p.swiglu {
                if self.fused_programs_enabled() {
                    swiglu.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(norm) = &p.layer_mod {
                if self.fused_programs_enabled() {
                    norm.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(row_mod) = &p.row_mod {
                if self.fused_programs_enabled() {
                    row_mod.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(norm) = &p.round_rms {
                if self.fused_programs_enabled() {
                    norm.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(norm) = &p.qkv_norm {
                if self.fused_programs_enabled() {
                    norm.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(gelu) = &p.bias_gelu {
                if let Some((kernel, packed)) = self.packed_gelu_launch(programs, pos + 1) {
                    gelu.launch(&self.be, &self.stream, kernel, Some(packed))?;
                    continue;
                }
                if self.fused_programs_enabled() {
                    gelu.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(sdpa) = &p.sdpa {
                if !self.capped_at_zero.get() {
                    sdpa.run(&self.stream)?;
                    continue;
                }
            }
            for seg in 0..p.segments {
                let mut arg = p.kernarg;
                arg.gq_seg_ofs += (seg * 4) as u64;
                arg.gq_cursor += (seg * CTR_STRIDE as usize * 4) as u64;
                let mut params = [&mut arg as *mut DevProgram as *mut std::ffi::c_void];
                self.be.launch_cooperative(
                    self.function,
                    self.grid,
                    BLOCK,
                    self.smem,
                    &mut params,
                    Some(&self.stream),
                )?;
            }
        }
        Ok(())
    }

    /// Every transfer goes through the packet stream: it is NON_BLOCKING, so a legacy-stream copy
    /// is not ordered before the next program (a DtoD copy returns before it lands).
    fn upload(&self, mem: &DeviceMem, offset: usize, bytes: &[u8]) -> Result<()> {
        in_range(mem, offset, bytes.len())?;
        // SAFETY: `bytes` outlives the copy (synchronized below); the range is inside `mem`.
        unsafe {
            self.be
                .memcpy_htod_async(mem.base + offset as u64, bytes, &self.stream)?
        };
        self.be.stream_synchronize(&self.stream)
    }

    fn download(&self, mem: &DeviceMem, offset: usize, bytes: &mut [u8]) -> Result<()> {
        in_range(mem, offset, bytes.len())?;
        // SAFETY: as `upload`.
        unsafe {
            self.be
                .memcpy_dtoh_async(bytes, mem.base + offset as u64, &self.stream)?
        };
        self.be.stream_synchronize(&self.stream)
    }

    fn mem(&self, t: PacketTensor) -> Result<&DeviceMem> {
        self.check_inputs()?;
        self.tensors.get(t.handle).ok_or_else(|| {
            RuntimeError::Device(format!("packet tensor handle {} is missing", t.handle))
        })
    }

    fn check_inputs(&self) -> Result<()> {
        if self.input_failed {
            return Err(RuntimeError::Device(
                "packet input copies did not retire".into(),
            ));
        }
        Ok(())
    }

    fn reserve_inputs(&mut self, size: usize) -> Result<()> {
        if size > 0 && self.input_stage.as_ref().is_none_or(|s| s.len() < size) {
            self.input_stage = Some(self.be.host_alloc_pinned(size)?);
        }
        Ok(())
    }

    pub(crate) fn copy_to_same_context(
        &mut self,
        source: &[PacketTensor],
        consumer: &mut Self,
        destination: &[PacketTensor],
    ) -> Result<bool> {
        if !self.be.shares_context(&consumer.be) {
            return Ok(false);
        }
        if source.len() != destination.len() {
            return Err(RuntimeError::Device(
                "packet tensor copy counts differ".into(),
            ));
        }
        for (&src, &dst) in source.iter().zip(destination) {
            self.check_scratch_readback(src)?;
            check_transfer(src, src.handle, self.mem(src)?.len as usize, dst.bytes)?;
            check_transfer(dst, dst.handle, consumer.mem(dst)?.len as usize, src.bytes)?;
        }
        if source.iter().all(|t| t.bytes == 0) {
            return Ok(true);
        }
        // The producer and consumer have independent nonblocking streams.
        self.be.stream_synchronize(&self.stream)?;
        let mut failed = false;
        let result = submit_writes(
            source.len(),
            |i| {
                let t = source[i];
                if t.bytes == 0 {
                    return Ok(());
                }
                consumer.be.memcpy_dtod_async(
                    consumer.tensors[destination[i].handle].base,
                    self.tensors[t.handle].base,
                    t.bytes as u64,
                    &consumer.stream,
                )
            },
            || consumer.be.stream_synchronize(&consumer.stream),
            || failed = true,
        );
        if failed {
            let error = self.abandon_transfers(source.iter().copied(), result.unwrap_err());
            return Err(consumer.abandon_transfers(destination.iter().copied(), error));
        }
        result.map(|()| true)
    }

    fn abandon_transfers(
        &mut self,
        tensors: impl IntoIterator<Item = PacketTensor>,
        error: RuntimeError,
    ) -> RuntimeError {
        self.input_failed = true;
        std::mem::forget(self.be.clone());
        std::mem::forget(self._resident.clone());
        for tensor in tensors {
            self.tensors[tensor.handle].quarantine();
        }
        #[cfg(target_os = "linux")]
        {
            self.be.quarantine_staging(&error)
        }
        #[cfg(not(target_os = "linux"))]
        {
            error
        }
    }
}

fn input_size(mut sizes: impl Iterator<Item = usize>) -> Result<usize> {
    sizes.try_fold(0usize, |total, bytes| {
        total
            .checked_add(bytes)
            .and_then(|n| n.checked_add(7))
            .map(|n| n & !7)
            .ok_or_else(|| RuntimeError::Device("packet input size overflow".into()))
    })
}

fn device_input_source(be: &CudaBackend, data: PacketData<'_>) -> Option<u64> {
    match data {
        PacketData::Buffer(source) => source
            .cuda_source()
            .filter(|(b, _)| be.shares_context(b))
            .map(|(_, address)| address),
        _ => None,
    }
}

fn host_input_size(be: &CudaBackend, data: PacketData<'_>) -> usize {
    match data {
        PacketData::Zero(_) => 0,
        _ if device_input_source(be, data).is_some() => 0,
        _ => data.len(),
    }
}

fn submit_writes(
    count: usize,
    mut enqueue: impl FnMut(usize) -> Result<()>,
    drain: impl FnOnce() -> Result<()>,
    quarantine: impl FnOnce(),
) -> Result<()> {
    let status = (0..count).try_for_each(&mut enqueue);
    if let Err(error) = drain() {
        quarantine();
        return Err(error);
    }
    status
}

#[cfg(test)]
mod write_tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    #[test]
    #[ignore = "GPU correctness; run through gpuq"]
    fn packet_pool_reuses_released_slots_and_preserves_held_views() {
        use crate::exec::packet_runtime::PacketBufferPool;
        let backend = Arc::new(CudaBackend::new(0).unwrap());
        let stream = backend.stream_create().unwrap();
        let source = Arc::new(backend.alloc(0, 64).unwrap());
        let bytes: Vec<u8> = (0..64).map(|i| (i * 37) as u8).collect();
        backend.upload(&source, 0, &bytes).unwrap();
        let mut pool = PacketBufferPool::cuda(backend.clone(), 48, 2).unwrap();
        let first = pool.acquire(37, source.clone()).unwrap();
        let first_address = first.address();
        let second = pool.acquire(41, source.clone()).unwrap();
        assert_eq!(second.address() - first_address, 48);
        assert!(pool.acquire(1, source.clone()).is_none());
        backend
            .memcpy_dtod_async(first.address(), source.base + 3, 37, &stream)
            .unwrap();
        backend
            .memcpy_dtod_async(second.address(), source.base + 7, 41, &stream)
            .unwrap();
        backend.stream_synchronize(&stream).unwrap();
        // SAFETY: both pending copies were drained above.
        let (first, second) = unsafe { (first.retire(), second.retire()) };
        let view = first.slice(5..29).unwrap();
        drop(first);
        assert!(pool.acquire(1, source.clone()).is_none());
        let mut actual = [0; 24];
        view.read(&mut actual).unwrap();
        assert_eq!(actual, bytes[8..32]);
        drop(view);
        let reused = pool.acquire(48, source.clone()).unwrap();
        assert_eq!(reused.address(), first_address);
        backend.upload(&source, 0, &[0xdd; 64]).unwrap();
        backend
            .memcpy_dtod_async(reused.address(), source.base, 48, &stream)
            .unwrap();
        drop(source);
        backend.stream_synchronize(&stream).unwrap();
        // SAFETY: the reused slot and its retained producer have completed.
        let reused = unsafe { reused.retire() };
        drop(pool);
        let mut old = [0; 41];
        second.read(&mut old).unwrap();
        assert_eq!(old, bytes[7..48]);
        let mut new = [0; 48];
        reused.read(&mut new).unwrap();
        assert_eq!(new, [0xdd; 48]);
    }

    #[test]
    #[ignore = "GPU correctness; SPEECH_BATCH_TEST_ASSETS; run through gpuq"]
    fn cross_packet_transfers_keep_sources_and_validate_the_whole_batch() {
        let assets = std::path::PathBuf::from(std::env::var("SPEECH_BATCH_TEST_ASSETS").unwrap());
        let path = assets.join("codec.pkt");
        let mut src = CudaPacketRuntime::load(&path, 0).unwrap();
        let mut dst = CudaPacketRuntime::load(&path, 0).unwrap();
        let a = src.create_tensor(3).unwrap();
        let b = src.create_tensor(11).unwrap();
        let x = dst.create_tensor(a.bytes).unwrap();
        let y = dst.create_tensor(b.bytes).unwrap();
        src.write_tensor(a, &[1; 3]).unwrap();
        src.write_tensor(b, &[2; 11]).unwrap();
        let snapshots = src.snapshot_tensors(&[a, b]).unwrap();
        assert!(src
            .copy_to_same_context(&[a, b], &mut dst, &[x, x])
            .is_err());
        let mut first = [0; 3];
        dst.read_tensor(x, &mut first).unwrap();
        assert_eq!(first, [0; 3]);
        assert!(src
            .copy_to_same_context(&[a, b], &mut dst, &[x, y])
            .unwrap());
        assert!(dst.input_stage.is_none());
        src.write_tensor(b, &[3; 11]).unwrap();
        drop(src);
        let mut second = [0; 11];
        dst.read_tensor(x, &mut first).unwrap();
        dst.read_tensor(y, &mut second).unwrap();
        assert_eq!(first, [1; 3]);
        assert_eq!(second, [2; 11]);
        snapshots[0].read(&mut first).unwrap();
        snapshots[1].read(&mut second).unwrap();
        assert_eq!(first, [1; 3]);
        assert_eq!(second, [2; 11]);
    }

    #[test]
    #[ignore = "GPU correctness; SPEECH_BATCH_TEST_ASSETS; run through gpuq"]
    fn packet_snapshot_survives_producer_reuse_and_runtime_drop() {
        let assets = std::path::PathBuf::from(std::env::var("SPEECH_BATCH_TEST_ASSETS").unwrap());
        let mut producer = CudaPacketRuntime::load(&assets.join("codec.pkt"), 0).unwrap();
        let resident = Arc::downgrade(&producer._resident);
        let input = producer.create_tensor(64).unwrap();
        let bytes: Vec<u8> = (0..64).map(|i| (i * 37) as u8).collect();
        producer.write_tensor(input, &bytes).unwrap();
        let snapshot = producer.snapshot_tensor(input, 7, 41).unwrap();
        let view = snapshot.slice(3..35).unwrap();
        producer.write_tensor(input, &[0x55; 64]).unwrap();
        drop(producer);
        drop(snapshot);
        assert!(resident.upgrade().is_some());
        let mut output = [0u8; 32];
        view.read(&mut output).unwrap();
        assert_eq!(&output, &bytes[10..42]);
        std::thread::spawn(move || {
            let mut consumer = CudaPacketRuntime::load(&assets.join("codec.pkt"), 0).unwrap();
            let target = consumer.create_tensor(64).unwrap();
            consumer.write_tensor(target, &[0xa5; 64]).unwrap();
            assert!(consumer.input_stage.is_none());
            consumer.write_tensor_from(target, 5, &view).unwrap();
            assert!(
                consumer.input_stage.is_none(),
                "same-context copy fell back to host staging"
            );
            let mut actual = [0u8; 64];
            consumer.read_tensor(target, &mut actual).unwrap();
            let mut expected = [0xa5; 64];
            expected[5..37].copy_from_slice(&bytes[10..42]);
            assert_eq!(actual, expected);
            let first = view.slice(0..11).unwrap();
            let second = view.slice(7..24).unwrap();
            consumer
                .write_tensors(&[
                    PacketWrite {
                        tensor: target,
                        offset: 2,
                        data: PacketData::Zero(46),
                    },
                    PacketWrite {
                        tensor: target,
                        offset: 3,
                        data: PacketData::Buffer(&first),
                    },
                    PacketWrite {
                        tensor: target,
                        offset: 9,
                        data: PacketData::Buffer(&second),
                    },
                    PacketWrite {
                        tensor: target,
                        offset: 64,
                        data: PacketData::Zero(0),
                    },
                ])
                .unwrap();
            assert!(
                consumer.input_stage.is_none(),
                "device-only batch staged on host"
            );
            expected[2..48].fill(0);
            expected[3..14].copy_from_slice(&bytes[10..21]);
            expected[9..26].copy_from_slice(&bytes[17..34]);
            consumer.read_tensor(target, &mut actual).unwrap();
            assert_eq!(actual, expected);
            for data in [PacketData::Zero(usize::MAX), PacketData::Buffer(&view)] {
                assert!(consumer
                    .write_tensors(&[
                        PacketWrite {
                            tensor: target,
                            offset: 0,
                            data: PacketData::Zero(64)
                        },
                        PacketWrite {
                            tensor: target,
                            offset: 63,
                            data
                        },
                    ])
                    .is_err());
                consumer.read_tensor(target, &mut actual).unwrap();
                assert_eq!(actual, expected);
            }
            for offset in [63, usize::MAX] {
                assert!(consumer.write_tensor_from(target, offset, &view).is_err());
                consumer.read_tensor(target, &mut actual).unwrap();
                assert_eq!(actual, expected);
            }
            assert!(consumer.snapshot_tensor(target, 60, 5).is_err());
            assert!(consumer
                .write_tensor_from(
                    PacketTensor {
                        bytes: 63,
                        ..target
                    },
                    0,
                    &view
                )
                .is_err());
            let host: PacketBuffer = vec![9, 8, 7].into();
            consumer
                .write_tensors(&[
                    PacketWrite {
                        tensor: target,
                        offset: 1,
                        data: PacketData::Buffer(&host),
                    },
                    PacketWrite {
                        tensor: target,
                        offset: 6,
                        data: PacketData::Buffer(&first),
                    },
                    PacketWrite {
                        tensor: target,
                        offset: 12,
                        data: PacketData::Zero(2),
                    },
                    PacketWrite {
                        tensor: target,
                        offset: 15,
                        data: PacketData::Host(&[5, 4, 3, 2, 1]),
                    },
                ])
                .unwrap();
            assert!(consumer.input_stage.is_some());
            assert_eq!(consumer.input_stage.as_ref().unwrap().len(), 16);
            expected[1..4].copy_from_slice(&[9, 8, 7]);
            expected[6..17].copy_from_slice(&bytes[10..21]);
            expected[12..14].fill(0);
            expected[15..20].copy_from_slice(&[5, 4, 3, 2, 1]);
            consumer.read_tensor(target, &mut actual).unwrap();
            assert_eq!(actual, expected);
            drop(first);
            drop(second);
            drop(view);
            assert!(resident.upgrade().is_none());
        })
        .join()
        .unwrap();
    }

    #[test]
    fn input_writes_drain_after_success_or_any_enqueue_failure() {
        for failure in [None, Some(0), Some(1), Some(2)] {
            for drain_fails in [false, true] {
                let seen = RefCell::new(Vec::new());
                let quarantined = Cell::new(false);
                let result = submit_writes(
                    3,
                    |i| {
                        seen.borrow_mut().push(i);
                        if failure == Some(i) {
                            Err(RuntimeError::Device("enqueue".into()))
                        } else {
                            Ok(())
                        }
                    },
                    || {
                        seen.borrow_mut().push(3);
                        if drain_fails {
                            Err(RuntimeError::Device("drain".into()))
                        } else {
                            Ok(())
                        }
                    },
                    || quarantined.set(true),
                );
                let mut expected: Vec<_> = (0..failure.map_or(3, |i| i + 1)).collect();
                expected.push(3);
                assert_eq!(*seen.borrow(), expected);
                assert_eq!(quarantined.get(), drain_fails);
                assert_eq!(result.is_err(), failure.is_some() || drain_fails);
            }
        }
    }

    #[test]
    #[ignore = "GPU correctness; SPEECH_BATCH_TEST_ASSETS; run through gpuq"]
    fn packet_bulk_writes_preserve_ranges_order_and_reuse() {
        let assets = std::path::PathBuf::from(std::env::var("SPEECH_BATCH_TEST_ASSETS").unwrap());
        let mut rt = CudaPacketRuntime::load(&assets.join("codec.pkt"), 0).unwrap();
        let t = rt.create_tensor(64).unwrap();
        for size in [7, 23, 3, 47, 7] {
            let initial = [0xa5; 64];
            rt.write_tensor(t, &initial).unwrap();
            let first = vec![0x37; size];
            let writes = [
                PacketWrite {
                    tensor: t,
                    offset: 5,
                    data: PacketData::Host(&first),
                },
                PacketWrite {
                    tensor: t,
                    offset: 9,
                    data: PacketData::Host(&[1, 2, 3, 4]),
                },
                PacketWrite {
                    tensor: t,
                    offset: 64,
                    data: PacketData::Host(&[]),
                },
            ];
            rt.write_tensors(&writes).unwrap();
            let mut expected = initial;
            expected[5..5 + size].copy_from_slice(&first);
            expected[9..13].copy_from_slice(&[1, 2, 3, 4]);
            let mut actual = [0; 64];
            rt.read_tensor(t, &mut actual).unwrap();
            assert_eq!(actual, expected);
            assert!(rt
                .write_tensors(&[
                    PacketWrite {
                        tensor: t,
                        offset: 0,
                        data: PacketData::Host(&[0xff]),
                    },
                    PacketWrite {
                        tensor: t,
                        offset: usize::MAX,
                        data: PacketData::Host(&[1]),
                    },
                ])
                .is_err());
            rt.read_tensor(t, &mut actual).unwrap();
            assert_eq!(actual, expected, "validation must precede all transfers");
            assert!(rt
                .write_tensors(&[PacketWrite {
                    tensor: PacketTensor { bytes: 63, ..t },
                    offset: 0,
                    data: PacketData::Host(&[1]),
                }])
                .is_err());
        }
        rt.prepare_writes(&[t, t, t]).unwrap();
        let pointer = rt.input_stage.as_ref().unwrap().as_ptr();
        rt.write_tensors(&[PacketWrite {
            tensor: t,
            offset: 0,
            data: PacketData::Host(&[0xa5; 64]),
        }])
        .unwrap();
        assert_eq!(
            pointer,
            rt.input_stage.as_ref().unwrap().as_ptr(),
            "prepared input staging grew"
        );
        assert!(input_size([usize::MAX].into_iter()).is_err());
    }
}

impl PacketRuntime for CudaPacketRuntime {
    fn cuda_packet(&mut self) -> Option<&mut Self> {
        Some(self)
    }

    fn tensor(&self, name: &str) -> Option<PacketTensor> {
        let handle = self.names.iter().position(|n| n == name)?;
        self.observe_scratch(handle);
        Some(PacketTensor {
            handle,
            bytes: self.tensors[handle].len as usize,
        })
    }

    fn write_tensors(&mut self, writes: &[PacketWrite<'_>]) -> Result<()> {
        self.check_inputs()?;
        for w in writes {
            let mem = self.mem(w.tensor)?;
            check_transfer(
                w.tensor,
                w.tensor.handle,
                mem.len as usize,
                mem.len as usize,
            )?;
            w.check()?;
        }
        if writes.iter().all(|w| w.data.is_empty()) {
            return Ok(());
        }
        let size = input_size(writes.iter().map(|w| host_input_size(&self.be, w.data)))?;
        self.reserve_inputs(size)?;
        let mut offset = 0;
        for w in writes {
            let len = host_input_size(&self.be, w.data);
            if len > 0 {
                let stage = self.input_stage.as_mut().unwrap();
                w.data
                    .read(&mut stage.as_mut_slice()[offset..offset + len])?;
                offset = (offset + len + 7) & !7;
            }
        }
        let mut offset = 0;
        let mut failed = false;
        let result = submit_writes(
            writes.len(),
            |i| {
                let w = &writes[i];
                let len = w.data.len();
                if len == 0 {
                    return Ok(());
                }
                let target = self.tensors[w.tensor.handle].base + w.offset as u64;
                if let PacketData::Zero(_) = w.data {
                    return self.be.memset_d8_async(target, 0, len, &self.stream);
                }
                if let Some(source) = device_input_source(&self.be, w.data) {
                    return self
                        .be
                        .memcpy_dtod_async(target, source, len as u64, &self.stream);
                }
                let stage = self.input_stage.as_ref().unwrap();
                let source = &stage.as_slice()[offset..offset + len];
                offset = (offset + len + 7) & !7;
                // SAFETY: validated ranges, owned pinned source, and the batch drains below.
                unsafe { self.be.memcpy_htod_async(target, source, &self.stream) }
            },
            || self.be.stream_synchronize(&self.stream),
            || failed = true,
        );
        if failed {
            // Unproven completion must retain buffers and the backend's small-copy kernel.
            if let Some(stage) = self.input_stage.take() {
                std::mem::forget(stage);
            }
            for w in writes {
                if let PacketData::Buffer(source) = w.data {
                    std::mem::forget(source.clone());
                }
            }
            return Err(
                self.abandon_transfers(writes.iter().map(|w| w.tensor), result.unwrap_err())
            );
        }
        result
    }

    fn prepare_writes(&mut self, tensors: &[PacketTensor]) -> Result<()> {
        self.check_inputs()?;
        for &t in tensors {
            let mem = self.mem(t)?;
            check_transfer(t, t.handle, mem.len as usize, mem.len as usize)?;
        }
        self.reserve_inputs(input_size(tensors.iter().map(|t| t.bytes))?)
    }

    fn snapshot_tensor(
        &mut self,
        tensor: PacketTensor,
        offset: usize,
        bytes: usize,
    ) -> Result<PacketBuffer> {
        self.check_scratch_readback(tensor)?;
        let source = self.mem(tensor)?;
        check_transfer(
            tensor,
            tensor.handle,
            source.len as usize,
            source.len as usize,
        )?;
        check_region(tensor, offset, bytes)?;
        if bytes == 0 {
            return Ok(Vec::new().into());
        }
        let address = source.base + offset as u64;
        let mut snapshot = self.be.alloc(0, bytes as u64)?;
        let mut failed = false;
        let result = submit_writes(
            1,
            |_| {
                self.be
                    .memcpy_dtod_async(snapshot.base, address, bytes as u64, &self.stream)
            },
            || self.be.stream_synchronize(&self.stream),
            || failed = true,
        );
        if failed {
            snapshot.quarantine();
            return Err(self.abandon_transfers([tensor], result.unwrap_err()));
        }
        result?;
        Ok(PacketBuffer::completed_cuda(
            snapshot,
            self.be.clone(),
            bytes,
            self._resident.clone(),
        ))
    }

    fn snapshot_tensors(&mut self, tensors: &[PacketTensor]) -> Result<Vec<PacketBuffer>> {
        for &t in tensors {
            self.check_scratch_readback(t)?;
            check_transfer(t, t.handle, self.mem(t)?.len as usize, t.bytes)?;
        }
        let bytes = input_size(tensors.iter().map(|t| t.bytes))?;
        if bytes == 0 {
            return Ok(tensors.iter().map(|_| Vec::new().into()).collect());
        }
        let mut snapshot = self.be.alloc(0, bytes as u64)?;
        let mut offset = 0;
        let mut failed = false;
        let result = submit_writes(
            tensors.len(),
            |i| {
                let t = tensors[i];
                if t.bytes == 0 {
                    return Ok(());
                }
                self.be.memcpy_dtod_async(
                    snapshot.base + offset as u64,
                    self.tensors[t.handle].base,
                    t.bytes as u64,
                    &self.stream,
                )?;
                offset = (offset + t.bytes + 7) & !7;
                Ok(())
            },
            || self.be.stream_synchronize(&self.stream),
            || failed = true,
        );
        if failed {
            snapshot.quarantine();
            return Err(self.abandon_transfers(tensors.iter().copied(), result.unwrap_err()));
        }
        result?;
        let buffer =
            PacketBuffer::completed_cuda(snapshot, self.be.clone(), bytes, self._resident.clone());
        let mut offset = 0;
        tensors
            .iter()
            .map(|t| {
                let start = offset;
                offset = (start + t.bytes + 7) & !7;
                buffer.slice(start..start + t.bytes)
            })
            .collect()
    }

    fn write_tensor(&mut self, tensor: PacketTensor, bytes: &[u8]) -> Result<()> {
        let mem = self.mem(tensor)?;
        check_transfer(tensor, tensor.handle, mem.len as usize, bytes.len())?;
        self.upload(mem, 0, bytes)
    }

    fn read_tensor(&self, tensor: PacketTensor, bytes: &mut [u8]) -> Result<()> {
        self.check_scratch_readback(tensor)?;
        let mem = self.mem(tensor)?;
        check_transfer(tensor, tensor.handle, mem.len as usize, bytes.len())?;
        self.download(mem, 0, bytes)
    }

    fn write_tensor_at(&mut self, tensor: PacketTensor, offset: usize, bytes: &[u8]) -> Result<()> {
        let mem = self.mem(tensor)?;
        check_transfer(tensor, tensor.handle, mem.len as usize, mem.len as usize)?;
        self.upload(mem, offset, bytes)
    }

    fn read_tensor_at(&self, tensor: PacketTensor, offset: usize, bytes: &mut [u8]) -> Result<()> {
        self.check_scratch_readback(tensor)?;
        let mem = self.mem(tensor)?;
        check_transfer(tensor, tensor.handle, mem.len as usize, mem.len as usize)?;
        self.download(mem, offset, bytes)
    }

    fn copy_tensor(
        &mut self,
        source: PacketTensor,
        source_offset: usize,
        target: PacketTensor,
        target_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        self.check_scratch_readback(source)?;
        let (s, t) = (self.mem(source)?, self.mem(target)?);
        check_copy(
            source,
            s.len as usize,
            source_offset,
            target,
            t.len as usize,
            target_offset,
            bytes,
        )?;
        self.be.memcpy_dtod_async(
            t.base + target_offset as u64,
            s.base + source_offset as u64,
            bytes as u64,
            &self.stream,
        )
    }

    fn create_tensor(&mut self, bytes: usize) -> Result<PacketTensor> {
        let mem = self.be.alloc(0, (bytes as u64).max(4))?;
        self.be
            .memset_d8_async(mem.base, 0, mem.len as usize, &self.stream)?;
        self.be.stream_synchronize(&self.stream)?;
        self.tensors.push(mem);
        // Unnamed: `tensor(name)` never resolves it; only its handle does.
        self.names.push(String::new());
        Ok(PacketTensor {
            handle: self.tensors.len() - 1,
            bytes,
        })
    }

    fn run(&mut self, program: usize) -> Result<()> {
        self.run_sequence(&[program])
    }

    /// Every program is enqueued on the one stream (stream order is the dependency), as one
    /// CUDA graph after the first run of a sequence; one sync.
    fn run_sequence(&mut self, programs: &[usize]) -> Result<()> {
        self.check_inputs()?;
        if let Some(&bad) = programs.iter().find(|&&p| p >= self.programs.len()) {
            return Err(RuntimeError::Rejected(format!(
                "packet program {bad} is missing"
            )));
        }
        let cache = if self.capped_at_zero.get() {
            1
        } else if !self.fused_programs_enabled() {
            2
        } else {
            0
        };
        if !self.graphs[cache].contains_key(programs) {
            let graph = match self
                .be
                .graph_capture(&self.stream, || self.enqueue(programs))
            {
                Ok(g) => Some(g),
                Err(error) => {
                    tracing::warn!(%error, programs = programs.len(), "packet sequence graph capture failed; launching directly");
                    None
                }
            };
            self.graphs[cache].insert(programs.to_vec(), graph);
        }
        self.be.event_record(&self.events.0, &self.stream)?;
        match self.graphs[cache].get(programs).and_then(Option::as_ref) {
            Some(graph) => self.be.graph_launch(graph, &self.stream)?,
            None => self.enqueue(programs)?,
        }
        self.be.event_record(&self.events.1, &self.stream)?;
        self.be.stream_synchronize(&self.stream)?;
        self.last_us = f64::from(self.be.event_elapsed_ms(&self.events.0, &self.events.1)?) * 1e3;
        Ok(())
    }

    fn set_attention_prefix_padding(
        &mut self,
        programs: &[usize],
        rows: u32,
        skip: u32,
    ) -> Result<()> {
        let state = &mut self.padding;
        if skip == 0 && state.active == 0 {
            return Ok(());
        }
        if skip >= rows || self.capped_at_zero.get() {
            return Err(RuntimeError::Rejected(
                "invalid padded attention view".into(),
            ));
        }
        if state.sequence.is_empty() {
            let mut slots = Vec::new();
            for &index in programs {
                let p = self.programs.get(index).ok_or_else(|| {
                    RuntimeError::Rejected("missing joint attention program".into())
                })?;
                if p.contains_attention {
                    if p.sdpa.is_none() || slots.contains(&index) {
                        return Err(RuntimeError::Rejected(
                            "padded edit needs distinct dense joint SDPA stages".into(),
                        ));
                    }
                    slots.push(index);
                }
            }
            if slots.is_empty() {
                return Err(RuntimeError::Rejected("joint attention is missing".into()));
            }
            state.slots = slots;
            state.sequence = programs.to_vec();
            state.rows = rows;
        }
        if state.sequence != programs || state.rows != rows {
            return Err(RuntimeError::Rejected(
                "joint attention sequence changed during sampling".into(),
            ));
        }
        if state.active == skip {
            return Ok(());
        }
        let (mut graphs, mut plans) = if let Some(variant) = state.variants.remove(&skip) {
            variant
        } else {
            let originals = state.variants.get(&0);
            let plans = state
                .slots
                .iter()
                .enumerate()
                .map(|(i, &p)| {
                    originals
                        .map_or_else(|| self.programs[p].sdpa.as_ref().unwrap(), |(_, v)| &v[i])
                        .suffix(rows, skip)
                })
                .collect::<Result<Vec<_>>>()?;
            (Default::default(), plans)
        };
        for (&index, plan) in state.slots.iter().zip(&mut plans) {
            std::mem::swap(self.programs[index].sdpa.as_mut().unwrap(), plan);
        }
        std::mem::swap(&mut self.graphs, &mut graphs);
        state.variants.insert(state.active, (graphs, plans));
        state.active = skip;
        Ok(())
    }

    fn last_run_us(&self) -> f64 {
        self.last_us
    }
}
