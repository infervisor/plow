//! A self-contained packet (weights embedded, no language-model step protocol) on the CUDA
//! interpreter: the `PacketRuntime` for forward pipelines such as the Qwen3-ASR audio encoder.
//! Every program runs as one cooperative launch per global-queue segment of the speech object
//! (`interp_sm90a_speech.cubin`, `interp_sm120_speech.cubin` or `interp_sm89_speech.cubin`, the
//! interpreter with the FP32 speech arms).

#[path = "edit_row_trial.rs"]
mod edit_row_trial;
use edit_row_trial::ProjectionInput;
use std::collections::{hash_map::Entry, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use packet::dev::{DevProgram, CTR_STRIDE};

use super::{packet_pointwise, packet_rotary, pod_bytes, BLOCK};
use crate::asset::devblob::DevBlob;
use crate::device::cuda::lt::{Lt, Plan, Projection, SplitBiasProjection, VectorCast};
use crate::device::cuda::sdpa::{
    causal::CausalAttention,
    conv::{conv_scratch_bytes, RoundedConv, UpsampleConv, VisionPatchConv},
    Dnn, JoinedInputs, KvInputs, Sdpa, SplitOutput, SplitPacking,
};
use crate::device::cuda::{CudaBackend, CudaEvent, CudaStream, GraphExec, KernelFn, PinnedHost};
use crate::device::{Backend, DeviceMem, Module};
use crate::exec::packet_runtime::{
    check_copy, check_region, check_transfer, ImagePrefixStage, PacketBuffer, PacketData,
    PacketRuntime, PacketTensor, PacketWrite,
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
    rows: u32,
    src_pitch: u64,
    dst_pitch: u64,
}

fn device_copy(
    pitched: bool,
    insts: &[packet::dev::DevInst64],
    tensor: impl Fn(u16) -> Option<(u64, u64)>,
) -> Result<DeviceCopy> {
    let invalid = || RuntimeError::Rejected("invalid device copy program or tensor extent".into());
    let [d] = insts else {
        return Err(invalid());
    };
    let [1, rows, cols, src_stride, src_offset, dst_stride, dst_offset, 0] = d.i else {
        return Err(invalid());
    };
    if cols == 0
        || rows == 0
        || rows.checked_mul(cols).is_none()
        || (rows > 1) != pitched
        || d.fj != [0; 3]
        || d.op != packet::dev::DevOp::CopyColsF32 as u16
        || d.t[0] == d.t[1]
        || d.t[2..] != [packet::dev::TENSOR_NONE16; 6]
    {
        return Err(invalid());
    }
    let bytes = u64::from(cols) * 4;
    let address = |id, col, stride| {
        let (base, len) = tensor(id).ok_or_else(invalid)?;
        let offset = u64::from(col) * 4;
        let pitch = u64::from(stride) * 4;
        let end = u64::from(rows - 1)
            .checked_mul(pitch)
            .and_then(|n| n.checked_add(offset + bytes));
        if (pitched && offset + bytes > pitch) || end.is_none_or(|end| end > len) {
            return Err(invalid());
        }
        base.checked_add(offset).ok_or_else(invalid)
    };
    Ok(DeviceCopy {
        src: address(d.t[1], src_offset, src_stride)?,
        dst: address(d.t[0], dst_offset, dst_stride)?,
        bytes,
        rows,
        src_pitch: u64::from(src_stride) * 4,
        dst_pitch: u64::from(dst_stride) * 4,
    })
}

fn rectangular_kv_sources(
    [q, kv, heads, hd]: [u32; 4],
    [query, keys, values, _]: [u64; 4],
    [kp, kt, vp, vt]: [DeviceCopy; 4],
) -> Option<([u64; 2], [u64; 2])> {
    let rows = kv.checked_sub(q).filter(|&n| n > 0)?;
    let width = u64::from(heads)
        .checked_mul(u64::from(hd))?
        .checked_mul(4)?;
    let prefix = width.checked_mul(u64::from(rows))?;
    let target = width.checked_mul(u64::from(q))?;
    let full = prefix.checked_add(target)?;
    if width == 0 || q == 0 || width % 16 != 0 || kp.src.checked_add(width)? != vp.src {
        return None;
    }
    let destinations = [
        (keys, keys.checked_add(full)?),
        (values, values.checked_add(full)?),
    ];
    let overlap = |a: (u64, u64), b: (u64, u64)| a.0 < b.1 && b.0 < a.1;
    let cache_span = (kp.src, kp.src.checked_add(prefix.checked_mul(2)?)?);
    let query_span = (query, query.checked_add(target)?);
    if overlap(destinations[0], destinations[1]) {
        return None;
    }
    for (k, t, (wide, _)) in [(kp, kt, destinations[0]), (vp, vt, destinations[1])] {
        if k.rows != rows
            || k.bytes != width
            || k.src_pitch != 2 * width
            || k.dst_pitch != width
            || k.dst != wide
            || t.rows != 1
            || t.bytes != target
            || t.dst != wide.checked_add(prefix)?
            || [k.src, t.src, wide].iter().any(|p| p % 16 != 0)
        {
            return None;
        }
        let target_span = (t.src, t.src.checked_add(target)?);
        if destinations.iter().any(|&dst| {
            overlap(dst, cache_span) || overlap(dst, target_span) || overlap(dst, query_span)
        }) {
            return None;
        }
    }
    Some(([kp.src, vp.src], [kt.src, vt.src]))
}

#[test]
fn rectangular_join_requires_interleaved_prefix_and_complete_distinct_outputs() {
    let p = DeviceCopy {
        src: 128,
        dst: 512,
        bytes: 16,
        rows: 2,
        src_pitch: 32,
        dst_pitch: 16,
    };
    let t = DeviceCopy {
        src: 256,
        dst: 544,
        bytes: 64,
        rows: 1,
        src_pitch: 0,
        dst_pitch: 0,
    };
    let copies = [
        p,
        t,
        DeviceCopy {
            src: 144,
            dst: 768,
            ..p
        },
        DeviceCopy {
            src: 352,
            dst: 800,
            ..t
        },
    ];
    let check = |c| rectangular_kv_sources([4, 6, 1, 4], [912, 512, 768, 1152], c);
    assert_eq!(check(copies), Some(([128, 144], [256, 352])));
    for (i, bad) in [
        (0, DeviceCopy { src_pitch: 48, ..p }),
        (0, DeviceCopy { rows: 1, ..p }),
        (1, DeviceCopy { dst: 560, ..t }),
        (1, DeviceCopy { src: 768, ..t }),
        (1, DeviceCopy { bytes: 48, ..t }),
        (
            2,
            DeviceCopy {
                src: 160,
                ..copies[2]
            },
        ),
    ] {
        let mut other = copies;
        other[i] = bad;
        assert!(check(other).is_none());
    }
    assert!(rectangular_kv_sources([4, 6, 1, 4], [512, 512, 768, 1152], copies).is_none());
    assert!(rectangular_kv_sources([6, 6, 1, 4], [912, 512, 768, 1152], copies).is_none());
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
    let check = |d| {
        device_copy(false, &[d], |i| {
            [(500, 32), (100, 28)].get(i as usize).copied()
        })
    };
    assert_eq!(
        check(d).unwrap(),
        DeviceCopy {
            src: 108,
            dst: 512,
            bytes: 20,
            rows: 1,
            src_pitch: 492,
            dst_pitch: 392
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
    let mut pitched = d;
    pitched.i = [1, 2, 4, 8, 4, 4, 0, 0];
    let validate = |x| device_copy(true, &[x], |_| Some((256, 64)));
    let result = validate(pitched).unwrap();
    assert_eq!(
        (
            result.src,
            result.dst,
            result.rows,
            result.src_pitch,
            result.dst_pitch
        ),
        (272, 256, 2, 32, 16)
    );
    pitched.i[4] = 5;
    assert!(validate(pitched).is_err());
    pitched.i = [1, 1 << 16, 1 << 16, 1 << 16, 0, 1 << 16, 0, 0];
    assert!(device_copy(true, &[pitched], |_| Some((0, u64::MAX))).is_err());
}

struct Linear {
    plan: Arc<Projection>,
    packed_output: Option<(Arc<Plan>, KernelFn)>,
    x: u64,
    w: u64,
    y: u64,
}

// A later projection and SwiGLU must replace all five floating-point ranges
// before any other access. Shorter dispatches materialize the intermediates.
fn swiglu_overwrite_end<'a>(
    mut programs: impl Iterator<Item = &'a [packet::dev::DevInst64]>,
    consumer: usize,
    swiglu: &HashMap<usize, ([u16; 5], u32, u32)>,
    projections: &HashSet<usize>,
) -> Option<usize> {
    let &(h, count, width) = swiglu.get(&consumer.checked_sub(1)?)?;
    let [x, _, _, _, y] = h;
    let [current] = programs.next()? else {
        return None;
    };
    if !packet::dev::projection_uses_activation(y, count, width, current)
        || h.contains(&current.t[0])
        || h.contains(&current.t[2])
    {
        return None;
    }
    let (i, next) = next_scratch_access(programs, consumer, &h)?;
    let &next_shape = swiglu.get(&(i + 1))?;
    (projections.contains(&i)
        && next.t[0] == x
        && !h.iter().any(|handle| next.t[1..].contains(handle))
        && next.i[0].checked_mul(next.i[1]) == Some(count.checked_mul(2)?)
        && next_shape == (h, count, width))
        .then_some(i + 1)
}

fn next_scratch_program<'a>(
    programs: impl Iterator<Item = &'a [packet::dev::DevInst64]>,
    consumer: usize,
    scratch: &[u16],
) -> Option<(usize, &'a [packet::dev::DevInst64])> {
    for (offset, insts) in programs.enumerate() {
        let i = consumer + 1 + offset;
        let mut touched = false;
        for inst in insts {
            if !explicit_image_tensor_access(inst.op) {
                return None;
            }
            touched |= scratch.iter().any(|handle| inst.t.contains(handle));
        }
        if !touched {
            continue;
        }
        return Some((i, insts));
    }
    None
}

fn next_scratch_access<'a>(
    programs: impl Iterator<Item = &'a [packet::dev::DevInst64]>,
    consumer: usize,
    scratch: &[u16],
) -> Option<(usize, &'a packet::dev::DevInst64)> {
    let (i, [next]) = next_scratch_program(programs, consumer, scratch)? else {
        return None;
    };
    Some((i, next))
}

// Each validated join covers the complete Q, K and V ranges, with disjoint sources.
fn join_overwrite_end<'a>(
    current: &packet::dev::DevInst64,
    index: usize,
    following: impl Iterator<Item = &'a [packet::dev::DevInst64]>,
    validated_join: impl FnOnce(usize) -> Option<&'a packet::dev::DevInst64>,
) -> Option<usize> {
    let (first, _) = next_scratch_access(following, index, &current.t[1..4])?;
    let end = first.checked_add(6)?;
    let later = validated_join(end)?;
    (later.t[1..4] == current.t[1..4] && later.i == current.i).then_some(end)
}

#[test]
fn narrow_join_needs_an_identical_complete_overwrite_before_another_read() {
    use packet::dev::{DevInst64, DevOp, TENSOR_NONE16};
    let mut current = DevInst64 {
        op: DevOp::AttentionF32 as u16,
        t: [TENSOR_NONE16; 8],
        ..Default::default()
    };
    current.t[..4].copy_from_slice(&[7, 2, 3, 4]);
    current.i[..3].copy_from_slice(&[8, 8, 4]);
    let mut copy = current;
    copy.op = DevOp::CopyColsF32 as u16;
    copy.t = [TENSOR_NONE16; 8];
    copy.t[..2].copy_from_slice(&[2, 10]);
    let mut gap = copy;
    gap.t[0] = 9;
    let check = |gap: DevInst64, later: DevInst64, valid| {
        let frame = [[gap], [copy]];
        join_overwrite_end(&current, 13, frame.iter().map(|p| p.as_slice()), |i| {
            (valid && i == 21).then_some(&later)
        })
    };
    assert_eq!(check(gap, current, true), Some(21));
    assert_eq!(check(gap, current, false), None);
    let mut aliased = gap;
    aliased.t[1] = 3;
    assert_eq!(check(aliased, current, true), None);
    let mut changed = current;
    changed.t.swap(2, 3);
    assert_eq!(check(gap, changed, true), None);
    changed = current;
    changed.i[0] -= 1;
    assert_eq!(check(gap, changed, true), None);
    gap.op = u16::MAX;
    assert_eq!(check(gap, current, true), None);
}

fn weighted_rotary_overwrite<'a>(
    programs: impl Iterator<Item = &'a [packet::dev::DevInst64]>,
    rotary: usize,
    norm: &packet::dev::RoundRms128,
    projections: &HashSet<usize>,
    next_rms: impl FnOnce(usize) -> Option<&'a packet::dev::RoundRms128>,
) -> Option<usize> {
    let [input, _, _, scaled] = norm.handles;
    let (i, projection) = next_scratch_access(programs, rotary, &[input, scaled])?;
    let next = next_rms(i + 1)?;
    (projections.contains(&i)
        && projection.t[0] == input
        && !projection.t[1..]
            .iter()
            .any(|h| *h == input || *h == scaled)
        && projection.i[0].checked_mul(projection.i[1]) == Some(norm.head_rows.checked_mul(128)?)
        && next.head_rows == norm.head_rows
        && next.handles[0] == input
        && next.handles[3] == scaled)
        .then_some(i + 1)
}

fn gelu_overwrite_end<'a>(
    mut programs: impl Iterator<Item = &'a [packet::dev::DevInst64]>,
    consumer: usize,
    activations: &HashMap<usize, ([u16; 3], u32, u32)>,
    projections: &HashSet<usize>,
) -> Option<usize> {
    let &shape @ ([out, input, _], count, width) = activations.get(&consumer.checked_sub(1)?)?;
    let scratch = [out, input];
    let [current] = programs.next()? else {
        return None;
    };
    if !packet::dev::projection_uses_gelu_output(shape, current)
        || scratch.contains(&current.t[0])
        || scratch.contains(&current.t[2])
    {
        return None;
    }
    let (i, next) = next_scratch_access(programs, consumer, &scratch)?;
    let &([next_out, next_input, next_bias], next_count, next_width) = activations.get(&(i + 1))?;
    (projections.contains(&i)
        && next.t[0] == input
        && !next.t[1..].iter().any(|t| scratch.contains(t))
        && next.i[0].checked_mul(next.i[1]) == Some(count)
        && !scratch.contains(&next_bias)
        && (next_out, next_input, next_count, next_width) == (out, input, count, width))
        .then_some(i + 1)
}

fn reaches_activation_overwrite(sequence: &[usize], end: usize) -> bool {
    for pair in sequence.windows(2) {
        if pair[1] <= pair[0] || pair[1] > end {
            return false;
        }
        if pair[1] == end {
            return pair[0].checked_add(1) == Some(end);
        }
    }
    false
}

#[test]
fn swiglu_requires_both_writes_on_the_selected_forward_branch() {
    assert!(reaches_activation_overwrite(&[1, 2, 3, 4, 5], 5));
    assert!(reaches_activation_overwrite(&[1, 4, 5, 0], 5));
    for path in [&[1, 3, 5][..], &[1, 4], &[1, 6, 4, 5], &[1, 3, 2, 4, 5]] {
        assert!(!reaches_activation_overwrite(path, 5));
    }
}

use packet::dev::explicit_image_tensor_access;

// An unknown opcode may hold handles outside t[]. Only share matrices consumed exclusively
// as dense GEMM weights, across every program, with no pipeline binding in either packet.
fn private_projection_weights<'a>(
    blob: &'a DevBlob,
    asset: &crate::exec::packet_runtime::PacketAsset,
) -> HashMap<&'a str, usize> {
    use packet::dev::DevOp;
    let mut candidate = vec![false; blob.tensors.len()];
    let mut disallowed = vec![false; blob.tensors.len()];
    for inst in blob.progs.iter().flat_map(|p| &p.insts) {
        if !explicit_image_tensor_access(inst.op) && inst.op != DevOp::GatherRowsF32 as u16 {
            return HashMap::new();
        }
        for (index, &operand) in inst.t.iter().enumerate() {
            let h = usize::from(operand);
            if h < candidate.len() {
                if inst.op == DevOp::DenseGemmF32 as u16 && index == 2 {
                    candidate[h] = true;
                } else {
                    disallowed[h] = true;
                }
            }
        }
    }
    let visible: HashSet<_> = asset
        .pipelines()
        .iter()
        .flat_map(|p| p.tensors.values())
        .map(|t| t.name.as_str())
        .collect();
    blob.tensors
        .iter()
        .enumerate()
        .filter(|(h, t)| {
            candidate[*h]
                && !disallowed[*h]
                && !visible.contains(t.name.as_str())
                && t.init
                    .as_ref()
                    .is_some_and(|r| r.len() as u64 == t.bytes && t.bytes >= 4)
        })
        .map(|(h, t)| (t.name.as_str(), h))
        .collect()
}

#[cfg(test)]
fn paired_weight_test_packet(value: u8) -> Vec<u8> {
    use packet::dev::DevOp;
    use packet::devbuild::{Builder, Model, SectionData, SECT_METADATA};
    let mut b = Builder::new(1);
    let x = b.tensor("input", 16);
    let y = b.tensor("output", 16);
    let hidden = b.tensor_init("private", vec![1; 64]);
    let exposed = b.tensor_init("external", vec![1; 64]);
    let unequal = b.tensor_init("unequal", vec![value; 64]);
    for w in [hidden, exposed, unequal] {
        b.emit(DevOp::DenseGemmF32, b.all(), &[], |i| {
            i.t[..3].copy_from_slice(&[y, x, w]);
            i.i[..3].copy_from_slice(&[1, 4, 4]);
        });
    }
    let m = Model {
        n_cu: 1,
        target: 0,
        tensors: b.tensors(),
        progs: vec![b.finish()],
        prog_t: vec![1],
        kv_row_insts: vec![],
        gen: vec![],
    };
    let metadata = serde_json::json!({"version":1,"pipelines":[{"name":"image.denoiser",
        "driver":"forward.v1","programs":{"forward.0":0},"tensors":{
        "input":{"name":"input","dtype":"f32","shape":[4]},
        "output":{"name":"output","dtype":"f32","shape":[4]},
        "visible":{"name":"external","dtype":"f32","shape":[16]}}}]});
    m.to_blob_v6(&[SectionData {
        kind: SECT_METADATA,
        name: plow_asset::packet_pipeline::SECTION.into(),
        data: serde_json::to_vec(&metadata).unwrap(),
    }])
}

#[test]
fn paired_weights_exclude_outputs_pipeline_bindings_and_indirect_programs() {
    use crate::exec::packet_runtime::PacketAsset;
    use packet::dev::DevOp;
    let image = paired_weight_test_packet(2);
    let mut blob = DevBlob::parse(&image).unwrap();
    let asset = PacketAsset::from_parsed(&image, &blob).unwrap();
    let weights = private_projection_weights(&blob, &asset);
    assert_eq!(weights.len(), 2);
    let hidden = weights["private"];
    assert!(weights.contains_key("unequal"));
    blob.progs[0].insts[1].t[0] = hidden as u16;
    assert!(!private_projection_weights(&blob, &asset).contains_key("private"));
    blob.progs[0].insts[1].op = DevOp::GemvQkvg as u16;
    assert!(private_projection_weights(&blob, &asset).is_empty());
}

#[test]
#[ignore = "GPU correctness; SPEECH_BATCH_TEST_ASSETS; run through gpuq"]
fn cuda_paired_weights_are_private_and_outlive_either_packet() {
    let assets = std::path::PathBuf::from(std::env::var("SPEECH_BATCH_TEST_ASSETS").unwrap());
    let dir = std::env::temp_dir().join(format!("plow-paired-weights-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let be = CudaBackend::new(0).unwrap();
    let object = speech_object(be.compute_capability()).0;
    let module = dir.join(object);
    std::fs::hard_link(assets.join(object), &module)
        .or_else(|_| std::fs::copy(assets.join(object), &module).map(|_| ()))
        .unwrap();
    drop(be);
    let paths = [1, 2].map(|value| {
        let path = dir.join(format!("paired-init-{}-{value}.pkt", std::process::id()));
        std::fs::write(&path, paired_weight_test_packet(value)).unwrap();
        path
    });
    let mut standalone = CudaPacketRuntime::load(&paths[0], 0).unwrap();
    let (_, mut streamed) = CudaPacketRuntime::load_streamed(&paths[0], 0).unwrap();
    for rt in [&mut standalone, &mut streamed] {
        let weight = rt.tensor("private").unwrap();
        rt.write_tensor(weight, &[7; 64]).unwrap();
        let mut actual = [0; 64];
        rt.read_tensor(weight, &mut actual).unwrap();
        assert_eq!(actual, [7; 64]);
    }
    drop((standalone, streamed));
    for a_first in [false, true] {
        let [mut a, mut b] =
            CudaPacketRuntime::load_image_denoiser_pair(paths.each_ref().map(|p| p.as_path()), 0)
                .unwrap();
        let [x, y] = [&mut a, &mut b].map(|p| p.runtime_mut().cuda_packet().unwrap());
        let id = x.names.iter().position(|n| n == "private").unwrap();
        let h = PacketTensor {
            handle: id,
            bytes: 64,
        };
        assert_eq!(x.tensors[id].base, y.tensors[id].base);
        for rt in [&mut *x, &mut *y] {
            assert!(rt.tensor("private").is_none());
            assert!(rt.device_ptr(h).is_none());
            assert!(rt.write_tensor(h, &[0; 64]).is_err());
            assert!(rt.write_tensor_at(h, 1, &[0]).is_err());
            assert!(rt.prepare_writes(&[h]).is_err());
            let input = rt.tensor("input").unwrap();
            assert!(rt.copy_tensor(input, 0, h, 0, 4).is_err());
            let write = PacketWrite {
                tensor: h,
                offset: 0,
                data: PacketData::Host(&[0; 64]),
            };
            assert!(rt.write_tensors(&[write]).is_err());
        }
        for name in ["unequal", "external", "input", "output"] {
            let xh = x.tensor(name).unwrap();
            let yh = y.tensor(name).unwrap();
            assert_ne!(x.device_ptr(xh), y.device_ptr(yh));
            let bytes = vec![9; xh.bytes];
            x.write_tensor(xh, &bytes).unwrap();
            let mut actual = vec![0; yh.bytes];
            y.read_tensor(yh, &mut actual).unwrap();
            assert_ne!(bytes, actual);
        }
        let mut remaining = if a_first {
            drop(a);
            b
        } else {
            drop(b);
            a
        };
        let rt = remaining.runtime_mut().cuda_packet().unwrap();
        let mut actual = [0; 64];
        rt.download(&rt.tensors[id], 0, &mut actual).unwrap();
        assert_eq!(actual, [1; 64]);
    }
    for p in paths {
        std::fs::remove_file(p).unwrap();
    }
    std::fs::remove_file(module).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

// In a resident Euler loop the next step updates the previous input in place.
fn read_only_flow_input<'a>(
    mut instructions: impl Iterator<Item = &'a packet::dev::DevInst64>,
    latent: u16,
) -> bool {
    instructions.all(|d| {
        (explicit_image_tensor_access(d.op) || d.op == packet::dev::DevOp::GatherRowsF32 as u16)
            && (!d.t.contains(&latent)
                || (d.op == packet::dev::DevOp::DenseGemmF32 as u16
                    && d.t[1] == latent
                    && d.t[0] != latent
                    && !d.t[2..].contains(&latent)))
    })
}

#[test]
fn resident_flow_input_rejects_writes_and_indirect_operands() {
    use packet::dev::{DevInst64, DevOp, TENSOR_NONE16};
    let mut d = DevInst64 {
        op: DevOp::DenseGemmF32 as u16,
        t: [TENSOR_NONE16; 8],
        ..Default::default()
    };
    d.t[..3].copy_from_slice(&[3, 2, 5]);
    assert!(read_only_flow_input([&d].into_iter(), 2));
    d.t[0] = 2;
    assert!(!read_only_flow_input([&d].into_iter(), 2));
    d.t[0] = 3;
    d.op = u16::MAX;
    assert!(!read_only_flow_input([&d].into_iter(), 7));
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

#[test]
fn weighted_rotary_requires_both_values_to_be_overwritten_before_read() {
    use packet::dev::{DevInst64, DevOp, RoundRms128, TENSOR_NONE16};
    let norm = RoundRms128 {
        handles: [1, 2, 3, 2],
        head_rows: 2,
        epsilon: 1,
    };
    let mut projection = DevInst64 {
        op: DevOp::DenseGemmF32 as u16,
        t: [TENSOR_NONE16; 8],
        i: [2, 128, 128, 0, 0, 0, 0, 12],
        ..Default::default()
    };
    projection.t[..3].copy_from_slice(&[1, 4, 5]);
    let mut gap = projection;
    gap.t[0] = 6;
    let projections = HashSet::from([4]);
    let check = |gap, projection, next: &RoundRms128| {
        let frame = [[gap], [projection]];
        weighted_rotary_overwrite(
            frame.iter().map(|p| p.as_slice()),
            2,
            &norm,
            &projections,
            |i| (i == 5).then_some(next),
        )
    };
    assert_eq!(check(gap, projection, &norm), Some(5));
    let mut other = RoundRms128 {
        handles: [1, 7, 3, 7],
        ..norm
    };
    assert_eq!(check(gap, projection, &other), None);
    other.handles = norm.handles;
    other.head_rows = 1;
    assert_eq!(check(gap, projection, &other), None);
    projection.i[1] /= 2;
    assert_eq!(check(gap, projection, &norm), None);
    projection.i[1] *= 2;
    gap.t[1] = 2;
    assert_eq!(check(gap, projection, &norm), None);
    gap.t[1] = 1;
    assert_eq!(check(gap, projection, &norm), None);
}

#[test]
fn activation_packing_omits_only_fully_replaced_float_ranges() {
    use packet::dev::{DevInst64, DevOp, TENSOR_NONE16};
    let mut tensors = [TENSOR_NONE16; 8];
    tensors[..3].copy_from_slice(&[5, 4, 6]);
    let down = DevInst64 {
        op: DevOp::DenseGemmF32 as u16,
        t: tensors,
        i: [2, 8, 8, 0, 0, 0, 0, 12],
        ..Default::default()
    };
    let mut gap = down;
    gap.op = DevOp::UnaryF32 as u16;
    gap.t[..2].copy_from_slice(&[7, 5]);
    let mut up = down;
    up.t[..3].copy_from_slice(&[0, 7, 8]);
    up.i[..2].copy_from_slice(&[2, 16]);
    let shape = ([0, 1, 2, 3, 4], 16, 8);
    let shapes = HashMap::from([(0, shape), (4, shape)]);
    let projections = HashSet::from([1, 3]);
    let check = |middle: DevInst64, next: DevInst64| {
        let frame = [[down], [middle], [next]];
        swiglu_overwrite_end(frame.iter().map(|i| i.as_slice()), 1, &shapes, &projections)
    };
    assert_eq!(check(gap, up), Some(4));
    let mut reader = gap;
    reader.t[1] = 4;
    assert_eq!(check(reader, up), None);
    reader.t[1] = 2;
    assert_eq!(check(reader, up), None);
    let mut indirect = gap;
    indirect.op = u16::MAX;
    assert_eq!(check(indirect, up), None);
    let mut shorter = up;
    shorter.i[1] = 8;
    assert_eq!(check(gap, shorter), None);
    let mut alias = up;
    alias.t[1] = 4;
    assert_eq!(check(gap, alias), None);

    // GELU has an unactivated input and an output of equal size. Biases
    // differ between layers and cannot alias either overwritten activation.
    let check_gelu = |middle: DevInst64, next: DevInst64, next_bias: u16| {
        let shapes = HashMap::from([(0, ([4, 0, 6], 16, 8)), (4, ([4, 0, next_bias], 16, 8))]);
        let frame = [[down], [middle], [next]];
        gelu_overwrite_end(frame.iter().map(|i| i.as_slice()), 1, &shapes, &projections)
    };
    assert_eq!(check_gelu(gap, shorter, 9), Some(4));
    assert_eq!(check_gelu(gap, up, 9), None);
    assert_eq!(check_gelu(indirect, shorter, 9), None);
    assert_eq!(check_gelu(gap, shorter, 4), None);
    reader.t[1] = 0;
    assert_eq!(check_gelu(reader, shorter, 9), None);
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

#[cfg(test)]
#[test]
fn private_banks_propagate_external_observation() {
    let mut groups = HashMap::from([
        (0, vec![1, 2]),
        (1, vec![2, 3]),
        (2, vec![3, 4]),
        (3, vec![5, 6]),
        (4, vec![6, 7]),
    ]);
    retain_private_groups(&mut groups, HashSet::from([1]));
    assert_eq!(groups, HashMap::from([(3, vec![5, 6]), (4, vec![6, 7])]));
}

struct DirectQkv {
    rotations: [KernelFn; 2],
    narrow: [u64; 3],
    value: VectorCast,
}

struct Program {
    language_rms: Option<(KernelFn, [u64; 6], f32)>,
    language_causal: Option<(Arc<CausalAttention>, [u64; 4])>,
    masked_gqa: Option<(Arc<CausalAttention>, [u64; 7])>,
    patch_conv: Option<VisionPatchConv>,
    split_bias: Option<(Arc<SplitBiasProjection>, [u64; 4])>,
    vector_rms: Option<(KernelFn, [u64; 2], u32, f32)>,
    private_intermediates: bool,
    packed_source: Option<usize>,
    pack_gelu: Option<KernelFn>,
    pack_gelu_until: Option<(KernelFn, usize)>,
    pack_swiglu: Option<KernelFn>,
    pack_swiglu_until: Option<(KernelFn, usize)>,
    rotary: Option<packet_pointwise::Pointwise>,
    joint_residual: Option<packet_pointwise::JointResidual>,
    spatial_softmax: Option<packet_pointwise::SpatialSoftmax>,
    bias_gelu: Option<packet_pointwise::Pointwise>,
    swiglu: Option<packet_pointwise::Swiglu>,
    swiglu_f32_gate: Option<packet_pointwise::Swiglu>,
    row_mod: Option<packet_pointwise::RowMod>,
    round_bf16: Option<crate::device::cuda::lt::VectorCast>,
    round_rms: Option<packet_pointwise::RoundRms>,
    rms_rotary: Option<packet_pointwise::RmsRotary>,
    rotary_only_until: Option<(KernelFn, usize)>,
    block_output_only: Option<(KernelFn, usize)>,
    qkv_norm: Option<packet_pointwise::QkvNorm>,
    layer_mod: Option<packet_pointwise::LayerMod>,
    row_bias: Option<packet_pointwise::RowBias>,
    split_modulation: Option<packet_pointwise::SplitModulation>,
    gated_skip: Option<packet_pointwise::GatedSkip>,
    unbiased_skip: Option<packet_pointwise::GatedSkip>,
    copy: Option<DeviceCopy>,
    sdpa: Option<Sdpa>,
    shortcut_add: Option<packet_pointwise::ShortcutAdd>,
    channel_norm: Option<packet_pointwise::ChannelNorm>,
    spatial_norm: Option<packet_pointwise::SpatialNorm>,
    rounded_conv: Option<RoundedConv>,
    upsample_conv: Option<UpsampleConv>,
    joined_inputs: Option<JoinedInputs>,
    narrow_join_until: Option<(KernelFn, usize)>,
    kv_inputs: Option<KvInputs>,
    kv_join_start: bool,
    split_output: Option<SplitOutput>,
    projection_output: Option<(KernelFn, u32)>,
    direct_qkv: Option<DirectQkv>,
    contains_attention: bool,
    causal_text_rows: Option<u32>,
    linear: Option<Linear>,
    kernarg: DevProgram,
    segments: usize,
    counters: u64,
    counter_bytes: usize,
    _tables: Vec<DeviceMem>,
}

type SequenceGraphs = [std::collections::HashMap<Vec<usize>, Option<GraphExec>>; 3];

struct CachedPrefixVariant {
    stage: ImagePrefixStage,
    sequence: Vec<usize>,
    capacity: u32,
    active: u32,
    graphs: SequenceGraphs,
    plans: Vec<(usize, Sdpa)>,
}

#[derive(Default)]
struct AttentionPadding {
    fa3_bucket: Option<u32>,
    sequence: Vec<usize>,
    slots: Vec<usize>,
    active: u32,
    rows: u32,
    variants: std::collections::HashMap<u32, (SequenceGraphs, Vec<Sdpa>)>,
}

struct ScratchSpan<'a> {
    handle: usize,
    memory: &'a DeviceMem,
    used: u64,
}

fn lend_scratch(spans: &mut [ScratchSpan<'_>], bytes: u64) -> Result<Option<DeviceMem>> {
    let slot = spans
        .iter_mut()
        .filter(|s| {
            s.used
                .next_multiple_of(256)
                .checked_add(bytes)
                .is_some_and(|end| end <= s.memory.len)
        })
        .min_by_key(|s| s.memory.len - s.used.next_multiple_of(256));
    let Some(slot) = slot else {
        return Ok(None);
    };
    let start = slot.used.next_multiple_of(256);
    let view = slot.memory.subview(start, bytes)?;
    slot.used = start + bytes;
    Ok(Some(view))
}

fn overwrites_private_tensor(d: &packet::dev::DevInst64, bytes: u64) -> bool {
    use packet::dev::{DevOp, ACT_SNAKE_BETA, TENSOR_NONE16};
    if d.t[1..].contains(&d.t[0]) || d.t[1] == TENSOR_NONE16 {
        return false;
    }
    let rows = u64::from(d.i[0]) * u64::from(d.i[1]);
    let count = match packet::dev::DevOp::from_u16(d.op) {
        Some(DevOp::UnaryF32)
            if (d.i[3] == 0 || d.i[3] == d.i[1])
                && d.i[4] == 0
                && (d.i[2] != ACT_SNAKE_BETA || d.t[2] != TENSOR_NONE16) =>
        {
            Some(rows)
        }
        Some(DevOp::BinaryF32) if d.t[2] != TENSOR_NONE16 && d.i[3] <= 5 && d.i[7] & !3 == 0 => {
            rows.checked_mul(u64::from(d.i[2]))
        }
        Some(DevOp::CopyColsF32)
            if d.i[7] == 0
                && d.i[6] == 0
                && d.i[5] == d.i[2]
                && u64::from(d.fj[2]) == u64::from(d.i[1]) * u64::from(d.i[2]) =>
        {
            rows.checked_mul(u64::from(d.i[2]))
        }
        Some(DevOp::Conv2dF32)
            if d.fj[1] == 360
                && d.fj[2] == 1
                && d.t[2] != TENSOR_NONE16
                && d.i[2] > 0
                && d.i[2] <= u32::MAX / 9
                && d.i[5] == 1
                && matches!((d.i[4], d.i[6], d.i[7]), (1, 0, 0) | (3, 1, 1))
                && d.i[0].checked_add(d.i[6] + d.i[7]).is_some()
                && d.i[1].checked_add(d.i[6] + d.i[7]).is_some() =>
        {
            rows.checked_mul(u64::from(d.i[3]))
        }
        _ => None,
    };
    count.is_some_and(|n| n != 0 && n <= u64::from(u32::MAX) && n * 4 == bytes)
}

#[test]
fn scoped_slots_require_a_complete_nonaliased_first_write() {
    use packet::dev::{DevInst64, DevOp, TENSOR_NONE16};
    let mut d = DevInst64 {
        op: DevOp::UnaryF32 as u16,
        t: [TENSOR_NONE16; 8],
        ..Default::default()
    };
    d.t[..2].copy_from_slice(&[0, 1]);
    d.i[..2].copy_from_slice(&[2, 4]);
    assert!(overwrites_private_tensor(&d, 32));
    assert!(!overwrites_private_tensor(&d, 36));
    d.i[2] = packet::dev::ACT_SNAKE_BETA;
    assert!(!overwrites_private_tensor(&d, 32));
    d.t[2] = 2;
    assert!(overwrites_private_tensor(&d, 32));
    d.i[3] = 5;
    assert!(!overwrites_private_tensor(&d, 32));
    d.i[3] = 4;
    d.i[4] = 1;
    assert!(!overwrites_private_tensor(&d, 32));
    d.op = DevOp::BinaryF32 as u16;
    d.i = [2, 4, 8, 2, 0, 0, 1, 2];
    d.t[2] = 2;
    assert!(overwrites_private_tensor(&d, 256));
    d.t[2] = 0;
    assert!(!overwrites_private_tensor(&d, 256));
    d.t[2] = 2;
    d.i = [u32::MAX, 2, 1, 0, 0, 0, 0, 0];
    assert!(!overwrites_private_tensor(&d, u64::from(u32::MAX) * 8));
    d.op = DevOp::CopyColsF32 as u16;
    d.i = [3, 2, 4, 0, 0, 4, 0, 0];
    d.fj[2] = 8;
    assert!(overwrites_private_tensor(&d, 96));
    d.fj[2] = 4;
    assert!(!overwrites_private_tensor(&d, 96));
    d.op = DevOp::Conv2dF32 as u16;
    d.i = [8, 12, 16, 32, 3, 1, 1, 1];
    d.fj = [0, 360, 1];
    assert!(overwrites_private_tensor(&d, 8 * 12 * 32 * 4));
    d.i[5] = 2;
    assert!(!overwrites_private_tensor(&d, 8 * 12 * 32 * 4));
}

fn ordered_scope_programs(
    programs: &std::collections::BTreeMap<String, u32>,
    program_count: usize,
) -> bool {
    let (mut main, mut batch_one) = (0, 0);
    for (role, &index) in programs {
        if role.starts_with("cuda.") {
            continue;
        }
        if index as usize >= program_count {
            return false;
        }
        if *role == format!("forward.{index}") {
            main += 1;
        } else if *role == format!("forward.1.{index}") {
            batch_one += 1;
        } else {
            return false;
        }
    }
    main == program_count && (batch_one == 0 || batch_one == main)
}

#[test]
fn scoped_slots_require_ordered_complete_forward_aliases() {
    let mut programs = [
        (String::from("forward.0"), 0),
        (String::from("forward.1"), 1),
    ]
    .into();
    assert!(ordered_scope_programs(&programs, 2));
    programs.insert("forward.1.0".into(), 0);
    assert!(!ordered_scope_programs(&programs, 2));
    programs.insert("forward.1.1".into(), 1);
    assert!(ordered_scope_programs(&programs, 2));
    programs.insert("forward.1.0".into(), 1);
    assert!(!ordered_scope_programs(&programs, 2));
}

fn mark_scoped_fusions(
    programs: &std::collections::BTreeMap<String, u32>,
    fused: &mut [bool],
) -> bool {
    use plow_asset::packet_pipeline::{
        CUDA_CHANNEL_NORM_BF16, CUDA_ROUNDED_CONV2D_BF16, CUDA_SHORTCUT_ADD_BF16,
        CUDA_SPATIAL_SOFTMAX_BF16, CUDA_UPSAMPLE_CONV2D_BF16,
    };
    for (role, &index) in programs {
        if !role.starts_with("cuda.") {
            continue;
        }
        if ![
            CUDA_UPSAMPLE_CONV2D_BF16,
            CUDA_CHANNEL_NORM_BF16,
            CUDA_SPATIAL_SOFTMAX_BF16,
            CUDA_ROUNDED_CONV2D_BF16,
            CUDA_SHORTCUT_ADD_BF16,
        ]
        .iter()
        .any(|prefix| role.starts_with(prefix))
        {
            return false;
        }
        let Some(slot) = fused.get_mut(index as usize) else {
            return false;
        };
        *slot = true;
    }
    true
}

#[test]
fn scoped_slots_retain_the_lifetimes_of_fused_decoder_shortcuts() {
    let mut programs = std::collections::BTreeMap::from([
        (String::from("forward.0"), 0),
        (String::from("forward.1"), 1),
        (String::from("cuda.shortcut_add.bf16.v1.1"), 1),
    ]);
    let mut fused = [false; 2];
    assert!(ordered_scope_programs(&programs, fused.len()));
    assert!(mark_scoped_fusions(&programs, &mut fused));
    assert_eq!(fused, [false, true]);
    programs.insert(String::from("cuda.shortcut_add.bf16.v1.2"), 2);
    assert!(!mark_scoped_fusions(&programs, &mut fused));
    programs.remove("cuda.shortcut_add.bf16.v1.2");
    programs.insert(String::from("cuda.unknown.v1.0"), 0);
    assert!(!mark_scoped_fusions(&programs, &mut fused));
}

// The scoped forward returns only its bound output. Private tensors fully
// overwritten before their first read can share storage across serial programs.
fn scoped_forward_slots(
    blob: &DevBlob,
    asset: &crate::exec::packet_runtime::PacketAsset,
) -> (Vec<Option<usize>>, Vec<u64>) {
    use packet::dev::DevOp;
    let mut fused = vec![false; blob.progs.len()];
    if !asset
        .pipelines()
        .iter()
        .all(|pipeline| mark_scoped_fusions(&pipeline.programs, &mut fused))
    {
        return (Vec::new(), Vec::new());
    }
    let whole_sequence = match asset.pipelines() {
        [pipeline] if pipeline.driver == "forward.v1" => {
            ordered_scope_programs(&pipeline.programs, blob.progs.len())
        }
        _ => false,
    };
    let mut local = vec![None; blob.tensors.len()];
    let mut eligible = vec![false; blob.tensors.len()];
    let mut live = vec![(0usize, 0usize); blob.tensors.len()];
    let exposed: std::collections::HashSet<&str> = asset
        .pipelines()
        .iter()
        .flat_map(|p| p.tensors.values().map(|t| t.name.as_str()))
        .collect();
    // These ops access all device tensors by their explicit instruction handles.
    // Other packet families may use indirect tensor tables.
    let mut base = 0usize;
    for (program, p) in blob.progs.iter().enumerate() {
        let chained = p.n_counter as usize == p.insts.len()
            && packet::dev::full_chain_schedule(
                p.insts.iter().map(|i| i.blocks),
                &p.gq_stream,
                &p.gq_seg_ofs,
                &p.waits,
                &p.succs,
            );
        for (step, d) in p.insts.iter().enumerate() {
            // A library plan can reorder accesses within this program, as can a non-linear schedule.
            let (first, last) = if fused[program] || !chained {
                (base, base + p.insts.len() - 1)
            } else {
                (base + step, base + step)
            };
            let op = d.op;
            if ![
                DevOp::Conv2dF32,
                DevOp::CopyColsF32,
                DevOp::DenseGemmF32,
                DevOp::ReduceRowsF32,
                DevOp::UnaryF32,
                DevOp::BinaryF32,
            ]
            .iter()
            .any(|&known| op == known as u16)
            {
                return (Vec::new(), Vec::new());
            }
            for (operand, &id) in d.t.iter().enumerate() {
                let idx = usize::from(id);
                let Some(t) = blob.tensors.get(idx) else {
                    continue;
                };
                if let Some(previous) = local[idx] {
                    if previous != program && !whole_sequence {
                        eligible[idx] = false;
                    }
                    live[idx].1 = last;
                    continue;
                }
                local[idx] = Some(program);
                live[idx] = (first, last);
                if operand != 0 || !chained || t.init.is_some() || exposed.contains(t.name.as_str())
                {
                    continue;
                }
                eligible[idx] = overwrites_private_tensor(d, t.bytes);
            }
        }
        base += p.insts.len();
    }
    let mut groups = vec![Vec::new(); if whole_sequence { 1 } else { blob.progs.len() }];
    for (handle, (&p, &ok)) in local.iter().zip(&eligible).enumerate() {
        if ok {
            groups[if whole_sequence { 0 } else { p.unwrap() }].push(handle);
        }
    }
    let mut slots = Vec::<u64>::new();
    let mut assignment = vec![None; blob.tensors.len()];
    for mut group in groups {
        group.sort_unstable_by_key(|&h| std::cmp::Reverse(blob.tensors[h].bytes));
        let mut occupied = vec![Vec::<(usize, usize)>::new(); slots.len()];
        for handle in group {
            let size = blob.tensors[handle].bytes;
            let (first, last) = live[handle];
            let vacant = occupied
                .iter()
                .enumerate()
                .filter(|(_, other)| {
                    other
                        .iter()
                        .all(|&(start, end)| end < first || last < start)
                })
                .min_by_key(|(slot, _)| (size.saturating_sub(slots[*slot]), slots[*slot]))
                .map(|(slot, _)| slot);
            let slot = vacant.unwrap_or(slots.len());
            if slot == slots.len() {
                slots.push(size);
                occupied.push(Vec::new());
            } else {
                slots[slot] = slots[slot].max(size);
            }
            occupied[slot].push((first, last));
            assignment[handle] = Some(slot);
        }
    }
    if assignment.iter().flatten().count() <= slots.len() {
        return (Vec::new(), Vec::new());
    }
    (assignment, slots)
}

pub struct CudaPacketRuntime {
    edit_rows: Option<edit_row_trial::EditRows>,
    be: Arc<CudaBackend>,
    /// One CUDA graph per program sequence (every pointer is fixed at load, so a capture stays
    /// valid); `None` once capture failed for that sequence.
    graphs: SequenceGraphs,
    padding: AttentionPadding,
    cached_prefixes: Vec<CachedPrefixVariant>,
    events: (CudaEvent, CudaEvent),
    module: Module,
    _split_scratch: Option<DeviceMem>,
    function: KernelFn,
    flow_euler: Option<(KernelFn, usize)>,
    grid: u32,
    smem: u32,
    names: Vec<String>,
    tensors: Vec<DeviceMem>,
    shared_weights: HashMap<usize, Arc<DeviceMem>>,
    zero_initialized: Vec<usize>,
    _scoped_slots: Vec<DeviceMem>,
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

fn initializer_word(total: usize, uploaded: &[u8]) -> Option<u32> {
    if total != size_of::<u32>() {
        return None;
    }
    Some(u32::from_le_bytes(uploaded.try_into().ok()?))
}

#[test]
fn only_a_complete_four_byte_initializer_proves_the_adaptive_unit_scalar() {
    let unit = 1.0f32.to_le_bytes();
    assert_eq!(initializer_word(4, &unit), Some(1.0f32.to_bits()));
    assert_ne!(
        initializer_word(4, &0.5f32.to_le_bytes()),
        Some(1.0f32.to_bits())
    );
    assert_eq!(initializer_word(4, &unit[..3]), None);
    assert_eq!(initializer_word(3, &unit[..3]), None);
    assert_eq!(initializer_word(8, &unit), None);
    assert_eq!(initializer_word(4, &[0; 8]), None);
}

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
            None,
            HashMap::new(),
            &mut |be, mem, _, range| {
                let bytes = &image.blob.init[range];
                be.upload(mem, 0, bytes)?;
                Ok(initializer_word(bytes.len(), bytes))
            },
        )
    }

    pub(crate) fn load_streamed(
        path: &Path,
        device: u8,
    ) -> Result<(crate::exec::packet_runtime::PacketAsset, Self)> {
        Self::load_streamed_on(path, Arc::new(CudaBackend::new(device)?), None)
    }

    pub(crate) fn load_image_denoiser_pair(
        paths: [&Path; 2],
        device: u8,
    ) -> Result<[crate::exec::packet_runtime::ForwardPacket; 2]> {
        use crate::asset::devblob::FilePacket;
        use crate::exec::packet_runtime::{ForwardPacket, LoadedPacketRuntime, PacketAsset};

        let [first, second] = paths;
        let a = FilePacket::open(first)?;
        let b = FilePacket::open(second)?;
        let assets = |input: &FilePacket| PacketAsset::from_parsed(&input.layout, &input.blob);
        let left = assets(&a)?;
        let right = assets(&b)?;
        let be = Arc::new(CudaBackend::new(device)?);
        let candidates = private_projection_weights(&a.blob, &left);
        let mut matches = HashMap::new();
        for (name, to) in private_projection_weights(&b.blob, &right) {
            let Some(&from) = candidates.get(name) else {
                continue;
            };
            let ar = a.blob.tensors[from].init.as_ref().unwrap();
            let br = b.blob.tensors[to].init.as_ref().unwrap();
            if ar.len() == br.len() {
                matches.insert(from, (to, br.start));
            }
        }
        // Compare against the same bytes used for upload. The second packet only uploads
        // mismatches. Both file stamps must still match before the pair becomes visible.
        let mut stage = vec![0; 8 << 20];
        let mut primary = Self::from_streamed_input(
            first,
            be.clone(),
            &a,
            &left,
            None,
            HashMap::new(),
            &mut |handle, offset, bytes| {
                if let Some(&(_, base)) = matches.get(&handle) {
                    let check = &mut stage[..bytes.len()];
                    b.read_init(base + offset, check)?;
                    if check != bytes {
                        matches.remove(&handle);
                    }
                }
                Ok(())
            },
        )?;
        b.check_stamp()?;
        let mut shared = HashMap::new();
        for (from, (to, _)) in matches {
            let bytes = a.blob.tensors[from].bytes;
            let view = primary.tensors[from].subview(0, bytes)?;
            let owner = Arc::new(std::mem::replace(&mut primary.tensors[from], view));
            primary.shared_weights.insert(from, owner.clone());
            shared.insert(to, owner);
        }
        tracing::info!(
            tensors = shared.len(),
            bytes = shared.values().map(|w| w.len).sum::<u64>(),
            "sharing private projection weights across image denoisers"
        );
        let secondary =
            Self::from_streamed_input(second, be, &b, &right, None, shared, &mut |_, _, _| Ok(()))?;
        let bind = |asset, runtime: Self| {
            ForwardPacket::bind(
                asset,
                LoadedPacketRuntime {
                    backend: "cuda",
                    runtime: Box::new(runtime),
                },
                "image.denoiser",
            )
        };
        Ok([bind(left, primary)?, bind(right, secondary)?])
    }

    pub(crate) fn load_forward_only(
        path: &Path,
        role: &str,
        device: u8,
    ) -> Result<crate::exec::packet_runtime::ScopedForwardPacket> {
        use crate::exec::packet_runtime::{
            ForwardPacket, LoadedPacketRuntime, ScopedForwardPacket,
        };
        let be = Arc::new(CudaBackend::new(device)?);
        let (asset, runtime) = Self::load_streamed_on(path, be, Some(&mut []))?;
        ForwardPacket::bind(
            asset,
            LoadedPacketRuntime {
                backend: "cuda",
                runtime: Box::new(runtime),
            },
            role,
        )
        .map(ScopedForwardPacket::from_forward)
    }

    // A runtime with borrowed spans is consumed and dropped inside run_lending_scratch.
    fn load_streamed_on(
        path: &Path,
        be: Arc<CudaBackend>,
        scratch: Option<&mut [ScratchSpan<'_>]>,
    ) -> Result<(crate::exec::packet_runtime::PacketAsset, Self)> {
        let input = crate::asset::devblob::FilePacket::open(path)?;
        let asset =
            crate::exec::packet_runtime::PacketAsset::from_parsed(&input.layout, &input.blob)?;
        let rt = Self::from_streamed_input(
            path,
            be,
            &input,
            &asset,
            scratch,
            HashMap::new(),
            &mut |_, _, _| Ok(()),
        )?;
        Ok((asset, rt))
    }

    fn from_streamed_input(
        path: &Path,
        be: Arc<CudaBackend>,
        input: &crate::asset::devblob::FilePacket,
        asset: &crate::exec::packet_runtime::PacketAsset,
        scratch: Option<&mut [ScratchSpan<'_>]>,
        shared: HashMap<usize, Arc<DeviceMem>>,
        inspect: &mut dyn FnMut(usize, usize, &[u8]) -> Result<()>,
    ) -> Result<Self> {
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
            Some(asset),
            scratch,
            shared,
            &mut |be, mem, handle, range| {
                let mut copied = 0;
                let mut word = None;
                while copied < range.len() {
                    let n = stage.len().min(range.len() - copied);
                    input.read_init(range.start + copied, &mut stage[..n])?;
                    let bytes = &stage[..n];
                    inspect(handle, copied, bytes)?;
                    be.upload(mem, copied as u64, bytes)?;
                    word = initializer_word(range.len(), bytes);
                    copied += n;
                }
                Ok(word)
            },
        )?;
        input.check_stamp()?;
        Ok(rt)
    }

    fn from_parsed(
        be: Arc<CudaBackend>,
        path: &Path,
        blob: &DevBlob,
        asset: Option<&crate::exec::packet_runtime::PacketAsset>,
        mut scratch: Option<&mut [ScratchSpan<'_>]>,
        shared_weights: HashMap<usize, Arc<DeviceMem>>,
        upload_init: &mut dyn FnMut(
            &CudaBackend,
            &DeviceMem,
            usize,
            std::ops::Range<usize>,
        ) -> Result<Option<u32>>,
    ) -> Result<Self> {
        let ordinal = be.device_ordinal;
        blob.check_l2_dispatch(false)?;
        if !blob.gen.is_empty() || blob.tp.is_some() {
            return Err(RuntimeError::Rejected(format!(
                "{}: generated tensors or TP are not supported by the CUDA packet runtime",
                path.display()
            )));
        }
        let mut copies = std::collections::HashMap::new();
        let mut shortcuts = HashMap::new();
        let mut channel_norms = HashMap::new();
        let mut spatial_norms = HashMap::new();
        let mut rounded_convs = HashMap::new();
        let mut conv_shapes = std::collections::HashMap::new();
        let mut swiglu_shapes = std::collections::HashMap::new();
        let mut promoted_layer_mod = HashMap::new();
        let mut welford_norms = HashSet::new();
        let mut promoted_skips = HashSet::new();
        let mut promoted_biases = HashSet::new();
        let mut eager_layer_mod = HashSet::new();
        let mut eager_qkv_norm = HashSet::new();
        let mut compiled_qk_norms = HashSet::new();
        let mut compiled_qk_biases = HashSet::new();
        let mut dense_layer_mod = HashSet::new();
        let mut layer_mod_shapes = std::collections::HashMap::new();
        let mut row_biases = HashMap::new();
        let mut split_modulations = HashMap::new();
        let mut gated_skips = HashMap::new();
        let mut unbiased_skips = HashMap::new();
        let mut row_mod_shapes = std::collections::HashMap::new();
        let mut round_shapes = HashMap::new();
        let mut weighted_rms = HashSet::new();
        let mut round_rms_shapes = std::collections::HashMap::new();
        let mut qkv_shapes = std::collections::HashMap::new();
        let mut joint_residual_shapes = HashMap::new();
        let mut softmax_shapes = HashMap::new();
        let mut gelu_shapes = std::collections::HashMap::new();
        let mut private_roles = HashSet::new();
        let mut rotations = std::collections::HashMap::new();
        let mut visible = std::collections::HashSet::new();
        let mut packed_swiglu_consumers = HashSet::new();
        let mut packed_gelu_consumers = std::collections::HashSet::new();
        let mut reused_inputs = std::collections::HashSet::new();
        let mut patch_shapes = HashMap::new();
        let mut split_shapes = HashMap::new();
        let mut rms_shapes = HashMap::new();
        let mut causal_shapes = HashMap::new();
        let mut grouped_shapes = HashMap::new();
        let mut projections = std::collections::HashSet::new();
        let mut attention = std::collections::HashMap::new();
        let mut fa3_programs = std::collections::HashSet::new();
        let mut fa3_policy = None;
        if let Some(asset) = asset {
            for pipeline in asset.pipelines() {
                if let Some(sha) = pipeline
                    .strings
                    .get(plow_asset::packet_pipeline::EDIT_FA3_SHA256)
                {
                    let blocks = pipeline
                        .parameters
                        .get("image.precision.blocks")
                        .copied()
                        .unwrap_or(0);
                    if !matches!(blocks, 1 | 60)
                        || fa3_policy
                            .replace((sha.as_str(), blocks as usize))
                            .is_some()
                        || pipeline.strings.get("image.precision").map(String::as_str)
                            != Some("edit-image-row-e4m3-v1")
                    {
                        return Err(RuntimeError::Rejected(
                            "incompatible Edit FA3 pipeline".into(),
                        ));
                    }
                }
                visible.extend(pipeline.tensors.values().map(|t| t.name.clone()));
                for (role, &program) in &pipeline.programs {
                    let index = program as usize;
                    let single =
                        role.strip_prefix(plow_asset::packet_pipeline::CUDA_VISION_784_BIAS_BF16);
                    let split = role
                        .strip_prefix(plow_asset::packet_pipeline::CUDA_LINEAR_SPLIT2_BIAS_BF16)
                        .or(single);
                    let patch =
                        role.strip_prefix(plow_asset::packet_pipeline::CUDA_VISION_PATCH_CONV_BF16);
                    if let Some(suffix) =
                        role.strip_prefix(plow_asset::packet_pipeline::CUDA_MASKED_GQA_BF16)
                    {
                        let invalid = || {
                            RuntimeError::Rejected(format!(
                                "invalid masked group attention program {role}"
                            ))
                        };
                        let p = blob.progs.get(index).ok_or_else(invalid)?;
                        let handles =
                            packet::dev::masked_gqa32x8_shape(&p.insts).ok_or_else(invalid)?;
                        if suffix.parse::<usize>().ok() != Some(index)
                            || p.n_counter != 3
                            || !packet::dev::full_chain_schedule(
                                p.insts.iter().map(|d| d.blocks),
                                &p.gq_stream,
                                &p.gq_seg_ofs,
                                &p.waits,
                                &p.succs,
                            )
                            || handles
                                .iter()
                                .zip([655360, 655360, 163840, 163840, 655360, 655360, 25600])
                                .any(|(&h, n)| {
                                    blob.tensors
                                        .get(usize::from(h))
                                        .is_none_or(|t| t.bytes < n * 4)
                                })
                        {
                            return Err(invalid());
                        }
                        grouped_shapes.insert(index, handles);
                        continue;
                    }
                    if let Some(suffix) =
                        role.strip_prefix(plow_asset::packet_pipeline::CUDA_CAUSAL_SDPA_BF16)
                    {
                        let invalid = || {
                            RuntimeError::Rejected(format!(
                                "invalid causal attention program {role}"
                            ))
                        };
                        let p = blob.progs.get(index).ok_or_else(invalid)?;
                        let [d] = p.insts.as_slice() else {
                            return Err(invalid());
                        };
                        let [y, q, k, v, ..] = d.t;
                        if suffix.parse::<usize>().ok() != Some(index)
                            || p.n_counter != 1
                            || !packet::dev::full_chain_schedule(
                                p.insts.iter().map(|d| d.blocks),
                                &p.gq_stream,
                                &p.gq_seg_ofs,
                                &p.waits,
                                &p.succs,
                            )
                            || d.op != packet::dev::DevOp::AttentionF32 as u16
                            || d.i != [1, 512, 512, 28, 128, 0, 1, 0]
                            || d.fj != [0x3db504f3, 0, 0]
                            || d.t[4..] != [packet::dev::TENSOR_NONE16; 4]
                            || [y, q, k, v].iter().any(|&h| {
                                blob.tensors
                                    .get(usize::from(h))
                                    .is_none_or(|t| t.bytes < 512 * 28 * 128 * 4)
                            })
                        {
                            return Err(invalid());
                        }
                        causal_shapes.insert(index, [y, q, k, v]);
                        continue;
                    }
                    let rms = role.strip_prefix(plow_asset::packet_pipeline::CUDA_RMS_VEC4_BF16);
                    if let Some(suffix) = split.or(rms).or(patch) {
                        let invalid =
                            || RuntimeError::Rejected(format!("invalid calibrated program {role}"));
                        if suffix.parse::<usize>().ok() != Some(index) {
                            return Err(invalid());
                        }
                        let program = blob.progs.get(index).ok_or_else(invalid)?;
                        if program.n_counter != 1
                            || !packet::dev::full_chain_schedule(
                                program.insts.iter().map(|op| op.blocks),
                                &program.gq_stream,
                                &program.gq_seg_ofs,
                                &program.waits,
                                &program.succs,
                            )
                        {
                            return Err(invalid());
                        }
                        let [d] = program.insts.as_slice() else {
                            return Err(invalid());
                        };
                        let none = packet::dev::TENSOR_NONE16;
                        if patch.is_some() {
                            let [rows @ (704 | 784), 1280, 1176, 0, 0, 0, 0, 13] = d.i else {
                                return Err(invalid());
                            };
                            let [out, input, filter, ..] = d.t;
                            let operands = [input, filter, out];
                            let bytes = [rows * 1176 * 4, 1280 * 1176 * 2, rows * 1280 * 4];
                            if d.op != packet::dev::DevOp::DenseGemmF32 as u16
                                || d.t[3..] != [none; 5]
                                || input == out
                                || filter == out
                                || filter == input
                                || operands.iter().zip(bytes).any(|(&h, bytes)| {
                                    blob.tensors
                                        .get(usize::from(h))
                                        .is_none_or(|t| t.bytes < u64::from(bytes))
                                })
                            {
                                return Err(invalid());
                            }
                            patch_shapes.insert(index, (rows, operands));
                        } else if split.is_some() {
                            let [m, n, k, 0, 0, 0, 0, 13] = d.i else {
                                return Err(invalid());
                            };
                            if d.op != packet::dev::DevOp::DenseGemmF32 as u16
                                || !matches!(
                                    (m, n, k),
                                    (784 | 704, 3420, 1280) | (784 | 704, 1280, 3420)
                                )
                                || (single.is_some() && m != 784)
                                || d.t[4..] != [none; 4]
                            {
                                return Err(invalid());
                            }
                            let [y, x, w, b, ..] = d.t;
                            for (h, bytes) in
                                [(y, m * n * 4), (x, m * k * 4), (w, n * k * 2), (b, n * 4)]
                            {
                                if blob
                                    .tensors
                                    .get(usize::from(h))
                                    .is_none_or(|t| t.bytes < u64::from(bytes))
                                {
                                    return Err(invalid());
                                }
                            }
                            // The standalone 784-row publisher GEMMs use one partition for gate/up and three for down.
                            let parts = match (single.is_some(), k) {
                                (true, 3420) => 3,
                                (true, _) => 1,
                                (false, _) => 2,
                            };
                            split_shapes.insert(index, (m, n, k, [y, x, w, b], parts));
                        } else {
                            let [m, 1, width, 0, 2, 0, 0, 0] = d.i else {
                                return Err(invalid());
                            };
                            if d.op != packet::dev::DevOp::RmsNormF32 as u16
                                || !matches!(
                                    (m, width),
                                    (704 | 784 | 176 | 196, 1280)
                                        | (1280 | 5120, 128)
                                        | (160, 2560)
                                )
                                || d.t[2..] != [none; 6]
                            {
                                return Err(invalid());
                            }
                            let [y, x, ..] = d.t;
                            for h in [y, x] {
                                if blob
                                    .tensors
                                    .get(usize::from(h))
                                    .is_none_or(|t| t.bytes < u64::from(m) * u64::from(width) * 4)
                                {
                                    return Err(invalid());
                                }
                            }
                            rms_shapes.insert(index, (m, width, f32::from_bits(d.fj[0]), [y, x]));
                        }
                        continue;
                    }
                    if role.starts_with("cuda.layer_mod3072.promoted.") {
                        let invalid = || {
                            RuntimeError::Rejected(format!(
                                "invalid promoted adaptive LayerNorm program {role}"
                            ))
                        };
                        let welford = role
                            .starts_with(plow_asset::packet_pipeline::CUDA_WELFORD_LAYER_MOD3072);
                        let prefix = if welford {
                            plow_asset::packet_pipeline::CUDA_WELFORD_LAYER_MOD3072
                        } else {
                            plow_asset::packet_pipeline::CUDA_PROMOTED_LAYER_MOD3072
                        };
                        let shape = role
                            .strip_prefix(prefix)
                            .and_then(|v| v.parse::<usize>().ok())
                            .filter(|&v| v == index)
                            .and_then(|i| blob.progs.get(i))
                            .filter(|p| {
                                p.n_counter as usize == p.insts.len()
                                    && packet::dev::full_chain_schedule(
                                        p.insts.iter().map(|i| i.blocks),
                                        &p.gq_stream,
                                        &p.gq_seg_ofs,
                                        &p.waits,
                                        &p.succs,
                                    )
                            })
                            .and_then(|p| {
                                if welford {
                                    packet::dev::welford_layer_mod3072_shape(&p.insts)
                                } else {
                                    packet::dev::promoted_layer_mod3072_shape(&p.insts)
                                }
                            })
                            .filter(|s| {
                                s.handles.iter().zip(s.elements()).all(|(&h, n)| {
                                    blob.tensors
                                        .get(usize::from(h))
                                        .is_some_and(|t| t.bytes >= u64::from(n) * 4)
                                })
                            })
                            .ok_or_else(invalid)?;
                        if welford {
                            welford_norms.insert(index);
                        }
                        promoted_layer_mod.insert(index, shape);
                        continue;
                    }
                    let prefix = if role.starts_with("cuda.linear.") {
                        plow_asset::packet_pipeline::CUDA_LINEAR_BF16_F32
                    } else if role.starts_with("cuda.swiglu_pack.") {
                        plow_asset::packet_pipeline::CUDA_SWIGLU_PACK_BF16
                    } else if role.starts_with("cuda.gelu_pack.") {
                        plow_asset::packet_pipeline::CUDA_GELU_PACK_BF16
                    } else if role.starts_with("cuda.reuse_input.") {
                        plow_asset::packet_pipeline::CUDA_LINEAR_REUSE_BF16
                    } else if role.starts_with("cuda.copy.pitched_f32.") {
                        plow_asset::packet_pipeline::CUDA_COPY_PITCHED_F32
                    } else if role.starts_with("cuda.copy.") {
                        plow_asset::packet_pipeline::CUDA_COPY_F32
                    } else if role.starts_with("cuda.swiglu.") {
                        plow_asset::packet_pipeline::CUDA_SWIGLU_BF16
                    } else if role.starts_with("cuda.private_intermediates.") {
                        plow_asset::packet_pipeline::CUDA_PRIVATE_INTERMEDIATES
                    } else if role
                        .starts_with(plow_asset::packet_pipeline::CUDA_COMPILED_IMAGE_QK_BIAS)
                    {
                        plow_asset::packet_pipeline::CUDA_COMPILED_IMAGE_QK_BIAS
                    } else if role.starts_with(plow_asset::packet_pipeline::CUDA_PROMOTED_ROW_BIAS)
                    {
                        plow_asset::packet_pipeline::CUDA_PROMOTED_ROW_BIAS
                    } else if role.starts_with("cuda.row_bias.") {
                        plow_asset::packet_pipeline::CUDA_ROW_BIAS_BF16
                    } else if role.starts_with("cuda.split_modulation.") {
                        plow_asset::packet_pipeline::CUDA_SPLIT_MODULATION_BF16
                    } else if role
                        .starts_with(plow_asset::packet_pipeline::CUDA_PROMOTED_PAIRED_SKIP)
                    {
                        plow_asset::packet_pipeline::CUDA_PROMOTED_PAIRED_SKIP
                    } else if role.starts_with("cuda.paired_gated_skip.") {
                        plow_asset::packet_pipeline::CUDA_PAIRED_GATED_SKIP_BF16
                    } else if role.starts_with("cuda.gated_skip.") {
                        plow_asset::packet_pipeline::CUDA_GATED_SKIP_BF16
                    } else if role.starts_with("cuda.broadcast_layer_mod3072.") {
                        plow_asset::packet_pipeline::CUDA_BROADCAST_LAYER_MOD3072
                    } else if role.starts_with("cuda.dense_layer_mod3072.") {
                        plow_asset::packet_pipeline::CUDA_DENSE_LAYER_MOD3072
                    } else if role
                        .starts_with(plow_asset::packet_pipeline::CUDA_EAGER_LAYER_MOD3072)
                    {
                        plow_asset::packet_pipeline::CUDA_EAGER_LAYER_MOD3072
                    } else if role.starts_with("cuda.layer_mod3072.") {
                        plow_asset::packet_pipeline::CUDA_LAYER_MOD3072
                    } else if role.starts_with("cuda.row_mod4096.") {
                        plow_asset::packet_pipeline::CUDA_ROW_MOD4096
                    } else if role.starts_with("cuda.round_bf16.") {
                        plow_asset::packet_pipeline::CUDA_ROUND_BF16
                    } else if role.starts_with("cuda.weighted_round_rms128.") {
                        plow_asset::packet_pipeline::CUDA_WEIGHTED_ROUND_RMS128
                    } else if role.starts_with("cuda.round_rms128.") {
                        plow_asset::packet_pipeline::CUDA_ROUND_RMS128
                    } else if role.starts_with(plow_asset::packet_pipeline::CUDA_EAGER_QKV_NORM128)
                    {
                        plow_asset::packet_pipeline::CUDA_EAGER_QKV_NORM128
                    } else if role
                        .starts_with(plow_asset::packet_pipeline::CUDA_COMPILED_IMAGE_QKV_NORM128)
                    {
                        plow_asset::packet_pipeline::CUDA_COMPILED_IMAGE_QKV_NORM128
                    } else if role.starts_with("cuda.qkv_norm128.") {
                        plow_asset::packet_pipeline::CUDA_QKV_NORM128
                    } else if role.starts_with("cuda.joint_residual.") {
                        plow_asset::packet_pipeline::CUDA_JOINT_RESIDUAL_BF16
                    } else if role.starts_with("cuda.spatial_softmax.") {
                        plow_asset::packet_pipeline::CUDA_SPATIAL_SOFTMAX_BF16
                    } else if role.starts_with("cuda.bias_gelu.") {
                        plow_asset::packet_pipeline::CUDA_BIAS_GELU_BF16
                    } else if role.starts_with(plow_asset::packet_pipeline::CUDA_ROTARY_PAIRS_BF16)
                    {
                        plow_asset::packet_pipeline::CUDA_ROTARY_PAIRS_BF16
                    } else if role.starts_with(plow_asset::packet_pipeline::CUDA_ROTARY_COMPLEX_FMA)
                    {
                        plow_asset::packet_pipeline::CUDA_ROTARY_COMPLEX_FMA
                    } else if role.starts_with("cuda.rotary.") {
                        plow_asset::packet_pipeline::CUDA_ROTARY_PAIRS_F32
                    } else if role.starts_with(plow_asset::packet_pipeline::CUDA_SDPA_RECT_BF16) {
                        plow_asset::packet_pipeline::CUDA_SDPA_RECT_BF16
                    } else if role.starts_with("cuda.shortcut_add.") {
                        plow_asset::packet_pipeline::CUDA_SHORTCUT_ADD_BF16
                    } else if role.starts_with("cuda.channel_norm.") {
                        plow_asset::packet_pipeline::CUDA_CHANNEL_NORM_BF16
                    } else if role.starts_with("cuda.spatial_group_norm.") {
                        plow_asset::packet_pipeline::CUDA_SPATIAL_GROUP_NORM_BF16
                    } else if role.starts_with("cuda.rounded_conv2d.") {
                        plow_asset::packet_pipeline::CUDA_ROUNDED_CONV2D_BF16
                    } else if role.starts_with("cuda.upsample_conv2d.") {
                        plow_asset::packet_pipeline::CUDA_UPSAMPLE_CONV2D_BF16
                    } else if role.starts_with(plow_asset::packet_pipeline::CUDA_SDPA_EDIT_FA3_BF16)
                    {
                        plow_asset::packet_pipeline::CUDA_SDPA_EDIT_FA3_BF16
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
                    } else if prefix == plow_asset::packet_pipeline::CUDA_SHORTCUT_ADD_BF16 {
                        let p = &blob.progs[index];
                        let shape = packet::dev::shortcut_add_shape(&p.insts)
                            .filter(|s| {
                                s.handles.iter().zip(s.elements).all(|(&h, n)| {
                                    blob.tensors
                                        .get(usize::from(h))
                                        .is_some_and(|t| t.bytes >= u64::from(n) * 4)
                                }) && p.n_counter as usize == p.insts.len()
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
                                    "invalid shortcut rearrangement and add program".into(),
                                )
                            })?;
                        shortcuts.insert(index, shape);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_CHANNEL_NORM_BF16 {
                        let p = &blob.progs[index];
                        let shape = packet::dev::channel_norm_shape(&p.insts)
                            .filter(|s| {
                                let n = s.channels * s.plane;
                                let sizes = [n, 1, s.channels, n, n, s.plane, n, n, n];
                                s.handles.iter().zip(sizes).all(|(&h, count)| {
                                    blob.tensors
                                        .get(usize::from(h))
                                        .is_some_and(|t| t.bytes >= u64::from(count) * 4)
                                }) && p.n_counter as usize == p.insts.len()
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
                                    "invalid channel normalization program".into(),
                                )
                            })?;
                        channel_norms.insert(index, shape);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_SPATIAL_GROUP_NORM_BF16 {
                        let p = &blob.progs[index];
                        let shape = packet::dev::spatial_group_norm_shape(&p.insts)
                            .filter(|s| {
                                let n = u64::from(s.width) * u64::from(s.groups);
                                s.handles.iter().enumerate().all(|(i, &h)| {
                                    let count = if i < 5 { n } else { u64::from(s.channels) };
                                    blob.tensors
                                        .get(usize::from(h))
                                        .is_some_and(|t| t.bytes >= count * 4)
                                }) && p.n_counter as usize == p.insts.len()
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
                                    "invalid spatial group normalization program".into(),
                                )
                            })?;
                        spatial_norms.insert(index, shape);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_ROUNDED_CONV2D_BF16 {
                        let p = &blob.progs[index];
                        let shape = packet::dev::rounded_conv2d_shape(&p.insts)
                            .filter(|s| {
                                s.handles.iter().zip(s.elements()).all(|(&h, n)| {
                                    blob.tensors
                                        .get(usize::from(h))
                                        .is_some_and(|t| t.bytes >= u64::from(n) * 4)
                                }) && p.n_counter == 2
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
                                    "invalid rounded NCHW convolution program".into(),
                                )
                            })?;
                        rounded_convs.insert(index, shape);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_UPSAMPLE_CONV2D_BF16 {
                        let p = &blob.progs[index];
                        let shape = packet::dev::upsample_conv2d_shape(&p.insts)
                            .filter(|s| {
                                s.handles.iter().zip(s.elements()).all(|(&h, n)| {
                                    blob.tensors
                                        .get(usize::from(h))
                                        .is_some_and(|t| t.bytes == u64::from(n) * 4)
                                }) && p.n_counter as usize == p.insts.len()
                                    && packet::dev::full_chain_schedule(
                                        p.insts.iter().map(|i| i.blocks),
                                        &p.gq_stream,
                                        &p.gq_seg_ofs,
                                        &p.waits,
                                        &p.succs,
                                    )
                            })
                            .ok_or_else(|| {
                                RuntimeError::Rejected(
                                    "invalid BF16 upsample convolution program".into(),
                                )
                            })?;
                        conv_shapes.insert(index, shape);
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
                    } else if matches!(
                        prefix,
                        plow_asset::packet_pipeline::CUDA_ROW_BIAS_BF16
                            | plow_asset::packet_pipeline::CUDA_PROMOTED_ROW_BIAS
                            | plow_asset::packet_pipeline::CUDA_COMPILED_IMAGE_QK_BIAS
                    ) {
                        let p = &blob.progs[index];
                        let promoted = prefix != plow_asset::packet_pipeline::CUDA_ROW_BIAS_BF16;
                        let shape = if promoted {
                            packet::dev::promoted_row_bias_shape(&p.insts)
                        } else {
                            packet::dev::row_bias_bf16_shape(&p.insts)
                        }
                        .filter(|(h, n, w)| {
                            h.iter().zip([*n, *w]).all(|(&id, elem)| {
                                blob.tensors
                                    .get(usize::from(id))
                                    .is_some_and(|t| t.bytes >= u64::from(elem) * 4)
                            }) && p.n_counter == 1
                                && packet::dev::full_chain_schedule(
                                    p.insts.iter().map(|d| d.blocks),
                                    &p.gq_stream,
                                    &p.gq_seg_ofs,
                                    &p.waits,
                                    &p.succs,
                                )
                        })
                        .ok_or_else(|| {
                            RuntimeError::Rejected("invalid in-place row bias".into())
                        })?;
                        if prefix == plow_asset::packet_pipeline::CUDA_COMPILED_IMAGE_QK_BIAS {
                            compiled_qk_biases.insert(index);
                        } else if promoted {
                            promoted_biases.insert(index);
                        }
                        row_biases.insert(index, shape);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_SPLIT_MODULATION_BF16 {
                        let p = &blob.progs[index];
                        let shape = packet::dev::split_modulation_shape(&p.insts)
                            .filter(|s| {
                                s.tensors().all(|(h, n)| {
                                    blob.tensors
                                        .get(usize::from(h))
                                        .is_some_and(|t| t.bytes >= u64::from(n) * 4)
                                }) && p.n_counter as usize == p.insts.len()
                                    && packet::dev::full_chain_schedule(
                                        p.insts.iter().map(|d| d.blocks),
                                        &p.gq_stream,
                                        &p.gq_seg_ofs,
                                        &p.waits,
                                        &p.succs,
                                    )
                            })
                            .ok_or_else(|| {
                                RuntimeError::Rejected("invalid split modulation program".into())
                            })?;
                        split_modulations.insert(index, shape);
                    } else if matches!(
                        prefix,
                        plow_asset::packet_pipeline::CUDA_GATED_SKIP_BF16
                            | plow_asset::packet_pipeline::CUDA_PAIRED_GATED_SKIP_BF16
                            | plow_asset::packet_pipeline::CUDA_PROMOTED_PAIRED_SKIP
                    ) {
                        let p = &blob.progs[index];
                        let bounds = |s: &packet::dev::GatedSkip| {
                            s.handles.iter().zip(s.extents()).all(|(&h, n)| {
                                blob.tensors
                                    .get(usize::from(h))
                                    .is_some_and(|t| t.bytes >= u64::from(n) * 4)
                            })
                        };
                        if p.n_counter as usize != p.insts.len()
                            || !packet::dev::full_chain_schedule(
                                p.insts.iter().map(|d| d.blocks),
                                &p.gq_stream,
                                &p.gq_seg_ofs,
                                &p.waits,
                                &p.succs,
                            )
                        {
                            return Err(RuntimeError::Rejected(
                                "invalid gated skip synchronization".into(),
                            ));
                        }
                        if prefix != plow_asset::packet_pipeline::CUDA_GATED_SKIP_BF16 {
                            let promoted =
                                prefix == plow_asset::packet_pipeline::CUDA_PROMOTED_PAIRED_SKIP;
                            let [image, text] = if promoted {
                                packet::dev::promoted_paired_skip_shape(&p.insts)
                            } else {
                                packet::dev::paired_gated_skip_shape(&p.insts)
                            }
                            .filter(|pair| pair.iter().all(bounds))
                            .ok_or_else(|| {
                                RuntimeError::Rejected("invalid paired gated skip".into())
                            })?;
                            if promoted {
                                promoted_skips.insert(index);
                            }
                            unbiased_skips.insert(index, image);
                            gated_skips.insert(index, text);
                        } else {
                            let shape = packet::dev::gated_skip_shape(&p.insts)
                                .filter(bounds)
                                .ok_or_else(|| {
                                    RuntimeError::Rejected("invalid grouped gated skip".into())
                                })?;
                            gated_skips.insert(index, shape);
                        }
                    } else if matches!(
                        prefix,
                        plow_asset::packet_pipeline::CUDA_LAYER_MOD3072
                            | plow_asset::packet_pipeline::CUDA_EAGER_LAYER_MOD3072
                            | plow_asset::packet_pipeline::CUDA_DENSE_LAYER_MOD3072
                            | plow_asset::packet_pipeline::CUDA_BROADCAST_LAYER_MOD3072
                    ) {
                        let p = &blob.progs[index];
                        let shape =
                            if prefix == plow_asset::packet_pipeline::CUDA_EAGER_LAYER_MOD3072 {
                                eager_layer_mod.insert(index);
                                packet::dev::eager_layer_mod3072_shape(&p.insts)
                            } else if prefix != plow_asset::packet_pipeline::CUDA_LAYER_MOD3072 {
                                dense_layer_mod.insert(index);
                                let broadcast = prefix
                                    == plow_asset::packet_pipeline::CUDA_BROADCAST_LAYER_MOD3072;
                                packet::dev::dense_layer_mod3072_shape(&p.insts)
                                    .filter(|s| (s.rows_per_group > 1) == broadcast)
                            } else {
                                packet::dev::layer_mod3072_shape(&p.insts)
                            }
                            .filter(|s| {
                                s.handles.iter().zip(s.elements()).all(|(&h, n)| {
                                    blob.tensors
                                        .get(usize::from(h))
                                        .is_some_and(|t| t.bytes >= u64::from(n) * 4)
                                }) && p.n_counter as usize == p.insts.len()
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
                                    .enumerate()
                                    .filter(|(_, h)| **h != packet::dev::TENSOR_NONE16)
                                    .all(|(slot, &h)| {
                                        blob.tensors.get(usize::from(h)).is_some_and(|t| {
                                            t.bytes
                                                >= u64::from(
                                                    if s.compact && matches!(slot, 1 | 6) {
                                                        1
                                                    } else {
                                                        s.rows
                                                    },
                                                ) * 4096
                                                    * 4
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
                    } else if prefix == plow_asset::packet_pipeline::CUDA_ROUND_BF16 {
                        let p = &blob.progs[index];
                        let shape = packet::dev::inplace_round_bf16_shape(&p.insts)
                            .filter(|&(h, n)| {
                                blob.tensors
                                    .get(usize::from(h))
                                    .is_some_and(|t| t.bytes >= u64::from(n) * 4)
                                    && p.n_counter == 1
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
                                    "invalid in-place BF16 rounding program".into(),
                                )
                            })?;
                        round_shapes.insert(index, shape);
                    } else if matches!(
                        prefix,
                        plow_asset::packet_pipeline::CUDA_ROUND_RMS128
                            | plow_asset::packet_pipeline::CUDA_WEIGHTED_ROUND_RMS128
                    ) {
                        let p = &blob.progs[index];
                        let weighted =
                            prefix == plow_asset::packet_pipeline::CUDA_WEIGHTED_ROUND_RMS128;
                        let shape = if weighted {
                            weighted_rms.insert(index);
                            packet::dev::weighted_round_rms128_shape(&p.insts)
                        } else {
                            packet::dev::round_rms128_shape(&p.insts)
                        }
                        .filter(|s| {
                            s.handles.iter().zip(s.elements()).all(|(&h, n)| {
                                blob.tensors
                                    .get(usize::from(h))
                                    .is_some_and(|t| t.bytes >= u64::from(n) * 4)
                            }) && p.n_counter as usize == p.insts.len()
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
                    } else if matches!(
                        prefix,
                        plow_asset::packet_pipeline::CUDA_QKV_NORM128
                            | plow_asset::packet_pipeline::CUDA_EAGER_QKV_NORM128
                            | plow_asset::packet_pipeline::CUDA_COMPILED_IMAGE_QKV_NORM128
                    ) {
                        let p = &blob.progs[index];
                        let shape =
                            if prefix == plow_asset::packet_pipeline::CUDA_EAGER_QKV_NORM128 {
                                eager_qkv_norm.insert(index);
                                packet::dev::eager_qkv_norm128_shape(&p.insts)
                            } else if prefix
                                == plow_asset::packet_pipeline::CUDA_COMPILED_IMAGE_QKV_NORM128
                            {
                                compiled_qk_norms.insert(index);
                                packet::dev::compiled_qkv_norm128_shape(&p.insts)
                            } else {
                                packet::dev::qkv_norm128_shape(&p.insts)
                            }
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
                    } else if prefix == plow_asset::packet_pipeline::CUDA_JOINT_RESIDUAL_BF16 {
                        let p = &blob.progs[index];
                        let shape = packet::dev::joint_residual_bf16_shape(&p.insts)
                            .filter(|(handles, n)| {
                                handles.iter().all(|&id| {
                                    blob.tensors
                                        .get(usize::from(id))
                                        .is_some_and(|t| t.bytes >= u64::from(*n) * 4)
                                }) && p.n_counter == 4
                                    && packet::dev::full_chain_schedule(
                                        p.insts.iter().map(|i| i.blocks),
                                        &p.gq_stream,
                                        &p.gq_seg_ofs,
                                        &p.waits,
                                        &p.succs,
                                    )
                            })
                            .ok_or_else(|| {
                                RuntimeError::Rejected("invalid joint residual program".into())
                            })?;
                        joint_residual_shapes.insert(index, shape);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_SPATIAL_SOFTMAX_BF16 {
                        let p = &blob.progs[index];
                        let shape = packet::dev::spatial_softmax_shape(&p.insts)
                            .filter(|(h, rows, _)| {
                                h.iter().zip([rows * 16384, *rows, *rows]).all(|(&id, n)| {
                                    blob.tensors
                                        .get(usize::from(id))
                                        .is_some_and(|t| t.bytes >= u64::from(n) * 4)
                                }) && p.n_counter == 6
                                    && packet::dev::full_chain_schedule(
                                        p.insts.iter().map(|i| i.blocks),
                                        &p.gq_stream,
                                        &p.gq_seg_ofs,
                                        &p.waits,
                                        &p.succs,
                                    )
                            })
                            .ok_or_else(|| {
                                RuntimeError::Rejected("invalid spatial softmax program".into())
                            })?;
                        softmax_shapes.insert(index, shape);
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
                    } else if matches!(
                        prefix,
                        plow_asset::packet_pipeline::CUDA_ROTARY_PAIRS_F32
                            | plow_asset::packet_pipeline::CUDA_ROTARY_PAIRS_BF16
                            | plow_asset::packet_pipeline::CUDA_ROTARY_COMPLEX_FMA
                    ) {
                        let rounded = prefix == plow_asset::packet_pipeline::CUDA_ROTARY_PAIRS_BF16;
                        let p = &blob.progs[index];
                        let complex =
                            prefix == plow_asset::packet_pipeline::CUDA_ROTARY_COMPLEX_FMA;
                        if (rounded || complex)
                            && (p.n_counter as usize != p.insts.len()
                                || !packet::dev::full_chain_schedule(
                                    p.insts.iter().map(|d| d.blocks),
                                    &p.gq_stream,
                                    &p.gq_seg_ofs,
                                    &p.waits,
                                    &p.succs,
                                ))
                        {
                            return Err(RuntimeError::Rejected("invalid rotary schedule".into()));
                        }
                        let bytes = |h: u16| blob.tensors.get(usize::from(h)).map(|t| t.bytes);
                        let shape = if complex {
                            packet_rotary::validate_fma(&p.insts, bytes)?
                        } else {
                            packet_rotary::validate(&p.insts, rounded, bytes)?
                        };
                        rotations.insert(index, shape);
                    } else if matches!(
                        prefix,
                        plow_asset::packet_pipeline::CUDA_SDPA_EDIT_FA3_BF16
                            | plow_asset::packet_pipeline::CUDA_SDPA_BF16
                            | plow_asset::packet_pipeline::CUDA_SDPA_RECT_BF16
                    ) {
                        let geometry = sdpa_shape(
                            &blob.progs[index].insts,
                            prefix == plow_asset::packet_pipeline::CUDA_SDPA_RECT_BF16,
                            |h| blob.tensors.get(usize::from(h)).map(|t| t.bytes),
                        )?;
                        if prefix == plow_asset::packet_pipeline::CUDA_SDPA_EDIT_FA3_BF16 {
                            if geometry.0 != [8406, 8406, 24, 128]
                                || pipeline
                                    .strings
                                    .get(plow_asset::packet_pipeline::EDIT_FA3_SHA256)
                                    .is_none()
                            {
                                return Err(RuntimeError::Rejected(
                                    "unexpected Edit FA3 graph or missing object pin".into(),
                                ));
                            }
                            fa3_programs.insert(index);
                        }
                        if attention.insert(index, geometry).is_some() && fa3_policy.is_some() {
                            return Err(RuntimeError::Rejected(
                                "duplicate Edit FA3 attention program".into(),
                            ));
                        }
                    } else if prefix == plow_asset::packet_pipeline::CUDA_SWIGLU_PACK_BF16 {
                        packed_swiglu_consumers.insert(index);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_GELU_PACK_BF16 {
                        packed_gelu_consumers.insert(index);
                    } else if prefix == plow_asset::packet_pipeline::CUDA_LINEAR_REUSE_BF16 {
                        reused_inputs.insert(index);
                    } else if matches!(
                        prefix,
                        plow_asset::packet_pipeline::CUDA_COPY_F32
                            | plow_asset::packet_pipeline::CUDA_COPY_PITCHED_F32
                    ) {
                        copies.insert(
                            index,
                            prefix == plow_asset::packet_pipeline::CUDA_COPY_PITCHED_F32,
                        );
                    } else {
                        projections.insert(index);
                    }
                }
            }
        }
        for &consumer in &packed_swiglu_consumers {
            let valid = consumer
                .checked_sub(1)
                .and_then(|s| swiglu_shapes.get(&s))
                .is_some_and(|&(handles, n, width)| {
                    let [dst] = blob.progs[consumer].insts.as_slice() else {
                        return false;
                    };
                    projections.contains(&consumer)
                        && packet::dev::projection_uses_activation(handles[4], n, width, dst)
                });
            if !valid {
                return Err(RuntimeError::Rejected(
                    "invalid BF16 SwiGLU projection handoff".into(),
                ));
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
        if blob.progs.iter().enumerate().any(|(i, p)| {
            !promoted_layer_mod.contains_key(&i)
                && !promoted_skips.contains(&i)
                && !rotations
                    .get(&i)
                    .is_some_and(|r| r.arithmetic == packet_rotary::Arithmetic::ComplexFma)
                && p.insts.iter().any(|d| {
                    (d.op == packet::dev::DevOp::LayerNormF32 as u16
                        && d.i[2]
                            & (packet::dev::LAYER_NORM_F32_TREE3072
                                | packet::dev::LAYER_NORM_F32_WELFORD3072)
                            != 0)
                        || (d.op == packet::dev::DevOp::ScaledAddF32 as u16
                            && d.i[1] & packet::dev::SCALED_ADD_F32_GROUPED != 0)
                })
        }) {
            return Err(RuntimeError::Rejected(
                "promoted instructions require a validated packet role".into(),
            ));
        }
        let welford =
            !welford_norms.is_empty() || !promoted_skips.is_empty() || !promoted_biases.is_empty();
        if welford
            && (be.module_global_u32(&module, "plow_welford_layer_mod_abi")? != Some(1)
                || welford_norms.len() != promoted_skips.len()
                || welford_norms.len() != promoted_biases.len()
                || welford_norms.iter().any(|&i| {
                    let Some(pre) = i.checked_sub(3) else {
                        return true;
                    };
                    if !promoted_skips.contains(&(i - 1)) || !promoted_biases.contains(&pre) {
                        return true;
                    }
                    let img = &unbiased_skips[&(i - 1)];
                    let ([y, _], n, w) = row_biases[&pre];
                    let norm = &promoted_layer_mod[&i];
                    img.handles[0] != y
                        || img.handles[3] != norm.handles[0]
                        || img.count != n
                        || img.width != w
                        || (norm.rows, norm.rows_per_group, norm.epsilon)
                            != (8192, 4096, 1e-6f32.to_bits())
                }))
        {
            return Err(RuntimeError::Rejected(
                "invalid second adaptive LayerNorm contract or interpreter ABI".into(),
            ));
        }
        if blob.progs.iter().enumerate().any(|(i, p)| {
            p.insts.iter().any(|d| {
                (d.op == packet::dev::DevOp::LayerNormF32 as u16
                    && d.i[2] & packet::dev::LAYER_NORM_F32_EAGER3072 != 0
                    && !eager_layer_mod.contains(&i))
                    || (d.op == packet::dev::DevOp::RmsNormF32 as u16
                        && d.i[4] & packet::dev::RMS_NORM_F32_EAGER128 != 0
                        && !eager_qkv_norm.contains(&i))
            })
        }) {
            return Err(RuntimeError::Rejected(
                "eager normalization instructions require a validated packet role".into(),
            ));
        }
        let compiled_qk = !compiled_qk_norms.is_empty() || !compiled_qk_biases.is_empty();
        if blob.progs.iter().enumerate().any(|(i, p)| {
            p.insts.iter().any(|d| {
                d.op == packet::dev::DevOp::RmsNormF32 as u16
                    && d.i[4] & packet::dev::RMS_NORM_F32_COMPILED128 != 0
            }) && !compiled_qk_norms.contains(&i)
        }) {
            return Err(RuntimeError::Rejected(
                "compiled image Q/K arithmetic requires a signed normalization role".into(),
            ));
        }
        if compiled_qk
            && (be.module_global_u32(&module, "plow_edit_compiled_image_qk_abi")? != Some(1)
                || compiled_qk_biases.len() != 2 * compiled_qk_norms.len()
                || compiled_qk_norms.iter().any(|&i| {
                    let Some(first) = i.checked_sub(5) else {
                        return true;
                    };
                    let s = &qkv_shapes[&i];
                    (s.head_rows, s.heads, s.epsilon) != (8192 * 24, 24, 1e-6f32.to_bits())
                        || [(first + 1, s.handles[2]), (first + 3, s.handles[6])]
                            .into_iter()
                            .any(|(b, h)| {
                                !compiled_qk_biases.contains(&b)
                                    || row_biases[&b].0[0] != h
                                    || row_biases[&b].1 != 8192 * 3072
                                    || row_biases[&b].2 != 3072
                            })
                        || [(i + 1, s.handles[5]), (i + 2, s.handles[9])]
                            .into_iter()
                            .any(|(r, h)| {
                                !rotations.get(&r).is_some_and(|v| {
                                    v.arithmetic == packet_rotary::Arithmetic::ComplexFma
                                        && v.io[1] == h
                                })
                            })
                }))
        {
            return Err(RuntimeError::Rejected(
                "invalid compiled image Q/K operands or interpreter ABI".into(),
            ));
        }
        let eager = !eager_layer_mod.is_empty() || !eager_qkv_norm.is_empty();
        if (eager || compiled_qk)
            && (be.compute_capability() != (9, 0) || be.device_name() != "NVIDIA H100 80GB HBM3")
        {
            return Err(RuntimeError::Rejected(
                "this Edit normalization requires NVIDIA H100 80GB HBM3".into(),
            ));
        }
        if eager && be.module_global_u32(&module, "plow_edit_eager_bf16_abi")? != Some(1) {
            return Err(RuntimeError::Rejected(
                "interpreter lacks eager BF16 normalization semantics".into(),
            ));
        }
        let eager_kernels = if eager
            && be.module_global_u32(&module, "plow_edit_eager_norm_fusion_abi")? == Some(1)
        {
            Some((
                [
                    be.get_function(&module, "plow_eager_layer_mod3072_v1")?,
                    be.get_function(&module, "plow_eager_layer_mod3072_private_v1")?,
                ],
                [
                    be.get_function(&module, "plow_eager_qkv_norm128_v1")?,
                    be.get_function(&module, "plow_eager_qkv_norm128_private_v1")?,
                ],
            ))
        } else {
            None
        };
        let complex_rotary = rotations
            .values()
            .any(|s| s.arithmetic == packet_rotary::Arithmetic::ComplexFma);
        if (!promoted_layer_mod.is_empty() || complex_rotary)
            && be.module_global_u32(&module, "plow_promoted_layer_mod_abi")? != Some(2)
        {
            return Err(RuntimeError::Rejected(
                "interpreter lacks promoted adaptive LayerNorm semantics".into(),
            ));
        }

        let mut rms_kernels = HashMap::new();
        for &(_, width, _, _) in rms_shapes.values() {
            if let std::collections::hash_map::Entry::Vacant(slot) = rms_kernels.entry(width) {
                let symbol = match width {
                    128 => "plow_norm_vec4_128_v1",
                    2560 => "plow_norm_vec4_2560_v1",
                    _ => "plow_norm_vec4_v1",
                };
                slot.insert(be.get_function(&module, symbol)?);
            }
        }
        let language_kernel = (!causal_shapes.is_empty())
            .then(|| be.get_function(&module, "plow_language_rms3584_v1"))
            .transpose()?;
        let function = be.get_function(&module, symbol)?;
        let vector_casts = if (!round_shapes.is_empty()
            || !projections.is_empty()
            || !attention.is_empty()
            || !patch_shapes.is_empty())
            && be.module_global_u32(&module, "plow_vector_bf16_abi")? == Some(1)
        {
            Some([
                be.get_function(&module, "plow_narrow_bf16_v1")?,
                be.get_function(&module, "plow_widen_bf16_v1")?,
                be.get_function(&module, "plow_round_bf16_v1")?,
            ])
        } else {
            None
        };
        let narrow_widen = vector_casts.map(|[narrow, widen, _]| [narrow, widen]);
        let swiglu_kernel = if !swiglu_shapes.is_empty()
            && be.module_global_u32(&module, "plow_swiglu_bf16_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_swiglu_bf16_v1")?)
        } else {
            None
        };
        let swiglu_f32_kernel =
            if be.module_global_u32(&module, "plow_swiglu_f32_gate_abi")? == Some(1) {
                Some(be.get_function(&module, "plow_swiglu_f32_gate_v1")?)
            } else {
                None
            };
        let dense_layer_kernels = if !dense_layer_mod.is_empty()
            && be.module_global_u32(&module, "plow_dense_layer_mod3072_abi")? == Some(1)
        {
            Some([
                be.get_function(&module, "plow_dense_layer_mod3072_v1")?,
                be.get_function(&module, "plow_dense_layer_mod3072_private_v1")?,
            ])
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
        let weighted_rms_kernel = if !weighted_rms.is_empty()
            && be.module_global_u32(&module, "plow_weighted_round_rms128_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_weighted_round_rms128_f32_v1")?)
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
        let pack_swiglu_kernel = if !packed_swiglu_consumers.is_empty()
            && be.module_global_u32(&module, "plow_swiglu_pack_bf16_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_swiglu_pack_bf16_v1")?)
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
        let joint_residual_kernel = if !joint_residual_shapes.is_empty()
            && be.module_global_u32(&module, "plow_joint_residual_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_joint_residual_bf16_v1")?)
        } else {
            None
        };
        let softmax_kernel = if !softmax_shapes.is_empty()
            && be.module_global_u32(&module, "plow_spatial_softmax_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_spatial_softmax_bf16_v1")?)
        } else {
            None
        };
        let gelu_pack_only_kernel = if pack_gelu_kernel.is_some()
            && be.module_global_u32(&module, "plow_gelu_pack_only_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_gelu_pack_only_v1")?)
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
        let rotary_kernel = if rotations
            .values()
            .any(|s| s.arithmetic == packet_rotary::Arithmetic::Separate)
            && be.module_global_u32(&module, "plow_rotary_pairs_f32_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_rotary_pairs_f32_v1")?)
        } else {
            None
        };
        let rounded_rotary_kernel = if rotations
            .values()
            .any(|s| s.arithmetic == packet_rotary::Arithmetic::RoundedProducts)
            && be.module_global_u32(&module, "plow_rotary_pairs_bf16_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_rotary_pairs_bf16_v1")?)
        } else {
            None
        };
        let fma_rotary_kernel = if complex_rotary
            && be.module_global_u32(&module, "plow_rotary_complex_fma_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_rotary_complex_fma_v1")?)
        } else {
            None
        };
        let rotary_for = |shape: &packet_rotary::Shape| match shape.arithmetic {
            packet_rotary::Arithmetic::Separate => rotary_kernel,
            packet_rotary::Arithmetic::RoundedProducts => rounded_rotary_kernel,
            packet_rotary::Arithmetic::ComplexFma => fma_rotary_kernel,
        };
        let mut groups: HashMap<usize, Vec<u16>> = HashMap::new();
        let shortcut_kernel = if !shortcuts.is_empty()
            && be.module_global_u32(&module, "plow_shortcut_add_bf16_abi")? == Some(1)
        {
            groups.extend(shortcuts.iter().map(|(&i, s)| (i, s.handles[3..].to_vec())));
            Some(be.get_function(&module, "plow_shortcut_add_bf16_v1")?)
        } else {
            None
        };
        let mut channel_kernels = HashMap::new();
        if !channel_norms.is_empty()
            && be.module_global_u32(&module, "plow_channel_norm_abi")? == Some(1)
        {
            for (&index, shape) in &channel_norms {
                if let Entry::Vacant(entry) = channel_kernels.entry(shape.channels) {
                    entry.insert(be.get_function(
                        &module,
                        &format!("plow_channel_norm_{}_v1", shape.channels),
                    )?);
                }
                groups.insert(index, shape.handles[4..].to_vec());
            }
        }
        groups.extend(
            rotations
                .iter()
                .filter(|(_, s)| rotary_for(s).is_some())
                .map(|(&i, s)| (i, s.temporaries.to_vec())),
        );
        let swiglu_private = if swiglu_kernel.is_some()
            && !private_roles.is_empty()
            && be.module_global_u32(&module, "plow_swiglu_bf16_private_abi")? == Some(1)
        {
            for (&i, s) in &swiglu_shapes {
                if private_roles.contains(&i) {
                    groups.insert(i, s.0[1..4].to_vec());
                }
            }
            Some(be.get_function(&module, "plow_swiglu_bf16_private_v1")?)
        } else {
            None
        };
        let round_rms_private = if round_rms_kernel.is_some()
            && !private_roles.is_empty()
            && be.module_global_u32(&module, "plow_round_rms128_private_abi")? == Some(1)
        {
            for (&i, s) in &round_rms_shapes {
                if !weighted_rms.contains(&i) && private_roles.contains(&i) {
                    groups.insert(i, vec![s.handles[1]]);
                }
            }
            Some(be.get_function(&module, "plow_round_rms128_private_v1")?)
        } else {
            None
        };
        let rms_rotary_kernel = if round_rms_private.is_some()
            && rotary_kernel.is_some()
            && be.module_global_u32(&module, "plow_rms_rotary128_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_rms_rotary128_v1")?)
        } else {
            None
        };
        let weighted_rms_rotary_kernel = if weighted_rms_kernel.is_some()
            && rotary_kernel.is_some()
            && be.module_global_u32(&module, "plow_weighted_rms_rotary128_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_weighted_rms_rotary128_v1")?)
        } else {
            None
        };
        let compact_row_mod = if row_mod_shapes.values().any(|s| s.compact)
            && be.module_global_u32(&module, "plow_row_mod4096_compact_abi")? == Some(1)
        {
            Some([
                be.get_function(&module, "plow_row_mod4096_compact_v1")?,
                be.get_function(&module, "plow_row_mod4096_compact_private_v1")?,
            ])
        } else {
            None
        };
        let row_mod_private = if row_mod_kernel.is_some()
            && !private_roles.is_empty()
            && be.module_global_u32(&module, "plow_row_mod4096_private_abi")? == Some(1)
        {
            for (&i, s) in &row_mod_shapes {
                if private_roles.contains(&i) && (!s.compact || compact_row_mod.is_some()) {
                    groups.insert(
                        i,
                        [s.handles[2], s.handles[5]]
                            .into_iter()
                            .filter(|&h| h != packet::dev::TENSOR_NONE16)
                            .collect(),
                    );
                }
            }
            Some(be.get_function(&module, "plow_row_mod4096_private_v1")?)
        } else {
            None
        };
        let unbiased_kernel = if !unbiased_skips.is_empty()
            && be.module_global_u32(&module, "plow_unbiased_gated_skip_bf16_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_unbiased_gated_skip_bf16_v1")?)
        } else {
            None
        };
        if unbiased_kernel.is_none() {
            gated_skips.retain(|i, _| !unbiased_skips.contains_key(i));
        }
        let modulation_kernel = if !split_modulations.is_empty()
            && be.module_global_u32(&module, "plow_split_modulation_bf16_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_split_modulation_bf16_v1")?)
        } else {
            None
        };
        let grouped_modulation_kernel = if split_modulations.values().any(|s| s.rows != [1, 1])
            && be.module_global_u32(&module, "plow_grouped_modulation_bf16_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_grouped_modulation_bf16_v1")?)
        } else {
            None
        };
        let row_bias_kernel = if !row_biases.is_empty()
            && be.module_global_u32(&module, "plow_row_bias_bf16_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_row_bias_bf16_v1")?)
        } else {
            None
        };
        let promoted_residual = welford
            .then(|| be.get_function(&module, "plow_gated_residual_f32_v1"))
            .transpose()?;
        let promoted_bias = (welford || compiled_qk)
            .then(|| be.get_function(&module, "plow_row_bias_f32_v1"))
            .transpose()?;
        let gated_skip_kernel = if !gated_skips.is_empty()
            && be.module_global_u32(&module, "plow_gated_skip_bf16_abi")? == Some(1)
        {
            for (&i, shape) in &gated_skips {
                if private_roles.contains(&i) {
                    let mut handles = vec![shape.handles[3]];
                    if let Some(image) = unbiased_skips.get(&i) {
                        handles.push(image.handles[3]);
                    }
                    groups.insert(i, handles);
                }
            }
            Some(be.get_function(&module, "plow_gated_skip_bf16_v1")?)
        } else {
            None
        };
        let qkv_private = if qkv_kernel.is_some()
            && !private_roles.is_empty()
            && be.module_global_u32(&module, "plow_qkv_norm128_private_abi")? == Some(1)
        {
            for (&i, s) in &qkv_shapes {
                if !eager_qkv_norm.contains(&i)
                    && !compiled_qk_norms.contains(&i)
                    && private_roles.contains(&i)
                {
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
                if !dense_layer_mod.contains(&i)
                    && !eager_layer_mod.contains(&i)
                    && private_roles.contains(&i)
                {
                    groups.insert(i, vec![s.handles[1], s.handles[4], s.handles[5]]);
                }
            }
            Some(be.get_function(&module, "plow_layer_mod3072_private_v1")?)
        } else {
            None
        };
        if eager_kernels.is_some() {
            for &i in eager_layer_mod.intersection(&private_roles) {
                let h = layer_mod_shapes[&i].handles;
                groups.insert(i, vec![h[1], h[4], h[5]]);
            }
            for &i in eager_qkv_norm.intersection(&private_roles) {
                let h = qkv_shapes[&i].handles;
                groups.insert(i, vec![h[3], h[7]]);
            }
        }
        if dense_layer_kernels.is_some() {
            for &i in &dense_layer_mod {
                if private_roles.contains(&i) {
                    let h = layer_mod_shapes[&i].handles;
                    groups.insert(i, vec![h[1], h[5]]);
                }
            }
        }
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
        let instruction_limit = crate::config::RuntimeConfig::debug_max_inst();
        if let Some(limit) = instruction_limit {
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

        let (assignments, capacities) = if scratch.is_some() && instruction_limit.is_none() {
            asset
                .map(|a| scoped_forward_slots(blob, a))
                .unwrap_or_default()
        } else {
            (Vec::new(), Vec::new())
        };
        if !capacities.is_empty() {
            tracing::debug!(
                packet = %path.display(),
                shared_bytes = capacities.iter().sum::<u64>(),
                shared_slots = capacities.len(),
                "allocating scoped forward slots"
            );
        }
        let mut scoped_slots = Vec::with_capacity(capacities.len());
        for bytes in capacities {
            let borrowed = match scratch.as_deref_mut() {
                Some(spans) => lend_scratch(spans, bytes)?,
                None => None,
            };
            scoped_slots.push(match borrowed {
                Some(memory) => memory,
                None => be.alloc(0, bytes).inspect_err(|error| {
                    tracing::warn!(%error, packet = %path.display(), bytes, "allocating forward slot")
                })?,
            });
        }
        let mut tensors = Vec::with_capacity(blob.tensors.len());
        let mut unit_scalars = HashSet::new();
        let mut zero_initialized = Vec::new();
        for (handle, t) in blob.tensors.iter().enumerate() {
            let bytes = t.bytes.max(4);
            if let Some(weight) = shared_weights.get(&handle) {
                tensors.push(weight.subview(0, bytes)?);
                continue;
            }
            if let Some(&Some(slot)) = assignments.get(handle) {
                tensors.push(scoped_slots[slot].subview(0, bytes)?);
                continue;
            }
            let loan = if t.init.is_none() {
                zero_initialized.push(handle);
                match scratch.as_deref_mut() {
                    Some(slots) => lend_scratch(slots, bytes)?,
                    None => None,
                }
            } else {
                None
            };
            let mem = match loan {
                Some(memory) => memory,
                None => be.alloc(0, bytes).inspect_err(|error| {
                    tracing::warn!(%error, packet = %path.display(), tensor = %t.name, bytes, "allocating packet tensor")
                })?,
            };
            match &t.init {
                Some(r) => {
                    let word = upload_init(&be, &mem, handle, r.clone())?;
                    if !promoted_layer_mod.is_empty() && word == Some(1.0f32.to_bits()) {
                        unit_scalars.insert(handle);
                    }
                }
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
        let join_kernel = if !attention.is_empty()
            && be.module_global_u32(&module, "plow_sdpa_join_bf16_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_sdpa_join_bf16_v1")?)
        } else {
            None
        };
        let kv_join_kernel = if !attention.is_empty()
            && be.module_global_u32(&module, "plow_sdpa_kv_join_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_sdpa_kv_join_v1")?)
        } else {
            None
        };
        let pack_only_kernel = if swiglu_kernel.is_some()
            && scoped_slots.is_empty()
            && be.module_global_u32(&module, "plow_swiglu_pack_only_abi")? == Some(1)
        {
            Some(be.get_function(&module, "plow_swiglu_pack_only_v1")?)
        } else {
            None
        };
        let mut packed_sources: HashMap<usize, usize> =
            reused_inputs.iter().map(|&next| (next, next - 2)).collect();
        for &dst in &projections {
            let Some(src) = dst.checked_sub(3) else {
                continue;
            };
            if !projections.contains(&src)
                || !round_rms_shapes.contains_key(&(src + 1))
                || !rotations.contains_key(&(src + 2))
            {
                continue;
            }
            let [first] = blob.progs[src].insts.as_slice() else {
                continue;
            };
            let [next] = blob.progs[dst].insts.as_slice() else {
                continue;
            };
            let source = first.t[1];
            if next.t[1] == source
                && first.i[0] == next.i[0]
                && first.i[2] == next.i[2]
                && blob.progs[src + 1..dst]
                    .iter()
                    .flat_map(|p| &p.insts)
                    .all(|d| !d.t.contains(&source))
            {
                packed_sources.insert(dst, src);
            }
        }
        let mut programs: Vec<Program> = Vec::with_capacity(blob.progs.len());
        let stream = be.stream_create()?;
        let causal = (!causal_shapes.is_empty())
            .then(|| {
                CausalAttention::new(
                    Dnn::load(&be, &stream)?,
                    be.get_function(&module, "plow_causal_qkv128_bf16_v1")?,
                    be.get_function(&module, "plow_widen_bf16_v1")?,
                    false,
                )
                .map(Arc::new)
            })
            .transpose()?;
        let grouped = (!grouped_shapes.is_empty())
            .then(|| {
                CausalAttention::new(
                    Dnn::load(&be, &stream)?,
                    be.get_function(&module, "plow_masked_gqa32x8_pack_v1")?,
                    be.get_function(&module, "plow_widen_bf16_v1")?,
                    true,
                )
                .map(Arc::new)
            })
            .transpose()?;
        let spatial_kernels = if !spatial_norms.is_empty()
            && be.module_global_u32(&module, "plow_spatial_norm_abi")? == Some(1)
        {
            Some([
                be.get_function(&module, "plow_spatial_norm_partial_v1")?,
                be.get_function(&module, "plow_spatial_norm_finish_v1")?,
                be.get_function(&module, "plow_spatial_norm_apply_v1")?,
            ])
        } else {
            None
        };
        let conv_backend = if !conv_shapes.is_empty()
            && be.module_global_u32(&module, "plow_conv_upsample2_bf16_abi")? == Some(1)
        {
            let kernels = [
                be.get_function(&module, "plow_conv_filter_pack_v1")?,
                be.get_function(&module, "plow_conv_upsample2_pack_v1")?,
                be.get_function(&module, "plow_conv_chw_output_v1")?,
            ];
            Dnn::load(&be, &stream)
                .inspect_err(|err| tracing::warn!(%err, "using packet convolution"))
                .ok()
                .map(|dnn| (dnn, kernels))
        } else {
            None
        };
        let fused_conv_abi = (!rounded_convs.is_empty()
            || conv_shapes.values().any(|s| s.fused_bias))
            && be.module_global_u32(&module, "plow_conv_nchw_bf16_abi")? == Some(2);
        let rounded_backend = if !rounded_convs.is_empty() && fused_conv_abi {
            let kernels = [
                be.get_function(&module, "plow_conv_nchw_filter_v1")?,
                be.get_function(&module, "plow_conv_nchw_input_v1")?,
                be.get_function(&module, "plow_conv_chw_output_v1")?,
            ];
            let dnn = conv_backend
                .as_ref()
                .map(|(dnn, _)| dnn.clone())
                .or_else(|| {
                    Dnn::load(&be, &stream)
                        .inspect_err(|e| tracing::warn!(%e,"using packet convolution"))
                        .ok()
                });
            dnn.map(|dnn| (dnn, kernels))
        } else {
            None
        };
        // Every convolution packs, executes, and unpacks on this packet’s one CUDA stream.
        let conv_scratch = conv_shapes
            .values()
            .filter(|s| conv_backend.is_some() && (!s.fused_bias || fused_conv_abi))
            .map(|s| conv_scratch_bytes([s.height, s.width], s.channels, s.channels, 3))
            .chain(
                rounded_convs
                    .values()
                    .filter(|_| rounded_backend.is_some())
                    .map(|s| conv_scratch_bytes([s.height, s.width], s.cin, s.cout, s.kernel)),
            )
            .max()
            .and_then(|bytes| be.alloc(0, bytes).ok())
            .map(Arc::new);
        let sdpa_context = attention
            .values()
            .map(|(_, bytes)| *bytes)
            .max()
            .or_else(|| (!patch_shapes.is_empty()).then_some(1))
            .map(|bytes| -> Result<_> {
                Ok((Dnn::load(&be, &stream)?, Arc::new(be.alloc(0, bytes)?)))
            })
            .transpose()?;
        let lt = if projections.is_empty()
            && attention.is_empty()
            && split_shapes.is_empty()
            && patch_shapes.is_empty()
        {
            None
        } else {
            Some(Lt::load(&be, Some(dir))?)
        };
        let fa3 = if let Some((sha, blocks)) = fa3_policy {
            if fa3_programs.len() != attention.len()
                || fa3_programs.len() != blocks
                || blob.progs.iter().enumerate().any(|(index, prog)| {
                    !fa3_programs.contains(&index)
                        && prog
                            .insts
                            .iter()
                            .any(|d| d.op == packet::dev::DevOp::AttentionF32 as u16)
                })
            {
                return Err(RuntimeError::Rejected(
                    "incomplete signed Edit FA3 attention chain".into(),
                ));
            }
            Some(crate::device::cuda::joint_fa3::JointFa3::load(
                &be, dir, sha,
            )?)
        } else {
            None
        };
        // All SDPA programs in this packet use one stream and one narrow buffer.
        let mut sdpa_plans: HashMap<([u32; 4], u32), Sdpa> = HashMap::new();
        let mut projection_plans = HashMap::new();
        let split_scratch = split_shapes
            .values()
            .map(|&(m, n, k, _, _)| {
                2 * (u64::from(m) * (u64::from(k) + u64::from(n)) + u64::from(n))
            })
            .max()
            .map(|size| be.alloc(0, size))
            .transpose()?;
        let mut split_plans = HashMap::new();
        let mut pack_bytes = 0;
        for (index, (p, &(counter_only, cursor_bytes))) in
            blob.progs.iter().zip(&regions).enumerate()
        {
            let shortcut_add = shortcut_kernel
                .zip(shortcuts.get(&index))
                .filter(|_| groups.contains_key(&index))
                .map(|(kernel, shape)| {
                    packet_pointwise::ShortcutAdd::new(
                        kernel,
                        shape,
                        std::array::from_fn(|i| tensors[usize::from(shape.handles[i])].base),
                    )
                });
            let channel_norm = channel_norms
                .get(&index)
                .filter(|_| groups.contains_key(&index))
                .and_then(|s| {
                    let kernel = *channel_kernels.get(&s.channels)?;
                    Some(packet_pointwise::ChannelNorm::new(
                        kernel,
                        s,
                        std::array::from_fn(|i| tensors[usize::from(s.handles[i])].base),
                    ))
                });
            let spatial_norm = spatial_kernels
                .zip(spatial_norms.get(&index))
                .filter(|(_, s)| {
                    s.handles
                        .iter()
                        .all(|&h| tensors[usize::from(h)].base % 16 == 0)
                })
                .map(|(kernels, s)| {
                    packet_pointwise::SpatialNorm::new(
                        &be,
                        kernels,
                        s,
                        s.handles.map(|h| tensors[usize::from(h)].base),
                    )
                })
                .transpose()?;
            let rounded_conv = rounded_backend
                .as_ref()
                .zip(rounded_convs.get(&index))
                .and_then(|((dnn, kernels), shape)| {
                    let addresses = shape.handles.map(|h| tensors[usize::from(h)].base);
                    if !addresses.iter().all(|p| p % 16 == 0) {
                        return None;
                    }
                    RoundedConv::new(dnn, *kernels, *shape, addresses, conv_scratch.as_ref())
                        .inspect_err(|e| tracing::warn!(%e,index,"using packet NCHW convolution"))
                        .ok()
                });
            let upsample_conv = conv_backend.as_ref().zip(conv_shapes.get(&index)).and_then(
                |((dnn, kernels), shape)| {
                    let addresses = shape.handles.map(|h| tensors[usize::from(h)].base);
                    let sizes = shape.elements();
                    let distinct = addresses.iter().enumerate().all(|(i, &base)| {
                        addresses[..i].iter().enumerate().all(|(j, &other)| {
                            base + 4 * u64::from(sizes[i]) <= other
                                || other + 4 * u64::from(sizes[j]) <= base
                        })
                    });
                    if !distinct || (shape.fused_bias && !fused_conv_abi) {
                        return None;
                    }
                    UpsampleConv::new(dnn, *kernels, *shape, addresses, conv_scratch.as_ref())
                        .inspect_err(|err| tracing::warn!(%err,index,"using packet convolution"))
                        .ok()
                },
            );
            let sdpa = if let Some((shape, _)) = attention.get(&index) {
                let (dnn, scratch) = sdpa_context.as_ref().unwrap();
                let d = &p.insts[0];
                let [y, q, k, v, ..] = d.t;
                let addresses = [q, k, v, y].map(|h| tensors[usize::from(h)].base);
                let key = (*shape, d.fj[0]);
                let plan = match sdpa_plans.entry(key) {
                    Entry::Vacant(entry) => entry.insert(Sdpa::new(
                        dnn,
                        lt.as_ref().unwrap(),
                        scratch.clone(),
                        addresses,
                        *shape,
                        f32::from_bits(d.fj[0]),
                        narrow_widen,
                        fa3.as_ref(),
                    )?),
                    Entry::Occupied(entry) => entry.into_mut(),
                };
                Some(plan.with_wide(addresses))
            } else {
                None
            };
            let linear = if projections.contains(&index) {
                let (m, n, k) = projection_shape(&p.insts, |h| {
                    blob.tensors.get(usize::from(h)).map(|t| t.bytes)
                })?;
                pack_bytes = pack_bytes.max(u64::from(m) * u64::from(k) * 2);
                let [y, x, w, ..] = p.insts[0].t;
                let projection = match projection_plans.entry((m, n, k)) {
                    Entry::Vacant(entry) => entry.insert(Arc::new(Projection::new(
                        lt.as_ref().unwrap(),
                        m,
                        n,
                        k,
                        narrow_widen,
                    )?)),
                    Entry::Occupied(entry) => entry.into_mut(),
                };
                Some(Linear {
                    plan: Arc::clone(projection),
                    packed_output: None,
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
                .get(&index)
                .map(|&pitched| {
                    if p.n_counter != 1
                        || !packet::dev::full_chain_schedule(
                            p.insts.iter().map(|op| op.blocks),
                            &p.gq_stream,
                            &p.gq_seg_ofs,
                            &p.waits,
                            &p.succs,
                        )
                    {
                        return Err(RuntimeError::Rejected(
                            "incomplete device copy schedule".into(),
                        ));
                    }
                    device_copy(pitched, &p.insts, |handle| {
                        tensors.get(usize::from(handle)).map(|m| (m.base, m.len))
                    })
                })
                .transpose()?;
            let rotary = rotations
                .get(&index)
                .and_then(|shape| rotary_for(shape).map(|kernel| (kernel, shape)))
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
            let round_bf16 =
                vector_casts
                    .zip(round_shapes.get(&index))
                    .and_then(|(kernels, &(h, n))| {
                        let ptr = tensors[usize::from(h)].base;
                        (ptr % 16 == 0).then_some(crate::device::cuda::lt::VectorCast {
                            kernel: kernels[2],
                            src: ptr,
                            dst: ptr,
                            vectors: n / 4,
                        })
                    });
            let split_modulation = split_modulations.get(&index).and_then(|shape| {
                let kernel = if shape.rows == [1, 1] {
                    modulation_kernel
                } else {
                    grouped_modulation_kernel
                }?;
                packet_pointwise::SplitModulation::new(kernel, shape, |h| {
                    tensors[usize::from(h)].base
                })
            });
            let rounded_bias =
                !promoted_biases.contains(&index) && !compiled_qk_biases.contains(&index);
            let row_bias = (if rounded_bias {
                row_bias_kernel
            } else {
                promoted_bias
            })
            .zip(row_biases.get(&index))
            .and_then(|(kernel, &([x, b], count, width))| {
                let value = tensors[usize::from(x)].base;
                let bias = tensors[usize::from(b)].base;
                (value % 16 == 0 && bias % 16 == 0).then_some(packet_pointwise::RowBias {
                    rounded: rounded_bias,
                    kernel,
                    value,
                    bias,
                    count,
                    width,
                })
            });
            let private_intermediates = groups.contains_key(&index);
            let gated_skip =
                gated_skip_kernel
                    .zip(gated_skips.get(&index))
                    .map(|(kernel, shape)| {
                        packet_pointwise::GatedSkip::new(
                            kernel,
                            shape,
                            |h| tensors[usize::from(h)].base,
                            !private_intermediates,
                        )
                    });
            let unbiased_skip = (if promoted_skips.contains(&index) {
                promoted_residual
            } else {
                unbiased_kernel
            })
            .zip(unbiased_skips.get(&index))
            .map(|(kernel, shape)| {
                packet_pointwise::GatedSkip::new(
                    kernel,
                    shape,
                    |h| tensors[usize::from(h)].base,
                    !private_intermediates,
                )
            });
            let swiglu_f32_gate = swiglu_f32_kernel.and_then(|kernel| {
                let (handles, n, width) = packet::dev::split_swiglu_f32_gate_shape(&p.insts)?;
                if p.n_counter != 5
                    || !packet::dev::full_chain_schedule(
                        p.insts.iter().map(|d| d.blocks),
                        &p.gq_stream,
                        &p.gq_seg_ofs,
                        &p.waits,
                        &p.succs,
                    )
                {
                    return None;
                }
                let mut pointers = [0; 5];
                let mut ends = [0; 5];
                for (i, (&h, scale)) in handles.iter().zip([2, 1, 1, 1, 1]).enumerate() {
                    let t = blob.tensors.get(usize::from(h))?;
                    let bytes = u64::from(n) * 4 * scale;
                    if t.bytes < bytes {
                        return None;
                    }
                    let ptr = tensors.get(usize::from(h))?.base;
                    let end = ptr.checked_add(bytes)?;
                    if (0..i).any(|j| ptr < ends[j] && pointers[j] < end) {
                        return None;
                    }
                    pointers[i] = ptr;
                    ends[i] = end;
                }
                packet_pointwise::Swiglu::new(kernel, pointers, n, width)
            });
            let swiglu = swiglu_private
                .filter(|_| private_intermediates)
                .or(swiglu_kernel)
                .zip(swiglu_shapes.get(&index))
                .and_then(|(kernel, (handles, n, width))| {
                    packet_pointwise::Swiglu::new(
                        kernel,
                        handles.map(|h| tensors[usize::from(h)].base),
                        *n,
                        *width,
                    )
                });
            let row_mod = row_mod_shapes.get(&index).and_then(|shape| {
                let kernel = if shape.compact {
                    compact_row_mod.map(|kernels| kernels[usize::from(private_intermediates)])
                } else {
                    row_mod_private
                        .filter(|_| private_intermediates)
                        .or(row_mod_kernel)
                }?;
                packet_pointwise::RowMod::new(kernel, shape, |h| tensors[usize::from(h)].base)
            });
            let round_rms = if weighted_rms.contains(&index) {
                weighted_rms_kernel
            } else {
                round_rms_private
                    .filter(|_| private_intermediates)
                    .or(round_rms_kernel)
            }
            .zip(round_rms_shapes.get(&index))
            .map(|(kernel, shape)| {
                packet_pointwise::RoundRms::new(kernel, shape, |h| tensors[usize::from(h)].base)
            });

            let qkv_norm = if compiled_qk_norms.contains(&index) {
                None
            } else if eager_qkv_norm.contains(&index) {
                eager_kernels.map(|(_, k)| k[usize::from(private_intermediates)])
            } else {
                qkv_private.filter(|_| private_intermediates).or(qkv_kernel)
            }
            .zip(qkv_shapes.get(&index))
            .map(|(kernel, shape)| {
                packet_pointwise::QkvNorm::new(kernel, shape, |h| tensors[usize::from(h)].base)
            });
            let layer_mod = if eager_layer_mod.contains(&index) {
                eager_kernels.map(|(k, _)| k[usize::from(private_intermediates)])
            } else if dense_layer_mod.contains(&index) {
                dense_layer_kernels.map(|k| k[usize::from(private_intermediates)])
            } else {
                layer_mod_private
                    .filter(|_| private_intermediates)
                    .or(layer_mod_kernel)
            }
            .zip(layer_mod_shapes.get(&index))
            .map(|(kernel, shape)| {
                packet_pointwise::LayerMod::new(kernel, shape, |h| tensors[usize::from(h)].base)
            });
            let joined_inputs = sdpa.as_ref().zip(join_kernel).and_then(|(sdpa, kernel)| {
                let previous = programs.get(index.checked_sub(6)?..index)?;
                let mut fragments = [[0; 3]; 6];
                for (fragment, producer) in fragments.iter_mut().zip(previous) {
                    let copy = producer.copy.filter(|c| c.rows == 1)?;
                    *fragment = [copy.src, copy.dst, copy.bytes];
                }
                sdpa.joined_inputs(kernel, fragments)
            });
            let kv_inputs = sdpa
                .as_ref()
                .zip(kv_join_kernel)
                .and_then(|(plan, kernel)| {
                    let &(shape, _) = attention.get(&index)?;
                    let [out, q, k, v, ..] = p.insts[0].t;
                    let wide = [q, k, v, out].map(|h| tensors[usize::from(h)].base);
                    let copy = |offset: usize, pitched| {
                        let producer = blob.progs.get(index.checked_sub(offset)?)?;
                        if producer.n_counter != 1
                            || !packet::dev::full_chain_schedule(
                                producer.insts.iter().map(|op| op.blocks),
                                &producer.gq_stream,
                                &producer.gq_seg_ofs,
                                &producer.waits,
                                &producer.succs,
                            )
                        {
                            return None;
                        }
                        device_copy(pitched, &producer.insts, |h| {
                            tensors.get(usize::from(h)).map(|t| (t.base, t.len))
                        })
                        .ok()
                    };
                    let (prefix, target) = rectangular_kv_sources(
                        shape,
                        wide,
                        [
                            copy(4, true)?,
                            copy(3, false)?,
                            copy(2, true)?,
                            copy(1, false)?,
                        ],
                    )?;
                    plan.kv_inputs(kernel, prefix, target)
                });
            if kv_inputs.is_some() {
                programs[index - 4].kv_join_start = true;
            }
            let patch_conv = patch_shapes
                .get(&index)
                .map(|&(rows, operands)| {
                    let (dnn, _) = sdpa_context.as_ref().unwrap();
                    VisionPatchConv::new(
                        dnn,
                        lt.as_ref().unwrap(),
                        rows,
                        operands.map(|h| tensors[usize::from(h)].base),
                        narrow_widen,
                    )
                })
                .transpose()?;
            let split_bias = if let Some(&(m, n, k, h, parts)) = split_shapes.get(&index) {
                let plan = match split_plans.entry((m, n, k, parts)) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(Arc::new(SplitBiasProjection::new(
                            lt.as_ref().unwrap(),
                            m,
                            n,
                            k,
                            parts,
                            split_scratch.as_ref().unwrap().base,
                            narrow_widen,
                        )?))
                    }
                };
                Some((Arc::clone(plan), h.map(|h| tensors[usize::from(h)].base)))
            } else {
                None
            };
            let language_causal = causal_shapes.get(&index).map(|h| {
                (
                    Arc::clone(causal.as_ref().unwrap()),
                    h.map(|h| tensors[usize::from(h)].base),
                )
            });
            let language_rms = language_kernel.and_then(|kernel| {
                let rms = packet::dev::DevOp::RmsNormF32 as u16;
                let binary = packet::dev::DevOp::BinaryF32 as u16;
                let unary = packet::dev::DevOp::UnaryF32 as u16;
                let none = packet::dev::TENSOR_NONE16;
                let (norm, gain, prior) = match p.insts.as_slice() {
                    [n, g] => (n, g, None),
                    [round, add, n, g]
                        if round.op == unary
                            && round.i == [512, 3584, 18, 0, 0, 0, 0, 0]
                            && round.t[0] == round.t[1]
                            && add.op == binary
                            && add.i == [1, 1, 1835008, 0, 0, 0, 1, 2]
                            && add.t[2] == round.t[0]
                            && n.t[1] == add.t[0] =>
                    {
                        (n, g, Some((add.t[1], round.t[0])))
                    }
                    _ => return None,
                };
                if norm.op != rms
                    || norm.i != [512, 1, 3584, 0, 2, 0, 0, 0]
                    || norm.t[2] != none
                    || gain.op != binary
                    || gain.i != [1, 512, 3584, 2, 0, 0, 1, 2]
                    || gain.t[1] != norm.t[0]
                {
                    return None;
                }
                let addr = |h: u16, length: u64| {
                    tensors
                        .get(usize::from(h))
                        .filter(|t| t.len >= length && t.base % 16 == 0)
                        .map(|t| t.base)
                };
                let span = 512 * 3584 * 4;
                let (residual, rounded) = if let Some((r, p)) = prior {
                    (addr(r, span)?, addr(p, span)?)
                } else {
                    (0, 0)
                };
                Some((
                    kernel,
                    [
                        addr(gain.t[0], span)?,
                        addr(norm.t[0], span)?,
                        addr(norm.t[1], span)?,
                        addr(gain.t[2], 3584 * 4)?,
                        residual,
                        rounded,
                    ],
                    f32::from_bits(norm.fj[0]),
                ))
            });
            let vector_rms = rms_shapes.get(&index).map(|&(m, width, eps, h)| {
                (
                    rms_kernels[&width],
                    h.map(|h| tensors[usize::from(h)].base),
                    m,
                    eps,
                )
            });
            programs.push(Program {
                language_rms,
                language_causal,
                masked_gqa: grouped_shapes.get(&index).map(|h| {
                    (
                        Arc::clone(grouped.as_ref().unwrap()),
                        h.map(|h| tensors[usize::from(h)].base),
                    )
                }),
                patch_conv,
                split_bias,
                vector_rms,
                kv_join_start: false,
                kv_inputs,
                joined_inputs,
                narrow_join_until: None,
                split_output: None,
                projection_output: None,
                direct_qkv: None,
                row_bias,
                split_modulation,
                gated_skip,
                unbiased_skip,
                private_intermediates,
                packed_source: packed_sources.get(&index).copied(),
                pack_swiglu_until: pack_only_kernel
                    .filter(|_| projections.contains(&index))
                    .and_then(|kernel| {
                        swiglu_overwrite_end(
                            blob.progs[index..].iter().map(|p| p.insts.as_slice()),
                            index,
                            &swiglu_shapes,
                            &projections,
                        )
                        .filter(|end| {
                            !groups.contains_key(end) || groups.contains_key(&(index - 1))
                        })
                        .map(|end| (kernel, end))
                    }),
                pack_swiglu: pack_swiglu_kernel
                    .filter(|_| packed_swiglu_consumers.contains(&index)),
                pack_gelu_until: gelu_pack_only_kernel
                    .filter(|_| packed_gelu_consumers.contains(&index))
                    .and_then(|kernel| {
                        gelu_overwrite_end(
                            blob.progs[index..].iter().map(|p| p.insts.as_slice()),
                            index,
                            &gelu_shapes,
                            &projections,
                        )
                        .map(|end| (kernel, end))
                    }),
                pack_gelu: pack_gelu_kernel.filter(|_| packed_gelu_consumers.contains(&index)),
                layer_mod,
                swiglu,
                swiglu_f32_gate,
                row_mod,
                round_bf16,
                round_rms,
                rotary_only_until: None,
                block_output_only: None,
                rms_rotary: (|| {
                    let norm = round_rms_shapes.get(&index)?;
                    let rotary = rotations.get(&(index + 1))?;
                    if rotary.arithmetic != packet_rotary::Arithmetic::Separate
                        || !groups.contains_key(&(index + 1))
                        || norm.handles[3] != rotary.io[1]
                        || rotary.pairs != norm.head_rows.checked_mul(64)?
                    {
                        return None;
                    }
                    let kernel = if weighted_rms.contains(&index)
                        && rotary.heads == 24
                        && norm.head_rows == 4176 * 24
                    {
                        weighted_rms_rotary_kernel?
                    } else if !weighted_rms.contains(&index)
                        && private_intermediates
                        && rotary.heads == 32
                        && norm.head_rows == 4096 * 32
                    {
                        rms_rotary_kernel?
                    } else {
                        return None;
                    };
                    packet_pointwise::RmsRotary::new(kernel, norm, rotary.io, rotary.heads, |h| {
                        tensors[usize::from(h)].base
                    })
                })(),
                qkv_norm,
                joint_residual: joint_residual_kernel
                    .zip(joint_residual_shapes.get(&index))
                    .and_then(|(kernel, (h, n))| {
                        packet_pointwise::JointResidual::new(
                            kernel,
                            h.map(|id| tensors[usize::from(id)].base),
                            *n,
                        )
                    }),
                spatial_softmax: softmax_kernel.zip(softmax_shapes.get(&index)).map(
                    |(kernel, &(h, rows, scale))| packet_pointwise::SpatialSoftmax {
                        kernel,
                        buffers: h.map(|id| tensors[usize::from(id)].base),
                        rows,
                        scale,
                    },
                ),
                bias_gelu,
                rotary,
                copy,
                sdpa,
                shortcut_add,
                channel_norm,
                spatial_norm,
                rounded_conv,
                upsample_conv,
                causal_text_rows: match p.insts.as_slice() {
                    [op] if op.op == packet::dev::DevOp::AttentionF32 as u16
                        && op.i == [1, op.i[1], op.i[1], 32, 128, 0, 1, 0]
                        && op.t[4..] == [packet::dev::TENSOR_NONE16; 4] =>
                    {
                        Some(op.i[1])
                    }
                    _ => None,
                },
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
        if let Some([_, kernel]) = dense_layer_kernels.filter(|_| scoped_slots.is_empty()) {
            for &index in &dense_layer_mod {
                let shape = &layer_mod_shapes[&index];
                if shape.rows != 4176 || programs[index].private_intermediates {
                    continue;
                }
                let scratch = [shape.handles[1], shape.handles[5]];
                let following = blob.progs[index + 1..].iter().map(|p| p.insts.as_slice());
                let Some((end, _)) = next_scratch_program(following, index, &scratch) else {
                    continue;
                };
                if dense_layer_mod.contains(&end) {
                    let later = &layer_mod_shapes[&end];
                    if [later.handles[1], later.handles[5]] == scratch && later.rows == shape.rows {
                        programs[index].block_output_only = Some((kernel, end));
                    }
                }
            }
        }
        if joint_residual_kernel.is_some()
            && scoped_slots.is_empty()
            && be.module_global_u32(&module, "plow_joint_residual_only_abi")? == Some(1)
        {
            let kernel = be.get_function(&module, "plow_joint_residual_only_v1")?;
            for (&index, &(h, count)) in &joint_residual_shapes {
                if count != 4176 * 3072 || programs[index].joint_residual.is_none() {
                    continue;
                }
                let scratch = [h[0], h[4], h[5]];
                let following = blob.progs[index + 1..].iter().map(|p| p.insts.as_slice());
                let Some((i, projection)) = next_scratch_access(following, index, &scratch) else {
                    continue;
                };
                let Some(&(later, n)) = joint_residual_shapes.get(&(i + 1)) else {
                    continue;
                };
                if projections.contains(&i)
                    && projection.t[0] == h[0]
                    && !projection.t[1..].iter().any(|x| scratch.contains(x))
                    && projection.i[0].checked_mul(projection.i[1]) == Some(count)
                    && n == count
                    && [later[0], later[4], later[5]] == scratch
                {
                    programs[index].block_output_only = Some((kernel, i + 1));
                }
            }
        }
        if weighted_rms_rotary_kernel.is_some()
            && scoped_slots.is_empty()
            && be.module_global_u32(&module, "plow_weighted_rotary_only_abi")? == Some(1)
        {
            let kernel = be.get_function(&module, "plow_weighted_rotary_only_v1")?;
            for &index in &weighted_rms {
                if programs[index].rms_rotary.is_none() {
                    continue;
                }
                let norm = &round_rms_shapes[&index];
                let end = weighted_rotary_overwrite(
                    blob.progs[index + 2..].iter().map(|p| p.insts.as_slice()),
                    index + 1,
                    norm,
                    &projections,
                    |i| weighted_rms.contains(&i).then(|| &round_rms_shapes[&i]),
                );
                programs[index].rotary_only_until = end.map(|end| (kernel, end));
            }
        }
        if weighted_rms_rotary_kernel.is_some()
            && scoped_slots.is_empty()
            && be.module_global_u32(&module, "plow_direct_qkv_bf16_abi")? == Some(1)
        {
            let rotations = [
                be.get_function(&module, "plow_weighted_rotary_pack_v1")?,
                be.get_function(&module, "plow_weighted_rotary_only_pack_v1")?,
            ];
            let value_kernel = be.get_function(&module, "plow_round_pack_bf16_v1")?;
            for &i in attention.keys() {
                let plan = (|| {
                    let start = i.checked_sub(7)?;
                    let [q, _, k_proj, k, _, v_proj, v, attn] = programs.get(start..=i)? else {
                        return None;
                    };
                    if !weighted_rms.contains(&start) || !weighted_rms.contains(&(start + 3)) {
                        return None;
                    }
                    k_proj.linear.as_ref()?;
                    v_proj.linear.as_ref()?;
                    let value = v.round_bf16?;
                    let outputs = [
                        q.rms_rotary.as_ref()?.output(),
                        k.rms_rotary.as_ref()?.output(),
                    ];
                    // A later projection may reuse the same wide buffer before attention reads it.
                    for ((base, rows), first) in outputs.into_iter().zip([start + 2, start + 5]) {
                        let end = base.checked_add(u64::from(rows) * 128 * 4)?;
                        for inst in blob.progs[first..i].iter().flat_map(|p| &p.insts) {
                            for &handle in &inst.t {
                                if handle != packet::dev::TENSOR_NONE16 {
                                    let mem = tensors.get(usize::from(handle))?;
                                    if mem.base < end && base < mem.base.checked_add(mem.len)? {
                                        return None;
                                    }
                                }
                            }
                        }
                    }
                    let narrow = attn.sdpa.as_ref()?.direct_inputs(outputs, value)?;
                    Some(DirectQkv {
                        rotations,
                        narrow,
                        value: VectorCast {
                            kernel: value_kernel,
                            dst: narrow[2],
                            ..value
                        },
                    })
                })();
                programs[i].direct_qkv = plan;
            }
        }
        if join_kernel.is_some()
            && scoped_slots.is_empty()
            && be.module_global_u32(&module, "plow_sdpa_join_narrow_abi")? == Some(1)
        {
            let kernel = be.get_function(&module, "plow_sdpa_join_narrow_v1")?;
            for &i in attention.keys() {
                if programs[i].joined_inputs.is_none() {
                    continue;
                }
                let next = join_overwrite_end(
                    &blob.progs[i].insts[0],
                    i,
                    blob.progs[i + 1..].iter().map(|p| p.insts.as_slice()),
                    |end| {
                        programs
                            .get(end)?
                            .joined_inputs
                            .as_ref()
                            .map(|_| &blob.progs[end].insts[0])
                    },
                );
                programs[i].narrow_join_until = next.map(|end| (kernel, end));
            }
        }
        if join_kernel.is_some()
            && be.module_global_u32(&module, "plow_sdpa_split_bf16_abi")? == Some(1)
        {
            let kernel = be.get_function(&module, "plow_sdpa_split_bf16_v1")?;
            for &i in attention.keys() {
                let plan = (|| {
                    let [attention, round, text, image, projection] = programs.get(i..=i + 4)?
                    else {
                        return None;
                    };
                    attention.joined_inputs.as_ref()?;
                    let text = text.copy.filter(|c| c.rows == 1)?;
                    let image = image.copy.filter(|c| c.rows == 1)?;
                    let linear = projection.linear.as_ref()?;
                    let [m, _, k, ..] = blob.progs[i + 4].insts[0].i;
                    if linear.x != image.dst || u64::from(m) * u64::from(k) * 4 != image.bytes {
                        return None;
                    }
                    attention.sdpa.as_ref()?.split_output(
                        kernel,
                        round.round_bf16?,
                        [text, image].map(|c| [c.src, c.dst, c.bytes]),
                    )
                })();
                programs[i].split_output = plan;
            }
        }
        if !attention.is_empty()
            && be.module_global_u32(&module, "plow_sdpa_projection_abi")? == Some(1)
        {
            let kernel = be.get_function(&module, "plow_sdpa_projection_output_v1")?;
            for &i in attention.keys() {
                let plan = (|| {
                    let [stage, round, projection] = programs.get(i..=i + 2)? else {
                        return None;
                    };
                    let linear = projection.linear.as_ref()?;
                    let [m, _, k, ..] = blob.progs[i + 2].insts[0].i;
                    let vectors = stage.sdpa.as_ref()?.projection_vectors(
                        round.round_bf16?,
                        linear.x,
                        u64::from(m) * u64::from(k),
                    )?;
                    Some((kernel, vectors))
                })();
                programs[i].projection_output = plan;
            }
        }
        let flow_input = asset
            .and_then(|a| a.pipelines().iter().find(|p| p.name == "image.denoiser"))
            .and_then(|p| p.tensors.get("hidden_states"))
            .and_then(|t| blob.tensors.iter().position(|b| b.name == t.name))
            .and_then(|index| u16::try_from(index).ok())
            .filter(|&handle| {
                scoped_slots.is_empty()
                    && read_only_flow_input(blob.progs.iter().flat_map(|p| p.insts.iter()), handle)
            });
        let flow_euler = match flow_input {
            Some(handle) if be.module_global_u32(&module, "plow_flow_euler_abi")? == Some(1) => {
                Some((
                    be.get_function(&module, "plow_flow_euler_v1")?,
                    usize::from(handle),
                ))
            }
            _ => None,
        };
        // The init copies and memsets ran on the legacy stream, which the non-blocking packet
        // stream does not wait for.
        be.synchronize()?;
        let events = (be.event_create(true)?, be.event_create(true)?);
        tracing::info!(packet = %path.display(), programs = programs.len(), tensors = tensors.len(), grid = blob.n_cu, smem, "cuda packet runtime loaded");
        // The BF16 epilogue must round the same FP32 accumulator as the public projection.
        if pack_only_kernel.is_some()
            && be.module_global_u32(&module, "plow_swiglu_bf16_input_abi")? == Some(1)
            && be.device_name() == "NVIDIA H100 80GB HBM3"
            && crate::device::cuda::lt::library().is_ok_and(|(_, version)| version == 130101)
        {
            let kernel = be.get_function(&module, "plow_swiglu_bf16_input_pack_v1")?;
            let mut expansion_plans = HashMap::new();
            for (&split, &(handles, count, width)) in &swiglu_shapes {
                let Some(index) = split.checked_sub(1) else {
                    continue;
                };
                if programs
                    .get(split + 1)
                    .is_none_or(|p| p.pack_swiglu_until.is_none())
                {
                    continue;
                }
                let Some(linear) = &mut programs[index].linear else {
                    continue;
                };
                let inst = &blob.progs[index].insts[0];
                let [m, n, k, ..] = inst.i;
                if width.checked_mul(2) != Some(n)
                    || m.checked_mul(width) != Some(count)
                    || inst.t[0] != handles[0]
                    || handles.contains(&inst.t[1])
                    || handles.contains(&inst.t[2])
                    || !linear.plan.supports_swiglu_bf16_output()
                {
                    continue;
                }
                let plan = expansion_plans.entry((m, n, k)).or_insert_with(|| {
                    linear
                        .plan
                        .swiglu_bf16_output_plan()
                        .inspect_err(|err| tracing::warn!(%err, "using FP32 SwiGLU expansion"))
                        .ok()
                        .flatten()
                        .map(Arc::new)
                });
                linear.packed_output = plan.as_ref().map(|p| (p.clone(), kernel));
            }
        }
        let packed = (pack_bytes > 0)
            .then(|| be.alloc(0, pack_bytes))
            .transpose()?;
        // Optional fast paths use the initializer bytes that were actually uploaded. Streamed
        // packets retain tensor ranges but do not retain a host-side initializer arena.
        promoted_layer_mod.retain(|_, shape| unit_scalars.contains(&usize::from(shape.handles[3])));
        let edit_rows = edit_row_trial::EditRows::load(
            asset,
            dir,
            &be,
            &stream,
            lt.as_ref(),
            blob,
            &programs,
            scoped_slots.is_empty().then_some(tensors.as_slice()),
            &promoted_layer_mod,
            &rotations,
        )?;
        Ok(CudaPacketRuntime {
            edit_rows,
            be,
            stream,
            events,
            module,
            _split_scratch: split_scratch,
            function,
            flow_euler,
            grid: blob.n_cu,
            smem,
            names: blob.tensors.iter().map(|t| t.name.clone()).collect(),
            tensors,
            shared_weights,
            zero_initialized,
            _scoped_slots: scoped_slots,
            _table: table,
            _counters: counter_slab,
            programs,
            graphs: Default::default(),
            padding: AttentionPadding {
                fa3_bucket: fa3.as_ref().map(|_| 8406),
                ..Default::default()
            },
            cached_prefixes: Vec::new(),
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

    pub(crate) fn flow_euler_step(
        &self,
        latent: PacketTensor,
        prediction: PacketTensor,
        mut delta: f32,
    ) -> Result<bool> {
        let Some((kernel, handle)) = self.flow_euler else {
            return Ok(false);
        };
        if latent.handle != handle || prediction.handle == handle || !self.fused_programs_enabled()
        {
            return Ok(false);
        }
        self.check_scratch_access(latent)?;
        self.check_scratch_access(prediction)?;
        let (x, p) = (self.mem(latent)?, self.mem(prediction)?);
        check_transfer(latent, handle, x.len as usize, latent.bytes)?;
        check_transfer(prediction, prediction.handle, p.len as usize, latent.bytes)?;
        let mut count = u32::try_from(latent.bytes / 4)
            .ok()
            .filter(|&n| n != 0 && latent.bytes % 4 == 0)
            .ok_or_else(|| RuntimeError::Rejected("invalid flow latent size".into()))?;
        let (mut x, mut p) = (x.base, p.base);
        self.be.launch_kernel(
            kernel,
            count.div_ceil(256),
            256,
            0,
            &mut [
                std::ptr::from_mut(&mut x).cast(),
                std::ptr::from_mut(&mut p).cast(),
                std::ptr::from_mut(&mut delta).cast(),
                std::ptr::from_mut(&mut count).cast(),
            ],
            Some(&self.stream),
        )?;
        Ok(true)
    }

    pub fn uses_sdpa_projection(&self, sequence: &[usize], pos: usize) -> bool {
        let Some(&[stage, round, projection]) =
            sequence.get(pos..).and_then(|tail| tail.first_chunk::<3>())
        else {
            return false;
        };
        self.fused_programs_enabled()
            && self.padding.active == 0
            && self.edit_rows.is_none()
            && stage.checked_add(1) == Some(round)
            && round.checked_add(1) == Some(projection)
            && self
                .programs
                .get(stage)
                .is_some_and(|p| p.projection_output.is_some())
            && !self.uses_joined_sdpa(sequence, pos)
    }

    pub fn uses_joined_sdpa(&self, sequence: &[usize], pos: usize) -> bool {
        let Some(window) = pos
            .checked_sub(6)
            .and_then(|start| sequence.get(start..=pos))
        else {
            return false;
        };
        self.fused_programs_enabled()
            && self
                .programs
                .get(window[6])
                .is_some_and(|p| p.joined_inputs.is_some())
            && window
                .windows(2)
                .all(|pair| pair[0].checked_add(1) == Some(pair[1]))
    }

    fn narrow_join_kernel(&self, sequence: &[usize], pos: usize) -> Option<KernelFn> {
        let stage = *sequence.get(pos)?;
        let (kernel, end) = self.programs.get(stage)?.narrow_join_until?;
        let window = sequence.get(pos..)?.get(..=end.checked_sub(stage)?)?;
        window.iter().copied().eq(stage..=end).then_some(kernel)
    }

    pub fn uses_narrow_join(&self, sequence: &[usize], pos: usize) -> bool {
        self.uses_joined_sdpa(sequence, pos) && self.narrow_join_kernel(sequence, pos).is_some()
    }

    pub fn uses_kv_joined_sdpa(&self, sequence: &[usize], pos: usize) -> bool {
        let Some(window) = pos
            .checked_sub(4)
            .and_then(|start| sequence.get(start..=pos))
        else {
            return false;
        };
        self.fused_programs_enabled()
            && self.programs.get(window[4]).is_some_and(|p| {
                p.kv_inputs.is_some() && p.sdpa.as_ref().is_some_and(Sdpa::can_join_kv)
            })
            && window.windows(2).all(|p| p[0].checked_add(1) == Some(p[1]))
    }

    pub fn can_join_active_rows(&self, index: usize, active: u32) -> bool {
        self.programs
            .get(index)
            .and_then(|p| p.sdpa.as_ref())
            .is_some_and(|plan| plan.can_join_active_rows(active))
    }

    pub fn uses_split_sdpa(&self, sequence: &[usize], pos: usize) -> bool {
        let Some(window) = pos.checked_add(4).and_then(|end| sequence.get(pos..=end)) else {
            return false;
        };
        self.uses_joined_sdpa(sequence, pos)
            && self.programs[window[0]].split_output.is_some()
            && window
                .windows(2)
                .all(|pair| pair[0].checked_add(1) == Some(pair[1]))
    }

    pub fn uses_d2d_copy(&self, program: usize) -> bool {
        !self.capped_at_zero.get() && self.programs.get(program).is_some_and(|p| p.copy.is_some())
    }

    pub fn uses_swiglu_packed_input(&self, sequence: &[usize], pos: usize) -> bool {
        self.packed_swiglu_launch(sequence, pos).is_some()
    }

    fn packed_swiglu_launch(&self, sequence: &[usize], pos: usize) -> Option<(KernelFn, u64)> {
        let [src, dst] = sequence.get(pos.checked_sub(1)?..=pos)? else {
            return None;
        };
        let s = self.programs.get(*src)?;
        let d = self.programs.get(*dst)?;
        if src.checked_add(1)? != *dst
            || !self.fused_programs_enabled()
            || s.swiglu.is_none()
            || d.linear.is_none()
        {
            return None;
        }
        let kernel = self
            .packed_only_swiglu_kernel(sequence, pos)
            .or_else(|| d.pack_swiglu.filter(|_| s.private_intermediates))?;
        Some((kernel, self.packed.as_ref()?.base))
    }

    fn packed_only_swiglu_kernel(&self, sequence: &[usize], pos: usize) -> Option<KernelFn> {
        let dst = *sequence.get(pos)?;
        let (kernel, end) = self.programs.get(dst)?.pack_swiglu_until?;
        reaches_activation_overwrite(&sequence[pos..], end).then_some(kernel)
    }

    pub fn uses_bf16_swiglu_expansion(&self, sequence: &[usize], pos: usize) -> bool {
        let Some(&[producer, split, _]) = sequence.get(pos..).and_then(|s| s.first_chunk::<3>())
        else {
            return false;
        };
        producer.checked_add(1) == Some(split)
            && self
                .programs
                .get(producer)
                .and_then(|p| p.linear.as_ref())
                .is_some_and(|l| l.packed_output.is_some())
            && self.uses_packed_only_swiglu(sequence, pos + 2)
            && !pos
                .checked_sub(2)
                .is_some_and(|p| self.uses_sdpa_projection(sequence, p))
            && !pos
                .checked_sub(4)
                .is_some_and(|p| self.uses_split_sdpa(sequence, p))
    }

    pub fn uses_packed_only_swiglu(&self, sequence: &[usize], pos: usize) -> bool {
        self.uses_swiglu_packed_input(sequence, pos)
            && self.packed_only_swiglu_kernel(sequence, pos).is_some()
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
        let kernel = self
            .packed_only_gelu_kernel(sequence, pos)
            .or(consumer.pack_gelu)?;
        Some((kernel, self.packed.as_ref()?.base))
    }

    fn packed_only_gelu_kernel(&self, sequence: &[usize], pos: usize) -> Option<KernelFn> {
        let (kernel, end) = self.programs.get(*sequence.get(pos)?)?.pack_gelu_until?;
        reaches_activation_overwrite(&sequence[pos..], end).then_some(kernel)
    }

    pub fn uses_packed_only_gelu(&self, sequence: &[usize], pos: usize) -> bool {
        self.uses_gelu_packed_input(sequence, pos)
            && self.packed_only_gelu_kernel(sequence, pos).is_some()
    }

    pub fn elides_intermediates(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.private_intermediates && p.rotary.is_none())
    }

    pub fn reuses_projection_input(&self, sequence: &[usize], pos: usize) -> bool {
        let Some((&dst, target)) = sequence
            .get(pos)
            .and_then(|dst| self.programs.get(*dst).map(|p| (dst, p)))
        else {
            return false;
        };
        let Some(src) = target.packed_source else {
            return false;
        };
        let Some(start) = pos.checked_sub(dst - src) else {
            return false;
        };
        self.fused_programs_enabled()
            && target.linear.is_some()
            && self.programs[src].linear.is_some()
            && sequence[start..=pos].iter().copied().eq(src..=dst)
    }

    pub fn uses_vision_patch_conv(&self, program: usize) -> bool {
        !self.instruction_capped.get()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.patch_conv.is_some())
    }

    pub fn uses_split_bias_projection(&self, program: usize) -> bool {
        !self.instruction_capped.get()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.split_bias.is_some())
    }

    pub fn uses_language_rms(&self, program: usize) -> bool {
        !self.instruction_capped.get()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.language_rms.is_some())
    }

    pub fn uses_causal_sdpa(&self, program: usize) -> bool {
        !self.instruction_capped.get()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.language_causal.is_some())
    }

    pub fn uses_masked_gqa(&self, program: usize) -> bool {
        !self.instruction_capped.get()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.masked_gqa.is_some())
    }

    pub fn uses_vector_rms(&self, program: usize) -> bool {
        !self.instruction_capped.get()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.vector_rms.is_some())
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
        if self
            .edit_rows
            .as_ref()
            .is_some_and(|rows| !rows.observe(handle))
        {
            return false;
        }
        if !self.private_temporaries.contains(&handle) {
            return true;
        }
        let access = self.scratch_access.get().requested();
        self.scratch_access.set(access);
        access != packet_rotary::ScratchAccess::Elided
    }

    fn check_scratch_access(&self, tensor: PacketTensor) -> Result<()> {
        if self.shared_weights.contains_key(&tensor.handle) {
            return Err(RuntimeError::Rejected("private paired weight".into()));
        }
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

    pub fn uses_swiglu_f32_gate(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.swiglu_f32_gate.is_some())
    }

    fn following_row_bias(
        &self,
        sequence: &[usize],
        pos: usize,
    ) -> Option<&packet_pointwise::RowBias> {
        let next = *sequence.get(pos + 1)?;
        if next != sequence[pos] + 1 || !self.fused_programs_enabled() {
            return None;
        }
        self.programs.get(next)?.row_bias.as_ref()
    }

    pub fn uses_row_bias(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.row_bias.is_some())
    }
    pub fn uses_split_modulation(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.split_modulation.is_some())
    }
    pub fn uses_gated_skip(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.gated_skip.is_some())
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

    pub fn uses_round_bf16(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.round_bf16.is_some())
    }

    fn direct_qkv_at(&self, sequence: &[usize], attention: usize) -> Option<&DirectQkv> {
        let index = *sequence.get(attention)?;
        let plan = self.programs.get(index)?.direct_qkv.as_ref()?;
        let path = sequence.get(attention.checked_sub(7)?..=attention)?;
        (self.fused_programs_enabled() && path.iter().copied().eq(index.checked_sub(7)?..=index))
            .then_some(plan)
    }

    pub fn uses_direct_qkv(&self, sequence: &[usize], pos: usize) -> bool {
        self.direct_qkv_at(sequence, pos).is_some()
    }

    pub fn uses_rms_rotary(&self, programs: &[usize], pos: usize) -> bool {
        let Some(&[norm, rotary]) = programs.get(pos..).and_then(|s| s.first_chunk::<2>()) else {
            return false;
        };
        norm.checked_add(1) == Some(rotary)
            && self.fused_programs_enabled()
            && self
                .programs
                .get(norm)
                .is_some_and(|program| program.rms_rotary.is_some())
    }

    fn rotary_only_kernel(&self, programs: &[usize], pos: usize) -> Option<KernelFn> {
        let index = *programs.get(pos)?;
        let (kernel, end) = self.programs.get(index)?.rotary_only_until?;
        Self::whole_range(programs, pos, index, end).then_some(kernel)
    }

    fn whole_range(programs: &[usize], pos: usize, index: usize, end: usize) -> bool {
        end.checked_sub(index)
            .and_then(|span| pos.checked_add(span))
            .and_then(|last| programs.get(pos..=last))
            .is_some_and(|path| path.iter().copied().eq(index..=end))
    }

    fn block_output_kernel(&self, programs: &[usize], pos: usize) -> Option<KernelFn> {
        let index = *programs.get(pos)?;
        let (kernel, end) = self.programs.get(index)?.block_output_only?;
        Self::whole_range(programs, pos, index, end).then_some(kernel)
    }

    pub fn uses_block_output_only(&self, programs: &[usize], pos: usize) -> bool {
        self.fused_programs_enabled() && self.block_output_kernel(programs, pos).is_some()
    }

    pub fn uses_rotary_only(&self, programs: &[usize], pos: usize) -> bool {
        self.uses_rms_rotary(programs, pos) && self.rotary_only_kernel(programs, pos).is_some()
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

    pub fn uses_joint_residual(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.joint_residual.is_some())
    }

    pub fn uses_spatial_softmax(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.spatial_softmax.is_some())
    }

    pub fn uses_shortcut_add(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.shortcut_add.is_some())
    }

    pub fn uses_channel_norm(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.channel_norm.is_some())
    }

    pub fn uses_spatial_norm(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.spatial_norm.is_some())
    }

    pub fn uses_rounded_conv(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.rounded_conv.is_some())
    }

    pub fn uses_upsample_conv(&self, program: usize) -> bool {
        self.fused_programs_enabled()
            && self
                .programs
                .get(program)
                .is_some_and(|p| p.upsample_conv.is_some())
    }

    pub fn uses_bf16_sdpa(&self, program: usize) -> bool {
        !self.capped_at_zero.get() && self.programs.get(program).is_some_and(|p| p.sdpa.is_some())
    }

    pub fn backend(&self) -> &Arc<CudaBackend> {
        &self.be
    }

    /// Device address of a tensor, for device-to-device handoff to another engine on the same GPU.
    pub fn device_ptr(&self, tensor: PacketTensor) -> Option<u64> {
        if self.shared_weights.contains_key(&tensor.handle) || !self.observe_scratch(tensor.handle)
        {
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
        let complete_forward =
            consecutive && programs.len() == self.programs.len() && programs.first() == Some(&0);
        let mut join_end = 0;
        let mut image_join = None;
        let mut prepared_qkv = None;
        for (pos, &program) in programs.iter().enumerate() {
            if pos < join_end {
                continue;
            }
            let p = &self.programs[program];
            if !self.instruction_capped.get() {
                if let Some(rows) = &self.edit_rows {
                    if rows.adaptive(
                        &self.be,
                        &self.stream,
                        program,
                        complete_forward && self.fused_programs_enabled(),
                        &mut prepared_qkv,
                    )? {
                        continue;
                    }
                }
                if let Some(plan) = &p.patch_conv {
                    plan.run(&self.stream)?;
                    continue;
                }
                if let Some((plan, args)) = &p.split_bias {
                    plan.run(*args, &self.stream)?;
                    continue;
                }
                if let Some((
                    kernel,
                    [mut y, mut norm, mut x, mut gain, mut residual, mut projected],
                    mut eps,
                )) = p.language_rms
                {
                    let mut rows = 512u32;
                    self.be.launch_kernel(
                        kernel,
                        rows.div_ceil(4),
                        128,
                        0,
                        &mut [
                            std::ptr::from_mut(&mut y).cast(),
                            std::ptr::from_mut(&mut norm).cast(),
                            std::ptr::from_mut(&mut x).cast(),
                            std::ptr::from_mut(&mut gain).cast(),
                            std::ptr::from_mut(&mut residual).cast(),
                            std::ptr::from_mut(&mut projected).cast(),
                            std::ptr::from_mut(&mut rows).cast(),
                            std::ptr::from_mut(&mut eps).cast(),
                        ],
                        Some(&self.stream),
                    )?;
                    continue;
                }
                if let Some((plan, args)) = &p.masked_gqa {
                    plan.run_masked(*args, &self.stream)?;
                    continue;
                }
                if let Some((plan, args)) = &p.language_causal {
                    plan.run(*args, &self.stream)?;
                    continue;
                }
                if let Some((kernel, [mut y, mut x], mut rows, mut eps)) = p.vector_rms {
                    self.be.launch_kernel(
                        kernel,
                        rows.div_ceil(4),
                        128,
                        0,
                        &mut [
                            std::ptr::from_mut(&mut y).cast(),
                            std::ptr::from_mut(&mut x).cast(),
                            std::ptr::from_mut(&mut rows).cast(),
                            std::ptr::from_mut(&mut eps).cast(),
                        ],
                        Some(&self.stream),
                    )?;
                    continue;
                }
            }
            if let Some(pair) = &p.rms_rotary {
                if self.uses_rms_rotary(programs, pos) {
                    let only = self.rotary_only_kernel(programs, pos);
                    let direct = self
                        .direct_qkv_at(programs, pos + 7)
                        .map(|plan| (plan, 0))
                        .or_else(|| self.direct_qkv_at(programs, pos + 4).map(|plan| (plan, 1)));
                    let kernel = direct
                        .map(|(plan, _)| plan.rotations[usize::from(only.is_some())])
                        .or(only);
                    pair.run(
                        &self.be,
                        &self.stream,
                        kernel,
                        direct.map(|(plan, slot)| plan.narrow[slot]),
                    )?;
                    self.scratch_access
                        .set(packet_rotary::ScratchAccess::Elided);
                    join_end = pos + 2;
                    continue;
                }
            }
            if p.kv_join_start && self.uses_kv_joined_sdpa(programs, pos + 4) {
                join_end = pos + 4;
                continue;
            }
            if p.copy.is_some() && self.uses_joined_sdpa(programs, pos + 6) {
                let at = programs[pos + 6];
                let attention = &self.programs[at];
                let sdpa = attention.sdpa.as_ref().unwrap();
                let join = attention.joined_inputs.as_ref().unwrap();
                let output = self.uses_split_sdpa(programs, pos + 6).then(|| {
                    let split = attention.split_output.as_ref().unwrap();
                    let packing = self
                        .edit_rows
                        .as_ref()
                        .filter(|_| sdpa.supports_edit_context(join, split))
                        .and_then(|r| r.context_packing(at, complete_forward))
                        .unwrap_or_else(|| SplitPacking::Bf16(self.packed.as_ref().unwrap().base));
                    (split, packing)
                });
                sdpa.run_joined(
                    join,
                    self.narrow_join_kernel(programs, pos + 6),
                    image_join
                        .take_if(|(dst, _)| *dst == programs[pos + 6])
                        .map(|(_, plan)| plan),
                    output,
                    &self.stream,
                )?;
                join_end = pos + 7;
                if let Some((_, packing)) = output {
                    let input = match packing {
                        SplitPacking::Bf16(packed) => ProjectionInput::Bf16(packed),
                        SplitPacking::RowE4m3 { .. } => ProjectionInput::Prepared,
                    };
                    let linear = self.programs[programs[pos + 10]].linear.as_ref().unwrap();
                    let selected = match &self.edit_rows {
                        Some(rows) => rows.run(
                            &self.be,
                            &self.stream,
                            programs,
                            pos + 10,
                            linear,
                            &input,
                            self.following_row_bias(programs, pos + 10),
                        )?,
                        None => 0,
                    };
                    if selected == 0 {
                        let SplitPacking::Bf16(packed) = packing else {
                            return Err(RuntimeError::Rejected(
                                "missing prepared Edit context projection".into(),
                            ));
                        };
                        linear
                            .plan
                            .run_packed(packed, linear.w, linear.y, &self.stream)?;
                    }
                    join_end = pos + 10 + selected.max(1);
                }
                continue;
            }
            if !consecutive {
                self.be
                    .memset_d8_async(p.counters, 0, p.counter_bytes, &self.stream)?;
            }
            if let Some(copy) = p.copy {
                if !self.capped_at_zero.get() {
                    if copy.rows == 1 {
                        self.be
                            .memcpy_dtod_async(copy.dst, copy.src, copy.bytes, &self.stream)?;
                    } else {
                        self.be.memcpy_dtod_pitched_async(
                            (copy.dst, copy.dst_pitch),
                            (copy.src, copy.src_pitch),
                            copy.bytes,
                            copy.rows,
                            &self.stream,
                        )?;
                    }
                    continue;
                }
            }
            if let (Some(linear), Some(packed)) = (&p.linear, &self.packed) {
                if let Some(rows) = &self.edit_rows {
                    let input = if prepared_qkv.take_if(|p| *p == program).is_some() {
                        ProjectionInput::Prepared
                    } else if self.uses_gelu_packed_input(programs, pos) {
                        ProjectionInput::Bf16(packed.base)
                    } else {
                        ProjectionInput::Wide(linear.x)
                    };
                    if complete_forward
                        && self.fused_programs_enabled()
                        && self
                            .programs
                            .get(program + 22)
                            .and_then(|p| p.sdpa.as_ref())
                            .is_some_and(|s| s.image_rows_fit(8192))
                        && self.uses_joined_sdpa(programs, pos + 22)
                    {
                        if let Some(plan) =
                            rows.start_image_join(&self.be, &self.stream, program, &input)?
                        {
                            image_join = Some((program + 22, plan));
                            join_end = pos + 8;
                            continue;
                        }
                    }
                    let consumed = rows.run_mlp(
                        &self.be,
                        &self.stream,
                        programs,
                        pos,
                        &self.programs,
                        &input,
                        complete_forward && self.fused_programs_enabled(),
                        self.fused_programs_enabled(),
                    )?;
                    if consumed != 0 {
                        if consumed == 4 && self.programs[programs[pos + 3]].private_intermediates {
                            self.scratch_access
                                .set(packet_rotary::ScratchAccess::Elided);
                        }
                        join_end = pos + consumed;
                        continue;
                    }
                    let bias = self.following_row_bias(programs, pos);
                    let consumed =
                        rows.run(&self.be, &self.stream, programs, pos, linear, &input, bias)?;
                    if consumed != 0 {
                        join_end = pos + consumed;
                        continue;
                    }
                }
                let packed_input = self.reuses_projection_input(programs, pos)
                    || self.uses_gelu_packed_input(programs, pos)
                    || self.uses_swiglu_packed_input(programs, pos);
                if self.uses_bf16_swiglu_expansion(programs, pos) {
                    let (plan, kernel) = linear.packed_output.as_ref().unwrap();
                    if !packed_input {
                        linear
                            .plan
                            .pack_input(linear.x, packed.base, &self.stream)?;
                    }
                    plan.run(packed.base, linear.w, linear.y, &self.stream)?;
                    let split = &self.programs[programs[pos + 1]];
                    if split.private_intermediates {
                        self.scratch_access
                            .set(packet_rotary::ScratchAccess::Elided);
                    }
                    split.swiglu.as_ref().unwrap().launch(
                        &self.be,
                        &self.stream,
                        *kernel,
                        Some(packed.base),
                    )?;
                    join_end = pos + 2;
                    continue;
                }
                if packed_input {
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
            if let Some(swiglu) = &p.swiglu_f32_gate {
                if self.fused_programs_enabled() {
                    swiglu.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(swiglu) = &p.swiglu {
                if self.fused_programs_enabled() {
                    if let Some((kernel, packed)) = self.packed_swiglu_launch(programs, pos + 1) {
                        swiglu.launch(&self.be, &self.stream, kernel, Some(packed))?;
                    } else {
                        swiglu.run(&self.be, &self.stream)?;
                    }
                    continue;
                }
            }
            if let Some(bias) = &p.row_bias {
                if self.fused_programs_enabled() {
                    bias.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(split) = &p.split_modulation {
                if self.fused_programs_enabled() {
                    split.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(skip) = &p.gated_skip {
                if self.fused_programs_enabled() {
                    if let Some(image) = &p.unbiased_skip {
                        let fused = if complete_forward {
                            match self
                                .edit_rows
                                .as_ref()
                                .and_then(|rows| rows.adaptive.as_ref())
                            {
                                Some(adaptive) => adaptive.run_residual(
                                    &self.be,
                                    &self.stream,
                                    program + 1,
                                    &mut prepared_qkv,
                                )?,
                                None => false,
                            }
                        } else {
                            false
                        };
                        if fused {
                            join_end = pos + 2;
                        } else {
                            image.run(&self.be, &self.stream)?;
                        }
                    }
                    skip.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(norm) = &p.layer_mod {
                if self.fused_programs_enabled() {
                    norm.run(
                        &self.be,
                        &self.stream,
                        self.block_output_kernel(programs, pos),
                    )?;
                    continue;
                }
            }
            if let Some(shortcut) = &p.shortcut_add {
                if self.fused_programs_enabled() {
                    shortcut.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(norm) = &p.channel_norm {
                if self.fused_programs_enabled() {
                    norm.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(norm) = &p.spatial_norm {
                if self.fused_programs_enabled() {
                    norm.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(conv) = &p.rounded_conv {
                if self.fused_programs_enabled() {
                    conv.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(conv) = &p.upsample_conv {
                if self.fused_programs_enabled() {
                    conv.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(row_mod) = &p.row_mod {
                if self.fused_programs_enabled() {
                    row_mod.run(&self.be, &self.stream)?;
                    continue;
                }
            }
            if let Some(round) = &p.round_bf16 {
                if self.fused_programs_enabled() {
                    self.direct_qkv_at(programs, pos + 1)
                        .map_or(round, |plan| &plan.value)
                        .run(&self.be, &self.stream)?;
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
            if let Some(residual) = &p.joint_residual {
                if self.fused_programs_enabled() {
                    residual.run(
                        &self.be,
                        &self.stream,
                        self.block_output_kernel(programs, pos),
                    )?;
                    continue;
                }
            }
            if let Some(softmax) = &p.spatial_softmax {
                if self.fused_programs_enabled() {
                    softmax.run(&self.be, &self.stream)?;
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
                let kv = p
                    .kv_inputs
                    .as_ref()
                    .filter(|_| self.uses_kv_joined_sdpa(programs, pos));
                if !self.capped_at_zero.get() && self.direct_qkv_at(programs, pos).is_none() {
                    sdpa.pack_inputs(kv, &self.stream)?;
                }
                if self.uses_sdpa_projection(programs, pos) {
                    let (kernel, vectors) = p.projection_output.unwrap();
                    let linear = self.programs[programs[pos + 2]].linear.as_ref().unwrap();
                    let packed = self.packed.as_ref().unwrap().base;
                    sdpa.run_projection(kernel, vectors, packed, &self.stream)?;
                    linear
                        .plan
                        .run_packed(packed, linear.w, linear.y, &self.stream)?;
                    join_end = pos + 3;
                    continue;
                }
                if !self.capped_at_zero.get() {
                    sdpa.run_packed(&self.stream)?;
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

    pub(crate) fn run_lending_scratch(
        &mut self,
        path: &Path,
        role: &str,
        input: &[f32],
    ) -> Result<Option<Vec<f32>>> {
        use crate::exec::packet_runtime::{ForwardPacket, LoadedPacketRuntime};

        let be = Arc::new(CudaBackend::new(self.be.device_ordinal)?);
        if !self.be.shares_context(&be) {
            return Ok(None);
        }
        self.check_inputs()?;
        self.be.stream_synchronize(&self.stream)?;
        let mut spans: Vec<_> = self
            .zero_initialized
            .iter()
            .map(|&handle| ScratchSpan {
                handle,
                memory: &self.tensors[handle],
                used: 0,
            })
            .collect();
        let result = (|| {
            let (asset, runtime) = Self::load_streamed_on(path, be.clone(), Some(&mut spans))?;
            let mut packet = ForwardPacket::bind(
                asset,
                LoadedPacketRuntime {
                    backend: "cuda",
                    runtime: Box::new(runtime),
                },
                role,
            )?;
            let mut output = vec![0.; packet.output_bytes() / 4];
            packet.run(
                bytemuck::cast_slice(input),
                bytemuck::cast_slice_mut(&mut output),
            )?;
            Ok(Some(output))
        })();
        let used: Vec<_> = spans
            .iter()
            .filter(|s| s.used != 0)
            .map(|s| {
                (
                    PacketTensor {
                        handle: s.handle,
                        bytes: s.memory.len as usize,
                    },
                    s.used,
                )
            })
            .collect();
        // A successful readback retired the graph. Failures may leave work on the
        // initialization or execution stream, both of which must retire before restoration.
        let retired = if result.is_err() {
            be.synchronize()
        } else {
            Ok(())
        };
        let restore = retired.and_then(|()| {
            for (t, bytes) in &used {
                self.be.memset_d8_async(
                    self.tensors[t.handle].base,
                    0,
                    *bytes as usize,
                    &self.stream,
                )?;
            }
            self.be.stream_synchronize(&self.stream)
        });
        if let Err(error) = restore {
            std::mem::forget(be);
            return Err(self.abandon_transfers(used.iter().map(|(t, _)| *t), error));
        }
        result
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
            self.check_scratch_access(src)?;
            consumer.check_scratch_access(dst)?;
            check_transfer(src, src.handle, self.mem(src)?.len as usize, dst.bytes)?;
            check_transfer(dst, dst.handle, consumer.mem(dst)?.len as usize, src.bytes)?;
        }
        if source.iter().all(|t| t.bytes == 0) {
            return Ok(true);
        }
        // The producer and consumer have independent nonblocking streams.
        if let Err(error) = self.be.stream_synchronize(&self.stream) {
            return Err(self.abandon_transfers(source.iter().copied(), error));
        }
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
    fn cuda_scratch_loan_keeps_the_decoder_output_and_restores_the_lender() {
        use crate::exec::packet_runtime::{ForwardPacket, PacketAsset};
        let path = std::path::PathBuf::from(std::env::var("SPEECH_BATCH_TEST_ASSETS").unwrap())
            .join("codec.pkt");
        let asset = PacketAsset::load(&path).unwrap();
        let metadata = crate::asset::devblob::FilePacket::open(&path).unwrap();
        let (assignment, capacities) = scoped_forward_slots(&metadata.blob, &asset);
        let logical: u64 = assignment
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_some())
            .map(|(h, _)| metadata.blob.tensors[h].bytes)
            .sum();
        eprintln!(
            "borrowed forward local tensor bytes {logical}, shared slot bytes {}",
            capacities.iter().sum::<u64>()
        );
        let role = &asset.pipelines()[0].name;
        let mut control = ForwardPacket::load_streamed_cuda(&path, role).unwrap();
        let input: Vec<f32> = (0..control.input_bytes() / 4)
            .map(|i| (i % 17) as f32 / 16.)
            .collect();
        let mut expected = vec![0.; control.output_bytes() / 4];
        control
            .run(
                bytemuck::cast_slice(&input),
                bytemuck::cast_slice_mut(&mut expected),
            )
            .unwrap();
        drop(control);
        let mut lender = CudaPacketRuntime::load(&path, 0).unwrap();
        let scratch: Vec<_> = lender
            .zero_initialized
            .iter()
            .map(|&handle| PacketTensor {
                handle,
                bytes: lender.tensors[handle].len as usize,
            })
            .collect();
        assert!(!scratch.is_empty());
        for &t in &scratch {
            lender.write_tensor(t, &vec![0x55; t.bytes]).unwrap();
        }
        let actual = lender
            .run_lending_scratch(&path, role, &input)
            .unwrap()
            .unwrap();
        assert_eq!(
            bytemuck::cast_slice::<f32, u8>(&actual),
            bytemuck::cast_slice::<f32, u8>(&expected)
        );
        let mut restored = 0;
        for &t in &scratch {
            let mut bytes = vec![1; t.bytes];
            lender.read_tensor(t, &mut bytes).unwrap();
            let prefix = bytes.iter().take_while(|&&v| v == 0).count();
            assert!(bytes[prefix..].iter().all(|&v| v == 0x55));
            restored += prefix;
        }
        assert!(restored != 0);
    }

    #[test]
    #[ignore = "GPU correctness; SPEECH_BATCH_TEST_ASSETS; run through gpuq"]
    fn cross_packet_transfers_keep_sources_and_validate_the_whole_batch() {
        let assets = std::path::PathBuf::from(std::env::var("SPEECH_BATCH_TEST_ASSETS").unwrap());
        let path = assets.join("codec.pkt");
        let mut src = CudaPacketRuntime::load(&path, 0).unwrap();
        let mut dst = CudaPacketRuntime::load(&path, 0).unwrap();
        let a = src.create_tensor(5).unwrap();
        let b = src.create_tensor(11).unwrap();
        let x = dst.create_tensor(a.bytes).unwrap();
        let y = dst.create_tensor(b.bytes).unwrap();
        src.write_tensor(a, &[1; 5]).unwrap();
        src.write_tensor(b, &[2; 11]).unwrap();
        let snapshots = src.snapshot_tensors(&[a, b]).unwrap();
        assert!(src
            .copy_to_same_context(&[a, b], &mut dst, &[x, x])
            .is_err());
        let mut first = [0; 5];
        dst.read_tensor(x, &mut first).unwrap();
        assert_eq!(first, [0; 5]);
        assert!(src
            .copy_to_same_context(&[a, b], &mut dst, &[x, y])
            .unwrap());
        assert!(dst.input_stage.is_none());
        src.write_tensor(b, &[3; 11]).unwrap();
        drop(src);
        let mut second = [0; 11];
        dst.read_tensor(x, &mut first).unwrap();
        dst.read_tensor(y, &mut second).unwrap();
        assert_eq!(first, [1; 5]);
        assert_eq!(second, [2; 11]);
        snapshots[0].read(&mut first).unwrap();
        snapshots[1].read(&mut second).unwrap();
        assert_eq!(first, [1; 5]);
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
        if self.shared_weights.contains_key(&handle) {
            return None;
        }
        self.observe_scratch(handle);
        Some(PacketTensor {
            handle,
            bytes: self.tensors[handle].len as usize,
        })
    }

    fn write_tensors(&mut self, writes: &[PacketWrite<'_>]) -> Result<()> {
        self.check_inputs()?;
        for w in writes {
            self.check_scratch_access(w.tensor)?;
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
            self.check_scratch_access(t)?;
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
        self.check_scratch_access(tensor)?;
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
            self.check_scratch_access(t)?;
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
        self.check_scratch_access(tensor)?;
        let mem = self.mem(tensor)?;
        check_transfer(tensor, tensor.handle, mem.len as usize, bytes.len())?;
        self.upload(mem, 0, bytes)
    }

    fn read_tensor(&self, tensor: PacketTensor, bytes: &mut [u8]) -> Result<()> {
        self.check_scratch_access(tensor)?;
        let mem = self.mem(tensor)?;
        check_transfer(tensor, tensor.handle, mem.len as usize, bytes.len())?;
        self.download(mem, 0, bytes)
    }

    fn write_tensor_at(&mut self, tensor: PacketTensor, offset: usize, bytes: &[u8]) -> Result<()> {
        self.check_scratch_access(tensor)?;
        let mem = self.mem(tensor)?;
        check_transfer(tensor, tensor.handle, mem.len as usize, mem.len as usize)?;
        self.upload(mem, offset, bytes)
    }

    fn read_tensor_at(&self, tensor: PacketTensor, offset: usize, bytes: &mut [u8]) -> Result<()> {
        self.check_scratch_access(tensor)?;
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
        self.check_scratch_access(source)?;
        self.check_scratch_access(target)?;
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
        let private = self.fused_programs_enabled();
        let recovered =
            if let Some(adaptive) = self.edit_rows.as_mut().and_then(|r| r.adaptive.as_mut()) {
                adaptive.prepare_sequence(programs, private, self.instruction_capped.get())?
            } else {
                None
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
        if let (Some(recovered), Some(adaptive)) = (
            recovered,
            self.edit_rows.as_mut().and_then(|r| r.adaptive.as_mut()),
        ) {
            adaptive.finish_sequence(recovered);
        }
        self.last_us = f64::from(self.be.event_elapsed_ms(&self.events.0, &self.events.1)?) * 1e3;
        Ok(())
    }

    fn try_run_image_prefix(
        &mut self,
        programs: &[usize],
        stage: ImagePrefixStage,
        capacity: u32,
        active: u32,
    ) -> Result<bool> {
        if active == 0 || active >= capacity || !self.fused_programs_enabled() {
            return Ok(false);
        }
        let cached = self.cached_prefixes.iter().position(|v| {
            v.stage == stage
                && v.active == active
                && v.capacity == capacity
                && v.sequence == programs
        });
        let mut variant = if let Some(index) = cached {
            self.cached_prefixes.remove(index)
        } else {
            let mut plans: Vec<(usize, Sdpa)> = Vec::new();
            let mut text_precedes_target = false;
            for (pos, &index) in programs.iter().enumerate() {
                let Some(p) = self.programs.get(index) else {
                    return Ok(false);
                };
                if !p.contains_attention {
                    continue;
                }
                // A live text query can only see earlier text. Padded query outputs are
                // excluded from target attention and from every subsequent cache read.
                if stage == ImagePrefixStage::Extract
                    && !text_precedes_target
                    && p.causal_text_rows == Some(capacity)
                {
                    text_precedes_target = true;
                    continue;
                }
                let Some(plan) = p.sdpa.as_ref() else {
                    return Ok(false);
                };
                let validated = match stage {
                    ImagePrefixStage::Cached => self.uses_kv_joined_sdpa(programs, pos),
                    ImagePrefixStage::Extract => {
                        std::mem::take(&mut text_precedes_target) && p.kv_inputs.is_none()
                    }
                };
                if !validated
                    || !plan.has_prefix_capacity(capacity)
                    || plans.iter().any(|(existing, _)| *existing == index)
                {
                    return Ok(false);
                }
                let shared = plans.first().and_then(|(first, compact)| {
                    plan.with_same_compaction(self.programs[*first].sdpa.as_ref().unwrap(), compact)
                });
                let compact = match shared {
                    Some(plan) => plan,
                    None => match plan.compact_prefix(capacity, active) {
                        Ok(plan) => plan,
                        Err(error) => {
                            tracing::debug!(%error, capacity, active, "using variable-prefix packet attention");
                            plans.clear();
                            break;
                        }
                    },
                };
                plans.push((index, compact));
            }
            if text_precedes_target {
                return Ok(false);
            }
            CachedPrefixVariant {
                stage,
                sequence: programs.to_vec(),
                capacity,
                active,
                graphs: Default::default(),
                plans,
            }
        };
        let swap = |rt: &mut Self, variant: &mut CachedPrefixVariant| {
            for (index, plan) in &mut variant.plans {
                std::mem::swap(rt.programs[*index].sdpa.as_mut().unwrap(), plan);
            }
            std::mem::swap(&mut rt.graphs, &mut variant.graphs);
        };
        let result = if variant.plans.is_empty() {
            Ok(false)
        } else {
            swap(self, &mut variant);
            let result = self.run_sequence(programs);
            swap(self, &mut variant);
            result.map(|()| true)
        };
        // Keep both CFG polarities resident, bounding capture and plan memory across requests.
        if self.cached_prefixes.len() == 2 {
            self.cached_prefixes.remove(0);
        }
        self.cached_prefixes.push(variant);
        result
    }

    fn set_attention_prefix_padding(
        &mut self,
        programs: &[usize],
        rows: u32,
        skip: u32,
    ) -> Result<()> {
        let state = &mut self.padding;
        if state.fa3_bucket.is_some_and(|bucket| bucket != rows) {
            return Err(RuntimeError::Rejected(
                "incompatible Edit FA3 joint attention bucket".into(),
            ));
        }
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
            let slots = state.slots.iter().enumerate().map(|(i, &p)| {
                originals.map_or_else(|| self.programs[p].sdpa.as_ref().unwrap(), |(_, v)| &v[i])
            });
            let plans = Sdpa::suffixes(slots, rows, skip)?;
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
