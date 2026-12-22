//! Fish S2 depth-stage programs (`plow_asset::fish_depth`): after a backbone step the runtime
//! stages each row's sampling inputs, launches the packet's depth program of a width covering the
//! rows' slots on the decode interpreter, and reads each row's frame codes back.

use plow_asset::fish_depth::{Manifest, Sampler};

use crate::asset::devblob::DevBlob;
use crate::device::cuda::{KernelFn, PinnedHost};
use crate::device::{Backend, DeviceMem, Module};
use crate::exec::packet_runtime::{PacketBuffer, PacketBufferPool};
use crate::{Result, RuntimeError};
use std::sync::Arc;

use super::decode_object::BoundDecodeObject;
use super::{DevInst64, DevOp, DevProgram, GpuEngine, BLOCK, TENSOR_NONE16};

const STAGE_CONTROL_BYTES: usize = 8 + 16 + 8 + 4 + 4;

fn prompt_token_matches_decode(m: &Manifest, token: u32) -> bool {
    m.packed.as_ref().is_some_and(|p| {
        token < p.input_vocab
            && (p.decode_token.is_none()
                || token
                    .checked_sub(m.semantic_base)
                    .is_some_and(|class| class < m.semantic_tokens))
    })
}

struct Loaded {
    rows: u32,
    arg: DevProgram,
    counter_bytes: usize,
    host_insts: Vec<DevInst64>,
    _tables: Vec<DeviceMem>,
}

pub(super) struct FishDepth<H = PinnedHost> {
    manifest: Manifest,
    programs: Vec<Loaded>,
    /// Staging for the widest program: seed u64 (first, so aligned), params `[rows][4]` f32, then
    /// top_k, step, hidden_row u32 (Maya 2: `[rows][2]` control, hidden_row, cb0), then the
    /// read-back codes `[rows][codebooks]`.
    stage: Arc<H>,
    rows: usize,
    maya2: Option<Maya2>,
    compact: Option<CompactDepth<H>>,
    plan: crate::sched::row_plan::RowPlan,
    /// Control rows the stage holds (twice the widest program where plans pack rows: the last
    /// window may run past the live rows).
    stage_rows: usize,
    packed_rows: Option<PackedRows>,
    source: Option<Arc<dyn Send + Sync>>,
    pool: Option<PacketBufferPool>,
    retain_output: bool,
    captured: Option<PacketBuffer>,
    pdl: Option<super::depth_pdl::DepthPdl>,
}

struct CompactDepth<H = PinnedHost> {
    remap: Loaded,
    index: DeviceMem,
    host_index: Arc<H>,
    _remap_tensors: DeviceMem,
    depth_tensors: DeviceMem,
    logits: Option<DeviceMem>,
}

fn inverse_rows(index: &mut [u32], owners: &[u32]) -> Result<()> {
    index.fill(u32::MAX);
    if owners.is_empty() || owners.len() > index.len() {
        return Err(reject("invalid compact output count"));
    }
    for (row, &slot) in owners.iter().enumerate() {
        let dst = index
            .get_mut(slot as usize)
            .ok_or_else(|| reject("compact slot out of range"))?;
        if *dst != u32::MAX {
            return Err(reject("duplicate compact slot"));
        }
        *dst = row as u32;
    }
    for row in index {
        if *row == u32::MAX {
            *row = 0;
        }
    }
    Ok(())
}

impl CompactDepth {
    fn load(e: &GpuEngine, m: &Manifest) -> Result<Option<Self>> {
        let (Some(contract), Some(terminal)) = (&m.packed, &e.packed_terminal) else {
            return Ok(None);
        };
        let (hidden, pitch) = terminal.hidden_rows();
        let output = &e.devp[contract.hidden as usize];
        let logits = &e.devp[e.t_logits];
        if pitch == 0
            || pitch % 2 != 0
            || output.len < e.batch as u64 * pitch
            || (output.base < logits.base + logits.len && logits.base < output.base + output.len)
            || e.handle_of("in.frame_codes") != Some(m.tensors.prompt_codes as usize)
            || e.devp[m.tensors.prompt_codes as usize].len
                < e.pf_max_rows() as u64 * u64::from(m.codebooks) * 4
            || e.prefill.iter().any(|b| {
                !b.h_inst
                    .iter()
                    .any(|i| i.op == DevOp::EmbedFrameBf16 as u16 && i.i[2] == contract.input_vocab)
            })
        {
            return Err(reject("packed depth hidden or embedding extent mismatch"));
        }
        let blocks = u16::try_from(e.batch).map_err(|_| reject("packed depth batch overflow"))?;
        let index = e.be.alloc(0, e.batch as u64 * 4)?;
        let logits = contract
            .backbone_logits
            .then(|| e.be.alloc(0, e.batch as u64 * e.vocab as u64 * 2))
            .transpose()?;
        let mut pointers: Vec<u64> = e.devp.iter().map(|p| p.base).collect();
        let base = u16::try_from(pointers.len())
            .ok()
            .filter(|&h| h < TENSOR_NONE16 - 2)
            .ok_or_else(|| reject("packed depth tensor handles exhausted"))?;
        pointers.extend([hidden, index.base, logits.as_ref().map_or(0, |p| p.base)]);
        let remap_tensors = e.be.alloc(0, pointers.len() as u64 * 8)?;
        e.be.upload(&remap_tensors, 0, super::pod_bytes(&pointers))?;
        if let Some(logits) = &logits {
            pointers[e.t_logits] = logits.base;
        }
        let depth_tensors = e.be.alloc(0, pointers.len() as u64 * 8)?;
        e.be.upload(&depth_tensors, 0, super::pod_bytes(&pointers))?;
        let gather = |dst, src, width| {
            let mut i = DevInst64 {
                op: DevOp::RowGather as u16,
                blocks,
                t: [TENSOR_NONE16; 8],
                ..Default::default()
            };
            i.t[..3].copy_from_slice(&[dst, src, base + 1]);
            i.i[..3].copy_from_slice(&[e.batch as u32, width, e.batch as u32]);
            i
        };
        let mut insts = vec![gather(contract.hidden, base, (pitch / 2) as u32)];
        if logits.is_some() {
            insts.push(gather(base + 2, e.t_logits as u16, e.vocab as u32));
        }
        let program = super::packed_terminal::chain(insts, e.grid_pf, e.batch as u32);
        plow_asset::aux_program::Section {
            n_cu: e.grid_pf,
            programs: vec![program.clone()],
        }
        .validate(pointers.len())
        .map_err(reject)?;
        let (arg, _, counter_bytes, tables) =
            super::mixed_step::upload_program(&e.be, &program, remap_tensors.base, 0, 0)?;
        Ok(Some(Self {
            remap: Loaded {
                rows: e.batch as u32,
                arg,
                counter_bytes,
                host_insts: vec![],
                _tables: tables,
            },
            index,
            host_index: Arc::new(e.be.host_alloc_pinned(e.batch * 4)?),
            _remap_tensors: remap_tensors,
            depth_tensors,
            logits,
        }))
    }

    fn launch(&mut self, e: &GpuEngine, owners: &[u32]) -> Result<()> {
        inverse_rows(
            bytemuck::cast_slice_mut(depth_stage(&mut self.host_index)?),
            owners,
        )?;
        // The predictor drains the stream before this pinned stage can be reused.
        unsafe {
            e.be.memcpy_htod_async(self.index.base, self.host_index.as_slice(), &e.stream)?;
        }
        e.be.memset_d8_async(
            self.remap.arg.counters,
            0,
            self.remap.counter_bytes,
            &e.stream,
        )?;
        let mut arg = self.remap.arg;
        let mut args = [&mut arg as *mut DevProgram as *mut std::ffi::c_void];
        e.be.launch_cooperative(
            e.f_pf.unwrap(),
            e.grid_pf,
            BLOCK,
            e.smem_pf,
            &mut args,
            Some(&e.stream),
        )
    }
}

/// Live rows packed for the plan: row `i` is the `i`-th live slot. The per-slot tensors a program
/// addresses by row (slot memory in, frame codes out) get packed twins, and each window start a
/// tensor table over them (`[variant][start]`, variant 1 over the packed outputs' logits).
struct PackedRows {
    memory: Vec<DeviceMem>,
    memory_row: u64,
    codes: DeviceMem,
    codes_row: u64,
    tables: DeviceMem,
    stride: u64,
    rows: u64,
    /// Slot of each packed row whose memory the twins hold, and the bind generation they hold.
    slots: Vec<u32>,
    held: u64,
    generation: u64,
    /// Scratch: live slots ascending, and each slot's packed row.
    live: Vec<u32>,
    rank: Vec<u32>,
}

impl PackedRows {
    fn load(
        e: &GpuEngine,
        m: &Manifest,
        rows: usize,
        memory_row: u64,
        logits: Option<u64>,
    ) -> Result<Self> {
        let codes_row = u64::from(m.codebooks) * 4;
        let span = 2 * rows as u64;
        let memory = m
            .slot_memory
            .iter()
            .map(|_| e.be.alloc(0, span * memory_row))
            .collect::<Result<Vec<_>>>()?;
        let codes = e.be.alloc(0, span * codes_row)?;
        for t in memory.iter().chain([&codes]) {
            e.be.memset_d8_async(t.base, 0, t.len as usize, &e.stream)?;
        }
        e.be.stream_synchronize(&e.stream)?;
        let base: Vec<u64> = e.devp.iter().map(|p| p.base).collect();
        let mut all = Vec::with_capacity(2 * rows * base.len());
        for variant in 0..2 {
            for a in 0..rows as u64 {
                let at = all.len();
                all.extend_from_slice(&base);
                for (&h, t) in m.slot_memory.iter().zip(&memory) {
                    all[at + usize::from(h)] = t.base + a * memory_row;
                }
                all[at + usize::from(m.tensors.frame_codes)] = codes.base + a * codes_row;
                if let (1, Some(logits)) = (variant, logits) {
                    all[at + e.t_logits] = logits;
                }
            }
        }
        let tables = e.be.alloc(0, all.len() as u64 * 8)?;
        e.be.upload(&tables, 0, super::pod_bytes(&all))?;
        Ok(Self {
            memory,
            memory_row,
            codes,
            codes_row,
            tables,
            stride: base.len() as u64 * 8,
            rows: rows as u64,
            slots: Vec::with_capacity(rows),
            held: u64::MAX,
            generation: 0,
            live: Vec::with_capacity(rows),
            rank: vec![0; e.batch],
        })
    }

    fn table(&self, packed_logits: bool, start: u32) -> u64 {
        self.tables.base + (u64::from(packed_logits) * self.rows + u64::from(start)) * self.stride
    }

    /// Sort the frame's slots into `live` and `rank`; whether packed row `i` is slot `i` throughout.
    fn rank(&mut self, slots: impl Iterator<Item = usize>) -> bool {
        self.live.clear();
        self.live.extend(slots.map(|s| s as u32));
        self.live.sort_unstable();
        for (i, &s) in self.live.iter().enumerate() {
            self.rank[s as usize] = i as u32;
        }
        self.live
            .last()
            .is_some_and(|&s| s as usize + 1 == self.live.len())
    }

    /// Runs of live slots that sit `slot - row` apart: (packed row, slot, rows).
    fn runs(live: &[u32]) -> impl Iterator<Item = (u64, u64, u64)> + '_ {
        let mut i = 0;
        std::iter::from_fn(move || {
            let first = i;
            let s = *live.get(first)?;
            i += 1;
            while live.get(i) == Some(&(s + (i - first) as u32)) {
                i += 1;
            }
            Some((first as u64, u64::from(s), (i - first) as u64))
        })
    }
}

#[derive(Clone, Copy)]
struct DepthOutputs {
    tensors: u64,
    logits: u64,
}

/// Maya 2's host cb0 controller: per-slot state, and the widest program's read-back cb0 logits.
struct Maya2 {
    device: Option<super::control_sample::ControlledSample>,
    slots: Vec<Option<crate::tts::maya2::Slot>>,
    memory: Vec<SpeakerMemory>,
    logits: Option<PinnedHost>,
    scratch: Vec<f32>,
    /// The depth levels' (temperature, top-k).
    depth: (f32, u32),
    /// The depth programs run FP32 speech ops: they launch on the bundle's speech object, over the
    /// engine's own tensor table.
    speech: SpeechFn,
    /// The null speaker's depth memory, `[layers][hidden]` (named, plain and `icl` voices).
    null_memory: Vec<f32>,
    _control_module: Option<Module>,
}

#[derive(Clone)]
enum SpeakerMemory {
    Unbound,
    Null,
    Voice(std::sync::Arc<[f32]>),
}

impl SpeakerMemory {
    fn matches(&self, memory: Option<&std::sync::Arc<[f32]>>) -> bool {
        match (self, memory) {
            (Self::Null, None) => true,
            (Self::Voice(old), Some(new)) => std::sync::Arc::ptr_eq(old, new),
            _ => false,
        }
    }
}

struct SpeechFn {
    _module: Module,
    f: KernelFn,
    smem: u32,
}

impl SpeechFn {
    /// The speech object beside the packet, checked to carry every speech op of `programs`.
    fn load(
        e: &GpuEngine,
        assets: &std::path::Path,
        programs: &[plow_asset::aux_program::Program],
        (blob, raw): (&DevBlob, &[u8]),
    ) -> Result<Self> {
        let (file, symbol) = super::packet_exec::speech_object(e.be.compute_capability());
        let path = assets.join(file);
        let image = std::fs::read(&path).map_err(|source| RuntimeError::Io {
            path: path.clone(),
            source,
        })?;
        let module = e.be.module_load(&image)?;
        let f = e.be.get_function(&module, symbol)?;
        let layout = blob.speech_flag_layout(raw)?;
        super::packet_exec::check_speech_flag_layout(
            &e.be,
            &module,
            &path,
            layout.declared,
            layout.any(),
        )?;
        let need = programs
            .iter()
            .flat_map(|p| p.insts.iter())
            .map(|i| u32::from(i.op))
            .filter(|op| (163..=204).contains(op))
            .fold(0u64, |m, op| m | 1 << (op - 163));
        if let (Some(lo), Some(hi)) = (
            e.be.module_global_u32(&module, "plow_speech_ops_lo_speech")?,
            e.be.module_global_u32(&module, "plow_speech_ops_hi_speech")?,
        ) {
            let missing =
                super::packet_exec::missing_speech_ops(need, u64::from(hi) << 32 | u64::from(lo));
            if !missing.is_empty() {
                return Err(reject(format!(
                    "{} lacks speech ops {missing:?}",
                    path.display()
                )));
            }
        }
        let caps = super::packet_exec::missing_speech_caps(
            super::packet_exec::speech_caps_required(programs.iter().flat_map(|p| &p.insts)),
            e.be.module_global_u32(&module, "plow_speech_caps_speech")?,
        );
        if caps != 0 {
            return Err(reject(format!(
                "{} lacks speech capabilities {caps:#x}",
                path.display()
            )));
        }
        let smem =
            e.be.module_global_u32(&module, "plow_arena_bytes_speech")?
                .unwrap_or(49152);
        e.be.set_max_dynamic_smem(f, smem)?;
        if e.be.occupancy_blocks_per_sm(f, BLOCK, smem as usize)? * e.be.sm_count() < e.grid {
            return Err(reject("speech object cannot hold the cooperative grid"));
        }
        Ok(SpeechFn {
            _module: module,
            f,
            smem,
        })
    }
}

/// One row of a depth launch: the slot whose frame it samples and its sampling state.
#[derive(Clone, Copy, Debug)]
pub struct FishRow {
    pub slot: usize,
    /// Row of the backbone's final-norm activation that produced this frame's logits.
    pub hidden_row: u32,
    pub seed: u64,
    /// Frame index within the request (RAS is off at 0).
    pub step: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub ras_temperature: f32,
    pub ras_top_p: f32,
    /// HF repetition penalty on the backbone class (Breeze sampler; 1.0 = none).
    pub repetition_penalty: f32,
    /// A CFG pair (`pair_cfg` packets): (scale s, the unconditional member's hidden row). Slot
    /// `slot + 1` runs the unconditional depth pass and receives the same codes.
    pub cfg: Option<(f32, u32)>,
}

/// What a Fish depth packet emits per frame.
#[derive(Clone, Copy, Debug)]
pub struct FishInfo {
    pub codebooks: usize,
    pub semantic_base: u32,
    pub semantic_tokens: u32,
    pub stop_class: u32,
    pub pair_cfg: bool,
}

/// The packet's null depth memory (`maya2.depth.cross.{l}`, sized like a slot row of `slot_memory`).
fn null_memory(e: &GpuEngine, m: &Manifest) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    for (l, &h) in m.slot_memory.iter().enumerate() {
        let w = e
            .handle_of(&format!("maya2.depth.cross.{l}"))
            .ok_or_else(|| reject(format!("maya2.depth.cross.{l} missing")))?;
        let mem = &e.devp[w];
        if e.devp[usize::from(h)].len < mem.len * e.batch as u64 {
            return Err(reject("slot memory smaller than its slots"));
        }
        let mut b = vec![0u8; mem.len as usize];
        e.be.download(mem, 0, &mut b)?;
        out.extend(
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        );
    }
    if out.is_empty() {
        return Err(reject("maya2 depth stage without slot memory"));
    }
    Ok(out)
}

/// cb0 head rows: the codebook and the stop class.
const STOP_ROWS: usize = crate::tts::maya2::STOP + 1;

fn reject(e: impl std::fmt::Display) -> RuntimeError {
    RuntimeError::Rejected(format!("fish depth: {e}"))
}

fn seed_frame_codes(
    staging: &mut [u8],
    seeds: &[(usize, &[u32])],
    batch: usize,
    codebooks: usize,
) -> Result<usize> {
    let bytes = seeds
        .len()
        .checked_mul(codebooks)
        .and_then(|n| n.checked_mul(4))
        .filter(|&n| n <= staging.len())
        .ok_or_else(|| reject("seed staging capacity exceeded"))?;
    if codebooks == 0
        || codebooks > 64
        || seeds
            .iter()
            .any(|&(slot, codes)| slot >= batch || codes.len() > codebooks)
        || seeds.windows(2).any(|s| s[0].0 >= s[1].0)
    {
        return Err(reject("seed slots must be ordered, distinct and in range"));
    }
    staging[..bytes].fill(0);
    for (row, &(_, codes)) in seeds.iter().enumerate() {
        let start = row * codebooks * 4;
        staging[start..start + codes.len() * 4].copy_from_slice(bytemuck::cast_slice(codes));
    }
    Ok(bytes)
}

fn depth_stage(stage: &mut Arc<PinnedHost>) -> Result<&mut [u8]> {
    Arc::get_mut(stage)
        .map(PinnedHost::as_mut_slice)
        .ok_or_else(|| reject("depth staging transfer did not retire"))
}

impl<H> FishDepth<H> {
    fn quarantine(&self) {
        std::mem::forget(self.stage.clone());
        if let Some(compact) = &self.compact {
            std::mem::forget(compact.host_index.clone());
        }
        if let Some(source) = &self.source {
            std::mem::forget(source.clone());
        }
        if let Some(device) = self.maya2.as_ref().and_then(|m| m.device.as_ref()) {
            device.quarantine();
        }
        if let Some(pdl) = &self.pdl {
            pdl.quarantine();
        }
    }
}

impl FishDepth {
    /// The packet's depth stage, `None` when it carries none; read from the engine's own blob.
    pub(super) fn load_if_present(
        e: &mut GpuEngine,
        blob: &DevBlob,
        raw: &[u8],
        assets: &std::path::Path,
    ) -> Result<Option<Self>> {
        let Some(meta) = blob.reserved_metadata(raw, plow_asset::fish_depth::SECTION)? else {
            return Ok(None);
        };
        let manifest: Manifest = serde_json::from_slice(meta).map_err(reject)?;
        let bytes = blob
            .reserved_metadata(raw, plow_asset::fish_depth::PROGRAMS_SECTION)?
            .ok_or_else(|| reject("depth programs section missing"))?;
        Self::load(e, manifest, bytes, assets, (blob, raw)).map(Some)
    }

    fn load(
        e: &mut GpuEngine,
        manifest: Manifest,
        bytes: &[u8],
        assets: &std::path::Path,
        packet: (&DevBlob, &[u8]),
    ) -> Result<Self> {
        let section =
            plow_asset::aux_program::parse(bytes, e.grid, e.devp.len()).map_err(reject)?;
        manifest
            .validate(section.programs.len(), e.devp.len())
            .map_err(reject)?;
        let rows = manifest.rows.iter().copied().max().unwrap_or(0) as usize;
        let t = &manifest.tensors;
        let k = manifest.codebooks as usize;
        let need = |h: u16, bytes: usize| e.devp[usize::from(h)].len >= bytes as u64;
        let maya2 = manifest.sampler == Sampler::Maya2;
        // Only the speech object (the Maya 2 path) reads the flag bits assigned since layout 0.
        if !maya2 {
            plow_asset::speech_flag_layout::refuse_on_decode_objects(
                section.programs.iter().flat_map(|p| &p.insts),
            )
            .map_err(reject)?;
        }
        if maya2
            && (rows > e.batch
                || !need(t.params, rows * 16)
                || !need(t.seed, rows * 8)
                || !need(t.top_k, rows * 8)
                || !need(t.history, rows * 4)
                || !need(t.hidden_row, rows * 4)
                || !need(t.frame_codes, e.batch * k * 4)
                || e.vocab() <= crate::tts::maya2::STOP
                || manifest.depth_sampling.is_none())
        {
            return Err(reject(
                "maya2 tensor sizes disagree with the program widths",
            ));
        }
        if !maya2
            && (rows > e.batch
                || !need(t.params, rows * 16)
                || !need(t.seed, rows * 8)
                || !need(t.history, e.batch * manifest.ras_window as usize * 4)
                || !need(t.frame_codes, e.batch * k * 4)
                || !need(
                    t.top_k,
                    rows * if manifest.sampler == Sampler::Breeze {
                        8
                    } else {
                        4
                    },
                )
                || [t.step, t.hidden_row].iter().any(|&h| !need(h, rows * 4)))
        {
            return Err(reject("tensor sizes disagree with the program widths"));
        }
        let programs = section
            .programs
            .iter()
            .zip(&manifest.rows)
            .map(|(p, &rows)| {
                let (arg, _, counter_bytes, tables) =
                    super::mixed_step::upload_program(&e.be, p, e.d_tens.base, 0, 0)?;
                Ok(Loaded {
                    rows,
                    arg,
                    counter_bytes,
                    host_insts: p.insts.clone(),
                    _tables: tables,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // Maya 2 plans pack rows (unless `cover`): room for a last window past the live rows.
        let stage_rows = if maya2 { 2 * rows } else { rows };
        let stage =
            e.be.host_alloc_pinned(stage_rows * STAGE_CONTROL_BYTES + e.batch * k * 4)?;
        let maya2 = match (maya2, manifest.depth_sampling) {
            (true, Some([t, k])) => {
                let speech = SpeechFn::load(e, assets, &section.programs, packet)?;
                let control_cubin = assets.join("control_sample.cubin");
                let control_mod = if control_cubin.exists() {
                    let bytes =
                        std::fs::read(&control_cubin).map_err(|source| RuntimeError::Io {
                            path: control_cubin.clone(),
                            source,
                        })?;
                    Some(e.be.module_load(&bytes)?)
                } else {
                    None
                };
                let device = if crate::config::RuntimeConfig::process_get().tts_device_control {
                    let module = control_mod.as_ref().unwrap_or(&speech._module);
                    Some(super::control_sample::ControlledSample::load(
                        &e.be,
                        &e.stream,
                        module,
                        e.batch,
                        stage_rows,
                        manifest.codebooks as usize,
                    )?)
                } else {
                    None
                };
                let logits = if device.is_none() {
                    Some(e.be.host_alloc_pinned(rows * e.vocab() * 2)?)
                } else {
                    None
                };
                Some(Maya2 {
                    device,
                    slots: vec![None; e.batch],
                    memory: vec![SpeakerMemory::Unbound; e.batch],
                    logits,
                    scratch: Vec::new(),
                    depth: (f32::from_bits(t), k),
                    speech,
                    null_memory: null_memory(e, &manifest)?,
                    _control_module: control_mod,
                })
            }
            _ => None,
        };
        let compact = CompactDepth::load(e, &manifest)?;
        let mode = crate::sched::row_plan::Mode::parse(
            &crate::config::RuntimeConfig::process_get().tts_depth_plan,
        )
        .map_err(reject)?;
        let mode = plan_mode(mode, maya2.is_some(), manifest.planned_rows);
        let plan = crate::sched::row_plan::RowPlan::new(&manifest.rows, rows as u32, &mode);
        let packed_rows = match &maya2 {
            Some(m) if plan.dynamic() => Some(PackedRows::load(
                e,
                &manifest,
                rows,
                (m.null_memory.len() / manifest.slot_memory.len().max(1) * 4) as u64,
                compact
                    .as_ref()
                    .and_then(|c| c.logits.as_ref())
                    .map(|l| l.base),
            )?),
            _ => None,
        };
        let h = manifest.tensors.frame_codes as usize;
        let mem = &e.devp[h];
        let contains = |base: u64, bytes: u64| {
            mem.base >= base
                && mem
                    .base
                    .checked_add(mem.len)
                    .is_some_and(|end| base.checked_add(bytes).is_some_and(|limit| end <= limit))
        };
        let source: Option<Arc<dyn Send + Sync>> = if mem.owns_storage() {
            let view = mem.subview(0, mem.len)?;
            Some(Arc::new(std::mem::replace(&mut e.devp[h], view)))
        } else if match e._weight_slab.as_ref() {
            super::WeightSlab::Flat(slab) => contains(slab.base, slab.len),
            super::WeightSlab::Vmm(slab) => contains(slab.base(), slab.len()),
            super::WeightSlab::PerTensor => false,
        } {
            Some(e._weight_slab.clone())
        } else {
            None
        };
        let pool = if source.is_some() {
            match PacketBufferPool::cuda(e.be.clone(), e.batch * k * 4, e.max_ctx) {
                Ok(pool) => Some(pool),
                Err(error) => {
                    tracing::warn!(%error, "depth output pool unavailable; using host frames");
                    None
                }
            }
        } else {
            None
        };
        let pdl_lt = e
            .terminal_lt
            .clone()
            .or_else(|| crate::device::cuda::lt::Lt::load(&e.be, Some(assets)).ok());
        let pdl = if maya2.is_none() && !section.programs.is_empty() {
            super::depth_pdl::DepthPdl::try_load(
                &e.be,
                &e.devp,
                packet.0,
                &manifest,
                &section.programs[0].insts,
                rows,
                assets,
                pdl_lt,
            )?
        } else {
            None
        };
        tracing::info!(
            programs = programs.len(),
            rows,
            codebooks = k,
            pdl = pdl.is_some(),
            "fish depth programs loaded"
        );
        Ok(Self {
            manifest,
            programs,
            stage: Arc::new(stage),
            rows,
            maya2,
            compact,
            plan,
            stage_rows,
            packed_rows,
            source,
            pool,
            retain_output: false,
            captured: None,
            pdl,
        })
    }
}

impl GpuEngine {
    /// Declare the decode rungs, prefill buckets and depth programs to `buckets` and count their
    /// launches into it.
    pub fn observe_buckets(&mut self, buckets: Arc<crate::obs::bucket::BucketDemand>) {
        use crate::obs::bucket::Family;
        let rungs = self.effective_decode_rungs();
        buckets.declare(Family::Decode, rungs.iter().map(|&w| w as usize));
        if self.spec.is_some() {
            let most = self.spec_max_rows();
            let verify = rungs.iter().map(|&w| w as usize).filter(|&w| w <= most);
            buckets.declare(Family::Verify, verify);
        }
        buckets.declare(Family::Prefill, self.prefill.iter().map(|b| b.t as usize));
        if let Some(d) = &self.fish {
            buckets.declare(Family::Depth, d.programs.iter().map(|p| p.rows as usize));
        }
        self.buckets = buckets;
    }

    /// An auxiliary engine (a speech text encoder): count only its prefill launches, as `family`.
    pub fn observe_prefill_as(
        &mut self,
        buckets: Arc<crate::obs::bucket::BucketDemand>,
        family: crate::obs::bucket::Family,
    ) {
        buckets.declare(family, self.prefill.iter().map(|b| b.t as usize));
        self.prefill_family = family;
        self.buckets = buckets;
    }

    pub(super) fn quarantine_depth_source(&self) {
        if let Some(d) = &self.fish {
            d.quarantine();
        }
        if let Some(t) = &self.talker_pdl {
            t.quarantine();
        }
        std::mem::forget(self.be.clone());
    }

    pub(super) fn fish_needs_backbone_logits(&self) -> bool {
        self.fish
            .as_ref()
            .is_some_and(|d| matches!(d.manifest.sampler, Sampler::Fish))
    }

    /// The loaded depth stage's frame layout (a depth-stage packet).
    pub fn fish_info(&self) -> Result<FishInfo> {
        let m = &self
            .fish
            .as_ref()
            .ok_or_else(|| reject("not enabled"))?
            .manifest;
        Ok(FishInfo {
            codebooks: m.codebooks as usize,
            semantic_base: m.semantic_base,
            semantic_tokens: m.semantic_tokens,
            stop_class: m.stop_class,
            pair_cfg: m.pair_cfg,
        })
    }

    /// Start a request on `slot`: an empty RAS history.
    pub fn fish_reset_slot(&mut self, slot: usize) -> Result<()> {
        let d = self.fish.as_ref().ok_or_else(|| reject("not enabled"))?;
        if slot >= self.batch {
            return Err(reject("slot out of range"));
        }
        if d.maya2.is_some() {
            return Ok(());
        }
        let w = d.manifest.ras_window as usize * 4;
        let h = &self.devp[usize::from(d.manifest.tensors.history)];
        self.be
            .memset_d8_async(h.base + (slot * w) as u64, 0, w, &self.stream)
    }

    /// Start a Maya 2 piece on `slot` under `plan` (after [`Self::fish_reset_slot`]), with its
    /// speaker's depth memory (`[layers][hidden]`; `None`: the null speaker's).
    pub fn maya2_bind(
        &mut self,
        slot: usize,
        plan: crate::tts::maya2::Plan,
        memory: Option<&std::sync::Arc<[f32]>>,
    ) -> Result<()> {
        let d = self.fish.as_mut().ok_or_else(|| reject("not enabled"))?;
        let m = d
            .maya2
            .as_mut()
            .ok_or_else(|| reject("not a maya2 depth stage"))?;
        let s = m
            .slots
            .get_mut(slot)
            .ok_or_else(|| reject("slot out of range"))?;
        if let Some(device) = &m.device {
            device.bind(&self.be, slot, plan)?;
        }
        *s = Some(crate::tts::maya2::Slot::new(plan));
        let mem = memory.map_or(m.null_memory.as_slice(), |m| m.as_ref());
        let layers = d.manifest.slot_memory.len();
        if mem.len() != m.null_memory.len() {
            return Err(reject("speaker memory width disagrees with the packet"));
        }
        if m.memory[slot].matches(memory) {
            return Ok(());
        }
        // These tensors are read-only depth inputs. Retain the owner so pointer identity cannot
        // outlive its allocation, and publish only after every layer's upload succeeds.
        m.memory[slot] = SpeakerMemory::Unbound;
        let width = mem.len() / layers;
        for (l, &h) in d.manifest.slot_memory.iter().enumerate() {
            let row: &[u8] = bytemuck::cast_slice(&mem[l * width..(l + 1) * width]);
            self.be
                .upload(&self.devp[usize::from(h)], (slot * row.len()) as u64, row)?;
        }
        m.memory[slot] = memory.map_or(SpeakerMemory::Null, |m| SpeakerMemory::Voice(m.clone()));
        if let Some(p) = d.packed_rows.as_mut() {
            p.generation += 1;
        }
        Ok(())
    }

    /// The depth plan's last windows (`rows@start`) and its measured costs (`rows:us`), for tools.
    pub fn depth_plan_describe(&self) -> Option<String> {
        let p = &self.fish.as_ref()?.plan;
        let windows: Vec<String> = p
            .windows()
            .iter()
            .map(|w| format!("{}@{}", p.capacity(w.program), w.start))
            .collect();
        let costs: Vec<String> = p
            .candidates()
            .map(|c| format!("{}:{:.0}", p.capacity(c), p.cost_us(c)))
            .collect();
        Some(format!(
            "plan [{}] cost_us [{}]",
            windows.join(" "),
            costs.join(" ")
        ))
    }

    /// The null speaker's depth memory (`[layers][hidden]`), Maya 2 packets.
    pub fn maya2_null_memory(&self) -> Option<&[f32]> {
        Some(self.fish.as_ref()?.maya2.as_ref()?.null_memory.as_slice())
    }

    pub(super) fn forget_depth_memory(&mut self) {
        if let Some(m) = self.fish.as_mut().and_then(|d| d.maya2.as_mut()) {
            m.memory.fill(SpeakerMemory::Unbound);
        }
    }

    /// A prompt's first frame samples from prefill's logits (row 0): move them to `slot`'s row.
    pub fn fish_logits_to_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.batch {
            return Err(reject("slot out of range"));
        }
        if slot == 0 {
            return Ok(());
        }
        let row = self.vocab() as u64 * 2;
        let l = &self.devp[self.t_logits];
        self.be
            .memcpy_dtod_async(l.base + slot as u64 * row, l.base, row, &self.stream)
    }

    /// Sample one frame for each of `rows` (distinct slots) and append its codes
    /// (`codebooks` per row, column 0 the backbone class) to `out`.
    pub fn fish_depth_step(&mut self, rows: &[FishRow], out: &mut Vec<u32>) -> Result<()> {
        self.fish_depth_step_inner(rows, None, false, None, out)
            .map(|_| ())
    }

    pub fn fish_depth_step_compact(
        &mut self,
        rows: &[FishRow],
        owners: &[u32],
        out: &mut Vec<u32>,
    ) -> Result<()> {
        self.fish_depth_step_inner(rows, Some(owners), false, None, out)
            .map(|_| ())
    }

    pub fn fish_depth_step_retained(
        &mut self,
        rows: &[FishRow],
        owners: Option<&[u32]>,
        out: &mut Vec<u32>,
    ) -> Result<Option<PacketBuffer>> {
        self.fish_depth_step_inner(rows, owners, true, None, out)
    }

    pub fn load_packet_runtime(
        &self,
        path: &std::path::Path,
    ) -> Result<super::packet_exec::CudaPacketRuntime> {
        super::packet_exec::CudaPacketRuntime::load_on(self.be.clone(), path)
    }

    pub fn fish_depth_codec_step_retained(
        &mut self,
        rows: &[FishRow],
        owners: Option<&[u32]>,
        tick: &mut super::CodecTick<'_>,
        out: &mut Vec<u32>,
    ) -> Result<Option<PacketBuffer>> {
        self.fish_depth_step_inner(rows, owners, true, Some(tick), out)
    }

    fn fish_depth_step_inner(
        &mut self,
        rows: &[FishRow],
        owners: Option<&[u32]>,
        retain: bool,
        tick: Option<&mut super::CodecTick<'_>>,
        out: &mut Vec<u32>,
    ) -> Result<Option<PacketBuffer>> {
        let mut d = self.fish.take().ok_or_else(|| reject("not enabled"))?;
        d.captured = None;
        d.retain_output = retain;
        let mut r = (|| {
            if let Some(tick) = tick.as_ref() {
                if d.maya2.as_ref().is_none_or(|m| m.device.is_none()) {
                    return Err(reject("codec chaining requires the device controller"));
                }
                let source = &self.devp[usize::from(d.manifest.tensors.frame_codes)];
                tick.validate(
                    &self.be,
                    rows,
                    d.manifest.codebooks as usize,
                    source.len,
                    d.stage_rows * d.manifest.codebooks as usize * 4,
                )?;
            }
            let outputs = if let Some(owners) = owners {
                if rows.iter().any(|r| {
                    r.cfg.is_some()
                        || r.hidden_row as usize != r.slot
                        || !owners.contains(&(r.slot as u32))
                }) {
                    return Err(reject("invalid compact predictor row"));
                }
                let compact = d
                    .compact
                    .as_mut()
                    .ok_or_else(|| reject("no packed depth contract"))?;
                compact.launch(self, owners)?;
                Some(DepthOutputs {
                    tensors: compact.depth_tensors.base,
                    logits: compact
                        .logits
                        .as_ref()
                        .map_or(self.devp[self.t_logits].base, |p| p.base),
                })
            } else {
                None
            };
            if d.maya2.is_some() {
                self.maya2_launch(&mut d, rows, outputs, tick, out)
            } else {
                self.fish_launch(&mut d, rows, outputs, out)
            }
        })();
        if r.is_err() {
            if let Err(error) = self.be.stream_synchronize(&self.stream) {
                d.quarantine();
                std::mem::forget(self.be.clone());
                #[cfg(target_os = "linux")]
                let error = self.be.quarantine_staging(&error);
                r = Err(error);
            }
        }
        let captured = d.captured.take();
        self.fish = Some(d);
        self.note_step_result(r.is_err());
        r.map(|()| captured)
    }

    fn depth_read_codes(&self, d: &mut FishDepth, codes_at: usize, bytes: usize) -> Result<()> {
        let pending = if d.retain_output {
            d.source
                .as_ref()
                .and_then(|owner| d.pool.as_mut()?.acquire(bytes, owner.clone()))
        } else {
            None
        };
        let address = d.maya2.as_ref().and_then(|m| m.device.as_ref()).map_or(
            self.devp[d.manifest.tensors.frame_codes as usize].base,
            |device| device.readback_codes.base,
        );
        let queued = (|| {
            if let Some(copy) = &pending {
                self.be
                    .memcpy_dtod_async(copy.address(), address, bytes as u64, &self.stream)?;
            }
            // SAFETY: the persistent host buffer and device source outlive the drain below.
            unsafe {
                self.be.memcpy_dtoh_async(
                    &mut depth_stage(&mut d.stage)?[codes_at..codes_at + bytes],
                    address,
                    &self.stream,
                )
            }
        })();
        self.be.stream_synchronize(&self.stream)?;
        // SAFETY: even an enqueue error is drained before either endpoint is released.
        let captured = pending.map(|copy| unsafe { copy.retire() });
        queued?;
        d.captured = captured;
        Ok(())
    }

    /// Depth programs of 8 rows up to the `_gw` sibling's wide-arm rung launch on it (full claim),
    /// as the backbone's batched rungs do; at and past that rung the depth's projections are below
    /// the wide arm's size floor and the main object's walk is faster. Qwen3-TTS depth ms, B=16 /
    /// 32: 5.87 / 7.10 -> 5.29 / 6.58; B=48 / 64 on the `_gw` object: 10.35 / 10.62 -> 10.76 / 11.17.
    fn depth_object(&self, rows: usize) -> Option<&BoundDecodeObject> {
        self.depth_gw
            .as_ref()
            .filter(|(min_rows, _)| (8..*min_rows).contains(&rows))
            .map(|(_, o)| &**o)
    }

    fn fish_launch(
        &mut self,
        d: &mut FishDepth,
        rows: &[FishRow],
        outputs: Option<DepthOutputs>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let batch = self.batch;
        let fish_compact_logits = outputs.is_some() && matches!(d.manifest.sampler, Sampler::Fish);
        if !fish_compact_logits {
            if let Some(pdl) = d.pdl.as_mut().filter(|p| p.supports(rows)) {
                if rows.iter().any(|r| r.cfg.is_some()) && !d.manifest.pair_cfg {
                    return Err(reject("packet's sampler takes no CFG pairs"));
                }
                let partner = |r: &FishRow| r.cfg.map(|_| r.slot + 1);
                if rows.iter().any(|r| {
                    r.slot + usize::from(r.cfg.is_some()) >= batch
                        || r.top_k == 0
                        || r.top_k
                            & (plow_asset::fish_depth::GUIDE | plow_asset::fish_depth::FOLLOW)
                            != 0
                        || rows.iter().any(|o| partner(o) == Some(r.slot))
                }) {
                    return Err(reject(
                    "row slot out of range, top_k 0 or out of range, or a slot on a CFG partner",
                ));
                }
                let k = d.manifest.codebooks as usize;
                let (width, bucket) = pdl.launch(&self.stream, rows)?;
                let codes_at = d.rows * (8 + 16 + 12);
                self.buckets
                    .record(crate::obs::bucket::Family::Depth, rows.len(), bucket, None);
                self.depth_read_codes(d, codes_at, width * k * 4)?;
                let codes: &[u32] =
                    bytemuck::cast_slice(&d.stage.as_slice()[codes_at..codes_at + width * k * 4]);
                for row in rows {
                    out.extend_from_slice(&codes[row.slot * k..row.slot * k + k]);
                }
                return Ok(());
            }
        }
        let width = rows
            .iter()
            .map(|r| r.slot + 1 + usize::from(r.cfg.is_some()))
            .max()
            .unwrap_or(0);
        if rows.iter().any(|r| r.cfg.is_some()) && !d.manifest.pair_cfg {
            return Err(reject("packet's sampler takes no CFG pairs"));
        }
        let p = d
            .programs
            .iter()
            .filter(|p| p.rows as usize >= width)
            .min_by_key(|p| p.rows)
            .ok_or_else(|| {
                reject(format!(
                    "no program covers slot {}",
                    width.saturating_sub(1)
                ))
            })?;
        let partner = |r: &FishRow| r.cfg.map(|_| r.slot + 1);
        if rows.iter().any(|r| {
            r.slot + usize::from(r.cfg.is_some()) >= batch
                || r.top_k == 0
                || r.top_k & (plow_asset::fish_depth::GUIDE | plow_asset::fish_depth::FOLLOW) != 0
                || rows.iter().any(|o| partner(o) == Some(r.slot))
        }) {
            return Err(reject(
                "row slot out of range, top_k 0 or out of range, or a slot on a CFG partner",
            ));
        }
        let n = p.rows as usize;
        let k = d.manifest.codebooks as usize;
        {
            let s = depth_stage(&mut d.stage)?;
            let (seeds, rest) = s.split_at_mut(d.rows * 8);
            let (params, rest) = rest.split_at_mut(d.rows * 16);
            let words = &mut rest[..d.rows * 12];
            let params: &mut [f32] = bytemuck::cast_slice_mut(params);
            let words: &mut [u32] = bytemuck::cast_slice_mut(words);
            let seeds: &mut [u64] = bytemuck::cast_slice_mut(seeds);
            for r in 0..n {
                params[r * 4..r * 4 + 4].fill(1.0);
                words[r] = 0;
                words[d.rows + r] = 0;
                words[2 * d.rows + r] = r as u32;
                seeds[r] = 0;
            }
            let breeze = d.manifest.sampler == Sampler::Breeze;
            for row in rows {
                let r = row.slot;
                params[r * 4..r * 4 + 4].copy_from_slice(&if breeze {
                    [row.temperature, row.top_p, row.repetition_penalty, 1.0]
                } else {
                    [
                        row.temperature,
                        row.top_p,
                        row.ras_temperature,
                        row.ras_top_p,
                    ]
                });
                words[r] = row.top_k;
                words[d.rows + r] = row.step;
                words[2 * d.rows + r] = row.hidden_row;
                seeds[r] = row.seed;
                if let Some((s, uncond_row)) = row.cfg {
                    use plow_asset::fish_depth::{FOLLOW, GUIDE};
                    params[r * 4 + 3] = s;
                    words[r] |= GUIDE;
                    params.copy_within(r * 4..r * 4 + 4, (r + 1) * 4);
                    words[r + 1] = row.top_k | FOLLOW;
                    words[d.rows + r + 1] = row.step;
                    words[2 * d.rows + r + 1] = uncond_row;
                    seeds[r + 1] = row.seed;
                }
            }
            if breeze {
                // One [rows][2] (top_k, step) tensor: interleave into the top_k/step words.
                let (k, s) = words[..2 * d.rows].split_at_mut(d.rows);
                let ctl: Vec<u32> = (0..d.rows).flat_map(|r| [k[r], s[r]]).collect();
                words[..2 * d.rows].copy_from_slice(&ctl);
            }
        }
        let t = d.manifest.tensors.clone();
        let bytes = d.stage.as_slice();
        let (sw, pw, ww) = (d.rows * 8, d.rows * 16, d.rows * 12);
        let words = sw + pw;
        let ctl = if d.manifest.sampler == Sampler::Breeze {
            [(t.top_k, words, n * 8), (t.top_k, words, 0)]
        } else {
            [(t.top_k, words, n * 4), (t.step, words + d.rows * 4, n * 4)]
        };
        for (h, at, len) in [
            (t.seed, 0, n * 8),
            (t.params, sw, n * 16),
            ctl[0],
            ctl[1],
            (t.hidden_row, words + d.rows * 8, n * 4),
        ] {
            if len == 0 {
                continue;
            }
            // SAFETY: the pinned stage is rewritten only after this call's synchronize.
            unsafe {
                self.be.memcpy_htod_async(
                    self.devp[usize::from(h)].base,
                    &bytes[at..at + len],
                    &self.stream,
                )?;
            }
        }
        self.be
            .memset_d8_async(p.arg.counters, 0, p.counter_bytes, &self.stream)?;
        let mut arg = p.arg;
        if let Some(outputs) = outputs {
            arg.tensors = outputs.tensors;
        }
        let mut params = [&mut arg as *mut DevProgram as *mut std::ffi::c_void];
        let object = self.depth_object(n);
        self.be.launch_cooperative(
            object.map_or(self.f, |o| o.function),
            object.map_or(self.grid, |o| o.grid),
            object.map_or(BLOCK, |o| o.block),
            object.map_or(self.smem, |o| o.smem),
            &mut params,
            Some(&self.stream),
        )?;
        let codes_at = sw + pw + ww;
        self.buckets
            .record(crate::obs::bucket::Family::Depth, width, n, None);
        self.depth_read_codes(d, codes_at, n * k * 4)?;
        let codes: &[u32] =
            bytemuck::cast_slice(&d.stage.as_slice()[codes_at..codes_at + n * k * 4]);
        for row in rows {
            out.extend_from_slice(&codes[row.slot * k..row.slot * k + k]);
        }
        Ok(())
    }

    /// Maya 2: cb0 for each row from the host controller over the backbone's logits, then the
    /// depth program samples codebooks `1..` from the row's hidden and cb0. A stopping row yields
    /// `[stop_class, 0, ..]`.
    fn maya2_launch(
        &mut self,
        d: &mut FishDepth,
        rows: &[FishRow],
        outputs: Option<DepthOutputs>,
        tick: Option<&mut super::CodecTick<'_>>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        use crate::tts::maya2::Tick;
        let width = rows.iter().map(|r| r.slot + 1).max().unwrap_or(0);
        if width > d.rows {
            return Err(reject(format!("no program covers slot {}", width - 1)));
        }
        // Packed: row i is the i-th live slot, planned by the live count. Else row = slot.
        let dense = match d.packed_rows.as_mut() {
            Some(p) => p.rank(rows.iter().map(|r| r.slot)),
            None => true,
        };
        let passes = match &d.packed_rows {
            Some(_) => d.plan.plan(rows.len()).len(),
            None => d.plan.single(width).len(),
        };
        let packed = d.packed_rows.is_some() && !(dense && passes == 1);
        if passes == 0 {
            return Err(reject(format!(
                "no program covers slot {}",
                width.saturating_sub(1)
            )));
        }
        let k = d.manifest.codebooks as usize;
        let vocab = self.vocab();
        let m = d.maya2.as_mut().unwrap();
        if rows
            .iter()
            .any(|r| m.slots.get(r.slot).is_none_or(Option::is_none))
        {
            return Err(reject("maya2 row on an unbound slot"));
        }
        let l = &self.devp[self.t_logits];
        let logits: &[u16] = if let Some(logits) = m.logits.as_mut() {
            // SAFETY: the pinned buffer is read only after this call's synchronize.
            unsafe {
                self.be.memcpy_dtoh_async(
                    &mut logits.as_mut_slice()[..width * vocab * 2],
                    outputs.map_or(l.base, |o| o.logits),
                    &self.stream,
                )?;
            }
            self.be.stream_synchronize(&self.stream)?;
            bytemuck::cast_slice(&logits.as_slice()[..width * vocab * 2])
        } else {
            &[]
        };
        let mut stops = Vec::with_capacity(rows.len());
        let sr = d.stage_rows;
        let (params, ctl, hrow, cb0) = (sr * 8, sr * 24, sr * 32, sr * 36);
        let row_of = |slot: usize| match (&d.packed_rows, packed) {
            (Some(p), true) => p.rank[slot] as usize,
            _ => slot,
        };
        if let Some(device) = m.device.as_mut() {
            let map: Vec<_> = rows
                .iter()
                .map(|row| super::control_sample::Row {
                    slot: row.slot as u32,
                    output: row_of(row.slot) as u32,
                    logits: row.slot as u32,
                })
                .collect();
            device.enqueue(
                &self.be,
                &self.stream,
                &map,
                outputs.map_or(l.base, |o| o.logits),
                vocab as u32,
                STOP_ROWS as u32,
                d.manifest.stop_class,
            )?;
        }
        {
            let s = depth_stage(&mut d.stage)?;
            for r in d.plan.windows().iter().flat_map(|w| {
                let a = w.start as usize;
                a..a + d.plan.capacity(w.program) as usize
            }) {
                s[ctl + r * 8..ctl + r * 8 + 8].fill(0);
                s[hrow + r * 4..hrow + r * 4 + 4]
                    .copy_from_slice(&((r % d.rows) as u32).to_le_bytes());
                s[cb0 + r * 4..cb0 + r * 4 + 4].fill(0);
                s[r * 8..r * 8 + 8].fill(0);
                for (j, v) in [m.depth.0, 1.0, 1.0, 1.0].iter().enumerate() {
                    let at = params + r * 16 + j * 4;
                    s[at..at + 4].copy_from_slice(&v.to_le_bytes());
                }
            }

            thread_local! {
                static MAYA2_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
            }

            let tick_code: Vec<(Tick, u32)> = if m.device.is_some() {
                Vec::new()
            } else if rows.len() > 1 {
                let mut active_indices = vec![usize::MAX; m.slots.len()];
                for (idx, row) in rows.iter().enumerate() {
                    active_indices[row.slot] = idx;
                }
                #[cfg(feature = "hf-tokenizer")]
                {
                    use rayon::prelude::*;
                    let by_slot: Vec<Option<(Tick, u32)>> = m
                        .slots
                        .par_iter_mut()
                        .enumerate()
                        .map(|(r, slot_opt)| {
                            let row_idx = active_indices[r];
                            if row_idx == usize::MAX {
                                return None;
                            }
                            let slot = slot_opt.as_mut().unwrap();
                            let tick = MAYA2_SCRATCH.with_borrow_mut(|scratch| {
                                slot.tick(&logits[r * vocab..r * vocab + STOP_ROWS], scratch)
                            });
                            let code = match tick {
                                Tick::Code(c) => c,
                                Tick::Stop => slot.last,
                            };
                            Some((tick, code))
                        })
                        .collect();
                    rows.iter().map(|row| by_slot[row.slot].unwrap()).collect()
                }
                #[cfg(not(feature = "hf-tokenizer"))]
                {
                    rows.iter()
                        .map(|row| {
                            let r = row.slot;
                            let slot = m.slots[r].as_mut().unwrap();
                            let tick = slot
                                .tick(&logits[r * vocab..r * vocab + STOP_ROWS], &mut m.scratch);
                            let code = match tick {
                                Tick::Code(c) => c,
                                Tick::Stop => slot.last,
                            };
                            (tick, code)
                        })
                        .collect()
                }
            } else {
                rows.iter()
                    .map(|row| {
                        let r = row.slot;
                        let slot = m.slots[r].as_mut().unwrap();
                        let tick =
                            slot.tick(&logits[r * vocab..r * vocab + STOP_ROWS], &mut m.scratch);
                        let code = match tick {
                            Tick::Code(c) => c,
                            Tick::Stop => slot.last,
                        };
                        (tick, code)
                    })
                    .collect()
            };

            for (index, row) in rows.iter().enumerate() {
                let (tick, code) = tick_code.get(index).copied().unwrap_or((Tick::Code(0), 0));
                let r = row_of(row.slot);
                stops.push(tick == Tick::Stop);
                s[ctl + r * 8..ctl + r * 8 + 4].copy_from_slice(&m.depth.1.to_le_bytes());
                s[ctl + r * 8 + 4..ctl + r * 8 + 8].copy_from_slice(&row.step.to_le_bytes());
                s[hrow + r * 4..hrow + r * 4 + 4].copy_from_slice(&row.hidden_row.to_le_bytes());
                s[cb0 + r * 4..cb0 + r * 4 + 4].copy_from_slice(&code.to_le_bytes());
                s[r * 8..r * 8 + 8].copy_from_slice(&row.seed.to_le_bytes());
            }
        }
        if let Some(tick) = tick.as_ref() {
            tick.begin_depth(&self.stream)?;
        }
        let started = std::time::Instant::now();
        if packed {
            self.pack_slot_memory(d)?;
        }
        for i in 0..passes {
            self.maya2_pass(d, d.plan.windows()[i], outputs, packed)?;
        }
        if let (Some(p), true) = (&d.packed_rows, packed) {
            let codes = self.devp[usize::from(d.manifest.tensors.frame_codes)].base;
            for (row, slot, n) in PackedRows::runs(&p.live) {
                self.be.memcpy_dtod_async(
                    codes + slot * p.codes_row,
                    p.codes.base + row * p.codes_row,
                    n * p.codes_row,
                    &self.stream,
                )?;
            }
        }
        let end = if packed {
            width
        } else {
            d.plan.capacity(d.plan.windows()[0].program) as usize
        };
        if let Some(device) = d.maya2.as_ref().and_then(|m| m.device.as_ref()) {
            device.finish(
                &self.be,
                &self.stream,
                self.devp[usize::from(d.manifest.tensors.frame_codes)].base,
                end,
                k as u32,
                d.manifest.stop_class,
            )?;
        }
        let codes_at = d.stage_rows * STAGE_CONTROL_BYTES;
        let mut depth_us = None;
        if let Some(tick) = tick {
            tick.end_depth(&self.stream)?;
            let source = d
                .maya2
                .as_ref()
                .and_then(|m| m.device.as_ref())
                .ok_or_else(|| reject("codec chain lost its device controller"))?
                .readback_codes
                .base;
            let bytes = end * k * 4;
            let pending = d
                .source
                .as_ref()
                .and_then(|owner| d.pool.as_mut()?.acquire(bytes, owner.clone()));
            if let Some(copy) = &pending {
                self.be
                    .memcpy_dtod_async(copy.address(), source, bytes as u64, &self.stream)?;
            }
            let result = tick.complete(
                &self.be,
                &self.stream,
                source,
                rows,
                d.manifest.stop_class,
                &mut depth_stage(&mut d.stage)?[codes_at..codes_at + bytes],
            );
            // The combined completion drains even on enqueue failure. Unproven completion leaks
            // the pending lease; its device memory must not be returned to the reuse pool.
            if result.is_err() {
                if self.be.stream_synchronize(&self.stream).is_err() {
                    if let Some(copy) = pending {
                        std::mem::forget(copy);
                    }
                    return result;
                }
            }
            d.captured = pending.map(|copy| unsafe { copy.retire() });
            result?;
            depth_us = Some(tick.depth_us()?);
        } else {
            self.depth_read_codes(d, codes_at, end * k * 4)?;
        }
        let us = depth_us.unwrap_or_else(|| started.elapsed().as_secs_f32() * 1e6);
        observe_plan(&mut d.plan, us);
        {
            use crate::obs::bucket::Family::Depth;
            self.buckets.record_demand(Depth, rows.len());
            for w in d.plan.windows() {
                let cap = d.plan.capacity(w.program) as usize;
                let live = rows.len().saturating_sub(w.start as usize).min(cap);
                self.buckets
                    .record_launch(Depth, cap, live, (passes == 1).then_some(us as u64));
            }
        }
        let m = d.maya2.as_mut().unwrap();
        let codes: &[u32] =
            bytemuck::cast_slice(&d.stage.as_slice()[codes_at..codes_at + end * k * 4]);
        for (row, &stop) in rows.iter().zip(&stops) {
            let slot = m.slots[row.slot].as_mut().unwrap();
            if if m.device.is_some() {
                codes[row.slot * k] == d.manifest.stop_class
            } else {
                stop
            } {
                out.push(d.manifest.stop_class);
                out.extend(std::iter::repeat_n(0, k - 1));
            } else {
                let c = &codes[row.slot * k..row.slot * k + k];
                if m.device.is_none() {
                    slot.emitted(c[0]);
                } else {
                    slot.last = c[0];
                }
                out.extend_from_slice(c);
            }
        }
        Ok(())
    }

    /// The packed twins of the slot memory, refreshed when the live slots or a bind changed.
    fn pack_slot_memory(&self, d: &mut FishDepth) -> Result<()> {
        let p = d.packed_rows.as_mut().unwrap();
        if p.held == p.generation && p.slots == p.live {
            return Ok(());
        }
        for (&h, twin) in d.manifest.slot_memory.iter().zip(&p.memory) {
            let memory = self.devp[usize::from(h)].base;
            for (row, slot, n) in PackedRows::runs(&p.live) {
                self.be.memcpy_dtod_async(
                    twin.base + row * p.memory_row,
                    memory + slot * p.memory_row,
                    n * p.memory_row,
                    &self.stream,
                )?;
            }
        }
        p.slots.clone_from(&p.live);
        p.held = p.generation;
        Ok(())
    }

    /// Upload one window's staged controls and launch its program; a packed window runs over the
    /// table of the packed twins at its start row.
    fn maya2_pass(
        &self,
        d: &FishDepth,
        w: crate::sched::row_plan::Window,
        outputs: Option<DepthOutputs>,
        packed: bool,
    ) -> Result<()> {
        let p = &d.programs[usize::from(w.program)];
        let (a, n) = (w.start as usize, p.rows as usize);
        let sr = d.stage_rows;
        let (params, ctl, hrow, cb0) = (sr * 8, sr * 24, sr * 32, sr * 36);
        let t = &d.manifest.tensors;
        let bytes = d.stage.as_slice();
        for (h, at, len) in [
            (t.seed, a * 8, n * 8),
            (t.params, params + a * 16, n * 16),
            (t.top_k, ctl + a * 8, n * 8),
            (t.hidden_row, hrow + a * 4, n * 4),
            (t.history, cb0 + a * 4, n * 4),
        ] {
            if h == t.history {
                if let Some(device) = d.maya2.as_ref().and_then(|m| m.device.as_ref()) {
                    self.be.memcpy_dtod_async(
                        self.devp[usize::from(h)].base,
                        device.codes.base + (a * 4) as u64,
                        len as u64,
                        &self.stream,
                    )?;
                    continue;
                }
            }
            // SAFETY: the pinned stage is rewritten only after the launch's synchronize.
            unsafe {
                self.be.memcpy_htod_async(
                    self.devp[usize::from(h)].base,
                    &bytes[at..at + len],
                    &self.stream,
                )?;
            }
        }
        self.be
            .memset_d8_async(p.arg.counters, 0, p.counter_bytes, &self.stream)?;
        let mut arg = p.arg;
        if let Some(outputs) = outputs {
            arg.tensors = outputs.tensors;
        }
        if packed {
            arg.tensors = d
                .packed_rows
                .as_ref()
                .ok_or_else(|| reject("packed depth window without its tables"))?
                .table(outputs.is_some(), w.start);
        }
        let mut args = [&mut arg as *mut DevProgram as *mut std::ffi::c_void];
        let speech = &d.maya2.as_ref().unwrap().speech;
        self.be.launch_cooperative(
            speech.f,
            self.grid,
            BLOCK,
            speech.smem,
            &mut args,
            Some(&self.stream),
        )
    }

    /// Measure every program the plan may pick, once, on idle rows (zeroed hidden and slot memory,
    /// the padded rows' controls): the plan's costs before any frame has run.
    pub(super) fn depth_calibrate(&mut self) -> Result<()> {
        let Some(mut d) = self.fish.take() else {
            return Ok(());
        };
        let r: Result<()> = (|| {
            let Some(m) = d.maya2.as_ref().filter(|_| d.plan.dynamic()) else {
                return Ok(());
            };
            let hidden = d.manifest.packed.as_ref().map(|p| usize::from(p.hidden));
            for h in d
                .manifest
                .slot_memory
                .iter()
                .map(|&h| usize::from(h))
                .chain(hidden)
            {
                let t = &self.devp[h];
                self.be
                    .memset_d8_async(t.base, 0, t.len as usize, &self.stream)?;
            }
            let depth = m.depth.0;
            {
                let s = depth_stage(&mut d.stage)?;
                let n = d.stage_rows;
                s[..n * STAGE_CONTROL_BYTES].fill(0);
                for r in 0..n {
                    let (params, hrow) = (n * 8 + r * 16, n * 32 + r * 4);
                    for (j, v) in [depth, 1.0, 1.0, 1.0].iter().enumerate() {
                        s[params + j * 4..params + j * 4 + 4].copy_from_slice(&v.to_le_bytes());
                    }
                    s[hrow..hrow + 4].copy_from_slice(&((r % d.rows) as u32).to_le_bytes());
                }
            }
            let started = std::time::Instant::now();
            let mut warm = true;
            for program in d.plan.candidates().collect::<Vec<_>>() {
                let w = crate::sched::row_plan::Window { program, start: 0 };
                // The cost a launch observes (`observe_plan`): its passes through the codes' read
                // back.
                let codes = self.devp[usize::from(d.manifest.tensors.frame_codes)].base;
                let at = d.stage_rows * STAGE_CONTROL_BYTES;
                let bytes = d.plan.capacity(program) as usize * d.manifest.codebooks as usize * 4;
                for _ in 0..1 + usize::from(std::mem::take(&mut warm)) {
                    self.be.stream_synchronize(&self.stream)?;
                    let t = std::time::Instant::now();
                    self.maya2_pass(&d, w, None, false)?;
                    // SAFETY: the stage buffer and the device codes outlive the drain below.
                    let read = unsafe {
                        self.be.memcpy_dtoh_async(
                            &mut depth_stage(&mut d.stage)?[at..at + bytes],
                            codes,
                            &self.stream,
                        )
                    };
                    self.be.stream_synchronize(&self.stream)?;
                    read?;
                    d.plan.observe(program, t.elapsed().as_secs_f32() * 1e6);
                }
                tracing::debug!(
                    rows = d.plan.capacity(program),
                    us = d.plan.cost_us(program),
                    "depth program cost"
                );
            }
            tracing::info!(
                ms = started.elapsed().as_millis() as u64,
                "depth plan costs measured"
            );
            Ok(())
        })();
        self.fish = Some(d);
        r
    }

    /// Whether a depth stage is loaded.
    pub fn has_depth_stage(&self) -> bool {
        self.fish.is_some()
    }

    /// Whether depth prompts may take packed prefill: the last prompt row is withheld and fed to the
    /// decode step, whose depth launch samples the first frame beside every other row's. Only when
    /// decode embeds that row as prefill does. The mux checks per-request overlays and binds a
    /// host controller before the first depth launch. CFG pairs keep their serial prefill tail.
    pub fn depth_packs(&self) -> bool {
        self.fish.is_some()
    }

    /// Depth packets without a compact output contract keep their withheld prompt tail.
    pub fn pf_compact(&self) -> bool {
        self.has_packed_terminal() && (!self.has_depth_stage() || self.packed_depth_enabled())
    }

    pub fn packed_depth_enabled(&self) -> bool {
        self.fish.as_ref().is_some_and(|d| d.compact.is_some())
    }

    pub fn depth_prompt_tail_can_decode(&self, token: u32) -> bool {
        self.fish
            .as_ref()
            .is_some_and(|d| prompt_token_matches_decode(&d.manifest, token))
    }

    pub(super) fn depth_embedding_token(&self) -> Option<u32> {
        self.fish.as_ref()?.manifest.packed.as_ref()?.decode_token
    }

    pub(super) fn token_input_vocab(&self) -> usize {
        self.fish
            .as_ref()
            .and_then(|d| d.manifest.packed.as_ref())
            .map_or(self.vocab, |p| p.input_vocab as usize)
    }

    pub fn stage_depth_decode_codes(&self, plan: &plow_asset::token_batch::Plan) -> Result<()> {
        let d = self.fish.as_ref().ok_or_else(|| reject("not enabled"))?;
        let pitch = u64::from(d.manifest.codebooks) * 4;
        let t = &d.manifest.tensors;
        for (span, phase) in plan.spans.iter().zip(&plan.phases) {
            match phase {
                plow_asset::token_batch::Phase::Prefill => {}
                plow_asset::token_batch::Phase::Decode if span.n_rows == 1 => {
                    self.be.memcpy_dtod_async(
                        self.devp[t.prompt_codes as usize].base + u64::from(span.row0) * pitch,
                        self.devp[t.frame_codes as usize].base + u64::from(span.slot) * pitch,
                        pitch,
                        &self.stream,
                    )?;
                }
                _ => return Err(reject("speech token batch requires single-row decode")),
            }
        }
        Ok(())
    }

    /// Seed `slot`'s decode frame input (`in.fish.dcodes[slot]`) with a withheld prompt row's
    /// codes (`codebooks` entries; missing = 0) and start its sampling history.
    pub fn fish_seed_slot(&mut self, slot: usize, codes: &[u32]) -> Result<()> {
        self.fish_seed_slots(&[(slot, codes)])
    }

    pub fn fish_seed_slots(&mut self, seeds: &[(usize, &[u32])]) -> Result<()> {
        if seeds.is_empty() {
            return Ok(());
        }
        let mut result = self.fish_seed_slots_inner(seeds);
        if result.is_err() {
            if let Err(error) = self.be.stream_synchronize(&self.stream) {
                self.quarantine_depth_source();
                #[cfg(target_os = "linux")]
                let error = self.be.quarantine_staging(&error);
                result = Err(error);
            }
        }
        self.note_step_result(result.is_err());
        result
    }

    fn fish_seed_slots_inner(&mut self, seeds: &[(usize, &[u32])]) -> Result<()> {
        let d = self.fish.as_mut().ok_or_else(|| reject("not enabled"))?;
        let k = d.manifest.codebooks as usize;
        let at = d.stage_rows * STAGE_CONTROL_BYTES;
        let stage = depth_stage(&mut d.stage)?
            .get_mut(at..)
            .ok_or_else(|| reject("seed staging missing"))?;
        let bytes = seed_frame_codes(stage, seeds, self.batch, k)?;
        let h = usize::from(d.manifest.tensors.frame_codes);
        if self.devp[h].len < (self.batch * k * 4) as u64 {
            return Err(reject("seed tensor smaller than its slots"));
        }
        let stage = &d.stage.as_slice()[at..at + bytes];
        let mut row = 0;
        for run in seeds.chunk_by(|a, b| b.0 == a.0 + 1) {
            let slot = run[0].0;
            let end = row + run.len();
            // SAFETY: validated slot ranges; pinned staging survives errors and is unchanged
            // until every upload completes at the shared stream synchronization.
            unsafe {
                self.be.memcpy_htod_async(
                    self.devp[h].base + (slot * k * 4) as u64,
                    &stage[row * k * 4..end * k * 4],
                    &self.stream,
                )?;
            }
            row = end;
        }
        self.be.stream_synchronize(&self.stream)?;
        for &(slot, _) in seeds {
            self.fish_reset_slot(slot)?;
        }
        Ok(())
    }

    /// The row of `act.hn` holding the last serial prefill's terminal hidden.
    pub fn prefill_terminal_row(&self) -> u32 {
        self.pf_terminal_row
    }

    /// Write prompt frame codes (`[rows][codebooks]`, row = prompt position) before a prefill.
    pub fn fish_prompt_codes(&mut self, codes: &[u32]) -> Result<()> {
        let d = self.fish.as_ref().ok_or_else(|| reject("not enabled"))?;
        let h = &self.devp[usize::from(d.manifest.tensors.prompt_codes)];
        if codes.len() as u64 * 4 > h.len {
            return Err(reject("prompt codes exceed the context"));
        }
        self.be.upload(h, 0, bytemuck::cast_slice(codes))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        inverse_rows, prompt_token_matches_decode, seed_frame_codes, Manifest, SpeakerMemory,
    };
    use std::sync::Arc;

    #[test]
    fn failed_depth_transfer_retains_all_host_sources_after_drop() {
        use super::{CompactDepth, DeviceMem, FishDepth, Loaded};
        let stage = Arc::new(vec![0u8; 64]);
        let index = Arc::new(vec![0u8; 16]);
        let source = Arc::new(vec![0u32; 4]);
        let owners = [Arc::downgrade(&stage), Arc::downgrade(&index)];
        let frame_source = Arc::downgrade(&source);
        let d = FishDepth {
            manifest: serde_json::from_str(
                r#"{"version":1,"rows":[1],"codebooks":2,"semantic_base":100,
                "semantic_tokens":10,"stop_class":10,"ras_window":0,
                "tensors":{"params":0,"top_k":1,"seed":2,"step":3,"history":4,
                           "hidden_row":5,"frame_codes":6,"prompt_codes":7}}"#,
            )
            .unwrap(),
            programs: Vec::new(),
            stage,
            rows: 1,
            maya2: None,
            plan: crate::sched::row_plan::RowPlan::new(
                &[],
                0,
                &crate::sched::row_plan::Mode::Cover,
            ),
            stage_rows: 1,
            packed_rows: None,
            compact: Some(CompactDepth {
                remap: Loaded {
                    rows: 1,
                    // SAFETY: DevProgram contains only integers; this fixture never launches it.
                    arg: unsafe { std::mem::zeroed() },
                    counter_bytes: 0,
                    host_insts: vec![],
                    _tables: Vec::new(),
                },
                index: DeviceMem::view(0, 0),
                host_index: index,
                _remap_tensors: DeviceMem::view(0, 0),
                depth_tensors: DeviceMem::view(0, 0),
                logits: None,
            }),
            source: Some(source),
            pool: None,
            retain_output: false,
            captured: None,
            pdl: None,
        };
        d.quarantine();
        drop(d);
        for owner in owners {
            assert!(owner.upgrade().is_some(), "unretired host source was freed");
        }
        assert!(frame_source.upgrade().is_some());
    }

    #[test]
    fn native_prompt_tail_requires_the_declared_embedding_semantics() {
        let mut m: Manifest = serde_json::from_str(
            r#"{"version":1,"rows":[1],"codebooks":2,"semantic_base":100,
            "semantic_tokens":10,"stop_class":10,"ras_window":0,
            "packed":{"version":1,"input_vocab":120,"backbone_logits":true,
                      "hidden":8,"decode_token":100},
            "tensors":{"params":0,"top_k":1,"seed":2,"step":3,"history":4,
                       "hidden_row":5,"frame_codes":6,"prompt_codes":7}}"#,
        )
        .unwrap();
        for token in [0, 99, 110, 119, 120, u32::MAX] {
            assert!(!prompt_token_matches_decode(&m, token));
        }
        for token in [100, 103, 109] {
            assert!(prompt_token_matches_decode(&m, token));
        }
        m.packed.as_mut().unwrap().decode_token = None;
        for token in [0, 99, 100, 109, 110, 119] {
            assert!(prompt_token_matches_decode(&m, token));
        }
        assert!(!prompt_token_matches_decode(&m, 120));
        m.packed = None;
        assert!(!prompt_token_matches_decode(&m, 100));
    }

    #[test]
    fn compact_depth_remap_preserves_permuted_slots_and_source_rows() {
        let mut index = [0; 5];
        inverse_rows(&mut index, &[3, 0, 2]).unwrap();
        assert_eq!(index, [1, 0, 2, 0, 0]);
        let compact = [[31, 32], [11, 12], [21, 22]];
        let slots = index.map(|r| compact[r as usize]);
        assert_eq!(slots[0], [11, 12]);
        assert_eq!(slots[2], [21, 22]);
        assert_eq!(slots[3], [31, 32]);
        assert_eq!(compact[0], [31, 32]);
        assert!(inverse_rows(&mut index, &[0, 0]).is_err());
        assert!(inverse_rows(&mut index, &[5]).is_err());
        assert!(inverse_rows(&mut index, &[]).is_err());
    }

    #[test]
    fn speaker_memory_retains_identity_and_distinguishes_null_and_uninitialized() {
        let memory: Arc<[f32]> = Arc::from([1.0, 2.0]);
        let same = Arc::clone(&memory);
        let other: Arc<[f32]> = Arc::from([1.0, 2.0]);
        let mut bound = SpeakerMemory::Voice(memory);
        assert!(bound.matches(Some(&same)));
        assert!(!bound.matches(Some(&other)));
        assert!(!bound.matches(None));
        bound = SpeakerMemory::Unbound;
        assert!(!bound.matches(Some(&same)));
        assert!(!bound.matches(None));
        bound = SpeakerMemory::Null;
        assert!(bound.matches(None));
        assert!(!bound.matches(Some(&same)));
    }

    #[test]
    fn frame_seed_staging_preserves_sparse_slot_order_and_zero_pads_short_rows() {
        let mut stage = [0xff; 48];
        let seeds: [(usize, &[u32]); 3] = [(0, &[11, 12]), (3, &[]), (7, &[71])];
        let bytes = seed_frame_codes(&mut stage, &seeds, 8, 2).unwrap();
        assert_eq!(bytes, 24);
        let words: Vec<_> = stage[..bytes]
            .chunks_exact(4)
            .map(|b| u32::from_ne_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(words, [11, 12, 0, 0, 71, 0]);
        assert_eq!(stage[bytes..], [0xff; 24]);
        assert_eq!(seed_frame_codes(&mut stage, &[], 8, 2).unwrap(), 0);
    }

    #[test]
    fn frame_seed_staging_rejects_invalid_batches_before_writing() {
        let cases: &[&[(usize, &[u32])]] = &[
            &[(0, &[1, 2, 3])],
            &[(8, &[1])],
            &[(1, &[1]), (1, &[2])],
            &[(2, &[1]), (0, &[2])],
        ];
        for seeds in cases {
            let mut stage = [0xaa; 32];
            assert!(seed_frame_codes(&mut stage, seeds, 8, 2).is_err());
            assert_eq!(stage, [0xaa; 32]);
        }
        let mut stage = [0xaa; 4];
        assert!(seed_frame_codes(&mut stage, &[(0, &[1])], 8, 2).is_err());
        assert_eq!(stage, [0xaa; 4]);
        assert!(seed_frame_codes(&mut stage, &[(0, &[])], 8, 0).is_err());
        assert!(seed_frame_codes(&mut stage, &[], 8, 65).is_err());
    }
}

/// The plan mode a packet runs under. Only the Maya 2 launch runs windows (the Fish launch keeps
/// the covering program), and `auto` plans only over programs emitted to be combined
/// (`Manifest::planned_rows`): programs of different capacities can take different arithmetic
/// routes, so an earlier packet keeps the covering program it was qualified with. An explicit
/// capacity list still applies.
fn plan_mode(
    mode: crate::sched::row_plan::Mode,
    maya2: bool,
    planned: bool,
) -> crate::sched::row_plan::Mode {
    use crate::sched::row_plan::Mode;
    match mode {
        Mode::Only(caps) if maya2 => Mode::Only(caps),
        Mode::Auto if maya2 && planned => Mode::Auto,
        _ => Mode::Cover,
    }
}

/// A launch of `plan`'s windows took `us` from staging done to codes read back: each program's
/// cost takes its share, in proportion to the estimates, so a plan of several windows corrects
/// its programs' costs as a single one does.
fn observe_plan(plan: &mut crate::sched::row_plan::RowPlan, us: f32) {
    let n = plan.windows().len();
    let estimate: f32 = plan.windows().iter().map(|w| plan.cost_us(w.program)).sum();
    let shares: smallvec::SmallVec<[(u16, f32); 8]> = plan
        .windows()
        .iter()
        .map(|w| {
            let share = if estimate > 0.0 {
                plan.cost_us(w.program) / estimate
            } else {
                1.0 / n as f32
            };
            (w.program, us * share)
        })
        .collect();
    for (program, us) in shares {
        plan.observe(program, us);
    }
}

#[cfg(test)]
#[path = "fish_depth_tests.rs"]
mod packed_tests;

impl GpuEngine {
    pub(super) fn prepare_handoff_depth(
        &self,
        (blob, raw): (&DevBlob, &[u8]),
        index: usize,
    ) -> Result<super::handoff_causal::PreparedCausalProgram> {
        let depth = self
            .fish
            .as_ref()
            .ok_or_else(|| reject("no auxiliary depth programs"))?;
        let speech = &depth
            .maya2
            .as_ref()
            .ok_or_else(|| reject("unsupported auxiliary sampler ABI"))?
            .speech;
        let bytes = blob
            .reserved_metadata(raw, plow_asset::fish_depth::PROGRAMS_SECTION)?
            .ok_or_else(|| reject("missing native auxiliary section"))?;
        let section =
            plow_asset::aux_program::parse(bytes, self.grid, self.devp.len()).map_err(reject)?;
        let native = section
            .programs
            .get(index)
            .ok_or_else(|| reject("invalid auxiliary program index"))?;
        let loaded = depth
            .programs
            .get(index)
            .ok_or_else(|| reject("auxiliary program not prepared"))?;
        if native.gq_seg_ofs.len() != 2
            || super::pod_bytes(&native.insts) != super::pod_bytes(&loaded.host_insts)
            || loaded.arg.tensors != self.d_tens.base
        {
            return Err(reject(
                "auxiliary program or table differs from native packet",
            ));
        }
        Ok(super::handoff_causal::PreparedCausalProgram {
            argument: loaded.arg,
            function: speech.f,
            grid: self.grid,
            block: BLOCK,
            shared_bytes: speech.smem,
            counter_bytes: loaded.counter_bytes,
            rows: loaded.rows as usize,
        })
    }

    pub(super) fn resolve_handoff_depth_kernel(
        &self,
        symbol: &str,
        capability: &str,
        value: u32,
    ) -> Result<KernelFn> {
        let module = &self
            .fish
            .as_ref()
            .and_then(|d| d.maya2.as_ref())
            .ok_or_else(|| reject("no native auxiliary module"))?
            .speech
            ._module;
        if self.be.module_global_u32(module, capability)? != Some(value) {
            return Err(reject("native auxiliary capability mismatch"));
        }
        self.be.get_function(module, symbol)
    }
}
