//! TPU program set: prebuilt executables over a buffer table (docs/arch/32-tpu-backend.md §6.2).
//!
//! Each object's signature lists every argument in call order with a kind. Weights are uploaded
//! once and shared by every object; state is full capacity, donated on each launch and replaced
//! by the aliased result; step inputs are written by the host for one launch.

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::asset::Checkpoint;
use crate::device::pjrt::{Buf, ElemTy, Event, Exec, HbmReservation, PjrtDevice};
use crate::{Result, RuntimeError};

pub use plow_asset::tpu_object::{ArgKind, ArgSig, ObjectSig, WeightPart};
use plow_asset::tpu_object::{ObjectSet, OBJECT_SET};

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path).map_err(|source| RuntimeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|source| RuntimeError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// SHA-256 of the paired `model.pkt` in `objects` or its parent bundle directory, if present.
fn paired_packet_hash(objects: &Path) -> Result<Option<String>> {
    for cand in [
        Some(objects.join("model.pkt")),
        objects.parent().map(|p| p.join("model.pkt")),
    ]
    .into_iter()
    .flatten()
    {
        if cand.is_file() {
            return Ok(Some(sha256_file(&cand)?));
        }
    }
    Ok(None)
}

/// Non-state output index of `out.logits` when `sig` exposes readable softcapped logits.
fn logits_out_idx(sig: &ObjectSig) -> Option<(usize, usize, &'static str)> {
    if sig.vocab == 0 {
        return None;
    }
    let dtype = match sig.logits_dtype.as_deref() {
        Some("bf16") => "bf16",
        Some("f32") => "f32",
        _ => return None,
    };
    let mut out_idx = 0usize;
    for name in &sig.results {
        let is_state = sig
            .args
            .iter()
            .any(|a| a.kind == ArgKind::State && a.name == *name);
        if is_state {
            continue;
        }
        if name == "out.logits" {
            return Some((out_idx, sig.vocab, dtype));
        }
        out_idx += 1;
    }
    None
}

fn elem(dtype: &str) -> Result<ElemTy> {
    Ok(match dtype {
        "bf16" => ElemTy::Bf16,
        "f32" => ElemTy::F32,
        "s32" => ElemTy::S32,
        "u32" => ElemTy::U32,
        "u8" => ElemTy::U8,
        "s8" => ElemTy::S8,
        "f8e4m3fn" => ElemTy::F8E4M3FN,
        "f8e4m3b11fnuz" => ElemTy::F8E4M3B11FNUZ,
        other => {
            return Err(RuntimeError::Rejected(format!(
                "tpu object dtype {other:?} is not supported"
            )))
        }
    })
}

fn bytes_of(sig: &ArgSig) -> Result<usize> {
    let mut n: usize = 1;
    for &d in &sig.shape {
        let d = usize::try_from(d).map_err(|_| {
            RuntimeError::Rejected(format!("tpu arg {} has negative dimension {d}", sig.name))
        })?;
        n = n.checked_mul(d).ok_or_else(|| {
            RuntimeError::Rejected(format!(
                "tpu arg {} shape {:?} overflows element count",
                sig.name, sig.shape
            ))
        })?;
    }
    n.checked_mul(elem(&sig.dtype)?.bytes()).ok_or_else(|| {
        RuntimeError::Rejected(format!(
            "tpu arg {} shape {:?} overflows byte count",
            sig.name, sig.shape
        ))
    })
}

#[derive(Clone, Copy)]
enum Binding {
    Weight(usize),
    State(usize),
    Step(usize),
}

struct StateSlot {
    buf: Option<Buf>,
    dtype: ElemTy,
    shape: Vec<i64>,
    bytes: usize,
}

struct Program {
    bindings: Vec<Binding>,
    non_donatable: Vec<i64>,
    step_names: Vec<String>,
    aliases: Vec<Option<usize>>,
    sig: ObjectSig,
    exec: Exec,
}

/// One packet's objects, weights and state on one PJRT device.
pub struct TpuPrograms {
    dev: PjrtDevice,
    device: usize,
    hbm: HbmReservation,
    weights: Vec<Buf>,
    weight_meta: HashMap<String, (usize, String, Vec<i64>, Vec<WeightPart>)>,
    state_ids: HashMap<String, usize>,
    state: Vec<StateSlot>,
    programs: Vec<Program>,
    tally: std::cell::RefCell<Tally>,
}

/// Where device time goes, per program: launches and the time from each launch to its token
/// read (or to the next launch, for a program whose result is not read). Logged at debug level
/// every [`Tally::EVERY`].
#[derive(Default)]
struct Tally {
    open: Option<(usize, std::time::Instant)>,
    by_program: Vec<(u64, std::time::Duration)>,
    since: Option<std::time::Instant>,
}

impl Tally {
    const EVERY: std::time::Duration = std::time::Duration::from_secs(10);

    fn close(&mut self) {
        if let Some((program, at)) = self.open.take() {
            if self.by_program.len() <= program {
                self.by_program.resize(program + 1, Default::default());
            }
            let e = &mut self.by_program[program];
            e.0 += 1;
            e.1 += at.elapsed();
        }
    }

    fn report(&mut self, programs: &[Program]) {
        let since = *self.since.get_or_insert_with(std::time::Instant::now);
        if since.elapsed() < Self::EVERY {
            return;
        }
        let wall = since.elapsed().as_secs_f64();
        let mut lines: Vec<String> = Vec::new();
        let mut busy = 0.0;
        for (i, (n, d)) in self.by_program.iter().enumerate().filter(|(_, e)| e.0 > 0) {
            busy += d.as_secs_f64();
            lines.push(format!(
                "{} x{} {:.0}ms",
                programs[i].sig.program,
                n,
                d.as_secs_f64() * 1e3
            ));
        }
        tracing::debug!(
            wall_s = format!("{wall:.1}"),
            busy = format!("{:.0}%", 100.0 * busy / wall),
            launches = %lines.join(", "),
            "tpu: device time by program"
        );
        self.by_program.clear();
        self.since = Some(std::time::Instant::now());
    }
}

fn validate_variant_signatures<'a>(sigs: impl Iterator<Item = &'a ObjectSig>) -> Result<()> {
    let mut names = std::collections::HashSet::new();
    let mut expected_weights = None;
    for sig in sigs {
        if !names.insert(&sig.program) || sig.args.iter().any(|arg| arg.kind == ArgKind::State) {
            return Err(RuntimeError::Rejected(format!(
                "shared TPU inventories need distinct stateless programs: {}",
                sig.program
            )));
        }
        let weights: HashMap<_, _> = sig
            .args
            .iter()
            .filter(|arg| arg.kind == ArgKind::Weight)
            .map(|arg| (arg.name.as_str(), arg))
            .collect();
        if expected_weights.get_or_insert_with(|| weights.clone()) != &weights {
            return Err(RuntimeError::Rejected(format!(
                "TPU variant {} has different checkpoint bindings",
                sig.program
            )));
        }
    }
    Ok(())
}

impl TpuPrograms {
    /// Load every `<name>.json` + `<name>.tpx` pair in `objects`, upload the weights they name
    /// from `checkpoint`, and create zeroed state. All objects must agree on each state tensor.
    pub fn load(
        dev: PjrtDevice,
        device: usize,
        objects: &Path,
        checkpoint: &Checkpoint,
    ) -> Result<Self> {
        Self::load_variants(dev, device, &[objects], checkpoint)
    }

    /// Load separately compiled stateless widths of one checkpoint into a shared weight pool.
    /// A single inventory can also contain the usual stateful programs.
    pub fn load_variants(
        dev: PjrtDevice,
        device: usize,
        inventories: &[&Path],
        checkpoint: &Checkpoint,
    ) -> Result<Self> {
        if inventories.is_empty() {
            return Err(RuntimeError::Rejected(
                "TPU load needs an object inventory".into(),
            ));
        }
        let mut sigs = Vec::new();
        for &objects in inventories {
            sigs.extend(Self::read_inventory(&dev, objects)?);
        }
        if inventories.len() > 1 {
            validate_variant_signatures(sigs.iter().map(|(sig, _, _)| sig))?;
        }
        // Compute total persistent HBM (weights + state) up front and reserve against the
        // process-wide device ledger before uploading any buffers.
        let mut seen_weight_bytes: HashMap<&str, u64> = HashMap::new();
        let mut seen_state_bytes: HashMap<&str, u64> = HashMap::new();
        for (sig, _, _) in &sigs {
            for a in &sig.args {
                match a.kind {
                    ArgKind::Weight => {
                        if !seen_weight_bytes.contains_key(a.name.as_str()) {
                            seen_weight_bytes.insert(a.name.as_str(), bytes_of(a)? as u64);
                        }
                    }
                    ArgKind::State => {
                        if !seen_state_bytes.contains_key(a.name.as_str()) {
                            seen_state_bytes.insert(a.name.as_str(), bytes_of(a)? as u64);
                        }
                    }
                    ArgKind::Step => {}
                }
            }
        }
        let persistent_bytes: u64 = seen_weight_bytes
            .values()
            .chain(seen_state_bytes.values())
            .try_fold(0u64, |acc, &b| acc.checked_add(b))
            .ok_or_else(|| RuntimeError::Oom("tpu persistent HBM total overflows u64".into()))?;
        let hbm = dev.reserve_hbm(device, persistent_bytes)?;
        let mut this = Self {
            tally: Default::default(),
            dev,
            device,
            hbm,
            weights: Vec::new(),
            weight_meta: HashMap::new(),
            state: Vec::new(),
            state_ids: HashMap::new(),
            programs: Vec::new(),
        };
        let mut state_shape: HashMap<String, (String, Vec<i64>)> = HashMap::new();
        let mut zero_scratch: Vec<u8> = Vec::new();
        for (sig, tpx, want_sha) in sigs {
            let mut bindings = Vec::with_capacity(sig.args.len());
            let mut non_donatable = Vec::new();
            let mut step_names = Vec::new();
            let mut aliases = vec![None; sig.results.len()];
            for (arg_idx, a) in sig.args.iter().enumerate() {
                bindings.push(match a.kind {
                    ArgKind::Weight => {
                        non_donatable.push(arg_idx as i64);
                        Binding::Weight(this.bind_weight(a, checkpoint)?)
                    }
                    ArgKind::State => {
                        let seen = state_shape
                            .entry(a.name.clone())
                            .or_insert_with(|| (a.dtype.clone(), a.shape.clone()));
                        if seen.0 != a.dtype || seen.1 != a.shape {
                            return Err(RuntimeError::Rejected(format!(
                                "tpu object {} declares state {} as {} {:?}, another object as {} {:?}",
                                sig.program, a.name, a.dtype, a.shape, seen.0, seen.1
                            )));
                        }
                        if a.result.and_then(|r| sig.results.get(r)) != Some(&a.name) {
                            return Err(RuntimeError::Rejected(format!(
                                "tpu object {}: state {} has no aliased result",
                                sig.program, a.name
                            )));
                        }
                        let id = if let Some(&id) = this.state_ids.get(&a.name) {
                            id
                        } else {
                            let bytes = bytes_of(a)?;
                            let dtype = elem(&a.dtype)?;
                            if zero_scratch.len() < bytes {
                                zero_scratch.resize(bytes, 0);
                            }
                            let buf = this.dev.buffer_from_host(
                                device,
                                dtype,
                                &a.shape,
                                &zero_scratch[..bytes],
                            )?;
                            let id = this.state.len();
                            this.state_ids.insert(a.name.clone(), id);
                            this.state.push(StateSlot { buf: Some(buf), dtype, shape: a.shape.clone(), bytes });
                            id
                        };
                        aliases[a.result.unwrap()] = Some(id);
                        Binding::State(id)
                    }
                    ArgKind::Step => {
                        non_donatable.push(arg_idx as i64);
                        step_names.push(a.name.clone());
                        Binding::Step(step_names.len() - 1)
                    }
                });
            }
            let blob = std::fs::read(&tpx).map_err(|source| RuntimeError::Io {
                path: tpx.clone(),
                source,
            })?;
            if !want_sha.is_empty() {
                let got_sha = sha256_hex(&blob);
                if got_sha != want_sha {
                    return Err(RuntimeError::Rejected(format!(
                        "tpu object {}: {} sha256 {got_sha} does not match {OBJECT_SET} ({want_sha})",
                        sig.program,
                        tpx.display()
                    )));
                }
            }
            let exec = this.dev.load(&blob)?;
            if exec.num_outputs() != sig.results.len() {
                return Err(RuntimeError::Rejected(format!(
                    "tpu object {} has {} results, its signature lists {}",
                    sig.program,
                    exec.num_outputs(),
                    sig.results.len()
                )));
            }
            this.programs.push(Program {
                sig,
                exec,
                bindings,
                non_donatable,
                step_names,
                aliases,
            });
        }
        // Drain pipelined H2D uploads once so load timings reflect resident weights/state.
        if let Some(last) = this
            .state
            .last()
            .and_then(|s| s.buf.as_ref())
            .or_else(|| this.weights.last())
        {
            this.dev.wait_ready(last)?;
        }
        Ok(this)
    }

    fn read_inventory(
        dev: &PjrtDevice,
        objects: &Path,
    ) -> Result<Vec<(ObjectSig, std::path::PathBuf, String)>> {
        let io = |path: &Path, source| RuntimeError::Io {
            path: path.to_path_buf(),
            source,
        };
        let record = objects.join(OBJECT_SET);
        if !record.exists() {
            return Err(RuntimeError::Rejected(format!(
                "tpu objects in {}: missing {OBJECT_SET} (build with plowc tpu-build)",
                objects.display()
            )));
        }
        let text = std::fs::read(&record).map_err(|e| io(&record, e))?;
        let set: ObjectSet =
            serde_json::from_slice(&text).map_err(|source| RuntimeError::Json {
                path: record.clone(),
                source,
            })?;
        set.validate_entries().map_err(RuntimeError::Rejected)?;
        let pipeline = objects.join("asr.json");
        if (pipeline.exists() || set.asr_sha256.is_some())
            && set.asr_sha256.as_deref() != Some(&sha256_file(&pipeline)?)
        {
            return Err(RuntimeError::Rejected(
                "ASR pipeline differs from the TPU build record; rebuild the object set".into(),
            ));
        }
        let init_args = std::env::var("LIBTPU_INIT_ARGS").unwrap_or_default();
        let pkt_hash = paired_packet_hash(objects)?;
        if let Some(why) = set.key.refuses(
            &dev.platform_version()?,
            dev.api_version(),
            Some(dev.lib_sha256()),
            Some(&init_args),
            pkt_hash.as_deref(),
        ) {
            return Err(RuntimeError::Rejected(format!(
                "tpu objects in {}: {why}",
                objects.display()
            )));
        }
        let mut sigs = Vec::new();
        let mut sorted = set.objects.clone();
        sorted.sort_by(|a, b| a.program.cmp(&b.program));
        for entry in sorted {
            let path = objects.join(format!("{}.json", entry.program));
            let text = std::fs::read(&path).map_err(|e| io(&path, e))?;
            if entry
                .signature_sha256
                .as_ref()
                .is_some_and(|hash| *hash != sha256_hex(&text))
            {
                return Err(RuntimeError::Rejected(format!(
                    "{} signature differs from the TPU build record",
                    entry.program
                )));
            }
            let sig: ObjectSig =
                serde_json::from_slice(&text).map_err(|source| RuntimeError::Json {
                    path: path.clone(),
                    source,
                })?;
            if sig.program != entry.program {
                return Err(RuntimeError::Rejected(format!(
                    "{} signature names {}",
                    entry.program, sig.program
                )));
            }
            sig.validate().map_err(RuntimeError::Rejected)?;
            sigs.push((
                sig,
                objects.join(format!("{}.tpx", entry.program)),
                entry.tpx_sha256,
            ));
        }
        Ok(sigs)
    }

    pub fn persistent_bytes(&self) -> u64 {
        self.hbm.bytes()
    }

    fn bind_weight(&mut self, a: &ArgSig, checkpoint: &Checkpoint) -> Result<usize> {
        if let Some((id, dt, sh, parts)) = self.weight_meta.get(&a.name) {
            if *dt != a.dtype || *sh != a.shape || *parts != a.parts {
                return Err(RuntimeError::Rejected(format!(
                    "weight {} disagrees across objects ({} {:?} vs {} {:?})",
                    a.name, a.dtype, a.shape, dt, sh
                )));
            }
            return Ok(*id);
        }
        let want: Vec<usize> = a
            .shape
            .iter()
            .map(|&d| {
                usize::try_from(d).map_err(|_| {
                    RuntimeError::Rejected(format!("weight {} has negative dimension {d}", a.name))
                })
            })
            .collect::<Result<_>>()?;
        let refuse = |why: String| RuntimeError::Rejected(format!("weight {}: {why}", a.name));
        let total = bytes_of(a)?;
        let assembled;
        let bytes = if a.parts.is_empty() {
            let (bytes, shape) = checkpoint
                .tensor_ex(&a.name)
                .ok_or_else(|| refuse("not in the checkpoint".into()))?;
            if shape != want.as_slice() || bytes.len() != total {
                return Err(refuse(format!(
                    "checkpoint is {shape:?} ({} bytes), object wants {} {:?}",
                    bytes.len(),
                    a.dtype,
                    a.shape
                )));
            }
            bytes
        } else {
            let mut parts = Vec::with_capacity(a.parts.len());
            for p in &a.parts {
                let (bytes, shape) = checkpoint
                    .tensor_ex(&p.name)
                    .ok_or_else(|| refuse(format!("part {} is not in the checkpoint", p.name)))?;
                parts.push((bytes, shape, p.transposed));
            }
            let elem_bytes = elem(&a.dtype)?.bytes();
            assembled = concat_parts(&parts, &want, elem_bytes).map_err(refuse)?;
            &assembled[..]
        };
        let buf = self
            .dev
            .buffer_from_host(self.device, elem(&a.dtype)?, &a.shape, bytes)?;
        let id = self.weights.len();
        self.weights.push(buf);
        self.weight_meta.insert(
            a.name.clone(),
            (id, a.dtype.clone(), a.shape.clone(), a.parts.clone()),
        );
        Ok(id)
    }

    pub fn program(&self, name: &str) -> Option<usize> {
        self.programs.iter().position(|p| p.sig.program == name)
    }

    pub fn signature(&self, program: usize) -> &ObjectSig {
        &self.programs[program].sig
    }

    pub(crate) fn state_id(&self, name: &str) -> Option<usize> {
        self.state_ids.get(name).copied()
    }

    /// Exchange validated, shape-identical slot buffers without moving device data.
    pub(crate) fn swap_states(&mut self, pairs: &[(usize, usize)]) {
        for &(from, to) in pairs {
            self.state.swap(from,to);
        }
    }

    pub(crate) fn swap_banks(&mut self, a: &[(usize, usize)], b: &[(usize, usize)]) {
        for (&(scalar, left), &(other, right)) in a.iter().zip(b) {
            debug_assert_eq!(scalar, other);
            self.state.swap(left, right);
        }
    }

    /// Overwrite a whole state tensor from the host.
    pub fn write_state(
        &mut self,
        name: &str,
        ty: ElemTy,
        dims: &[i64],
        bytes: &[u8],
    ) -> Result<()> {
        let &id = self
            .state_ids
            .get(name)
            .ok_or_else(|| RuntimeError::Rejected(format!("tpu packet has no state {name}")))?;
        let slot = &self.state[id];
        if ty != slot.dtype || dims != slot.shape.as_slice() || bytes.len() != slot.bytes {
            return Err(RuntimeError::Rejected(format!(
                "tpu state {name} expects {:?} {:?} ({} bytes), got {:?} {:?} ({} bytes)",
                slot.dtype,
                slot.shape,
                slot.bytes,
                ty,
                dims,
                bytes.len()
            )));
        }
        let buf = self.dev.buffer_from_host(self.device, ty, dims, bytes)?;
        self.state[id].buf = Some(buf);
        Ok(())
    }

    /// Enqueue one launch. State is donated and replaced by the returned handles before this
    /// returns, so the next launch may be submitted immediately. Returns the non-state results
    /// in signature order and the completion event.
    pub fn launch(&mut self, program: usize, step: &[(&str, &Buf)]) -> Result<(Vec<Buf>, Event)> {
        let (outs, event) = self.launch_inner(program, step, true)?;
        Ok((outs, event.expect("requested completion event")))
    }

    /// Enqueue one launch without creating a completion `PJRT_Event`, for callers that synchronize
    /// via a subsequent `to_host` or pass the returned buffer handles directly to the next launch.
    pub(crate) fn launch_no_event(
        &mut self,
        program: usize,
        step: &[(&str, &Buf)],
    ) -> Result<Vec<Buf>> {
        self.launch_inner(program, step, false).map(|(outs, _)| outs)
    }

    fn launch_inner(
        &mut self,
        program: usize,
        step: &[(&str, &Buf)],
        need_event: bool,
    ) -> Result<(Vec<Buf>, Option<Event>)> {
        let p = &self.programs[program];
        // Validate every argument BEFORE removing any donated state buffer so a recoverable
        // rejection never destroys device KV state.
        let mut step_inputs: smallvec::SmallVec<[&Buf; 8]> =
            smallvec::SmallVec::with_capacity(p.step_names.len());
        for name in &p.step_names {
            let buf = step
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, b)| *b)
                .ok_or_else(|| {
                    RuntimeError::Rejected(format!(
                        "launch of {} lacks step input {name}",
                        p.sig.program
                    ))
                })?;
            if !self.dev.owns(buf) {
                return Err(RuntimeError::Device(
                    "pjrt execute: buffer belongs to a different client".into(),
                ));
            }
            step_inputs.push(buf);
        }
        for &id in p.aliases.iter().flatten() {
            if self.state[id].buf.is_none() {
                return Err(RuntimeError::Device(format!("state slot {id} is poisoned")));
            }
        }
        {
            let mut tally = self.tally.borrow_mut();
            tally.close();
            tally.report(&self.programs);
            tally.open = Some((program, std::time::Instant::now()));
        }
        let mut handles: smallvec::SmallVec<[*mut std::ffi::c_void; 128]> =
            smallvec::SmallVec::with_capacity(p.bindings.len());
        let mut donated: smallvec::SmallVec<[Buf; 64]> = smallvec::SmallVec::new();
        for &binding in &p.bindings {
            let handle = match binding {
                Binding::Weight(id) => PjrtDevice::buf_handle(&self.weights[id]),
                Binding::State(id) => {
                    let buf = self.state[id].buf.take().expect("validated state slot");
                    let h = PjrtDevice::buf_handle(&buf);
                    donated.push(buf);
                    h
                }
                Binding::Step(id) => PjrtDevice::buf_handle(step_inputs[id]),
            };
            handles.push(handle);
        }
        let exec_res = self.dev.execute_raw(
            self.device,
            &p.exec,
            &handles,
            &p.non_donatable,
            need_event,
        );
        drop(donated);
        let (results, event) = match exec_res {
            Ok(ok) => ok,
            Err(err) => {
                // Execution failed after state buffers were moved out for donation: reallocate
                // zeroed replacement state buffers so subsequent launches can recover cleanly.
                let mut recovered = 0usize;
                let mut failed = 0usize;
                let mut zero_scratch: Vec<u8> = Vec::new();
                for &id in p.aliases.iter().flatten() {
                    let slot = &mut self.state[id];
                    if zero_scratch.len() < slot.bytes {
                        zero_scratch.resize(slot.bytes, 0);
                    }
                    match self.dev.buffer_from_host(
                        self.device,
                        slot.dtype,
                        &slot.shape,
                        &zero_scratch[..slot.bytes],
                    ) {
                        Ok(buf) => {
                            slot.buf = Some(buf);
                            recovered += 1;
                        }
                        Err(_) => failed += 1,
                    }
                }
                tracing::warn!(
                    program = %p.sig.program,
                    recovered,
                    failed,
                    error = %err,
                    "tpu: launch failed after donating state; attempted zero-state recovery"
                );
                return Err(err);
            }
        };
        let mut outs = Vec::new();
        for (alias, buf) in p.aliases.iter().zip(results) {
            if let Some(id) = alias {
                self.state[*id].buf = Some(buf);
            } else {
                outs.push(buf);
            }
        }
        Ok((outs, event))
    }

    pub fn device(&self) -> &PjrtDevice {
        &self.dev
    }

    fn upload_s32(&self, dims: &[i64], v: &[i32]) -> Result<Buf> {
        #[cfg(target_endian = "little")]
        {
            self.dev.buffer_from_host(
                self.device,
                ElemTy::S32,
                dims,
                bytemuck::cast_slice(v),
            )
        }
        #[cfg(not(target_endian = "little"))]
        {
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            self.dev
                .buffer_from_host(self.device, ElemTy::S32, dims, &bytes)
        }
    }

    fn read_tokens(&self, buf: &Buf, n: usize) -> Result<Vec<u32>> {
        let mut out = vec![0u32; n];
        #[cfg(target_endian = "little")]
        {
            self.dev.to_host_1d(buf, bytemuck::cast_slice_mut(&mut out))?;
            self.tally.borrow_mut().close();
            Ok(out)
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut bytes = vec![0u8; n * 4];
            self.dev.to_host_1d(buf, &mut bytes)?;
            self.tally.borrow_mut().close();
            for (dst, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *dst = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            Ok(out)
        }
    }

    fn read_logits(
        &self,
        buf: &Buf,
        rows: usize,
        vocab: usize,
        dtype: &str,
    ) -> Result<Vec<Vec<f32>>> {
        let elem_bytes = match dtype {
            "bf16" => 2,
            "f32" => 4,
            other => {
                return Err(RuntimeError::Rejected(format!(
                    "tpu logits dtype {other:?} is not supported"
                )))
            }
        };
        let total = rows
            .checked_mul(vocab)
            .and_then(|n| n.checked_mul(elem_bytes))
            .ok_or_else(|| RuntimeError::Device("tpu logits buffer size overflow".into()))?;
        let mut bytes = vec![0u8; total];
        self.dev.to_host(buf, &mut bytes)?;
        let row_bytes = vocab * elem_bytes;
        let mut out = Vec::with_capacity(rows);
        if dtype == "bf16" {
            for r in bytes.chunks_exact(row_bytes) {
                let mut row = Vec::with_capacity(vocab);
                for c in r.chunks_exact(2) {
                    let bits = u16::from_le_bytes([c[0], c[1]]);
                    row.push(f32::from_bits((bits as u32) << 16));
                }
                out.push(row);
            }
        } else {
            for r in bytes.chunks_exact(row_bytes) {
                let mut row = Vec::with_capacity(vocab);
                for c in r.chunks_exact(4) {
                    row.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                out.push(row);
            }
        }
        Ok(out)
    }
}

/// A `[lead.., rows, cols]` tensor of `elem`-byte elements from `(bytes, shape, transposed)` parts:
/// for every leading index, each part's matrix (transposed where marked) one after another.
fn concat_parts(
    parts: &[(&[u8], &[usize], bool)],
    want: &[usize],
    elem: usize,
) -> std::result::Result<Vec<u8>, String> {
    let n = want.len();
    if n < 2 {
        return Err("a weight made of parts is at least a matrix".into());
    }
    let (lead, rows, cols) = (&want[..n - 2], want[n - 2], want[n - 1]);
    let mats: usize = lead.iter().product();
    let mut laid = Vec::with_capacity(parts.len());
    let mut have = 0;
    for &(bytes, shape, transposed) in parts {
        let fits = shape.len() == n && shape[..n - 2] == *lead;
        let (r, c) = if fits {
            (shape[n - 2], shape[n - 1])
        } else {
            (0, 0)
        };
        let (r, c) = if transposed { (c, r) } else { (r, c) };
        if !fits || c != cols || bytes.len() != mats * r * c * elem {
            return Err(format!("a part is {shape:?}, object wants {want:?}"));
        }
        let bytes = if transposed {
            std::borrow::Cow::Owned(transpose_last2(bytes, c, r, elem))
        } else {
            std::borrow::Cow::Borrowed(bytes)
        };
        have += r;
        laid.push((bytes, r * cols * elem));
    }
    if have != rows {
        return Err(format!("parts hold {have} rows, object wants {rows}"));
    }
    let mut out = Vec::with_capacity(mats * rows * cols * elem);
    for i in 0..mats {
        for (bytes, per) in &laid {
            out.extend_from_slice(&bytes[i * per..(i + 1) * per]);
        }
    }
    Ok(out)
}

/// `src` as matrices of `rows` x `cols` elements of `elem` bytes, each transposed.
fn transpose_last2(src: &[u8], rows: usize, cols: usize, elem: usize) -> Vec<u8> {
    const BLOCK: usize = 64;
    let mat = rows * cols * elem;
    if mat == 0 {
        return Vec::new();
    }
    let mut dst = vec![0u8; src.len()];
    for (s, d) in src.chunks_exact(mat).zip(dst.chunks_exact_mut(mat)) {
        for r0 in (0..rows).step_by(BLOCK) {
            for c in 0..cols {
                for r in r0..(r0 + BLOCK).min(rows) {
                    let (from, to) = ((r * cols + c) * elem, (c * rows + r) * elem);
                    d[to..to + elem].copy_from_slice(&s[from..from + elem]);
                }
            }
        }
    }
    dst
}

/// Device-slot exchanges that bring every stepping serve slot below `rows`, applied to the two
/// maps. `rows` must be at least the number of stepping slots.
fn compact(
    stepping: &[bool],
    dev_of: &mut [usize],
    serve_of: &mut [usize],
    rows: usize,
) -> Vec<(usize, usize)> {
    let mut swaps = Vec::new();
    for s in 0..stepping.len() {
        let high = dev_of[s];
        if !stepping[s] || high < rows {
            continue;
        }
        let low = (0..rows)
            .find(|&d| !stepping[serve_of[d]])
            .expect("a rung covering the stepping slots has room for them");
        let parked = serve_of[low];
        serve_of.swap(high, low);
        dev_of.swap(s, parked);
        swaps.push((high, low));
    }
    swaps
}

/// The slot engine over a TPU object set: `decode-<B>` rungs step slots `[0, B)` from host-fed
/// ids and positions, `prefill-<T>` writes one chunk of one slot. Greedy on device unless the
/// object set exports softcapped `out.logits` for host sampling.
pub struct TpuEngine {
    set: TpuPrograms,
    slots: usize,
    ctx: usize,
    ring_slack: u32,
    /// `(program, rows, context rows read)`, ascending by rows then context.
    decode: Vec<(usize, u32, usize)>,
    prefill: Vec<(usize, u32, usize)>,
    last: Option<u32>,
    /// `swap` program: exchanges two device slots' state. With it the engine keeps the stepping
    /// slots in the lowest device slots, so the rung follows their count, not their extent.
    swap: Option<usize>,
    /// `copy` program: one device slot's state into another.
    copy: Option<usize>,
    /// `save` / `load` programs: one device slot's state to and from the host.
    save: Option<usize>,
    load: Option<usize>,
    /// `mix-<T1>.<T2>..-a<C>` programs `(program, lane rows, context)`: a decode step for the
    /// live slots plus one prefill chunk per lane, lane i up to Ti rows of one slot, in one
    /// launch. Sorted by total lane rows, then context.
    mix: Vec<(usize, Vec<u32>, usize)>,
    /// Device slot of each serve slot, and its inverse.
    dev_of: Vec<usize>,
    serve_of: Vec<usize>,
    /// True when every decode/prefill/mix program exports readable `out.logits`.
    has_logits: bool,
    /// Most recent step's softcapped logits rows, indexed to match `CpuServe::lp_row`:
    /// prefill → `[0]`, decode → `[serve_slot]`, packed/mix → `[sampled_idx]`.
    logits_rows: Vec<Vec<f32>>,
}

// Compile-time check that `TpuEngine` remains `Send` without an unsafe impl.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<TpuEngine>();
};

impl TpuEngine {
    pub fn load(lib: &Path, objects: &Path, checkpoint: &Path) -> Result<Self> {
        Self::load_on(lib, 0, objects, checkpoint)
    }

    pub fn load_on(lib: &Path, device: usize, objects: &Path, checkpoint: &Path) -> Result<Self> {
        let dev = PjrtDevice::open(lib)?;
        let checkpoint = Checkpoint::open(checkpoint)?;
        let set = TpuPrograms::load(dev, device, objects, &checkpoint)?;
        let mut decode = Vec::new();
        let mut prefill = Vec::new();
        let mut swap = None;
        let mut copy = None;
        let (mut save, mut load) = (None, None);
        let mut mix = Vec::new();
        for (i, p) in set.programs.iter().enumerate() {
            let rows = p.sig.rows as u32;
            let attend = if p.sig.attend == 0 {
                p.sig.ctx
            } else {
                p.sig.attend
            };
            if p.sig.program.starts_with("decode-") {
                decode.push((i, rows, attend));
            } else if p.sig.program.starts_with("prefill-") {
                prefill.push((i, rows, attend));
            } else if let Some(lanes) = mix_lanes(&p.sig.program) {
                mix.push((i, lanes, attend));
            } else if p.sig.program == "swap" {
                swap = Some(i);
            } else if p.sig.program == "copy" {
                copy = Some(i);
            } else if p.sig.program == "save" {
                save = Some(i);
            } else if p.sig.program == "load" {
                load = Some(i);
            }
        }
        decode.sort_by_key(|d| (d.1, d.2));
        prefill.sort_by_key(|d| (d.1, d.2));
        mix.sort_by_key(|d| (d.1.iter().sum::<u32>(), d.2));
        let (Some(first), Some(widest)) = (decode.first(), prefill.last()) else {
            return Err(RuntimeError::Rejected(format!(
                "{}: a served tpu object set needs decode and prefill programs",
                objects.display()
            )));
        };
        let sig = &set.programs[first.0].sig;
        let (slots, ctx) = (sig.slots, sig.ctx);
        if slots == 0 || ctx <= widest.1 as usize {
            return Err(RuntimeError::Rejected(format!(
                "{}: signature lacks slots/ctx",
                objects.display()
            )));
        }
        if decode.last().is_none_or(|d| (d.1 as usize) < slots) {
            return Err(RuntimeError::Rejected(format!(
                "{}: widest decode rung does not cover all {slots} slots",
                objects.display()
            )));
        }
        let mut has_logits = true;
        let mut common_vocab: Option<usize> = None;
        for (i, p) in set.programs.iter().enumerate() {
            if p.sig.slots != slots
                || p.sig.ctx != ctx
                || p.sig.ring != sig.ring
                || p.sig.window != sig.window
            {
                return Err(RuntimeError::Rejected(format!(
                    "{}: program {} disagrees on slots/ctx/ring/window",
                    objects.display(),
                    p.sig.program
                )));
            }
            let needs_tok = decode.iter().any(|d| d.0 == i)
                || prefill.iter().any(|d| d.0 == i)
                || mix.iter().any(|d| d.0 == i);
            if needs_tok {
                if p.sig.rows == 0 {
                    return Err(RuntimeError::Rejected(format!(
                        "{}: program {} has rows == 0",
                        objects.display(),
                        p.sig.program
                    )));
                }
                let state_outs = p
                    .sig
                    .args
                    .iter()
                    .filter(|a| a.kind == ArgKind::State)
                    .count();
                if p.sig.results.len() <= state_outs {
                    return Err(RuntimeError::Rejected(format!(
                        "{}: program {} has no non-state output",
                        objects.display(),
                        p.sig.program
                    )));
                }
                match logits_out_idx(&p.sig) {
                    Some((_, v, _)) => {
                        if let Some(prev) = common_vocab {
                            if prev != v {
                                has_logits = false;
                            }
                        } else {
                            common_vocab = Some(v);
                        }
                    }
                    None => has_logits = false,
                }
            }
        }
        let ring_slack = if sig.window > 0 {
            sig.ring.saturating_sub(sig.window)
        } else {
            u32::MAX
        };
        Ok(Self {
            set,
            slots,
            ctx,
            ring_slack,
            decode,
            prefill,
            last: None,
            swap,
            copy,
            save,
            load,
            mix,
            dev_of: (0..slots).collect(),
            serve_of: (0..slots).collect(),
            has_logits: has_logits && common_vocab.is_some(),
            logits_rows: Vec::new(),
        })
    }
}

impl crate::serve::cpu_serve::SlotEngine for TpuEngine {
    /// One bucket per chunk width: its widest-context program. The chunk launch narrows it.
    fn prefill_buckets(&self) -> Vec<(usize, u32)> {
        let mut buckets: Vec<(usize, u32)> = Vec::new();
        for &(prog, rows, _) in &self.prefill {
            match buckets.last_mut() {
                Some(last) if last.1 == rows => last.0 = prog,
                _ => buckets.push((prog, rows)),
            }
        }
        buckets
    }

    fn prefill_slot(&mut self, slot: usize, prompt: &[u32]) -> Result<u32> {
        if prompt.is_empty() {
            return Err(RuntimeError::Rejected("empty prompt".into()));
        }
        let buckets = self.prefill_buckets();
        for ch in crate::exec::cpu::engine::plan_chunks(&buckets, prompt.len() as u32) {
            self.prefill_slot_chunk(slot, prompt, ch)?;
        }
        self.last_token()
    }

    fn prefill_slot_chunk(
        &mut self,
        slot: usize,
        prompt: &[u32],
        ch: crate::exec::cpu::engine::Chunk,
    ) -> Result<()> {
        let rows = self.set.signature(ch.prog).rows;
        let (c0, n) = (ch.c0 as usize, ch.clen as usize);
        if n == 0 || n > rows || c0 + n > prompt.len() || slot >= self.slots {
            return Err(RuntimeError::Rejected(format!(
                "prefill chunk {ch:?} does not fit slot {slot}"
            )));
        }
        // A width whose programs do not read as far as this chunk sits (a wide chunk's programs
        // may stop short of the full context) runs as chunks of the next narrower width.
        if !self
            .prefill
            .iter()
            .any(|p| p.1 as usize == rows && p.2 >= c0 + n)
        {
            let narrower = self
                .prefill_buckets()
                .into_iter()
                .filter(|b| (b.1 as usize) < rows)
                .next_back();
            if let Some((prog, width)) = narrower {
                for off in (0..n).step_by(width as usize) {
                    let part = crate::exec::cpu::engine::Chunk {
                        prog,
                        c0: (c0 + off) as u32,
                        clen: (n - off).min(width as usize) as u32,
                    };
                    self.prefill_slot_chunk(slot, prompt, part)?;
                }
                return Ok(());
            }
        }
        let mut ids = vec![0i32; rows];
        for (d, &t) in ids.iter_mut().zip(&prompt[c0..c0 + n]) {
            *d = t as i32;
        }
        let slot_b = self.set.upload_s32(&[1], &[self.dev_of[slot] as i32])?;
        let start_b = self.set.upload_s32(&[1], &[c0 as i32])?;
        let n_b = self.set.upload_s32(&[1], &[n as i32])?;
        let ids_b = self.set.upload_s32(&[rows as i64], &ids)?;
        // The narrowest context that holds the chunk's rows; never silently truncate.
        let prog = self
            .prefill
            .iter()
            .find(|p| p.1 as usize == rows && p.2 >= c0 + n)
            .map(|p| p.0)
            .ok_or_else(|| {
                RuntimeError::Rejected(format!(
                    "no prefill-{rows} program covers context {}",
                    c0 + n
                ))
            })?;
        let outs = self.set.launch_no_event(
            prog,
            &[
                ("in.slot", &slot_b),
                ("in.start", &start_b),
                ("in.n", &n_b),
                ("in.ids", &ids_b),
            ],
        )?;
        self.last = Some(self.set.read_tokens(&outs[0], 1)?[0]);
        if self.has_logits {
            if let Some((idx, vocab, dtype)) = logits_out_idx(self.set.signature(prog)) {
                self.logits_rows = self.set.read_logits(&outs[idx], 1, vocab, dtype)?;
            }
        }
        Ok(())
    }

    fn last_token(&self) -> Result<u32> {
        self.last
            .ok_or_else(|| RuntimeError::Device("no prefill has run".into()))
    }

    fn decode_step_batched_at(
        &mut self,
        pos: &[u32],
        kvlen: &[u32],
        ids: &[u32],
        dp: usize,
    ) -> Result<Vec<u32>> {
        if pos.len() < self.slots || kvlen.len() < self.slots || ids.len() < self.slots {
            return Err(RuntimeError::Rejected(format!(
                "tpu decode step expects at least {} slots (got pos={}, kvlen={}, ids={})",
                self.slots,
                pos.len(),
                kvlen.len(),
                ids.len()
            )));
        }
        let stepping = |k: u32| k > 1;
        let mut rows = self.set.signature(dp).rows;
        if let Some(swap) = self.swap {
            let n = kvlen.iter().filter(|&&k| stepping(k)).count().max(1);
            let rungs = self.decode_rungs();
            rows = rungs[crate::exec::cpu::engine::rung_for(&rungs, n)] as usize;
            let live: Vec<bool> = kvlen.iter().map(|&k| stepping(k)).collect();
            let mut next_dev = self.dev_of.clone();
            let mut next_serve = self.serve_of.clone();
            let swaps = compact(&live, &mut next_dev, &mut next_serve, rows);
            for (a, b) in swaps {
                let a_buf = self.set.upload_s32(&[1], &[a as i32])?;
                let b_buf = self.set.upload_s32(&[1], &[b as i32])?;
                let (_, event) = self
                    .set
                    .launch(swap, &[("in.a", &a_buf), ("in.b", &b_buf)])?;
                event.wait()?;
                self.set.tally.borrow_mut().close();
                // Commit each swap only after the device completes it so an error never desyncs.
                let sa = self.serve_of[a];
                let sb = self.serve_of[b];
                self.serve_of.swap(a, b);
                self.dev_of.swap(sa, sb);
            }
        }
        // Within the rung, the narrowest context that holds every stepping row.
        let live = (0..rows.min(self.slots))
            .map(|d| kvlen[self.serve_of[d]])
            .max()
            .unwrap_or(1) as usize;
        let dp = self
            .decode
            .iter()
            .filter(|d| d.1 as usize == rows)
            .find(|d| d.2 >= live)
            .map(|d| d.0)
            .ok_or_else(|| {
                RuntimeError::Rejected(format!("no decode-{rows} program covers context {live}"))
            })?;
        let by_dev =
            |v: &[u32]| -> Vec<i32> { self.serve_of.iter().map(|&s| v[s] as i32).collect() };
        let has = |name: &str| self.set.signature(dp).args.iter().any(|a| a.name == name);
        // A parked slot is stepped with one cache row; a program that takes the live rows skips
        // the work only its discarded output would need.
        let live = || -> Vec<i32> {
            self.serve_of
                .iter()
                .map(|&s| stepping(kvlen[s]) as i32)
                .collect()
        };
        let outs = if has("in.step") {
            // One upload per step: ids, positions, live rows.
            let packed = [by_dev(ids), by_dev(pos), live()].concat();
            let b = self.set.upload_s32(&[3, self.slots as i64], &packed)?;
            self.set.launch_no_event(dp, &[("in.step", &b)])?
        } else {
            let ids_b = self.set.upload_s32(&[self.slots as i64], &by_dev(ids))?;
            let pos_b = self.set.upload_s32(&[self.slots as i64], &by_dev(pos))?;
            if has("in.live") {
                let live_b = self.set.upload_s32(&[self.slots as i64], &live())?;
                let step = [("in.ids", &ids_b), ("in.pos", &pos_b), ("in.live", &live_b)];
                self.set.launch_no_event(dp, &step)?
            } else {
                self.set
                    .launch_no_event(dp, &[("in.ids", &ids_b), ("in.pos", &pos_b)])?
            }
        };
        let toks = self.set.read_tokens(&outs[0], rows)?;
        let mut out = vec![0; self.slots];
        for (d, t) in toks.into_iter().take(self.slots).enumerate() {
            out[self.serve_of[d]] = t;
        }
        if self.has_logits {
            if let Some((idx, vocab, dtype)) = logits_out_idx(self.set.signature(dp)) {
                let raw = self.set.read_logits(&outs[idx], rows, vocab, dtype)?;
                self.logits_rows.clear();
                self.logits_rows.resize_with(self.slots, Vec::new);
                for (d, row) in raw.into_iter().take(self.slots).enumerate() {
                    self.logits_rows[self.serve_of[d]] = row;
                }
            }
        }
        Ok(out)
    }

    fn batch(&self) -> usize {
        self.slots
    }

    fn compacts_rows(&self) -> bool {
        self.swap.is_some()
    }

    fn pack_rows(&self) -> Option<u32> {
        self.mix.iter().map(|m| m.1.iter().sum()).max()
    }

    /// The set's richest mix covering `ctx_need` rows: its widest lane, and how many further
    /// lanes of how many rows.
    fn pack_lanes_for(&self, ctx_need: usize) -> Option<(u32, u32, u32)> {
        let best = self
            .mix
            .iter()
            .filter(|m| m.2 >= ctx_need)
            .max_by_key(|m| (m.1.len(), m.1.iter().sum::<u32>()))?;
        let mut sorted = best.1.clone();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        Some((
            sorted[0],
            sorted.len() as u32 - 1,
            *sorted.last().filter(|_| sorted.len() > 1).unwrap_or(&0),
        ))
    }

    /// The set's richest mix covering full context (falling back to all mixes when none covers
    /// full context): its widest lane, and how many further lanes of how many rows.
    fn pack_lanes(&self) -> Option<(u32, u32, u32)> {
        self.pack_lanes_for(self.ctx)
            .or_else(|| self.pack_lanes_for(0))
    }

    fn prefill_packed(
        &mut self,
        members: &[crate::exec::cpu::engine::PackMember<'_>],
    ) -> Result<Vec<u32>> {
        let reject = |why: &str| Err(RuntimeError::Rejected(format!("packed launch: {why}")));
        let shape: Vec<(usize, usize, usize)> = members
            .iter()
            .map(|m| (m.slot, m.c0 as usize, m.rows.len()))
            .collect();
        let (chunks, need) = match plan_mix(&shape, self.slots, self.ctx) {
            Ok(p) => p,
            Err(why) => return reject(why),
        };
        // The cheapest mix whose lanes hold the chunks, widest chunk in the widest lane.
        let fit = self.mix.iter().filter(|m| m.2 >= need).find_map(|m| {
            let mut lanes: Vec<usize> = (0..m.1.len()).collect();
            lanes.sort_by_key(|&l| std::cmp::Reverse(m.1[l]));
            (chunks.len() <= lanes.len()
                && chunks
                    .iter()
                    .zip(&lanes)
                    .all(|(&c, &l)| shape[c].2 <= m.1[l] as usize))
            .then(|| (m.0, m.1.clone(), lanes))
        });
        let Some((prog, lanes, order)) = fit else {
            return reject("no mix program holds these chunks");
        };
        // ids, positions and live rows by device slot; a slot without a feed writes nothing.
        let mut step = vec![0i32; 3 * self.slots];
        for (i, m) in members.iter().enumerate() {
            if !chunks.contains(&i) {
                let d = self.dev_of[m.slot];
                step[d] = m.rows[0] as i32;
                step[self.slots + d] = m.c0 as i32;
                step[2 * self.slots + d] = 1;
            }
        }
        // Lane l: device slot, first position, rows (0: empty); its rows at the lane's offset.
        let n = lanes.len();
        let total: usize = lanes.iter().map(|&t| t as usize).sum();
        let mut span = vec![0i32; 3 * n];
        let mut ids = vec![0i32; total];
        let mut lane_of = vec![usize::MAX; members.len()];
        for (&c, &l) in chunks.iter().zip(&order) {
            let m = &members[c];
            let at: usize = lanes[..l].iter().map(|&t| t as usize).sum();
            span[l] = self.dev_of[m.slot] as i32;
            span[n + l] = m.c0 as i32;
            span[2 * n + l] = m.rows.len() as i32;
            for (d, &t) in ids[at..].iter_mut().zip(m.rows) {
                *d = t as i32;
            }
            lane_of[c] = l;
        }
        let step_b = self.set.upload_s32(&[3, self.slots as i64], &step)?;
        let span_b = self.set.upload_s32(&[3, n as i64], &span)?;
        let ids_b = self.set.upload_s32(&[total as i64], &ids)?;
        let outs = self.set.launch_no_event(
            prog,
            &[
                ("in.step", &step_b),
                ("in.span", &span_b),
                ("in.ids", &ids_b),
            ],
        )?;
        let toks = self.set.read_tokens(&outs[0], self.slots + n)?;
        let sampled_rows: Vec<usize> = members
            .iter()
            .enumerate()
            .filter(|(_, m)| m.sample)
            .map(|(i, m)| match lane_of[i] {
                usize::MAX => self.dev_of[m.slot],
                l => self.slots + l,
            })
            .collect();
        let sampled: Vec<u32> = sampled_rows.iter().map(|&r| toks[r]).collect();
        if self.has_logits {
            if let Some((idx, vocab, dtype)) = logits_out_idx(self.set.signature(prog)) {
                let mut raw = self
                    .set
                    .read_logits(&outs[idx], self.slots + n, vocab, dtype)?;
                self.logits_rows = sampled_rows
                    .iter()
                    .map(|&r| std::mem::take(&mut raw[r]))
                    .collect();
            }
        }
        self.last = sampled.last().copied().or(self.last);
        Ok(sampled)
    }

    fn copies_slots(&self) -> bool {
        self.copy.is_some()
    }

    fn parks_slots(&self) -> bool {
        self.save.is_some() && self.load.is_some()
    }

    fn park_slot(&mut self, slot: usize) -> Result<Vec<Vec<u8>>> {
        if slot >= self.slots {
            return Err(RuntimeError::Rejected(format!(
                "park_slot: slot {slot} past {}",
                self.slots
            )));
        }
        let (Some(save), Some(load)) = (self.save, self.load) else {
            return Err(RuntimeError::Rejected(
                "the object set has no save and load programs".into(),
            ));
        };
        // `save` returns what `load` takes: one vector per element type
        let sizes: Vec<usize> = self.set.programs[load]
            .sig
            .args
            .iter()
            .filter(|a| a.kind == ArgKind::Step && a.name != "in.a")
            .map(bytes_of)
            .collect::<Result<_>>()?;
        let a = self.set.upload_s32(&[1], &[self.dev_of[slot] as i32])?;
        let (outs, event) = self.set.launch(save, &[("in.a", &a)])?;
        event.wait()?;
        if outs.len() != sizes.len() {
            return Err(RuntimeError::Device(format!(
                "save returned {} vectors, load takes {}",
                outs.len(),
                sizes.len()
            )));
        }
        let mut state = Vec::with_capacity(outs.len());
        for (buf, n) in outs.iter().zip(sizes) {
            let mut bytes = vec![0u8; n];
            self.set.dev.to_host(buf, &mut bytes)?;
            state.push(bytes);
        }
        self.set.tally.borrow_mut().close();
        Ok(state)
    }

    fn unpark_slot(&mut self, slot: usize, state: &[Vec<u8>]) -> Result<()> {
        if slot >= self.slots {
            return Err(RuntimeError::Rejected(format!(
                "unpark_slot: slot {slot} past {}",
                self.slots
            )));
        }
        let load = self
            .load
            .ok_or_else(|| RuntimeError::Rejected("the object set has no load program".into()))?;
        let mut vectors = Vec::with_capacity(state.len());
        for a in &self.set.programs[load].sig.args {
            if a.kind == ArgKind::Step && a.name != "in.a" {
                vectors.push((
                    a.name.clone(),
                    elem(&a.dtype)?,
                    bytes_of(a)?,
                    a.shape.clone(),
                ));
            }
        }
        if vectors.len() != state.len() || vectors.iter().zip(state).any(|(v, s)| v.2 != s.len()) {
            return Err(RuntimeError::Rejected(
                "parked state does not fit this object set's load program".into(),
            ));
        }
        let a = self.set.upload_s32(&[1], &[self.dev_of[slot] as i32])?;
        let mut bufs = Vec::with_capacity(state.len());
        for ((_, ty, _, shape), bytes) in vectors.iter().zip(state) {
            bufs.push(
                self.set
                    .dev
                    .buffer_from_host(self.set.device, *ty, shape, bytes)?,
            );
        }
        let mut step: Vec<(&str, &Buf)> = vec![("in.a", &a)];
        step.extend(vectors.iter().map(|v| v.0.as_str()).zip(&bufs));
        let (_, event) = self.set.launch(load, &step)?;
        event.wait()?;
        self.set.tally.borrow_mut().close();
        Ok(())
    }

    fn copy_slot(&mut self, donor: usize, slot: usize) -> Result<()> {
        if donor >= self.slots || slot >= self.slots {
            return Err(RuntimeError::Rejected(format!(
                "copy_slot: donor {donor} or slot {slot} past {}",
                self.slots
            )));
        }
        let copy = self
            .copy
            .ok_or_else(|| RuntimeError::Rejected("the object set has no copy program".into()))?;
        let a = self.set.upload_s32(&[1], &[self.dev_of[donor] as i32])?;
        let b = self.set.upload_s32(&[1], &[self.dev_of[slot] as i32])?;
        let (_, event) = self.set.launch(copy, &[("in.a", &a), ("in.b", &b)])?;
        event.wait()?;
        self.set.tally.borrow_mut().close();
        Ok(())
    }

    fn decode_rungs(&self) -> Vec<u32> {
        let mut rungs: Vec<u32> = self.decode.iter().map(|d| d.1).collect();
        rungs.dedup();
        rungs
    }

    fn decode_prog_for(&self, rows: usize) -> (usize, u32) {
        let rungs = self.decode_rungs();
        let rung = rungs[crate::exec::cpu::engine::rung_for(&rungs, rows)];
        // The widest context of the rung is always valid; the step narrows it.
        let d = self
            .decode
            .iter()
            .rev()
            .find(|d| d.1 == rung)
            .expect("a rung has a program");
        (d.0, rung)
    }

    fn ring_slack(&self) -> u32 {
        self.ring_slack
    }

    /// Padding rows of a prefill chunk need room: the last cache row when the program clamps
    /// them there, else the widest chunk.
    fn max_ctx(&self) -> usize {
        let clamped = self
            .prefill
            .iter()
            .all(|p| self.set.signature(p.0).pad_clamped);
        self.ctx
            - if clamped {
                1
            } else {
                self.prefill.last().map_or(0, |p| p.1 as usize)
            }
    }

    fn host_sampling(&self) -> bool {
        self.has_logits
    }

    fn logits_row(&self, row: usize, out: &mut Vec<f32>) -> bool {
        if !self.has_logits {
            return false;
        }
        let Some(src) = self.logits_rows.get(row) else {
            return false;
        };
        if src.is_empty() {
            return false;
        }
        out.clear();
        out.extend_from_slice(src);
        true
    }

    fn describe(&self) -> String {
        format!(
            "tpu {} slots={} logits={}",
            self.set.device().platform_version().unwrap_or_default(),
            self.slots,
            self.has_logits
        )
    }
}

/// Lane rows of a `mix-<T1>.<T2>..-a<C>` program name.
fn mix_lanes(program: &str) -> Option<Vec<u32>> {
    let lanes = program.strip_prefix("mix-")?.split('-').next()?;
    lanes.split('.').map(|t| t.parse().ok()).collect()
}

/// The members `(slot, first row, rows)` of a packed launch that take a lane, widest first, and
/// the context the launch must hold. A member of one row is a decode step of its slot; when
/// every member has one row the last takes a lane.
fn plan_mix(
    members: &[(usize, usize, usize)],
    slots: usize,
    ctx: usize,
) -> std::result::Result<(Vec<usize>, usize), &'static str> {
    if members.is_empty() {
        return Err("no members");
    }
    let mut seen = vec![false; slots];
    let mut need = 0;
    for &(slot, c0, n) in members {
        if slot >= slots || std::mem::replace(&mut seen[slot], true) {
            return Err("a slot is out of range or appears twice");
        }
        if n == 0 || c0 + n > ctx {
            return Err("a member is empty or runs past the context");
        }
        need = need.max(c0 + n);
    }
    let mut chunks: Vec<usize> = (0..members.len()).filter(|&i| members[i].2 > 1).collect();
    if chunks.is_empty() {
        chunks.push(members.len() - 1);
    }
    chunks.sort_by_key(|&i| std::cmp::Reverse(members[i].2));
    Ok((chunks, need))
}

#[cfg(test)]
mod tests {
    #[test]
    fn shared_variants_require_distinct_stateless_programs_with_matching_weights() {
        use super::{validate_variant_signatures, ArgKind, ArgSig, ObjectSig};

        let arg = |kind, name: &str| ArgSig {
            kind,
            name: name.into(),
            shape: vec![1],
            dtype: "s32".into(),
            parts: vec![],
            result: None,
        };
        let scalar = ObjectSig {
            program: "scalar".into(),
            args: vec![arg(ArgKind::Weight, "w"), arg(ArgKind::Step, "in")],
            ..Default::default()
        };
        let mut wide = scalar.clone();
        wide.program = "wide".into();
        wide.args[1].shape = vec![16];
        wide.args.reverse();
        let validate =
            |other: &ObjectSig| validate_variant_signatures([&scalar, other].into_iter());
        assert!(validate(&wide).is_ok());
        assert!(validate(&scalar).is_err());
        wide.args[1].shape = vec![2];
        assert!(validate(&wide).is_err());
        wide.args[1].shape = vec![1];
        wide.args.push(arg(ArgKind::State, "cache"));
        assert!(validate(&wide).is_err());
    }

    #[test]
    fn mix_plan_puts_chunks_in_lanes_and_feeds_in_decode_rows() {
        use super::{mix_lanes, plan_mix};
        assert_eq!(
            mix_lanes("mix-512.128.128-a8192"),
            Some(vec![512, 128, 128])
        );
        assert_eq!(mix_lanes("mix-512-a16384"), Some(vec![512]));
        assert_eq!(mix_lanes("prefill-512-a16384"), None);
        // two feeds, a 40-row suffix and a 300-row chunk: the chunks, widest first
        assert_eq!(
            plan_mix(
                &[(3, 900, 1), (1, 4000, 40), (5, 7000, 1), (2, 5000, 300)],
                16,
                16384
            ),
            Ok((vec![3, 1], 7001))
        );
        // all one row: the last member takes a lane
        assert_eq!(
            plan_mix(&[(3, 900, 1), (1, 40, 1)], 16, 16384),
            Ok((vec![1], 901))
        );
        assert!(plan_mix(&[(3, 0, 1), (3, 0, 20)], 16, 16384).is_err());
        assert!(plan_mix(&[(1, 16380, 8)], 16, 16384).is_err());
        assert!(plan_mix(&[(16, 0, 8)], 16, 16384).is_err());
        assert!(plan_mix(&[], 16, 16384).is_err());
    }

    #[test]
    fn compaction_moves_stepping_slots_below_the_rung() {
        let mut dev_of: Vec<usize> = (0..8).collect();
        let mut serve_of = dev_of.clone();
        let mut live = [false; 8];
        (live[5], live[1], live[7]) = (true, true, true);
        let swaps = super::compact(&live, &mut dev_of, &mut serve_of, 4);
        assert_eq!(swaps, vec![(5, 0), (7, 2)]);
        for s in 0..8 {
            assert_eq!(serve_of[dev_of[s]], s);
            assert!(!live[s] || dev_of[s] < 4);
        }
        // Already compact: nothing moves, and a parked slot keeps the device slot it was given.
        assert!(super::compact(&live, &mut dev_of, &mut serve_of, 4).is_empty());
        assert_eq!(dev_of[0], 5);
    }

    #[test]
    fn bytes_of_rejects_negative_and_overflowing_shapes() {
        let arg = |shape: Vec<i64>| ArgSig {
            name: "x".into(),
            kind: ArgKind::Step,
            dtype: "s32".into(),
            shape,
            result: None,
            parts: vec![],
        };
        assert_eq!(bytes_of(&arg(vec![2, 3])).unwrap(), 24);
        assert!(bytes_of(&arg(vec![-2, -3])).is_err());
        assert!(bytes_of(&arg(vec![i64::MAX, 2])).is_err());
        assert!(transpose_last2(&[], 0, 4, 2).is_empty());
    }

    #[test]
    fn logits_out_idx_skips_state_results_and_requires_vocab_and_dtype() {
        let mut sig = ObjectSig {
            program: "decode-1-a2048".into(),
            rows: 1,
            slots: 4,
            ctx: 2048,
            vocab: 262144,
            logits_dtype: Some("bf16".into()),
            args: vec![ArgSig {
                name: "kv.c.0".into(),
                kind: ArgKind::State,
                dtype: "f8e4m3b11fnuz".into(),
                shape: vec![4, 16, 2048, 256],
                result: Some(0),
                parts: vec![],
            }],
            results: vec!["kv.c.0".into(), "out.tokens".into(), "out.logits".into()],
            ..ObjectSig::default()
        };
        assert_eq!(logits_out_idx(&sig), Some((1, 262144, "bf16")));
        sig.vocab = 0;
        assert_eq!(logits_out_idx(&sig), None);
        sig.vocab = 262144;
        sig.logits_dtype = Some("s8".into());
        assert_eq!(logits_out_idx(&sig), None);
    }

    use super::*;

    /// Hardware test and block timing: `PLOW_TEST_LIBTPU`, `PLOW_TEST_TPU_OBJECTS` (a directory of
    /// `decode-<B>.{json,tpx}`), `PLOW_TEST_TPU_CKPT` (the safetensors directory).
    #[test]
    #[ignore = "requires a live TPU and matching checkpoint and object set"]
    fn decode_objects_step_in_place() {
        let (Ok(lib), Ok(objects), Ok(ckpt)) = (
            std::env::var("PLOW_TEST_LIBTPU"),
            std::env::var("PLOW_TEST_TPU_OBJECTS"),
            std::env::var("PLOW_TEST_TPU_CKPT"),
        ) else {
            panic!("required TPU test inputs or program unavailable");
        };
        let dev = PjrtDevice::open(Path::new(&lib)).unwrap();
        let checkpoint = Checkpoint::open(Path::new(&ckpt)).unwrap();
        let t = std::time::Instant::now();
        let mut set = TpuPrograms::load(dev.clone(), 0, Path::new(&objects), &checkpoint).unwrap();
        let loaded = dev.memory_stats(0).unwrap();
        eprintln!(
            "load {:.2} s, hbm in use {:.2} GiB",
            t.elapsed().as_secs_f64(),
            loaded.bytes_in_use as f64 / (1u64 << 30) as f64
        );
        for program in 0..set.programs.len() {
            let rows = set.signature(program).rows;
            let name = set.signature(program).program.clone();
            let mut tokens = vec![0u8; rows * 4];
            let (outs, event) = set.launch(program, &[]).unwrap();
            event.wait().unwrap();
            dev.to_host(&outs[0], &mut tokens).unwrap();
            // Synchronous: launch, wait, read the token snapshot.
            let n = 200;
            let t = std::time::Instant::now();
            for _ in 0..n {
                let (outs, event) = set.launch(program, &[]).unwrap();
                event.wait().unwrap();
                dev.to_host(&outs[0], &mut tokens).unwrap();
            }
            let sync = t.elapsed().as_secs_f64() / n as f64;
            // Chained: submit every step on the previous step's result handles.
            let t = std::time::Instant::now();
            let mut last = None;
            for _ in 0..n {
                last = Some(set.launch(program, &[]).unwrap());
            }
            let (outs, event) = last.unwrap();
            event.wait().unwrap();
            dev.to_host(&outs[0], &mut tokens).unwrap();
            let chained = t.elapsed().as_secs_f64() / n as f64;
            let after = dev.memory_stats(0).unwrap();
            eprintln!(
                "{name}: sync {:.3} ms/step ({:.0} tok/s), chained {:.3} ms/step ({:.0} tok/s), peak hbm {:.2} GiB",
                sync * 1e3,
                rows as f64 / sync,
                chained * 1e3,
                rows as f64 / chained,
                after.peak_bytes_in_use.unwrap_or(0) as f64 / (1u64 << 30) as f64
            );
            assert!(
                after.peak_bytes_in_use.unwrap_or(0) < loaded.bytes_in_use + (1 << 30),
                "a state buffer was copied"
            );
        }
    }

    /// Engine decode step time per rung, without the server: step inputs uploaded, one launch,
    /// tokens read back. Also the cost of one step-input upload alone.
    #[test]
    #[ignore = "requires a live TPU and matching checkpoint and object set"]
    fn engine_decode_step_time() {
        use crate::serve::cpu_serve::SlotEngine;
        let (Ok(lib), Ok(objects), Ok(ckpt)) = (
            std::env::var("PLOW_TEST_LIBTPU"),
            std::env::var("PLOW_TEST_TPU_OBJECTS"),
            std::env::var("PLOW_TEST_TPU_CKPT"),
        ) else {
            panic!("required TPU test inputs or program unavailable");
        };
        let mut e =
            TpuEngine::load(Path::new(&lib), Path::new(&objects), Path::new(&ckpt)).unwrap();
        let slots = e.slots;
        let n = 200;
        let t = std::time::Instant::now();
        for _ in 0..n {
            e.set.upload_s32(&[slots as i64], &vec![0; slots]).unwrap();
        }
        eprintln!(
            "upload {:.1} us",
            t.elapsed().as_secs_f64() * 1e6 / n as f64
        );
        // A short context and one near the end: the second runs the widest context program.
        let far = e.ctx as u32 - 400;
        let cases: Vec<(u32, u32)> = e
            .decode_rungs()
            .into_iter()
            .flat_map(|r| [(r, 100), (r, far)])
            .collect();
        for (rung, base) in cases {
            let streams = (rung as usize).min(slots);
            let dp = e.decode_prog_for(streams).0;
            let mut ids = vec![5u32; slots];
            let step = |e: &mut TpuEngine, i: u32, ids: &[u32]| {
                let at = |s: usize, v: u32| if s < streams { v } else { 0 };
                let pos: Vec<u32> = (0..slots).map(|s| at(s, base + i)).collect();
                let kvlen: Vec<u32> = (0..slots).map(|s| at(s, base + 1 + i)).collect();
                e.decode_step_batched_at(&pos, &kvlen, ids, dp).unwrap()
            };
            ids = step(&mut e, 0, &ids);
            let t = std::time::Instant::now();
            for i in 1..=n {
                ids = step(&mut e, i, &ids);
            }
            let ms = t.elapsed().as_secs_f64() * 1e3 / n as f64;
            eprintln!(
                "{streams} streams at row {base}: {ms:.3} ms/step ({:.0} tok/s)",
                streams as f64 * 1e3 / ms
            );
        }
    }

    /// A packed launch (decode feeds plus one prefill chunk) against the same chunk and decode
    /// step launched apart, at a short context.
    #[test]
    #[ignore = "requires a live TPU and matching checkpoint and object set"]
    fn engine_mix_step_time() {
        use crate::exec::cpu::engine::{Chunk, PackMember};
        use crate::serve::cpu_serve::SlotEngine;
        let (Ok(lib), Ok(objects), Ok(ckpt)) = (
            std::env::var("PLOW_TEST_LIBTPU"),
            std::env::var("PLOW_TEST_TPU_OBJECTS"),
            std::env::var("PLOW_TEST_TPU_CKPT"),
        ) else {
            panic!("required TPU test inputs or program unavailable");
        };
        let mut e =
            TpuEngine::load(Path::new(&lib), Path::new(&objects), Path::new(&ckpt)).unwrap();
        // the chunk takes the set's widest lane
        let Some(rows) = e.pack_lanes().map(|l| l.0 as usize) else {
            panic!("required TPU test inputs or program unavailable");
        };
        let (slots, n) = (e.slots, 10);
        let prompt = vec![7u32; rows + 64];
        let bucket = e
            .prefill_buckets()
            .into_iter()
            .find(|b| b.1 as usize == rows)
            .unwrap();
        let chunk = Chunk {
            prog: bucket.0,
            c0: 64,
            clen: rows as u32 - 16,
        };
        let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3 / n as f64;
        e.prefill_slot_chunk(0, &prompt, chunk).unwrap();
        let t = std::time::Instant::now();
        for _ in 0..n {
            e.prefill_slot_chunk(0, &prompt, chunk).unwrap();
        }
        eprintln!("prefill chunk alone: {:.1} ms", ms(t));
        for feeds in [0usize, 1, slots - 1] {
            let pos: Vec<u32> = (0..slots)
                .map(|s| if s >= 1 && s <= feeds { 100 } else { 0 })
                .collect();
            let kvlen: Vec<u32> = pos.iter().map(|&p| if p > 0 { p + 1 } else { 0 }).collect();
            let ids = vec![5u32; slots];
            if feeds > 0 {
                let dp = e.decode_prog_for(feeds).0;
                e.decode_step_batched_at(&pos, &kvlen, &ids, dp).unwrap();
                let t = std::time::Instant::now();
                for _ in 0..n {
                    e.decode_step_batched_at(&pos, &kvlen, &ids, dp).unwrap();
                }
                eprintln!("{feeds} feeds, decode step alone: {:.1} ms", ms(t));
            }
            let one = [5u32];
            let mut members: Vec<PackMember<'_>> = (1..=feeds)
                .map(|s| PackMember {
                    slot: s,
                    c0: 100,
                    rows: &one,
                    sample: true,
                })
                .collect();
            members.push(PackMember {
                slot: 0,
                c0: 64,
                rows: &prompt[64..rows + 48],
                sample: true,
            });
            e.prefill_packed(&members).unwrap();
            let t = std::time::Instant::now();
            for _ in 0..n {
                e.prefill_packed(&members).unwrap();
            }
            eprintln!("{feeds} feeds, packed launch: {:.1} ms", ms(t));
        }
    }

    /// Whole-slot moves: the copy behind a prefix share and the swap behind row compaction.
    #[test]
    #[ignore = "requires a live TPU and matching checkpoint and object set"]
    fn engine_slot_move_time() {
        use crate::serve::cpu_serve::SlotEngine;
        let (Ok(lib), Ok(objects), Ok(ckpt)) = (
            std::env::var("PLOW_TEST_LIBTPU"),
            std::env::var("PLOW_TEST_TPU_OBJECTS"),
            std::env::var("PLOW_TEST_TPU_CKPT"),
        ) else {
            panic!("required TPU test inputs or program unavailable");
        };
        let mut e =
            TpuEngine::load(Path::new(&lib), Path::new(&objects), Path::new(&ckpt)).unwrap();
        let half = e.slots / 2;
        if half == 0 {
            panic!("object set lacks a required TPU test capability");
        }
        let n = 10;
        if e.copies_slots() {
            e.copy_slot(0, half).unwrap();
            let t = std::time::Instant::now();
            for i in 0..n {
                e.copy_slot(i % half, half + i % half).unwrap();
            }
            eprintln!("copy: {:.1} ms", t.elapsed().as_secs_f64() * 1e3 / n as f64);
        }
        if let Some(swap) = e.swap {
            let t = std::time::Instant::now();
            for i in 0..n {
                let a = e.set.upload_s32(&[1], &[(i % half) as i32]).unwrap();
                let b = e.set.upload_s32(&[1], &[(half + i % half) as i32]).unwrap();
                let (_, event) = e.set.launch(swap, &[("in.a", &a), ("in.b", &b)]).unwrap();
                event.wait().unwrap();
            }
            eprintln!("swap: {:.1} ms", t.elapsed().as_secs_f64() * 1e3 / n as f64);
        }
    }

    /// Every `check-*` program of an object set: stateless device self-checks whose output is
    /// triples `(deviation, deviation, reference magnitude x 1000)`, the deviations in parts per
    /// million (a kernel against the plain statement of the same math, on the real weights).
    /// Prints them; fails on a dead reference or a deviation above `PLOW_TEST_TPU_PPM` (default
    /// 100).
    #[test]
    #[ignore = "requires a live TPU and matching checkpoint and object set"]
    fn check_objects_report_small_deviations() {
        let (Ok(lib), Ok(objects), Ok(ckpt)) = (
            std::env::var("PLOW_TEST_LIBTPU"),
            std::env::var("PLOW_TEST_TPU_OBJECTS"),
            std::env::var("PLOW_TEST_TPU_CKPT"),
        ) else {
            panic!("required TPU test inputs or program unavailable");
        };
        let limit: u32 = std::env::var("PLOW_TEST_TPU_PPM")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(100);
        let dev = PjrtDevice::open(Path::new(&lib)).unwrap();
        let checkpoint = Checkpoint::open(Path::new(&ckpt)).unwrap();
        let mut set = TpuPrograms::load(dev, 0, Path::new(&objects), &checkpoint).unwrap();
        let checks: Vec<(usize, String, usize, i64)> = set
            .programs
            .iter()
            .enumerate()
            .filter(|(_, p)| p.sig.program.starts_with("check-"))
            .map(|(i, p)| {
                let ids = p.sig.args.iter().find(|a| a.name == "in.ids").unwrap();
                (i, p.sig.program.clone(), p.sig.rows, ids.shape[0])
            })
            .collect();
        assert!(!checks.is_empty(), "the object set has no check-* program");
        let mut worst = 0;
        for (program, name, outputs, rows) in checks {
            let ids: Vec<i32> = (0..rows as i32).map(|r| 1000 + 37 * r).collect();
            let ids = set.upload_s32(&[rows], &ids).unwrap();
            let (outs, event) = set.launch(program, &[("in.ids", &ids)]).unwrap();
            event.wait().unwrap();
            let ppm = set.read_tokens(&outs[0], outputs).unwrap();
            println!("{name}: {ppm:?} ppm");
            for t in ppm.chunks_exact(3) {
                assert!(
                    t[2] > 0,
                    "{name}: the reference is zero, the check says nothing"
                );
                worst = worst.max(t[0]).max(t[1]);
            }
        }
        assert!(
            worst <= limit,
            "largest deviation {worst} ppm exceeds {limit} ppm"
        );
    }

    /// Greedy tokens per decode rung, without the server, to compare the decode programs of two
    /// object sets. `PLOW_TEST_TPU_PROMPT` holds token id lists (`,` within a prompt, `;`
    /// between prompts): stream s is fed prompt `s mod n` one token a step, then its own
    /// output for 32 steps. Unset, every stream starts from its own single token. Prints each
    /// stream's outputs.
    #[test]
    #[ignore = "requires a live TPU and matching checkpoint and object set"]
    fn engine_decode_tokens() {
        use crate::serve::cpu_serve::SlotEngine;
        let (Ok(lib), Ok(objects), Ok(ckpt)) = (
            std::env::var("PLOW_TEST_LIBTPU"),
            std::env::var("PLOW_TEST_TPU_OBJECTS"),
            std::env::var("PLOW_TEST_TPU_CKPT"),
        ) else {
            panic!("required TPU test inputs or program unavailable");
        };
        let prompts: Vec<Vec<u32>> = match std::env::var("PLOW_TEST_TPU_PROMPT") {
            Ok(text) => text
                .split(';')
                .map(|p| p.split(',').map(|t| t.trim().parse().unwrap()).collect())
                .collect(),
            Err(_) => Vec::new(),
        };
        let mut e =
            TpuEngine::load(Path::new(&lib), Path::new(&objects), Path::new(&ckpt)).unwrap();
        let slots = e.slots;
        let forced = |s: usize, i: usize| -> Option<u32> {
            match prompts.len() {
                0 => (i == 0).then_some(1000 + 37 * s as u32),
                n => prompts[s % n].get(i).copied(),
            }
        };
        let steps = prompts.iter().map(Vec::len).max().unwrap_or(1) + 31;
        for rung in e.decode_rungs() {
            let streams = (rung as usize).min(slots);
            let dp = e.decode_prog_for(streams).0;
            let mut out = vec![0u32; slots];
            let mut trace = vec![Vec::new(); streams];
            for i in 0..steps {
                let ids: Vec<u32> = (0..slots).map(|s| forced(s, i).unwrap_or(out[s])).collect();
                let at = |s: usize, v: usize| if s < streams { v as u32 } else { 0 };
                let pos: Vec<u32> = (0..slots).map(|s| at(s, 1 + i)).collect();
                let kvlen: Vec<u32> = (0..slots).map(|s| at(s, 2 + i)).collect();
                out = e.decode_step_batched_at(&pos, &kvlen, &ids, dp).unwrap();
                for (s, t) in trace.iter_mut().enumerate() {
                    t.push(out[s]);
                }
            }
            for (s, t) in trace.iter().enumerate() {
                eprintln!("rung {streams} stream {s}: {t:?}");
            }
        }
    }

    /// The prefill chunks of an object set, without the server: prompt s of
    /// `PLOW_TEST_TPU_PROMPT` (as `engine_decode_tokens`) is prefilled into slot s, then the
    /// streams decode together for 32 greedy steps. Prints each stream's prefill time and its
    /// tokens, the first being the prefill's.
    #[test]
    #[ignore = "requires a live TPU and matching checkpoint and object set"]
    fn engine_prefill_tokens() {
        use crate::serve::cpu_serve::SlotEngine;
        let (Ok(lib), Ok(objects), Ok(ckpt), Ok(text)) = (
            std::env::var("PLOW_TEST_LIBTPU"),
            std::env::var("PLOW_TEST_TPU_OBJECTS"),
            std::env::var("PLOW_TEST_TPU_CKPT"),
            std::env::var("PLOW_TEST_TPU_PROMPT"),
        ) else {
            panic!("required TPU test inputs or program unavailable");
        };
        let prompts: Vec<Vec<u32>> = text
            .split(';')
            .map(|p| p.split(',').map(|t| t.trim().parse().unwrap()).collect())
            .collect();
        let mut e =
            TpuEngine::load(Path::new(&lib), Path::new(&objects), Path::new(&ckpt)).unwrap();
        let slots = e.slots;
        let streams = prompts.len().min(slots);
        let mut out = vec![0u32; slots];
        let mut took = Vec::new();
        for (s, prompt) in prompts.iter().take(streams).enumerate() {
            let t = std::time::Instant::now();
            out[s] = e.prefill_slot(s, prompt).unwrap();
            took.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let dp = e.decode_prog_for(streams).0;
        let mut trace: Vec<Vec<u32>> = out[..streams].iter().map(|&t| vec![t]).collect();
        for i in 0..32 {
            let at = |s: usize, more: usize| match prompts.get(s) {
                Some(p) if s < streams => (p.len() + i + more) as u32,
                _ => 0,
            };
            let pos: Vec<u32> = (0..slots).map(|s| at(s, 0)).collect();
            let kvlen: Vec<u32> = (0..slots).map(|s| at(s, 1)).collect();
            out = e.decode_step_batched_at(&pos, &kvlen, &out, dp).unwrap();
            for (s, t) in trace.iter_mut().enumerate() {
                t.push(out[s]);
            }
        }
        for (s, t) in trace.iter().enumerate() {
            eprintln!(
                "prefill stream {s} ({} tokens, {:.1} ms): {t:?}",
                prompts[s].len(),
                took[s]
            );
        }
    }

    /// A slot's state to the host and back, without the server: streams decode 24 tokens, slot
    /// 0 is saved and loaded into slot 1, and saving slot 1 then returns the same bytes; the
    /// two slots, fed the same token, then decode the same tokens. Prints both times, and the
    /// device memory in use and at its peak after a prefill through the widest context bucket
    /// and after the saves.
    #[test]
    #[ignore = "requires a live TPU and matching checkpoint and object set"]
    fn engine_park_round_trip() {
        use crate::serve::cpu_serve::SlotEngine;
        let (Ok(lib), Ok(objects), Ok(ckpt)) = (
            std::env::var("PLOW_TEST_LIBTPU"),
            std::env::var("PLOW_TEST_TPU_OBJECTS"),
            std::env::var("PLOW_TEST_TPU_CKPT"),
        ) else {
            panic!("required TPU test inputs or program unavailable");
        };
        let mut e =
            TpuEngine::load(Path::new(&lib), Path::new(&objects), Path::new(&ckpt)).unwrap();
        let Some(rung) = e.decode_rungs().into_iter().find(|&r| r >= 2) else {
            panic!("required TPU test inputs or program unavailable");
        };
        if !e.parks_slots() {
            panic!("object set lacks a required TPU test capability");
        }
        let (slots, streams) = (e.slots, rung as usize);
        let memory = |e: &TpuEngine, at: &str| {
            let m = e.set.device().memory_stats(e.set.device).unwrap();
            let mib = |b: u64| b >> 20;
            eprintln!(
                "memory {at}: in use {} MiB, peak {} MiB, limit {} MiB",
                mib(m.bytes_in_use),
                m.peak_bytes_in_use.map_or(0, mib),
                m.bytes_limit.map_or(0, mib)
            );
        };
        memory(&e, "loaded");
        let widest = e.prefill_buckets().last().unwrap().1 as usize;
        let long: Vec<u32> = (0..e.ctx / 2 + widest)
            .map(|i| 1000 + (i % 5000) as u32)
            .collect();
        e.prefill_slot(slots - 1, &long).unwrap();
        memory(&e, "after a prefill past half the context");
        let dp = e.decode_prog_for(streams).0;
        let mut out: Vec<u32> = (0..slots).map(|s| 1000 + 37 * s as u32).collect();
        let mut step = |e: &mut TpuEngine, i: usize, ids: &[u32]| {
            let at = |s: usize, v: usize| if s < streams { v as u32 } else { 0 };
            let pos: Vec<u32> = (0..slots).map(|s| at(s, 1 + i)).collect();
            let kvlen: Vec<u32> = (0..slots).map(|s| at(s, 2 + i)).collect();
            e.decode_step_batched_at(&pos, &kvlen, ids, dp).unwrap()
        };
        for i in 0..24 {
            out = step(&mut e, i, &out);
        }
        let t = std::time::Instant::now();
        let saved = e.park_slot(0).unwrap();
        let save_ms = t.elapsed().as_secs_f64() * 1e3;
        assert_ne!(
            saved,
            e.park_slot(1).unwrap(),
            "two streams hold different state"
        );
        let t = std::time::Instant::now();
        e.unpark_slot(1, &saved).unwrap();
        let load_ms = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(
            saved,
            e.park_slot(1).unwrap(),
            "a loaded slot saves the same bytes"
        );
        let bytes: usize = saved.iter().map(Vec::len).sum();
        eprintln!("park: {bytes} bytes, save {save_ms:.1} ms, load {load_ms:.1} ms");
        memory(&e, "after the saves and the load");
        for i in 24..32 {
            out[1] = out[0];
            out = step(&mut e, i, &out);
            assert_eq!(
                out[1], out[0],
                "step {i}: the loaded slot continues slot 0's stream"
            );
        }
    }

    /// The packed launches of an object set, without the server: the prompts of
    /// `PLOW_TEST_TPU_PROMPT` (as `engine_decode_tokens`) enter one per launch, each cut to the
    /// set's widest lane, while every stream already in decodes one token in the same launch;
    /// 16 more launches follow the last entry. Prints each stream's tokens.
    #[test]
    #[ignore = "requires a live TPU and matching checkpoint and object set"]
    fn engine_mix_tokens() {
        use crate::exec::cpu::engine::PackMember;
        use crate::serve::cpu_serve::SlotEngine;
        let (Ok(lib), Ok(objects), Ok(ckpt), Ok(text)) = (
            std::env::var("PLOW_TEST_LIBTPU"),
            std::env::var("PLOW_TEST_TPU_OBJECTS"),
            std::env::var("PLOW_TEST_TPU_CKPT"),
            std::env::var("PLOW_TEST_TPU_PROMPT"),
        ) else {
            panic!("required TPU test inputs or program unavailable");
        };
        let mut e =
            TpuEngine::load(Path::new(&lib), Path::new(&objects), Path::new(&ckpt)).unwrap();
        let Some((widest, ..)) = e.pack_lanes() else {
            panic!("required TPU test inputs or program unavailable");
        };
        let prompts: Vec<Vec<u32>> = text
            .split(';')
            .map(|p| p.split(',').map(|t| t.trim().parse().unwrap()).collect())
            .map(|p: Vec<u32>| p[..p.len().min(widest as usize)].to_vec())
            .take(e.slots)
            .collect();
        let streams = prompts.len();
        let mut trace: Vec<Vec<u32>> = vec![Vec::new(); streams];
        for launch in 0..streams + 16 {
            let running = launch.min(streams);
            let feeds: Vec<[u32; 1]> = (0..running).map(|s| [*trace[s].last().unwrap()]).collect();
            let mut members: Vec<PackMember<'_>> = (0..running)
                .map(|s| PackMember {
                    slot: s,
                    c0: (prompts[s].len() + trace[s].len() - 1) as u32,
                    rows: &feeds[s],
                    sample: true,
                })
                .collect();
            if launch < streams {
                members.push(PackMember {
                    slot: launch,
                    c0: 0,
                    rows: &prompts[launch],
                    sample: true,
                });
            }
            let tokens = e.prefill_packed(&members).unwrap();
            for (m, &t) in members.iter().zip(&tokens) {
                trace[m.slot].push(t);
            }
        }
        for (s, t) in trace.iter().enumerate() {
            eprintln!("mix stream {s} ({} tokens): {t:?}", prompts[s].len());
        }
    }
}
