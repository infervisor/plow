use super::*;
use crate::exec::terminal_layout::layout;
use packet::dev::{StreamEnt, Wait};

pub(super) struct PackedTerminal {
    template: [DevInst64; 5],
    capacity: usize,
    /// The head's input: row `i` = sample row `i`'s final-norm hidden, `hidden_bytes` pitched.
    hidden: u64,
    hidden_bytes: u64,
    rows: DeviceMem,
    _selected: DeviceMem,
    _normalized: DeviceMem,
    _tensors: DeviceMem,
    program: plow_asset::aux_program::Program,
    arg: DevProgram,
    counter_bytes: usize,
    _tables: Vec<DeviceMem>,
    /// Sample rows and patched instructions, two pinned sets alternating per launch: a parked
    /// launch's uploads are still queued behind the body kernel when the host stages the next.
    host_rows: [PinnedHost; 2],
    rows_len: [usize; 2],
    insts: [Vec<DevInst64>; 2],
    /// Pinned instruction staging: `[full | window_a | window_b]` per alternating stage.
    insts_pin: [PinnedHost; 2],
    inst_bytes: usize,
    stage: usize,
    host_ids: PinnedHost,
    /// The next launch's ids and logits are already in place (the KV-shared tail ran the head).
    skip: bool,
    /// The lm_head as tiered cuBLASLt matmuls (`PLOW_TERMINAL_LT`): window A (gather, norm),
    /// the smallest tier `>= count`, window B (softcap, argmax, fin). Rows past `count` read
    /// stale gathered rows; nothing consumes their logits.
    head_lt: Option<HeadLt>,
    /// Window A and B instruction sets per staging set, derived from `insts` at launch.
    insts_split: [[Vec<DevInst64>; 2]; 2],
}

struct HeadLt {
    tiers: Vec<(u32, Arc<crate::device::cuda::lt::Plan>)>,
    input: u64,
    weight: u64,
    output: u64,
}

fn terminal_lt_tiers(capacity: u32) -> Vec<u32> {
    let mut tiers: Vec<u32> = [8u32, 16, 32, 64, 128]
        .into_iter()
        .filter(|&m| m < capacity)
        .collect();
    tiers.push(capacity);
    tiers
}

pub(super) fn chain(
    insts: Vec<DevInst64>,
    grid: u32,
    rows: u32,
) -> plow_asset::aux_program::Program {
    let mut per_cu = vec![Vec::new(); grid as usize];
    let mut queue = Vec::new();
    let mut waits = Vec::new();
    let mut succs = Vec::new();
    for (i, inst) in insts.iter().enumerate() {
        let wait_ofs = waits.len() as u32;
        if i > 0 {
            waits.push(Wait {
                id: i as u32 - 1,
                threshold: insts[i - 1].blocks as u32,
            });
        }
        succs.push(i as u32);
        for slice in 0..inst.blocks as u32 {
            let entry = StreamEnt {
                inst: i as u32,
                slice,
                wait_ofs,
                succ_ofs: i as u32,
                wait_len: u16::from(i > 0),
                succ_len: 1,
                flags: 0,
                seg: 0,
            };
            queue.push(entry);
            per_cu[slice as usize % grid as usize].push(entry);
        }
    }
    let mut stream = Vec::new();
    let mut stream_ofs = Vec::new();
    let mut stream_len = Vec::new();
    for entries in per_cu {
        stream_ofs.push(stream.len() as u32);
        stream_len.push(entries.len() as u32);
        stream.extend(entries);
    }
    plow_asset::aux_program::Program {
        rows,
        n_counter: insts.len() as u32,
        insts,
        stream,
        stream_ofs,
        stream_len,
        waits,
        succs,
        gq_seg_ofs: vec![0, queue.len() as u32],
        gq_stream: queue,
    }
}

impl PackedTerminal {
    pub(super) fn patch_discarded_tail(&self, bucket: &mut PrefillBucket, discard: bool) {
        let end = bucket.h_inst.len();
        let len = self
            .template
            .iter()
            .filter(|inst| inst.op != DevOp::Nop as u16)
            .count();
        for (inst, original) in bucket.h_inst[end - len..].iter_mut().zip(
            self.template
                .iter()
                .filter(|inst| inst.op != DevOp::Nop as u16),
        ) {
            inst.op = if discard {
                DevOp::Nop as u16
            } else {
                original.op
            };
        }
        bucket.inst_range.end = end;
    }

    pub(super) fn load(e: &GpuEngine) -> Result<Option<Self>> {
        if e.packed_prefill.is_none() || e.pf_batch.is_none() {
            tracing::info!(
                packed = e.packed_prefill.is_some(),
                pf_batch = e.pf_batch.is_some(),
                "compact terminal off: no packed prefill batch"
            );
            return Ok(None);
        }
        let Some(first) = e
            .prefill
            .first()
            .and_then(|b| layout(&b.h_inst, b.t, e.t_logits, e.t_ids))
        else {
            tracing::info!("compact terminal off: the prefill tail is not a terminal layout");
            return Ok(None);
        };
        for bucket in &e.prefill {
            let Some(mut tail) = layout(&bucket.h_inst, bucket.t, e.t_logits, e.t_ids) else {
                tracing::info!(rows = bucket.t, "compact terminal off: bucket tail differs");
                return Ok(None);
            };
            tail[0].i[0] = first[0].i[0];
            tail[0].blocks = first[0].blocks;
            tail[1].i[4] = first[1].i[4];
            tail[1].i[6] = first[1].i[6];
            tail[1].i[7] = first[1].i[7];
            if tail != first {
                tracing::info!(
                    rows = bucket.t,
                    "compact terminal off: bucket tail fields differ"
                );
                return Ok(None);
            }
        }
        let module = e.module_pf.as_ref().ok_or_else(|| {
            RuntimeError::Rejected("compact terminal requires a prefill object".into())
        })?;
        if e.be.module_global_u32(module, "plow_row_gather_1")? != Some(1) {
            tracing::info!("compact terminal off: the prefill object has no row-gather arm");
            return Ok(None);
        }
        let [norm, head, _, max, _] = first;
        let head_v = head.as_gemm().expect("validated head GEMM");
        let max_v = max.as_argmax().expect("validated Argmax");
        let fin_v = first[4].as_argmax_fin().expect("validated ArgmaxFin");
        let post_norm = norm.op == DevOp::Nop as u16;
        let (source_id, hidden) = if post_norm {
            (head_v.a, head_v.k)
        } else {
            let n = norm.as_rms_norm().expect("validated RmsNorm");
            (n.x, n.feat)
        };
        let source = &e.devp[source_id as usize];
        for id in [
            norm.as_rms_norm().map_or(TENSOR_NONE16, |n| n.out),
            head_v.c,
            max_v.part,
            fin_v.ids,
        ] {
            if id == TENSOR_NONE16 {
                continue;
            }
            let destination = &e.devp[id as usize];
            if source.base < destination.base + destination.len
                && destination.base < source.base + source.len
            {
                tracing::info!(
                    tensor = id,
                    "compact terminal off: tail output overlaps its source"
                );
                return Ok(None);
            }
        }
        let capacity = e.batch;
        let blocks = u16::try_from(capacity)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                RuntimeError::Rejected("compact terminal capacity out of range".into())
            })?;
        let elements = (capacity as u32).checked_mul(head_v.n).ok_or_else(|| {
            RuntimeError::Rejected("compact terminal logits extent overflow".into())
        })?;
        let selected = e.be.alloc(0, capacity as u64 * hidden as u64 * 2)?;
        let normalized = e.be.alloc(0, selected.len)?;
        let rows = e.be.alloc(0, capacity as u64 * 4)?;
        let mut pointers: Vec<u64> = e.devp.iter().map(|mem| mem.base).collect();
        let handle = u16::try_from(pointers.len())
            .ok()
            .filter(|&h| h < TENSOR_NONE16 - 2)
            .ok_or_else(|| {
                RuntimeError::Rejected("compact terminal tensor handles exhausted".into())
            })?;
        pointers.extend([selected.base, normalized.base, rows.base]);
        for (id, bytes) in [
            (source_id, e.pf_max_rows() as u64 * hidden as u64 * 2),
            (
                norm.as_rms_norm().map_or(source_id, |n| n.gamma),
                hidden as u64 * 2,
            ),
            (head_v.b, head_v.n as u64 * hidden as u64 * 2),
            (head_v.c, capacity as u64 * head_v.n as u64 * 2),
            (max_v.part, capacity as u64 * max_v.blocks as u64 * 8),
            (e.t_ids as u16, capacity as u64 * 4),
        ] {
            if e.devp.get(id as usize).is_none_or(|m| m.len < bytes) {
                return Err(RuntimeError::Rejected(format!(
                    "compact terminal tensor {id} needs {bytes} bytes"
                )));
            }
        }
        let tensors = e.be.alloc(0, pointers.len() as u64 * 8)?;
        e.be.upload(&tensors, 0, pod_bytes(&pointers))?;
        let gather = packet::inst_views::RowGatherInst64::new(
            blocks,
            handle,
            source_id,
            handle + 2,
            capacity as u32,
            hidden,
            e.pf_max_rows() as u32,
        )
        .into_raw();
        let mut insts = vec![gather];
        insts.extend(first);
        if post_norm {
            insts[2].as_gemm_mut().expect("head GEMM").a = handle;
        } else {
            let n = insts[1].as_rms_norm_mut().expect("RmsNorm");
            n.out = handle + 1;
            n.x = handle;
            n.rows = capacity as u32;
            n.blocks = blocks;
            insts[2].as_gemm_mut().expect("head GEMM").a = handle + 1;
        }
        {
            let h = insts[2].as_gemm_mut().expect("head GEMM");
            h.m = capacity as u32;
            h.a_row0 = 0;
            // The gathered activation buffer does not match the packet's tensor map.
            h.tmap_a = 0;
            h.tmap_b = 0;
        }
        if let Some(cap) = insts[3].as_soft_cap_mut() {
            cap.elements = elements;
        }
        insts[4].as_argmax_mut().expect("Argmax").n_batch = capacity as u32;
        insts[5].as_argmax_fin_mut().expect("ArgmaxFin").n_batch = capacity as u32;
        let program = chain(insts, e.grid_pf, capacity as u32);
        plow_asset::aux_program::Section {
            n_cu: e.grid_pf,
            programs: vec![program.clone()],
        }
        .validate(pointers.len())
        .map_err(RuntimeError::Rejected)?;
        let (arg, _, counter_bytes, tables) =
            super::mixed_step::upload_program(&e.be, &program, tensors.base, 0, 0)?;
        tracing::info!(capacity, hidden, post_norm, "compact terminal on");
        let head_input = if post_norm {
            selected.base
        } else {
            normalized.base
        };
        let head_lt = Self::head_lt(e, &head, head_input, capacity)?;
        let inst_bytes = program.insts.len() * std::mem::size_of::<DevInst64>();
        let row_bytes = (capacity * 4).max(4);
        let inst_pin_bytes = (inst_bytes * 3).max(64);
        Ok(Some(Self {
            template: first,
            capacity,
            hidden: head_input,
            hidden_bytes: u64::from(hidden) * 2,
            rows,
            _selected: selected,
            _normalized: normalized,
            _tensors: tensors,
            insts: [program.insts.clone(), program.insts.clone()],
            insts_pin: [
                e.be.host_alloc_pinned(inst_pin_bytes)?,
                e.be.host_alloc_pinned(inst_pin_bytes)?,
            ],
            inst_bytes,
            program,
            stage: 0,
            arg,
            counter_bytes,
            _tables: tables,
            host_rows: [
                e.be.host_alloc_pinned(row_bytes)?,
                e.be.host_alloc_pinned(row_bytes)?,
            ],
            rows_len: [0, 0],
            host_ids: e.be.host_alloc_pinned(capacity * 4)?,
            skip: false,
            head_lt,
            insts_split: [[Vec::new(), Vec::new()], [Vec::new(), Vec::new()]],
        }))
    }

    /// Tiered terminal lm_head plans on the engine's Lt handle (`M` in `[8, 16, 32, 64, 128]`
    /// capped at `capacity`), N = vocab, K = hidden; shapes and tensors 16-aligned.
    fn head_lt(
        e: &GpuEngine,
        head: &DevInst64,
        input: u64,
        capacity: usize,
    ) -> Result<Option<HeadLt>> {
        let Some(lt) = &e.terminal_lt else {
            return Ok(None);
        };
        if !crate::config::RuntimeConfig::get().nv.terminal_lt {
            return Ok(None);
        }
        let head_v = head.as_gemm().expect("validated head GEMM");
        let (n, k) = (head_v.n, head_v.k);
        let weight = e.devp[head_v.b as usize].base;
        let output = e.devp[head_v.c as usize].base;
        if n % 16 != 0 || k % 16 != 0 || [input, weight, output].iter().any(|p| p % 16 != 0) {
            tracing::info!(
                n,
                k,
                "compact terminal head stays on the interpreter: cuBLASLt needs 16-aligned shapes and tensors"
            );
            return Ok(None);
        }
        let tier_ms = terminal_lt_tiers(capacity as u32);
        let mut tiers = Vec::with_capacity(tier_ms.len());
        for &m in &tier_ms {
            let plan = lt.plan(m, n, k, weight, None, &[m], &[n])?;
            tiers.push((m, plan));
        }
        tracing::info!(?tier_ms, n, k, "compact terminal head tiered on cuBLASLt");
        Ok(Some(HeadLt {
            tiers,
            input,
            weight,
            output,
        }))
    }

    /// One cooperative window of the terminal program whose instructions are already uploaded.
    fn window(&self, e: &GpuEngine) -> Result<()> {
        e.be.memset_d8_async(self.arg.counters, 0, self.counter_bytes, &e.stream)?;
        let mut arg = self.arg;
        let mut params = [&mut arg as *mut DevProgram as *mut std::ffi::c_void];
        e.be.launch_cooperative(
            e.f_pf.unwrap(),
            e.grid_pf,
            BLOCK,
            e.smem_pf,
            &mut params,
            Some(&e.stream),
        )
    }

    fn ids(&self, count: usize) -> &[u32] {
        bytemuck::cast_slice(&self.host_ids.as_slice()[..count * 4])
    }

    /// Stage and launch the terminal for the rows in `host_rows`, leaving the stream
    /// unsynchronized. [`Self::run`] reads the ids back and waits; the decode pipeline instead
    /// parks the launch behind its own event and reads the ids a tick later.
    /// Take the next staging set, filling it with `rows`. Two consecutive launches never share
    /// one, which is what lets a parked launch's uploads still be in flight.
    pub(super) fn stage_rows(&mut self, rows: &[u32]) -> usize {
        let i = self.stage;
        self.stage ^= 1;
        self.rows_len[i] = rows.len();
        let copy = rows.len().min(self.capacity);
        if copy > 0 {
            let dst: &mut [u32] = bytemuck::cast_slice_mut(self.host_rows[i].as_mut_slice());
            dst[..copy].copy_from_slice(&rows[..copy]);
        }
        i
    }

    pub(super) fn hidden_rows(&self) -> (u64, u64) {
        (self.hidden, self.hidden_bytes)
    }

    pub(super) fn skip_next(&mut self) {
        self.skip = true;
    }

    pub(super) fn launch(&mut self, e: &GpuEngine, live: usize, i: usize) -> Result<()> {
        let len = self.rows_len[i];
        if std::mem::take(&mut self.skip) || len == 0 {
            return Ok(());
        }
        let staged_rows: &[u32] = &bytemuck::cast_slice::<u8, u32>(self.host_rows[i].as_slice())
            [..len.min(self.capacity)];
        if len > self.capacity || staged_rows.iter().any(|&r| r as usize >= live) {
            return Err(RuntimeError::Rejected(
                "compact terminal sample rows out of bounds".into(),
            ));
        }
        let count = len as u32;
        {
            let gather = self.insts[i][0].as_row_gather_mut().expect("RowGather");
            gather.count = count;
            gather.max_rows = live as u32;
        }
        if let Some(norm) = self.insts[i][1].as_rms_norm_mut() {
            norm.rows = count;
        }
        self.insts[i][2].as_gemm_mut().expect("head GEMM").m = count;
        let vocab = self.template[1].as_gemm().expect("head GEMM").n;
        if let Some(cap) = self.insts[i][3].as_soft_cap_mut() {
            cap.elements = count * vocab;
        }
        self.insts[i][4].as_argmax_mut().expect("Argmax").n_batch = count;
        self.insts[i][5]
            .as_argmax_fin_mut()
            .expect("ArgmaxFin")
            .n_batch = count;
        let lt = self.head_lt.as_ref().map(|h| {
            let (_, plan) = h
                .tiers
                .iter()
                .find(|(m, _)| *m >= count)
                .unwrap_or_else(|| h.tiers.last().expect("non-empty tiers"));
            (Arc::clone(plan), h.input, h.weight, h.output)
        });
        let inst_bytes = self.inst_bytes;
        if lt.is_some() {
            // Window A keeps [gather, norm], window B [softcap, argmax, fin]; the head is Nop
            // in both and runs as the matmul between them (the uploads and the windows are
            // stream-ordered, so one instruction buffer serves both).
            let [a, b] = &mut self.insts_split[i];
            a.clone_from(&self.insts[i]);
            b.clone_from(&self.insts[i]);
            for inst in &mut a[2..] {
                inst.op = DevOp::Nop as u16;
            }
            for inst in &mut b[..3] {
                inst.op = DevOp::Nop as u16;
            }
            let pin = self.insts_pin[i].as_mut_slice();
            pin[inst_bytes..2 * inst_bytes].copy_from_slice(pod_bytes(a));
            pin[2 * inst_bytes..3 * inst_bytes].copy_from_slice(pod_bytes(b));
        } else {
            let pin = self.insts_pin[i].as_mut_slice();
            pin[..inst_bytes].copy_from_slice(pod_bytes(&self.insts[i]));
        }
        let launched = (|| {
            // Both upload sources are pinned and alternating-set owned until stream drain.
            unsafe {
                e.be.memcpy_htod_async(
                    self.rows.base,
                    &self.host_rows[i].as_slice()[..len * 4],
                    &e.stream,
                )?;
            }
            let Some((plan, input, weight, output)) = &lt else {
                unsafe {
                    e.be.memcpy_htod_async(
                        self.arg.insts,
                        &self.insts_pin[i].as_slice()[..inst_bytes],
                        &e.stream,
                    )?;
                }
                return self.window(e);
            };
            unsafe {
                e.be.memcpy_htod_async(
                    self.arg.insts,
                    &self.insts_pin[i].as_slice()[inst_bytes..2 * inst_bytes],
                    &e.stream,
                )?;
            }
            self.window(e)?;
            plan.run(*input, *weight, *output, &e.stream)?;
            unsafe {
                e.be.memcpy_htod_async(
                    self.arg.insts,
                    &self.insts_pin[i].as_slice()[2 * inst_bytes..3 * inst_bytes],
                    &e.stream,
                )?;
            }
            self.window(e)
        })();
        if let Err(error) = launched {
            let _ = e.be.stream_synchronize(&e.stream);
            return Err(error);
        }
        Ok(())
    }

    pub(super) fn run(&mut self, e: &GpuEngine, live: usize, i: usize) -> Result<()> {
        if self.rows_len[i] == 0 {
            return Ok(());
        }
        self.launch(e, live, i)?;
        self.read(e, i)
    }

    /// Read the launched terminal's ids back (after anything else enqueued behind it) and wait.
    fn read(&mut self, e: &GpuEngine, i: usize) -> Result<()> {
        self.enqueue_read(e, i)?;
        self.wait_read(e, i)
    }

    fn enqueue_read(&mut self, e: &GpuEngine, i: usize) -> Result<()> {
        let output_bytes = self.rows_len[i] * 4;
        // SAFETY: the pinned slab lives on self past the synchronize in `wait_read`.
        let read = unsafe {
            e.be.memcpy_dtoh_async(
                &mut self.host_ids.as_mut_slice()[..output_bytes],
                e.devp[e.t_ids].base,
                &e.stream,
            )
        };
        if let Err(error) = read {
            let _ = e.be.stream_synchronize(&e.stream);
            return Err(error);
        }
        Ok(())
    }

    fn wait_read(&mut self, e: &GpuEngine, i: usize) -> Result<()> {
        if let Err(error) = e.be.stream_synchronize(&e.stream) {
            let _ = e.be.stream_synchronize(&e.stream);
            return Err(error);
        }
        if self
            .ids(self.rows_len[i])
            .iter()
            .any(|&id| id as usize >= e.vocab)
        {
            return Err(RuntimeError::Device(
                "compact terminal produced an invalid token".into(),
            ));
        }
        Ok(())
    }

    /// Enqueue the terminal for `rows` (and the device sampler with `specs`) and the ids'
    /// read-back, leaving the stream unsynchronized; [`Self::finish_rows`] waits and returns the
    /// ids. Split so a launch window can run host work in between.
    pub(super) fn begin_rows(
        &mut self,
        e: &mut GpuEngine,
        rows: &[u32],
        live: usize,
        specs: Option<(&[DevSample], &[u32])>,
    ) -> Result<usize> {
        let i = self.stage_rows(rows);
        if rows.is_empty() {
            return Ok(i);
        }
        self.launch(e, live, i)?;
        if let Some((specs, slots)) = specs {
            if let Err(error) = e.launch_sampler_rows(specs, slots) {
                let _ = e.be.stream_synchronize(&e.stream);
                return Err(error);
            }
        }
        self.enqueue_read(e, i)?;
        Ok(i)
    }

    pub(super) fn finish_rows(&mut self, e: &GpuEngine, i: usize) -> Result<&[u32]> {
        if self.rows_len[i] == 0 {
            // An enqueue-only body still needs retirement when S=0.
            e.be.stream_synchronize(&e.stream)?;
            return Ok(self.ids(0));
        }
        self.wait_read(e, i)?;
        Ok(self.ids(self.rows_len[i]))
    }
}

impl GpuEngine {
    pub fn has_packed_terminal(&self) -> bool {
        self.packed_terminal.is_some()
    }

    pub fn prefill_batched_complete(
        &mut self,
        reqs: &[PfBatchReq<'_>],
        out: &mut Vec<(usize, u32)>,
    ) -> Result<()> {
        let r = self.prefill_batched_complete_unchecked(reqs, out);
        self.note_step_result(r.is_err());
        r
    }

    fn prefill_batched_complete_unchecked(
        &mut self,
        reqs: &[PfBatchReq<'_>],
        out: &mut Vec<(usize, u32)>,
    ) -> Result<()> {
        if self.packed_terminal.is_none() {
            return Err(RuntimeError::Rejected(
                "compact packed terminal unavailable".into(),
            ));
        }
        out.clear();
        self.prefill_batched(reqs)?;
        let mut terminal = self.packed_terminal.take().unwrap();
        let mut rows: smallvec::SmallVec<[u32; 16]> = Default::default();
        let mut live = 0;
        for req in reqs {
            live += req.len;
            if req.c0 + req.len == req.prompt.len() {
                rows.push((live - 1) as u32);
            }
        }
        let i = terminal.stage_rows(&rows);
        let result = terminal.run(self, live, i);
        if result.is_ok() {
            let ids = terminal.ids(rows.len());
            out.extend(
                reqs.iter()
                    .filter(|r| r.c0 + r.len == r.prompt.len())
                    .map(|r| r.slot)
                    .zip(ids.iter().copied()),
            );
        }
        self.packed_terminal = Some(terminal);
        result?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tail() -> Vec<DevInst64> {
        let mut ops: Vec<_> = [
            DevOp::RmsNorm,
            DevOp::Gemm,
            DevOp::SoftCap,
            DevOp::Argmax,
            DevOp::ArgmaxFin,
        ]
        .into_iter()
        .map(|op| DevInst64 {
            op: op as u16,
            blocks: 1,
            t: [TENSOR_NONE16; 8],
            ..Default::default()
        })
        .collect();
        ops[0].t[..3].copy_from_slice(&[1, 2, 3]);
        ops[0].i[..2].copy_from_slice(&[128, 32]);
        ops[0].blocks = 128;
        ops[1].t[..3].copy_from_slice(&[4, 1, 5]);
        ops[1].i[..3].copy_from_slice(&[1, 64, 32]);
        ops[1].i[4] = 127;
        ops[1].blocks = 8;
        ops[2].t[..2].copy_from_slice(&[4, 4]);
        ops[2].i[0] = 64;
        ops[3].t[..2].copy_from_slice(&[6, 4]);
        ops[3].i[0] = 64;
        ops[3].blocks = 4;
        ops[4].t[..2].copy_from_slice(&[0, 6]);
        ops[4].i[0] = 4;
        ops
    }

    #[test]
    fn compact_tail_preserves_uncapped_norm_and_accepts_paired_maps() {
        let mut ops = tail();
        ops.remove(2);
        ops[0].i[7] = 1;
        ops[1].i[6] = 12;
        ops[1].i[7] = 13;
        let parsed = layout(&ops, 128, 4, 0).unwrap();
        assert_eq!(parsed[0], ops[0]);
        assert_eq!(parsed[1], ops[1]);
        assert_eq!(parsed[2].op, DevOp::Nop as u16);
        assert_eq!(parsed[3..], ops[2..]);
        let program = chain(parsed.to_vec(), 8, 1);
        plow_asset::aux_program::Section {
            n_cu: 8,
            programs: vec![program],
        }
        .validate(7)
        .unwrap();
        ops[1].i[7] = 0;
        assert!(layout(&ops, 128, 4, 0).is_none());
    }

    #[test]
    fn compact_tail_accepts_a_post_norm_head_and_gathers_its_input() {
        // A packet whose final norm is not the generic RmsNorm ends [head, argmax, fin].
        let mut ops = tail();
        ops.remove(2);
        ops[0].op = DevOp::QwenRmsNorm as u16;
        let parsed = layout(&ops, 128, 4, 0).unwrap();
        assert_eq!(parsed[0].op, DevOp::Nop as u16);
        assert_eq!(parsed[1], ops[1]);
        assert_eq!(parsed[2].op, DevOp::Nop as u16);
        assert_eq!(parsed[3..], ops[2..]);
        for head in [DevOp::GemmSmall, DevOp::GemmMed, DevOp::Gemv] {
            ops[1].op = head as u16;
            assert!(layout(&ops, 128, 4, 0).is_some());
        }
        ops[1].op = DevOp::GemvFp8 as u16;
        assert!(layout(&ops, 128, 4, 0).is_none());
        ops[1].op = DevOp::Gemm as u16;
        ops[1].i[4] = 0;
        assert!(layout(&ops, 128, 4, 0).is_none());
        ops[1].i[4] = 127;
        ops[1].t[1] = ops[1].t[0];
        assert!(layout(&ops, 128, 4, 0).is_none());
    }

    #[test]
    fn compact_tail_refuses_changed_math_and_broken_dependencies() {
        assert!(layout(&tail(), 128, 4, 0).is_some());
        for mutate in [
            |ops: &mut Vec<DevInst64>| ops[1].op = DevOp::Gemv as u16,
            |ops: &mut Vec<DevInst64>| ops[1].i[6] = 1,
            |ops: &mut Vec<DevInst64>| ops[1].i[4] = 126,
            |ops: &mut Vec<DevInst64>| ops[1].t[1] = 2,
            |ops: &mut Vec<DevInst64>| ops[4].i[0] = 3,
            |ops: &mut Vec<DevInst64>| ops[0].t[1] = 4,
        ] {
            let mut ops = tail();
            mutate(&mut ops);
            assert!(layout(&ops, 128, 4, 0).is_none());
        }
        assert!(layout(&[], 0, 4, 0).is_none());
    }

    #[test]
    fn terminal_chain_covers_each_slice_and_waits_for_all_producer_slices() {
        let program = chain(tail(), 8, 1);
        plow_asset::aux_program::Section {
            n_cu: 8,
            programs: vec![program.clone()],
        }
        .validate(7)
        .unwrap();
        for (i, inst) in program.insts.iter().enumerate() {
            let entries: Vec<_> = program
                .gq_stream
                .iter()
                .filter(|e| e.inst == i as u32)
                .collect();
            assert_eq!(entries.len(), inst.blocks as usize);
            for (slice, entry) in entries.into_iter().enumerate() {
                assert_eq!(entry.slice, slice as u32);
                if i > 0 {
                    let wait = &program.waits[entry.wait_ofs as usize];
                    assert_eq!(wait.id, i as u32 - 1);
                    assert_eq!(wait.threshold, program.insts[i - 1].blocks as u32);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires H100 packed-prefix assets and ordinary prefix_logits reference outputs"]
    fn packed_terminal_sparse_slots_match_full_ordinary_logits() {
        let assets = PathBuf::from(std::env::var("PACKED_TERMINAL_TEST_ASSETS").unwrap());
        let reference = PathBuf::from(std::env::var("PACKED_TERMINAL_TEST_REFERENCE").unwrap());
        let records: Vec<serde_json::Value> = (0..2)
            .map(|i| {
                serde_json::from_slice(&std::fs::read(reference.join(format!("{i}.json"))).unwrap())
                    .unwrap()
            })
            .collect();
        let prompts: Vec<Vec<u32>> = records
            .iter()
            .map(|r| serde_json::from_value(r["prompt_ids"].clone()).unwrap())
            .collect();
        let feeds: Vec<Vec<u32>> = records
            .iter()
            .map(|r| serde_json::from_value(r["selected_tokens"].clone()).unwrap())
            .collect();
        let expected: Vec<Vec<f32>> = (0..2)
            .map(|i| {
                std::fs::read(reference.join(format!("{i}.f32")))
                    .unwrap()
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect()
            })
            .collect();
        let mut e = GpuEngine::load(
            Arc::new(CudaBackend::new(0).unwrap()),
            &assets,
            &assets.join("checkpoint"),
        )
        .unwrap();
        assert!(e.has_packed_terminal() && e.batch >= 8);
        let slots = [e.batch - 1, e.batch / 2 - 1];
        let ends = [prompts[0].len() - 3, prompts[1].len() - 5];
        let mut pos = [0, 0];
        for i in 0..2 {
            e.begin_slot(slots[i], prompts[i].len() + 64).unwrap();
        }
        let mut output = Vec::new();
        while pos != ends {
            let active = (0..2).filter(|&i| pos[i] < ends[i]).count();
            let quota = e.pf_max_rows() / active;
            let requests: Vec<_> = (0..2)
                .filter(|&i| pos[i] < ends[i])
                .map(|i| PfBatchReq {
                    slot: slots[i],
                    prompt: &prompts[i],
                    c0: pos[i],
                    len: (ends[i] - pos[i]).min(quota),
                })
                .collect();
            e.prefill_batched_complete(&requests, &mut output).unwrap();
            assert!(output.is_empty());
            for r in requests {
                pos[slots.iter().position(|&s| s == r.slot).unwrap()] += r.len;
            }
        }
        let requests: Vec<_> = [1, 0]
            .into_iter()
            .map(|i| PfBatchReq {
                slot: slots[i],
                prompt: &prompts[i],
                c0: pos[i],
                len: prompts[i].len() - pos[i],
            })
            .collect();
        e.prefill_batched_complete(&requests, &mut output).unwrap();
        assert_eq!(
            output,
            vec![(slots[1], feeds[1][0]), (slots[0], feeds[0][0])]
        );
        let mut logits = Vec::new();
        for (row, i) in [1, 0].into_iter().enumerate() {
            e.logits_row(row, &mut logits).unwrap();
            assert_eq!(
                logits
                    .iter()
                    .zip(&expected[i][..e.vocab])
                    .position(|(a, b)| a.to_bits() != b.to_bits()),
                None,
                "terminal case {i}"
            );
        }
        let mut ids = Vec::new();
        for step in 1..64 {
            e.step_slots(
                &[
                    (slots[0], feeds[0][step - 1]),
                    (slots[1], feeds[1][step - 1]),
                ],
                &mut ids,
            )
            .unwrap();
            for i in 0..2 {
                e.logits_row(slots[i], &mut logits).unwrap();
                assert_eq!(
                    logits
                        .iter()
                        .zip(&expected[i][step * e.vocab..(step + 1) * e.vocab])
                        .position(|(a, b)| a.to_bits() != b.to_bits()),
                    None,
                    "case {i} step {step}"
                );
            }
        }
        eprintln!("PASS compact terminal: 128 full-logit snapshots, sparse slots {slots:?}, reversed request order, sample rows 4/7");

        for &slot in &slots {
            e.retire_slot(slot, false);
        }
        let slots = [slots[1], slots[0]];
        let mut requests = Vec::new();
        for i in 0..2 {
            e.begin_slot(slots[i], prompts[i].len() + 64).unwrap();
            assert_eq!(
                e.vmm
                    .as_ref()
                    .unwrap()
                    .kv
                    .as_ref()
                    .unwrap()
                    .mapped_rows(slots[i]),
                0
            );
            let cached = e.attach_prompt(slots[i], &prompts[i]).unwrap();
            assert_eq!(cached, (prompts[i].len() - 1) / 32 * 32);
            requests.push(PfBatchReq {
                slot: slots[i],
                prompt: &prompts[i],
                c0: cached,
                len: prompts[i].len() - cached,
            });
        }
        e.prefill_batched_complete(&requests, &mut output).unwrap();
        for step in 0..64 {
            if step > 0 {
                e.step_slots(
                    &[
                        (slots[0], feeds[0][step - 1]),
                        (slots[1], feeds[1][step - 1]),
                    ],
                    &mut ids,
                )
                .unwrap();
            }
            for i in 0..2 {
                e.logits_row(if step == 0 { i } else { slots[i] }, &mut logits)
                    .unwrap();
                assert!(
                    logits
                        .iter()
                        .zip(&expected[i][step * e.vocab..(step + 1) * e.vocab])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "cached case {i} step {step}"
                );
            }
        }
        eprintln!(
            "PASS cached compact terminal: 128 full-logit snapshots, retired and swapped slots"
        );

        for &slot in &slots {
            e.retire_slot(slot, false);
        }
        let prompt = &prompts[1][..2113];
        let mut cold = Vec::new();
        for (pass, slot) in [slots[0], slots[1]].into_iter().enumerate() {
            e.begin_slot(slot, prompt.len() + 16).unwrap();
            let mut pos = if pass == 0 {
                0
            } else {
                let cached = e.attach_prompt(slot, prompt).unwrap();
                assert_eq!(cached, 2112);
                cached
            };
            while pos < prompt.len() {
                let len = (prompt.len() - pos).min(e.pf_max_rows());
                e.prefill_batched_complete(
                    &[PfBatchReq {
                        slot,
                        prompt,
                        c0: pos,
                        len,
                    }],
                    &mut output,
                )
                .unwrap();
                pos += len;
            }
            let mut next = output[0].1;
            for step in 0..16 {
                e.logits_row(if step == 0 { 0 } else { slot }, &mut logits)
                    .unwrap();
                if pass == 0 {
                    cold.push(logits.clone());
                } else {
                    assert!(
                        logits
                            .iter()
                            .zip(&cold[step])
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "wrapped snapshot step {step}"
                    );
                }
                if step + 1 < 16 {
                    e.step_slots(&[(slot, next)], &mut ids).unwrap();
                    next = ids[0];
                }
            }
            e.retire_slot(slot, false);
        }
        eprintln!("PASS cached wrapped snapshot: boundary 2112, 16 full-logit frames exact");

        let prompt = &prompts[0][..e.pf_max_rows()];
        e.begin_slot(0, prompt.len() + 1).unwrap();
        e.prefill_batched_complete(
            &[PfBatchReq {
                slot: 0,
                prompt,
                c0: 0,
                len: prompt.len(),
            }],
            &mut output,
        )
        .unwrap();
        let mut packed_logits = Vec::new();
        e.logits_row(0, &mut packed_logits).unwrap();
        e.begin_slot(0, prompt.len() + 1).unwrap();
        e.run_one_prefill_chunk(e.f_pf.unwrap(), 0, prompt, 0, prompt.len())
            .unwrap();
        e.logits_row(0, &mut logits).unwrap();
        assert!(logits
            .iter()
            .zip(&packed_logits)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        e.begin_slot(0, prompt.len() + 1).unwrap();
        e.prefill_batched_complete(
            &[PfBatchReq {
                slot: 0,
                prompt,
                c0: 0,
                len: prompt.len(),
            }],
            &mut output,
        )
        .unwrap();
        e.logits_row(0, &mut logits).unwrap();
        assert!(logits
            .iter()
            .zip(&packed_logits)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        eprintln!(
            "PASS compact terminal: packed/ordinary/packed tail restoration, full logits exact"
        );
    }

    #[test]
    fn terminal_lt_tiers_cover_capacity() {
        assert_eq!(terminal_lt_tiers(1), vec![1]);
        assert_eq!(terminal_lt_tiers(8), vec![8]);
        assert_eq!(terminal_lt_tiers(12), vec![8, 12]);
        assert_eq!(terminal_lt_tiers(64), vec![8, 16, 32, 64]);
        assert_eq!(terminal_lt_tiers(128), vec![8, 16, 32, 64, 128]);
        assert_eq!(terminal_lt_tiers(200), vec![8, 16, 32, 64, 128, 200]);
    }
}
