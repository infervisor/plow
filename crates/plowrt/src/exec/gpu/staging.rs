use super::*;

/// Full model-load wall timeline (`PLOW_LOAD_PROFILE=1`).
///
/// Exclusive phases are sequential Instant walls that should sum ≈ total
/// `GpuEngine::load` elapsed. Overlay metrics (DMA events, prefetch wall/worker
/// sum, upload sub-Instants) overlap those phases and are printed as annotations.
pub(super) struct LoadTiming {
    pub(super) t0: std::time::Instant,
    // ---- exclusive wall phases ----
    pub(super) blob_ms: f64,
    pub(super) module_ms: f64,
    pub(super) vmm_ms: f64,
    /// Weight-slab bringup: VMM reserve+mapper spawn (µs), or the flat
    /// `cuMemAlloc` fallback (the §4b commit stall, when it is paid at all).
    pub(super) slab_ms: f64,
    /// Upload time actually blocked on the VMM mapper watermark (overlay
    /// inside upload_all; ≈0 when the mapper outruns the upload).
    pub(super) slab_wait_ms: f64,
    /// Final wait for the slab tail (KV is never written at load) after
    /// pipe.finish.
    pub(super) slab_join_ms: f64,
    pub(super) ckpt_open_ms: f64,
    pub(super) pipe_setup_ms: f64,
    pub(super) pipe_stream_ms: f64,
    pub(super) pipe_pinned_ms: f64,
    pub(super) pipe_events_ms: f64,
    pub(super) prefetch_spawn_ms: f64,
    pub(super) upload_all_ms: f64,
    pub(super) pipe_finish_ms: f64,
    pub(super) prefetch_join_ms: f64,
    pub(super) moe_ms: f64,
    pub(super) decode_tables_ms: f64,
    pub(super) prefill_ms: f64,
    pub(super) final_init_ms: f64,
    // ---- checkpoint open sub ----
    pub(super) ckpt_scan_ms: f64,
    pub(super) ckpt_mmap_ms: f64,
    pub(super) ckpt_meta_ms: f64,
    pub(super) ckpt_index_ms: f64,
    // ---- upload overlays (inside upload_all / finish) ----
    pub(super) host_memcpy_ms: f64,
    pub(super) host_memcpy_bytes: u64,
    pub(super) htod_enqueue_ms: f64,
    pub(super) dma_gpu_ms: f64,
    pub(super) dma_bytes: u64,
    pub(super) event_sync_ms: f64,
    pub(super) stream_sync_ms: f64,
    pub(super) memset_ms: f64,
    pub(super) n_tensors_uploaded: usize,
    pub(super) n_chunks: usize,
    // ---- alloc aggregates ----
    pub(super) alloc_ms: f64,
    pub(super) alloc_count: usize,
    pub(super) alloc_bytes: u64,
    /// Alloc Instant sum inside `upload_all` only (for upload_other residual).
    pub(super) alloc_upload_ms: f64,
    // ---- prefetch overlays ----
    pub(super) prefetch_wall_ms: f64,
    pub(super) prefetch_worker_ms: f64,
    pub(super) prefetch_bytes: u64,
    pub(super) prefetch_workers: usize,
    // ---- flame spans (name, t0_ms, t1_ms relative to load t0) ----
    pub(super) spans: Vec<(String, f64, f64)>,
}

impl LoadTiming {
    pub(super) fn new(t0: std::time::Instant) -> Self {
        Self {
            t0,
            blob_ms: 0.0,
            module_ms: 0.0,
            vmm_ms: 0.0,
            slab_ms: 0.0,
            slab_wait_ms: 0.0,
            slab_join_ms: 0.0,
            ckpt_open_ms: 0.0,
            pipe_setup_ms: 0.0,
            pipe_stream_ms: 0.0,
            pipe_pinned_ms: 0.0,
            pipe_events_ms: 0.0,
            prefetch_spawn_ms: 0.0,
            upload_all_ms: 0.0,
            pipe_finish_ms: 0.0,
            prefetch_join_ms: 0.0,
            moe_ms: 0.0,
            decode_tables_ms: 0.0,
            prefill_ms: 0.0,
            final_init_ms: 0.0,
            ckpt_scan_ms: 0.0,
            ckpt_mmap_ms: 0.0,
            ckpt_meta_ms: 0.0,
            ckpt_index_ms: 0.0,
            host_memcpy_ms: 0.0,
            host_memcpy_bytes: 0,
            htod_enqueue_ms: 0.0,
            dma_gpu_ms: 0.0,
            dma_bytes: 0,
            event_sync_ms: 0.0,
            stream_sync_ms: 0.0,
            memset_ms: 0.0,
            n_tensors_uploaded: 0,
            n_chunks: 0,
            alloc_ms: 0.0,
            alloc_count: 0,
            alloc_bytes: 0,
            alloc_upload_ms: 0.0,
            prefetch_wall_ms: 0.0,
            prefetch_worker_ms: 0.0,
            prefetch_bytes: 0,
            prefetch_workers: 0,
            spans: Vec::new(),
        }
    }

    pub(super) fn ms_since_t0(&self) -> f64 {
        self.t0.elapsed().as_secs_f64() * 1e3
    }

    pub(super) fn cum_ms(&self) -> f64 {
        self.ms_since_t0()
    }

    pub(super) fn epoch_ms(t: std::time::SystemTime) -> u128 {
        t.duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    }

    pub(super) fn gib(bytes: u64) -> f64 {
        bytes as f64 / (1u64 << 30) as f64
    }

    pub(super) fn gib_s(bytes: u64, ms: f64) -> f64 {
        if ms <= 0.0 {
            0.0
        } else {
            Self::gib(bytes) / (ms / 1e3)
        }
    }

    /// Run `f`; return `(result, elapsed_ms)`. Caller stores into an exclusive slot
    /// and we record the flame span + stage log.
    pub(super) fn phase<R>(&mut self, name: &str, f: impl FnOnce() -> R) -> (R, f64) {
        let sys0 = std::time::SystemTime::now();
        let t0_ms = self.ms_since_t0();
        let t = std::time::Instant::now();
        let out = f();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let t1_ms = self.ms_since_t0();
        self.spans.push((name.to_string(), t0_ms, t1_ms));
        self.log_stage(name, sys0, std::time::SystemTime::now(), ms);
        (out, ms)
    }

    pub(super) fn note_alloc(&mut self, bytes: u64, ms: f64, in_upload: bool) {
        self.alloc_ms += ms;
        self.alloc_count += 1;
        self.alloc_bytes += bytes;
        if in_upload {
            self.alloc_upload_ms += ms;
        }
        tracing::debug!(
            bytes,
            elapsed_ms = format!("{ms:.3}").as_str(),
            api = "cuMemAlloc_v2",
            "load alloc"
        );
    }

    pub(super) fn log_stage(
        &self,
        name: &str,
        start: std::time::SystemTime,
        end: std::time::SystemTime,
        elapsed_ms: f64,
    ) {
        tracing::info!(
            stage = name,
            start_ms = Self::epoch_ms(start),
            end_ms = Self::epoch_ms(end),
            elapsed_ms = format!("{elapsed_ms:.3}").as_str(),
            cumulative_ms = format!("{:.3}", self.cum_ms()).as_str(),
            "load stage"
        );
    }

    pub(super) fn log_stage_bytes(
        &self,
        name: &str,
        start: std::time::SystemTime,
        end: std::time::SystemTime,
        elapsed_ms: f64,
        bytes: u64,
    ) {
        tracing::info!(
            stage = name,
            start_ms = Self::epoch_ms(start),
            end_ms = Self::epoch_ms(end),
            elapsed_ms = format!("{elapsed_ms:.3}").as_str(),
            bytes,
            gib = format!("{:.2}", Self::gib(bytes)).as_str(),
            gib_s = format!("{:.2}", Self::gib_s(bytes, elapsed_ms)).as_str(),
            cumulative_ms = format!("{:.3}", self.cum_ms()).as_str(),
            "load stage"
        );
    }

    pub(super) fn absorb_pipe_setup(&mut self, p: &PipeTiming) {
        self.pipe_stream_ms = p.stream_ns as f64 / 1e6;
        self.pipe_pinned_ms = p.pinned_ns as f64 / 1e6;
        self.pipe_events_ms = p.events_ns as f64 / 1e6;
    }

    pub(super) fn absorb_pipe_upload(&mut self, p: &PipeTiming) {
        self.host_memcpy_ms = p.host_memcpy_ns as f64 / 1e6;
        self.host_memcpy_bytes = p.bytes;
        self.htod_enqueue_ms = p.htod_enq_ns as f64 / 1e6;
        self.dma_gpu_ms = p.dma_ms;
        self.dma_bytes = p.bytes;
        self.event_sync_ms = p.event_sync_ns as f64 / 1e6;
        self.stream_sync_ms = p.stream_sync_ns as f64 / 1e6;
        if p.bytes > 0 && STAGE > 0 {
            self.n_chunks = (p.bytes as usize).div_ceil(STAGE);
        }
    }

    pub(super) fn exclusive_sum_ms(&self) -> f64 {
        self.blob_ms
            + self.module_ms
            + self.vmm_ms
            + self.slab_ms
            + self.slab_join_ms
            + self.ckpt_open_ms
            + self.pipe_setup_ms
            + self.prefetch_spawn_ms
            + self.upload_all_ms
            + self.pipe_finish_ms
            + self.prefetch_join_ms
            + self.moe_ms
            + self.decode_tables_ms
            + self.prefill_ms
            + self.final_init_ms
    }

    pub(super) fn upload_other_ms(&self) -> f64 {
        (self.upload_all_ms
            - self.host_memcpy_ms
            - self.htod_enqueue_ms
            - self.event_sync_ms
            - self.memset_ms
            - self.alloc_upload_ms
            - self.slab_wait_ms)
            .max(0.0)
    }

    pub(super) fn print_summary(&self, total_load_ms: f64) {
        let excl = self.exclusive_sum_ms();
        let other = (total_load_ms - excl).max(0.0);
        let host_gib = Self::gib(self.host_memcpy_bytes);
        let dma_gib = Self::gib(self.dma_bytes);
        let pref_gib = Self::gib(self.prefetch_bytes);
        let avg_chunk = if self.n_chunks > 0 {
            self.host_memcpy_bytes as f64 / self.n_chunks as f64
        } else {
            0.0
        };
        tracing::info!(
            "\n\
================= MODEL LOAD BREAKDOWN =================\n\
Blob find/read/parse         : {:>8.1} ms\n\
Interpreter module           : {:>8.1} ms\n\
VMM bringup                  : {:>8.1} ms\n\
Weight slab bringup          : {:>8.1} ms\n\
Checkpoint open              : {:>8.1} ms  (scan {:.1} + mmap {:.1} + meta {:.1} + index {:.1})\n\
Upload pipe setup            : {:>8.1} ms  (stream {:.1} + pinned {:.1} + events {:.1})\n\
Prefetch spawn               : {:>8.1} ms\n\
upload_all (wall)            : {:>8.1} ms\n\
    tensors uploaded         : {:>8}\n\
    chunks / avg chunk       : {:>8} / {:.1} MiB\n\
    RAM→Pinned memcpy        : {:>8.1} ms  ({:.2} GiB, {:.2} GiB/s)\n\
    H2D enqueue (CPU)        : {:>8.1} ms\n\
    event_synchronize        : {:>8.1} ms\n\
    memset                   : {:>8.1} ms\n\
    alloc (cuMemAlloc)       : {:>8.1} ms  ({} allocs, {:.2} GiB)\n\
    slab commit wait         : {:>8.1} ms\n\
    other (iter/lookup)      : {:>8.1} ms\n\
    Pinned→GPU DMA (events)  : {:>8.1} ms  ({:.2} GiB, {:.2} GiB/s; overlay)\n\
pipe.finish                  : {:>8.1} ms  (stream_sync {:.1})\n\
Slab tail commit join        : {:>8.1} ms\n\
Prefetch join                : {:>8.1} ms\n\
    Disk→RAM wall (overlay)  : {:>8.1} ms  ({:.2} GiB, {:.2} GiB/s)\n\
    worker time (overlay)    : {:>8.1} ms  ({} workers; parallel sum)\n\
MoE tables                   : {:>8.1} ms\n\
Decode tables                : {:>8.1} ms\n\
Prefill load                 : {:>8.1} ms\n\
Final init                   : {:>8.1} ms\n\
--------------------------------------------------------\n\
Exclusive sum                : {:>8.1} ms\n\
Total GpuEngine::load()      : {:>8.1} ms\n\
Other (residual)             : {:>8.1} ms\n\
========================================================",
            self.blob_ms,
            self.module_ms,
            self.vmm_ms,
            self.slab_ms,
            self.ckpt_open_ms,
            self.ckpt_scan_ms,
            self.ckpt_mmap_ms,
            self.ckpt_meta_ms,
            self.ckpt_index_ms,
            self.pipe_setup_ms,
            self.pipe_stream_ms,
            self.pipe_pinned_ms,
            self.pipe_events_ms,
            self.prefetch_spawn_ms,
            self.upload_all_ms,
            self.n_tensors_uploaded,
            self.n_chunks,
            avg_chunk / (1 << 20) as f64,
            self.host_memcpy_ms,
            host_gib,
            Self::gib_s(self.host_memcpy_bytes, self.host_memcpy_ms),
            self.htod_enqueue_ms,
            self.event_sync_ms,
            self.memset_ms,
            self.alloc_ms,
            self.alloc_count,
            Self::gib(self.alloc_bytes),
            self.slab_wait_ms,
            self.upload_other_ms(),
            self.dma_gpu_ms,
            dma_gib,
            Self::gib_s(self.dma_bytes, self.dma_gpu_ms),
            self.pipe_finish_ms,
            self.stream_sync_ms,
            self.slab_join_ms,
            self.prefetch_join_ms,
            self.prefetch_wall_ms,
            pref_gib,
            Self::gib_s(self.prefetch_bytes, self.prefetch_wall_ms),
            self.prefetch_worker_ms,
            self.prefetch_workers,
            self.moe_ms,
            self.decode_tables_ms,
            self.prefill_ms,
            self.final_init_ms,
            excl,
            total_load_ms,
            other,
        );
    }

    pub(super) fn print_flame(&self, total_load_ms: f64) {
        let mut lines = String::from("\n0 ms\n│\n");
        for (name, t0, t1) in &self.spans {
            lines.push_str(&format!("├── {name}  [{t0:.1} → {t1:.1} ms]\n"));
        }
        lines.push_str(&format!("└── load_finished\n{total_load_ms:.0} ms"));
        tracing::info!("{lines}");
    }
}

/// Per-pipe Instant / CUDA-event accumulators for the model-load breakdown.
pub(super) struct PipeTiming {
    pub(super) stream_ns: u128,
    pub(super) pinned_ns: u128,
    pub(super) events_ns: u128,
    pub(super) host_memcpy_ns: u128,
    pub(super) htod_enq_ns: u128,
    pub(super) event_sync_ns: u128,
    pub(super) stream_sync_ns: u128,
    pub(super) dma_ms: f64,
    pub(super) bytes: u64,
}

/// Double-buffered checkpoint-upload pipeline (plan stage 9). Two pinned
/// staging buffers ping-pong on a dedicated stream so the host copy of chunk
/// N+1 (safetensors mmap → pinned) overlaps the async H2D DMA of chunk N —
/// the whole checkpoint (tens of GiB) is bandwidth-bound, and the serial
/// `copy; blocking-upload` loop left the copy and the DMA strictly sequential.
pub(super) struct UploadPipe<'a> {
    pub(super) be: &'a CudaBackend,
    pub(super) stream: CudaStream,
    pub(super) bufs: std::mem::ManuallyDrop<[PinnedHost; 2]>,
    pub(super) retirement: [crate::device::retirement::RetirementSlot; 2],
    pub(super) retired: bool,
    /// End-of-H2D markers (also gate buffer reuse). Timing-enabled when profiling.
    pub(super) ends: [CudaEvent; 2],
    /// Start-of-H2D markers for `cuEventElapsedTime` (only when profiling).
    pub(super) starts: Option<[CudaEvent; 2]>,
    pub(super) primed: [bool; 2],
    pub(super) n: usize,
    /// Direct mode: the device reads pageable memory coherently
    /// ([`crate::device::Backend::coherent_host_dma`]) so long-lived sources
    /// (checkpoint mmap, blob init) skip the staging memcpy entirely via
    /// [`Self::push_direct`] — 332 GiB/s vs 13 GiB/s staged on GH200. Staged
    /// [`Self::push`] stays available in this mode for short-lived sources
    /// (generated tensors).
    pub(super) direct: bool,
    /// A direct-mode DMA window is open (first push_direct recorded
    /// `dwin.0`; finish() records `dwin.1` and folds the elapsed into the
    /// dma_ms overlay).
    pub(super) direct_started: bool,
    /// Direct-window timing events (profiling only) — the per-slot
    /// `starts`/`ends` pairs are re-recorded by every staged push, so the
    /// direct window needs its own markers.
    pub(super) dwin: Option<(CudaEvent, CudaEvent)>,
    pub(super) timing: Option<PipeTiming>,
}

impl<'a> UploadPipe<'a> {
    pub(super) fn new(be: &'a CudaBackend, profile: bool) -> Result<Self> {
        let mut timing = profile.then(|| PipeTiming {
            stream_ns: 0,
            pinned_ns: 0,
            events_ns: 0,
            host_memcpy_ns: 0,
            htod_enq_ns: 0,
            event_sync_ns: 0,
            stream_sync_ns: 0,
            dma_ms: 0.0,
            bytes: 0,
        });
        let t_stream = profile.then(std::time::Instant::now);
        let stream = be.stream_create()?;
        if let (Some(t), Some(tm)) = (t_stream, timing.as_mut()) {
            tm.stream_ns = t.elapsed().as_nanos();
        }
        let t_pin = profile.then(std::time::Instant::now);
        let bufs = [be.host_alloc_pinned(STAGE)?, be.host_alloc_pinned(STAGE)?];
        if let (Some(t), Some(tm)) = (t_pin, timing.as_mut()) {
            tm.pinned_ns = t.elapsed().as_nanos();
        }
        let t_ev = profile.then(std::time::Instant::now);
        // Profiling needs timing-capable events for DMA elapsed; otherwise
        // sync-only (cheaper) — used purely to gate buffer reuse.
        let ends = [be.event_create(profile)?, be.event_create(profile)?];
        let starts = if profile {
            Some([be.event_create(true)?, be.event_create(true)?])
        } else {
            None
        };
        if let (Some(t), Some(tm)) = (t_ev, timing.as_mut()) {
            tm.events_ns = t.elapsed().as_nanos();
        }
        let direct = be.coherent_host_dma() && crate::asset::checkpoint::upload_direct_enabled();
        tracing::info!(direct, "upload pipe mode");
        let dwin = if profile {
            Some((be.event_create(true)?, be.event_create(true)?))
        } else {
            None
        };
        Ok(UploadPipe {
            stream,
            bufs: std::mem::ManuallyDrop::new(bufs),
            retirement: std::array::from_fn(|_| crate::device::retirement::RetirementSlot::new()),
            retired: true,
            ends,
            starts,
            primed: [false, false],
            n: 0,
            direct,
            direct_started: false,
            dwin,
            timing,
            be,
        })
    }

    pub(super) fn is_direct(&self) -> bool {
        self.direct
    }

    /// Direct-mode enqueue: async H2D straight from `src`, no staging memcpy.
    /// Only meaningful when [`Self::is_direct`] — the caller falls back to
    /// [`Self::push`] otherwise.
    ///
    /// # Safety
    /// `src` must stay valid (unmoved, undropped) until [`Self::finish`]
    /// returns — the loader only passes slices of the checkpoint mmap and the
    /// blob, both of which outlive the pipe.
    pub(super) unsafe fn push_direct(&mut self, dst: u64, src: &[u8]) -> Result<()> {
        self.retired = false;
        if !self.direct_started {
            self.direct_started = true;
            if let Some((start, _)) = &self.dwin {
                self.be.event_record(start, &self.stream)?;
            }
        }
        let t_enq = self.timing.is_some().then(std::time::Instant::now);
        // SAFETY: caller upholds the source-lifetime contract above; dst is
        // inside a live (committed) allocation.
        unsafe {
            self.be.memcpy_htod_async(dst, src, &self.stream)?;
        }
        if let Some(tm) = self.timing.as_mut() {
            if let Some(t) = t_enq {
                tm.htod_enq_ns += t.elapsed().as_nanos();
            }
            tm.bytes += src.len() as u64;
        }
        Ok(())
    }

    /// Stage `chunk` (≤ STAGE) into the next free pinned buffer and enqueue its
    /// async H2D to `dst` on the pipe's stream. Blocks only when that buffer's
    /// previous DMA has not yet retired (two-deep pipeline).
    pub(super) fn push(&mut self, dst: u64, chunk: &[u8]) -> Result<()> {
        let slot = self.n & 1;
        if let Some(ticket) = self.retirement[slot]
            .event_ticket()
            .map_err(crate::device::retirement_error)?
        {
            let t_wait = self.timing.is_some().then(std::time::Instant::now);
            if let Err(error) = self.be.event_synchronize(&self.ends[slot]) {
                self.retirement[slot]
                    .failed(ticket)
                    .map_err(crate::device::retirement_error)?;
                return Err(error);
            }
            self.retirement[slot]
                .complete(ticket)
                .map_err(crate::device::retirement_error)?;
            if let Some(tm) = self.timing.as_mut() {
                if let Some(t) = t_wait {
                    tm.event_sync_ns += t.elapsed().as_nanos();
                }
                // Previous use of this slot has retired — fold its GPU DMA time.
                if let Some(starts) = &self.starts {
                    tm.dma_ms += self.be.event_elapsed_ms(&starts[slot], &self.ends[slot])? as f64;
                }
            }
            self.primed[slot] = false;
        }
        let ticket = self.retirement[slot]
            .begin()
            .map_err(crate::device::retirement_error)?;
        let t_copy = self.timing.is_some().then(std::time::Instant::now);
        self.bufs[slot].as_mut_slice()[..chunk.len()].copy_from_slice(chunk);
        if let Some(tm) = self.timing.as_mut() {
            if let Some(t) = t_copy {
                tm.host_memcpy_ns += t.elapsed().as_nanos();
            }
            tm.bytes += chunk.len() as u64;
        }
        if let Some(starts) = &self.starts {
            if let Err(error) = self.be.event_record(&starts[slot], &self.stream) {
                self.retirement[slot]
                    .not_submitted(ticket)
                    .map_err(crate::device::retirement_error)?;
                return Err(error);
            }
        }
        // SAFETY: the pinned buffer stays alive (owned by self) until finish()
        // synchronizes the stream; dst is inside a live allocation (caller).
        let t_enq = self.timing.is_some().then(std::time::Instant::now);
        self.retired = false;
        let submitted = unsafe {
            self.be.memcpy_htod_async(
                dst,
                &self.bufs[slot].as_slice()[..chunk.len()],
                &self.stream,
            )
        };
        if let Err(error) = submitted {
            self.retirement[slot]
                .failed(ticket)
                .map_err(crate::device::retirement_error)?;
            return Err(error);
        }
        self.retirement[slot]
            .submitted(ticket)
            .map_err(crate::device::retirement_error)?;
        if let (Some(t), Some(tm)) = (t_enq, self.timing.as_mut()) {
            tm.htod_enq_ns += t.elapsed().as_nanos();
        }
        if let Err(error) = self.be.event_record(&self.ends[slot], &self.stream) {
            self.retirement[slot]
                .failed(ticket)
                .map_err(crate::device::retirement_error)?;
            return Err(error);
        }
        self.primed[slot] = true;
        self.n += 1;
        Ok(())
    }

    /// Retire every enqueued upload (call before the pinned buffers drop —
    /// and, in direct mode, before the borrowed sources go away).
    pub(super) fn finish(&mut self) -> Result<()> {
        // Close the direct-mode DMA window at the stream tail.
        if self.direct_started {
            if let Some((_, end)) = &self.dwin {
                self.be.event_record(end, &self.stream)?;
            }
        }
        // Flush DMA elapsed for the last use of each primed slot.
        if let Some(tm) = self.timing.as_mut() {
            if let Some(starts) = &self.starts {
                for slot in 0..2 {
                    if !self.primed[slot] {
                        continue;
                    }
                    self.be.event_synchronize(&self.ends[slot])?;
                    tm.dma_ms += self.be.event_elapsed_ms(&starts[slot], &self.ends[slot])? as f64;
                }
            }
        }
        let t_sync = self.timing.is_some().then(std::time::Instant::now);
        self.be.stream_synchronize(&self.stream)?;
        self.retired = true;
        for slot in &mut self.retirement {
            if let Some(ticket) = slot.pending() {
                slot.quiesced(ticket)
                    .map_err(crate::device::retirement_error)?;
            }
        }
        if let (Some(t), Some(tm)) = (t_sync, self.timing.as_mut()) {
            tm.stream_sync_ns = t.elapsed().as_nanos();
        }
        if self.direct_started {
            if let (Some((start, end)), Some(tm)) = (&self.dwin, self.timing.as_mut()) {
                tm.dma_ms += self.be.event_elapsed_ms(start, end)? as f64;
            }
        }
        Ok(())
    }

    pub(super) fn take_timing(&mut self) -> Option<PipeTiming> {
        self.timing.take()
    }
}

impl Drop for UploadPipe<'_> {
    fn drop(&mut self) {
        for slot in &mut self.retirement {
            if let Some(ticket) = slot.pending() {
                let _ = slot.cancel(ticket);
            }
        }
        if !self.retired {
            if let Err(error) = self.be.stream_synchronize(&self.stream) {
                tracing::error!(%error, "upload retirement failed; retaining pinned staging buffers");
                return;
            }
        }
        // Successful stream completion (or no submission) covers both staging buffers.
        unsafe { std::mem::ManuallyDrop::drop(&mut self.bufs) };
    }
}

/// Pinned per-step staging slab: `[ids B][pos B][kvlen B]` i32, uploaded with
/// three async H2D copies on the engine stream, plus an optional active-slot mask
/// for recurrent models. `ids` doubles as the token
/// readback destination — the same `in.ids` tensor round-trips (`ARGMAX_FIN`
/// writes the next token there), so no separate download buffer exists.
pub(super) struct StepStage {
    pub(super) slab: PinnedHost,
    pub(super) batch: usize,
}

impl StepStage {
    pub(super) fn new(be: &CudaBackend, batch: usize, recurrent: bool) -> Result<StepStage> {
        Ok(StepStage {
            slab: be.host_alloc_pinned((3 + usize::from(recurrent)) * batch * 4)?,
            batch,
        })
    }

    /// The three staging sections for the host fill.
    pub(super) fn parts_mut(&mut self) -> (&mut [i32], &mut [i32], &mut [i32]) {
        let all: &mut [i32] = bytemuck::cast_slice_mut(self.slab.as_mut_slice());
        let (ids, rest) = all.split_at_mut(self.batch);
        let (pos, rest) = rest.split_at_mut(self.batch);
        let kvlen = &mut rest[..self.batch];
        (ids, pos, kvlen)
    }

    /// Byte view of section `k` (0 = ids, 1 = pos, 2 = kvlen) for the copies.
    pub(super) fn section(&self, k: usize) -> &[u8] {
        &self.slab.as_slice()[k * self.batch * 4..(k + 1) * self.batch * 4]
    }

    /// Mutable byte view of section `k` — the async D2H destination.
    pub(super) fn section_mut(&mut self, k: usize) -> &mut [u8] {
        let b = self.batch;
        &mut self.slab.as_mut_slice()[k * b * 4..(k + 1) * b * 4]
    }

    /// Token `b` read back into the ids section by the post-launch D2H.
    pub(super) fn token(&self, b: usize) -> u32 {
        let ids: &[i32] = bytemuck::cast_slice(self.section(0));
        ids[b] as u32
    }
}

/// Accumulated `step_slots` timing, logged every 128 steps. Device phases
/// (upload+re-arm, interpreter, token D2H) come from CUDA events on the
/// engine stream — the plan's instrumentation rule; CPU timestamps around
/// async submission measure only enqueue cost. Host phases: `gap` is the time
/// between consecutive calls (the mux/serve layer per token), `submit` the
/// enqueue cost, `sync` the wait for the stream.
pub(super) struct StepTiming {
    pub(super) steps: u64,
    pub(super) gap_ns: u64,
    pub(super) submit_ns: u64,
    pub(super) sync_ns: u64,
    pub(super) upload_ms: f64,
    pub(super) kernel_ms: f64,
    pub(super) download_ms: f64,
    /// Stream-tail marks: start, uploads+re-arm done, interpreter done,
    /// token D2H done.
    pub(super) ev: [CudaEvent; 4],
    pub(super) last_end: Option<std::time::Instant>,
}

impl StepTiming {
    pub(super) fn new(be: &CudaBackend) -> Result<StepTiming> {
        Ok(StepTiming {
            steps: 0,
            gap_ns: 0,
            submit_ns: 0,
            sync_ns: 0,
            upload_ms: 0.0,
            kernel_ms: 0.0,
            download_ms: 0.0,
            ev: [
                be.event_create(true)?,
                be.event_create(true)?,
                be.event_create(true)?,
                be.event_create(true)?,
            ],
            last_end: None,
        })
    }

    pub(super) fn log_every(&mut self, n: u64) {
        if self.steps % n != 0 {
            return;
        }
        let us = |v: u64| v as f64 / 1000.0 / self.steps as f64;
        let ms = |v: f64| v / self.steps as f64;
        tracing::info!(
            steps = self.steps,
            gap_us = us(self.gap_ns),
            submit_us = us(self.submit_ns),
            sync_wait_ms = us(self.sync_ns) / 1000.0,
            dev_upload_us = ms(self.upload_ms) * 1000.0,
            dev_interp_ms = ms(self.kernel_ms),
            dev_download_us = ms(self.download_ms) * 1000.0,
            "step_slots means (host ns clocks + device CUDA events)"
        );
    }
}

/// Cross-request packed prefill state, from the packet's packed-prefill manifest. The two
/// device buffers are appended to the tensor table PAST the blob's handles:
/// the kernel sees them only where the host patches `t[6]` on prefill sites.
pub(super) struct PfStageSlot {
    pub(super) host: PinnedHost,
    pub(super) done: CudaEvent,
    pub(super) pending: bool,
}

/// 4-slot pinned staging ring for truly async HtoD metadata uploads.
pub(super) struct PfStageRing {
    pub(super) slots: Vec<PfStageSlot>,
    pub(super) next: usize,
}

impl PfStageRing {
    pub(super) fn new(be: &CudaBackend, initial_bytes: usize) -> Result<Self> {
        let cap = initial_bytes.max(4096);
        let mut slots = Vec::with_capacity(4);
        for _ in 0..4 {
            slots.push(PfStageSlot {
                host: be.host_alloc_pinned(cap)?,
                done: be.event_create(false)?,
                pending: false,
            });
        }
        Ok(Self { slots, next: 0 })
    }

    /// Acquire the next ring slot, synchronizing only if that slot's prior DMA is still in flight,
    /// and ensuring at least `need` pinned bytes.
    pub(super) fn acquire(&mut self, be: &CudaBackend, need: usize) -> Result<&mut PfStageSlot> {
        let idx = self.next;
        self.next = (idx + 1) % self.slots.len();
        let slot = &mut self.slots[idx];
        if slot.pending {
            be.event_synchronize(&slot.done)?;
            slot.pending = false;
        }
        if slot.host.as_slice().len() < need {
            slot.host = be.host_alloc_pinned(need.next_power_of_two())?;
        }
        Ok(slot)
    }

    /// Copy `items` (`(device_dst, host_bytes)`) into the next pinned slot, enqueue all async
    /// HtoD DMAs on `stream`, and record one completion event for the slot.
    pub(super) fn upload_batch(
        &mut self,
        be: &CudaBackend,
        stream: &CudaStream,
        items: &[(u64, &[u8])],
    ) -> Result<()> {
        let total: usize = items.iter().map(|(_, s)| s.len()).sum();
        if total == 0 {
            return Ok(());
        }
        let slot = self.acquire(be, total)?;
        let mut off = 0usize;
        {
            let buf = slot.host.as_mut_slice();
            for &(_, src) in items {
                buf[off..off + src.len()].copy_from_slice(src);
                off += src.len();
            }
        }
        off = 0;
        let pinned = slot.host.as_slice();
        for &(dst, src) in items {
            let len = src.len();
            if len > 0 {
                // SAFETY: `slot.host` is pinned and stays untouched until `slot.done` fires.
                unsafe {
                    be.memcpy_htod_async(dst, &pinned[off..off + len], stream)?;
                }
                off += len;
            }
        }
        be.event_record(&slot.done, stream)?;
        slot.pending = true;
        Ok(())
    }
}

/// Pinned host staging buffer for Qwen4 PLE `[T, embed_dim]` BF16 uploads.
/// Eliminates synchronous pageable bounce copies in `cuMemcpyHtoDAsync` and
/// guards buffer reuse with an event recorded right after the H2D DMA.
pub(super) struct PleStage {
    host: PinnedHost,
    done: CudaEvent,
    pending: bool,
}

impl PleStage {
    pub(super) fn new(be: &CudaBackend, initial_bytes: usize) -> Result<Self> {
        let mut host = be.host_alloc_pinned(initial_bytes.max(4096))?;
        host.as_mut_slice().fill(0);
        Ok(Self {
            host,
            done: be.event_create(false)?,
            pending: false,
        })
    }

    pub(super) fn acquire_u16(&mut self, be: &CudaBackend, elems: usize) -> Result<&mut [u16]> {
        if self.pending {
            be.event_synchronize(&self.done)?;
            self.pending = false;
        }
        let need = elems
            .checked_mul(2)
            .ok_or_else(|| RuntimeError::Rejected("PLE staging size overflow".into()))?;
        if self.host.len() < need {
            let mut host = be.host_alloc_pinned(need.next_power_of_two())?;
            host.as_mut_slice().fill(0);
            self.host = host;
        }
        let words: &mut [u16] = bytemuck::cast_slice_mut(self.host.as_mut_slice());
        Ok(&mut words[..elems])
    }

    pub(super) fn upload(
        &mut self,
        be: &CudaBackend,
        dst: u64,
        elems: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let bytes = elems * 2;
        // SAFETY: `self.host` is pinned and stays untouched until `self.done` fires.
        unsafe {
            be.memcpy_htod_async(dst, &self.host.as_slice()[..bytes], stream)?;
        }
        be.event_record(&self.done, stream)?;
        self.pending = true;
        Ok(())
    }
}

pub(super) struct PfBatch {
    /// Per-row seq-slot map `i32[max bucket t]` — consumed by the KV-writing
    /// `HeadNormRope` sites (each packed row writes its own slot's ring).
    pub(super) d_slot: DeviceMem,
    /// Request table `i32[1 + 4B]`: `[R, {q0, qlen, slot, kvlen} x R]` — every request of the
    /// launch, consumed by the recurrent chain's per-request sites (conv prefill, GDN ride,
    /// state copy).
    pub(super) d_req: DeviceMem,
    /// The attention's copy of the request table: the same rows minus the riders, which attend
    /// through `Riders` instead of the `FlashPrefill` sites bound to it.
    pub(super) d_req_attn: DeviceMem,
    /// Tensor-table handles of the slot map and the attention table (runtime-appended; the
    /// chain's sites bind the packet's own request handle).
    pub(super) h_slot: u32,
    pub(super) h_req_attn: u32,
    /// `(t5, hd)` per flash site, harvested from a fused (`ns==1`) bucket —
    /// the per-layer `n.at` handles that turn a non-fused bucket's flash into
    /// the fused epilogue (its merge op is neutered).
    pub(super) at_sites: Vec<(u32, u32)>,
    /// Host staging reused across launches (hot path — no per-launch alloc).
    pub(super) slot_buf: Vec<i32>,
    pub(super) req_buf: Vec<i32>,
    pub(super) req_attn_buf: Vec<i32>,
    pub(super) kvlen_buf: Vec<i32>,
    /// Per stage of a staged packet: its slot mask, then its span table.
    pub(super) stage_buf: Vec<Vec<i32>>,
}

/// One request's chunk inside a PX-1 batched prefill launch: rows
/// `prompt[c0..c0+len]` land at the pack's running row cursor, KV in seq-slot
/// `slot`. The mux packs chunks of N waiting requests under a token budget.
pub struct PfBatchReq<'a> {
    pub slot: usize,
    pub prompt: &'a [u32],
    pub c0: usize,
    pub len: usize,
}

pub(super) struct PackedTokenReq<'a> {
    pub(super) slot: usize,
    pub(super) tokens: &'a [u32],
    pub(super) c0: usize,
    pub(super) prompt_len: usize,
    pub(super) embedding_token: Option<u32>,
}

/// Per-row device sampling request (plan stage 4). `temp <= 0` is greedy
/// (the device sampler writes the argmax, identical to `ARGMAX_FIN`), so a
/// spec array can carry greedy and stochastic rows together. `rng01` is the
/// request's per-step uniform draw (`serve::seeded_unit_with`), so a fixed seed is
/// reproducible.
#[derive(Clone, Copy, Debug)]
pub struct DevSample {
    pub temp: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub rng01: f32,
    /// Repetition penalty over the row's device history (`plow_penalize`); 1.0 = none.
    pub penalty: f32,
}

impl DevSample {
    /// Greedy row (device argmax == ARGMAX_FIN).
    pub fn greedy() -> Self {
        DevSample {
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            rng01: 0.0,
            penalty: 1.0,
        }
    }
}

/// Uniform draws per row the sampler slab holds: the widest sampled multi-step quantum.
pub(super) const SAMPLE_RNG_STEPS: usize = 64;

/// `plow_logprob_stats` output floats at the widest `top_logprobs`.
pub const LOGPROB_STATS_MAX: usize = 3 + 2 * crate::text::logprobs::MAX_TOP_LOGPROBS as usize;

/// Device sampler state: the `plow_sample` kernel + its per-slot parameter and
/// scratch buffers, all sized to the engine batch × vocab at load.
pub(super) struct Sampler {
    pub(super) f: KernelFn,
    pub(super) _module: Module,
    /// Pinned staging for the per-slot param arrays `[temp|topk|topp|minp|rng]`
    /// (each `batch` wide) — one async H2D per step. `rng` extends to
    /// `[SAMPLE_RNG_STEPS][batch]`: a sampled multi-step quantum draws step k from row k.
    pub(super) params: PinnedHost,
    /// Device copies of the 5 param arrays (contiguous, same layout as `params`).
    pub(super) d_params: DeviceMem,
    /// `[batch][vocab]` f32 softmax-weight scratch the kernel reuses each pass.
    pub(super) d_escratch: DeviceMem,
    /// Block width the object was built for (`plow_sample_threads`; absent on older objects => 256).
    pub(super) threads: u32,
    #[allow(dead_code)]
    pub(super) batch: usize,
    /// `plow_logprob_stats` and its `[3 + 2 * MAX_TOP_LOGPROBS]` f32 output (absent on older
    /// objects: logprob rows download the whole logits row).
    pub(super) lp: Option<(KernelFn, DeviceMem)>,
    /// `plow_logprob_stats_rows` (absent on older objects: one `lp` launch per row).
    pub(super) lp_rows: Option<LpRows>,
    /// `plow_penalize` + `plow_count` (absent on older objects: repetition-penalty rows keep the
    /// host draw).
    pub(super) pen: Option<PenSlab>,
}

/// Device repetition penalty: `[batch]` f32 penalties then `[batch]` u32 history rows, staged
/// through pinned memory, and the `[batch][vocab]` u32 history counts (allocated on first use).
pub(super) struct PenSlab {
    pub(super) f_pen: KernelFn,
    pub(super) f_count: KernelFn,
    pub(super) host: PinnedHost,
    pub(super) dev: DeviceMem,
    pub(super) counts: Option<DeviceMem>,
}

/// Batched logprob statistics: `[batch][3]` u32 requests (row, token, k) in, `[batch]
/// [LOGPROB_STATS_MAX]` f32 out, both staged through pinned memory.
pub(super) struct LpRows {
    pub(super) f: KernelFn,
    pub(super) req: PinnedHost,
    pub(super) d_req: DeviceMem,
    pub(super) out: PinnedHost,
    pub(super) d_out: DeviceMem,
}

/// Bounded device multi-step state (plan stage 5: `PLOW_MULTISTEP=K`). The
/// `plow_advance` kernel advances each active row's device-owned pos/kvlen and
/// appends its token to a `[batch][K]` ring BETWEEN decode launches, so a
/// K-token quantum runs with ONE host sync + ONE D2H instead of K — no
/// per-token host round trip. Requires a dynamic-kvrow decode cubin (the KV
/// write row comes from device pos) and greedy rows (device argmax).
pub(super) struct MultiStep {
    pub(super) f_advance: KernelFn,
    pub(super) _module: Module,
    /// Token quantum K (steps per host round trip).
    pub(super) quantum: usize,
    /// Whether the K-step quantum serves decode. Off when only the lookahead pipeline
    /// (`PLOW_DECODE_PIPELINE`) uses the advance kernel and its buffers.
    pub(super) k_step: bool,
    /// `[batch][K]` i32 token ring (device) + its pinned D2H staging.
    pub(super) d_ring: DeviceMem,
    pub(super) ring_host: PinnedHost,
    /// `[batch]` i32 active-row flags (device) + pinned staging.
    pub(super) d_fed: DeviceMem,
    pub(super) fed_host: PinnedHost,
    /// Per-step completion events (alternating) for a quantum that may be cut short.
    pub(super) step_done: [CudaEvent; 2],
}

/// Lookahead-1 decode pipeline (`PLOW_DECODE_PIPELINE`). A queued step is [counter reset ->
/// decode -> `plow_advance` -> D2H of `in.ids` -> event]; its inputs stay on the device
/// (`ARGMAX_FIN` leaves each row's token in `in.ids`, the advance moves `pos`/`kvlen`), so the
/// host waits on the older step's event while the newer one runs.
pub(super) struct DecodePipe {
    pub(super) queue: PipeQueue,
    /// Pinned `[batch]` i32 token readback and completion event, per buffer. A decode step reads
    /// back `in.ids` whole (slot-indexed); a mixed step reads back its compact sample block.
    pub(super) ids_host: [PinnedHost; 2],
    pub(super) done: [CudaEvent; 2],
    pub(super) next: usize,
    /// Recorded after a parked launch's body uploads: the host waits on it before rewriting
    /// its staging vectors, which those uploads read asynchronously.
    pub(super) body_ev: CudaEvent,
    /// Every slot's newest sampled token, device-resident. A launch enqueued before the host has
    /// read that token feeds it back from here, which is what lets a mixed launch carry decode
    /// rows whose tokens the previous launch sampled and nobody has seen yet.
    pub(super) d_last: DeviceMem,
    /// Each fed row's input token for its oldest queued step (prefix-cache bookkeeping).
    pub(super) last_in: Vec<u32>,
}

/// The pipeline's queued steps and the slot retirements they hold back.
pub(super) struct PipeQueue {
    /// Queued steps, oldest first; at most two, and one between ticks.
    pub(super) steps: std::collections::VecDeque<PipeStep>,
    /// Slots the mux retired while a step was queued, with `retire_slot`'s `cache_output`:
    /// their KV stays mapped until the queue empties.
    pub(super) retire: Vec<Option<bool>>,
}

impl PipeQueue {
    pub(super) fn new(batch: usize) -> Self {
        PipeQueue {
            steps: std::collections::VecDeque::with_capacity(2),
            retire: vec![None; batch],
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    pub(super) fn holds(&self, slot: usize) -> bool {
        self.steps
            .iter()
            .any(|s| s.rows.iter().any(|r| r.slot == slot))
    }

    pub(super) fn last(&self) -> Option<&PipeStep> {
        self.steps.back()
    }

    pub(super) fn push(&mut self, step: PipeStep) {
        self.steps.push_back(step);
    }

    pub(super) fn pop(&mut self) -> Option<PipeStep> {
        self.steps.pop_front()
    }

    /// Drop the queued steps after a failed one; deferred retirements stay pending.
    pub(super) fn clear(&mut self) {
        self.steps.clear();
    }

    /// The mux retired `slot` while a step was queued.
    pub(super) fn retiring(&self, slot: usize) -> bool {
        self.retire[slot].is_some()
    }

    /// Defer retiring `slot` while any step is queued. A queued step runs every row of its rung,
    /// fed or not, and an unfed row still writes its KV at `pos`: unmapping that slot's KV or live
    /// ring (no idle backing without prefix reuse) under it faults the step.
    pub(super) fn defer_retire(&mut self, slot: usize, cache_output: bool) -> bool {
        if self.steps.is_empty() {
            return false;
        }
        self.retire[slot] = Some(cache_output);
        true
    }

    /// `slot` is being retired now: a retirement still pending from a failed (cleared) step must not
    /// fire later against the request seated there next.
    pub(super) fn forget(&mut self, slot: usize) {
        self.retire[slot] = None;
    }

    /// Retirements held back so far, once nothing is queued.
    pub(super) fn take_retired(&mut self) -> smallvec::SmallVec<[(usize, bool); 8]> {
        if !self.steps.is_empty() {
            return smallvec::SmallVec::new();
        }
        self.retire
            .iter_mut()
            .enumerate()
            .filter_map(|(b, r)| r.take().map(|c| (b, c)))
            .collect()
    }
}

/// One row of a queued step: which slot it belongs to, and whether its input token was the
/// previous step's sample — the prefix-cache history gains that token when this step completes,
/// because at enqueue nobody knew it.
#[derive(Clone, Copy)]
pub(super) struct PipeRow {
    pub(super) slot: usize,
    pub(super) carry: bool,
}

pub(super) struct PipeStep {
    pub(super) buf: usize,
    pub(super) rows: smallvec::SmallVec<[PipeRow; 32]>,
    /// The readback holds this step's samples compacted in `rows` order (a mixed launch's
    /// terminal) instead of indexed by slot (a decode launch's `ARGMAX_FIN`).
    pub(super) compact: bool,
}

/// What [`GpuEngine::pipe_enqueue`] uploads for the step it queues.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PipeUpload {
    /// Every input from the host: the queue was empty.
    All,
    /// Nothing — the previous decode step's `ARGMAX_FIN` and `plow_advance` left ids, positions
    /// and kv lengths where this step needs them.
    None,
    /// Positions and the fed mask from the host, ids from `d_last`: the shape after a mixed
    /// launch, which leaves `in.ids`/`in.pos` holding packed rows, not slot rows.
    State,
}

impl DecodePipe {
    pub(super) fn new(be: &CudaBackend, batch: usize) -> Result<Self> {
        Ok(DecodePipe {
            queue: PipeQueue::new(batch),
            ids_host: [
                be.host_alloc_pinned(batch * 4)?,
                be.host_alloc_pinned(batch * 4)?,
            ],
            done: [be.event_create(false)?, be.event_create(false)?],
            next: 0,
            body_ev: be.event_create(false)?,
            d_last: be.alloc(0, (batch * 4) as u64)?,
            last_in: vec![0; batch],
        })
    }

    pub(super) fn holds(&self, slot: usize) -> bool {
        self.queue.holds(slot)
    }
}

/// Outcome of one [`GpuEngine::prefill_chunk`] call.
pub enum PrefillStep {
    /// The chunk advanced the prefill frontier to `.0` (< prompt len).
    Progress(usize),
    /// The prompt is fully consumed; `.0` is the first generated token
    /// (the exact postcondition of [`GpuEngine::prefill_slot`]).
    Done(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UploadedTensorKind {
    CheckpointWeight,
    Init,
    Generated,
}

/// Advance checkpoint prefetch cursor over up to `budget` weight tensors.
pub(super) fn prefetch_tensor_spans(
    cur: &mut usize,
    budget: usize,
    tensors: &[crate::asset::devblob::DevTensor],
    ckpt: &Checkpoint,
    prefetch: Option<&crate::asset::checkpoint::Prefetcher>,
    packed_prefill: Option<&plow_asset::packed_prefill::Manifest>,
) {
    let Some(pool) = prefetch else {
        return;
    };
    let mut n = 0;
    while *cur < tensors.len() && n < budget {
        let td = &tensors[*cur];
        *cur += 1;
        if !is_checkpoint_tensor(*cur - 1, &td.name, packed_prefill) {
            continue;
        }
        if let Some(s) = ckpt.span(&td.name, 0, td.bytes as usize) {
            pool.push(s);
        }
        n += 1;
    }
}

/// Upload or stream a single tensor's contents (checkpoint weight, init slice, or generated
/// RoPE/table) into the upload pipeline, waiting on slab commitment for each chunk.
/// Returns `Ok(Some(kind))` if data was pushed to `pipe`, or `Ok(None)` if this tensor
/// is uninitialized/scratch.
pub(super) fn upload_single_tensor(
    td: &crate::asset::devblob::DevTensor,
    i: usize,
    dst_base: u64,
    ckpt: &Checkpoint,
    derived_weights: Option<&plow_asset::derived_weights::DerivedWeights>,
    tp_shards: Option<(u32, u32, &crate::asset::shard::DeclaredShards)>,
    packed_prefill: Option<&plow_asset::packed_prefill::Manifest>,
    blob_init: &[u8],
    gen: Option<&packet::rope::GenTensor>,
    pipe: &mut UploadPipe,
    mut commit: impl FnMut(u64) -> Result<()>,
    mut prefetch_tick: impl FnMut(),
) -> Result<Option<UploadedTensorKind>> {
    if td.init.is_none() && is_checkpoint_tensor(i, &td.name, packed_prefill) {
        if let Some(rest) = td.name.strip_prefix("fp8/qwen4.") {
            // Stream-pack per-expert block-128 FP8 weights/scales directly from checkpoint mmap.
            let (base_stem, leaves): (&str, &[&str]) =
                if let Some(b) = rest.strip_suffix(".gate_up_proj") {
                    (b, &["gate_proj.weight", "up_proj.weight"])
                } else if let Some(b) = rest.strip_suffix(".gate_up_proj_scale_inv") {
                    (
                        b,
                        &["gate_proj.weight_scale_inv", "up_proj.weight_scale_inv"],
                    )
                } else if let Some(b) = rest.strip_suffix(".down_proj") {
                    (b, &["down_proj.weight"])
                } else if let Some(b) = rest.strip_suffix(".down_proj_scale_inv") {
                    (b, &["down_proj.weight_scale_inv"])
                } else {
                    return Err(RuntimeError::Device(format!(
                        "UNSUPPORTED fp8/qwen4 TENSOR: {}",
                        td.name
                    )));
                };
            let prefix = if ckpt
                .tensor(&format!("model.language_model.{base_stem}.0.{}", leaves[0]))
                .is_some()
            {
                "model.language_model."
            } else {
                "model."
            };
            let first = ckpt
                .tensor(&format!("{prefix}{base_stem}.0.{}", leaves[0]))
                .ok_or_else(|| RuntimeError::Device(format!("MISSING WEIGHT: {}", td.name)))?;
            let per_exp = first.len() as u64 * leaves.len() as u64;
            if per_exp == 0 || td.bytes % per_exp != 0 {
                return Err(RuntimeError::Device(format!(
                    "SIZE MISMATCH {} (bytes={}, per_exp={per_exp})",
                    td.name, td.bytes
                )));
            }
            let n_exp = td.bytes / per_exp;
            let mut off = 0u64;
            for e in 0..n_exp {
                for leaf in leaves {
                    let key = format!("{prefix}{base_stem}.{e}.{leaf}");
                    let slice = ckpt
                        .tensor(&key)
                        .ok_or_else(|| RuntimeError::Device(format!("MISSING WEIGHT: {key}")))?;
                    for chunk in slice.chunks(STAGE) {
                        let dst = dst_base + off;
                        commit(dst + chunk.len() as u64)?;
                        if pipe.is_direct() {
                            // SAFETY: `chunk` borrows the checkpoint mmap (`ckpt`), which outlives pipe.finish().
                            unsafe { pipe.push_direct(dst, chunk)? }
                        } else {
                            pipe.push(dst, chunk)?;
                        }
                        off += chunk.len() as u64;
                    }
                }
            }
            if off != td.bytes {
                return Err(RuntimeError::Device(format!(
                    "SIZE MISMATCH {} (want {} wrote {off})",
                    td.name, td.bytes
                )));
            }
            return Ok(Some(UploadedTensorKind::CheckpointWeight));
        }
        let assembled = if td.name.starts_with(packet::names::CONCAT_PREFIX) {
            let spec = derived_weights
                .and_then(|d| d.get(&td.name))
                .ok_or_else(|| {
                    RuntimeError::Rejected(format!(
                        "{}: no {} entry",
                        td.name,
                        plow_asset::derived_weights::SECTION
                    ))
                })?;
            Some(ckpt.concatenated(spec, td.bytes))
        } else {
            ckpt.widened_f32(&td.name, td.bytes)
        };
        if let Some(wide) = assembled {
            if tp_shards.is_some() {
                return Err(RuntimeError::Rejected(format!(
                    "{}: assembled weights are not sharded for tensor parallelism",
                    td.name
                )));
            }
            let wide = wide?;
            for (o, chunk) in wide.chunks(STAGE).enumerate() {
                let dst = dst_base + (o * STAGE) as u64;
                commit(dst + chunk.len() as u64)?;
                pipe.push(dst, chunk)?;
            }
            return Ok(Some(UploadedTensorKind::CheckpointWeight));
        }
        let missing = || RuntimeError::Device(format!("MISSING WEIGHT: {}", td.name));
        let src: std::borrow::Cow<[u8]> = match &tp_shards {
            Some((r, n, decl)) => {
                let (bytes, shape) = ckpt.tensor_ex(&td.name).ok_or_else(missing)?;
                crate::asset::shard::slice_for_as(
                    &td.name,
                    decl.axis(&td.name),
                    bytes,
                    shape,
                    td.bytes,
                    *r,
                    *n,
                )?
            }
            None => std::borrow::Cow::Borrowed(ckpt.tensor(&td.name).ok_or_else(missing)?),
        };
        if src.len() as u64 != td.bytes {
            return Err(RuntimeError::Device(format!(
                "SIZE MISMATCH {} (want {} got {})",
                td.name,
                td.bytes,
                src.len()
            )));
        }
        tracing::debug!(
            tensor = %td.name,
            bytes = td.bytes,
            mib = td.bytes / (1 << 20),
            "uploading weight tensor"
        );
        prefetch_tick();
        for (o, chunk) in src.chunks(STAGE).enumerate() {
            let dst = dst_base + (o * STAGE) as u64;
            commit(dst + chunk.len() as u64)?;
            if pipe.is_direct() && matches!(src, std::borrow::Cow::Borrowed(_)) {
                // SAFETY: `chunk` borrows the checkpoint mmap (`ckpt`, whose Arc outlives pipe.finish()).
                unsafe { pipe.push_direct(dst, chunk)? }
            } else {
                pipe.push(dst, chunk)?;
            }
        }
        return Ok(Some(UploadedTensorKind::CheckpointWeight));
    } else if let Some(r) = &td.init {
        for (o, chunk) in blob_init[r.clone()].chunks(STAGE).enumerate() {
            let dst = dst_base + (o * STAGE) as u64;
            commit(dst + chunk.len() as u64)?;
            if pipe.is_direct() {
                // SAFETY: `chunk` borrows `blob.init`, which lives past pipe.finish().
                unsafe { pipe.push_direct(dst, chunk)? }
            } else {
                pipe.push(dst, chunk)?;
            }
        }
        return Ok(Some(UploadedTensorKind::Init));
    } else if let Some(g) = gen {
        let data = g.generate().ok_or_else(|| {
            RuntimeError::Device(format!(
                "devblob: gen recipe for `{}` has unknown kind {}",
                td.name, g.kind
            ))
        })?;
        if data.len() as u64 != td.bytes {
            return Err(RuntimeError::Device(format!(
                "devblob: gen recipe for `{}` produced {} B, decl says {}",
                td.name,
                data.len(),
                td.bytes
            )));
        }
        for (o, chunk) in data.chunks(STAGE).enumerate() {
            let dst = dst_base + (o * STAGE) as u64;
            commit(dst + chunk.len() as u64)?;
            pipe.push(dst, chunk)?;
        }
        tracing::debug!(
            tensor = %td.name, bytes = td.bytes, kind = g.kind,
            "materialised generated tensor"
        );
        return Ok(Some(UploadedTensorKind::Generated));
    }
    Ok(None)
}
