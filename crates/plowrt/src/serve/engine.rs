//! The loaded device engine behind one served slug.
//!
//! `serve` used to hold `exec::gpu::GpuEngine` concretely, which made the whole
//! engine map — and therefore `plowrt serve` — CUDA-only. The two backends do
//! not differ in a way a trait would abstract cheaply: the CUDA engine is a
//! *slotted* engine (B independent sequences, chunked prefill, prefix sharing,
//! device sampling) while `exec::amd` is a *single-sequence* one (one KV ring,
//! one position, greedy on-device sampling). So the seam is an enum with
//! exactly the surface the mux needs from a backend BEFORE it commits to a
//! per-backend tick body: how many sequences it serves, and what its stop set
//! is. Everything richer stays inside the variant.
//!
//! The AMD engine is slotted too (B fixed sequence slots with per-slot prefix
//! snapshots, packed prefill), and an AMD serve holds several engines: models
//! and `--dp` ranks, each placed on its own TP group (`AmdServe::load_on`) by
//! `serve::placement`, all resident. What stays CUDA-only: VMM paging
//! and the S1 `ModelManager` (VRAM-budgeted residency switching and eviction).

use std::sync::Arc;

#[cfg(feature = "hsa")]
use std::path::Path;

use super::bench::EngineDiagnostics;
#[cfg(feature = "hsa")]
use super::bench::{DecodeSelection, PrefillSelection, RankAgreement};

/// The device engine serving one slug.
pub enum ServeEngine {
    /// The sm_120 persistent-interpreter engine (slotted, continuous batching).
    #[cfg(feature = "cuda")]
    Cuda(crate::exec::gpu::GpuEngine),
    /// A tensor-parallel CUDA packet over a process rank group (rank 0 local, slotted).
    #[cfg(feature = "cuda")]
    CudaGroup(super::cuda_group::CudaGroupServe),
    /// The gfx950 engine (single sequence, optionally tensor-parallel).
    #[cfg(feature = "hsa")]
    Amd(AmdServe),
    /// A slot engine: CPU (persistent pinned workers), Metal or Trainium.
    #[cfg(feature = "cpu")]
    Cpu(CpuServe),
}

impl ServeEngine {
    pub fn kv_image_key(&self) -> Option<String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(e) => e.kv_image_key(),
            #[cfg(feature = "cuda")]
            Self::CudaGroup(_) => None,
            #[cfg(feature = "hsa")]
            Self::Amd(e) => e.kv_image_key(),
            #[cfg(feature = "cpu")]
            Self::Cpu(e) => SeqEngine::kv_image_key(e),
        }
    }

    /// Whether this is the CUDA engine.
    pub fn is_cuda(&self) -> bool {
        #[cfg(feature = "cuda")]
        if matches!(self, ServeEngine::Cuda(_)) {
            return true;
        }
        false
    }

    /// Whether this is the AMD HSA engine.
    pub fn is_amd(&self) -> bool {
        #[cfg(feature = "hsa")]
        if matches!(self, ServeEngine::Amd(_)) {
            return true;
        }
        false
    }

    /// Whether this is a GPU engine (CUDA or AMD).
    pub fn is_gpu(&self) -> bool {
        self.is_cuda() || self.is_amd()
    }

    /// Whether this backend applies the request's sampling parameters.
    ///
    /// The CUDA engine does, and the AMD engine does when its packet leaves a
    /// full-vocab logits row on device (`host_sampling`): the same host sampler
    /// then replaces the device argmax. The CPU/Metal engine samples on device
    /// and every token is the argmax whatever `temperature`, `top_p`, `top_k`,
    /// the penalties or `seed` said. The host resample (`gpu_finish_token`) is
    /// reached only from `cfg(cuda)` call sites, and neither `serve::cpu_serve`
    /// nor the Apple engine contains a sampler at all.
    ///
    /// The AMD half of that was documented; the CPU/Metal half was not, and
    /// this method first claimed `true` for it. A live Qwen3-0.6B on Metal
    /// settled it: five seeds and `temperature` 0, 0.7 and 2.0 all returned
    /// byte-identical text. Reporting it on the model card lets a client
    /// discover this before it sends a request whose sampling will be
    /// discarded.
    pub fn honours_sampling(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(_) => true,
            #[cfg(feature = "cuda")]
            ServeEngine::CudaGroup(_) => true,
            #[cfg(feature = "hsa")]
            ServeEngine::Amd(e) => SeqEngine::host_sampling(e),
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(e) => {
                matches!(
                    e.engine().sampling_limit(),
                    Some(crate::text::sample::SamplingLimit::TopK(_))
                )
            }
        }
    }

    /// What the sampler cannot do, for a backend whose requests are refused beyond that.
    pub fn sampling_limit(&self) -> Option<crate::text::sample::SamplingLimit> {
        match self {
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(e) => e.engine().sampling_limit(),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// The compiled context length, for the model card's `max_model_len`.
    /// Captured at install so a card never takes the engine mutex.
    pub fn max_ctx(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.max_ctx(),
            #[cfg(feature = "cuda")]
            ServeEngine::CudaGroup(e) => e.max_ctx(),
            #[cfg(feature = "hsa")]
            ServeEngine::Amd(e) => e.max_ctx(),
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(e) => e.max_ctx(),
        }
    }
}

#[cfg(feature = "cpu")]
pub use super::cpu_serve::CpuServe;

/// A slot of [`SeqEngine::step_batch_ahead`].
#[derive(Clone, Copy, Debug)]
pub struct Ahead {
    pub slot: usize,
    pub token: u32,
    /// It may feed itself the token it gets now, in the step after this one.
    pub goes_on: bool,
    /// For this step and for the one after it.
    pub draws: [crate::text::sample::Draw; 2],
}

/// What the mux's single-sequence tick needs from an engine: slot bookkeeping,
/// whole-or-chunked prefill, one decode step per live slot, plus the AMD-only
/// packed-prefill / deferred multistep extensions, which other engines decline
/// by returning `None`/`Err` (the tick already handles both).
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub trait SeqEngine {
    fn stop_ids(&self) -> &Arc<Vec<u32>>;
    fn batch(&self) -> usize;
    /// Called at the top of every tick on the thread that runs it; an engine that cares where
    /// its submission thread runs binds it here, once per thread.
    fn bind_engine_thread(&self) {}
    fn release(&mut self, slot: usize);
    fn kv_image_key(&self) -> Option<String> {
        None
    }
    fn export_kv_image(
        &mut self,
        _slot: usize,
        _n: u32,
        _out: &mut crate::serve::pd::KvBytes,
    ) -> crate::Result<()> {
        Err(crate::RuntimeError::Rejected(
            "KV image export unavailable".into(),
        ))
    }
    fn export_kv_image_stream(
        &mut self,
        slot: usize,
        n: u32,
        out: &mut crate::serve::pd::KvBytes,
        _publish: &mut dyn FnMut(crate::serve::pd::KvBytes),
    ) -> crate::Result<()> {
        self.export_kv_image(slot, n, out)
    }
    fn import_kv_image(
        &mut self,
        _slot: usize,
        _prompt: &[u32],
        _image: &crate::serve::pd::KvBytes,
        _first_token: u32,
    ) -> crate::Result<()> {
        Err(crate::RuntimeError::Rejected(
            "KV image import unavailable".into(),
        ))
    }
    fn prefill_turn(&self) -> usize;
    fn advance_prefill_turn(&mut self, slot: usize);
    fn prefill_prog_t(&self, prog: usize) -> Option<u32>;
    /// The most request spans one packed-prefill launch of `prog` may carry, bounded by its
    /// recurrent (D-class) operators. `u32::MAX` = unbounded. See
    /// `plans/unified-token-batch.md` §5.4 and `exec::amd::packed::recurrent_span_limit`.
    /// The default is for backends with no packed-prefill route of their own.
    fn packed_prefill_span_limit(&self, _prog: usize) -> u32 {
        u32::MAX
    }
    fn packable_prefill_span(&self, slot: usize, max_rows: u32)
        -> Option<packet::dev::PrefillSpan>;
    fn advance_packed_prefill(&mut self, members: &[(usize, &[u32])]) -> crate::Result<()>;
    /// `(slot, token)` for each prompt the last [`Self::advance_packed_prefill`] completed. Empty
    /// for a backend whose packs carry only intermediate chunks.
    fn take_packed_tokens(&mut self) -> Vec<(usize, u32)> {
        Vec::new()
    }
    /// Whether the live decode rows may ride a packed prefill launch as one-row spans.
    fn mixed_pack_ready(&self) -> bool {
        false
    }
    /// Cut `slot`'s pending prefill chunk to its first `rows` rows (the rest becomes its next
    /// chunk). No-op where the backend plans no chunks.
    fn shrink_prefill_chunk(&mut self, _slot: usize, _rows: u32) -> crate::Result<()> {
        Ok(())
    }
    /// Whether one launch of chunks `rows` costs no more rung rows than running each alone.
    fn pack_pays(&self, _rows: &[u32]) -> bool {
        true
    }
    /// Consecutive group sizes a planned pack of chunks `rows` runs as (`PLOW_AMD_PACK_FILL`).
    fn pack_groups(&self, rows: &[u32]) -> Vec<usize> {
        vec![rows.len()]
    }
    /// [`Self::advance_packed_prefill`] with decode `feeds` riding as one-row spans;
    /// `output[i]` receives feed `i`'s next token; `Ok(false)` if they did not ride.
    fn advance_packed_mixed(
        &mut self,
        _members: &[(usize, &[u32])],
        _feeds: &[(usize, u32)],
        _output: &mut [u32],
    ) -> crate::Result<bool> {
        Err(crate::RuntimeError::Rejected(
            "mixed packed launch unavailable".into(),
        ))
    }
    /// Apply a retained session's resume before seeding pack cursors: this backend packs fresh
    /// prompts, so the isolated path (which otherwise resumes) may never see them.
    fn resume_before_pack(&self) -> bool {
        false
    }
    fn prefill_frontier(&self, slot: usize) -> Option<usize>;
    fn next_prefill_rows(&self, _slot: usize) -> Option<u32> {
        None
    }
    /// Keep up to `slot`'s first `rows` KV rows (a retained session prefix) so its next prefill
    /// starts there. Returns the rows kept, at most `rows`; 0 = the prompt starts cold.
    fn resume_slot(&mut self, _slot: usize, _rows: usize) -> usize {
        0
    }
    /// What this backend declares to the backend-neutral step planner
    /// (`crate::sched::step`). The default is a whole-prompt engine with no packing.
    fn step_backend(&self) -> crate::sched::step::Backend {
        crate::sched::step::Backend::default()
    }
    fn cached_rows(&self, _slot: usize) -> usize {
        0
    }
    /// Whether the serving loop draws sampled and logit-edited rows from [`Self::logits_row`]
    /// (the engine's own token is its argmax). `false` = rows are served by device argmax.
    fn host_sampling(&self) -> bool {
        false
    }
    /// It samples on the device, each row with the draw it is given.
    fn samples(&self) -> bool {
        false
    }
    /// The prompt that `slot` prefills next has so many tokens before its last message, if that is known.
    fn expect_history(&mut self, _slot: usize, _tokens: Option<usize>) {}
    /// The draws for the first token of the prompt that `slot` prefills next, and for the one after.
    fn first_draws(&mut self, _slot: usize, _draws: [crate::text::sample::Draw; 2]) {}
    /// The first tokens of the prompts whose prefill was queued since the last call, where the prefill
    /// did not return them. Waits for them, so what is already finished should be sent out before. A
    /// prompt that is missing has to be prefilled again, from [`Self::prefill_frontier`]; one with an error
    /// failed, and only it.
    fn first_tokens(&mut self) -> crate::Result<Vec<(usize, crate::Result<u32>)>> {
        Ok(Vec::new())
    }
    /// A prefill is under way that the engine splits, so that steps and short prompts go in between.
    fn prefill_under_way(&self) -> bool {
        false
    }
    /// Queue its next part. `true`: that was this tick's turn for a prefill. With `yields` a short prompt that
    /// waits has the turn, if it was not one that had it last.
    fn go_on_prefill(&mut self, _yields: bool) -> crate::Result<bool> {
        Ok(false)
    }
    /// The last prefill of `slot`'s prompt has such parts left: no first token is due yet.
    fn ends_later(&self, _slot: usize) -> bool {
        false
    }
    /// The slots whose request ended since the last call because its values became NaN in a step. The step
    /// has no token for them.
    fn take_lost(&mut self) -> Vec<usize> {
        Vec::new()
    }
    /// Decode steps since the last call that ran again on a larger program.
    fn take_reruns(&mut self) -> u64 {
        0
    }
    /// Runs of the widest prefill since the last call that had no room for all their rows.
    fn take_refused(&mut self) -> u64 {
        0
    }
    #[cfg(feature = "cpu")]
    fn take_store_counts(&mut self) -> super::prefix_store::StoreCounts {
        Default::default()
    }
    /// The softcapped logits behind `slot`'s most recent token (host logprobs); `false` = the
    /// engine keeps them on device.
    fn logits_row(&self, _slot: usize, _out: &mut Vec<f32>) -> bool {
        false
    }
    fn prefill_chunked_at_most(
        &mut self,
        slot: usize,
        prompt: &[u32],
        tick_max_bucket: u32,
    ) -> crate::Result<Option<u32>>;
    /// [`Self::prefill_chunked_at_most`] running at most `rows` rows: a longer pending chunk is
    /// re-planned as `[c0, c0 + rows)` and the rest, each through the ordinary span planner.
    /// Also returns the chunk that ran, when the engine knows it.
    fn prefill_chunk_rows(
        &mut self,
        slot: usize,
        prompt: &[u32],
        tick_max_bucket: u32,
        _rows: u32,
    ) -> crate::Result<(Option<u32>, Option<crate::sched::slo::Ran>)> {
        self.prefill_chunked_at_most(slot, prompt, tick_max_bucket)
            .map(|t| (t, None))
    }
    /// The prefill rungs as `(rows, sparse)`, ascending. Empty = no ladder to budget against.
    fn prefill_ladder(&self) -> Vec<(u32, bool)> {
        Vec::new()
    }
    /// The rows that the last step ran for, on an engine that picks a rung by their number. `None`: by the
    /// highest slot.
    fn stepped_rows(&self) -> Option<usize> {
        None
    }
    fn multistep_quantum(&self, feeds: &[(usize, u32)], requested: usize) -> Option<usize>;
    fn multi_step(
        &mut self,
        feeds: &[(usize, u32)],
        quantum: usize,
        out: &mut Vec<u32>,
    ) -> crate::Result<usize>;
    fn mixed_step_rows(&self, _decode_rows: usize, _prefill_rows: usize) -> Option<u32> {
        None
    }
    fn mixed_prefill_rows(&self, _slot: usize, _prompt: &[u32], _max_rows: u32) -> u32 {
        0
    }
    fn mixed_prefill_fits(&self, _slot: usize, _prefill_capacity: u32) -> bool {
        false
    }
    fn prepare_packed_prefill_slot(
        &mut self,
        _slot: usize,
        _prompt: &[u32],
        _max_rows: u32,
    ) -> crate::Result<()> {
        Ok(())
    }
    /// Build `slot`'s prefill cursor without running a chunk, so a back-to-back tick
    /// (`PLOW_PF_BACK_TO_BACK`) knows the first chunk's rows before admitting it.
    fn prepare_prefill_slot(
        &mut self,
        _slot: usize,
        _prompt: &[u32],
        _max_rows: u32,
    ) -> crate::Result<()> {
        Ok(())
    }
    fn terminal_prefill_ready(&self, _slot: usize, _prompt: &[u32]) -> bool {
        false
    }
    fn finish_prefill_batch(
        &mut self,
        _feeds: &[(usize, u32)],
        _members: &[(usize, &[u32])],
    ) -> crate::Result<Vec<(usize, u32)>> {
        Err(crate::RuntimeError::Rejected(
            "batched prefill completion unavailable".into(),
        ))
    }
    fn mixed_step(
        &mut self,
        _rows: u32,
        _feeds: &[(usize, u32)],
        _members: &[(usize, &[u32], u32)],
        _output: &mut [u32],
    ) -> crate::Result<()> {
        Err(crate::RuntimeError::Rejected(
            "mixed step unavailable".into(),
        ))
    }

    // ---- unified token batch (`plans/unified-token-batch.md` §7) ----------------------------
    //
    // Deliberately NOT hung off the mixed-step surface. The two routes select different
    // buckets (token batch accepts fused nsplit=1 or merge-backed nsplit>1), admit different work (it does not need a
    // decode row, and it may complete a prompt in the same step) and commit differently, so a
    // mux arm that reused `mixed_step_rows` would silently admit a plan the other route cannot
    // execute. Every default declines, so no other backend changes.

    /// Row capacity of the bucket that would carry `sample_rows` output samples,
    /// `decode_rows` decode inputs, and `prefill_rows` prefill inputs. `None` when this engine
    /// has no token-batch route or no bucket fits.
    fn token_batch_rows(
        &self,
        _sample_rows: usize,
        _decode_rows: usize,
        _prefill_rows: usize,
    ) -> Option<u32> {
        None
    }
    fn token_batch_prefill_capacity(&self, rows: u32, decode_rows: usize) -> u32 {
        rows.saturating_sub(decode_rows as u32)
    }
    /// Rows of `slot`'s prompt this route may take next. Unlike `mixed_prefill_rows` this does
    /// NOT hold the prompt's last token back: consuming it is the point.
    fn token_batch_prefill_rows(&self, _slot: usize, _prompt: &[u32], _max_rows: u32) -> u32 {
        0
    }
    fn token_batch_prefill_fits(&self, _slot: usize, _prefill_capacity: u32) -> bool {
        false
    }
    /// Whether `slot`'s next planned chunk may ride the `rows`-row token-batch body.
    fn token_batch_member_fits_body(&self, _slot: usize, _rows: u32) -> bool {
        true
    }
    /// Whether [`Self::logits_row`] serves the tokens a token batch sampled (OpenAI logprobs).
    fn token_batch_logprobs(&self) -> bool {
        false
    }
    /// Run one token batch. `output` receives `(slot, id)` per leading row — the `feeds` in
    /// order, then the members whose prompt completes in this step — the same delivery shape
    /// the CUDA route's `token_batch_step` produces, so one mux arm reads both.
    fn token_batch_step(
        &mut self,
        _rows: u32,
        _feeds: &[(usize, u32)],
        _members: &[(usize, &[u32], u32)],
        _output: &mut Vec<(u32, u32)>,
    ) -> crate::Result<()> {
        Err(crate::RuntimeError::Rejected(
            "token batch unavailable".into(),
        ))
    }
    fn step_batch(&mut self, feeds: &[(usize, u32)]) -> crate::Result<Vec<(usize, u32)>>;
    /// Steps [`Self::step_batch_ahead`] may leave queued. 0: only [`Self::step_batch`].
    fn lookahead(&self) -> usize {
        0
    }
    /// [`Self::step_batch`] that may leave the step after it running. Answers at least one of
    /// `feeds`; the rest stay pending.
    fn step_batch_ahead(&mut self, feeds: &[Ahead]) -> crate::Result<Vec<(usize, u32)>> {
        let feeds: Vec<_> = feeds.iter().map(|f| (f.slot, f.token)).collect();
        self.step_batch(&feeds)
    }
}

impl ServeEngine {
    /// What the engine declares to the backend-neutral step planner (`crate::sched::step`):
    /// every backend describes itself here and consumes the same plan.
    pub fn step_backend(&self) -> crate::sched::step::Backend {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.step_backend(),
            #[cfg(feature = "cuda")]
            ServeEngine::CudaGroup(e) => SeqEngine::step_backend(e),
            #[cfg(feature = "hsa")]
            ServeEngine::Amd(e) => e.step_backend(),
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(e) => SeqEngine::step_backend(e),
        }
    }
    /// The single-sequence tick surface, for the gfx950 and CPU engines.
    #[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
    pub fn seq_engine_mut(&mut self) -> Option<&mut dyn SeqEngine> {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(_) => None,
            #[cfg(feature = "cuda")]
            ServeEngine::CudaGroup(e) => Some(e),
            #[cfg(feature = "hsa")]
            ServeEngine::Amd(e) => Some(e),
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(e) => Some(e),
        }
    }

    #[cfg(feature = "hsa")]
    pub fn amd_overlap_capability(&self) -> Option<crate::exec::amd::AmdOverlapCapability> {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(_) | ServeEngine::CudaGroup(_) => None,
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(_) => None,
            ServeEngine::Amd(e) => Some(e.overlap_capability()),
        }
    }

    #[cfg(feature = "hsa")]
    pub fn amd_overlap_evidence(&self) -> Option<Vec<crate::exec::amd::AmdOverlapRankEvidence>> {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(_) | ServeEngine::CudaGroup(_) => None,
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(_) => None,
            ServeEngine::Amd(e) => Some(e.overlap_evidence()),
        }
    }

    pub fn begin_diagnostics(&mut self) {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(_) | ServeEngine::CudaGroup(_) => {}
            #[cfg(feature = "hsa")]
            ServeEngine::Amd(e) => e.begin_diagnostics(),
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(_) => {}
        }
    }

    pub fn finish_diagnostics(&mut self) -> EngineDiagnostics {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(_) | ServeEngine::CudaGroup(_) => EngineDiagnostics::unsupported(),
            #[cfg(feature = "hsa")]
            ServeEngine::Amd(e) => e.finish_diagnostics(),
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(_) => EngineDiagnostics::unsupported(),
        }
    }

    /// Sequences one decode launch advances — the mux sizes its slot table to
    /// this, so mux slot `i` IS engine slot `i`.
    pub fn batch(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.batch(),
            #[cfg(feature = "cuda")]
            ServeEngine::CudaGroup(e) => SeqEngine::batch(e),
            #[cfg(feature = "hsa")]
            ServeEngine::Amd(e) => e.batch(),
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(e) => e.batch(),
        }
    }

    /// Compiled decode widths, ascending. Allocated once by the mux at model load.
    pub fn decode_rungs(&self) -> Box<[u32]> {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.effective_decode_rungs(),
            #[cfg(feature = "cuda")]
            ServeEngine::CudaGroup(e) => vec![SeqEngine::batch(e) as u32].into(),
            #[cfg(feature = "hsa")]
            ServeEngine::Amd(e) => e.decode_rungs().into(),
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(e) => e.decode_rungs().into(),
        }
    }

    /// The engine picks the rung of a step by its live rows alone, so the rung is no reason to let a
    /// request wait for a slot.
    pub fn picks_rung(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(_) | ServeEngine::CudaGroup(_) => false,
            #[cfg(feature = "hsa")]
            ServeEngine::Amd(_) => false,
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(e) => e.picks_rung(),
        }
    }

    /// Count the engine's launches into the model's bucket-demand counters; `true` when the
    /// engine counts its own decode launches (the dispatcher then adds only their time).
    pub fn observe_buckets(&mut self, buckets: &Arc<crate::obs::bucket::BucketDemand>) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => {
                e.observe_buckets(Arc::clone(buckets));
                true
            }
            #[cfg(feature = "hsa")]
            ServeEngine::Amd(e) => {
                e.observe_buckets(Arc::clone(buckets));
                false
            }
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(e) => {
                e.observe_buckets(buckets);
                false
            }
            #[allow(unreachable_patterns)]
            _ => {
                let _ = buckets;
                false
            }
        }
    }

    /// Packed prefill launch widths `(per-request cap, widest launch)`; `None` without packed
    /// CUDA prefill.
    pub fn pf_launch_rungs(&self) -> Option<(usize, usize)> {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) if e.pf_batch_enabled() && e.pf_max_rows() > 0 => {
                Some((e.pf_request_max_rows(), e.pf_max_rows()))
            }
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// KV commits that waited for device memory so far (a growth signal for the planner).
    pub fn kv_pressure_events(&self) -> u64 {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.kv_pressure_events(),
            #[allow(unreachable_patterns)]
            _ => 0,
        }
    }

    /// What the device can back, so the mux admits on KV bytes instead of free slots alone.
    /// `None` = admit on slots, the behaviour every non-AMD engine keeps.
    pub fn kv_admission_budget(&self) -> Option<crate::sched::admission::KvBudget> {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.kv_admission(),
            #[cfg(feature = "cuda")]
            ServeEngine::CudaGroup(_) => None,
            #[cfg(feature = "hsa")]
            ServeEngine::Amd(e) => e.kv_admission_budget(),
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(_) => None,
        }
    }

    /// Free device memory the KV admission budget leaves unbudgeted. A co-resident load that
    /// takes it starves this engine's admission.
    pub fn kv_admit_reserve(&self) -> u64 {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.kv_admit_reserve(),
            #[allow(unreachable_patterns)]
            _ => 0,
        }
    }

    /// Memory-derived nominal steady-state concurrency ceiling (`None` when unconstrained).
    pub fn auto_nominal_slots(&self) -> Option<u32> {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.auto_nominal_slots(),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Device bytes this engine's live KV holds (0: no device KV pool).
    pub fn kv_live_held(&self) -> u64 {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.kv_live_held(),
            #[allow(unreachable_patterns)]
            _ => 0,
        }
    }

    /// Whether the manager splits the device's KV budget across this engine and its co-tenants
    /// (CUDA only; other backends keep their own admission).
    pub fn shares_device_kv(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(_) => true,
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    /// See [`crate::exec::gpu::GpuEngine::set_co_tenant`]; a no-op off CUDA.
    pub fn set_co_tenant(&mut self, cap: Option<u64>, keep_free: u64) {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.set_co_tenant(cap, keep_free),
            #[allow(unreachable_patterns)]
            _ => {
                let _ = (cap, keep_free);
            }
        }
    }

    /// See [`crate::exec::gpu::GpuEngine::enter_co_tenancy`]; a no-op off CUDA.
    pub fn enter_co_tenancy(&mut self) -> crate::Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.enter_co_tenancy(),
            #[allow(unreachable_patterns)]
            _ => Ok(()),
        }
    }

    /// Give `bytes` back from this engine's caches for another model's load; whether anything
    /// was released or queued.
    pub fn reclaim_device(&mut self, bytes: u64) -> crate::Result<bool> {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.reclaim_device(bytes),
            #[allow(unreachable_patterns)]
            _ => {
                let _ = bytes;
                Ok(false)
            }
        }
    }

    /// KV bytes one cache row takes (0: unknown).
    pub fn kv_row_bytes(&self) -> u64 {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.kv_row_bytes(),
            #[cfg(feature = "hsa")]
            ServeEngine::Amd(e) => e.kv_row_bytes(),
            #[allow(unreachable_patterns)]
            _ => 0,
        }
    }

    /// Whether a finished sequence's rows survive in its slot for a session's next request.
    pub fn slot_resume_supported(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.slot_resume_supported(),
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(_) => true,
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    pub fn prefix_cache_enabled(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.vmm_prefix_enabled(),
            #[cfg(feature = "cuda")]
            ServeEngine::CudaGroup(g) => g.prefix_cache_enabled(),
            #[cfg(feature = "hsa")]
            ServeEngine::Amd(e) => e.prefix_cache_enabled(),
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(_) => false,
        }
    }

    /// The checkpoint's stop-token set.
    pub fn stop_ids(&self) -> &Arc<Vec<u32>> {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.stop_ids(),
            #[cfg(feature = "cuda")]
            ServeEngine::CudaGroup(e) => SeqEngine::stop_ids(e),
            #[cfg(feature = "hsa")]
            ServeEngine::Amd(e) => e.stop_ids(),
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(e) => SeqEngine::stop_ids(e),
        }
    }

    /// Write the last completed raw AMD packet trace.
    ///
    /// The trace buffer is allocated only when `--trace-raw` / `PLOW_TRACE_RAW`
    /// is set before engine load. `PLOW_TRACE_ALLRANKS=1` writes TP ranks as
    /// `path.rkN`; otherwise only rank 0 is written. Callers must quiesce the
    /// model mux first.
    #[cfg(feature = "hsa")]
    pub fn write_amd_packet_trace(&self, path: &Path) -> crate::Result<()> {
        match self {
            ServeEngine::Amd(e) => e.write_packet_trace(path),
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(_) | ServeEngine::CudaGroup(_) => Err(crate::RuntimeError::Device(
                "raw AMD packet traces require an AMD serving engine".into(),
            )),
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(_) => Err(crate::RuntimeError::Device(
                "raw AMD packet traces require an AMD serving engine".into(),
            )),
        }
    }

    /// The VMM prefix-cache stats reader, when this engine has one.
    #[cfg(any(feature = "cuda", feature = "hsa"))]
    pub fn vmm_stats_handle(&self) -> Option<crate::memory::vmm::VmmStatsHandle> {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.vmm_stats_handle(),
            #[cfg(feature = "cuda")]
            ServeEngine::CudaGroup(_) => None,
            #[cfg(feature = "hsa")]
            ServeEngine::Amd(e) => e.vmm_stats_handle(),
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(_) => None,
        }
    }

    /// The KV block store's counters, engine-lock-free; CUDA only.
    #[cfg(feature = "cuda")]
    pub fn kv_store_handle(&self) -> Option<std::sync::Arc<crate::exec::gpu::KvStoreHandle>> {
        match self {
            ServeEngine::Cuda(e) => e.kv_store_handle(),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Whether it keeps copies of conversations, each good at one length only.
    pub fn keeps_copies(&self) -> bool {
        match self {
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(e) => e.store_probe().is_some(),
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    /// For the router: what this engine holds of earlier prompts.
    pub fn rank_probe(&self) -> Option<super::dp::RankProbe> {
        #[cfg(feature = "cpu")]
        if let ServeEngine::Cpu(e) = self {
            return e.store_probe().map(super::dp::RankProbe::Store);
        }
        #[cfg(any(feature = "cuda", feature = "hsa"))]
        return self.vmm_prefix_probe().map(super::dp::RankProbe::Cache);
        #[cfg(not(any(feature = "cuda", feature = "hsa")))]
        None
    }

    /// The prefix cache's read-only attach probe, for cache-aware admission order.
    #[cfg(any(feature = "cuda", feature = "hsa"))]
    pub fn vmm_prefix_probe(&self) -> Option<crate::memory::vmm::PrefixProbe> {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.vmm_prefix_probe(),
            #[cfg(feature = "cuda")]
            ServeEngine::CudaGroup(_) => None,
            #[cfg(feature = "hsa")]
            ServeEngine::Amd(e) => e.vmm_prefix_probe(),
            #[cfg(feature = "cpu")]
            ServeEngine::Cpu(_) => None,
        }
    }

    pub fn hibernate(&mut self) -> crate::Result<u64> {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.hibernate(),
            _ => Ok(0),
        }
    }

    pub fn awaken(&mut self, checkpoint_dir: &std::path::Path) -> crate::Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.awaken(checkpoint_dir),
            _ => Ok(()),
        }
    }

    pub fn is_hibernated(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            ServeEngine::Cuda(e) => e.is_hibernated(),
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------
// AMD / gfx950
// ---------------------------------------------------------------------------

#[cfg(feature = "hsa")]
pub use amd_serve::AmdServe;

#[cfg(feature = "hsa")]
pub(crate) use amd_serve::retarget_dense_tail;

#[cfg(feature = "hsa")]
mod amd_serve {
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use crate::exec::amd::{
        derive_overlap_capability, AmdEngine, AmdOverlapCapability, AmdOverlapRankEvidence,
    };
    use crate::exec::amd_tp::AmdTpGroup;
    use crate::{Result, RuntimeError};
    use packet::dev::PrefillSpan;

    use super::{DecodeSelection, EngineDiagnostics, PrefillSelection, RankAgreement};

    /// One or N ranks of a gfx950 model, driven as ONE sequence.
    ///
    /// `AmdTpGroup::load` refuses `n < 2` (the peer region and the collectives
    /// only exist in a sharded packet), so tp==1 is `AmdEngine` directly rather
    /// than a degenerate group.
    enum Ranks {
        One(AmdEngine),
        Tp(AmdTpGroup),
    }

    /// Re-runs of a decode dispatch whose collective missed its deadline. A peer queue stalled
    /// by the driver (KFD eviction) recovers within one deadline; two stalls in a row on the
    /// same step are treated as a real fault and fail the fed requests.
    const COLLECTIVE_BAIL_RETRIES: usize = 2;

    const DEFAULT_SNAPSHOT_TENSORS: &str = "act.qa,act.oat,act.attn,act.xn";
    const MAX_SNAPSHOT_TENSORS: usize = 16;
    const MAX_SNAPSHOT_TENSOR_NAME: usize = 128;
    const MAX_SNAPSHOT_TENSOR_BYTES: u64 = 64 << 20;
    const SNAPSHOT_KV_BYTES: usize = 65_536;

    struct TensorSnapshotConfig {
        dir: PathBuf,
        slot: usize,
        tensors: Vec<String>,
    }

    impl Ranks {
        fn shared_prefix_enabled(&self) -> bool {
            match self {
                Self::One(e) => e.shared_prefix_enabled(),
                Self::Tp(g) => g.shared_prefix_enabled(),
            }
        }

        fn attach_shared_prefix(&mut self, slot: usize, prompt: &[u32]) -> Result<u32> {
            match self {
                Self::One(e) => {
                    AmdEngine::attach_shared_prefixes(std::slice::from_mut(e), slot, prompt)
                }
                Self::Tp(g) => g.attach_shared_prefix(slot, prompt),
            }
        }

        /// `defer` (`--amd-publish-defer`) stashes a TP publish for the next GPU drain window.
        fn publish_shared_prefix(
            &mut self,
            slot: usize,
            prompt: &[u32],
            frontier: u32,
            defer: bool,
        ) -> Result<()> {
            match self {
                Self::One(e) => e.publish_shared_prefix(slot, prompt, frontier),
                Self::Tp(g) if defer => g.defer_publish_shared_prefix(slot, prompt, frontier),
                Self::Tp(g) => g.publish_shared_prefix(slot, prompt, frontier),
            }
        }

        fn release_shared_prefix(&mut self, slot: usize) {
            match self {
                Self::One(e) => e.release_shared_prefix(slot),
                Self::Tp(g) => g.release_shared_prefix(slot),
            }
        }

        fn vmm_prefix_probe(&self) -> Option<crate::memory::vmm::PrefixProbe> {
            match self {
                Self::One(e) => e.vmm_prefix_probe(),
                Self::Tp(g) => g.vmm_prefix_probe(),
            }
        }

        fn vmm_stats_handle(&self) -> Option<crate::memory::vmm::VmmStatsHandle> {
            match self {
                Self::One(e) => e.vmm_stats_handle(),
                Self::Tp(g) => g.vmm_stats_handle(),
            }
        }

        fn kv_row_bytes(&self) -> u64 {
            match self {
                Self::One(e) => e.kv_row_bytes(),
                Self::Tp(g) => g.kv_row_bytes(),
            }
        }

        fn prefix_cache_capable(&self) -> bool {
            match self {
                Self::One(e) => e.prefix_cache_capable(),
                Self::Tp(g) => (0..g.n_gpu()).all(|rank| g.rank(rank).prefix_cache_capable()),
            }
        }

        fn dsa_pool_align(&self) -> u32 {
            match self {
                Self::One(e) => e.dsa_pool_align(),
                Self::Tp(g) => g.dsa_pool_align(),
            }
        }

        fn plan_span_at_most(
            &self,
            from: u32,
            to: u32,
            cap: u32,
        ) -> Result<Vec<crate::exec::amd::ChunkStep>> {
            let e = self.rank0();
            let mut chunks = e.plan_for_at_most(to.saturating_sub(from), cap)?;
            if let Some(min_ctx) = crate::config::RuntimeConfig::get().amd_tail_sparse_ctx() {
                let sparse = e
                    .prefill_rungs()
                    .filter(|&(prog, width)| width <= cap && e.prefill_prog_sparse(prog))
                    .map(|(_, width)| width)
                    .max();
                let dense = |width: u32| {
                    e.prefill_rungs()
                        .any(|(prog, w)| w == width && !e.prefill_prog_sparse(prog))
                };
                let min_pairs = crate::config::RuntimeConfig::get()
                    .amd
                    .tail_sparse_min_pairs;
                retarget_dense_tail(&mut chunks, from, to, min_ctx, min_pairs, sparse, dense);
            }
            e.chunk_steps_from(&chunks, from, to)
        }

        fn restore_carried_since(&mut self, slot: usize, dirty_until: u32) -> Result<()> {
            match self {
                Self::One(e) => e.restore_carried_since(slot, dirty_until),
                Self::Tp(g) => g.restore_carried_since(slot, dirty_until),
            }
        }

        fn clone_prefix(&mut self, src: usize, dst: usize) -> Result<bool> {
            match self {
                Self::One(e) => e.clone_prefix(src, dst),
                Self::Tp(g) => g.clone_prefix(src, dst),
            }
        }

        fn prefix_clone_capable(&self) -> bool {
            match self {
                Self::One(e) => e.prefix_clone_capable(),
                Self::Tp(g) => (0..g.n_gpu()).all(|rank| g.rank(rank).prefix_clone_capable()),
            }
        }

        fn has_snapshot(&self, slot: usize) -> bool {
            match self {
                Self::One(e) => e.has_snapshot(slot),
                Self::Tp(g) => g.has_snapshot(slot),
            }
        }

        fn snapshot_carried(&mut self, slot: usize, rows: u32) -> Result<()> {
            match self {
                Self::One(e) => e.snapshot_carried(slot, rows),
                Self::Tp(g) => g.snapshot_carried(slot, rows),
            }
        }

        fn snapshot_carried_many(&mut self, items: &[(usize, u32)]) -> Result<()> {
            match self {
                Self::One(e) => e.snapshot_carried_many(items),
                Self::Tp(g) => g.snapshot_carried_many(items),
            }
        }

        fn kv_rebase_all(&mut self, slot: usize) -> Result<()> {
            match self {
                Self::One(e) => e.kv_rebase(slot),
                Self::Tp(g) => g.kv_rebase_all(slot),
            }
        }

        fn rank0_pci_bdf(&self) -> Option<String> {
            match self {
                Self::One(e) => e.pci_bdf(),
                Self::Tp(g) => g.rank(0).pci_bdf(),
            }
        }

        fn prefill_chunk(
            &mut self,
            prompt: &[u32],
            step: crate::exec::amd::ChunkStep,
            next: Option<crate::exec::amd::ChunkStep>,
        ) -> Result<()> {
            match self {
                Self::One(e) => e.prefill_chunk(prompt, step),
                Self::Tp(g) => g.prefill_chunk(prompt, step, next),
            }
        }

        fn read_prefill_token(&mut self) -> Result<u32> {
            match self {
                Self::One(e) => e.read_sampled(),
                Self::Tp(g) => AmdTpGroup::agree(&g.read_sampled_all()?),
            }
        }

        fn overlap_evidence(&self) -> Vec<AmdOverlapRankEvidence> {
            match self {
                Ranks::One(e) => vec![e.overlap_evidence(0)],
                Ranks::Tp(g) => (0..g.n_gpu())
                    .map(|rank| g.rank(rank).overlap_evidence(rank))
                    .collect(),
            }
        }

        fn rank0(&self) -> &AmdEngine {
            match self {
                Ranks::One(e) => e,
                Ranks::Tp(g) => g.rank(0),
            }
        }

        /// Row `at` of `act.logits`, `shard` bytes per rank, concatenated over the first
        /// `dst.len() / shard` ranks (one under a replicated head, all under a sharded one).
        fn read_logits_row(&self, at: usize, shard: usize, dst: &mut [u8]) -> Result<()> {
            for (r, d) in dst.chunks_exact_mut(shard).enumerate() {
                let e = match self {
                    Ranks::One(e) => e,
                    Ranks::Tp(g) => g.rank(r),
                };
                e.read_tensor_range("act.logits", (at * shard) as u64, d)?;
            }
            Ok(())
        }

        fn ctr_snapshot(&mut self, program: usize) -> Result<Vec<u32>> {
            match self {
                Ranks::One(e) => e.ctr_word0_snapshot(program),
                Ranks::Tp(g) => g.ctr_snapshot(program),
            }
        }

        fn data_snapshot(
            &mut self,
            slot: usize,
            tensors: &[String],
        ) -> Result<Vec<(String, Vec<u8>)>> {
            match self {
                Ranks::One(e) => {
                    let mut out = e.snapshot_kv_slot(slot, SNAPSHOT_KV_BYTES)?;
                    for name in tensors {
                        out.push((name.clone(), e.snapshot_tensor(name)?));
                    }
                    Ok(out)
                }
                Ranks::Tp(g) => g.data_snapshot(slot, SNAPSHOT_KV_BYTES, tensors),
            }
        }
    }

    fn parse_snapshot_tensors(spec: Option<&str>) -> Result<Vec<String>> {
        let spec = spec.unwrap_or(DEFAULT_SNAPSHOT_TENSORS);
        let tensors = spec
            .split(',')
            .map(str::trim)
            .map(str::to_owned)
            .collect::<Vec<_>>();
        if tensors.is_empty() || tensors.iter().any(String::is_empty) {
            return Err(RuntimeError::Device(
                "AMD snapshot tensor list contains an empty name".into(),
            ));
        }
        if tensors.len() > MAX_SNAPSHOT_TENSORS {
            return Err(RuntimeError::Device(format!(
                "AMD snapshot tensor list has {} entries; maximum is {MAX_SNAPSHOT_TENSORS}",
                tensors.len()
            )));
        }
        for (i, name) in tensors.iter().enumerate() {
            if name.len() > MAX_SNAPSHOT_TENSOR_NAME {
                return Err(RuntimeError::Device(format!(
                    "AMD snapshot tensor name {name:?} is longer than {MAX_SNAPSHOT_TENSOR_NAME} bytes"
                )));
            }
            if tensors[..i].contains(name) {
                return Err(RuntimeError::Device(format!(
                    "duplicate AMD snapshot tensor {name:?}"
                )));
            }
            let component = snapshot_file_component(name);
            if tensors[..i]
                .iter()
                .any(|prior| snapshot_file_component(prior) == component)
            {
                return Err(RuntimeError::Device(format!(
                    "AMD snapshot tensor {name:?} aliases another output filename"
                )));
            }
        }
        Ok(tensors)
    }

    fn validate_tensor_snapshot(engine: &AmdEngine, slot: usize, tensors: &[String]) -> Result<()> {
        if slot >= engine.batch() {
            return Err(RuntimeError::Device(format!(
                "AMD snapshot slot {slot} past engine batch {}",
                engine.batch()
            )));
        }
        let mut total = 0u64;
        for name in tensors {
            let bytes = engine.tensor_bytes(name).ok_or_else(|| {
                RuntimeError::Device(format!("AMD snapshot tensor {name:?} is not declared"))
            })?;
            total = total.checked_add(bytes).ok_or_else(|| {
                RuntimeError::Device("AMD snapshot tensor byte count overflow".into())
            })?;
        }
        if total > MAX_SNAPSHOT_TENSOR_BYTES {
            return Err(RuntimeError::Device(format!(
                "AMD snapshot tensors total {total} bytes; maximum is {MAX_SNAPSHOT_TENSOR_BYTES}"
            )));
        }
        Ok(())
    }

    fn prepare_snapshot_dir(path: &Path) -> Result<()> {
        std::fs::create_dir_all(path).map_err(|source| RuntimeError::Io {
            path: path.to_path_buf(),
            source,
        })
    }

    fn write_snapshot(path: PathBuf, bytes: &[u8]) -> Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|source| RuntimeError::Io {
                path: path.clone(),
                source,
            })?;
        file.write_all(bytes)
            .map_err(|source| RuntimeError::Io { path, source })
    }

    fn snapshot_file_component(name: &str) -> String {
        name.chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                    c
                } else {
                    '_'
                }
            })
            .collect()
    }

    /// The gfx950 serving engine: `B` independent sequence slots sharing one
    /// decode dispatch.
    ///
    /// `B` is the compiled `PLOW_DECODE_BATCH` and is fixed at emit — there is
    /// no paging and no eviction under memory pressure, because the cache is
    /// one flat `[B][kv_head][ring][hd]` allocation sized at compile time.
    /// "Eviction" here means only *slot release on completion*.
    ///
    /// Serving state is per slot: `pos[s]` is the next KV row sequence `s`
    /// writes, and `live[s]` says whether the slot holds a request. Every
    /// decode dispatch advances ALL of the RUNG's rows whether or not they are
    /// live — the program's `t` is compiled, not passed — so an idle slot is fed
    /// `pos = 0, kvlen = 1, id = 0` and computes a throwaway token over KV row
    /// 0 of its own block. That is wasted work, and it is the reason a large
    /// `B` costs latency at low concurrency; it is not a correctness problem,
    /// because an idle slot's block is touched by nothing else.
    ///
    /// THE DECODE BATCH LADDER is what bounds that waste. A blob emitted with
    /// `PLOW_DECODE_BATCH_LADDER=1,2,4,8,16` carries one decode program per rung,
    /// and `dispatch_all` picks the narrowest rung that covers the occupied slots
    /// — so `B` is the CEILING on wasted rows, not the price of every step. `batch`
    /// stays the widest rung, because that is what the KV cache holds and what the
    /// mux sizes its slot table to; only the program under it moves.
    pub struct AmdServe {
        ranks: Ranks,
        stop_ids: Arc<Vec<u32>>,
        decode_rungs: Box<[u32]>,
        /// Sequences one decode dispatch advances (compiled `PLOW_DECODE_BATCH`).
        batch: usize,
        /// Next KV row each slot writes.
        pos: Vec<u32>,
        /// Whether each slot holds a live request.
        live: Vec<bool>,
        /// The token each slot feeds into the next dispatch. Idle slots feed 0.
        next_id: Vec<u32>,
        /// Reused host staging for one batched dispatch. These stay at the widest
        /// rung so steady decode does not allocate.
        pos_stage: Vec<u32>,
        kvlen_stage: Vec<u32>,
        parked_stage: Vec<u32>,
        advance_stage: Vec<usize>,
        /// The packet declares exactly one program, so there is no prefill
        /// bucket ladder to chunk a prompt over and the prompt is walked
        /// through the decode program one token at a time. GLM-5.2 is this
        /// shape: `glm_emit_full` emits no grouped block-fp8 MoE prefill.
        decode_only: bool,
        max_ctx: usize,
        /// Per-slot prefix reuse with retained flat KV and snapshots of mutable state.
        ///
        /// Per slot: the last prompt it prefilled, and the token offset at which its carried
        /// recurrent state is snapshotted. Invariant: the snapshot corresponds to
        /// `cached_prompt[..snap_at]`, so a new prompt matching that span may resume from it.
        prefix_cache: bool,
        /// Per-slot snapshots can move between slots ([`Self::adopt_prefix`]).
        prefix_clone: bool,
        /// Row alignment every snapshot and arm keeps: the packet's DSA key-pool size, else 1
        /// (`AmdEngine::dsa_pool_align`; see `prefix_plan`).
        prefix_align: u32,
        cached_prompt: Vec<Vec<u32>>,
        snap_at: Vec<u32>,
        /// Under an end arm (`PLOW_PREFIX_ARM_END`) the snapshot sits after the prompt's last
        /// row, so a resume there has no row left to produce the first token. Per slot: the
        /// token that prefill sampled after `cached_prompt[..snap_at]` and its raw `act.logits`
        /// row (empty when the packet keeps none), so an identical prompt resumes at its end and
        /// goes straight to decode. `None` whenever the snapshot is not an end arm.
        end_tok: Vec<Option<u32>>,
        end_logits: Vec<Vec<u8>>,
        /// `(slot, first token)` of each prompt the last packed prefill completed.
        packed_tokens: Vec<(usize, u32)>,
        /// [`Self::packed_terminal`], decided once from the loaded programs.
        packed_terminal: std::cell::OnceCell<bool>,
        cached_rows: Vec<u32>,
        /// Per-slot generation, bumped on release. Carried on every token-batch request and
        /// re-checked by the planner and the commit, so a slot recycled mid-step cannot be
        /// handed another request's output — the guard the CUDA route already has.
        slot_generation: Vec<u32>,
        /// CHUNKED PREFILL cursor per slot. `Some` means this slot is mid-prefill: the mux has
        /// run some of its chunks and will run one more per tick, letting every other slot decode
        /// in between.
        pf: Vec<Option<PfCursor>>,
        chunk_prefill: bool,
        /// Maximum compiled prefill rung selected per tick. `u32::MAX` = packet ladder cap.
        prefill_chunk_rows: u32,
        /// Next slot considered first by opt-in cross-request prefill fairness.
        prefill_turn: usize,
        /// Rows of this slot's prompt a CPU prefill head already wrote and
        /// transferred into its KV, consumed once by the next cursor as the
        /// resume point. 0 = no head.
        ///
        /// A head is another source of RESIDENT PREFIX ROWS, which is the thing
        /// the prefix cache already produces, so it joins at the same seam
        /// rather than adding a second notion of "already prefilled".
        head_rows: Vec<u32>,
        /// The `act.logits` row holding each slot's most recent sampled token: 0 after a
        /// per-slot prefill (the prefill tail writes ONE logit row, `i[0] = 1`), the slot after a
        /// decode dispatch (slot-indexed rows), `usize::MAX` when no readable row exists (a
        /// token-batch body samples its band rows). Reading row `slot` after a prefill served
        /// another slot's stale decode logits as the first token's logprobs (FP32 gate: KL 5.3
        /// at position 0, 0.2 after).
        lp_row: Vec<usize>,
        /// Width of the decode rung the last dispatch ran, so a rung CHANGE can be logged
        /// once instead of every step. It is the only externally visible evidence that the
        /// ladder is engaging, and a measurement that cannot show that is not a measurement.
        last_rung: u32,
        /// `(begin_slot, prefix attach)` ns of the cursor built last, printed once by PFCHUNK.
        cursor_split_ns: (u64, u64),
        /// The TP token-batch route: staging for the slot-band plan plus the body programs the
        /// group carries. `None` when the blob has no bodies or the route is not requested.
        token_batch_tp: Option<TokenBatchTp>,
        /// Element width of one `act.logits` row (2 = bf16, 4 = f32) when the decode programs
        /// leave a full-vocab row per slot behind the device argmax; `None` keeps host logprobs
        /// refused (sharded lm_head fold, fused argmax, or no row writer found).
        logits_elem: Option<usize>,
        /// Ranks whose `act.logits` rows concatenate to the full vocab: the TP width under a
        /// vocab-column-parallel lm_head (`GLM_SHARD_HEAD`, folded by `XArgmaxFin`), else 1.
        logits_shards: usize,
        diagnostics: Option<EngineDiagnostics>,
        counter_snapshot_dir: Option<PathBuf>,
        tensor_snapshot: Option<TensorSnapshotConfig>,
        counter_snapshot_tick: u64,
        tensor_snapshot_tick: u64,
    }

    /// The AMD TP lowering of the unified token batch (`plans/unified-token-batch.md`, "AMD
    /// TP8 lowering decision"): one `SpanCover::SlotBand` plan per step, executed by the
    /// token-batch body program of the chosen width on every rank.
    struct TokenBatchTp {
        staging: crate::exec::mixed_step_staging::MixedStepStaging,
        band: u32,
        /// `(program, rows)`, ascending by rows.
        bodies: Vec<(usize, u32)>,
        /// Armed is not fires: set on the first successful step, logged once.
        fired: bool,
    }

    impl TokenBatchTp {
        /// The body the mux will run for a member offered `capacity` span rows: the narrowest
        /// body wider than the capacity (capacity = rows - leading, leading in 1..=band, and
        /// the bodies are further apart than the band).
        fn body_for_capacity(&self, capacity: u32) -> Option<usize> {
            self.bodies
                .iter()
                .filter(|&&(_, t)| t > capacity)
                .min_by_key(|&&(_, t)| t)
                .map(|&(prog, _)| prog)
        }

        /// The widest span capacity among the bodies `admissible` accepts (0 = none).
        fn admissible_capacity(&self, admissible: impl Fn(usize) -> bool) -> u32 {
            self.bodies
                .iter()
                .filter(|&&(prog, _)| admissible(prog))
                .map(|&(_, t)| t - self.band)
                .max()
                .unwrap_or(0)
        }

        /// The `rows`-row body's program, if the packet carries one.
        fn body_of_width(&self, rows: u32) -> Option<usize> {
            self.bodies
                .iter()
                .find(|&&(_, t)| t == rows)
                .map(|&(prog, _)| prog)
        }

        /// Span capacity of a body as wide as `bucket` that `admissible` accepts.
        fn span_capacity_at(&self, bucket: u32, admissible: impl Fn(usize) -> bool) -> Option<u32> {
            self.bodies
                .iter()
                .find(|&&(prog, t)| t == bucket && admissible(prog))
                .map(|&(_, t)| t - self.band)
        }

        /// The body width for `leading_rows` sampled rows and `prefill_rows` span rows: the
        /// narrowest body whose span capacity fits, else the one that fits most.
        fn rows_for(&self, leading_rows: usize, prefill_rows: usize) -> Option<u32> {
            if leading_rows == 0 || leading_rows > self.band as usize {
                return None;
            }
            self.bodies
                .iter()
                .min_by_key(|&&(_, t)| {
                    let capacity = (t - self.band) as usize;
                    (
                        prefill_rows.saturating_sub(capacity),
                        capacity.abs_diff(prefill_rows),
                    )
                })
                .map(|&(_, t)| t)
        }

        #[allow(clippy::too_many_arguments)]
        fn step(
            &mut self,
            group: &mut crate::exec::amd_tp::AmdTpGroup,
            rows: u32,
            requests: &[plow_asset::token_batch::Request<'_>],
            generations: &[u32],
            frontiers: &mut [u32],
            max_ctx: usize,
            output: &mut Vec<(u32, u32)>,
        ) -> Result<()> {
            let &(prog, _) = self
                .bodies
                .iter()
                .find(|&&(_, t)| t == rows)
                .ok_or_else(|| {
                    RuntimeError::Rejected(format!("no token-batch body of {rows} rows"))
                })?;
            let plan = self
                .staging
                .stage_requests_cover(
                    requests,
                    frontiers,
                    generations,
                    rows,
                    max_ctx as u32,
                    prog as u32,
                    plow_asset::mixed_step::SpanCover::SlotBand { band: self.band },
                )
                .map_err(|e| RuntimeError::Rejected(e.to_string()))?;
            let result = group.token_batch_body_step(prog, plan);
            let ids = match result {
                Ok(ids) => ids,
                Err(e) => {
                    self.staging.discard();
                    return Err(e);
                }
            };
            let tokens: Vec<u32> = self
                .staging
                .sampled_slots()
                .unwrap_or(&[])
                .iter()
                .map(|&slot| ids[slot as usize])
                .collect();
            if crate::obs::tick::on() {
                let spans = requests
                    .iter()
                    .filter(|r| r.phase == plow_asset::token_batch::Phase::Prefill)
                    .count();
                eprintln!(
                    "TBSTEP rows={rows} body={prog} requests={} spans={spans} decode={} samples={}",
                    requests.len(),
                    requests.len() - spans,
                    tokens.len()
                );
            }
            if !self.fired {
                tracing::info!(
                    route = "unified-token-batch/slot-band",
                    fires = true,
                    rows,
                    body = prog,
                    samples = tokens.len(),
                    requests = requests.len(),
                    "amd: first successful TP token-batch step"
                );
                self.fired = true;
            }
            self.staging
                .finish_requests_after_device_success(frontiers, &tokens, output)
                .map_err(|e| {
                    self.staging.discard();
                    RuntimeError::Device(e.to_string())
                })
        }
    }

    /// A prompt part-way through its prefill.
    struct PfCursor {
        steps: Vec<crate::exec::amd::ChunkStep>,
        next: usize,
        /// Rows already written. A parked row still takes a decode dispatch's KV write, so it is
        /// pointed HERE — the row the next chunk is about to overwrite anyway.
        frontier: u32,
        /// Take a prefix snapshot after this step index. `None` on a cache hit (the snapshot it
        /// resumed from is still valid) and when the cache is off.
        snap_after: Option<usize>,
        /// Where the prefix cache resumed from, for the bookkeeping after the last chunk.
        resume: u32,
        arm: u32,
    }

    fn split_pending_prefill(cur: &mut PfCursor, steps: Vec<crate::exec::amd::ChunkStep>) {
        let added = steps.len().saturating_sub(1);
        cur.steps.splice(cur.next..=cur.next, steps);
        if let Some(snap) = cur.snap_after.as_mut() {
            if *snap >= cur.next {
                *snap += added;
            }
        }
    }

    /// Shrink `cur`'s pending step to its first `rows` rows. `[c0, c0 + rows)` and
    /// `[c0 + rows, end)` are planned as two spans by `plan` (`plan_span_at_most`), so the shrunk
    /// chunk is its own span's tail: `rows` real rows, moved to the sparse bucket at deep prior
    /// like any tail. The pending step's end stays a chunk end, so a prefix publish or snapshot
    /// due there still fires at the same row.
    fn shrink_pending_prefill(
        cur: &mut PfCursor,
        rows: u32,
        plan: impl Fn(u32, u32) -> Result<Vec<crate::exec::amd::ChunkStep>>,
    ) -> Result<()> {
        let pending = cur.steps[cur.next];
        if rows == 0 || rows >= pending.clen {
            return Ok(());
        }
        let (c0, end) = (pending.c0, pending.c0 + pending.clen);
        let mut steps = plan(c0, c0 + rows)?;
        steps.extend(plan(c0 + rows, end)?);
        split_pending_prefill(cur, steps);
        Ok(())
    }

    /// Consecutive group sizes for a pack of chunks `rows` on a prefill ladder `rungs` (ascending).
    /// A pack filling less than 3/4 of its rung runs as groups that each fit the next narrower
    /// rung: four 1024-row chunks fill half the 8192 rung but exactly two 2048 rungs.
    fn split_pack(rows: &[u32], rungs: &[u32]) -> Vec<usize> {
        let whole = vec![rows.len()];
        let total: u64 = rows.iter().map(|&r| r as u64).sum();
        let Some(rung) = rungs.iter().copied().find(|&w| w as u64 >= total) else {
            return whole;
        };
        if total * 4 >= rung as u64 * 3 {
            return whole;
        }
        let Some(lower) = rungs.iter().copied().filter(|&w| w < rung).max() else {
            return whole;
        };
        if rows.iter().any(|&r| r > lower) {
            return whole;
        }
        let mut groups = Vec::new();
        let (mut n, mut sum) = (0usize, 0u32);
        for &r in rows {
            if n > 0 && sum + r > lower {
                groups.push(n);
                (n, sum) = (0, 0);
            }
            n += 1;
            sum += r;
        }
        groups.push(n);
        if groups.len() == 1 {
            whole
        } else {
            groups
        }
    }

    /// `(program, decode rows ride)` for a mixed pack: `combined` covers the prefill spans plus
    /// the decode rows, `prefill_only` the prefill spans alone. The decode rows ride only on the
    /// prefill spans' own rung and within its span table; a pack whose decode rows would outgrow
    /// every rung still runs its prefill spans alone.
    fn mixed_pack_route(
        combined: Option<usize>,
        prefill_only: Option<usize>,
        spans: usize,
        width: impl Fn(usize) -> Option<u32>,
        span_limit: impl Fn(usize) -> u32,
    ) -> Option<(usize, bool)> {
        match (combined, prefill_only) {
            (Some(c), Some(p)) if width(p) != width(c) || spans > span_limit(c) as usize => {
                Some((p, false))
            }
            (Some(c), _) => Some((c, true)),
            (None, p) => p.map(|p| (p, false)),
        }
    }

    fn commit_packed_prefill(
        cursors: &mut [Option<PfCursor>],
        completed: &[(usize, crate::exec::amd::ChunkStep)],
    ) {
        for &(slot, step) in completed {
            let cur = cursors[slot]
                .as_mut()
                .expect("packed cursor was validated before dispatch");
            debug_assert_eq!(cur.steps.get(cur.next), Some(&step));
            cur.next += 1;
            cur.frontier = step.c0 + step.clen;
        }
    }

    /// Long-context tail placement (`PLOW_AMD_TAIL_SPARSE_CTX`).
    ///
    /// The ragged cover puts a request's final chunk in the SMALLEST bucket that holds it, on
    /// the argument that the rung "only has to be big enough" once rows are rebased. That is
    /// true of the linear layers and false of attention at long context: the small buckets run
    /// DENSE attention over every prior key, the widest bucket runs the gathered (DSA) arm whose
    /// cost is set by the selection width. Measured on GLM-5.3 TP8 at 65k prior rows: a 464-row
    /// tail in the dense 512 bucket = 1.9 s of GPU time, twice a full sparse 8192 chunk. So a
    /// dense tail whose prior context is at least `min_ctx` moves to the sparse bucket; the
    /// chunk keeps its real row count. With `min_pairs` the tail also needs `prior x rows` of at
    /// least that: below it the sparse bucket's fixed cost exceeds the dense attention it saves
    /// (GLM-5.3 TP8, `pfroute-t3-tail`: crossover near 1.3M pairs at prior 2112-6208). `to` is
    /// the span end. Returns whether the tail moved.
    pub(crate) fn retarget_dense_tail(
        chunks: &mut [u32],
        from: u32,
        to: u32,
        min_ctx: u32,
        min_pairs: Option<u32>,
        sparse_bucket: Option<u32>,
        dense: impl Fn(u32) -> bool,
    ) -> bool {
        let Some(sparse) = sparse_bucket else {
            return false;
        };
        let Some((tail, head)) = chunks.split_last_mut() else {
            return false;
        };
        let prior = head.iter().fold(from, |acc, &c| acc.saturating_add(c));
        if prior < min_ctx || *tail >= sparse || !dense(*tail) {
            return false;
        }
        if min_pairs
            .is_some_and(|p| u64::from(prior) * u64::from(to.saturating_sub(prior)) < u64::from(p))
        {
            return false;
        }
        *tail = sparse;
        true
    }

    /// `terminal`: the packed tail samples every span's last row, so a final chunk may pack —
    /// including an end-arm snapshot boundary, which the pack takes after its launch. A snapshot
    /// boundary inside the prompt stays isolated.
    fn packable_prefill_step(
        cur: &PfCursor,
        max_rows: u32,
        terminal: bool,
    ) -> Option<crate::exec::amd::ChunkStep> {
        let step = *cur.steps.get(cur.next)?;
        let last = cur.next + 1 == cur.steps.len();
        ((!last || terminal)
            && (cur.snap_after != Some(cur.next) || (last && terminal))
            && step.clen <= max_rows)
            .then_some(step)
    }

    fn mixed_cursor_rows(cur: &PfCursor, prompt_rows: u32, max_rows: u32) -> u32 {
        let Some(step) = cur.steps.get(cur.next) else {
            return 0;
        };
        if cur.snap_after == Some(cur.next) || step.c0 != cur.frontier {
            return 0;
        }
        step.clen
            .min(prompt_rows.saturating_sub(1).saturating_sub(cur.frontier))
            .min(max_rows)
    }

    /// Rows the unified token batch may take from `cur`.
    ///
    /// The only difference from [`mixed_cursor_rows`] is the missing `- 1`: mixed step v1 holds
    /// the prompt's final token back so `finish_prefill_batch` can replay it through a
    /// decode-shaped pass. This route consumes it in the same step and samples its hidden row
    /// there, which is what removes that pass (`plans/unified-token-batch.md` §1, §6.5).
    fn token_batch_cursor_rows(cur: &PfCursor, prompt_rows: u32, max_rows: u32) -> u32 {
        let Some(step) = cur.steps.get(cur.next) else {
            return 0;
        };
        if cur.snap_after == Some(cur.next) || step.c0 != cur.frontier {
            return 0;
        }
        step.clen
            .min(prompt_rows.saturating_sub(cur.frontier))
            .min(max_rows)
    }

    fn mixed_prefill_padding_fits(frontier: u32, capacity: u32, max_ctx: usize) -> bool {
        capacity > 0
            && frontier
                .checked_add(capacity)
                .is_some_and(|end| end as usize <= max_ctx)
    }

    fn mixed_prefill_continuation_fits(
        frontier: u32,
        capacity: u32,
        pending_rows: u32,
        bucket: u32,
        max_ctx: usize,
    ) -> bool {
        // A partial mixed step retains its ordinary bucket at an advanced row offset.
        let partial = capacity.min(pending_rows.saturating_sub(1));
        mixed_prefill_padding_fits(frontier, capacity, max_ctx)
            && frontier
                .checked_add(partial)
                .and_then(|row| row.checked_add(bucket))
                .is_some_and(|end| end as usize <= max_ctx)
    }

    fn token_batch_prefill_continuation_fits(
        frontier: u32,
        pending_rows: u32,
        capacity: u32,
        max_ctx: usize,
    ) -> bool {
        pending_rows > 0
            && pending_rows <= capacity
            && frontier
                .checked_add(pending_rows)
                .is_some_and(|end| end as usize <= max_ctx)
    }

    fn commit_mixed_prefill(cur: &mut PfCursor, rows: u32) {
        let step = &mut cur.steps[cur.next];
        debug_assert!(rows > 0 && rows <= step.clen);
        cur.frontier = step.c0 + rows;
        if rows == step.clen {
            cur.next += 1;
        } else {
            step.c0 += rows;
            step.clen -= rows;
        }
    }

    /// Which token-batch members finish their prompt in this step. Decided from the PRE-step
    /// frontiers: the step advances them past the rows it wrote, and asked afterwards every
    /// finishing prompt reads `prompt_len + take` and is never retired.
    fn token_batch_finishing(
        members: &[(usize, &[u32], u32)],
        completed: &[(usize, u32)],
        frontiers: &[u32],
    ) -> Vec<bool> {
        members
            .iter()
            .zip(completed)
            .map(|(&(slot, prompt, _), &(_, take))| frontiers[slot] + take == prompt.len() as u32)
            .collect()
    }

    /// Host side of one token-batch step. `device` runs it and advances `pos_stage` past every
    /// row it wrote. Members that finish (decided before `device` runs) retire their cursor and
    /// go live at the advanced frontier, so they decode from the prompt length; the rest commit
    /// `take` rows. Returns the retired cursors.
    #[allow(clippy::too_many_arguments)]
    fn token_batch_host_step(
        members: &[(usize, &[u32], u32)],
        completed: &[(usize, u32)],
        feeds: &[(usize, u32)],
        pos_stage: &mut [u32],
        pf: &mut [Option<PfCursor>],
        pos: &mut [u32],
        live: &mut [bool],
        device: impl FnOnce(&mut [u32]) -> Result<()>,
    ) -> Result<Vec<(usize, PfCursor)>> {
        let finishing = token_batch_finishing(members, completed, pos_stage);
        device(pos_stage)?;
        for &(slot, _) in feeds {
            pos[slot] = pos_stage[slot];
        }
        let mut retired = Vec::new();
        for (&(slot, take), finished) in completed.iter().zip(finishing) {
            if finished {
                retired.push((slot, pf[slot].take().expect("staged token-batch cursor")));
                pos[slot] = pos_stage[slot];
                live[slot] = true;
            } else {
                commit_mixed_prefill(pf[slot].as_mut().expect("staged token-batch cursor"), take);
            }
        }
        Ok(retired)
    }

    /// The chunk plan of `[from, to)` with middle chunks capped to the span of a token-batch body
    /// that can take them. Planned whole, a middle chunk on the 8192 bucket (8192 rows against a
    /// span of 8192 - band) can never ride the 8192 body, so it runs isolated and its tick's
    /// decode rows take a separate pass. A cap costs a launch when the rows it gives up do not
    /// fit the rest of the plan, and at deep context a launch costs about what riding saves, so
    /// a chunk is capped only when the re-planned remainder keeps the planner's launch count;
    /// otherwise it runs whole, as before. `capacity(bucket, c0)` is the span capacity of a body
    /// of that width admissible for a span starting at `c0`.
    fn cap_chunks_to_bodies(
        from: u32,
        to: u32,
        plan: impl Fn(u32, u32) -> Result<Vec<crate::exec::amd::ChunkStep>>,
        bucket: impl Fn(usize) -> u32,
        capacity: impl Fn(u32, u32) -> Option<u32>,
    ) -> Result<Vec<crate::exec::amd::ChunkStep>> {
        let mut out = Vec::new();
        let mut c0 = from;
        'plan: while c0 < to {
            let steps = plan(c0, to)?;
            let middle = &steps[..steps.len().saturating_sub(1)];
            for (i, &step) in middle.iter().enumerate() {
                let Some(cap) =
                    capacity(bucket(step.prog), step.c0).filter(|&cap| cap > 0 && step.clen > cap)
                else {
                    continue;
                };
                if i + 1 + plan(step.c0 + cap, to)?.len() <= steps.len() {
                    out.extend_from_slice(&steps[..i]);
                    out.push(crate::exec::amd::ChunkStep { clen: cap, ..step });
                    c0 = step.c0 + cap;
                } else {
                    out.extend_from_slice(&steps[..=i]);
                    c0 = step.c0 + step.clen;
                }
                continue 'plan;
            }
            out.extend(steps);
            break;
        }
        Ok(out)
    }

    /// Bodies respect the planned program: a chunk the planner put on a sparse (DSA) prefill
    /// program rides only a sparse body, a dense chunk only a dense body, and only a body that
    /// admits its span. The tail-sparse retarget plans a deep short tail onto the sparse program
    /// because dense attention over its whole prior context costs several times more; sized by
    /// row count alone, that tail rode the dense 2048 body. No planned chunk, no body.
    fn body_respects_plan(
        prog: usize,
        planned_sparse: Option<bool>,
        sparse: impl Fn(usize) -> bool,
        admissible: impl Fn(usize) -> bool,
    ) -> bool {
        planned_sparse == Some(sparse(prog)) && admissible(prog)
    }

    fn split_terminal_prefill(cur: &mut PfCursor) {
        if cur.snap_after.is_some() {
            return;
        }
        let Some(last) = cur.steps.last_mut() else {
            return;
        };
        if last.clen > 1 {
            let mut terminal = *last;
            last.clen -= 1;
            terminal.c0 += last.clen;
            terminal.clen = 1;
            cur.steps.push(terminal);
        }
    }

    fn terminal_prefill_cursor(cur: &PfCursor, prompt_rows: usize) -> bool {
        cur.snap_after.is_none()
            && cur.next + 1 == cur.steps.len()
            && cur.steps.get(cur.next).is_some_and(|step| {
                step.clen == 1
                    && step.c0 == cur.frontier
                    && (cur.frontier as usize).checked_add(1) == Some(prompt_rows)
            })
    }

    /// Shortest prefix worth caching. Below this the snapshot/restore pair costs more than the
    /// prefill it skips, and it churns the slot's cached prompt for nothing.
    const MIN_PREFIX: u32 = 128;
    /// `lp_row` of a slot whose first token came from an end resume: its logits are the host
    /// copy in `end_logits`.
    const END_LOGITS_ROW: usize = usize::MAX - 1;

    fn stage_parked(parked: &mut [u32], advance: &[usize]) {
        parked.fill(1);
        for &slot in advance {
            parked[slot] = 0;
        }
    }

    /// On a step the dense-exact twin serves, a parked row attends one key instead of its whole
    /// window. Its output is discarded, the twin reads `kv_len` only in its flash, and every KV
    /// and indexer-key writer takes its row from `pos`, so the row's writes are unchanged.
    fn park_kvlen(kvlen: &mut [u32], parked: &[u32]) {
        for (k, &p) in kvlen.iter_mut().zip(parked) {
            if p != 0 {
                *k = 1;
            }
        }
    }

    fn invalidate_prefix_metadata(
        enabled: bool,
        cached_prompt: &mut [Vec<u32>],
        snap_at: &mut [u32],
        slot: usize,
    ) {
        if enabled {
            cached_prompt[slot].clear();
            snap_at[slot] = 0;
        }
    }

    fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
        a.iter().zip(b).take_while(|(x, y)| x == y).count()
    }

    /// `align`: the packet's DSA key-pool size (1 without one). `DsaPoolCompress` files a
    /// chunk's rows under `chunk_base / pool_size` (op_dsa_pool.h), so a chunk that starts at a
    /// row that is not a multiple of the pool size puts its leading rows in the PREVIOUS pool's
    /// slot. Every arm is therefore rounded down to the alignment, and a snapshot that sits
    /// unaligned (taken before this rule) is a miss: it is never rounded down, because the
    /// carried recurrent state was snapshotted at `snap` and cannot rewind.
    fn prefix_plan(
        cached: &[u32],
        snap: u32,
        armed: bool,
        prompt: &[u32],
        arm_end: bool,
        end_hit: bool,
        align: u32,
    ) -> (u32, u32) {
        let align = align.max(1);
        let cap = prompt.len().saturating_sub(1) as u32;
        let full = common_prefix_len(cached, prompt) as u32;
        let lcp = full.min(cap);
        // `end_hit`: the snapshot is an end arm with its first token kept, so a prompt equal to
        // `cached[..snap]` resumes at its last row and runs no chunk.
        let whole = end_hit && snap as usize == prompt.len() && full == snap;
        if armed && snap > 0 && snap % align == 0 && (snap <= lcp || whole) {
            (snap, 0)
        } else if cap >= MIN_PREFIX {
            // Under an end arm, a prompt the cached one covers up to its last token is a
            // re-send: it runs cold and unsplit again, so a repeat streams what the first did.
            let arm = if lcp >= MIN_PREFIX && !(arm_end && lcp == cap) {
                lcp
            } else if arm_end {
                prompt.len() as u32
            } else {
                cap / 32 * 32
            };
            (0, arm / align * align)
        } else {
            (0, 0)
        }
    }

    fn retired_prefix_position(pos: u32, cursor: Option<&PfCursor>, max_ctx: usize) -> u32 {
        cursor
            .map_or(pos, |cur| cur.frontier)
            .min(max_ctx.saturating_sub(1) as u32)
    }

    /// Element width of the `act.logits` row the decode programs write, when host logprobs can
    /// read it: a `Gemv` (bf16) or `GemvF32` / `GemmF32` (f32) lm_head writing `act.logits`, and
    /// no fused `GemvArgmax` in any decode program. The flag is a sharded-head fold
    /// (`XArgmaxFin`): each rank's row is its vocab slice, gathered in rank order.
    fn logits_row_elem(blob: &crate::asset::devblob::DevBlob) -> (Option<usize>, bool) {
        let sharded = blob.decode_progs().iter().any(|p| {
            p.insts
                .iter()
                .any(|d| d.op == packet::dev::DevOp::XArgmaxFin as u16)
        });
        (logits_row_elem_width(blob), sharded)
    }

    fn logits_row_elem_width(blob: &crate::asset::devblob::DevBlob) -> Option<usize> {
        use packet::dev::DevOp;
        let logits = blob.tensors.iter().position(|t| t.name == "act.logits")? as u16;
        let mut elem = None;
        for prog in blob.decode_progs() {
            for d in &prog.insts {
                if d.op == DevOp::GemvArgmax as u16 {
                    return None;
                }
                if d.t[0] != logits {
                    continue;
                }
                let w = if d.op == DevOp::Gemv as u16 {
                    2
                } else if d.op == DevOp::GemvF32 as u16 || d.op == DevOp::GemmF32 as u16 {
                    4
                } else {
                    continue;
                };
                match elem {
                    None => elem = Some(w),
                    Some(prev) if prev != w => return None,
                    Some(_) => {}
                }
            }
        }
        elem
    }

    fn slot_decode_position(pos: u32, live: bool, cursor: Option<&PfCursor>, prefix: bool) -> u32 {
        cursor.map_or(if live || prefix { pos } else { 0 }, |cur| cur.frontier)
    }

    impl AmdServe {
        /// Count a single-rank engine's prefill launches into `buckets` (a TP group counts none).
        pub fn observe_buckets(&mut self, buckets: Arc<crate::obs::bucket::BucketDemand>) {
            if let Ranks::One(e) = &mut self.ranks {
                e.observe_buckets(buckets);
            }
        }

        /// Bring up every rank of `blob`.
        ///
        /// The TP degree is read off the PACKET (`DevBlob::tp`), not off a host
        /// flag — a host that disagrees with the program about the shard count
        /// binds a quarter of a weight it needed all of. Backend index IS rank,
        /// so under a `gpulease` the visible ordinals `0..n` are the leased
        /// cards.
        pub fn load(blob_path: &Path, hsaco_dir: &Path, checkpoint: Option<&Path>) -> Result<Self> {
            Self::load_on(blob_path, hsaco_dir, checkpoint, 0)
        }

        /// The packet's TP degree (1 for a single-GPU packet).
        pub fn packet_tp(blob_path: &Path) -> Result<u32> {
            let raw = std::fs::read(blob_path)
                .map_err(|e| RuntimeError::Device(format!("read {}: {e}", blob_path.display())))?;
            let meta = crate::asset::devblob::DevBlob::parse_l2(&raw, true)?;
            Ok(meta.tp.map(|t| t.n_gpu).unwrap_or(1).max(1))
        }

        /// [`AmdServe::load`] on the visible ordinals `first..first + tp`: one data-parallel
        /// replica of a node that holds several (`--dp`).
        pub fn load_on(
            blob_path: &Path,
            hsaco_dir: &Path,
            checkpoint: Option<&Path>,
            first: u8,
        ) -> Result<Self> {
            let raw = std::fs::read(blob_path)
                .map_err(|e| RuntimeError::Device(format!("read {}: {e}", blob_path.display())))?;
            // METADATA ONLY -- this reads the TP fan-out to decide single-GPU vs TP group and
            // then drops the blob; it never dispatches. The L2-placement guard belongs to the
            // engine (which checks the code object for `plow_l2_place_dispatch_1`), so refusing
            // here just blocked `serve` on every placed blob before the engine saw it.
            let meta = crate::asset::devblob::DevBlob::parse_l2(&raw, true)?;
            let n_gpu = meta.tp.map(|t| t.n_gpu).unwrap_or(1).max(1);
            let (logits_elem, logits_sharded) = logits_row_elem(&meta);
            let logits_shards = if logits_sharded { n_gpu as usize } else { 1 };
            drop(meta);
            drop(raw);

            let stop_ids = Arc::new(match checkpoint {
                Some(d) => {
                    crate::asset::serve::resolve(blob_path.parent().unwrap_or(Path::new(".")), d)?
                        .manifest
                        .stop_token_ids
                }
                None => Vec::new(),
            });

            let ranks = if n_gpu == 1 {
                let be = Arc::new(crate::device::hsa::HsaBackend::new(first)?);
                Ranks::One(AmdEngine::load(be, blob_path, hsaco_dir, checkpoint)?)
            } else {
                let mut backends = Vec::with_capacity(n_gpu as usize);
                for d in 0..n_gpu {
                    backends.push(Arc::new(crate::device::hsa::HsaBackend::new(
                        first + d as u8,
                    )?));
                }
                Ranks::Tp(AmdTpGroup::load(
                    backends, blob_path, hsaco_dir, checkpoint,
                )?)
            };

            // `has_prefill`, not `n_programs == 1`: with a DECODE BATCH LADDER a decode-only
            // blob has one program PER RUNG, so counting programs would call a five-rung
            // decode-only packet "has prefill" and hand a whole prompt to a decode program.
            let (has_prefill, max_ctx, bound) = match &ranks {
                Ranks::One(e) => (e.has_prefill(), e.max_ctx(), e.weights_bound()),
                Ranks::Tp(g) => (g.rank(0).has_prefill(), g.max_ctx(), g.weights_bound()),
            };
            // TP + BATCH IS NOW SERVED. It was refused while
            // `AmdTpGroup::submit_decode` took ONE `(pos, kvlen)`: the rendezvous
            // ordering it documents (prepare all, zero all, launch all, nothing
            // in between) had to be extended rank-wise before a per-slot array
            // could be threaded through it, and serving through the scalar path
            // would have put every rank at sequence 0's position — a wrong token
            // with no fault. `submit_decode_batched` prepares EVERY rank before
            // ANY rank launches, and `prefill_slot` rebases every rank onto the
            // slot for the duration of a collective prefill.
            //
            // The evidence, not the intention: `scripts/k3_batch_gate.sh` passes
            // at B=4 on K3 at TP8 — check A (four copies of one prompt give four
            // identical streams) and check B (four RAGGED prompts give the same
            // per-slot streams at a second batch width).
            let batch = match &ranks {
                Ranks::One(e) => e.batch(),
                Ranks::Tp(g) => g.rank(0).batch(),
            };
            if !bound {
                return Err(RuntimeError::Device(
                    "no checkpoint bound — the timings would be real and the TOKENS \
                     would not. Point PLOW_CHECKPOINT at the weights."
                        .into(),
                ));
            }
            let decode_rungs = match &ranks {
                Ranks::One(e) => e.decode_rungs(),
                Ranks::Tp(g) => g.rank(0).decode_rungs(),
            }
            .into_boxed_slice();
            let snapshot_cfg = &crate::config::RuntimeConfig::get().amd;
            let counter_snapshot_dir = snapshot_cfg.ctr_snap.as_deref().map(PathBuf::from);
            let tensor_snapshot = snapshot_cfg
                .tens_snap
                .as_deref()
                .map(|dir| {
                    let tensors = parse_snapshot_tensors(snapshot_cfg.snap_tensors.as_deref())?;
                    validate_tensor_snapshot(ranks.rank0(), snapshot_cfg.snap_slot, &tensors)?;
                    Ok(TensorSnapshotConfig {
                        dir: PathBuf::from(dir),
                        slot: snapshot_cfg.snap_slot,
                        tensors,
                    })
                })
                .transpose()?;
            if let Some(dir) = counter_snapshot_dir.as_deref() {
                prepare_snapshot_dir(dir)?;
            }
            if let Some(snapshot) = tensor_snapshot.as_ref() {
                prepare_snapshot_dir(&snapshot.dir)?;
            }
            tracing::info!(
                n_gpu,
                max_ctx,
                batch,
                decode_rungs = ?decode_rungs,
                decode_only = !has_prefill,
                pf_rotate = crate::config::RuntimeConfig::get().pf_rotate(),
                pf_chunk = crate::config::RuntimeConfig::get().pf_chunk,
                pf_interleave = crate::config::RuntimeConfig::get().pf_interleave_amd(),
                pf_defer_decode = crate::config::RuntimeConfig::get().pf_defer_decode,
                stop_ids = ?stop_ids,
                "AMD serve engine ready"
            );
            let prefix_cache = crate::config::RuntimeConfig::get().prefix_cache
                && !crate::config::RuntimeConfig::get().fusion
                && ranks.prefix_cache_capable()
                && has_prefill;
            let prefix_clone = prefix_cache && ranks.prefix_clone_capable();
            let prefix_align = ranks.dsa_pool_align();
            tracing::info!(
                requested = crate::config::RuntimeConfig::get().prefix_cache,
                selected = prefix_cache,
                cross_slot = prefix_clone,
                "AMD prefix cache selection"
            );
            let token_batch_tp = match &ranks {
                Ranks::Tp(g) if has_prefill => {
                    let bodies = g.token_batch_bodies();
                    let any_body = g.rank(0).has_token_batch_bodies();
                    let band = bodies.first().map(|b| b.2);
                    let armed = band.is_some_and(|band| {
                        bodies.iter().all(|b| b.2 == band) && band as usize == batch
                    });
                    tracing::info!(
                        route = "unified-token-batch/slot-band",
                        armed,
                        ?band,
                        bodies = ?bodies.iter().map(|b| b.1).collect::<Vec<_>>(),
                        reason = if bodies.is_empty() && any_body {
                            "every token-batch body was refused (see the warnings above)"
                        } else if bodies.is_empty() {
                            "the blob carries no token-batch body programs (PLOW_TOKEN_BATCH_TP)"
                        } else if !armed {
                            "the bodies' band differs from the engine batch"
                        } else {
                            ""
                        },
                        "AMD TP token batch"
                    );
                    armed.then(|| TokenBatchTp {
                        staging: crate::exec::mixed_step_staging::MixedStepStaging::with_capacity(
                            bodies.iter().map(|b| b.1 as usize).max().unwrap_or(0),
                            batch,
                            batch,
                        ),
                        band: band.unwrap_or(0),
                        bodies: bodies.iter().map(|b| (b.0, b.1)).collect(),
                        fired: false,
                    })
                }
                _ => None,
            };
            Ok(AmdServe {
                ranks,
                stop_ids,
                decode_rungs,
                batch,
                pos: vec![0; batch],
                live: vec![false; batch],
                next_id: vec![0; batch],
                pos_stage: vec![0; batch],
                kvlen_stage: vec![1; batch],
                parked_stage: vec![1; batch],
                advance_stage: Vec::with_capacity(batch),
                decode_only: !has_prefill,
                max_ctx,
                prefix_cache,
                prefix_clone,
                prefix_align,
                cached_prompt: vec![Vec::new(); batch],
                snap_at: vec![0; batch],
                end_tok: vec![None; batch],
                end_logits: vec![Vec::new(); batch],
                packed_tokens: Vec::new(),
                packed_terminal: std::cell::OnceCell::new(),
                cached_rows: vec![0; batch],
                slot_generation: vec![0; batch],
                pf: (0..batch).map(|_| None).collect(),
                chunk_prefill: true,
                prefill_chunk_rows: match crate::config::RuntimeConfig::get().pf_chunk {
                    0 => u32::MAX,
                    rows => rows,
                },
                prefill_turn: 0,
                head_rows: vec![0; batch],
                lp_row: (0..batch).collect(),
                last_rung: 0,
                cursor_split_ns: (0, 0),
                token_batch_tp,
                logits_elem,
                logits_shards,
                diagnostics: None,
                counter_snapshot_dir,
                tensor_snapshot,
                counter_snapshot_tick: 0,
                tensor_snapshot_tick: 0,
            })
        }

        pub fn begin_diagnostics(&mut self) {
            let overlap_ranges = Some(self.overlap_evidence());
            let rank_agreement = match &self.ranks {
                Ranks::One(_) => None,
                Ranks::Tp(g) => Some(RankAgreement {
                    ranks: g.n_gpu(),
                    sampled_token_every: g.agreement_cadence(),
                    counter_audit_every_dispatch: g.counter_audit_enabled(),
                    prefill_completion_all_ranks: true,
                }),
            };
            self.diagnostics = Some(EngineDiagnostics {
                supported: true,
                complete: true,
                overflowed: false,
                scope: "warmup_and_measured",
                prefill_selections: Vec::new(),
                decode_selections: Vec::new(),
                rank_agreement,
                amd_overlap_ranges: overlap_ranges,
            });
        }

        pub fn finish_diagnostics(&mut self) -> EngineDiagnostics {
            self.diagnostics
                .take()
                .unwrap_or_else(EngineDiagnostics::unsupported)
        }

        pub fn decode_rungs(&self) -> &[u32] {
            &self.decode_rungs
        }

        /// Rank 0's budget. The ranks are symmetric — the same packet, the same shard shape and
        /// the same KV geometry on every one — so one rank's figure is the group's.
        pub fn kv_admission_budget(&self) -> Option<crate::sched::admission::KvBudget> {
            self.ranks.rank0().kv_admission()
        }

        pub fn overlap_evidence(&self) -> Vec<AmdOverlapRankEvidence> {
            self.ranks.overlap_evidence()
        }

        pub fn overlap_capability(&self) -> AmdOverlapCapability {
            derive_overlap_capability(&self.overlap_evidence())
        }

        pub(super) fn prefix_cache_enabled(&self) -> bool {
            self.prefix_cache
        }

        pub fn vmm_prefix_probe(&self) -> Option<crate::memory::vmm::PrefixProbe> {
            self.ranks.vmm_prefix_probe()
        }

        pub fn vmm_stats_handle(&self) -> Option<crate::memory::vmm::VmmStatsHandle> {
            self.ranks.vmm_stats_handle()
        }

        pub fn kv_row_bytes(&self) -> u64 {
            self.ranks.kv_row_bytes()
        }

        /// Sequence slots one decode dispatch advances. The mux sizes its slot
        /// table to this, so mux slot `i` IS engine slot `i`.
        pub fn batch(&self) -> usize {
            self.batch
        }

        pub fn stop_ids(&self) -> &Arc<Vec<u32>> {
            &self.stop_ids
        }

        pub fn max_ctx(&self) -> usize {
            self.max_ctx
        }

        /// Stage a mux-formed packed-prefill descriptor without dispatching it. Every span must
        /// name the same compiled program; the rank wrappers perform the full structural checks.
        pub fn stage_packed_prefill(
            &mut self,
            spans: &[PrefillSpan],
            parked: &[u32],
        ) -> Result<()> {
            let first = spans.first().ok_or_else(|| {
                RuntimeError::Device("packed prefill requires at least one span".into())
            })?;
            if spans.iter().any(|s| s.program != first.program) {
                return Err(RuntimeError::Device(
                    "packed prefill spans do not share one compiled program".into(),
                ));
            }
            let prog = first.program as usize;
            match &mut self.ranks {
                Ranks::One(e) => e.stage_packed_prefill(prog, spans, parked),
                Ranks::Tp(g) => g.stage_packed_prefill(prog, spans, parked),
            }
        }

        pub fn clear_packed_prefill(&mut self) {
            match &mut self.ranks {
                Ranks::One(e) => e.clear_packed_prefill(),
                Ranks::Tp(g) => g.clear_packed_prefill(),
            }
        }

        pub fn prefill_prog_t(&self, prog: usize) -> Option<u32> {
            match &self.ranks {
                Ranks::One(e) => e.prefill_prog_t(prog),
                Ranks::Tp(g) => g.prefill_prog_t(prog),
            }
        }

        /// §5.4's D-class span limit for `prog`. Under TP the ranks carry the same program, so
        /// the group's answer is the minimum -- a rank that refuses the program contributes 0
        /// and no span is admitted, which is the right answer for a collective step.
        pub fn packed_prefill_span_limit(&self, prog: usize) -> u32 {
            match &self.ranks {
                Ranks::One(e) => e.packed_prefill_span_limit(prog).unwrap_or(0),
                Ranks::Tp(g) => g.packed_prefill_span_limit(prog),
            }
        }

        /// Admit `prompt` into sequence slot `slot` and return its first
        /// generated token. Leaves `pos[slot]` at `prompt.len()`.
        ///
        /// One prefill occupies the WHOLE device — the prefill program is
        /// single-sequence and its dispatch is exclusive — so the other slots
        /// stall for its duration. That is the deliberate simplification versus
        /// the CUDA engine's chunked, interleaved prefill: a prompt's prefill is
        /// one tick, and it is why TTFT under load is bounded by the longest
        /// prompt in the batch rather than by a chunk.
        pub fn prefill(&mut self, slot: usize, prompt: &[u32]) -> Result<u32> {
            if let Some(diagnostics) = self.diagnostics.as_mut() {
                diagnostics.complete = false;
            }
            if self.ranks.shared_prefix_enabled() && !self.decode_only && prompt.len() > 1 {
                loop {
                    if let Some(token) = self.prefill_chunked_at_most(slot, prompt, u32::MAX)? {
                        if let Some(diagnostics) = self.diagnostics.as_mut() {
                            if !diagnostics.overflowed {
                                diagnostics.complete = true;
                            }
                        }
                        return Ok(token);
                    }
                }
            }
            if prompt.is_empty() {
                return Err(RuntimeError::Rejected("empty prompt".into()));
            }
            if prompt.len() >= self.max_ctx {
                return Err(RuntimeError::ContextLength(format!(
                    "prompt is {} tokens, max_ctx is {}",
                    prompt.len(),
                    self.max_ctx
                )));
            }
            self.check_slot(slot)?;
            // Hand the slot to a new sequence. Two things happen: under
            // `PLOW_VMM_KV` the outgoing sequence's physical blocks are dropped
            // and row 0 re-mapped (the whole point of a growable cache), and —
            // on EVERY backend, always — the slot's carried KDA recurrence is
            // cleared.
            //
            // THE TP ARM USED TO BE MISSING, and it was not a small omission:
            // K3 serves at TP8, so the clear never ran at all and every request
            // after the first on a slot inherited its predecessor's recurrent
            // state across 69 of 93 layers. `AmdEngine::begin_slot` carries the
            // argument for why an append-only KV cache needs no clear and a
            // recurrence does.
            crate::obs::ttft::timed(&crate::obs::ttft::PF_STATE_CLEAR, || {
                match &mut self.ranks {
                    Ranks::One(e) => e.begin_slot(slot),
                    Ranks::Tp(g) => g.begin_slot(slot),
                }
            })?;
            self.pos[slot] = 0;
            self.cached_rows[slot] = 0;
            self.live[slot] = true;
            let tok = if prompt.len() == 1 {
                // Nothing to consume: seed the single id and take one step,
                // which writes KV row 0 and samples the first token. This bypasses the prefix
                // planner, so invalidate the old prefix before that write.
                self.invalidate_prefix(slot);
                self.next_id[slot] = prompt[0];
                self.dispatch(slot)?
            } else if self.decode_only {
                // No bucket ladder to chunk over — walk the prompt through the
                // decode program one token at a time. Step `p` writes KV row
                // `p` and attends over `[0, p+1)`, so nothing is read that was
                // not written. This is what `runtime/tests/glm52_decode.c`
                // does; it is O(prompt) dispatches, hence a fallback.
                //
                // At batch > 1 every other slot still executes throwaway KV
                // work at its next row, but its recurrent state is parked and
                // its host position does not move — see `dispatch_all`.
                self.invalidate_prefix(slot);
                let mut last = 0;
                for id in prompt {
                    self.next_id[slot] = *id;
                    last = self.dispatch(slot)?;
                }
                last
            } else {
                self.adopt_prefix(slot, prompt)?;
                // Whole-prompt prefill always runs a chunk, so it cannot take an end resume.
                let (resume, arm) = self.plan_prefix(slot, prompt, false);
                self.cached_rows[slot] = resume;
                if resume == 0 {
                    self.invalidate_prefix(slot);
                }
                let t = match &mut self.ranks {
                    Ranks::One(e) => {
                        if resume > 0 || arm > 0 {
                            e.prefill_slot_cached(slot, prompt, resume, arm)?
                        } else {
                            e.prefill_slot(slot, prompt)?
                        }
                    }
                    // `prefill_slot` and not `prefill`: the latter fills slot 0
                    // on every rank, so at batch > 1 every request would land in
                    // one slot's cache and the others would decode over rows
                    // nobody wrote. At batch 1 the two are the same call.
                    Ranks::Tp(g) => {
                        // PREFIX CACHE. `resume > 0` skips the shared prefix outright: the KV
                        // rows are already this slot's (same tokens, same positions) and the
                        // recurrence is restored from the snapshot. `arm > 0` splits this
                        // prefill so the NEXT request on the slot can resume — it prefills the
                        // same tokens either way, so a miss costs only the snapshot copy.
                        if resume > 0 || arm > 0 {
                            tracing::debug!(
                                slot,
                                resume,
                                arm,
                                n = prompt.len(),
                                "amd: prefix cache"
                            );
                        }
                        let ids = if resume > 0 || arm > 0 {
                            g.prefill_slot_cached(slot, prompt, resume, arm)?
                        } else {
                            g.prefill_slot(slot, prompt)?
                        };
                        AmdTpGroup::agree(&ids)?
                    }
                };
                if self.prefix_cache {
                    // Invariant: the snapshot describes `cached_prompt[..snap_at]`. A hit leaves
                    // it valid (the new prompt agrees over that span); an arm replaces it;
                    // anything else makes it stale, so drop it.
                    self.cached_prompt[slot] = prompt.to_vec();
                    if arm > 0 || resume == 0 {
                        self.snap_at[slot] = arm;
                        self.end_tok[slot] = None;
                    }
                }
                self.pos[slot] = prompt.len() as u32;
                // The isolated prefill tail samples `in.ids[0]` from logits row 0.
                self.lp_row[slot] = 0;
                t
            };
            if let Some(diagnostics) = self.diagnostics.as_mut() {
                if !diagnostics.overflowed {
                    diagnostics.complete = true;
                }
            }
            Ok(tok)
        }

        /// Decide `(resume, arm)` for this slot's prefix cache.
        ///
        /// `resume` is a HIT: the slot's snapshot is at `snap_at`, and the incoming prompt agrees
        /// with the cached one over at least that span, so `[0, snap_at)` need not be prefilled
        /// at all. A miss arms the common prefix when useful, or a boundary below the new
        /// prompt's final row, so the next request can hit.
        ///
        /// Both are clamped to `len - 1`: a chunk with `clen == 0` would set the lm_head's
        /// `a_row0 = clen - 1` to `u32::MAX`, and an identical prompt must still produce a token.
        /// Cross-slot prefix reuse. A slot's snapshot only serves prompts seated on that slot,
        /// and admission seats on the lowest free slot, so under concurrency a shared prefix
        /// almost never meets its snapshot. When another slot holds a longer armed prefix of
        /// `prompt` than `slot` does, copy it in (KV rows + carried-state snapshot) and record it
        /// as `slot`'s own, so the plan below resumes from it. The seat does not move, so the
        /// decode rung is unchanged.
        fn adopt_prefix(&mut self, slot: usize, prompt: &[u32]) -> Result<()> {
            if !self.prefix_cache || !self.prefix_clone {
                return Ok(());
            }
            let cap = prompt.len().saturating_sub(1);
            let covered = |cached: &[u32], snap: u32, end: bool| {
                let lcp = common_prefix_len(cached, prompt);
                snap > 0
                    && (snap as usize <= lcp.min(cap)
                        || (end && snap as usize == prompt.len() && lcp >= prompt.len()))
            };
            let own = if self.ranks.has_snapshot(slot)
                && covered(
                    &self.cached_prompt[slot],
                    self.snap_at[slot],
                    self.end_tok[slot].is_some(),
                ) {
                self.snap_at[slot]
            } else {
                0
            };
            let Some(donor) = (0..self.batch)
                .filter(|&d| {
                    d != slot
                        && self.snap_at[d] > own
                        && self.pf[d].is_none()
                        && covered(
                            &self.cached_prompt[d],
                            self.snap_at[d],
                            self.end_tok[d].is_some(),
                        )
                        && self.ranks.has_snapshot(d)
                })
                .max_by_key(|&d| self.snap_at[d])
            else {
                return Ok(());
            };
            let snap = self.snap_at[donor];
            if self.ranks.clone_prefix(donor, slot)? {
                tracing::debug!(donor, slot, snap, "amd: prefix adopted from another slot");
                self.cached_prompt[slot] = self.cached_prompt[donor][..snap as usize].to_vec();
                self.snap_at[slot] = snap;
                self.end_tok[slot] = self.end_tok[donor];
                let src = std::mem::take(&mut self.end_logits[donor]);
                self.end_logits[slot].clone_from(&src);
                self.end_logits[donor] = src;
            }
            Ok(())
        }

        /// `end_resume`: the caller can complete a prompt without running a chunk (see
        /// `end_tok`), so an end-armed snapshot may serve the identical prompt.
        fn plan_prefix(&self, slot: usize, prompt: &[u32], end_resume: bool) -> (u32, u32) {
            if !self.prefix_cache {
                return (0, 0);
            }
            let armed = match &self.ranks {
                Ranks::One(e) => e.has_snapshot(slot),
                Ranks::Tp(g) => g.has_snapshot(slot),
            };
            prefix_plan(
                &self.cached_prompt[slot],
                self.snap_at[slot],
                armed,
                prompt,
                crate::config::RuntimeConfig::get().prefix_arm_end,
                end_resume && self.end_tok[slot].is_some(),
                self.prefix_align,
            )
        }

        pub fn cached_rows(&self, slot: usize) -> usize {
            self.cached_rows.get(slot).copied().unwrap_or(0) as usize
        }

        /// `slot`'s most recent full-vocab logits row, read back from rank 0 (every rank holds
        /// the same replicated row behind its device argmax; `in.ids` and `act.logits` are both
        /// slot-indexed), or concatenated over the ranks' vocab slices under a sharded head.
        /// `false` when the packet keeps no such row (see `logits_elem`).
        pub fn host_sampling(&self) -> bool {
            self.logits_elem.is_some()
        }

        pub fn logits_row(&self, slot: usize, out: &mut Vec<f32>) -> bool {
            let Some(elem) = self.logits_elem else {
                return false;
            };
            let Some(total) = self.ranks.rank0().tensor_bytes("act.logits") else {
                return false;
            };
            let shard = total as usize / self.batch;
            let row = shard * self.logits_shards;
            let Some(&at) = self.lp_row.get(slot) else {
                return false;
            };
            let mut bytes;
            if at == END_LOGITS_ROW {
                bytes = self.end_logits[slot].clone();
            } else {
                if at >= self.batch || shard == 0 || shard % elem != 0 {
                    return false;
                }
                bytes = vec![0u8; row];
                if let Err(err) = self.ranks.read_logits_row(at, shard, &mut bytes) {
                    tracing::warn!(error = %err, slot, "amd: logits row readback failed");
                    return false;
                }
            }
            if bytes.len() != row || row % elem != 0 {
                return false;
            }
            out.clear();
            out.reserve(row / elem);
            if elem == 2 {
                out.extend(
                    bytes
                        .chunks_exact(2)
                        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)),
                );
            } else {
                out.extend(
                    bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                );
            }
            true
        }

        /// A miss is about to overwrite this slot's KV from row zero. Make the old snapshot
        /// ineligible before the first write so cancellation or a device error cannot later pair
        /// old recurrent state with the newly overwritten KV rows.
        fn invalidate_prefix(&mut self, slot: usize) {
            self.end_tok[slot] = None;
            invalidate_prefix_metadata(
                self.prefix_cache,
                &mut self.cached_prompt,
                &mut self.snap_at,
                slot,
            );
        }

        /// Advance slot `slot`'s prefill by ONE CHUNK. `Ok(None)` means more chunks remain.
        ///
        /// This is what makes prefill yieldable. `AmdServe::prefill` runs a whole prompt in one
        /// call, so a 2-chunk prompt held the device for both chunks and every other slot's
        /// decode waited. Here the mux gets control back after each chunk.
        ///
        /// What makes it SAFE is the per-row parked mask. A decode dispatch between two chunks
        /// still advances all B rows, and for the mid-prefill slot two things must not happen:
        /// its recurrence must not move (it would destroy the prefix just built) and its KV must
        /// not be clobbered. The first is the mask — the slot is `live == false`, so
        /// `dispatch_all` publishes `parked = 1` for it. The second is `frontier`: the row is fed
        /// `pos = frontier`, the row the NEXT chunk overwrites anyway, which is exactly the
        /// "live slot not in `advance`" case `dispatch_all` already documents as sound.
        ///
        /// Falls back to the whole-prompt path for the shapes that have no chunk ladder to walk:
        /// `decode_only` or a 1-token prompt. Prefix-cache split points remain chunk boundaries.
        pub fn prefill_chunked(&mut self, slot: usize, prompt: &[u32]) -> Result<Option<u32>> {
            self.prefill_chunked_at_most(slot, prompt, u32::MAX)
        }

        fn prepare_prefill_cursor(
            &mut self,
            slot: usize,
            prompt: &[u32],
            tick_max_bucket: u32,
        ) -> Result<()> {
            self.check_slot(slot)?;
            if self.pf[slot].is_none() {
                if prompt.is_empty() {
                    return Err(RuntimeError::Rejected("empty prompt".into()));
                }
                if prompt.len() >= self.max_ctx {
                    return Err(RuntimeError::ContextLength(format!(
                        "prompt is {} tokens, max_ctx is {}",
                        prompt.len(),
                        self.max_ctx
                    )));
                }
                let dirty_until = self.pos[slot];
                let t_clear = std::time::Instant::now();
                crate::obs::ttft::timed(&crate::obs::ttft::PF_STATE_CLEAR, || {
                    match &mut self.ranks {
                        Ranks::One(e) => e.begin_slot(slot),
                        Ranks::Tp(g) => g.begin_slot(slot),
                    }
                })?;
                let clear_ns = t_clear.elapsed().as_nanos() as u64;
                let n = prompt.len() as u32;
                // CHUNKING AND THE PREFIX CACHE COMPOSE. The cache decides WHICH span still has
                // to be prefilled; chunking decides how that span is broken into ticks. Building
                // the cursor from the cached plan is all it takes — they were alternatives only
                // because the first cut of this function bailed out when the cache was on.
                let shared = self.ranks.shared_prefix_enabled();
                let t_attach = std::time::Instant::now();
                let (resume, arm) = if shared {
                    (self.ranks.attach_shared_prefix(slot, prompt)?, 0)
                } else {
                    self.adopt_prefix(slot, prompt)?;
                    // A token-batch member must take rows, so that route keeps end resumes off.
                    let end_resume = self.token_batch_rows(1, 0, 1).is_none();
                    self.plan_prefix(slot, prompt, end_resume)
                };
                self.cursor_split_ns = (clear_ns, t_attach.elapsed().as_nanos() as u64);
                if shared {
                    // A later planning error must retire at a private row, not inside the attached prefix.
                    self.pos[slot] = resume;
                    self.live[slot] = false;
                }
                self.cached_rows[slot] = resume;
                if resume == 0 {
                    self.invalidate_prefix(slot);
                }
                // A CPU head's rows are resident like a cache hit's, and are
                // consumed exactly once. Taken only when it beats what the
                // prefix cache found, so the two never fight over the resume
                // point; `begin_slot` above has already cleared the slot, which
                // is why the head is transferred AFTER that call, not before.
                let head = std::mem::take(&mut self.head_rows[slot]).min(n.saturating_sub(1));
                let head_wins = head > 0 && head >= resume;
                let resume = resume.max(head);
                let max_bucket = self.prefill_chunk_rows.min(tick_max_bucket);
                if resume > 0 && !shared && !head_wins {
                    self.ranks.restore_carried_since(slot, dirty_until)?;
                }
                // With bodies armed, a middle chunk must fit its bucket's body to ride it.
                let (g, tb) = (&self.ranks, self.token_batch_tp.as_ref());
                let plan = |from: u32, to: u32| {
                    cap_chunks_to_bodies(
                        from,
                        to,
                        |a, b| g.plan_span_at_most(a, b, max_bucket),
                        |prog| g.rank0().prog_t(prog),
                        |bucket, c0| match (g, tb) {
                            (Ranks::Tp(group), Some(tb)) => tb.span_capacity_at(bucket, |prog| {
                                group.packed_span_admissible(prog, c0)
                            }),
                            _ => None,
                        },
                    )
                };
                let (steps, snap_after) = {
                    if resume == n {
                        // An end resume: no rows left, `prefill_chunk_rows` completes it with the
                        // kept first token.
                        (Vec::new(), None)
                    } else if resume > 0 {
                        (plan(resume, n)?, None)
                    } else if arm > 0 {
                        let head = plan(0, arm)?;
                        // An end arm (`PLOW_PREFIX_ARM_END`) snapshots after the last chunk.
                        let tail = if arm < n { plan(arm, n)? } else { Vec::new() };
                        let cut = head.len();
                        let mut all = head;
                        all.extend(tail);
                        (all, cut.checked_sub(1))
                    } else {
                        (plan(0, n)?, None)
                    }
                };
                self.pos[slot] = 0;
                // NOT live until the last chunk lands: `live` is what the mask keys on, and a
                // half-prefilled slot must stay parked.
                self.live[slot] = false;
                self.pf[slot] = Some(PfCursor {
                    steps,
                    next: 0,
                    frontier: resume,
                    snap_after,
                    resume,
                    arm,
                });
            }
            Ok(())
        }

        /// Advance one chunk, selecting only compiled packet rungs within this tick's budget.
        pub fn prefill_chunked_at_most(
            &mut self,
            slot: usize,
            prompt: &[u32],
            tick_max_bucket: u32,
        ) -> Result<Option<u32>> {
            self.prefill_chunk_rows(slot, prompt, tick_max_bucket, None)
                .map(|(t, _)| t)
        }

        /// The prefill rungs as `(rows, sparse)`, ascending.
        pub fn prefill_ladder(&self) -> Vec<(u32, bool)> {
            let e = self.ranks.rank0();
            e.prefill_rungs()
                .map(|(prog, rows)| (rows, e.prefill_prog_sparse(prog)))
                .collect()
        }

        /// [`Self::prefill_chunked_at_most`], and with `rows` the chunk that runs is at most
        /// that many rows: the pending chunk is re-planned as `[c0, c0 + rows)` and the rest,
        /// each through `plan_span_at_most`, so the shrunk chunk is its own span's tail and a
        /// dense one at deep prior moves to the sparse bucket at its real row count.
        pub fn prefill_chunk_rows(
            &mut self,
            slot: usize,
            prompt: &[u32],
            tick_max_bucket: u32,
            rows: Option<u32>,
        ) -> Result<(Option<u32>, Option<crate::sched::slo::Ran>)> {
            let chunked = (self.chunk_prefill || self.ranks.shared_prefix_enabled())
                && !self.decode_only
                && prompt.len() > 1;
            if !chunked {
                return self.prefill(slot, prompt).map(|t| (Some(t), None));
            }
            let tick_log = crate::obs::tick::on();
            let t_all = std::time::Instant::now();
            self.prepare_prefill_cursor(slot, prompt, tick_max_bucket)?;
            let cursor_ns = t_all.elapsed().as_nanos() as u64;
            if self.pf[slot]
                .as_ref()
                .is_some_and(|cur| cur.steps.is_empty())
            {
                return self
                    .finish_end_resume(slot, prompt)
                    .map(|t| (Some(t), None));
            }
            let g = &mut self.ranks;
            let max_bucket = self.prefill_chunk_rows.min(tick_max_bucket);
            let pending = {
                let cur = self.pf[slot].as_ref().expect("just built");
                cur.steps[cur.next]
            };
            if pending.clen > max_bucket {
                let split =
                    g.plan_span_at_most(pending.c0, pending.c0 + pending.clen, max_bucket)?;
                let cur = self.pf[slot].as_mut().expect("just built");
                split_pending_prefill(cur, split);
            }
            if let Some(n) = rows {
                let cur = self.pf[slot].as_mut().expect("just built");
                shrink_pending_prefill(cur, n, |a, b| g.plan_span_at_most(a, b, max_bucket))?;
            }
            let cur = self.pf[slot].as_mut().expect("just built");
            let step = cur.steps[cur.next];
            if let Some(diagnostics) = self.diagnostics.as_mut() {
                diagnostics.push_prefill(PrefillSelection {
                    slot,
                    row_start: step.c0,
                    rows: step.clen,
                    bucket: g.rank0().prog_t(step.prog),
                });
            }
            tracing::debug!(
                slot,
                c0 = step.c0,
                clen = step.clen,
                chunk = cur.next,
                frontier = cur.frontier,
                "pf chunk"
            );
            // Rebase for this chunk and hand the base back before returning: the decode that runs
            // later in this same tick refuses a non-zero base.
            let t = std::time::Instant::now();
            g.kv_rebase_all(slot)?;
            let rebase_ns = t.elapsed().as_nanos() as u64;
            let t = std::time::Instant::now();
            let next = cur.steps.get(cur.next + 1).copied();
            // The cursor moves only on success, so a re-run rewrites the same rows.
            let mut r = g.prefill_chunk(prompt, step, next);
            for retry in 1..=COLLECTIVE_BAIL_RETRIES {
                let Err(err @ RuntimeError::CollectiveBail(_)) = &r else {
                    break;
                };
                tracing::warn!(slot, c0 = step.c0, error = %err, retry, "amd: prefill collective missed its deadline; re-running the chunk");
                r = g.prefill_chunk(prompt, step, next);
            }
            let chunk_ns = t.elapsed().as_nanos() as u64;
            let t = std::time::Instant::now();
            let restore = g.kv_rebase_all(0);
            r?;
            restore?;
            let restore_ns = t.elapsed().as_nanos() as u64;
            // Snapshot at the arm point, which is a CHUNK BOUNDARY of the head plan — so the
            // recurrence is exactly at `arm` when this fires.
            let t = std::time::Instant::now();
            if cur.snap_after == Some(cur.next) {
                g.snapshot_carried(slot, step.c0 + step.clen)?;
            }
            let snap_ns = t.elapsed().as_nanos() as u64;
            cur.next += 1;
            cur.frontier = step.c0 + step.clen;
            if tick_log {
                crate::obs::tick::take_publish_fill();
            }
            let t_publish = std::time::Instant::now();
            // Publishing is a cache-side favour to LATER requests; this prompt's KV is already
            // correct. A snapshot OOM after eviction, a radix hash collision or a rejected
            // boundary must not fail the request — the CUDA route warns and continues the same
            // way. Only a fatal device error still propagates.
            let defer = crate::config::RuntimeConfig::get().amd.publish_defer;
            if let Err(err) = g.publish_shared_prefix(slot, prompt, cur.frontier, defer) {
                if err.is_fatal() {
                    return Err(err);
                }
                tracing::warn!(slot, frontier = cur.frontier, error = %err, "amd: shared prefix publish skipped");
            }
            let publish_ns = t_publish.elapsed().as_nanos() as u64;
            let last = cur.next >= cur.steps.len();
            if tick_log {
                let ms = |ns: u64| ns as f64 / 1e6;
                let split = std::mem::take(&mut self.cursor_split_ns);
                eprintln!(
                    "PFCHUNK slot={slot} c0={} clen={} bucket={} last={last} total={:.3} cursor={:.3} rebase={:.3} chunk={:.3} restore={:.3} snap={:.3} publish={:.3} publish_fill={:.3} resume={} sparse={} clear={:.3} attach={:.3}",
                    step.c0,
                    step.clen,
                    g.rank0().prog_t(step.prog),
                    ms(t_all.elapsed().as_nanos() as u64),
                    ms(cursor_ns),
                    ms(rebase_ns),
                    ms(chunk_ns),
                    ms(restore_ns),
                    ms(snap_ns),
                    ms(publish_ns),
                    ms(crate::obs::tick::take_publish_fill()),
                    cur.resume,
                    g.rank0().prefill_prog_sparse(step.prog) as u8,
                    ms(split.0),
                    ms(split.1),
                );
            }
            let ran = Some(crate::sched::slo::Ran {
                bucket: g.rank0().prog_t(step.prog),
                c0: step.c0,
                clen: step.clen,
            });
            if !last {
                return Ok((None, ran));
            }
            let tok = g.read_prefill_token()?;
            self.finish_packed_prompt(slot, prompt, tok, 0)?;
            Ok((Some(tok), ran))
        }

        /// A prompt's last chunk landed with first token `tok`, sampled from logits row `row`
        /// (0 for an isolated chunk, the span index in a span-sampling pack): make the slot live
        /// and do the prefix-cache bookkeeping.
        fn finish_packed_prompt(
            &mut self,
            slot: usize,
            prompt: &[u32],
            tok: u32,
            row: usize,
        ) -> Result<()> {
            let cur = self.pf[slot]
                .take()
                .expect("a finishing prompt has a cursor");
            self.lp_row[slot] = row;
            tracing::debug!(slot, tok, n = prompt.len(), row, "pf complete");
            let n = prompt.len() as u32;
            let (resume, arm) = (cur.resume, cur.arm);
            self.pos[slot] = n;
            self.live[slot] = true;
            if self.prefix_cache {
                // Same invariant as the whole-prompt path: the snapshot describes
                // `cached_prompt[..snap_at]`, so a hit keeps it, an arm replaces it, and anything
                // else makes it stale.
                self.cached_prompt[slot].clear();
                self.cached_prompt[slot].extend_from_slice(prompt);
                if arm > 0 || resume == 0 {
                    self.snap_at[slot] = arm;
                    self.end_tok[slot] = None;
                }
                if arm == n {
                    self.keep_end_token(slot, tok, row)?;
                }
            }
            Ok(())
        }

        pub fn mixed_step_rows(&self, decode_rows: usize, prefill_rows: usize) -> Option<u32> {
            if !self.chunk_prefill || self.decode_only || self.prefix_cache {
                return None;
            }
            match &self.ranks {
                Ranks::One(e) => e.mixed_step_rows(decode_rows, prefill_rows),
                Ranks::Tp(_) => None,
            }
        }

        /// Keep `tok` and the logits row behind it with `slot`'s end-arm snapshot.
        fn keep_end_token(&mut self, slot: usize, tok: u32, logits_row: usize) -> Result<()> {
            self.end_tok[slot] = Some(tok);
            let row = &mut self.end_logits[slot];
            row.clear();
            if self.logits_elem.is_none() {
                return Ok(());
            }
            let Some(total) = self.ranks.rank0().tensor_bytes("act.logits") else {
                return Ok(());
            };
            let shard = total as usize / self.batch;
            row.resize(shard * self.logits_shards, 0);
            // The prefill tail wrote this prompt's logits at `logits_row` (`lp_row`).
            self.ranks.read_logits_row(logits_row, shard, row)
        }

        /// Complete an end resume: the KV rows and the restored recurrence already hold the
        /// whole prompt, so the first token is the one the arming prefill sampled.
        fn finish_end_resume(&mut self, slot: usize, prompt: &[u32]) -> Result<u32> {
            let tok = self.end_tok[slot].ok_or_else(|| {
                RuntimeError::Device(format!("slot {slot}: end resume without a kept token"))
            })?;
            self.pf[slot] = None;
            self.pos[slot] = prompt.len() as u32;
            self.live[slot] = true;
            self.lp_row[slot] = if self.end_logits[slot].is_empty() {
                usize::MAX
            } else {
                END_LOGITS_ROW
            };
            self.cached_prompt[slot].clear();
            self.cached_prompt[slot].extend_from_slice(prompt);
            tracing::debug!(slot, tok, n = prompt.len(), "pf end resume");
            Ok(tok)
        }

        pub fn prepare_prefill_slot(
            &mut self,
            slot: usize,
            prompt: &[u32],
            max_rows: u32,
        ) -> Result<()> {
            let chunked = (self.chunk_prefill || self.ranks.shared_prefix_enabled())
                && !self.decode_only
                && prompt.len() > 1;
            if !chunked || self.live.get(slot) != Some(&false) {
                return Ok(());
            }
            self.prepare_prefill_cursor(slot, prompt, max_rows)
        }

        pub fn prepare_packed_prefill_slot(
            &mut self,
            slot: usize,
            prompt: &[u32],
            max_rows: u32,
        ) -> Result<()> {
            // A token-batch body packs whole chunks of any width it can hold, so the route
            // being armed is the third way a pack can form.
            if prompt.len() <= 1
                || (self.mixed_step_rows(1, 1).is_none()
                    && self.token_batch_rows(1, 0, 1).is_none()
                    && !self.packed_prefill_reachable(max_rows)
                    && !self.packed_prompt_reachable(prompt.len() as u32, max_rows))
            {
                return Ok(());
            }
            self.check_slot(slot)?;
            if self.live[slot] {
                return Err(RuntimeError::Rejected(
                    "packed prefill cannot initialize a live decode slot".into(),
                ));
            }
            self.prepare_prefill_cursor(slot, prompt, max_rows)?;
            // Seeding the cursor and peeling the terminal row are two different features, and
            // only the second one needs fusion.
            //
            // Co-packing can only consider a slot that ALREADY has a cursor, and the sole other
            // thing that creates one is the isolated prefill path — which the mux skips on any
            // tick where a pack ran. So without up-front seeding a burst of N fresh requests
            // bootstraps to a two-member pack and stops: slots 3..N never get an isolated tick
            // in which to acquire a cursor. Gating this on `mixed_step_rows` capped every pack
            // at two members whenever fusion was off, which is the default.
            //
            // The terminal split stays gated, because it exists only to hand the last row to
            // `finish_prefill_batch`. With fusion off `terminal_prefill_ready` is false, so a
            // peeled 1-row chunk would just be an extra isolated launch per request.
            if self.mixed_step_rows(1, 1).is_some() {
                split_terminal_prefill(self.pf[slot].as_mut().expect("prepared cursor"));
            }
            Ok(())
        }

        pub fn terminal_prefill_ready(&self, slot: usize, prompt: &[u32]) -> bool {
            self.mixed_step_rows(1, 1).is_some()
                && self.live.get(slot) == Some(&false)
                && prompt.len() < self.max_ctx
                && self
                    .pf
                    .get(slot)
                    .and_then(Option::as_ref)
                    .is_some_and(|cur| terminal_prefill_cursor(cur, prompt.len()))
        }

        pub fn finish_prefill_batch(
            &mut self,
            feeds: &[(usize, u32)],
            members: &[(usize, &[u32])],
        ) -> Result<Vec<(usize, u32)>> {
            if members.is_empty() || self.mixed_step_rows(1, 1).is_none() {
                return Err(RuntimeError::Rejected(
                    "batched prefill completion unavailable".into(),
                ));
            }
            for (index, &(slot, _)) in feeds.iter().enumerate() {
                self.check_slot(slot)?;
                if !self.live[slot]
                    || self.pf[slot].is_some()
                    || self.pos[slot] as usize >= self.max_ctx
                    || feeds[..index].iter().any(|&(prior, _)| prior == slot)
                {
                    return Err(RuntimeError::Rejected(format!(
                        "invalid prefill completion decode slot {slot}"
                    )));
                }
            }
            for (index, &(slot, prompt)) in members.iter().enumerate() {
                if !self.terminal_prefill_ready(slot, prompt)
                    || feeds.iter().any(|&(prior, _)| prior == slot)
                    || members[..index].iter().any(|&(prior, _)| prior == slot)
                {
                    return Err(RuntimeError::Rejected(format!(
                        "invalid terminal prefill slot {slot}"
                    )));
                }
            }
            let mut all = Vec::with_capacity(feeds.len() + members.len());
            all.extend_from_slice(feeds);
            all.extend(
                members
                    .iter()
                    .map(|&(slot, prompt)| (slot, prompt[prompt.len() - 1])),
            );
            // Pending cursors stage their frontier as the decode position. Commit
            // their transition to live only after the sampled rows are available.
            let output = self.step_batch(&all)?;
            for &(slot, prompt) in members {
                self.pf[slot] = None;
                self.pos[slot] = prompt.len() as u32;
                self.live[slot] = true;
            }
            Ok(output)
        }

        pub fn mixed_prefill_rows(&self, slot: usize, prompt: &[u32], max_rows: u32) -> u32 {
            if slot >= self.batch || self.live[slot] || prompt.len() >= self.max_ctx {
                return 0;
            }
            let cap = max_rows.min(self.prefill_chunk_rows);
            match &self.pf[slot] {
                Some(cur) => mixed_cursor_rows(cur, prompt.len() as u32, cap),
                None => (prompt.len().saturating_sub(1) as u32).min(cap),
            }
        }

        pub fn mixed_prefill_fits(&self, slot: usize, prefill_capacity: u32) -> bool {
            self.pf.get(slot).is_some_and(|cursor| {
                // A shorter preceding chunk can increase the final span's parked suffix.
                // Reserve the full mixed prefill capacity before touching any cursor.
                let engine = self.ranks.rank0();
                let (frontier, pending_rows, bucket) = if let Some(cursor) = cursor {
                    let Some(step) = cursor.steps.get(cursor.next) else {
                        return false;
                    };
                    (cursor.frontier, step.clen, engine.prog_t(step.prog))
                } else {
                    let bucket = (0..engine.n_programs())
                        .filter_map(|prog| engine.prefill_prog_t(prog))
                        .filter(|&rows| rows <= self.prefill_chunk_rows)
                        .max()
                        .unwrap_or(0);
                    (0, bucket, bucket)
                };
                bucket > 0
                    && mixed_prefill_continuation_fits(
                        frontier,
                        prefill_capacity,
                        pending_rows,
                        bucket,
                        self.max_ctx,
                    )
            })
        }

        pub fn mixed_step(
            &mut self,
            rows: u32,
            feeds: &[(usize, u32)],
            members: &[(usize, &[u32], u32)],
            output: &mut [u32],
        ) -> Result<()> {
            use plow_asset::mixed_step::{DecodeRequest, PrefillRequest};
            if !self.chunk_prefill
                || self.decode_only
                || self.prefix_cache
                || !matches!(self.ranks, Ranks::One(_))
                || feeds.is_empty()
                || members.is_empty()
                || output.len() != feeds.len()
                || self.mixed_step_rows(
                    feeds.len(),
                    rows.saturating_sub(feeds.len() as u32) as usize,
                ) != Some(rows)
            {
                return Err(RuntimeError::Rejected("invalid AMD mixed step".into()));
            }
            for (index, &(slot, _)) in feeds.iter().enumerate() {
                self.check_slot(slot)?;
                if !self.live[slot]
                    || self.pf[slot].is_some()
                    || self.pos[slot] as usize >= self.max_ctx
                    || feeds[..index].iter().any(|&(prior, _)| prior == slot)
                {
                    return Err(RuntimeError::Rejected(format!(
                        "invalid mixed decode slot {slot}"
                    )));
                }
            }
            let mut admitted = feeds.len() as u32;
            for (index, &(slot, prompt, take)) in members.iter().enumerate() {
                self.check_slot(slot)?;
                if take == 0
                    || !self.mixed_prefill_fits(slot, rows.saturating_sub(feeds.len() as u32))
                    || take > self.mixed_prefill_rows(slot, prompt, u32::MAX)
                    || feeds.iter().any(|&(prior, _)| prior == slot)
                    || members[..index].iter().any(|&(prior, _, _)| prior == slot)
                {
                    return Err(RuntimeError::Rejected(format!(
                        "invalid mixed prefill slot {slot}"
                    )));
                }
                admitted = admitted
                    .checked_add(take)
                    .ok_or_else(|| RuntimeError::Rejected("mixed row count overflow".into()))?;
            }
            if admitted > rows {
                return Err(RuntimeError::Rejected(
                    "mixed rows exceed packet capacity".into(),
                ));
            }
            // Cursor setup may choose a shorter first chunk than admission estimated.
            // Retain the unused capacity as padding rather than crossing a planned boundary.
            let mut completed = Vec::with_capacity(members.len());
            for &(slot, prompt, take) in members {
                self.prepare_prefill_cursor(slot, prompt, self.prefill_chunk_rows)?;
                let take = self.mixed_prefill_rows(slot, prompt, take);
                if take == 0 {
                    return Err(RuntimeError::Rejected(format!(
                        "mixed prefill slot {slot} reached a boundary"
                    )));
                }
                completed.push((slot, take));
            }
            for slot in 0..self.batch {
                self.pos_stage[slot] = self.pf[slot]
                    .as_ref()
                    .map_or(self.pos[slot], |cursor| cursor.frontier);
            }
            let decode: Vec<_> = feeds
                .iter()
                .map(|&(slot, token)| DecodeRequest {
                    slot: slot as u32,
                    state_slot: slot as u32,
                    token,
                })
                .collect();
            let prefill: Vec<_> = members
                .iter()
                .zip(&completed)
                .map(|(&(slot, prompt, _), &(_, take))| {
                    let start = self.pos_stage[slot];
                    PrefillRequest {
                        slot: slot as u32,
                        state_slot: slot as u32,
                        start,
                        tokens: &prompt[start as usize..(start + take) as usize],
                        prompt_len: prompt.len() as u32,
                    }
                })
                .collect();
            let Ranks::One(e) = &mut self.ranks else {
                unreachable!()
            };
            e.mixed_step(rows, &decode, &prefill, &mut self.pos_stage, output)?;
            for &(slot, _) in feeds {
                self.pos[slot] = self.pos_stage[slot];
            }
            for (slot, take) in completed {
                commit_mixed_prefill(self.pf[slot].as_mut().expect("staged mixed cursor"), take);
            }
            Ok(())
        }

        pub fn token_batch_rows(
            &self,
            sample_rows: usize,
            decode_rows: usize,
            prefill_rows: usize,
        ) -> Option<u32> {
            if !self.chunk_prefill || self.decode_only {
                return None;
            }
            match &self.ranks {
                Ranks::One(e) => e.token_batch_rows(sample_rows, decode_rows, prefill_rows),
                Ranks::Tp(_) => self
                    .token_batch_tp
                    .as_ref()
                    .and_then(|tb| tb.rows_for(sample_rows, prefill_rows)),
            }
        }

        pub fn token_batch_prefill_capacity(&self, rows: u32, decode_rows: usize) -> u32 {
            match &self.ranks {
                Ranks::One(_) => rows.saturating_sub(decode_rows as u32),
                Ranks::Tp(_) => self
                    .token_batch_tp
                    .as_ref()
                    .map_or(0, |tb| rows.saturating_sub(tb.band)),
            }
        }

        pub fn token_batch_prefill_rows(&self, slot: usize, prompt: &[u32], max_rows: u32) -> u32 {
            if slot >= self.batch || self.live[slot] || prompt.len() > self.max_ctx {
                return 0;
            }
            let cap = max_rows.min(self.prefill_chunk_rows);
            let rows = match &self.pf[slot] {
                Some(cur) => token_batch_cursor_rows(cur, prompt.len() as u32, cap),
                None => (prompt.len() as u32).min(cap),
            };
            // A member's whole planned chunk must fit some body admissible at its frontier: a
            // sparse (DSA) body needs the span to start 2048 keys deep, so a request's first
            // 8192-row chunk rides no body (it runs isolated; a shorter first chunk may ride a
            // dense body). Never cut to fit — the mux takes whole chunks.
            match (&self.ranks, &self.token_batch_tp) {
                (Ranks::Tp(g), Some(tb)) => {
                    let (frontier, planned) =
                        (self.token_batch_frontier(slot), self.planned_sparse(slot));
                    let widest = tb.admissible_capacity(|prog| {
                        body_respects_plan(
                            prog,
                            planned,
                            |p| g.rank(0).prefill_prog_sparse(p),
                            |p| g.packed_span_admissible(p, frontier),
                        )
                    });
                    if rows <= widest {
                        rows
                    } else {
                        0
                    }
                }
                _ => rows,
            }
        }

        /// Whether `slot`'s next planned chunk runs a sparse (DSA) prefill program; `None`
        /// before its cursor exists.
        fn planned_sparse(&self, slot: usize) -> Option<bool> {
            let cur = self.pf.get(slot)?.as_ref()?;
            let step = cur.steps.get(cur.next)?;
            Some(self.ranks.rank0().prefill_prog_sparse(step.prog))
        }

        /// Whether `slot`'s next planned chunk may ride the `rows`-row body
        /// ([`body_respects_plan`]).
        pub fn token_batch_member_fits_body(&self, slot: usize, rows: u32) -> bool {
            match (&self.ranks, &self.token_batch_tp) {
                (Ranks::Tp(g), Some(tb)) => tb.body_of_width(rows).is_some_and(|prog| {
                    body_respects_plan(
                        prog,
                        self.planned_sparse(slot),
                        |p| g.rank(0).prefill_prog_sparse(p),
                        |p| g.packed_span_admissible(p, self.token_batch_frontier(slot)),
                    )
                }),
                _ => true,
            }
        }

        /// The position a body span for `slot` would start at: its cursor's frontier, else 0.
        fn token_batch_frontier(&self, slot: usize) -> u32 {
            self.pf
                .get(slot)
                .and_then(Option::as_ref)
                .map_or(0, |cur| cur.frontier)
        }

        pub fn token_batch_prefill_fits(&self, slot: usize, prefill_capacity: u32) -> bool {
            self.pf.get(slot).is_some_and(|cursor| {
                cursor.as_ref().is_some_and(|cursor| {
                    cursor.steps.get(cursor.next).is_some_and(|step| {
                        step.c0 == cursor.frontier
                            && token_batch_prefill_continuation_fits(
                                cursor.frontier,
                                step.clen,
                                prefill_capacity,
                                self.max_ctx,
                            )
                    })
                })
            }) && match (&self.ranks, &self.token_batch_tp) {
                (Ranks::Tp(g), Some(tb)) => {
                    tb.body_for_capacity(prefill_capacity).is_some_and(|prog| {
                        body_respects_plan(
                            prog,
                            self.planned_sparse(slot),
                            |p| g.rank(0).prefill_prog_sparse(p),
                            |p| g.packed_span_admissible(p, self.token_batch_frontier(slot)),
                        )
                    })
                }
                _ => true,
            }
        }

        /// One unified token-batch step.
        ///
        /// `output` receives `(slot, id)` per sampled row: the decode feeds first, then the
        /// members whose prompt completed here. Delivery is by logical request, never by row
        /// number: packed rows, physical slots and compact output rows are three different
        /// numberings. The requests are the backend-neutral `token_batch::Request` the CUDA
        /// route plans from, carrying this slot's generation.
        pub fn token_batch_step(
            &mut self,
            rows: u32,
            feeds: &[(usize, u32)],
            members: &[(usize, &[u32], u32)],
            output: &mut Vec<(u32, u32)>,
        ) -> Result<()> {
            use plow_asset::token_batch::{Phase, Request, Selection};
            if !self.chunk_prefill
                || self.decode_only
                || (matches!(self.ranks, Ranks::Tp(_)) && self.token_batch_tp.is_none())
                || members.is_empty()
            {
                return Err(RuntimeError::Rejected("invalid AMD token batch".into()));
            }
            for (index, &(slot, _)) in feeds.iter().enumerate() {
                self.check_slot(slot)?;
                if !self.live[slot]
                    || self.pf[slot].is_some()
                    || self.pos[slot] as usize >= self.max_ctx
                    || feeds[..index].iter().any(|&(prior, _)| prior == slot)
                {
                    return Err(RuntimeError::Rejected(format!(
                        "invalid token-batch decode slot {slot}"
                    )));
                }
            }
            for (index, &(slot, prompt, take)) in members.iter().enumerate() {
                self.check_slot(slot)?;
                if take == 0
                    || !self.token_batch_prefill_fits(slot, rows.saturating_sub(feeds.len() as u32))
                    || take > self.token_batch_prefill_rows(slot, prompt, u32::MAX)
                    || feeds.iter().any(|&(prior, _)| prior == slot)
                    || members[..index].iter().any(|&(prior, _, _)| prior == slot)
                {
                    return Err(RuntimeError::Rejected(format!(
                        "invalid token-batch prefill slot {slot}"
                    )));
                }
            }
            // Cursor setup may choose a shorter first chunk than admission estimated.
            let mut completed = Vec::with_capacity(members.len());
            for &(slot, prompt, take) in members {
                self.prepare_prefill_cursor(slot, prompt, self.prefill_chunk_rows)?;
                let take = self.token_batch_prefill_rows(slot, prompt, take);
                if take == 0 {
                    return Err(RuntimeError::Rejected(format!(
                        "token-batch prefill slot {slot} reached a boundary"
                    )));
                }
                completed.push((slot, take));
            }
            // Refused before anything is staged: a pack whose body would run a member's chunk
            // as a program the planner did not choose (the mux only forms packs that fit).
            if let Some(&(slot, _)) = completed
                .iter()
                .find(|&&(slot, _)| !self.token_batch_member_fits_body(slot, rows))
            {
                return Err(RuntimeError::Rejected(format!(
                    "token-batch slot {slot}: the {rows}-row body does not run its planned prefill program"
                )));
            }
            for slot in 0..self.batch {
                self.pos_stage[slot] = self.pf[slot]
                    .as_ref()
                    .map_or(self.pos[slot], |cursor| cursor.frontier);
            }
            fn request<'a>(
                generations: &[u32],
                slot: usize,
                phase: Phase,
                tokens: &'a [u32],
                prompt_len: u32,
            ) -> Request<'a> {
                Request {
                    id: slot as u32,
                    slot: slot as u32,
                    state_slot: slot as u32,
                    generation: generations[slot],
                    phase,
                    tokens,
                    prompt_len,
                    selection: Selection::default(),
                }
            }
            let requests: Vec<Request<'_>> =
                feeds
                    .iter()
                    .map(|(slot, token)| {
                        request(
                            &self.slot_generation,
                            *slot,
                            Phase::Decode,
                            std::slice::from_ref(token),
                            self.pos_stage[*slot],
                        )
                    })
                    .chain(members.iter().zip(&completed).map(
                        |(&(slot, prompt, _), &(_, take))| {
                            let start = self.pos_stage[slot] as usize;
                            request(
                                &self.slot_generation,
                                slot,
                                Phase::Prefill,
                                &prompt[start..start + take as usize],
                                prompt.len() as u32,
                            )
                        },
                    ))
                    .collect();
            // The members that finish are exactly the set whose hidden rows the step samples.
            let leading = feeds.len()
                + token_batch_finishing(members, &completed, &self.pos_stage)
                    .iter()
                    .filter(|&&f| f)
                    .count();
            let live: u32 =
                completed.iter().map(|&(_, take)| take).sum::<u32>() + feeds.len() as u32;
            if leading == 0 || live > rows {
                return Err(RuntimeError::Rejected(format!(
                    "token batch admits {live} rows and {leading} sampled rows against a \
                     {rows}-row bucket"
                )));
            }
            output.clear();
            let (ranks, tb, generations, max_ctx) = (
                &mut self.ranks,
                &mut self.token_batch_tp,
                &self.slot_generation,
                self.max_ctx,
            );
            let retired = token_batch_host_step(
                members,
                &completed,
                feeds,
                &mut self.pos_stage,
                &mut self.pf,
                &mut self.pos,
                &mut self.live,
                |frontiers| match ranks {
                    Ranks::One(e) => {
                        e.token_batch_requests_step(rows, &requests, generations, frontiers, output)
                    }
                    Ranks::Tp(g) => tb
                        .as_mut()
                        .expect("the TP token batch was checked above")
                        .step(g, rows, &requests, generations, frontiers, max_ctx, output),
                },
            )?;
            // The body samples band rows; no slot-indexed logits row exists for these tokens.
            for &(slot, _) in feeds {
                self.lp_row[slot] = usize::MAX;
            }
            for &(slot, _, _) in members {
                self.lp_row[slot] = usize::MAX;
            }
            if self.prefix_cache {
                // As the terminal-prefill path does, except that no second transformer pass
                // produced the first token.
                for (slot, cur) in retired {
                    let prompt = members.iter().find(|m| m.0 == slot).unwrap().1;
                    self.cached_prompt[slot].clear();
                    self.cached_prompt[slot].extend_from_slice(prompt);
                    if cur.arm > 0 || cur.resume == 0 {
                        self.snap_at[slot] = cur.arm;
                        self.end_tok[slot] = None;
                    }
                }
            }
            Ok(())
        }

        /// Rows of the next PLANNED chunk of a mid-prefill slot; `None` before its cursor
        /// exists. The mux's step budget admits an isolated chunk only when this fits.
        pub fn next_prefill_rows(&self, slot: usize) -> Option<u32> {
            let cur = self.pf.get(slot)?.as_ref()?;
            // An end resume runs no rows; 1 keeps it a planned, always-fitting candidate.
            Some(cur.steps.get(cur.next).map_or(1, |step| step.clen))
        }

        /// The AMD arm as the step planner sees it: the budget is the widest compiled prefill
        /// rung (one launch of the widest chunk a plan can hold; `PLOW_PF_INTERLEAVE` clamps
        /// it), spans run whole (a cursor's chunks are planned against the compiled rungs and
        /// are never cut to a remainder), packs are available, and decode is its own dispatch.
        pub fn step_backend(&self) -> crate::sched::step::Backend {
            crate::sched::step::Backend {
                step_budget: self
                    .ranks
                    .rank0()
                    .prefill_rungs()
                    .map(|(_, width)| width)
                    .max()
                    .unwrap_or(u32::MAX),
                packing: true,
                split_spans: false,
                decode_rows_join_prefill: false,
                span_policy: None,
            }
        }

        /// Hand a CPU prefill head's rows to `slot`: their KV is already in the
        /// slot's caches, so the next cursor starts at `rows` instead of 0.
        ///
        /// Call AFTER writing the rows and BEFORE the slot's next prefill, and
        /// only on a slot with no cursor in flight — a head is a fresh
        /// request's prefix, never a splice into a prefill already running.
        pub fn attach_head(&mut self, slot: usize, rows: u32) -> Result<()> {
            self.check_slot(slot)?;
            if self.pf[slot].is_some() || self.live[slot] {
                return Err(RuntimeError::Rejected(format!(
                    "slot {slot} is mid-prefill or live; a head attaches to a fresh slot"
                )));
            }
            if rows as usize >= self.max_ctx {
                return Err(RuntimeError::ContextLength(format!(
                    "head of {rows} rows against a compiled context of {}",
                    self.max_ctx
                )));
            }
            self.head_rows[slot] = rows;
            Ok(())
        }

        /// Rows completed by a request whose chunked prefill is still active.
        pub fn prefill_frontier(&self, slot: usize) -> Option<usize> {
            self.pf
                .get(slot)
                .and_then(Option::as_ref)
                .map(|cursor| cursor.frontier as usize)
        }

        /// Device-independent metadata for the next already-planned chunk.
        ///
        /// A fresh request has no cursor yet and returns `None`; isolated or mixed
        /// admission must first initialize its state and prefix plan.
        /// Subsequent chunks can participate in compatible-
        /// rung pack formation without duplicating either side effect.
        pub fn prefill_span(&self, slot: usize, max_rows: u32) -> Option<packet::dev::PrefillSpan> {
            let cur = self.pf.get(slot)?.as_ref()?;
            let step = *cur.steps.get(cur.next)?;
            if step.clen > max_rows {
                return None;
            }
            Some(packet::dev::PrefillSpan {
                row0: 0,
                n_rows: step.clen,
                slot: u32::try_from(slot).ok()?,
                flags: if step.c0 == 0 {
                    packet::dev::PREFILL_SPAN_RESET_STATE
                } else {
                    0
                },
                kv_row0: step.c0,
                kv_len: step.c0.checked_add(step.clen)?,
                state_slot: u32::try_from(slot).ok()?,
                program: u32::try_from(step.prog).ok()?,
            })
        }

        /// The next span iff it can complete without producing a token or crossing a prefix-cache
        /// snapshot boundary. Fresh requests remain ineligible until admission initializes
        /// their cursor and state.
        pub fn packable_prefill_span(
            &self,
            slot: usize,
            max_rows: u32,
        ) -> Option<packet::dev::PrefillSpan> {
            let cur = self.pf.get(slot)?.as_ref()?;
            let terminal = self.packed_terminal();
            let step = packable_prefill_step(cur, max_rows, terminal)?;
            // A span-sampling pack runs ragged: the planner caps its live rows at `max_rows`, so
            // the rung may be wider than the tick budget (four 1k prompts in the 8192 rung).
            let cap = if terminal { u32::MAX } else { max_rows };
            let program = self.packed_prefill_program(step.clen, cap, true, Some(step.c0))?;
            let mut span = self.prefill_span(slot, max_rows)?;
            span.program = u32::try_from(program).ok()?;
            Some(span)
        }

        pub fn take_packed_tokens(&mut self) -> Vec<(usize, u32)> {
            std::mem::take(&mut self.packed_tokens)
        }

        /// Whether every packed rung's tail samples each span's last row, so final chunks pack
        /// and the pack returns their first tokens.
        fn packed_terminal(&self) -> bool {
            *self.packed_terminal.get_or_init(|| {
                let e = self.ranks.rank0();
                let mut rungs = e
                    .prefill_rungs()
                    .filter(|&(prog, _)| e.packed_prefill_prog_for(prog).is_some())
                    .peekable();
                rungs.peek().is_some() && rungs.all(|(prog, _)| e.packed_prefill_terms(prog) > 0)
            })
        }

        /// Whether two prompts of `n` tokens fit one packed rung no wider than `max_rows`
        /// (a span-sampling tail packs whole prompts).
        fn packed_prompt_reachable(&self, n: u32, max_rows: u32) -> bool {
            let rows = n.saturating_mul(2);
            self.packed_terminal()
                && rows <= max_rows
                && self
                    .packed_prefill_program(rows, u32::MAX, true, None)
                    .is_some()
        }

        /// Whether a pack could form at all, i.e. whether two chunks of the configured size fit
        /// one compiled prefill rung.
        ///
        /// Seeding a cursor up front is pure cost when they cannot: the slot pays its state
        /// clear and chunk planning in the arrival tick instead of spread across ticks, and no
        /// pack ever forms to repay it. Measured on Gemma 4 31B at `PLOW_PF_CHUNK=8192`, whose
        /// chunk fills the widest rung: 1.3-2.8% of short-prompt throughput, TTFT up 2-12%.
        fn packed_prefill_reachable(&self, max_rows: u32) -> bool {
            let chunk = self.prefill_chunk_rows.min(max_rows);
            chunk != 0
                && self
                    .packed_prefill_program(chunk, max_rows, true, None)
                    .and_then(|prog| {
                        self.ranks
                            .rank0()
                            .prefill_rungs()
                            .find(|&(index, _)| index == prog)
                            .map(|(_, width)| width)
                    })
                    .is_some_and(|rung| rung >= chunk.saturating_mul(2))
        }

        /// Whether a span whose first row sits at absolute position `kv_row0` may be packed
        /// onto `prog` (a sparse DSA rung needs every row to own 2048 causal keys).
        fn packed_span_admissible(&self, prog: usize, kv_row0: u32) -> bool {
            match &self.ranks {
                Ranks::One(e) => e.packed_span_admissible(prog, kv_row0),
                Ranks::Tp(g) => g.packed_span_admissible(prog, kv_row0),
            }
        }

        /// `kv_row0`: the lowest first-row position among the spans the rung will carry, when
        /// known — rungs that cannot attend such a span are not offered.
        fn packed_prefill_program(
            &self,
            rows: u32,
            cap: u32,
            widest: bool,
            kv_row0: Option<u32>,
        ) -> Option<usize> {
            self.ranks
                .rank0()
                .prefill_rungs()
                .filter(|&(program, width)| {
                    width >= rows
                        && width <= cap
                        && match &self.ranks {
                            Ranks::One(e) => e.packed_prefill_prog_capable(program),
                            Ranks::Tp(g) => g.packed_prefill_prog_capable(program),
                        }
                        && kv_row0.is_none_or(|c0| self.packed_span_admissible(program, c0))
                })
                .min_by_key(|&(_, width)| if widest { u32::MAX - width } else { width })
                .map(|(program, _)| program)
        }

        /// Advance compatible, already-initialized prefill cursors in one packed dispatch.
        /// Final chunks pack only when the packed tail samples every span (`packed_terminal`);
        /// otherwise they, and snapshot boundaries, remain isolated.
        pub fn advance_packed_prefill(&mut self, members: &[(usize, &[u32])]) -> Result<()> {
            if members.len() < 2 {
                return Err(RuntimeError::Rejected(
                    "packed prefill requires at least two cursors".into(),
                ));
            }
            self.advance_packed(members, &[], &mut []).map(drop)
        }

        /// A pack runs every row of its rung, parked ones included, so it pays only while its
        /// rung is no wider than the members' isolated rungs together: four 1024-row chunks
        /// fill the 8192 rung as four 2048-rung launches would, but two 2048-row chunks in the
        /// 8192 rung run twice the rows of two 2048-rung launches.
        pub fn pack_pays(&self, rows: &[u32]) -> bool {
            let rung = |n: u32| {
                self.ranks
                    .rank0()
                    .prefill_rungs()
                    .map(|(_, width)| width)
                    .filter(|&width| width >= n)
                    .min()
            };
            let isolated: Option<u32> = rows.iter().map(|&n| rung(n)).sum();
            match (rung(rows.iter().sum()), isolated) {
                (Some(packed), Some(isolated)) => packed <= isolated,
                _ => true,
            }
        }

        /// [`split_pack`] over this packet's prefill ladder under `PLOW_AMD_PACK_FILL`.
        pub fn pack_groups(&self, rows: &[u32]) -> Vec<usize> {
            if !crate::config::RuntimeConfig::get().amd.pack_fill {
                return vec![rows.len()];
            }
            let mut rungs: Vec<u32> = self
                .ranks
                .rank0()
                .prefill_rungs()
                .map(|(_, width)| width)
                .collect();
            rungs.sort_unstable();
            split_pack(rows, &rungs)
        }

        /// Whether the live decode rows may ride a packed prefill launch (`PLOW_AMD_MIXED_PACK`).
        pub fn mixed_pack_ready(&self) -> bool {
            crate::config::RuntimeConfig::get().amd_mixed_pack
                && self.chunk_prefill
                && !self.decode_only
                && self.packed_terminal()
        }

        /// [`Self::advance_packed_prefill`] with the decode `feeds` riding the same launch as
        /// one-row spans ahead of the prefill spans — the H100 unified token batch's lowering
        /// (`exec/gpu/token_batch.rs`): each decode row is a span at `pos[slot]` on its own KV
        /// and recurrent state, and the packed tail samples it. `output[i]` receives feed `i`'s
        /// next token; `pos` advances as a decode step would. `Ok(false)`: the feeds would have
        /// widened the rung or overflowed the span table, so only the prefill spans ran.
        pub fn advance_packed_mixed(
            &mut self,
            members: &[(usize, &[u32])],
            feeds: &[(usize, u32)],
            output: &mut [u32],
        ) -> Result<bool> {
            if !self.mixed_pack_ready()
                || members.is_empty()
                || feeds.is_empty()
                || output.len() != feeds.len()
            {
                return Err(RuntimeError::Rejected("invalid AMD mixed pack".into()));
            }
            self.advance_packed(members, feeds, output)
        }

        /// `PLOW_AMD_RIDE_FILL`: cut `slot`'s pending chunk to `rows` so it fills a pack's gap.
        pub fn shrink_prefill_chunk(&mut self, slot: usize, rows: u32) -> Result<()> {
            let Some(step) = self
                .pf
                .get(slot)
                .and_then(Option::as_ref)
                .and_then(|cur| cur.steps.get(cur.next).copied())
            else {
                return Ok(());
            };
            let max_bucket = self.prefill_chunk_rows.max(step.clen);
            let g = &self.ranks;
            let cur = self.pf[slot].as_mut().expect("pending step checked above");
            shrink_pending_prefill(cur, rows, |a, b| g.plan_span_at_most(a, b, max_bucket))
        }

        /// `Ok(true)` iff the decode `feeds` rode the launch.
        fn advance_packed(
            &mut self,
            members: &[(usize, &[u32])],
            mut feeds: &[(usize, u32)],
            output: &mut [u32],
        ) -> Result<bool> {
            let terminal = self.packed_terminal();
            let n = feeds.len() + members.len();
            let mut spans = Vec::with_capacity(n);
            let mut slices: Vec<&[u32]> = Vec::with_capacity(n);
            let mut completed = Vec::with_capacity(members.len());
            let mut row0 = 0u32;
            for (i, &(slot, _)) in feeds.iter().enumerate() {
                self.check_slot(slot)?;
                if !self.live[slot]
                    || self.pf[slot].is_some()
                    || self.pos[slot] as usize + 1 >= self.max_ctx
                    || feeds[..i].iter().any(|&(prior, _)| prior == slot)
                {
                    return Err(RuntimeError::Rejected(format!(
                        "invalid mixed decode slot {slot}"
                    )));
                }
                let pos = self.pos[slot];
                spans.push(PrefillSpan {
                    row0,
                    n_rows: 1,
                    slot: slot as u32,
                    flags: 0,
                    kv_row0: pos,
                    kv_len: pos + 1,
                    state_slot: slot as u32,
                    program: 0,
                });
                slices.push(std::slice::from_ref(&feeds[i].1));
                row0 += 1;
            }
            for &(slot, prompt) in members {
                if spans
                    .iter()
                    .any(|span: &PrefillSpan| span.slot as usize == slot)
                {
                    return Err(RuntimeError::Rejected(format!(
                        "packed prefill slot {slot} appears more than once"
                    )));
                }
                let cur = self.pf.get(slot).and_then(Option::as_ref).ok_or_else(|| {
                    RuntimeError::Rejected(format!(
                        "packed prefill slot {slot} has no initialized cursor"
                    ))
                })?;
                if self.live.get(slot).copied() != Some(false) {
                    return Err(RuntimeError::Device(format!(
                        "packed prefill slot {slot} has both a live decode row and a prefill cursor"
                    )));
                }
                let step = *cur.steps.get(cur.next).ok_or_else(|| {
                    RuntimeError::Device(format!(
                        "packed prefill slot {slot} cursor is past its plan"
                    ))
                })?;
                let last = cur.next + 1 == cur.steps.len();
                if last && !terminal {
                    return Err(RuntimeError::Rejected(format!(
                        "packed prefill slot {slot} is on its final chunk; use isolated prefill to collect its sampled token"
                    )));
                }
                if cur.snap_after == Some(cur.next) && !(last && terminal) {
                    return Err(RuntimeError::Rejected(format!(
                        "packed prefill slot {slot} is on a prefix snapshot boundary; use isolated prefill"
                    )));
                }
                let end = (step.c0 as usize)
                    .checked_add(step.clen as usize)
                    .filter(|&end| end <= prompt.len())
                    .ok_or_else(|| {
                        RuntimeError::Rejected(format!(
                            "packed prefill slot {slot} prompt does not cover [{}, {})",
                            step.c0,
                            step.c0.saturating_add(step.clen)
                        ))
                    })?;
                let mut span = self.prefill_span(slot, u32::MAX).ok_or_else(|| {
                    RuntimeError::Device(format!(
                        "packed prefill slot {slot} lost its planned span"
                    ))
                })?;
                span.row0 = row0;
                row0 = row0.checked_add(span.n_rows).ok_or_else(|| {
                    RuntimeError::Rejected("packed prefill row count overflows u32".into())
                })?;
                spans.push(span);
                slices.push(&prompt[step.c0 as usize..end]);
                completed.push((slot, step));
            }

            let lowest = spans.iter().map(|s| s.kv_row0).min();
            let combined = self.packed_prefill_program(row0, u32::MAX, false, lowest);
            // The decode rows ride only when they fit the prefill spans' own rung and span
            // table; otherwise the pack runs without them and the caller steps them separately.
            let d0 = feeds.len();
            let prog = if d0 > 0 {
                let pf_rows = row0 - d0 as u32;
                let pf_lowest = spans[d0..].iter().map(|s| s.kv_row0).min();
                let pf_prog = self.packed_prefill_program(pf_rows, u32::MAX, false, pf_lowest);
                let route = mixed_pack_route(
                    combined,
                    pf_prog,
                    spans.len(),
                    |p| self.prefill_prog_t(p),
                    |p| self.packed_prefill_span_limit(p),
                );
                if let Some((_, false)) = route {
                    spans.drain(..d0);
                    slices.drain(..d0);
                    for span in &mut spans {
                        span.row0 -= d0 as u32;
                    }
                    row0 = pf_rows;
                    feeds = &[];
                }
                route.map(|(prog, _)| prog)
            } else {
                combined
            };
            let prog = prog.ok_or_else(|| {
                RuntimeError::Rejected(format!("no packed prefill rung covers {row0} rows"))
            })?;
            if spans.len() > self.packed_prefill_span_limit(prog) as usize {
                return Err(RuntimeError::Rejected(format!(
                    "packed prefill program {prog} takes fewer than {} spans",
                    spans.len()
                )));
            }
            for span in &mut spans {
                span.program = prog as u32;
            }
            let rung = self.prefill_prog_t(prog).ok_or_else(|| {
                RuntimeError::Rejected(format!(
                    "packed prefill program {prog} is not a common prefill rung"
                ))
            })?;
            if row0 > rung {
                return Err(RuntimeError::Rejected(format!(
                    "packed prefill has {row0} dense rows but program {prog} is compiled for {rung}"
                )));
            }
            let mut parked = vec![1; rung as usize];
            parked[..row0 as usize].fill(0);
            match &mut self.ranks {
                Ranks::One(e) => e.prefill_packed_chunk(&spans, &slices, &parked)?,
                Ranks::Tp(g) => g.prefill_packed_chunk(&spans, &slices, &parked)?,
            }
            let post_t = crate::config::RuntimeConfig::get()
                .pf_packlog
                .then(std::time::Instant::now);
            // Span `s` sampled into `in.ids[s]` and logits row `s`. Read them before the cursors
            // move, so a failed read leaves every member re-runnable.
            let finishing: Vec<usize> = completed
                .iter()
                .enumerate()
                .filter(|&(_, &(slot, _))| {
                    self.pf[slot]
                        .as_ref()
                        .is_some_and(|cur| cur.next + 1 == cur.steps.len())
                })
                .map(|(s, _)| s)
                .collect();
            // Decode feeds are spans `[0, D)`; prefill member `s` is span `D + s`.
            let d = feeds.len();
            let sampled = finishing.last().map_or(d, |&s| d + s + 1);
            let tokens = if sampled == 0 {
                Vec::new()
            } else {
                match &mut self.ranks {
                    Ranks::One(e) => e.read_sampled_batched(sampled)?,
                    Ranks::Tp(g) => g.read_sampled_rows_agreed(sampled)?,
                }
            };
            let read_t = post_t.map(|t| t.elapsed());
            if d > 0 {
                output.copy_from_slice(&tokens[..d]);
            }
            for (i, &(slot, _)) in feeds.iter().enumerate() {
                self.pos[slot] += 1;
                self.lp_row[slot] = i;
            }
            let snaps: Vec<(usize, u32)> = finishing
                .iter()
                .map(|&s| completed[s])
                .filter(|&(slot, _)| {
                    let cur = self.pf[slot].as_ref().expect("validated above");
                    cur.snap_after == Some(cur.next)
                })
                .map(|(slot, step)| (slot, step.c0 + step.clen))
                .collect();
            if crate::config::RuntimeConfig::get().amd.packed_snap_batch {
                if !snaps.is_empty() {
                    self.ranks.snapshot_carried_many(&snaps)?;
                }
            } else {
                for &(slot, rows) in &snaps {
                    self.ranks.snapshot_carried(slot, rows)?;
                }
            }
            let snap_t = post_t.map(|t| t.elapsed());
            commit_packed_prefill(&mut self.pf, &completed);
            for &s in &finishing {
                let (slot, _) = completed[s];
                let tok = tokens[d + s];
                self.finish_packed_prompt(slot, members[s].1, tok, d + s)?;
                self.packed_tokens.push((slot, tok));
            }
            if let (Some(t), Some(read), Some(snap)) = (post_t, read_t, snap_t) {
                eprintln!(
                    "PACKLOG POST spans={} finishing={} read_us={:.0} snap_us={:.0} finish_us={:.0}",
                    spans.len(),
                    finishing.len(),
                    read.as_secs_f64() * 1e6,
                    (snap - read).as_secs_f64() * 1e6,
                    (t.elapsed() - snap).as_secs_f64() * 1e6,
                );
            }
            if let Some(diagnostics) = self.diagnostics.as_mut() {
                for &(slot, step) in &completed {
                    diagnostics.push_prefill(PrefillSelection {
                        slot,
                        row_start: step.c0,
                        rows: step.clen,
                        bucket: rung,
                    });
                }
            }
            Ok(d > 0)
        }

        pub fn prefill_turn(&self) -> usize {
            self.prefill_turn
        }

        pub fn advance_prefill_turn(&mut self, slot: usize) {
            self.prefill_turn = (slot + 1) % self.batch.max(1);
        }

        fn packet_trace_paths(path: &Path, n_gpu: usize, all: bool) -> Vec<std::path::PathBuf> {
            (0..if all { n_gpu } else { 1 })
                .map(|rank| {
                    if all {
                        let mut out = path.as_os_str().to_owned();
                        out.push(format!(".rk{rank}"));
                        std::path::PathBuf::from(out)
                    } else {
                        path.to_owned()
                    }
                })
                .collect()
        }

        /// Write the last completed program trace. `PLOW_TRACE_ALLRANKS=1` is a
        /// diagnostic-only TP mode that appends `.rkN` to `path`.
        pub fn write_packet_trace(&self, path: &Path) -> Result<()> {
            match &self.ranks {
                Ranks::One(e) => e.trace_write(path),
                Ranks::Tp(g) => {
                    let all = crate::config::RuntimeConfig::get().amd.trace_allranks;
                    for (rank, out) in Self::packet_trace_paths(path, g.n_gpu(), all)
                        .iter()
                        .enumerate()
                    {
                        g.rank(rank).trace_write(&out)?;
                    }
                    Ok(())
                }
            }
        }

        /// Feed `id` into slot `slot` and produce its next token.
        ///
        /// `id` is seeded explicitly rather than relying on the device argmax
        /// left in `in.ids`: for a greedy row the two are the same value, and
        /// for a host-chosen one (a resumed stream, a sampler that did not pick
        /// the argmax) only the explicit seed is right.
        ///
        /// Skipping the upload when it is a provable no-op was tried and
        /// MEASURED: GLM-5.2 TP4 through the endpoint went 36.990 -> 36.970
        /// ms/token, i.e. nothing. The ~2.4 ms serving premium over `amd-bench`
        /// is not this upload; do not re-propose it.
        pub fn step(&mut self, slot: usize, id: u32) -> Result<u32> {
            self.check_slot(slot)?;
            if self.pos[slot] as usize >= self.max_ctx {
                return Err(RuntimeError::Rejected(format!(
                    "position {} past max_ctx {}",
                    self.pos[slot], self.max_ctx
                )));
            }
            self.next_id[slot] = id;
            self.dispatch(slot)
        }

        /// Largest safe deferred-read quantum for this feed set.
        pub fn multistep_quantum(&self, feeds: &[(usize, u32)], requested: usize) -> Option<usize> {
            let available = match &self.ranks {
                Ranks::One(e) => e.deferred_token_capture_available(),
                Ranks::Tp(g) => g.deferred_token_capture_available(),
            };
            if !available
                || !multistep_feeds_armable(
                    feeds,
                    |slot| self.live.get(slot).copied() == Some(true),
                    |slot| self.pf.get(slot).is_none_or(Option::is_some),
                )
                || crate::config::RuntimeConfig::get().amd.ctr_snap.is_some()
                || crate::config::RuntimeConfig::get().amd.tens_snap.is_some()
            {
                return None;
            }
            let quantum = crate::sched::multistep::decode_quantum(
                feeds.iter().map(|&(slot, _)| slot),
                &self.pos,
                self.max_ctx,
                requested,
                crate::exec::amd::DEFERRED_TOKEN_MAX_STEPS,
            )
            .ok()?;
            (quantum >= 2).then_some(quantum)
        }

        /// Run several greedy decode tokens while retaining every per-token
        /// drain/counter audit. Tokens are captured device-side and read once.
        pub fn multi_step(
            &mut self,
            feeds: &[(usize, u32)],
            quantum: usize,
            out: &mut Vec<u32>,
        ) -> Result<usize> {
            if self.multistep_quantum(feeds, quantum) != Some(quantum) {
                return Err(RuntimeError::Rejected(
                    "AMD deferred-read multi-step is unavailable for this quantum".into(),
                ));
            }
            for &(slot, id) in feeds {
                self.check_slot(slot)?;
                self.next_id[slot] = id;
            }
            let mut advance = std::mem::take(&mut self.advance_stage);
            advance.clear();
            advance.extend(feeds.iter().map(|&(slot, _)| slot));
            let rows = (0..self.batch)
                .filter(|&slot| self.live[slot] || self.pf[slot].is_some())
                .map(|slot| slot + 1)
                .max()
                .unwrap_or(1);
            if let Some(&slot) = advance.iter().find(|&&slot| slot >= rows) {
                self.advance_stage = advance;
                return Err(RuntimeError::Device(format!(
                    "decode ladder: slot {slot} is being advanced but the rung covers only {rows} rows"
                )));
            }

            // Rows the quantum has advanced so far. A bail discards the whole quantum — nothing
            // has been read back — so a retry rewinds them and re-runs from the host seeds,
            // rewriting the same KV rows.
            let mut done = 0u32;
            let mut run = || -> Result<()> {
                for &slot in &advance {
                    self.pos[slot] -= done;
                }
                done = 0;
                let dp = self.ranks.rank0().decode_prog_for(rows);
                let width = self.ranks.rank0().prog_t(dp);
                if width != self.last_rung {
                    tracing::info!(rung = width, occupied = rows, "decode ladder rung");
                    self.last_rung = width;
                }
                stage_parked(&mut self.parked_stage, &advance);
                match &mut self.ranks {
                    Ranks::One(e) => {
                        e.upload_parked(&self.parked_stage)?;
                        e.seed_ids(&self.next_id)?;
                    }
                    Ranks::Tp(g) => {
                        g.upload_parked(&self.parked_stage)?;
                        g.seed_ids(&self.next_id)?;
                    }
                }

                let started = self.diagnostics.is_some().then(std::time::Instant::now);
                let dispatch = (|| {
                    for step in 0..quantum {
                        for slot in 0..self.batch {
                            let pos = slot_decode_position(
                                self.pos[slot],
                                self.live[slot],
                                self.pf[slot].as_ref(),
                                self.prefix_cache,
                            );
                            self.pos_stage[slot] = pos;
                            self.kvlen_stage[slot] = pos + 1;
                        }
                        match &mut self.ranks {
                            Ranks::One(e) => e.decode_batched_deferred_at(
                                &self.pos_stage,
                                &self.kvlen_stage,
                                dp,
                                step,
                                quantum,
                            )?,
                            Ranks::Tp(g) => {
                                let run = g.decode_prog_advancing(
                                    dp,
                                    &self.kvlen_stage,
                                    &self.parked_stage,
                                );
                                if g.rank(0).prog_dense_exact(run) {
                                    park_kvlen(&mut self.kvlen_stage, &self.parked_stage);
                                }
                                g.submit_decode_batched_at(
                                    &self.pos_stage,
                                    &self.kvlen_stage,
                                    run,
                                )?;
                                g.complete_decode_batched_deferred(self.batch, step, quantum)?;
                            }
                        }
                        for &slot in &advance {
                            self.pos[slot] += 1;
                        }
                        done += 1;
                    }
                    match &mut self.ranks {
                        Ranks::One(e) => e.read_token_capture(width as usize, quantum, out),
                        Ranks::Tp(g) => g.read_deferred_tokens(width as usize, quantum, out),
                    }
                })();
                if let Some(started) = started {
                    self.diagnostics
                        .as_mut()
                        .expect("diagnostic timer requires diagnostics")
                        .push_decode(DecodeSelection {
                            occupied_rows: rows,
                            bucket: width,
                            elapsed_ns: u64::try_from(started.elapsed().as_nanos())
                                .unwrap_or(u64::MAX),
                            steps: quantum,
                        });
                }
                dispatch
            };
            let mut result = run();
            for retry in 1..=COLLECTIVE_BAIL_RETRIES {
                let Err(err @ RuntimeError::CollectiveBail(_)) = &result else {
                    break;
                };
                tracing::warn!(error = %err, retry, quantum, "amd: decode collective missed its deadline; re-running the quantum");
                result = run();
            }
            self.advance_stage = advance;
            result?;
            for &(s, _) in feeds {
                self.lp_row[s] = s;
            }
            Ok(quantum)
        }

        /// Advance EVERY live slot by one token in ONE dispatch.
        ///
        /// `feeds` is `(slot, id)` for each slot that has a token to consume.
        /// Returns `(slot, sampled)` in the same order. This is the whole point
        /// of the slotted engine: N sequences amortise one read of the weights.
        pub fn step_batch(&mut self, feeds: &[(usize, u32)]) -> Result<Vec<(usize, u32)>> {
            for &(s, id) in feeds {
                self.check_slot(s)?;
                if self.pos[s] as usize >= self.max_ctx {
                    return Err(RuntimeError::Rejected(format!(
                        "slot {s} position {} past max_ctx {}",
                        self.pos[s], self.max_ctx
                    )));
                }
                self.next_id[s] = id;
            }
            let mut advance = std::mem::take(&mut self.advance_stage);
            advance.clear();
            advance.extend(feeds.iter().map(|&(s, _)| s));
            // A failed dispatch advanced no position, so a re-run rewrites the same KV rows.
            let mut result = self.dispatch_all(&advance);
            for retry in 1..=COLLECTIVE_BAIL_RETRIES {
                let Err(err @ RuntimeError::CollectiveBail(_)) = &result else {
                    break;
                };
                tracing::warn!(error = %err, retry, "amd: decode collective missed its deadline; re-running the step");
                result = self.dispatch_all(&advance);
            }
            self.advance_stage = advance;
            let out = result?;
            for &(s, _) in feeds {
                self.lp_row[s] = s;
            }
            Ok(feeds.iter().map(|&(s, _)| (s, out[s])).collect())
        }

        /// Free a slot. There is no cache to reclaim — the block is fixed and
        /// preallocated — so this only stops the slot being fed and lets
        /// admission reuse it. The next request rewrites every row it reads.
        /// Pin the calling thread, which runs every tick, per `--amd-engine-affinity`; once
        /// per thread. `auto` takes the CPU socket of rank 0's GPU from its sysfs NUMA node:
        /// that thread writes every AQL packet and kernarg, re-arms the counter banks over
        /// SDMA and polls completion, and on the other socket a GLM-5.3 TP8 decode tick ran
        /// 103.4 ms against 97.5 ms (`exec::engine_affinity`).
        pub fn bind_engine_thread(&self) {
            use crate::exec::engine_affinity::{
                pin_current_thread, socket_cpus_of_pci, EngineAffinity,
            };
            thread_local! {
                static BOUND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
            }
            if BOUND.with(|bound| bound.replace(true)) {
                return;
            }
            let spec = &crate::config::RuntimeConfig::get().amd.engine_affinity;
            let cpus = match EngineAffinity::parse(spec) {
                Ok(EngineAffinity::Off) => return,
                Ok(EngineAffinity::Cpus(cpus)) => cpus,
                Ok(EngineAffinity::Auto) => {
                    let bdf = self.ranks.rank0_pci_bdf();
                    match bdf
                        .as_deref()
                        .and_then(|b| socket_cpus_of_pci(Path::new("/sys"), b))
                    {
                        Some((node, socket, cpus)) => {
                            tracing::info!(bdf = ?bdf, node, socket, cpus = cpus.len(), "amd: engine thread pinned to rank 0's socket");
                            cpus
                        }
                        None => {
                            tracing::info!(bdf = ?bdf, "amd: rank 0's GPU reports no NUMA node; engine thread left unpinned");
                            return;
                        }
                    }
                }
                Err(err) => {
                    tracing::warn!(error = %err, "amd: engine thread left unpinned");
                    return;
                }
            };
            if let Err(err) = pin_current_thread(&cpus) {
                tracing::warn!(error = %err, "amd: pinning the engine thread failed; left unpinned");
            }
        }

        #[cfg(target_os = "linux")]
        pub fn kv_image_staging(&self) -> Option<Arc<dyn crate::device::host_region::HostStaging>> {
            match &self.ranks {
                Ranks::One(e) => Some(e.kv_image_staging()),
                Ranks::Tp(_) => None,
            }
        }

        pub fn kv_image_key(&self) -> Option<String> {
            match &self.ranks {
                Ranks::One(e) => e.kv_image_key(),
                Ranks::Tp(_) => None,
            }
        }

        pub fn export_kv_image(
            &mut self,
            slot: usize,
            n: u32,
            out: &mut crate::serve::pd::KvBytes,
        ) -> Result<()> {
            self.export_kv_image_with(slot, n, out, None)
        }

        pub fn export_kv_image_stream(
            &mut self,
            slot: usize,
            n: u32,
            out: &mut crate::serve::pd::KvBytes,
            publish: &mut dyn FnMut(crate::serve::pd::KvBytes),
        ) -> Result<()> {
            self.export_kv_image_with(slot, n, out, Some(publish))
        }

        fn export_kv_image_with(
            &mut self,
            slot: usize,
            n: u32,
            out: &mut crate::serve::pd::KvBytes,
            publish: Option<&mut dyn FnMut(crate::serve::pd::KvBytes)>,
        ) -> Result<()> {
            self.check_slot(slot)?;
            if !self.live[slot] || self.pf[slot].is_some() || self.pos[slot] != n {
                return Err(RuntimeError::Rejected(format!(
                    "KV image export: slot {slot} is not at the completed {n}-row frontier"
                )));
            }
            match &mut self.ranks {
                Ranks::One(e) => match publish {
                    Some(publish) => e.export_kv_image_stream(slot, n, out, publish),
                    None => e.export_kv_image(slot, n, out),
                },
                Ranks::Tp(_) => Err(RuntimeError::Rejected("KV image: TP unsupported".into())),
            }
        }

        pub fn import_kv_image(
            &mut self,
            slot: usize,
            prompt: &[u32],
            image: &crate::serve::pd::KvBytes,
            first_token: u32,
        ) -> Result<()> {
            self.check_slot(slot)?;
            let n = u32::try_from(prompt.len())
                .map_err(|_| RuntimeError::Rejected("KV image: prompt too long".into()))?;
            self.invalidate_prefix(slot);
            self.cached_prompt[slot].clear();
            self.snap_at[slot] = 0;
            self.end_logits[slot].clear();
            self.lp_row[slot] = usize::MAX;
            self.head_rows[slot] = 0;
            self.pf[slot] = None;
            self.live[slot] = false;
            self.pos[slot] = 0;
            self.cached_rows[slot] = 0;
            match &mut self.ranks {
                Ranks::One(e) => {
                    e.begin_slot(slot)?;
                    e.import_kv_image(slot, n, image)?;
                }
                Ranks::Tp(_) => {
                    return Err(RuntimeError::Rejected("KV image: TP unsupported".into()))
                }
            }
            self.pos[slot] = n;
            self.live[slot] = true;
            self.next_id[slot] = first_token;
            Ok(())
        }

        pub fn release(&mut self, slot: usize) {
            if slot < self.batch {
                self.ranks.release_shared_prefix(slot);
                self.live[slot] = false;
                self.pos[slot] = if self.prefix_cache {
                    retired_prefix_position(self.pos[slot], self.pf[slot].as_ref(), self.max_ctx)
                } else {
                    0
                };
                self.next_id[slot] = 0;
                self.slot_generation[slot] = self.slot_generation[slot].wrapping_add(1);
                // Drop any half-finished prefill: the client is gone, and a stale cursor would
                // resume someone else's prompt into this slot.
                self.pf[slot] = None;
            }
        }

        fn check_slot(&self, slot: usize) -> Result<()> {
            if slot >= self.batch {
                return Err(RuntimeError::Rejected(format!(
                    "slot {slot} past engine batch {}",
                    self.batch
                )));
            }
            Ok(())
        }

        fn capture_decode_snapshots(&mut self, program: usize, rung: u32) -> Result<()> {
            if let Some(dir) = self.counter_snapshot_dir.as_ref() {
                let snapshot = self.ranks.ctr_snapshot(program)?;
                let bytes = snapshot
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>();
                let path = dir.join(format!(
                    "tick_{:05}_r{rung}.bin",
                    self.counter_snapshot_tick
                ));
                write_snapshot(path, &bytes)?;
                self.counter_snapshot_tick += 1;
            }
            if let Some(snapshot) = self.tensor_snapshot.as_ref() {
                let tensors = self.ranks.data_snapshot(snapshot.slot, &snapshot.tensors)?;
                for (name, bytes) in tensors {
                    let path = snapshot.dir.join(format!(
                        "t{:05}_r{rung}_{}.bin",
                        self.tensor_snapshot_tick,
                        snapshot_file_component(&name)
                    ));
                    write_snapshot(path, &bytes)?;
                }
                self.tensor_snapshot_tick += 1;
            }
            Ok(())
        }

        /// One dispatch that advances only `slot`, returning its token.
        fn dispatch(&mut self, slot: usize) -> Result<u32> {
            let tok = self.dispatch_all(&[slot])?[slot];
            self.lp_row[slot] = slot;
            Ok(tok)
        }

        /// ONE decode dispatch advancing all `batch` rows on the device;
        /// returns every row's sampled id, indexed by slot. Only the slots in
        /// `advance` have their host position stepped.
        ///
        /// Every row runs whether or not its slot is live — the program's `t`
        /// is compiled, not passed — so two kinds of row do throwaway work:
        ///
        /// * an IDLE slot, fed `pos = 0, kvlen = 1, id = 0`. It writes K/V into
        ///   row 0 of its own block, which is sound because an admitted request
        ///   restarts at `pos = 0` and rewrites row 0 before reading it.
        /// * a LIVE slot not in `advance` (a slot waiting while another slot's
        ///   decode-only prompt walk runs). Its KDA recurrence is parked. Its
        ///   append-only KV work rewrites row `pos[s]` — the row it is about to
        ///   write for real — and its host position does not move.
        ///
        /// The cost is wasted work, and it is why a blob compiled at a large
        /// `PLOW_DECODE_BATCH` is slower at concurrency 1 than one compiled at 1.
        fn dispatch_all(&mut self, advance: &[usize]) -> Result<Vec<u32>> {
            if self.batch == 1 {
                let pos = self.pos[0];
                let measure_dispatch = self.diagnostics.is_some();
                use crate::obs::dstep;
                let (token, program, rung, elapsed_ns) = match &mut self.ranks {
                    Ranks::One(e) => {
                        let program = e.decode_prog();
                        let rung = e.prog_t(program);
                        dstep::timed(&dstep::SEED, || e.seed_ids(&self.next_id))?;
                        let started = measure_dispatch.then(std::time::Instant::now);
                        let token = e.decode_step(pos, pos + 1)?;
                        (
                            token,
                            program,
                            rung,
                            started.map(|started| {
                                u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
                            }),
                        )
                    }
                    // The split pair, not `decode_step`, because this is the
                    // server and the split exists for it. NOTHING sits between
                    // the two calls, and that is measured rather than pending:
                    // §DSTEP puts the whole host phase at 1.4% of the token and
                    // the only part of it that is safe to move at all at 0.02%.
                    // The argument, with the numbers, is in `exec::amd_tp`'s
                    // module doc — read it before putting work here.
                    Ranks::Tp(g) => {
                        let program = g.rank(0).decode_prog();
                        let rung = g.rank(0).prog_t(program);
                        dstep::timed(&dstep::SEED, || g.seed_ids(&self.next_id))?;
                        let started = measure_dispatch.then(std::time::Instant::now);
                        g.submit_decode(pos, pos + 1)?;
                        let ids = g.complete_decode()?;
                        (
                            dstep::timed(&dstep::AGREE, || AmdTpGroup::agree(&ids))?,
                            program,
                            rung,
                            started.map(|started| {
                                u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
                            }),
                        )
                    }
                };
                if let Some(elapsed_ns) = elapsed_ns {
                    self.diagnostics
                        .as_mut()
                        .expect("diagnostic timer requires diagnostics")
                        .push_decode(DecodeSelection {
                            occupied_rows: 1,
                            bucket: rung,
                            elapsed_ns,
                            steps: 1,
                        });
                }
                self.capture_decode_snapshots(program, rung)?;
                for &s in advance {
                    self.pos[s] += 1;
                }
                return Ok(vec![token]);
            }
            for s in 0..self.batch {
                // A slot MID-CHUNKED-PREFILL is not live, but it must not be fed row 0 either:
                // its rows [0, frontier) are real prefilled KV and a throwaway write at row 0
                // would clobber them. Point it at `frontier` — the row its NEXT chunk overwrites
                // anyway — which is the "live slot not in `advance`" case documented below. Its
                // recurrence is protected separately, by the parked mask.
                let pp = slot_decode_position(
                    self.pos[s],
                    self.live[s],
                    self.pf[s].as_ref(),
                    self.prefix_cache,
                );
                self.pos_stage[s] = pp;
                self.kvlen_stage[s] = pp + 1;
            }
            // PER-ROW PARKED MASK. The device executes every covered row, but only `advance`
            // owns a logical token this dispatch. Parking merely idle rows is insufficient:
            // one-token admission and decode-only prompt walking advance one slot while other
            // live slots wait. Advancing their recurrence without their host position corrupts
            // the next real token.
            //
            // On a blob without `in.parked` this is a no-op, so a non-batched packet is unchanged.
            stage_parked(&mut self.parked_stage, advance);
            // THE DECODE BATCH LADDER (`PLOW_DECODE_BATCH_LADDER` at emit). Pick the
            // NARROWEST decode program that still advances every occupied slot, and pay only
            // that program's wasted rows instead of `batch`'s.
            //
            // THE ARGUMENT IS OVER SLOTS, NOT OVER LIVE COUNT, and the distinction is the
            // whole of the correctness case. A rung of width `w` advances rows `[0, w)` only;
            // a sequence sitting in slot 5 is simply not stepped by a width-4 rung, and since
            // the host advances `pos` regardless it would decode from a KV row it never wrote.
            // So the rung is chosen from the HIGHEST OCCUPIED SLOT INDEX, and slots are handed
            // out lowest-first by the mux, which is what makes the two usually agree.
            //
            // NO COMPACTION on release. Freeing slot 0 while slot 5 is live leaves the rung
            // where it was: moving a sequence down would mean copying its whole KV block
            // (GiB), which costs far more than the rows it would save. The ladder narrows again
            // when the high slots drain — which is the common shape, since a slot is reused by
            // the next admission before higher ones are.
            //
            // A slot MID-PREFILL counts as occupied: its rows are real KV and the parked-row
            // logic above already points it at its own frontier.
            let rows = (0..self.batch)
                .filter(|&s| self.live[s] || self.pf[s].is_some())
                .map(|s| s + 1)
                .max()
                .unwrap_or(1);
            // `advance` is drawn from the live slots, so `rows` covers it by construction —
            // but the failure if it ever did not is a host position stepped past a KV row the
            // device never wrote, which is fluent wrong text and no fault. Sixteen comparisons
            // against an 11 ms token is the right price for closing that off in RELEASE, not
            // just under debug_assert.
            if let Some(&s) = advance.iter().find(|&&s| s >= rows) {
                return Err(RuntimeError::Device(format!(
                    "decode ladder: slot {s} is being advanced but the rung covers only \
                     {rows} rows — the slot table and the live set disagree"
                )));
            }
            let measure_dispatch = self.diagnostics.is_some();
            let (out, program, rung, elapsed_ns) = match &mut self.ranks {
                Ranks::One(e) => {
                    let dp = e.decode_prog_for(rows);
                    let w = e.prog_t(dp);
                    if w != self.last_rung {
                        tracing::info!(rung = w, occupied = rows, "decode ladder rung");
                        self.last_rung = w;
                    }
                    crate::obs::tick::trace_rung(w);
                    e.upload_parked(&self.parked_stage)?;
                    e.seed_ids(&self.next_id)?;
                    let started = measure_dispatch.then(std::time::Instant::now);
                    let out = e.decode_step_batched_at(&self.pos_stage, &self.kvlen_stage, dp)?;
                    (
                        out,
                        dp,
                        w,
                        started.map(|started| {
                            u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
                        }),
                    )
                }
                Ranks::Tp(g) => {
                    let dp = g.rank(0).decode_prog_for(rows);
                    let w = g.rank(0).prog_t(dp);
                    if w != self.last_rung {
                        tracing::info!(rung = w, occupied = rows, "decode ladder rung");
                        self.last_rung = w;
                    }
                    crate::obs::tick::trace_rung(w);
                    let run = g.decode_prog_advancing(dp, &self.kvlen_stage, &self.parked_stage);
                    if g.rank(0).prog_dense_exact(run) {
                        park_kvlen(&mut self.kvlen_stage, &self.parked_stage);
                    }
                    tracing::debug!(
                        rung = w,
                        pos = ?&self.pos_stage[..(w as usize).min(self.pos_stage.len())],
                        kvlen = ?&self.kvlen_stage[..(w as usize).min(self.kvlen_stage.len())],
                        parked = ?&self.parked_stage[..(w as usize).min(self.parked_stage.len())],
                        ids = ?&self.next_id[..(w as usize).min(self.next_id.len())],
                        "dstep stage"
                    );
                    g.upload_parked(&self.parked_stage)?;
                    g.seed_ids(&self.next_id)?;
                    let started = measure_dispatch.then(std::time::Instant::now);
                    let out = g.decode_step_batched_at(&self.pos_stage, &self.kvlen_stage, run)?;
                    (
                        out,
                        dp,
                        w,
                        started.map(|started| {
                            u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
                        }),
                    )
                }
            };
            if let Some(elapsed_ns) = elapsed_ns {
                self.diagnostics
                    .as_mut()
                    .expect("diagnostic timer requires diagnostics")
                    .push_decode(DecodeSelection {
                        occupied_rows: rows,
                        bucket: rung,
                        elapsed_ns,
                        steps: 1,
                    });
            }
            self.capture_decode_snapshots(program, rung)?;
            for &s in advance {
                self.pos[s] += 1;
            }
            Ok(out)
        }
    }

    /// Whether a deferred-read quantum may cover `feeds`.
    ///
    /// Every fed slot must be live, must carry no prefill cursor of its OWN, and must appear
    /// once. Note what is deliberately absent: any condition on a slot that is not fed. A
    /// slot still mid-prefill has produced no token, so the mux never feeds it, and
    /// `multi_step` advances nothing but the slots it is handed — a prefill cursor moves
    /// only when the host calls `prefill_chunk_rows` on a later tick. So a finished sequence
    /// may take a full quantum while a neighbour is still prefilling; the only thing the
    /// quantum changes for that neighbour is WHEN its next chunk is issued.
    ///
    /// `pf_pending` reports true for an out-of-range slot as well, which `live` already
    /// refuses — both are kept so neither can be the only bound.
    #[inline]
    fn multistep_feeds_armable(
        feeds: &[(usize, u32)],
        live: impl Fn(usize) -> bool,
        pf_pending: impl Fn(usize) -> bool,
    ) -> bool {
        !feeds.iter().enumerate().any(|(i, &(slot, _))| {
            !live(slot)
                || pf_pending(slot)
                || feeds[..i].iter().any(|&(previous, _)| previous == slot)
        })
    }

    #[cfg(test)]
    mod tests {
        use super::{
            body_respects_plan, cap_chunks_to_bodies, commit_mixed_prefill, commit_packed_prefill,
            invalidate_prefix_metadata, mixed_cursor_rows, mixed_pack_route,
            mixed_prefill_continuation_fits, mixed_prefill_padding_fits, multistep_feeds_armable,
            packable_prefill_step, parse_snapshot_tensors, slot_decode_position,
            snapshot_file_component, split_pack, split_pending_prefill, split_terminal_prefill,
            stage_parked, terminal_prefill_cursor, token_batch_host_step,
            token_batch_prefill_continuation_fits, AmdServe, PfCursor, DEFAULT_SNAPSHOT_TENSORS,
            MAX_SNAPSHOT_TENSORS,
        };
        use crate::exec::amd::ChunkStep;

        #[test]
        fn split_pack_fills_the_narrower_rung() {
            let rungs = [128, 512, 2048, 8192];
            assert_eq!(split_pack(&[1024; 4], &rungs), vec![2, 2]);
            assert_eq!(split_pack(&[1024; 3], &rungs), vec![2, 1]);
            assert_eq!(split_pack(&[1024; 6], &rungs), vec![6]);
            assert_eq!(split_pack(&[1024; 2], &rungs), vec![2]);
            assert_eq!(split_pack(&[4096, 1024], &rungs), vec![2]);
            assert_eq!(split_pack(&[300, 300], &rungs), vec![1, 1]);
            assert_eq!(split_pack(&[9000], &rungs), vec![1]);
        }

        #[test]
        fn a_body_runs_only_the_attention_kind_its_member_was_planned_on() {
            // Bodies 0..=3 are 128, 512, 2048 and 8192 rows; only the 8192 one is sparse (DSA),
            // and a sparse body admits a span only from 2048 keys deep.
            let sparse = |prog: usize| prog == 3;
            let at = |frontier: u32| move |prog: usize| !sparse(prog) || frontier >= 2048;
            // A 1,500-row tail at 65K prior that the tail-sparse retarget planned onto the sparse
            // 8192 program: the dense 2048 body would run it as dense attention over 65K keys.
            assert!(!body_respects_plan(2, Some(true), sparse, at(65_536)));
            assert!(body_respects_plan(3, Some(true), sparse, at(65_536)));
            // A dense chunk rides only a dense body.
            assert!(body_respects_plan(2, Some(false), sparse, at(65_536)));
            assert!(!body_respects_plan(3, Some(false), sparse, at(65_536)));
            // A sparse body never admits a span before 2048 keys; no planned chunk rides nothing.
            assert!(!body_respects_plan(3, Some(true), sparse, at(1024)));
            assert!(!body_respects_plan(2, None, sparse, at(0)));
        }

        #[test]
        fn middle_chunks_ride_the_body_span_without_an_extra_launch() {
            // The packet's ladder under the planner's own cover rule (ragged), and an 8192-row
            // body whose span is 8192 - 20 band rows.
            let buckets = [128u32, 512, 2048, 8192];
            let steps_of = |from: u32, to: u32| {
                crate::exec::amd::plan_chunks_cfg(&buckets, to - from, 416, true).map(|chunks| {
                    let mut c0 = from;
                    chunks
                        .into_iter()
                        .map(|ch| {
                            let step = ChunkStep {
                                prog: buckets.iter().position(|&b| b == ch).unwrap(),
                                c0,
                                clen: (to - c0).min(ch),
                            };
                            c0 += ch;
                            step
                        })
                        .collect::<Vec<_>>()
                })
            };
            let shape = |plan: &[ChunkStep]| {
                plan.iter()
                    .map(|s| (buckets[s.prog], s.c0, s.clen))
                    .collect::<Vec<_>>()
            };
            // `sparse`: the body admits a span only from 2048 keys deep, as the DSA body does.
            let capped = |n: u32, sparse: bool| {
                cap_chunks_to_bodies(
                    0,
                    n,
                    |a, b| steps_of(a, b),
                    |prog| buckets[prog],
                    |bucket, c0| (bucket == 8192 && (!sparse || c0 >= 2048)).then_some(8172),
                )
                .unwrap()
            };
            // Free: 20000 rows take three launches capped or not.
            assert_eq!(
                shape(&steps_of(0, 20000).unwrap()),
                [(8192, 0, 8192), (8192, 8192, 8192), (8192, 16384, 3616)]
            );
            assert_eq!(
                shape(&capped(20000, false)),
                [(8192, 0, 8172), (8192, 8172, 8172), (8192, 16344, 3656)]
            );
            // A sparse body cannot take the first chunk, so that chunk keeps its rows.
            assert_eq!(
                shape(&capped(20000, true)),
                [(8192, 0, 8192), (8192, 8192, 8172), (8192, 16364, 3636)]
            );
            // Binding: capping either chunk of 16384 rows would add a launch, so both run whole.
            assert_eq!(
                shape(&capped(16384, false)),
                shape(&steps_of(0, 16384).unwrap())
            );
            // Partial: 36 spare rows pay for one cap, not two; the second chunk runs whole.
            assert_eq!(
                shape(&capped(24540, false)),
                [(8192, 0, 8172), (8192, 8172, 8192), (8192, 16364, 8176)]
            );
            for n in [
                1, 2048, 8172, 8193, 16364, 16384, 20000, 24540, 24576, 40961, 65000, 79747,
            ] {
                for sparse in [false, true] {
                    let (plan, whole) = (capped(n, sparse), steps_of(0, n).unwrap());
                    assert_eq!(plan.len(), whole.len(), "{n} sparse={sparse}: extra launch");
                    assert_eq!(plan.first().map(|s| s.c0), Some(0));
                    assert!(
                        plan.windows(2).all(|w| w[0].c0 + w[0].clen == w[1].c0),
                        "{n}"
                    );
                    let last = plan.last().unwrap();
                    assert_eq!(last.c0 + last.clen, n);
                }
            }
        }

        /// §B1. The quantum is gated on the FED slots only. A slot that is still prefilling is
        /// never in the feed set (it has produced no token), and nothing about it may stop a
        /// finished sequence from taking a quantum — that refusal is what made decode pay a full
        /// host turnaround per token under continuous batching.
        #[test]
        fn a_neighbours_prefill_does_not_disarm_a_finished_slots_quantum() {
            // Slot 2 is mid-prefill: not live, cursor pending. Slots 0 and 1 are decoding.
            let live = |slot: usize| matches!(slot, 0 | 1);
            let pf_pending = |slot: usize| slot == 2;

            assert!(multistep_feeds_armable(&[(0, 7), (1, 9)], live, pf_pending));
            assert!(multistep_feeds_armable(&[(1, 9)], live, pf_pending));

            // The guards that DO apply, each on its own.
            assert!(!multistep_feeds_armable(
                &[(0, 7), (2, 1)],
                live,
                pf_pending
            ));
            assert!(!multistep_feeds_armable(
                &[(0, 7), (0, 7)],
                live,
                pf_pending
            ));
            assert!(!multistep_feeds_armable(&[(5, 7)], live, pf_pending));
            // A live slot whose own cursor is somehow still pending is refused.
            assert!(!multistep_feeds_armable(&[(0, 7)], live, |_| true));
            // An empty feed set arms vacuously; `decode_quantum` returns 0 for it.
            assert!(multistep_feeds_armable(&[], live, pf_pending));
        }

        #[test]
        fn a_prompt_finished_inside_a_token_batch_step_retires_and_decodes_from_its_end() {
            // Slot 0 finishes a 73-token prompt in this step, slot 1 decodes, slot 2 writes the
            // first 100 rows of a 300-token prompt.
            let short: Vec<u32> = (0..73).collect();
            let long: Vec<u32> = (0..300).collect();
            let cursor = |clen| PfCursor {
                steps: vec![ChunkStep {
                    prog: 0,
                    c0: 0,
                    clen,
                }],
                next: 0,
                frontier: 0,
                snap_after: None,
                resume: 0,
                arm: 0,
            };
            let mut pf = vec![Some(cursor(73)), None, Some(cursor(300))];
            let mut pos = vec![0, 40, 0];
            let mut live = vec![false, true, false];
            let mut pos_stage = vec![0, 40, 0];
            let members: [(usize, &[u32], u32); 2] = [(0, &short[..], 73), (2, &long[..], 100)];
            let retired = token_batch_host_step(
                &members,
                &[(0, 73), (2, 100)],
                &[(1, 7)],
                &mut pos_stage,
                &mut pf,
                &mut pos,
                &mut live,
                // The staging commit on device success: each frontier moves past its rows.
                |frontiers| {
                    frontiers[0] += 73;
                    frontiers[1] += 1;
                    frontiers[2] += 100;
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(retired.iter().map(|r| r.0).collect::<Vec<_>>(), [0]);
            assert!(pf[0].is_none() && live[0]);
            assert_eq!(
                slot_decode_position(pos[0], live[0], pf[0].as_ref(), false),
                73
            );
            pos[0] += 1; // one decode step
            assert_eq!(
                slot_decode_position(pos[0], live[0], pf[0].as_ref(), false),
                74
            );
            assert_eq!(pos[1], 41);
            assert!(!live[2]);
            assert_eq!(pf[2].as_ref().map(|c| c.frontier), Some(100));
        }

        #[test]
        #[ignore = "requires AMD packed assets in PLOW_GPU_ASSETS and a free GPU"]
        fn prefix_replay_survives_ring_wrap_idle_dispatch_and_unified_completion() {
            let assets = std::path::PathBuf::from(std::env::var("PLOW_GPU_ASSETS").unwrap());
            let mut e = AmdServe::load(
                &assets.join("model.pkt"),
                &assets.join("hsaco"),
                Some(&assets.join("checkpoint")),
            )
            .unwrap();
            assert!(e.prefix_cache, "prefix cache was not selected");
            assert!(e.batch >= 2, "decode batch is {}", e.batch);
            assert!(
                e.token_batch_rows(2, 1, 32).is_some(),
                "unified token batch has no bucket for two samples, one decode row, and 32 prefill rows"
            );
            let raw = std::fs::read(assets.join("model.pkt")).unwrap();
            let blob = crate::asset::devblob::DevBlob::parse_l2(&raw, true).unwrap();
            let ring = blob
                .decode_progs()
                .iter()
                .flat_map(|p| &p.insts)
                .filter(|d| d.op == packet::dev::DevOp::FlashDecode as u16 && d.i[4] > 0)
                .map(|d| d.i[3] as usize)
                .max()
                .expect("sliding ring");
            assert!(ring + 2048 < e.max_ctx);
            let prompt: Vec<u32> = (0..1024).map(|i| 100 + i % 97).collect();
            let long: Vec<u32> = (0..ring + 2048).map(|i| 100 + (i % 97) as u32).collect();
            let other = vec![150; 256];
            let mut token = e.prefill(1, &other).unwrap();
            let logits = |e: &AmdServe| {
                let engine = e.ranks.rank0();
                let row = engine.tensor_bytes("act.logits").unwrap() as usize / e.batch;
                let mut bytes = vec![0; row * 2];
                engine.read_tensor("act.logits", &mut bytes).unwrap();
                bytes[row..].to_vec()
            };
            let mut expected = None;
            for repeat in 0..2 {
                e.prepare_prefill_cursor(0, &prompt, u32::MAX).unwrap();
                while e.prefill_frontier(0) != Some(992) {
                    assert!(e
                        .prefill_chunked_at_most(0, &prompt, u32::MAX)
                        .unwrap()
                        .is_none());
                }
                assert_eq!(e.cached_rows(0), if repeat == 0 { 0 } else { 992 });
                let rows = e.token_batch_rows(2, 1, 32).unwrap();
                let mut out: Vec<(u32, u32)> = Vec::new();
                e.token_batch_step(rows, &[(1, token)], &[(0, &prompt, 32)], &mut out)
                    .unwrap();
                assert_eq!(out.iter().map(|o| o.0).collect::<Vec<_>>(), [1, 0]);
                token = out[0].1;
                let actual = (out[1].1, logits(&e));
                if let Some(expected) = &expected {
                    assert_eq!(&actual, expected);
                } else {
                    expected = Some(actual);
                }
                e.release(0);
                if repeat == 0 {
                    e.prefill(0, &long).unwrap();
                    assert_eq!(e.cached_rows(0), 992);
                    e.release(0);
                    for _ in 0..8 {
                        token = e.step(1, token).unwrap();
                    }
                }
            }
        }

        /// `Ranks::plan_span_at_most` on the GLM TP8 ladder without an engine: the same three
        /// calls (the ragged cover, the tail retarget, the step walk).
        fn glm_span(from: u32, to: u32, floor: Option<u32>) -> crate::Result<Vec<ChunkStep>> {
            const LADDER: [(usize, u32, bool); 4] = [
                (0, 128, false),
                (1, 512, false),
                (2, 2048, false),
                (3, 8192, true),
            ];
            let buckets: Vec<u32> = LADDER.iter().map(|l| l.1).collect();
            let mut chunks = crate::exec::amd::plan_chunks_capped(&buckets, to - from, 8192)?;
            if let Some(min_ctx) = floor {
                let dense = |w: u32| LADDER.iter().any(|l| l.1 == w && !l.2);
                super::retarget_dense_tail(&mut chunks, from, to, min_ctx, None, Some(8192), dense);
            }
            crate::exec::amd::chunk_steps_over(
                |w| LADDER.iter().find(|l| l.1 == w).map(|l| l.0),
                &chunks,
                from,
                to,
            )
        }

        const SPARSE: usize = 3;
        /// `exec::amd_sparse_mla::SPAN_MIN_PRIOR` (private there): the fewest prior keys a sparse
        /// span may start behind.
        const SPAN_MIN_PRIOR: u32 = 2047;

        fn contiguous(steps: &[ChunkStep], from: u32, to: u32) {
            assert_eq!(steps.first().map(|s| s.c0), Some(from));
            for w in steps.windows(2) {
                assert_eq!(w[0].c0 + w[0].clen, w[1].c0, "{steps:?}");
            }
            let last = steps.last().unwrap();
            assert_eq!(last.c0 + last.clen, to);
        }

        fn cursor(steps: Vec<ChunkStep>, next: usize, snap_after: Option<usize>) -> PfCursor {
            let frontier = steps[next].c0;
            PfCursor {
                steps,
                next,
                frontier,
                snap_after,
                resume: 0,
                arm: 0,
            }
        }

        #[test]
        fn a_shrunk_middle_chunk_runs_exactly_its_rows_and_at_deep_prior_on_the_sparse_bucket() {
            let plan = glm_span(0, 70_000, Some(16384)).unwrap();
            // Deep prior (32768): 1408 rows -> dense 2048 by size -> sparse 8192 at 1408 rows.
            let mut cur = cursor(plan.clone(), 4, None);
            super::shrink_pending_prefill(&mut cur, 1408, |a, b| glm_span(a, b, Some(16384)))
                .unwrap();
            assert_eq!(
                cur.steps[4],
                ChunkStep {
                    prog: SPARSE,
                    c0: 32768,
                    clen: 1408
                }
            );
            assert_eq!(
                cur.steps[5],
                ChunkStep {
                    prog: SPARSE,
                    c0: 34176,
                    clen: 6784
                }
            );
            assert_eq!(&cur.steps[6..], &plan[5..], "later chunks are untouched");
            contiguous(&cur.steps, 0, 70_000);
            // Shallow prior (8192 < floor): the same shrink stays on the dense 2048 rung.
            let mut cur = cursor(plan.clone(), 1, None);
            super::shrink_pending_prefill(&mut cur, 1408, |a, b| glm_span(a, b, Some(16384)))
                .unwrap();
            assert_eq!(
                cur.steps[1],
                ChunkStep {
                    prog: 2,
                    c0: 8192,
                    clen: 1408
                }
            );
            contiguous(&cur.steps, 0, 70_000);
            // The floor off: dense even at depth. A shrink to the whole chunk changes nothing.
            let mut cur = cursor(plan.clone(), 4, None);
            super::shrink_pending_prefill(&mut cur, 1408, |a, b| glm_span(a, b, None)).unwrap();
            assert_eq!(cur.steps[4].prog, 2);
            let mut cur = cursor(plan.clone(), 4, None);
            super::shrink_pending_prefill(&mut cur, 8192, |a, b| glm_span(a, b, Some(16384)))
                .unwrap();
            assert_eq!(cur.steps, plan);
        }

        /// Prefix publishes fire at chunk ends on the 16384-row block grid and at the prompt end;
        /// the snapshot at `snap_after`'s end. Repeated shrinks keep every original chunk end a
        /// chunk end, so both still fire at the same rows, and `snap_after` follows its step.
        #[test]
        fn repeated_shrinks_keep_publish_boundaries_and_the_snapshot_row() {
            for from in [0u32, 5000, 60_000] {
                let plan = glm_span(from, 81_000, Some(16384)).unwrap();
                let ends: Vec<u32> = plan.iter().map(|s| s.c0 + s.clen).collect();
                for snap in 0..plan.len() - 1 {
                    let boundary = ends[snap];
                    let mut cur = cursor(plan.clone(), 0, Some(snap));
                    let mut x = u64::from(from) + snap as u64 + 1;
                    while cur.next < cur.steps.len() {
                        x = x
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let n = [128, 700, 1408, 2560, 5000, 8192][(x >> 33) as usize % 6];
                        super::shrink_pending_prefill(&mut cur, n, |a, b| {
                            glm_span(a, b, Some(16384))
                        })
                        .unwrap();
                        let s = cur.steps[cur.next];
                        assert!(
                            s.clen <= n.max(1),
                            "ran {} rows of a {n}-row budget",
                            s.clen
                        );
                        if s.prog == SPARSE && s.clen <= 2048 && s.c0 + s.clen < 81_000 {
                            assert!(s.c0 >= SPAN_MIN_PRIOR, "{s:?}");
                        }
                        cur.frontier = s.c0 + s.clen;
                        cur.next += 1;
                    }
                    contiguous(&cur.steps, from, 81_000);
                    let new_ends: Vec<u32> = cur.steps.iter().map(|s| s.c0 + s.clen).collect();
                    for e in &ends {
                        assert!(new_ends.contains(e), "chunk end {e} lost: {new_ends:?}");
                    }
                    for b in (16384..81_000).step_by(16384).filter(|b| ends.contains(b)) {
                        assert!(new_ends.contains(&b), "publish boundary {b} lost");
                    }
                    let s = cur.steps[cur.snap_after.unwrap()];
                    assert_eq!(
                        s.c0 + s.clen,
                        boundary,
                        "snapshot moved (from {from}, snap {snap})"
                    );
                }
            }
        }

        #[test]
        fn dense_tail_pair_floor_keeps_small_shallow_tails_dense() {
            let dense = |b: u32| b < 8192;
            let pairs = Some(1_500_000);
            for (from, bucket, rows, moved) in [
                (2112, 512, 512, false),
                (2112, 2048, 2048, true),
                (4160, 128, 128, false),
                (4160, 512, 512, true),
                (6208, 128, 128, false),
                (60_000, 512, 271, true),
            ] {
                let mut plan = vec![bucket];
                let r = super::retarget_dense_tail(
                    &mut plan,
                    from,
                    from + rows,
                    2048,
                    pairs,
                    Some(8192),
                    dense,
                );
                assert_eq!(
                    (r, plan[0]),
                    (moved, if moved { 8192 } else { bucket }),
                    "prior {from} rows {rows}"
                );
            }
            let mut plan = vec![8192, 512];
            assert!(!super::retarget_dense_tail(
                &mut plan,
                0,
                8192 + 128,
                2048,
                pairs,
                Some(8192),
                dense
            ));
            assert!(super::retarget_dense_tail(
                &mut plan,
                0,
                8192 + 200,
                2048,
                pairs,
                Some(8192),
                dense
            ));
            let mut plan = vec![512];
            assert!(super::retarget_dense_tail(
                &mut plan,
                2112,
                2624,
                2048,
                None,
                Some(8192),
                dense
            ));
        }

        #[test]
        fn dense_tail_moves_to_the_sparse_bucket_only_past_the_context_floor() {
            let dense = |b: u32| b < 8192;
            // 70k prompt from row 0: 8 full chunks, 4464-row tail — already sparse, untouched.
            let mut plan = vec![8192; 8];
            plan.push(8192);
            assert!(!super::retarget_dense_tail(
                &mut plan,
                0,
                u32::MAX,
                16384,
                None,
                Some(8192),
                dense
            ));
            // 464-row tail behind 65k of prior rows: dense 512 → sparse 8192.
            let mut plan = vec![8192, 8192, 8192, 8192, 8192, 8192, 8192, 8192, 512];
            assert!(super::retarget_dense_tail(
                &mut plan,
                0,
                u32::MAX,
                16384,
                None,
                Some(8192),
                dense
            ));
            assert_eq!(plan.last(), Some(&8192));
            // A prefix-cache resume counts as prior context.
            let mut plan = vec![512];
            assert!(super::retarget_dense_tail(
                &mut plan,
                60_000,
                u32::MAX,
                16384,
                None,
                Some(8192),
                dense
            ));
            assert_eq!(plan, [8192]);
            // Below the floor the smallest bucket stays.
            let mut plan = vec![2048, 512];
            assert!(!super::retarget_dense_tail(
                &mut plan,
                0,
                u32::MAX,
                16384,
                None,
                Some(8192),
                dense
            ));
            assert_eq!(plan, [2048, 512]);
            // No sparse bucket compiled, or a cap that excludes it: nothing moves.
            let mut plan = vec![512];
            assert!(!super::retarget_dense_tail(
                &mut plan,
                60_000,
                u32::MAX,
                16384,
                None,
                None,
                dense
            ));
            assert!(!super::retarget_dense_tail(
                &mut [],
                60_000,
                u32::MAX,
                16384,
                None,
                Some(8192),
                dense
            ));
        }

        #[test]
        fn token_batch_suffix_uses_only_real_rows_at_the_context_boundary() {
            let frontier = 16_384 - 512;
            assert!(token_batch_prefill_continuation_fits(
                frontier, 512, 1024, 16_512
            ));
            assert!(!mixed_prefill_continuation_fits(
                frontier, 1024, 512, 1024, 16_512
            ));
        }

        /// A DSA packet (key pool 4) snapshots and arms only on pool boundaries, and a snapshot
        /// that already sits off one is a miss rather than a rounded-down resume: the carried
        /// state was taken at that row. Residues 0..4 of a 4096-row prompt all arm at 4096.
        #[test]
        fn prefix_plan_keeps_arms_on_the_dsa_pool_and_never_rounds_a_resume_down() {
            let p: Vec<u32> = (0..4098).collect();
            let next: Vec<u32> = (0..4104).collect();
            // Cold end arm over 4098 rows: the arm lands on 4096, the straddlers run as a tail.
            assert_eq!(
                super::prefix_plan(&[], 0, false, &p, true, false, 4),
                (0, 4096)
            );
            // A legacy snapshot at 4098 never resumes there; the prompt re-arms aligned.
            assert_eq!(
                super::prefix_plan(&p, 4098, true, &next, true, false, 4),
                (0, 4096)
            );
            assert_eq!(
                super::prefix_plan(&p, 4098, true, &p, true, true, 4),
                (0, 4096)
            );
            // The aligned snapshot resumes, including a whole-prompt end hit.
            assert_eq!(
                super::prefix_plan(&p, 4096, true, &next, true, false, 4),
                (4096, 0)
            );
            let q: Vec<u32> = (0..4096).collect();
            assert_eq!(
                super::prefix_plan(&q, 4096, true, &q, true, true, 4),
                (4096, 0)
            );
            for r in 0..4u32 {
                let pr: Vec<u32> = (0..4096 + r).collect();
                assert_eq!(
                    super::prefix_plan(&[], 0, false, &pr, true, false, 4),
                    (0, 4096)
                );
                assert_eq!(
                    super::prefix_plan(&[], 0, false, &pr, false, false, 4),
                    (0, (4095 + r) / 32 * 32)
                );
            }
            // Alignment 1 is the identity on the end arm.
            assert_eq!(
                super::prefix_plan(&[], 0, false, &p, true, false, 1),
                (0, 4098)
            );
        }

        #[test]
        fn prefix_admission_preserves_replay_row_and_rejects_evicted_or_changed_state() {
            let prompt: Vec<u32> = (0..1024).collect();
            assert_eq!(
                super::prefix_plan(&[], 0, false, &prompt, false, false, 1),
                (0, 992)
            );
            assert_eq!(
                super::prefix_plan(&prompt, 992, true, &prompt, false, false, 1),
                (992, 0)
            );
            assert_eq!(
                super::prefix_plan(&prompt, 992, false, &prompt, false, false, 1),
                (0, 1023)
            );
            let mut changed = prompt.clone();
            changed[0] = 9999;
            assert_eq!(
                super::prefix_plan(&prompt, 992, true, &changed, false, false, 1),
                (0, 992)
            );
            assert_eq!(
                super::prefix_plan(&prompt, 992, true, &prompt[..128], false, false, 1),
                (0, 0)
            );
            assert_eq!(
                super::prefix_plan(&[], 0, false, &prompt[..1], false, false, 1),
                (0, 0)
            );
            assert_eq!(
                super::prefix_plan(&[], 0, false, &prompt, true, false, 1),
                (0, 1024)
            );
            let next: Vec<u32> = (0..1030).collect();
            assert_eq!(
                super::prefix_plan(&prompt, 1024, true, &next, true, false, 1),
                (1024, 0)
            );
            assert_eq!(
                super::prefix_plan(&prompt, 1024, true, &prompt, true, false, 1),
                (0, 1024)
            );
            assert_eq!(
                super::prefix_plan(&next, 1030, true, &prompt, true, false, 1),
                (0, 1024)
            );
            assert_eq!(
                super::prefix_plan(&next, 1030, true, &next[..600], true, false, 1),
                (0, 600)
            );
            // An end arm that kept its first token: the identical prompt resumes at its end, a
            // continuation still resumes there, a shorter prefix still runs cold.
            assert_eq!(
                super::prefix_plan(&prompt, 1024, true, &prompt, true, true, 1),
                (1024, 0)
            );
            assert_eq!(
                super::prefix_plan(&prompt, 1024, true, &next, true, true, 1),
                (1024, 0)
            );
            assert_eq!(
                super::prefix_plan(&next, 1024, true, &prompt, true, true, 1),
                (1024, 0)
            );
            assert_eq!(
                super::prefix_plan(&prompt, 1024, false, &prompt, true, true, 1),
                (0, 1024)
            );
            assert_eq!(
                super::prefix_plan(&prompt, 1024, true, &prompt[..1000], true, true, 1),
                (0, 1000)
            );
            assert_eq!(
                super::prefix_plan(&prompt, 1024, true, &changed, true, true, 1),
                (0, 1024)
            );
        }

        #[test]
        fn retired_slots_keep_idle_writes_beyond_the_cached_prefix() {
            let cur = PfCursor {
                steps: vec![],
                next: 0,
                frontier: 1024,
                snap_after: None,
                resume: 992,
                arm: 0,
            };
            assert_eq!(super::retired_prefix_position(0, Some(&cur), 4096), 1024);
            assert_eq!(super::retired_prefix_position(1200, None, 4096), 1200);
            assert_eq!(super::retired_prefix_position(4096, None, 4096), 4095);
            assert_eq!(super::slot_decode_position(1200, false, None, true), 1200);
            assert_eq!(super::slot_decode_position(1200, false, None, false), 0);
            assert_eq!(
                super::slot_decode_position(0, false, Some(&cur), true),
                1024
            );
        }

        #[test]
        fn terminal_prefill_split_preserves_frontier_and_original_bucket() {
            let mut cur = PfCursor {
                steps: vec![ChunkStep {
                    prog: 7,
                    c0: 4096,
                    clen: 128,
                }],
                next: 0,
                frontier: 4096,
                snap_after: None,
                resume: 0,
                arm: 0,
            };
            split_terminal_prefill(&mut cur);
            split_terminal_prefill(&mut cur);
            assert_eq!(cur.steps.len(), 2);
            assert_eq!(cur.frontier, 4096);
            assert_eq!(
                cur.steps[0],
                ChunkStep {
                    prog: 7,
                    c0: 4096,
                    clen: 127
                }
            );
            assert_eq!(
                cur.steps[1],
                ChunkStep {
                    prog: 7,
                    c0: 4223,
                    clen: 1
                }
            );
            assert!(!terminal_prefill_cursor(&cur, 4224));
            commit_mixed_prefill(&mut cur, 127);
            assert!(terminal_prefill_cursor(&cur, 4224));
            assert!(!terminal_prefill_cursor(&cur, 4223));
            cur.snap_after = Some(1);
            assert!(!terminal_prefill_cursor(&cur, 4224));
        }

        #[test]
        fn terminal_prefill_split_preserves_snapshot_boundaries() {
            let mut cur = PfCursor {
                steps: vec![ChunkStep {
                    prog: 3,
                    c0: 0,
                    clen: 128,
                }],
                next: 0,
                frontier: 0,
                snap_after: Some(0),
                resume: 0,
                arm: 128,
            };
            split_terminal_prefill(&mut cur);
            assert_eq!(cur.steps.len(), 1);
            assert_eq!(cur.steps[0].clen, 128);
            assert_eq!(cur.snap_after, Some(0));
            assert!(!terminal_prefill_cursor(&cur, 128));
        }

        #[test]
        fn packet_trace_paths_cover_single_and_all_tp_ranks() {
            assert_eq!(
                AmdServe::packet_trace_paths(std::path::Path::new("trace"), 8, false),
                [std::path::PathBuf::from("trace")]
            );
            assert_eq!(
                AmdServe::packet_trace_paths(std::path::Path::new("trace"), 3, true),
                [
                    std::path::PathBuf::from("trace.rk0"),
                    std::path::PathBuf::from("trace.rk1"),
                    std::path::PathBuf::from("trace.rk2"),
                ]
            );
        }

        #[test]
        fn snapshot_tensor_list_is_bounded_and_uses_compatibility_default() {
            assert_eq!(
                parse_snapshot_tensors(None).unwrap().join(","),
                DEFAULT_SNAPSHOT_TENSORS
            );
            assert_eq!(
                parse_snapshot_tensors(Some(" act.logits, act.x ")).unwrap(),
                ["act.logits", "act.x"]
            );
            assert!(parse_snapshot_tensors(Some("act.x,,act.logits")).is_err());
            assert!(parse_snapshot_tensors(Some("act.x,act.x")).is_err());
            assert!(parse_snapshot_tensors(Some("act/a,act:a")).is_err());
            let too_many = (0..=MAX_SNAPSHOT_TENSORS)
                .map(|i| format!("act.{i}"))
                .collect::<Vec<_>>()
                .join(",");
            assert!(parse_snapshot_tensors(Some(&too_many)).is_err());
        }

        #[test]
        fn snapshot_tensor_names_cannot_create_subdirectories() {
            assert_eq!(snapshot_file_component("act/a:b"), "act_a_b");
        }

        #[test]
        fn snapshot_write_errors_are_not_swallowed() {
            let dir = std::env::temp_dir()
                .join(format!("plow-snapshot-write-test-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            assert!(super::write_snapshot(dir.clone(), b"snapshot").is_err());
            std::fs::remove_dir(dir).unwrap();
        }

        #[test]
        fn snapshot_writes_never_overwrite_an_existing_tick() {
            let path = std::env::temp_dir().join(format!(
                "plow-snapshot-create-new-test-{}",
                std::process::id()
            ));
            super::write_snapshot(path.clone(), b"first").unwrap();
            let err = super::write_snapshot(path.clone(), b"second").unwrap_err();
            match err {
                crate::RuntimeError::Io { source, .. } => {
                    assert_eq!(source.kind(), std::io::ErrorKind::AlreadyExists)
                }
                other => panic!("unexpected snapshot error: {other}"),
            }
            assert_eq!(std::fs::read(&path).unwrap(), b"first");
            std::fs::remove_file(path).unwrap();
        }

        #[test]
        fn shrinking_a_pending_prefill_step_preserves_the_snapshot_boundary() {
            let mut cur = PfCursor {
                steps: vec![ChunkStep {
                    prog: 3,
                    c0: 0,
                    clen: 8,
                }],
                next: 0,
                frontier: 0,
                snap_after: Some(0),
                resume: 0,
                arm: 8,
            };
            split_pending_prefill(
                &mut cur,
                vec![
                    ChunkStep {
                        prog: 1,
                        c0: 0,
                        clen: 4,
                    },
                    ChunkStep {
                        prog: 1,
                        c0: 4,
                        clen: 4,
                    },
                ],
            );
            assert_eq!(cur.steps.len(), 2);
            assert_eq!(cur.snap_after, Some(1));
        }

        #[test]
        fn packed_cursor_commit_advances_all_selected_rows_together() {
            let step0 = ChunkStep {
                prog: 2,
                c0: 0,
                clen: 3,
            };
            let step1 = ChunkStep {
                prog: 2,
                c0: 4,
                clen: 2,
            };
            let cursor = |step| {
                Some(PfCursor {
                    steps: vec![step, ChunkStep { c0: 8, ..step }],
                    next: 0,
                    frontier: step.c0,
                    snap_after: None,
                    resume: 0,
                    arm: 0,
                })
            };
            let mut cursors = vec![cursor(step0), None, cursor(step1)];
            commit_packed_prefill(&mut cursors, &[(0, step0), (2, step1)]);
            assert_eq!(cursors[0].as_ref().unwrap().next, 1);
            assert_eq!(cursors[0].as_ref().unwrap().frontier, 3);
            assert_eq!(cursors[2].as_ref().unwrap().next, 1);
            assert_eq!(cursors[2].as_ref().unwrap().frontier, 6);
            assert!(cursors[1].is_none());
        }

        #[test]
        fn a_full_width_pack_runs_its_prefill_alone_when_decode_rows_overflow_every_rung() {
            // Programs 0..=3 are the 128, 512, 2048 and 8192 rungs, 64 spans each.
            let width = |p: usize| [128u32, 512, 2048, 8192].get(p).copied();
            let limit = |_| 64;
            // 8192 prefill rows fill the widest rung: no rung covers them plus a decode row.
            assert_eq!(
                mixed_pack_route(None, Some(3), 9, width, limit),
                Some((3, false))
            );
            assert_eq!(
                mixed_pack_route(Some(3), Some(3), 9, width, limit),
                Some((3, true))
            );
            assert_eq!(
                mixed_pack_route(Some(3), Some(2), 9, width, limit),
                Some((2, false))
            );
            assert_eq!(
                mixed_pack_route(Some(3), Some(3), 65, width, limit),
                Some((3, false))
            );
            assert_eq!(
                mixed_pack_route(Some(3), None, 9, width, limit),
                Some((3, true))
            );
            assert_eq!(mixed_pack_route(None, None, 9, width, limit), None);
        }

        #[test]
        fn packed_prefill_eligibility_excludes_final_snapshot_and_oversized_steps() {
            let step = ChunkStep {
                prog: 2,
                c0: 4,
                clen: 3,
            };
            let cursor = |next, snap_after| PfCursor {
                steps: vec![step, ChunkStep { c0: 7, ..step }],
                next,
                frontier: 4,
                snap_after,
                resume: 0,
                arm: 0,
            };
            for terminal in [false, true] {
                assert_eq!(
                    packable_prefill_step(&cursor(0, None), 3, terminal),
                    Some(step)
                );
                assert_eq!(packable_prefill_step(&cursor(0, None), 2, terminal), None);
                assert_eq!(
                    packable_prefill_step(&cursor(0, Some(0)), 3, terminal),
                    None
                );
            }
            assert_eq!(packable_prefill_step(&cursor(1, None), 3, false), None);
            // A span-sampling tail packs the final chunk, end-arm snapshot included.
            let last = ChunkStep { c0: 7, ..step };
            assert_eq!(packable_prefill_step(&cursor(1, None), 3, true), Some(last));
            assert_eq!(
                packable_prefill_step(&cursor(1, Some(1)), 3, true),
                Some(last)
            );
            assert_eq!(packable_prefill_step(&cursor(1, Some(1)), 3, false), None);
        }

        #[test]
        fn mixed_prefill_padding_near_context_end_requires_isolated_fallback() {
            assert!(mixed_prefill_padding_fits(0, 1023, 8192));
            assert!(mixed_prefill_padding_fits(7900, 127, 8192));
            assert!(!mixed_prefill_padding_fits(7900, 1023, 8192));
            assert!(!mixed_prefill_padding_fits(8192, 1, 8192));
            assert!(!mixed_prefill_padding_fits(u32::MAX, 2, usize::MAX));
        }

        #[test]
        fn mixed_prefill_retained_bucket_near_context_end_requires_isolated_fallback() {
            assert!(mixed_prefill_padding_fits(7680, 127, 8192));
            assert!(!mixed_prefill_continuation_fits(7680, 127, 511, 512, 8192));
            assert!(mixed_prefill_continuation_fits(7553, 127, 511, 512, 8192));
            assert!(mixed_prefill_continuation_fits(0, 1023, 1024, 1024, 8192));
            assert!(!mixed_prefill_continuation_fits(0, 1023, 1024, 1024, 1024));
            assert!(!mixed_prefill_continuation_fits(
                u32::MAX - 1,
                1,
                2,
                2,
                usize::MAX
            ));
        }

        #[test]
        fn mixed_cursor_continuations_preserve_final_sampling_and_snapshot_boundaries() {
            let mut cur = PfCursor {
                steps: vec![ChunkStep {
                    prog: 2,
                    c0: 2048,
                    clen: 512,
                }],
                next: 0,
                frontier: 2048,
                snap_after: None,
                resume: 0,
                arm: 0,
            };
            assert_eq!(mixed_cursor_rows(&cur, 2560, 1024), 511);
            commit_mixed_prefill(&mut cur, 127);
            assert_eq!(cur.frontier, 2175);
            assert_eq!(
                cur.steps[0],
                ChunkStep {
                    prog: 2,
                    c0: 2175,
                    clen: 385
                }
            );
            assert_eq!(mixed_cursor_rows(&cur, 2560, 1024), 384);
            commit_mixed_prefill(&mut cur, 384);
            assert_eq!(cur.next, 0);
            assert_eq!(cur.steps[0].clen, 1);
            assert_eq!(mixed_cursor_rows(&cur, 2560, 1024), 0);
            assert_eq!(mixed_cursor_rows(&cur, 3000, 128), 1);
            cur.snap_after = Some(0);
            assert_eq!(mixed_cursor_rows(&cur, 3000, 128), 0);
            cur.snap_after = None;
            commit_mixed_prefill(&mut cur, 1);
            assert_eq!(cur.next, 1);
            assert_eq!(cur.frontier, 2560);
        }

        #[test]
        fn parked_rows_follow_the_advance_set_not_liveness() {
            let mut parked = vec![0; 4];
            stage_parked(&mut parked, &[2]);
            assert_eq!(parked, [1, 1, 0, 1]);

            stage_parked(&mut parked, &[0, 1, 2, 3]);
            assert_eq!(parked, [0, 0, 0, 0]);

            stage_parked(&mut parked, &[]);
            assert_eq!(parked, [1, 1, 1, 1]);
        }

        #[test]
        fn dense_exact_twin_counts_and_parks_only_rows_outside_advance() {
            use crate::exec::kvrow::decode_dense_exact;
            // Slot 0 decodes at 2047 keys, slot 1 is mid-chunked-prefill at frontier 4096, slot 2
            // retains a 3000-row prefix, slot 3 is idle.
            let mut kvlen = vec![
                slot_decode_position(2046, true, None, true) + 1,
                4097,
                slot_decode_position(3000, false, None, true) + 1,
                slot_decode_position(0, false, None, true) + 1,
            ];
            let mut parked = vec![0; 4];
            stage_parked(&mut parked, &[0]);
            assert!(!decode_dense_exact(&kvlen, &[], 2048));
            assert!(decode_dense_exact(&kvlen, &parked, 2048));
            super::park_kvlen(&mut kvlen, &parked);
            assert_eq!(kvlen, [2047, 1, 1, 1]);
            kvlen[0] = 2049;
            assert!(!decode_dense_exact(&kvlen, &parked, 2048));
        }

        #[test]
        fn prefix_miss_is_ineligible_even_if_prefill_is_cancelled() {
            let mut cached = vec![vec![1, 2, 3], vec![4, 5, 6]];
            let mut snap_at = vec![2, 3];
            invalidate_prefix_metadata(true, &mut cached, &mut snap_at, 1);
            assert!(cached[1].is_empty());
            assert_eq!(snap_at, [2, 0]);
        }

        #[test]
        fn prefix_invalidation_is_inert_when_the_cache_is_disabled() {
            let mut cached = vec![vec![1, 2, 3]];
            let mut snap_at = vec![2];
            invalidate_prefix_metadata(false, &mut cached, &mut snap_at, 0);
            assert_eq!(cached, [vec![1, 2, 3]]);
            assert_eq!(snap_at, [2]);
        }
    }
}

#[cfg(feature = "hsa")]
impl SeqEngine for AmdServe {
    fn kv_image_key(&self) -> Option<String> {
        AmdServe::kv_image_key(self)
    }
    fn export_kv_image(
        &mut self,
        slot: usize,
        n: u32,
        out: &mut crate::serve::pd::KvBytes,
    ) -> crate::Result<()> {
        AmdServe::export_kv_image(self, slot, n, out)
    }
    fn export_kv_image_stream(
        &mut self,
        slot: usize,
        n: u32,
        out: &mut crate::serve::pd::KvBytes,
        publish: &mut dyn FnMut(crate::serve::pd::KvBytes),
    ) -> crate::Result<()> {
        AmdServe::export_kv_image_stream(self, slot, n, out, publish)
    }
    fn import_kv_image(
        &mut self,
        slot: usize,
        prompt: &[u32],
        image: &crate::serve::pd::KvBytes,
        first_token: u32,
    ) -> crate::Result<()> {
        AmdServe::import_kv_image(self, slot, prompt, image, first_token)
    }
    fn stop_ids(&self) -> &Arc<Vec<u32>> {
        AmdServe::stop_ids(self)
    }
    fn batch(&self) -> usize {
        AmdServe::batch(self)
    }
    fn bind_engine_thread(&self) {
        AmdServe::bind_engine_thread(self)
    }
    fn release(&mut self, slot: usize) {
        AmdServe::release(self, slot)
    }
    fn prefill_turn(&self) -> usize {
        AmdServe::prefill_turn(self)
    }
    fn advance_prefill_turn(&mut self, slot: usize) {
        AmdServe::advance_prefill_turn(self, slot)
    }
    fn prefill_prog_t(&self, prog: usize) -> Option<u32> {
        AmdServe::prefill_prog_t(self, prog)
    }
    fn packed_prefill_span_limit(&self, prog: usize) -> u32 {
        AmdServe::packed_prefill_span_limit(self, prog)
    }
    fn packable_prefill_span(
        &self,
        slot: usize,
        max_rows: u32,
    ) -> Option<packet::dev::PrefillSpan> {
        AmdServe::packable_prefill_span(self, slot, max_rows)
    }
    fn advance_packed_prefill(&mut self, members: &[(usize, &[u32])]) -> crate::Result<()> {
        AmdServe::advance_packed_prefill(self, members)
    }
    fn take_packed_tokens(&mut self) -> Vec<(usize, u32)> {
        AmdServe::take_packed_tokens(self)
    }
    fn mixed_pack_ready(&self) -> bool {
        AmdServe::mixed_pack_ready(self)
    }
    fn shrink_prefill_chunk(&mut self, slot: usize, rows: u32) -> crate::Result<()> {
        AmdServe::shrink_prefill_chunk(self, slot, rows)
    }
    fn pack_pays(&self, rows: &[u32]) -> bool {
        AmdServe::pack_pays(self, rows)
    }
    fn pack_groups(&self, rows: &[u32]) -> Vec<usize> {
        AmdServe::pack_groups(self, rows)
    }
    fn advance_packed_mixed(
        &mut self,
        members: &[(usize, &[u32])],
        feeds: &[(usize, u32)],
        output: &mut [u32],
    ) -> crate::Result<bool> {
        AmdServe::advance_packed_mixed(self, members, feeds, output)
    }
    fn prefill_frontier(&self, slot: usize) -> Option<usize> {
        AmdServe::prefill_frontier(self, slot)
    }
    fn next_prefill_rows(&self, slot: usize) -> Option<u32> {
        AmdServe::next_prefill_rows(self, slot)
    }
    fn step_backend(&self) -> crate::sched::step::Backend {
        AmdServe::step_backend(self)
    }
    fn cached_rows(&self, slot: usize) -> usize {
        AmdServe::cached_rows(self, slot)
    }
    fn logits_row(&self, slot: usize, out: &mut Vec<f32>) -> bool {
        AmdServe::logits_row(self, slot, out)
    }
    fn host_sampling(&self) -> bool {
        AmdServe::host_sampling(self)
    }
    fn prefill_chunked_at_most(
        &mut self,
        slot: usize,
        prompt: &[u32],
        tick_max_bucket: u32,
    ) -> crate::Result<Option<u32>> {
        AmdServe::prefill_chunked_at_most(self, slot, prompt, tick_max_bucket)
    }
    fn prefill_chunk_rows(
        &mut self,
        slot: usize,
        prompt: &[u32],
        tick_max_bucket: u32,
        rows: u32,
    ) -> crate::Result<(Option<u32>, Option<crate::sched::slo::Ran>)> {
        AmdServe::prefill_chunk_rows(self, slot, prompt, tick_max_bucket, Some(rows))
    }
    fn prefill_ladder(&self) -> Vec<(u32, bool)> {
        AmdServe::prefill_ladder(self)
    }
    fn multistep_quantum(&self, feeds: &[(usize, u32)], requested: usize) -> Option<usize> {
        AmdServe::multistep_quantum(self, feeds, requested)
    }
    fn multi_step(
        &mut self,
        feeds: &[(usize, u32)],
        quantum: usize,
        out: &mut Vec<u32>,
    ) -> crate::Result<usize> {
        AmdServe::multi_step(self, feeds, quantum, out)
    }
    fn mixed_step_rows(&self, decode_rows: usize, prefill_rows: usize) -> Option<u32> {
        AmdServe::mixed_step_rows(self, decode_rows, prefill_rows)
    }
    fn mixed_prefill_rows(&self, slot: usize, prompt: &[u32], max_rows: u32) -> u32 {
        AmdServe::mixed_prefill_rows(self, slot, prompt, max_rows)
    }
    fn mixed_prefill_fits(&self, slot: usize, prefill_capacity: u32) -> bool {
        AmdServe::mixed_prefill_fits(self, slot, prefill_capacity)
    }
    fn prepare_packed_prefill_slot(
        &mut self,
        slot: usize,
        prompt: &[u32],
        max_rows: u32,
    ) -> crate::Result<()> {
        AmdServe::prepare_packed_prefill_slot(self, slot, prompt, max_rows)
    }
    fn prepare_prefill_slot(
        &mut self,
        slot: usize,
        prompt: &[u32],
        max_rows: u32,
    ) -> crate::Result<()> {
        AmdServe::prepare_prefill_slot(self, slot, prompt, max_rows)
    }
    fn terminal_prefill_ready(&self, slot: usize, prompt: &[u32]) -> bool {
        AmdServe::terminal_prefill_ready(self, slot, prompt)
    }
    fn finish_prefill_batch(
        &mut self,
        feeds: &[(usize, u32)],
        members: &[(usize, &[u32])],
    ) -> crate::Result<Vec<(usize, u32)>> {
        AmdServe::finish_prefill_batch(self, feeds, members)
    }
    fn mixed_step(
        &mut self,
        rows: u32,
        feeds: &[(usize, u32)],
        members: &[(usize, &[u32], u32)],
        output: &mut [u32],
    ) -> crate::Result<()> {
        AmdServe::mixed_step(self, rows, feeds, members, output)
    }
    fn token_batch_rows(
        &self,
        sample_rows: usize,
        decode_rows: usize,
        prefill_rows: usize,
    ) -> Option<u32> {
        AmdServe::token_batch_rows(self, sample_rows, decode_rows, prefill_rows)
    }
    fn token_batch_prefill_capacity(&self, rows: u32, decode_rows: usize) -> u32 {
        AmdServe::token_batch_prefill_capacity(self, rows, decode_rows)
    }
    fn token_batch_prefill_rows(&self, slot: usize, prompt: &[u32], max_rows: u32) -> u32 {
        AmdServe::token_batch_prefill_rows(self, slot, prompt, max_rows)
    }
    fn token_batch_prefill_fits(&self, slot: usize, prefill_capacity: u32) -> bool {
        AmdServe::token_batch_prefill_fits(self, slot, prefill_capacity)
    }
    fn token_batch_member_fits_body(&self, slot: usize, rows: u32) -> bool {
        AmdServe::token_batch_member_fits_body(self, slot, rows)
    }
    fn token_batch_step(
        &mut self,
        rows: u32,
        feeds: &[(usize, u32)],
        members: &[(usize, &[u32], u32)],
        output: &mut Vec<(u32, u32)>,
    ) -> crate::Result<()> {
        AmdServe::token_batch_step(self, rows, feeds, members, output)
    }
    fn step_batch(&mut self, feeds: &[(usize, u32)]) -> crate::Result<Vec<(usize, u32)>> {
        AmdServe::step_batch(self, feeds)
    }
}
