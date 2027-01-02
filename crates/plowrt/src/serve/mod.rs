//! §G OpenAI-compatible API server.

pub mod admin;
pub mod auth;
pub mod bench;
pub mod chat;
pub mod completion;
pub mod config;
pub mod cosched;
#[cfg(feature = "cpu")]
pub mod cpu_serve;
#[cfg(feature = "cuda")]
pub mod cuda_group;
pub mod deadlines;
pub mod dp;
/// The loaded device engine behind a slug, as one type over both backends —
/// the seam that lets `serve` stop being CUDA-only.
#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
pub mod engine;
#[cfg(test)]
mod golden_tests;
/// The CPU prefill-head pool: the twin packet and the cores reserved for it.
// Allowed dead until the mux drives it.
#[cfg(feature = "cpu")]
#[allow(dead_code)]
pub mod head;
pub mod logprobs;
#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
pub mod manager;
pub mod mm;
pub mod models;
pub mod mux;
pub mod openai;
pub mod overload;
pub mod pd;
pub mod placement;
pub mod policy;
#[cfg(feature = "cpu")]
pub mod portable;
#[cfg(feature = "cpu")]
pub mod prefix_store;
pub mod reasoning;
pub mod reply_guard;
pub mod residency_contract;
pub mod response_format;
pub mod session;
#[cfg(all(test, any(feature = "hsa", feature = "cpu", feature = "cuda")))]
mod step_lowering_tests;
pub mod stream;
pub mod template;
pub mod think;
pub mod tokenize;
pub mod tools;
pub mod turns;

use std::sync::Arc;

use axum::routing::{get, post};
use axum::Router;
use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;

use crate::asset::{Bucket, BucketKey, Phase};
use crate::device::cpu::StepObserver;
use crate::exec::host::HostExecutor;
use crate::exec::indirection::IndirectionTable;
use crate::exec::ExecutorSet;
use crate::obs::trace::{TaskSpan, Timeline};
use crate::obs::Metrics;
use crate::orch::Registry;
use crate::sched::{batching, Scheduler};
use crate::text::sample::{self, SamplingParams};
use crate::{Result, RuntimeError};

/// Per-request generation controls, built from the API request.
#[derive(Clone, Debug)]
pub struct GenParams {
    pub max_tokens: usize,
    pub params: SamplingParams,
    /// Suppress the model's eos/stop set so generation runs to `max_tokens`.
    /// vLLM's `ignore_eos`; `vllm bench serve` sets it for the synthetic
    /// datasets so every request emits exactly `--random-output-len` tokens.
    /// Without it a benchmark measures a mix of short and capped responses and
    /// under-reports steady-state throughput (measured: 161 vs 512 tokens per
    /// request on the same prompts, i.e. 3.2x the prefill churn per output
    /// token). Default `false` — normal serving is unchanged.
    pub ignore_eos: bool,
    /// OpenAI `stop`. Generation ends at the first match and the matched text
    /// is withheld. Previously the request field was not even parsed, so a
    /// LangChain agent relying on `stop` to end a ReAct step over-generated and
    /// then mis-parsed its own output.
    pub stop: Vec<String>,
    /// OpenAI `seed`, mixed into the sampling draw for reproducibility.
    pub seed: Option<u64>,
    /// vLLM `min_tokens`: neither the eos set nor a `stop` string may end this
    /// request before it has produced this many tokens.
    pub min_tokens: usize,
    /// vLLM `stop_token_ids`: request-supplied ids that end generation, on top
    /// of the checkpoint's own eos set.
    pub stop_token_ids: Vec<u32>,
    /// Stream text with special tokens kept: tool-call markers are special tokens in most
    /// vocabularies, and the chat handler parses them before stripping the rest.
    pub keep_special_tokens: bool,
    /// The prompt's tokens before its last message, if its engine keeps copies of conversations.
    pub history: Option<usize>,
    /// Thinking budget / reply cap; the mux commits every token through it.
    pub think: Option<Box<crate::serve::think::ThinkCtl>>,
    /// `response_format`'s grammar: masks each step's row and advances on each token
    /// (`params.guided` routes the row to the host sampler that applies it).
    #[cfg(feature = "hf-tokenizer")]
    pub guide: Option<Box<crate::text::guided::Guide>>,
}

/// The generation budget of a request that named none: the default, capped to the context the
/// prompt leaves (as vLLM does), so a long prompt is served instead of refused for a budget the
/// client never asked for.
pub(crate) fn default_max_tokens(default: usize, max_ctx: Option<usize>, n_prompt: usize) -> usize {
    match max_ctx {
        Some(ctx) if n_prompt < ctx => default.min(ctx - n_prompt),
        _ => default,
    }
}

/// Refuse up front a request whose prompt plus budget cannot fit the context. The CUDA engine
/// refuses it at seating; the AMD batch only noticed when the slot's position ran past the
/// context, and that failed every request in the batch.
pub(crate) fn context_overflow(
    max_ctx: Option<usize>,
    n_prompt: usize,
    max_tokens: usize,
) -> Option<RuntimeError> {
    let ctx = max_ctx?;
    let total = n_prompt.saturating_add(max_tokens.max(1));
    (total > ctx).then(|| {
        RuntimeError::ContextLength(format!(
            "prompt ({n_prompt} tokens) + max_tokens ({max_tokens}) = {total} exceeds the context {ctx}"
        ))
    })
}

/// Refuse, before encoding, a prompt too long for the context under any tokenization: it has more
/// than `max_ctx` tokens once no token can cover all `max_token_bytes` of its share.
pub(crate) fn prompt_bytes_overflow(
    max_ctx: Option<usize>,
    max_token_bytes: usize,
    bytes: usize,
) -> Option<RuntimeError> {
    let ctx = max_ctx?;
    (bytes / max_token_bytes.max(1) > ctx).then(|| {
        RuntimeError::ContextLength(format!(
            "prompt ({bytes} bytes) has more tokens than the context {ctx}"
        ))
    })
}

/// Prompts at least this long encode with [`tokio::task::block_in_place`]: a 4 KiB prompt (~1k tokens)
/// already takes a millisecond or more, and stalling the Tokio worker thread starves the async reactor
/// (TCP accepts, SSE flushes, and `/health` checks).
const BLOCKING_ENCODE_BYTES: usize = 4 * 1024;

pub(crate) fn encode_prompt(text: &str, encode: impl FnOnce(&str) -> Vec<u32>) -> Vec<u32> {
    let multi_thread = || {
        tokio::runtime::Handle::try_current()
            .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
    };
    if text.len() >= BLOCKING_ENCODE_BYTES && multi_thread() {
        tokio::task::block_in_place(|| encode(text))
    } else {
        encode(text)
    }
}

impl Default for GenParams {
    fn default() -> Self {
        GenParams {
            max_tokens: 4096,
            params: SamplingParams::default(),
            ignore_eos: false,
            stop: Vec::new(),
            seed: None,
            min_tokens: 0,
            stop_token_ids: Vec::new(),
            keep_special_tokens: false,
            history: None,
            think: None,
            #[cfg(feature = "hf-tokenizer")]
            guide: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{status_for, GenParams};
    use crate::{DeviceErrorInfo, RuntimeError};
    use axum::http::StatusCode;

    #[test]
    fn span_draws_match_plain_draws() {
        use super::{seeded_unit_with, seeded_units_ext};
        let (prompt, out, ext) = ([3u32, 9, 27], [1u32, 4], [7u32, 7, 2]);
        for seed in [None, Some(42)] {
            let mut d = [0f32; 4];
            seeded_units_ext(&prompt, &out, &ext, 5, seed, &mut d);
            for (j, &x) in d.iter().enumerate() {
                let hist: Vec<u32> = out.iter().chain(&ext[..j]).copied().collect();
                assert_eq!(x, seeded_unit_with(&prompt, &hist, 5 + j, seed));
            }
        }
    }

    #[test]
    fn a_history_hashed_as_it_grows_draws_the_same() {
        use super::{seeded_unit_with, SeededHistory};
        let (prompt, out) = ([3u32, 9, 27], [1u32, 4, 7, 7, 2]);
        for seed in [None, Some(42)] {
            let mut history = SeededHistory::default();
            // The last two: nothing new, and back to an earlier step.
            for n in [0, 0, 1, 2, 5, 5, 3] {
                let draw = history.unit(&prompt, &out[..n], n + 1, seed);
                assert_eq!(draw, seeded_unit_with(&prompt, &out[..n], n + 1, seed));
            }
        }
    }

    #[test]
    fn generation_default_allows_long_responses() {
        assert_eq!(GenParams::default().max_tokens, 4096);
    }

    #[test]
    fn default_budget_fits_the_context_the_prompt_leaves() {
        use super::default_max_tokens;
        assert_eq!(default_max_tokens(4096, Some(16384), 14000), 2384);
        assert_eq!(default_max_tokens(4096, Some(16384), 100), 4096);
        // At or past the context the prompt is refused as too long, not given a zero budget.
        assert_eq!(default_max_tokens(4096, Some(16384), 16384), 4096);
        assert_eq!(default_max_tokens(4096, None, 14000), 4096);
    }

    #[test]
    fn prompt_plus_budget_past_the_context_is_a_context_error() {
        use super::context_overflow;
        assert!(context_overflow(Some(16384), 14000, 2384).is_none());
        assert!(matches!(
            context_overflow(Some(16384), 14000, 2385),
            Some(RuntimeError::ContextLength(_))
        ));
        assert!(matches!(
            context_overflow(Some(16384), 16384, 4096),
            Some(RuntimeError::ContextLength(_))
        ));
        assert!(context_overflow(None, 1 << 30, 1 << 30).is_none());
    }

    #[test]
    fn a_prompt_longer_than_any_tokenization_fits_is_refused_unencoded() {
        use super::prompt_bytes_overflow;
        let byte = crate::text::tokenizer::ByteTokenizer;
        let tok: &dyn crate::text::tokenizer::Tokenize = &byte;
        assert!(prompt_bytes_overflow(Some(8), tok.max_token_bytes(), 8).is_none());
        assert!(matches!(
            prompt_bytes_overflow(Some(8), tok.max_token_bytes(), 9),
            Some(RuntimeError::ContextLength(_))
        ));
        assert!(prompt_bytes_overflow(Some(8), 400, 8 * 400 + 399).is_none());
        assert!(prompt_bytes_overflow(Some(8), 400, 9 * 400).is_some());
        assert!(prompt_bytes_overflow(Some(8), usize::MAX, usize::MAX).is_none());
        assert!(prompt_bytes_overflow(None, 1, usize::MAX).is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_long_prompt_encodes_off_the_worker_with_the_same_ids() {
        let long = "a".repeat(super::BLOCKING_ENCODE_BYTES + 1);
        let tok = crate::text::tokenizer::ByteTokenizer;
        use crate::text::tokenizer::Tokenize;
        assert_eq!(
            super::encode_prompt(&long, |t| tok.encode(t)).len(),
            long.len()
        );
        assert_eq!(
            super::encode_prompt("hi", |t| tok.encode(t)),
            vec![104, 105]
        );
    }

    fn fault(fatal: bool) -> RuntimeError {
        RuntimeError::DeviceFault {
            info: DeviceErrorInfo {
                operation: "cuStreamSynchronize".into(),
                code: 719,
                name: "CUDA_ERROR_LAUNCH_FAILED".into(),
                fatal,
            },
        }
    }

    #[test]
    fn status_maps_fatal_fault_to_503_and_transient_to_500() {
        assert_eq!(status_for(&fault(true)), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(status_for(&fault(false)), StatusCode::INTERNAL_SERVER_ERROR);
        let nan = RuntimeError::NotFinite;
        assert_eq!(status_for(&nan), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(super::stream_error_code(&nan), Some("non_finite_output"));
        // Existing mappings preserved.
        assert_eq!(
            status_for(&RuntimeError::UnknownModel("x".into())),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            status_for(&RuntimeError::Rejected("shed".into())),
            StatusCode::TOO_MANY_REQUESTS
        );
        assert_eq!(
            status_for(&RuntimeError::Oom("kv".into())),
            StatusCode::TOO_MANY_REQUESTS
        );
        assert_eq!(
            status_for(&RuntimeError::Device("validation".into())),
            StatusCode::INTERNAL_SERVER_ERROR
        );
    }
}

/// A run observer that both executes host token ops (via [`HostExecutor`]) and,
/// when tracing is on, records timeline spans — one pass over the schedule.
///
/// The `indirection` table is the SETUP_INDIRECTION analogue for the mux:
/// before each tick the mux writes per-slot per-layer KV block addresses into
/// its `KV_PAGES` region. The CPU reference interpreter doesn't consume them
/// yet (it uses `reference_logits`), but the plumbing is in place — real
/// attention kernels resolve slot → address through this table.
pub(crate) struct RunObserver {
    pub host: HostExecutor,
    pub record: bool,
    pub spans: Vec<TaskSpan>,
    /// Per-tick indirection table. The mux sizes this for its complete
    /// `max_batch × n_layers` KV region (with 64 as the legacy minimum).
    pub indirection: IndirectionTable,
    /// Model-specific slice of `indirection` occupied by KV addresses.
    kv_pages_range: std::ops::Range<usize>,
    /// Per-`FLASH`-fire trace: the KV_PAGES snapshot the interpreter saw when
    /// the attention op fired. The reference interpreter doesn't compute real
    /// attention, but reading the indirection here proves the compiler →
    /// runtime KV-address wire end-to-end: whatever `refresh_indirection`
    /// wrote before the tick shows up in exactly the fires that would have
    /// consumed it on a real device.
    pub kv_writes: Vec<KvWrite>,
    /// SLO tick planner state (`PLOW_TBT_SLO_MS` / `PLOW_TTFT_SLO_MS`); untouched when unset.
    pub slo: crate::sched::slo::SloState,
    /// Per engine slot, the P/D export of the prefill job seated there: it outlives the job's
    /// `Slot`, which is gone by the time the tick retires the engine slot.
    pub pd_exports: Vec<Option<Arc<pd::KvExport>>>,
    pub pd_import_work: bool,
}

/// One recorded consumption of `KV_PAGES` by a `FLASH`-family packet.
#[derive(Debug, Clone)]
pub struct KvWrite {
    /// The packet index (position in the bucket's inst vec) that fired.
    pub packet_index: u32,
    /// The `KV_PAGES` slice contents at fire time — one address per KV slot.
    pub addresses: Vec<u64>,
}

/// Default capacity of the per-tick indirection table.
pub(crate) const RUN_INDIRECTION_SIZE: usize = 64;

impl RunObserver {
    pub(crate) fn new(record: bool, table_size: usize) -> Self {
        RunObserver {
            host: HostExecutor::new(),
            record,
            spans: Vec::new(),
            indirection: IndirectionTable::new(table_size.max(RUN_INDIRECTION_SIZE)),
            kv_pages_range: crate::exec::indirection::slots::kv_pages(0, 0),
            kv_writes: Vec::new(),
            slo: Default::default(),
            pd_exports: Vec::new(),
            pd_import_work: false,
        }
    }

    pub(crate) fn set_kv_pages_range(&mut self, range: std::ops::Range<usize>) {
        debug_assert!(range.end <= self.indirection.len());
        self.kv_pages_range = range;
    }

    /// Clear per-tick traces (`kv_writes`) without touching persistent state.
    /// The mux calls this at the top of each tick so the trace doesn't grow
    /// across ticks.
    pub(crate) fn clear_tick_traces(&mut self) {
        self.kv_writes.clear();
    }
}

impl StepObserver for RunObserver {
    #[inline]
    fn run_math(&self) -> bool {
        false
    }
    fn on_fire(&mut self, i: usize, inst: &packet::Inst, t0: u64, t1: u64) {
        self.host.on_fire(i, inst, t0, t1);

        // FLASH consumes KV: snapshot the `KV_PAGES` region from the
        // indirection table so the mux (or a test) can prove the compiler-
        // emitted addresses reached the interpreter dispatch. This is the
        // §4b1 seam — real attention would consume the same addresses.
        if let packet::Body::Flash { .. } = inst.body {
            let addresses: Vec<u64> = self
                .kv_pages_range
                .clone()
                .map(|slot| self.indirection.get(slot))
                .collect();
            self.kv_writes.push(KvWrite {
                packet_index: i as u32,
                addresses,
            });
        }

        if self.record {
            self.spans.push(TaskSpan {
                exec: inst.index as u32,
                task: i as u32,
                opcode: inst.body.opcode().0,
                t_start: t0,
                t_end: t1,
            });
        }
    }
}

/// The vocab width the bucket's SAMPLE packet declares (256 if none present).
pub(crate) fn sample_vocab(bucket: &Bucket) -> usize {
    bucket
        .program
        .insts
        .iter()
        .find_map(|i| match i.body {
            packet::Body::Token { vocab, .. } if vocab > 0 => Some(vocab as usize),
            _ => None,
        })
        .unwrap_or(256)
}

/// Does this bucket carry a `TOKEN_SAMPLE_BATCH` packet? When true the mux
/// fires the whole batch axis in one bucket walk; when false it falls back to
/// per-slot serial ticks against a scalar SAMPLE packet.
pub(crate) fn bucket_has_sample_batch(bucket: &Bucket) -> bool {
    bucket.program.insts.iter().any(|i| {
        matches!(
            i.body,
            packet::Body::Token { kind, .. } if kind == packet::Opcode::TOKEN_SAMPLE_BATCH
        )
    })
}

/// A deterministic `[0,1)` draw seeded by the request state, with the caller's
/// OpenAI `seed` mixed in when it set one.
///
/// THERE IS DELIBERATELY NO SEEDLESS VARIANT. There used to be, and every
/// sampling site on a real backend called it, so `seed` was honoured only on
/// the reference path that has no model. Taking `Option<u64>` makes forgetting
/// the seed a thing you have to type.
pub(crate) fn seeded_unit_with(prompt: &[u32], out: &[u32], step: usize, seed: Option<u64>) -> f32 {
    (fnv_seed(prompt, out, step, seed) % 10_000) as f32 / 10_000.0
}

/// [`seeded_unit_with`] for a history that only grows: what was hashed is not hashed again.
#[derive(Clone, Copy, Default)]
pub(crate) struct SeededHistory {
    hash: u64,
    tokens: usize,
}

impl SeededHistory {
    pub(crate) fn unit(
        &mut self,
        prompt: &[u32],
        out: &[u32],
        step: usize,
        seed: Option<u64>,
    ) -> f32 {
        let tokens = prompt.len() + out.len();
        if self.tokens == 0 || self.tokens > tokens {
            (self.hash, self.tokens) = (fnv_init(seed), 0);
        }
        let new = prompt.iter().chain(out).skip(self.tokens);
        (self.hash, self.tokens) = (fnv_history(self.hash, new), tokens);
        (fnv_step(self.hash, step) % 10_000) as f32 / 10_000.0
    }
}

/// [`seeded_unit_with`] for each speculative verify row: `draws[j]` is the draw plain decode
/// uses at `step + j` once `ext[..j]` have been emitted after `out`.
pub(crate) fn seeded_units_ext(
    prompt: &[u32],
    out: &[u32],
    ext: &[u32],
    step: usize,
    seed: Option<u64>,
    draws: &mut [f32],
) {
    assert!(draws.len() <= ext.len() + 1);
    let mut h = fnv_history(fnv_init(seed), prompt.iter().chain(out.iter()));
    for (j, d) in draws.iter_mut().enumerate() {
        if j > 0 {
            h = fnv_history(h, std::iter::once(&ext[j - 1]));
        }
        *d = (fnv_step(h, step + j) % 10_000) as f32 / 10_000.0;
    }
}

fn fnv_init(seed: Option<u64>) -> u64 {
    let mut h = 1469598103934665603u64;
    if let Some(s) = seed {
        h ^= s;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

fn fnv_history<'a>(mut h: u64, tokens: impl Iterator<Item = &'a u32>) -> u64 {
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

fn fnv_step(h: u64, step: usize) -> u64 {
    (h ^ step as u64).wrapping_mul(1099511628211)
}

fn fnv_seed(prompt: &[u32], out: &[u32], step: usize, seed: Option<u64>) -> u64 {
    fnv_step(
        fnv_history(fnv_init(seed), prompt.iter().chain(out.iter())),
        step,
    )
}

/// Reference logits distribution: deterministic, request-seeded, peaked at a
/// printable ASCII letter. Stands in for real numerics+weights so the runtime
/// serving loop (bucket exec → gated host sample → detok) produces varied,
/// reproducible output. Replace with the arena's computed logits once golden
/// numerics + weight loading are wired.
pub(crate) fn reference_logits(prompt: &[u32], out: &[u32], vocab: usize, v: &mut Vec<f32>) {
    let vocab = vocab.max(1);
    v.clear();
    v.resize(vocab, -12.0f32);
    reference_logits_row(prompt, out, v);
}

/// Fill a caller-owned `vocab`-wide slice with the reference distribution for
/// `(prompt, out)`. Used by `step_batch` to build the `B×vocab` tile row by
/// row without allocation.
pub(crate) fn reference_logits_row(prompt: &[u32], out: &[u32], row: &mut [f32]) {
    if row.is_empty() {
        return;
    }
    let vocab = row.len();
    let h = fnv_seed(prompt, out, out.len(), None);
    for x in row.iter_mut() {
        *x = -12.0;
    }
    for (i, x) in row.iter_mut().enumerate() {
        let b = (i % 256) as u8;
        if b == b' ' || b.is_ascii_graphic() {
            *x = 0.4 + ((h.wrapping_add(i as u64) % 13) as f32) * 0.05;
        }
    }
    // A seeded peak on a lowercase letter.
    let peak = (b'a' as usize + (h as usize % 26)).min(vocab - 1);
    row[peak] += 4.0;
}

/// Shared server state. `Arc`-wrapped for axum handlers.
pub struct AppState {
    pub registry: Registry,
    #[cfg(feature = "cuda")]
    pub(crate) speech_packets:
        RwLock<FxHashMap<String, Arc<dyn crate::tts::serving::PacketSpeech>>>,
    pub execset: Arc<ExecutorSet>,
    pub metrics: Arc<Metrics>,
    model_metrics: RwLock<FxHashMap<String, Arc<Metrics>>>,
    /// Per-slug bucket muxer handles. Populated at startup by `main::serve`
    /// after the registry is loaded; read (Sender-clone) on the request path.
    muxes: RwLock<FxHashMap<String, mux::ModelMux>>,
    /// Models answered by a scripted dispatcher that chat-render like GPU-served ones.
    #[cfg(test)]
    pub(crate) scripted: RwLock<Vec<String>>,
    /// Per-slug backlog of the stage the model's output feeds; outlives reloads so a stage
    /// bound once keeps gating every later dispatcher.
    downstream: RwLock<FxHashMap<String, Arc<crate::sched::admission::DownstreamCredit>>>,
    /// Per-slug GPU engines ([`engine::ServeEngine`] — sm_120 or gfx950).
    /// Installed at startup for bundles that ship a device blob; when present
    /// the mux drives real GPU decode steps instead of the CPU reference.
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    gpu: RwLock<FxHashMap<String, Arc<Mutex<engine::ServeEngine>>>>,
    /// Engine-lock-free VMM stats readers for `/metrics` (one per slug with
    /// prefix sharing up) — a scrape must never queue behind a tick.
    #[cfg(any(feature = "cuda", feature = "hsa"))]
    vmm_stats: RwLock<FxHashMap<String, crate::memory::vmm::VmmStatsHandle>>,
    #[cfg(feature = "cuda")]
    kv_store: RwLock<FxHashMap<String, std::sync::Arc<crate::exec::gpu::KvStoreHandle>>>,
    /// Per-instance multimodal runtime (encoders on the instance's device, slab mirroring its
    /// engine's table): installed and removed with the engine.
    mm: RwLock<FxHashMap<String, Arc<mm::MmModel>>>,
    /// One S1 residency manager per device group (residency + VRAM planner).
    /// Installed once at startup; empty on CPU-only serves.
    ///
    /// Per group, not one manager taught about devices: every invariant a
    /// manager holds is already per-card — one free-VRAM figure, one slab pool,
    /// one LRU order, one switch lock — so instancing it per group keeps a load
    /// on GPU 1 from serializing behind a switch on GPU 0.
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    managers: std::sync::OnceLock<Vec<Arc<manager::ModelManager>>>,
    /// slug → device-group index. The request path reads it to find the group
    /// serving a model; the control plane reports it. NOT vendor-gated: the
    /// AMD and CPU engines serve device groups too, they just only ever have
    /// one.
    slug_group: RwLock<FxHashMap<String, usize>>,
    /// One co-tenant turn per device group ([`cosched`]). Installed at startup
    /// by whichever backend path came up. Vendor-neutral by construction —
    /// taking turns is host-side sequencing, and every backend that can hold
    /// two models on one device needs it.
    turns: std::sync::OnceLock<Vec<Arc<cosched::DeviceTurn>>>,
    /// Directories a control-plane `load` may take an assets dir from. Set
    /// once at startup; empty means no assets dir may be named by request.
    models_roots: std::sync::OnceLock<Vec<std::path::PathBuf>>,
    #[cfg(feature = "cpu")]
    portable: std::sync::OnceLock<Arc<portable::PortableManager>>,
    /// slug → its engine's config (`config::bundle_config`), set before the engine loads; the
    /// dispatcher and engine thread run under it.
    engine_cfg: RwLock<FxHashMap<String, &'static crate::config::RuntimeConfig>>,
    /// Operator-set residency overrides, slug → state. Absent = [`Residency::Auto`].
    /// Only the control plane writes here; the manager and the request path read it.
    residency: RwLock<FxHashMap<String, Residency>>,
    /// Hot-standby models: weights stay resident in VRAM for 0 ms switchover while inference
    /// requests are rejected with 503 `model_standby`. `standby_any` guards the lock-free fast path.
    standby: RwLock<rustc_hash::FxHashSet<String>>,
    standby_any: std::sync::atomic::AtomicBool,
    control: Mutex<FxHashMap<String, std::sync::Weak<tokio::sync::Mutex<()>>>>,
    /// Unix seconds at which this process began offering models. Stamped ONCE:
    /// `GET /v1/models` used to call `now_secs()` per card, so `created`
    /// changed on every scrape and no client could treat it as an identity.
    started: u64,
    /// slug -> compiled context length, captured when the engine is installed
    /// so a model card never has to take the engine mutex behind a live tick.
    max_ctx: RwLock<FxHashMap<String, usize>>,
    /// slug -> whether its backend applies the request's sampling parameters.
    /// Captured at install for the same reason as `max_ctx`.
    sampling_honoured: RwLock<FxHashMap<String, bool>>,
    /// Slugs whose backend refuses what its sampler cannot do.
    sampling_limits: RwLock<FxHashMap<String, crate::text::sample::SamplingLimit>>,
    /// By model: [`engine::ServeEngine::keeps_copies`].
    keeps_copies: RwLock<FxHashMap<String, bool>>,
    /// When set, each run records a timeline dumpable at `GET /trace`.
    record_trace: bool,
    trace: Mutex<Timeline>,
    /// Set once on SIGTERM/SIGINT: `/health` turns 503 and the ASR front refuses new work and
    /// ends sessions still receiving audio.
    pub shutdown: tokio::sync::watch::Sender<bool>,
    /// Data-parallel models and their ranks (`--dp`). Unset when every model has one rank.
    dp: std::sync::OnceLock<dp::DpRouter>,
}

/// Operator-visible residency state of a registered slug.
///
/// This exists because residency is otherwise purely demand-driven: an
/// operator's unload would be undone by the very next request (which calls
/// `ensure_resident`) or by the speculative preloader. `Unloaded` is the state
/// that makes an explicit unload stick.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Residency {
    /// Registered; the manager loads and evicts it on demand.
    #[default]
    Auto,
    /// An unload is in flight. Handlers refuse new work for this slug BEFORE
    /// the mux is removed, so a request cannot slip into the window between
    /// `remove_mux` and the dispatcher's exit and be dropped without a terminal.
    Unloading,
    /// Explicitly unloaded. `ensure_resident` refuses and the preloader skips
    /// it until an explicit load returns it to `Auto`.
    Unloaded,
    /// Hibernated in warm dormancy: driver VMM virtual addresses, CUDA graphs,
    /// cuBLASLt algorithm profiles, and cubin modules stay resident, while weights,
    /// activations, and KV cache physical memory are unmapped (0 MiB VRAM).
    Dormant,
}

impl Residency {
    /// Whether new requests for this slug may be admitted.
    pub fn admits(self) -> bool {
        matches!(self, Residency::Auto | Residency::Dormant)
    }

    /// The wire spelling, shared by the admin status and the model card.
    pub fn as_str(self) -> &'static str {
        match self {
            Residency::Auto => "auto",
            Residency::Unloading => "unloading",
            Residency::Unloaded => "unloaded",
            Residency::Dormant => "dormant",
        }
    }
}

impl AppState {
    pub fn new(registry: Registry, execset: Arc<ExecutorSet>) -> Self {
        Self::with_trace(registry, execset, false)
    }

    /// Construct with per-run timeline recording enabled/disabled.
    pub fn with_trace(registry: Registry, execset: Arc<ExecutorSet>, record_trace: bool) -> Self {
        let _ = crate::obs::serving::started_at_unix_ms();
        AppState {
            registry,
            #[cfg(feature = "cuda")]
            speech_packets: Default::default(),
            execset,
            metrics: Arc::new(Metrics::default()),
            model_metrics: RwLock::new(FxHashMap::default()),
            muxes: RwLock::new(FxHashMap::default()),
            #[cfg(test)]
            scripted: RwLock::new(Vec::new()),
            downstream: RwLock::new(FxHashMap::default()),
            #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
            gpu: RwLock::new(FxHashMap::default()),
            #[cfg(any(feature = "cuda", feature = "hsa"))]
            vmm_stats: RwLock::new(FxHashMap::default()),
            #[cfg(feature = "cuda")]
            kv_store: RwLock::new(FxHashMap::default()),
            mm: RwLock::new(FxHashMap::default()),
            #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
            managers: std::sync::OnceLock::new(),
            slug_group: RwLock::new(FxHashMap::default()),
            turns: std::sync::OnceLock::new(),
            models_roots: std::sync::OnceLock::new(),
            #[cfg(feature = "cpu")]
            portable: std::sync::OnceLock::new(),
            engine_cfg: RwLock::new(FxHashMap::default()),
            residency: RwLock::new(FxHashMap::default()),
            standby: {
                let mut set = rustc_hash::FxHashSet::default();
                for name in &crate::config::RuntimeConfig::get().standby_models {
                    let trimmed = name.trim();
                    if !trimmed.is_empty() {
                        set.insert(trimmed.to_string());
                    }
                }
                RwLock::new(set)
            },
            standby_any: std::sync::atomic::AtomicBool::new(
                crate::config::RuntimeConfig::get()
                    .standby_models
                    .iter()
                    .any(|s| !s.trim().is_empty()),
            ),
            control: Mutex::new(FxHashMap::default()),
            started: openai::now_secs(),
            max_ctx: RwLock::new(FxHashMap::default()),
            sampling_honoured: RwLock::new(FxHashMap::default()),
            sampling_limits: RwLock::new(FxHashMap::default()),
            keeps_copies: RwLock::new(FxHashMap::default()),
            record_trace,
            trace: Mutex::new(Timeline::new()),
            shutdown: tokio::sync::watch::channel(false).0,
            dp: std::sync::OnceLock::new(),
        }
    }

    /// Install the DP router (once, at startup, before any rank loads).
    pub fn install_dp(&self, router: dp::DpRouter) {
        let _ = self.dp.set(router);
    }

    /// The DP router, created empty on first use: a model registered data-parallel through the
    /// control plane adds its set to it.
    pub fn dp_or_install(&self) -> &dp::DpRouter {
        self.dp
            .get_or_init(|| dp::DpRouter::new(dp::RouteCfg::from_config()))
    }

    /// The DP router, when any model has more than one rank.
    pub fn dp(&self) -> Option<&dp::DpRouter> {
        self.dp.get()
    }

    /// `model`'s ranks, when it is served data-parallel.
    #[inline]
    pub fn dp_set(&self, model: &str) -> Option<&Arc<dp::DpSet>> {
        self.dp.get()?.set(model)
    }

    /// The DP set and rank of an instance key.
    pub fn dp_rank(&self, key: &str) -> Option<(&Arc<dp::DpSet>, usize)> {
        self.dp.get()?.rank(key)
    }

    /// The registry model an instance key serves: itself unless it is a DP rank.
    pub fn model_of<'a>(&'a self, key: &'a str) -> &'a str {
        self.dp_rank(key).map_or(key, |(set, _)| set.model.as_str())
    }

    /// The CUDA device an instance key runs on (0 when no manager places it).
    pub fn ordinal_of(&self, key: &str) -> u8 {
        #[cfg(feature = "cuda")]
        if let Some(m) = self.manager_for(key) {
            return m.ordinal();
        }
        let _ = key;
        0
    }

    fn refresh_up(&self, key: &str) {
        if let Some((set, r)) = self.dp_rank(key) {
            set.ranks[r].set_up(
                self.muxes.read().get(key).is_some_and(|m| !m.retiring())
                    && self.residency(key).admits()
                    && !self.is_standby(key)
                    && !self.is_standby(&set.model),
            );
        }
    }

    /// Pick a rank of `set` and its dispatcher. Ranks in `exclude`, and any whose dispatcher
    /// is gone or preempted by the time it is looked up, are skipped.
    /// The returned [`dp::Pick`] counts the request against its rank until dropped: hold it
    /// until the job is submitted.
    pub fn dp_route<'s>(
        &self,
        set: &'s dp::DpSet,
        session: Option<&str>,
        prompt: Option<&[u32]>,
        mut exclude: u32,
        sampled: bool,
    ) -> Option<(
        usize,
        mux::ModelMux,
        Option<crate::memory::vmm::PrefixKey>,
        dp::Pick<'s>,
    )> {
        let cfg = self.dp.get()?.cfg;
        loop {
            let routed = set.route_sampled(&cfg, session, prompt, exclude, sampled)?;
            match self.mux(&set.ranks[routed.rank].key) {
                Some(m) if !m.preempted() => {
                    return Some((routed.rank, m, routed.key, routed.pick))
                }
                _ => exclude |= 1 << routed.rank,
            }
        }
    }

    /// Submit `job` to `mux`, the dispatcher of `set`'s rank `rank` when routed data-parallel. A
    /// rank that has closed or is full hands the same job (tokens and prefix key included) to
    /// another rank.
    pub(crate) async fn submit_routed(
        &self,
        routed: Option<(&dp::DpSet, usize)>,
        session: Option<&str>,
        mux: &mux::ModelMux,
        job: mux::Job,
        arrived: std::time::Instant,
        ingress: Option<mux::IngressGuard<'_>>,
    ) -> std::result::Result<(), mux::SubmitError> {
        let Some((set, mut rank)) = routed else {
            return mux.submit_arrived(job, arrived, ingress);
        };
        if set.pd.is_some() && pd::eligible(&job) {
            return pd::submit(self, set, mux, job, arrived, ingress).await;
        }
        let mut exclude = 0u32;
        let mut next: Option<mux::ModelMux> = None;
        let mut held: Option<dp::Pick<'_>> = None;
        let sampled = job.gen.params.samples();
        let mut job = job;
        let mut ingress = ingress;
        loop {
            let target = next.as_ref().unwrap_or(mux);
            let refused = match target.submit_arrived(job, arrived, ingress.take()) {
                Ok(()) => return Ok(()),
                Err(e) => e,
            };
            drop(held.take());
            exclude |= 1 << rank;
            let Some((r, m, _, pick)) = self.dp_route(set, session, None, exclude, sampled) else {
                return Err(refused);
            };
            job = match refused {
                mux::SubmitError::Full(j) | mux::SubmitError::Closed(j) => j,
            };
            // Media rows are staged into the serving engine's own slab: move the reservation.
            if let Some(mm) = job.opts.mm.as_mut() {
                if !self
                    .mm_model(&set.ranks[r].key)
                    .is_some_and(|m| mm.rebind(m.slab()))
                {
                    return Err(mux::SubmitError::Full(job));
                }
            }
            rank = r;
            next = Some(m);
            held = Some(pick);
        }
    }

    /// Make some rank of `set` serve: a no-op while one does; otherwise load one whose residency
    /// admits (S1 switch on its group).
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    /// `sampled`: the request needs a rank that applies sampling parameters, when the set has one.
    pub async fn dp_admit(
        &self,
        set: &dp::DpSet,
        sampled: bool,
    ) -> std::result::Result<(), manager::EnsureError> {
        let fit = |r: &dp::DpRank| !sampled || !set.any_samples() || set.rank_samples(r.rank);
        if set.ranks.iter().any(|r| r.is_up() && fit(r)) {
            return Ok(());
        }
        let mut last = manager::EnsureError::Unloaded;
        for r in set
            .ranks
            .iter()
            .filter(|r| fit(r) && self.residency(&r.key).admits())
        {
            let Some(mgr) = self.manager_for(&r.key) else {
                continue;
            };
            match mgr.ensure_resident(&r.key).await {
                Ok(()) => return Ok(()),
                Err(e) => last = e,
            }
        }
        Err(last)
    }

    /// Register a GPU engine for a model slug. Called once at startup.
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    pub fn install_gpu_engine(&self, slug: String, engine: engine::ServeEngine) {
        #[cfg(any(feature = "cuda", feature = "hsa"))]
        if let Some(h) = engine.vmm_stats_handle() {
            self.vmm_stats.write().insert(slug.clone(), h);
        }
        #[cfg(feature = "cuda")]
        if let Some(h) = engine.kv_store_handle() {
            self.kv_store.write().insert(slug.clone(), h);
        }
        let mut max_ctx = self.max_ctx.write();
        max_ctx.insert(slug.clone(), engine.max_ctx());
        self.sampling_honoured
            .write()
            .insert(slug.clone(), engine.honours_sampling());
        let limit = engine.sampling_limit();
        let mut limits = self.sampling_limits.write();
        match limit {
            Some(limit) => {
                limits.insert(self.model_of(&slug).to_string(), limit);
            }
            // The slug may have had another engine. A rank says nothing about the others.
            None if self.dp_rank(&slug).is_none() => {
                limits.remove(&slug);
            }
            None => {}
        }
        drop(limits);
        (self.keeps_copies.write()).insert(self.model_of(&slug).to_string(), engine.keeps_copies());
        // Constrained decoding and thinking markers each scan the vocabulary once; warm both off
        // the first request's latency path.
        #[cfg(feature = "hf-tokenizer")]
        if let Ok(b) = self.registry.get(&slug) {
            let warm_grammar = engine.honours_sampling() && limit.is_none();
            let warm_think = b.reasoning().markers().is_some();
            if warm_grammar || warm_think {
                let _ = std::thread::Builder::new()
                    .name("plow-grammar".into())
                    .spawn(move || {
                        if warm_think {
                            let _ = b.think_markers();
                        }
                        if warm_grammar {
                            let _ = b.grammar_env();
                        }
                    });
            }
        }
        if let Some((set, r)) = self.dp_rank(&slug) {
            // The model admits what every rank can hold: ranks of different vendors' bundles may
            // compile different context lengths. One lock across, so concurrent installs agree.
            let ctx = set
                .ranks
                .iter()
                .filter_map(|o| max_ctx.get(&o.key).copied())
                .min()
                .unwrap_or(engine.max_ctx());
            max_ctx.insert(set.model.clone(), ctx);
            drop(max_ctx);
            set.set_samples(r, engine.honours_sampling());
            self.sampling_honoured
                .write()
                .insert(set.model.clone(), set.any_samples());
            set.set_probe(r, engine.rank_probe());
        } else {
            drop(max_ctx);
        }
        if let Ok(bundle) = self.registry.get(self.model_of(&slug)) {
            if let Some(c) = bundle.serve().multimodal.as_ref() {
                self.install_mm(&slug, &bundle.dir, c, self.ordinal_of(&slug));
            }
        }
        self.gpu.write().insert(slug, Arc::new(Mutex::new(engine)));
    }

    /// Give instance `key` its own multimodal runtime on `device`, replacing any earlier one.
    pub fn install_mm(
        &self,
        key: &str,
        dir: &std::path::Path,
        contract: &plow_asset::multimodal::MmContract,
        device: u8,
    ) {
        self.mm.write().insert(
            key.to_string(),
            Arc::new(
                mm::MmModel::new(dir, contract, device)
                    .observing(Arc::clone(&self.model_metrics(key).buckets)),
            ),
        );
    }

    /// Instance `key`'s multimodal runtime, while its engine is installed.
    pub fn mm_model(&self, key: &str) -> Option<Arc<mm::MmModel>> {
        self.mm.read().get(key).cloned()
    }

    #[cfg(feature = "cpu")]
    pub fn install_portable_manager(&self, manager: portable::PortableManager) {
        let _ = self.portable.set(Arc::new(manager));
    }

    #[cfg(feature = "cpu")]
    pub fn portable_manager(&self) -> Option<&Arc<portable::PortableManager>> {
        self.portable.get()
    }

    /// Unix seconds this process started offering models.
    pub fn started(&self) -> u64 {
        self.started
    }

    /// The compiled context length for `slug`, when an engine reported one.
    pub fn max_ctx(&self, slug: &str) -> Option<usize> {
        self.max_ctx.read().get(slug).copied()
    }

    /// Whether `slug`'s backend applies the request's sampling parameters.
    /// `true` when no engine is installed — the CPU reference path samples on
    /// the host, so there is nothing to warn about.
    pub fn sampling_honoured(&self, slug: &str) -> bool {
        self.sampling_honoured
            .read()
            .get(slug)
            .copied()
            .unwrap_or(true)
    }

    /// Whether constrained decoding can mask `slug`'s logits: its backend samples on the host.
    pub(crate) fn masks_logits(&self, slug: &str) -> bool {
        self.sampling_honoured(slug) && !self.hides_logits(slug)
    }

    /// Whether `slug`'s backend samples on the device and refuses what that cannot do.
    pub(crate) fn hides_logits(&self, slug: &str) -> bool {
        self.sampling_limits.read().contains_key(slug)
    }

    pub(crate) fn keeps_copies(&self, slug: &str) -> bool {
        self.keeps_copies.read().get(slug).copied().unwrap_or(false)
    }

    /// The 400 for a request that asks `slug`'s sampler for more than it can do, if its backend
    /// refuses those instead of serving the argmax.
    pub(crate) fn refuse_sampling(
        &self,
        slug: &str,
        params: &crate::text::sample::SamplingParams,
    ) -> Option<axum::response::Response> {
        let limit = *self.sampling_limits.read().get(slug)?;
        let (message, param) = limit.refuses(params)?;
        Some(api_error(
            axum::http::StatusCode::BAD_REQUEST,
            message,
            "invalid_request_error",
            Some("unsupported_parameter"),
            param.map(String::from),
        ))
    }

    /// The GPU engine serving `slug`, when one was installed.
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    pub(crate) fn gpu_engine(&self, slug: &str) -> Option<Arc<Mutex<engine::ServeEngine>>> {
        self.gpu.read().get(slug).cloned()
    }

    /// Whether `slug` is served by a GPU engine (drives e.g. the chat-template
    /// choice). Always `false` without a vendor backend feature.
    /// Whether chat requests for `slug` render the checkpoint's chat template: the GPU-served
    /// models (the CPU reference path flattens roles instead).
    pub fn chat_templated(&self, slug: &str) -> bool {
        #[cfg(test)]
        if self.scripted.read().iter().any(|s| s == slug) {
            return true;
        }
        self.has_gpu_engine(slug)
    }

    pub fn has_gpu_engine(&self, slug: &str) -> bool {
        #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
        {
            if self.gpu.read().contains_key(slug) {
                return true;
            }
            return self.dp_set(slug).is_some_and(|set| {
                let gpu = self.gpu.read();
                set.ranks.iter().any(|r| gpu.contains_key(&r.key))
            });
        }
        #[cfg(not(any(feature = "cuda", feature = "hsa", feature = "cpu")))]
        {
            let _ = slug;
            false
        }
    }

    /// Remove a GPU engine (eviction / unload). The caller drops the returned
    /// `Arc` — the last drop is the model unload that returns the device memory.
    ///
    /// Available on every backend that can INSTALL an engine. It used to be
    /// CUDA-only while `install_gpu_engine` was not, so an AMD or CPU serve
    /// could bring an engine up and had no way to take it down — teardown is
    /// lifecycle, not a vendor feature. Only the VMM stats handle is
    /// CUDA-specific, and that is gated inside.
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    pub fn remove_gpu_engine(&self, slug: &str) -> Option<Arc<Mutex<engine::ServeEngine>>> {
        #[cfg(any(feature = "cuda", feature = "hsa"))]
        self.vmm_stats.write().remove(slug);
        // The metrics handle shares the KV block store (device blocks, the pinned host tier and
        // its threads): kept here, it outlived every unload and each reload added another.
        #[cfg(feature = "cuda")]
        self.kv_store.write().remove(slug);
        if let Some((set, r)) = self.dp_rank(slug) {
            set.set_probe(r, None);
        }
        // Its encoder threads exit (and free their packets) once in-flight encodes let go.
        self.mm.write().remove(slug);
        self.gpu.write().remove(slug)
    }

    /// Install the per-group residency managers (once, at startup).
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    pub fn install_managers(&self, m: Vec<Arc<manager::ModelManager>>) {
        self.install_device_turns(m.len(), cfg!(feature = "cuda"));
        let _ = self.managers.set(m);
    }

    /// Install one manager — the single-group case, and what tests use.
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    pub fn install_manager(&self, m: Arc<manager::ModelManager>) {
        self.install_managers(vec![m]);
    }

    /// Install one co-tenant turn per device group (once, at startup).
    ///
    /// Called by every backend path, not just CUDA: AMD models placed on one
    /// group share its agents, and HSA has no cooperative-launch refusal to
    /// catch the resulting CU oversubscription. The CPU engine gives every
    /// model its own worker pool, so turns bound thread contention there.
    pub fn install_device_turns(&self, groups: usize, cuda: bool) {
        let models = self.registry.slugs().len();
        self.install_group_turns(&vec![models; groups.max(1)], cuda);
    }

    /// [`Self::install_device_turns`] with each group's own instance count: a group of one
    /// shares nothing, so its turn stays free unless `--co-sched` says otherwise. The
    /// process-wide mode ([`policy::installed_co_sched`]) is the most-shared group's.
    pub fn install_group_turns(&self, tenants: &[usize], cuda: bool) {
        let groups: Vec<(Option<usize>, bool)> = tenants.iter().map(|&t| (Some(t), cuda)).collect();
        self.install_turns_per_group(&groups);
    }

    /// [`Self::install_group_turns`] for a node whose groups differ in vendor: per group, its
    /// instance count (`None` = every registered model) and whether it is a CUDA group.
    pub fn install_turns_per_group(&self, groups: &[(Option<usize>, bool)]) {
        self.turns.get_or_init(|| {
            let models = self.registry.slugs().len();
            let groups: Vec<(usize, bool)> = groups
                .iter()
                .map(|&(t, c)| (t.unwrap_or(models), c))
                .collect();
            let (busiest, cuda) = groups
                .iter()
                .copied()
                .max_by_key(|g| g.0)
                .unwrap_or((1, cfg!(feature = "cuda")));
            policy::set_co_sched(policy::co_sched(busiest, !cuda));
            let turns = groups
                .iter()
                .map(|&(t, cuda)| {
                    Arc::new(cosched::DeviceTurn::serving(policy::co_sched(t, !cuda)))
                })
                .collect::<Vec<_>>();
            if let Some(first) = turns.first() {
                tracing::info!(
                    groups = turns.len(),
                    modes = ?turns.iter().map(|t| t.mode()).collect::<Vec<_>>(),
                    quantum = first.quantum(),
                    "co-tenant scheduling installed"
                );
            }
            turns
        });
    }

    /// `slug` is about to run beside `others` engines on its group: raise an unordered turn to
    /// what a startup with them all would have picked (`policy::co_sched`).
    ///
    /// Not on AMD: a co-tenant's tick already in flight under `free` overlaps the new tenant's
    /// first ordered one, harmless on CUDA (throughput) and a possible whole-grid wait on HSA,
    /// whose groups must be started `--co-sched rr` to share (the manager refuses otherwise).
    pub fn upgrade_turn(&self, slug: &str, others: usize, amd: bool) {
        if others == 0 || amd {
            return;
        }
        let Some(turn) = self.device_turn(slug) else {
            return;
        };
        let want = policy::co_sched(others + 1, amd);
        if turn.upgrade(want) {
            policy::set_co_sched(want);
            tracing::info!(%slug, tenants = others + 1, mode = ?want, "co-tenant turns raised for a runtime load");
        }
    }

    /// `slug`'s downstream credit (created on first use; unlimited until a stage sets a limit).
    pub fn downstream(&self, slug: &str) -> Arc<crate::sched::admission::DownstreamCredit> {
        let known = self.downstream.read().get(slug).cloned();
        let credit = known.unwrap_or_else(|| {
            Arc::clone(self.downstream.write().entry(slug.to_string()).or_default())
        });
        if credit.device_turn().is_none() {
            if let Some(turn) = self.device_turn(slug) {
                credit.set_device_turn(turn);
            }
        }
        credit
    }

    /// The co-tenant turn for `slug`'s device group, when turns are installed.
    ///
    /// A slug with no recorded group takes group 0's turn: the AMD and CPU
    /// paths serve one device set and never record a group, and defaulting to
    /// "no turn" there would silently disable ordering on exactly the backend
    /// that most needs it.
    pub fn device_turn(&self, slug: &str) -> Option<Arc<cosched::DeviceTurn>> {
        let turns = self.turns.get()?;
        turns
            .get(self.slug_group(slug).unwrap_or(0))
            .map(Arc::clone)
    }

    /// Record which group serves `slug`.
    pub fn set_slug_group(&self, slug: &str, group: usize) {
        self.slug_group.write().insert(slug.to_string(), group);
    }

    /// Forget which group served `slug` (deregistration).
    pub fn clear_slug_group(&self, slug: &str) {
        self.slug_group.write().remove(slug);
    }

    /// The group index serving `slug`, when placement assigned one.
    pub fn slug_group(&self, slug: &str) -> Option<usize> {
        self.slug_group.read().get(slug).copied()
    }

    /// Every installed manager, one per device group.
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    pub fn managers(&self) -> &[Arc<manager::ModelManager>] {
        self.managers.get().map(Vec::as_slice).unwrap_or(&[])
    }

    /// The manager for `slug`'s group.
    ///
    /// Placement is the authority; the fallback scan exists for managers
    /// installed without a placement pass (tests, and the single-group case),
    /// and for a slug registered at runtime before its group was recorded.
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    pub fn manager_for(&self, slug: &str) -> Option<&Arc<manager::ModelManager>> {
        let managers = self.managers();
        if let Some(g) = self.slug_group(slug) {
            if let Some(m) = managers.get(g) {
                return Some(m);
            }
        }
        managers.iter().find(|m| m.manages(slug))
    }

    /// The manager a NEW model should be registered with: the named group, or
    /// the one with the most free memory when the caller did not name one.
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    /// `vendor`: the vendor the incoming packet targets, when known; on a mixed-vendor node only
    /// that vendor's groups can take it.
    pub fn manager_for_new(
        &self,
        group: Option<usize>,
        vendor: Option<hwspec::Vendor>,
    ) -> Option<(usize, &Arc<manager::ModelManager>)> {
        let managers = self.managers();
        let fits = |m: &Arc<manager::ModelManager>| {
            vendor.is_none() || m.vendor().is_none() || m.vendor() == vendor
        };
        match group {
            Some(g) => managers.get(g).filter(|m| fits(m)).map(|m| (g, m)),
            None => managers
                .iter()
                .enumerate()
                .filter(|(_, m)| fits(m))
                .max_by_key(|(_, m)| m.device_mem_info().map(|(free, _)| free).unwrap_or(0)),
        }
    }

    pub async fn control_lock(&self, slug: &str) -> tokio::sync::OwnedMutexGuard<()> {
        let lock = {
            let mut locks = self.control.lock();
            locks.retain(|_, lock| lock.strong_count() != 0);
            match locks.get(slug).and_then(std::sync::Weak::upgrade) {
                Some(lock) => lock,
                None => {
                    let lock = Arc::new(tokio::sync::Mutex::new(()));
                    locks.insert(slug.to_string(), Arc::downgrade(&lock));
                    lock
                }
            }
        };
        lock.lock_owned().await
    }

    /// Install the assets-dir allow-list for control-plane loads (once, at
    /// startup). Paths are canonicalized here so the prefix test at request
    /// time compares two real paths.
    pub fn install_models_roots(&self, roots: impl IntoIterator<Item = std::path::PathBuf>) {
        let roots: Vec<std::path::PathBuf> = roots
            .into_iter()
            .filter_map(|p| p.canonicalize().ok())
            .collect();
        let _ = self.models_roots.set(roots);
    }

    /// The assets-dir allow-list. Empty until `install_models_roots`.
    pub fn models_roots(&self) -> &[std::path::PathBuf] {
        self.models_roots.get().map(Vec::as_slice).unwrap_or(&[])
    }

    /// Record the config `slug`'s engine runs under.
    pub fn set_engine_config(&self, slug: &str, cfg: &'static crate::config::RuntimeConfig) {
        self.engine_cfg.write().insert(slug.to_string(), cfg);
    }

    /// Resolve the engine config of the bundle in `dir` (its packet's engine defaults) and record
    /// it for instance `key`: what its engine load runs under and its dispatcher inherits.
    pub fn bundle_engine_config(
        &self,
        key: &str,
        dir: &std::path::Path,
    ) -> crate::Result<&'static crate::config::RuntimeConfig> {
        let cfg = crate::config::bundle_config(dir)?;
        self.set_engine_config(key, cfg);
        Ok(cfg)
    }

    /// The config `slug`'s engine runs under; `None` = the process config.
    pub fn engine_config(&self, slug: &str) -> Option<&'static crate::config::RuntimeConfig> {
        self.engine_cfg.read().get(slug).copied()
    }

    /// Residency state of `slug` (defaults to [`Residency::Auto`]).
    pub fn residency(&self, slug: &str) -> Residency {
        self.residency.read().get(slug).copied().unwrap_or_default()
    }

    /// Set the residency state of `slug`. `Auto` clears the override.
    pub fn set_residency(&self, slug: &str, state: Residency) {
        {
            let mut map = self.residency.write();
            match state {
                Residency::Auto => {
                    map.remove(slug);
                }
                _ => {
                    map.insert(slug.to_string(), state);
                }
            }
        }
        self.refresh_up(slug);
    }

    /// True when `slug` is held in hot standby (weights stay resident in VRAM; new inference
    /// requests are rejected with 503 `model_standby` until activated).
    #[inline]
    pub fn is_standby(&self, slug: &str) -> bool {
        if !self.standby_any.load(std::sync::atomic::Ordering::Relaxed) {
            return false;
        }
        self.standby.read().contains(slug)
    }

    /// Place `slug` into hot standby (`on = true`) or return it to active serving (`on = false`).
    pub fn set_standby(&self, slug: &str, on: bool) {
        {
            let mut set = self.standby.write();
            if on {
                set.insert(slug.to_string());
            } else {
                set.remove(slug);
            }
            self.standby_any
                .store(!set.is_empty(), std::sync::atomic::Ordering::Release);
        }
        if let Some(dp) = self.dp_set(slug) {
            for r in &dp.ranks {
                self.refresh_up(&r.key);
            }
        } else {
            self.refresh_up(slug);
        }
    }

    /// Atomically activate `active` and put every other hosted model into hot standby.
    /// Returns the sorted list of models now in hot standby.
    pub fn activate_exclusive(&self, active: &str) -> Vec<String> {
        let hosted = self.all_hosted_models();
        let mut standbys = Vec::new();
        {
            let mut set = self.standby.write();
            set.clear();
            for name in &hosted {
                if name != active {
                    set.insert(name.clone());
                    standbys.push(name.clone());
                }
            }
            self.standby_any
                .store(!set.is_empty(), std::sync::atomic::Ordering::Release);
        }
        for name in &hosted {
            if let Some(dp) = self.dp_set(name) {
                for r in &dp.ranks {
                    self.refresh_up(&r.key);
                }
            } else {
                self.refresh_up(name);
            }
        }
        standbys
    }

    /// Sorted list of models currently in hot standby.
    pub fn standby_models(&self) -> Vec<String> {
        if !self.standby_any.load(std::sync::atomic::Ordering::Relaxed) {
            return Vec::new();
        }
        let mut names: Vec<String> = self.standby.read().iter().cloned().collect();
        names.sort();
        names
    }

    /// Every canonical model name hosted by this server (registry + packet ASR + packet TTS), sorted.
    pub fn all_hosted_models(&self) -> Vec<String> {
        let mut names = self.registry.slugs();
        #[cfg(feature = "cuda")]
        {
            names.extend(crate::asr::serving::packet_model_names());
            names.extend(crate::tts::serving::packet_model_names(self));
        }
        names.sort();
        names.dedup();
        names
    }

    /// True if `slug` names any model hosted by this server (registry or standalone packet engine).
    pub fn model_is_hosted(&self, slug: &str) -> bool {
        self.registry.contains(slug) || packet_model(self, slug)
    }

    /// Resolve configured `PLOW_STANDBY_MODELS` / `--standby-model` aliases against hosted models
    /// and fail closed on any unknown model name so typos are never silently ignored.
    pub fn validate_standby_models(&self) -> std::result::Result<(), String> {
        let raw: Vec<String> = self.standby.read().iter().cloned().collect();
        if raw.is_empty() {
            return Ok(());
        }
        let mut resolved = rustc_hash::FxHashSet::default();
        let mut unknown = Vec::new();
        for name in raw {
            let canonical = self.registry.resolve(&name).unwrap_or_else(|| name.clone());
            if self.model_is_hosted(&canonical) {
                resolved.insert(canonical);
            } else {
                unknown.push(name);
            }
        }
        if !unknown.is_empty() {
            unknown.sort();
            let hosted = self.all_hosted_models();
            return Err(format!(
                "unknown standby model(s) {unknown:?} in --standby-model / PLOW_STANDBY_MODELS \
                 (hosted models: {hosted:?})"
            ));
        }
        let canonical_list: Vec<String> = {
            let mut set = self.standby.write();
            *set = resolved;
            self.standby_any
                .store(!set.is_empty(), std::sync::atomic::Ordering::Release);
            set.iter().cloned().collect()
        };
        for slug in &canonical_list {
            if let Some(dp) = self.dp_set(slug) {
                for r in &dp.ranks {
                    self.refresh_up(&r.key);
                }
            } else {
                self.refresh_up(slug);
            }
        }
        Ok(())
    }

    /// Standard 503 response for requests targeting a model held in hot standby.
    pub(crate) fn standby_error(model: &str) -> axum::response::Response {
        api_error(
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            format!(
                "model '{model}' is in hot standby (weights resident; activate via control plane)"
            ),
            "server_error",
            Some("model_standby"),
            Some("model".into()),
        )
    }

    pub fn model_metrics(&self, slug: &str) -> Arc<Metrics> {
        // A DP model's own counters (a front's, before it routes) land on rank 0.
        if let Some(set) = self.dp_set(slug) {
            return Arc::clone(&set.ranks[0].metrics);
        }
        if let Some(metrics) = self.model_metrics.read().get(slug) {
            return metrics.clone();
        }
        let mut models = self.model_metrics.write();
        models.retain(|name, metrics| {
            let keep = self.registry.contains(name)
                || Arc::strong_count(metrics) > 1
                || self.dp_rank(name).is_some();
            if !keep {
                self.metrics.accumulate_counters(metrics);
            }
            keep
        });
        Arc::clone(models.entry(slug.to_owned()).or_default())
    }

    /// Register a dispatcher for a model slug. Called once at startup.
    pub fn install_mux(&self, slug: String, m: mux::ModelMux) {
        let dp = self.dp_rank(&slug).is_some();
        let key = dp.then(|| slug.clone());
        self.muxes.write().insert(slug, m);
        if let Some(key) = key {
            self.refresh_up(&key);
        }
    }

    /// Remove a dispatcher (S1 eviction) — new lookups fail fast; the caller
    /// drains the returned handle before dropping the engine.
    pub fn remove_mux(&self, slug: &str) -> Option<mux::ModelMux> {
        let m = self.muxes.write().remove(slug);
        self.refresh_up(slug);
        m
    }

    /// Every installed dispatcher.
    pub fn all_muxes(&self) -> Vec<mux::ModelMux> {
        self.muxes.read().values().cloned().collect()
    }

    /// Look up the dispatcher for a slug (clones the underlying Sender).
    pub fn mux(&self, slug: &str) -> Option<mux::ModelMux> {
        self.muxes
            .read()
            .get(slug)
            .filter(|m| !m.retiring())
            .cloned()
    }

    /// Retain the retiring dispatcher until its completion fence is observed.
    /// Keeping this handle survives cancellation of an eviction future.
    pub(crate) fn mux_for_retirement(&self, slug: &str) -> Option<mux::ModelMux> {
        let mux = self.muxes.read().get(slug).cloned()?;
        mux.retire();
        self.refresh_up(slug);
        Some(mux)
    }

    /// Run one request end-to-end: tokenize the prompt, then autoregressively
    /// decode `gen.max_tokens` tokens, each produced by running the decode
    /// bucket's schedule and letting the **gated host `SAMPLE` packet** turn the
    /// logits into a token id on the [`HostExecutor`] (or, if the bucket carries
    /// no sample packet, sampling directly). Real runtime path: bucket select →
    /// counter-gated execution → host sample → detokenize → stream.
    ///
    /// Logits come from the arena's logits buffer; with no checkpoint loaded the
    /// CPU golden numerics are the documented seam, so [`reference_logits`]
    /// supplies a deterministic, request-seeded distribution — the *mechanics*
    /// (gating, host sampling, detok) are real; only the logit values stand in
    /// until weights + numerics are wired.
    pub fn generate(&self, model: &str, prompt: &str, gen: &GenParams) -> Result<(String, usize)> {
        self.generate_with_bucket(model, prompt, gen, None)
    }

    /// Same as [`generate`], but with an optional bucket override chosen by the
    /// muxer (which sees the joined batch, not this single request).
    pub fn generate_with_bucket(
        &self,
        model: &str,
        prompt: &str,
        gen: &GenParams,
        bucket_override: Option<BucketKey>,
    ) -> Result<(String, usize)> {
        Metrics::inc(&self.metrics.requests);
        let bundle = self.registry.get(model)?;
        // The model's own tokenizer (real HF `tokenizer.json` when present).
        let tok = bundle.tokenizer();
        let prompt_ids = tok.encode(prompt);

        let scheduler = Scheduler::new(&self.execset);
        let seq = prompt_ids.len().max(1) as i64;
        let key = bucket_override.or_else(|| {
            batching::select_bucket(&bundle, Phase::Decode, 1, seq)
                .or_else(|| bundle.bucket_keys().find(|k| k.phase == Phase::Decode))
                .or_else(|| bundle.bucket_keys().next())
        });
        let bucket = key.and_then(|k| bundle.bucket(k));
        let vocab = bucket.map(sample_vocab).unwrap_or(256);

        // Per-token hot-loop state, built once per request: the observer (host
        // executor + span buffer), sampling params, the counter pool (reset by
        // `run_reference_traced_reuse` each token), and the program's stream
        // bucketing. The loop below performs no per-token allocation.
        let mut obs = RunObserver::new(self.record_trace, RUN_INDIRECTION_SIZE);
        obs.host.params = gen.params.clone();
        let mut run = bucket.map(|b| {
            let pool = scheduler.pool_for(b);
            let streams = crate::device::cpu::StreamSet::new(&b.program, pool.len());
            (b, pool, streams)
        });

        let mut out_ids: Vec<u32> = Vec::new();
        let mut executed_total = 0usize;

        for step in 0..gen.max_tokens.max(1) {
            obs.host.tokens.clear();
            obs.host.rng01 = seeded_unit_with(&prompt_ids, &out_ids, step, gen.seed);
            reference_logits(&prompt_ids, &out_ids, vocab, &mut obs.host.logits);

            let token = if let Some((bucket, pool, streams)) = run.as_mut() {
                let stats = self.execset.run_reference_traced_reuse(
                    &bucket.program,
                    pool,
                    &mut obs,
                    streams,
                );
                if !stats.completed {
                    return Err(RuntimeError::Deadlock(format!(
                        "bucket did not complete: {}/{} fired",
                        stats.executed, stats.total
                    )));
                }
                executed_total += stats.executed;
                if self.record_trace {
                    let mut tl = self.trace.lock();
                    for span in obs.spans.drain(..) {
                        tl.push(span);
                    }
                }
                // The gated SAMPLE packet wrote a token; else sample directly.
                obs.host.tokens.last().copied().unwrap_or_else(|| {
                    sample::sample(&obs.host.logits, &obs.host.params, None, obs.host.rng01)
                })
            } else {
                sample::sample(&obs.host.logits, &obs.host.params, None, obs.host.rng01)
            };

            out_ids.push(token);
            // Stop on a newline byte (a simple, deterministic stop condition).
            if token % 256 == u32::from(b'\n') {
                break;
            }
        }

        Ok((tok.decode(&out_ids), executed_total))
    }

    /// Chrome-trace JSON accumulated from traced runs (empty if `--trace` off).
    pub fn trace_json(&self) -> String {
        self.trace.lock().to_chrome_json()
    }

    /// One batched decode step: fire the bucket **once** for every live slot.
    /// The mux prepares `obs.host` before calling (row-major `B×vocab`
    /// logits, per-row params/rng, `slot_tokens.resize(B, 0)`); on return the
    /// row-`b` produced token is at `obs.host.slot_tokens[b]`. Requires the
    /// bucket to carry a `TOKEN_SAMPLE_BATCH` packet — the fallback to per-slot
    /// [`step_token`] is the caller's responsibility.
    pub(crate) fn step_batch(
        &self,
        bucket: &Bucket,
        pool: &crate::exec::counters::CounterPool,
        streams: &mut crate::device::cpu::StreamSet,
        obs: &mut RunObserver,
    ) -> Result<usize> {
        let stats = self
            .execset
            .run_reference_traced_reuse(&bucket.program, pool, obs, streams);
        if !stats.completed {
            return Err(RuntimeError::Deadlock(format!(
                "bucket did not complete: {}/{} fired",
                stats.executed, stats.total
            )));
        }
        if self.record_trace {
            let mut tl = self.trace.lock();
            for span in obs.spans.drain(..) {
                tl.push(span);
            }
        }
        Ok(stats.executed)
    }

    /// One decode step for a single slot: fill reference logits, run the
    /// counter-gated bucket walk once, return the sampled token. The mux
    /// engine calls this per live slot per tick; caller-owned buffers
    /// (observer, counter pool, stream set) keep the hot path allocation-free.
    pub(crate) fn step_token(
        &self,
        bucket: &Bucket,
        pool: &crate::exec::counters::CounterPool,
        streams: &mut crate::device::cpu::StreamSet,
        obs: &mut RunObserver,
        prompt_ids: &[u32],
        out_ids: &[u32],
        step: usize,
        vocab: usize,
        seed: Option<u64>,
    ) -> Result<(u32, usize)> {
        obs.host.tokens.clear();
        obs.host.rng01 = seeded_unit_with(prompt_ids, out_ids, step, seed);
        reference_logits(prompt_ids, out_ids, vocab, &mut obs.host.logits);

        let stats = self
            .execset
            .run_reference_traced_reuse(&bucket.program, pool, obs, streams);
        if !stats.completed {
            return Err(RuntimeError::Deadlock(format!(
                "bucket did not complete: {}/{} fired",
                stats.executed, stats.total
            )));
        }
        if self.record_trace {
            let mut tl = self.trace.lock();
            for span in obs.spans.drain(..) {
                tl.push(span);
            }
        }
        let token = obs.host.tokens.last().copied().unwrap_or_else(|| {
            sample::sample(&obs.host.logits, &obs.host.params, None, obs.host.rng01)
        });
        Ok((token, stats.executed))
    }
}

/// Maximum request body this server accepts.
///
/// axum's default is 2 MiB, chosen for ordinary web forms, and it is applied by
/// the `Json` extractor BEFORE any handler runs — so a long-context chat
/// request was refused with a bare 413 and no error envelope. A million-token
/// conversation is several MiB of JSON; the cap belongs at a size that reflects
/// what this server is for.
pub const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Build the axum app.
pub fn app(state: Arc<AppState>) -> Router {
    let router = Router::new();
    #[cfg(feature = "cuda")]
    let router = crate::tts::serving::routes(router);
    let router = router
        .route("/v1/chat/completions", post(chat::chat_completions))
        .route("/v1/requests/:id/reasoning_end", post(chat::reasoning_end))
        .route("/v1/completions", post(completion::completions))
        .route("/tokenize", post(tokenize::tokenize))
        .route("/detokenize", post(tokenize::detokenize))
        .route("/v1/tokenize", post(tokenize::tokenize))
        .route("/v1/detokenize", post(tokenize::detokenize))
        .route("/models", get(models::list_models))
        .route(
            "/models/:id",
            get(models::get_model).fallback(models::model_route_fallback),
        )
        .route("/v1/models", get(models::list_models))
        // GET only, with a 404 fallback for every other method. The admin
        // routes live at `/v1/models/load|unload|status`, and a bare
        // `get(...)` here answered a POST to one of those with 405 on the
        // PUBLIC router — announcing that the control plane exists on a
        // listener that does not serve it. Static paths still win on the
        // merged router, so admin keeps working where it is mounted.
        .route(
            "/v1/models/:id",
            get(models::get_model).fallback(models::model_route_fallback),
        )
        // BOTH spellings. vLLM serves `/health`, and every k8s probe and
        // benchmark harness copied from vLLM asks for it; plowrt served only
        // `/healthz`, so all of them got a 404 from a healthy server.
        .route("/health", get(healthz))
        .route("/healthz", get(health_probe))
        .route("/version", get(version_handler))
        .route("/metrics", get(metrics_handler))
        .route("/v1/metrics", get(metrics_snapshot_handler))
        .route("/trace", get(trace_handler))
        .route("/v1/turns/:session", get(turns::session_turns))
        .route("/v1/placement", get(placement_handler))
        .layer(axum::extract::DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(Arc::clone(&state));
    #[cfg(feature = "cuda")]
    let router =
        router.merge(crate::asr::serving::AsrServer::for_serve(state).transcription_router(true));
    router
}

/// `GET /trace` — Chrome-trace JSON from traced live runs (§O, `--trace`).
async fn trace_handler(
    axum::extract::State(state): axum::extract::State<Arc<AppState>>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    ([("content-type", "application/json")], state.trace_json()).into_response()
}

async fn health_probe(state: axum::extract::State<Arc<AppState>>) -> axum::response::Response {
    use axum::response::IntoResponse;
    let (code, text) = healthz(state.clone()).await;
    #[cfg(feature = "cuda")]
    if crate::tts::serving::has_speech(&state) {
        return (
            code,
            axum::Json(serde_json::json!({"ok":code.is_success()})),
        )
            .into_response();
    }
    (code, text).into_response()
}

pub(crate) async fn healthz(
    axum::extract::State(state): axum::extract::State<Arc<AppState>>,
) -> (axum::http::StatusCode, String) {
    if *state.shutdown.borrow() {
        return (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "shutting down".into(),
        );
    }
    let (dead, degraded) = dead_engines(&state);
    if dead.is_empty() && !degraded.is_empty() {
        return (
            axum::http::StatusCode::OK,
            format!("degraded: DP ranks dead: {}", degraded.join(",")),
        );
    }
    if dead.is_empty() {
        (axum::http::StatusCode::OK, "ok".into())
    } else {
        (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            format!(
                "engine dead (fatal device fault or ASR encoder exit): {}",
                dead.join(",")
            ),
        )
    }
}

/// `GET /version` — vLLM parity version endpoint.
async fn version_handler() -> (axum::http::StatusCode, axum::Json<serde_json::Value>) {
    (
        axum::http::StatusCode::OK,
        axum::Json(serde_json::json!({
            "version": env!("CARGO_PKG_VERSION")
        })),
    )
}

/// Models that can no longer serve (a fatal device fault or an ASR encoder exit), and DP ranks
/// that died while their set still has a live rank.
pub fn dead_engines(state: &AppState) -> (Vec<String>, Vec<String>) {
    let dead: Vec<String> = state
        .model_metrics
        .read()
        .iter()
        .filter(|(_, m)| m.engine_dead.load(std::sync::atomic::Ordering::Relaxed))
        .map(|(slug, _)| slug.clone())
        .collect();
    #[cfg(feature = "cuda")]
    let dead = [
        dead,
        crate::asr::serving::dead_encoders(),
        crate::tts::serving::dead_packet_models(state),
    ]
    .concat();
    // A DP model with a live rank still serves: report the dead ranks, answer 200.
    let (degraded, dead): (Vec<String>, Vec<String>) = dead.into_iter().partition(|key| {
        state
            .dp_rank(key)
            .is_some_and(|(set, _)| set.ranks.iter().any(|r| !dead_rank(&r.metrics)))
    });
    (dead, degraded)
}

/// `GET /v1/placement`: device groups, the instances placed on each, and every DP model's
/// ranks with their vendor (docs/arch/30 §2.4).
async fn placement_handler(
    axum::extract::State(state): axum::extract::State<Arc<AppState>>,
) -> axum::Json<serde_json::Value> {
    use serde_json::json;
    let tag = |v: Option<hwspec::Vendor>| v.map_or("host", crate::device::vendor_tag);
    let mut instances: Vec<(String, usize)> = state
        .slug_group
        .read()
        .iter()
        .map(|(k, g)| (k.clone(), *g))
        .collect();
    instances.sort_unstable();
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    let groups: Vec<_> = state
        .managers()
        .iter()
        .enumerate()
        .map(|(g, m)| {
            json!({
                "group": g,
                "vendor": tag(m.vendor()),
                "devices": m.ordinals().iter().map(|o| format!("{}:{o}", tag(m.vendor()))).collect::<Vec<_>>(),
                "instances": instances.iter().filter(|i| i.1 == g).map(|i| i.0.as_str()).collect::<Vec<_>>(),
            })
        })
        .collect();
    #[cfg(not(any(feature = "cuda", feature = "hsa", feature = "cpu")))]
    let groups: Vec<serde_json::Value> = Vec::new();
    let models: Vec<_> = state
        .registry
        .slugs()
        .into_iter()
        .map(|slug| {
            let ranks: Vec<_> = state
                .dp_set(&slug)
                .map(|set| {
                    set.ranks
                        .iter()
                        .map(|r| {
                            json!({
                                "rank": r.rank,
                                "key": r.key,
                                "vendor": tag(r.vendor),
                                "device": format!("{}:{}", tag(r.vendor), r.ordinal),
                                "group": r.group,
                                "up": r.cand().up,
                                "samples": set.rank_samples(r.rank),
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            json!({
                "model": slug,
                "vendors": state.registry.vendors(&slug).into_iter().map(crate::device::vendor_tag).collect::<Vec<_>>(),
                "group": state.slug_group(&slug),
                "dp": ranks,
            })
        })
        .collect();
    axum::Json(json!({ "groups": groups, "models": models }))
}

fn dp_metrics(out: &mut String, router: &dp::DpRouter, state: &AppState) {
    use crate::obs::serving::{escape_label, family};
    use std::fmt::Write;
    use std::sync::atomic::Ordering::Relaxed;
    let mut sets: Vec<_> = router.sets().collect();
    sets.sort_unstable_by(|a, b| a.model.cmp(&b.model));
    family(
        out,
        "plowrt_dp_rank_info",
        "gauge",
        "DP rank placement: the device its group starts at.",
    );
    for set in &sets {
        for r in &set.ranks {
            let m = escape_label(&set.model);
            let _ = writeln!(
                out,
                "plowrt_dp_rank_info{{model_name=\"{m}\",engine=\"{}\",device=\"{}\",vendor=\"{}\"}} 1",
                r.rank,
                r.ordinal,
                r.vendor.map_or("", crate::device::vendor_tag)
            );
        }
    }
    family(
        out,
        "plowrt_dp_rank_up",
        "gauge",
        "DP rank has a dispatcher and admits requests.",
    );
    for set in &sets {
        for r in &set.ranks {
            let m = escape_label(&set.model);
            let _ = writeln!(
                out,
                "plowrt_dp_rank_up{{model_name=\"{m}\",engine=\"{}\"}} {}",
                r.rank,
                u8::from(r.is_up() && state.residency(&r.key).admits())
            );
        }
    }
    family(
        out,
        "plowrt_dp_rank_load",
        "gauge",
        "DP router load signal: (queued + active) / slots + KV pressure.",
    );
    for set in &sets {
        for r in &set.ranks {
            let m = escape_label(&set.model);
            let _ = writeln!(
                out,
                "plowrt_dp_rank_load{{model_name=\"{m}\",engine=\"{}\"}} {}",
                r.rank,
                dp::load(&r.cand())
            );
        }
    }
    family(
        out,
        "plowrt_dp_route_decisions_total",
        "counter",
        "DP routing decisions by the rule that chose the rank.",
    );
    for set in &sets {
        for reason in dp::Reason::ALL {
            let m = escape_label(&set.model);
            let _ = writeln!(
                out,
                "plowrt_dp_route_decisions_total{{model_name=\"{m}\",reason=\"{}\"}} {}",
                reason.as_str(),
                set.stats.decisions[reason as usize].load(Relaxed)
            );
        }
    }
    for (name, help, read) in [
        (
            "plowrt_dp_route_retries_total",
            "Requests resubmitted to another rank after the first closed.",
            (|s: &dp::DpStats| s.retries.load(Relaxed)) as fn(&dp::DpStats) -> u64,
        ),
        (
            "plowrt_route_probes_total",
            "Prefix-cache probes the DP router made.",
            |s| s.probes.load(Relaxed),
        ),
        (
            "plowrt_route_probe_contended_total",
            "Prefix-cache probes skipped because the cache lock was held.",
            |s| s.probe_contended.load(Relaxed),
        ),
    ] {
        family(out, name, "counter", help);
        for set in &sets {
            let _ = writeln!(
                out,
                "{name}{{model_name=\"{}\"}} {}",
                escape_label(&set.model),
                read(&set.stats)
            );
        }
    }
    family(
        out,
        "plowrt_dp_route_seconds",
        "gauge",
        "DP route wall time, upper bound of the log2 bucket at the quantile.",
    );
    for set in &sets {
        for q in [0.5, 0.99, 0.999] {
            let _ = writeln!(
                out,
                "plowrt_dp_route_seconds{{model_name=\"{}\",quantile=\"{q}\"}} {}",
                escape_label(&set.model),
                set.stats.route_ns_quantile(q) as f64 * 1e-9
            );
        }
    }
    family(
        out,
        "plowrt_dp_sessions",
        "gauge",
        "Sessions pinned to a DP rank.",
    );
    for set in &sets {
        let _ = writeln!(
            out,
            "plowrt_dp_sessions{{model_name=\"{}\"}} {}",
            escape_label(&set.model),
            set.sessions()
        );
    }
}

fn dead_rank(m: &Metrics) -> bool {
    m.engine_dead.load(std::sync::atomic::Ordering::Relaxed)
}

fn packet_model(state: &AppState, slug: &str) -> bool {
    #[cfg(feature = "cuda")]
    return crate::asr::serving::packet_model_names()
        .iter()
        .any(|n| n == slug)
        || state.speech_packets.read().contains_key(slug);
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (state, slug);
        false
    }
}

fn metrics_models(state: &AppState) -> Vec<(String, Arc<Metrics>, bool)> {
    let mut metrics = state.model_metrics.write();
    for slug in state.registry.slugs() {
        match state.dp_set(&slug) {
            Some(set) => {
                for r in &set.ranks {
                    metrics
                        .entry(r.key.clone())
                        .or_insert_with(|| Arc::clone(&r.metrics));
                }
            }
            None => {
                metrics.entry(slug).or_default();
            }
        }
    }
    metrics.retain(|slug, metrics| {
        let keep = state.registry.contains(slug) && state.dp_set(slug).is_none()
            || Arc::strong_count(metrics) > 1
            || state.dp_rank(slug).is_some();
        if !keep {
            state.metrics.accumulate_counters(metrics);
        }
        keep
    });
    let mut models: Vec<_> = metrics
        .iter()
        .map(|(slug, m)| {
            (
                slug.clone(),
                Arc::clone(m),
                (state.mux(slug).is_some() && state.residency(slug).admits()
                    || packet_model(state, slug))
                    && !state.is_standby(slug)
                    && !dead_rank(m),
            )
        })
        .collect();
    models.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    models
}

async fn metrics_snapshot_handler(
    axum::extract::State(state): axum::extract::State<Arc<AppState>>,
) -> axum::Json<crate::obs::serving::RuntimeSnapshot> {
    axum::Json(crate::obs::serving::snapshot(&metrics_models(&state)))
}

/// Multimodal slab occupancy and encoder counters, one series per engine with media.
fn mm_metrics(out: &mut String, state: &AppState) {
    use std::fmt::Write;
    use std::sync::atomic::Ordering::Relaxed;
    let mm = state.mm.read();
    let mut engines: Vec<_> = mm
        .iter()
        .map(|(k, m)| (crate::obs::serving::model_labels(k), m))
        .collect();
    if engines.is_empty() {
        return;
    }
    engines.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    type Value = fn(&mm::MmModel) -> u64;
    let plain: [(&str, &str, &str, Value); 4] = [
        (
            "plowrt_mm_slab_rows",
            "gauge",
            "Soft-token rows the engine's multimodal slab holds.",
            |m| m.slab().occupancy().2.into(),
        ),
        (
            "plowrt_mm_slab_rows_reserved",
            "gauge",
            "Slab rows reserved by admitted media requests.",
            |m| m.slab().occupancy().0.into(),
        ),
        (
            "plowrt_mm_slab_rows_staged",
            "gauge",
            "Slab rows staged on the device for in-flight prompts.",
            |m| m.slab().occupancy().1.into(),
        ),
        (
            "plowrt_mm_slab_full_total",
            "counter",
            "Media requests refused with 503 because the slab had no room.",
            |m| m.stats.slab_full.load(Relaxed),
        ),
    ];
    for (name, kind, help, value) in plain {
        crate::obs::serving::family(out, name, kind, help);
        for (labels, m) in &engines {
            let _ = writeln!(out, "{name}{{{labels}}} {}", value(m));
        }
    }
    crate::obs::serving::family(
        out,
        "plowrt_mm_encode_total",
        "counter",
        "Encoder calls (one image batch or one audio clip).",
    );
    for (labels, m) in &engines {
        for (kind, s) in [("image", &m.stats.image), ("audio", &m.stats.audio)] {
            let _ = writeln!(
                out,
                "plowrt_mm_encode_total{{{labels},kind=\"{kind}\"}} {}",
                s.calls.load(Relaxed)
            );
        }
    }
    crate::obs::serving::family(
        out,
        "plowrt_mm_encode_seconds_total",
        "counter",
        "Encoder wall time from submit to rows ready, queueing included.",
    );
    for (labels, m) in &engines {
        for (kind, s) in [("image", &m.stats.image), ("audio", &m.stats.audio)] {
            let _ = writeln!(
                out,
                "plowrt_mm_encode_seconds_total{{{labels},kind=\"{kind}\"}} {}",
                s.micros.load(Relaxed) as f64 / 1e6
            );
        }
    }
}

/// Write every model's `bucket demand:` lines for the interval since the last call
/// (`obs::bucket`; nothing with `PLOW_BUCKET_LOG_S=0`).
pub fn log_bucket_demand(state: &AppState) {
    if crate::config::RuntimeConfig::process_get().bucket_log_s == 0 {
        return;
    }
    for (slug, metrics, _) in metrics_models(state) {
        metrics.buckets.log(&slug);
    }
}

/// The periodic `bucket demand:` log: one process task, off every dispatcher.
pub fn spawn_bucket_demand_log(state: Arc<AppState>) {
    let every = crate::config::RuntimeConfig::process_get().bucket_log_s;
    if every == 0 {
        return;
    }
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(std::time::Duration::from_secs(u64::from(every)));
        tick.tick().await;
        loop {
            tick.tick().await;
            let state = Arc::clone(&state);
            let _ = tokio::task::spawn_blocking(move || log_bucket_demand(&state)).await;
        }
    });
}

/// Model memory & hibernation metrics for Prometheus (`/metrics`).
fn model_memory_metrics(out: &mut String, state: &AppState) {
    use std::fmt::Write;

    crate::obs::serving::family(
        out,
        "plowrt_model_is_dormant",
        "gauge",
        "Whether the model is hibernating in dormant state (1 = dormant, 0 = otherwise).",
    );
    for slug in state.registry.slugs() {
        let is_dormant = u8::from(state.residency(&slug) == Residency::Dormant);
        let label = crate::obs::serving::escape_label(&slug);
        let _ = writeln!(
            out,
            "plowrt_model_is_dormant{{model=\"{label}\"}} {is_dormant}"
        );
    }

    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    {
        crate::obs::serving::family(
            out,
            "plowrt_model_physical_weights_bytes",
            "gauge",
            "Committed physical VRAM for weights and activations in bytes (0 when dormant or unloaded).",
        );
        for slug in state.registry.slugs() {
            let label = crate::obs::serving::escape_label(&slug);
            let bytes =
                if state.residency(&slug) == Residency::Dormant || !state.has_gpu_engine(&slug) {
                    0u64
                } else {
                    state
                        .manager_for(&slug)
                        .and_then(|m| m.plan(&slug))
                        .map_or(0, |p| p.weights_bytes)
                };
            let _ = writeln!(
                out,
                "plowrt_model_physical_weights_bytes{{model=\"{label}\"}} {bytes}"
            );
        }

        crate::obs::serving::family(
            out,
            "plowrt_model_reserved_weights_bytes",
            "gauge",
            "Virtual address reservation for weights and activations in bytes (retained across hibernation).",
        );
        for slug in state.registry.slugs() {
            let label = crate::obs::serving::escape_label(&slug);
            let bytes = if state.has_gpu_engine(&slug) {
                state
                    .manager_for(&slug)
                    .and_then(|m| m.plan(&slug))
                    .map_or(0, |p| p.weights_bytes)
            } else {
                0u64
            };
            let _ = writeln!(
                out,
                "plowrt_model_reserved_weights_bytes{{model=\"{label}\"}} {bytes}"
            );
        }
    }
}

async fn metrics_handler(
    axum::extract::State(state): axum::extract::State<Arc<AppState>>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let models = metrics_models(&state);
    let aggregate = Metrics::default();
    aggregate.accumulate(&state.metrics);
    for (_, metrics, _) in &models {
        aggregate.accumulate(metrics);
    }
    let mut out = aggregate.to_prometheus();
    #[cfg(feature = "cuda")]
    cuda_group::write_transport_metrics(&mut out);
    for (index, (slug, metrics, _)) in models.iter().enumerate() {
        let label = crate::obs::serving::model_labels(slug);
        for line in metrics
            .to_prometheus()
            .replace("plowrt_", "plowrt_model_")
            .lines()
        {
            if line.starts_with('#') {
                if index == 0 {
                    out.push_str(line);
                    out.push('\n');
                }
                continue;
            }
            if let Some((name, value)) = line.split_once(' ') {
                use std::fmt::Write;
                let _ = writeln!(out, "{name}{{{label}}} {value}");
            }
        }
    }
    crate::obs::serving::ServingMetrics::write(&mut out, &models);
    if let Some(router) = state.dp() {
        dp_metrics(&mut out, router, &state);
    }
    mm_metrics(&mut out, &state);
    model_memory_metrics(&mut out, &state);
    // Prefix-cache (VMM) counters, one block per GPU-served model, read
    // through the engine-lock-free stats handles — series stay continuous
    // under sustained inference (only the pool mutex is taken, µs holds).
    #[cfg(feature = "cuda")]
    for (name, kind, help) in [
        (
            "attach_hits_total",
            "counter",
            "Successful prefix attach requests.",
        ),
        (
            "attach_misses_total",
            "counter",
            "Prefix attach requests without a reusable prefix.",
        ),
        (
            "tokens_queried_total",
            "counter",
            "Prompt tokens queried for prefix cache reuse.",
        ),
        (
            "tokens_attached_total",
            "counter",
            "Tokens attached from reusable prefix blocks.",
        ),
        (
            "hash_collisions_total",
            "counter",
            "Prefix hash collisions detected.",
        ),
        (
            "blocks_shared_mapped_total",
            "counter",
            "Shared prefix blocks mapped.",
        ),
        (
            "nodes_evicted_total",
            "counter",
            "Prefix tree nodes evicted.",
        ),
        ("blocks_live", "gauge", "Live prefix pool blocks."),
        (
            "blocks_stale",
            "gauge",
            "Retired-window blocks still mapped, awaiting the reclaimer.",
        ),
        (
            "blocks_pooled",
            "gauge",
            "Zero-reference blocks parked in the reuse pool.",
        ),
        ("cache_blocks", "gauge", "Prefix cache blocks."),
        ("cache_bytes", "gauge", "Prefix cache bytes."),
        ("snapshot_bytes", "gauge", "Prefix snapshot bytes."),
        ("snapshots_live", "gauge", "Boundary snapshots published."),
        (
            "snapshots_shared",
            "gauge",
            "Boundary snapshots in the recently used twice-attached tier.",
        ),
        (
            "snapshots_share",
            "gauge",
            "Boundary snapshots flagged as a shared-prefix end.",
        ),
        (
            "snapshots_evicted_total",
            "counter",
            "Prefix snapshots evicted.",
        ),
        (
            "eviction_units_total",
            "counter",
            "Suffix evictions: a boundary plus the blocks only it kept attachable.",
        ),
        (
            "eviction_unit_bytes_total",
            "counter",
            "Bytes freed by suffix evictions.",
        ),
        (
            "snapshots_branch",
            "gauge",
            "Boundary snapshots with two or more retained continuations.",
        ),
        (
            "snapshots_retired_total",
            "counter",
            "Boundary snapshots retired as superseded by their single continuation.",
        ),
        (
            "snapshots_touched_total",
            "counter",
            "Metadata-only refreshes of an already published boundary.",
        ),
        (
            "publishes_prompt_end_total",
            "counter",
            "Boundary snapshots published at a prompt end.",
        ),
        (
            "publishes_shared_end_total",
            "counter",
            "Boundary snapshots published at a shared-prefix end.",
        ),
        (
            "publishes_checkpoint_total",
            "counter",
            "Boundary snapshots published at an awaited checkpoint.",
        ),
        (
            "publishes_turn_end_total",
            "counter",
            "Boundary snapshots published at a turn end (legacy session output).",
        ),
        (
            "attach_prompt_end_total",
            "counter",
            "Attaches whose attach point was a prompt-end boundary.",
        ),
        (
            "attach_block_total",
            "counter",
            "Attaches that fell back to a block-aligned checkpoint (prompt end evicted).",
        ),
        (
            "attach_shared_total",
            "counter",
            "Attaches that hit only a shared-prefix end.",
        ),
        (
            "tokens_attached_prompt_end_total",
            "counter",
            "Prompt rows attached at prompt-end boundaries.",
        ),
        (
            "tokens_attached_block_total",
            "counter",
            "Prompt rows attached at block-aligned checkpoints.",
        ),
        (
            "tokens_attached_shared_total",
            "counter",
            "Prompt rows attached at shared-prefix ends.",
        ),
        (
            "tokens_lost_prompt_end_total",
            "counter",
            "Prompt rows recomputed after a prompt-end attach.",
        ),
        (
            "tokens_lost_block_total",
            "counter",
            "Prompt rows recomputed after a block-aligned attach.",
        ),
        (
            "tokens_lost_shared_total",
            "counter",
            "Prompt rows recomputed after a shared-prefix attach.",
        ),
        (
            "tokens_lost_miss_total",
            "counter",
            "Prompt rows recomputed after a miss.",
        ),
        (
            "host_snapshots",
            "gauge",
            "Boundary snapshots resident in the pinned host tier.",
        ),
        (
            "host_snapshot_bytes",
            "gauge",
            "Bytes of boundary snapshots resident in the pinned host tier.",
        ),
        (
            "host_capacity_bytes",
            "gauge",
            "Pinned host tier bytes allocated so far.",
        ),
        (
            "host_snapshots_spilled_total",
            "counter",
            "Boundary snapshots copied device to host on eviction.",
        ),
        (
            "host_snapshots_restored_total",
            "counter",
            "Boundary snapshots copied host to device for an attach or a prefetch.",
        ),
        (
            "host_evictions_total",
            "counter",
            "Boundary snapshots dropped from the host tier.",
        ),
        (
            "host_spill_fallbacks_total",
            "counter",
            "Evictions that freed a snapshot the host tier could not take.",
        ),
        (
            "host_prefetches_total",
            "counter",
            "Host to device restores queued by the admission probe ahead of the attach.",
        ),
        (
            "restore_holds_total",
            "counter",
            "Admissions held because the boundary's restore was still in flight.",
        ),
        (
            "host_fence_failures_total",
            "counter",
            "Spill copies whose fence failed; both buffers quarantined.",
        ),
        (
            "sessions_protected",
            "gauge",
            "Session boundaries inside PLOW_PREFIX_SESSION_TTL_S, protected from LRU.",
        ),
        (
            "session_demotions_total",
            "counter",
            "Session boundaries demoted after their TTL (snapshot and private blocks freed).",
        ),
        (
            "session_demoted_bytes_total",
            "counter",
            "Bytes freed by session demotions.",
        ),
        (
            "session_end_header_total",
            "counter",
            "Session boundaries dropped to the cold LRU band on the client's X-Session-End.",
        ),
        (
            "session_end_abort_total",
            "counter",
            "Session boundaries dropped to the cold LRU band on a client disconnect before the response completed.",
        ),
    ] {
        crate::obs::serving::family(&mut out, &format!("plowrt_prefix_{name}"), kind, help);
    }
    #[cfg(any(feature = "cuda", feature = "hsa"))]
    for (slug, h) in state.vmm_stats.read().iter() {
        let s = h.stats();
        let slug = crate::obs::serving::escape_label(slug);
        use std::fmt::Write;
        let _ = write!(
            out,
            "plowrt_prefix_attach_hits_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_attach_misses_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_tokens_queried_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_tokens_attached_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_hash_collisions_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_blocks_shared_mapped_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_nodes_evicted_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_blocks_live{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_blocks_stale{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_blocks_pooled{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_cache_blocks{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_cache_bytes{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_snapshot_bytes{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_snapshots_evicted_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_eviction_units_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_eviction_unit_bytes_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_snapshots_live{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_snapshots_shared{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_snapshots_share{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_snapshots_branch{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_snapshots_retired_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_snapshots_touched_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_publishes_prompt_end_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_publishes_shared_end_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_publishes_checkpoint_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_publishes_turn_end_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_attach_prompt_end_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_attach_block_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_attach_shared_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_tokens_attached_prompt_end_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_tokens_attached_block_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_tokens_attached_shared_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_tokens_lost_prompt_end_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_tokens_lost_block_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_tokens_lost_shared_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_tokens_lost_miss_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_host_snapshots{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_host_snapshot_bytes{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_host_capacity_bytes{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_host_snapshots_spilled_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_host_snapshots_restored_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_host_evictions_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_host_spill_fallbacks_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_host_prefetches_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_restore_holds_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_host_fence_failures_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_sessions_protected{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_session_demotions_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_session_demoted_bytes_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_session_end_header_total{{model=\"{slug}\"}} {}\n\
             plowrt_prefix_session_end_abort_total{{model=\"{slug}\"}} {}\n",
            s.attach_hits,
            s.attach_misses,
            s.tokens_queried,
            s.tokens_attached,
            s.hash_collisions,
            s.blocks_shared_mapped,
            s.nodes_evicted,
            s.blocks_live,
            s.blocks_stale,
            s.blocks_pooled,
            s.cache_blocks,
            s.cache_bytes,
            s.snapshot_bytes,
            s.snapshots_evicted,
            s.eviction_units,
            s.eviction_unit_bytes,
            s.snapshots_live,
            s.snapshots_shared,
            s.snapshots_share,
            s.snapshots_branch,
            s.snapshots_retired,
            s.snapshots_touched,
            s.publishes_prompt_end,
            s.publishes_shared_end,
            s.publishes_checkpoint,
            s.publishes_turn_end,
            s.attach_prompt_end,
            s.attach_block,
            s.attach_shared,
            s.tokens_attached_prompt_end,
            s.tokens_attached_block,
            s.tokens_attached_shared,
            s.tokens_lost_prompt_end,
            s.tokens_lost_block,
            s.tokens_lost_shared,
            s.tokens_lost_miss,
            s.host_snapshots,
            s.host_snapshot_bytes,
            s.host_capacity_bytes,
            s.snapshots_spilled,
            s.snapshots_restored,
            s.host_evictions,
            s.spill_fallbacks,
            s.host_prefetches,
            s.restore_holds,
            s.spill_fence_failures,
            s.sessions_protected,
            s.session_demotions,
            s.session_demoted_bytes,
            s.session_end_header,
            s.session_end_abort,
        );
    }
    #[cfg(feature = "cuda")]
    kv_store_metrics(&state, &mut out);
    (
        [("content-type", "text/plain; version=0.0.4; charset=utf-8")],
        out,
    )
        .into_response()
}

/// Build an OpenAI-shaped error response: `{"error": {message, type, code}}`.
///
/// Every error path in this server used to emit a bare `{"error": "<string>"}`.
/// openai-python reads `body["error"]["message"]` and branches on
/// `body["error"]["code"]`, so a string body gave clients an unusable message
/// and nothing to branch on.
pub(crate) fn api_error(
    status: axum::http::StatusCode,
    message: impl Into<String>,
    kind: &'static str,
    code: Option<&'static str>,
    param: Option<String>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    (
        status,
        axum::Json(openai::ApiErrorBody::new(message, kind, code, param)),
    )
        .into_response()
}

/// The same, for a `RuntimeError`: status and code derived from the variant.
/// A body that is not the request's JSON. A schema mismatch is 400, as OpenAI and vLLM answer
/// it: axum's 422 surfaces in the OpenAI SDKs as `UnprocessableEntityError`, which a client
/// handling `BadRequestError` does not catch.
pub(crate) fn json_rejection(
    e: axum::extract::rejection::JsonRejection,
) -> axum::response::Response {
    let status = match e.status() {
        axum::http::StatusCode::UNPROCESSABLE_ENTITY => axum::http::StatusCode::BAD_REQUEST,
        s => s,
    };
    api_error(
        status,
        e.body_text(),
        "invalid_request_error",
        Some("invalid_json"),
        None,
    )
}

pub(crate) fn api_error_for(err: &RuntimeError) -> axum::response::Response {
    let status = status_for(err);
    let (kind, code) = match err {
        RuntimeError::UnknownModel(_) => ("invalid_request_error", Some("model_not_found")),
        RuntimeError::ContextLength(_) => {
            ("invalid_request_error", Some("context_length_exceeded"))
        }
        RuntimeError::Rejected(_) | RuntimeError::Oom(_) | RuntimeError::Overloaded(_) => {
            ("rate_limit_error", Some("server_overloaded"))
        }
        _ => ("server_error", stream_error_code(err)),
    };
    api_error(status, err.to_string(), kind, code, None)
}

/// The code of an error that can end a stream after its first token.
pub(crate) fn stream_error_code(err: &RuntimeError) -> Option<&'static str> {
    matches!(err, RuntimeError::NotFinite).then_some("non_finite_output")
}

#[cfg(test)]
mod mm_state_tests {
    use super::AppState;
    use std::sync::Arc;

    fn state() -> AppState {
        let backend: Arc<dyn crate::device::Backend> =
            Arc::new(crate::device::cpu::CpuBackend::new(1));
        AppState::new(
            crate::orch::Registry::new(),
            Arc::new(crate::exec::ExecutorSet::bringup(backend).unwrap()),
        )
    }

    fn contract() -> plow_asset::multimodal::MmContract {
        plow_asset::multimodal::MmContract {
            version: 1,
            hidden: 2,
            pad_token: 0,
            slab_rows: 4,
            table_capacity: 8,
            modalities: Vec::new(),
        }
    }

    /// Each rank's encoders sit on its own device and its slab mirrors its own table.
    #[test]
    fn each_instance_gets_its_device_and_its_own_slab() {
        let state = state();
        let dir = std::path::Path::new("/assets/m");
        state.install_mm("m@dp0", dir, &contract(), 1);
        state.install_mm("m@dp1", dir, &contract(), 3);
        let (r0, r1) = (
            state.mm_model("m@dp0").unwrap(),
            state.mm_model("m@dp1").unwrap(),
        );
        assert_eq!((r0.device(), r1.device()), (1, 3));
        assert!(!Arc::ptr_eq(r0.slab(), r1.slab()));
        assert!(state.mm_model("m").is_none());
    }

    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    #[test]
    fn unload_releases_the_instance_multimodal_state() {
        let state = state();
        let dir = std::path::Path::new("/assets/m");
        state.install_mm("m@dp0", dir, &contract(), 0);
        state.install_mm("m@dp1", dir, &contract(), 1);
        let model = Arc::downgrade(&state.mm_model("m@dp0").unwrap());
        let slab = Arc::downgrade(state.mm_model("m@dp0").unwrap().slab());
        assert!(state.remove_gpu_engine("m@dp0").is_none());
        assert!(state.mm_model("m@dp0").is_none());
        assert!(
            model.upgrade().is_none(),
            "encoders are owned by the instance and drop with it"
        );
        assert!(slab.upgrade().is_none());
        assert!(state.mm_model("m@dp1").is_some(), "other ranks keep theirs");
    }
}

#[cfg(test)]
mod health_tests {
    use super::{healthz, AppState};
    use axum::http::StatusCode;
    use std::sync::{atomic::Ordering, Arc};

    /// A poisoned CUDA context rejects every request; `/health` must say so, or an
    /// orchestrator keeps routing traffic to an instance that can never answer.
    #[tokio::test]
    async fn health_reports_a_dead_engine() {
        let backend: Arc<dyn crate::device::Backend> =
            Arc::new(crate::device::cpu::CpuBackend::new(1));
        let execset = Arc::new(crate::exec::ExecutorSet::bringup(backend).unwrap());
        let state = Arc::new(AppState::new(crate::orch::Registry::new(), execset));
        let metrics = state.model_metrics("m");
        let (code, _) = healthz(axum::extract::State(Arc::clone(&state))).await;
        assert_eq!(code, StatusCode::OK);
        assert!(super::dead_engines(&state).0.is_empty());
        metrics.engine_dead.store(true, Ordering::Relaxed);
        // What `--exit-on-engine-death` watches.
        assert_eq!(super::dead_engines(&state).0, ["m"]);
        let (code, body) = healthz(axum::extract::State(state)).await;
        assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
        assert!(body.contains('m'));
    }

    /// One dead DP rank degrades the model; only every rank dead fails `/health`.
    #[tokio::test]
    async fn health_is_degraded_until_every_dp_rank_is_dead() {
        let backend: Arc<dyn crate::device::Backend> =
            Arc::new(crate::device::cpu::CpuBackend::new(1));
        let execset = Arc::new(crate::exec::ExecutorSet::bringup(backend).unwrap());
        let state = Arc::new(AppState::new(crate::orch::Registry::new(), execset));
        let router = super::dp::DpRouter::new(Default::default());
        let _ = router.add(super::dp::DpSet::new(
            "g",
            (0..2)
                .map(|r| (r, r as usize, state.model_metrics(&format!("g#{r}"))))
                .collect(),
        ));
        state.install_dp(router);
        let set = Arc::clone(state.dp_set("g").unwrap());
        set.ranks[0]
            .metrics
            .engine_dead
            .store(true, Ordering::Relaxed);
        let (code, body) = healthz(axum::extract::State(Arc::clone(&state))).await;
        assert_eq!(code, StatusCode::OK);
        assert!(
            body.starts_with("degraded") && body.contains("g#0"),
            "{body}"
        );
        // A degraded DP set still serves: no exit for it.
        assert!(super::dead_engines(&state).0.is_empty());
        set.ranks.iter().for_each(|r| r.set_up(true));
        let mut metrics = String::new();
        super::dp_metrics(&mut metrics, state.dp().unwrap(), &state);
        for (rank, up) in [(0, 0), (1, 1)] {
            let line = format!("plowrt_dp_rank_up{{model_name=\"g\",engine=\"{rank}\"}} {up}\n");
            assert!(metrics.contains(&line), "{metrics}");
        }
        assert_eq!([0, 1].map(|r| set.ranks[r].is_up()), [false, true]);
        set.ranks[1]
            .metrics
            .engine_dead
            .store(true, Ordering::Relaxed);
        let (code, _) = healthz(axum::extract::State(state)).await;
        assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
    }

    #[test]
    fn dp_ranks_label_their_model_and_engine() {
        use crate::obs::serving::model_labels;
        assert_eq!(model_labels("gemma"), "model_name=\"gemma\",engine=\"0\"");
        assert_eq!(model_labels("gemma#5"), "model_name=\"gemma\",engine=\"5\"");
        assert_eq!(model_labels("a\"b#1"), "model_name=\"a\\\"b\",engine=\"1\"");
    }
}

#[cfg(test)]
mod error_mapping_tests {
    use super::{api_error_for, status_for};
    use crate::error::RuntimeError;
    use axum::http::StatusCode;

    /// A prompt longer than the compiled context can NEVER succeed. It used to
    /// come back 429 from the CUDA and AMD padded-cover paths and 500 from the
    /// AMD raw-prompt path, and every OpenAI-compatible client treats 429 as
    /// retryable — so a permanent failure was answered with "try again", in a
    /// backoff loop.
    #[test]
    fn context_length_is_a_client_error_not_a_retry() {
        assert_eq!(
            status_for(&RuntimeError::ContextLength("too long".into())),
            StatusCode::BAD_REQUEST
        );
    }

    /// A shed request IS retryable and must stay 429 — the two must not be
    /// collapsed just because both refuse the request.
    #[test]
    fn a_shed_request_is_still_retryable() {
        assert_eq!(
            status_for(&RuntimeError::Rejected("no slot".into())),
            StatusCode::TOO_MANY_REQUESTS
        );
    }

    /// Clients branch on `error.code`; a bare string body gives them nothing.
    #[test]
    fn the_error_envelope_carries_a_machine_readable_code() {
        let resp = api_error_for(&RuntimeError::ContextLength("too long".into()));
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let resp = api_error_for(&RuntimeError::UnknownModel("nope".into()));
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[test]
    fn validate_standby_models_resolves_aliases_and_rejects_typos() {
        let mut reg = crate::orch::Registry::new();
        let dir = std::env::temp_dir().join(format!("plow-standby-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let m = plow_asset::Manifest {
            network: "demo-net".into(),
            served_name: Some("org/demo-alias".into()),
            gpu: "l4".into(),
            num_gpus: 1,
            parallel: "tp".into(),
            weight_shared: false,
            weight: None,
            kv: None,
            fusion: None,
            buckets: Vec::new(),
            static_tensors: Vec::new(),
            static_tensors_file_emitted: false,
            weight_tiling: None,
        };
        std::fs::write(dir.join("weights.json"), serde_json::to_vec(&m).unwrap()).unwrap();
        let rank = reg.load(&dir, Some("demo-slug#0".into())).unwrap_err();
        assert!(rank.to_string().contains("cannot have a '#'"), "{rank}");
        reg.load(&dir, Some("demo-slug".into())).unwrap();
        reg.add_alias("org/demo-alias".into(), "demo-slug").unwrap();
        let backend: std::sync::Arc<dyn crate::device::Backend> =
            std::sync::Arc::new(crate::device::cpu::CpuBackend::new(1));
        let execset = std::sync::Arc::new(crate::exec::ExecutorSet::bringup(backend).unwrap());
        let state = super::AppState::new(reg, execset);

        state.set_standby("org/demo-alias", true);
        state.validate_standby_models().expect("alias resolves");
        assert_eq!(state.standby_models(), vec!["demo-slug".to_string()]);
        assert!(state.is_standby("demo-slug"));

        state.set_standby("typo-model", true);
        let err = state.validate_standby_models().unwrap_err();
        assert!(err.contains("typo-model"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Map a runtime error to an HTTP status. A fatal device fault means the
/// device context is dead — 503 (retry another instance), not a 500 that
/// reads as a plowrt bug; a non-fatal fault stays a 500.
pub(crate) fn status_for(err: &RuntimeError) -> axum::http::StatusCode {
    use axum::http::StatusCode;
    match err {
        RuntimeError::UnknownModel(_) => StatusCode::NOT_FOUND,
        // A prompt longer than the compiled context can NEVER succeed, so a
        // 429 was actively harmful: every OpenAI-compatible client treats 429
        // as retryable and backs off in a loop against a permanent failure.
        RuntimeError::ContextLength(_) => StatusCode::BAD_REQUEST,
        RuntimeError::Rejected(_) | RuntimeError::Oom(_) | RuntimeError::Overloaded(_) => {
            StatusCode::TOO_MANY_REQUESTS
        }
        RuntimeError::Unavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        RuntimeError::DeviceFault { info } if info.fatal => StatusCode::SERVICE_UNAVAILABLE,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

/// Privileged routes: the CLI mounts them on the owner-only Unix socket and,
/// behind the API keys, on `--control-bind`; never on the public listener.
pub fn admin_app(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/models/load", post(admin::load))
        .route("/v1/models/unload", post(admin::unload))
        .route("/v1/models/hibernate", post(admin::hibernate))
        .route("/v1/models/awaken", post(admin::awaken))
        .route("/v1/models/standby", post(admin::standby))
        .route("/v1/models/activate", post(admin::activate))
        .route("/v1/models/status", get(admin::status))
        .route("/v1/models/available", get(admin::available))
        .with_state(state)
}

/// The KV block store's residency and copy counters per model.
#[cfg(feature = "cuda")]
fn kv_store_metrics(state: &AppState, out: &mut String) {
    use std::fmt::Write;
    let stores = state.kv_store.read();
    if stores.is_empty() {
        return;
    }
    for (name, kind, help) in [
        ("device_bytes", "gauge", "Block store bytes resident on the device."),
        ("host_bytes", "gauge", "Block store bytes resident on the pinned host tier."),
        ("device_blocks", "gauge", "Blocks resident on the device."),
        ("host_blocks", "gauge", "Blocks resident on the host tier."),
        ("dedup_hits_total", "counter", "Block acquisitions that found the block present (no copy)."),
        ("fills_total", "counter", "Blocks filled by a publish."),
        ("fill_failures_total", "counter", "Fills that did not complete (block refilled next time)."),
        ("reclaims_total", "counter", "Released blocks reused for new ones."),
        ("refills_total", "counter", "Publishes that found their block on the host and refilled it on the device."),
        ("refusals_total", "counter", "Acquisitions refused for lack of device space (a boundary is evicted and the publish retried)."),
        ("spills_total", "counter", "Blocks moved to the host tier."),
        ("restores_total", "counter", "Blocks copied back from the host tier (memcpy fallback)."),
        ("host_reads_total", "counter", "Blocks a gather read from the host tier in place."),
        ("evictions_total", "counter", "Blocks dropped from a tier."),
        ("compactions_total", "counter", "Live blocks moved so that a chunk could be released."),
        ("compact_bytes_total", "counter", "Bytes those moves copied."),
        ("device_reserved_bytes", "gauge", "Device bytes reserved in chunks (used plus holes)."),
        ("device_grows_total", "counter", "Device chunk allocations."),
        ("device_grow_us_total", "counter", "Microseconds in device chunk allocations (pool lock held)."),
        ("host_grows_total", "counter", "Host tier chunk allocations."),
        ("host_grow_us_total", "counter", "Microseconds in host tier chunk allocations (pool lock held)."),
        ("spill_us_total", "counter", "Microseconds in spills (pool lock held)."),
        ("shrink_us_total", "counter", "Microseconds in shrinks and compaction (pool lock held)."),
        ("shrinks_total", "counter", "Shrink calls (one per pressure-loop iteration)."),
        ("publishes_total", "counter", "Boundaries published into the store."),
        ("publish_us_total", "counter", "Engine-thread microseconds in publishes."),
        ("publish_sync_us_total", "counter", "Of which draining the stream."),
        ("gather_us_total", "counter", "Engine-thread microseconds in gathers."),
        ("gather_sync_us_total", "counter", "Of which draining the stream."),
        ("host_grow_max_us", "gauge", "Longest single host tier chunk allocation."),
        ("shrink_max_us", "gauge", "Longest single shrink (pool lock held)."),
        ("publish_max_us", "gauge", "Longest single publish on the engine thread."),
        ("gather_max_us", "gauge", "Longest single gather on the engine thread."),
        ("boundary_restores_total", "counter", "Host-resident boundaries whose restore was started (prefetch or attach)."),
        ("restore_blocks_total", "counter", "Blocks those restores queued to the device."),
        ("restore_us_total", "counter", "Microseconds queueing those restores."),
        ("gather_fenced_blocks_total", "counter", "Gathered blocks whose restore the engine stream waited on."),
        ("published_blocks_total", "counter", "Blocks of published boundaries."),
        ("published_new_blocks_total", "counter", "Blocks a publish had to fill (the rest were shared)."),
        ("gathers_total", "counter", "Boundaries gathered into a slot."),
        ("segments_total", "counter", "Copy segments issued."),
        ("launches_total", "counter", "Segment-copy kernel launches."),
        ("memcpy_segments_total", "counter", "Segments copied by the memcpy fallback."),
    ] {
        crate::obs::serving::family(out, &format!("plowrt_kv_store_{name}"), kind, help);
    }
    for (slug, h) in stores.iter() {
        let s = h.stats();
        let slug = crate::obs::serving::escape_label(slug);
        let device_bytes: u64 = s.store.classes.iter().map(|c| c.device_bytes).sum();
        let host_bytes: u64 = s.store.classes.iter().map(|c| c.host_bytes).sum();
        let device_blocks: u64 = s.store.classes.iter().map(|c| c.device_blocks).sum();
        let host_blocks: u64 = s.store.classes.iter().map(|c| c.host_blocks).sum();
        let _ = write!(
            out,
            "plowrt_kv_store_device_bytes{{model=\"{slug}\"}} {device_bytes}\n\
             plowrt_kv_store_host_bytes{{model=\"{slug}\"}} {host_bytes}\n\
             plowrt_kv_store_device_blocks{{model=\"{slug}\"}} {device_blocks}\n\
             plowrt_kv_store_host_blocks{{model=\"{slug}\"}} {host_blocks}\n\
             plowrt_kv_store_dedup_hits_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_fills_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_fill_failures_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_reclaims_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_refills_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_refusals_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_spills_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_restores_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_host_reads_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_evictions_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_compactions_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_compact_bytes_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_device_reserved_bytes{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_device_grows_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_device_grow_us_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_host_grows_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_host_grow_us_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_spill_us_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_shrink_us_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_shrinks_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_publishes_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_published_blocks_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_published_new_blocks_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_gathers_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_segments_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_launches_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_memcpy_segments_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_publish_us_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_publish_sync_us_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_gather_us_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_gather_sync_us_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_host_grow_max_us{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_shrink_max_us{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_publish_max_us{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_gather_max_us{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_boundary_restores_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_restore_blocks_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_restore_us_total{{model=\"{slug}\"}} {}\n\
             plowrt_kv_store_gather_fenced_blocks_total{{model=\"{slug}\"}} {}\n",
            s.store.dedup_hits,
            s.store.fills,
            s.store.fill_failures,
            s.store.reclaims,
            s.store.refills,
            s.store.refusals,
            s.store.spills,
            s.store.restores,
            s.store.host_reads,
            s.store.evictions,
            s.store.compactions,
            s.store.compact_bytes,
            s.store.device_reserved_bytes,
            s.store.device_grows,
            s.store.device_grow_us,
            s.store.host_grows,
            s.store.host_grow_us,
            s.store.spill_us,
            s.store.shrink_us,
            s.store.shrinks,
            s.publishes,
            s.published_blocks,
            s.published_new_blocks,
            s.gathers,
            s.segments,
            s.launches,
            s.memcpy_segments,
            s.publish_us,
            s.publish_sync_us,
            s.gather_us,
            s.gather_sync_us,
            s.store.host_grow_max_us,
            s.store.shrink_max_us,
            s.publish_max_us,
            s.gather_max_us,
            s.restores,
            s.restore_blocks,
            s.restore_us,
            s.gather_fenced_blocks,
        );
    }
}
