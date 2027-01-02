//! `plowrt` — the plow host runtime CLI.
//!
//! ```text
//! plowrt serve --assets <dir> [--assets <dir> ...] --port 8080
//! ```
//!
//! Each `--assets <dir>` is one compiled model (a directory of `.pkt` +
//! `weights.json` + sidecars). Models are registered by their manifest network
//! name (the API slug). The default build uses the CPU reference backend; the
//! `cuda` / `hsa` features select a GPU backend.

use std::path::{Path, PathBuf};
use std::sync::Arc;

#[cfg(all(feature = "fastokens", target_os = "linux"))]
const _: () = assert!(
    matches!(option_env!("PCRE2_SYS_STATIC"), Some(v) if matches!(v.as_bytes(), b"1")),
    "build the Linux plowrt CLI with PCRE2_SYS_STATIC=1 to bundle PCRE2"
);

#[cfg(feature = "mimalloc")]
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};

use plowrt::config::RuntimeConfig;
use plowrt::device::{self, Backend};

#[cfg(feature = "hsa")]
#[path = "bin_amd_block.rs"]
mod amd_block_cmd;
#[path = "bin_dist.rs"]
mod dist_cmd;
use plowrt::exec::ExecutorSet;
use plowrt::orch::Registry;
use plowrt::serve::mux::{self, MuxConfig};
use plowrt::serve::{app, AppState};

#[derive(Parser)]
#[command(
    name = "plowrt",
    about = "plow host runtime",
    // A release build names its commit (`<semver>+<rev>`, set by the flake),
    // so a host can say which published build it runs.
    version = match option_env!("PLOW_RELEASE_VERSION") {
        Some(v) => v,
        None => env!("CARGO_PKG_VERSION"),
    },
    disable_version_flag = true
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,

    /// Print version information
    #[arg(
        short = 'v',
        short_alias = 'V',
        long = "version",
        action = clap::ArgAction::Version,
        help = "Print version information (-v, -V, --version)"
    )]
    version: Option<bool>,

    /// Runtime configuration knobs (memory, scheduling, backend-specific).
    /// Each field also reads its `PLOW_*` env var as a fallback.
    #[command(flatten)]
    rt_cfg: RuntimeConfig,
}

#[derive(Subcommand)]
enum Cmd {
    /// Transcribe audio with a compiled ASR packet, or serve it locally.
    #[cfg(any(
        all(feature = "cpu", feature = "gguf"),
        all(feature = "metal", target_os = "macos"),
        feature = "cuda"
    ))]
    Asr {
        /// Compiled packet asset. `--blob` is retained as a compatibility alias.
        #[arg(long, visible_alias = "blob")]
        packet: PathBuf,
        /// Tokenizer assets. Numerical weights and execution metadata come from the packet.
        #[arg(long, visible_alias = "checkpoint")]
        tokenizer: PathBuf,
        #[arg(long, conflicts_with = "port", required_unless_present = "port")]
        audio: Option<PathBuf>,
        #[arg(long, conflicts_with = "port")]
        language: Option<String>,
        #[arg(long, default_value = "", conflicts_with = "port")]
        prompt: String,
        #[arg(long)]
        port: Option<u16>,
        /// Interface for direct remote inference, such as a WireGuard address.
        #[arg(long, default_value = "127.0.0.1")]
        bind: std::net::IpAddr,
        /// Also listen on this Unix domain socket (mode 0600), serving the same routes.
        #[arg(long, requires = "port")]
        socket: Option<PathBuf>,
        #[arg(long, requires = "port")]
        websocket: bool,
        /// Public model identity. Defaults to the packet pipeline name for compatibility.
        #[arg(long, requires = "port")]
        served_model_name: Option<String>,
        /// Packet execution backend. `auto` selects the best compiled backend.
        #[arg(long, default_value = "auto")]
        backend: String,
    },
    /// Load compiled assets and serve the OpenAI-compatible API.
    // A serve can start with models, or with none and receive models dynamically
    // via /v1/models/load.
    #[command(group(clap::ArgGroup::new("model_source").required(false).multiple(true)
        .args(["assets", "model", "asr_packets"])))]
    Serve {
        /// One or more compiled-model directories, each `DIR[,checkpoint=PATH][,slug=NAME]`: the
        /// HF checkpoint defaults to `DIR/checkpoint`, then `PLOW_CHECKPOINT`; the served model
        /// name to the manifest's (one bundle may be served twice under two slugs).
        #[arg(long = "assets")]
        assets: Vec<PathBuf>,
        /// One or more model references, resolved from the LOCAL store.
        ///
        /// `serve` performs no network I/O: an unpulled model is an error
        /// naming the `plowrt load` that would fix it. Repeatable, and it
        /// composes with `--assets`.
        #[arg(long = "model")]
        model: Vec<String>,
        /// Extra name a served model answers to, as vLLM's
        /// `--served-model-name`. Repeatable.
        ///
        /// `ALIAS=SLUG` names the target explicitly; a bare `ALIAS` is allowed
        /// only when exactly one model is registered, because with several
        /// there is no defensible guess about which one it meant.
        #[arg(long = "served-model-name")]
        served_model_name: Vec<String>,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Bind a specific private interface instead of every IPv4 interface.
        #[arg(long, default_value = "0.0.0.0")]
        bind: std::net::IpAddr,
        /// Optional Unix domain socket to also listen on (opt-in). Serves the
        /// same OpenAI-compatible router as `--port`; both listeners run in
        /// parallel.
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Also serve the model control plane (`/v1/models/load`, `unload`,
        /// `status`) on this TCP address, for a platform on another host.
        /// Behind the API keys, and refused without one: the control plane
        /// is never open on TCP. Bind a private interface (the overlay).
        #[arg(long = "control-bind")]
        control_bind: Option<std::net::SocketAddr>,
        /// Number of CPU executor threads (reference backend).
        #[arg(long, default_value_t = 8)]
        executors: u32,
        /// Record a per-packet timeline, dumpable at `GET /trace` (§O).
        #[arg(long, default_value_t = false)]
        trace: bool,
        /// Muxer: upper bound on the arrival-rate batch-formation hold (ms).
        #[arg(long, default_value_t = 8.0)]
        max_hold_ms: f64,
        /// Muxer: latency target (ms) — moves the decode admission window and sets the queue TTL.
        #[arg(long, default_value_t = 250.0)]
        slo_ms: f64,
        /// Requests allowed to wait outside engine slots. `0` = four batches.
        #[arg(long, default_value_t = 0)]
        max_queued_requests: usize,
        /// Print the device x model support table (every refusal with its reason) and exit
        /// without loading a model.
        #[arg(long)]
        plan_only: bool,
    },

    /// Benchmark one model through the production serving scheduler without HTTP.
    Bench {
        /// Compiled-model directory.
        #[arg(long)]
        assets: PathBuf,
        /// Comma-separated token ids. Omit for deterministic random ids.
        #[arg(long, conflicts_with_all = ["random_input_len", "prompt_rows"])]
        prompt_ids: Option<String>,
        /// File containing one comma-separated token-id row per request.
        /// Row count must equal `--warmup-requests + --requests`.
        #[arg(
            long,
            conflicts_with_all = [
                "prompt_ids",
                "random_input_len",
                "prefill_sweep",
                "prefill_lengths",
                "parity_report"
            ]
        )]
        prompt_rows: Option<PathBuf>,
        /// Number of deterministic random prompt tokens.
        #[arg(long, conflicts_with = "prompt_rows")]
        random_input_len: Option<usize>,
        /// Run a one-load, cold-prefill TTFT sweep through the production mux.
        ///
        /// Use `--prompt-ids` for one exact row, or `--prefill-lengths` for
        /// deterministic random rows.
        #[arg(
            long,
            default_value_t = false,
            conflicts_with_all = ["concurrency", "requests", "warmup_requests", "output_len"]
        )]
        prefill_sweep: bool,
        /// Comma-separated deterministic random prompt lengths for
        /// `--prefill-sweep`.
        #[arg(
            long,
            requires = "prefill_sweep",
            conflicts_with_all = ["prompt_ids", "random_input_len"]
        )]
        prefill_lengths: Option<String>,
        /// Timed requests per prefill length.
        #[arg(long, requires = "prefill_sweep")]
        prefill_reps: Option<usize>,
        /// Warm-up requests per prefill length.
        #[arg(long, requires = "prefill_sweep")]
        prefill_warmups: Option<usize>,
        /// Seed for deterministic random token-id prompts.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Maximum simultaneous requests maintained against the mux.
        #[arg(long, default_value_t = 1)]
        concurrency: usize,
        /// Measured requests. New work is submitted as each request completes.
        #[arg(long, default_value_t = 10)]
        requests: usize,
        /// Requests run and validated before timing.
        #[arg(long, default_value_t = 1)]
        warmup_requests: usize,
        /// Exact generated-token count per request.
        #[arg(long, default_value_t = 128)]
        output_len: usize,
        /// Number of CPU executor threads when no matching GPU backend is available.
        #[arg(long, default_value_t = 8)]
        executors: u32,
        /// Mux arrival-rate batch-formation hold ceiling in milliseconds.
        #[arg(long, default_value_t = 8.0)]
        max_hold_ms: f64,
        /// Mux admission SLO in milliseconds.
        #[arg(long, default_value_t = 250.0)]
        slo_ms: f64,
        /// Requests allowed outside engine slots. Zero derives four engine batches.
        #[arg(long, default_value_t = 0)]
        max_queued_requests: usize,
        /// Record bounded production-engine bucket/chunk selections and TP audit policy.
        #[arg(long, default_value_t = false)]
        engine_diagnostics: bool,
        /// Include exact measured prompt/output token IDs for bench/serve parity checks.
        #[arg(long, default_value_t = false, conflicts_with = "prefill_sweep")]
        parity_report: bool,
        /// Include bounded per-request token IDs for production-path correctness audits.
        #[arg(
            long,
            default_value_t = false,
            conflicts_with_all = ["prefill_sweep", "parity_report"]
        )]
        token_audit: bool,
    },

    /// Enumerate every visible device and, with `--tp`, bring up the
    /// tensor-parallel group: peer-mapped reduction regions, the per-rank
    /// cross-GPU counter tables, and the all-pairs peer-visibility check.
    ///
    /// This is the multi-GPU bring-up path on its own, without a model — the
    /// AMD interpreter engine does not exist yet, so an end-to-end sharded
    /// serve cannot be run, but everything the host owes the device (§6a's
    /// `xctr`/`rank`/`n_gpu`/`peer_scratch`, §6d's zero-before-launch) is
    /// exercised and reported here.
    Devices {
        /// TP degree. Omit to only enumerate; `N` brings up an N-rank group
        /// over the first N visible devices.
        #[arg(long)]
        tp: Option<u32>,
        /// Model hidden size, which sizes the all-reduce message (`t·H·2` B).
        #[arg(long, default_value_t = 3840)]
        hidden: u32,
        /// Tokens per dispatch: 1 for decode, the prefill CHUNK for prefill.
        /// The peer region scales linearly with this.
        #[arg(long, default_value_t = 1)]
        max_tokens: u32,
        /// Decoder layers. Sizes the cross-GPU counter region via
        /// `PeerLayout::counters_for`.
        #[arg(long, default_value_t = 48)]
        layers: u32,
        /// Size the counters for the PREFILL program (two-shot all-reduce, two
        /// xctr gates per collective) rather than decode (one-shot, one gate).
        #[arg(long, default_value_t = false)]
        prefill: bool,
        /// Cross-vendor staging gate: list every device of every vendor (`nv:N`, `amd:N`), then
        /// copy this many MiB per device through one host region registered with every driver
        /// (all devices concurrently), and relay a pattern between every ordered device pair.
        #[arg(long)]
        xfer_mib: Option<u32>,
        /// Round trips per device for `--xfer-mib`.
        #[arg(long, default_value_t = 8)]
        xfer_iters: u32,
    },

    /// One worker rank of a process rank group. Started by the serving process for each
    /// `PLOW_GROUP_DEVICES` entry past the first; not for direct use.
    #[cfg(feature = "cuda")]
    #[command(hide = true)]
    RankWorker {
        #[arg(long)]
        rank: u32,
        #[arg(long)]
        group_fd: i32,
        #[arg(long)]
        link_fd: i32,
        #[arg(long)]
        assets: PathBuf,
        #[arg(long, id = "rank_worker_checkpoint")]
        checkpoint: PathBuf,
        /// The leader's command line (JSON list): every rank resolves the same runtime
        /// configuration from it.
        #[arg(long)]
        leader_argv: String,
    },

    /// Bring the AMD/gfx950 engine up on a compiled blob and time decode steps.
    ///
    /// Runs the schedule directly as a diagnostic. Production performance must
    /// be measured through `plowrt bench` or `plowrt serve`.
    AmdBench {
        /// Compiled device blob (`model.pkt`).
        #[arg(long)]
        blob: PathBuf,
        /// Directory of gfx950 code objects (`interp_*.elf`).
        #[arg(long, id = "amd_bench_hsaco")]
        hsaco: PathBuf,
        /// Safetensors checkpoint. Required; zero-weight execution moved to
        /// the distinct `amd-probe` command.
        ///
        /// The clap ID is EXPLICIT because the GLOBAL `--rt-checkpoint`
        /// (config.rs) already claims the derived id `checkpoint`, and clap
        /// resolves ids, not long names: two args with the same id and
        /// different value types PANIC at access time
        /// ("Mismatch between definition and access of `checkpoint`"), which is
        /// what `amd-bench --checkpoint <dir>` did on EVERY invocation.
        #[arg(long, id = "amd_bench_checkpoint")]
        checkpoint: Option<PathBuf>,
        /// Removed compatibility flag. Use the distinct `amd-probe` command.
        #[arg(long, default_value_t = false, hide = true)]
        synthetic_probe: bool,
        /// Prompt token ids to decode from, comma-separated, or `@file`. Needs
        /// `--checkpoint` to mean anything.
        ///
        /// Under `--batched`, `;` separates one prompt PER SEQUENCE SLOT and
        /// each is prefilled into its own slot. Fewer prompts than slots cycles
        /// them. THIS IS THE CORRECTNESS GATE: with `B` copies of one prompt
        /// every slot must produce the same stream, and with `B` different
        /// prompts each slot must produce what it produces alone. Prompts of
        /// DIFFERENT LENGTHS also make the positions ragged, which is the case
        /// a lockstep batch cannot reach.
        #[arg(long)]
        prompt: Option<String>,
        /// Decode steps to time.
        #[arg(long, default_value_t = 32, value_parser = clap::value_parser!(u32).range(1..))]
        steps: u32,
        /// Context position for synthetic no-prompt timing. With `--prompt`, the
        /// actual context is the prompt length and this option is rejected.
        #[arg(long, default_value_t = 1024, conflicts_with = "prompt")]
        ctx: u32,
        /// Batched TP timing only: start each slot's decode this many positions past its prompt
        /// (the skipped KV rows are never written). Measures decode cost at long context without
        /// prefilling it; the token streams are not meaningful. Comma list with `--batch-sweep`.
        #[arg(long, default_value = "0", requires = "batched")]
        ctx_pad: String,
        /// Batched TP timing grid: time every listed active batch at every `--ctx-pad` on one
        /// loaded engine (all slots prefilled once).
        #[arg(long, requires = "batched")]
        batch_sweep: Option<String>,
        /// Drive all `batch` sequences per dispatch (needs a blob compiled with
        /// PLOW_DECODE_BATCH > 1). Reports tpot AND aggregate throughput, which
        /// are the two axes a concurrency sweep compares.
        #[arg(long, default_value_t = false)]
        batched: bool,
        /// Active slots for a TP batched diagnostic; selects the matching decode rung.
        #[arg(long, requires = "batched", value_parser = clap::value_parser!(u32).range(1..))]
        active_batch: Option<u32>,
        /// Tensor-parallel degree. Needs a blob compiled `--num-gpus N`, and
        /// runs one rank per device over the first N visible GPUs.
        ///
        /// Every rank must emit the SAME token stream: they hold the full
        /// replicated residual and a full-vocab lm_head, so identical ids is
        /// what proves the two all-reduces per layer actually ran. A rank that
        /// skipped its collective still produces fluent-looking ids from its own
        /// shard, so this is checked every step, not sampled.
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
        tp: u32,
        /// Write rank 0's raw `act.logits` row (bf16, `vocab` wide) after the
        /// prefill and after every decode step, as `<dir>/logits_{prefill,NNN}.bin`.
        ///
        /// The device samples into `in.ids` itself, so a run otherwise reports
        /// only the ARGMAX — and an argmax cannot tell a near-tie apart from a
        /// fault. Two runs that differ in one arm (prefill program vs the
        /// decode-only walk) are compared as VECTORS through these files;
        /// `scripts/glm52_logit_cmp.py` is the reader.
        #[arg(long)]
        dump_logits: Option<PathBuf>,
        /// Teacher-forced prompt logits through the PREFILL programs (TP path, with
        /// `--dump-logits`), as `logits_pf{p}` rows the decode-only walk also writes: `sweep`
        /// prefills every prefix `ids[..=p]`; `N` prefills `ids[..N]` and walks the rest of the
        /// prompt through decode over the KV that prefill wrote.
        #[arg(long)]
        teacher: Option<String>,
        /// TIER-2 PREFILL SWEEP: comma-separated prompt lengths, each timed
        /// `--prefill-reps` times on ONE loaded engine, reported as a median.
        ///
        /// It exists because the `--prompt` path prefills exactly ONCE and
        /// prints one decimal — 0.1 ms of quantisation on a 12 ms single-layer
        /// block is 0.8%, which is the size of the effects a tier-2 harness is
        /// built to rank. Amortising the load over every context in the sweep
        /// is the other half: on a truncated GLM blob the load is ~8-25 s and a
        /// prefill is ~12-110 ms, so one invocation per LENGTH would be a
        /// harness that spends 99% of its time loading.
        ///
        /// `prefill` is position-stateless (every chunk's rows come from its
        /// `ChunkStep`), so repeating it simply rewrites the same KV rows.
        #[arg(long)]
        prefill_sweep: Option<String>,
        /// Timed repetitions per `--prefill-sweep` length (one warm-up pass is
        /// always run first and discarded). Zero would leave the sample vector
        /// empty and the median index out of bounds, so the range starts at 1.
        #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
        prefill_reps: u32,
    },

    /// Execute an unbound AMD packet with zero-filled weights.
    ///
    /// This is a synthetic schedule/kernel diagnostic, never a model-quality
    /// or performance result. Checkpoint-bound work belongs to `bench`,
    /// `serve`, or the remaining `amd-bench` diagnostics.
    AmdProbe {
        /// Compiled device blob (`model.pkt`).
        #[arg(long)]
        blob: PathBuf,
        /// Directory of AMD code objects (`interp_*.elf`).
        #[arg(long, id = "amd_probe_hsaco")]
        hsaco: PathBuf,
        /// Synthetic decode steps. Zero is valid for a prefill-only sweep.
        #[arg(long, default_value_t = 32)]
        steps: u32,
        /// Synthetic context position.
        #[arg(long, default_value_t = 1024)]
        ctx: u32,
        /// Drive all compiled sequence slots per decode dispatch.
        #[arg(long, default_value_t = false)]
        batched: bool,
        /// Tensor-parallel degree.
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
        tp: u32,
        /// Comma-separated synthetic prefill lengths, timed after one warm-up.
        #[arg(long)]
        prefill_sweep: Option<String>,
        /// Timed repetitions per prefill length.
        #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
        prefill_reps: u32,
    },

    /// Run a BLOCK asset (act.x in, act.x out) through the AMD engine.
    ///
    /// The A/B vehicle for numerics: two blocks that differ only in precision,
    /// same weights, same input, and the outputs compared. It exists separately
    /// from `amd-bench` because a block is not a model — no embed, no lm_head,
    /// no argmax — so none of the token-level entry points apply.
    AmdBlock {
        /// Compiled block blob (`model.pkt`).
        #[arg(long)]
        blob: PathBuf,
        #[arg(long, id = "amd_block_hsaco")]
        hsaco: PathBuf,
        #[arg(long, id = "amd_block_checkpoint")]
        checkpoint: Option<PathBuf>,
        /// Prompt token ids (comma-separated) for a model-shaped block — one
        /// that carries `in.ids`/`embed_tokens` and can be driven end to end.
        #[arg(long)]
        prompt: Option<String>,
        /// Tensors to report zero/non-zero statistics for after the run.
        /// Comma-separated; this is the "zero vs merely wrong" instrument.
        #[arg(long, default_value = "act.x,act.hn,act.logits")]
        inspect: String,
        /// List the blob's tensors and exit.
        #[arg(long, default_value_t = false)]
        list_tensors: bool,
        /// Write the output `act.x` bytes here, for a bit-exact diff between
        /// two precisions.
        #[arg(long)]
        dump: Option<PathBuf>,
        /// Save bounded tensor prefixes after each ordered prefill launch.
        #[arg(long, requires = "dump", conflicts_with_all = ["input_dir", "list_tensors"])]
        dump_segments: bool,
        /// Raw BF16 act.x.bin and carried-state tensor files for an act.x-only block.
        #[arg(long)]
        input_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
        ctx: u32,
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
        repeat: u32,
        #[arg(long, default_value_t = 0)]
        warmup: u32,
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
        tp: u32,
        /// JSON timing samples. Host wall time includes preparation and the TP audit.
        #[arg(long)]
        report: Option<PathBuf>,
    },

    /// Dry-run the compiled packets (no device): walk each packet honoring
    /// counters, log what it would do, and report timing + a Chrome trace.
    Simulate {
        /// A single compiled-model directory.
        #[arg(long)]
        assets: PathBuf,
        /// Restrict to one bucket, `<phase>:<batch>:<seq>` (e.g. `decode:1:128`).
        #[arg(long)]
        bucket: Option<String>,
        /// Simulate every bucket in the bundle.
        #[arg(long, default_value_t = false)]
        all_buckets: bool,
        /// `dry` (no math) or `golden` (run reference numerics).
        #[arg(long, default_value = "dry")]
        math: String,
        /// Write the per-packet log to this file (default: stdout).
        #[arg(long)]
        log: Option<PathBuf>,
        /// Write the Chrome trace JSON to this file.
        #[arg(long)]
        chrome: Option<PathBuf>,
    },

    /// Disassemble a compiled device blob: named operands, kernargs, counters.
    ///
    /// Static and offline — the blob is a file, and reading it needs no GPU, no
    /// driver and no features. Until now the only true device-instruction dump
    /// was the `.insts.txt` sidecar the C harness writes under
    /// `PLOW_TRACE_RAW`, which needs hardware to produce.
    ///
    /// Operand names come from `packet::slots`; the raw slots are printed
    /// alongside them, always, because a name is an interpretation and the bytes
    /// are not.
    Disasm {
        /// `model.pkt`, or an asset directory containing one.
        blob: PathBuf,
        /// Restrict to one program: a prefill bucket `T`, or `1` for decode.
        #[arg(long)]
        program: Option<u32>,
        /// Instruction window, `lo..hi`.
        #[arg(long)]
        range: Option<String>,
        /// `text` (default), `json`, or `jsonl` (one program per line).
        #[arg(long, default_value = "text")]
        format: String,
        /// Kernarg block and the dispatch configuration it implies.
        #[arg(long, default_value_t = false)]
        kernargs: bool,
        /// Tensor table, classified WEIGHT / TABLE / RUNTIME.
        #[arg(long, default_value_t = false)]
        tensors: bool,
        /// Counter analysis: `graphstat`'s aggregates plus per-counter detail.
        #[arg(long, default_value_t = false)]
        counters: bool,
        /// Per-CU stream entries. LARGE — a GLM-5.2 prefill program has 377k of
        /// them, ~45 MB of JSON. Off by default for that reason.
        #[arg(long, default_value_t = false)]
        stream: bool,
        /// Structure only: skip every derived metric.
        #[arg(long, default_value_t = false)]
        no_analysis: bool,
    },

    /// Classify every opcode a compiled blob uses by how it learns a row's
    /// request identity, and report whether the program can be executed as one
    /// packed token batch.
    ///
    /// Static and offline, like `disasm`: the blob is a file. The four classes
    /// are §3 of `plans/unified-token-batch.md`, reproduced in
    /// `docs/arch/17-unified-token-batch.md (Part III)`.
    ///
    /// An opcode with no classification is class C and is REFUSED, because on
    /// AMD the interpreter's dispatch `default:` writes nothing and does not
    /// trap — an unclassified operator is a silent-wrong-answer hazard, not an
    /// inconvenience.
    OpAudit {
        /// `model.pkt`, or an asset directory containing one. Omit with
        /// `--table` to print the whole-ISA table instead.
        blob: Option<PathBuf>,
        /// Print every opcode in the ISA with its static class, with no blob.
        #[arg(long, default_value_t = false)]
        table: bool,
        /// Restrict to one program: a prefill bucket `T`, or `1` for decode.
        #[arg(long)]
        program: Option<u32>,
        /// `text` (default) or `json`.
        #[arg(long, default_value = "text")]
        format: String,
    },

    /// Static capability inventory of a packet: which plowrt routes it declares (packed
    /// prefill, masked padding, compact terminal, live KV, segment roles, decode ladder, ...)
    /// with the reason each is on, off or not applicable. CPU only; the doctor refuses an
    /// `off` the recipe does not waive.
    Inventory {
        /// `model.pkt`, or an asset directory containing one (the directory also supplies the
        /// generated roles, the sampler object and the emit replay).
        assets: PathBuf,
        /// `text` (default) or `json`.
        #[arg(long, default_value = "text")]
        format: String,
    },

    /// Checkpoint S: compare a base and a variant packet (and, for a runtime knob, the route a
    /// workload takes) against the knob's declared scope. CPU only.
    ///
    /// For an emit knob pass the two emitted asset directories; for a runtime knob pass one
    /// directory twice with `--workload`. `--values OFF,ON` equal (or omitted) checks identity.
    KnobScope {
        #[arg(long)]
        base: PathBuf,
        #[arg(long)]
        variant: PathBuf,
        /// Registry id, e.g. `emit.glm_pf_small_cus` or `rt.tail_sparse_ctx`.
        #[arg(long)]
        knob: String,
        #[arg(long)]
        values: Option<String>,
        /// Route workload JSON: `{"prefill": [{"id", "from", "to"}], "decode": [rows]}`.
        #[arg(long)]
        workload: Option<PathBuf>,
        /// Model type, when `build.json` names none.
        #[arg(long)]
        model: Option<String>,
        /// Write the report here instead of stdout.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Check against this scope (a JSON array of allowances) instead of the declared one, to
        /// draft a scope.
        #[arg(long)]
        scope_json: Option<PathBuf>,
    },

    // ── asset distribution ────────────────────────────────────────────────
    /// Fetch a model's assets into the local store. Contacts no server.
    Pull {
        /// The model to act on.
        ///
        /// `[<registry>/]<namespace>/<name>[:<label>][@g<n>]`. A bare name takes
        /// the default namespace and `--registry`, so `kimi-k3` means
        /// `infervisor/kimi-k3`. Omit the label to let the probe choose the
        /// variant this machine can run; give one to pin it, and `@g<n>` to pin
        /// a specific generation.
        model: String,
        #[command(flatten)]
        pick: SelectArgs,
        /// Report what would be fetched, and fetch nothing.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },

    /// Resolve, pull, and prepare a model so `serve` can load it.
    ///
    /// Picks the variant this machine can run, fetches what is missing, joins
    /// it to the checkpoint, and prints the `serve` line.
    Load {
        /// The model to act on.
        ///
        /// `[<registry>/]<namespace>/<name>[:<label>][@g<n>]`. A bare name takes
        /// the default namespace and `--registry`, so `kimi-k3` means
        /// `infervisor/kimi-k3`. Omit the label to let the probe choose the
        /// variant this machine can run; give one to pin it, and `@g<n>` to pin
        /// a specific generation.
        model: String,
        #[command(flatten)]
        pick: SelectArgs,
        /// The HuggingFace snapshot. Defaults to `--rt-checkpoint`, then to a
        /// previously prepared farm in the store.
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        /// Consent to downloading the checkpoint. Never implicit: a checkpoint
        /// can be 1.59 TB.
        #[arg(long, default_value_t = false)]
        fetch_weights: bool,
    },

    /// Every published variant of a model, and which ones this machine can run.
    Show {
        /// The model to act on.
        ///
        /// `[<registry>/]<namespace>/<name>[:<label>][@g<n>]`. A bare name takes
        /// the default namespace and `--registry`, so `kimi-k3` means
        /// `infervisor/kimi-k3`. Omit the label to let the probe choose the
        /// variant this machine can run; give one to pin it, and `@g<n>` to pin
        /// a specific generation.
        model: String,
    },

    /// What is in the local store.
    Ls {
        /// Check the registry for a newer generation of each pinned model.
        #[arg(long, default_value_t = false)]
        upgradable: bool,
        /// Print the pins as a JSON array on stdout (logs go to stderr): ref,
        /// namespace, name, label, generation, variant_id, bytes, dir, prepared.
        #[arg(long, default_value_t = false, conflicts_with = "upgradable")]
        json: bool,
    },

    /// This machine as the registry sees it: the target a published variant
    /// must name to be selected here. `--json` is the `target` a bundle
    /// manifest carries, so a publisher can copy it verbatim.
    Target {
        #[arg(long, default_value_t = false)]
        json: bool,
    },

    /// Move a pin to the newest compatible generation.
    Upgrade {
        /// The model to upgrade. Omit with `--all`.
        ///
        /// Same grammar as `load`; a label or generation here would defeat the
        /// point, since upgrading means moving to the newest compatible build.
        model: Option<String>,
        #[arg(long, default_value_t = false)]
        all: bool,
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },

    /// Build the checkpoint farm for an already-pulled model.
    Prepare {
        /// The model to act on.
        ///
        /// `[<registry>/]<namespace>/<name>[:<label>][@g<n>]`. A bare name takes
        /// the default namespace and `--registry`, so `kimi-k3` means
        /// `infervisor/kimi-k3`. Omit the label to let the probe choose the
        /// variant this machine can run; give one to pin it, and `@g<n>` to pin
        /// a specific generation.
        model: String,
        #[arg(long)]
        checkpoint: Option<PathBuf>,
    },

    /// Drop a pin, and optionally collect blobs nothing references any more.
    Rm {
        /// The model to act on.
        ///
        /// `[<registry>/]<namespace>/<name>[:<label>][@g<n>]`. A bare name takes
        /// the default namespace and `--registry`, so `kimi-k3` means
        /// `infervisor/kimi-k3`. Omit the label to let the probe choose the
        /// variant this machine can run; give one to pin it, and `@g<n>` to pin
        /// a specific generation.
        model: String,
        #[arg(long, default_value_t = false)]
        gc: bool,
    },

    /// Move a pin back to the generation it served before the current one.
    /// The bundle must still be in the store (`gc` keeps the last two).
    Rollback {
        /// The model to act on, as for `load`.
        model: String,
    },

    /// Collect the bundles no pin can serve or roll back to, then the blobs
    /// nothing references. `upgrade` never frees space by itself.
    Gc,

    /// Package a built variant into one `.zip`, ready to upload to a
    /// registry's publish API.
    ///
    ///   plowrt pack --assets <dir> --recipe <recipe.toml> --out <zip>
    ///
    /// builds both manifests from the recipe and the directory the build left
    /// behind. `--manifests <dir>` writes just the two JSON files, for a
    /// caller that validates or publishes them separately from the archive.
    #[cfg(feature = "dist")]
    Pack {
        #[command(flatten)]
        producer: ProducerArgs,
        /// Directory `bundle.json`'s `files[]` live in.
        #[arg(long)]
        assets: PathBuf,
        /// Directory `objset.json`'s `objects[]` live in. With `--recipe`,
        /// defaults to `--assets`: a recipe with no `[objects]` step emits its
        /// cubins straight in beside `model.pkt`.
        #[arg(long)]
        objects: Option<PathBuf>,
        /// Directory a `dist` checkpoint's `files[]` live in. Required exactly
        /// when the bundle carries its checkpoint.
        #[arg(long)]
        checkpoint_dir: Option<PathBuf>,
        /// Output archive path. Omitted, only `--manifests` is written.
        #[arg(long, required_unless_present = "manifests")]
        out: Option<PathBuf>,
        /// Write `bundle.json` and `objset.json` into this directory, with or
        /// without `--out`, for inspecting them without the archive.
        #[arg(long)]
        manifests: Option<PathBuf>,
    },

    /// Publish through a registry's staged-upload API. Transition path only,
    /// kept until every model is re-published with `push`, which writes the
    /// bucket directly; new publications use `push`.
    ///
    /// Numbers the build as its label's next generation from the registry's
    /// index, packages it exactly as `pack` does, and sends it through
    /// `<to>/api/v1/admin/registry/uploads`. When the newest generation is
    /// already this build, nothing is sent.
    #[cfg(feature = "dist")]
    Publish {
        #[command(flatten)]
        producer: ProducerArgs,
        /// Directory `bundle.json`'s `files[]` live in.
        #[arg(long)]
        assets: PathBuf,
        /// Directory `objset.json`'s `objects[]` live in. With `--recipe`,
        /// defaults to `--assets`.
        #[arg(long)]
        objects: Option<PathBuf>,
        /// Directory a `dist` checkpoint's `files[]` live in, as for `pack`.
        #[arg(long)]
        checkpoint_dir: Option<PathBuf>,
        /// The registry's API base URL; `PLOW_PUBLISH_URL` when omitted.
        #[arg(long)]
        to: Option<String>,
        /// API key allowed to publish, sent as a Bearer token;
        /// `PLOW_PUBLISH_KEY` when omitted (preferred: a flag shows in `ps`).
        #[arg(long = "key")]
        api_key: Option<String>,
        /// Status to publish at; the registry's default when omitted.
        #[arg(long, value_parser = ["emits", "validated"])]
        status: Option<String>,
        /// One line describing the model, for the registry's catalog.
        #[arg(long)]
        description: Option<String>,
        /// `<org>/<repo>` on Hugging Face, the model's identity in the index.
        /// Required for a `dist` checkpoint, which names none itself.
        #[arg(long)]
        hf: Option<String>,
        /// Measured decode throughput; required for `--status validated`.
        #[arg(long)]
        tok_s: Option<f64>,
        /// The concurrency `--tok-s` was measured at.
        #[arg(long)]
        concurrency: Option<u32>,
    },

    /// Publish a built variant straight into a registry bucket or directory:
    ///
    ///   plowrt push --recipe <recipe.toml> --assets <dir> --to r2://<account>/<bucket>
    ///
    /// Writes blobs, the objset and bundle manifests, the model index, its
    /// signature and the catalog, in that order, each write conditional so a
    /// racing publisher is refused rather than overwritten. The bucket is
    /// the registry `load` reads; no service sits in between. A re-run of a
    /// build that is already the newest generation writes nothing.
    ///
    /// R2 is the default: account and bucket from the URL or
    /// `CLOUDFLARE_ACCOUNT_ID` / `CLOUDFLARE_R2_BUCKET`, writes with
    /// `CLOUDFLARE_API_TOKEN` (REST API) or `CLOUDFLARE_R2_ACCESS_KEY_ID` +
    /// `CLOUDFLARE_R2_SECRET_ACCESS_KEY` (S3 endpoint).
    #[cfg(feature = "dist")]
    Push {
        #[command(flatten)]
        producer: ProducerArgs,
        /// Directory `bundle.json`'s `files[]` live in.
        #[arg(long)]
        assets: PathBuf,
        /// Directory `objset.json`'s `objects[]` live in; defaults to `--assets`.
        #[arg(long)]
        objects: Option<PathBuf>,
        /// Directory a `dist` checkpoint's `files[]` live in, as for `pack`.
        #[arg(long)]
        checkpoint_dir: Option<PathBuf>,
        /// `r2://[<account-id>/]<bucket>`, `s3://<bucket>` or `file:///dir`.
        #[arg(long, default_value = "r2://")]
        to: String,
        /// The ed25519 key file (`plowrt keygen`) the index is signed with;
        /// `PLOW_SIGNING_KEY` when omitted. Without one the index is unsigned.
        #[arg(long)]
        key_file: Option<PathBuf>,
        /// Status to publish at (default `emits`).
        #[arg(long, value_parser = ["emits", "validated"])]
        status: Option<String>,
        /// One line describing the model, for the catalog.
        #[arg(long)]
        description: Option<String>,
        /// `<org>/<repo>` on Hugging Face, the model's identity in the index.
        /// Required for a `dist` checkpoint, which names none itself.
        #[arg(long)]
        hf: Option<String>,
        /// Measured decode throughput; required for `--status validated`.
        #[arg(long)]
        tok_s: Option<f64>,
        /// The concurrency `--tok-s` was measured at.
        #[arg(long)]
        concurrency: Option<u32>,
        /// Another name the model answers to in the index; repeatable.
        #[arg(long = "alias")]
        aliases: Vec<String>,
        /// Publish unlisted: `load <name>` works, listings (the site,
        /// `catalog show`) leave the model out. A later push without this
        /// flag keeps the row unlisted; `catalog list` relists it.
        #[arg(long, default_value_t = false)]
        unlisted: bool,
        /// Report what would be written, and write nothing.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },

    /// The registry's catalog: which published models listings show.
    /// Listing never touches `v1/`: an unlisted model stays published and
    /// loads by name.
    #[cfg(feature = "dist")]
    Catalog {
        #[command(subcommand)]
        action: CatalogAction,
        /// `r2://[<account-id>/]<bucket>`, `s3://<bucket>` or `file:///dir`.
        #[arg(long, default_value = "r2://", global = true)]
        to: String,
    },

    /// Publish released `plowrt` binaries (`nix build .#plowrt-release`
    /// outputs) into a registry: `v1/plow-runtime/<version>/<triple>/`, the
    /// runtime index, the `latest` pointer, and optionally `install.sh`.
    ///
    /// Each `--release` directory holds the tarball, its `.sha256` and
    /// `release.json`; all must name one version. A version already
    /// published with other bytes is refused, never rewritten.
    #[cfg(feature = "dist")]
    PushRuntime {
        /// A release output directory; repeatable, one per platform triple.
        #[arg(long = "release", required = true)]
        releases: Vec<PathBuf>,
        /// `r2://[<account-id>/]<bucket>`, `s3://<bucket>` or `file:///dir`.
        #[arg(long, default_value = "r2://")]
        to: String,
        /// Record the release without moving `latest` to it.
        #[arg(long, default_value_t = false)]
        keep_latest: bool,
        /// Publish this file as `install.sh` at the registry root.
        #[arg(long)]
        install_script: Option<PathBuf>,
        /// Report what would be written, and write nothing.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },

    /// Generate the ed25519 key `push` signs model indexes with. Prints the
    /// public half, which clients put in `PLOW_TRUSTED_KEYS`.
    #[cfg(feature = "dist")]
    Keygen {
        /// The key's name, as it appears in signatures (`infervisor-1`).
        #[arg(long)]
        name: String,
        /// Where the secret key is written (mode 0600; never overwritten).
        #[arg(long)]
        out: PathBuf,
    },
}

#[cfg(feature = "dist")]
#[derive(Subcommand)]
enum CatalogAction {
    /// Every row, listed or not.
    Show,
    /// Show the model in listings again.
    List {
        /// `[<namespace>/]<name>`.
        model: String,
    },
    /// Leave the model out of listings; it stays published.
    Unlist {
        /// `[<namespace>/]<name>`.
        model: String,
    },
}

/// How the two manifests are produced, shared by `pack` and `publish` so the
/// two cannot drift on how a variant is identified.
#[cfg(feature = "dist")]
#[derive(clap::Args, Debug, Clone)]
pub struct ProducerArgs {
    /// The recipe that declares this variant: namespace, name, label, target,
    /// checkpoint, `plow_git` and the validated `[serve] env`. Both manifests
    /// are built from it and the directory the build left behind.
    #[arg(long)]
    recipe: PathBuf,
    /// The commit that built these bytes, when the recipe pins a different
    /// one. For REPRODUCING a manifest, not for publishing a new variant:
    /// the recipe's pin is the provenance a published build records.
    #[arg(long)]
    plow_git: Option<String>,
    /// The compiler the objects were built with, for a recipe whose `[target]`
    /// does not record one.
    #[arg(long)]
    toolchain: Option<String>,
    /// Ship a plow-GENERATED `tokenizer.json` and name the script that made it.
    /// Omitted, the tokenizer is the checkpoint's own file, which the
    /// distribution does not carry.
    #[arg(long)]
    tokenizer_generator: Option<String>,
    /// Record the generated tokenizer as verified against the checkpoint.
    #[arg(long, requires = "tokenizer_generator")]
    tokenizer_verified: bool,
    /// `<max>:<objset.json>` — a narrow-rung decode override, repeatable.
    #[arg(long)]
    lowrung: Vec<String>,
}

#[cfg(feature = "dist")]
impl ProducerArgs {
    /// `<max>:<objset.json>`, parsed before anything is read.
    fn rungs(&self) -> Result<Vec<(u32, PathBuf)>, String> {
        self.lowrung
            .iter()
            .map(|spec| {
                let (max, path) = spec.split_once(':').ok_or_else(|| {
                    format!("--lowrung expects <max>:<objset.json>, got {spec:?}")
                })?;
                let max: u32 = max
                    .parse()
                    .map_err(|_| format!("--lowrung: {max:?} is not a rung width"))?;
                Ok((max, PathBuf::from(path)))
            })
            .collect()
    }

    fn manifests(&self) -> Result<dist_cmd::Recipe<'_>, String> {
        use plowrt::dist::manifest::{BundleArgs, Overrides, Tokenizer};
        Ok(dist_cmd::Recipe {
            path: &self.recipe,
            over: Overrides {
                plow_git: self.plow_git.as_deref(),
                toolchain: self.toolchain.as_deref(),
            },
            args: BundleArgs {
                tokenizer: match &self.tokenizer_generator {
                    Some(generator) => Tokenizer::Derived {
                        generator: generator.clone(),
                        verified: self.tokenizer_verified,
                    },
                    None => Tokenizer::Checkpoint,
                },
                lowrung: self.rungs()?,
                checkpoint_dir: None,
            },
        })
    }
}

/// Narrowing shared by `pull` and `load`. Everything not constrained here is
/// decided by probing the machine.
#[derive(clap::Args, Debug, Clone, Default)]
pub struct SelectArgs {
    /// Require this many GPUs of tensor parallelism.
    #[arg(long)]
    tp: Option<u32>,
    /// Require at least this context length.
    #[arg(long)]
    max_ctx: Option<u32>,
    /// Require these feature flags, comma-separated (e.g. `fp8_kv,mxfp4_weights`).
    #[arg(long)]
    features: Option<String>,
}

impl SelectArgs {
    fn constraints(&self) -> plow_asset::dist::Constraints {
        plow_asset::dist::Constraints {
            parallel_n: self.tp,
            max_ctx: self.max_ctx,
            features: self
                .features
                .as_deref()
                .map(|s| s.split(',').map(str::trim).map(String::from).collect())
                .unwrap_or_default(),
            oversub: RuntimeConfig::get().amd.oversub,
            ..Default::default()
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if let Err(e) = plowrt::knob_spec::refuse_renamed_env(|k| std::env::var(k).ok()) {
        eprintln!("plowrt: {e}");
        std::process::exit(2);
    }
    // Before the runtime starts threads and before the CLI reads the environment.
    let asset_defaults = apply_asset_env_defaults();
    pin_group_rank0();
    #[cfg(feature = "neuron")]
    if matches!(Cli::try_parse().map(|c| c.cmd), Ok(Cmd::Serve { .. })) {
        plowrt::device::neuron::set_runtime_env()?;
    }
    let result = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(async_main(asset_defaults));
    plowrt::obs::logwriter::flush(LOG_FLUSH_TIMEOUT);
    result
}

/// A rank-group leader is rank 0: pin it to the first `PLOW_GROUP_DEVICES` entry before any
/// driver initialization (workers get theirs from the leader).
fn pin_group_rank0() {
    let Ok(cli) = Cli::try_parse() else { return };
    if let Some(first) = cli.rt_cfg.group_devices.first() {
        if let Ok(prev) = std::env::var("CUDA_VISIBLE_DEVICES") {
            eprintln!(
                "plowrt: PLOW_GROUP_DEVICES overrides CUDA_VISIBLE_DEVICES={prev} with {first}"
            );
        }
        std::env::set_var("CUDA_VISIBLE_DEVICES", first);
    }
}

/// A rank worker's runtime configuration: the leader's, parsed from its command line in this
/// process's environment (inherited from the leader, so packet-carried defaults match).
fn rank_worker_config(cmd: &Cmd) -> Option<RuntimeConfig> {
    #[cfg(feature = "cuda")]
    if let Cmd::RankWorker { leader_argv, .. } = cmd {
        let parsed = serde_json::from_str::<Vec<String>>(leader_argv)
            .map_err(|e| e.to_string())
            .and_then(|argv| Cli::try_parse_from(argv).map_err(|e| e.to_string()));
        match parsed {
            Ok(mut leader) => {
                if let Cmd::Serve { model, .. } = &mut leader.cmd {
                    if let Err(e) = dist_cmd::route_packet_models(model, &mut leader.rt_cfg) {
                        eprintln!("plowrt rank-worker: leader models: {e}");
                        std::process::exit(2);
                    }
                }
                leader.rt_cfg.group_devices.clear();
                return Some(leader.rt_cfg);
            }
            Err(e) => {
                eprintln!("plowrt rank-worker: unusable leader command line: {e}");
                std::process::exit(2);
            }
        }
    }
    let _ = cmd;
    None
}

/// How long an exit path waits for queued log lines to reach stdout.
const LOG_FLUSH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3);

/// `serve --assets`, and `--model` of a Trainium bundle: export each bundle's own serve-knob
/// defaults (and its self-contained cuBLASLt table) unless the environment already sets them, so
/// `plowrt serve --assets <dir>` alone serves the qualified configuration. A bundle's
/// `objects/` is resolved per bundle at load (`asset::serve::objects_dir`), not exported.
fn apply_asset_env_defaults() -> Vec<(String, String, String)> {
    let Ok(cli) = Cli::try_parse() else {
        return Vec::new();
    };
    let Cmd::Serve { assets, model, .. } = &cli.cmd else {
        return Vec::new();
    };
    let mut assets = match assets
        .iter()
        .map(|a| plowrt::asset::serve::take_asset_arg(a))
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(assets) => assets,
        Err(e) => {
            eprintln!("plowrt serve: {e}");
            std::process::exit(2);
        }
    };
    assets.extend(dist_cmd::trainium_dirs(model, &cli.rt_cfg));
    match plowrt::asset::serve::asset_env_defaults(&assets, |k| {
        std::env::var(k).ok().filter(|v| !v.is_empty())
    }) {
        Ok(defaults) => {
            for (key, value, _) in &defaults {
                std::env::set_var(key, value);
            }
            defaults
        }
        Err(e) => {
            eprintln!("plowrt serve: {e}");
            std::process::exit(2);
        }
    }
}

async fn async_main(
    asset_defaults: Vec<(String, String, String)>,
) -> Result<(), Box<dyn std::error::Error>> {
    let matches = Cli::command().get_matches();
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|err| err.exit());
    let filter =
        tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into());
    let filter_str = format!("{filter}");
    // `op-audit --format json` writes a document to stdout; the startup banner
    // would land inside it. Same reason `bench` logs to stderr.
    let structured_output = match &cli.cmd {
        Cmd::Bench { .. } | Cmd::OpAudit { .. } | Cmd::Inventory { .. } | Cmd::KnobScope { .. } => {
            true
        }
        // A node's check-in parses this array; the banner must not precede it.
        Cmd::Ls { json: true, .. } => true,
        #[cfg(any(
            all(feature = "cpu", feature = "gguf"),
            all(feature = "metal", target_os = "macos"),
            feature = "cuda"
        ))]
        Cmd::Asr { .. } => true,
        _ => false,
    };
    if structured_output {
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .init();
    } else {
        // Serving logs must never block the engine thread on stdout (a pipe with a slow reader
        // stalls the tick); ANSI escapes only when a terminal reads them.
        use std::io::IsTerminal;
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_ansi(std::io::stdout().is_terminal())
            .with_writer(plowrt::obs::logwriter::NonBlockingStdout::install())
            .init();
        // A panic must not take the lines that explain it down with the process.
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            plowrt::obs::logwriter::flush(LOG_FLUSH_TIMEOUT);
            previous(info);
        }));
    }

    tracing::info!(
        version = env!("CARGO_PKG_VERSION"),
        cuda = cfg!(feature = "cuda"),
        hsa = cfg!(feature = "hsa"),
        hf_tokenizer = cfg!(feature = "hf-tokenizer"),
        log_filter = %filter_str,
        "plowrt starting"
    );

    for (key, value, source) in &asset_defaults {
        if !source.ends_with(plow_asset::dist::BUNDLE_MANIFEST) {
            tracing::info!(%key, %value, %source, "serve default from the assets");
        }
    }
    let of_bundles = asset_defaults
        .iter()
        .filter(|(_, _, source)| source.ends_with(plow_asset::dist::BUNDLE_MANIFEST));
    let of_bundles: Vec<_> = of_bundles.map(|(k, v, _)| format!("{k}={v}")).collect();
    if !of_bundles.is_empty() {
        tracing::info!(settings = %of_bundles.join(" "), "from bundle.json, where the environment had none");
    }
    let mut cli = cli;
    if let Cmd::Serve { model, .. } = &mut cli.cmd {
        dist_cmd::route_packet_models(model, &mut cli.rt_cfg)?;
    }
    let rt_cfg = rank_worker_config(&cli.cmd).unwrap_or(cli.rt_cfg);
    RuntimeConfig::init(rt_cfg);
    plowrt::config::record_startup(plowrt::config::Startup::from_matches(
        &matches,
        asset_defaults
            .iter()
            .map(|(k, v, _)| (k.clone(), v.clone())),
    ));
    let _ = plowrt::obs::serving::started_at_unix_ms();
    plowrt::knob_spec::warn_removed_env();
    match cli.cmd {
        #[cfg(any(
            all(feature = "cpu", feature = "gguf"),
            all(feature = "metal", target_os = "macos"),
            feature = "cuda"
        ))]
        Cmd::Asr {
            packet,
            tokenizer,
            audio,
            language,
            prompt,
            port,
            bind,
            socket,
            websocket,
            backend,
            served_model_name,
        } => {
            let samples = if let Some(audio) = audio {
                Some(plowrt::asr::frontend::decode_wav(&std::fs::read(audio)?)?)
            } else {
                None
            };
            let loaded = plowrt::asr::load_packet_transcriber(&packet, &tokenizer, &backend)?;
            let served_model = served_model_name.unwrap_or(loaded.pipeline);
            let mut engine = loaded.engine;
            if let Some(samples) = samples {
                let result = engine.transcribe(
                    &samples,
                    language.as_deref(),
                    &prompt,
                    &std::sync::atomic::AtomicBool::new(false),
                )?;
                println!("{}", serde_json::to_string(&result)?);
            } else {
                plowrt::asr::vad::configured()?;
                let server = plowrt::asr::serving::AsrServer::new(served_model, engine);
                serve_asr(server, bind, port.unwrap(), socket, websocket).await?;
            }
            Ok(())
        }
        Cmd::Serve {
            assets,
            model,
            served_model_name,
            port,
            bind,
            socket,
            control_bind,
            executors,
            trace,
            max_hold_ms,
            slo_ms,
            max_queued_requests,
            plan_only,
        } => {
            let (mut assets, asset_slugs): (Vec<PathBuf>, Vec<Option<String>>) = assets
                .iter()
                .map(|a| plowrt::asset::serve::take_asset_spec(a))
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .unzip();
            for m in &model {
                assets.push(dist_cmd::resolve_local(m)?);
            }
            if plan_only {
                return serve_plan_only(&assets, &asset_slugs);
            }
            plowrt::asset::serve::log_checkpoints(&assets);
            tracing::info!(
                assets = ?assets,
                asset_slugs = ?asset_slugs,
                port,
                socket = ?socket,
                executors,
                trace,
                max_hold_ms,
                slo_ms,
                max_queued_requests,
                runtime = ?RuntimeConfig::global(),
                environment = ?runtime_environment(),
                "resolved serve configuration"
            );
            // The REPLAY line, separate from the Debug dump above on purpose: that dump is every
            // knob at its resolved value plus every ambient PLOW_* var (PLOW_HIPCC, PLOW_NVCC,
            // toolchain paths), which records the machine rather than the decision. This one is
            // only what this serve chose away from the tree's defaults, in the spelling that sets
            // it again — greppable out of a log a campaign already keeps.
            tracing::info!(
                replay = ?plowrt::config::serve_replay(&matches),
                "serve replay — the runtime half of build.json's emit_config.replay"
            );
            serve(
                assets,
                asset_slugs,
                served_model_name,
                port,
                bind,
                socket,
                control_bind,
                executors,
                trace,
                MuxConfig {
                    max_hold_ms,
                    slo_ms,
                    max_queued_requests: match max_queued_requests {
                        0 => RuntimeConfig::get().serve_max_queued_requests.unwrap_or(0),
                        n => n,
                    },
                    ..MuxConfig::default()
                },
            )
            .await
        }
        Cmd::Bench {
            assets,
            prompt_ids,
            prompt_rows,
            random_input_len,
            prefill_sweep,
            prefill_lengths,
            prefill_reps,
            prefill_warmups,
            seed,
            concurrency,
            requests,
            warmup_requests,
            output_len,
            executors,
            max_hold_ms,
            slo_ms,
            max_queued_requests,
            engine_diagnostics,
            parity_report,
            token_audit,
        } => {
            bench(
                assets,
                prompt_ids,
                prompt_rows,
                random_input_len.unwrap_or(32),
                prefill_sweep,
                prefill_lengths,
                prefill_reps.unwrap_or(3),
                prefill_warmups.unwrap_or(1),
                seed,
                concurrency,
                requests,
                warmup_requests,
                output_len,
                executors,
                MuxConfig {
                    max_hold_ms,
                    slo_ms,
                    max_queued_requests,
                    ..MuxConfig::default()
                },
                engine_diagnostics,
                parity_report,
                token_audit,
            )
            .await
        }
        Cmd::Simulate {
            assets,
            bucket,
            all_buckets,
            math,
            log,
            chrome,
        } => simulate(assets, bucket, all_buckets, math, log, chrome),
        Cmd::Disasm {
            blob,
            program,
            range,
            format,
            kernargs,
            tensors,
            counters,
            stream,
            no_analysis,
        } => disasm_cmd(
            blob,
            program,
            range,
            format,
            plowrt::disasm::Sections {
                kernargs,
                tensors,
                counters,
                stream,
                no_analysis,
            },
        ),
        Cmd::OpAudit {
            blob,
            table,
            program,
            format,
        } => op_audit_cmd(blob, table, program, format),
        Cmd::KnobScope {
            base,
            variant,
            knob,
            values,
            workload,
            model,
            out,
            scope_json,
        } => knob_scope_cmd(
            base, variant, knob, values, workload, model, out, scope_json,
        ),
        Cmd::Inventory { assets, format } => inventory_cmd(&assets, &format),
        Cmd::Devices {
            tp,
            hidden,
            max_tokens,
            layers,
            prefill,
            xfer_mib: Some(mib),
            xfer_iters,
        } => {
            let _ = (tp, hidden, max_tokens, layers, prefill);
            devices_xfer(mib, xfer_iters)
        }
        Cmd::Devices {
            tp,
            hidden,
            max_tokens,
            layers,
            prefill,
            xfer_mib: None,
            ..
        } => devices(tp, hidden, max_tokens, layers, prefill),
        #[cfg(feature = "cuda")]
        Cmd::RankWorker {
            rank,
            group_fd,
            link_fd,
            assets,
            checkpoint,
            ..
        } => {
            plowrt::serve::cuda_group::rank_worker_main(rank, group_fd, link_fd, assets, checkpoint)
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error>)
        }
        Cmd::Pull {
            model,
            pick,
            dry_run,
        } => dist_cmd::report(dist_cmd::cmd_pull(&model, pick.constraints(), dry_run)),
        Cmd::Load {
            model,
            pick,
            checkpoint,
            fetch_weights,
        } => dist_cmd::report(dist_cmd::cmd_load(
            &model,
            pick.constraints(),
            checkpoint,
            fetch_weights,
        )),
        Cmd::Show { model } => dist_cmd::report(dist_cmd::cmd_show(&model)),
        Cmd::Ls { upgradable, json } => dist_cmd::report(dist_cmd::cmd_ls(upgradable, json)),
        Cmd::Target { json } => dist_cmd::report(dist_cmd::cmd_target(json)),
        Cmd::Upgrade {
            model,
            all,
            dry_run,
        } => dist_cmd::report(dist_cmd::cmd_upgrade(model.as_deref(), all, dry_run)),
        Cmd::Prepare { model, checkpoint } => {
            dist_cmd::report(dist_cmd::cmd_prepare(&model, checkpoint))
        }
        Cmd::Rm { model, gc } => dist_cmd::report(dist_cmd::cmd_rm(&model, gc)),
        Cmd::Rollback { model } => dist_cmd::report(dist_cmd::cmd_rollback(&model)),
        Cmd::Gc => dist_cmd::report(dist_cmd::cmd_gc()),
        #[cfg(feature = "dist")]
        Cmd::Pack {
            producer,
            assets,
            objects,
            checkpoint_dir,
            out,
            manifests,
        } => dist_cmd::report((|| {
            dist_cmd::cmd_pack(
                producer.manifests()?,
                &assets,
                objects.as_deref(),
                checkpoint_dir.as_deref(),
                out.as_deref(),
                manifests.as_deref(),
            )
        })()),
        #[cfg(feature = "dist")]
        Cmd::Publish {
            producer,
            assets,
            objects,
            checkpoint_dir,
            to,
            api_key,
            status,
            description,
            hf,
            tok_s,
            concurrency,
        } => dist_cmd::report((|| {
            let (env_url, env_key) = plowrt::config::RuntimeConfig::publish_env();
            let to = to.or(env_url).ok_or("give --to or set PLOW_PUBLISH_URL")?;
            let api_key = api_key
                .or(env_key)
                .ok_or("set PLOW_PUBLISH_KEY (or --key) to an API key allowed to publish")?;
            dist_cmd::cmd_publish(
                producer.manifests()?,
                &assets,
                objects.as_deref(),
                checkpoint_dir.as_deref(),
                &dist_cmd::PublishTo {
                    url: &to,
                    api_key: &api_key,
                    status: status.as_deref(),
                    description: description.as_deref(),
                    hf: hf.as_deref(),
                    tok_s,
                    concurrency,
                },
            )
        })()),
        #[cfg(feature = "dist")]
        Cmd::Push {
            producer,
            assets,
            objects,
            checkpoint_dir,
            to,
            key_file,
            status,
            description,
            hf,
            tok_s,
            concurrency,
            aliases,
            unlisted,
            dry_run,
        } => dist_cmd::report((|| {
            let key_file = key_file.or_else(|| {
                plowrt::config::RuntimeConfig::signing_env()
                    .0
                    .map(PathBuf::from)
            });
            let status = match status.as_deref() {
                Some("validated") => Some(plow_asset::dist::Status::Validated),
                Some(_) => Some(plow_asset::dist::Status::Emits),
                None => None,
            };
            dist_cmd::cmd_push(
                producer.manifests()?,
                &assets,
                objects.as_deref(),
                checkpoint_dir.as_deref(),
                &to,
                key_file.as_deref(),
                &plowrt::dist::push::Options {
                    status,
                    description: description.as_deref(),
                    hf: hf.as_deref(),
                    tok_s,
                    concurrency,
                    aliases,
                    listed: if unlisted { Some(false) } else { None },
                    dry_run,
                },
            )
        })()),
        #[cfg(feature = "dist")]
        Cmd::Catalog { action, to } => dist_cmd::report(match action {
            CatalogAction::Show => dist_cmd::cmd_catalog_show(&to),
            CatalogAction::List { model } => dist_cmd::cmd_catalog_set(&to, &model, true),
            CatalogAction::Unlist { model } => dist_cmd::cmd_catalog_set(&to, &model, false),
        }),
        #[cfg(feature = "dist")]
        Cmd::PushRuntime {
            releases,
            to,
            keep_latest,
            install_script,
            dry_run,
        } => dist_cmd::report(dist_cmd::cmd_push_runtime(
            &releases,
            &to,
            &plowrt::dist::runtime::Options {
                keep_latest,
                install_script,
                dry_run,
            },
        )),
        #[cfg(feature = "dist")]
        Cmd::Keygen { name, out } => dist_cmd::report(dist_cmd::cmd_keygen(&name, &out)),
        #[cfg(feature = "hsa")]
        Cmd::AmdBench {
            blob,
            hsaco,
            checkpoint,
            synthetic_probe,
            prompt,
            steps,
            ctx,
            ctx_pad,
            batch_sweep,
            batched,
            active_batch,
            tp,
            dump_logits,
            teacher,
            prefill_sweep,
            prefill_reps,
        } => {
            let synthetic_probe = require_synthetic_probe(checkpoint.is_some(), synthetic_probe)?;
            tracing::warn!(
                "amd-bench is diagnostic-only and deprecated as a performance authority; use `plowrt bench` for production-path measurements"
            );
            if tp > 1 {
                amd_bench_tp(
                    blob,
                    hsaco,
                    checkpoint,
                    synthetic_probe,
                    prompt,
                    steps,
                    ctx,
                    ctx_pad,
                    batch_sweep,
                    tp,
                    batched,
                    active_batch,
                    dump_logits,
                    teacher,
                    prefill_sweep,
                    prefill_reps,
                )
            } else if prefill_sweep.is_some() || teacher.is_some() {
                Err(
                    "--prefill-sweep / --teacher are implemented on the TP path only (--tp N, N>1)"
                        .into(),
                )
            } else if active_batch.is_some() {
                Err("--active-batch requires --tp N with N>1".into())
            } else {
                amd_bench(
                    blob,
                    hsaco,
                    checkpoint,
                    synthetic_probe,
                    prompt,
                    steps,
                    ctx,
                    batched,
                    dump_logits,
                )
            }
        }
        #[cfg(feature = "hsa")]
        Cmd::AmdProbe {
            blob,
            hsaco,
            steps,
            ctx,
            batched,
            tp,
            prefill_sweep,
            prefill_reps,
        } => {
            validate_amd_probe_steps(steps, prefill_sweep.is_some())?;
            tracing::warn!(
                "amd-probe executes an unbound zero-weight packet; results are synthetic diagnostics and must not be reported as model performance"
            );
            if tp > 1 {
                amd_bench_tp(
                    blob,
                    hsaco,
                    None,
                    true,
                    None,
                    steps,
                    ctx,
                    "0".into(),
                    None,
                    tp,
                    batched,
                    None,
                    None,
                    None,
                    prefill_sweep,
                    prefill_reps,
                )
            } else if prefill_sweep.is_some() {
                Err("--prefill-sweep is implemented on the TP path only (--tp N, N>1)".into())
            } else {
                amd_bench(blob, hsaco, None, true, None, steps, ctx, batched, None)
            }
        }
        #[cfg(not(feature = "hsa"))]
        Cmd::AmdBench { .. } => Err("plowrt was built without --features hsa".into()),
        #[cfg(not(feature = "hsa"))]
        Cmd::AmdProbe { .. } => Err("plowrt was built without --features hsa".into()),
        #[cfg(feature = "hsa")]
        Cmd::AmdBlock {
            blob,
            hsaco,
            checkpoint,
            prompt,
            inspect,
            list_tensors,
            dump,
            dump_segments,
            input_dir,
            ctx,
            repeat,
            warmup,
            tp,
            report,
        } => {
            if let Some(inputs) = input_dir {
                amd_block_cmd::run(
                    blob, hsaco, checkpoint, inputs, ctx, repeat, warmup, tp, dump, report,
                )
            } else {
                if tp != 1 || ctx != 1 || repeat != 1 || warmup != 0 || report.is_some() {
                    return Err(
                        "block timing requires --input-dir with captured block operands".into(),
                    );
                }
                amd_block(
                    blob,
                    hsaco,
                    checkpoint,
                    prompt,
                    inspect,
                    list_tensors,
                    dump,
                    dump_segments,
                )
            }
        }
        #[cfg(not(feature = "hsa"))]
        Cmd::AmdBlock { .. } => Err("plowrt was built without --features hsa".into()),
    }
}

#[cfg_attr(not(feature = "hsa"), allow(dead_code))]
fn require_synthetic_probe(
    has_checkpoint: bool,
    synthetic_probe: bool,
) -> Result<bool, Box<dyn std::error::Error>> {
    if synthetic_probe {
        return Err("--synthetic-probe moved to the distinct `plowrt amd-probe` command".into());
    }
    if !has_checkpoint {
        return Err(
            "amd-bench requires --checkpoint; use `plowrt amd-probe` for unbound zero-weight \
             packet execution or `plowrt bench` for performance"
                .into(),
        );
    }
    Ok(false)
}

#[cfg_attr(not(feature = "hsa"), allow(dead_code))]
fn validate_amd_probe_steps(
    steps: u32,
    has_prefill_sweep: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if steps == 0 && !has_prefill_sweep {
        return Err("amd-probe --steps 0 requires --prefill-sweep".into());
    }
    Ok(())
}

#[cfg_attr(not(feature = "hsa"), allow(dead_code))]
fn synthetic_timing_prefix(synthetic_probe: bool) -> &'static str {
    if synthetic_probe {
        "SYNTHETIC DIAGNOSTIC: "
    } else {
        ""
    }
}

#[cfg(test)]
mod amd_bench_cli_tests {
    #[test]
    fn batched_prompt_file_matches_inline_and_rejects_empty_slots() {
        use std::io::Write;
        let prompt = "1,2,3; 7,8\n";
        let expected = vec![vec![1, 2, 3], vec![7, 8]];
        assert_eq!(super::batched_prompt_ids(prompt).unwrap(), expected);
        let path =
            std::env::temp_dir().join(format!("plow-batched-prompt-{}.txt", std::process::id()));
        let mut file = std::fs::File::create_new(&path).unwrap();
        file.write_all(prompt.as_bytes()).unwrap();
        drop(file);
        let result = super::batched_prompt_ids(&format!("@{}", path.display()));
        std::fs::remove_file(path).unwrap();
        assert_eq!(result.unwrap(), expected);
        for invalid in ["", "1,2;", "1,,2", "-1", "4294967296"] {
            assert!(super::batched_prompt_ids(invalid).is_err());
        }
    }

    use super::{
        parse_prefill_lengths, require_synthetic_probe, synthetic_timing_prefix,
        validate_amd_probe_steps, validate_parity_report_options, validate_token_audit_options,
        Cli,
    };
    use clap::Parser;
    use plowrt::serve::bench::Input;

    #[test]
    fn serve_can_bind_a_private_interface() {
        let cli = Cli::try_parse_from([
            "plowrt",
            "serve",
            "--assets",
            "model",
            "--bind",
            "10.77.0.2",
        ])
        .unwrap();
        assert!(
            matches!(cli.cmd, super::Cmd::Serve { bind, .. } if bind.to_string() == "10.77.0.2")
        );
        assert!(Cli::try_parse_from([
            "plowrt",
            "serve",
            "--assets",
            "model",
            "--bind",
            "not-an-address"
        ])
        .is_err());
    }

    #[test]
    fn serve_accepts_a_packet_asr_model_alone() {
        let cli = Cli::try_parse_from(["plowrt", "serve", "--asr-packet", "asr=a.pkt"]).unwrap();
        assert!(matches!(cli.cmd, super::Cmd::Serve { ref assets, .. } if assets.is_empty()));
        assert!(Cli::try_parse_from(["plowrt", "serve"]).is_ok());
    }

    #[test]
    fn unbound_run_requires_explicit_synthetic_probe() {
        assert!(require_synthetic_probe(false, false).is_err());
        assert!(require_synthetic_probe(false, true).is_err());
    }

    #[cfg(any(
        all(feature = "cpu", feature = "gguf"),
        all(feature = "metal", target_os = "macos"),
        feature = "cuda"
    ))]
    #[test]
    fn asr_names_packet_and_tokenizer_inputs() {
        let named = Cli::try_parse_from([
            "plowrt",
            "asr",
            "--packet",
            "model.pkt",
            "--tokenizer",
            "tokens",
            "--port",
            "8080",
            "--served-model-name",
            "nemotron-asr-0.6b",
        ])
        .unwrap();
        assert!(
            matches!(named.cmd, super::Cmd::Asr { served_model_name: Some(name), bind, .. } if name == "nemotron-asr-0.6b" && bind.is_loopback())
        );
        let remote = Cli::try_parse_from([
            "plowrt",
            "asr",
            "--packet",
            "model.pkt",
            "--tokenizer",
            "tokens",
            "--port",
            "8080",
            "--bind",
            "10.77.0.2",
        ])
        .unwrap();
        assert!(
            matches!(remote.cmd, super::Cmd::Asr { bind, .. } if bind.to_string() == "10.77.0.2")
        );
        for args in [
            ["--packet", "model.pkt", "--tokenizer", "tokens"],
            ["--blob", "model.pkt", "--checkpoint", "tokens"],
        ] {
            assert!(Cli::try_parse_from(
                ["plowrt", "asr"]
                    .into_iter()
                    .chain(args)
                    .chain(["--audio", "speech.wav"]),
            )
            .is_ok());
        }
    }

    #[test]
    fn synthetic_execution_has_a_distinct_probe_command() {
        assert!(Cli::try_parse_from([
            "plowrt",
            "amd-probe",
            "--blob",
            "model.pkt",
            "--hsaco",
            "hsaco",
            "--tp",
            "8",
            "--steps",
            "0",
            "--prefill-sweep",
            "512,1024",
        ])
        .is_ok());
        assert!(Cli::try_parse_from([
            "plowrt",
            "amd-probe",
            "--blob",
            "model.pkt",
            "--hsaco",
            "hsaco",
            "--checkpoint",
            "weights",
        ])
        .is_err());
    }

    #[test]
    fn probe_zero_steps_requires_prefill_sweep() {
        assert!(validate_amd_probe_steps(0, false).is_err());
        assert!(validate_amd_probe_steps(0, true).is_ok());
        assert!(validate_amd_probe_steps(1, false).is_ok());
    }

    #[test]
    fn amd_direct_runners_reject_zero_tp() {
        for command in ["amd-bench", "amd-probe"] {
            assert!(Cli::try_parse_from([
                "plowrt",
                command,
                "--blob",
                "model.pkt",
                "--hsaco",
                "hsaco",
                "--tp",
                "0",
            ])
            .is_err());
        }
    }

    #[test]
    fn amd_segment_dump_requires_destination_and_rejects_other_modes() {
        let base = [
            "plowrt",
            "amd-block",
            "--blob",
            "model.pkt",
            "--hsaco",
            "hsaco",
        ];
        for (extra, valid) in [
            (vec!["--dump-segments"], false),
            (vec!["--dump-segments", "--dump", "out"], true),
            (
                vec!["--dump-segments", "--dump", "out", "--list-tensors"],
                false,
            ),
            (
                vec!["--dump-segments", "--dump", "out", "--input-dir", "in"],
                false,
            ),
        ] {
            assert_eq!(
                Cli::try_parse_from(base.into_iter().chain(extra)).is_ok(),
                valid
            );
        }
    }

    #[test]
    fn checkpoint_bound_run_is_not_labeled_synthetic() {
        assert!(!require_synthetic_probe(true, false).unwrap());
        assert!(require_synthetic_probe(true, true).is_err());
        assert_eq!(synthetic_timing_prefix(false), "");
    }

    #[test]
    fn synthetic_timing_label_rejects_performance_interpretation() {
        let label = synthetic_timing_prefix(true);
        assert!(label.contains("SYNTHETIC DIAGNOSTIC"));
        assert!(!label.to_ascii_lowercase().contains("performance"));
    }

    #[test]
    fn prefill_lengths_are_positive_and_ordered() {
        assert_eq!(
            parse_prefill_lengths("512, 1024,2048").unwrap(),
            [512, 1024, 2048]
        );
        assert!(parse_prefill_lengths("").is_err());
        assert!(parse_prefill_lengths("512,0").is_err());
    }

    #[test]
    fn prefill_sweep_accepts_random_lengths_or_exact_ids() {
        assert!(Cli::try_parse_from([
            "plowrt",
            "bench",
            "--assets",
            "model",
            "--prefill-sweep",
            "--prefill-lengths",
            "512,1024",
        ])
        .is_ok());
        assert!(Cli::try_parse_from([
            "plowrt",
            "bench",
            "--assets",
            "model",
            "--prefill-sweep",
            "--prompt-ids",
            "1,2,3",
        ])
        .is_ok());
    }

    #[test]
    fn prefill_sweep_rejects_normal_throughput_controls() {
        assert!(Cli::try_parse_from([
            "plowrt",
            "bench",
            "--assets",
            "model",
            "--prefill-sweep",
            "--concurrency",
            "2",
        ])
        .is_err());
    }

    #[test]
    fn production_engine_diagnostics_are_explicit() {
        assert!(Cli::try_parse_from([
            "plowrt",
            "bench",
            "--assets",
            "model",
            "--engine-diagnostics",
        ])
        .is_ok());
    }

    #[test]
    fn kda_family_route_defaults_on_and_allows_explicit_rollback() {
        let default = Cli::try_parse_from(["plowrt", "bench", "--assets", "model"]).unwrap();
        assert!(default.rt_cfg.amd.kda_family_route);

        let rollback = Cli::try_parse_from([
            "plowrt",
            "--amd-kda-family-route=false",
            "bench",
            "--assets",
            "model",
        ])
        .unwrap();
        assert!(!rollback.rt_cfg.amd.kda_family_route);
    }

    #[test]
    fn production_snapshot_tensor_selection_is_configurable() {
        let cli = Cli::try_parse_from([
            "plowrt",
            "--amd-tens-snap",
            "snapshots",
            "--amd-snap-tensors",
            "act.logits,act.x",
            "--amd-snap-slot",
            "0",
            "bench",
            "--assets",
            "model",
        ])
        .unwrap();
        assert_eq!(cli.rt_cfg.amd.tens_snap.as_deref(), Some("snapshots"));
        assert_eq!(
            cli.rt_cfg.amd.snap_tensors.as_deref(),
            Some("act.logits,act.x")
        );
        assert_eq!(cli.rt_cfg.amd.snap_slot, 0);
    }

    #[test]
    fn parity_report_requires_one_exact_measured_request() {
        assert!(validate_parity_report_options(true, true, 1, 1, 0).is_ok());
        assert!(Cli::try_parse_from([
            "plowrt",
            "--rt-checkpoint",
            "weights",
            "bench",
            "--assets",
            "model",
            "--prompt-ids",
            "1,2,3",
            "--concurrency",
            "1",
            "--requests",
            "1",
            "--warmup-requests",
            "0",
            "--parity-report",
        ])
        .is_ok());
        assert!(Cli::try_parse_from([
            "plowrt",
            "bench",
            "--assets",
            "model",
            "--random-input-len",
            "8192",
            "--concurrency",
            "1",
            "--requests",
            "1",
            "--warmup-requests",
            "0",
            "--parity-report",
        ])
        .is_ok());
        for invalid in [
            (false, 1, 1, 0),
            (true, 2, 1, 0),
            (true, 1, 2, 0),
            (true, 1, 1, 1),
        ] {
            assert!(validate_parity_report_options(
                true, invalid.0, invalid.1, invalid.2, invalid.3
            )
            .is_err());
        }
        assert!(Cli::try_parse_from([
            "plowrt",
            "bench",
            "--assets",
            "model",
            "--parity-report",
            "--prefill-sweep",
        ])
        .is_err());
    }

    #[test]
    fn token_audit_requires_exact_bounded_rows() {
        assert!(
            validate_token_audit_options(true, &Input::TokenIds(vec![1, 2, 3]), 0, 4, 8).is_ok()
        );
        assert!(
            validate_token_audit_options(true, &Input::Random { len: 3, seed: 0 }, 0, 4, 8)
                .is_err()
        );
        assert!(validate_token_audit_options(true, &Input::TokenIds(vec![1]), 0, 65, 8).is_err());
        assert!(
            validate_token_audit_options(true, &Input::TokenIds(vec![1]), 0, 64, 1024).is_err()
        );
        assert!(validate_token_audit_options(
            true,
            &Input::TokenRows(vec![vec![9], vec![1, 2, 3]]),
            1,
            1,
            8
        )
        .is_ok());
        assert!(Cli::try_parse_from([
            "plowrt",
            "bench",
            "--assets",
            "model",
            "--token-audit",
            "--parity-report",
        ])
        .is_err());
    }

    #[test]
    fn prompt_rows_cli_is_exact_and_conflicts_with_other_input_modes() {
        assert!(Cli::try_parse_from([
            "plowrt",
            "bench",
            "--assets",
            "model",
            "--prompt-rows",
            "rows.csv",
            "--token-audit",
        ])
        .is_ok());
        for conflicting in ["--prompt-ids", "--random-input-len"] {
            let value = if conflicting == "--prompt-ids" {
                "1,2"
            } else {
                "2"
            };
            assert!(Cli::try_parse_from([
                "plowrt",
                "bench",
                "--assets",
                "model",
                "--prompt-rows",
                "rows.csv",
                conflicting,
                value,
            ])
            .is_err());
        }
        for conflicting in ["--prefill-sweep", "--parity-report"] {
            assert!(Cli::try_parse_from([
                "plowrt",
                "bench",
                "--assets",
                "model",
                "--prompt-rows",
                "rows.csv",
                conflicting,
            ])
            .is_err());
        }
    }
}

/// Names the visible-device mask in force, for the tail of a "not enough
/// devices" error. Empty when none is set — in which case the device count is
/// the machine's and there is nothing to point at.
fn visible_mask_hint() -> String {
    let set = plowrt::device::visibility::describe_env();
    if set.is_empty() {
        return String::new();
    }
    let list = set
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(" ");
    format!(" (a visible-device mask is in force: {list})")
}

fn runtime_environment() -> Vec<(String, String)> {
    let mut vars: Vec<_> = std::env::vars()
        .filter(|(key, _)| {
            key.starts_with("PLOW_")
                || matches!(
                    key.as_str(),
                    "RUST_LOG"
                        | "ROCR_VISIBLE_DEVICES"
                        | "HIP_VISIBLE_DEVICES"
                        | "CUDA_VISIBLE_DEVICES"
                        | "HSA_XNACK"
                        | "HSA_OVERRIDE_GFX_VERSION"
                        | "OMP_NUM_THREADS"
                )
        })
        .map(|(key, value)| {
            let secret = plowrt::config::is_secret_env(&key);
            (key, if secret { "<redacted>".into() } else { value })
        })
        .collect();
    vars.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    vars
}

/// Bring the AMD engine up and time decode steps.
#[cfg(feature = "hsa")]
fn amd_bench(
    blob: PathBuf,
    hsaco: PathBuf,
    checkpoint: Option<PathBuf>,
    synthetic_probe: bool,
    prompt: Option<String>,
    steps: u32,
    ctx: u32,
    batched: bool,
    dump_logits: Option<PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    use plowrt::exec::amd::AmdEngine;

    if synthetic_probe {
        eprintln!("SYNTHETIC DIAGNOSTIC: weights are unbound; output is not a performance result");
    }
    let timing = synthetic_timing_prefix(synthetic_probe);
    let be = Arc::new(plowrt::device::hsa::HsaBackend::new(0)?);
    let t0 = std::time::Instant::now();
    let mut eng = AmdEngine::load(Arc::clone(&be), &blob, &hsaco, checkpoint.as_deref())?;
    println!(
        "{timing}loaded in {:.1} s: arch={} programs={} max_ctx={} schedulers={:?}",
        t0.elapsed().as_secs_f64(),
        eng.arch(),
        eng.n_programs(),
        eng.max_ctx(),
        eng.schedulers(),
    );
    for p in 0..eng.n_programs() {
        println!(
            "  program {p}: T={} segments={}",
            eng.prog_t(p),
            eng.prog_segments(p)
        );
    }

    if batched {
        let b = eng.batch();
        println!("\nbatched decode: {b} sequences per dispatch, ctx={ctx}");
        // A prompt makes this the REAL gate. `prefill_slot` rebases the KV
        // pointers onto slot s and runs the single-sequence prefill program
        // there, so every slot's cache is genuinely populated and the decode
        // that follows reads rows this run wrote — as opposed to `--ctx N`
        // below, which decodes from position N over KV nobody ever prefilled.
        // That is why the old `identically-seeded sequences agree` line proved
        // nothing: it was reading VRAM history, in both directions
        // (perf-data/batched-decode-amd-status.md).
        let mut pos: Vec<u32> = vec![ctx; b];
        let mut chains: Vec<Vec<u32>> = vec![Vec::new(); b];
        let prompts: Vec<Vec<u32>> = match &prompt {
            None => Vec::new(),
            Some(p) => p
                .split(';')
                .map(|one| {
                    one.split(',')
                        .map(|s| s.trim().parse::<u32>())
                        .collect::<std::result::Result<Vec<u32>, _>>()
                })
                .collect::<std::result::Result<_, _>>()?,
        };
        if !prompts.is_empty() {
            for s in 0..b {
                let ids = &prompts[s % prompts.len()];
                let tok = eng.prefill_slot(s, ids)?;
                println!("  slot {s}: prefill {} tokens -> sampled {tok}", ids.len());
                pos[s] = ids.len() as u32;
                chains[s].push(tok);
            }
        } else {
            eng.seed_ids(&vec![0u32; b])?;
        }

        for i in 0..4u32 {
            let p: Vec<u32> = if prompts.is_empty() {
                vec![ctx + i; b]
            } else {
                pos.clone()
            };
            let k: Vec<u32> = p.iter().map(|x| x + 1).collect();
            if !prompts.is_empty() {
                // SEED EVERY ROW EXPLICITLY. The device does leave its own
                // per-sequence argmax in `in.ids` (commit c50472f), but PREFILL
                // is single-sequence and writes `in.ids[0]` ONLY — so after the
                // per-slot prefills, rows 1.. still hold whatever the last
                // prefill or the previous run left there. Relying on the device
                // here made every slot but one decode from a stale id and looked
                // exactly like "per-sequence KV rows are wrong". `AmdServe`
                // seeds all B rows for the same reason.
                let feed: Vec<u32> = (0..b).map(|s| *chains[s].last().expect("seeded")).collect();
                eng.seed_ids(&feed)?;
            }
            let out = eng.decode_step_batched(&p, &k)?;
            for s in 0..b {
                chains[s].push(out[s]);
            }
            if prompts.is_empty() {
                println!("  step {i}: {out:?}");
            } else {
                // Positions advance per slot, which is what makes this a RAGGED
                // batch when the prompts differ in length.
                for s in 0..b {
                    pos[s] += 1;
                }
            }
        }
        if prompts.is_empty() {
            println!("  seq0 chain: {:?}", chains[0]);
            if b > 1 {
                // Seeded identically from the same position, so identical
                // forward passes — but over KV NOBODY WROTE. Agreement here is
                // a statement about VRAM history, NOT about batching. Kept only
                // because a disagreement is still a real signal.
                let agree = (0..b).all(|s| chains[s] == chains[0]);
                println!(
                    "  identically-seeded sequences agree: {} (NOT a correctness gate \
                     — no prefill ran; pass --prompt for the real one)",
                    if agree { "YES" } else { "NO" }
                );
            }
        } else {
            for s in 0..b {
                println!(
                    "  slot {s} chain ({} prompt tokens): {:?}",
                    prompts[s % prompts.len()].len(),
                    chains[s]
                );
            }
            // Slots fed the SAME prompt must produce the SAME stream. This is
            // the check the old `--prompt` path could not make, because prefill
            // populated slot 0 only and slots 1.. read uninitialised VRAM.
            //
            // Compare each slot against the FIRST slot carrying ITS prompt, not
            // against slot 0. Comparing only against slot 0 checks one prompt
            // class out of `prompts.len()` and reports a green while the other
            // classes diverge — which is exactly what it did at B=16, where
            // slots 13/14/15 were wrong and every slot holding prompt 0 was
            // right.
            let mut verdict = true;
            for s in 1..b {
                let first =
                    (0..s).find(|&r| prompts[r % prompts.len()] == prompts[s % prompts.len()]);
                if let Some(r) = first {
                    if chains[s] != chains[r] {
                        verdict = false;
                        println!("  slot {s} and slot {r} share a prompt and DIFFER");
                    }
                }
            }
            println!(
                "  same-prompt slots agree: {}",
                if verdict {
                    "YES"
                } else {
                    "NO  <-- per-sequence KV rows are wrong"
                }
            );
            println!("  cross-check each DIFFERENT prompt against a batch-1 run of the same ids");
        }

        let t0 = std::time::Instant::now();
        for i in 0..steps {
            let p: Vec<u32> = if prompts.is_empty() {
                vec![ctx + 4 + i; b]
            } else {
                pos.clone()
            };
            let k: Vec<u32> = p.iter().map(|x| x + 1).collect();
            eng.decode_step_batched(&p, &k)?;
            for s in 0..b {
                pos[s] += 1;
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / steps as f64;
        println!(
            "\n{timing}{steps} dispatches x batch {b} at ctx={ctx}:\n  \
             {timing}tpot {ms:.3} ms  |  aggregate {:.1} tok/s  |  per-dispatch {ms:.3} ms",
            b as f64 * 1e3 / ms
        );
        if !eng.weights_bound() {
            println!("  (synthetic diagnostic only — not a performance result)");
        }
        // THE FOURTH EXIT. `trace_dump_1`'s own comment names `--batched` as a path that
        // returned before a dump; it stayed that way, so `PLOW_TRACE_RAW` was silent for the
        // batched decode step — the one shape a concurrency-4 residue attribution needs. The
        // buffer holds the LAST launch, which here is a steady-state timed step.
        trace_dump_1(&eng, "")?;
        return Ok(());
    }

    // A prompt makes this a real greedy decode from position 0: the first step
    // writes KV row 0 and attends over exactly [0,1), so nothing is read that
    // was not written. WITHOUT one, decode starts mid-context over KV rows
    // nobody wrote — which samples the same id every step and looks like a
    // working decoder. That is why the two modes are distinguished loudly.
    if let Some(p) = &prompt {
        let ids: Vec<u32> = p
            .split(',')
            .map(|s| s.trim().parse::<u32>())
            .collect::<std::result::Result<_, _>>()?;
        if ids.is_empty() {
            return Err("--prompt is empty".into());
        }
        // The FULL vocab row, the same surface `amd_bench_tp` dumps and for the same
        // reason: a greedy id alone cannot tell a 1e-3 wobble on a near-tie from a
        // real arithmetic difference. Single-GPU had no dump at all, so a tp=1 run
        // could not be compared to a tp=8 one as a VECTOR — which is the only way to
        // ask whether TP's own geometry (K3's 12 local KDA heads at BV=8, against
        // the 96-head BV=16 shape every block gate validates) changed the answer.
        let dump = |e: &AmdEngine, tag: &str| -> Result<(), Box<dyn std::error::Error>> {
            // PLOW_DUMP_ACT, same contract as the TP closure below. It used to exist only
            // there, so every single-GPU model on this box — Gemma-4 among them — silently
            // dumped nothing and the caller saw an empty range report rather than an error.
            if let Some(spec) = plowrt::config::RuntimeConfig::get().amd.dump_act.as_ref() {
                for one in spec.split(',').filter(|s| !s.is_empty()) {
                    if let Some((name, rest)) = one.split_once(':') {
                        let (path, limit) = dump_act_path(rest);
                        let n = e
                            .tensor_bytes(name)
                            .ok_or_else(|| format!("PLOW_DUMP_ACT: no tensor {name}"))?
                            as usize;
                        let mut buf = vec![0u8; limit.map_or(n, |l| l.min(n))];
                        e.read_tensor(name, &mut buf)?;
                        std::fs::write(format!("{path}.{tag}.bin"), &buf)?;
                    }
                }
            }
            let Some(dir) = &dump_logits else {
                return Ok(());
            };
            std::fs::create_dir_all(dir)?;
            let n = e.tensor_bytes("act.logits").ok_or("no act.logits")? as usize;
            let mut buf = vec![0u8; n];
            e.read_tensor("act.logits", &mut buf)?;
            std::fs::write(dir.join(format!("logits_{tag}.bin")), &buf)?;
            Ok(())
        };

        // A multi-token prompt goes through PREFILL, which populates the KV for
        // [0, n) and leaves the first sampled token in in.ids. A single token
        // needs none: decode at position 0 writes KV row 0 and attends over
        // exactly [0,1), so nothing is read that was not written.
        let (first, mut pos) = if ids.len() > 1 {
            let t0 = std::time::Instant::now();
            // A DECODE-ONLY packet has no bucket ladder to chunk a prompt over, and
            // `plan_chunks` refuses one rather than guessing. `amd_bench_tp` has
            // walked the prompt through the decode program a token at a time since
            // GLM-5.2 (whose `glm_emit_full` emits exactly one program); the
            // single-GPU path did not, so `K3_PREFILL=0` — the arm K3 did its whole
            // bring-up on — simply could not run on one GPU. It is a real forward
            // pass: step `p` writes KV row `p` and attends over `[0, p+1)`.
            let tok = if !eng.has_prefill() {
                let mut last = 0;
                for (p, id) in ids.iter().enumerate() {
                    eng.seed_ids(&[*id])?;
                    last = eng.decode_step(p as u32, p as u32 + 1)?;
                }
                last
            } else {
                eng.prefill(&ids)?
            };
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            dump(&eng, "prefill")?;
            println!(
                "\n{timing}prefill: {} tokens in {ms:.1} ms ({:.0} tok/s) -> {tok}",
                ids.len(),
                ids.len() as f64 / (ms / 1e3)
            );
            // Before any decode step runs. The trace buffer is indexed per
            // (workgroup, packet), so every dispatch overwrites the same slots and only
            // the LAST program to run survives -- take the prefill picture here or it is
            // overwritten by a 542-packet GEMV decode and reads as if prefill never ran.
            trace_dump_1(&eng, ".prefill")?;
            (tok, ids.len() as u32)
        } else {
            eng.seed_ids(&ids)?;
            (u32::MAX, 0)
        };

        println!("greedy decode:");
        let mut out = Vec::new();
        if first != u32::MAX {
            out.push(first);
        }
        let mut timed = std::time::Duration::ZERO;
        for s in 0..steps {
            // in.ids is NOT re-seeded: the device wrote the previous step's
            // sampled token there itself, which is what this step embeds.
            let t0 = std::time::Instant::now();
            out.push(eng.decode_step(pos, pos + 1)?);
            if s > 0 {
                timed += t0.elapsed();
            }
            dump(&eng, &format!("{s:03}"))?;
            pos += 1;
        }
        println!("  {out:?}");
        if steps > 1 {
            let timed_steps = steps - 1;
            let ms = timed.as_secs_f64() * 1e3 / timed_steps as f64;
            println!(
                "  {timing}{timed_steps} timed decode steps (+1 discarded warmup): {ms:.3} ms/token ({:.1} tok/s)",
                1e3 / ms
            );
        } else {
            println!("  1 diagnostic decode step; no timing reported (warmup only)");
        }
        if !eng.weights_bound() {
            println!("  (weights unbound — these ids are noise)");
        }
        trace_dump_1(&eng, "")?;
        return Ok(());
    }

    // One untimed step first. The first dispatch of a code object pays its
    // instruction-cache cold miss and any lazy driver work, and folding that
    // into a mean over 32 steps would move it by a whole millisecond.
    let tok = eng.decode_step(ctx, ctx + 1)?;
    println!("\nwarmup step ok (device sampled id {tok}) — the schedule runs");

    let t0 = std::time::Instant::now();
    let mut last = tok;
    for i in 0..steps {
        // §DSTEP: the single-GPU decode path had no `token()` call at all, so
        // `PLOW_DSTEP_LOG=1` produced NOTHING for the one arm that runs on this
        // box. Same shape as the TP mux tick: stamp the whole step, and let the
        // phases inside `decode_step` account for it.
        let t = plowrt::obs::dstep::on().then(std::time::Instant::now);
        last = eng.decode_step(ctx + 1 + i, ctx + 2 + i)?;
        if !synthetic_probe {
            if let Some(t) = t {
                plowrt::obs::dstep::token(t.elapsed().as_nanos() as u64);
            }
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3 / steps as f64;
    println!(
        "\n{timing}{steps} decode steps at ctx={ctx}: {ms:.3} ms/token ({:.1} tok/s), last id {last}",
        1e3 / ms
    );
    println!(
        "  {timing}dispatch accounting: {} launches, enqueue {:.1} us, drain {:.1} us",
        eng.seg_launches, eng.seg_enq_us, eng.seg_drain_us
    );
    if eng.weights_bound() {
        println!(
            "\nWeights ARE bound, but this ran from ctx={ctx} with no prefill, so the \n\
             KV it attended over was never written. The TIMING is representative; \n\
             the ids are not. Pass --prompt for a real greedy decode from 0."
        );
    } else {
        println!(
            "\nWEIGHTS ARE NOT BOUND — the token ids are meaningless. This is a \n\
             SYNTHETIC DIAGNOSTIC, not a performance result."
        );
    }
    // The THIRD exit of this function, and the one a decode-only run takes. Patching only the
    // two `--prompt` exits left `PLOW_TRACE_RAW` silent for exactly the run that produces a
    // CLEAN decode trace -- a `--prompt` run overwrites only the first 542 of the buffer's 718
    // packet slots, so the leftover prefill records poison the decode report (they read as a
    // negative span and 200,000 us stragglers).
    trace_dump_1(&eng, "")?;
    Ok(())
}

/// Bring up a TP group and time decode steps across every rank.
///
/// The oracle is `runtime/tests/tp_decode.c --tp N`: every rank must emit an
/// IDENTICAL token stream. That is not a sanity check bolted on the side, it is
/// the acceptance test — a rank whose collective silently timed out still
/// samples fluent-looking ids from its own shard, so agreement is the only thing
/// that distinguishes a working all-reduce from a plausible wrong one. It is
/// therefore asserted on every step rather than at the end.
/// `PLOW_DUMP_ACT` entry tail `path[:bytes]`: a trailing `:bytes` dumps only the tensor's leading
/// bytes -- e.g. the KV rows a prompt wrote, where the rest of a demand-mapped ring may be unmapped.
fn dump_act_path(rest: &str) -> (&str, Option<usize>) {
    match rest.rsplit_once(':') {
        Some((path, n)) if !path.is_empty() && n.parse::<usize>().is_ok() => (path, n.parse().ok()),
        _ => (rest, None),
    }
}

fn batched_prompt_ids(prompt: &str) -> Result<Vec<Vec<u32>>, Box<dyn std::error::Error>> {
    let text = match prompt.strip_prefix('@') {
        Some(path) => std::fs::read_to_string(path)?,
        None => prompt.to_owned(),
    };
    Ok(text
        .split(';')
        .map(|one| one.split(',').map(|s| s.trim().parse::<u32>()).collect())
        .collect::<Result<_, _>>()?)
}

/// Write the packet trace, if `PLOW_TRACE_RAW` asked for one.
///
/// A FUNCTION rather than three copies of the same `if let`, because every copy so far has been on
/// a path some other exit bypassed. `--batched` returned before one; `--prompt` returned before the
/// other. So the instrument was unavailable in exactly the two places the interesting questions
/// live — batch > 1, and PREFILL — and both times it failed by producing NOTHING rather than by
/// complaining. Call this before every exit of a bench that ran packets.
/// The single-GPU twin of [`trace_dump`].
///
/// `amd-bench` routes `--tp 1` to `amd_bench`, which had NO trace call on ANY exit -- so
/// `PLOW_TRACE_RAW` silently produced nothing for every single-GPU run, which is most of them.
/// That is precisely the failure mode [`trace_dump`]'s own comment was written about: the
/// instrument was unavailable exactly where the questions are, and it failed by writing no file
/// rather than by complaining.
#[cfg(feature = "hsa")]
fn trace_dump_1(
    eng: &plowrt::exec::amd::AmdEngine,
    suffix: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(p) = plowrt::config::RuntimeConfig::get().amd.trace_raw.as_ref() {
        let mut p = PathBuf::from(p).into_os_string();
        p.push(suffix);
        let p = PathBuf::from(p);
        eng.trace_write(&p)?;
        println!("packet trace -> {}", p.display());
    }
    Ok(())
}

#[cfg(feature = "hsa")]
fn trace_dump(g: &plowrt::exec::amd_tp::AmdTpGroup) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(p) = plowrt::config::RuntimeConfig::get().amd.trace_raw.as_ref() {
        let all = plowrt::config::RuntimeConfig::get().amd.trace_allranks;
        for rank in 0..if all { g.n_gpu() } else { 1 } {
            let mut out = PathBuf::from(p).into_os_string();
            if all {
                out.push(format!(".rk{rank}"));
            }
            let out = PathBuf::from(out);
            g.rank(rank).trace_write(&out)?;
            println!("packet trace -> {}", out.display());
        }
    }
    Ok(())
}

#[cfg(feature = "hsa")]
fn amd_bench_tp(
    blob: PathBuf,
    hsaco: PathBuf,
    checkpoint: Option<PathBuf>,
    synthetic_probe: bool,
    prompt: Option<String>,
    steps: u32,
    ctx: u32,
    ctx_pad: String,
    batch_sweep: Option<String>,
    tp: u32,
    batched: bool,
    active_batch: Option<u32>,
    dump_logits: Option<PathBuf>,
    teacher: Option<String>,
    prefill_sweep: Option<String>,
    prefill_reps: u32,
) -> Result<(), Box<dyn std::error::Error>> {
    use plowrt::exec::amd_tp::AmdTpGroup;

    if synthetic_probe {
        eprintln!("SYNTHETIC DIAGNOSTIC: weights are unbound; output is not a performance result");
    }
    let timing = synthetic_timing_prefix(synthetic_probe);
    let mut backends = Vec::with_capacity(tp as usize);
    for d in 0..tp {
        backends.push(Arc::new(plowrt::device::hsa::HsaBackend::new(d as u8)?));
    }
    let t0 = std::time::Instant::now();
    let mut g = AmdTpGroup::load(backends, &blob, &hsaco, checkpoint.as_deref())?;
    // This binary is the TP CORRECTNESS ORACLE: its claim is that every rank
    // emitted an IDENTICAL stream, and a sampled check cannot support that
    let agree_cfg = plowrt::config::RuntimeConfig::get().amd.tp_agree_every;
    if agree_cfg > 1 {
        g.audit_cadence(agree_cfg);
    } else {
        g.audit_cadence(1);
    }
    println!(
        "{timing}loaded in {:.1} s: TP={} ranks, max_ctx={}",
        t0.elapsed().as_secs_f64(),
        g.n_gpu(),
        g.max_ctx()
    );

    // `act.logits` is a real device tensor — the lm_head GEMM writes it and the
    // device argmax reads it — so it survives the launch and rank 0 holds the
    // FULL vocab row (lm_head is replicated, every rank argmaxes the same id).
    // Dumping it is what makes prefill-vs-decode comparable as a VECTOR: the
    // greedy id alone cannot distinguish a 1e-3 wobble on a near-tie from a
    // real arithmetic difference, and the whole prefill question is which of
    // those a token flip is.
    let dump = |g: &AmdTpGroup, tag: &str| -> Result<(), Box<dyn std::error::Error>> {
        // PLOW_DUMP_ACT="name:path[,name:path...]" — download rank 0's copy of any act
        // tensor after the prefill/step this closure runs for. A measurement instrument
        // (e.g. the DSA union-coverage analysis reads `act.iumask`), not a serving path;
        // dumped once per tag, later tags overwrite-with-suffix like the logits do.
        if let Some(spec) = plowrt::config::RuntimeConfig::get().amd.dump_act.as_ref() {
            for one in spec.split(',').filter(|s| !s.is_empty()) {
                if let Some((name, rest)) = one.split_once(':') {
                    let (path, limit) = dump_act_path(rest);
                    let n = g
                        .rank(0)
                        .tensor_bytes(name)
                        .ok_or_else(|| format!("PLOW_DUMP_ACT: no tensor {name}"))?
                        as usize;
                    // PLOW_TRACE_ALLRANKS: every rank's copy, as `<path>.rk<r>.<tag>.bin`.
                    let all = plowrt::config::RuntimeConfig::get().amd.trace_allranks;
                    for rank in 0..if all { g.n_gpu() } else { 1 } {
                        let mut buf = vec![0u8; limit.map_or(n, |l| l.min(n))];
                        g.rank(rank).read_tensor(name, &mut buf)?;
                        let rk = if all {
                            format!(".rk{rank}")
                        } else {
                            String::new()
                        };
                        std::fs::write(format!("{path}{rk}.{tag}.bin"), &buf)?;
                    }
                }
            }
        }
        let Some(dir) = &dump_logits else {
            return Ok(());
        };
        std::fs::create_dir_all(dir)?;
        let n = g
            .rank(0)
            .tensor_bytes("act.logits")
            .ok_or("no act.logits")? as usize;
        let mut buf = vec![0u8; n];
        g.rank(0).read_tensor("act.logits", &mut buf)?;
        std::fs::write(dir.join(format!("logits_{tag}.bin")), &buf)?;
        Ok(())
    };

    // TIER-2 PREFILL SWEEP. One load, every context, median of N — see the flag's own
    // documentation for why the `--prompt` path cannot serve this role. Terminal: it
    // returns rather than falling through to the decode ladder, because a sweep run has
    // no single position to decode from.
    if let Some(spec) = prefill_sweep.as_deref() {
        let lens: Vec<u32> = spec
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse::<u32>())
            .collect::<std::result::Result<_, _>>()?;
        if lens.is_empty() {
            return Err("--prefill-sweep parsed to no lengths".into());
        }
        if lens.contains(&0) {
            return Err("--prefill-sweep contains a zero-length prompt".into());
        }
        println!(
            "\n{timing}prefill sweep: {} rep(s) + 1 discarded warm-up per length, max_ctx={}",
            prefill_reps,
            g.max_ctx()
        );
        for t in lens {
            if t as usize > g.max_ctx() {
                println!("  T={t:<6} SKIP (> max_ctx {})", g.max_ctx());
                continue;
            }
            // The ids are meaningless by construction (weights are unbound unless a
            // checkpoint was passed); only the ROW COUNT reaches the schedule.
            let ids: Vec<u32> = (0..t).map(|i| 100 + (i % 1000)).collect();
            let mut ms: Vec<f64> = Vec::with_capacity(prefill_reps as usize);
            for r in 0..=prefill_reps {
                let t0 = std::time::Instant::now();
                let _ = AmdTpGroup::agree(&g.prefill(&ids)?)?;
                if r > 0 {
                    ms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = ms[ms.len() / 2];
            let spread = if med > 0.0 {
                100.0 * (ms[ms.len() - 1] - ms[0]) / med
            } else {
                0.0
            };
            let reps: Vec<String> = ms.iter().map(|v| format!("{v:.3}")).collect();
            println!(
                "  {timing}PFSWEEP T={t} median_ms={med:.3} spread_pct={spread:.2} reps=[{}]",
                reps.join(",")
            );
        }
        trace_dump(&g)?;
        return Ok(());
    }

    // BATCHED TP — the arm `scripts/k3_batch_gate.sh` drives. K3 is TP8-only, so without this
    // the gate has nothing to run against and the two refusals could never be retired on
    // evidence.
    //
    // Its output format is load-bearing: one `  [id, id, ...]` line PER SLOT, which is exactly
    // the shape the scalar arm below prints for its single stream. The gate compares slot `s` of
    // a batched run against a solo B=1 run of the same prompt, so the two must be printed
    // identically or the comparison is between a chain and a formatting difference.
    if batched {
        let b = g.rank(0).batch();
        let list = |v: &str| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
            v.split(',').map(|x| Ok(x.trim().parse::<u32>()?)).collect()
        };
        let pads = list(&ctx_pad)?;
        let sweep = batch_sweep.as_deref().map(list).transpose()?;
        let active = match &sweep {
            Some(bs) => bs.iter().copied().max().unwrap_or(1) as usize,
            None => active_batch.map(|n| n as usize).unwrap_or(b),
        };
        if active > b {
            return Err(format!("--active-batch {active} exceeds packet batch {b}").into());
        }
        let dp = g.rank(0).decode_prog_for(active);
        if g.rank(0).prog_t(dp) as usize != active {
            return Err(format!("--active-batch {active} has no exact decode rung").into());
        }
        let prompts: Vec<Vec<u32>> = match &prompt {
            None => Vec::new(),
            Some(p) => batched_prompt_ids(p)?,
        };
        if prompts.is_empty() && !synthetic_probe {
            return Err(
                "--batched on TP needs --prompt: without one every slot decodes over KV \
                        nobody wrote, and agreement between slots is then a statement about VRAM \
                        history rather than about batching"
                    .into(),
            );
        }
        println!(
            "\nbatched TP decode: {active} active of {b} slots per dispatch, {} ranks",
            g.n_gpu()
        );

        let mut pos_v: Vec<u32> = vec![ctx; b];
        let mut feed: Vec<u32> = vec![0; b];
        for s in 0..active {
            if !prompts.is_empty() {
                let ids = &prompts[s % prompts.len()];
                // Prefill is single-sequence on every rank; `prefill_slot` rebases the whole group's
                // KV pointer tables onto slot `s` for the duration and restores them after, so each
                // slot's cache is genuinely populated by this run.
                let tok = AmdTpGroup::agree(&g.prefill_slot(s, ids)?)?;
                println!("  slot {s}: prefill {} tokens -> sampled {tok}", ids.len());
                pos_v[s] = ids.len() as u32 + if sweep.is_some() { 0 } else { pads[0] };
                feed[s] = tok;
            }
        }

        // Native indexer admission requires an explicit mask even when every row participates.
        g.upload_parked(&vec![0; b])?;
        if let Some(bs) = &sweep {
            for &pad in &pads {
                for &nb in bs {
                    let nb = nb as usize;
                    let dp = g.rank(0).decode_prog_for(nb);
                    let mut pv: Vec<u32> = pos_v.iter().map(|p| p + pad).collect();
                    let mut fd = feed.clone();
                    let mut timed = std::time::Duration::ZERO;
                    let mut last = Vec::new();
                    for step in 0..steps {
                        g.seed_ids(&fd)?;
                        let kv: Vec<u32> = pv.iter().map(|x| x + 1).collect();
                        let t = std::time::Instant::now();
                        let out = g.decode_step_batched_at(&pv, &kv, dp)?;
                        if step > 0 {
                            timed += t.elapsed();
                        }
                        for s in 0..nb {
                            fd[s] = out[s];
                            pv[s] += 1;
                        }
                        last = out[..nb.min(4)].to_vec();
                    }
                    let ms = timed.as_secs_f64() * 1e3 / (steps.max(2) - 1) as f64;
                    println!(
                        "SWEEP B={nb} rung={} ctx0={} pad={pad} {ms:.3} ms/step last={last:?}",
                        g.rank(0).prog_t(dp),
                        pos_v[0] + pad
                    );
                }
            }
            trace_dump(&g)?;
            return Ok(());
        }
        let mut chains: Vec<Vec<u32>> = vec![Vec::new(); active];
        let mut timed = std::time::Duration::ZERO;
        for step in 0..steps {
            // SEED EVERY ROW EXPLICITLY. Prefill is single-sequence and writes `in.ids[0]` only,
            // so rows 1.. still hold whatever the last prefill left there; and after a step the
            // device has written all B rows itself, but re-seeding from the host chain keeps the
            // fed id and the recorded chain provably the same value.
            let tok = plowrt::obs::dstep::begin_token();
            plowrt::obs::dstep::timed(&plowrt::obs::dstep::SEED, || g.seed_ids(&feed))?;
            let kv: Vec<u32> = pos_v.iter().map(|x| x + 1).collect();
            let t = std::time::Instant::now();
            let out = g.decode_step_batched_at(&pos_v, &kv, dp)?;
            if step > 0 {
                timed += t.elapsed();
            }
            plowrt::obs::dstep::finish_token(tok);
            dump(&g, &format!("b{:03}", chains[0].len()))?;
            for s in 0..active {
                chains[s].push(out[s]);
                feed[s] = out[s];
                pos_v[s] += 1;
            }
        }
        for c in &chains {
            println!("  {c:?}");
        }
        if steps > 1 {
            let timed_steps = steps - 1;
            let ms = timed.as_secs_f64() * 1e3 / timed_steps as f64;
            println!(
                "  {timing}{timed_steps} timed batched steps (+1 discarded warmup): {ms:.3} ms/step, {:.1} tok/s AGGREGATE over {active} \
                 sequences ({:.1} tok/s per stream), all {} ranks token-identical",
                active as f64 * 1e3 / ms,
                1e3 / ms,
                g.n_gpu()
            );
        } else {
            println!("  1 diagnostic batched step; no timing reported (warmup only)");
        }
        trace_dump(&g)?;
        return Ok(());
    }

    // A prompt makes this a real greedy decode from position 0. Without one,
    // decode starts mid-context over KV rows nobody wrote — the timing is
    // representative and the ids are not.
    let mut pos = ctx;
    if let Some(p) = &prompt {
        // `@path`: the ids from a file, for prompts longer than one argv string allows.
        let p = match p.strip_prefix('@') {
            Some(path) => std::fs::read_to_string(path)?,
            None => p.clone(),
        };
        let ids: Vec<u32> = p
            .split(',')
            .map(|s| s.trim().parse::<u32>())
            .collect::<std::result::Result<_, _>>()?;
        if ids.is_empty() {
            return Err("--prompt is empty".into());
        }
        if ids.len() > 1 {
            let t = std::time::Instant::now();
            // A DECODE-ONLY packet has no bucket ladder to chunk a prompt over —
            // GLM-5.2's `glm_emit_full` emits exactly one program, because the
            // grouped block-fp8 MoE prefill kernels the emitter would need do not
            // exist (`crates/devgen/src/mla.rs`). Walking the prompt through the
            // decode program one token at a time is what
            // `runtime/tests/glm52_decode.c` does, and it is a real forward pass:
            // step `p` writes KV row `p` and attends over `[0, p+1)`, so nothing
            // is read that was not written. It is O(prompt) dispatches, hence a
            // fallback and not the default.
            let tok = if !g.rank(0).has_prefill() {
                let mut last = 0;
                for (p, id) in ids.iter().enumerate() {
                    g.seed_ids(&[*id])?;
                    last = AmdTpGroup::agree(&g.decode_step(p as u32, p as u32 + 1)?)?;
                    // Teacher-forced: every prompt position's logits row.
                    if dump_logits.is_some() && p + 1 < ids.len() {
                        dump(&g, &format!("pf{p:05}"))?;
                    }
                }
                last
            } else if let Some(spec) = teacher.as_deref() {
                if dump_logits.is_none() {
                    return Err("--teacher needs --dump-logits".into());
                }
                if spec == "sweep" {
                    for p in 0..ids.len() - 1 {
                        AmdTpGroup::agree(&g.prefill(&ids[..=p])?)?;
                        dump(&g, &format!("pf{p:05}"))?;
                    }
                    AmdTpGroup::agree(&g.prefill(&ids)?)?
                } else {
                    let split: usize = spec.parse()?;
                    if split == 0 || split >= ids.len() {
                        return Err("--teacher N needs 0 < N < prompt length".into());
                    }
                    let mut last = AmdTpGroup::agree(&g.prefill(&ids[..split])?)?;
                    dump(&g, &format!("pf{:05}", split - 1))?;
                    for (p, id) in ids.iter().enumerate().skip(split) {
                        g.seed_ids(&[*id])?;
                        last = AmdTpGroup::agree(&g.decode_step(p as u32, p as u32 + 1)?)?;
                        if p + 1 < ids.len() {
                            dump(&g, &format!("pf{p:05}"))?;
                        }
                    }
                    last
                }
            } else {
                AmdTpGroup::agree(&g.prefill(&ids)?)?
            };
            let ms = t.elapsed().as_secs_f64() * 1e3;
            dump(&g, "prefill")?;
            println!(
                "\n{timing}prefill: {} tokens in {ms:.1} ms ({:.0} tok/s) -> {tok} \
                 (all {} ranks agree)",
                ids.len(),
                ids.len() as f64 / (ms / 1e3),
                g.n_gpu()
            );
            pos = ids.len() as u32;
            // PREFILL TRACE, dumped HERE and not at the end.
            //
            // The trace buffer is indexed per (workgroup, packet), so every dispatch overwrites
            // the same slots and only the LAST program run survives to the file. A run that
            // prefills and then decodes therefore writes a DECODE trace no matter how big the
            // prompt was -- which is why the first prefill trace ever taken turned out to be
            // 2459 packets of GEMV, i.e. the decode program. Prefill has been untraceable.
            //
            // Written to `<PLOW_TRACE_RAW>.prefill` so both survive one run.
            if let Some(t) = plowrt::config::RuntimeConfig::get().amd.trace_raw.as_ref() {
                let all = plowrt::config::RuntimeConfig::get().amd.trace_allranks;
                for rank in 0..if all { g.n_gpu() } else { 1 } {
                    let mut pf = PathBuf::from(t).into_os_string();
                    if all {
                        pf.push(format!(".rk{rank}"));
                    }
                    pf.push(".prefill");
                    let pf = PathBuf::from(pf);
                    g.rank(rank).trace_write(&pf)?;
                    println!("prefill packet trace -> {}", pf.display());
                }
            }
        } else {
            g.seed_ids(&ids)?;
            pos = 0;
        }

        println!("greedy decode:");
        let mut out = Vec::new();
        let mut timed = std::time::Duration::ZERO;
        for s in 0..steps {
            let t_tok = plowrt::obs::dstep::on().then(std::time::Instant::now);
            let t = std::time::Instant::now();
            let ids = g.decode_step(pos, pos + 1)?;
            out.push(plowrt::obs::dstep::timed(
                &plowrt::obs::dstep::AGREE,
                || AmdTpGroup::agree(&ids),
            )?);
            if s > 0 {
                timed += t.elapsed();
            }
            if !synthetic_probe {
                if let Some(t) = t_tok {
                    plowrt::obs::dstep::token(t.elapsed().as_nanos() as u64);
                }
            }
            dump(&g, &format!("{s:03}"))?;
            pos += 1;
        }
        println!("  {out:?}");
        if steps > 1 {
            let timed_steps = steps - 1;
            let ms = timed.as_secs_f64() * 1e3 / timed_steps as f64;
            println!(
                "  {timing}{timed_steps} timed decode steps (+1 discarded warmup): {ms:.3} ms/token ({:.1} tok/s), all {} ranks \
                 token-identical",
                1e3 / ms,
                g.n_gpu()
            );
        } else {
            println!("  1 diagnostic decode step; no timing reported (warmup only)");
        }
        if !g.weights_bound() {
            println!("  (weights unbound — these ids are noise)");
        }
        // This path had NO trace write at all, so `PLOW_TRACE_RAW` produced nothing for any
        // run carrying a `--prompt` — i.e. every run that PREFILLS. Prefill was untraceable.
        trace_dump(&g)?;
        return Ok(());
    }

    // Untimed warmup: the first dispatch of a code object pays its i-cache cold
    // miss, and folding that into a mean over `steps` moves it by a millisecond.
    let warm = g.decode_step(pos, pos + 1)?;
    println!(
        "\nwarmup ok (ranks sampled {warm:?}) — {}",
        match AmdTpGroup::agree(&warm) {
            Ok(t) => format!("all ranks agree on {t}"),
            Err(e) => format!("DISAGREE: {e}"),
        }
    );

    let t = std::time::Instant::now();
    let mut disagreements = 0u32;
    for i in 0..steps {
        // §DSTEP owns the whole step so `TOKEN` is a real total, not a sum of
        // parts. `PLOW_DSTEP_LOG=1` prints the host/GPU split every
        // `PLOW_DSTEP_EVERY` tokens; off, this is one `OnceLock` load.
        let t_tok = plowrt::obs::dstep::on().then(std::time::Instant::now);
        let ids = g.decode_step(ctx + 1 + i, ctx + 2 + i)?;
        if plowrt::obs::dstep::timed(&plowrt::obs::dstep::AGREE, || AmdTpGroup::agree(&ids))
            .is_err()
        {
            disagreements += 1;
        }
        if !synthetic_probe {
            if let Some(t) = t_tok {
                plowrt::obs::dstep::token(t.elapsed().as_nanos() as u64);
            }
        }
    }
    let ms = t.elapsed().as_secs_f64() * 1e3 / steps as f64;
    println!(
        "\n{timing}{steps} decode steps at ctx={ctx}, TP={}: {ms:.3} ms/token ({:.1} tok/s)",
        g.n_gpu(),
        1e3 / ms
    );
    if disagreements == 0 {
        println!("  every step: all {} ranks token-identical", g.n_gpu());
    } else {
        println!(
            "  *** {disagreements}/{steps} steps had ranks DISAGREE — a collective did \
             not run ***"
        );
    }
    if !g.weights_bound() {
        println!(
            "\nWEIGHTS ARE NOT BOUND — the ids are meaningless, so rank agreement is \n\
             NOT evidence the collectives ran (every rank computes the same nothing). \n\
             This is a SYNTHETIC DIAGNOSTIC, not a performance result. Pass \
             --checkpoint for the real token-identity check."
        );
    }
    // PACKET TRACE. Dumped AFTER the timed loop, so the records are a
    // steady-state step's and not the warmup's. Every rank traces (the buffer
    // is allocated per engine off the same env var); rank 0's is the one that
    // gets written, which is the same rank the token-agreement check reads.
    trace_dump(&g)?;
    Ok(())
}

/// Drive a block asset: fill `act.x`, run its prefill program, read `act.x`.
#[cfg(feature = "hsa")]
fn amd_block(
    blob: PathBuf,
    hsaco: PathBuf,
    checkpoint: Option<PathBuf>,
    prompt: Option<String>,
    inspect: String,
    list_tensors: bool,
    dump: Option<PathBuf>,
    dump_segments: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use plowrt::exec::amd::AmdEngine;

    let be = Arc::new(plowrt::device::hsa::HsaBackend::new(0)?);
    let mut eng = AmdEngine::load(Arc::clone(&be), &blob, &hsaco, checkpoint.as_deref())?;
    if list_tensors {
        for n in eng.tensor_names() {
            println!("{n}\t{}", eng.tensor_bytes(n).unwrap_or(0));
        }
        return Ok(());
    }

    // The lm_head's operands BEFORE anything runs: if its weight is a tensor
    // nothing filled, it is zero on device and the logits are zero regardless
    // of how healthy the activation is.
    for p in 0..eng.n_programs() {
        if let Some((idx, op, ops)) = eng.lm_head_operands(p) {
            println!("program {p}: lm_head is inst {idx}, op {op}");
            for (slot, name) in &ops {
                let bytes = eng.tensor_bytes(name).unwrap_or(0);
                let n = (bytes as usize).min(1 << 22);
                let mut buf = vec![0u8; n];
                let nz = match eng.read_tensor(name, &mut buf) {
                    Ok(()) => buf.iter().filter(|&&b| b != 0).count(),
                    Err(_) => 0,
                };
                println!(
                    "  t[{slot}] = {name:<52} {bytes:>12} B  {}",
                    if nz == 0 {
                        "ALL ZERO <-- nothing filled this".to_string()
                    } else {
                        format!("{:.1}% non-zero bytes", 100.0 * nz as f64 / n as f64)
                    }
                );
            }
            if let Some((blocks, i, n_ent, segs)) = eng.lm_head_detail() {
                println!("  blocks={blocks} i={i:?}");
                println!(
                    "  scheduled by {n_ent} stream entries, segments {segs:?}{}",
                    if n_ent == 0 {
                        "  <-- NEVER SCHEDULED: emitted but no stream entry runs it"
                    } else {
                        ""
                    }
                );
            }
            break;
        }
    }

    let ids: Vec<u32> = prompt
        .as_deref()
        .unwrap_or("2,1000,2000,3000")
        .split(',')
        .map(|s| s.trim().parse::<u32>())
        .collect::<std::result::Result<_, _>>()?;
    let tok = if dump_segments {
        amd_block_cmd::dump_prefill_segments(
            &mut eng,
            &ids,
            &inspect,
            dump.as_deref().expect("clap requires --dump"),
        )?
    } else {
        eng.prefill(&ids)?
    };
    println!("prefill {} tokens -> sampled id {tok}", ids.len());

    // ZERO vs WRONG is the whole question and the two are different hunts. A
    // scale-convention or arithmetic bug gives wrong-but-VARIED values; an
    // all-zero tensor is a store that never landed, or a counter gate that let
    // the consumer run before the producer wrote. Walking the chain says which
    // link went quiet.
    println!(
        "\n{:<16} {:>12} {:>10} {:>14}",
        "tensor", "non-zero", "%", "sum|x| (bf16)"
    );
    for name in inspect.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let Some(bytes) = eng.tensor_bytes(name) else {
            println!("{name:<16} {:>12}", "(absent)");
            continue;
        };
        let n = (bytes as usize / 2).min(1 << 22);
        let mut buf = vec![0u8; n * 2];
        eng.read_tensor(name, &mut buf)?;
        let nz = buf.chunks_exact(2).filter(|c| c != &[0u8, 0u8]).count();
        let sum: f64 = buf
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16).abs() as f64)
            .sum();
        println!(
            "{name:<16} {nz:>12} {:>9.1}% {sum:>14.4}",
            100.0 * nz as f64 / n as f64
        );
        if let Some(dir) = &dump {
            std::fs::create_dir_all(dir)?;
            std::fs::write(dir.join(format!("{name}.bin")), &buf)?;
        }
    }
    if let Some(dir) = &dump {
        println!(
            "\nwrote raw tensors to {} — diff two precisions byte-wise",
            dir.display()
        );
    }
    println!(
        "\nALL-ZERO on a tensor means a store that never landed or a gate that let\n\
         the consumer read before the producer wrote — NOT arithmetic, which gives\n\
         wrong-but-varied values. The first zero tensor walking the chain is the\n\
         link to investigate."
    );
    Ok(())
}

/// Enumerate devices and optionally bring up the TP group.
///
/// The first real caller of [`device::select_all`], which had none: plowrt
/// bound device 0 and nothing else. The enumeration is carved into the node's
/// TP replicas, and a backend's position within its replica is its rank.
#[cfg(not(target_os = "linux"))]
fn devices_xfer(_mib: u32, _iters: u32) -> Result<(), Box<dyn std::error::Error>> {
    Err("--xfer-mib: host staging regions are Linux-only".into())
}

#[cfg(target_os = "linux")]
fn devices_xfer(mib: u32, iters: u32) -> Result<(), Box<dyn std::error::Error>> {
    let devs = device::inventory()?;
    println!("devices: {}", devs.len());
    for d in &devs {
        let be = d.handle.backend();
        match be.fingerprint() {
            Some(fp) => println!(
                "  {:<6} isa={} sku={} units={} mem={:.1} GiB driver={}",
                d.id.to_string(),
                fp.isa.arch_flag(),
                fp.sku,
                fp.units,
                fp.mem_bytes as f64 / (1u64 << 30) as f64,
                fp.driver.as_deref().unwrap_or("-"),
            ),
            None => println!("  {:<6} (not in the hwspec registry)", d.id.to_string()),
        }
    }
    let (per_dev, relays) = device::host_region::xfer_check(&devs, (mib as usize) << 20, iters)?;
    println!(
        "concurrent round trips, {mib} MiB x {iters}, one region registered with every driver:"
    );
    for r in &per_dev {
        println!(
            "  {:<6} exact  H2D {:.1} GB/s  D2H {:.1} GB/s",
            r.device, r.h2d_gbs, r.d2h_gbs
        );
    }
    println!("relays (device -> region -> device -> region):");
    for r in &relays {
        println!("  {r}");
    }
    println!("XFER_CHECK PASS");
    Ok(())
}

/// `serve --plan-only`: every device of every vendor against every bundle, without loading.
#[cfg(any(feature = "cuda", feature = "hsa"))]
fn serve_plan_only(
    assets: &[PathBuf],
    slugs: &[Option<String>],
) -> Result<(), Box<dyn std::error::Error>> {
    use plowrt::serve::placement::{plan_table, PlanDevice, PlanModel};
    let inventory = device::inventory()?;
    let devices: Vec<PlanDevice> = inventory
        .iter()
        .map(|d| {
            let fp = d.handle.backend().fingerprint();
            let (name, arch) = d.handle.name_and_arch();
            PlanDevice {
                id: d.id.to_string(),
                vendor: d.id.vendor,
                isa: fp
                    .as_ref()
                    .map(|f| f.isa)
                    .or_else(|| hwspec::isa::IsaLevel::from_arch_flag(&arch)),
                name,
                mem_bytes: fp.map_or(0, |f| f.mem_bytes),
            }
        })
        .collect();
    let registry = Registry::new();
    let mut models = Vec::new();
    for (i, dir) in assets.iter().enumerate() {
        let (slug, refused) = match registry.load(dir, slugs.get(i).cloned().flatten()) {
            Ok(slug) => (slug, None),
            Err(e) => (
                slugs
                    .get(i)
                    .cloned()
                    .flatten()
                    .unwrap_or_else(|| dir.display().to_string()),
                Some(e.to_string()),
            ),
        };
        let gpu = plowrt::asset::ModelBundle::target_gpu(dir).unwrap_or_default();
        let spec = hwspec::registry::lookup(&gpu);
        let ckpt = plowrt::asset::serve::checkpoint_dir(dir);
        let isa = spec.and_then(hwspec::isa::IsaLevel::from_spec);
        // The footprint as the serve plans it: against the first matching CUDA device's VMM
        // (live KV is not resident up front); without one, the device-free plan.
        #[allow(unused_mut)]
        let mut vmm = None;
        #[cfg(feature = "cuda")]
        for (d, pd) in inventory.iter().zip(&devices) {
            if let (device::DeviceHandle::Cuda(b), true) = (&d.handle, pd.isa == isa) {
                vmm = plowrt::memory::vmm::VmmOps::granularity(b.as_ref())
                    .ok()
                    .map(|g| (g, b.compute_capability()));
                break;
            }
        }
        let tp = plowrt::serve::manager::tp_degree(dir);
        // Under the bundle's own config, as the serve plans it.
        let plan = plowrt::config::bundle_config(dir).and_then(|cfg| {
            plowrt::config::scoped(Some(cfg), || {
                plowrt::serve::manager::BlobPlan::from_dir_with_device(dir, vmm, Some(&ckpt))
            })
        });
        let refused = refused
            .or_else(|| tp.as_ref().err().map(|e| format!("packet header: {e}")))
            .or_else(|| plan.as_ref().err().map(|e| format!("memory plan: {e}")));
        models.push(PlanModel {
            slug,
            dir: dir.display().to_string(),
            vendor: spec.map(|s| s.vendor),
            isa,
            gpu,
            tp: tp.unwrap_or(1),
            required: plan
                .ok()
                .map(|p| p.required(p.overhead_bound) + plowrt::serve::manager::RESERVE),
            refused,
        });
    }
    print!("{}", plan_table(&devices, &models));
    Ok(())
}

#[cfg(not(any(feature = "cuda", feature = "hsa")))]
fn serve_plan_only(
    _assets: &[PathBuf],
    _slugs: &[Option<String>],
) -> Result<(), Box<dyn std::error::Error>> {
    Err("--plan-only needs a GPU build (cuda or hsa)".into())
}

fn devices(
    tp: Option<u32>,
    hidden: u32,
    max_tokens: u32,
    layers: u32,
    prefill: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use plowrt::exec::tp::{PeerLayout, TpGroup};

    let all = device::select_all(1);
    println!("visible devices: {}", all.len());
    for (i, be) in all.iter().enumerate() {
        let peer = be.peer();
        println!(
            "  [{i}] class={:?} vendor={:?} executors={} peer={}",
            be.class(),
            be.vendor(),
            be.enumerate().len(),
            match peer {
                Some(p) => format!("yes, maps {} agents", p.peer_agent_count()),
                None => "no".into(),
            }
        );
        // The identity an asset is selected against. Printed here because this
        // is the report an operator pastes when a bundle refuses to load, and
        // because a wrong SKU is otherwise invisible until a much later failure.
        match be.fingerprint() {
            Some(fp) => println!(
                "       isa={} sku={} units={} mem={:.1} GiB lds={} KiB regs={} driver={} tuning={}",
                fp.isa.arch_flag(),
                fp.sku,
                fp.units,
                fp.mem_bytes as f64 / (1u64 << 30) as f64,
                fp.shared_mem_bytes / 1024,
                fp.regs_32bit,
                fp.driver.as_deref().unwrap_or("-"),
                fp.tuning_path(),
            ),
            None => println!(
                "       no fingerprint — this device is not in the hwspec registry, so no \
                 compiled asset can be selected for it"
            ),
        }
    }

    let Some(n) = tp else {
        return Ok(());
    };
    if n as usize > all.len() {
        return Err(format!(
            "--tp {n} but only {} devices are visible{}",
            all.len(),
            visible_mask_hint()
        )
        .into());
    }

    // Every whole replica the node can hold, not just the first: 2 × TP4 on an
    // 8-GPU node is the deployment shape, and the point of bringing both up
    // here is to prove they are independent.
    let n_xctr = PeerLayout::counters_for(layers, prefill);
    let layout = PeerLayout::new(hidden, max_tokens, n_xctr).ok_or_else(|| {
        format!("hidden={hidden} x max_tokens={max_tokens} x 2 B is not 128 B-aligned")
    })?;
    let groups = TpGroup::split_replicas(all, n, layout)?;
    println!(
        "\n{} replica(s) of TP={n}, hidden={hidden}, tokens/dispatch={max_tokens}, \
         {} ({n_xctr} xctr gates over {layers} layers), \
         peer footprint={} B/rank (partials {} B, xctr {} B at +{})",
        groups.len(),
        if prefill {
            "PREFILL two-shot"
        } else {
            "DECODE one-shot"
        },
        layout.bytes(),
        layout.xctr_off(),
        layout.xctr_bytes(),
        layout.xctr_off(),
    );
    for (i, group) in groups.iter().enumerate() {
        println!("  replica {i}:");
        for r in group.ranks() {
            println!(
                "    rank {} dev {} grid={} peer_scratch={:#x} xctr={:#x} table={:#x}",
                r.rank(),
                r.ordinal(),
                r.executors(),
                r.scratch_base(),
                r.xctr(),
                r.peer_scratch_table(),
            );
        }
        group.verify_peer_visibility()?;
        group.zero_xctr()?;
        println!(
            "    {} directed peer pairs byte-exact; all ranks' xctr zeroed \
             (the §6d pre-launch obligation)",
            n * (n - 1)
        );

        // The one piece of per-token HOST work the design has: counter reset.
        // plow's claim is a token costs one dispatch per GPU and nothing else,
        // so this number is the size of the gap between that claim and today's
        // `XctrReset::Host`. Measured, not assumed — 96 all-reduces per token
        // is not a budget that survives an unmeasured host pass.
        const ITERS: u32 = 200;
        let t0 = std::time::Instant::now();
        for _ in 0..ITERS {
            group.zero_xctr()?;
        }
        let sdma = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
        let t0 = std::time::Instant::now();
        for _ in 0..ITERS {
            group.zero_xctr_direct()?;
        }
        let direct = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
        println!(
            "    xctr reset ({} B x {n} ranks): Host(copy engine) {sdma:.1} us/token, \
             HostDirect(BAR stores) {direct:.2} us/token, Program 0 \
             (needs monotonic device counters). For scale, one inline one-shot \
             all-reduce costs 0.302 us (measured), so a 96-collective decode \
             token spends ~29 us in collectives.",
            layout.xctr_bytes()
        );
    }
    println!(
        "\nNOT exercised here: no persistent dispatch — this brings up the peer \n\
         buffers and counters WITHOUT a model, so nothing runs the collective \n\
         packets. To actually run them: plowrt amd-bench --tp N --blob <a packet \n\
         compiled with plowc --num-gpus N>."
    );
    Ok(())
}

/// `plowrt op-audit` — classify a blob's opcodes by row identity.
///
/// The exit status is the verdict: `0` when every program can be executed as one
/// packed token batch, `1` when any opcode is refused. That makes the audit
/// usable as a gate in the enablement of a (family, backend) pair, which is what
/// the plan asks of it — not just as something to read.
#[cfg(feature = "hsa")]
fn knob_routes(
    knob: &str,
    (off, on): (&str, &str),
    base: &plowrt::knob_scope::Packet,
    variant: &plowrt::knob_scope::Packet,
    workload: &plowrt::knob_scope::Workload,
) -> Result<Vec<serde_json::Value>, Box<dyn std::error::Error>> {
    use plowrt::knob_scope as ks;
    let (mut k_off, mut k_on) = (ks::RouteKnobs::default(), ks::RouteKnobs::default());
    if knob.starts_with("rt.") {
        k_off.set(knob, off)?;
        k_on.set(knob, on)?;
    }
    Ok(ks::route_steps(
        &ks::route(base, workload, k_off)?,
        &ks::route(variant, workload, k_on)?,
    ))
}

#[cfg(not(feature = "hsa"))]
fn knob_routes(
    _: &str,
    _: (&str, &str),
    _: &plowrt::knob_scope::Packet,
    _: &plowrt::knob_scope::Packet,
    _: &plowrt::knob_scope::Workload,
) -> Result<Vec<serde_json::Value>, Box<dyn std::error::Error>> {
    Err("the route trace plans the AMD serve: build plowrt with --features hsa".into())
}

fn knob_scope_cmd(
    base: PathBuf,
    variant: PathBuf,
    knob: String,
    values: Option<String>,
    workload: Option<PathBuf>,
    model: Option<String>,
    out: Option<PathBuf>,
    scope_json: Option<PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    use plowrt::knob_scope as ks;
    let (off, on) = match values.as_deref() {
        Some(v) => v.split_once(',').ok_or("--values wants OFF,ON")?,
        None => ("", ""),
    };
    let delta: Vec<String> = if off != on {
        vec![knob.clone()]
    } else {
        Vec::new()
    };
    let a = ks::extract(&base)?;
    let b = if variant == base {
        None
    } else {
        Some(ks::extract(&variant)?)
    };
    let b = b.as_ref().unwrap_or(&a);
    let model = model
        .or_else(|| a.model.clone())
        .ok_or("the packet names no model (build.json knobs.target); pass --model")?;
    let routes = match workload {
        None => Vec::new(),
        Some(w) => {
            let w: ks::Workload = serde_json::from_slice(&std::fs::read(&w)?)?;
            knob_routes(&knob, (off, on), &a, b, &w)?
        }
    };
    let mut payload = ks::payload(
        &model,
        &delta,
        ks::declared_scope(&knob),
        ks::pairs(&a, b)?,
        routes,
    );
    if let Some(p) = scope_json {
        payload["scope"] = serde_json::from_slice(&std::fs::read(p)?)?;
    }
    let cert = lean_verify::checkpoints::scope::check_scope(&payload)?;
    let report = serde_json::json!({
        "knob": knob, "values": [off, on], "base": base, "variant": variant,
        "ok": cert.ok, "notes": cert.notes, "reason": cert.reason,
    });
    let text = serde_json::to_string_pretty(&report)?;
    match out {
        Some(o) => std::fs::write(o, &text)?,
        None => println!("{text}"),
    }
    if cert.ok {
        Ok(())
    } else {
        Err(format!(
            "checkpoint S rejected {knob}: {}",
            cert.reason.unwrap_or_default()
        )
        .into())
    }
}

fn inventory_cmd(assets: &Path, format: &str) -> Result<(), Box<dyn std::error::Error>> {
    use plowrt::asset::devblob::DevBlob;
    let (dir, file) = if assets.is_dir() {
        (Some(assets), assets.join("model.pkt"))
    } else {
        (assets.parent(), assets.to_path_buf())
    };
    let buf = std::fs::read(&file).map_err(|e| format!("read {}: {e}", file.display()))?;
    let magic: Option<&[u8; 8]> = buf.get(..8).and_then(|s| s.try_into().ok());
    if !magic.is_some_and(packet::devbuild::is_blob_magic) {
        return Err(format!("{}: not a PLOWDEV blob", file.display()).into());
    }
    let blob = DevBlob::parse_l2(&buf, true)?;
    let items = plowrt::inventory::inventory(&blob, &buf, dir)?;
    match format {
        "json" => println!("{}", serde_json::to_string_pretty(&items)?),
        "text" => print!("{}", plowrt::inventory::text(&items)),
        other => return Err(format!("--format wants text|json, got `{other}`").into()),
    }
    Ok(())
}

fn op_audit_cmd(
    blob_path: Option<PathBuf>,
    table: bool,
    program: Option<u32>,
    format: String,
) -> Result<(), Box<dyn std::error::Error>> {
    use plowrt::asset::devblob::DevBlob;

    if table {
        let rows = plowrt::opaudit::table();
        match format.as_str() {
            "json" => println!("{}", serde_json::to_string_pretty(&rows)?),
            "text" => print!("{}", plowrt::opaudit::table_text(&rows)),
            other => return Err(format!("--format wants text|json, got `{other}`").into()),
        }
        return Ok(());
    }

    let blob_path = blob_path.ok_or("op-audit wants a blob path, or --table")?;
    // Same convention as `disasm`: a directory means the `model.pkt` in it.
    let p = blob_path.as_path();
    let file = if p.is_dir() {
        p.join("model.pkt")
    } else {
        p.to_path_buf()
    };
    let buf = std::fs::read(&file).map_err(|e| format!("read {}: {e}", file.display()))?;
    let magic: Option<&[u8; 8]> = buf.get(..8).and_then(|s| s.try_into().ok());
    if !magic.is_some_and(packet::devbuild::is_blob_magic) {
        return Err(format!("{}: not a PLOWDEV blob", file.display()).into());
    }
    // Static inspection, so an L2-placed blob must be readable — see `disasm_cmd`.
    let blob = DevBlob::parse_l2(&buf, true)?;
    let rep = plowrt::opaudit::audit(&blob, &file.display().to_string(), program);

    match format.as_str() {
        "json" => println!("{}", serde_json::to_string_pretty(&rep)?),
        "text" => print!("{}", plowrt::opaudit::text(&rep)),
        other => return Err(format!("--format wants text|json, got `{other}`").into()),
    }
    if !rep.packable {
        std::process::exit(1);
    }
    Ok(())
}

/// `plowrt disasm` — read a device blob and render it.
///
/// No device, no features, no driver. The heavy lifting is in
/// `plowrt::disasm`; this is argument handling and output.
fn disasm_cmd(
    blob_path: PathBuf,
    program: Option<u32>,
    range: Option<String>,
    format: String,
    sections: plowrt::disasm::Sections,
) -> Result<(), Box<dyn std::error::Error>> {
    use plowrt::asset::devblob::DevBlob;

    // Same convention as `graphstat`: a directory means the `model.pkt` in it.
    let p = blob_path.as_path();
    let file = if p.is_dir() {
        p.join("model.pkt")
    } else {
        p.to_path_buf()
    };
    let buf = std::fs::read(&file).map_err(|e| format!("read {}: {e}", file.display()))?;

    // Both compiler outputs are called `.pkt`, so the format is decided by the
    // magic rather than by the extension or a flag. A scheduled stream
    // (`--emit packets`) has no programs, tensors or kernargs, so it takes a
    // different renderer entirely — see `plowrt::disasm::sched`.
    let magic: Option<&[u8; 8]> = buf.get(..8).and_then(|s| s.try_into().ok());
    if !magic.is_some_and(packet::devbuild::is_blob_magic) {
        let prog = packet::Program::decode(&buf).map_err(|e| {
            format!(
                "{}: not a PLOWDEV blob, and not a scheduled .pkt either: {e}",
                file.display()
            )
        })?;
        let rep = plowrt::disasm::sched::report(&prog, &file.display().to_string());
        match format.as_str() {
            "json" | "jsonl" => println!("{}", serde_json::to_string_pretty(&rep)?),
            "text" => print!("{}", plowrt::disasm::sched::text(&rep)),
            other => return Err(format!("--format wants text|json|jsonl, got `{other}`").into()),
        }
        return Ok(());
    }

    // `disasm` is STATIC INSPECTION -- no device, no dispatch -- so it must not refuse an
    // L2-placed blob. It did, which is why reading one needed PLOW_L2_PLACE_DISPATCH=1 set.
    let blob = DevBlob::parse_l2(&buf, true)?;

    let range = match range.as_deref() {
        None => None,
        Some(s) => {
            let (lo, hi) = s
                .split_once("..")
                .ok_or_else(|| format!("--range wants `lo..hi`, got `{s}`"))?;
            Some((lo.trim().parse::<usize>()?, hi.trim().parse::<usize>()?))
        }
    };

    let rep = plowrt::disasm::report(&blob, &file.display().to_string(), sections, program, range);

    match format.as_str() {
        "json" => println!("{}", serde_json::to_string_pretty(&rep)?),
        // One PROGRAM per line, not one instruction: a record has to be
        // self-describing to be worth streaming, and a bare instruction is not —
        // it carries no `T`. A GLM prefill program is ~2k instructions, which is
        // a comfortable line for `jq`.
        "jsonl" => {
            for prog in &rep.programs {
                println!("{}", serde_json::to_string(prog)?);
            }
        }
        "text" => print_disasm_text(&blob, &rep, program, range),
        other => return Err(format!("--format wants text|json|jsonl, got `{other}`").into()),
    }
    Ok(())
}

fn print_disasm_text(
    blob: &plowrt::asset::devblob::DevBlob,
    rep: &plowrt::disasm::BlobReport<'_>,
    program: Option<u32>,
    range: Option<(usize, usize)>,
) {
    println!("blob      {}", rep.blob);
    println!(
        "n_cu      {}  target=0x{:08x}  flags=0x{:x}",
        rep.n_cu, rep.target, rep.flags
    );
    println!(
        "programs  {:?}",
        blob.progs.iter().map(|p| p.t).collect::<Vec<_>>()
    );
    if let Some(tp) = &rep.tp {
        println!(
            "tp        n_gpu={} hidden={} slot_bytes={}",
            tp.n_gpu, tp.hidden, tp.slot_bytes
        );
    }

    if let Some(ts) = &rep.tensors {
        println!("\ntensors ({})", ts.len());
        for t in ts {
            println!(
                "  {:>5}  {:<9} {:>14}  {}{}",
                t.handle,
                t.class,
                t.bytes,
                t.name,
                if t.init { "  (init)" } else { "" }
            );
        }
    }

    let names: Vec<&str> = blob.tensors.iter().map(|t| t.name.as_str()).collect();
    for (pr, prog) in rep.programs.iter().zip(
        blob.progs
            .iter()
            .filter(|p| program.is_none_or(|t| p.t == t)),
    ) {
        println!(
            "\n===== program T={}  {} insts, {} counters",
            pr.t, pr.n_inst, pr.n_counter
        );

        if let Some(k) = &pr.kernargs {
            println!("  kernargs ({} B)", k.size_bytes);
            for (name, state) in &k.pointers {
                println!("    {name:<14} {state}");
            }
            for (name, v) in &k.scalars {
                println!("    {name:<14} {v}");
            }
            let d = &k.derived;
            println!(
                "    -> scheduler={} segmented={} n_seg={} l2_placed={} tp={} n_gpu={}",
                d.scheduler, d.segmented, d.n_seg, d.l2_placed, d.tensor_parallel, d.n_gpu
            );
        }

        if let Some(c) = &pr.counters {
            let a = &c.aggregate;
            println!(
                "  counters: {} ({} dead)  edges {} -> {} tr ({} redundant)  \
                 polls {} -> {} ({} removable)  bumps {}/{} live  critical path {}",
                a.counters,
                a.dead,
                a.edges,
                a.edges_tr,
                a.redundant,
                a.polls,
                a.polls_tr,
                a.polls_removable,
                a.bumps_live,
                a.bumps,
                a.critical_path
            );
            println!(
                "  liveness: peak {} concurrent at #{}  p50={} p99={}",
                c.liveness.max_concurrent, c.liveness.at_inst, c.liveness.p50, c.liveness.p99
            );
            for d in c.dead.iter().take(10) {
                println!(
                    "    DEAD counter {} produced by #{} {} — {} wasted bumps",
                    d.id,
                    d.producer
                        .map(|p| p.to_string())
                        .unwrap_or_else(|| "?".into()),
                    d.producer_op.unwrap_or("?"),
                    d.bump_cost
                );
            }
            for e in c.redundant_edges.iter().take(10) {
                println!(
                    "    redundant {} -> {} via {:?}  saves {} polls{}",
                    e.from,
                    e.to,
                    e.via,
                    e.polls_saved,
                    if e.co_placed {
                        "  (co-placed: poll only, no overlap)"
                    } else {
                        ""
                    }
                );
            }
            if c.redundant_edges.len() > 10 {
                println!(
                    "    ... {} more redundant edges",
                    c.redundant_edges.len() - 10
                );
            }
        }

        let (lo, hi) = range.unwrap_or((0, prog.insts.len()));
        let (lo, hi) = (lo.min(prog.insts.len()), hi.min(prog.insts.len()));
        for (k, w) in prog.insts[lo..hi].iter().enumerate() {
            println!(
                "{}",
                plowrt::disasm::text_inst(&packet::disasm::disasm(lo + k, w, &names))
            );
        }
    }
}

fn simulate(
    assets: PathBuf,
    bucket: Option<String>,
    all_buckets: bool,
    math: String,
    log: Option<PathBuf>,
    chrome: Option<PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    use plowrt::asset::{BucketKey, ModelBundle};
    use plowrt::obs::trace::Timeline;
    use plowrt::sim::{MathMode, Simulator};

    let math = match math.as_str() {
        "golden" => MathMode::Golden,
        "dry" | _ => MathMode::DryRun,
    };
    let bundle = ModelBundle::load(&assets)?;

    // Which buckets to simulate.
    let keys: Vec<BucketKey> = if let Some(spec) = bucket {
        let parts: Vec<&str> = spec.split(':').collect();
        if parts.len() != 3 {
            return Err(format!("--bucket must be <phase>:<batch>:<seq>, got '{spec}'").into());
        }
        let k = BucketKey::new(parts[0], parts[1].parse()?, parts[2].parse()?);
        vec![k]
    } else if all_buckets {
        bundle.bucket_keys().collect()
    } else {
        // Default: the first bucket.
        bundle.bucket_keys().take(1).collect()
    };
    if keys.is_empty() {
        return Err("no buckets to simulate".into());
    }

    // Per-packet log destination.
    let mut log_out: Box<dyn std::io::Write> = match &log {
        Some(p) => Box::new(std::io::BufWriter::new(std::fs::File::create(p)?)),
        None => Box::new(std::io::stdout()),
    };

    let sim = Simulator::new(math);
    let mut combined = Timeline::new();
    let mut any_incomplete = false;

    for key in keys {
        let b = bundle
            .bucket(key)
            .ok_or_else(|| format!("bucket {key:?} not found"))?;
        let mut report = sim.run(&b.program);
        report.compiler_makespan = Some(b.makespan);
        report.compiler_ideal = Some(b.ideal_makespan);

        writeln!(
            log_out,
            "=== bucket {:?} b{} s{} ({} packets) ===",
            key.phase, key.batch, key.seq, report.stats.total
        )?;
        for e in &report.events {
            writeln!(log_out, "{}", e.log_line())?;
        }
        writeln!(log_out, "{}", report.summary())?;

        if chrome.is_some() {
            for span in report.timeline().spans() {
                combined.push(*span);
            }
        }
        any_incomplete |= !report.stats.completed;
    }
    log_out.flush()?;

    if let Some(path) = chrome {
        std::fs::write(&path, combined.to_chrome_json())?;
        eprintln!(
            "wrote Chrome trace ({} spans) to {}",
            combined.len(),
            path.display()
        );
    }

    if any_incomplete {
        return Err("one or more buckets did not complete (deadlock) — see report".into());
    }
    Ok(())
}

/// Device groups both vendor paths plan before anything is installed (docs/arch/30 §2).
#[cfg(any(feature = "cuda", feature = "hsa"))]
#[derive(Default)]
struct PendingGroups {
    managers: Vec<Arc<plowrt::serve::manager::ModelManager>>,
    /// Per group: instances sharing it (`None` = every registered model), and whether it is CUDA.
    turns: Vec<(Option<usize>, bool)>,
    dp: Option<plowrt::serve::dp::DpRouter>,
    /// Models with a bundle for each vendor (docs/arch/30 §4): model -> (CUDA ranks `0..k`, ranks).
    mix: std::collections::HashMap<String, (usize, usize)>,
    /// Their CUDA ranks `(ordinal, group, metrics, cpus)`, joined with the AMD ones in one set.
    mix_ranks: std::collections::HashMap<String, Vec<MixRank>>,
}

#[cfg(any(feature = "cuda", feature = "hsa"))]
type MixRank = (u32, usize, Arc<plowrt::obs::Metrics>, Vec<usize>);

/// Whether `dir` holds a compiled model for one of the slot engines.
fn slot_packet(dir: &std::path::Path) -> plowrt::Result<bool> {
    #[cfg(feature = "cpu")]
    return Ok(plowrt::serve::portable::find_packet(dir)?.is_some());
    #[cfg(not(feature = "cpu"))]
    {
        let _ = dir;
        Ok(false)
    }
}

async fn bringup_runtime(
    assets: Vec<PathBuf>,
    asset_slugs: Vec<Option<String>>,
    executors: u32,
    trace: bool,
    mux_cfg: MuxConfig,
    served_model_name: Vec<String>,
) -> Result<Arc<AppState>, Box<dyn std::error::Error>> {
    // One binary, CPU or GPU: the vendor drivers are `dlopen`ed, so this probes
    // CUDA then HSA (AMD) and falls back to the CPU reference backend when neither
    // loads. Assets stay servable either way — every one of them is compiled for
    // a GPU spec, and the CPU backend interprets that same program.
    //
    // The CUDA probe keeps a TYPED handle: the sm_120 engine needs the
    // backend's cooperative-launch surface, which `dyn Backend` erases.
    // Probe the FIRST REQUESTED device, not device 0. Opening 0 unconditionally
    // retained a primary context on a GPU `--devices 1` explicitly excluded —
    // and, worse, left it in the backend list so placement handed it the first
    // model. The device this opens is a device we intend to use.
    #[cfg(feature = "cuda")]
    let cuda_probe: u8 = RuntimeConfig::get()
        .cuda_devices()
        .first()
        .copied()
        .unwrap_or(0)
        .min(u32::from(u8::MAX)) as u8;
    #[cfg(feature = "cuda")]
    let cuda: Option<Arc<device::cuda::CudaBackend>> = if RuntimeConfig::get().cuda_closed() {
        None
    } else {
        match device::cuda::CudaBackend::new(cuda_probe) {
            Ok(b) => Some(Arc::new(b)),
            // A device the operator NAMED must not degrade to a CPU fallback:
            // that answers requests with reference-interpreter output at
            // fictional speed, which is the failure mode this file already
            // refuses elsewhere.
            Err(e) if !RuntimeConfig::get().cuda_devices().is_empty() => {
                return Err(format!(
                    "--devices names device nv:{cuda_probe}, which will not open: {e}"
                )
                .into())
            }
            Err(e) => {
                tracing::warn!(%e, "no CUDA backend");
                None
            }
        }
    };
    #[cfg(feature = "cuda")]
    let backend: Arc<dyn Backend> = match &cuda {
        Some(c) => Arc::clone(c) as Arc<dyn Backend>,
        None => device::select_with(
            executors,
            !RuntimeConfig::get().cuda_closed(),
            RuntimeConfig::get()
                .amd_devices()
                .first()
                .map_or(0, |&o| u8::try_from(o).unwrap_or(u8::MAX)),
        ),
    };
    #[cfg(not(feature = "cuda"))]
    let backend: Arc<dyn Backend> = device::select_with(
        executors,
        false,
        RuntimeConfig::get()
            .amd_devices()
            .first()
            .map_or(0, |&o| u8::try_from(o).unwrap_or(u8::MAX)),
    );
    let vendor = backend.vendor();
    // Mixed-vendor node: CUDA serves the NVIDIA bundles and HSA, opened beside it, the AMD ones
    // (docs/arch/30). Opened only when some asset targets AMD, so an NVIDIA-only serve on a
    // mixed node never initialises the second driver.
    #[cfg(feature = "hsa")]
    let mixed_hsa: Option<Arc<device::hsa::HsaBackend>> = if vendor == Some(hwspec::Vendor::Nvidia)
        && !RuntimeConfig::get().amd_closed()
        && assets
            .iter()
            .any(|d| plowrt::asset::target_vendor(d) == Some(hwspec::Vendor::Amd))
    {
        let first = RuntimeConfig::get()
            .amd_devices()
            .first()
            .copied()
            .unwrap_or(0);
        let b =
            device::hsa::HsaBackend::new(u8::try_from(first).unwrap_or(u8::MAX)).map_err(|e| {
                format!("an asset targets AMD, but HSA device amd:{first} will not open: {e}")
            })?;
        tracing::info!(device = %b.device_name(), "HSA opened beside CUDA (mixed-vendor serve)");
        Some(Arc::new(b))
    } else {
        None
    };
    #[cfg(not(feature = "hsa"))]
    let mixed_hsa: Option<()> = None;
    let mixed = mixed_hsa.is_some();
    #[cfg(feature = "hsa")]
    let visible = match &mixed_hsa {
        Some(h) => device::Backend::peer(h.as_ref()).map_or(1, |p| p.peer_agent_count()) as usize,
        None => backend.peer().map_or(1, |p| p.peer_agent_count()) as usize,
    };
    // AMD agents this serve uses: `--devices amd:N…`, else every visible one (validated where
    // the AMD path plans).
    #[cfg(feature = "hsa")]
    let amd_ords: Vec<u32> = match RuntimeConfig::get().amd_devices() {
        named if named.is_empty() => (0..visible as u32).collect(),
        mut named => {
            named.sort_unstable();
            named.dedup();
            named
        }
    };
    // Groups a mixed-vendor DP model may put ranks on, beside the CUDA groups.
    #[cfg(feature = "hsa")]
    let amd_groups = if mixed { amd_ords.len() } else { 0 };
    #[cfg(not(feature = "hsa"))]
    let amd_groups = 0usize;
    let cfg = RuntimeConfig::get();
    // AMD takes `--pin` / `--place` (groups over every visible agent, all models resident);
    // the device subset and the VRAM residency budget stay CUDA's.
    let placed_here = cfg!(feature = "hsa") && vendor == Some(hwspec::Vendor::Amd);
    if vendor != Some(hwspec::Vendor::Nvidia)
        && (!cfg.cuda_devices().is_empty()
            || cfg.nv.vram_budget_mib.is_some()
            || (!placed_here
                && (!cfg.pin.is_empty() || cfg.place != plowrt::serve::placement::Place::Spread)))
    {
        return Err("--devices and VRAM residency management require CUDA (model placement: CUDA or AMD); use ROCR_VISIBLE_DEVICES to restrict AMD devices".into());
    }
    if vendor.is_some() {
        tracing::info!(class = ?backend.class(), vendor = ?vendor, "backend ready — GPU accelerated");
    } else if cfg!(feature = "cpu") {
        tracing::info!("CPU execution selected; native engine enabled for device blobs");
    } else {
        tracing::warn!("╔══════════════════════════════════════════════════════════════════╗");
        tracing::warn!("║  WARNING: No GPU backend available — falling back to CPU!       ║");
        tracing::warn!("║  Inference will be orders of magnitude slower than GPU.         ║");
        tracing::warn!("║  To use CUDA: build with --features cuda and ensure libcuda.so  ║");
        tracing::warn!("║  is reachable (NVIDIA driver installed), or set PLOW_LIBCUDA.   ║");
        tracing::warn!("╚══════════════════════════════════════════════════════════════════╝");
        tracing::info!(class = ?backend.class(), executors, "CPU reference backend active");
    }
    let execset = Arc::new(ExecutorSet::bringup(backend)?);

    let registry = Registry::new();
    // CLI registration order (registry iteration is sorted by slug).
    let mut registered: Vec<String> = Vec::with_capacity(assets.len());
    #[cfg(feature = "cuda")]
    let mut speech_packets = Vec::new();
    #[cfg(feature = "cuda")]
    let mut asr_asset_packets: Vec<(PathBuf, plowrt::config::AsrPacket)> = Vec::new();
    for (i, dir) in assets.iter().enumerate() {
        #[cfg(feature = "cuda")]
        if let Some(speech) = plowrt::tts::detect_packet_dir(dir)? {
            let name = asset_slugs
                .get(i)
                .cloned()
                .flatten()
                .unwrap_or_else(|| speech.name.clone());
            speech_packets.push((name, speech));
            continue;
        }
        #[cfg(feature = "cuda")]
        if let Some(asr) = plowrt::asr::detect_packet_dir(dir)? {
            let name = asset_slugs.get(i).cloned().flatten().unwrap_or(asr.name);
            asr_asset_packets.push((
                dir.clone(),
                plowrt::config::AsrPacket {
                    name,
                    packet: asr.packet,
                    tokenizer: asr.tokenizer,
                    backend: "cuda".into(),
                },
            ));
            continue;
        }
        let slug = registry.load(dir, asset_slugs.get(i).cloned().flatten())?;
        if registered.contains(&slug) {
            // Another vendor's bundle of a registered model (Registry::load checked it answers
            // identically); its target is checked below like any other bundle's.
            tracing::info!(dir = %dir.display(), model = %slug, "variant of a registered model");
        } else {
            registered.push(slug.clone());
        }
        let target = registry
            .bundle_for(&slug, plowrt::asset::target_vendor(dir))?
            .manifest
            .gpu
            .clone();
        let target_vendor = hwspec::registry::lookup(&target).map(|s| s.vendor);
        if target_vendor.is_some()
            && (target_vendor == vendor || (mixed && target_vendor == Some(hwspec::Vendor::Amd)))
        {
            tracing::info!(dir = %dir.display(), %target, "loaded model bundle");
        } else if slot_packet(dir)? && vendor.is_none() {
            tracing::info!(dir = %dir.display(), %target, "loaded model bundle for a slot engine");
        } else {
            // A DEVICE BLOB WITH NO DEVICE IS A REFUSAL, NOT A WARNING.
            //
            // This warned and carried on, and the CPU reference interpreter
            // then served the bundle: its logits are a stand-in, the chat path
            // falls back to a bare `role:\ncontent` flatten, and stops are
            // matched on a newline byte. The result is fluent, fast, wrong, and
            // indistinguishable from a working server unless someone reads the
            // log — which is exactly how a GLM-5.3 serve here came up on the
            // CPU backend and answered correctly at fictional speed.
            //
            // A bundle with NO blob is a genuine CPU-reference asset and still
            // warns, because for that one the CPU path is the intended path.
            let has_blob = plowrt::asset::devblob::DevBlob::find_in_dir(dir)
                .ok()
                .flatten()
                .is_some()
                || dir.join(plow_asset::neuron_packet::BUNDLE_PATH).is_file();
            if has_blob {
                return Err(format!(
                    "{}: this bundle carries a compiled device blob for {target}, but no \
                     matching GPU driver was found. Serving it would fall back to the CPU \
                     reference interpreter, which produces fluent WRONG output at fictional \
                     speed. Refusing to start.",
                    dir.display()
                )
                .into());
            }
            tracing::warn!(
                dir = %dir.display(), %target,
                "loaded model bundle — no matching GPU driver; \
                 running on the CPU reference interpreter (unaccelerated)"
            );
        }
    }

    #[cfg(feature = "cuda")]
    if cuda.is_none()
        && (!asr_asset_packets.is_empty()
            || !speech_packets.is_empty()
            || !RuntimeConfig::get().asr_packets.is_empty())
    {
        return Err("packet ASR and TTS serving require an available CUDA device".into());
    }

    // `--served-model-name`. Registered AFTER every bundle so `ALIAS=SLUG` can
    // name any of them regardless of load order, and so a bare `ALIAS` sees the
    // final model count.
    for spec in &served_model_name {
        let (alias, canonical) = match spec.split_once('=') {
            Some((a, c)) => (a.trim().to_string(), c.trim().to_string()),
            None => {
                let slugs = registry.slugs();
                if slugs.len() != 1 {
                    return Err(format!(
                        "--served-model-name {spec:?}: {} models are registered, so a bare                          alias is ambiguous — write it as ALIAS=SLUG (slugs: {})",
                        slugs.len(),
                        slugs.join(", ")
                    )
                    .into());
                }
                (spec.trim().to_string(), slugs[0].clone())
            }
        };
        registry.add_alias(alias.clone(), &canonical)?;
        tracing::info!(%alias, model = %canonical, "serving model under an extra name");
    }
    tracing::info!(
        models = registry.len(),
        aliases = registry.alias_pairs().len(),
        trace,
        "registry ready"
    );

    let state = Arc::new(AppState::with_trace(registry, execset, trace));

    // Where a control-plane load may take an assets dir from (`admin::startup_models_roots`).
    let store_bundles = plowrt::dist::Store::open_default()
        .ok()
        .map(|st| st.root().join("bundles"));
    let roots = plowrt::serve::admin::startup_models_roots(
        &RuntimeConfig::get().models_root,
        &assets,
        store_bundles,
    );
    state.install_models_roots(roots);

    // GPU-managed models: any bundle whose assets dir carries a PLOWDEV device
    // blob goes under an S1 residency manager, which plans its VRAM footprint
    // from the blob header, loads the subset that fits (co-residency) and
    // switches the rest on demand. Checkpoint dir is `<assets>/checkpoint`
    // (`--rt-checkpoint` / PLOW_CHECKPOINT overrides); the initial loads are
    // the slow part of startup (a 12B checkpoint is ~22 GiB of H2D) and happen
    // before the listeners open. `--vram-budget-mib` caps the planner's view of
    // a card (A/B, tests).
    //
    // PLACEMENT decides which device each model lands on, and it runs entirely
    // on blob headers — nothing is loaded to find out where it goes.
    // `--devices` picks the visible ordinals (default: probe upward until one
    // fails to open), `--place` picks the policy, and one manager is built per
    // group that actually receives a model.
    // The CUDA and AMD paths plan into one list of device groups (CUDA's first), installed once
    // both have planned; CUDA's initial loads run after that install.
    #[cfg(any(feature = "cuda", feature = "hsa"))]
    let mut pending = PendingGroups::default();
    #[cfg(feature = "cuda")]
    let mut cuda_loads: Vec<Arc<plowrt::serve::manager::ModelManager>> = Vec::new();
    // Under a mixed serve, which vendors a slug (or `slug#r` instance) has a bundle for.
    let serves_on = |slug: &str, v: hwspec::Vendor| {
        let model = plowrt::serve::dp::split_key(slug).map_or(slug, |(m, _)| m);
        state.registry.vendors(model).contains(&v)
    };
    let is_amd_slug = |slug: &str| serves_on(slug, hwspec::Vendor::Amd);
    let is_nv_slug = |slug: &str| serves_on(slug, hwspec::Vendor::Nvidia);
    // A name only the other vendor's path serves; an unknown name is never skipped, so a typo in
    // `--pin` / `--dp` is still refused.
    let amd_only = |slug: &str| is_amd_slug(slug) && !is_nv_slug(slug);
    let nv_only = |slug: &str| is_nv_slug(slug) && !is_amd_slug(slug);
    // Served on both vendors: its `--dp` ranks span them, and its pins name the vendor.
    let is_mix = |slug: &str| mixed && is_nv_slug(slug) && is_amd_slug(slug);
    let untagged_mix_pin = |slug: &str, ordinal: u32| -> Box<dyn std::error::Error> {
        format!("--pin {slug}@{ordinal}: {slug} is served on NVIDIA and AMD; name the device as nv:{ordinal} or amd:{ordinal}").into()
    };
    // `--pd`: a DP model's prefill and decode pools, checked against its rank count.
    let pd_specs = plowrt::serve::pd::parse_pd(&RuntimeConfig::get().pd)?;
    #[cfg(target_os = "linux")]
    let mut pd_drivers: Vec<Arc<dyn plowrt::device::host_region::HostStaging>> = Vec::new();
    let pd_of = |model: &str, n: usize| -> Result<Option<plowrt::serve::pd::PdSpec>, String> {
        match pd_specs.iter().find(|(m, _)| m == model) {
            None => Ok(None),
            Some((_, p)) if u64::from(p.prefill | p.decode) >> n != 0 => {
                Err(format!("--pd {model}: names a rank past its {n} DP ranks"))
            }
            Some((_, p)) => Ok(Some(*p)),
        }
    };
    // Each vendor path uses its half of these.
    let _ = (
        &amd_only,
        &nv_only,
        &is_mix,
        &untagged_mix_pin,
        amd_groups,
        &pd_of,
    );
    #[cfg(feature = "cuda")]
    let mut managed_slugs: std::collections::HashSet<String> = std::collections::HashSet::new();
    #[cfg(feature = "cuda")]
    if let Some(cuda) = &cuda {
        use plowrt::memory::vmm::VmmOps as _;
        use plowrt::serve::placement::{self, ModelSpec, Place};

        let lt = device::cuda::cublaslt_library();
        match &lt {
            Ok((path, version)) => tracing::info!(path = %path.display(), version, "cuBLASLt"),
            Err(e) => tracing::warn!(%e, "cuBLASLt not loadable"),
        }
        for dir in assets
            .iter()
            .filter(|d| {
                !speech_packets
                    .iter()
                    .any(|(_, speech)| speech.packet.parent() == Some(d.as_path()))
            })
            .filter(|d| !asr_asset_packets.iter().any(|(ad, _)| ad == *d))
            .filter(|d| plowrt::asset::target_vendor(d) != Some(hwspec::Vendor::Amd))
        {
            plowrt::asset::serve::check_runtime(
                dir,
                &plowrt::asset::serve::runtime_requires(dir)?,
                &lt,
            )?;
        }
        plowrt::asr::vad::configured()?;
        // Account for resident speech models on the same device that loads them.
        let packet_device = cuda.device_ordinal;
        let mut packets: Vec<plowrt::config::AsrPacket> = RuntimeConfig::get().asr_packets.clone();
        packets.extend(asr_asset_packets.iter().map(|(_, p)| p.clone()));
        let mut packet_bytes = 0u64;
        if !packets.is_empty() {
            let free_before = cuda.mem_info()?.0;
            let mut seen_asr_names = std::collections::HashSet::new();
            for p in &packets {
                if !seen_asr_names.insert(p.name.clone()) {
                    return Err(format!(
                        "packet ASR model {}: duplicate model name (pass --assets DIR,slug=NAME to disambiguate)",
                        p.name
                    )
                    .into());
                }
                if state.registry.contains(&p.name) || state.registry.resolve(&p.name).is_some() {
                    return Err(format!(
                        "packet ASR model {}: a registry model already has that name",
                        p.name
                    )
                    .into());
                }
                let loaded = plowrt::asr::load_packet_transcriber_on(
                    &p.packet,
                    &p.tokenizer,
                    &p.backend,
                    packet_device,
                )?;
                tracing::info!(name = %p.name, packet = %p.packet.display(), driver = %loaded.driver,
                    backend = loaded.backend, "asr: packet model loaded");
                plowrt::asr::serving::register_packet_spec(p.clone());
                plowrt::asr::serving::host_packet_model(&state, p.name.clone(), loaded.engine);
            }
            packet_bytes = free_before.saturating_sub(cuda.mem_info()?.0);
            tracing::info!(
                models = packets.len(),
                used_mib = packet_bytes >> 20,
                device = packet_device,
                "asr: packet models resident"
            );
        }
        if !speech_packets.is_empty() {
            let free_before = cuda.mem_info()?.0;
            for (name, packet) in &speech_packets {
                let engine = packet.start(packet_device)?;
                tracing::info!(
                    name = %name,
                    packet = %packet.packet.display(),
                    driver = %packet.pipeline.driver,
                    sample_rate = engine.spec().sample_rate,
                    "tts: packet pipeline loaded"
                );
                plowrt::tts::serving::host_packet_model(&state, name.clone(), engine)?;
            }
            let used = free_before.saturating_sub(cuda.mem_info()?.0);
            packet_bytes = packet_bytes.saturating_add(used);
            tracing::info!(
                models = speech_packets.len(),
                used_mib = used >> 20,
                device = packet_device,
                "tts: packet models resident"
            );
        }

        let mut models: Vec<(String, PathBuf, PathBuf)> = Vec::new();
        let slugs: Vec<String> = state.registry.slugs();
        for slug in slugs {
            let bundle = state
                .registry
                .bundle_for(&slug, Some(hwspec::Vendor::Nvidia))?;
            if plowrt::asset::devblob::DevBlob::find_in_dir(&bundle.dir)?.is_none()
                || (mixed && amd_only(&slug))
            {
                continue;
            }
            let ckpt = plowrt::asset::serve::checkpoint_dir(&bundle.dir);
            managed_slugs.insert(slug.clone());
            models.push((slug, bundle.dir.clone(), ckpt));
        }
        // Keep CLI registration order (registry iteration is sorted by slug).
        models.sort_by_key(|(_, dir, _)| assets.iter().position(|a| a == dir));

        let budget = RuntimeConfig::get().nv.vram_budget_mib.map(|mib| mib << 20);
        // A CUDA group's co-tenants are the models CUDA can switch onto it: every registered model
        // on a single-vendor serve, the NVIDIA ones on a mixed serve.
        let cuda_tenants = mixed.then(|| {
            state
                .registry
                .slugs()
                .iter()
                .filter(|s| !amd_only(s))
                .count()
        });

        // Visible ordinals.
        //
        // `CUDA_VISIBLE_DEVICES` is applied by libcuda at `cuInit`, so the
        // count below and every ordinal plowrt uses are ALREADY indices
        // into the masked set — `--devices 1` means the second visible GPU,
        // not physical GPU 1. That is the vendor's numbering and matching
        // it is the point; the startup log prints both so the mapping is
        // never something an operator has to infer.
        let visible_count = cuda.device_count()?;
        let mask = device::visibility::describe_env();
        if !mask.is_empty() {
            tracing::info!(
                visible_devices = ?mask,
                visible_count,
                "visible-device mask in force; every ordinal below indexes the MASKED set"
            );
        }

        let configured = RuntimeConfig::get().cuda_devices();
        // Validate against the visible set BEFORE opening anything, so an
        // out-of-range ordinal reads as what it is rather than as a device
        // that would not initialise.
        if let Some(&bad) = configured.iter().find(|&&d| d >= visible_count) {
            let hint = if mask.is_empty() {
                String::new()
            } else {
                format!(" (a visible-device mask is in force: {mask:?})")
            };
            return Err(format!(
                "--devices names device {bad}, but only {visible_count} device(s) are \
                 visible to this process{hint}"
            )
            .into());
        }

        // STRICTLY the requested set: `--devices 1` must not serve on GPU
        // 0. The already-open probe backend is reused only if its ordinal
        // is actually in that set.
        let probe_ordinal = u32::from(cuda.device_ordinal);
        let wanted = placement::requested_ordinals(&configured, visible_count);
        let mut backends: Vec<(u32, Arc<device::cuda::CudaBackend>)> =
            Vec::with_capacity(wanted.len());
        for d in wanted {
            if d == probe_ordinal {
                backends.push((d, Arc::clone(cuda)));
                continue;
            }
            match device::cuda::CudaBackend::new(d as u8) {
                Ok(b) => backends.push((d, Arc::new(b))),
                // Enumerated but not usable. Not a "that was the last one"
                // break any more: the count came from the driver, so this
                // is a real failure on a device we were told exists.
                Err(e) => {
                    return Err(
                        format!("device {d} of {visible_count} visible will not open: {e}").into(),
                    )
                }
            }
        }
        #[cfg(target_os = "linux")]
        if !pd_specs.is_empty() {
            for (_, be) in &backends {
                pd_drivers.push(be.clone());
            }
        }
        let visible: Vec<u32> = backends.iter().map(|(d, _)| *d).collect();

        if models.is_empty() {
            let mut managers = Vec::new();
            for (_ord, be) in &backends {
                let mgr = Arc::new(plowrt::serve::manager::ModelManager::new(
                    Arc::clone(be),
                    &state,
                    mux_cfg,
                    Vec::new(),
                    budget,
                )?);
                managers.push(mgr);
            }
            pending
                .turns
                .extend(std::iter::repeat((cuda_tenants, true)).take(managers.len()));
            pending.managers.extend(managers);
        } else {
            let policy: Place = RuntimeConfig::get().place;

            // Per-model footprint and TP degree, both from the blob header. Holding each packet and
            // build.json until the initial loads finish makes the plan, the TP probe and the engine
            // load share one read and parse.
            let _anchors: Vec<_> = models
                .iter()
                .map(|(_, dir, _)| plowrt::asset::packet_image::LoadAnchor::hold(dir))
                .collect();
            let granularity = cuda.granularity()?;
            let mut specs: Vec<ModelSpec> = Vec::with_capacity(models.len());
            for (slug, dir, checkpoint) in &models {
                let plan = plowrt::serve::manager::BlobPlan::from_dir_with_device(
                    dir,
                    Some((granularity, cuda.compute_capability())),
                    Some(checkpoint),
                )?;
                specs.push(ModelSpec {
                    slug: slug.clone(),
                    model: slug.clone(),
                    // A process rank group (`PLOW_GROUP_DEVICES`) carries its other ranks'
                    // devices itself: in this process the model takes one device.
                    tp: if RuntimeConfig::get().group_devices.len() > 1 {
                        1
                    } else {
                        plowrt::serve::manager::tp_degree(dir)?
                    },
                    required: plan
                        .required(plan.overhead_bound)
                        .saturating_add(plowrt::serve::manager::RESERVE),
                    device: None,
                });
            }

            let width = placement::grouping_width(&specs, visible.len())
                .map_err(|e| -> Box<dyn std::error::Error> { e.to_string().into() })?;
            // Capacity is filled in per group below — a node's cards are not
            // necessarily the same size, and using device 0's total for all of
            // them either rejects a model that fits or places one on a card too
            // small for it and fails at load.
            let mut groups = placement::plan_groups(&visible, width, 0)
                .map_err(|e| -> Box<dyn std::error::Error> { e.to_string().into() })?;
            for group in &mut groups {
                let mut total_bytes = u64::MAX;
                for ord in &group.ordinals {
                    let be = backends
                        .iter()
                        .find(|(d, _)| d == ord)
                        .map(|(_, b)| b)
                        .expect("group ordinal came from the opened set");
                    // A TP group is only as large as its smallest member.
                    total_bytes = total_bytes.min(be.mem_info()?.1);
                }
                group.capacity = budget.map(|b| b.min(total_bytes)).unwrap_or(total_bytes);
                if group.ordinals.contains(&probe_ordinal) {
                    group.capacity = group.capacity.saturating_sub(packet_bytes);
                }
            }
            let groups = groups;

            // `--dp`: expand each model into its data-parallel ranks before placement, so the
            // anti-affinity sees every rank. Rank r of `slug` is the instance `slug#r`.
            let dp = placement::parse_dp(&RuntimeConfig::get().dp)
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
            if let Some(m) = dp
                .named()
                .find(|m| !(mixed && amd_only(m)) && !specs.iter().any(|s| s.slug == *m))
            {
                return Err(format!(
                    "--dp {m}=… names a model this server does not serve on the GPU"
                )
                .into());
            }
            let mut dp_models: Vec<(String, usize)> = Vec::new();
            let mut ranked_specs = Vec::with_capacity(specs.len());
            let mut ranked_models = Vec::with_capacity(models.len());
            let dev_pins = placement::parse_dev_pins(&RuntimeConfig::get().pin)
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
            for (spec, (_, dir, ckpt)) in specs.into_iter().zip(models) {
                let mix = is_mix(&spec.slug);
                let n = dp.ranks(&spec.slug, groups.len() + if mix { amd_groups } else { 0 });
                // A model served on both vendors puts ranks `0..k` on CUDA, the rest on AMD.
                let k = if mix {
                    let pins = |v| {
                        dev_pins
                            .iter()
                            .filter(|(s, pv, _)| {
                                *pv == Some(v)
                                    && plowrt::serve::dp::split_key(s)
                                        .map_or(s.as_str(), |(m, _)| m)
                                        == spec.slug
                            })
                            .count()
                    };
                    let k = placement::mix_split(
                        n,
                        groups.len(),
                        amd_groups,
                        pins(hwspec::Vendor::Nvidia),
                        pins(hwspec::Vendor::Amd),
                    )
                    .map_err(|e| -> Box<dyn std::error::Error> {
                        format!("{}: {e}", spec.slug).into()
                    })?;
                    pending.mix.insert(spec.slug.clone(), (k, n));
                    k
                } else {
                    n
                };
                if k == 0 {
                    // Every rank is AMD's: its dispatchers are spawned with the AMD engines.
                    managed_slugs.remove(&spec.slug);
                    continue;
                }
                if n == 1 {
                    ranked_models.push((spec.slug.clone(), dir, ckpt));
                    ranked_specs.push(spec);
                    continue;
                }
                if spec.tp > 1 {
                    return Err(format!(
                        "{}: --dp {n} over a TP{} bundle is not supported",
                        spec.slug, spec.tp
                    )
                    .into());
                }
                if n > plowrt::serve::dp::MAX_DP {
                    return Err(format!(
                        "{}: --dp {n} exceeds {} ranks",
                        spec.slug,
                        plowrt::serve::dp::MAX_DP
                    )
                    .into());
                }
                for r in 0..k {
                    let key = plowrt::serve::dp::rank_key(&spec.slug, r);
                    ranked_models.push((key.clone(), dir.clone(), ckpt.clone()));
                    ranked_specs.push(ModelSpec {
                        slug: key,
                        ..spec.clone()
                    });
                }
                dp_models.push((spec.slug, k));
            }
            let (mut specs, models) = (ranked_specs, ranked_models);

            // `--pin slug@ordinal`. A pin naming a model this server does not
            // serve is an error: it is almost always a typo, and honouring the
            // rest of the pins while dropping that one places a model somewhere
            // the operator did not ask for. A DP model's pins go to its ranks
            // in order (`--pin m@2,m@5` places rank 0 on 2 and rank 1 on 5).
            for (slug, pin_vendor, ordinal) in placement::parse_dev_pins(&RuntimeConfig::get().pin)
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?
            {
                if pin_vendor == Some(hwspec::Vendor::Amd) {
                    if !is_amd_slug(&slug) {
                        return Err(format!(
                            "--pin {slug}@amd:{ordinal}: {slug} is not served on AMD"
                        )
                        .into());
                    }
                    continue;
                }
                if pin_vendor.is_none() && is_mix(&slug) {
                    return Err(untagged_mix_pin(&slug, ordinal));
                }
                if mixed && pin_vendor.is_none() && amd_only(&slug) {
                    continue;
                }
                let unpinned = specs
                    .iter()
                    .position(|s| (s.slug == slug || s.model == slug) && s.device.is_none());
                match unpinned.or_else(|| specs.iter().position(|s| s.slug == slug)) {
                    Some(i) => specs[i].device = Some(ordinal),
                    None => {
                        return Err(format!(
                            "--pin {slug}@{ordinal} names a model this server does not serve"
                        )
                        .into())
                    }
                }
            }
            let specs = specs;
            let layout = placement::assign(&specs, &groups, policy)
                .map_err(|e| -> Box<dyn std::error::Error> { e.to_string().into() })?;

            if !dp_models.is_empty() {
                use plowrt::serve::dp::{rank_key, DpRouter, DpSet, RouteCfg};
                let router = DpRouter::new(RouteCfg::from_config());
                for (model, n) in &dp_models {
                    let ranks: Vec<_> = (0..*n)
                        .map(|r| {
                            let key = rank_key(model, r);
                            let i = specs
                                .iter()
                                .position(|s| s.slug == key)
                                .expect("expanded above");
                            let g = layout.assignment[i];
                            (layout.groups[g].first(), g, state.model_metrics(&key))
                        })
                        .collect();
                    let mut set = DpSet::new(model, ranks);
                    for r in &mut set.ranks {
                        let be = backends
                            .iter()
                            .find(|(d, _)| *d == r.ordinal)
                            .map(|(_, b)| b);
                        if let Some((node, _, cpus)) =
                            be.and_then(|b| b.pci_bdf()).and_then(|bdf| {
                                plowrt::exec::engine_affinity::socket_cpus_of_pci(
                                    std::path::Path::new("/sys"),
                                    &bdf.to_ascii_lowercase(),
                                )
                            })
                        {
                            tracing::info!(key = %r.key, device = r.ordinal, numa_node = node, cpus = cpus.len(), "dp: rank dispatcher placed on its GPU's socket");
                            r.cpus = cpus;
                        }
                        r.vendor = Some(hwspec::Vendor::Nvidia);
                    }
                    if pending.mix.get(model).is_some_and(|&(k, n)| k < n) {
                        // The AMD path adds this model's set, CUDA ranks first.
                        pending.mix_ranks.insert(
                            model.clone(),
                            set.ranks
                                .iter()
                                .map(|r| {
                                    (r.ordinal, r.group, Arc::clone(&r.metrics), r.cpus.clone())
                                })
                                .collect(),
                        );
                        continue;
                    }
                    // A mixed-vendor set takes its pools once its AMD ranks join it.
                    set.pd = pd_of(model, set.ranks.len())?;
                    tracing::info!(
                        %model,
                        dp = n,
                        devices = ?set.ranks.iter().map(|r| r.ordinal).collect::<Vec<_>>(),
                        cfg = ?router.cfg,
                        "dp: ranks placed"
                    );
                    router.add(set)?;
                }
                pending.dp = Some(router);
            }

            // One manager per group that received a model. A group's manager
            // owns that group's backend, free-VRAM view, slab pool, LRU order
            // and switch lock, so a load on one GPU never serializes behind a
            // switch on another.
            let mut managers = Vec::with_capacity(layout.groups.len());
            for (g, group) in layout.groups.iter().enumerate() {
                let members = layout.members(&specs, g);
                let mine: Vec<(String, PathBuf, PathBuf)> = models
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| layout.assignment[*i] == g)
                    .map(|(_, m)| m.clone())
                    .collect();
                // A group with no initial model still gets a manager. Skipping
                // it left an idle GPU with nothing to address, so a later
                // `POST /v1/models/load {"device": 1}` answered "no device group
                // starts at ordinal 1" on a node with a perfectly free card.
                tracing::info!(
                    group = g,
                    devices = ?group.ordinals,
                    models = ?members,
                    capacity_gib = group.capacity as f64 / (1u64 << 30) as f64,
                    ?policy,
                    "placement: group ready"
                );
                let be = backends
                    .iter()
                    .find(|(d, _)| *d == group.first())
                    .map(|(_, b)| Arc::clone(b))
                    .expect("group ordinal came from the opened set");
                let mgr = Arc::new(plowrt::serve::manager::ModelManager::new(
                    be, &state, mux_cfg, mine, budget,
                )?);
                let index = pending.managers.len() + managers.len();
                for slug in members {
                    state.set_slug_group(slug, index);
                }
                managers.push(mgr);
            }
            // One co-tenant turn per group, installed (with the AMD groups) before
            // `load_initial` spawns the first dispatcher — a mux resolves its turn at spawn.
            pending
                .turns
                .extend(std::iter::repeat((cuda_tenants, true)).take(layout.groups.len()));
            pending.managers.extend(managers.iter().cloned());
            cuda_loads = managers;
        }
    }
    #[cfg(not(feature = "cuda"))]
    let managed_slugs: std::collections::HashSet<String> = std::collections::HashSet::new();
    let dp_spec = plowrt::serve::placement::parse_dp(&RuntimeConfig::get().dp)?;
    let amd_serve = cfg!(feature = "hsa") && (vendor == Some(hwspec::Vendor::Amd) || mixed);
    let trainium_serve = vendor.is_none()
        && assets
            .iter()
            .any(|dir| dir.join(plow_asset::neuron_packet::BUNDLE_PATH).is_file());
    if managed_slugs.is_empty()
        && !amd_serve
        && !trainium_serve
        && (dp_spec.ranks("", 2) > 1 || dp_spec.named().next().is_some())
    {
        return Err(
            "--dp needs the CUDA serve with model bundles under the GPU manager, an AMD serve or a \
             Trainium packet"
                .into(),
        );
    }
    // Models served data-parallel without a manager, `(slug, vendor, ranks)`: their dispatchers are
    // spawned below, one per rank.
    #[allow(unused_mut)]
    let mut unmanaged_dp: Vec<(String, hwspec::Vendor, std::ops::Range<usize>)> = Vec::new();

    // AMD/gfx950 engines. Not under the S1 `ModelManager` (CUDA VMM residency: VRAM planning,
    // switching, evict-LRU): every bundle loads once and stays resident. Placement is the
    // planner the CUDA path runs (`serve::placement`): each instance — a model, or `slug#r`
    // for a `--dp` rank — gets a contiguous group of the widest packet's TP degree over the
    // visible agents, by `--pin <instance>@<first ordinal>` or else `--place` (spread: one
    // instance per group while groups last). Each instance is its own engine
    // (`AmdServe::load_on`), dispatcher, prefix cache and engine thread (pinned to its rank 0's
    // socket); requests route by model slug, and a DP model's through the DP router. Instances
    // sharing a group share its agents, and HSA has no cooperative-launch refusal to turn the
    // CU oversubscription into an error: those need `--co-sched rr`.
    //
    // A bundle qualifies exactly as on the CUDA side: its assets dir carries a PLOWDEV blob. Its
    // gfx950 code objects come from `--rt-hsaco` / `PLOW_HSACO` (every bundle), else
    // `<assets>/hsaco`, else the assets dir itself; the TP degree is read off the packet.
    #[cfg(feature = "hsa")]
    if vendor == Some(hwspec::Vendor::Amd) || mixed {
        use plowrt::serve::dp::{rank_key, DpRouter, DpSet, RouteCfg};
        // AMD groups follow the CUDA ones in the node's group list.
        let base = pending.managers.len();
        use plowrt::serve::placement::{self, ModelSpec};
        if let Some(bad) = amd_ords.iter().find(|&&o| o as usize >= visible) {
            return Err(format!(
                "--devices names amd:{bad}, but only {visible} AMD agent(s) are visible"
            )
            .into());
        }
        let visible = amd_ords.len();
        let slugs = registered.as_slice();
        // `(slug, blob, tp, ranks, first AMD rank)`: a mixed-vendor model's CUDA ranks come first.
        let mut plan: Vec<(String, PathBuf, u32, usize, usize)> = Vec::new();
        for slug in slugs {
            if mixed && !is_amd_slug(slug) {
                continue;
            }
            let mix = pending.mix.get(slug.as_str()).copied();
            if mix.is_some_and(|(k, n)| k == n) {
                continue;
            }
            let bundle = state.registry.bundle_for(slug, Some(hwspec::Vendor::Amd))?;
            let Some(blob) = plowrt::asset::devblob::DevBlob::find_in_dir(&bundle.dir)? else {
                continue;
            };
            let tp = plowrt::serve::engine::AmdServe::packet_tp(&blob)?;
            if mix.is_some() && tp > 1 {
                return Err(format!(
                    "{slug}: DP across vendors needs TP1 bundles; the AMD one is TP{tp}"
                )
                .into());
            }
            let (lo, n) = mix.unwrap_or_else(|| (0, dp_spec.ranks(slug, visible / tp as usize)));
            if n > 1 && (n - lo) * tp as usize > visible {
                return Err(format!(
                    "{slug}: --dp {n} of a TP{tp} packet needs {} AMD GPUs, {visible} visible",
                    (n - lo) * tp as usize
                )
                .into());
            }
            if n > plowrt::serve::dp::MAX_DP {
                return Err(format!(
                    "{slug}: --dp {n} exceeds {} ranks",
                    plowrt::serve::dp::MAX_DP
                )
                .into());
            }
            plan.push((slug.clone(), blob, tp, n, lo));
        }
        if let Some(m) = dp_spec.named().find(|m| {
            !(mixed && nv_only(m))
                && !pending.mix.contains_key(*m)
                && !plan.iter().any(|p| p.0 == *m)
        }) {
            return Err(
                format!("--dp {m}=… names a model this server does not serve on the GPU").into(),
            );
        }
        let instance = |slug: &str, n: usize, r: usize| {
            if n > 1 {
                rank_key(slug, r)
            } else {
                slug.to_string()
            }
        };
        let mut specs: Vec<ModelSpec> = Vec::new();
        for (slug, _, tp, n, lo) in &plan {
            for r in *lo..*n {
                specs.push(ModelSpec {
                    slug: instance(slug, *n, r),
                    model: slug.clone(),
                    tp: *tp,
                    // One unit per instance and unbounded groups: `spread` then balances
                    // instance counts, `pack` fills the first group.
                    required: 1,
                    device: None,
                });
            }
        }
        // As on CUDA: `--pin slug@o` goes to the model's next unpinned rank, `slug#r@o` to that rank.
        for (slug, pin_vendor, ordinal) in placement::parse_dev_pins(&cfg.pin)? {
            if pin_vendor == Some(hwspec::Vendor::Nvidia) {
                if !is_nv_slug(&slug) {
                    return Err(format!(
                        "--pin {slug}@nv:{ordinal}: {slug} is not served on NVIDIA"
                    )
                    .into());
                }
                continue;
            }
            if pin_vendor.is_none() && is_mix(&slug) {
                return Err(untagged_mix_pin(&slug, ordinal));
            }
            if mixed && pin_vendor.is_none() && nv_only(&slug) {
                continue;
            }
            if !amd_ords.contains(&ordinal) {
                return Err(format!("--pin {slug}@amd:{ordinal}: AMD agent {ordinal} is not among the served devices {amd_ords:?}").into());
            }
            let unpinned = specs
                .iter()
                .position(|s| (s.slug == slug || s.model == slug) && s.device.is_none());
            match unpinned.or_else(|| specs.iter().position(|s| s.slug == slug)) {
                Some(i) => specs[i].device = Some(ordinal),
                None => {
                    return Err(format!(
                        "--pin {slug}@{ordinal} names a model this server does not serve"
                    )
                    .into())
                }
            }
        }
        if !specs.is_empty() {
            let ordinals = amd_ords.clone();
            let width = placement::grouping_width(&specs, visible).map_err(|e| e.to_string())?;
            let groups =
                placement::plan_groups(&ordinals, width, u64::MAX).map_err(|e| e.to_string())?;
            // An AMD engine opens the `tp` agents from its first one on.
            if let Some(g) = groups
                .iter()
                .find(|g| g.ordinals.windows(2).any(|w| w[1] != w[0] + 1))
            {
                return Err(format!(
                    "--devices: AMD TP group {:?} is not a run of consecutive agents",
                    g.ordinals
                )
                .into());
            }
            let layout =
                placement::assign(&specs, &groups, cfg.place).map_err(|e| e.to_string())?;
            let tenants: Vec<usize> = (0..layout.groups.len())
                .map(|g| layout.assignment.iter().filter(|&&a| a == g).count())
                .collect();
            if tenants.iter().any(|&t| t > 1)
                && cfg
                    .co_sched
                    .is_some_and(|mode| mode != plowrt::serve::cosched::CoSched::Rr)
            {
                return Err("AMD models sharing a device group require --co-sched rr; separate HSA queues do not guarantee whole-grid residency".into());
            }
            let first_of = |key: &str| {
                let i = specs
                    .iter()
                    .position(|s| s.slug == key)
                    .expect("planned instance");
                layout.groups[layout.assignment[i]].first()
            };
            for (i, s) in specs.iter().enumerate() {
                let g = layout.assignment[i];
                state.set_slug_group(&s.slug, base + g);
                tracing::info!(
                    instance = %s.slug, tp = s.tp, group = g,
                    ordinals = ?layout.groups[g].ordinals.iter().take(s.tp as usize).collect::<Vec<_>>(),
                    "placement: AMD instance"
                );
            }
            let router = pending
                .dp
                .get_or_insert_with(|| DpRouter::new(RouteCfg::from_config()));
            for (slug, _, tp, n, lo) in plan.iter().filter(|p| p.3 > 1) {
                let nv = pending.mix_ranks.remove(slug.as_str()).unwrap_or_default();
                if nv.len() != *lo {
                    return Err(
                        format!("{slug}: {} CUDA DP ranks placed, {lo} planned", nv.len()).into(),
                    );
                }
                let mut ranks: Vec<_> = nv
                    .iter()
                    .map(|(o, g, m, _)| (*o, *g, Arc::clone(m)))
                    .collect();
                ranks.extend((*lo..*n).map(|r| {
                    let key = rank_key(slug, r);
                    let i = specs
                        .iter()
                        .position(|s| s.slug == key)
                        .expect("planned instance");
                    (
                        first_of(&key),
                        base + layout.assignment[i],
                        state.model_metrics(&key),
                    )
                }));
                tracing::info!(%slug, dp = n, nv_ranks = lo, tp, cfg = ?router.cfg, "dp: AMD ranks planned");
                let mut set = DpSet::new(slug, ranks);
                set.pd = pd_of(slug, set.ranks.len())?;
                for (r, rank) in set.ranks.iter_mut().enumerate() {
                    match nv.get(r) {
                        Some((_, _, _, cpus)) => {
                            rank.cpus = cpus.clone();
                            rank.vendor = Some(hwspec::Vendor::Nvidia);
                        }
                        None => rank.vendor = Some(hwspec::Vendor::Amd),
                    }
                }
                router.add(set)?;
                unmanaged_dp.push((slug.clone(), hwspec::Vendor::Amd, *lo..*n));
            }
            // One co-tenant turn per group, before any dispatcher resolves its turn at spawn.
            pending
                .turns
                .extend(tenants.iter().map(|&t| (Some(t), false)));
            // The router and every group's turn exist before an AMD engine loads (an engine
            // registers its DP prefix probe at install); CUDA has planned, so both are complete.
            if let Some(dp) = pending.dp.take().filter(|d| !d.is_empty()) {
                state.install_dp(dp);
            }
            state.install_turns_per_group(&pending.turns);
            for (slug, blob, tp, n, lo) in &plan {
                let bundle = state.registry.bundle_for(slug, Some(hwspec::Vendor::Amd))?;
                // Same refusal the CUDA path makes (`serve::manager::load_model`):
                // a real model driven through the byte-fallback tokenizer produces
                // fluent-looking GARBAGE, not an error, because the ids bear no
                // relation to the checkpoint's vocab. Refuse loudly instead.
                if bundle.tokenizer().is_byte_fallback() {
                    return Err(format!(
                        "{slug}: the AMD engine requires a real tokenizer.json in {}",
                        bundle.dir.display()
                    )
                    .into());
                }
                let hsaco = RuntimeConfig::get()
                    .amd
                    .hsaco
                    .clone()
                    .map(PathBuf::from)
                    .unwrap_or_else(|| {
                        let own = bundle.dir.join("hsaco");
                        if own.is_dir() {
                            own
                        } else {
                            bundle.dir.clone()
                        }
                    });
                let ckpt = plowrt::asset::serve::checkpoint_dir(&bundle.dir);
                tracing::info!(
                    %slug, blob = %blob.display(), hsaco = %hsaco.display(),
                    checkpoint = %ckpt.display(), "loading AMD engine"
                );
                for r in *lo..*n {
                    let key = instance(slug, *n, r);
                    let first = u8::try_from(first_of(&key))
                        .map_err(|_| format!("{key}: device ordinal out of range"))?;
                    let t0 = std::time::Instant::now();
                    // This bundle's engine defaults, not the first exported bundle's.
                    let cfg = state.bundle_engine_config(&key, &bundle.dir)?;
                    let eng = plowrt::config::scoped(Some(cfg), || {
                        plowrt::serve::engine::AmdServe::load_on(blob, &hsaco, Some(&ckpt), first)
                    })?;
                    tracing::info!(
                        %key, first_device = first, tp, secs = t0.elapsed().as_secs_f64(),
                        max_ctx = eng.max_ctx(), "AMD engine loaded"
                    );
                    state.install_gpu_engine(key, plowrt::serve::engine::ServeEngine::Amd(eng));
                }
            }
            let mut managers = Vec::with_capacity(layout.groups.len());
            for (g, group) in layout.groups.iter().enumerate() {
                let first = u8::try_from(group.first())
                    .map_err(|_| "device ordinal out of range".to_string())?;
                let be = Arc::new(plowrt::device::hsa::HsaBackend::new(first)?);
                #[cfg(target_os = "linux")]
                if !pd_specs.is_empty() {
                    pd_drivers.push(be.clone());
                }
                let group_models: Vec<(String, PathBuf, PathBuf)> = specs
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| layout.assignment[*i] == g)
                    .filter_map(|(_, s)| {
                        let bundle = state
                            .registry
                            .bundle_for(&s.model, Some(hwspec::Vendor::Amd))
                            .ok()?;
                        let ckpt = plowrt::asset::serve::checkpoint_dir(&bundle.dir);
                        Some((s.slug.clone(), bundle.dir.clone(), ckpt))
                    })
                    .collect();
                let width = u32::try_from(group.ordinals.len()).unwrap_or(u32::MAX);
                let mgr = Arc::new(plowrt::serve::manager::ModelManager::from_hsa(
                    be,
                    width,
                    &state,
                    mux_cfg,
                    group_models,
                    None,
                )?);
                managers.push(mgr);
            }
            pending.managers.extend(managers);
        } else {
            let mut managers = Vec::new();
            for &d in &amd_ords {
                if let Ok(be) = plowrt::device::hsa::HsaBackend::new(d as u8) {
                    if let Ok(mgr) = plowrt::serve::manager::ModelManager::from_hsa(
                        Arc::new(be),
                        1,
                        &state,
                        mux_cfg,
                        Vec::new(),
                        None,
                    ) {
                        managers.push(Arc::new(mgr));
                    }
                }
            }
            pending
                .turns
                .extend(std::iter::repeat((None, false)).take(managers.len()));
            pending.managers.extend(managers);
        }
    }

    #[cfg(any(feature = "cuda", feature = "hsa"))]
    if !pending.managers.is_empty() {
        if let Some(dp) = pending.dp.take().filter(|d| !d.is_empty()) {
            state.install_dp(dp);
        }
        state.install_turns_per_group(&pending.turns);
        state.install_managers(pending.managers);
    }
    if let Some((m, _)) = pd_specs.iter().find(|(m, _)| state.dp_set(m).is_none()) {
        return Err(format!("--pd {m}=…: the model is not served data-parallel (--dp)").into());
    }
    // Every rank's caches must mean what the prefill rank's do (the import re-checks per image).
    let mut digests = std::collections::HashMap::new();
    let mut pd_image_bytes = 0;
    for (m, spec) in &pd_specs {
        let Some(set) = state.dp_set(m) else { continue };
        let headers: Vec<_> = set
            .ranks
            .iter()
            .map(|r| {
                let b = state
                    .registry
                    .bundle_for(m, r.vendor)
                    .map_err(|e| e.to_string())?;
                plowrt::serve::pd::kv_header(&b.dir, &mut digests)
            })
            .collect();
        plowrt::serve::pd::check_headers(m, *spec, &headers)?;
        for r in &set.ranks {
            if (spec.prefill | spec.decode) >> r.rank & 1 != 0 {
                let b = state.registry.bundle_for(m, r.vendor)?;
                pd_image_bytes =
                    pd_image_bytes.max(plowrt::serve::pd::kv_image_capacity(&b.dir, None)?);
            }
        }
        if let Some(Ok(h)) = headers.first() {
            tracing::info!(model = %m, header = %h.digest(), weights = %h.weights, "pd: KV image headers agree");
        }
    }
    #[cfg(target_os = "linux")]
    if pd_image_bytes > 0 {
        if let Err(err) =
            plowrt::device::host_region::prepare_image_pool(pd_image_bytes, &pd_drivers)
        {
            tracing::warn!(error = %err, "pd: host staging unavailable; using pageable images");
        }
    }
    // `--start-unloaded` is honoured only where a manager owns residency: elsewhere every
    // bundle loads at startup, and serving it loaded would contradict the flag.
    #[cfg(not(feature = "cuda"))]
    let held = false;
    #[cfg(feature = "cuda")]
    let held = RuntimeConfig::get().start_unloaded && !cuda_loads.is_empty();
    #[cfg(feature = "cuda")]
    {
        let managers = cuda_loads;
        // Load each group's initial residents. Sequential: the loads are
        // H2D-bound and share host bandwidth, so overlapping them buys
        // little while making a failure harder to attribute. DP ranks are
        // N copies of one checkpoint on N cards: those overlap, a few at a time.
        if RuntimeConfig::get().start_unloaded {
            for mgr in &managers {
                mgr.hold_unloaded();
            }
            tracing::info!(
                groups = managers.len(),
                "start-unloaded: models registered, none loaded; waiting for /v1/models/load"
            );
        } else if state.dp().is_some() {
            use futures::{StreamExt, TryStreamExt};
            // The first group alone: its load-time GEMM selections are then reused by every
            // later rank (`device::cuda::lt`), so ranks run identical kernels.
            if let Some(first) = managers.first() {
                first.load_initial().await?;
            }
            futures::stream::iter(managers.iter().skip(1).map(|m| m.load_initial()))
                .buffer_unordered(DP_PARALLEL_LOADS)
                .try_collect::<Vec<()>>()
                .await?;
        } else {
            for mgr in &managers {
                mgr.load_initial().await?;
            }
        }
    }

    if RuntimeConfig::get().start_unloaded && !held && !state.registry.slugs().is_empty() {
        return Err(
            "--start-unloaded needs the CUDA serve with model bundles under the GPU manager".into(),
        );
    }

    // No GPU driver: bundles that ship a device blob are served by the CPU
    // engine (persistent pinned workers + C kernels), not the reference
    // interpreter. Same tokenizer refusal as the GPU paths.
    #[cfg(feature = "cpu")]
    if vendor.is_none() {
        use plowrt::serve::dp::{rank_key, DpSet};
        let portable = plowrt::serve::portable::PortableManager::new(mux_cfg);
        let slugs: Vec<String> = state.registry.slugs();
        if let Some(m) = dp_spec.named().find(|m| !slugs.iter().any(|s| s == m)) {
            return Err(format!("--dp {m}=… names a model this server does not serve").into());
        }
        let mut devices = 1;
        for slug in slugs {
            let bundle = state.registry.get(&slug)?;
            let Some(blob) = plowrt::serve::portable::find_packet(&bundle.dir)? else {
                continue;
            };
            if bundle.tokenizer().is_byte_fallback() {
                return Err(format!(
                    "{slug}: a slot engine requires a real tokenizer.json in {}",
                    bundle.dir.display()
                )
                .into());
            }
            let ckpt = plowrt::asset::serve::checkpoint_dir(&bundle.dir);
            let device = plowrt::serve::portable::SlotDevice::open(&blob)?;
            let n = device.ranks(&dp_spec, &slug)?;
            let mut keys = vec![slug.clone()];
            if n > 1 {
                keys = (0..n).map(|r| rank_key(&slug, r)).collect();
                let ranks = (0..).zip(&keys);
                let ranks = ranks.map(|(r, k)| (r as u32, r, state.model_metrics(k)));
                let mut set = DpSet::new(&slug, ranks.collect());
                for rank in &mut set.ranks {
                    rank.vendor = Some(hwspec::Vendor::Aws);
                    rank.cpus = device.cpus(rank.rank);
                    state.set_slug_group(&rank.key, rank.group);
                }
                state.dp_or_install().add(set)?;
                unmanaged_dp.push((slug.clone(), hwspec::Vendor::Aws, 0..n));
                devices = devices.max(n);
            } else {
                portable.register(slug.clone(), ckpt.clone());
            }
            let mut cfg = None;
            for key in &keys {
                cfg = Some(state.bundle_engine_config(key, &bundle.dir)?);
            }
            let started = std::time::Instant::now();
            let engines = plowrt::config::scoped(cfg, || device.load_ranks(n, &ckpt))?;
            tracing::info!(%slug, ranks = n, seconds = started.elapsed().as_secs_f32(), "slot engines loaded");
            for (key, engine) in keys.into_iter().zip(engines) {
                state.install_gpu_engine(key, plowrt::serve::engine::ServeEngine::Cpu(engine));
            }
        }
        // Each rank has a device of its own, so no rank waits for another's turn.
        state.install_device_turns(devices, false);
        state.install_portable_manager(portable);
    }

    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    if state.managers().is_empty() {
        let host_dev = Arc::new(plowrt::serve::manager::HostManagerDevice::new());
        if let Ok(mgr) = plowrt::serve::manager::ModelManager::with_device(
            host_dev,
            &state,
            mux_cfg,
            Vec::new(),
            None,
        ) {
            state.install_managers(vec![Arc::new(mgr)]);
            state.install_device_turns(1, false);
        }
    }

    // Backends without a placement pass serve ONE device set, so one turn covers
    // it. A no-op when the CUDA or AMD placement already installed the real group
    // count.
    state.install_device_turns(1, false);

    // Spawn a per-model dispatcher: bucket-mux + arrival-rate batch formation.
    // Each dispatcher owns a Sender clone via AppState::mux(slug). Managed
    // (GPU) models are skipped — their dispatcher lifecycle belongs to the
    // manager (spawned on load, drained+removed on evict).
    let slugs: Vec<String> = state.registry.slugs();
    for slug in slugs {
        // A mixed-vendor DP model's AMD ranks are spawned here, its CUDA ones by their manager.
        if let Some((_, vendor, ranks)) = unmanaged_dp.iter().find(|d| d.0 == slug) {
            let bundle = state.registry.bundle_for(&slug, Some(*vendor))?;
            for r in ranks.clone() {
                let key = plowrt::serve::dp::rank_key(&slug, r);
                let m = mux::spawn(key.clone(), bundle.clone(), Arc::clone(&state), mux_cfg);
                state.install_mux(key, m);
            }
            continue;
        }
        if managed_slugs.contains(&slug) {
            continue;
        }
        let bundle = state.registry.get(&slug)?;
        let m = mux::spawn(slug.clone(), bundle, Arc::clone(&state), mux_cfg);
        state.install_mux(slug, m);
    }

    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    for (model, spec) in &pd_specs {
        plowrt::serve::pd::check_engines(&state, model, *spec)?;
    }
    Ok(state)
}

async fn bench(
    assets: PathBuf,
    prompt_ids: Option<String>,
    prompt_rows: Option<PathBuf>,
    random_input_len: usize,
    prefill_sweep: bool,
    prefill_lengths: Option<String>,
    prefill_reps: usize,
    prefill_warmups: usize,
    seed: u64,
    concurrency: usize,
    requests: usize,
    warmup_requests: usize,
    output_len: usize,
    executors: u32,
    mux_cfg: MuxConfig,
    engine_diagnostics: bool,
    parity_report: bool,
    token_audit: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let input = match (prompt_ids.as_deref(), prompt_rows.as_deref()) {
        (Some(raw), None) => plowrt::serve::bench::Input::TokenIds(parse_token_ids(raw)?),
        (None, Some(path)) => {
            plowrt::serve::bench::Input::TokenRows(plowrt::serve::bench::read_prompt_rows(path)?)
        }
        (None, None) => plowrt::serve::bench::Input::Random {
            len: random_input_len,
            seed,
        },
        (Some(_), Some(_)) => return Err("--prompt-ids conflicts with --prompt-rows".into()),
    };
    validate_parity_report_options(
        parity_report,
        matches!(
            &input,
            plowrt::serve::bench::Input::TokenIds(_) | plowrt::serve::bench::Input::Random { .. }
        ),
        concurrency,
        requests,
        warmup_requests,
    )?;
    plowrt::serve::bench::validate_request_layout(&input, warmup_requests, requests)?;
    validate_token_audit_options(token_audit, &input, warmup_requests, requests, output_len)?;
    let state = bringup_runtime(
        vec![assets],
        Vec::new(),
        executors,
        false,
        mux_cfg,
        Vec::new(),
    )
    .await?;
    let models = state.registry.slugs();
    let [model] = models.as_slice() else {
        return Err(format!("bench requires exactly one model, loaded {}", models.len()).into());
    };
    let runtime = serde_json::json!({
        "config": format!("{:#?}", RuntimeConfig::global()),
        "environment": runtime_environment(),
        "features": {
            "cuda": cfg!(feature = "cuda"),
            "hsa": cfg!(feature = "hsa"),
            "hf_tokenizer": cfg!(feature = "hf-tokenizer"),
        },
    });
    if engine_diagnostics {
        plowrt::serve::bench::begin_engine_diagnostics(&state, model)?;
    }
    let result = if prefill_sweep {
        let inputs = match prefill_lengths {
            Some(raw) => parse_prefill_lengths(&raw)?
                .into_iter()
                .enumerate()
                .map(|(i, len)| plowrt::serve::bench::Input::Random {
                    len,
                    seed: seed.wrapping_add(i as u64),
                })
                .collect(),
            None => vec![input],
        };
        plowrt::serve::bench::run_prefill_sweep(
            &state,
            plowrt::serve::bench::PrefillSweepConfig {
                model: model.clone(),
                inputs,
                warmup_requests: prefill_warmups,
                repetitions: prefill_reps,
                runtime,
            },
        )
        .await
        .and_then(|report| {
            serde_json::to_value(report)
                .map_err(|e| plowrt::RuntimeError::Msg(format!("serialize prefill sweep: {e}")))
        })
    } else {
        plowrt::serve::bench::run(
            &state,
            plowrt::serve::bench::Config {
                model: model.clone(),
                input,
                concurrency,
                warmup_requests,
                requests,
                output_tokens: output_len,
                runtime,
                parity_report,
                token_audit,
            },
        )
        .await
        .and_then(|report| {
            serde_json::to_value(report)
                .map_err(|e| plowrt::RuntimeError::Msg(format!("serialize bench report: {e}")))
        })
    };
    if let Some(mux) = state.mux(model) {
        mux.drain().await;
    }
    plowrt::obs::pfx::report();
    let diagnostics =
        engine_diagnostics.then(|| plowrt::serve::bench::finish_engine_diagnostics(&state, model));
    #[cfg(feature = "hsa")]
    let trace_result = RuntimeConfig::get().amd.trace_raw.as_ref().map(|path| {
        let path = PathBuf::from(path);
        plowrt::serve::bench::write_amd_packet_trace(&state, model, &path).map(|()| {
            tracing::info!(path = %path.display(), "raw AMD packet trace written");
        })
    });
    let mut report = result?;
    if let Some(diagnostics) = diagnostics {
        let diagnostics = diagnostics?;
        let report_object = report.as_object_mut().ok_or_else(|| {
            plowrt::RuntimeError::Msg("bench report serialization did not produce an object".into())
        })?;
        report_object.insert("diagnostics".into(), serde_json::to_value(diagnostics)?);
    }
    #[cfg(feature = "hsa")]
    if let Some(trace_result) = trace_result {
        trace_result?;
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

/// DP rank loads in flight at once at startup (H2D of one checkpoint onto several cards).
const DP_PARALLEL_LOADS: usize = 4;
const MAX_TOKEN_AUDIT_REQUESTS: usize = 64;
const MAX_TOKEN_AUDIT_IDS: usize = 65_536;

fn validate_token_audit_options(
    token_audit: bool,
    input: &plowrt::serve::bench::Input,
    warmup_requests: usize,
    requests: usize,
    output_tokens: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if !token_audit {
        return Ok(());
    }
    let prompt_ids = match input {
        plowrt::serve::bench::Input::TokenIds(ids) => ids.len().checked_mul(requests),
        plowrt::serve::bench::Input::TokenRows(rows) => rows
            .get(warmup_requests..)
            .ok_or("--token-audit prompt row layout is incomplete")?
            .iter()
            .try_fold(0usize, |total, row| total.checked_add(row.len())),
        plowrt::serve::bench::Input::Random { .. } => {
            return Err("--token-audit requires --prompt-ids or --prompt-rows".into())
        }
    };
    let total_ids = output_tokens
        .checked_mul(requests)
        .and_then(|outputs| prompt_ids.and_then(|prompts| prompts.checked_add(outputs)))
        .ok_or("--token-audit token count overflow")?;
    if requests == 0 || requests > MAX_TOKEN_AUDIT_REQUESTS || total_ids > MAX_TOKEN_AUDIT_IDS {
        return Err(format!(
            "--token-audit is bounded to {MAX_TOKEN_AUDIT_REQUESTS} requests and \
             {MAX_TOKEN_AUDIT_IDS} total prompt/output token IDs"
        )
        .into());
    }
    Ok(())
}

fn validate_parity_report_options(
    parity_report: bool,
    has_reproducible_input: bool,
    concurrency: usize,
    requests: usize,
    warmup_requests: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if parity_report
        && (!has_reproducible_input || concurrency != 1 || requests != 1 || warmup_requests != 0)
    {
        return Err(
            "--parity-report requires --prompt-ids or --random-input-len, --concurrency 1, \
             --requests 1, and --warmup-requests 0"
                .into(),
        );
    }
    Ok(())
}

fn parse_token_ids(raw: &str) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let ids = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::parse::<u32>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if ids.is_empty() {
        return Err("--prompt-ids must contain at least one token id".into());
    }
    Ok(ids)
}

fn parse_prefill_lengths(raw: &str) -> Result<Vec<usize>, Box<dyn std::error::Error>> {
    let lengths = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if lengths.is_empty() || lengths.contains(&0) {
        return Err("--prefill-lengths must contain positive lengths".into());
    }
    Ok(lengths)
}

async fn serve(
    assets: Vec<PathBuf>,
    asset_slugs: Vec<Option<String>>,
    served_model_name: Vec<String>,
    port: u16,
    bind: std::net::IpAddr,
    socket: Option<PathBuf>,
    control_bind: Option<std::net::SocketAddr>,
    executors: u32,
    trace: bool,
    mux_cfg: MuxConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let state = bringup_runtime(
        assets,
        asset_slugs,
        executors,
        trace,
        mux_cfg,
        served_model_name,
    )
    .await?;
    {
        let rt = plowrt::config::RuntimeConfig::get();
        let server = plowrt::serve::config::ServerReasoning::from_runtime(rt)?;
        let models: Vec<_> = state
            .registry
            .slugs()
            .into_iter()
            .filter_map(|s| state.registry.get(&s).ok().map(|b| (s, b)))
            .collect();
        plowrt::serve::config::install_chat_defaults(
            &server,
            rt.chat_defaults.as_deref(),
            &models,
            |name| {
                let slug = state
                    .registry
                    .resolve(name)
                    .unwrap_or_else(|| name.to_string());
                state.registry.get(&slug).ok().map(|b| (slug, b))
            },
        )?;
    }
    #[cfg(feature = "cuda")]
    {
        let state = Arc::clone(&state);
        tokio::task::spawn_blocking(move || -> Result<(), String> {
            plowrt::asr::serving::preload(&state).map_err(|e| e.to_string())?;
            plowrt::tts::serving::preload(&state)
        })
        .await??;
    }
    state
        .validate_standby_models()
        .map_err(std::io::Error::other)?;

    plowrt::serve::spawn_bucket_demand_log(Arc::clone(&state));
    let router = app(Arc::clone(&state));
    let shutdown_state = Arc::clone(&state);
    let shutdown_socket = socket.clone();
    let keys = &plowrt::config::RuntimeConfig::get().api_keys;
    plowrt::serve::auth::warn_if_open(bind, keys);

    // TCP listener: unchanged, always on.
    let tcp_addr = std::net::SocketAddr::from((bind, port));
    let tcp_listener = tokio::net::TcpListener::bind(tcp_addr).await?;
    tracing::info!(%tcp_addr, "plowrt serving OpenAI API over TCP");
    let tcp_router = plowrt::serve::auth::require(router.clone(), keys);
    let tcp_http = HttpConns::from_config("TCP");
    let mut conn_slots: Vec<(Arc<tokio::sync::Semaphore>, usize)> =
        tcp_http.slots().into_iter().collect();
    let tcp_task = tokio::spawn(async move {
        let svc = hyper_util::service::TowerToHyperService::new(tcp_router);
        loop {
            let permit = tcp_http.permit().await;
            let stream = match tcp_listener.accept().await {
                Ok((stream, _)) => stream,
                Err(e) => {
                    accept_failed("TCP", &e).await;
                    continue;
                }
            };
            // TCP_NODELAY: a streamed response is headers, then the first token as a SECOND small
            // write. With Nagle on, that write waits for the client's delayed ACK of the headers
            // (~40 ms) on a reused keep-alive connection, so any TTFT under 40 ms reads as ~42 ms no
            // matter how fast prefill is. Measured: 128-row prefill 28.7 ms on device, first chunk
            // 32.5 ms on a fresh connection, 42.3 ms from `vllm bench`'s pooled one.
            let _ = stream.set_nodelay(true);
            tcp_http.spawn(stream, svc.clone(), permit);
        }
    });

    // Optional UDS listener, with its own connection cap so a TCP flood cannot lock out the
    // privileged model control it also exposes.
    let uds_task = if let Some(path) = socket {
        // Clear a stale socket (previous crashed instance left it behind).
        if path.exists() {
            let _ = std::fs::remove_file(&path);
        }
        let uds_listener = tokio::net::UnixListener::bind(&path)?;
        // Only the owner should be able to talk to the socket by default.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perm = std::fs::Permissions::from_mode(0o600);
            std::fs::set_permissions(&path, perm)?;
        }
        tracing::info!(socket = %path.display(), "plowrt serving OpenAI API over UDS");
        let uds_router = plowrt::serve::auth::require(
            router
                .clone()
                .merge(plowrt::serve::admin_app(Arc::clone(&state))),
            keys,
        );
        let http = HttpConns::from_config("UDS");
        conn_slots.extend(http.slots());
        Some(tokio::spawn(async move {
            let svc = hyper_util::service::TowerToHyperService::new(uds_router);
            loop {
                let permit = http.permit().await;
                let stream = match uds_listener.accept().await {
                    Ok((stream, _)) => stream,
                    Err(e) => {
                        accept_failed("UDS", &e).await;
                        continue;
                    }
                };
                http.spawn(stream, svc.clone(), permit);
            }
        }))
    } else {
        None
    };

    // Optional TCP control listener: the privileged routes alone, for a platform on another
    // host. Never open — without an API key it refuses to start, whatever the bind address.
    let control_task = if let Some(addr) = control_bind {
        if keys.is_empty() {
            return Err("--control-bind needs an API key (--api-key / PLOW_API_KEYS): the model control plane is never open on TCP".into());
        }
        let listener = tokio::net::TcpListener::bind(addr).await?;
        tracing::info!(%addr, "plowrt serving model control over TCP");
        let control_router =
            plowrt::serve::auth::require(plowrt::serve::admin_app(Arc::clone(&state)), keys);
        let http = HttpConns::from_config("CTL");
        conn_slots.extend(http.slots());
        Some(tokio::spawn(async move {
            let svc = hyper_util::service::TowerToHyperService::new(control_router);
            loop {
                let permit = http.permit().await;
                let stream = match listener.accept().await {
                    Ok((stream, _)) => stream,
                    Err(e) => {
                        accept_failed("CTL", &e).await;
                        continue;
                    }
                };
                http.spawn(stream, svc.clone(), permit);
            }
        }))
    } else {
        None
    };

    // Run until a listener exits or SIGTERM/SIGINT arrives.
    let accept_loops: Vec<_> = std::iter::once(tcp_task.abort_handle())
        .chain(uds_task.as_ref().map(|t| t.abort_handle()))
        .chain(control_task.as_ref().map(|t| t.abort_handle()))
        .collect();
    let uds = async {
        match uds_task {
            Some(t) => t.await,
            None => std::future::pending().await,
        }
    };
    let control = async {
        match control_task {
            Some(t) => t.await,
            None => std::future::pending().await,
        }
    };
    let death_state = Arc::clone(&shutdown_state);
    let engine_death = async move {
        if !plowrt::config::RuntimeConfig::get().exit_on_engine_death {
            return std::future::pending().await;
        }
        loop {
            let (dead, _) = plowrt::serve::dead_engines(&death_state);
            if !dead.is_empty() {
                return dead;
            }
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        }
    };
    tokio::select! {
        r = tcp_task => { if let Err(e) = r { tracing::error!(error = %e, "TCP task join"); } }
        r = uds => { if let Err(e) = r { tracing::error!(error = %e, "UDS task join"); } }
        r = control => { if let Err(e) = r { tracing::error!(error = %e, "control task join"); } }
        dead = engine_death => {
            tracing::error!(dead = %dead.join(","), "engine dead: draining for at most 5 s, then exiting 1 for the supervisor to restart (--exit-on-engine-death)");
            shutdown_state.shutdown.send_replace(true);
            // A faulted context can leave a mux that never drains: the exit must not wait on it.
            let _ = tokio::time::timeout(std::time::Duration::from_secs(5), drain_for_shutdown(&shutdown_state)).await;
            if let Some(path) = shutdown_socket {
                let _ = std::fs::remove_file(path);
            }
            plowrt::serve::log_bucket_demand(&shutdown_state);
            log_library_attention_launches();
            plowrt::obs::logwriter::flush(LOG_FLUSH_TIMEOUT);
            std::process::exit(1);
        }
        signal = shutdown_signal() => {
            tracing::info!(signal, "shutdown: draining in-flight requests");
            // `/health` turns 503 and the ASR front refuses new work before the muxes drain.
            shutdown_state.shutdown.send_replace(true);
            drain_for_shutdown(&shutdown_state).await;
            for l in &accept_loops {
                l.abort();
            }
            flush_connections(&conn_slots, std::time::Duration::from_secs(2)).await;
            if let Some(path) = shutdown_socket {
                let _ = std::fs::remove_file(path);
            }
            tracing::info!("shutdown: drained");
            plowrt::serve::log_bucket_demand(&shutdown_state);
            log_library_attention_launches();
            plowrt::obs::logwriter::flush(LOG_FLUSH_TIMEOUT);
            // Engine threads and blocking tick tasks never finish on their own; the runtime's
            // drop would wait on them forever.
            std::process::exit(0);
        }
    }
    Ok(())
}

/// The served / fallback audit line at exit: the exit skips the engines' unload, which logs it.
fn log_library_attention_launches() {
    #[cfg(feature = "cuda")]
    if let Some((served, fallback)) =
        plowrt::exec::gpu::GpuEngine::library_attention_process_launches()
    {
        tracing::info!(served, fallback, "library prefill attention launches");
    }
}

/// `plowrt asr --port`: the cohort engine's routes over TCP and, optionally, a Unix socket, with
/// serve's connection limits and API keys. SIGTERM/SIGINT stops accepting, ends sessions still
/// receiving audio, and waits (`PLOW_DRAIN_TIMEOUT_MS`, 30 s) for submitted work to answer.
#[cfg(any(
    all(feature = "cpu", feature = "gguf"),
    all(feature = "metal", target_os = "macos"),
    feature = "cuda"
))]
async fn serve_asr(
    server: Arc<plowrt::asr::serving::AsrServer>,
    bind: std::net::IpAddr,
    port: u16,
    socket: Option<PathBuf>,
    websocket: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let keys = &plowrt::config::RuntimeConfig::get().api_keys;
    plowrt::serve::auth::warn_if_open(bind, keys);
    let router = plowrt::serve::auth::require(Arc::clone(&server).router(websocket), keys);
    let listener = tokio::net::TcpListener::bind((bind, port)).await?;
    tracing::info!(address = %listener.local_addr()?, websocket, "ASR server ready");
    let tcp = HttpConns::from_config("TCP");
    let mut slots: Vec<_> = tcp.slots().into_iter().collect();
    let svc = hyper_util::service::TowerToHyperService::new(router);
    let tcp_svc = svc.clone();
    let mut accept = vec![tokio::spawn(async move {
        loop {
            let permit = tcp.permit().await;
            match listener.accept().await {
                Ok((stream, _)) => {
                    let _ = stream.set_nodelay(true);
                    tcp.spawn(stream, tcp_svc.clone(), permit);
                }
                Err(e) => accept_failed("TCP", &e).await,
            }
        }
    })];
    if let Some(path) = &socket {
        if path.exists() {
            let _ = std::fs::remove_file(path);
        }
        let uds = tokio::net::UnixListener::bind(path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
        }
        tracing::info!(socket = %path.display(), "ASR server listening on UDS");
        let http = HttpConns::from_config("UDS");
        slots.extend(http.slots());
        accept.push(tokio::spawn(async move {
            loop {
                let permit = http.permit().await;
                match uds.accept().await {
                    Ok((stream, _)) => http.spawn(stream, svc.clone(), permit),
                    Err(e) => accept_failed("UDS", &e).await,
                }
            }
        }));
    }
    let signal = shutdown_signal().await;
    tracing::info!(signal, "shutdown: draining ASR work");
    server.begin_shutdown();
    for task in &accept {
        task.abort();
    }
    let deadline = tokio::time::Instant::now()
        + std::time::Duration::from_millis(
            plowrt::config::RuntimeConfig::get()
                .drain_timeout_ms()
                .unwrap_or(30_000),
        );
    while !server.idle() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    flush_connections(&slots, std::time::Duration::from_secs(2)).await;
    if let Some(path) = socket {
        let _ = std::fs::remove_file(path);
    }
    tracing::info!(drained = server.idle(), "shutdown: done");
    plowrt::obs::logwriter::flush(LOG_FLUSH_TIMEOUT);
    // The engine thread never returns on its own.
    std::process::exit(0);
}

/// Per-listener HTTP connection handling: hyper's header-read timeout (which also ends an idle
/// keep-alive connection) and a cap on open connections.
struct HttpConns {
    builder: Arc<hyper_util::server::conn::auto::Builder<hyper_util::rt::TokioExecutor>>,
    open: Option<Arc<tokio::sync::Semaphore>>,
}

impl HttpConns {
    fn from_config(listener: &str) -> Self {
        let rt = plowrt::config::RuntimeConfig::get();
        Self::new(
            listener,
            rt.http_header_timeout_ms.unwrap_or(30_000),
            rt.http_max_connections.unwrap_or(4096),
        )
    }

    fn new(listener: &str, header_ms: u64, max: usize) -> Self {
        let mut builder =
            hyper_util::server::conn::auto::Builder::new(hyper_util::rt::TokioExecutor::new());
        builder
            .http1()
            .timer(hyper_util::rt::TokioTimer::new())
            .header_read_timeout(
                (header_ms > 0).then(|| std::time::Duration::from_millis(header_ms)),
            );
        tracing::info!(
            listener,
            header_timeout_ms = header_ms,
            max_connections = max,
            "HTTP connection limits"
        );
        HttpConns {
            builder: Arc::new(builder),
            open: (max > 0).then(|| {
                Arc::new(tokio::sync::Semaphore::new(
                    max.min(tokio::sync::Semaphore::MAX_PERMITS),
                ))
            }),
        }
    }

    /// The connection slots and their count, for the shutdown flush.
    fn slots(&self) -> Option<(Arc<tokio::sync::Semaphore>, usize)> {
        self.open
            .as_ref()
            .map(|s| (Arc::clone(s), s.available_permits()))
    }

    /// Wait for a free connection slot; at the cap the listener stops accepting.
    async fn permit(&self) -> Option<tokio::sync::OwnedSemaphorePermit> {
        match &self.open {
            Some(open) => Arc::clone(open).acquire_owned().await.ok(),
            None => None,
        }
    }

    fn spawn<I>(
        &self,
        io: I,
        svc: hyper_util::service::TowerToHyperService<axum::Router>,
        permit: Option<tokio::sync::OwnedSemaphorePermit>,
    ) where
        I: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
    {
        let builder = Arc::clone(&self.builder);
        tokio::spawn(async move {
            let _permit = permit;
            // Upgrades: the ASR websocket route.
            if let Err(e) = builder
                .serve_connection_with_upgrades(hyper_util::rt::TokioIo::new(io), svc)
                .await
            {
                tracing::debug!(error = %e, "HTTP connection ended");
            }
        });
    }
}

#[cfg(test)]
mod http_conn_tests {
    use super::HttpConns;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn server(http: HttpConns) -> std::net::SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let svc = hyper_util::service::TowerToHyperService::new(
            axum::Router::new().route("/", axum::routing::get(|| async { "ok" })),
        );
        tokio::spawn(async move {
            loop {
                let permit = http.permit().await;
                let (stream, _) = listener.accept().await.unwrap();
                http.spawn(stream, svc.clone(), permit);
            }
        });
        addr
    }

    /// A client that never finishes its request head is dropped at the header timeout, and an
    /// idle keep-alive connection after a served request is too.
    #[tokio::test]
    async fn a_silent_or_idle_connection_is_closed_at_the_header_timeout() {
        let addr = server(HttpConns::new("test", 100, 16)).await;
        let mut slow = tokio::net::TcpStream::connect(addr).await.unwrap();
        slow.write_all(b"GET / HTTP/1.1\r\nHost: x\r\n")
            .await
            .unwrap();
        let mut buf = Vec::new();
        let read = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            slow.read_to_end(&mut buf),
        )
        .await;
        assert!(read.is_ok(), "the half-sent request was not cut");

        let mut idle = tokio::net::TcpStream::connect(addr).await.unwrap();
        idle.write_all(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
            .await
            .unwrap();
        let read = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            idle.read_to_end(&mut buf),
        )
        .await;
        assert!(
            read.is_ok(),
            "the idle keep-alive connection was not closed"
        );
        assert!(String::from_utf8_lossy(&buf).contains("200 OK"));
    }

    /// At the cap the next connection is not served until one closes.
    #[tokio::test]
    async fn connections_past_the_cap_wait_for_a_free_slot() {
        let addr = server(HttpConns::new("test", 0, 1)).await;
        let first = tokio::net::TcpStream::connect(addr).await.unwrap();
        let mut second = tokio::net::TcpStream::connect(addr).await.unwrap();
        second
            .write_all(b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut buf = Vec::new();
        let early = tokio::time::timeout(
            std::time::Duration::from_millis(200),
            second.read_to_end(&mut buf),
        )
        .await;
        assert!(early.is_err(), "served past the cap");
        drop(first);
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            second.read_to_end(&mut buf),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(String::from_utf8_lossy(&buf).contains("200 OK"));
    }
}

async fn accept_failed(listener: &str, e: &std::io::Error) {
    use std::io::ErrorKind::{ConnectionAborted, ConnectionRefused, ConnectionReset};
    if matches!(
        e.kind(),
        ConnectionAborted | ConnectionRefused | ConnectionReset
    ) {
        return;
    }
    // EMFILE and friends persist; retrying at once spins a core and floods the log.
    tracing::warn!(listener, error = %e, "accept failed");
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
}

async fn shutdown_signal() -> &'static str {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let (Ok(mut term), Ok(mut int)) = (
            signal(SignalKind::terminate()),
            signal(SignalKind::interrupt()),
        ) else {
            return std::future::pending().await;
        };
        tokio::select! {
            _ = term.recv() => "SIGTERM",
            _ = int.recv() => "SIGINT",
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
        "ctrl-c"
    }
}

/// After the drain the muxes have queued every final chunk, but the connection tasks may not have
/// written them yet: wait until every connection closed, or `grace` (an idle keep-alive connection
/// holds its slot until the header timeout). Without a connection cap there is nothing to count.
async fn flush_connections(
    slots: &[(Arc<tokio::sync::Semaphore>, usize)],
    grace: std::time::Duration,
) {
    let deadline = tokio::time::Instant::now() + grace;
    if slots.is_empty() {
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        return;
    }
    while tokio::time::Instant::now() < deadline
        && slots.iter().any(|(s, max)| s.available_permits() < *max)
    {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
}

/// Stop admitting and let live generations finish, bounded by `PLOW_DRAIN_TIMEOUT_MS` (30 s
/// when unset), then close whatever is still running with what it produced.
async fn drain_for_shutdown(state: &Arc<AppState>) {
    let deadline = std::time::Duration::from_millis(
        plowrt::config::RuntimeConfig::get()
            .drain_timeout_ms()
            .unwrap_or(30_000),
    );
    let muxes = state.all_muxes();
    let started = tokio::time::Instant::now();
    futures::future::join_all(muxes.into_iter().map(|mux| async move {
        if tokio::time::timeout(deadline, mux.drain()).await.is_err() {
            mux.preempt().await;
        }
    }))
    .await;
    #[cfg(feature = "cuda")]
    while !plowrt::asr::serving::packet_models_idle() && started.elapsed() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}
