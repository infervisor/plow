//! `plowc` — compile a model or network into runtime packet streams for a GPU.
//!
//! The egglog rewriting stage does not lower packets. On the devblob path its
//! extracted graph now supplies a fail-closed semantic-coverage gate over the
//! finished GPU program: only rewrite/opcode mappings proved exact are counted,
//! and emission is rejected if devgen no longer carries their required ops.
//! `rewrite_applied` remains zero; existing packet fusions are hand-written.
//!
//! This is stated here, at the driver's front door, because the log line alone
//! ("egglog fusion analysis … fusions_found=662") was read as a compiler pass
//! reporting its work, and quoted as such.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use devgen::emit_config::EmitConfig;
#[cfg(feature = "tuner")]
use plowc::tune::{self, TuneAction, TuneOptions};
use plowc::{net::NetConfig, Options, Parallel, Report, Source};
use schedule::Phase;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

mod fusion_coverage;

#[derive(Parser, Debug)]
#[command(
    name = "plowc",
    about = "plow compiler: model/network → packet streams for a hardware spec",
    version,
    disable_version_flag = true
)]
struct Cli {
    /// Print version information
    #[arg(
        short = 'v',
        short_alias = 'V',
        long = "version",
        action = clap::ArgAction::Version,
        help = "Print version information (-v, -V, --version)"
    )]
    version: Option<bool>,

    /// Optional subcommand. With none, `plowc` compiles, exactly as before —
    /// every existing invocation keeps working unchanged.
    #[command(subcommand)]
    cmd: Option<Cmd>,

    /// HuggingFace model id (resolved over the network), e.g. `Qwen/Qwen3-4B`.
    #[arg(long, conflicts_with_all = ["net", "hf_dir"])]
    model: Option<String>,

    /// Path to a plow-native network JSON (offline).
    #[arg(long, conflicts_with_all = ["model", "hf_dir"])]
    net: Option<PathBuf>,

    /// Path to a local HuggingFace model directory containing config.json and
    /// safetensors. Compiles the full N-layer model (Option A unroll) with
    /// checkpoint-matching weight names, validated against the safetensors.
    #[arg(long, conflicts_with_all = ["model", "net"])]
    hf_dir: Option<PathBuf>,

    /// A GGUF model, compiled like `--hf-dir`: a `.gguf` file, a directory holding one, or a
    /// HuggingFace repository `org/name[:file-or-quantization]` (e.g.
    /// `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`; default `Q4_K_M`). Its weights are dequantized once
    /// into a BF16 safetensors checkpoint under `plow-gguf/` beside the file.
    #[arg(long, conflicts_with_all = ["model", "net", "hf_dir"])]
    gguf: Option<String>,

    /// The `model` id `plowrt serve` registers the bundle under (written to `weights.json`).
    /// Default: the HF repo id when `--hf-dir` is a hub-cache snapshot, else the network slug.
    #[arg(long)]
    served_name: Option<String>,

    /// Bucket preset: quick (2×2), default (3×3), serve (5×5 crossed), longctx (3×4).
    /// Overrides --batch and --seq when provided.
    #[arg(long, value_enum)]
    preset: Option<Preset>,

    /// Replay the emit knobs recorded in a previous `build.json`.
    ///
    /// Reads that manifest's `emit_config.replay` and applies it to the environment before
    /// parsing, so an explicitly given flag still wins over the recorded value. Only knobs the
    /// recorded build actually set are applied; its defaults are left to this tree's defaults
    /// on purpose, so a replay picks up a promoted default rather than pinning an old one.
    #[arg(long, value_name = "BUILD_JSON")]
    replay_knobs: Option<PathBuf>,

    /// GPU spec name or short alias (e.g. `rtx6000pro`, `h100`, `mi350`), or a CPU part for the
    /// plowrt CPU engine (`xeon6975p`). Run with `--list-gpus` to see all recognized names.
    #[arg(long, default_value = "H100 SXM5")]
    gpu: String,

    /// Print the full list of recognized GPU names and aliases, then exit.
    #[arg(long, default_value_t = false)]
    list_gpus: bool,

    /// Number of GPUs.
    #[arg(long, default_value_t = 1)]
    num_gpus: usize,

    /// Apple SoC unit shares, e.g. `gpu:0.7,cpu:0.3` or `gpu:1,ane:0` (rung 3 of the Apple
    /// plan): the compiler's `Soc::heterogeneous` weights. Take them from a measurement
    /// (`plowrt` example `apple_calibrate`); a zero share drops the unit.
    #[arg(long)]
    unit_shares: Option<String>,

    /// Parallel strategy across the GPUs.
    #[arg(long, value_enum, default_value_t = Parallel::Tp)]
    parallel: Parallel,

    /// Batch sizes to compile a bucket for (comma-separated).
    #[arg(long, value_delimiter = ',', default_value = "1,4,8")]
    batch: Vec<i64>,

    /// Sequence lengths to compile a bucket for (comma-separated).
    #[arg(long, value_delimiter = ',', default_value = "512,2048,8192")]
    seq: Vec<i64>,

    /// Which phase(s) to compile.
    #[arg(long, value_enum, default_value_t = PhaseArg::Both)]
    phase: PhaseArg,

    /// SRAM page size in KiB.
    #[arg(long, default_value_t = 16)]
    page_kib: u64,

    /// Output directory for the `.pkt` streams and `weights.json`.
    /// Defaults to `plow-out/<model-slug>/` when using --hf-dir.
    #[arg(long)]
    out: Option<PathBuf>,

    /// Artifact form to emit:
    ///   * `devblob` (default with --hf-dir) — a single PLOWDEV `model.pkt`
    ///     the GPU runtime executes, plus a servable `weights.json`. Replaces
    ///     the deprecated `gemma4` binary; the `PLOW_*` emit knobs (FP8,
    ///     PLOW_BLOCK, PLOW_UNISEG, …) are honored exactly as before;
    ///   * `packets` (default with --net/--model) — scheduled `.pkt` bucket
    ///     streams + manifest, run on the CPU reference interpreter /
    ///     simulator;
    ///   * `devblob+cubin` — as `devblob`, then BUILD the interpreter object
    ///     from the manifest it just wrote (`.cubin`, or `<out>/hsaco/*.elf` for
    ///     gfx942/gfx1201). Opt-in, and only this form needs a GPU toolkit:
    ///     `devblob` alone still requires none, so the shipped binaries keep
    ///     working against prebuilt assets.
    #[arg(long, value_enum)]
    emit: Option<EmitKind>,

    /// devblob only: target ISA recorded in `build.json` (`sm_120a`, `sm_90a`,
    /// `gfx950`, `amx`/`avx512` for the CPU engine, …), and the arch `--emit devblob+cubin`
    /// builds for.
    ///
    /// METADATA for the packet itself — it does not change a single emitted byte.
    /// The manifest names opcodes, shapes and rules; mapping those to a
    /// toolchain's flags is the backend's job (nvcc → .cubin, hipcc → .hsaco).
    #[arg(long, default_value = "sm_120a")]
    arch: String,

    /// devblob only: max context tokens the program is compiled for.
    #[arg(long, default_value_t = 131072)]
    max_ctx: u32,

    /// devblob only: target executor (SM/CU) count. 0 = use the `--gpu`
    /// spec's `sm_count`.
    #[arg(long, default_value_t = 0)]
    n_cu: u32,

    /// devblob only: `--block l` or `l..r` — emit a single block (env
    /// `PLOW_BLOCK` is the fallback, unchanged).
    #[arg(long)]
    block: Option<String>,

    /// devblob+cubin: force segmented prefill cubins (_pfseg, _pfgemm).
    /// Segmented packet manifests select these objects automatically.
    #[arg(long)]
    segmented: bool,

    /// devblob only: expand the RoPE tables into the blob's init section instead
    /// of carrying them as recipes the runtime materialises at load.
    ///
    /// The default (recipes, a v7 blob) is the difference between a ~430 MB and a
    /// ~25 MB Gemma-4 `model.pkt` at the default `--max-ctx`, and costs nothing at
    /// run time — `plowrt` regenerates the identical bytes host-side while the
    /// weights upload.
    ///
    /// Pass this for the C host harnesses under `runtime/tests/` (the gfx950 /
    /// sm_120 drivers): they read the init section directly and reject a v7 magic.
    #[arg(long)]
    no_rope_gen: bool,

    /// devblob only: embed an interpreter cubin as a blob section (the former
    /// `gemma4 --embed-cubin`). The runtime loads it from the blob itself.
    #[arg(long)]
    embed_cubin: Option<String>,

    /// devblob only: embed an interpreter hsaco as a blob section (the former
    /// `gemma4 --embed-hsaco`).
    #[arg(long)]
    embed_hsaco: Option<String>,

    /// Disable the Lean ORDERING CERTIFICATE (on by default). Affects only
    /// verification — `--lean-oracle` is a separate switch and keeps running.
    ///
    /// On, each bucket's `(schedule, address_map)` goes to the `plow_verify`
    /// CLI; a REJECTION fails the compile. No usable verifier on this machine
    /// is a warning and a skip, recorded in `build.json` as
    /// `lean.verified: false` with a reason. Binary located via
    /// `PLOW_VERIFY_BIN` or `lean-plow/.lake/build/bin/plow_verify`.
    ///
    /// ONE SWITCH PER SUBSYSTEM, deliberately: an earlier design had both
    /// `--lean-verify` and `--no-lean-verify` bound to two fields, which made
    /// the positive flag a no-op and let the negative one silently disable the
    /// oracle as well.
    /// DEFAULT-ON IS BACKED OUT PENDING AN OPEN REJECTION. Turning it on made
    /// `plowc` refuse to compile Gemma-4-12B at all:
    ///
    ///   gemma4-12b: compile failed: lean verifier rejected bucket `decode_b1_s1`:
    ///   reader/writer sets overlap — strict AddressMapSound not derivable
    ///
    /// That is the gate WORKING — a `plow_verify` binary is present on the
    /// gfx950 box, so the degrade path never ran and the verifier delivered a
    /// real verdict. But it is unresolved: either Gemma-4-12B's decode program
    /// genuinely aliases a reader and a writer (this codebase's signature defect
    /// class — 14 found, every one fluent-but-wrong rather than crashing), or
    /// `AddressMapSound` is too strict for a legitimate in-place op such as a
    /// residual accumulate or KV-ring reuse.
    ///
    /// Until that is settled the flag ships OFF, because the alternative —
    /// downgrading a genuine rejection to a warning — is exactly the
    /// silently-skipped-gate failure the manifest `lean` block was added to
    /// prevent. Opt in with `--lean-verify`; a rejection is still fatal there,
    /// and everything else from that work (the manifest record, the degrade on
    /// a missing binary, and the fix for the GLM/Kimi/DeepSeek early-returns
    /// that were dropping the hook entirely) is unconditional and stays on.
    ///
    /// SCOPE OF THE BACK-OUT NARROWED 2026-08-10: the paragraph above is about
    /// the SCHEDULE (per-bucket) path, which is where AddressMapSound runs and
    /// where Gemma-4-12B rejects. The DEVBLOB path has its own defaulted
    /// switch below (`--lean-verify-devblob`). This flag still force-enables
    /// both paths.
    #[arg(long = "lean-verify", action = clap::ArgAction::SetTrue)]
    lean_verify: bool,

    /// Lean ordering certificate on the DEVBLOB path — ON by default
    /// (`--lean-verify-devblob=false` to disable). Default-on is safe here and
    /// not on the schedule path: this path's checkpoint-D form (GQ order
    /// topological over counter edges) passes every GLM-5.2 program, a missing
    /// or unrunnable `plow_verify` degrades to a recorded skip, and a
    /// REJECTION aborts the emit — a bug caught, never downgraded.
    #[arg(long = "lean-verify-devblob", default_value_t = true,
          action = clap::ArgAction::Set, num_args = 0..=1,
          require_equals = true, default_missing_value = "true")]
    lean_verify_devblob: bool,

    /// Lean performance oracle on the DEVBLOB path — ON by default
    /// (`--lean-oracle-devblob=false` to disable). Read-only: a log line and a
    /// manifest record; the decode lower bound stays labeled certified=false
    /// (analytical, no proof object attached on this path).
    #[arg(long = "lean-oracle-devblob", default_value_t = true,
          action = clap::ArgAction::Set, num_args = 0..=1,
          require_equals = true, default_missing_value = "true")]
    lean_oracle_devblob: bool,

    /// Bundle qualification after a devblob emit (`plowc qualify` over the written packets),
    /// recorded in `build.json` `lean.bundle_qualification`. `strict` also fails the emit on any
    /// gap; campaign builds of a production recipe (`recipes/infervisor`) pass it.
    #[arg(long = "lean-qualify", value_enum, default_value_t = LeanQualify::Report)]
    lean_qualify: LeanQualify,

    /// Skip checkpoint K, the knob-consistency certificate. On by default: a rejection, or no
    /// runnable `plow_verify`, fails the emit. Bring-up only: `build.json` records
    /// `knobs.K = "skipped"`: plowrt serves it with a warning, `scripts/freeze_serving_set.sh`
    /// refuses to freeze it.
    #[arg(long, default_value_t = false)]
    no_knob_verify: bool,

    /// Drop counters already covered by resource-order (§8.1 counter
    /// elimination). Provably safe by the DAG-side theorem; combined with
    /// `--lean-verify`, the reduced schedule is cross-checked per bucket.
    #[arg(long, default_value_t = false)]
    counter_elim: bool,

    /// Narrow `IntraGpu` counter scopes to `IntraSm` when the actual runtime
    /// placement puts every producer and consumer on the same SM (§8.2).
    /// Safe by construction: `Scope` is a runtime memory-visibility flag,
    /// not part of the ordering semantics.
    #[arg(long, default_value_t = false)]
    scope_narrow: bool,

    /// Hoist DMA-in tasks past unrelated compute in each resource stream
    /// (§8.3). Improves compute/DMA overlap on memory-bound workloads.
    #[arg(long, default_value_t = false)]
    prefetch: bool,

    /// Run the §8.5 SRAM temporal-fit pass: promotes temporally-disjoint
    /// handoffs back to same-SM SRAM and reschedules (changes the emitted
    /// schedule; logs accepted/rejected candidates).
    #[arg(long, default_value_t = false)]
    sram_fit: bool,

    /// Target Intel CPU architecture profile or auto-detection:
    /// e.g. `auto` (probed via sysfs /dev/pseudo_lock_*), `xeon6` (Granite Rapids / Sierra Forest),
    /// `xeon5` (Emerald Rapids), `xeon4` (Sapphire Rapids), `client` (Arrow Lake / Raptor Lake).
    #[arg(long, default_value = "auto")]
    intel_cpu: String,

    /// Override L2 Pseudo-Lock SRAM budget in KiB for packet rung scheduling (0 = auto-detect).
    #[arg(long, default_value_t = 0)]
    l2_sram_kib: u64,

    /// Override L3 Pseudo-Lock SRAM budget in MiB for KV-cache and weights (0 = auto-detect).
    #[arg(long, default_value_t = 0)]
    l3_sram_mib: u64,

    /// Avoid SMT hyperthread thrashing on Intel AMX/AVX-512 targets (default true).
    #[arg(long, default_value_t = true)]
    no_smt: bool,

    /// Disable the Lean PERFORMANCE ORACLE (on by default). Affects only the
    /// oracle — the ordering certificate keeps running unless you also pass
    /// `--no-lean-verify`.
    ///
    /// On, `plow_verify` is queried for provably-optimal counter granularity,
    /// prefetch depth, and lower bounds; Rust heuristics take over when the
    /// binary is unavailable. On the devblob path the decode lower bound comes
    /// back WITHOUT a certificate (the log line reports `certified=false`) —
    /// treat it as analytical.
    /// OFF by default for the same reason as `--lean-verify` above: both share
    /// the `plow_verify` binary, and shipping the oracle on while verification
    /// is backed out would give a compile that consults the verifier but
    /// ignores its verdict. Opt in with `--lean-oracle`.
    #[arg(long = "lean-oracle", action = clap::ArgAction::SetTrue)]
    lean_oracle: bool,

    /// §P Emit a host-executor SAMPLE packet at the tail of every decode bucket
    /// (logits → token id, gated on the output-stage counter). Decode-only.
    #[arg(long, default_value_t = false)]
    emit_sample: bool,

    /// §P Emit a host TOKENIZE packet at the graph head (text/ids → tokens).
    #[arg(long, default_value_t = false)]
    emit_tokenize: bool,

    /// Experiment: fuse structurally matched same-input linear pairs into one
    /// multi-output GPU packet. Full-graph analysis must establish the match.
    #[arg(long, default_value_t = false)]
    experiment_parallel_linear2: bool,

    /// Emit a Chrome Trace Event Format JSON per bucket
    /// (`{stem}.trace.json`) showing every scheduled task as a duration
    /// event on its resource lane (SM / DMA / DPU / Host). Load in
    /// `chrome://tracing` or `ui.perfetto.dev`.
    #[arg(long, default_value_t = false)]
    emit_trace: bool,

    /// Tokens per KV cache block (paging size, à la vLLM). The compiler
    /// reports this in `weights.json` + reserves an initial block count in
    /// the address map; the runtime grows the KV region by allocating
    /// further blocks past the reserved range as sequences extend.
    #[arg(long, default_value_t = 256)]
    kv_block_tokens: i64,

    /// Initial number of KV blocks reserved in the compiled address map. 0
    /// means "auto-size from the largest bucket's prefill length".
    #[arg(long, default_value_t = 0)]
    kv_initial_blocks: i64,

    /// Rank tiles with the analytical cost model alone, ignoring the probed
    /// kernel inventory and any measurements.
    ///
    /// The escape hatch: use it when a probe is wrong, the vendor toolchain is
    /// missing, or a build must be reproduced exactly as it was before the
    /// tuner existed. The compiled output is identical to the pre-tuner
    /// compiler.
    #[arg(long, default_value_t = false)]
    no_tuning: bool,

    /// Tuning database root to read qualified measurements from. Omit to use
    /// the capability filter without measurements.
    #[arg(long)]
    tuning_db: Option<PathBuf>,

    /// Override weight dtype for GEMM projections. Accepts "bf16", "fp8", or
    /// "auto" (infer from config.json's torch_dtype / quantization_config).
    /// Default: "auto". Norms/embed/activations always remain BF16.
    #[arg(long, default_value = "auto")]
    weight_dtype: String,

    /// Emit-time configuration knobs (precision, fusion, placement, etc.).
    /// Each field also reads its `PLOW_*` env var as a fallback.
    #[command(flatten)]
    emit_cfg: EmitConfig,
}

impl Cli {
    /// `--emit` with its context-dependent default: `devblob` when compiling a
    /// checkpoint (`--hf-dir`), `packets` for the `--net`/`--model` simulator
    /// flows (devblob requires a checkpoint).
    fn emit(&self) -> EmitKind {
        self.emit.unwrap_or(if self.hf_dir.is_some() {
            EmitKind::Devblob
        } else {
            EmitKind::Packets
        })
    }
}

/// Bucket presets control the batch×seq grid.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum Preset {
    /// Minimal: 2×2×2 = 8 buckets (fast iteration).
    Quick,
    /// Conservative: 3×3×2 = 18 buckets.
    Default,
    /// Full crossed ladder: 5×5×2 = 50 buckets (production serving).
    Serve,
    /// Long-context focus: 3×4×2 = 24 buckets (short+long seq, crossed batch).
    Longctx,
}

impl Preset {
    fn batches(self) -> Vec<i64> {
        match self {
            Preset::Quick => vec![1, 8],
            Preset::Default => vec![1, 4, 8],
            Preset::Serve => vec![1, 2, 4, 8, 16],
            Preset::Longctx => vec![1, 4, 8],
        }
    }
    fn seqs(self) -> Vec<i64> {
        match self {
            Preset::Quick => vec![512, 2048],
            Preset::Default => vec![512, 2048, 8192],
            Preset::Serve => vec![128, 512, 2048, 8192, 32768],
            Preset::Longctx => vec![512, 2048, 8192, 32768],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum LeanQualify {
    Report,
    Strict,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum PhaseArg {
    Prefill,
    Decode,
    Both,
}

/// What kind of artifact `plowc` writes. See `Cli::emit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum EmitKind {
    /// Scheduled `.pkt` bucket streams + manifest (the `--net`/`--model`
    /// default).
    Packets,
    /// A single PLOWDEV device blob the GPU runtime executes.
    Devblob,
    /// [`EmitKind::Devblob`] plus the interpreter object built from the
    /// manifest's own `requires` + `recommends`.
    ///
    /// Deliberately opt-in. The README advertises that "no CUDA toolkit is
    /// required at compile time … prebuilt binaries ship with assets", and that
    /// stays true: `devblob` behaves exactly as before and never looks for a
    /// toolchain. Only this variant does, and it says so clearly when one is
    /// absent rather than failing somewhere inside cmake.
    #[value(name = "devblob+cubin")]
    DevblobCubin,
}

impl PhaseArg {
    fn phases(self) -> Vec<Phase> {
        match self {
            PhaseArg::Prefill => vec![Phase::Prefill],
            PhaseArg::Decode => vec![Phase::Decode],
            PhaseArg::Both => vec![Phase::Prefill, Phase::Decode],
        }
    }
}

/// Subcommands. `compile` stays the default with no subcommand at all, so this
/// is additive to the existing CLI rather than a break.
#[derive(Subcommand, Debug)]
enum Cmd {
    /// Inspect and calibrate kernel selection for a hardware target.
    ///
    /// Deliberately separate from compiling: `compile` may read qualified
    /// tuning records but must never write them, or a build could calibrate
    /// itself against its own output.
    Tune(TuneCli),

    /// Serve an interactive dataflow visualization of the nn-graph in the browser.
    ///
    /// Builds the symbolic operator graph from a HuggingFace `config.json`
    /// (via `--hf-dir`) or from a plow-native network JSON (via `--net`),
    /// then serves a self-contained HTML viewer on a local port. The viewer
    /// shows every tensor, shape, and op in a navigable DAG layout.
    ///
    /// ```text
    /// plowc --hf-dir /path/to/kimi-k3 viz --port 8384
    /// ```
    Viz(VizCli),

    /// Checkpoint S for one knob: emit the recipe given by the flags BEFORE the word
    /// `knob-scope` with the knob at each of two values, then compare the packets against the
    /// knob's declared scope with `plowrt knob-scope`.
    ///
    /// ```text
    /// plowc --hf-dir <ckpt> ... --replay-knobs <build.json> knob-scope \
    ///     --knob emit.glm_pf_small_cus --values ,auto
    /// ```
    ///
    /// A runtime knob (`rt.*`) emits once and compares the route of `--workload`.
    KnobScope(KnobScopeCli),

    /// Weight-stationary pipeline stage plan for a CPU socket cluster: pack the decoder's BF16 weights into
    /// stages of `--cores x --l2-weight-kib` (whole layers, several layers or row slices of one), with the
    /// calibrated per-stage time. Writes the plan JSON and prints one line per stage.
    ///
    /// ```text
    /// plowc --hf-dir <ckpt> stage-plan --cores 90 --batch 16 --ctx 16384 --out stage_plan.json
    /// ```
    StagePlan(StagePlanCli),

    /// Lean receipt qualification of a bundle directory (every `*.pkt`) or one packet: derives
    /// the required obligations from the packet, matches receipts, checks verifier approval and
    /// (unless `--no-replay`) replays them. CPU only. Exits non-zero when a packet does not
    /// qualify.
    ///
    /// ```text
    /// plowc qualify <assets-dir|model.pkt> [--format json]
    /// ```
    Qualify(QualifyCli),

    /// On-device checks for a TPU kernel catalog (`scripts/gen_kernels/tpu/harvest.py` output):
    /// per card, a stateless program that runs the kernel and the plain statement of the same
    /// math and reports the deviation. Writes `check-<card>.mlir` and its signature; a card
    /// whose kernel has no check written is listed and skipped.
    ///
    /// ```text
    /// plowc tpu-cards --catalog <cards dir> --out <dir>
    /// ```
    TpuCards(TpuCardsCli),

    /// Emit a checkpoint's TPU programs as StableHLO modules with their signatures. Without
    /// `--catalog` it writes `requests.json`, the kernel cards the programs need
    /// (`scripts/gen_kernels/tpu/harvest.py requests.json <cards dir>` makes them); with it,
    /// the programs: `swap`, `copy`, the decode steps, the prefill chunks and the mixed
    /// launches.
    ///
    /// ```text
    /// plowc --hf-dir <ckpt> tpu-emit --slots 20 --ctx 12288 --prefill 128,1024 --decode 1,8 --out <dir> [--catalog <cards dir>]
    /// ```
    TpuEmit(TpuEmitCli),

    /// Emit one checkpoint-backed acoustic or decoder block for roofline measurement.
    #[command(visible_alias = "tpu-encoder-block")]
    TpuAsrBlock {
        #[arg(long)]
        layer: usize,
        /// Encoder rows after convolutional subsampling.
        #[arg(long)]
        rows: u32,
        /// Measure a decoder block with this cache capacity.
        #[arg(long, conflicts_with = "stage")]
        decoder_ctx: Option<u32>,
        /// Independent requests per decode launch.
        #[arg(long, requires = "decoder_ctx", default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
        decode_slots: u32,
        /// Cross-attention memory length for a decoder block.
        #[arg(long, requires = "decoder_ctx", default_value_t = 0)]
        audio_rows: u32,
        /// Isolate a residual stage for profiling: attention, ff (Qwen), ff1, conv, ff2 (Cohere).
        #[arg(long)]
        stage: Option<String>,
        /// Harvested scalar self-attention kernel catalog.
        #[arg(long, requires = "decoder_ctx")]
        catalog: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },

    /// Emit a complete bf16 speech pipeline: encoder windows, prefill and greedy decode.
    TpuAsrEmit {
        /// Mel frames per encoder launch (the full attention window for an audio-token model).
        #[arg(long)]
        frames: u32,
        /// Optional shorter mel capacities sharing the full encoder output ABI.
        #[arg(long, value_delimiter = ',')]
        encoder_rungs: Vec<u32>,
        /// Emit a parallel one-token program for this many independent requests.
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
        decode_slots: u32,
        /// Additional packed decoder widths between the standard power-of-two rungs.
        #[arg(long, value_delimiter = ',')]
        decode_rungs: Vec<u32>,
        /// Consecutive greedy tokens to return from a single-request decoder launch.
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
        greedy_steps: u32,
        /// Stop a multi-token scalar launch when the generated token ends the utterance.
        #[arg(long)]
        greedy_early_stop: bool,
        /// Harvested scalar self-attention kernel catalog.
        #[arg(long)]
        catalog: Option<PathBuf>,
        #[arg(long, default_value_t = 1024)]
        ctx: u32,
        #[arg(long, value_delimiter = ',', default_value = "1,64")]
        rows: Vec<u32>,
        #[arg(long)]
        out: PathBuf,
    },

    /// Compile every emitted module in a directory to a serialized TPU executable through
    /// `libtpu.so`, and write the directory's build record (`objects.json`). Needs the chip;
    /// a module whose executable is current is skipped.
    ///
    /// ```text
    /// plowc tpu-build --lib <libtpu.so> --dir <dir>
    /// ```
    #[cfg(feature = "tpu")]
    TpuBuild(TpuBuildCli),
}

#[cfg(feature = "tpu")]
#[derive(Args, Debug)]
struct TpuBuildCli {
    #[arg(long)]
    lib: PathBuf,
    #[arg(long)]
    dir: PathBuf,
}

#[cfg(feature = "tpu")]
fn run_tpu_build(c: &TpuBuildCli) -> Result<(), String> {
    let set = plowc::tpu_build::build_dir(&c.lib, &c.dir, |b| match b.seconds {
        Some(s) => println!("{}: {s:.1} s, {} bytes", b.program, b.bytes),
        None => println!("{}: current", b.program),
    })?;
    println!(
        "{} objects for {:?}",
        set.objects.len(),
        set.key.platform_version
    );
    Ok(())
}

#[derive(Args, Debug)]
struct TpuEmitCli {
    /// Sequence slots every cache holds, or `auto`: as many as fit beside the weights and the
    /// widest prefill chunk's temporaries.
    #[arg(long, default_value = "auto")]
    slots: String,
    /// Context rows per slot.
    #[arg(long)]
    ctx: u32,
    /// Prefill chunks to emit, rows each: comma separated. The widest sizes the sliding ring.
    #[arg(long, value_delimiter = ',', required = true)]
    prefill: Vec<u32>,
    /// Decode steps to emit, rows each: comma separated.
    #[arg(long, value_delimiter = ',', default_value = "1")]
    decode: Vec<u32>,
    /// Mixed launches to emit (a decode step for every slot plus prefill lanes), each as its
    /// lanes' rows joined by `.`: comma separated, e.g. `128,512.128.128`.
    #[arg(long, value_delimiter = ',')]
    mix: Vec<String>,
    /// Cache rows a decode step reads, one program per value (default: the context).
    #[arg(long, value_delimiter = ',')]
    attend: Vec<u32>,
    /// Also ask for the reference cards of the programs' pieces (with no `--catalog`), so
    /// `tpu-cards` can check each piece on the device.
    #[arg(long)]
    checks: bool,
    /// Emit bf16 softcapped logits (`out.logits`) alongside `out.tokens` so the runtime can run
    /// host sampling (temperature, top-p/top-k, penalties, logprobs, grammar).
    #[arg(long)]
    logits: bool,
    /// TPU target spec name from `hwspec` (default: `TPU v6e`).
    #[arg(long)]
    target: Option<String>,
    #[arg(long)]
    catalog: Option<PathBuf>,
    /// Python executable with JAX/Pallas installed: harvests `requests.json` into `<out>/cards`
    /// and emits all programs in a single command (mutually exclusive with `--catalog`).
    #[arg(long)]
    harvest: Option<PathBuf>,
    /// Path to `scripts/gen_kernels/tpu/harvest.py` (resolved from the repo root if omitted).
    #[arg(long)]
    harvest_script: Option<PathBuf>,
    #[arg(long)]
    out: PathBuf,
}

fn run_tpu_emit(c: &TpuEmitCli, cli: &Cli) -> Result<(), String> {
    use devgen::tpu::{catalog::Catalog, programs, routed};
    if c.catalog.is_some() && c.harvest.is_some() {
        return Err("tpu-emit: pass either --catalog or --harvest, not both".into());
    }
    let dir = cli.hf_dir.as_deref().ok_or("tpu-emit needs --hf-dir")?;
    let spec: &'static hwspec::GpuSpec = if let Some(ref name) = c.target {
        let s = hwspec::registry::lookup(name)
            .ok_or_else(|| format!("unknown TPU --target {name:?}"))?;
        if s.vendor != hwspec::Vendor::Google {
            return Err(format!("--target {name:?} is not a Google TPU spec"));
        }
        s
    } else if let Some(s) =
        hwspec::registry::lookup(&cli.gpu).filter(|s| s.vendor == hwspec::Vendor::Google)
    {
        s
    } else {
        &hwspec::google::tpu::TPU_V6E
    };
    let slots = match c.slots.as_str() {
        "auto" => None,
        n => Some(n.parse::<u32>().map_err(|e| format!("--slots {n}: {e}"))?),
    };
    let widest = c
        .prefill
        .iter()
        .copied()
        .max()
        .ok_or("--prefill is empty")?;
    let planned = devgen::plan_tpu_checkpoint_for(dir, spec, slots, c.ctx, widest)?;
    let set = planned.set.clone();
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    println!(
        "{}: {} slots at {} rows, ring {}: weights {:.2} GiB ({} tensors), a slot {:.0} MiB",
        spec.name,
        set.slots,
        set.ctx,
        set.ring,
        gib(planned.weight_bytes),
        planned.model.weights().len(),
        gib(planned.slot_bytes) * 1024.0
    );
    std::fs::create_dir_all(&c.out).map_err(|e| format!("{}: {e}", c.out.display()))?;
    let write = |name: String, text: String| {
        let path = c.out.join(name);
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))
    };
    let attend = if c.attend.is_empty() {
        vec![set.ctx]
    } else {
        for &a in &c.attend {
            if a == 0 || a > set.ctx {
                return Err(format!("--attend {a} must be in 1..={}", set.ctx));
            }
        }
        if !c.attend.contains(&set.ctx) {
            return Err(format!(
                "--attend {:?} must include full context {}",
                c.attend, set.ctx
            ));
        }
        c.attend.clone()
    };
    let decodes: Vec<(u32, u32)> = c
        .decode
        .iter()
        .flat_map(|&rows| attend.iter().map(move |&a| (rows, a)))
        .collect();
    // a chunk whose rows all sit below position `a` reads only the first `a` cache rows
    let prefills: Vec<(u32, u32)> = c
        .prefill
        .iter()
        .flat_map(|&rows| attend.iter().map(move |&a| (rows, a)))
        .filter(|&(rows, a)| a >= rows)
        .collect();
    let mut mixes: Vec<(Vec<u32>, u32)> = Vec::new();
    for lanes in &c.mix {
        let rows: Vec<u32> = lanes
            .split('.')
            .map(|t| t.parse().map_err(|e| format!("--mix {lanes}: {e}")))
            .collect::<Result<_, _>>()?;
        let widest_lane = rows.iter().copied().max().unwrap_or(0);
        mixes.extend(
            attend
                .iter()
                .copied()
                .filter(|&a| a >= widest_lane)
                .map(|a| (rows.clone(), a)),
        );
    }
    let catalog_dir = if let Some(cards) = &c.catalog {
        cards.clone()
    } else {
        let mut requests = programs::slot_requests(&set);
        for (lanes, a) in &mixes {
            for r in routed::mix_requests(&planned.model, &set, lanes, *a)? {
                if !requests.contains(&r) {
                    requests.push(r);
                }
            }
        }
        let steps = decodes
            .iter()
            .map(|s| (s, false))
            .chain(prefills.iter().map(|s| (s, true)));
        for (&(rows, a), run) in steps {
            let model = &planned.model;
            let mut asked = if run {
                routed::prefill_requests(model, &set, rows, a)?
            } else {
                routed::decode_requests(model, &set, rows, a)?
            };
            if c.checks {
                asked.extend(routed::piece_requests(model, &set, rows, a, run)?);
            }
            for r in asked {
                if !requests.contains(&r) {
                    requests.push(r);
                }
            }
        }
        if c.checks {
            for r in devgen::tpu::checks::statement_requests(&requests) {
                if !requests.contains(&r) {
                    requests.push(r);
                }
            }
        }
        let json = serde_json::to_string_pretty(&requests).map_err(|e| e.to_string())?;
        write("requests.json".into(), json)?;
        let weights: Vec<_> = planned.model.weights().iter().map(|w| w.arg()).collect();
        let json = serde_json::to_string_pretty(&weights).map_err(|e| e.to_string())?;
        write("weights.json".into(), json)?;
        println!("{} card requests", requests.len());
        let Some(python) = &c.harvest else {
            return Ok(());
        };
        let script = match &c.harvest_script {
            Some(p) => p.clone(),
            None => repo_runtime_dir()
                .ok()
                .and_then(|r| r.parent().map(Path::to_path_buf))
                .map(|root| root.join("scripts/gen_kernels/tpu/harvest.py"))
                .filter(|p| p.is_file())
                .unwrap_or_else(|| PathBuf::from("scripts/gen_kernels/tpu/harvest.py")),
        };
        if !script.is_file() {
            return Err(format!(
                "--harvest: cannot find harvest script {} (pass --harvest-script)",
                script.display()
            ));
        }
        let cards_dir = c.out.join("cards");
        let status = std::process::Command::new(python)
            .arg(&script)
            .arg(c.out.join("requests.json"))
            .arg(&cards_dir)
            .env("JAX_PLATFORMS", "cpu")
            .status()
            .map_err(|e| format!("--harvest {}: {e}", python.display()))?;
        if !status.success() {
            return Err(format!(
                "--harvest failed ({status}) running {} {}",
                python.display(),
                script.display()
            ));
        }
        cards_dir
    };
    let catalog = Catalog::load(&catalog_dir)?;
    for mv in [
        programs::Move::Swap,
        programs::Move::Copy,
        programs::Move::Save,
        programs::Move::Load,
    ] {
        let (module, sig) = programs::slot_program(&catalog, &set, mv)?;
        write(format!("{}.mlir", sig.program), module.text())?;
        let json = serde_json::to_string_pretty(&sig).map_err(|e| e.to_string())?;
        write(format!("{}.json", sig.program), json)?;
        println!("{}", sig.program);
    }
    let steps = decodes
        .iter()
        .map(|s| (s, false))
        .chain(prefills.iter().map(|s| (s, true)));
    for (&(rows, a), run) in steps {
        let model = &planned.model;
        let (module, sig) = if run {
            routed::prefill_program_opts(&catalog, model, &set, rows, a, c.logits)?
        } else {
            routed::decode_program_opts(&catalog, model, &set, rows, a, c.logits)?
        };
        write(format!("{}.mlir", sig.program), module.text())?;
        let json = serde_json::to_string_pretty(&sig).map_err(|e| e.to_string())?;
        write(format!("{}.json", sig.program), json)?;
        println!("{}", sig.program);
    }
    for (lanes, a) in &mixes {
        let (module, sig) =
            routed::mix_program_opts(&catalog, &planned.model, &set, lanes, *a, c.logits)?;
        write(format!("{}.mlir", sig.program), module.text())?;
        let json = serde_json::to_string_pretty(&sig).map_err(|e| e.to_string())?;
        write(format!("{}.json", sig.program), json)?;
        println!("{}", sig.program);
    }
    Ok(())
}

#[derive(Args, Debug)]
struct TpuCardsCli {
    #[arg(long)]
    catalog: PathBuf,
    #[arg(long)]
    out: PathBuf,
}

fn run_tpu_cards(c: &TpuCardsCli) -> Result<(), String> {
    use devgen::tpu::{catalog::Catalog, checks};
    let catalog = Catalog::load(&c.catalog)?;
    std::fs::create_dir_all(&c.out).map_err(|e| format!("{}: {e}", c.out.display()))?;
    let write = |name: String, text: String| {
        let path = c.out.join(name);
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))
    };
    let (module, sig) = checks::ops_check();
    write(format!("{}.mlir", sig.program), module.text())?;
    let json = serde_json::to_string_pretty(&sig).map_err(|e| e.to_string())?;
    write(format!("{}.json", sig.program), json)?;
    println!("{}", sig.program);
    for card in &catalog.cards {
        if !checks::checked(&card.kernel) {
            println!("{}: no check for kernel {}", card.card, card.kernel);
            continue;
        }
        let (module, sig) = checks::card_check(&catalog, card)?;
        write(format!("{}.mlir", sig.program), module.text())?;
        let json = serde_json::to_string_pretty(&sig).map_err(|e| e.to_string())?;
        write(format!("{}.json", sig.program), json)?;
        println!("{}", sig.program);
    }
    Ok(())
}

#[derive(Args, Debug)]
struct QualifyCli {
    #[arg(required = true)]
    paths: Vec<PathBuf>,
    #[arg(long)]
    no_replay: bool,
    /// `text` (default) or `json`.
    #[arg(long, default_value = "text")]
    format: String,
}

#[derive(Args, Debug)]
struct StagePlanCli {
    /// Worker cores per socket (the stage's row-partition width).
    #[arg(long, default_value_t = 90)]
    cores: u32,
    /// L2 bytes per core for resident weights, in KiB; `auto` = the pseudo-lock driver's lockable L2.
    #[arg(long, default_value = "auto")]
    l2_weight_kib: String,
    /// Sequences per decode step (GEMV batch rows).
    #[arg(long, default_value_t = 1)]
    batch: u32,
    /// Context tokens per sequence (KV bytes per step).
    #[arg(long, default_value_t = 2048)]
    ctx: u64,
    /// Smallest split piece, rows per core (AMX tile = 16).
    #[arg(long, default_value_t = 16)]
    min_rows_per_core: u64,
    /// L2-resident GEMV rate per core, GB/s (P2: 60-70 at batch 1).
    #[arg(long, default_value_t = 65.0)]
    gemv_gbps: f64,
    /// One all-core exchange (barrier + broadcast), us (P3: ~31 us per 8-exchange layer).
    #[arg(long, default_value_t = 3.9)]
    exchange_us: f64,
    /// KV stream rate per socket, GB/s (P4: 500-626 from DRAM, ~680 from L3).
    #[arg(long, default_value_t = 600.0)]
    kv_gbps: f64,
    /// Per-core all-gather rate for each batch row past the first, GB/s (P5: E2B L0 B 1 -> 16 adds ~11 us per row
    /// for 37 KiB of activations per row).
    #[arg(long, default_value_t = 3.4)]
    act_gbps: f64,
    /// Socket-to-socket activation hop, us (assumed; not measured on one socket).
    #[arg(long, default_value_t = 5.0)]
    hop_us: f64,
    /// All-reduce of a hidden-size partial across a tensor-parallel group, us (assumed: two hops).
    #[arg(long, default_value_t = 10.0)]
    allreduce_us: f64,
    /// Layers that do not fit one socket: `tp` = tensor-parallel socket group (MoE: head + expert groups), `pipe` =
    /// FFN cut across consecutive stages.
    #[arg(long, default_value = "tp")]
    split: String,
    #[arg(long, default_value = "stage_plan.json")]
    out: PathBuf,
}

/// `plowc tune <action>`.
///
/// `--shape` / `--status` are the pre-subcommand spellings and still work, so nothing in flight
/// breaks. New work should use the action word.
///
/// The actions that DERIVE a shape list (`shapes`, `status` with coverage, `gemm --shapes auto`)
/// run a real emit, so they take the compile's own flags from the TOP-LEVEL command — before the
/// word `tune`:
///
/// ```text
/// plowc --hf-dir <ckpt> --max-ctx 4096 --n-cu 256 --num-gpus 4 tune gemm --obj <objdir>
/// ```
///
/// That is deliberate. A shape list is only correct for one configuration — the prefill bucket
/// ladder is part of the demand — so the configuration is stated in the same words the build
/// states it, instead of being re-declared here where it could drift.
#[derive(Args, Debug)]
struct TuneCli {
    /// inventory | select | status | shapes | gemm | ingest | best | regress
    #[arg(value_name = "ACTION")]
    action: Option<String>,

    /// GPU spec name or short alias (e.g. `rtx6000pro`, `h100`, `mi350`).
    #[arg(long, default_value = "H100 SXM5")]
    gpu: String,

    /// Interpreter profile to inspect.
    #[arg(long, default_value = "prefill_dense")]
    profile: String,

    /// Tuning database root.
    #[arg(long, default_value = "tuning")]
    db: PathBuf,

    /// Repository root, used to locate the interpreter sources to probe.
    #[arg(long, default_value = ".")]
    root: PathBuf,

    /// Resolve one `M,N,K` shape and explain the choice.
    #[arg(long, value_name = "M,N,K")]
    shape: Option<String>,

    /// Deprecated spelling of `tune status`.
    #[arg(long)]
    status: bool,

    /// `gemm`: object directory holding a freshly built `test_kernels.elf`.
    #[arg(long, value_name = "DIR")]
    obj: Option<PathBuf>,

    /// `gemm`/`ingest`: the raw-sample JSONL the C harness writes.
    #[arg(long, value_name = "FILE")]
    samples: Option<PathBuf>,

    /// `gemm`: shape list. `auto` (the default) DERIVES it from the compiler's demand; a path
    /// replays an `M N K [label [quant]]` list — the form that can drift, kept for a
    /// byte-comparable A/B against the bash campaign, and for the models `auto` cannot yet
    /// reach (Kimi-K3 has no full-model emit, so its demand cannot be observed). `quant` is
    /// `None`|`W8A8`|`Mxfp4` and defaults to `None`.
    #[arg(long, default_value = "auto", value_name = "auto|FILE")]
    shapes: String,

    /// `gemm`: wrap every GPU invocation in `perf-data/tools/gpulease -n 1`. Off by default,
    /// matching the bash script, whose caller holds the lease.
    #[arg(long)]
    lease: bool,

    /// `gemm`: measure but do NOT publish. Prints the command that would publish, and says so
    /// loudly — an unpublished campaign changes nothing while looking like a success.
    #[arg(long)]
    no_ingest: bool,

    /// `gemm`: derive the shapes and stop. Measures nothing, touches no GPU.
    #[arg(long)]
    dry_run: bool,

    /// `gemm`/`ingest`: campaign label recorded on every published record.
    #[arg(long, default_value = "gemm-tile-inventory")]
    campaign: String,

    /// `gemm`/`ingest`: store as screening-only, NOT selectable.
    #[arg(long)]
    provisional: bool,

    /// `best`: which weight encoding to report.
    #[arg(long, default_value = "None", value_name = "None|W8A8|Mxfp4")]
    quant: String,

    /// `regress`: report op cases whose median moved by at least this fraction across build
    /// digests. `gemm_c4` regressed ~0.30 and nothing reported it.
    #[arg(long, default_value_t = 0.10, value_name = "FRACTION")]
    threshold: f64,
}

/// `plowc knob-scope`.
#[derive(Args, Debug)]
struct KnobScopeCli {
    /// Registry id: `emit.<field>` or `rt.<field>`.
    #[arg(long)]
    knob: String,
    /// `OFF,ON`; an empty side leaves the env var unset.
    #[arg(long)]
    values: String,
    /// Route workload JSON, required for a runtime knob.
    #[arg(long)]
    workload: Option<PathBuf>,
    /// The plowrt binary; defaults to the one beside this plowc.
    #[arg(long)]
    plowrt: Option<PathBuf>,
    /// Where the packets and `scope-<knob>.json` go.
    #[arg(long, default_value = "knob-scope")]
    dir: PathBuf,
}

fn run_knob_scope(k: &KnobScopeCli) -> Result<PathBuf, String> {
    let (off, on) = k.values.split_once(',').ok_or("--values wants OFF,ON")?;
    let argv: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let at = argv
        .iter()
        .position(|a| a == "knob-scope")
        .ok_or("knob-scope must follow the emit flags")?;
    let mut emit = Vec::with_capacity(at);
    let mut flags = argv[..at].iter();
    while let Some(a) = flags.next() {
        if a == "--out" {
            flags.next();
        } else if !a.to_string_lossy().starts_with("--out=") {
            emit.push(a.clone());
        }
    }
    let runtime = k.knob.starts_with("rt.");
    let env = if runtime {
        None
    } else {
        let spec = devgen::knob_spec::EMIT
            .iter()
            .chain(devgen::knob_spec::RAW_ENV)
            .find(|s| s.id == k.knob)
            .ok_or_else(|| format!("{} is not a registered emit knob", k.knob))?;
        Some(
            spec.env
                .ok_or_else(|| format!("{} has no env var to set", k.knob))?,
        )
    };
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&k.dir).map_err(|e| format!("{}: {e}", k.dir.display()))?;
    let emit_one = |tag: &str, value: &str| -> Result<PathBuf, String> {
        let out = k.dir.join(tag);
        let mut cmd = std::process::Command::new(&exe);
        cmd.args(&emit).arg("--out").arg(&out);
        if let Some(env) = env {
            if value.is_empty() {
                cmd.env_remove(env);
            } else {
                cmd.env(env, value);
            }
        }
        let status = cmd
            .status()
            .map_err(|e| format!("{}: {e}", exe.display()))?;
        if status.success() {
            Ok(out)
        } else {
            Err(format!("the {tag} emit failed: {status}"))
        }
    };
    let (base, variant) = if runtime {
        let packet = emit_one("packet", "")?;
        (packet.clone(), packet)
    } else {
        (emit_one("off", off)?, emit_one("on", on)?)
    };
    let plowrt = k
        .plowrt
        .clone()
        .unwrap_or_else(|| exe.with_file_name("plowrt"));
    let report = k.dir.join(format!("scope-{}.json", k.knob));
    let mut cmd = std::process::Command::new(&plowrt);
    cmd.args(["knob-scope", "--knob", &k.knob, "--values", &k.values])
        .arg("--base")
        .arg(&base)
        .arg("--variant")
        .arg(&variant)
        .arg("--out")
        .arg(&report);
    if let Some(w) = &k.workload {
        cmd.arg("--workload").arg(w);
    }
    let status = cmd
        .status()
        .map_err(|e| format!("{}: {e}", plowrt.display()))?;
    if status.success() {
        Ok(report)
    } else {
        Err(format!(
            "checkpoint S rejected {} (report: {})",
            k.knob,
            report.display()
        ))
    }
}

/// `plowc viz` — serve or dump the nn-graph visualization.
#[derive(Args, Debug)]
struct VizCli {
    /// Inspect a compiled packet or an asset directory (ASR, TTS, codec, or VAD).
    #[arg(long)]
    packet: Option<PathBuf>,
    /// Port to serve the viewer on (0 = write to file instead of serving).
    #[arg(long, default_value_t = 8384)]
    port: u16,

    /// Output HTML path (`graph.html` when no asset directory or SVG export is requested).
    #[arg(long)]
    out: Option<PathBuf>,

    /// Open the browser automatically after starting the server (`--open false` to disable).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    open: bool,

    /// Render or serve an embeddable HTML widget (compact layout, no reload bar, postMessage support).
    #[arg(long, default_value_t = false)]
    embed: bool,

    /// Dump all visualization assets (`index.html`, `embed.html`, `model.json`, `pipeline.json`, `pipeline.svg`) to directory.
    #[arg(long)]
    dump_assets: Option<PathBuf>,

    /// Export high-level vector SVG diagram of the pipeline/graph.
    #[arg(long)]
    export_svg: Option<PathBuf>,

    /// Load the graph libraries from this URL prefix instead of the jsdelivr CDN
    /// (`cytoscape.min.js`, `dagre.min.js`, `cytoscape-dagre.js`), e.g. `/viz/lib`.
    #[arg(long)]
    script_base: Option<String>,

    /// Title shown by the viewer (default: the checkpoint/repo name), e.g. `"Gemma 4 E2B"`.
    #[arg(long)]
    title: Option<String>,

    /// Network to open first (`full` by default; Qwen3-ASR also has `audio_tower`, `thinker`; diffusers repos use component names).
    #[arg(long)]
    network: Option<String>,

    /// Hugging Face revision (resolved to an immutable commit before reading components).
    #[arg(long)]
    revision: Option<String>,

    /// Check every graph weight against safetensors headers and use actual storage dtypes/sizes.
    #[arg(long)]
    validate_checkpoint: bool,

    /// Catalog task. TTS language-model-only sources are labelled as partial speech pipelines.
    #[arg(long, value_parser = ["text", "asr", "tts", "vad"])]
    task: Option<String>,
}

/// `gpu:0.7,cpu:0.3,ane:0` -> unit weights; unknown unit names and non-numbers are errors.
fn parse_unit_shares(spec: &str) -> Result<Vec<(costmodel::UnitKind, f64)>, String> {
    let mut out = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (name, w) = part
            .split_once(':')
            .ok_or_else(|| format!("--unit-shares: expected unit:weight, got {part:?}"))?;
        let kind = match name.trim().to_ascii_lowercase().as_str() {
            "gpu" => costmodel::UnitKind::Gpu,
            "cpu" => costmodel::UnitKind::Cpu,
            "ane" | "npu" => costmodel::UnitKind::Ane,
            other => {
                return Err(format!(
                    "--unit-shares: unknown unit {other:?} (gpu|cpu|ane)"
                ))
            }
        };
        let w: f64 = w
            .trim()
            .parse()
            .map_err(|e| format!("--unit-shares: weight for {name}: {e}"))?;
        out.push((kind, w));
    }
    if out.is_empty() {
        return Err("--unit-shares: no units".into());
    }
    Ok(out)
}

/// Apply `--replay-knobs <build.json>`'s recorded configuration to the environment.
///
/// The read half of the emit-knob record. `build.json` now carries every knob `EmitConfig`
/// declares along with where its value came from, and `emit_config.replay` is the subset a
/// rebuild has to be told: the knobs that came from a flag or an env var. Applying them as env
/// vars — rather than synthesizing a command line — is what keeps an explicit flag in THIS
/// invocation winning, because that is already clap's precedence.
///
/// `set_var` only where the variable is not already set, so an operator who exported a knob to
/// override one recorded value is not silently overwritten by the file.
fn apply_replay_knobs() -> Result<(), String> {
    let mut args = std::env::args_os().skip(1);
    let mut path: Option<std::ffi::OsString> = None;
    while let Some(a) = args.next() {
        let a = a.to_string_lossy().into_owned();
        if a == "--replay-knobs" {
            path = args.next();
        } else if let Some(v) = a.strip_prefix("--replay-knobs=") {
            path = Some(v.into());
        }
    }
    let Some(path) = path else {
        return Ok(());
    };
    let path = PathBuf::from(path);
    let man: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?,
    )
    .map_err(|e| format!("{} is not JSON: {e}", path.display()))?;
    let replay = man
        .get("emit_config")
        .and_then(|c| c.get("replay"))
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| {
            format!(
                "{} has no `emit_config.replay` section. It was written by a plowc that predates \
                 the emit-knob record — re-emit that blob with this build to produce one, or set \
                 the knobs directly.",
                path.display()
            )
        })?;
    let mut applied = Vec::new();
    for (k, v) in replay {
        let Some(v) = v.as_str() else { continue };
        if std::env::var_os(k).is_none() {
            std::env::set_var(k, v);
            applied.push(format!("{k}={v}"));
        }
    }
    eprintln!(
        "  replaying {} knob(s) from {}: {}",
        applied.len(),
        path.display(),
        applied.join(" ")
    );
    Ok(())
}

fn main() -> ExitCode {
    init_logging();
    // `get_matches` rather than `parse` ONLY so the emit-knob record in `build.json` can say
    // where each value came from. `ArgMatches` is the sole thing that knows a flag beat an env
    // var; `Cli::parse()` collapses the three sources into a value and throws the answer away,
    // and reconstructing it afterwards ("the env var is set, so it must be the source") is
    // wrong exactly when a flag overrode one. Parsing is otherwise unchanged — `from_arg_matches`
    // over the same matches is what `parse` does internally.
    // BEFORE `get_matches`, and it has to be: clap reads the `env =` fallbacks during parsing,
    // so a replay applied afterwards would be recorded and then ignored. Scanned off `args_os`
    // rather than parsed twice — a second full parse would emit its own errors and `--help`.
    if let Err(e) = apply_replay_knobs() {
        eprintln!("--replay-knobs: {e}");
        return ExitCode::FAILURE;
    }
    let matches = Cli::command().get_matches();
    let mut cli = match Cli::from_arg_matches(&matches) {
        Ok(cli) => cli,
        Err(e) => e.exit(),
    };
    devgen::emit_config::record_knobs(Some(&matches));

    if let Some(spec) = cli.gguf.take() {
        match plowc::gguf::checkpoint(&spec) {
            Ok(dir) => cli.hf_dir = Some(dir),
            Err(e) => {
                eprintln!("--gguf: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    // An Apple target has no `sm_*`/`gfx*` object: the Metal interpreter compiles its MSL at
    // load and executes the same single-segment (uniseg) packet shape as sm_120. Resolve the
    // arch from the part unless one was named explicitly.
    if let Some(spec) = hwspec::registry::lookup(&cli.gpu) {
        if spec.vendor == hwspec::Vendor::Apple && cli.arch == "sm_120a" {
            cli.arch = hwspec::IsaLevel::Metal3.arch_flag().to_string();
        }
        // A CPU part runs the NVIDIA-format packet on the CPU engine; name the host ISA instead.
        if spec.vendor == hwspec::Vendor::Intel && cli.arch == "sm_120a" {
            cli.arch = hwspec::IsaLevel::from_spec(spec)
                .unwrap_or(hwspec::IsaLevel::Amx)
                .arch_flag()
                .to_string();
        }
    }
    let cpu_target = devgen::target_is_cpu(&cli.arch, &cli.gpu);
    // The CPU flash-decode kernels need FLASH_MERGE; the NVIDIA hd256/512 decode merge-fold
    // removes it and the CPU loader refuses the packet. Off by default for CPU targets.
    if cpu_target
        && matches.value_source("nv_fa_fold_wide") == Some(clap::parser::ValueSource::DefaultValue)
    {
        cli.emit_cfg.nv_fa_fold_wide = false;
        devgen::emit_config::note_production_default("nv_fa_fold_wide", "false".into());
    }

    // DEFAULT ON FOR sm_120. The persistent sm_120 interpreter runs every op in one cooperative
    // launch and implements the coarse single-segment path only, so a segmented blob is not
    // something that target can express. Without this, a plain `--hf-dir --arch sm_120a` compile
    // SUCCEEDS and the asset then fails at serve time, in a different binary, against
    // `plowrt`'s `check_coarse_single_segment` gate — with a message that never names the flag
    // that was missing. Defaulting it here moves the decision to the only place that knows the
    // arch. `deny_uniseg` still wins downstream for targets that must read `seg` (AMD).
    // Opt out with PLOW_UNISEG=0.
    cli.emit_cfg.uniseg = effective_uniseg(
        &cli.arch,
        cpu_target,
        cli.emit_cfg.uniseg,
        cli.segmented,
        std::env::var_os("PLOW_UNISEG").is_some(),
    );
    // Builder still consumes this legacy switch directly. Keep it synchronized
    // with the parsed emit config until that input is carried in BuilderConfig.
    std::env::set_var("PLOW_UNISEG", if cli.emit_cfg.uniseg { "1" } else { "0" });
    // `effective_uniseg` defaults it ON for sm_120 regardless of what was parsed, so the
    // recorded value has to follow the override rather than the command line.
    if matches.value_source("uniseg") != Some(clap::parser::ValueSource::CommandLine) {
        devgen::emit_config::note_production_default(
            "uniseg",
            if cli.emit_cfg.uniseg { "true" } else { "false" }.into(),
        );
    }
    // `--unit-shares` on an Apple target is the heterogeneous prefill ROW split (devgen `hetero.rs`):
    // the ANE/CPU shares become row percentages of every prefill bucket. `--row-split` wins if given.
    if cli.arch == "metal3" && cli.emit_cfg.row_split.is_none() {
        if let Some(spec) = cli.unit_shares.as_deref() {
            let shares = match parse_unit_shares(spec) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            let total: f64 = shares.iter().map(|(_, w)| w).sum();
            let pct = |kind: costmodel::UnitKind| -> u32 {
                shares
                    .iter()
                    .filter(|(k, _)| *k == kind)
                    .map(|(_, w)| (w / total.max(1e-9) * 100.0).round() as u32)
                    .sum()
            };
            let (ane, cpu) = (pct(costmodel::UnitKind::Ane), pct(costmodel::UnitKind::Cpu));
            if ane + cpu > 0 {
                let spec = format!("ane={ane},cpu={cpu}");
                std::env::set_var("PLOW_ROW_SPLIT", &spec);
                cli.emit_cfg.row_split = Some(spec);
            }
        } else if let Some(spec) = hwspec::registry::lookup(&cli.gpu) {
            // Legacy records cannot qualify a dtype/OS/kernel/real-row cell. Until the
            // row-range policy loader is implemented, only explicit settings enable lanes.
            let slug = spec.name.to_lowercase().replace(' ', "-");
            if let Some(model_slug) = cli.hf_dir.as_deref().map(plowc::hf_config::dir_slug) {
                let path = std::path::PathBuf::from(format!(
                    "tuning/apple-{slug}-{model_slug}-prefill.json"
                ));
                if path.exists() {
                    tracing::warn!(record = %path.display(), "apple: unqualified prefill calibration ignored; GPU-only (use --row-split for an explicit experiment)");
                }
            }
        }
    }
    let cli = cli;

    // Log the parsed CLI arguments so every invocation is self-describing in logs.
    let source_desc = if let Some(ref m) = cli.model {
        format!("--model {m}")
    } else if let Some(ref n) = cli.net {
        format!("--net {}", n.display())
    } else if let Some(ref d) = cli.hf_dir {
        format!("--hf-dir {}", d.display())
    } else {
        "(no source)".to_string()
    };
    info!(
        source = %source_desc,
        gpu = %cli.gpu,
        num_gpus = cli.num_gpus,
        batch = ?cli.batch,
        seq = ?cli.seq,
        phase = ?cli.phase,
        emit = ?cli.emit(),
        preset = ?cli.preset,
        parallel = ?cli.parallel,
        page_kib = cli.page_kib,
        weight_dtype = %cli.weight_dtype,
        "plowc invoked"
    );

    if cli.list_gpus {
        print_gpu_list();
        return ExitCode::SUCCESS;
    }

    if let Some(Cmd::Tune(t)) = &cli.cmd {
        info!(gpu = %t.gpu, profile = %t.profile, "tuning command started");
        return match run_tune(t, &cli) {
            Ok(()) => {
                info!("tuning command completed");
                ExitCode::SUCCESS
            }
            Err(e) => {
                error!(error = %e, "tuning command failed");
                ExitCode::FAILURE
            }
        };
    }

    if let Some(Cmd::KnobScope(k)) = &cli.cmd {
        return match run_knob_scope(k) {
            Ok(report) => {
                info!(report = %report.display(), "checkpoint S accepted");
                ExitCode::SUCCESS
            }
            Err(e) => {
                error!(error = %e, "knob-scope failed");
                ExitCode::FAILURE
            }
        };
    }

    if let Some(Cmd::StagePlan(p)) = &cli.cmd {
        return match run_stage_plan(p, &cli) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                error!(error = %e, "stage-plan failed");
                ExitCode::FAILURE
            }
        };
    }

    if let Some(Cmd::TpuAsrBlock { out, .. } | Cmd::TpuAsrEmit { out, .. }) = &cli.cmd {
        use devgen::tpu::asr::{self, EncoderProgram};
        let emit = || -> Result<(), String> {
            let dir = cli.hf_dir.as_deref().ok_or("TPU ASR emit needs --hf-dir")?;
            std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
            let write =
                |sig: plow_asset::tpu_object::ObjectSig, module: String| -> Result<(), String> {
                    std::fs::write(out.join(format!("{}.mlir", sig.program)), module)
                        .map_err(|e| e.to_string())?;
                    std::fs::write(
                        out.join(format!("{}.json", sig.program)),
                        serde_json::to_vec_pretty(&sig).map_err(|e| e.to_string())?,
                    )
                    .map_err(|e| e.to_string())
                };
            match &cli.cmd {
                Some(Cmd::TpuAsrBlock {
                    layer,
                    rows,
                    stage,
                    decoder_ctx,
                    decode_slots,
                    audio_rows,
                    catalog,
                    ..
                }) => {
                    let catalog = catalog
                        .as_deref()
                        .map(devgen::tpu::catalog::Catalog::load)
                        .transpose()?;
                    let (sig, module) = if let Some(ctx) = decoder_ctx {
                        if *decode_slots > 1 {
                            if catalog.is_some() {
                                return Err("the ASR kernel catalog targets scalar decode".into());
                            }
                            if *rows != 1 {
                                return Err("parallel decode requires one row per slot".into());
                            }
                            asr::parallel_decoder_block(
                                dir,
                                *layer,
                                *decode_slots,
                                *ctx,
                                *audio_rows,
                            )?
                        } else {
                            asr::decoder_block_with_catalog(
                                dir,
                                *layer,
                                *rows,
                                *ctx,
                                *audio_rows,
                                catalog.as_ref(),
                            )?
                        }
                    } else {
                        asr::encoder_program(
                            dir,
                            EncoderProgram::Block {
                                layer: *layer,
                                rows: *rows,
                                stage: stage.as_deref(),
                            },
                        )?
                    };
                    write(sig, module)
                }
                Some(Cmd::TpuAsrEmit {
                    frames,
                    ctx,
                    rows,
                    encoder_rungs,
                    decode_slots,
                    decode_rungs,
                    greedy_steps,
                    greedy_early_stop,
                    catalog,
                    ..
                }) => {
                    let catalog = catalog
                        .as_deref()
                        .map(devgen::tpu::catalog::Catalog::load)
                        .transpose()?;
                    let pipeline = asr::emit(
                        dir,
                        *frames,
                        *ctx,
                        rows,
                        encoder_rungs,
                        asr::PackedDecode {
                            slots: *decode_slots,
                            extra_widths: decode_rungs,
                        },
                        asr::ScalarDecode {
                            steps: *greedy_steps,
                            early_stop: *greedy_early_stop,
                            catalog: catalog.as_ref(),
                        },
                        write,
                    )?;
                    std::fs::write(
                        out.join("asr.json"),
                        serde_json::to_vec(&pipeline).map_err(|e| e.to_string())?,
                    )
                    .map_err(|e| e.to_string())
                }
                _ => unreachable!(),
            }
        };
        if let Err(e) = emit() {
            error!(error = %e, "TPU ASR emit failed");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }
    if let Some(Cmd::TpuEmit(c)) = &cli.cmd {
        return match run_tpu_emit(c, &cli) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                error!(error = %e, "tpu-emit failed");
                ExitCode::FAILURE
            }
        };
    }

    #[cfg(feature = "tpu")]
    if let Some(Cmd::TpuBuild(c)) = &cli.cmd {
        return match run_tpu_build(c) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                error!(error = %e, "tpu-build failed");
                ExitCode::FAILURE
            }
        };
    }

    if let Some(Cmd::TpuCards(c)) = &cli.cmd {
        return match run_tpu_cards(c) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                error!(error = %e, "tpu-cards failed");
                ExitCode::FAILURE
            }
        };
    }

    if let Some(Cmd::Qualify(q)) = &cli.cmd {
        return match run_qualify(q) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                error!(error = %e, "qualify failed");
                ExitCode::FAILURE
            }
        };
    }

    if let Some(Cmd::Viz(v)) = &cli.cmd {
        return match run_viz(v, &cli) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                error!(error = %e, "viz failed");
                ExitCode::FAILURE
            }
        };
    }

    if matches!(cli.emit(), EmitKind::Devblob | EmitKind::DevblobCubin) {
        info!(gpu = %cli.gpu, "devblob emit started");
        return match run_devblob(&cli) {
            Ok(out) => {
                info!(out = %out.display(), "devblob emit completed");
                ExitCode::SUCCESS
            }
            Err(e) => {
                error!(error = %e, "devblob emit failed");
                ExitCode::FAILURE
            }
        };
    }

    match run(cli) {
        Ok(report) => {
            print_report(&report);
            ExitCode::SUCCESS
        }
        Err(e) => {
            error!(error = %e, "compilation failed");
            ExitCode::FAILURE
        }
    }
}

fn fusion_coverage_hook(
    coverage: fusion_coverage::FusionCoverage,
    inner: devgen::VerifyHook,
) -> devgen::VerifyHook {
    Box::new(move |model| {
        let report = coverage.validate(model)?;
        let verified = inner(model)?;
        info!(
            graph_ops = coverage.graph_ops,
            extracted = coverage.extracted,
            rewrite_applied = 0,
            gpu_equivalent_covered = report.gpu_equivalent_covered,
            not_opcode_equivalent = report.not_opcode_equivalent,
            missing = 0,
            reaches_gpu_semantics = report.gpu_equivalent_covered > 0,
            same_input_narrow_pairs_missing_rule = coverage.same_input_narrow_pairs,
            parallel_linear2 = ?coverage.parallel_linear2(),
            by_op = ?coverage.by_op,
            "whole-graph fusion coverage: exact mappings gate the emitted decode program; \
             rewrite still lowers no packet. Same-input narrow linear pairs need a generic \
             multi-output rule; GemvQkv with Nv=0 already supplies the GPU opcode."
        );
        Ok(verified)
    })
}

/// The rewrite's fused sites for `PLOW_EMIT_REWRITE`, or `None` to keep the hand fusions.
fn rewrite_sites(
    dir: &std::path::Path,
    explicit: bool,
) -> Result<Option<devgen::RewriteSites>, String> {
    let sites = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| rewrite::SitesError::Unavailable(format!("config.json: {e}")))
        .and_then(|json| rewrite::fused_sites_for_config(&json));
    resolve_rewrite_sites(sites, explicit)
}

/// [`rewrite_sites`] for an audio network export directory (`PLOW_TTS_CODEC_DIR`,
/// `PLOW_TTS_VOCODER_DIR`), or `None` without one.
fn audio_rewrite_sites(
    dir: Option<&std::path::Path>,
    explicit: bool,
) -> Result<Option<devgen::RewriteSites>, String> {
    let Some(dir) = dir else { return Ok(None) };
    let sites = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| rewrite::SitesError::Unavailable(format!("{}: {e}", dir.display())))
        .and_then(|json| rewrite::fused_sites_for_codec_config(&json));
    match sites {
        Ok(sites) => {
            info!(
                network = %dir.display(),
                kinds = sites.len(),
                sites = sites.values().map(|w| w.len()).sum::<usize>(),
                "PLOW_EMIT_REWRITE: devgen lowers the audio network's extracted fused graph"
            );
            Ok(Some(sites))
        }
        Err(e) => resolve_rewrite_sites(Err(e), explicit),
    }
}

/// A default-on knob cannot refuse an emit: a missing rewrite falls back to the hand fusions
/// unless `PLOW_EMIT_REWRITE=1` was set explicitly.
fn resolve_rewrite_sites(
    sites: Result<rewrite::FusedSites, rewrite::SitesError>,
    explicit: bool,
) -> Result<Option<devgen::RewriteSites>, String> {
    match sites {
        Ok(sites) => {
            info!(
                kinds = sites.len(),
                sites = sites.values().map(|w| w.len()).sum::<usize>(),
                "PLOW_EMIT_REWRITE: devgen lowers the extracted fused graph"
            );
            Ok(Some(sites))
        }
        Err(e) if explicit => Err(format!(
            "PLOW_EMIT_REWRITE=1: no whole-graph rewrite for this checkpoint: {e}"
        )),
        Err(e @ rewrite::SitesError::Unavailable(_)) => {
            info!(error = %e, "PLOW_EMIT_REWRITE: rewrite unavailable for this architecture; emitting the hand fusions");
            Ok(None)
        }
        Err(e) => {
            warn!(error = %e, "PLOW_EMIT_REWRITE: the rewrite failed; emitting the hand fusions");
            Ok(None)
        }
    }
}

fn whole_graph_fusion_decisions(
    coverage: Option<&fusion_coverage::FusionCoverage>,
    tp: u32,
    experiment_parallel_linear2: bool,
) -> devgen::WholeGraphFusionDecisions {
    coverage
        .map(|coverage| coverage.decisions(tp, experiment_parallel_linear2))
        .unwrap_or_default()
}

/// The devblob Lean gate: certify, per emitted program, that the
/// global-queue stream order is TOPOLOGICAL over the counter edges — the
/// invariant the persistent interpreter's deadlock-freedom argument rests
/// on (and that `plowrt` re-checks structurally at load time).
///
/// Encoding into `plow_verify` checkpoint D: one task per GQ stream entry,
/// waits/succs from the entry's counter gate lists, every task on ONE
/// resource with `stream_idx` = GQ position. The resource-order clause then
/// contributes the total issue order, so the ordering graph has a cycle iff
/// some counter edge points BACKWARD in GQ order — exactly non-topology.
/// The address map is empty: device-arena aliasing is NOT modeled here.
/// Why the Lean gates cannot even be ATTEMPTED here, or `None` if they can.
///
/// Purely an optimisation gate — see the contract on
/// [`lean_verify::binary_available`]. It exists so a default-on compile skips
/// the whole `ScheduleRequest` marshal when there is
/// obviously no verifier, NOT so anyone can assume a `None` here means the
/// verifier will work. The hook below still downgrades a spawn failure.
fn lean_unavailable_reason() -> Option<&'static str> {
    #[cfg(not(feature = "lean-verify"))]
    {
        return Some("plowc was built without the `lean-verify` cargo feature");
    }
    #[cfg(feature = "lean-verify")]
    {
        if lean_verify::binary_available() {
            None
        } else {
            Some("no `plow_verify` binary (set PLOW_VERIFY_BIN, or `lake build` in lean-plow/)")
        }
    }
}

/// Checkpoint K is fatal: a rejection and an unusable `plow_verify` both abort the emit, unlike the
/// ordering certificate's degrade. `--no-knob-verify` is the way past it.
#[cfg(feature = "lean-verify")]
fn install_knob_verifier() {
    devgen::knob_spec::install_verifier(
        |payload| match lean_verify::checkpoints::knobs::check_knobs(payload) {
            Ok(cert) if cert.ok => Ok(cert.notes.unwrap_or_default()),
            Ok(cert) => Err(cert.reason.unwrap_or_else(|| "no reason given".into())),
            Err(e) if e.is_binary_unusable() => Err(format!(
                "{e}; build it with `nix develop -c lake build` in lean-plow/, or pass \
                 --no-knob-verify (bring-up only)"
            )),
            Err(e) => Err(e.to_string()),
        },
    );
}

#[cfg(not(feature = "lean-verify"))]
fn install_knob_verifier() {
    devgen::knob_spec::install_verifier(|_| {
        Err(
            "plowc was built without the `lean-verify` feature; pass --no-knob-verify \
             (bring-up only)"
                .into(),
        )
    });
}

#[cfg(feature = "lean-verify")]
fn devblob_verify_hook(
    do_verify: bool,
    do_oracle: bool,
    bw_bytes_per_cycle: u64,
    clock_hz: u64,
    nvidia_target: bool,
) -> Result<devgen::VerifyHook, Box<dyn std::error::Error>> {
    use lean_verify::checkpoints::schedule as lv;
    if do_verify {
        devgen::install_sidecar_verifier(Box::new(|requests| match lean_verify::call_batch_bound(
            requests,
        ) {
            Ok((certs, verifier_sha256)) => Ok(Some((
                certs
                    .iter()
                    .map(serde_json::to_value)
                    .collect::<Result<_, _>>()
                    .map_err(|error| error.to_string())?,
                verifier_sha256,
            ))),
            Err(e) if e.is_binary_unusable() => {
                warn!(error = %e, "sidecar lean checks skipped: verifier not runnable");
                Ok(None)
            }
            Err(e) => Err(e.to_string()),
        }));
    }
    Ok(Box::new(move |m: &packet::devbuild::Model| {
        let mut rep = devgen::LeanReport::default();
        if do_oracle {
            match devblob_oracle(m, bw_bytes_per_cycle, clock_hz) {
                Ok(()) => rep.oracle = true,
                // THIS DOWNGRADE IS THE SAFETY MECHANISM, not the `binary_available`
                // probe above. The probe passes for a binary that is present but
                // unrunnable — wrong arch, no +x, or lean-plow's /nix/store ELF
                // interpreter outside `nix develop` (exit 127). Delete this and such
                // a binary turns every compile into a panic.
                Err(e) if e.is_binary_unusable() => {
                    warn!(error = %e, "lean oracle skipped: verifier not runnable");
                    rep.reason = Some(format!("oracle skipped: {e}"));
                }
                Err(e) => return Err(format!("lean oracle failed: {e}")),
            }
        }
        if !do_verify {
            rep.reason.get_or_insert_with(|| {
                "ordering certificate disabled on the command line (--no-lean-verify)".into()
            });
            return Ok(rep);
        }
        {
            match plowc::rewrite_body_request(rewrite::rules_source()) {
                Ok(req) => match lean_verify::call_batch_bound(&[("A", req.clone())]) {
                    Ok((mut certs, verifier_sha256)) => {
                        let cert = certs.remove(0);
                        if !cert.ok {
                            return Err(format!(
                                "Checkpoint A (rewrite rules soundness) REJECTED: {}",
                                cert.reason.unwrap_or_default()
                            ));
                        }
                        rep.rewrite_verified = true;
                        rep.compile_checks
                            .push(plow_asset::certificates::CompileCheckReceipt {
                                program: None,
                                scope:
                                    plow_asset::certificates::SemanticScope::RewriteBodyExpansion,
                                checkpoint: "A".into(),
                                request_sha256: plow_asset::certificates::request_sha256(&req)?,
                                verifier_sha256,
                                request: req,
                                response: serde_json::to_value(&cert)
                                    .map_err(|error| error.to_string())?,
                            });
                        info!("lean actual rewrite bodies checked against full-arity syntax expansion; not a floating-point kernel implementation proof");
                    }
                    Err(e) if e.is_binary_unusable() => {
                        warn!(error = %e, "lean rewrite verification skipped: verifier not runnable");
                        rep.rewrite_verified = false;
                        rep.reason = Some(format!("verifier not runnable: {e}"));
                    }
                    Err(e) => return Err(format!("Checkpoint A rewrite check failed: {e}")),
                },
                Err(e) => {
                    return Err(format!("failed to parse egglog rule catalog: {e}"));
                }
            }
        }
        let mut dependency_programs = Vec::new();
        let mut dependency_requests = Vec::new();
        let wire_protocols = plow_asset::program::with_model(m, |packet| {
            packet
                .programs
                .iter()
                .map(plow_asset::logical_effects::coarse_protocol)
                .collect::<Vec<_>>()
        });
        for (pi, p) in m.progs.iter().enumerate() {
            if let Some(witness) = &p.reduction_witness {
                let n = p.insts.len();
                let protocol = match &wire_protocols[pi] {
                    Ok(protocol) => protocol,
                    Err(reason) => {
                        rep.dependency_binding_gaps.push((pi, reason.clone()));
                        info!(program = pi, %reason, "coarse dependency receipt not bound to this wire protocol");
                        continue;
                    }
                };
                dependency_programs.push(pi);
                dependency_requests.push((
                    "D",
                    serde_json::json!({
                        "task_graph": { "n": n, "edges": witness.original },
                        "protocol": protocol,
                        "dependency_paths": witness.paths,
                        "address_map": [],
                    }),
                ));
            }
        }
        let policy_requests = devgen::measured_policy_requests();
        let mut extra_scopes = Vec::new();
        plow_asset::program::with_model(m, |packet| {
            for request in policy_requests {
                let bound = if request["policy_kind"] == plow_asset::gemm_policy::KIND {
                    (0..packet.programs.len())
                        .filter_map(|program| {
                            plow_asset::gemm_policy::bind(packet, program, &request)
                                .ok()
                                .map(|request| (program, request))
                        })
                        .collect::<Vec<_>>()
                } else {
                    Vec::new()
                };
                if !bound.is_empty() {
                    for (program, request) in bound {
                        dependency_requests.push(("R", request));
                        extra_scopes.push((
                            Some(program),
                            plow_asset::certificates::SemanticScope::SelectedGemmPolicy,
                        ));
                    }
                    continue;
                }
                dependency_requests.push(("R", request));
                extra_scopes.push((
                    None,
                    plow_asset::certificates::SemanticScope::MeasuredPolicy,
                ));
            }
        });
        for (program, request) in devgen::mla_layout_requests(m)? {
            dependency_requests.push(("L", request));
            extra_scopes.push((
                Some(program),
                plow_asset::certificates::SemanticScope::LayoutMapping,
            ));
        }
        plow_asset::program::with_model(m, |packet| {
            for program in 0..packet.programs.len() {
                match plow_asset::logical_effects::obligation(packet, program) {
                    Ok(request) => {
                        dependency_requests.push(("D", request));
                        extra_scopes.push((
                            Some(program),
                            plow_asset::certificates::SemanticScope::LogicalTensorEffects,
                        ));
                    }
                    Err(reason) => {
                        info!(program, %reason, "logical tensor effects not covered; no physical lifetime qualification");
                        rep.logical_effect_gaps.push((program, reason));
                    }
                }
            }
        });
        let (dependency_certs, dependency_verifier) = match lean_verify::call_batch_bound(
            &dependency_requests,
        ) {
            Ok(certs) => certs,
            Err(e) if e.is_binary_unusable() => {
                warn!(error = %e, "lean dependency certificates skipped: verifier not runnable");
                rep.verified = false;
                rep.reason = Some(format!("verifier not runnable: {e}"));
                return Ok(rep);
            }
            Err(e) => return Err(format!("coarse dependency witness batch failed: {e}")),
        };
        let dependency_verifier = Some(dependency_verifier);
        let mut certificates = dependency_certs.into_iter();
        let mut requests = dependency_requests.into_iter();
        for pi in dependency_programs {
            let cert = certificates
                .next()
                .expect("batch validated certificate count");
            let (_, request) = requests.next().expect("dependency request count");
            if !cert.ok {
                return Err(format!(
                    "program {pi}: coarse dependency preservation rejected: {}",
                    cert.reason.unwrap_or_default()
                ));
            }
            if let Some(verifier_sha256) = &dependency_verifier {
                rep.compile_checks
                    .push(plow_asset::certificates::CompileCheckReceipt {
                        program: Some(pi),
                        scope:
                            plow_asset::certificates::SemanticScope::CoarseDependencyPreservation,
                        checkpoint: "D".into(),
                        request_sha256: plow_asset::certificates::request_sha256(&request)?,
                        verifier_sha256: verifier_sha256.clone(),
                        request,
                        response: serde_json::to_value(&cert).map_err(|error| error.to_string())?,
                    });
            }
        }
        for ((cert, (checkpoint, request)), (program, scope)) in
            certificates.zip(requests).zip(extra_scopes)
        {
            if !cert.ok {
                return Err(format!(
                    "checkpoint {checkpoint} {scope:?} rejected: {}",
                    cert.reason.unwrap_or_default()
                ));
            }
            if let Some(verifier_sha256) = &dependency_verifier {
                rep.compile_checks
                    .push(plow_asset::certificates::CompileCheckReceipt {
                        program,
                        scope,
                        checkpoint: checkpoint.into(),
                        request_sha256: plow_asset::certificates::request_sha256(&request)?,
                        verifier_sha256: verifier_sha256.clone(),
                        request,
                        response: serde_json::to_value(&cert).map_err(|error| error.to_string())?,
                    });
            }
        }
        if !rep.compile_checks.is_empty() {
            info!(obligations = rep.compile_checks.len(),
                "Lean scoped compiler checks; no floating-point implementation or performance qualification");
        }
        for (pi, p) in m.progs.iter().enumerate() {
            let n = p.gq_stream.len();
            let mut waits: Vec<Vec<u64>> = Vec::with_capacity(n);
            let mut succs: Vec<Vec<u64>> = Vec::with_capacity(n);
            let mut threshold = std::collections::BTreeMap::new();
            for e in &p.gq_stream {
                let (wo, wl) = (e.wait_ofs as usize, e.wait_len as usize);
                waits.push(
                    p.waits[wo..wo + wl]
                        .iter()
                        .map(|w| {
                            threshold.insert(w.id.to_string(), w.threshold as u64);
                            w.id as u64
                        })
                        .collect(),
                );
                let (so, sl) = (e.succ_ofs as usize, e.succ_len as usize);
                succs.push(p.succs[so..so + sl].iter().map(|&c| c as u64).collect());
            }
            // ONE CURSOR, OR ONE PER (ORDERED SEGMENT, DOMAIN) — the verifier has to be told
            // which. These are device-side queues; the host only launches the ordered segment.
            //
            // Unplaced, the GQ is a single global cursor, so entry `i`'s issue predecessor is
            // entry `i-1` and `resource = 0 / stream_idx = i` is exactly right.
            //
            // Under `PLOW_L2_PLACE` it is NOT. `Builder::finish` stable-sorts `gq_stream` by
            // `seg` into `l2_domains` windows, and the runtime gives each domain its OWN cursor
            // over its OWN window (see the design notes). Entry `i`'s issue
            // predecessor is then the previous entry OF ITS DOMAIN. Handing the placed stream to
            // the one-cursor model makes every counter edge that crosses from a later window
            // back to an earlier one look like a backward edge, and checkpoint D reports the
            // whole decode program cyclic — a FALSE deadlock. (Measured: Gemma-4-31B decode,
            // "ordering graph has a cycle (160499 nodes unsorted)", where placement OFF on the
            // identical program certifies clean.)
            //
            // With `resource = segment*domains+domain` the check gets sharper, not weaker: each
            // per-XCD queue is internally op-major, while independent XCDs make progress
            // concurrently and may have counter edges in either flattened-array direction.
            let placed = p.l2_domains > 0;
            let (resource, stream_idx): (Vec<u64>, Vec<u64>) = if placed {
                let mut res = Vec::with_capacity(n);
                let mut idx = Vec::with_capacity(n);
                let windows = p.gq_seg_ofs.len().saturating_sub(1).max(1);
                let mut next = vec![0u64; windows];
                for e in &p.gq_stream {
                    let d = ((e.flags & packet::dev::SE_DOMAIN_MASK)
                        >> packet::dev::SE_DOMAIN_SHIFT) as usize;
                    let window = e.seg as usize * p.l2_domains as usize + d;
                    if window >= windows {
                        return Err(format!(
                            "program {pi} (T={}): stream entry selects XCD queue {window} of {windows}",
                            m.prog_t.get(pi).copied().unwrap_or(0)
                        ));
                    }
                    res.push(window as u64);
                    idx.push(next[window]);
                    next[window] += 1;
                }
                (res, idx)
            } else {
                (vec![0; n], (0..n as u64).collect())
            };
            let req = lv::ScheduleRequest {
                task_graph: lv::TaskGraphView {
                    n,
                    edges: Vec::new(),
                },
                protocol: lv::ProtocolView {
                    waits,
                    succs,
                    threshold,
                    resource,
                    stream_idx,
                },
                schedule_order: (0..n as u64).collect(),
                address_map: Vec::new(),
            };
            let t = m.prog_t.get(pi).copied().unwrap_or(0);
            // LdsFitSound (checkpoint G): every always-staged GEMV instance in this
            // program must fit the decode-object LDS arena — the task-9 bug class,
            // rejected at emit. The staged set mirrors op_gemm.h's "x is ALWAYS
            // staged in LDS here" family; demand is the kernel's rows*K (+ the
            // q-norm fold scratch when t[7] rides GemvQkv). A BF16 GemvQkv with
            // a packet-bound walking MM stages at most that many rows per pass.
            // Plain Gemv is excluded
            // by design: its body carries a per-op fit fallback.
            {
                use packet::dev::{DevOp, TENSOR_NONE};
                const GV_NORM_SCRATCH: u64 = 16;
                let staged: Vec<serde_json::Value> = p
                    .insts
                    .iter()
                    .enumerate()
                    .filter_map(|(ix, inst)| {
                        let (name, scratch) = if inst.op == DevOp::GemvQkv as u16 {
                            (
                                "GemvQkv",
                                if inst.t[7] != TENSOR_NONE {
                                    GV_NORM_SCRATCH
                                } else {
                                    0
                                },
                            )
                        } else if inst.op == DevOp::GemvQkvg as u16 {
                            ("GemvQkvg", 0)
                        } else if inst.op == DevOp::GemvQkvMxfp4 as u16 {
                            ("GemvQkvMxfp4", 0)
                        } else if inst.op == DevOp::GemvGlu as u16 {
                            ("GemvGlu", 0)
                        } else if inst.op == DevOp::GemvGluSz as u16 {
                            ("GemvGluSz", 0)
                        } else if inst.op == DevOp::GemvGluMxfp4 as u16 {
                            ("GemvGluMxfp4", 0)
                        } else {
                            return None;
                        };
                        // The NVIDIA bf16 arms stage x only at M=1: op_gemm.cuh's arena
                        // overloads of d_gemv_qkv / d_gemv_glu hand M>1 to the row-block walk,
                        // which reads x from global (and, on sm_90a, from the tensor-core walk).
                        // The demand model is the kernel's own arithmetic, so report the rows
                        // the kernel actually stages; AMD's op_gemm.h stages every row.
                        let staged_rows =
                            if nvidia_target && (name == "GemvQkv" || name == "GemvGlu") {
                                inst.i[0].min(1)
                            } else {
                                inst.i[0]
                            };
                        Some(serde_json::json!({
                            "op": name,
                            "idx": ix,
                            "rows": staged_rows,
                            "k": inst.i[2],
                            "scratch": scratch,
                            "walk_mm": if !nvidia_target && name == "GemvQkv" {
                                inst.j[0]
                            } else {
                                0
                            },
                        }))
                    })
                    .collect();
                let n_staged = staged.len();
                let arena = devgen::decode_arena_halves();
                // Bound peak payload memory to one program while sharing verifier startup.
                let requests = [
                    ("D", serde_json::to_value(&req).map_err(|e| e.to_string())?),
                    ("G", serde_json::json!({ "arena": arena, "ops": staged })),
                ];
                let certs = match lean_verify::call_batch(&requests) {
                    Ok(c) => c,
                    Err(e) if e.is_binary_unusable() => {
                        warn!(error = %e, "ordering/LDS checks skipped: verifier not runnable");
                        rep.verified = false;
                        rep.reason = Some(format!("verifier not runnable: {e}"));
                        return Ok(rep);
                    }
                    Err(e) => {
                        return Err(format!(
                            "program {pi} (T={t}): ordering/LDS batch failed: {e}"
                        ))
                    }
                };
                if !certs[0].ok {
                    return Err(format!(
                        "program {pi} (T={t}): GQ order not topological over counter edges: {}",
                        certs[0].reason.as_deref().unwrap_or_default()
                    ));
                }
                if !certs[1].ok {
                    return Err(format!(
                        "program {pi} (T={t}): LdsFitSound REJECTED: {}",
                        certs[1].reason.as_deref().unwrap_or_default()
                    ));
                }
                info!(
                    program = pi,
                    t,
                    entries = n,
                    "lean ordering certificate: GQ order topological over counter edges"
                );
                info!(
                    program = pi,
                    t,
                    staged = n_staged,
                    arena,
                    "lean LdsFitSound: staged-LDS demand within arena"
                );
            }
            let perf = if do_oracle {
                devblob_oracle_prog(m, p, pi, bw_bytes_per_cycle, clock_hz).ok()
            } else {
                None
            };
            let block_kind = if pi == 0 && m.progs.len() > 1 {
                plow_asset::ModularBlockKind::DenseAttention
            } else if pi + 1 == m.progs.len() {
                plow_asset::ModularBlockKind::DenseFfn
            } else {
                plow_asset::ModularBlockKind::DenseAttention
            };
            let phase = if t > 1 {
                plow_asset::ModularPhase::Prefill
            } else {
                plow_asset::ModularPhase::Decode
            };
            let egg_rules = devgen::modular::block_egg_rules(block_kind, true, true, false);
            rep.modular_blocks.push(plow_asset::ModularBlockProg {
                name: format!("{}_{pi}", block_kind.as_str()),
                kind: block_kind,
                phase,
                width: t,
                layer: None,
                program_idx: pi as u32,
                egg_rules,
                lean_correctness: Some(plow_asset::ModularLeanCorrectness {
                    ordering_verified: true,
                    lds_fit_verified: true,
                    rewrite_name_catalog_checked: rep.rewrite_verified,
                    reason: None,
                }),
                lean_performance: perf,
            });
        }
        // Every program certified. `verified` claims exactly that and nothing more.
        rep.verified = true;
        let all_corr = rep.verified && rep.rewrite_verified;
        let all_perf = !rep.modular_blocks.is_empty()
            && rep.modular_blocks.iter().all(|block| {
                block
                    .lean_performance
                    .as_ref()
                    .is_some_and(|perf| perf.structural_bound_certified)
            });
        let total_cp: u64 = rep
            .modular_blocks
            .iter()
            .filter_map(|b| b.lean_performance.as_ref().map(|p| p.critical_path_cycles))
            .sum();
        let total_us: f64 = rep
            .modular_blocks
            .iter()
            .filter_map(|b| b.lean_performance.as_ref().map(|p| p.lower_bound_us))
            .sum();
        let n_blocks = rep.modular_blocks.len();
        rep.modular_summary = Some(plow_asset::ModularLeanSummary {
            all_abstract_checks_passed: all_corr,
            all_structural_bounds_certified: all_perf,
            total_critical_path_cycles: total_cp,
            total_lower_bound_us: total_us,
            blocks_verified: n_blocks,
            total_blocks: n_blocks,
        });
        Ok(rep)
    }))
}

/// Lower bound evaluation for an individual program, computed by `plow_verify`'s `lower_bound` query.
#[cfg(feature = "lean-verify")]
fn devblob_oracle_prog(
    m: &packet::devbuild::Model,
    p: &packet::devbuild::Program,
    pi: usize,
    bw_bytes_per_cycle: u64,
    clock_hz: u64,
) -> Result<plow_asset::ModularLeanPerformance, lean_verify::VerifyError> {
    use lean_verify::queries::lower_bound as lb;
    let mut producers: std::collections::HashMap<u32, Vec<usize>> = Default::default();
    for (i, inst) in p.insts.iter().enumerate() {
        let (so, sl) = (inst.succ_ofs as usize, inst.succ_len as usize);
        for &c in &p.succs[so..so + sl] {
            producers.entry(c).or_default().push(i);
        }
    }
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut touched: std::collections::BTreeSet<u32> = Default::default();
    for (i, inst) in p.insts.iter().enumerate() {
        let (wo, wl) = (inst.wait_ofs as usize, inst.wait_len as usize);
        for w in &p.waits[wo..wo + wl] {
            if let Some(ps) = producers.get(&w.id) {
                for &a in ps {
                    edges.push((a, i));
                }
            }
        }
        for &t in &inst.t {
            if t != packet::dev::TENSOR_NONE {
                touched.insert(t);
            }
        }
    }
    let bytes: u64 = touched
        .iter()
        .filter_map(|&t| m.tensors.get(t as usize))
        .map(|td| td.bytes)
        .sum();
    let req = lb::LowerBoundRequest {
        edges,
        durations: vec![1; p.insts.len()],
        // Allocation capacity is not streamed traffic. Until measured costs
        // are bound to selected kernels, this query checks graph depth only.
        total_hbm_bytes: 0,
        peak_bw_bytes_per_cycle: bw_bytes_per_cycle.max(1),
        total_flops: 0,
        peak_flops_per_cycle: 1,
    };
    let res = lb::query_lower_bound(&req)?;
    let mut cost_inputs = devgen::cost_inputs::program(m, p);
    cost_inputs["topological_depth"] = serde_json::json!(res.critical_path);
    cost_inputs["legacy_timing_fields"] =
        serde_json::json!("zero means unavailable, not a measured or predicted duration");
    let _ = clock_hz;
    let certified = false;
    info!(
        program = pi,
        insts = p.insts.len(),
        touched_bytes = bytes,
        critical_path_depth = res.critical_path,
        certified,
        query_checked = res.certificate.is_some(),
        "[oracle] graph depth checked; calibrated duration and physical-HBM bounds unavailable"
    );
    Ok(plow_asset::ModularLeanPerformance {
        critical_path_cycles: 0,
        bw_bound_cycles: 0,
        lower_bound_cycles: 0,
        lower_bound_us: 0.0,
        binding_constraint: "unavailable_without_measured_kernel_durations_and_physical_traffic"
            .into(),
        touched_bytes: bytes,
        cost_inputs: Some(cost_inputs),
        structural_bound_certified: certified,
    })
}

#[cfg(feature = "lean-verify")]
fn devblob_oracle(
    m: &packet::devbuild::Model,
    bw_bytes_per_cycle: u64,
    clock_hz: u64,
) -> Result<(), lean_verify::VerifyError> {
    let Some(p) = m.progs.last() else {
        return Ok(());
    };
    let pi = m.progs.len() - 1;
    devblob_oracle_prog(m, p, pi, bw_bytes_per_cycle, clock_hz)?;
    Ok(())
}

/// Unreachable in practice — `lean_unavailable_reason()` short-circuits to the
/// skip hook in this build — but it must compile, and it must NOT be an error.
/// The gates are on by default now: a plowc built without the feature has to
/// emit the same blob it always did and SAY that nothing was checked, not
/// refuse to compile the model.
#[cfg(not(feature = "lean-verify"))]
fn devblob_verify_hook(
    _do_verify: bool,
    _do_oracle: bool,
    _bw: u64,
    _clock: u64,
    _nvidia_target: bool,
) -> Result<devgen::VerifyHook, Box<dyn std::error::Error>> {
    Ok(devgen::skip_hook(
        "plowc was built without the `lean-verify` cargo feature",
    ))
}

/// `--emit devblob`: compile the checkpoint into a single PLOWDEV `model.pkt`
/// via the `devgen` emitter and write a servable `weights.json` next to it, so
/// the output directory is a complete `plowrt serve --assets <dir>` bundle.
/// This is the plowc-native replacement for the standalone `gemma4` binary.
fn run_devblob(cli: &Cli) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let dir = cli
        .hf_dir
        .clone()
        .ok_or("--emit devblob requires --hf-dir <checkpoint>")?;

    let slug = plowc::hf_config::dir_slug(&dir);

    // Two output shapes:
    //   * `--out foo.pkt` → write just the device blob to that exact path (the
    //     `gemma4` binary's behaviour, for the block/trace/C-harness scripts);
    //   * `--out <dir>` (or default) → a full servable bundle: `<dir>/model.pkt`
    //     plus `weights.json`.
    let out_is_pkt = cli
        .out
        .as_ref()
        .map(|p| p.extension().is_some_and(|e| e == "pkt"))
        .unwrap_or(false);
    let (out_dir, pkt): (PathBuf, PathBuf) = if out_is_pkt {
        let pkt = cli.out.clone().unwrap();
        let parent = pkt.parent().map(PathBuf::from).unwrap_or_default();
        (parent, pkt)
    } else {
        let d = cli
            .out
            .clone()
            .unwrap_or_else(|| PathBuf::from("plow-out").join(&slug));
        let pkt = d.join("model.pkt");
        (d, pkt)
    };
    if !out_dir.as_os_str().is_empty() {
        std::fs::create_dir_all(&out_dir)?;
    }

    // Executor count: explicit --n-cu, else the target GPU spec's sm_count.
    let n_cu = if cli.n_cu > 0 {
        cli.n_cu
    } else {
        hwspec::registry::lookup(&cli.gpu)
            .map(|s| s.sm_count)
            .ok_or_else(|| format!("unknown GPU {:?}; pass --n-cu explicitly", cli.gpu))?
    };

    // Only tensor-parallel is wired, exactly as in the packet path
    // (`Soc::homogeneous` there). Reject DP/PP/EP rather than silently emitting
    // a single-GPU program that the manifest would mislabel as multi-GPU.
    if cli.parallel != Parallel::Tp {
        return Err(format!(
            "{:?} across {} GPUs is not yet implemented (only tensor-parallel)",
            cli.parallel, cli.num_gpus
        )
        .into());
    }
    // Tensor-parallel degree = --num-gpus.
    let tp = cli.num_gpus.max(1) as u32;

    // `--block` with the same `PLOW_BLOCK` env fallback the legacy CLI used.
    let block_spec = cli
        .block
        .clone()
        .or_else(|| std::env::var("PLOW_BLOCK").ok().filter(|s| !s.is_empty()));

    // Full-model extraction is now a semantic coverage obligation, not a
    // fusion counter. Partial `--block` emits intentionally contain fewer
    // instances and remain a debugging path, so only a full model is gated.
    let fusion_coverage = if block_spec.is_none() {
        match fusion_coverage::FusionCoverage::analyze(&dir) {
            fusion_coverage::Analysis::Covered(coverage) => Some(coverage),
            fusion_coverage::Analysis::Ineligible => None,
            fusion_coverage::Analysis::AdvisoryFailure(e) => {
                warn!(error = %e, "whole-graph fusion coverage unavailable; no structurally eligible KDA graph was established");
                None
            }
            fusion_coverage::Analysis::RequiredFailure(e) => {
                return Err(format!("whole-graph fusion coverage failed closed: {e}").into())
            }
        }
    } else {
        None
    };
    // Candidate eligibility comes only from full-graph analysis. Qualification
    // remains an explicit experiment until the network gate promotes it.
    let mut whole_graph_fusions = whole_graph_fusion_decisions(
        fusion_coverage.as_ref(),
        tp,
        cli.experiment_parallel_linear2,
    );
    // `PLOW_EMIT_REWRITE` (default on): devgen lowers the extracted fused graph at the seams a rule
    // covers. Without a rewrite for this checkpoint the emit keeps the hand fusions, exactly as
    // `=0` does; only an explicit `=1` refuses.
    if cli.emit_cfg.emit_rewrite {
        let explicit = devgen::emit_config::explicitly_set("emit_rewrite");
        whole_graph_fusions.rewrite_sites = rewrite_sites(&dir, explicit)?;
        // The audio networks emitted beside the LM (`codec.pkt`, `s3gen.pkt`) lower their own
        // exports' graphs the same way.
        whole_graph_fusions.codec_sites =
            audio_rewrite_sites(cli.emit_cfg.tts_codec.as_deref(), explicit)?;
        whole_graph_fusions.vocoder_sites =
            audio_rewrite_sites(cli.emit_cfg.tts_vocoder.as_deref(), explicit)?;
    }

    // The Lean gates on the devblob path. BOTH ARE ON BY DEFAULT (disable with
    // `--no-lean-verify` / `--no-lean-oracle`, one switch each, no coupling).
    //
    // Still strictly additive to the OUTPUT: the hook takes `&Model`, so
    // whatever happens here the emitted blob is byte-identical. What it can do
    // is refuse — a rejection aborts before a single byte is written.
    //
    // Three outcomes, and `build.json` distinguishes all three:
    //   * verified — a certificate for every program;
    //   * skipped — no runnable `plow_verify`; warn, emit, record the reason;
    //   * rejected — panic, nothing written.
    //  * egglog fusion analysis of the same checkpoint's graph, reported;
    //  * `--lean-verify`: a Lean ordering certificate for the EMITTED
    //    programs — every program's global-queue order is checked
    //    topological over its counter edges (plow_verify checkpoint D);
    //  * `--lean-oracle`: a Lean-certified decode lower bound — critical
    //    path + the weight-streaming bandwidth floor of the decode program.
    // DEVBLOB PATH: certificate and oracle are DEFAULT-ON as of 2026-08-10 via
    // their own clap switches (`--lean-verify-devblob` / `--lean-oracle-devblob`,
    // both defaulted true). The Gemma-4-12B AddressMapSound back-out is a
    // SCHEDULE-path verdict and that path keeps its opt-in `--lean-verify`,
    // which still force-enables here too.
    let lean_verify_on = cli.lean_verify || cli.lean_verify_devblob;
    let lean_oracle_on = cli.lean_oracle || cli.lean_oracle_devblob;
    let verify = if !lean_verify_on && !lean_oracle_on {
        Some(devgen::skip_hook(
            "both gates disabled (--lean-verify-devblob=false --lean-oracle-devblob=false)",
        ))
    } else if let Some(why) = lean_unavailable_reason() {
        // DEGRADE, DO NOT FAIL. Absent a verifier the compile proceeds and the
        // blob is byte-identical — the hook is read-only, so it never had any
        // say in the bytes. The warning is for the person watching; the
        // `build.json` record below is for everyone who asks later.
        warn!(
            reason = why,
            "lean gates skipped — this blob is NOT verified (build.json: lean.verified=false)"
        );
        Some(devgen::skip_hook(why))
    } else {
        let spec = hwspec::registry::lookup(&cli.gpu)
            .ok_or_else(|| format!("unknown GPU {:?}", cli.gpu))?;
        // MEASURED bandwidth, not the datasheet peak — `bandwidth_for_bound()`, not
        // `mem.bandwidth`. On MI350X/MI355X those are 6200 GB/s (measured whole-GPU
        // streaming read, runtime/amd/op_gemm.h:38) and 8000 GB/s (datasheet). This
        // divides the weight stream, so the datasheet number made the bound 8000/6200
        // = 1.29x too SMALL: Gemma-4-31B decode read 7719.3 µs where the measured
        // denominator gives 9.96 ms. A lower bound that is 22.5% optimistic is worse
        // than no lower bound — it reports headroom that does not exist, and the
        // measured GEMV already runs at 95–103% of the 6200 ceiling.
        let bw_bytes_per_cycle =
            (spec.mem.bandwidth_for_bound().0 * 1e9 / spec.clock_boost.0 as f64) as u64;
        Some(devblob_verify_hook(
            lean_verify_on,
            lean_oracle_on,
            bw_bytes_per_cycle,
            spec.clock_boost.0,
            // The CPU engine runs the NVIDIA arms (x staged at M=1, no LDS arena).
            cli.arch.starts_with("sm_") || devgen::target_is_cpu(&cli.arch, &cli.gpu),
        )?)
    };
    let verify = match (fusion_coverage, verify) {
        (Some(coverage), Some(inner)) => Some(fusion_coverage_hook(coverage, inner)),
        (None, hook) => hook,
        (Some(_), None) => unreachable!("devblob emission always constructs a verification hook"),
    };
    // `PLOW_L2_PLACE=1`: L2-domain-aware placement. The whole layout — SMs per L2 partition and
    // the partition count — is resolved from `hwspec` (XCD on MI300/MI350, GPC on H100/B200),
    // not from an env-supplied constant; the flag only says whether to use it. `None` (flag
    // unset, or an unpartitioned GPU such as consumer Blackwell) ⇒ byte-identical blob. The
    // physical-SM dispatch that consumes this is a runtime/interp feature —
    // see the design notes.
    let l2_on = |k: &str| std::env::var(k).ok().as_deref() == Some("1");
    let l2_off = |k: &str| std::env::var(k).ok().as_deref() == Some("0");
    // DEFAULT ON FOR gfx942/gfx950. Per-XCD queues are the shipped CDNA decode/prefill path,
    // knob: windowing the global queue by L2 domain drains EIGHT queues concurrently instead of
    // one, and it is what makes the two-level gate (PLOW_GATE_HIER) expressible. MEASURED on
    // MI300X, Gemma-4-12B fp8 decode: placement -1.5%, hierarchy -16.0% on top -- the largest
    // win on that arch by a wide margin. Opt out with PLOW_L2_PLACE=0.
    //
    // Both shipping AMD object recipes carry the checked dispatch marker. Other architectures
    // remain explicit opt-in until their physical-domain mapping is measured.
    let l2_default = matches!(cli.arch.as_str(), "gfx942" | "gfx950") && !l2_off("PLOW_L2_PLACE");
    let l2_layout = if l2_default || l2_on("PLOW_L2_PLACE") {
        hwspec::registry::lookup(&cli.gpu)
            .and_then(|s| s.l2_partitioning.as_ref())
            // WHICH WORKGROUP LANDS ON WHICH DOMAIN IS VENDOR-SPECIFIC, and getting it from the
            // vendor rather than assuming it is the point of this whole type. NVIDIA fills a GPC
            // with consecutive blocks; AMD's dispatcher assigns workgroups to XCDs round-robin,
            // MEASURED at 100.0% on MI355X (runtime/tests/xcd_map_gfx950_test.hip). Using the
            // block formula on AMD would place packets on workgroups the hardware has scattered
            // across all eight XCDs — correct tokens, inverted locality, invisible to any test.
            .map(|p| packet::devbuild::L2Layout {
                sms: p.sms_per_partition,
                domains: p.partition_count,
                map: match hwspec::registry::lookup(&cli.gpu).map(|s| s.vendor) {
                    Some(hwspec::spec::Vendor::Amd) => packet::devbuild::L2Map::RoundRobin,
                    _ => packet::devbuild::L2Map::Block,
                },
            })
    } else {
        None
    };
    // `--no-tuning` / `--tuning-db` must reach the AMD emitters too, and they did not.
    //
    // Both flags fed only `plowc`'s generic `CompilerOracle` path, while `devgen::pick_tile` —
    // the selector every gfx950 dense model actually goes through — read the store on its own.
    // So `--no-tuning`, whose documented contract is "the compiled output is identical to the
    // pre-tuner compiler", did not disable the one tuner that was choosing tiles. An escape
    // hatch nobody can reach is worse than none: it is a documented promise that silently does
    // not hold. Keep the environment and the installed emit config aligned: both are read by
    // compiler paths. An empty value means "no store", which is what `--no-tuning` asks for.
    let tunedb_root = if cli.no_tuning {
        String::new()
    } else {
        cli.tuning_db
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .or_else(|| cli.emit_cfg.tunedb.clone())
            .unwrap_or_else(|| "tuning".to_string())
    };
    std::env::set_var("PLOW_TUNEDB", &tunedb_root);
    let mut emit_cfg = cli.emit_cfg.clone();
    emit_cfg.tunedb = Some(tunedb_root);
    if cli.segmented {
        devgen::knob_spec::note_cap("segmented");
    }
    if cli.no_knob_verify {
        devgen::knob_spec::disable("disabled on the command line (--no-knob-verify)");
    } else {
        install_knob_verifier();
    }
    devgen::run_verified(
        devgen::EmitArgs {
            dir: dir.clone(),
            ctx: cli.max_ctx,
            out: pkt.to_str().ok_or("non-UTF8 output path")?.to_string(),
            n_cu,
            tp,
            block_spec,
            embed_cubin: cli.embed_cubin.clone(),
            embed_hsaco: cli.embed_hsaco.clone(),
            rope_gen: !cli.no_rope_gen,
            l2_layout,
            gpu: cli.gpu.clone(),
            arch: cli.arch.clone(),
            emit_cfg: Some(emit_cfg),
            whole_graph_fusions,
        },
        verify,
    );
    let stray = devgen::emit_config::rung::unconsumed();
    if !stray.is_empty() {
        return Err(format!(
            "PLOW_EMIT_RUNG_ENV overrides {stray:?} were never lowered by this model's emitter"
        )
        .into());
    }

    // `--emit devblob+cubin`: build the object the packet we just wrote needs.
    // Runs AFTER emission, from the manifest that emission produced — never from
    // the CLI's idea of what was emitted, which is the drift this whole change
    // exists to remove.
    if cli.emit() == EmitKind::DevblobCubin {
        let t3 = cli.hf_dir.as_deref().is_some_and(|dir| {
            std::fs::read(dir.join("config.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
                .is_some_and(|v| v.get("chatterbox_t3").is_some())
        });
        build_cubin_from_manifest(
            &pkt,
            &cli.arch,
            cli.segmented,
            cli.emit_cfg.tts_profile.is_some(),
            t3,
        )?;
    }

    // Bare-blob mode (`--out foo.pkt`) stops here: no manifest, exactly the
    // legacy `gemma4` output. Bundle mode also writes a servable manifest.
    if !out_is_pkt {
        // The GPU program lives in the device blob, so the bucket list is empty
        // — the runtime's model manager keys off the PLOWDEV blob, and the
        // manifest supplies the network slug + target for the registry. Mirrors
        // the hand-written stub the build scripts used to emit.
        let manifest = plow_asset::Manifest {
            network: slug.clone(),
            served_name: cli
                .served_name
                .clone()
                .or_else(|| plowc::hf_config::hub_repo_id(&dir)),
            gpu: cli.gpu.clone(),
            num_gpus: cli.num_gpus,
            parallel: format!("{:?}", cli.parallel).to_lowercase(),
            weight_shared: false,
            weight: None,
            kv: None,
            fusion: None,
            buckets: Vec::new(),
            static_tensors: Vec::new(),
            static_tensors_file_emitted: false,
            weight_tiling: None,
        };
        std::fs::write(
            out_dir.join("weights.json"),
            serde_json::to_vec_pretty(&manifest)?,
        )?;

        // A bundle is only servable if the runtime can find the checkpoint and a
        // real tokenizer. `plowrt serve` looks for `<assets>/checkpoint` and
        // `<assets>/tokenizer.json`. The weights stay a symlink; the tokenizer is
        // copied so the bundle carries it (a symlink broke when the checkpoint
        // moved, and the byte fallback then served garbage).
        let ckpt = std::fs::canonicalize(&dir)?;
        symlink_force(&ckpt, &out_dir.join("checkpoint"))?;
        let tok = ckpt.join("tokenizer.json");
        if tok.exists() {
            copy_force(&tok, &out_dir.join("tokenizer.json"))?;
        } else if !(ckpt.join("vocab.json").is_file()
            && ckpt.join("merges.txt").is_file()
            && std::fs::read(ckpt.join("tokenizer_config.json"))
                .ok()
                .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                .is_some_and(|v| {
                    matches!(
                        v["tokenizer_class"].as_str(),
                        Some("Qwen2Tokenizer" | "Qwen2TokenizerFast")
                    )
                }))
        {
            warn!(
                checkpoint = %ckpt.display(),
                "no tokenizer.json in the checkpoint; the bundle will fall back \
                 to the byte tokenizer until one is provided"
            );
        }
    }

    let scope = if out_is_pkt {
        pkt.as_path()
    } else {
        out_dir.as_path()
    };
    qualify_emit(scope, &pkt.with_file_name("build.json"), cli.lean_qualify)?;

    info!(
        slug = %slug, n_cu, tp, bundle = !out_is_pkt, out = %pkt.display(),
        "devblob written"
    );
    Ok(pkt)
}

#[cfg(feature = "lean-verify")]
fn qualify_json(path: &std::path::Path, replay: bool) -> Result<Vec<serde_json::Value>, String> {
    Ok(plowc::qualify::qualify_path(path, replay)?
        .into_iter()
        .map(|(packet, q)| {
            serde_json::json!({"packet": packet, "qualified": q.qualified(),
                "replayed": replay, "qualification": q})
        })
        .collect())
}

#[cfg(not(feature = "lean-verify"))]
fn qualify_json(_path: &std::path::Path, _replay: bool) -> Result<Vec<serde_json::Value>, String> {
    Err("plowc was built without the `lean-verify` feature".into())
}

fn print_qualification(entry: &serde_json::Value) {
    let q = &entry["qualification"];
    let count = |k: &str| q[k].as_array().map_or(0, Vec::len);
    println!(
        "{} {}: {}/{} obligations, {} policy receipts, verifiers {}",
        if entry["qualified"] == true {
            "QUALIFIED  "
        } else {
            "UNQUALIFIED"
        },
        entry["packet"].as_str().unwrap_or_default(),
        count("satisfied"),
        count("required"),
        q["policy_receipts"],
        q["receipt_verifiers"]
    );
    for gap in q["gaps"].as_array().into_iter().flatten() {
        println!("    gap: {}", gap.as_str().unwrap_or_default());
    }
}

fn run_qualify(q: &QualifyCli) -> Result<(), Box<dyn std::error::Error>> {
    let mut report = Vec::new();
    for path in &q.paths {
        report.extend(qualify_json(path, !q.no_replay)?);
    }
    if q.format == "json" {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        report.iter().for_each(print_qualification);
    }
    let failed = report.iter().filter(|e| e["qualified"] != true).count();
    if failed > 0 {
        return Err(format!("{failed} packet(s) do not qualify").into());
    }
    Ok(())
}

/// The emit's own qualification of what it wrote, recorded in `build.json`
/// `lean.bundle_qualification`; `strict` fails the emit on any gap.
fn qualify_emit(
    scope: &std::path::Path,
    build_json: &std::path::Path,
    policy: LeanQualify,
) -> Result<(), Box<dyn std::error::Error>> {
    let (qualified, record) = match qualify_json(scope, true) {
        Ok(packets) => {
            for e in &packets {
                info!(packet = %e["packet"], qualified = %e["qualified"],
                    gaps = %e["qualification"]["gaps"], "lean qualification");
            }
            let qualified = packets.iter().all(|e| e["qualified"] == true);
            let packets: Vec<_> = packets
                .iter()
                .map(|e| {
                    serde_json::json!({
                        "packet": std::path::Path::new(e["packet"].as_str().unwrap_or_default())
                            .file_name().and_then(|f| f.to_str()),
                        "qualified": e["qualified"],
                        "gaps": e["qualification"]["gaps"],
                    })
                })
                .collect();
            (
                qualified,
                serde_json::json!({"qualified": qualified, "packets": packets}),
            )
        }
        Err(error) => (
            false,
            serde_json::json!({"qualified": false, "error": error}),
        ),
    };
    let mut record = record;
    record["policy"] = serde_json::json!(format!("{policy:?}").to_lowercase());
    if build_json.is_file() {
        let mut build: serde_json::Value = serde_json::from_slice(&std::fs::read(build_json)?)?;
        build["lean"]["bundle_qualification"] = record.clone();
        std::fs::write(build_json, serde_json::to_vec_pretty(&build)?)?;
    }
    if qualified {
        info!(scope = %scope.display(), "lean bundle qualification complete");
    } else if policy == LeanQualify::Strict {
        return Err(format!("strict lean qualification failed: {record}").into());
    } else {
        warn!(scope = %scope.display(), "lean bundle qualification incomplete (recorded in build.json)");
    }
    Ok(())
}

/// `--emit devblob+cubin`: drive the Phase-A CMake target with the defines the
/// manifest asked for.
///
/// The manifest is the ONLY input. `requires` is the correctness half (a missing
/// arm is `default: __trap()` at first launch, which reads as a driver bug) and
/// `recommends` is the performance half (`GV_MM_MAX`, `PLOW_NV_FA_GF_FULL` — both
/// derived by rule from the packet's own shapes, both worth double-digit
/// percentages when wrong).
///
/// The toolkit check is up front and by name. `plowc --emit devblob` must keep
/// working on a machine with no CUDA at all — the README promises exactly that —
/// so the failure here has to be a clear sentence, not a cmake backtrace.
fn build_cubin_from_manifest(
    pkt: &std::path::Path,
    arch: &str,
    segmented: bool,
    speech: bool,
    t3: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if arch.starts_with("gfx") {
        return build_hsaco_from_packet(pkt, arch);
    }
    let mpath = pkt.with_file_name("build.json");
    let man: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&mpath)
            .map_err(|e| format!("--emit devblob+cubin: cannot read {}: {e}", mpath.display()))?,
    )?;

    // The dev shell exports PLOW_NVCC (nix toolkit); /usr/local/cuda is the non-nix default.
    let nvcc = std::env::var_os("PLOW_NVCC")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/usr/local/cuda/bin/nvcc"));
    if !nvcc.exists() {
        return Err(format!(
            "--emit devblob+cubin needs a CUDA toolkit: {} not found. The packet and \
             {} were written successfully — build the object separately (see \
             runtime/CMakeLists.txt) or use --emit devblob, \
             which needs no toolkit.",
            nvcc.display(),
            mpath.display()
        )
        .into());
    }
    if which_cmake().is_none() {
        return Err(format!(
            "--emit devblob+cubin needs `cmake` on PATH (the packet and {} were \
             written successfully). --emit devblob needs no toolchain at all.",
            mpath.display()
        )
        .into());
    }

    // The manifest is arch-agnostic on purpose; picking the backend is this
    // function's job (hipcc → .hsaco is `build_hsaco_from_packet`).
    let flags = man
        .get("backends")
        .and_then(|b| b.get("nvcc"))
        .ok_or_else(|| format!("{}: no nvcc backend section", mpath.display()))?;
    let arch_option = cubin_arch_option(arch)?;
    let list = |k: &str| -> Vec<String> {
        flags
            .get(k)
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default()
    };
    let (req, rec) = (list("requires"), list("recommends"));
    info!(requires = ?req, recommends = ?rec, "building interpreter object from manifest");

    // `requires` maps onto the CMake options; `recommends` are raw defines the
    // table appends verbatim. PLOW_NV_FA_GF_FULL has its own cache variable (it
    // must reach every decode-family object from one place — that was bug #2),
    // so route it there rather than into the raw-append bucket.
    let mut args: Vec<String> = vec![arch_option.into()];
    if !req.iter().any(|d| d.starts_with("PLOW_NV_GEMMA")) {
        args.push("-DPLOW_CUBIN_GEMMA=OFF".into());
    }
    if req.iter().any(|d| d.starts_with("PLOW_NV_W8A8")) {
        args.push("-DPLOW_NV_W8A8=ON".into());
    }
    if req.iter().any(|d| d.starts_with("PLOW_NV_W8A16")) {
        args.push("-DPLOW_NV_W8A16=ON".into());
    }
    if req.iter().any(|d| d.starts_with("PLOW_FP8_KV")) {
        args.push("-DPLOW_FP8_KV=ON".into());
        args.push("-DPLOW_SM120_CUBIN_FP8KV=ON".into());
    }
    if req.iter().any(|d| d.starts_with("PLOW_NV_PF_GEMV_HEAD")) {
        args.push("-DPLOW_NV_PF_GEMV_HEAD=ON".into());
    }
    if let Some(option) = packed_prefill_cubin_option(&man) {
        args.push(option.into());
    }
    if routed_decode_required(&man) {
        args.push("-DPLOW_CUBIN_ROUTED_DECODE=ON".into());
    }
    if man.pointer("/tuning/gemv_wide").is_some() {
        args.push("-DPLOW_CUBIN_GEMV_WIDE=ON".into());
    }
    if man.pointer("/tuning/row_slot_twin").is_some() {
        args.push("-DPLOW_CUBIN_ROW_SLOT_TWIN=ON".into());
    }
    if man
        .pointer("/tuning/fp8_decode_tc64")
        .and_then(serde_json::Value::as_bool)
        == Some(true)
    {
        args.push("-DPLOW_CUBIN_FP8_TC64_DEPTH2=ON".into());
    }
    if segmented || manifest_requires_segmented_prefill(&man) {
        args.push("-DPLOW_SM120_CUBIN_SEG=ON".into());
    }
    // A required hd128 GQA grouping is correctness (the kernel traps on GF not dividing gqa).
    // The Qwen GDN arms, the Gemma3 (1 + w) norm and the span-attention staging (FA_PIPE=0)
    // have no CMake option; without the define plowrt refuses the packet at load.
    let mut extra: Vec<String> = req
        .iter()
        .filter(|d| {
            d.starts_with("PLOW_NV_FA_GF=")
                || d.starts_with("PLOW_NV_QWEN_GDN=")
                || d.starts_with("PLOW_NV_FP8_M1=")
                || d.starts_with("PLOW_NV_FP8_M1_TMA=")
                || d.starts_with("PLOW_NV_FP8_M1_XCACHE=")
                || d.starts_with("PLOW_NV_FP8_M1_FAST_ACCUM=")
                || d.starts_with("PLOW_NV_FP8_M1_BK1024=")
                || d.starts_with("PLOW_NV_QUANT_FP8_VLLM=")
                || d.starts_with("PLOW_NV_TMA_GEMM=")
                || d.starts_with("PLOW_NV_FP8_PF_SCALE_WFIRST=")
                || d.starts_with("PLOW_NV_GEMMA3=")
                || d.starts_with("PLOW_NV_FA_PIPE=")
        })
        .map(|d| format!("-D{d}"))
        .collect();
    for d in &rec {
        match d.split_once('=') {
            Some(("PLOW_NV_FA_GF_FULL", v)) => args.push(format!("-DPLOW_NV_FA_GF_FULL={v}")),
            _ => extra.push(format!("-D{d}")),
        }
    }
    if !extra.is_empty() {
        args.push(format!("-DPLOW_EXTRA_DEFINES={}", extra.join(" ")));
    }
    args.push(format!("-DPLOW_CUBIN_ARCH={arch}"));
    args.push(format!("-DPLOW_CUBIN_NVCC={}", nvcc.display()));
    // The codec is a packet (codec.pkt); no native codec object is shipped.
    let _ = speech;
    args.push("-DPLOW_TTS_SNAC=OFF".into());
    // The vocoder is a packet (s3gen.pkt); no native vocoder object is shipped.
    let _ = t3;
    args.push("-DPLOW_TTS_S3GEN=OFF".into());
    // An ASR packet's audio encoder runs the FP32 speech arms, which only the _speech object has.
    let asr = [
        "encoder.pkt",
        "codec.pkt",
        "s3gen.pkt",
        "mm_vision.pkt",
        "mm_audio.pkt",
    ]
    .iter()
    .any(|f| pkt.with_file_name(f).is_file());
    args.push(format!(
        "-DPLOW_CUBIN_SPEECH={}",
        if asr { "ON" } else { "OFF" }
    ));
    if asr
        && man
            .pointer("/objects/speech_conv/required")
            .and_then(serde_json::Value::as_bool)
            == Some(true)
    {
        args.push("-DPLOW_CUBIN_SPEECH_CONV=ON".into());
    }

    let out_dir = pkt.parent().map(PathBuf::from).unwrap_or_default();
    let config = pkt.with_file_name("plow_config.h");
    if !config.is_file() {
        return Err(format!(
            "--emit devblob+cubin: packet config {} was not emitted",
            config.display()
        )
        .into());
    }
    args.push(cubin_config_option(&config));
    let build_dir = out_dir.join(".cubin-build");
    let runtime_dir = repo_runtime_dir()?;
    args.push(format!("-DPLOW_CUBIN_DIR={}", out_dir.display()));

    let status = std::process::Command::new("cmake")
        .arg("-S")
        .arg(&runtime_dir)
        .arg("-B")
        .arg(&build_dir)
        .args(&args)
        .status()?;
    if !status.success() {
        return Err(format!("cmake configure failed ({status})").into());
    }
    let mut build = std::process::Command::new("cmake");
    build
        .arg("--build")
        .arg(&build_dir)
        .args(["--target", "sm120_cubins"]);
    // The object rows are independent NVCC jobs. Leave explicit job limits and
    // enclosing make jobservers in control.
    if std::env::var_os("CMAKE_BUILD_PARALLEL_LEVEL").is_none()
        && std::env::var_os("MAKEFLAGS").is_none_or(|v| v.is_empty())
    {
        let jobs = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
        build.arg("--parallel").arg(jobs.to_string());
    }
    let status = build.status()?;
    if !status.success() {
        return Err(format!("cmake build failed ({status})").into());
    }
    info!(out = %out_dir.display(), "interpreter object built");
    Ok(())
}

/// `--emit devblob+cubin` on an AMD arch: `scripts/build_gfx942.sh` in its `PLOW_HSACO_CONFIG`
/// mode, which stamps every row with the packet hash and derives the object set (decode batch,
/// tiers, opt-in arms) from the packet's `plow_config.h`. Writes `<assets>/hsaco`, where
/// `plowrt serve` looks by default.
fn build_hsaco_from_packet(pkt: &Path, arch: &str) -> Result<(), Box<dyn std::error::Error>> {
    let script = hsaco_build_script(arch)?;
    let config = pkt.with_file_name("plow_config.h");
    if !config.is_file() {
        return Err(format!(
            "--emit devblob+cubin: packet config {} was not emitted",
            config.display()
        )
        .into());
    }
    // Absolute: the script changes into its output directory before reading either.
    let config = std::fs::canonicalize(&config)?;
    if std::env::var_os("PLOW_HIPCC").is_none() {
        return Err(format!(
            "--emit devblob+cubin --arch {arch} needs the ROCm toolchain from `nix develop` \
             (PLOW_HIPCC is unset). The packet and {} were written successfully; build the \
             objects with scripts/{script}, or use --emit devblob.",
            config.display()
        )
        .into());
    }
    let root = repo_runtime_dir()?
        .parent()
        .map(Path::to_path_buf)
        .ok_or("--emit devblob+cubin: runtime/ has no parent directory")?;
    let out = config.with_file_name("hsaco");
    let status = std::process::Command::new("bash")
        .arg(root.join("scripts").join(script))
        .arg(&out)
        .env("PLOW_HIP_ARCH", arch)
        .env("PLOW_HSACO_CONFIG", &config)
        .status()?;
    if !status.success() {
        return Err(format!("scripts/{script} failed ({status})").into());
    }
    info!(out = %out.display(), "interpreter objects built");
    Ok(())
}

fn hsaco_build_script(arch: &str) -> Result<&'static str, String> {
    match arch {
        "gfx942" | "gfx1201" => Ok("build_gfx942.sh"),
        // build_gfx950.sh's config mode does not derive the decode batch from the packet, so
        // an emitted object could be narrower than the packet and refused at load.
        "gfx950" => Err("--emit devblob+cubin: gfx950 objects are built by \
             scripts/build_gfx950.sh with the packet's decode batch set explicitly; \
             use --emit devblob and run it."
            .into()),
        _ => Err(format!(
            "--emit devblob+cubin: no served interpreter object is defined for --arch {arch}; \
             supported AMD architectures are gfx942 and gfx1201."
        )),
    }
}

fn effective_uniseg(
    arch: &str,
    cpu: bool,
    configured: bool,
    segmented: bool,
    env_present: bool,
) -> bool {
    if segmented {
        false
    } else if (arch.starts_with("sm_120") || arch == "metal3" || cpu) && !env_present {
        true
    } else {
        configured
    }
}

fn cubin_config_option(config: &Path) -> String {
    format!("-DPLOW_CUBIN_CONFIG={}", config.display())
}

fn packed_prefill_cubin_option(manifest: &serde_json::Value) -> Option<&'static str> {
    manifest
        .pointer("/objects/packed_prefill/required")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
        .then_some("-DPLOW_CUBIN_PACKED_PREFILL=ON")
}

fn routed_decode_required(manifest: &serde_json::Value) -> bool {
    manifest
        .pointer("/objects/routed_decode/required")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
}

fn manifest_requires_segmented_prefill(manifest: &serde_json::Value) -> bool {
    manifest
        .get("programs")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|programs| {
            programs.iter().any(|program| {
                program.get("kind").and_then(serde_json::Value::as_str) == Some("prefill")
                    && program
                        .get("segment")
                        .and_then(serde_json::Value::as_u64)
                        .is_some_and(|segment| segment > 0)
            })
        })
}

fn cubin_arch_option(arch: &str) -> Result<&'static str, String> {
    match arch {
        "sm_90a" => Ok("-DPLOW_SM90A_CUBIN=ON"),
        "sm_120a" => Ok("-DPLOW_SM120_CUBIN=ON"),
        "sm_89" => Ok("-DPLOW_SM89_CUBIN=ON"),
        _ if devgen::target_is_cpu(arch, "") => Err(format!(
            "--emit devblob+cubin: --arch {arch} is a CPU target; the CPU engine needs no \
             interpreter object, use --emit devblob."
        )),
        _ => Err(format!(
            "--emit devblob+cubin: no served interpreter object is defined for --arch {arch}; \
             supported CUDA architectures are sm_90a, sm_120a and sm_89."
        )),
    }
}

fn which_cmake() -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|p| {
        std::env::split_paths(&p)
            .map(|d| d.join("cmake"))
            .find(|c| c.is_file())
    })
}

/// Locate `runtime/` — `PLOW_ROOT` if set (a worktree builds its OWN source),
/// else walk up from the executable, else the current directory.
fn repo_runtime_dir() -> Result<PathBuf, Box<dyn std::error::Error>> {
    if let Ok(r) = std::env::var("PLOW_ROOT") {
        let d = PathBuf::from(r).join("runtime");
        if d.join("CMakeLists.txt").exists() {
            return Ok(d);
        }
    }
    let mut cur = std::env::current_dir()?;
    loop {
        let d = cur.join("runtime");
        if d.join("CMakeLists.txt").exists() {
            return Ok(d);
        }
        if !cur.pop() {
            break;
        }
    }
    Err(
        "--emit devblob+cubin: cannot find runtime/CMakeLists.txt — set PLOW_ROOT \
         to the repository root"
            .into(),
    )
}

/// Create `link` → `target`, replacing any existing entry. Unix-only; the
/// runtime this serves is Linux/CUDA/ROCm.
#[cfg(unix)]
fn symlink_force(target: &std::path::Path, link: &std::path::Path) -> std::io::Result<()> {
    let _ = std::fs::remove_file(link);
    std::os::unix::fs::symlink(target, link)
}
fn copy_force(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
    let _ = std::fs::remove_file(to);
    std::fs::copy(from, to).map(drop)
}
#[cfg(not(unix))]
fn symlink_force(_target: &std::path::Path, _link: &std::path::Path) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "devblob bundle symlinks require a Unix host",
    ))
}

fn init_logging() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("plowc=info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .with_writer(std::io::stderr)
        .init();
}

// Same pattern as `--lean-verify` without `lean-verify`: the CLI surface
// stays stable, the un-featured build answers with an error at runtime.
#[cfg(not(feature = "tuner"))]
fn run_tune(_t: &TuneCli, _cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    Err("this plowc was built without the `tuner` feature; \
         rebuild with `--features tuner` to use `plowc tune`"
        .into())
}

#[cfg(feature = "tuner")]
fn run_tune(t: &TuneCli, cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    // The compile whose demand is being observed, from the TOP-LEVEL flags — the same words the
    // build states it in. `None` when no checkpoint was given, which is what makes the
    // derive-based actions refuse rather than silently derive some default model's demand.
    let emit_spec = |req: &str| -> Result<tune::demand::EmitSpec, Box<dyn std::error::Error>> {
        let dir = cli.hf_dir.clone().ok_or_else(|| {
            format!(
                "{req} derives the compiler's demand by running a real emit, so it needs a \
                 checkpoint: `plowc --hf-dir <ckpt> --max-ctx <c> --n-cu <n> --num-gpus <g> tune \
                 …`. The flags go BEFORE the `tune` word because they are the compile's flags."
            )
        })?;
        let mut emit_cfg = cli.emit_cfg.clone();
        emit_cfg.tunedb = Some(t.db.to_string_lossy().into_owned());
        Ok(tune::demand::EmitSpec {
            hf_dir: dir,
            ctx: cli.max_ctx,
            n_cu: if cli.n_cu > 0 {
                cli.n_cu
            } else {
                hwspec::registry::lookup(&cli.gpu)
                    .map(|s| s.sm_count)
                    .ok_or_else(|| format!("unknown GPU {:?}; pass --n-cu explicitly", cli.gpu))?
            },
            tp: cli.num_gpus.max(1) as u32,
            gpu: cli.gpu.clone(),
            arch: cli.arch.clone(),
            emit_cfg,
            db: t.db.clone(),
        })
    };

    // `--status` / `--shape` are the pre-subcommand spellings, kept live.
    let word = t.action.clone().unwrap_or_else(|| {
        if t.status {
            "status".into()
        } else if t.shape.is_some() {
            "select".into()
        } else {
            "inventory".into()
        }
    });

    let action = match word.as_str() {
        "inventory" => TuneAction::Inventory,
        "select" => {
            let s = t
                .shape
                .as_ref()
                .ok_or("`tune select` needs --shape M,N,K")?;
            let (m, n, k) = tune::parse_shape(s)?;
            TuneAction::Select { m, n, k }
        }
        // Coverage is optional here on purpose: the digest census and the total-staleness alarm
        // are the part that outranks coverage, and they need no checkpoint at all.
        "status" => TuneAction::Status {
            coverage_from: cli
                .hf_dir
                .as_ref()
                .map(|_| emit_spec("coverage"))
                .transpose()?,
        },
        "regress" => TuneAction::Regress {
            threshold: t.threshold,
        },
        "shapes" => TuneAction::Shapes(emit_spec("`tune shapes`")?),
        "best" => TuneAction::Best {
            quant: t.quant.clone(),
        },
        "ingest" => TuneAction::Ingest {
            samples: t
                .samples
                .clone()
                .ok_or("`tune ingest` needs --samples <sweep.jsonl>")?,
            campaign: t.campaign.clone(),
            provisional: t.provisional,
        },
        "gemm" => TuneAction::Gemm(Box::new(tune::gemm::Campaign {
            obj: t
                .obj
                .clone()
                .ok_or("`tune gemm` needs --obj <dir with test_kernels.elf>")?,
            samples: t
                .samples
                .clone()
                .ok_or("`tune gemm` needs --samples <out.jsonl> for the raw sample rows")?,
            shapes: if t.shapes == "auto" {
                tune::gemm::ShapeSource::Auto(emit_spec("`--shapes auto`")?)
            } else {
                tune::gemm::ShapeSource::File(PathBuf::from(&t.shapes))
            },
            lease: t.lease,
            no_ingest: t.no_ingest,
            db: t.db.clone(),
            campaign: t.campaign.clone(),
            provisional: t.provisional,
            dry_run: t.dry_run,
        })),
        other => {
            return Err(format!(
                "unknown tune action {other:?}; expected one of: \
                 inventory, select, status, regress, shapes, gemm, ingest, best"
            )
            .into())
        }
    };

    tune::run(&TuneOptions {
        root: t.root.clone(),
        gpu: t.gpu.clone(),
        profile: tune::parse_profile(&t.profile)?,
        db: t.db.clone(),
        action,
    })
}

fn run(cli: Cli) -> Result<Report, Box<dyn std::error::Error>> {
    let source = match (&cli.model, &cli.net, &cli.hf_dir) {
        (Some(id), _, _) => Source::Model(id.clone()),
        (_, Some(path), _) => {
            let json = std::fs::read_to_string(path)?;
            Source::Net(serde_json::from_str::<NetConfig>(&json)?)
        }
        (_, _, Some(dir)) => Source::HfDir(dir.clone()),
        (None, None, None) => {
            return Err("one of --model, --net, --hf-dir, or --gguf is required".into());
        }
    };

    // Resolve batch/seq from preset if given, else use CLI defaults.
    let (batches, seqs) = if let Some(preset) = cli.preset {
        (preset.batches(), preset.seqs())
    } else {
        (cli.batch, cli.seq)
    };

    info!(
        network = %source.name(),
        batches = ?batches,
        ctx_lengths = ?seqs,
        phases = ?cli.phase.phases(),
        "bucket ladder resolved"
    );

    // Derive output directory: plow-out/<model-slug>/ when --out not explicit.
    let out = cli.out.unwrap_or_else(|| {
        let slug = source.name();
        PathBuf::from("plow-out").join(slug)
    });

    let opts = Options {
        no_tuning: cli.no_tuning,
        tuning_db: cli.tuning_db,
        gpu: cli.gpu,
        num_gpus: cli.num_gpus,
        parallel: cli.parallel,
        unit_shares: match &cli.unit_shares {
            None => None,
            Some(spec) => Some(parse_unit_shares(spec)?),
        },
        batches,
        seqs,
        phases: cli.phase.phases(),
        page_kib: cli.page_kib,
        out,
        // PACKET PATH. `Options::lean_verify` is a LIBRARY opt-in and keeps its
        // hard-fail contract (`PlowcError::LeanVerifyDisabled` / `LeanVerifySpawn`)
        // — `tests/lean_verify_disabled.rs` pins that. The default-on + degrade
        // policy therefore lives HERE, at the CLI, which is the layer that has a
        // default to speak of.
        //
        // Note this path runs the verifier ONCE PER BUCKET (a `run_lean_verify`
        // call per `{phase}_b{batch}_s{seq}` stem, checkpoints A/B/D/E/F each
        // time), so a per-bucket spawn against a missing binary is exactly what
        // resolving the flag once, up front, avoids.
        lean_verify: cli.lean_verify && lean_unavailable_reason().is_none(),
        counter_elim: cli.counter_elim,
        scope_narrow: cli.scope_narrow,
        prefetch: cli.prefetch,
        sram_fit: cli.sram_fit,
        lean_oracle: cli.lean_oracle && lean_unavailable_reason().is_none(),
        emit_sample: cli.emit_sample,
        emit_tokenize: cli.emit_tokenize,
        emit_trace: cli.emit_trace,
        kv: plowc::KvConfig {
            block_tokens: cli.kv_block_tokens,
            initial_blocks: cli.kv_initial_blocks,
        },
        weight_dtype_override: match cli.weight_dtype.as_str() {
            "auto" => None,
            "bf16" => Some(nn_graph::DType::BF16),
            "fp8" => Some(nn_graph::DType::F8E4M3),
            "f4" | "mx" => Some(nn_graph::DType::F4),
            other => {
                return Err(format!(
                    "unknown --weight-dtype {other:?}: expected auto, bf16, fp8, or f4"
                )
                .into());
            }
        },
    };
    let (l2_sram_kib, l3_sram_mib) =
        resolve_intel_sram_budgets(&cli.intel_cpu, cli.l2_sram_kib, cli.l3_sram_mib);
    tracing::info!(
        profile = %cli.intel_cpu,
        l2_sram_kib,
        l3_sram_mib,
        no_smt = cli.no_smt,
        "Intel CPU Pseudo-Lock SRAM Roofline Configuration"
    );
    Ok(plowc::compile_named(&source, &opts, cli.served_name)?)
}

/// Resolve Intel CPU SRAM budgets based on target profile or hardware detection.
/// Returns (l2_kib, l3_mib).
fn resolve_intel_sram_budgets(profile: &str, l2_override: u64, l3_override: u64) -> (u64, u64) {
    if l2_override > 0 && l3_override > 0 {
        return (l2_override, l3_override);
    }
    let (detected_l2, detected_l3) = match profile.to_ascii_lowercase().as_str() {
        "xeon6" | "graniterapids" | "gnr" => (1920, 420),
        "xeon5" | "emeralds" | "emr" => (1792, 280),
        "xeon4" | "sapphirerapids" | "spr" => (1792, 90),
        "client" | "arrowlake" | "raptorlake" => (1536, 24),
        _ => {
            let l2_k = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cache/index2/size")
                .ok()
                .and_then(|s| {
                    s.trim()
                        .strip_suffix('K')
                        .and_then(|v| v.parse::<u64>().ok())
                })
                .unwrap_or(2048);
            let l3_k = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cache/index3/size")
                .ok()
                .and_then(|s| {
                    s.trim()
                        .strip_suffix('K')
                        .and_then(|v| v.parse::<u64>().ok())
                })
                .unwrap_or(491520);
            let l2 = (l2_k * 15) / 16;
            let l3 = ((l3_k / 1024) * 14) / 16;
            (l2.max(512), l3.max(16))
        }
    };
    let l2 = if l2_override > 0 {
        l2_override
    } else {
        detected_l2
    };
    let l3 = if l3_override > 0 {
        l3_override
    } else {
        detected_l3
    };
    (l2, l3)
}

/// Print the compiler-pass statistics + runtime estimates as a table.
fn print_report(r: &Report) {
    println!("network   {}", r.network);
    println!("tuning    {} — {}", r.tuning_tier, r.tuning_provenance);
    println!("target    {} × {}  ({:?})", r.num_gpus, r.gpu, r.parallel);
    if let Some(f) = &r.fusion {
        println!(
            "fusion    {} ops → {} ops ({} fused)",
            f.ops_before, f.ops_after, f.fused
        );
    }
    match &r.weight {
        Some(w) => println!(
            "weights   shared={}  layout=(bn={}, bk={})",
            r.weight_shared, w.bn, w.bk
        ),
        None => println!("weights   (no GEMM weights to lay out)"),
    }
    if let Some(k) = &r.kv {
        println!(
            "kv-cache  block_seq={} kv_heads={} head_dim={}",
            k.block_seq, k.kv_heads, k.head_dim
        );
    }
    println!();
    println!(
        "{:<8} {:>6} {:>6} {:>7} {:>6} {:>6} {:>10} {:>12} {:>20}",
        "phase",
        "batch",
        "seq",
        "tiles",
        "tasks",
        "insts",
        "pkt-bytes",
        "makespan",
        "ideal (lost%)"
    );
    for b in &r.buckets {
        let lost = if b.makespan > 0 {
            100.0 * (b.makespan.saturating_sub(b.ideal_makespan)) as f64 / b.makespan as f64
        } else {
            0.0
        };
        println!(
            "{:<8} {:>6} {:>6} {:>7} {:>6} {:>6} {:>10} {:>12} {:>12} ({:>4.1}%)",
            b.phase,
            b.batch,
            b.seq,
            b.tile_nodes,
            b.tasks,
            b.instructions,
            b.packet_bytes,
            b.makespan,
            b.ideal_makespan,
            lost
        );
    }
    println!("\nwrote {} packet streams + weights.json", r.buckets.len());

    if let Some(a) = &r.assets {
        println!();
        println!("hbm memory regions (peak across compiled buckets):");
        let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
        println!("  weights          {:>10.2} MB", mb(a.regions.weights));
        println!(
            "  kv-cache (peak)  {:>10.2} MB",
            mb(a.regions.kv_cache_peak)
        );
        println!("  scratch  (peak)  {:>10.2} MB", mb(a.regions.scratch_peak));
        println!(
            "  request-io (peak){:>10.2} MB",
            mb(a.regions.request_io_peak)
        );
        if a.regions.static_ > 0 {
            println!("  static           {:>10.2} MB", mb(a.regions.static_));
        }
        if a.regions.persistent > 0 {
            println!("  persistent       {:>10.2} MB", mb(a.regions.persistent));
        }
        println!(
            "  total (peak)     {:>10.2} MB / {:>7.2} GB HBM  (headroom {:.2} GB)",
            mb(a.regions.total_hbm_peak),
            a.regions.hbm_capacity as f64 / 1e9,
            a.regions.hbm_headroom as f64 / 1e9,
        );
        println!(
            "  peak bucket:     phase={} batch={} seq={}",
            a.regions.peak_bucket.phase, a.regions.peak_bucket.batch, a.regions.peak_bucket.seq
        );

        println!();
        println!("on-disk artifacts:");
        let kb = |b: u64| b as f64 / 1024.0;
        println!(
            "  packets total    {:>10.1} KB",
            kb(a.on_disk.packets_total)
        );
        println!(
            "  map.json total   {:>10.1} KB",
            kb(a.on_disk.map_json_total)
        );
        if a.on_disk.trace_json_total > 0 {
            println!(
                "  trace.json total {:>10.1} KB",
                kb(a.on_disk.trace_json_total)
            );
        }
        println!("  weights.json     {:>10.1} KB", kb(a.on_disk.weights_json));
        println!(
            "  footprint j+csv  {:>10.1} KB",
            kb(a.on_disk.footprint_json + a.on_disk.footprint_csv)
        );
        println!("  grand total      {:>10.1} KB", kb(a.on_disk.grand_total));
    }
}

/// Print every recognized GPU name and its short aliases.
fn print_gpu_list() {
    println!("Recognized GPU specs (--gpu accepts any name or alias, case-insensitive):\n");
    for spec in hwspec::registry::ALL {
        let aliases: Vec<&str> = hwspec::registry::ALIASES
            .iter()
            .filter(|(_, canon)| canon.eq_ignore_ascii_case(spec.name))
            .map(|(alias, _)| *alias)
            .collect();
        if aliases.is_empty() {
            println!("  {}", spec.name);
        } else {
            println!("  {:30} aliases: {}", spec.name, aliases.join(", "));
        }
    }
}

/// The kimi_k3 builder refuses a `vision_config` because a text-only *compile*
/// would load, run, and be silently wrong on image prompts. A viz is a picture,
/// not a runnable artifact, so that failure mode does not exist here: strip the
/// key and draw the text tower, loudly. Scoped to kimi_k3 — gemma4 multimodal
/// *dispatches* on `vision_config` and must keep seeing it.
fn viz_strip_vision(json: &str) -> String {
    let Ok(mut v) = serde_json::from_str::<serde_json::Value>(json) else {
        return json.to_string();
    };
    if v.get("model_type").and_then(|m| m.as_str()) == Some("kimi_k3")
        && v.get("vision_config")
            .map(|c| !c.is_null())
            .unwrap_or(false)
    {
        warn!("kimi_k3 vision_config ignored for viz: drawing the TEXT tower only");
        v.as_object_mut().map(|o| o.remove("vision_config"));
        return v.to_string();
    }
    json.to_string()
}

/// Build a complete `VizModelBundle` for visualization from a model source:
/// a checkpoint directory, a config JSON, or an HF model id.
#[derive(Default)]
struct VizBuildOptions<'a> {
    packet: bool,
    batch: Option<i64>,
    seq: Option<i64>,
    network: Option<&'a str>,
    revision: Option<&'a str>,
    validate_checkpoint: bool,
    task: Option<&'a str>,
}

fn viz_build_bundle(
    src: &str,
    options: &VizBuildOptions<'_>,
) -> Result<nn_graph::viz::VizModelBundle, String> {
    if options.packet
        || std::path::Path::new(src)
            .extension()
            .is_some_and(|e| e == "pkt")
    {
        if options.validate_checkpoint || options.revision.is_some() {
            return Err("--packet reads compiled metadata; --revision and --validate-checkpoint apply to checkpoint/config sources".into());
        }
        let mut bundle = plowc::viz_packet::bundle_from_path(std::path::Path::new(src))?;
        let metadata = serde_json::to_vec(&bundle).map_err(|e| e.to_string())?;
        bundle.provenance = Some(nn_graph::viz::VizProvenance {
            revision: None,
            source_kind: "packet_metadata",
            source_sha256: plow_asset::knob::sha256_hex(&metadata),
            generator_version: env!("CARGO_PKG_VERSION").into(),
            bindings: Default::default(),
        });
        return viz_pick_network(bundle, options.network);
    }
    let mut bind = nn_graph::Bindings::new();
    let mut bindings = std::collections::BTreeMap::new();
    if let Some(v) = options.batch {
        bind.insert("B", v);
        bindings.insert("B".into(), v);
    }
    if let Some(v) = options.seq {
        bind.insert("S", v);
        bind.insert("L", v);
        bindings.insert("S".into(), v);
        bindings.insert("L".into(), v);
    }

    let p = std::path::Path::new(src);
    let revision = if p.exists() {
        if options.revision.is_some() {
            return Err("--revision is for Hugging Face sources; use a pinned local snapshot directory instead".into());
        }
        None
    } else {
        Some(nn_graph::hub::resolve_revision(src, options.revision).map_err(|e| e.to_string())?)
    };
    // `…/models--org--name/snapshots/<sha>` (the HF cache) is titled `name`.
    let name = |p: &std::path::Path| {
        let file = |p: &std::path::Path| p.file_name().map(|s| s.to_string_lossy().into_owned());
        let repo = p
            .parent()
            .filter(|s| file(s).as_deref() == Some("snapshots"))
            .and_then(|s| s.parent())
            .and_then(file)
            .and_then(|r| r.rsplit("--").next().map(String::from));
        repo.or_else(|| file(p)).unwrap_or_else(|| src.to_string())
    };
    let (json, title, pipeline) = if p.is_dir() {
        if p.join("model_index.json").is_file() && !p.join("config.json").is_file() {
            let index = std::fs::read_to_string(p.join("model_index.json"))
                .map_err(|e| format!("cannot read model_index.json in {src:?}: {e}"))?;
            (index, name(p), true)
        } else {
            let json = std::fs::read_to_string(p.join("config.json"))
                .map_err(|e| format!("cannot read config.json in {src:?}: {e}"))?;
            (json, name(p), false)
        }
    } else if p.is_file() {
        let json = std::fs::read_to_string(p).map_err(|e| format!("cannot read {src:?}: {e}"))?;
        let title = p
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "network".into());
        (json, title, false)
    } else {
        info!(model = %src, "resolving model config from HuggingFace hub");
        let title = src.rsplit('/').next().unwrap_or(src).to_string();
        match nn_graph::hub::fetch_file_at_revision(src, "config.json", revision.as_deref()) {
            Ok(json) => (json, title, false),
            Err(config_err) => {
                let Ok(index) = nn_graph::hub::fetch_file_at_revision(
                    src,
                    "model_index.json",
                    revision.as_deref(),
                ) else {
                    return Err(format!("hub fetch failed for {src:?}: {config_err}"));
                };
                (index, title, true)
            }
        }
    };

    let source = if p.exists() { title.as_str() } else { src };
    let mut bundle = if pipeline {
        let read = |f: &str| {
            nn_graph::hub::fetch_file_at_revision(src, f, revision.as_deref())
                .map_err(|e| e.to_string())
        };
        nn_graph::viz::bundle_from_diffusers(&json, read, &title, source, &bind)?
    } else {
        nn_graph::viz::bundle_from_config_json(&viz_strip_vision(&json), &title, source, &bind)
            .map_err(|e| format!("viz build failed for {src:?}: {e}"))?
    };
    if options.task == Some("tts") && bundle.modality == nn_graph::viz::ModelModality::Llm {
        bundle.modality = nn_graph::viz::ModelModality::Tts;
        bundle.networks[0].title = "Codec language model".into();
        bundle.networks[0].description = "Text to codec tokens; audio decoder not included".into();
        bundle.notes.push("Partial speech pipeline: the codec language model is shown, but the audio codec / waveform decoder is not supplied by this source.".into());
    }
    if options.validate_checkpoint {
        let root = if p.is_file() {
            p.parent()
                .unwrap_or_else(|| std::path::Path::new("."))
                .to_string_lossy()
                .into_owned()
        } else {
            src.to_string()
        };
        if pipeline {
            for net in &mut bundle.networks {
                let tensors =
                    nn_graph::hub::checkpoint_tensors(&root, revision.as_deref(), Some(&net.id))
                        .map_err(|e| e.to_string())?;
                net.validate_checkpoint(&tensors)?;
            }
        } else {
            let tensors = nn_graph::hub::checkpoint_tensors(&root, revision.as_deref(), None)
                .map_err(|e| e.to_string())?;
            for net in &mut bundle.networks {
                net.validate_checkpoint(&tensors)?;
            }
        }
    }
    bundle.provenance = Some(nn_graph::viz::VizProvenance {
        revision,
        source_kind: "config",
        source_sha256: plow_asset::knob::sha256_hex(json.as_bytes()),
        generator_version: env!("CARGO_PKG_VERSION").into(),
        bindings,
    });
    viz_pick_network(bundle, options.network)
}

fn viz_pick_network(
    mut bundle: nn_graph::viz::VizModelBundle,
    network: Option<&str>,
) -> Result<nn_graph::viz::VizModelBundle, String> {
    if let Some(net) = network {
        if !bundle.networks.iter().any(|n| n.id == net) {
            let ids: Vec<&str> = bundle.networks.iter().map(|n| n.id.as_str()).collect();
            return Err(format!("unknown network {net:?}; this model has {ids:?}"));
        }
        bundle.default_network = net.to_string();
    }
    Ok(bundle)
}

/// Percent-decode a URL query value (enough for model ids and paths).
fn urldecode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'%' => {
                let hex = |c: u8| (c as char).to_digit(16);
                if let (Some(h), Some(l)) = (
                    b.get(i + 1).copied().and_then(hex),
                    b.get(i + 2).copied().and_then(hex),
                ) {
                    out.push((h * 16 + l) as u8);
                    i += 3;
                    continue;
                }
                out.push(b'%');
                i += 1;
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `plowc viz`: build the nn-graph from the given source and either serve
/// or dump a self-contained HTML visualization.
///
/// Sources, in priority order: `--hf-dir`, `--model` (HF hub), `--net`.
/// In serve mode the page's model form hits `GET /graph?model=…&batch=…&seq=…`
/// and the server rebuilds — any model, any B/S binding, without restarting.
fn run_stage_plan(p: &StagePlanCli, cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    use plowc::stage_plan::{driver_l2_lock_bytes, gemma4_units, plan, Budget, Cost, Split};
    let dir = cli.hf_dir.as_deref().ok_or("stage-plan needs --hf-dir")?;
    let l2 = if p.l2_weight_kib == "auto" {
        driver_l2_lock_bytes()
            .ok_or("--l2-weight-kib auto: no /sys/class/misc/pseudo_lock/caps; pass KiB")?
    } else {
        p.l2_weight_kib.parse::<u64>()? << 10
    };
    let shapes = plowc::hf_config::safetensor_shapes(dir)?;
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let units = gemma4_units(&shapes, &config)?;
    let split = match p.split.as_str() {
        "tp" => Split::Tp,
        "pipe" => Split::Pipe,
        x => return Err(format!("--split {x}: tp or pipe").into()),
    };
    let b = Budget {
        cores: p.cores,
        l2_weight_bytes_per_core: l2,
        batch: p.batch,
        ctx: p.ctx,
        min_rows_per_core: p.min_rows_per_core,
        split,
    };
    let c = Cost {
        gemv_gbps_per_core: p.gemv_gbps,
        exchange_us: p.exchange_us,
        kv_gbps: p.kv_gbps,
        act_gbps: p.act_gbps,
        hop_us: p.hop_us,
        allreduce_us: p.allreduce_us,
    };
    let (stages, summary) = plan(&units, &b, &c)?;
    for s in &stages {
        println!(
            "stage {:3} x{:<3} {:7.1} MiB {:5.0} KiB/core fill {:.2} exch {:2} KV {:7.1} MiB  {:6.1} us (gemv {:5.1} sync {:5.1} attn {:6.1} act {:5.1} allreduce {:4.1})  {}",
            s.index, s.sockets, s.bytes as f64 / 1048576.0, s.bytes_per_core as f64 / 1024.0, s.fill, s.exchanges,
            s.kv_bytes_per_step as f64 / 1048576.0, s.pred.total_us, s.pred.gemv_us, s.pred.sync_us, s.pred.attn_us, s.pred.act_us,
            s.pred.allreduce_us, s.label
        );
    }
    println!(
        "{} stages on {} sockets for {} layers ({:.2} layers/stage), bottleneck {:.1} us, token latency {:.0} us, {:.0} tok/s at {} sequences in flight",
        summary.stages, summary.sockets, summary.layers, summary.layers_per_stage, summary.bottleneck_us, summary.token_latency_us,
        summary.pipeline_tokens_per_s, summary.sequences_in_flight
    );
    let j = serde_json::json!({
        "schema": "plow.stage_plan.v1",
        "hf_dir": dir,
        "budget": {"cores": p.cores, "l2_weight_bytes_per_core": l2, "batch": p.batch, "ctx": p.ctx, "min_rows_per_core": p.min_rows_per_core, "split": split},
        "cost": c,
        "units": units,
        "stages": stages,
        "summary": summary,
    });
    std::fs::write(&p.out, serde_json::to_string_pretty(&j)?)?;
    info!(out = %p.out.display(), "stage plan written");
    Ok(())
}

fn run_viz(v: &VizCli, cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    let source = if let Some(ref packet) = v.packet {
        packet.to_string_lossy().into_owned()
    } else if let Some(ref dir) = cli.hf_dir {
        dir.to_string_lossy().into_owned()
    } else if let Some(ref model_id) = cli.model {
        model_id.clone()
    } else if let Some(ref net_path) = cli.net {
        net_path.to_string_lossy().into_owned()
    } else {
        return Err(
            "viz requires a model source: --hf-dir <path>, --model <hf-id>, or --net <file.json>"
                .into(),
        );
    };

    let mut bundle = viz_build_bundle(
        &source,
        &VizBuildOptions {
            packet: v.packet.is_some(),
            batch: cli.batch.first().copied(),
            seq: cli.seq.first().copied(),
            network: v.network.as_deref(),
            revision: v.revision.as_deref(),
            validate_checkpoint: v.validate_checkpoint,
            task: v.task.as_deref(),
        },
    )?;
    if let Some(title) = &v.title {
        bundle.title = title.clone();
    }
    info!(
        title = %bundle.title,
        modality = ?bundle.modality,
        stages = bundle.default_network().stages.len(),
        networks = bundle.networks.len(),
        params = bundle.default_graph().summary.total_params,
        "model visualization bundle constructed"
    );

    // 1. Asset dump mode: write all visualization assets to directory
    if let Some(ref dir) = v.dump_assets {
        nn_graph::viz::dump_assets(&bundle, dir, v.script_base.as_deref())?;
        info!(dir = %dir.display(), "dumped all visualizer assets");
    }

    // 2. Export vector SVG diagram
    if let Some(ref svg_path) = v.export_svg {
        let svg = nn_graph::viz::bundle_to_svg(&bundle);
        std::fs::write(svg_path, &svg)?;
        info!(path = %svg_path.display(), "wrote pipeline SVG diagram");
    }

    // 3. Port 0: file-dump mode (standalone or embed HTML)
    if v.port == 0 {
        if v.out.is_some() || (v.dump_assets.is_none() && v.export_svg.is_none()) {
            let out = v.out.clone().unwrap_or_else(|| PathBuf::from("graph.html"));
            let html = nn_graph::viz::render_html(&bundle, v.embed, v.script_base.as_deref());
            std::fs::write(&out, &html)?;
            info!(path = %out.display(), embed = v.embed, "wrote graph visualization HTML");
        }
        return Ok(());
    }

    // 4. Serve mode: HTTP server supporting interactive exploration, embed mode, and API endpoints
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let addr = format!("127.0.0.1:{}", v.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("cannot bind {addr}: {e}"))?;
    let url = format!("http://{addr}");
    info!(url = %url, embed = v.embed, "serving nn-graph visualizer (Ctrl-C to stop)");
    eprintln!("\n  🌐 Graph viewer: {url}");
    if v.embed {
        eprintln!("  📦 Embed view:   {url}/embed");
    }
    eprintln!();

    if v.open {
        // Best-effort open in browser
        #[cfg(target_os = "macos")]
        {
            let _ = std::process::Command::new("open").arg(&url).spawn();
        }
        #[cfg(target_os = "linux")]
        {
            let _ = std::process::Command::new("xdg-open").arg(&url).spawn();
        }
    }

    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(s) => s,
            Err(_) => continue,
        };
        let mut buf = [0u8; 4096];
        let n = stream.read(&mut buf).unwrap_or(0);
        let req = String::from_utf8_lossy(&buf[..n]);
        let path = req
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .unwrap_or("/");

        let (content_type, body): (&str, Vec<u8>) = if path == "/embed" {
            let html = nn_graph::viz::render_html(&bundle, true, v.script_base.as_deref());
            ("text/html; charset=utf-8", html.into_bytes())
        } else if path == "/svg" {
            let svg = nn_graph::viz::bundle_to_svg(&bundle);
            ("image/svg+xml", svg.into_bytes())
        } else if let Some(query) = path
            .strip_prefix("/bundle")
            .and_then(|r| r.strip_prefix('?').or(Some("")))
        {
            let mut model = String::new();
            let (mut batch, mut seq, mut net) = (None, None, None);
            for kv in query.split('&') {
                let mut it = kv.splitn(2, '=');
                match (it.next(), it.next()) {
                    (Some("model"), Some(val)) => model = urldecode(val),
                    (Some("batch"), Some(val)) => batch = urldecode(val).parse().ok(),
                    (Some("seq"), Some(val)) => seq = urldecode(val).parse().ok(),
                    (Some("network"), Some(val)) => net = Some(urldecode(val)),
                    _ => {}
                }
            }
            let src = if model.is_empty() {
                source.clone()
            } else {
                model
            };
            let json = if query.is_empty() {
                serde_json::to_value(&bundle).unwrap_or_default()
            } else {
                match viz_build_bundle(
                    &src,
                    &VizBuildOptions {
                        packet: v.packet.is_some(),
                        batch,
                        seq,
                        network: net.as_deref(),
                        revision: v.revision.as_deref(),
                        validate_checkpoint: v.validate_checkpoint,
                        task: v.task.as_deref(),
                    },
                ) {
                    Ok(b) => serde_json::to_value(&b).unwrap_or_default(),
                    Err(e) => serde_json::json!({ "error": e }),
                }
            };
            ("application/json", json.to_string().into_bytes())
        } else {
            let html = nn_graph::viz::render_html(&bundle, v.embed, v.script_base.as_deref());
            ("text/html; charset=utf-8", html.into_bytes())
        };

        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.write_all(&body);
        let _ = stream.flush();
    }
    Ok(())
}

#[cfg(test)]
mod cli_tests {
    #[cfg(feature = "lean-verify")]
    #[test]
    #[ignore = "requires built plow_verify"]
    fn actual_devblob_hook_derives_effects_and_rejects_missing_order() {
        use packet::dev::DevOp;
        use packet::devbuild::{Builder, Model};
        let hook = super::devblob_verify_hook(true, false, 1024, 1_000_000_000, false).unwrap();
        for ordered in [true, false] {
            let mut b = Builder::new(1);
            let x = b.tensor("x", 16);
            let y = b.tensor("y", 16);
            let first = b.emit(DevOp::Residual, vec![0], &[], |d| {
                d.t[..3].copy_from_slice(&[y, x, x]);
                d.i[0] = 8;
            });
            let deps = if ordered { vec![first] } else { vec![] };
            b.emit(DevOp::Residual, vec![0], &deps, |d| {
                d.t[..3].copy_from_slice(&[x, y, y]);
                d.i[0] = 8;
            });
            let p = b.finish();
            let model = Model {
                n_cu: 1,
                target: 0,
                tensors: p.tensors.clone(),
                progs: vec![p],
                kv_row_insts: vec![],
                prog_t: vec![1],
                gen: vec![],
            };
            let result = hook(&model);
            if ordered {
                let report = result.unwrap();
                assert!(report.logical_effect_gaps.is_empty());
                assert!(report.compile_checks.iter().any(|check| check.scope
                    == plow_asset::certificates::SemanticScope::LogicalTensorEffects));
            } else {
                assert!(result.unwrap_err().contains("LogicalTensorEffects"));
            }
        }
    }

    #[cfg(feature = "lean-verify")]
    #[test]
    #[ignore = "requires built plow_verify"]
    fn actual_devblob_hook_checks_builder_reduction_witness() {
        use packet::dev::DevOp;
        use packet::devbuild::{Builder, Model};
        let mut builder = Builder::new(1);
        let a = builder.emit(DevOp::Residual, vec![0], &[], |_| {});
        let b = builder.emit(DevOp::Residual, vec![0], &[a], |_| {});
        builder.emit(DevOp::Residual, vec![0], &[a, b], |_| {});
        let p = builder.finish();
        let witness = p.reduction_witness.as_ref().unwrap();
        assert!(witness.original.len() > witness.retained.len());
        let mut model = Model {
            n_cu: 1,
            target: 0,
            tensors: p.tensors.clone(),
            progs: vec![p],
            kv_row_insts: vec![],
            prog_t: vec![1],
            gen: vec![],
        };
        let hook = super::devblob_verify_hook(true, false, 1024, 1_000_000_000, false).unwrap();
        let report = hook(&model).unwrap();
        assert!(report.verified);
        assert_eq!(report.compile_checks.len(), 2);
        let rewrite = report
            .compile_checks
            .iter()
            .find(|check| {
                check.scope == plow_asset::certificates::SemanticScope::RewriteBodyExpansion
            })
            .unwrap();
        assert!(rewrite.request["bodies"].as_array().unwrap().len() > 20);
        let receipt = report
            .compile_checks
            .iter()
            .find(|check| {
                check.scope == plow_asset::certificates::SemanticScope::CoarseDependencyPreservation
            })
            .unwrap();
        assert_eq!(
            receipt.request["task_graph"]["edges"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        assert_eq!(receipt.response["ok"], true);
        assert_eq!(
            receipt.verifier_sha256,
            lean_verify::verifier_sha256().unwrap()
        );
        let saved = model.progs[0].stream.clone();
        let saved_gq = model.progs[0].gq_stream.clone();
        let program = &mut model.progs[0];
        for entry in program
            .stream
            .iter_mut()
            .chain(program.gq_stream.iter_mut())
        {
            entry.wait_len = 0;
        }
        assert!(
            hook(&model).unwrap_err().contains("coarse dependency"),
            "stale builder witnesses cannot certify removed wire waits"
        );
        model.progs[0].stream = saved;
        model.progs[0].gq_stream = saved_gq;
        model.progs[0].reduction_witness.as_mut().unwrap().paths[0] = None;
        assert!(hook(&model).unwrap_err().contains("coarse dependency"));
        let program = &mut model.progs[0];
        for entry in program
            .stream
            .iter_mut()
            .chain(program.gq_stream.iter_mut())
        {
            entry.succ_len = 0;
            entry.wait_len = 0;
        }
        let uncovered = hook(&model).unwrap();
        assert_eq!(uncovered.dependency_binding_gaps.len(), 1);
        assert!(!uncovered.compile_checks.iter().any(|check| check.scope
            == plow_asset::certificates::SemanticScope::CoarseDependencyPreservation));
    }

    #[cfg(feature = "lean-verify")]
    #[test]
    #[ignore = "requires built plow_verify"]
    fn actual_devblob_hook_checks_strided_layout_domain() {
        use packet::dev::DevOp;
        use packet::devbuild::{Builder, Model};
        let mut builder = Builder::new(1);
        let padded = builder.tensor("padded", 16 * 8192 * 2);
        let output = builder.tensor("output", 16 * 8 * 256 * 2);
        let producer = builder.emit(DevOp::FlashMerge, vec![0], &[], |d| {
            d.t[0] = padded;
            d.i[..5].copy_from_slice(&[16, 8, 1, 512, 1024]);
        });
        builder.emit(DevOp::MlaBmmFp8, vec![0], &[producer], |d| {
            d.t[..2].copy_from_slice(&[output, padded]);
            d.i[..6].copy_from_slice(&[16, 8, 256, 512, 0, 1024]);
        });
        let p = builder.finish();
        let mut model = Model {
            n_cu: 1,
            target: 0,
            tensors: p.tensors.clone(),
            progs: vec![p],
            kv_row_insts: vec![],
            prog_t: vec![16],
            gen: vec![],
        };
        let hook = super::devblob_verify_hook(true, false, 1024, 1_000_000_000, false).unwrap();
        let report = hook(&model).unwrap();
        assert!(report
            .compile_checks
            .iter()
            .any(|check| check.checkpoint == "L"));
        model.progs[0].insts[1].i[2] = 255;
        assert!(hook(&model).unwrap_err().contains("LayoutMapping"));
        model.progs[0].insts[1].i[2] = 256;
        model.progs[0].insts[0].i[4] = 0;
        assert!(hook(&model)
            .unwrap_err()
            .contains("matching padded producer"));
    }
    use super::*;
    use clap::Parser;

    #[test]
    fn emit_rewrite_falls_back_by_default_and_refuses_only_when_explicit() {
        let unavailable = || Err(rewrite::SitesError::Unavailable("no builder".into()));
        let failed = || Err(rewrite::SitesError::Rewrite("extraction".into()));
        assert_eq!(resolve_rewrite_sites(unavailable(), false), Ok(None));
        assert_eq!(resolve_rewrite_sites(failed(), false), Ok(None));
        assert!(resolve_rewrite_sites(unavailable(), true)
            .unwrap_err()
            .contains("no builder"));
        assert!(resolve_rewrite_sites(failed(), true)
            .unwrap_err()
            .contains("extraction"));
        let sites: rewrite::FusedSites =
            [("FusedResidualNorm".to_string(), ["w".to_string()].into())]
                .into_iter()
                .collect();
        for explicit in [false, true] {
            assert_eq!(
                resolve_rewrite_sites(Ok(sites.clone()), explicit),
                Ok(Some(sites.clone()))
            );
        }
    }

    #[test]
    fn emit_rewrite_sites_come_from_the_checkpoint_graph_or_not_at_all() {
        let dir = std::env::temp_dir().join(format!("plowc-emit-rewrite-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type": "llama", "vocab_size": 1000, "hidden_size": 256,
                "intermediate_size": 512, "num_hidden_layers": 2, "num_attention_heads": 4,
                "num_key_value_heads": 2, "rms_norm_eps": 1e-5, "rope_theta": 500000.0}"#,
        )
        .unwrap();
        let sites = rewrite_sites(&dir, true).unwrap().unwrap();
        assert!(sites["FusedResidualNorm"].contains("model.norm.weight"));

        std::fs::write(dir.join("config.json"), r#"{"model_type": "gpt_oss"}"#).unwrap();
        assert_eq!(rewrite_sites(&dir, false), Ok(None));
        assert!(rewrite_sites(&dir, true).is_err());

        std::fs::remove_file(dir.join("config.json")).unwrap();
        assert_eq!(rewrite_sites(&dir, false), Ok(None));
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn try_parse(argv: &[&str]) -> Result<Cli, clap::Error> {
        let argv: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(move || Cli::try_parse_from(argv))
            .unwrap()
            .join()
            .unwrap()
    }

    #[test]
    fn viewer_options_are_scoped_to_viz() {
        for option in [
            vec!["--embed"],
            vec!["--open", "false"],
            vec!["--dump-assets", "assets"],
            vec!["--export-svg", "pipeline.svg"],
            vec!["--script-base", "/viz/lib"],
            vec!["--packet", "model.pkt"],
            vec!["--port", "0"],
        ] {
            let mut argv = vec!["plowc", "viz"];
            argv.extend_from_slice(&option);
            assert!(matches!(try_parse(&argv).unwrap().cmd, Some(Cmd::Viz(_))));
            let mut compile = vec!["plowc", "--hf-dir", "checkpoint"];
            compile.extend_from_slice(&option);
            assert_eq!(
                try_parse(&compile).unwrap_err().kind(),
                clap::error::ErrorKind::UnknownArgument
            );
        }
    }

    #[test]
    fn mixed_fusion_has_no_compiler_options() {
        for (flag, value) in [
            ("--mixed-rows", "512:3"),
            ("--mixed-object", "/tmp/mixed.hsaco"),
        ] {
            let error = try_parse(&[
                "plowc", "--hf-dir", "/tmp/x", "--emit", "devblob", flag, value,
            ])
            .unwrap_err();
            assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
        }
    }

    fn parse(extra: &[&str]) -> Box<Cli> {
        let mut argv = vec!["plowc", "--hf-dir", "/tmp/x", "--emit", "devblob"];
        argv.extend_from_slice(extra);
        Box::new(try_parse(&argv).expect("parse"))
    }

    #[test]
    fn cubin_build_selects_the_interpreter_for_the_target_arch() {
        assert_eq!(
            cubin_arch_option("sm_90a").unwrap(),
            "-DPLOW_SM90A_CUBIN=ON"
        );
        assert_eq!(
            cubin_arch_option("sm_120a").unwrap(),
            "-DPLOW_SM120_CUBIN=ON"
        );
        assert_eq!(cubin_arch_option("sm_89").unwrap(), "-DPLOW_SM89_CUBIN=ON");
        assert!(cubin_arch_option("sm_100a")
            .unwrap_err()
            .contains("no served interpreter"));
        assert_eq!(hsaco_build_script("gfx942").unwrap(), "build_gfx942.sh");
        assert_eq!(hsaco_build_script("gfx1201").unwrap(), "build_gfx942.sh");
        assert!(hsaco_build_script("gfx950")
            .unwrap_err()
            .contains("build_gfx950.sh"));
        assert!(hsaco_build_script("gfx90a")
            .unwrap_err()
            .contains("no served interpreter"));
    }

    #[test]
    fn cubin_build_config_is_the_packet_sibling() {
        let pkt = Path::new("/tmp/model-assets/model.pkt");
        assert_eq!(
            cubin_config_option(&pkt.with_file_name("plow_config.h")),
            "-DPLOW_CUBIN_CONFIG=/tmp/model-assets/plow_config.h"
        );
    }

    #[test]
    fn cubin_build_adds_packed_object_only_for_packed_topology() {
        let packed = serde_json::json!({
            "objects": { "packed_prefill": { "required": true } }
        });
        assert_eq!(
            packed_prefill_cubin_option(&packed),
            Some("-DPLOW_CUBIN_PACKED_PREFILL=ON")
        );
        assert_eq!(packed_prefill_cubin_option(&serde_json::json!({})), None);
    }

    #[test]
    fn segmented_prefill_objects_follow_the_packet_manifest() {
        let segmented = serde_json::json!({
            "programs": [
                {"kind": "prefill", "segment": 0},
                {"kind": "prefill", "segment": 1},
                {"kind": "decode", "segment": 2}
            ]
        });
        assert!(manifest_requires_segmented_prefill(&segmented));
        assert!(!manifest_requires_segmented_prefill(&serde_json::json!({
            "programs": [
                {"kind": "prefill", "segment": 0},
                {"kind": "decode", "segment": 1}
            ]
        })));
    }

    #[test]
    fn uniseg_cli_state_reaches_the_legacy_builder_switch() {
        assert!(effective_uniseg("sm_90a", false, true, false, false));
        assert!(!effective_uniseg("sm_90a", false, true, true, false));
        assert!(effective_uniseg("sm_120a", false, false, false, false));
        assert!(!effective_uniseg("sm_120a", false, false, false, true));
        assert!(effective_uniseg("amx", true, false, false, false));
    }

    /// CORRECTION 1, HALF ONE. Both gates are ON with no flags. They used to be
    /// `default_value_t = false` behind a non-default cargo feature, so they
    /// shipped in nothing.
    #[test]
    fn both_lean_gates_default_off_pending_the_gemma_rejection() {
        // Was `both_lean_gates_default_on`. Default-on was BACKED OUT because it
        // made plowc refuse to compile Gemma-4-12B outright:
        //   "lean verifier rejected bucket `decode_b1_s1`: reader/writer sets
        //    overlap — strict AddressMapSound not derivable"
        // That is the gate working (a plow_verify binary IS present on gfx950,
        // so the degrade path never ran and a real verdict came back), but the
        // verdict is unresolved. Shipping it on would block every Gemma compile;
        // downgrading the rejection to a warning would be the silently-skipped
        // gate this whole change exists to prevent. So: OFF, opt in explicitly,
        // and a rejection stays fatal for whoever opts in.
        let c = parse(&[]);
        assert!(!c.lean_verify);
        assert!(!c.lean_oracle);
        // The opt-in still works and is still independent per subsystem.
        assert!(parse(&["--lean-verify"]).lean_verify);
        assert!(parse(&["--lean-oracle"]).lean_oracle);
    }

    #[test]
    fn parallel_linear2_experiment_defaults_off_and_is_explicit() {
        assert!(!parse(&[]).experiment_parallel_linear2);
        assert!(parse(&["--experiment-parallel-linear2"]).experiment_parallel_linear2);
    }

    #[test]
    fn parallel_linear2_experiment_without_full_graph_candidate_is_inert() {
        assert_eq!(
            whole_graph_fusion_decisions(None, 8, true),
            devgen::WholeGraphFusionDecisions::default()
        );
    }

    /// CORRECTION 1, HALF TWO — THE TRAP THIS PINS SHUT.
    ///
    /// The supplied design paired `lean_verify: bool` (`default_value_t = true`)
    /// with a SEPARATE `no_lean_verify` field, then computed
    /// `do_oracle = lean_oracle && !no_lean_verify`. That made `--lean-verify`
    /// incapable of changing anything and — undocumented — made
    /// `--no-lean-verify` silently switch the ORACLE off too.
    ///
    /// One switch per subsystem, no coupling in either direction.
    #[test]
    fn disabling_one_gate_never_disables_the_other() {
        // Same invariant, now expressed on the opt-IN spellings: enabling one
        // subsystem must never enable or disable the other. The trap being
        // pinned shut is unchanged — it is the COUPLING that must not exist,
        // not the polarity.
        let v = parse(&["--lean-verify"]);
        assert!(v.lean_verify);
        assert!(!v.lean_oracle, "--lean-verify must NOT enable the oracle");

        let o = parse(&["--lean-oracle"]);
        assert!(!o.lean_verify, "--lean-oracle must NOT enable verification");
        assert!(o.lean_oracle);

        let both = parse(&["--lean-verify", "--lean-oracle"]);
        assert!(both.lean_verify);
        assert!(both.lean_oracle);
    }

    /// Exactly ONE spelling per subsystem. A stale `--lean-verify` in a script
    /// must fail loudly rather than parse into a field it cannot act on — that
    /// ambiguity is precisely what Correction 1 removed.
    #[test]
    fn the_negative_spellings_are_gone() {
        // Polarity flipped with the default, but the rule is the same one:
        // exactly ONE spelling per subsystem, so a stale flag fails loudly
        // instead of parsing into a field it cannot act on.
        assert!(try_parse(&["plowc", "--hf-dir", "/tmp/x", "--no-lean-verify"]).is_err());
        assert!(try_parse(&["plowc", "--hf-dir", "/tmp/x", "--no-lean-oracle"]).is_err());
    }

    /// A skip must always carry a reason. `lean.verified: false` with a null
    /// reason is the `tuning.tier == "portable"` ambiguity all over again.
    #[test]
    fn an_absent_verifier_yields_a_skip_hook_that_states_why() {
        std::env::set_var("PLOW_VERIFY_BIN", "/nonexistent/plow_verify");
        let why = lean_unavailable_reason().expect("no verifier ⇒ a reason");
        let empty = packet::devbuild::Model {
            n_cu: 1,
            target: 0,
            tensors: vec![],
            progs: vec![],
            kv_row_insts: vec![],
            prog_t: vec![],
            gen: vec![],
        };
        let rep =
            devgen::skip_hook(why)(&empty).expect("a skip is Ok — degrade, never fail the compile");
        assert!(!rep.verified);
        assert!(!rep.oracle);
        assert!(rep.reason.is_some_and(|r| !r.is_empty()));
        std::env::remove_var("PLOW_VERIFY_BIN");
    }
}
