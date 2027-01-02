#!/usr/bin/env bash
# plowbench — the shared serve-and-measure harness. SOURCE this; do not execute it.
#
#   source "$(git rev-parse --show-toplevel)/scripts/bench/plowbench.sh"
#
# WHY THIS EXISTS. Every campaign probe re-implemented the same six things — preflight, port
# choice, server launch, readiness poll, `vllm bench serve` invocation, result parsing — and each
# re-implementation reintroduced a bug that had already been paid for once. The failures this file
# encodes are all real, each one having cost at least one leased GPU run:
#
#   * `--result-dir X --result-filename bench.json` does NOT always write `X/bench.json`; it can
#     write `X/main/bench.json`. A summary that looks in one place prints "(missing)" after a
#     20-minute run. See pb_result.
#   * `build_gfx942.sh` does not emit the pinned vendor `.co` kernels. An object dir built from
#     scratch loads fine right up to the first MLA decode segment, then dies with
#     "mla_a16w16_qh8_qseqlen1_gqaratio8_v3.co: No such file or directory". Three GPU slots.
#     See pb_check_objects.
#   * `target/release/plowrt` is SHARED. A concurrent `cargo build -p plowrt` with no features
#     replaces it mid-run with a binary that has no `hsa`, and it does NOT fail — it serves from
#     the CPU reference interpreter, i.e. fluent garbage, ready in 2 s instead of a 12 s weight
#     upload. See pb_check_plowrt.
#   * `PLOW_PREFILL_SEG_TIMING=1` silently disables segment-major and forces an all-rank drain per
#     segment (3.7x inflation). One rung-width experiment was scored and written up before anyone
#     noticed one arm had it set and the other did not. See pb_hazard_env.
#   * Benching several rungs against one warmed server and then comparing the numbers to a
#     single-rung run is invalid: the same 8192 rung read 952 vs 586 depending on position.
#     pb_bench stamps arm order into the result so a later reader can see it.
#
# Everything here is CPU-only except pb_serve_start. Nothing here leases a GPU — go through the
# queue (`scripts/bench/gpuq.py`, or the lab `submit.sh`) for that, as the campaign rules require.

[ -n "${PB_SOURCED:-}" ] && return 0
PB_SOURCED=1

PB_FAIL=0
PB_WARN=0
pb_ok()   { printf '  ok    %s\n' "$*"; }
pb_warn() { printf '  WARN  %s\n' "$*"; PB_WARN=$((PB_WARN + 1)); }
pb_bad()  { printf '  FAIL  %s\n' "$*"; PB_FAIL=$((PB_FAIL + 1)); }
pb_info() { printf '        %s\n' "$*"; }

# ---------------------------------------------------------------- environment

# The pinned vendor code objects. `build_gfx942.sh` compiles the plow kernels and the adapters but
# NOT these: they are prebuilt AITER binaries copied in. A set missing them looks complete.
PB_VENDOR_CO="fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_flat_pf3.co
fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_ps_32x256.co
fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_psx_64x256.co
mla_a16w16_qh8_qseqlen1_gqaratio8_v3.co
mla_dec_stage1_bf16_a16w16_subQ16_mqa16.co"

# Adapters that load the above, plus the ported Tensile set. An object dir without glm_lt_*.elf
# serves until the first GemmLtPf segment.
PB_REQUIRED_ELF="dsa_tp_adapter_gfx942.elf
glm_fold_adapter.elf
glm_fold_lt_gfx942.elf
glm_lt_gfx942.elf"

# Env vars that CHANGE WHAT IS MEASURED and are easy to leave set from a previous probe.
# Each entry: NAME:why.
PB_HAZARD_ENV="PLOW_PREFILL_SEG_TIMING:disables segment-major, ~3.7x inflation, not a latency number
PLOW_TUNEDB:selects measured GEMM tiles; measured tiles are SLOWER at every rung (5-8 ms)
PLOW_HSACO_LOWRUNG:swaps in a different object tier for the narrow rungs
PLOW_DECODE_MIN_RUNG:changes which decode program runs; default 8 is the measured optimum
PLOW_OBJECTIVE:pins latency or throughput scheduling; recipes and production run the default auto
PLOW_ROWBAND:the row-band serve gate; arms must agree on it
PLOW_TICK_LOG:adds per-tick logging; fine for instrumented arms, not for a clean number"

# ---------------------------------------------------------------- architecture detection

pb_detect_arch() {
    local hint="${1:-${TARGET_ARCH:-${PLOW_ARCH:-${ARCH:-}}}}"
    if [ -n "$hint" ]; then
        echo "$hint"
        return 0
    fi
    local assets="${2:-}"
    if [ -n "$assets" ] && [ -f "$assets/build.json" ]; then
        local a
        a=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("arch",""))' "$assets/build.json" 2>/dev/null || true)
        if [ -n "$a" ]; then
            echo "$a"
            return 0
        fi
    fi
    if [ -n "$assets" ] && [ -f "$assets/neuron/packet.json" ]; then
        python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["target"])' "$assets/neuron/packet.json"
        return
    fi
    local obj="${3:-}"
    if [ -n "$obj" ] && [ -d "$obj" ]; then
        if compgen -G "$obj/*gfx942*" >/dev/null 2>&1; then
            echo "gfx942"; return 0
        elif compgen -G "$obj/*gfx950*" >/dev/null 2>&1; then
            echo "gfx950"; return 0
        elif compgen -G "$obj/*sm90*.cubin" >/dev/null 2>&1 || compgen -G "$obj/*sm_90*.cubin" >/dev/null 2>&1; then
            echo "sm_90a"; return 0
        elif compgen -G "$obj/*sm120*.cubin" >/dev/null 2>&1 || compgen -G "$obj/*sm_120*.cubin" >/dev/null 2>&1; then
            echo "sm_120"; return 0
        elif compgen -G "$obj/*sm89*.cubin" >/dev/null 2>&1 || compgen -G "$obj/*sm_89*.cubin" >/dev/null 2>&1; then
            echo "sm_89"; return 0
        elif compgen -G "$obj/*.cubin" >/dev/null 2>&1; then
            echo "sm_90a"; return 0
        fi
    fi
    # Hardware device probe
    if command -v nvidia-smi >/dev/null 2>&1; then
        local cap
        cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ' || true)
        case "$cap" in
            9.0*) echo "sm_90a"; return 0 ;;
            12.0*) echo "sm_120"; return 0 ;;
            8.9*) echo "sm_89"; return 0 ;;
            8.0*) echo "sm_80"; return 0 ;;
            "") ;;
            *) echo "sm_${cap//./}"; return 0 ;;
        esac
    fi
    if command -v rocminfo >/dev/null 2>&1; then
        local gfx
        gfx=$(rocminfo 2>/dev/null | grep -o 'gfx942\|gfx950' | head -1 || true)
        if [ -n "$gfx" ]; then
            echo "$gfx"; return 0
        fi
    fi
    if command -v rocm-smi >/dev/null 2>&1 && ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "gfx942"
        return 0
    fi
    if [ -e /dev/neuron0 ]; then
        echo "trn2"
        return 0
    fi
    echo "ERROR: could not detect target architecture from hint, assets, objdir, or hardware probe" >&2
    return 1
}

pb_is_nvidia() {
    local arch="${1:-}"
    case "$arch" in
        sm_*|sm90*|sm120*|sm89*|nvidia*|NVIDIA*) return 0 ;;
        *) return 1 ;;
    esac
}

pb_is_amd() {
    local arch="${1:-}"
    case "$arch" in
        gfx*|amd*|AMD*|cdna*) return 0 ;;
        *) return 1 ;;
    esac
}

# plowrt CPU engine targets (plowc --gpu xeon6975p --arch amx|avx512): no device object.
pb_is_cpu() {
    case "${1:-}" in
        amx|avx512|cpu) return 0 ;;
        *) return 1 ;;
    esac
}

pb_is_neuron() {
    case "${1:-}" in
        trn*) return 0 ;;
        *) return 1 ;;
    esac
}

pb_require_nix() {
    # A box without nix (PLOW_CAMPAIGN_NO_NIX=1, as campaign.py) runs in a hand-built shell instead.
    if [ "${PLOW_CAMPAIGN_NO_NIX:-0}" = 1 ]; then
        pb_ok "PLOW_CAMPAIGN_NO_NIX=1: hand-built shell (CUDA_PATH=${CUDA_PATH:-unset})"
        return 0
    fi
    if [ -z "${ROCM_PATH:-}" ]; then
        pb_bad "not inside 'nix develop' (ROCM_PATH unset) — build and serve tasks need it"
        return 1
    fi
    local info="ROCM_PATH=$ROCM_PATH"
    [ -n "${CUDA_PATH:-}" ] && info="$info CUDA_PATH=$CUDA_PATH"
    pb_ok "nix dev shell ($info)"
}

# Warn on (do not refuse) an environment that silently redefines the measurement.
# PB_ALLOW_HAZARD="PLOW_TICK_LOG PLOW_ROWBAND" to opt in deliberately.
pb_hazard_env() {
    local allow=" ${PB_ALLOW_HAZARD:-} "
    local line name why
    while IFS= read -r line; do
        [ -n "$line" ] || continue
        name=${line%%:*}; why=${line#*:}
        [ -n "${!name:-}" ] || continue
        case "$allow" in
            *" $name "*) pb_info "$name=${!name} (declared via PB_ALLOW_HAZARD)" ;;
            *) pb_warn "$name=${!name} is set — $why" ;;
        esac
    done <<< "$PB_HAZARD_ENV"
}

pb_check_plowrt() {
    local rt="${1:?plowrt path}"
    local arch="${2:-}"
    [ -n "$arch" ] || arch=$(pb_detect_arch)
    [ -x "$rt" ] || { pb_bad "no plowrt at $rt"; return 1; }

    if pb_is_nvidia "$arch"; then
        if ! (set +o pipefail; strings "$rt" 2>/dev/null | grep -Eq 'cuModuleLoad|cuInit|PlowProgram|cublasLt'); then
            pb_warn "$rt lacks CUDA runtime symbols — ensure plowrt was built with --features cuda"
        fi
    elif pb_is_amd "$arch"; then
        # A binary without the hsa feature serves from the CPU interpreter and never says so.
        if ! grep -aq 'dec_inflight_enq' "$rt"; then
            pb_warn "$rt has no TICK instrument — probably an old or feature-less build (--features hsa)"
        fi
    elif pb_is_neuron "$arch"; then
        if ! grep -aq 'nrt_init' "$rt"; then
            pb_bad "$rt cannot drive Trainium — build plowrt with --features neuron"
            return 1
        fi
    fi

    case "$rt" in
        */target/release/plowrt)
            pb_warn "using the SHARED target/release/plowrt — a concurrent 'cargo build -p plowrt'"
            if pb_is_nvidia "$arch"; then
                pb_info "can replace it mid-run with a non-cuda binary that falls back to CPU."
            elif pb_is_neuron "$arch"; then
                pb_info "can replace it mid-run with a binary that cannot load a Trainium packet."
            else
                pb_info "can replace it mid-run with a no-hsa binary that serves fluent garbage."
            fi
            pb_info "For anything you will publish a number from, copy it first:"
            pb_info "  cp $rt /workspace/\$USER-plowrt && export PLOWRT_BIN=/workspace/\$USER-plowrt" ;;
    esac
    pb_ok "plowrt $rt"
}

pb_check_assets() {
    local assets="${1:?assets dir}" want="${2:-}"
    local packet="${3:-$assets/model.pkt}"
    [ -f "$packet" ] || { pb_bad "missing packet $packet"; return 1; }
    local got; got=$(sha256sum < "$packet" | cut -c1-16)
    if [ -n "$want" ] && [ "$got" != "$want" ]; then
        pb_bad "packet is $got, expected $want — wrong assets dir"
        return 1
    fi
    [ -e "$assets/build.json" ] || pb_warn "no build.json beside the packet (compile not reproducible)"
    pb_ok "packet $packet sha=$got"
}

# A Trainium packet names its programs, weights and tables; all of them lie beside it. Programs with listed
# experts need the slot check of neuron_check.sh --packet, which goes by the NEFF: no compiler is made to keep it.
pb_check_neuron_files() {
    local packet="${1:?packet}" use="${2:-serve}" out
    if out=$(python3 - "$packet" "$use" 2>&1 <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
path = Path(sys.argv[1])
packet = json.loads(path.read_text())
stages = [stage for p in packet["programs"] for stage in p["stages"]]
programs = {s["neff"] for stage in stages for s in [stage, *stage.get("short", [])]}
data = {k["file"] for t in packet["tensors"] if isinstance(t["kind"], dict)
        for k in t["kind"].values() if "file" in k}
missing = sorted(f for f in programs | data if not (path.parent / f).is_file())
if missing:
    sys.exit(f"{len(missing)} file(s) of the packet are missing: {', '.join(missing[:3])}")
if not programs:
    sys.exit("the packet has no programs")
if sys.argv[2] == "serve" and not any("prefill" in p["role"] for p in packet["programs"]):
    sys.exit("the packet has no prefill program: a server on it would refuse every prompt")
listed = {s["neff"] for s in stages for b in s["cores"][0]
          if packet["tensors"][b["tensor"]]["name"].startswith("expert_places.")}
report = path.with_name("slot-check.json")
checked = json.loads(report.read_text())["programs"] if report.is_file() else {}
good = {e["sha256"] for e in checked.values() if e["passed"]}
bad = sorted(f for f in listed if hashlib.sha256((path.parent / f).read_bytes()).hexdigest() not in good)
if bad:
    sys.exit(f"{len(bad)} of {len(listed)} NEFF(s) without a passed slot check, {bad[0]} first: "
             "run scripts/bench/neuron_check.sh --packet on them")
print(f"{len(programs)} NEFF(s), {len(listed)} of them slot-checked, and {len(data)} data file(s)")
PYEOF
    ); then
        pb_ok "$out beside $packet"
    else
        pb_bad "$(tail -1 <<< "$out")"
        return 1
    fi
}

# Checks objects for target architecture (NVIDIA .cubin vs AMD .co/.elf).
pb_check_objects() {
    local dir="${1:?object dir}"
    local arch="${2:-}"
    local assets="${3:-}"
    [ -n "$arch" ] || arch=$(pb_detect_arch "" "" "$dir")
    if pb_is_cpu "$arch"; then
        pb_ok "CPU target $arch: the CPU engine needs no interpreter objects"
        return 0
    fi
    [ -d "$dir" ] || { pb_bad "no object dir $dir"; return 1; }

    if pb_is_nvidia "$arch"; then
        local cubins
        cubins=$(find "$dir" -maxdepth 1 -name "*.cubin" 2>/dev/null)
        if [ -z "$cubins" ]; then
            pb_bad "NVIDIA object dir lacks .cubin objects in $dir (arch=$arch)"
            return 1
        fi
        local bad_elf=0 f
        while IFS= read -r f; do
            [ -n "$f" ] || continue
            # Verify valid ELF magic \x7fELF
            if ! head -c 4 "$f" | grep -q 'ELF'; then
                pb_bad "object $f is not a valid ELF/cubin file"
                bad_elf=$((bad_elf + 1))
            fi
        done <<< "$cubins"
        if [ "$bad_elf" -gt 0 ]; then
            return 1
        fi
        local ncubins; ncubins=$(echo "$cubins" | wc -l)
        if [ -e "$dir/MANIFEST.sha256" ]; then
            local bad
            bad=$( cd "$dir" && sha256sum -c --ignore-missing --quiet MANIFEST.sha256 2>&1 | head -3 )
            if [ -n "$bad" ]; then
                pb_bad "object hashes disagree with MANIFEST.sha256:"
                printf '        %s\n' "$bad"
                return 1
            fi
            pb_ok "objects in $dir ($ncubins cubin(s), arch=$arch, manifest verified)"
        else
            pb_ok "objects in $dir ($ncubins cubin(s), arch=$arch)"
        fi
        return 0
    fi

    # AMD target check
    local miss=0 f
    if [ "$arch" = gfx950 ] || [ "$arch" = gfx1201 ]; then
        for f in interp_decode.elf interp_prefill.elf interp_flash.elf; do
            [ -e "$dir/$f" ] || { pb_bad "object dir lacks $f"; miss=$((miss + 1)); }
        done
        if [ -f "$assets/build.json" ] && python3 - "$assets/build.json" <<'PYEOF'
import json, sys
f = json.load(open(sys.argv[1]))["features"]
sys.exit(not all(f.get(k) for k in ("fp8_kv", "a4w4", "mla", "moe")))
PYEOF
        then
            for f in interp_decode_fp8kv.elf interp_decode_fp8kv_gq.elf \
                     interp_flash_fp8kv.elf interp_flash_fp8kv_gq.elf \
                     interp_prefill_fp8kv_mla_moe_a4w4_full.elf \
                     interp_prefill_fp8kv_mla_moe_a4w4_full_gq.elf; do
                [ -e "$dir/$f" ] || { pb_bad "mixed FP8-KV/MXFP4 packet lacks $f"; miss=$((miss + 1)); }
            done
        fi
        [ "$miss" -eq 0 ] || return 1
        pb_ok "$arch interpreter objects in $dir (runtime checks packet pairing and optional routes)"
        return 0
    fi
    while IFS= read -r f; do
        [ -n "$f" ] || continue
        [ -e "$dir/$f" ] || { pb_bad "object dir lacks pinned vendor kernel $f"; miss=$((miss + 1)); }
    done <<< "$PB_VENDOR_CO"
    while IFS= read -r f; do
        [ -n "$f" ] || continue
        [ -e "$dir/$f" ] || { pb_bad "object dir lacks $f"; miss=$((miss + 1)); }
    done <<< "$PB_REQUIRED_ELF"
    if [ "$miss" -gt 0 ]; then
        pb_info "build_gfx942.sh does NOT emit the vendor .co kernels. Copy them from a known-good"
        pb_info "serving set; they are byte-identical across sets built from the same vendor drop."
        return 1
    fi
    # Verify what IS present against the manifest, if one shipped with the set.
    if [ -e "$dir/MANIFEST.sha256" ]; then
        local bad
        bad=$( cd "$dir" && sha256sum -c --ignore-missing --quiet MANIFEST.sha256 2>&1 | head -3 )
        if [ -n "$bad" ]; then
            pb_bad "object hashes disagree with MANIFEST.sha256:"
            printf '        %s\n' "$bad"
            return 1
        fi
        pb_ok "objects in $dir ($(ls "$dir" | wc -l) files, manifest verified)"
    else
        pb_warn "no MANIFEST.sha256 in $dir — contents unverified"
    fi
}

# The client pb_check_vllm validates and pb_bench runs: PB_VLLM, else the first existing default.
pb_vllm_client() {
    local v="${PB_VLLM:-}"
    if [ -z "$v" ]; then
        if [ -x "/app/plow/build-gemma31/vllm-python" ]; then
            v="/app/plow/build-gemma31/vllm-python"
        elif [ -x "/opt/pytorch/bin/vllm" ]; then
            v="/opt/pytorch/bin/vllm"
        elif command -v vllm >/dev/null 2>&1; then
            v="$(command -v vllm)"
        elif [ -n "${VLLM_VENV:-}" ] && [ -x "$VLLM_VENV/bin/vllm" ]; then
            v="$VLLM_VENV/bin/vllm"
        fi
    fi
    echo "$v"
}

pb_check_vllm() {
    local arch="${1:-}"
    [ -n "$arch" ] || arch=$(pb_detect_arch) || return 1
    local v; v=$(pb_vllm_client)

    if pb_is_nvidia "$arch" || pb_is_cpu "$arch" || pb_is_neuron "$arch"; then
        local kind=CUDA
        pb_is_cpu "$arch" && kind=CPU
        pb_is_neuron "$arch" && kind=Trainium
        if [ -z "$v" ] || [ ! -x "$v" ]; then
            # Test python module
            if python3 -c 'import vllm' >/dev/null 2>&1; then
                pb_ok "vLLM available via python3 -m vllm ($kind)"
                return 0
            fi
            pb_bad "no vLLM client found (checked PB_VLLM, /app/plow/build-gemma31/vllm-python, /opt/pytorch/bin/vllm, PATH, VLLM_VENV)"
            return 1
        fi
        pb_ok "vLLM client $v ($kind)"
        return 0
    fi

    # AMD target
    v="${v:-/app/plow/build-gemma31/vllm-python}"
    [ -x "$v" ] || { pb_bad "no vLLM client at $v (set PB_VLLM)"; return 1; }
    if [[ "$v" == *-client.sh ]]; then
        pb_ok "vLLM client $v (Docker wrapper; host ROCm lib not needed)"
        return 0
    fi
    local lib="${PB_VLLM_ROCM_LIB:-/opt/rocm/core-7.14/lib}"
    [ -d "$lib" ] || { pb_bad "VLLM_ROCM_LIB dir missing: $lib"; return 1; }
    pb_ok "vLLM client $v (ROCm lib $lib)"
}

# ---------------------------------------------------------------- serving

# Hand-picked ports collide when two probes overlap. Ask the kernel instead.
pb_free_port() {
    python3 - <<'PYEOF'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PYEOF
}

# pb_serve_start <plowrt> <assets> <objdir> <port> <logfile> [timeout-s]
# Foreground timeout forwards signals only to this server, never its process group.
# PB_SERVE_ARGS: extra `serve` arguments, word-split (e.g. "--bind 127.0.0.1").
pb_serve_start() {
    local rt="$1" assets="$2" objdir="$3" port="$4" log="$5" tmo="${6:-5400}"
    local -a extra
    read -r -a extra <<< "${PB_SERVE_ARGS:-}"
    PLOW_HSACO="$objdir" timeout --foreground --kill-after=10s -s TERM "$tmo" \
        "$rt" serve --assets "$assets" --port "$port" "${extra[@]}" > "$log" 2>&1 &
    PB_SERVER_PID=$!
    PB_SERVER_PORT=$port
    PB_SERVER_LOG=$log
}

# pb_serve_wait [seconds] — returns 1 and prints the tail if the server died or never answered.
pb_serve_wait() {
    local secs="${1:-900}" i
    for i in $(seq 1 "$secs"); do
        curl -fsS --max-time 2 "http://127.0.0.1:$PB_SERVER_PORT/v1/models" > /dev/null 2>&1 && return 0
        kill -0 "$PB_SERVER_PID" 2>/dev/null || break
        sleep 1
    done
    echo "NOT READY — server did not answer in ${secs}s. last 8 lines:"
    tail -8 "$PB_SERVER_LOG" | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-170 | sed 's/^/   /'
    return 1
}

pb_model_id() {
    curl -fsS "http://127.0.0.1:$PB_SERVER_PORT/v1/models" \
        | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])'
}

pb_serve_stop() {
    [ -n "${PB_SERVER_PID:-}" ] || return 0
    kill -TERM "$PB_SERVER_PID" 2>/dev/null || true
    local i
    for i in $(seq 1 120); do kill -0 "$PB_SERVER_PID" 2>/dev/null || break; sleep 1; done
    wait "$PB_SERVER_PID" 2>/dev/null || true
    PB_SERVER_PID=
}

# ---------------------------------------------------------------- benching

# pb_bench <resdir> <tag> <model> <conc> <nprompts> <isl> <osl> [extra args...]
# One canonical invocation. PB_ARM_N records the order arms ran in, because position against a
# warming server moves the number and a later reader must be able to see that.
PB_ARM_N=0
pb_bench() {
    local res="$1" tag="$2" model="$3" conc="$4" np="$5" isl="$6" osl="$7"; shift 7
    local v; v=$(pb_vllm_client); v=${v:-python3}
    # A `vllm` console script takes the subcommand directly; a python launcher needs the module.
    local cli=(-m vllm.entrypoints.cli.main)
    [ "${v##*/}" = vllm ] && cli=()
    # The lab ROCm lib is exported only when it exists (a Docker wrapper client has none to link).
    local lib="${PB_VLLM_ROCM_LIB:-/opt/rocm/core-7.14/lib}" lib_env=()
    [ -n "${PB_VLLM_ROCM_LIB:-}" ] || [ -d "$lib" ] && lib_env=(VLLM_ROCM_LIB="$lib")
    local tokz="${PB_TOKENIZER:-zai-org/GLM-5.3}"
    PB_ARM_N=$((PB_ARM_N + 1))
    # One seed per cell unless PB_SEED pins it. With range ratio 0 a shared seed makes each cell's
    # first prompts the previous cell's (and a shorter ISL a prefix of a longer one), so a server
    # with a large prefix cache (vLLM APC) skips prefill the other side computes: E4B c64/c128
    # served ~50% cached prompts on vLLM, ~0% on plow.
    local seed="${PB_SEED:-$((8193 + conc * 131 + isl * 7 + osl))}"
    mkdir -p "$res"
    echo "$PB_ARM_N" > "$res/$tag.armorder"
    timeout --foreground --kill-after=10s -s TERM "${PB_BENCH_TIMEOUT:-3000}" env "${lib_env[@]}" "$v" \
        "${cli[@]}" bench serve \
        --backend vllm --host 127.0.0.1 --port "$PB_SERVER_PORT" --model "$model" \
        --tokenizer "$tokz" --trust-remote-code --dataset-name random \
        --seed "$seed" --num-prompts "$np" \
        --random-input-len "$isl" --random-output-len "$osl" --random-range-ratio 0 \
        --max-concurrency "$conc" --request-rate "${PB_RATE:-inf}" --ignore-eos \
        --percentile-metrics ttft,tpot,itl,e2el --save-result --save-detailed \
        --result-dir "$res/$tag" --result-filename bench.json \
        "$@" > "$res/$tag.bench.log" 2>&1
    local rc=$?
    [ $rc -eq 0 ] || echo "   arm $tag: bench exited $rc (see $res/$tag.bench.log)"
    return $rc
}

# pb_cell <resdir> <tag> <model> <conc> <nprompts> <isl> <osl> [extra...] — pb_bench bracketed by
# CELL_BEGIN/CELL_END wall-clock markers in <resdir>/cells.log, which vllm_metrics.py (reference
# engine steps, prefix-cache hits) and waterfall.py (plow PACKLOG segments) split the run by.
pb_cell() {
    local res="$1" tag="$2" rc
    mkdir -p "$res"
    echo "CELL_BEGIN $tag $(date +%s.%N)" >> "$res/cells.log"
    pb_bench "$@"; rc=$?
    echo "CELL_END $tag $(date +%s.%N)" >> "$res/cells.log"
    return $rc
}

# pb_metrics_start <resdir> / pb_metrics_stop — poll a vLLM/SGLang-style /metrics every 50 ms into
# <resdir>/metrics.tsv for the whole session (scripts/bench/vllm_metrics.py).
pb_metrics_start() {
    python3 "$(dirname "${BASH_SOURCE[0]}")/vllm_metrics.py" poll "$PB_SERVER_PORT" "$1/metrics.tsv" &
    PB_METRICS_PID=$!
}
pb_metrics_stop() {
    [ -n "${PB_METRICS_PID:-}" ] || return 0
    kill "$PB_METRICS_PID" 2>/dev/null; wait "$PB_METRICS_PID" 2>/dev/null
    PB_METRICS_PID=
}

# pb_host_start <resdir> <root-pid> [metrics-url] / pb_host_stop — sample the server's host process
# tree (RSS, VmLck/VmPin, cores busy, threads, processes, MemAvailable, mapped libraries and,
# with a plowrt /metrics URL, the pinned KV host tier) every PB_HOST_MS (2000; 0 = off) ms into
# <resdir>/host.tsv and, on stop, the session summary <resdir>/host.json (scripts/bench/host_res.py).
# PB_HOST_PSS=1 adds Pss, which stalls a server with a large resident set (host_res.py docstring).
pb_host_start() {
    [ "${PB_HOST_MS:-2000}" != 0 ] || return 0
    python3 "$(dirname "${BASH_SOURCE[0]}")/host_res.py" sample --root-pid "$2" --json "$1/host.json" \
        --tsv "$1/host.tsv" --interval-ms "${PB_HOST_MS:-2000}" ${3:+--metrics-url "$3"} \
        ${PB_HOST_PSS:+--pss} 2> "$1/host.log" &
    PB_HOST_PID=$!
}
pb_host_stop() {
    [ -n "${PB_HOST_PID:-}" ] || return 0
    kill "$PB_HOST_PID" 2>/dev/null; wait "$PB_HOST_PID" 2>/dev/null
    PB_HOST_PID=
}

# pb_result <resdir> <tag> — print the result JSON path, wherever the client decided to put it.
pb_result() {
    local res="$1" tag="$2" p
    for p in "$res/$tag/bench.json" "$res/$tag/main/bench.json"; do
        [ -e "$p" ] && { echo "$p"; return 0; }
    done
    p=$(find "$res/$tag" -name '*.json' -type f 2>/dev/null | head -1)
    [ -n "$p" ] && { echo "$p"; return 0; }
    return 1
}

pb_validate_result() {
    python3 - "$1" "$2" "$3" <<'PYEOF'
import json, math, sys
path, requests, output_len = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
with open(path) as source:
    result = json.load(source)
if result.get("completed") != requests or result.get("total_output_tokens") != requests * output_len:
    raise SystemExit(f"incomplete benchmark cell: {path}")
keys = ["output_throughput", "request_throughput"]
keys += [f"{stat}_{metric}_ms" for stat in ("mean", "median", "p99") for metric in ("ttft", "tpot", "itl", "e2el")]
for key in keys:
    value = result.get(key)
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise SystemExit(f"missing or invalid metric {key}: {path}")
PYEOF
}
