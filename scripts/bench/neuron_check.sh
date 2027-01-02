#!/usr/bin/env bash
# Build plow's Trainium ops from this checkout and run them on one idle Trainium2 chip.
#
#   scripts/bench/gpuq.py --vendor aws submit check 1 scripts/bench/neuron_check.sh --venv VENV --out DIR
#   scripts/bench/neuron_check.sh --venv VENV --out DIR --no-chip
#   scripts/bench/gpuq.py --vendor aws submit trace 1 scripts/bench/neuron_check.sh --venv VENV --packet DIR [--most N]
#
# --packet checks a new packet instead, once before it serves: it traces every program on the leased chip and fails
# if an access to core memory does not wait for the one before it, or if anything but their own loads writes into the
# slots of listed experts (docs/bringup/isa/trn2.md, section 8). The result is DIR/trace-check.json, with the hash
# of every NEFF; plowbench-doctor.sh refuses a packet without it. 16 programs take 6 minutes, 16 CPUs and 16 GB of
# $TMPDIR. --most N runs only N of them; run it again for the rest, which keeps what passed.
#
# 1. checks the tools, 2. builds plowc and neuron_op_check, 3. lowers, simulates and compiles the
# projections below, 4. runs them on the leased chip's first core against a CPU reference,
# 5. calibrates that core, then the chip's 8 cores together. --no-chip stops after 3.
# DIR gets ops/ (programs, NEFFs), ops.jsonl, core.json, chip.json, logs and versions.txt.
# VENV holds the Neuron SDK's nki (>= 0.8), neuronx-cc and ml_dtypes.
# Steps 2 and 3 load the host CPU: do not run them beside a timed benchmark.
set -euo pipefail

venv='' out='' chip=1 packet='' most=()
while [ $# -gt 0 ]; do
    case "$1" in
        --venv) venv=${2:?}; shift 2 ;;
        --out) out=${2:?}; shift 2 ;;
        --no-chip) chip=0; shift ;;
        --packet) packet=${2:?}; shift 2 ;;
        --most) most=(--most "${2:?}"); shift 2 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
stop() { echo "neuron_check: $*" >&2; exit 2; }
[ -n "$venv" ] && [ -n "$out$packet" ] || stop "--venv and --out (or --packet) are required"
root=$(cd "$(dirname "$0")/../.." && pwd)
python=$(cd "$venv/bin" 2>/dev/null && pwd)/python
[ -x "$python" ] || stop "no $venv/bin/python"

# --- 1. tools ---
[ -n "$packet" ] || for tool in cargo cmake cc git; do
    command -v "$tool" >/dev/null || stop "$tool is not on PATH"
done
"$python" - <<'PY' || stop "the venv cannot build for Trainium (reason above)"
import importlib.metadata as md, importlib.util, sys
def version(name):
    try: return md.version(name)
    except md.PackageNotFoundError: return None
nki, ncc = version("nki"), version("neuronx-cc")
bad = []
if nki is None or tuple(int(p) for p in nki.split("+")[0].split(".")[:2]) < (0, 8):
    bad.append(f"nki is {nki or 'missing'}, need 0.8 or later")
if ncc is None:
    bad.append("neuronx-cc is missing")
bad += [f"{m} is missing" for m in ("ml_dtypes", "numpy") if importlib.util.find_spec(m) is None]
print("\n".join(bad) or f"nki {nki}, neuronx-cc {ncc}", file=sys.stderr)
sys.exit(bool(bad))
PY
if [ "$chip" = 1 ]; then
    # The lease names physical cores; the node may default to paired ones.
    [ -n "${GPULEASE_DEVICES:-}" ] && [ "${NEURON_LOGICAL_NC_CONFIG:-}" = 1 ] || stop "not under a gpuq lease (or pass --no-chip)"
    first=$((${GPULEASE_DEVICES%%,*} * 8))
    ldconfig -p | grep -q 'libnrt\.so\.1' || [ -e /opt/aws/neuron/lib/libnrt.so.1 ] || stop "no libnrt.so.1"
fi
if [ -n "$packet" ]; then
    [ "$chip" = 1 ] && [ -f "$packet/packet.json" ] || stop "--packet needs a chip and $packet/packet.json"
    NEURON_RT_VISIBLE_CORES="$first-$((first + 7))" exec "$python" "$root/runtime/aws/trace_check.py" "$packet" "${most[@]}"
fi
mkdir -p "$out/ops"
out=$(cd "$out" && pwd)
{
    date -u
    git -C "$root" log -1 --format='plow %H'
    git -C "$root" status --short
    uname -sr
    cargo --version
    "$python" -m pip list 2>/dev/null | grep -i 'nki\|neuron\|ml.dtypes' || true
    dpkg-query -W 'aws-neuron*' 2>/dev/null || true
} > "$out/versions.txt"

# --- 2. build ---
cd "$root"
export CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_DEBUG=0
cargo build --locked --release -p plowc --bin plowc
cargo build --locked --release -p plowrt --no-default-features --features neuron --example neuron_op_check
bin=${CARGO_TARGET_DIR:-target}/release

# --- 3. lower, simulate, compile: in, out features, rows, weight, activation ---
# Gemma 4 26B's dense MLP both ways, one expert, and decode batches of 1 and 32.
rm -f "$out"/ops/*.json "$out"/ops/*.neff
# A subshell of its own: `||` below switches errexit off inside.
(while read -r in_features out_features rows weight act; do
    "$bin/plowc" neuron-op --in-features "$in_features" --out-features "$out_features" --rows "$rows" \
        --weight "$weight" --act "$act" --out "$out/ops" --neuron-python "$python" || exit 1
done) > "$out/build.log" 2>&1 <<'OPS' || { tail -n 20 "$out/build.log" >&2; stop "lowering or compiling failed"; }
2816 2112 512 bf16 bf16
2816 2112 512 fp8 bf16
2816 2112 512 fp8 fp8
2112 2816 512 fp8 fp8
2816 704 128 fp8 fp8
2816 2112 1 fp8 bf16
2816 2112 32 bf16 bf16
OPS
for program in "$out"/ops/*.json; do
    "$python" runtime/aws/tile_program.py "$program" --simulate
done | tee "$out/simulate.log"
if [ "$chip" = 0 ]; then
    echo "built and simulated; no chip used"
    exit 0
fi

# --- 4 and 5. on the chip. A failure is recorded and the later steps still run. ---
rc=0
step() { # step LOG SECONDS CORES command...
    local log=$1 limit=$2 cores=$3
    shift 3
    if NEURON_RT_VISIBLE_CORES=$cores timeout "$limit" "$@" > "$out/$log" 2> "$out/$log.err"; then
        echo "ok: $log"
    else
        echo "FAILED ($?): $log"
        tail -n 5 "$out/$log" "$out/$log.err"
        rc=1
    fi
}
step ops.jsonl 180 "$first" "$bin/examples/neuron_op_check" "$out"/ops/*.json
step core.log 300 "$first" "$python" scripts/bench/calibrate_neuron.py --out "$out/core.json"
step chip.log 180 "$first-$((first + 7))" "$python" scripts/bench/calibrate_neuron.py --chip --out "$out/chip.json"
cat "$out/ops.jsonl" "$out/core.log" "$out/chip.log"
exit $rc
