#!/usr/bin/env python3
"""Perf-campaign driver: one recipe file per measured cell, one command per stage.

    campaign.py build   <recipe.toml> --out DIR [--hf-dir SNAPSHOT]  # base emit -> objects -> role emit
    campaign.py serve   <recipe.toml> --assets DIR --profile P [--port N]  # production plowrt serve
    campaign.py bench   <recipe.toml> --assets DIR --out DIR [--concs "1 4"] [--in-lens ...]
    campaign.py compare <results.csv> <reference.csv> [--roofline] [--recipe <recipe.toml>]
    campaign.py report  --baseline VLLM_RES --infervisor PLOW_RES --gate gates.json --out DIR  # final report
    campaign.py roofline <recipe.toml> [--results results.csv]
    campaign.py loop    <recipe.toml> [--out DIR] [--profile realtime]
    campaign.py sweep   <recipe.toml> --param KNOB --values V1,V2 [--out DIR]
    campaign.py ledger  <results.csv> --cell NAME --note TEXT [--provisional]
    campaign.py gate    <recipe.toml> --assets DIR --out DIR [--only K] [--dry-run|--score-only]
    campaign.py rung-sweep <recipe.toml> --knob K --values 0,1 --out DIR --stage build|run|score|verify
    campaign.py dist-gate <recipe.toml> --assets DIR --out DIR [--gate [--only K]]  # push -> clean load -> serve --model

The recipe pins everything that decides a number: checkpoint revision, precision, emit
knobs and flags, object-build gates, serve-side mirrors, and the client protocol. Every
GPU stage runs as a `scripts/bench/gpuq.py` job (gpuq holds the lease); a run the lease audits as contended is
recorded as such and refused by `ledger` unless `--provisional` is given. Stdlib only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import os
import shlex
import shutil
import subprocess
import sys
import time

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # Apple dev box ships 3.9
    import tomli as tomllib  # type: ignore
from pathlib import Path

# Add scripts/campaign to path for roofline module
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from roofline import generate_roofline_report
except Exception:
    generate_roofline_report = None
import rung_env
import rung_sweep
import spec_env
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import recipe_common as recipe_common

REPO = Path(__file__).resolve().parents[2]
GPUQ = REPO / "scripts" / "bench" / "gpuq.py"
QUEUE = "/tmp/plow-gpuq"
BENCH = REPO / "scripts" / "bench_plowrt_serve.sh"
CSV_HEADER = (
    "input_len,concurrency,ttft_ms,ttft_med,tpot_ms,tpot_med,itl_ms,itl_med,itl_p99,"
    "out_tok_s,req_per_s,ok_reqs,gen_toks"
)
# Appended by `bench` from the bench script's `peak_mem_mib,<in>,<c>,<MiB>` lines; empty when the
# cell was not sampled (no nvidia-smi, or a results.csv from before the column existed).
MEM_COL = "peak_mem_mib"
VLLM_REFERENCE_IMAGE = "vllm/vllm-openai-rocm@sha256:e5e47f6aaab675c252c381f0dac237b31b10d87bb74d092b07fb4065efd7f5a1"


def die(msg: str) -> None:
    print(f"campaign: {msg}", file=sys.stderr)
    sys.exit(2)


def load(path: str) -> dict:
    with open(path, "rb") as f:
        r = tomllib.load(f)
    for k in ("cell", "emit", "bench"):
        if k not in r:
            die(f"{path}: missing [{k}]")
    return r


def newer_source(binary: Path) -> str | None:
    """A source `binary` was built from that changed after it (cargo's dep-info `<binary>.d`), else
    None. A stale plowc emits the packet format of its own build, which a newer plowrt refuses."""
    dep_info = binary.with_name(binary.name + ".d")
    if not dep_info.exists():
        return None
    built = binary.stat().st_mtime
    _, _, sources = dep_info.read_text().partition("\n")[0].partition(": ")
    for source in sources.replace("\\ ", "\0").split():
        path = Path(source.replace("\0", " "))
        if path.exists() and path.stat().st_mtime > built:
            return str(path)
    return None


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def private_runtime(plowrt: Path, out: Path) -> Path:
    """Copy plowrt to out/plowrt with the shared libraries beside it (and in ../lib), which plowrt
    loads before the system's: a bundle's cuBLASLt (the 26B packets require >= 13.4) lives there.
    Libraries are hardlinked when the filesystem allows (cuBLASLt is ~500 MB)."""
    private = out / "plowrt"
    if private.exists() and private.resolve() == plowrt.resolve():
        return private
    if private.exists():
        private.unlink()
    shutil.copy2(plowrt, private)
    private.chmod(0o755)
    for d in (plowrt.parent, plowrt.parent.parent / "lib"):
        for lib in sorted(d.glob("lib*.so*")) if d.is_dir() else []:
            dest = out / lib.name
            if dest.exists() or not lib.is_file():
                continue
            try:
                os.link(lib.resolve(), dest)
            except OSError:
                shutil.copy2(lib, dest)
    return private


def execution_artifacts(runtime: Path, assets: Path, recipe: Path, env: dict) -> dict:
    """Observed files/configuration, not a claim of complete kernel/precision identity."""
    objects = assets.parent / "objects"
    env_bytes = json.dumps({key: value for key, value in sorted(env.items()) if key.startswith("PLOW_")},
                          sort_keys=True, separators=(",", ":")).encode()
    return {"runtime_sha256": sha(runtime), "recipe_sha256": sha(recipe),
            "runtime_environment_sha256": hashlib.sha256(env_bytes).hexdigest(),
            "serve_args_sha256": hashlib.sha256(env.get("SERVE_EXTRA_ARGS", "").encode()).hexdigest(),
            "assets": {p.name: sha(p) for p in sorted(assets.iterdir()) if p.is_file()
                       and p.suffix in (".pkt", ".cubin", ".elf", ".co", ".json", ".h")},
            "objects": {p.name: sha(p) for p in sorted(objects.iterdir()) if p.is_file()
                        and p.suffix in (".cubin", ".elf", ".co", ".so")} if objects.is_dir() else {}}


def cmd_block_roofline(a: argparse.Namespace) -> None:
    from packet_roofline import analyze, trace_priorities

    with open(a.recipe, "rb") as f:
        recipe = tomllib.load(f)
    roof = recipe["roofline"]
    runtime = Path(a.plowrt).resolve()
    packet = Path(a.packet).resolve()
    before = (sha(packet), sha(runtime))
    command = [str(runtime), "disasm", str(packet), "--program", str(a.program)]
    result = subprocess.run(command, capture_output=True, text=True, cwd=REPO)
    if result.returncode:
        die(result.stderr or result.stdout)
    router = Path(a.router_table).resolve() if a.router_table else None
    record = analyze(result.stdout, a.ctx, roof["bandwidth_gbps"], roof["bf16_tflops"],
                     router.read_bytes() if router else None, fp8_tflops=roof.get("fp8_tflops"),
                     mxfp4_tflops=roof.get("mxfp4_tflops"))
    if router:
        record.update(router_table=str(router), router_table_sha256=sha(router))
    trace = getattr(a, "trace", None)
    if trace:
        if not getattr(a, "trace_clock_hz", None) or not getattr(a, "trace_run_record", None):
            die("trace priorities require --trace-clock-hz and --trace-run-record")
        provenance_path = Path(a.trace_run_record)
        provenance_raw = provenance_path.read_bytes()
        provenance = json.loads(provenance_raw)
        if (provenance.get("packet_sha256"), provenance.get("runtime_sha256")) != before:
            die("trace run record differs from packet/runtime being analyzed")
        graph = subprocess.run(command + ["--format", "json", "--counters"],
                               capture_output=True, text=True, cwd=REPO)
        if graph.returncode:
            die(graph.stderr or graph.stdout)
        document = json.loads(graph.stdout[graph.stdout.index("{"):])
        if len(document["programs"]) != 1:
            die("trace priorities require exactly one program")
        record["trace_priorities"] = trace_priorities(Path(trace).read_bytes(),
            document["programs"][0], a.trace_clock_hz)
        record["trace_run_record_sha256"] = hashlib.sha256(provenance_raw).hexdigest()
        record["trace_run_record"] = provenance
        record["trace_provenance_note"] = "Supplied run record and trace integrity, not authenticated capture provenance"
    if before != (sha(packet), sha(runtime)):
        die("packet/runtime changed during roofline analysis")
    record.update(recipe=str(Path(a.recipe).resolve()), recipe_sha256=sha(Path(a.recipe)),
                  packet=str(packet), packet_sha256=before[0], runtime_sha256=before[1],
                  commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "disasm.txt").write_text(result.stdout)
    (out / "roofline.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


def prepare_block_bench(a: argparse.Namespace) -> dict:
    with open(a.recipe, "rb") as f:
        recipe = tomllib.load(f)
    cell = recipe["cell"]
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    assets = out / "assets"
    assets.mkdir()
    packet, objects, inputs = Path(a.packet).resolve(), Path(a.objects).resolve(), Path(a.inputs).resolve()
    checkpoint = Path(a.checkpoint).resolve()
    if not (inputs / "reference.bf16").is_file() or not (inputs / "reference.json").is_file():
        die("block inputs require reference.bf16 and reference.json from the numerical oracle")
    shutil.copy2(packet, assets / "model.pkt")
    build_record = packet.parent.parent / "build-record.json"
    if packet.name == "model.pkt" and build_record.is_file():
        built = json.loads(build_record.read_text())
        for name in ("model.pkt", "build.json", "plow_config.h"):
            source = packet.parent / name
            if built["hashes"].get(name) != sha(source):
                die(f"{source}: differs from the campaign build record")
            if name != "model.pkt":
                shutil.copy2(source, assets / name)
        shutil.copy2(build_record, out / "build-record.json")
    shutil.copytree(objects, out / "objects")
    shutil.copytree(inputs, out / "inputs")
    shutil.copy2(a.plowrt, out / "plowrt")
    private = out / "plowrt"
    private.chmod(0o755)
    command = [str(private), "amd-block", "--blob", str(assets / "model.pkt"),
               "--hsaco", str(out / "objects"), "--checkpoint", str(checkpoint),
               "--input-dir", str(out / "inputs"), "--ctx", str(a.ctx),
               "--tp", str(cell["n_gpu"]), "--repeat", str(a.repeat), "--warmup", str(a.warmup),
               "--dump", str(out / "outputs"), "--report", str(out / "measurement.json")]
    check = [str(REPO / "scripts/bench/plowbench-doctor.sh"), str(assets), str(out / "objects"),
             str(private), cell["arch"], "block"]
    rc = run(check, dict(os.environ), out / "doctor.log")
    if rc not in (0, 2):
        die(f"block preflight failed; see {out / 'doctor.log'}")
    env = {str(k): str(v) for k, v in recipe.get("block", {}).get("env", {}).items()}
    if a.trace:
        env.update(PLOW_TRACE_RAW=str(out / "trace.bin"), PLOW_TRACE_ALLRANKS="1")
    if getattr(a, "dstep_log", False):
        env.update(PLOW_DSTEP_LOG="1", PLOW_DSTEP_EVERY="32")
    record = dict(recipe=str(Path(a.recipe).resolve()), recipe_sha256=sha(Path(a.recipe)),
                  cell=cell, commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")),
                  command=command, env=env, packet_sha256=sha(assets / "model.pkt"),
                  runtime_sha256=sha(private),
                  objects={str(p.relative_to(out / "objects")): sha(p)
                           for p in sorted((out / "objects").rglob("*")) if p.is_file()},
                  inputs={p.name: sha(p) for p in sorted((out / "inputs").iterdir()) if p.is_file()})
    # The queue exports visibility inside gpulease; never capture a parent's GPU mask.
    wrapper = out / "run.sh"
    lines = ["#!/usr/bin/env bash", "set -euo pipefail",
             "source " + shlex.quote(str(REPO / "scripts/bench/plowbench.sh")), "pb_require_nix", "pb_hazard_env"]
    lines += [f"export {k}={shlex.quote(v)}" for k, v in sorted(env.items())]
    lines += ["exec " + shlex.join(command)]
    wrapper.write_text("\n".join(lines) + "\n")
    (out / "run-record.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def tpu_doctor(a, objects, mode):
    lib = Path(a.libtpu or os.environ.get("PB_TPU_LIB", "")).resolve()
    if not lib.is_file():
        die("TPU workflow needs --libtpu or PB_TPU_LIB")
    rt = a.plowrt or str(Path(os.environ.get("CARGO_TARGET_DIR", REPO / "target")) / "release/plowrt")
    check = subprocess.run(["bash", str(REPO / "scripts/bench/plowbench-doctor.sh"),
                            str(objects), str(objects), rt, "tpu_v6e", mode],
                           env=dict(os.environ, PB_TPU_LIB=str(lib)))
    if check.returncode not in (0, 2):
        die("TPU preflight failed")
    return str(lib)


def tpu_job(a, label, command, log):
    if not getattr(a, "leased", False):
        root = ["--root", a.queue] if a.queue else []
        command = [sys.executable, str(GPUQ), "--vendor", "google", *root,
                   "submit", "--wait", label, "1", *command]
    with log.open("a") as stream:
        rc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
    if rc:
        print(f"{label} exited {rc}; see {log}", file=sys.stderr)
        raise SystemExit(rc)


def tpu_block_bench(a, recipe):
    if not a.program or not a.packet_bench or not a.ceilings:
        die("TPU block-bench needs --program, --packet-bench and --ceilings")
    objects = Path(a.objects).resolve()
    if Path(a.program).name != a.program:
        die("program must be an object-set name")
    sig = json.loads((objects / f"{a.program}.json").read_bytes())
    if a.ctx is not None and a.ctx != sig["ctx"]:
        die("requested context differs from the block signature")
    kind = "tpu-decoder-block" if sig["ctx"] else "tpu-encoder-block"
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    lib = tpu_doctor(a, objects, "block")
    command = [str(Path(a.packet_bench).resolve()), "--tpu", lib, str(objects), str(Path(a.checkpoint).resolve()),
               a.program, str(Path(a.inputs).resolve()), str(out / "output.bf16"), str(a.repeat)]
    binary = command[0]
    arms = [("candidate", binary, objects)]
    if a.control_bench or a.control_objects:
        control = str(Path(a.control_bench).resolve()) if a.control_bench else binary
        control_objects = Path(a.control_objects).resolve() if a.control_objects else objects
        if control_objects != objects:
            tpu_doctor(a, control_objects, "block")
            control_sig = json.loads((control_objects / f"{a.program}.json").read_bytes())
            for key in ("program", "rows", "ctx", "slots", "results"):
                if control_sig.get(key) != sig.get(key):
                    die(f"control block differs in {key}")
            if [v for v in control_sig["args"] if v["kind"] == "step"] != [v for v in sig["args"] if v["kind"] == "step"]:
                die("control block differs in step inputs")
            if getattr(a, "state_bindings", None):
                def state_shapes(signature):
                    return {arg["name"]: (arg["dtype"], arg["shape"])
                            for arg in signature["args"] if arg["kind"] == "state"}
                if state_shapes(sig) != state_shapes(control_sig):
                    die("initial KV bindings require matching control and candidate state shapes")
        pair = [("control", control, control_objects), ("candidate", binary, objects)]
        arms = [(f"{name}{i}", bench, folder) for i, order in enumerate((pair, reversed(pair)), 1)
                for name, bench, folder in order]
    bindings = getattr(a, "bindings", False)
    chain_hidden = getattr(a, "chain_hidden", False)
    if chain_hidden and not bindings:
        die("--chain-hidden requires --bindings")

    def binding_map(source, kind, destination):
        files = json.loads(Path(source).read_bytes())
        expected = {arg["name"] for arg in sig["args"] if arg["kind"] == kind}
        if not isinstance(files, dict) or set(files) != expected:
            die(f"{kind} bindings must match the block signature")
        paths = {name: str(Path(path).resolve()) for name, path in files.items()}
        destination.write_text(json.dumps(paths))
        digests = {path: sha(Path(path)) for path in set(paths.values())}
        return {name: digests[path] for name, path in paths.items()}

    input_digests = None
    if bindings:
        input_map = out / "step-inputs.json"
        input_digests = binding_map(a.inputs, "step", input_map)
        command[6] = str(input_map)
    state_digests = None
    if getattr(a, "state_bindings", None):
        state_map = out / "initial-state.json"
        state_digests = binding_map(a.state_bindings, "state", state_map)
    lines = []
    for arm, bench, folder in arms:
        cmd = [bench, *command[1:3], str(folder), *command[4:-2], str(out / f"{arm}.bf16"), command[-1]]
        if bindings:
            output_map = out / f"{arm}-outputs.json"
            output_map.write_text(json.dumps({"out.hidden": cmd[-2]}))
            cmd[-2] = str(output_map)
            cmd.append("--bindings")
            if chain_hidden:
                cmd.append("--chain-hidden")
        if state_digests is not None:
            cmd.extend(["--state-bindings", str(state_map)])
        lines.append(f'{shlex.join(cmd)} > {shlex.quote(str(out / (arm + ".json")))}')
    tpu_job(a, recipe["cell"]["name"], ["bash", "-ec", "\n".join(lines)], out / "block.log")
    measurements = {}
    for arm, bench, folder in arms:
        timing = out / f"{arm}.json"
        subprocess.run([sys.executable, str(REPO / "scripts/asr/roofline.py"), str(timing),
                        "--kind", kind, "--signature", str(folder / f"{a.program}.json"),
                        "--ceilings", a.ceilings, "--out", str(out / f"{arm}-roofline.json")], check=True)
        measurements[arm] = dict(**json.loads(timing.read_bytes()), binary_sha256=sha(Path(bench)),
                                 objects_sha256=sha(folder / "objects.json"), output_sha256=sha(out / f"{arm}.bf16"))
    last = next(name for name in reversed(measurements) if name.startswith("candidate"))
    shutil.copyfile(out / f"{last}-roofline.json", out / "roofline.json")
    same_outputs = len({r["output_sha256"] for r in measurements.values()}) == 1
    repeatable = all(len({r["output_sha256"] for arm, r in measurements.items()
                          if arm.startswith(group)}) <= 1 for group in ("candidate", "control"))
    match = None
    parity = None
    if a.reference:
        ref = Path(a.reference)
        if ref.suffix == ".f32":
            import numpy as np
            sys.path.insert(0, str(REPO / "scripts/asr"))
            from compare_decoder_trace import compare, read_native
            expected = np.fromfile(ref, dtype="<f4")
            if a.max_relative_l2 is None or not (0 <= a.max_relative_l2 < float("inf")):
                die("FP32 comparison needs a finite --max-relative-l2")
            if not expected.size or ref.stat().st_size != expected.size * 4:
                die("invalid FP32 block reference")
            for arm, record in measurements.items():
                actual = out / f"{arm}.bf16"
                if actual.stat().st_size != expected.size * 2:
                    die("reference and block output shapes differ")
                record["parity"] = compare(read_native(actual, expected.size), expected, a.program)
            parity = measurements[last]["parity"]
            match = all(r["parity"]["relative_l2"] <= a.max_relative_l2 for r in measurements.values())
        else:
            match = same_outputs and measurements[last]["output_sha256"] == sha(ref)
    accepted = repeatable and (match if a.reference else same_outputs)
    paired = None
    if len(arms) > 1:
        ratios = [measurements[f"candidate{i}"]["us"] / measurements[f"control{i}"]["us"] for i in (1, 2)]
        faster = None
        if accepted and match is True:
            if max(ratios) < 1:
                faster = "candidate"
            elif min(ratios) > 1:
                faster = "control"
        paired = dict(order=list(measurements), candidate_over_control=ratios, faster_in_both_pairs=faster)
    (out / "run-record.json").write_text(json.dumps(dict(program=a.program, repeat=a.repeat,
        objects_sha256=sha(objects / "objects.json"), input_sha256=sha(Path(a.inputs)),
        reference_sha256=sha(Path(a.reference)) if a.reference else None, reference_match=match,
        max_relative_l2=a.max_relative_l2, parity=parity, same_outputs=same_outputs, repeatable=repeatable, measurements=measurements,
        input_tensor_sha256=input_digests, state_tensor_sha256=state_digests, libtpu_sha256=sha(Path(lib)), paired_comparison=paired,
        ceilings_sha256=sha(Path(a.ceilings))), indent=2))
    if not accepted:
        die("TPU block numerical check failed")



def tpu_serve_bench(a, recipe):
    if recipe["emit"].get("emit") == "tpu-stablehlo":
        die("this recipe produces offline programs; replay them with packet_bench --tpu")
    if not a.manifest or (a.server == "plow" and not (a.checkpoint and (a.objects or a.assets))):
        die("supply --manifest and, for plow, --assets (or --objects) and --checkpoint")
    if (a.server == "vllm") != bool(a.peer_url):
        die("--server vllm requires the URL of its managed server in --peer-url")
    server_env = {}
    for assignment in a.env or []:
        name, sep, value = assignment.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            die("--env requires NAME=value")
        server_env[name] = value
    if a.peer_url and a.bucket_metrics:
        die("--bucket-metrics requires a local Plow server")
    if a.peer_url and server_env:
        die("--env configures the local Plow server; configure the managed peer at startup")
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    models = [(recipe["name"], a.objects or a.assets, a.checkpoint), *(a.cohost or [])]
    if a.peer_url:
        models = [(m, None, None) for m in (a.peer_models or recipe["name"]).split(",")]
    if len({m for m, _, _ in models}) != len(models):
        die("each cohosted model needs a distinct serving name")
    server = [str(Path(a.plowrt).resolve()), "serve"]
    if server_env:
        server = ["env", *[f"{k}={v}" for k, v in server_env.items()], *server]
    manifests = {}
    for name, obj, ckpt in models:
        if a.peer_url:
            manifests[name] = None
            continue
        obj = Path(obj).resolve()
        if obj.joinpath("tpu/objects.json").is_file():
            obj = obj / "tpu"
        lib = tpu_doctor(a, obj, "serve")
        server.extend(["--asr-packet", f"{name}={obj},checkpoint={Path(ckpt).resolve()},backend=tpu"])
        manifests[name] = sha(obj / "objects.json")
    if not a.peer_url:
        server.extend(["--tpu-lib", lib, "--bind", "127.0.0.1"])
        if a.vad_packet:
            server += ["--asr-vad-packet", str(Path(a.vad_packet).resolve())]
    py = shutil.which("asr-eval-python")
    if not py:
        die("run TPU serve-bench inside the speech-eval Nix shell")
    client = [py, str(REPO / "scripts/asr/nvidia/served_bench.py"), "--model",
              ",".join(manifests), "--manifest", str(Path(a.manifest).resolve()), "--traffic", a.traffic,
              "--conc", (a.concs or "32,64").replace(" ", ","), "--requests", str(a.nprompt or 128),
              "--repeats", str(a.repeats), "--arrival-rate", str(a.arrival_rate), "--slo-ms", str(a.slo_ms),
              "--seed", str(a.seed), "--clip-results", str(out / "requests.jsonl")]
    if a.bucket_metrics:
        client += ["--bucket-metrics-dir", str(out / "bucket-metrics")]
    if a.model_weights:
        client += ["--model-weights", a.model_weights]
    if a.peer_url:
        command = [*client, "--url", a.peer_url]
        if a.dry_run:
            print(shlex.join(command))
            return
        with (out / "results.jsonl").open("w") as results:
            rc = subprocess.run(command, stdout=results).returncode
        status = {0: "measured", 3: "unsupported"}.get(rc, "failed")
        (out / "run-record.json").write_text(json.dumps(dict(peer=status, url=a.peer_url, models=list(manifests),
            manifest_sha256=sha(Path(a.manifest)), client_sha256=sha(REPO / "scripts/asr/nvidia/served_bench.py")), indent=2))
        if rc:
            die(f"peer ASR {status}; see {out}")
        return
    streaming = []
    if a.stream_clips:
        if a.stream_clips < 1:
            die("--stream-clips must be positive")
        for idx, model in enumerate(manifests):
            cmd = [py, str(REPO / "scripts/asr/realtime_vad_smoke.py"), "--model", model,
                   "--manifest", str(Path(a.manifest).resolve()), "--clips", str(a.stream_clips),
                   "--out", str(out / f"stream-{idx}.json")]
            streaming.append(shlex.join(cmd) + ' --url "ws://127.0.0.1:$PB_SERVER_PORT"')
    if a.stream_concurrency is not None:
        if not a.stream_clips or a.stream_concurrency < len(manifests):
            die("--stream-concurrency requires --stream-clips and at least one session per model")
        names = iter(manifests)
        cmd = [py, str(REPO / "scripts/asr/realtime_vad_smoke.py"), "--model", next(names),
               "--manifest", str(Path(a.manifest).resolve()), "--clips", str(a.stream_clips),
               "--sessions", str(a.stream_concurrency), "--paced", "--traffic", a.traffic,
               "--arrival-rate", str(a.arrival_rate), "--seed", str(a.seed), "--out", str(out / "stream-mixed.json")]
        if a.model_weights:
            cmd += ["--model-weights", a.model_weights]
        for name in names:
            cmd += ["--cohost", name]
        streaming.append(shlex.join(cmd) + ' --url "ws://127.0.0.1:$PB_SERVER_PORT"')
    script = out / "run.sh"
    script.write_text("\n".join(["set -eu", "source " + shlex.quote(str(REPO / "scripts/bench/plowbench.sh")),
        "PB_SERVER_PORT=$(pb_free_port)", "PB_SERVER_LOG=" + shlex.quote(str(out / "server.log")),
        shlex.join(server) + ' --port "$PB_SERVER_PORT" >"$PB_SERVER_LOG" 2>&1 &',
        "PB_SERVER_PID=$!", "trap pb_serve_stop EXIT", "pb_serve_wait 180", *streaming,
        shlex.join(client) + ' --url "http://127.0.0.1:$PB_SERVER_PORT" > ' + shlex.quote(str(out / "results.jsonl"))]) + "\n")
    (out / "run-record.json").write_text(json.dumps(dict(objects=manifests, device_sku=recipe["target"]["sku"], server_sha256=sha(Path(a.plowrt)),
        manifest_sha256=sha(Path(a.manifest)), recipe_sha256=sha(Path(a.recipe)),
        vad_sha256=sha(Path(a.vad_packet)) if a.vad_packet else None, stream_clips=a.stream_clips, stream_concurrency=a.stream_concurrency,
        stream_client_sha256=sha(REPO / "scripts/asr/realtime_vad_smoke.py") if a.stream_clips else None,
        client_sha256=sha(REPO / "scripts/asr/nvidia/served_bench.py"), peer="unmeasured",
        server_env=server_env,
        grid=dict(model_weights=a.model_weights, arrival_rate=a.arrival_rate, slo_ms=a.slo_ms,
                  patterns=a.traffic.split(","), concurrency=list(map(int, (a.concs or "32,64").replace(" ", ",").split(","))),
                  repeats=a.repeats, requests=a.nprompt or 128)), indent=2))
    if not a.dry_run:
        tpu_job(a, "asr-mux", ["bash", str(script)], out / "bench.log")


def cmd_block_bench(a: argparse.Namespace) -> None:
    recipe = load(a.recipe)
    if recipe["cell"].get("arch", "").startswith("tpu"):
        return tpu_block_bench(a, recipe)
    if not a.packet or getattr(a, "ctx", None) is None:
        die("block-bench needs --packet and --ctx")
    record = prepare_block_bench(a)
    out = Path(a.out).resolve()
    cell = record["cell"]
    submitted = subprocess.run([sys.executable, str(REPO / "scripts/bench/gpuq.py"),
                               "--vendor", "amd", "--root", str(Path(a.queue or QUEUE).resolve()), "submit", cell["name"],
                               str(cell["n_gpu"]), "bash", str(out / "run.sh")], check=True, capture_output=True, text=True)
    record.update(queue=str(Path(a.queue or QUEUE).resolve()), job=submitted.stdout.strip())
    (out / "run-record.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"queued {record['job']}; results: {out}")


def cmd_block_ab(a: argparse.Namespace) -> None:
    if a.routed_reference and a.require_bitwise:
        die("routed atomic repeat validation cannot claim bitwise reduction")
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    arms = {}
    for name, source in (("ctl", a.control_build), ("treat", a.treatment_build),
                         ("ctl2", a.control_build), ("treat2", a.treatment_build)):
        build = Path(source).resolve()
        args = argparse.Namespace(**vars(a))
        args.out, args.packet, args.objects = str(out / name), str(build / "assets/model.pkt"), str(build / "objects")
        args.trace = False
        arms[name] = prepare_block_bench(args)
    scorer = out / "block_ab.py"
    shutil.copy2(REPO / "scripts/campaign/block_ab.py", scorer)
    wrapper = out / "run.sh"
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    lines += [f"bash {shlex.quote(str(out / name / 'run.sh'))} >{shlex.quote(str(out / name / 'run.log'))} 2>&1"
              for name in arms]
    score_command = [sys.executable, str(scorer), str(out)]
    audit_record = {}
    if a.routed_reference:
        reference = Path(a.routed_reference).resolve()
        audit = json.loads(reference.read_text())
        if audit.get("passed") is not True or audit.get("vllm_version") != "0.29.0":
            die("routed A/B requires a passed pinned connected reference audit")
        reference_dir = out / "routed-reference"
        shutil.copytree(reference.parent, reference_dir)
        checker = out / "block_fp8_aiter_compare.py"
        shutil.copy2(REPO / "runtime/tests/block_fp8_aiter_compare.py", checker)
        certificate = out / "routed-repeat.json"
        lines += [shlex.join(["sudo", "-n", "docker", "run", "--rm", "--network", "none",
            "-e", "OMP_NUM_THREADS=8", "-e", "MKL_NUM_THREADS=8", "-v", f"{out}:{out}",
            "--entrypoint", "python3", VLLM_REFERENCE_IMAGE, str(checker), str(out),
            "--check-routed-ab", "--reference-json", str(reference_dir / reference.name),
            "--tp", str(arms["ctl"]["cell"]["n_gpu"]), "--output", str(certificate)])]
        score_command += ["--routed-repeat-audit", str(certificate)]
        audit_record = dict(routed_reference_sha256=sha(reference_dir / reference.name),
                            routed_checker_sha256=sha(checker), routed_checker_image=VLLM_REFERENCE_IMAGE)
    if a.require_bitwise:
        score_command.append("--require-bitwise")
    lines += [shlex.join(score_command)]
    wrapper.write_text("\n".join(lines) + "\n")
    command = [sys.executable, str(REPO / "scripts/bench/gpuq.py"), "--vendor", "amd", "--root", a.queue,
               "submit", arms["ctl"]["cell"]["name"] + "-ab", str(arms["ctl"]["cell"]["n_gpu"]),
               "bash", str(REPO / "scripts/bench/quietx.sh"), str(Path(a.quiet_lock).resolve()),
               "bash", str(wrapper)]
    submitted = subprocess.run(command, check=True, capture_output=True, text=True)
    record = dict(scope="single-block-four-arm; not serving qualification", note=a.note,
                  require_bitwise=a.require_bitwise,
                  arms={name: sha(out / name / "run-record.json") for name in arms},
                  scorer_sha256=sha(scorer), job=submitted.stdout.strip(), queue=a.queue,
                  quiet_lock=str(Path(a.quiet_lock).resolve()), **audit_record)
    (out / "run-record.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"queued {record['job']}; results: {out}")


def cmd_nv_block_ab(a: argparse.Namespace) -> None:
    import nv_block_ab

    env = dict(kv.split("=", 1) for kv in (a.env or []))
    out = nv_block_ab.prepare(a.control, a.treatment, a.block_run, a.plowrt, a.out, a.verb, a.args, env, a.note)
    score = [sys.executable, str(REPO / "scripts/campaign/nv_block_ab.py"), "score", str(out)]
    for flag, value in (("--ceilings", a.ceilings), ("--router-table", a.router_table)):
        if value:
            score += [flag, str(Path(value).resolve())]
    with open(out / "run.sh", "a") as f:
        f.write(shlex.join(score) + "\n")
    record = json.loads((out / "record.json").read_text())
    record.update(scorer_sha256=sha(REPO / "scripts/campaign/nv_block_ab.py"), score_command=score)
    if a.dry_run:
        (out / "record.json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"wrote {out / 'run.sh'} (not submitted)")
        return
    command = [sys.executable, str(REPO / "scripts/bench/gpuq.py"), "--root", a.queue or QUEUE, "submit",
               "nv-block-ab", "1", "bash", str(REPO / "scripts/bench/quietx.sh"),
               str(Path(a.quiet_lock).resolve()), "bash", str(out / "run.sh")]
    submitted = subprocess.run(command, check=True, capture_output=True, text=True)
    record.update(job=submitted.stdout.strip(), queue=a.queue)
    (out / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"queued {record['job']}; results: {out}/comparison.md")


def git(*args: str, raw: bool = False) -> str:
    output = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout
    return output if raw else output.strip()


def cmd_serve_bench(a: argparse.Namespace) -> None:
    from client_latency import export_identity

    r = load(a.recipe)
    cell, bench = r["cell"], r["bench"]
    if cell.get("arch", "").startswith("tpu"):
        return tpu_serve_bench(a, r)
    if getattr(a, "bucket_metrics", False):
        die("--bucket-metrics requires a TPU ASR serving recipe")
    if not a.objects or not a.assets:
        die("serve-bench needs --assets and --objects")
    raw = Path(cell["hf_dir"]).resolve()
    index = json.loads((raw / "model.safetensors.index.json").read_text())
    missing = [name for name in set(index["weight_map"].values()) if not (raw / name).is_file()]
    if missing:
        die(f"full checkpoint incomplete: {len(missing)} missing shards")
    assets = Path(a.assets).resolve()
    objects = Path(a.objects).resolve()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copytree(assets, out / "assets", symlinks=True)
    shutil.copytree(objects, out / "objects")
    shutil.copy2(a.plowrt, out / "plowrt")
    for name in ("plowbench.sh", "vllm029-client.sh"):
        shutil.copy2(REPO / "scripts/bench" / name, out / name)
    shutil.copy2(REPO / "scripts/campaign/client_latency.py", out / "client_latency.py")
    quality_lens = getattr(a, "quality_lens", None)
    if quality_lens:
        if any(int(n) < 1 or int(n) + 32 > cell["max_ctx"] for n in quality_lens.split(",")):
            die("quality context plus output exceeds the compiled capacity")
        shutil.copy2(REPO / "scripts/glm53_needle_probe.py", out / "needle_probe.py")
    env = {str(k): str(v) for k, v in r.get("serve", {}).get("env", {}).items()}
    env.update(dict(item.split("=", 1) for item in (a.env or [])))
    env.update(PB_VLLM=str(out / "vllm029-client.sh"), PB_TOKENIZER=str(raw),
               PB_SEED=str(bench.get("seed", 8193)), HSA_DISABLE_COREDUMP_ON_EXCEPTION="1")
    doctor_env = dict(os.environ, **env, PB_VLLM_ROCM_LIB=os.environ["ROCM_PATH"] + "/lib")
    rc = run([str(REPO / "scripts/bench/plowbench-doctor.sh"), str(out / "assets"),
              str(out / "objects"), str(out / "plowrt"), cell["arch"]], doctor_env, out / "doctor.log")
    if rc not in (0, 2):
        die(f"preflight failed: {out / 'doctor.log'}")
    in_lens = [int(n) for n in (a.in_lens or bench["in_lens"]).split()]
    concs = [int(n) for n in (a.concs or bench["concs"]).split()]
    prompts = a.nprompt or bench.get("nprompt", 128)
    output_len = bench.get("outlen", 128)
    if not in_lens or not concs or min(*in_lens, *concs, prompts, output_len) < 1:
        die("benchmark dimensions must be positive")
    if prompts < max(concs):
        die("prompt count must reach every requested concurrency")
    if max(in_lens) + output_len > cell["max_ctx"]:
        die("input plus output exceeds the compiled context capacity")
    image = VLLM_REFERENCE_IMAGE
    reference_env = {str(k): str(v) for k, v in r.get("reference", {}).get("env", {}).items()}
    reference_env_args = [arg for key, value in sorted(reference_env.items()) for arg in ("-e", f"{key}={value}")]
    lines = ["#!/usr/bin/env bash", "set -euo pipefail",
             "source " + shlex.quote(str(out / "plowbench.sh")), "pb_require_nix", "pb_hazard_env"]
    lines += [f"export {key}={shlex.quote(value)}" for key, value in sorted(env.items())]
    lines += ["PB_SERVER_PORT=$(pb_free_port)",
              "PB_SERVER_LOG=" + shlex.quote(str(out / "server.log"))]
    if a.server == "plow":
        lines += ["trap pb_serve_stop EXIT",
                  "pb_serve_start " + shlex.join([str(out / "plowrt"), str(out / "assets"),
                                                  str(out / "objects")]) +
                  ' "$PB_SERVER_PORT" "$PB_SERVER_LOG" 86400']
    else:
        cidfile = out / "container.id"
        lines += ["cidfile=" + shlex.quote(str(cidfile)),
                  'cleanup() { if test -s "$cidfile"; then sudo -n docker stop --time 30 "$(<"$cidfile")" >/dev/null 2>&1 || true; fi; if test -n "${PB_SERVER_PID:-}"; then wait "$PB_SERVER_PID" 2>/dev/null || true; fi; }',
                  "trap cleanup EXIT",
                  "visibility=()",
                  'if test -n "${ROCR_VISIBLE_DEVICES:-}"; then visibility+=(-e "ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES"); fi',
                  'if test -n "${HIP_VISIBLE_DEVICES:-}"; then visibility+=(-e "HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES"); fi',
                  "sudo -n docker run --rm --network host --ipc host --device /dev/kfd --device /dev/dri "
                  '--cidfile "$cidfile" "${visibility[@]}" '
                  "-e HF_HUB_OFFLINE=1 -e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 "
                  "-v /opt/models:/opt/models:ro --entrypoint vllm " + shlex.join([
                      *reference_env_args, image, "serve", str(raw), "--host", "127.0.0.1",
                      "--served-model-name", bench.get("model_id", "glm-5.3"),
                      "--tensor-parallel-size", str(cell["n_gpu"]), "--max-model-len", str(cell["max_ctx"]),
                      "--max-num-seqs", str(max(concs)), "--gpu-memory-utilization", "0.95",
                      "--no-enable-prefix-caching", "--trust-remote-code",
                      *r.get("reference", {}).get("args", []),
                  ]) + ' --port "$PB_SERVER_PORT" > "$PB_SERVER_LOG" 2>&1 &',
                  "PB_SERVER_PID=$!"]
    smoke_code = "import json,sys; print(json.dumps(dict(model=sys.argv[1], prompt='What is the capital of France? Answer:', max_tokens=64, temperature=0)))"
    lines += [f"pb_serve_wait {bench.get('ready_s', 1800)}", "model=$(pb_model_id)",
              "smoke_payload=$(python3 -c " + shlex.quote(smoke_code) + ' "$model")',
              'curl -fsS --max-time 600 "http://127.0.0.1:$PB_SERVER_PORT/v1/completions" '
              '-H "Content-Type: application/json" --data "$smoke_payload" > ' + shlex.quote(str(out / "smoke.json")),
              "python3 -c " + shlex.quote("import json,sys; d=json.load(open(sys.argv[1])); assert 'paris' in d['choices'][0]['text'].lower(), d; print('coherence smoke passed; not a full numerics gate')") + " " + shlex.quote(str(out / "smoke.json"))]
    if quality_lens:
        lines += ["python3 " + shlex.quote(str(out / "needle_probe.py")) +
                  ' --url "http://127.0.0.1:$PB_SERVER_PORT" ' + shlex.join([
                      "--arm", a.server, "--out", str(out / "needle.json"),
                      "--lens", quality_lens, "--exact-lengths",
                  ])]
    for context in in_lens:
        for concurrency in concs:
            tag = f"in{context}_c{concurrency}"
            lines += ["pb_bench " + shlex.join([str(out / "client"), tag]) + ' "$model" ' + shlex.join([
                str(concurrency), str(prompts), str(context), str(output_len),
                "--backend", "openai", "--endpoint", "/v1/completions", "--num-warmups",
                str(bench.get("warmups", 2)), "--temperature", "0", "--percentile-metrics", "ttft,tpot,itl,e2el",
                *(["--plow-exact-latencies"] if bench.get("exact_request_latencies") is True else []),
            ]), "result=$(pb_result " + shlex.join([str(out / "client"), tag]) + ")",
                f'pb_validate_result "$result" {prompts} {output_len}']
    wrapper = out / "run.sh"
    wrapper.write_text("\n".join(lines) + "\n")
    subprocess.run(["bash", "-n", str(wrapper)], check=True)
    record = dict(server=a.server, recipe_sha256=sha(Path(a.recipe)), cell=cell,
                  exact_request_latencies=bench.get("exact_request_latencies") is True,
                  expected_client_identity=export_identity() if bench.get("exact_request_latencies") is True else None,
                  client_exporter_sha256=sha(out / "client_latency.py"),
                  image=image, env=env, reference_env=reference_env, contexts=in_lens, concurrencies=concs, prompts=prompts,
                  output_len=output_len, raw_index_sha256=sha(raw / "model.safetensors.index.json"),
                  runtime_sha256=sha(out / "plowrt"), packet_sha256=sha(out / "assets/model.pkt"),
                  objects={str(p.relative_to(out / "objects")): sha(p)
                           for p in sorted((out / "objects").rglob("*")) if p.is_file()},
                  status="prepared", numerics_qualified=False, precision_qualified=False,
                  comparison_scope="diagnostic; per-operation dtype parity and numerics not qualified")
    manifest = out / "assets/build.json"
    if manifest.is_file():
        record["plow_declared_precision"] = json.loads(manifest.read_text()).get("precision")
    if quality_lens:
        record.update(quality_lens=quality_lens, quality_probe_sha256=sha(out / "needle_probe.py"))
    if not a.dry_run:
        submitted = subprocess.run([sys.executable, str(REPO / "scripts/bench/gpuq.py"), "--root", a.queue or QUEUE,
                                    "submit", cell["name"] + "-" + a.server, str(cell["n_gpu"]),
                                    "bash", str(wrapper)], check=True, capture_output=True, text=True)
        record.update(status="queued", job=submitted.stdout.strip())
    (out / "run-record.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{record['status']}: {out}")


def run(cmd: list[str], env: dict, log: Path) -> int:
    print("  $", " ".join(shlex.quote(c) for c in cmd), file=sys.stderr)
    with open(log, "ab") as f:
        f.write(("$ " + " ".join(cmd) + "\n").encode())
        f.flush()
        return subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=REPO).returncode


def queued(label: str, ngpu: int, cmd: list[str], log: Path, queue: str | None) -> int:
    """Run `cmd` as a gpuq job, wait for it, append its log to `log`. The runner strips PLOW_* and
    keeps its own first submitter's env, so `cmd` must export every knob it needs."""
    root = Path(queue or QUEUE).resolve()
    submit = subprocess.run([sys.executable, str(GPUQ), "--root", str(root), "submit", label, str(ngpu), *cmd],
                            capture_output=True, text=True, cwd=REPO)
    if submit.returncode:
        die(f"gpuq submit failed: {submit.stderr.strip()}")
    job = submit.stdout.strip()
    print(f"  queued {job} ({label}) in {root}", file=sys.stderr)
    state = root / f"{job}.json"
    while (rec := json.loads(state.read_text()))["state"] in ("queued", "running"):
        time.sleep(5)
    with open(log, "ab") as f:
        f.write(f"$ gpuq {job}: {shlex.join(cmd)}\n".encode())
        log_file = root / f"{job}.log"
        f.write(log_file.read_bytes() if log_file.is_file() else f"gpuq {job} {rec['state']}\n".encode())
    return rec.get("rc", 1)  # withdrawn: never ran


def nix(cmd: list[str]) -> list[str]:
    # A box without nix may run the recipe in an equivalent hand-built shell, but only when asked
    # explicitly (PLOW_CAMPAIGN_NO_NIX=1); build-record.json records which one ran.
    if os.environ.get("PLOW_CAMPAIGN_NO_NIX") == "1":
        return cmd
    return ["nix", "develop", "--command", *cmd]


def expand(value: str, out: Path, lenient: bool = False) -> str:
    """Recipe placeholders: `{out}` (the build dir), `{repo}`, `{env:VAR}`, `{hf:org/name}` (the
    snapshot of a Hugging Face repo in $HF_HUB_CACHE / $HF_HOME/hub), `{hf:org/name@rev}` (that
    exact snapshot). `lenient` leaves an unset `{env:}` or absent `{hf:}` unexpanded."""
    def hf(ref: str) -> str:
        repo, _, rev = ref.partition("@")
        hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
        snaps = sorted(Path(hub, "models--" + repo.replace("/", "--"), "snapshots").glob(rev or "*"))
        if not snaps:
            if lenient:
                return "{hf:" + ref + "}"
            want = f"{repo} revision {rev}" if rev else repo
            die(f"hf:{want} is not in {hub}; download it first "
                f"(huggingface-cli download {repo}{' --revision ' + rev if rev else ''})")
        return str(snaps[-1])
    def sub(m: "re.Match") -> str:
        key = m.group(1)
        if key == "out":
            return str(out)
        if key == "repo":
            return str(REPO)
        if key.startswith("env:"):
            v = os.environ.get(key[4:])
            if v is None:
                if lenient:
                    return m.group(0)
                die(f"recipe needs ${key[4:]}")
            return v
        if key.startswith("hf:"):
            return hf(key[3:])
        die(f"unknown recipe placeholder {{{key}}}")
    return re.sub(r"\{([a-z]+(?::[^}]+)?)\}", sub, str(value))


def env_with(base: dict, extra: dict) -> dict:
    e = dict(base)
    e.update({k: str(v) for k, v in extra.items()})
    return e


def merge_object_env(recipe: dict, caller: dict) -> dict:
    """The recipe's [objects.env] under the caller's --object-env: a *_FLAGS value (NVCC_APPEND_FLAGS)
    appends to the recipe's, so its defines survive a toolchain flag; any other key is replaced."""
    e = {k: str(v) for k, v in recipe.items()}
    for k, v in caller.items():
        e[k] = f"{e[k]} {v}" if k.endswith("_FLAGS") and e.get(k) else v
    return e


# ---------------------------------------------------------------- build
def runtime_knobs() -> set[str]:
    """The env names plowrt's knob registry accepts as runtime knobs (`knob_spec::is_runtime_env`)."""
    src = (Path(__file__).resolve().parents[2] / "crates/plowrt/src/knob_spec.rs").read_text()
    return {m.group(1) for line in src.splitlines() if "REMOVED" not in line
            for m in [re.search(r'Some\("(PLOW_[A-Z0-9_]+)"\)', line)] if m}


# Not the cache pin [serve.env] holds for ladder parity with vLLM, and not the paths a
# self-contained bundle resolves itself.
SERVE_DEFAULTS_EXCLUDED = ("PLOW_PREFIX_CACHE", "PLOW_PF_SEG_DIR", "PLOW_LT_ALGOS", "PLOW_LT_ALGOS_WRITE")


def packet_serve_defaults(r: dict, out: Path) -> tuple[dict[str, str], list[str]]:
    """The qualified [serve.env] that rides in the packet's serve.json, so `plowrt serve --assets`
    alone serves it: registered plowrt runtime knobs only (plowrt refuses others at load), and no
    host paths or commas, which would tie the frozen packet to one machine or break the list."""
    known = runtime_knobs()
    keep, skipped = {}, []
    for k, v in {**r.get("serve", {}).get("env", {}), **spec_env.serve_env(r)}.items():
        v = expand(str(v), out, lenient=True)
        if k in SERVE_DEFAULTS_EXCLUDED:
            continue
        if k in known and "/" not in v and "," not in v:
            keep[k] = v
        else:
            skipped.append(k)
    return keep, skipped


def build_rung_env(r: dict, environ, overrides: dict, cli: list[str] | None) -> str:
    """The one `PLOW_EMIT_RUNG_ENV` both emits get: the recipe's [emit.rung_env] with `--rung-env`
    entries replacing the same (phase, rows, knob). Any other way in would win silently over it."""
    for where, env in (("the environment", environ), ("--env", overrides)):
        if rung_env.ENV in env:
            die(f"{rung_env.ENV} set in {where}: state rung overrides as [emit.rung_env] or --rung-env")
    if errs := rung_env.recipe_source_errors(r):
        die("; ".join(errs))
    try:
        over = rung_env.merge(rung_env.from_recipe(r), rung_env.parse(";".join(cli or [])))
    except rung_env.RungEnvError as e:
        die(str(e))
    errs = rung_env.check(over)
    if errs:
        die("rung overrides refused:\n  " + "\n  ".join(errs))
    return rung_env.render(over)


def cmd_build(a: argparse.Namespace) -> None:
    recipe_bytes = Path(a.recipe).read_bytes()
    r = tomllib.loads(recipe_bytes.decode("utf-8"))
    for key in ("cell", "emit", "bench"):
        if key not in r:
            die(f"{a.recipe}: missing [{key}]")
    if errs := spec_env.errors(r):
        die("; ".join(errs))
    cell, emit = r["cell"], dict(r["emit"])
    block = getattr(a, "block", None)
    decoder_rows = getattr(a, "decoder_rows", None)
    audio_rows = getattr(a, "audio_rows", None)
    decode_slots = getattr(a, "decode_slots", None)
    if decode_slots is not None and (decoder_rows != 1 or decode_slots < 1):
        die("--decode-slots requires --decoder-rows 1 and a positive slot count")
    if decoder_rows is not None and (emit.get("emit") != "tpu-asr" or not block or decoder_rows < 1):
        die("--decoder-rows requires a TPU ASR --block and a positive row count")
    if audio_rows is not None and (decoder_rows is None or audio_rows < 0):
        die("--audio-rows requires --decoder-rows and a nonnegative audio length")
    # A block packet has no token entry or lm_head, so it carries no speculative drafter.
    emit["env"] = {**({} if block else spec_env.emit_env(r)), **emit.get("env", {})}
    if getattr(a, "hf_dir", None):
        cell["hf_dir"] = a.hf_dir
    out = Path(a.out).resolve()
    if out.exists() and any(out.iterdir()):
        die(f"{out} exists and is not empty; a build is reproducible only into a fresh dir")
    out.mkdir(parents=True, exist_ok=True)
    (out / "recipe.toml").write_bytes(recipe_bytes)
    def source_state(name):
        diff = out / f"source-{name}.diff"
        diff.write_text(git("diff", "--binary", "HEAD", raw=True))
        return {"commit": git("rev-parse", "HEAD"),
                "status": git("status", "--porcelain"), "tracked_diff_sha256": sha(diff)}
    source_start = source_state("start")
    lock = REPO / "flake.lock"
    if lock.is_file():
        shutil.copy2(lock, out / "flake.lock")
    log = out / "build.log"
    cell["hf_dir"] = expand(cell["hf_dir"], out)
    emit = dict(emit, env={k: expand(v, out) for k, v in emit.get("env", {}).items()},
                args=[expand(x, out) for x in emit.get("args", [])])
    # Prep steps (checkpoint reshaping, codec exports) run before the emit, in order.
    for step in r.get("prep", []):
        print(f"== prep {step['name']}", file=sys.stderr)
        py = expand(step.get("python", "{env:PYREF}" if os.environ.get("PYREF") else "python3"), out)
        cmd = [py, str(REPO / step["script"]), *[expand(x, out) if x != "{checkpoint}" else cell["hf_dir"] for x in step.get("args", [])]]
        penv = env_with(os.environ, {k: expand(v, out) for k, v in step.get("env", {}).items()})
        if run(cmd, penv, log):
            die(f"prep {step['name']} failed; see build.log")
    plowc = Path(os.environ.get("CARGO_TARGET_DIR", REPO / "target")) / "release" / "plowc"
    if not plowc.exists():
        die("target/release/plowc missing: nix develop -c cargo build -p plowc --release")
    if stale := newer_source(plowc):
        die(f"target/release/plowc is older than {stale}: nix develop -c cargo build -p plowc --release")
    compiler_start = sha(plowc)

    if emit.get("emit") == "tpu-stablehlo":
        if block:
            die("a fixed-shape StableHLO recipe builds complete programs")
        objects = {}
        for name in emit["programs"]:
            directory = out / "assets" / name
            lib = tpu_doctor(a, directory, "build")
            tpu_job(a, name, [str(plowc), "tpu-build", "--lib", lib, "--dir", str(directory)], log)
            objects[name] = sha(directory / "objects.json")
        (out / "build-record.json").write_text(json.dumps(dict(
            recipe_sha256=sha(out / "recipe.toml"), compiler_sha256=compiler_start,
            source=source_start, objects_sha256=objects), indent=2))
        return

    if emit.get("emit") == "tpu-emit":
        if block:
            die("TPU LLM recipe builds complete object sets")
        assets = out / "assets"
        assets.mkdir()
        lib = tpu_doctor(a, assets, "build")
        args = [
            "tpu-emit",
            "--slots", str(emit.get("slots", "auto")),
            "--ctx", str(cell["max_ctx"]),
            "--prefill", ",".join(map(str, emit["prefill"])),
            "--decode", ",".join(map(str, emit.get("decode", [1]))),
        ]
        if emit.get("attend"):
            args += ["--attend", ",".join(map(str, emit["attend"]))]
        if emit.get("mix"):
            args += ["--mix", ",".join(map(str, emit["mix"]))]
        if emit.get("logits", False):
            args.append("--logits")
        if cell.get("target"):
            args += ["--target", str(cell["target"])]
        python = os.environ.get("PYREF") or "python3"
        args += ["--harvest", python]
        checkpoint = expand(emit["checkpoint"], out) if "checkpoint" in emit else cell["hf_dir"]
        if run([str(plowc), "--hf-dir", checkpoint, *args, "--out", str(assets)], os.environ, log):
            die("plowc tpu-emit failed; see build.log")
        tpu_job(a, cell["name"], [str(plowc), "tpu-build", "--lib", lib, "--dir", str(assets)], log)
        (out / "build-record.json").write_text(json.dumps(dict(
            recipe=str(a.recipe), recipe_sha256=sha(Path(a.recipe)),
            compiler_sha256=compiler_start, source=source_start,
            objects_sha256=sha(assets / "objects.json"), emit_args=args,
            checkpoint=checkpoint), indent=2))
        return

    if emit.get("emit") == "tpu-asr":
        assets = out / "assets"
        assets.mkdir()
        lib = tpu_doctor(a, assets, "build")
        if block:
            if not str(block).isdigit():
                die("TPU ASR block must name a single layer")
            args = ["tpu-asr-block", "--layer", str(block), "--rows", str(decoder_rows or emit["encoder_rows"])]
            if decoder_rows is not None:
                args += ["--decoder-ctx", str(cell["max_ctx"])]
                if decode_slots is not None:
                    args += ["--decode-slots", str(decode_slots)]
                if audio_rows is not None:
                    args += ["--audio-rows", str(audio_rows)]
        else:
            args = ["tpu-asr-emit", "--frames", str(emit["frames"]), "--ctx", str(cell["max_ctx"]),
                    "--rows", ",".join(map(str, emit["rows"]))]
            if emit.get("decode_slots", 1) > 1:
                args += ["--decode-slots", str(emit["decode_slots"])]
            if emit.get("decode_rungs"):
                args += ["--decode-rungs", ",".join(map(str, emit["decode_rungs"]))]
            if "greedy_steps" in emit:
                args += ["--greedy-steps", str(emit["greedy_steps"])]
            if emit.get("greedy_early_stop", False):
                args.append("--greedy-early-stop")
            if emit.get("encoder_rungs"):
                args += ["--encoder-rungs", ",".join(map(str, emit["encoder_rungs"]))]
        if emit.get("cards") and (not block or (decoder_rows == 1 and (decode_slots or 1) == 1)):
            requests = out / "requests.json"
            requests.write_text(json.dumps(emit["cards"]))
            cards = out / "cards"
            python = os.environ.get("PYREF") or "python3"
            cmd = [python, str(REPO / "scripts/gen_kernels/tpu/harvest.py"), str(requests), str(cards)]
            if run(cmd, dict(os.environ, JAX_PLATFORMS="cpu"), log):
                die("TPU card harvest failed; see build.log")
            args += ["--catalog", str(cards)]
        checkpoint = expand(emit["checkpoint"], out) if "checkpoint" in emit else cell["hf_dir"]
        if run([str(plowc), "--hf-dir", checkpoint, *args, "--out", str(assets)], os.environ, log):
            die("plowc tpu-asr-emit failed; see build.log")
        tpu_job(a, cell["name"], [str(plowc), "tpu-build", "--lib", lib, "--dir", str(assets)], log)
        (out / "build-record.json").write_text(json.dumps(dict(recipe=str(a.recipe),
            recipe_sha256=sha(Path(a.recipe)), compiler_sha256=compiler_start, source=source_start,
            objects_sha256=sha(assets / "objects.json"), emit_args=args, block=block, checkpoint=checkpoint), indent=2))
        return

    base_args = [
        str(plowc),
        "--hf-dir", cell["hf_dir"],
        "--gpu", cell["gpu"], "--arch", cell["arch"], "--n-cu", str(cell["n_cu"]),
        "--emit", emit.get("emit", "devblob+cubin"),
        *emit.get("args", []),
    ]
    if "max_ctx" in cell and cell["max_ctx"]:
        base_args.extend(["--max-ctx", str(cell["max_ctx"])])
    # plowc qualifies what it emits; a production recipe's emit fails on any Lean gap.
    production = Path(a.recipe).resolve().is_relative_to((REPO / "recipes" / "infervisor").resolve())
    base_args.extend(["--lean-qualify", "strict" if production and not block else "report"])
    if block:
        # A single-block packet with the recipe's own emit env, objects and routes.
        base_args.extend(["--block", block])
    common = env_with(os.environ, emit.get("env", {}))
    serve_defaults, skipped = packet_serve_defaults(r, out)
    if skipped:
        print(f"campaign: [serve.env] kept out of serve.json: {', '.join(skipped)}")
    if serve_defaults and "PLOW_EMIT_SERVE_DEFAULTS" not in common:
        common["PLOW_EMIT_SERVE_DEFAULTS"] = ",".join(f"{k}={v}" for k, v in sorted(serve_defaults.items()))
    # The one emit-side variable of an A/B, named on the command line so build-record carries it.
    overrides = dict(kv.split("=", 1) for kv in (a.env or []))
    object_overrides = dict(kv.split("=", 1) for kv in (getattr(a, "object_env", None) or []))
    common.update(overrides)

    roles = r.get("emit_roles")
    rungs = build_rung_env(r, os.environ, overrides, getattr(a, "rung_env", None))
    if rungs:
        common[rung_env.ENV] = rungs
    objects = r.get("objects")
    object_env = merge_object_env((objects or {}).get("env", {}), object_overrides)
    if roles:
        # Role objects are looked up in the emit --out dir, so: base emit -> objects -> role emit.
        base_dir = out / "base"
        base_dir.mkdir()
        print("== base emit", file=sys.stderr)
        if run(nix([*base_args, "--out", str(base_dir)]), common, log):
            die("base emit failed; see build.log")
        obj_dir = out / "objects"
        if objects:
            print("== objects", file=sys.stderr)
            oenv = env_with(os.environ, object_env)
            oenv["PLOW_CUBIN_CONFIG"] = str(base_dir / "plow_config.h")
            if run(["bash", "-x", str(REPO / objects["script"]), str(base_dir), str(obj_dir)], oenv, log):
                die("object build failed; see build.log")
        assets = out / "assets"
        assets.mkdir()
        for f in objects.get("role_files", []) if objects else []:
            (assets / f).write_bytes((obj_dir / f).read_bytes())
        print("== role emit", file=sys.stderr)
        # CLI overrides win over the recipe's role env too, so an A/B can switch a role off.
        if run(nix([*base_args, "--out", str(assets)]), env_with(env_with(common, roles.get("env", {})), overrides), log):
            die("role emit failed; see build.log")
        # A role emit that moves the packet hash (the 12B W8A8 GLU role does) leaves the segment
        # objects specialised for the BASE packet, and plowrt refuses them ("packet/interpreter
        # MISMATCH"). Rebuild them against the final config; the base set stays for the record.
        final_cfg = assets / "plow_config.h"
        if objects and final_cfg.read_bytes() != (base_dir / "plow_config.h").read_bytes():
            print("== objects (final packet config differs from base: rebuilding)", file=sys.stderr)
            obj_dir.rename(out / "objects-base")
            oenv = env_with(os.environ, object_env)
            oenv["PLOW_CUBIN_CONFIG"] = str(final_cfg)
            if run(["bash", "-x", str(REPO / objects["script"]), str(assets), str(obj_dir)], oenv, log):
                die("final object build failed; see build.log")
        # The role emit rebuilds its own cmake cubins (e.g. *_pfpackedseg); the recipe's object wins.
        for f in objects.get("role_files", []) if objects else []:
            (assets / f).write_bytes((obj_dir / f).read_bytes())
        # The segment objects plowrt classes prefill against travel inside the bundle; plowrt
        # takes `<assets>/objects` as PLOW_PF_SEG_DIR when nothing else is set.
        if objects and obj_dir.is_dir():
            shutil.copytree(obj_dir, assets / "objects")
    else:
        assets = out / "assets"
        print("== emit", file=sys.stderr)
        if run(nix([*base_args, "--out", str(assets)]), common, log):
            die("emit failed; see build.log")
        if objects and cell["arch"].startswith("gfx"):
            print("== AMD objects", file=sys.stderr)
            oenv = env_with(os.environ, object_env)
            oenv["PLOW_HSACO_CONFIG"] = str(assets / "plow_config.h")
            if run(nix(["bash", str(REPO / objects["script"]), str(out / "objects")]), oenv, log):
                die("object build failed; see build.log")

    # Stage packets a bundle carries beside its LM (Breeze's text encoder): each its own emit into
    # assets/<name>, from its own checkpoint and env (the LM emit's env does not apply).
    sub_env = {}
    for sub in r.get("sub_emit", []):
        print(f"== sub emit {sub['name']}", file=sys.stderr)
        sargs = [
            str(plowc),
            "--hf-dir", expand(sub["hf_dir"], out),
            "--gpu", cell["gpu"], "--arch", cell["arch"], "--n-cu", str(cell["n_cu"]),
            "--emit", sub.get("emit", "devblob+cubin"),
            *[expand(x, out) for x in sub.get("args", [])],
        ]
        if sub.get("max_ctx"):
            sargs.extend(["--max-ctx", str(sub["max_ctx"])])
        sargs.extend(["--lean-qualify", "strict" if production else "report"])
        sub_env[sub["name"]] = {k: expand(v, out) for k, v in sub.get("env", {}).items()}
        if run(nix([*sargs, "--out", str(assets / sub["name"])]), env_with(os.environ, sub_env[sub["name"]]), log):
            die(f"sub emit {sub['name']} failed; see build.log")

    ck = cell.get("checkpoint_dir")
    if ck:
        # A composed checkpoint (BF16 shards + fp8/ twins) replaces the emit's snapshot link.
        link = assets / "checkpoint"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(ck)

    source_end = source_state("end")
    compiler_end = sha(plowc)
    rec = {
        "recipe": str(Path(a.recipe).resolve()),
        "recipe_sha256": sha(out / "recipe.toml"),
        "recipe_snapshot": "recipe.toml",
        "compiler_sha256": compiler_start,
        "build_provenance": {
            "source_start": source_start, "source_end": source_end,
            "source_state_changed": source_start != source_end,
            "compiler_end_sha256": compiler_end,
            "compiler_changed": compiler_start != compiler_end,
        },
        "compilation": {
            "log": "build.log",
            "log_sha256": sha(log) if log.exists() else None,
            "flake_lock_sha256": sha(out / "flake.lock") if (out / "flake.lock").exists() else None,
            "toolchain_env": {k: os.environ[k] for k in
                              ("PLOW_NVCC", "PLOW_NVCC_PATH", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")
                              if k in os.environ},
            "emit_env": {**emit.get("env", {}), **overrides},
            "serve_defaults": common.get("PLOW_EMIT_SERVE_DEFAULTS"),
            "role_env": {**(roles or {}).get("env", {}), **overrides},
            "object_env": object_env,
            "rung_env": rungs or None,
            "sub_emit_env": sub_env or None,
        },
        "cell": cell,
        "block": block,
        "overrides": overrides,
        "rung_overrides": list(getattr(a, "rung_env", None) or []),
        "object_overrides": object_overrides,
        "commit": source_start["commit"],
        "dirty": bool(source_start["status"]),
        "nix": os.environ.get("PLOW_CAMPAIGN_NO_NIX") != "1",
        "prep": [s.get("name") for s in r.get("prep", [])],
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hashes": {p.name: sha(p) for p in sorted(assets.glob("*")) if p.is_file() and (p.suffix in (".pkt", ".cubin", ".elf", ".co", ".json", ".h") or p.name == "cublaslt_algos.jsonl")},
        "objects": {p.name: sha(p) for p in sorted((out / "objects").glob("*")) if p.is_file() and p.suffix in (".cubin", ".elf", ".co", ".so")} if (out / "objects").exists() else {},
    }
    nvidia = cell["arch"].startswith("sm_")
    rec["cublaslt"] = lt_record(r, assets) if nvidia else None
    (out / "build-record.json").write_text(json.dumps(rec, indent=1))
    print(f"built {assets}\nrecord {out / 'build-record.json'}", file=sys.stderr)
    if block:
        # A block packet is not a serving bundle: no Lean bundle qualification, no serve probe.
        return
    lean_qualify(assets, out / "lean-qualification.json", strict=False)
    if not nvidia:
        return
    # plowc packetized the tune store's rows for the bundle's cuBLASLt shapes. With the GPU on
    # this box, probe the shapes no row serves (leased) and record the final table.
    missing = rec["cublaslt"]["missing"]
    if not a.no_probe and missing and gpu_matches(cell.get("gpu", "")):
        print(f"probe: {len(missing)} cuBLASLt shape(s) without a tune-store row", file=sys.stderr)
        a.assets = str(assets)
        a.force = False
        a.label = None
        cmd_probe(a)
    elif rec["cublaslt"]["shapes"] and not missing:
        print(f"probe: all {rec['cublaslt']['shapes']} cuBLASLt shape(s) served by the packetized table", file=sys.stderr)


def lt_rung_algos(r: dict) -> bool:
    """`PLOW_LT_RUNG_ALGOS` as the recipe serves it: every decode rung selects its own algorithms."""
    value = str(r.get("serve", {}).get("env", {}).get("PLOW_LT_RUNG_ALGOS", "false"))
    return value.strip().lower() in ("1", "true", "yes", "on")


def lt_missing(assets: Path, rung_algos: bool) -> tuple[list[dict], int]:
    """The bundle's BF16 cuBLASLt projection shapes (`build.json` `cublaslt.shapes`) that no row
    of its `cublaslt_algos.jsonl` serves, and how many shapes plowrt plans. A row serves
    `(m, n_i, k)` for each instruction N in its `ns` (default `[n]`). Narrower decode rungs pin the
    widest rung's algorithms unless `rung_algos`, so only the widest rung's shapes count then, and
    only a row timed across every routed rung (`rows`) serves them; otherwise a row's `rows` is empty."""
    build = assets / "build.json"
    shapes = json.loads(build.read_text()).get("cublaslt", {}).get("shapes", []) if build.is_file() else []
    shapes = [x for x in shapes if x["dtype"] == "bf16"]
    decode = sorted({x["rows"] for x in shapes if x["phase"] == "decode"})
    rungs = () if rung_algos or len(decode) < 2 else tuple(decode)
    if decode and not rung_algos:
        shapes = [x for x in shapes if x["phase"] != "decode" or x["rows"] == decode[-1]]
    served = set()
    table = assets / "cublaslt_algos.jsonl"
    for row in (json.loads(ln) for ln in (table.read_text().splitlines() if table.is_file() else []) if ln.strip()):
        if row.get("dtype") == "bf16":
            served.update((row["m"], n, row["k"], tuple(row.get("rows", ()))) for n in (row.get("ns") or [row["n"]]))
    want = lambda x: (x["m"], x["n"], x["k"], rungs if x["phase"] == "decode" else ())
    return [x for x in shapes if want(x) not in served], len(shapes)


def lt_record(r: dict, assets: Path) -> dict:
    """`build-record.json` `cublaslt`: the packetized table's sha256 and rows, and the shapes no row serves."""
    missing, shapes = lt_missing(assets, lt_rung_algos(r))
    table = assets / "cublaslt_algos.jsonl"
    rows = [json.loads(ln) for ln in table.read_text().splitlines() if ln.strip()] if table.is_file() else []
    return {
        "shapes": shapes,
        "missing": missing,
        "table_sha256": sha(table) if table.is_file() else None,
        "rows": [{k: x.get(k) for k in ("m", "n", "k", "dtype", "pair", "ns", "rows", "gpu", "commit")} for x in rows],
    }


def store_cell(r: dict) -> str:
    """The tune-store SKU segment, `HardwareFingerprint::tuning_path` style: `H100 SXM5` -> `h100-sxm5`."""
    sku = r.get("target", {}).get("sku")
    if not sku:
        die("recipe has no [target].sku; pass --store-cell")
    return re.sub(r"[^a-z0-9]+", "-", sku.lower()).strip("-")


def lean_qualify(assets: Path, report: Path, strict: bool) -> bool:
    """`plowc qualify` over a bundle's packets (receipts, approved verifier, replay, media
    geometry; docs/bringup/03-lean-verify.md "Qualification"), written to `report`. Recorded,
    not fatal, unless `strict`; a missing plowc or verifier is recorded as not checked."""
    plowc = Path(os.environ.get("CARGO_TARGET_DIR", REPO / "target")) / "release" / "plowc"
    if not plowc.exists():
        report.write_text(json.dumps({"checked": False, "reason": f"{plowc} missing"}, indent=1))
        print(f"lean qualify: not checked ({plowc} missing)", file=sys.stderr)
        return not strict
    p = subprocess.run([str(plowc), "qualify", str(assets), "--format", "json"],
                       capture_output=True, text=True, env=env_with(os.environ, {"RUST_LOG": "warn"}))
    try:
        packets = json.loads(p.stdout)
    except json.JSONDecodeError:
        packets = None
    if packets is None:
        report.write_text(json.dumps({"checked": False, "reason": p.stderr[-2000:]}, indent=1))
        print(f"lean qualify: failed to run: {p.stderr.strip()[-300:]}", file=sys.stderr)
        return not strict
    report.write_text(json.dumps({"checked": True, "packets": packets}, indent=1))
    for e in packets:
        q = e["qualification"]
        verdict = "qualified" if e["qualified"] else "UNQUALIFIED"
        print(f"lean qualify: {Path(e['packet']).name} {verdict} {len(q['satisfied'])}/{len(q['required'])}"
              + "".join(f"\n    gap: {g[:200]}" for g in q["gaps"]), file=sys.stderr)
    ok = all(e["qualified"] for e in packets)
    return ok or not strict


def cmd_qualify(a: argparse.Namespace) -> None:
    assets = Path(a.assets).resolve()
    report = Path(a.out) if a.out else assets.parent / "lean-qualification.json"
    if not lean_qualify(assets, report, strict=a.strict):
        die(f"lean qualification failed; see {report}")


def gpu_matches(recipe_gpu: str) -> bool:
    """Whether nvidia-smi reports a GPU of the recipe's family (first word, e.g. `H100`)."""
    family = recipe_gpu.split()[0].upper() if recipe_gpu else ""
    if not family:
        return False
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return False
    return any(family in ln.upper() for ln in out.splitlines())


# ---------------------------------------------------------------- bench
def gpu_header() -> dict:
    q = "name,uuid,driver_version,clocks.sm,clocks.mem,power.limit,memory.used"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return dict(zip(q.split(","), [x.strip() for x in out.split(",")]))
    except Exception:  # AMD or no SMI: the lease log still records the vendor
        return {}


def cmd_bench(a: argparse.Namespace) -> None:
    r = load(a.recipe)
    cell, bench, serve = r["cell"], dict(r["bench"]), dict(r.get("serve", {}))
    # A profile is a named workload on the same cell: `realtime` owns C1-C4 latency, `throughput`
    # owns C4-C16 output tok/s at long context. Its keys override [bench]; its `serve_env`
    # merges over [serve].env, so the two profiles can differ in multistep, ladder use, etc.
    profile = None
    if a.profile:
        profiles = bench.get("profiles", {})
        if a.profile not in profiles:
            die(f"recipe has no [bench.profiles.{a.profile}]; have {sorted(profiles)}")
        profile = dict(profiles[a.profile])
        serve_env = dict(serve.get("env", {}))
        serve_env.update(profile.pop("serve_env", {}))
        serve["env"] = serve_env
        bench.update(profile)
    assets = Path(a.assets).resolve()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not (assets / "model.pkt").exists():
        die(f"{assets}/model.pkt missing")
    plowrt = Path(serve.get("plowrt", str(REPO / "target" / "release" / "plowrt"))).resolve()
    # A private copy: the shared target/release binary can be rebuilt by another agent mid-run.
    private = private_runtime(plowrt, out)

    env = env_with(os.environ, serve.get("env", {}))
    # The one variable of an A/B, named on the command line so the record carries it.
    overrides = dict(kv.split("=", 1) for kv in (a.env or []))
    env.update(overrides)
    packet_env(r, assets, env)
    lt_table = assets / "cublaslt_algos.jsonl"
    env.update({
        "VLLM_VENV": bench.get("vllm_venv", "/opt/pytorch"),
        "HF_HOME": str(out / "hf-home"),
        "IN_LENS": a.in_lens or bench.get("in_lens", "128 1024 4096"),
        "CONCS": a.concs or bench.get("concs", "1"),
        "NPROMPT": str(getattr(a, "nprompt", None) or bench.get("nprompt", 32)),
        "OUTLEN": str(bench.get("outlen", 128)),
        "BENCH_BACKEND": bench.get("backend", "openai"),
        "BENCH_EXTRA_ARGS": f"--num-warmups {bench.get('warmups', 16)} --seed {bench.get('seed', 42)}",
        "GATE_PROMPT": bench["gate_prompt"],
        "PLOWRT_BIN": str(private),
        "OUTDIR": str(out / "client"),
        "LOG": str(out / "server.log"),
        "SERVE_EXTRA_ARGS": serve.get("extra_args", ""),
        "DATASET_ARGS": getattr(a, "dataset_args", None) or bench.get("dataset_args", ""),
        "PREFIX_PCT": str(a.prefix_pct if getattr(a, "prefix_pct", None) is not None else bench.get("prefix_pct", 0)),
    })
    (out / "hf-home").mkdir(exist_ok=True)
    model_id = bench.get("model_id") or json.loads((assets / "build.json").read_text()).get("slug") or cell["revision"]
    label = a.label or f"{cell['name']}-{Path(a.recipe).stem}" + (f"-{a.profile}" if a.profile else "")
    # The env is exported INSIDE the leased child, not passed through gpulease: gpulease assigns
    # its own `LOG=` and an exported LOG would keep that value, sending the server log into the
    # lease log (which is exactly what happened before this wrapper existed).
    wrapper = out / "run.sh"
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    for k, v in sorted(env.items()):
        if k in os.environ and os.environ[k] == v and k not in overrides and not k.startswith("PLOW_"):
            continue  # inherited, unchanged (gpuq strips PLOW_*)
        lines.append(f"export {k}={shlex.quote(v)}")
    # `--quiet-lock`: the bench holds this file lock exclusively for its whole session, INSIDE the
    # GPU lease (lease first, then lock, everywhere — the other order deadlocks against a run that
    # already holds the GPU). Builds take the same lock shared through scripts/bench/quiets.sh, so
    # no compile overlaps a measurement; quietx.sh gates new builds while this session waits.
    quiet = [str(REPO / "scripts" / "bench" / "quietx.sh"), a.quiet_lock] if getattr(a, "quiet_lock", None) else []
    lines.append("exec " + " ".join(shlex.quote(x) for x in [*quiet,
        str(BENCH), str(assets), str(bench.get("port", 8765)), model_id, expand(bench["tokenizer"], out), str(bench.get("ready_s", 1200))]))
    wrapper.write_text("\n".join(lines) + "\n")
    wrapper.chmod(0o755)
    log = out / "run.log"
    log.write_bytes(b"")
    before = execution_artifacts(private, assets, Path(a.recipe), env)
    rc = queued(label, cell.get("n_gpu", 1), [str(wrapper)], log, getattr(a, "queue", None))
    after = execution_artifacts(private, assets, Path(a.recipe), env)
    text = log.read_text(errors="replace")
    peak = {}
    for ln in text.splitlines():
        f = ln.split(",")
        if f[0] == MEM_COL and len(f) == 4:
            peak[(f[1], f[2])] = f[3]
    rows = [ln for ln in text.splitlines() if ln[:1].isdigit() and ln.count(",") == 12]
    rows = [ln + "," + peak.get(tuple(ln.split(",")[:2]), "") for ln in rows]
    (out / "results.csv").write_text(f"{CSV_HEADER},{MEM_COL}\n" + "\n".join(rows) + ("\n" if rows else ""))
    rec = {
        "recipe": str(Path(a.recipe).resolve()),
        "cell": cell,
        "label": label,
        "profile": a.profile,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "gpu": gpu_header(),
        "contended": "CONTENDED" in text,
        "gate": "coherence gate: PASS" in text,
        "protocol": {k: env[k] for k in ("IN_LENS", "CONCS", "NPROMPT", "OUTLEN", "BENCH_BACKEND", "BENCH_EXTRA_ARGS", "DATASET_ARGS", "PREFIX_PCT")},
        "quiet_lock": getattr(a, "quiet_lock", None),
        "serve_env": serve.get("env", {}),
        "overrides": overrides,
        "lt_algos": {
            "pinned": env.get("PLOW_LT_ALGOS"),
            "rows": sum(1 for ln in lt_table.read_text().splitlines() if ln.strip()) if lt_table.is_file() else 0,
            "written": env.get("PLOW_LT_ALGOS_WRITE"),
        },
        "hashes": {p.name: sha(p) for p in sorted(assets.glob("*")) if p.is_file() and p.suffix in (".pkt", ".cubin", ".elf", ".co")},
        "rows": len(rows),
        # Per cell, from the bench script's host_res.py sampler: host RSS/Pss, cores, threads, libs.
        "host_resources": {f.name[: -len(".host.json")]: json.loads(f.read_text())
                           for f in sorted((out / "client").glob("*.host.json"))},
        "bench_rc": rc,
        "execution_artifacts": before,
        "execution_artifacts_unchanged": before == after,
    }
    (out / "run-record.json").write_text(json.dumps(rec, indent=1))
    print(f"{CSV_HEADER},{MEM_COL}")
    print("\n".join(rows))
    if not rec["gate"]:
        die("coherence gate did not pass; numbers above are not evidence")
    if rec["contended"]:
        print("campaign: GPU was contended -- recorded as provisional", file=sys.stderr)
    if a.reference or r.get("reference"):
        compare(out / "results.csv", Path(a.reference or REPO / r["reference"]["csv"]))
    if generate_roofline_report is not None:
        try:
            print("\n" + generate_roofline_report(Path(a.recipe), out / "results.csv"))
        except Exception as e:
            print(f"campaign: roofline report skipped: {e}", file=sys.stderr)


def packet_env(r: dict, assets: Path, env: dict) -> None:
    # A `build` places the segment/role objects beside the assets; the serve-side mirror of
    # the emit classing needs that directory and must not be typed by hand.
    objects = assets / "objects" if (assets / "objects").is_dir() else assets.parent / "objects"
    if "objects" in r and "PLOW_PF_SEG_DIR" not in env and objects.is_dir():
        env["PLOW_PF_SEG_DIR"] = str(objects)
    # A `probe` (or a prior write) leaves the exact-shape cuBLASLt algorithm table beside the
    # packet; serving with it pins every Lt shape after AlgoCheck instead of re-timing at load.
    lt_table = assets / "cublaslt_algos.jsonl"
    if lt_table.is_file() and "PLOW_LT_ALGOS" not in env and "PLOW_LT_ALGOS_WRITE" not in env:
        env["PLOW_LT_ALGOS"] = str(lt_table)


# ---------------------------------------------------------------- serve
def cmd_serve(a: argparse.Namespace) -> None:
    """Production `plowrt serve` of a recipe-built packet, in the foreground: the env `bench`
    serves the profile with, minus the matched ladder's prefix-cache pin. No lease, no client."""
    r = load(a.recipe)
    serve = dict(r.get("serve", {}))
    profiles = r.get("bench", {}).get("profiles", {})
    if a.profile not in profiles:
        die(f"recipe has no [bench.profiles.{a.profile}]; have {sorted(profiles)}")
    env = {k: str(v) for k, v in serve.get("env", {}).items()}
    # [serve.env] pins the cache off so the ladder matches vLLM's --no-enable-prefix-caching;
    # production takes plowrt's default (on) unless --env sets it.
    env.pop("PLOW_PREFIX_CACHE", None)
    env.update({k: str(v) for k, v in profiles[a.profile].get("serve_env", {}).items()})
    env.update(dict(kv.split("=", 1) for kv in (a.env or [])))
    assets = Path(a.assets).resolve()
    if not (assets / "model.pkt").exists():
        die(f"{assets}/model.pkt missing")
    # As in `bench`: the shell's exports are visible to packet_env's guards.
    env = env_with(os.environ, env)
    packet_env(r, assets, env)
    plowrt = Path(a.plowrt or serve.get("plowrt", str(REPO / "target" / "release" / "plowrt"))).resolve()
    cmd = [str(plowrt), "serve", "--assets", str(assets), "--port", str(a.port), *shlex.split(serve.get("extra_args", ""))]
    shown = sorted((k, v) for k, v in env.items() if os.environ.get(k) != v)
    print(" ".join(f"{k}={shlex.quote(v)}" for k, v in shown) + " " + shlex.join(cmd), file=sys.stderr)
    if a.dry_run:
        return
    os.execvpe(cmd[0], cmd, env)


# ---------------------------------------------------------------- probe
def cmd_probe(a: argparse.Namespace) -> None:
    """Serve the packet once under the lease with `--lt-algos-write`, wait until it has loaded
    (every cuBLASLt plan is selected at load), answer the coherence gate when the recipe has one,
    and stop. The bundle's packetized rows stay pinned (`--force` re-selects every shape), so only
    unserved shapes are timed; their rows are merged into `<assets>/cublaslt_algos.jsonl` and
    appended to the tune store, so the next emit packetizes them."""
    r = load(a.recipe)
    cell, bench, serve = r["cell"], r["bench"], dict(r.get("serve", {}))
    assets = Path(a.assets).resolve()
    if not (assets / "model.pkt").exists():
        die(f"{assets}/model.pkt missing")
    out = assets.parent / "probe"
    out.mkdir(exist_ok=True)
    table = assets / "cublaslt_algos.jsonl"
    selected = out / "cublaslt_selected.jsonl"
    selected.unlink(missing_ok=True)
    plowrt = Path(getattr(a, "plowrt", None) or serve.get("plowrt", str(REPO / "target" / "release" / "plowrt"))).resolve()
    # plowrt binds the cuBLASLt beside it first: the probe must select with the library it serves with.
    for lib in out.glob("lib*.so*"):
        lib.unlink()
    private = private_runtime(plowrt, out)
    env = env_with(os.environ, serve.get("env", {}))
    objects = assets.parent / "objects"
    if "objects" in r and "PLOW_LT_ALGOS_WRITE" not in env and objects.is_dir():
        env.setdefault("PLOW_PF_SEG_DIR", str(objects))
    env.update(dict(kv.split("=", 1) for kv in (a.env or [])))
    env["PLOW_LT_ALGOS_WRITE"] = str(selected)
    env.pop("PLOW_LT_ALGOS", None)
    if table.is_file() and not a.force:
        env["PLOW_LT_ALGOS"] = str(table)
    port = str(bench.get("port", 8765))
    script = out / "probe.sh"
    lines = ["#!/usr/bin/env bash", "set -uo pipefail"]
    for k, v in sorted(env.items()):
        if k in os.environ and os.environ[k] == v and not k.startswith("PLOW_"):
            continue
        lines.append(f"export {k}={shlex.quote(v)}")
    lines += [
        f"setsid {shlex.quote(str(private))} serve --assets {shlex.quote(str(assets))} --port {port} >{shlex.quote(str(out / 'server.log'))} 2>&1 &",
        "SRV=$!",
        "trap 'kill -TERM -\"$SRV\" 2>/dev/null; sleep 2; kill -KILL -\"$SRV\" 2>/dev/null' EXIT",
        f"for i in $(seq 1 {bench.get('ready_s', 1200)}); do kill -0 $SRV 2>/dev/null || {{ echo 'server died'; tail -20 {shlex.quote(str(out / 'server.log'))}; exit 1; }}; "
        f"curl -sf --max-time 2 http://127.0.0.1:{port}/v1/models >/dev/null 2>&1 && break; sleep 1; done",
        f"curl -sf --max-time 2 http://127.0.0.1:{port}/v1/models >/dev/null || {{ echo 'server not ready'; exit 1; }}",
    ]
    # Without a completion gate (speech, ASR, multimodal) the probe is the load: plowrt selects
    # every cuBLASLt plan before it reports ready.
    if "gate_prompt" in bench:
        model_id = bench.get("model_id") or cell["revision"]
        gate = json.dumps({"model": model_id, "prompt": bench["gate_prompt"], "max_tokens": 16, "temperature": 0})
        lines.append(f"curl -s --max-time 300 http://127.0.0.1:{port}/v1/completions -H 'Content-Type: application/json' "
                     f"--data-binary {shlex.quote(gate)} | grep -qi paris || {{ echo 'gate FAIL'; exit 1; }}")
    lines.append("echo 'probe PASS'")
    script.write_text("\n".join(lines) + "\n")
    script.chmod(0o755)
    log = out / "probe.log"
    log.write_bytes(b"")
    label = a.label or f"{cell['name']}-probe"
    # A gpuq job already holds the lease; a nested job would wait on itself.
    if getattr(a, "leased", False):
        rc = run([str(script)], dict(os.environ), log)
    else:
        rc = queued(label, cell.get("n_gpu", 1), [str(script)], log, getattr(a, "queue", None))
    text = log.read_text(errors="replace")
    if rc != 0 or "probe PASS" not in text:
        die("probe failed; see probe/probe.log and probe/server.log")
    # Provenance rides on each row; reuse keys on the shape, the GPU and AlgoCheck, never on it.
    stamp = {"commit": git("rev-parse", "HEAD"), "recipe": cell["name"],
             "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    new = [{**json.loads(ln), **stamp} for ln in (selected.read_text().splitlines() if selected.is_file() else []) if ln.strip()]
    key = lambda d: (d["m"], d["n"], d["k"], d["dtype"], bool(d.get("pair")), tuple(d.get("rows", ())))
    merged = {} if a.force else {key(d): d for d in (json.loads(ln) for ln in (table.read_text().splitlines() if table.is_file() else []) if ln.strip())}
    merged.update((key(d), d) for d in new)
    if merged:
        table.write_text("".join(json.dumps(d) + "\n" for _, d in sorted(merged.items())))
    store = REPO / "tuning" / "nvidia" / cell["arch"] / (getattr(a, "store_cell", None) or store_cell(r)) / "cublaslt_algos.jsonl"
    store.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if store.exists():
        seen = {(*key(d), d["gpu"]) for d in (json.loads(ln) for ln in store.read_text().splitlines() if ln.strip())}
    added = 0
    with open(store, "a") as f:
        for d in new:
            if (*key(d), d["gpu"]) in seen and not a.force:
                continue
            seen.add((*key(d), d["gpu"]))
            f.write(json.dumps(d) + "\n")
            added += 1
    print(f"probe: {len(new)} shape(s) selected -> {table} ({len(merged)} rows)\n       {added} new row(s) -> {store}", file=sys.stderr)
    record = assets.parent / "build-record.json"
    if record.is_file():
        rec = json.loads(record.read_text())
        rec["cublaslt"] = lt_record(r, assets)
        rec.setdefault("hashes", {})["cublaslt_algos.jsonl"] = rec["cublaslt"]["table_sha256"]
        record.write_text(json.dumps(rec, indent=1))
        print(f"probe: {len(rec['cublaslt']['missing'])} shape(s) still unserved; record {record}", file=sys.stderr)


# ---------------------------------------------------------------- cert
def _samples(run_dir: Path) -> dict:
    """Per-request samples per (input_len, concurrency, metric) from a bench run's client JSONs."""
    from evidence import samples

    out = {}
    for f in sorted((run_dir / "client").glob("in*_c*.json")):
        d = json.loads(f.read_text())
        key, metrics = samples(d)
        for metric, values in metrics.items():
            if (*key, metric) in out:
                raise ValueError("duplicate client cell")
            out[(*key, metric)] = values
    return out


def _stats(xs: list) -> dict:
    s = sorted(xs)
    n = len(s)
    med = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    dev = sorted(abs(x - med) for x in s)
    mad = dev[n // 2] if n % 2 else (dev[n // 2 - 1] + dev[n // 2]) / 2
    return {"median": med, "mad": mad, "n": n, "p95": s[min(n - 1, int(0.95 * n))]}


def cmd_cert(a: argparse.Namespace) -> None:
    """Checkpoint P certificate for a default flip from four bench runs (ctrl, ctrl2, treat,
    treat2): the ledger entries are the runs' per-request samples, the request names every cell
    as a touched serving rung, and `scripts/perf_cert.py make` runs the verifier."""
    runs = {arm: Path(getattr(a, arm)).resolve() for arm in ("ctrl", "ctrl2", "treat", "treat2")}
    from evidence import capture, validate
    try:
        evidence = capture(runs)
    except (ValueError, OSError) as error:
        die(str(error))
    recs = {arm: json.loads((p / "run-record.json").read_text()) for arm, p in runs.items()}
    samples = {arm: _samples(p) for arm, p in runs.items()}
    cells = sorted(set.union(*(set(s) for s in samples.values())))
    if not cells:
        die("the four runs share no (input_len, concurrency, metric) cell")
    if any(set(s) != set(cells) for s in samples.values()):
        die("four-arm sample cell coverage differs")
    delta = dict(kv.split("=", 1) for kv in (a.knob_delta or []))
    gpu = recs["treat"].get("gpu", {})
    hardware = {"box": f"1x{gpu.get('name', 'GPU')}", "driver": gpu.get("driver_version"), "firmware": None, "cuda": None}
    work = Path(a.out).resolve()
    work.mkdir(parents=True, exist_ok=True)
    ledger, touched, serving = [], [], []
    outlen = recs["treat"].get("protocol", {}).get("OUTLEN")
    if not str(outlen).isdigit() or int(outlen) <= 1:
        die("missing output-length protocol for TPOT certification")
    for (L, C, metric) in cells:
        rung = {"digest": f"{a.cell}/serve/in{L}-c{C}-out{outlen}", "prior": 0, "role": "serve", "rows": L, "topology": f"C{C}"}
        ids = {arm: f"{a.job}:in{L}-c{C}:{metric}:{arm}" for arm in runs}
        for arm in ("ctrl", "ctrl2", "treat", "treat2"):
            xs = samples[arm][(L, C, metric)]
            e = {
                "id": ids[arm], "job": a.job, "metric": metric, "better": "lower",
                "rung": rung, "samples": xs, "stats": _stats(xs),
                "knob_delta": delta if arm.startswith("treat") else {},
                "recipe_digest": recs[arm]["hashes"].get("model.pkt", ""),
                "hardware": hardware, "harness": "campaign-bench",
                "date": recs[arm]["utc"][:10],
            }
            client = next((item for item in evidence["arms"][arm]["clients"]
                           if json.loads(item["text"])["input_lens"][0] == L
                           and json.loads(item["text"])["max_concurrency"] == C), None)
            if client is None:
                die("missing raw client artifact")
            e["sample_source"] = {"arm": arm, "input_len": L, "concurrency": C,
                                  "client_sha256": client["sha256"]}
            if arm.startswith("treat"):
                e["control_of"] = ids["ctrl"]
                e["repeat_control_of"] = ids["ctrl2"]
                e["repeat_treatment_of"] = ids["treat2" if arm == "treat" else "treat"]
            ledger.append(e)
        t = {"rung": rung["digest"], "treat": ids["treat"]}
        # `--neutral tpot_ms` (every rung) or `--neutral ttft_ms@in128` (one input length).
        neutral = any(
            spec == metric or spec == f"{metric}@in{L}" for spec in (a.neutral or [])
        )
        if neutral:
            t["neutral_evidence"] = [a.neutral_evidence or "unchanged by the flip"]
        touched.append(t)
        serving += [ids["treat"], ids["treat2"]]
    gates = all(recs[arm].get("gate") for arm in runs)
    request = {
        "touched": touched,
        "untouched": [],
        "tier4": True,
        "serving": serving,
        "numeric": bool(a.numeric),
        "facts": [{"kind": "gate", "pass": gates,
                   "evidence": "coherence gate PASS on ctrl, ctrl2, treat, treat2 (run-record.json of each)"}]
                 + [{"kind": "note", "pass": True, "evidence": f} for f in (a.fact or [])],
    }
    try:
        validate(evidence, {**request, "ledger": ledger})
    except (ValueError, KeyError, TypeError) as error:
        die(f"invalid campaign evidence: {error}")
    (work / "evidence.json").write_text(json.dumps(evidence, indent=1))
    (work / "ledger.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ledger))
    (work / "request.json").write_text(json.dumps(request, indent=1))
    cert = REPO / "perf-certs" / f"{a.knob}.json"
    cmd = ["python3", str(REPO / "scripts" / "perf_cert.py"), "make", "--knob", a.knob,
           "--request", str(work / "request.json"), "--ledger", str(work / "ledger.jsonl"),
           "--evidence", str(work / "evidence.json"), "--out", str(cert)]
    print("  $", " ".join(shlex.quote(c) for c in cmd), file=sys.stderr)
    rc = subprocess.run(cmd, cwd=REPO).returncode
    print(f"cert: ledger {len(ledger)} entries, {len(touched)} touched rungs -> {cert} (rc={rc})", file=sys.stderr)
    if rc != 0:
        sys.exit(rc)


# ---------------------------------------------------------------- compare
def read_rows(p: Path) -> dict:
    with open(p) as f:
        return {(int(x["input_len"]), int(x["concurrency"])): x for x in csv.DictReader(f)}


def compare(res: Path, ref: Path) -> None:
    a, b = read_rows(res), read_rows(ref)
    print(f"\n{'in':>5} {'C':>2} | {'TTFT':>8} {'ref':>8} {'x':>5} | {'TPOT':>7} {'ref':>7} {'x':>5} | {'tok/s':>7} {'ref':>7}")
    for k in sorted(a):
        x = a[k]
        y = b.get(k)
        if not y:
            print(f"{k[0]:>5} {k[1]:>2} | {float(x['ttft_ms']):8.2f} {'-':>8} {'-':>5} | {float(x['tpot_ms']):7.2f} {'-':>7} {'-':>5} | {float(x['out_tok_s']):7.1f} {'-':>7}")
            continue
        print(f"{k[0]:>5} {k[1]:>2} | {float(x['ttft_ms']):8.2f} {float(y['ttft_ms']):8.2f} {float(x['ttft_ms'])/float(y['ttft_ms']):5.2f} | "
              f"{float(x['tpot_ms']):7.2f} {float(y['tpot_ms']):7.2f} {float(x['tpot_ms'])/float(y['tpot_ms']):5.2f} | "
              f"{float(x['out_tok_s']):7.1f} {float(y['out_tok_s']):7.1f}")


def cmd_compare(a: argparse.Namespace) -> None:
    print("compare is a diagnostic; a final Infervisor-vs-baseline comparison must use `campaign.py report`",
          file=sys.stderr)
    compare(Path(a.results), Path(a.reference))
    if getattr(a, "roofline", False):
        recipe_path = None
        if getattr(a, "recipe", None):
            recipe_path = Path(a.recipe)
        else:
            rec_file = Path(a.results).parent / "run-record.json"
            if rec_file.is_file():
                try:
                    rec = json.loads(rec_file.read_text())
                    if "recipe" in rec:
                        recipe_path = Path(rec["recipe"])
                except Exception:
                    pass
        if recipe_path and recipe_path.is_file():
            print("\n" + generate_roofline_report(recipe_path, Path(a.results)))
        else:
            print("\n(roofline report: pass --recipe <recipe.toml> or place run-record.json beside results to calculate % roofline achieved)")


def cmd_report(a: argparse.Namespace) -> None:
    """The strict final Infervisor-vs-baseline report (scripts/bench/serving_comparison.py render)."""
    if getattr(a, "asr_roofline", None):
        sys.path.insert(0, str(REPO / "scripts/bench"))
        from serving_comparison import render_asr
        sys.exit(render_asr(a))
    if not a.baseline or not a.gate:
        die("LLM comparison needs --baseline and --gate")
    cmd = [sys.executable, str(REPO / "scripts/bench/serving_comparison.py"), "render", "--baseline", a.baseline,
           "--infervisor", a.infervisor, "--gate", a.gate, "--out", a.out]
    for flag in ("cells", "baseline_provenance", "infervisor_provenance"):
        if getattr(a, flag):
            cmd += ["--" + flag.replace("_", "-"), getattr(a, flag)]
    sys.exit(subprocess.run(cmd).returncode)


def cmd_roofline(a: argparse.Namespace) -> None:
    print(generate_roofline_report(Path(a.recipe), Path(a.results) if a.results else None))


# ---------------------------------------------------------------- loop (closed-loop bring-up)
def cmd_loop(a: argparse.Namespace) -> None:
    """Closed-loop bring-up and optimization:
    Doctor check -> Build/Emit -> Probe BLAS -> Lease & Bench -> Roofline & Baseline Compare -> Bottleneck Identification.
    """
    r = load(a.recipe)
    cell = r["cell"]
    recipe_path = Path(a.recipe).resolve()
    base_out = Path(a.out or f"/tmp/plow-campaign/{cell['name']}").resolve()
    base_out.mkdir(parents=True, exist_ok=True)
    build_dir = base_out / "build"
    bench_dir = base_out / "bench"

    print(f"=== Starting Optimization Loop: {cell['name']} ===", file=sys.stderr)

    # 1. Build
    print(f"[1/5] Building {cell['name']}...", file=sys.stderr)
    build_args = argparse.Namespace(
        recipe=str(recipe_path),
        out=str(build_dir),
        env=a.env or [],
        no_probe=a.no_probe,
        store_cell=getattr(a, "store_cell", None),
    )
    if not (build_dir / "assets" / "model.pkt").exists():
        cmd_build(build_args)
    else:
        print(f"  Reusing existing build at {build_dir}", file=sys.stderr)

    assets_dir = build_dir / "assets"
    objects_dir = build_dir / "objects"

    # 2. Pre-flight doctor check
    if not a.skip_doctor:
        print("[2/5] Pre-flight doctor check...", file=sys.stderr)
        doc_cmd = [
            "bash",
            str(REPO / "scripts" / "bench" / "plowbench-doctor.sh"),
            str(assets_dir),
            str(objects_dir) if objects_dir.is_dir() else "",
            "",
            cell.get("arch", ""),
        ]
        rc = subprocess.run(nix(doc_cmd), cwd=REPO).returncode
        if rc != 0:
            die("pre-flight doctor check FAILED. Fix environment or artifacts before continuing.")
        print("  Doctor check passed.", file=sys.stderr)

    # 3. Probe (if applicable and not skipped)
    if not a.no_probe and lt_missing(assets_dir, lt_rung_algos(r))[0]:
        print("[3/5] Probing cuBLASLt algorithms...", file=sys.stderr)
        probe_args = argparse.Namespace(
            recipe=str(recipe_path),
            assets=str(assets_dir),
            store_cell=getattr(a, "store_cell", None),
            label=f"{cell['name']}-probe",
            force=False,
            env=a.env or [],
            queue=getattr(a, "queue", None),
        )
        try:
            cmd_probe(probe_args)
        except Exception as e:
            print(f"  Probe skipped / failed: {e}", file=sys.stderr)
    else:
        print("[3/5] Probe step skipped or already present.", file=sys.stderr)

    # 4. Bench
    print("[4/5] Leasing GPU & running benchmark...", file=sys.stderr)
    bench_args = argparse.Namespace(
        recipe=str(recipe_path),
        assets=str(assets_dir),
        out=str(bench_dir),
        concs=a.concs,
        in_lens=a.in_lens,
        label=a.label,
        reference=a.reference,
        env=a.env or [],
        profile=a.profile,
        queue=getattr(a, "queue", None),
    )
    cmd_bench(bench_args)

    # 5. Roofline & Bottleneck Diagnosis
    print("\n[5/5] Roofline Analysis & Bottleneck Identification:", file=sys.stderr)
    results_csv = bench_dir / "results.csv"
    if results_csv.is_file() and generate_roofline_report is not None:
        try:
            print(generate_roofline_report(recipe_path, results_csv))
        except Exception as e:
            print(f"campaign: roofline report skipped: {e}", file=sys.stderr)
    print(f"\nOptimization loop complete. Artifacts in: {base_out}")


# ---------------------------------------------------------------- sweep
def cmd_sweep(a: argparse.Namespace) -> None:
    """Sweep a parameter across candidate values, benchmark each, compare against baseline, and rank."""
    r = load(a.recipe)
    cell = r["cell"]
    recipe_path = Path(a.recipe).resolve()
    base_out = Path(a.out or f"/tmp/plow-campaign/sweep-{cell['name']}-{a.param}").resolve()
    base_out.mkdir(parents=True, exist_ok=True)
    values = [v.strip() for v in a.values.split(",") if v.strip()]
    if not values:
        die("no values specified for sweep")

    print(f"=== Parameter Sweep: {a.param} across {values} ===", file=sys.stderr)
    sweep_results = {}
    for val in values:
        run_label = f"{a.param}_{val}"
        run_out = base_out / run_label
        print(f"\n--- Arm: {a.param}={val} ---", file=sys.stderr)
        build_dir = run_out / "build"
        bench_dir = run_out / "bench"
        env_override = [f"{a.param}={val}", *(a.env or [])]

        build_args = argparse.Namespace(
            recipe=str(recipe_path),
            out=str(build_dir),
            env=env_override,
            no_probe=True,
            store_cell=None,
        )
        if not (build_dir / "assets" / "model.pkt").exists():
            cmd_build(build_args)

        bench_args = argparse.Namespace(
            recipe=str(recipe_path),
            assets=str(build_dir / "assets"),
            out=str(bench_dir),
            concs=a.concs,
            in_lens=a.in_lens,
            label=f"{cell['name']}-{run_label}",
            reference=a.reference,
            env=env_override,
            profile=a.profile,
            queue=getattr(a, "queue", None),
        )
        cmd_bench(bench_args)
        if (bench_dir / "results.csv").is_file():
            sweep_results[val] = read_rows(bench_dir / "results.csv")

    # Summary table across sweep values
    print(f"\n=== Sweep Summary: {a.param} ===")
    ref_rows = read_rows(Path(a.reference or REPO / r["reference"]["csv"])) if (a.reference or r.get("reference")) else {}
    for val, rows in sweep_results.items():
        print(f"\nConfiguration: {a.param}={val}")
        for k in sorted(rows):
            cur = rows[k]
            ref = ref_rows.get(k)
            tpot_s = f"{float(cur['tpot_ms']):.2f} ms"
            ttft_s = f"{float(cur['ttft_ms']):.2f} ms"
            vs_ref = ""
            if ref:
                ratio_tpot = float(cur['tpot_ms']) / float(ref['tpot_ms'])
                ratio_ttft = float(cur['ttft_ms']) / float(ref['ttft_ms'])
                vs_ref = f"(vs ref: TTFT {ratio_ttft:.2f}x, TPOT {ratio_tpot:.2f}x)"
            print(f"  in={k[0]:<5} C={k[1]:<2} | TTFT: {ttft_s:>9} | TPOT: {tpot_s:>8} | {vs_ref}")


# ---------------------------------------------------------------- rung-sweep
# Per-rung choice of one rung-eligible emit knob (scripts/campaign/rung_sweep.py):
#   build  (CPU)  reference build (the recipe as is, or --reference-build) + one build per value,
#                 the value on every prefill rung via PLOW_EMIT_RUNG_ENV
#   run    (CPU)  writes run.sh: step_bench packed prefill per rung x arm x ABBA block, with the
#                 compact-terminal logits of the same launches; queue it with gpuq.py
#   score  (CPU)  choice.json / choice.md / resources.md / recipe-snippet.toml
#   verify (CPU)  mixed build from the choice; each rung's program must equal the winning arm's;
#                 writes verify-run.sh to re-time the switched rungs on the mixed packet
def build_args(a: argparse.Namespace, out: Path, rungs: list[str]) -> argparse.Namespace:
    return argparse.Namespace(recipe=a.recipe, out=str(out), env=a.env, object_env=None, rung_env=rungs,
                              no_probe=True, leased=False, plowrt=None, store_cell=None, hf_dir=a.hf_dir)


def sweep_build_stale(rec: dict, out: Path) -> str:
    """Why a finished build no longer matches this tree, compiler, toolchain and its own artifacts ('' = reusable)."""
    plowc = Path(os.environ.get("CARGO_TARGET_DIR", REPO / "target")) / "release" / "plowc"
    prov = rec.get("build_provenance") or {}
    if rec.get("dirty") or prov.get("source_state_changed") or prov.get("compiler_changed"):
        return "built from a dirty or changing tree/compiler"
    if git("status", "--porcelain"):
        return "the source tree is dirty"
    if rec.get("commit") != git("rev-parse", "HEAD"):
        return f"built at {rec.get('commit')}, tree is at {git('rev-parse', 'HEAD')}"
    if not plowc.is_file() or rec.get("compiler_sha256") != sha(plowc):
        return "plowc changed"
    tool = {k: os.environ[k] for k in ("PLOW_NVCC", "PLOW_NVCC_PATH", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")
            if k in os.environ}
    if (rec.get("compilation") or {}).get("toolchain_env") != tool:
        return "toolchain env changed"
    for sub, files in (("assets", rec.get("hashes") or {}), ("objects", rec.get("objects") or {})):
        for name, digest in files.items():
            f = out / sub / name
            if not f.is_file() or sha(f) != digest:
                return f"{sub}/{name} changed since the build"
    # The bundled copies serve loads: each must still be the recorded object.
    objects = rec.get("objects") or {}
    for f in sorted((out / "assets" / "objects").glob("*")):
        if f.is_file() and sha(f) != objects.get(f.name):
            return f"assets/objects/{f.name} is not the recorded object"
    return ""


def sweep_build(a: argparse.Namespace, out: Path, rungs: list[str]) -> Path:
    """Build, or reuse a finished build of exactly this recipe, emit env and rung overrides."""
    record = out / "build-record.json"
    if (out / "assets" / "model.pkt").is_file() and record.is_file():
        rec = json.loads(record.read_text())
        want = {"recipe_sha256": sha(Path(a.recipe)), "overrides": dict(kv.split("=", 1) for kv in (a.env or [])),
                "rung_overrides": rungs}
        got = {k: rec.get(k) for k in want}
        if got != want:
            die(f"{out} was built from a different recipe/env/rung overrides ({got} vs {want}); use a fresh --out")
        stale = sweep_build_stale(rec, out)
        if stale:
            die(f"{out} is stale ({stale}); use a fresh --out")
        return out
    cmd_build(build_args(a, out, rungs))
    return out


def cmd_rung_sweep(a: argparse.Namespace) -> None:
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / "plan.json"
    r = load(a.recipe)
    try:
        rung_sweep.knob_id(a.knob)
    except ValueError as e:
        die(str(e))
    values = [v.strip() for v in a.values.split(",") if v.strip()]
    if len(values) < 2 or len({rung_env.boolish(v) or v for v in values}) != len(values):
        die("--values needs at least two distinct values")
    if a.blocks < 2 or a.blocks % 2:
        die("--blocks must be even (ABBA)")
    if a.stage == "build":
        ref = Path(a.reference_build).resolve() if a.reference_build else sweep_build(a, out / "ref", [])
        bj = rung_sweep.build_json(ref)
        buckets = bj["shapes"]["prefill_buckets"]
        try:
            rungs = rung_sweep.plan_rungs(bj, [int(x) for x in a.rungs.split(",")] if a.rungs else buckets)
        except ValueError as e:
            die(str(e))
        builds = {}
        for v in values:
            arm = rung_sweep.arm_name(v)
            builds[arm] = str(sweep_build(a, out / "arms" / arm, [f"prefill:{b}:{a.knob}={v}" for b in buckets]))
        plan = {"recipe": str(Path(a.recipe).resolve()), "knob": a.knob, "values": values, "buckets": buckets,
                "rungs": rungs, "reference_build": str(ref), "builds": builds,
                "arms": [rung_sweep.arm_name(v) for v in values], "out": str(out),
                "reps": a.reps, "blocks": a.blocks, "timeout_s": a.timeout}
        plan_path.write_text(json.dumps(plan, indent=1) + "\n")
        print(f"rung-sweep: plan {plan_path}; next: --stage run", file=sys.stderr)
        return
    if not plan_path.is_file():
        die(f"{plan_path} missing: run --stage build first")
    plan = json.loads(plan_path.read_text())
    if plan["knob"] != a.knob or plan["values"] != values:
        die(f"{plan_path} is a sweep of {plan['knob']}={plan['values']}")
    if a.stage == "run":
        sb = Path(a.step_bench or Path(os.environ.get("CARGO_TARGET_DIR", REPO / "target")) / "release/examples/step_bench")
        if not sb.is_file():
            die(f"{sb} missing: cargo build --release -p plowrt --features cuda --bin plowrt --example step_bench")
        if plan["reps"] < 2:
            die("--reps must be >= 2 (rep 0 is the graph capture)")
        (out / "bin").mkdir(exist_ok=True)
        shutil.copy2(sb, out / "bin" / sb.name)
        env = {} if a.no_serve_env else packet_serve_defaults(r, out)[0]
        env.update(dict(kv.split("=", 1) for kv in (a.run_env or [])))
        plan.update(step_bench=str(out / "bin" / sb.name), run_env=env)
        plan_path.write_text(json.dumps(plan, indent=1) + "\n")
        script = out / "run.sh"
        script.write_text(rung_sweep.run_script(plan, sb, env))
        script.chmod(0o755)
        n = len(plan["rungs"]) * len(plan["arms"]) * plan["blocks"]
        print(f"rung-sweep: {script} ({n} step_bench runs); queue it:\n"
              f"  PLOW_CAMPAIGN_NO_NIX=${{PLOW_CAMPAIGN_NO_NIX:-0}} python3 scripts/bench/gpuq.py submit rung-sweep 1 "
              f"timeout {n * (plan['timeout_s'] + 30)} bash {script}", file=sys.stderr)
        return
    builds = {arm: rung_sweep.build_json(Path(d)) for arm, d in plan["builds"].items()}
    ref_bj = rung_sweep.build_json(Path(plan["reference_build"]))
    if a.stage == "score":
        try:
            choice = rung_sweep.score(plan, out / "runs", ref_bj, builds, a.kl_max, a.top1_min,
                                      rung_sweep.vocab_size(Path(plan["reference_build"])))
        except ValueError as e:
            die(str(e))
        cuobjdump = a.cuobjdump or shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
        res = {arm: rung_sweep.resources(Path(d) / "assets", cuobjdump) for arm, d in plan["builds"].items()}
        choice["resources"] = res
        choice["qualification"] = rung_sweep.qualify(choice, res, a.roofline, a.library_resources)
        (out / "choice.json").write_text(json.dumps(choice, indent=1) + "\n")
        (out / "choice.md").write_text(rung_sweep.table(choice))
        (out / "resources.md").write_text(rung_sweep.resource_table(res))
        (out / "recipe-snippet.toml").write_text(
            rung_sweep.snippet(choice, r, [str(out / "choice.json"), str(out / "resources.md")]))
        print((out / "choice.md").read_text())
        print(f"rung-sweep: {out / 'choice.json'}, {out / 'resources.md'}, {out / 'recipe-snippet.toml'}")
        return
    # verify
    choice_path = out / "choice.json"
    if not choice_path.is_file():
        die(f"{choice_path} missing: run --stage score first")
    choice = json.loads(choice_path.read_text())
    # Every scored winner explicitly, so a recipe override the sweep reverted cannot survive.
    winners = {x["rows"]: x["winner"] for x in choice["rungs"] if x.get("winner") is not None}
    mixed = sweep_build(a, out / "mixed", [f"prefill:{rows}:{a.knob}={v}" for rows, v in sorted(winners.items())])
    mbj = rung_sweep.build_json(mixed)
    report, bad = [], 0
    for rows in plan["buckets"]:
        want_bj = builds[rung_sweep.arm_name(winners[rows])] if rows in winners else ref_bj
        same = rung_sweep.program_digest(mbj, rows) == rung_sweep.program_digest(want_bj, rows)
        bad += not same
        report.append({"rows": rows, "expected_from": rung_sweep.arm_name(winners[rows]) if rows in winners else "ref",
                       "program_matches": same})
    (out / "verify.json").write_text(json.dumps({"mixed_build": str(mixed), "rungs": report}, indent=1) + "\n")
    vplan = dict(plan, builds={"mixed": str(mixed)}, arms=["mixed"], blocks=2)
    (out / "verify-run.sh").write_text(rung_sweep.run_script(vplan, Path(plan["step_bench"]), plan["run_env"])
                                       .replace("$O/runs", "$O/verify-runs"))
    print(json.dumps(report, indent=1))
    if bad:
        die(f"{bad} rung program(s) of the mixed packet differ from the arm they were chosen from")
    print(f"rung-sweep: mixed packet {mixed} matches the chosen arms per rung; time it with {out / 'verify-run.sh'}")


# ---------------------------------------------------------------- gate
# Accuracy gates declared in the recipe's [gates] table, run in one lease and scored uniformly, so
# every patch is validated the same way. Presets (a [gates.<kind>] table each):
#   llm_logit_parity  served logprobs vs HF bf16 (scripts/llm/gemma_logit_parity.py): top1_min, kl_mean_max
#   asr_wer           /v1/audio/transcriptions over a manifest (served_bench.py): wer_max
#   tts_cer           tts_bench.py --wav arms, Whisper round trip (asr_check.py): cer_median_max, cer_lang_max
#   s3gen_rel_l2      s3gen.pkt vs torch (s3gen_packet_check.py, packet_run): rel_l2_max
#   vad_parity        silero_vad.pkt per-frame speech probability vs the Silero TorchScript reference
#                     (silero_vad_parity.py, asr_vad_check, host executor): max_dp_max, agree_min;
#                     `jit`, `manifest`.
#                     A packet-only bundle names its packet in [gates] `packet` (default model.pkt).
#   llm_fp32_ref      plow AND vLLM vs a cached FP32 reference (scripts/llm/fp32_ref_gate.py); plow must
#                     stay within vLLM's distance to FP32. `reference` (ref.json), then `vllm_capture` (cached)
#                     or `vllm_hf` [+ `vllm_args`, `vllm_python`] to capture vLLM in the same lease:
#                     kl_ratio_max, kl_slack_max, kl_trim_frac, kl_over_at, kl_over_slack, top1_drop_max,
#                     cont_drop_max, needle_drop_max, needle_min, tie_margin (docs/bringup/agent-tools.md "Gates").
#                     `concurrency` = 1 or a list such as [1, 8, 32]: every concurrency is captured
#                     (plow-c<N>.json) and must pass against the peer at the same concurrency —
#                     `vllm_capture` is then a table { c1 = "...", c8 = "...", c32 = "..." } (a string
#                     is one peer for every concurrency); with `vllm_hf` the lease captures vLLM at each.
#                     `captures` = N (default 1) takes N plow captures per concurrency (plow.json,
#                     plow-r2.json, ...) and scores their pooled union against the one peer capture.
# Each may set `python` (default [gates].python, else python3), `args` (extra client args) and
# `timeout_s`. Placeholders as in `build`, plus {assets}, {target} (cargo target dir) and {out}.
# A table named <kind>_<suffix> (e.g. [gates.llm_fp32_ref_long], a second reference set) runs as
# another gate of that kind, in out/<kind>_<suffix>/.
#   mm_parity         reference (dir of `scripts/mm/hf_ref.py all`: ref.json + arrays; built in this
#                     lease before the server starts when ref.json is missing, from hf_dir, images,
#                     audio, cases [, hf_python]); served chat cases vs HF (`scripts/mm/gate.py`:
#                     prompt-token equality, greedy match, repeat stability, media collisions;
#                     min_prefix, tie_margin, repeats, max_new), error paths (`scripts/mm/refusals.py`:
#                     refusal_image, refusal_audio, compressed), and after the server stops the encoder
#                     sidecars vs HF rows (`mm_check`, `runner`; encoder = false skips it):
#                     cases_pass_min (default all), refusals, encoder
GATE_KINDS = ("llm_logit_parity", "llm_fp32_ref", "asr_wer", "tts_cer", "tts_tags", "s3gen_rel_l2", "vad_parity", "mm_parity")


def gate_kind(key: str) -> str | None:
    return next((k for k in GATE_KINDS if key == k or key.startswith(k + "_")), None)


def gate_steps(key: str, g: dict, py: str, out: Path, assets: Path) -> tuple[list[str], list[str]]:
    """(steps while the server is up, steps after it stops); each writes into out/<key>/."""
    d = shlex.quote(str(out / key))
    kind = gate_kind(key)
    q = shlex.quote
    sc = lambda rel: q(str(REPO / rel))
    args = " ".join(q(x) for x in g.get("args", []))
    if kind == "llm_logit_parity":
        hf = q(g["hf_dir"])
        return ([f"{q(py)} {sc('scripts/llm/gemma_logit_parity.py')} plow \"$PB_SERVER_PORT\" {hf} {d}/plow.json > {d}/plow.log 2>&1"],
                [f"{q(py)} {sc('scripts/llm/gemma_logit_parity.py')} hf {hf} {d}/plow.json {d}/hf.json > {d}/hf.log 2>&1",
                 f"{q(py)} {sc('scripts/llm/gemma_logit_parity.py')} report {d}/plow.json {d}/hf.json > {d}/parity.md 2>&1"])
    if kind == "llm_fp32_ref":
        concs = fp32_concurrencies(g)
        name = lambda arm, c: fp32_capture_name(arm, c, concs)
        cap = lambda arm, c: (f"{q(py)} {sc('scripts/llm/fp32_ref_gate.py')} capture --url \"http://127.0.0.1:$PB_SERVER_PORT\" "
                              f"--ref {q(g['reference'])} --arm {name(arm, c)} --concurrency {c} "
                              f"--out {d}/{name(arm, c)}.json > {d}/{name(arm, c)}.log 2>&1")
        down = []
        if not g.get("vllm_capture"):
            if not g.get("vllm_hf"):
                die("[gates.llm_fp32_ref] needs vllm_capture (cached) or vllm_hf (capture in this lease)")
            vpy = q(g.get("vllm_python") or py)
            vargs = " ".join(q(v) for v in shlex.split(g.get("vllm_args", "")))
            # Own subshell server after plow stopped; the exported PLOW_* are inert for vLLM.
            down = [f"( PB_SERVER_PORT=$(pb_free_port); PB_SERVER_LOG={d}/vllm-server.log; "
                    f"env -u LD_LIBRARY_PATH {vpy} -m vllm.entrypoints.cli.main serve {q(g['vllm_hf'])} "
                    f"--port \"$PB_SERVER_PORT\" {vargs} > \"$PB_SERVER_LOG\" 2>&1 & PB_SERVER_PID=$!; "
                    f"trap pb_serve_stop EXIT; pb_serve_wait {int(g.get('vllm_ready_s', 900))} && "
                    + " && ".join(cap("vllm", c) for c in concs) + " )"]
        n = fp32_captures(g)
        plow = [cap(fp32_pool_name("plow", r), c) for c in concs for r in range(n)]
        return plow, down
    if kind == "asr_wer":
        return ([f"{q(py)} {sc('scripts/asr/nvidia/served_bench.py')} --url \"http://127.0.0.1:$PB_SERVER_PORT\" "
                 f"--model \"$MODEL\" --manifest {q(g['manifest'])} --conc {q(str(g.get('conc', '1,16')))} {args} "
                 f"> {d}/served.jsonl 2>{d}/served.log"], [])
    if kind == "tts_tags":
        if "waiver" in g:
            return [], []
        if any((out / key / name).exists() for name in ("capture", "tags.json", "asr-raw.json")):
            die("tag gate output already has captures/reports; use a fresh --out or --score-only")
        config_path = out / key / "config.json"
        (out / key).mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(g["config"], ensure_ascii=False, indent=2) + "\n")
        cfg = q(str(config_path))
        up = [f"PLOW_URL=\"http://127.0.0.1:$PB_SERVER_PORT\" {q(py)} {sc('scripts/serve_test/eval.py')} tts "
              f"--models \"$MODEL\" --tts-concurrency 1 --tts-stream --tts-capture-only --tts-tag-config {cfg} "
              f"--out {d}/capture > {d}/capture.log 2>&1"]
        whisper = f" --model {q(g['whisper'])}" if g.get("whisper") else ""
        return up, [f"{q(py)} {sc('scripts/tts/asr_check.py')} --tag-config {cfg} --tag-capture {d}/capture "
                    f"--out {d}/tags.json{whisper} > {d}/asr.log 2>&1"]
    if kind == "tts_cer":
        steps = [f"{q(py)} {sc('scripts/tts/tts_bench.py')} --url \"http://127.0.0.1:$PB_SERVER_PORT\" --model \"$MODEL\" "
                 f"--out {d} {arm} --tag gate{i} >> {d}/bench.log 2>&1" for i, arm in enumerate(g["arms"])]
        whisper = f" --model {q(g['whisper'])}" if g.get("whisper") else ""
        return steps, [f"{q(py)} {sc('scripts/tts/asr_check.py')} {d}/gate*.wav --texts {d}/texts.json --max-cer 1{whisper} "
                       f"> {d}/asr.txt 2>{d}/asr.log"]
    if kind == "s3gen_rel_l2":
        runner = g.get("runner") or os.environ.get("CARGO_TARGET_DIR", str(REPO / "target")) + "/release/examples/packet_run"
        if not Path(runner).exists():
            die(f"{runner} missing: cargo build --release -p plowrt --features cuda --example packet_run")
        return [], [f"{q(py)} {sc('scripts/tts/s3gen_packet_check.py')} --packet {q(str(assets / 's3gen.pkt'))} "
                    f"--runner {q(runner)} "
                    f"--out {d} --skip-cer {args} "
                    f"> {d}/check.log 2>&1"]
    if kind == "vad_parity":
        runner = g.get("runner") or os.environ.get("CARGO_TARGET_DIR", str(REPO / "target")) + "/release/examples/asr_vad_check"
        if not Path(runner).exists():
            die(f"{runner} missing: cargo build --release -p plowrt --example asr_vad_check")
        return [], [f"{q(py)} {sc('scripts/asr/silero_vad_parity.py')} --packet {q(str(assets / 'silero_vad.pkt'))} "
                    f"--jit {q(g['jit'])} --manifest {q(g['manifest'])} --runner {q(runner)} --out {d} "
                    f"--threshold {float(g.get('threshold', 0.5))} "
                    f"--max-dp {float(g.get('max_dp_max', 1e-4))} --min-agree {float(g.get('agree_min', 0.999))} {args} "
                    f"> {d}/check.log 2>&1"]
    if kind == "mm_parity":
        ref = q(g["reference"])
        flags = " ".join(f"--{k.replace('_', '-')} {q(str(g[k]))}" for k in ("min_prefix", "tie_margin", "repeats", "max_new") if k in g)
        up = [f"{q(py)} {sc('scripts/mm/gate.py')} {ref}/ref.json --base \"http://127.0.0.1:$PB_SERVER_PORT\" --model \"$MODEL\" "
              f"{flags} {args} > {d}/gate.jsonl 2> {d}/gate.log"]
        media = "".join(f" --{m} {q(g['refusal_' + m])}" for m in ("image", "audio") if g.get("refusal_" + m))
        if media or g.get("compressed"):
            comp = " --compressed " + " ".join(q(p) for p in g["compressed"]) if g.get("compressed") else ""
            up.append(f"{q(py)} {sc('scripts/mm/refusals.py')} \"http://127.0.0.1:$PB_SERVER_PORT\" \"$MODEL\"{media}{comp} "
                      f"> {d}/refusals.jsonl 2>&1")
        if not g.get("encoder", True):
            return up, []
        runner = g.get("runner") or os.environ.get("CARGO_TARGET_DIR", str(REPO / "target")) + "/release/examples/mm_check"
        if not Path(runner).exists():
            die(f"{runner} missing: cargo build --release -p plowrt --features cuda --example mm_check")
        return up, [f"{q(runner)} {ref} {q(str(assets / 'model.pkt'))} --encode > {d}/mm_check.jsonl 2> {d}/mm_check.err"]
    die(f"unknown gate kind {kind}")


def gate_pre(key: str, g: dict, out: Path) -> list[str]:
    """Steps before the server starts (the GPU is free): an mm_parity HF reference not yet built."""
    if gate_kind(key) != "mm_parity":
        return []
    q = shlex.quote
    ref = Path(g["reference"])
    if (ref / "ref.json").is_file():
        return []
    missing = [k for k in ("hf_dir", "cases") if not g.get(k)] + ([] if g.get("images") or g.get("audio") else ["images/audio"])
    if missing:
        die(f"[gates.{key}] {ref}/ref.json missing and no {', '.join(missing)} to build it (scripts/mm/hf_ref.py all)")
    py = q(g.get("hf_python") or "python3")
    media = "".join(f" --image {q(p)}" for p in g.get("images", [])) + "".join(f" --audio {q(p)}" for p in g.get("audio", []))
    cases = g["cases"] if Path(g["cases"]).is_absolute() else str(REPO / g["cases"])
    return [f"{py} {q(str(REPO / 'scripts/mm/hf_ref.py'))} all --ckpt {q(g['hf_dir'])} --out {q(str(ref))}{media} "
            f"--cases {q(cases)} --max-new {int(g.get('max_new', 48))} > {q(str(out / key / 'hf_ref.log'))} 2>&1"]


def fp32_concurrencies(g: dict) -> list[int]:
    """An empty list would score nothing and pass; every arm must be a positive concurrency."""
    c = g.get("concurrency", 16)
    concs = [int(x) for x in c] if isinstance(c, list) else [int(c)]
    if not concs or any(x <= 0 for x in concs):
        die(f"[gates] concurrency must be a nonempty list of positive integers, got {c!r}")
    return concs


def fp32_capture_name(arm: str, c: int, concs: list[int]) -> str:
    """plow.json / vllm.json for the single-concurrency gate (unchanged layout); plow-c8.json for a list."""
    return arm if len(concs) == 1 else f"{arm}-c{c}"


def fp32_captures(g: dict) -> int:
    """`captures` = N plow captures per concurrency, scored as one pooled sample (one case's free-run
    flip then moves cont_decisive_frac by 1/(N * cases) instead of 1/cases)."""
    n = g.get("captures", 1)
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        die(f"[gates] captures must be a positive integer, got {n!r}")
    return n


def fp32_pool_name(arm: str, r: int) -> str:
    """The first capture keeps its name (plow.json); repeats are plow-r2, plow-r3, ..."""
    return arm if r == 0 else f"{arm}-r{r + 1}"


def fp32_peer_path(g: dict, c: int, concs: list[int], d: Path) -> tuple[Path | None, str]:
    """(peer capture for concurrency c, note). The peer is the same-concurrency vLLM capture: a
    `vllm_capture` table lacking c{c} yields None (the gate fails; a c1 peer is a different,
    quieter distribution and must not stand in), one path for several concurrencies is noted."""
    vc = g.get("vllm_capture")
    if isinstance(vc, dict):
        if f"c{c}" in vc:
            return Path(vc[f"c{c}"]), ""
        return None, f"peer at c{c} missing in vllm_capture"
    if vc:
        return Path(vc), "" if len(concs) == 1 else f"one vllm_capture for every concurrency ({Path(vc).name})"
    return d / f"{fp32_capture_name('vllm', c, concs)}.json", ""


def fp32_capture_concurrency(cap: dict, c: int, name: str) -> list[str]:
    """Why a capture is not the c{c} arm it is scored as (captures record their concurrency)."""
    rec = cap.get("concurrency")
    return [f"{name} captured at c{rec}, scored as c{c}"] if rec is not None and int(rec) != c else []


def fp32_ref_module():
    spec = importlib.util.spec_from_file_location("fp32_ref_gate", REPO / "scripts/llm/fp32_ref_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gate_score(key: str, g: dict, d: Path) -> dict:
    """{metric: value, ..., "pass": bool, "why": [...]} from the files gate_steps wrote."""
    kind = gate_kind(key)
    txt = lambda name: (d / name).read_text(errors="replace") if (d / name).is_file() else ""
    res, why = {}, []
    def lim(metric, value, key, upper=True):
        res[metric] = value
        if key in g and value is not None and (value > g[key] if upper else value < g[key]):
            why.append(f"{metric} {value:.4g} {'>' if upper else '<'} {key} {g[key]}")
    if kind == "tts_tags":
        if "waiver" in g:
            return {"pass": True, "waived": True, "why": [g["waiver"]], "evidence": g["evidence"]}
        sys.path.insert(0, str(REPO / "scripts/tts"))
        import tag_gate
        raw = d / "asr-raw.json"
        captures = list((d / "capture").glob("tts-*/capture.json"))
        if not raw.is_file() or len(captures) != 1:
            return {"pass": False, "why": ["no complete tag capture/ASR report (see capture.log/asr.log)"]}
        try:
            report = tag_gate.score(g["config"], json.loads(captures[0].read_text()), json.loads(raw.read_text()), captures[0].parent)
        except (ValueError, OSError, KeyError, TypeError) as error:
            return {"pass": False, "why": [f"invalid tag gate evidence: {error}"]}
        (d / "tags.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        return {k: report[k] for k in ("pass", "why", "n", "mode")}
    if kind == "llm_logit_parity":
        m = re.search(r"all: top1 (\d+)/(\d+) \(([\d.]+)\).*?KL mean ([\d.e+-]+) max ([\d.e+-]+)", txt("parity.md"))
        if not m:
            return dict(res, **{"pass": False, "why": ["no report (see plow.log / hf.log)"]})
        lim("top1", float(m[3]), "top1_min", upper=False)
        lim("kl_mean", float(m[4]), "kl_mean_max")
        lim("kl_max", float(m[5]), "kl_max_max")
    elif kind == "llm_fp32_ref":
        mod = fp32_ref_module()
        concs = fp32_concurrencies(g)
        n = fp32_captures(g)
        plan = [(c, [d / f"{fp32_capture_name(fp32_pool_name('plow', r), c, concs)}.json" for r in range(n)],
                 *fp32_peer_path(g, c, concs, d)) for c in concs]
        no_peer = [note for _, _, peer, note in plan if peer is None]
        if no_peer:
            return {"pass": False, "why": no_peer}
        absent = [str(p) for p in [Path(g["reference"]), *(p for _, cands, peer, _ in plan for p in (*cands, peer))]
                  if not p.is_file()]
        if absent:
            return {"pass": False, "why": [f"missing {', '.join(sorted(set(absent)))} (see plow*.log / vllm*.log)"]}
        ref = mod.load_ref(g["reference"])
        th = dict(mod.DEFAULTS, **{k: g[k] for k in mod.DEFAULTS if k in g})
        if "eos" in g:  # stop ids for a reference made before `reference` recorded them
            th["eos"] = [int(x) for x in g["eos"]]
        metrics = ("positions", "kl_mean", "kl_trim_mean", "kl_p95", "kl_p99", "kl_over", "kl_over_frac", "decisive",
                   "top1_decisive", "cont_frac", "cont_decisive_frac", "cases", "needle_acc")
        table, by_c = {}, {}
        for i, (c, cand_ps, peer_p, note) in enumerate(plan):
            cands = [json.loads(p.read_text()) for p in cand_ps]
            peer_cap = json.loads(peer_p.read_text())
            cand, vllm = mod.gate_scores(ref, cands, peer_cap, th)
            bad = mod.verdict(cand, vllm, th)
            for cp, p in zip(cands, cand_ps):
                bad += fp32_capture_concurrency(cp, c, p.name)
            bad += fp32_capture_concurrency(peer_cap, c, peer_p.name)
            why += [f"c{c}: {w}" for w in bad] if len(concs) > 1 else bad
            row = {m: cand.get(m) for m in metrics} | {"vllm_" + m: vllm.get(m) for m in metrics}
            row.update({"pass": not bad, "why": bad, "peer": str(peer_p), "captures": len(cands),
                        **({"note": note} if note else {})})
            by_c[f"c{c}"] = row
            if i == 0:  # the headline metrics stay those of the first (lowest) concurrency
                res.update({k: v for k, v in row.items() if k not in ("pass", "why", "peer", "note")})
            table[f"plow c{c}"], table[f"vllm c{c}"] = cand, vllm
        if len(concs) > 1:
            res["by_concurrency"] = by_c
        (d / "fp32_ref.md").write_text(mod.table(table) + "\n")
    elif kind == "asr_wer":
        rows = [json.loads(ln) for ln in txt("served.jsonl").splitlines() if ln.startswith("{")]
        if not rows:
            return {"pass": False, "why": ["no served_bench rows (see served.log)"]}
        if "conc" in g:
            expected = sorted(int(c) for c in str(g["conc"]).split(","))
            if sorted(r.get("conc", 0) for r in rows) != expected:
                why.append("incomplete ASR concurrency sweep")
        if any(r.get("wer") is None for r in rows):
            return {"pass": False, "why": ["missing WER in served_bench results"]}
        if all("clips" in r for r in rows):
            res["clips"] = rows[0]["clips"]
            if not res["clips"] or any(r["clips"] != res["clips"] for r in rows):
                why.append("ASR clip counts differ or are empty")
        lim("wer", max(r["wer"] for r in rows), "wer_max")
        res["errors"] = sum(r["errors"] for r in rows)
        if res["errors"]:
            why.append(f"{res['errors']} failed requests")
    elif kind == "tts_cer":
        a = txt("asr.txt")
        m = re.search(r"MEDIAN_CER=([\d.]+) n=(\d+)", a)
        if not m:
            return {"pass": False, "why": ["no CER (see bench.log / asr.log)"]}
        lim("cer_median", float(m[1]), "cer_median_max")
        res["n"] = int(m[2])
        langs = {l: float(c) for l, c in re.findall(r"LANG (\S+) median_CER=([\d.]+)", a)}
        if langs:
            res["cer_lang"] = langs
            worst = max(langs, key=langs.get)
            lim("cer_lang_worst", langs[worst], "cer_lang_max")
            res["cer_lang_worst_lang"] = worst
        failed = sum(json.loads(ln).get("failed", 0) for ln in txt("bench.log").splitlines() if ln.startswith("{"))
        if failed:
            why.append(f"{failed} failed TTS requests")
    elif kind == "s3gen_rel_l2":
        rels = [float(m[1]) for m in re.finditer(r"^\s*(?:rand|t3_)\S*\s+\d+\s.*?\|\s+([\d.e+-]+)", txt("check.log"), re.M)]
        if not rels:
            return {"pass": False, "why": ["no numerics rows (see check.log)"]}
        lim("mel_rel_l2_max", max(rels), "rel_l2_max")
    elif kind == "vad_parity":
        if not (d / "parity.json").is_file():
            return {"pass": False, "why": ["no parity.json (see check.log)"]}
        par = json.loads((d / "parity.json").read_text())
        lim("max_dp", par["max_dp"], "max_dp_max")
        lim("agree", par["agree"], "agree_min", upper=False)
        res.update(mean_dp=par["mean_dp"], flips=len(par["flips"]), frames=par["frames"], clips=len(par["clips"]))
    elif kind == "mm_parity":
        rows = [json.loads(ln) for ln in txt("gate.jsonl").splitlines() if ln.startswith("{")]
        cases = [r for r in rows if "case" in r]
        if not cases:
            return {"pass": False, "why": ["no gate.py cases (see gate.log)"]}
        res.update(cases=len(cases), cases_pass=sum(r["pass"] for r in cases),
                   prompt_tokens_equal=sum(r["prompt_tokens"] == r["hf_prompt_tokens"] for r in cases),
                   exact=sum(r["exact"] for r in cases), repeat_stable=sum(r.get("repeat_stable", r.get("repeat_equal")) for r in cases))
        lim("cases_pass", res["cases_pass"], "cases_pass_min", upper=False)
        if "cases_pass_min" not in g and res["cases_pass"] < len(cases):
            why.append("failed cases: " + ", ".join(r["case"] for r in cases if not r["pass"]))
        if any("media_collision" in r for r in rows):
            why.append("media collisions: " + ", ".join("/".join(r["media_collision"]) for r in rows if "media_collision" in r))
        if (d / "refusals.jsonl").is_file() or g.get("refusal_image") or g.get("refusal_audio") or g.get("compressed"):
            ref_rows = [json.loads(ln) for ln in txt("refusals.jsonl").splitlines() if ln.startswith("{")]
            res["refusals_pass"] = sum(r["pass"] for r in ref_rows)
            res["refusals"] = len(ref_rows)
            if not ref_rows or res["refusals_pass"] < len(ref_rows):
                why.append("refusals: " + (", ".join(r["case"] for r in ref_rows if not r["pass"]) or "none ran (see refusals.jsonl)"))
        if g.get("encoder", True):
            items = [json.loads(ln) for ln in txt("mm_check.jsonl").splitlines() if ln.startswith("{")]
            checks = [v for it in items for k, v in it.items() if isinstance(v, dict) and "pass" in v]
            res["encoder_checks_pass"] = sum(c["pass"] for c in checks)
            res["encoder_checks"] = len(checks)
            cos = [c["cosine"] for c in checks if "cosine" in c]
            if cos:
                res["encoder_cosine_min"] = min(cos)
            if not checks or res["encoder_checks_pass"] < len(checks):
                why.append("encoder parity: " + (", ".join(f"item {it['item']}" for it in items
                                                           if not all(v["pass"] for v in it.values() if isinstance(v, dict) and "pass" in v))
                                                  or "no mm_check output (see mm_check.err)"))
    res["pass"] = not why
    res["why"] = why
    return res


def cmd_gate(a: argparse.Namespace) -> None:
    with open(a.recipe, "rb") as f:
        r = tomllib.load(f)
    gates = dict(r.get("gates", {}))
    policy = recipe_common.speech_tag_policy(r, Path(a.recipe))
    notice = recipe_common.legacy_speech_tag_notice(r, Path(a.recipe))
    if notice:
        print(notice, file=sys.stderr)
        gates = {k: v for k, v in gates.items() if gate_kind(k) != "tts_tags"}
    if policy is not None:
        recipe_common.check_packet_speech_tags(Path(a.assets) / gates.get("packet", "model.pkt"), r, Path(a.recipe))
        tag_keys = [k for k in gates if gate_kind(k) == "tts_tags"] or ["tts_tags"]
        for key in tag_keys:
            if "waiver" in policy:
                print("speech_tags: WAIVED " + policy["waiver"] + "; evidence: " + "; ".join(policy["evidence"]), file=sys.stderr)
                gates[key] = {"waiver": policy["waiver"], "evidence": policy["evidence"]}
            else:
                settings = dict(gates.get(key, {}))
                settings.setdefault("languages", ["en"])
                settings.setdefault("cer_margin", .05)
                settings.setdefault("pause_tolerance_ms", 80)
                if "cer_max" not in settings and "cer_median_max" in gates.get("tts_cer", {}):
                    settings["cer_max"] = gates["tts_cer"]["cer_median_max"]
                gates[key] = settings
    if getattr(a, "tag_sweep", False) and (policy is None or "waiver" in policy):
        die("--tag-sweep needs a declared native map")
    if getattr(a, "tag_sweep", False) and a.only and not any(gate_kind(k) == "tts_tags" for k in a.only.split(",")):
        die("--tag-sweep requires tts_tags in --only")
    kinds = [k for k in gates if isinstance(gates[k], dict) and gate_kind(k)
             and (not a.only or k in a.only.split(",") or gate_kind(k) == "tts_tags")]
    if not kinds:
        die(f"{a.recipe}: no [gates.<kind>] tables ({', '.join(GATE_KINDS)})")
    assets = Path(a.assets).resolve()
    out = Path(a.out).resolve()
    target = os.environ.get("CARGO_TARGET_DIR", str(REPO / "target"))
    def x(v):  # score-only does not demand the run's env or snapshots
        return expand(str(v).replace("{assets}", str(assets)).replace("{target}", target), out, lenient=a.score_only)
    def xv(vv):  # strings, lists and one level of table (vllm_capture = { c1 = ..., c8 = ... })
        if isinstance(vv, list):
            return [xv(i) for i in vv]
        if isinstance(vv, dict):
            return {kk: xv(i) for kk, i in vv.items()}
        return x(vv) if isinstance(vv, str) else vv
    cfg = {k: {kk: xv(vv) for kk, vv in gates[k].items()} for k in kinds}
    for key in [k for k in cfg if gate_kind(k) == "tts_tags" and policy is not None and "waiver" not in policy]:
        sys.path.insert(0, str(REPO / "scripts/tts"))
        import tag_gate
        config = dict(policy=policy, settings={k: v for k, v in cfg[key].items() if k not in ("python", "env", "whisper", "timeout_s")}, mode="native-sweep" if getattr(a, "tag_sweep", False) else "gate",
                      packet_sha256=sha(assets / gates.get("packet", "model.pkt")), recipe_sha256=sha(Path(a.recipe)),
                      asr_model=cfg[key].get("whisper", "openai/whisper-large-v3-turbo"),
                      native_sweep=x(policy["native_sweep"]) if policy.get("native_sweep") else None)
        if a.score_only:
            saved = out / key / "config.json"
            if not saved.is_file():
                die("tag gate needs its captured config.json")
            recorded = json.loads(saved.read_text())
            if (recorded.get("recipe_sha256"), recorded.get("packet_sha256"), recorded.get("mode")) != (config["recipe_sha256"], config["packet_sha256"], config["mode"]):
                die("tag gate captured recipe/packet/mode differs; use a fresh --out")
            config = recorded
        else:
            runtime = Path(a.plowrt or r.get("serve", {}).get("plowrt") or Path(target) / "release/plowrt").resolve()
            config["runtime_sha256"] = sha(runtime)
        tag_gate.validate_config(config)
        cfg[key] = {**cfg[key], "config": config}
    tpu = r.get("cell", {}).get("arch", "").startswith("tpu")
    if tpu and (assets / "tpu/objects.json").is_file():
        assets = assets / "tpu"
    pkt = assets / ("objects.json" if tpu else gates.get("packet", "model.pkt"))
    # serving_comparison.py render accepts the gate only for the exact packet the Infervisor arm served,
    # so the packet hash is the one captured with the run, never the --assets of a later re-score.
    pkt_rec = out / "packet.sha256"
    if not a.score_only:
        if not pkt.exists():
            die(f"{pkt} missing")
        out.mkdir(parents=True, exist_ok=True)
        pkt_rec.write_text(sha(pkt) + "\n")
        serve = dict(r.get("serve", {}))
        env = {k: str(v) for k, v in serve.get("env", {}).items()}
        env.update(dict(kv.split("=", 1) for kv in (a.env or [])))
        full = env_with(os.environ, env)
        packet_env(r, assets, full)
        env.update({k: v for k, v in full.items() if k.startswith("PLOW_")})  # gpuq strips PLOW_*
        plowrt = Path(a.plowrt or serve.get("plowrt") or Path(target) / "release" / "plowrt").resolve()
        private_runtime(plowrt, out)
        lines = ["#!/usr/bin/env bash", "set -u", "source " + shlex.quote(str(REPO / "scripts/bench/plowbench.sh"))]
        lines += [f"export {k}={shlex.quote(v)}" for k, v in sorted(env.items())]
        before, up, down = [], [], []
        for k in kinds:
            (out / k).mkdir(exist_ok=True)
            py = x(cfg[k].get("python") or gates.get("python") or "python3")
            if tpu:
                py = shutil.which(py) or die(f"missing TPU gate interpreter {py}")
            s1, s2 = gate_steps(k, cfg[k], py, out, assets)
            # Like [[prep]].env: a gate's interpreter may need its own environment (CBX_PY must not
            # see the host PYTHONPATH's packages built for another Python).
            genv = " ".join(f"{q}={shlex.quote(x(v))}" for q, v in cfg[k].get("env", {}).items())
            pre = f"env {genv} " if genv else ""
            tag = lambda step: f"{pre}{step} || echo 'GATE_STEP_FAIL {k}'"
            if gate_kind(k) == "tts_tags" and "waiver" not in cfg[k]:
                imports = shlex.quote("import torch, transformers, jiwer, soundfile, librosa")
                before.append(f"{pre}{shlex.quote(py)} -c {imports} > {shlex.quote(str(out / k / 'deps.log'))} 2>&1 || exit 4")
            before += [tag(s) for s in gate_pre(k, cfg[k], out)]
            up += [tag(s) for s in s1]
            down += [tag(s) for s in s2]
        lines += before
        if up:
            source = ["--model", a.model] if getattr(a, "model", None) else ["--assets", str(assets)]
            if tpu:
                lib = tpu_doctor(a, assets, "serve")
                if getattr(a, "model", None):
                    source = ["--tpu-lib", lib, "--bind", "127.0.0.1", "--model", a.model]
                else:
                    ckpt = getattr(a, "checkpoint", None) or expand(r["cell"]["hf_dir"], out)
                    source = ["--tpu-lib", lib, "--bind", "127.0.0.1", "--asr-packet",
                              f'{r["name"]}={assets},checkpoint={Path(ckpt).resolve()},backend=tpu']
            lines += ["PB_SERVER_PORT=$(pb_free_port)",
                      "PB_SERVER_LOG=" + shlex.quote(str(out / "serve.log")),
                      "SERVE_EXTRA=(" + " ".join(shlex.quote(v) for v in shlex.split(serve.get("extra_args", ""))) + ")",
                      "PLOW_HSACO=" + shlex.quote(str(assets)) + " " + shlex.quote(str(out / "plowrt")) +
                      " serve " + shlex.join(source) +
                      ' --port "$PB_SERVER_PORT" "${SERVE_EXTRA[@]}" > "$PB_SERVER_LOG" 2>&1 &',
                      "PB_SERVER_PID=$!", "trap pb_serve_stop EXIT",
                      f"pb_serve_wait {int(gates.get('ready_s', 900))} || exit 3", "MODEL=$(pb_model_id)", *up,
                      "pb_serve_stop"]
        lines += down
        (out / "run.sh").write_text("\n".join(lines) + "\n")
        subprocess.run(["bash", "-n", str(out / "run.sh")], check=True)
        run_s = int(a.timeout or sum(int(cfg[k].get("timeout_s", 900)) for k in kinds) + 300)
        label = a.label or f"gate-{r.get('name', Path(a.recipe).parent.name)}"
        cmd = ["timeout", "--kill-after=30s", str(run_s), "bash", str(out / "run.sh")]
        if a.dry_run:
            print(shlex.join(cmd))
            print((out / "run.sh").read_text())
            return
        if tpu:
            tpu_job(a, label, cmd, out / "gate.log")
            rc = 0
        else:
            rc = queued(label, 1, cmd, out / "gate.log", getattr(a, "queue", None))
        print(f"gate run rc={rc}; log {out / 'gate.log'}", file=sys.stderr)
    if not out.is_dir():
        die(f"{out}: no gate run to score")
    if not pkt_rec.is_file():
        die(f"{pkt_rec} missing: the gate run did not record its packet; re-run the gate")
    packet_sha = pkt_rec.read_text().strip()
    if pkt.is_file() and sha(pkt) != packet_sha:
        die(f"{pkt} sha256 {sha(pkt)} != {packet_sha} captured in {out}; score with the gate run's --assets")
    scores = {k: gate_score(k, cfg[k], out / k) for k in kinds}
    # The packet hash does not cover the object build: carry the campaign build's object hashes and
    # effective object env so a gate names the exact objects (and flags) it qualified.
    build_rec = assets.parent / "build-record.json"
    built = json.loads(build_rec.read_text()) if build_rec.is_file() else {}
    record = dict(recipe=str(Path(a.recipe).resolve()), recipe_sha256=sha(Path(a.recipe)), assets=str(assets),
                  packet_sha256=packet_sha, objects=built.get("objects"),
                  object_env=built.get("compilation", {}).get("object_env"),
                  commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")),
                  utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), gates=scores,
                  thresholds={k: {kk: v for kk, v in gates[k].items() if kk.endswith(("_min", "_max"))} for k in kinds},
                  **{"pass": all(v["pass"] for v in scores.values())})
    if (out / "plowrt").is_file():
        record["runtime_sha256"] = sha(out / "plowrt")
    (out / "gates.json").write_text(json.dumps(record, indent=1) + "\n")
    print("| gate | result | metrics | why |\n|---|---|---|---|")
    skip = ("pass", "why", "cer_lang", "by_concurrency", "peer", "note")
    fmt = lambda v: ", ".join(f"{m}={val:.4g}" if isinstance(val, float) else f"{m}={val}"
                              for m, val in v.items() if m not in skip)
    for k, v in scores.items():
        print(f"| {k} | {'WAIVED' if v.get('waived') else 'PASS' if v['pass'] else '**FAIL**'} | {fmt(v)} | {'; '.join(v['why'])} |")
        for c, row in v.get("by_concurrency", {}).items():
            print(f"| {k} @{c} | {'PASS' if row['pass'] else '**FAIL**'} | {fmt(row)} | {'; '.join(row['why'] + ([row['note']] if row.get('note') else []))} |")
    if not record["pass"]:
        sys.exit(1)


# ---------------------------------------------------------------- ledger
def cmd_ledger(a: argparse.Namespace) -> None:
    res = Path(a.results).resolve()
    rec_path = res.parent / "run-record.json"
    if not rec_path.exists():
        die("ledger needs the run-record.json beside results.csv (a `bench` output)")
    rec = json.loads(rec_path.read_text())
    if rec.get("contended") and not a.provisional:
        die("run was contended; pass --provisional to record it as such")
    if not rec.get("gate"):
        die("run did not pass the coherence gate")
    ledger = REPO / "perf-data" / "campaign" / f"{a.cell}.csv"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    cols = [*CSV_HEADER.split(","), MEM_COL]
    new = not ledger.exists()
    if not new:
        # A ledger from before the memory column: widen it in place, old rows get an empty field.
        with open(ledger, newline="") as f:
            old_rows = list(csv.reader(f))
        if old_rows and MEM_COL not in old_rows[0]:
            with open(ledger, "w", newline="") as f:
                csv.writer(f).writerows([old_rows[0] + [MEM_COL], *[r + [""] for r in old_rows[1:]]])
    with open(ledger, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["utc", "commit", "label", "provisional", "pkt_sha", "note", *cols])
        for row in read_rows(res).values():
            w.writerow([rec["utc"], rec["commit"][:12], rec["label"], int(bool(rec.get("contended"))),
                        rec["hashes"].get("model.pkt", "")[:16], a.note, *[row.get(c) or "" for c in cols]])
    print(f"appended {len(read_rows(res))} row(s) to {ledger}")


DIST_FAULTS = re.compile(r"panicked|DeviceFault|CUDA_ERROR|refus", re.I)


def dist_tree(assets: Path, objects: Path, bundle: Path) -> dict:
    """The push inputs a pulled bundle must carry byte-for-byte: the packet-side files of `assets`
    and, when built apart, every object under `objects/`."""
    files = [(f, f.name) for pat in ("*.pkt", "*.cubin", "*.aot", "*.json", "*.jsonl") for f in sorted(assets.glob(pat))]
    if objects != assets:
        files += [(f, "objects/" + f.name) for f in sorted(objects.iterdir()) if f.is_file()]
    missing = [rel for _, rel in files if not (bundle / rel).is_file()]
    differ = [rel for f, rel in files if (bundle / rel).is_file() and sha(f) != sha(bundle / rel)]
    return dict(files=len(files), missing=missing, differ=differ)


def cmd_dist_gate(a: argparse.Namespace) -> None:
    """Release gate for one asset: `plowrt push` to a file:// registry, `plowrt load` into a clean
    PLOW_HOME, the pulled bundle equals the push input (tree + inventory), then on the GPU
    `plowrt serve --model` comes up fault-free, or with --gate the recipe's gates run against it."""
    recipe = Path(a.recipe).resolve()
    with open(recipe, "rb") as f:
        r = tomllib.load(f)
    recipe_common.speech_tag_policy(r, recipe)
    notice = recipe_common.legacy_speech_tag_notice(r, recipe)
    if notice and not a.gate:
        print(notice, file=sys.stderr)
    assets = Path(a.assets).resolve()
    objects = Path(a.objects).resolve() if a.objects else (
        assets.parent / "objects" if (assets.parent / "objects").is_dir() else assets)
    out = Path(a.out).resolve()
    home, reg = out / "home", out / "reg"
    shutil.rmtree(home, ignore_errors=True)
    shutil.rmtree(reg, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    name = a.name or recipe.parent.name
    plowrt = Path(a.plowrt or r.get("serve", {}).get("plowrt") or REPO / "target" / "release" / "plowrt").resolve()
    env = dict(os.environ, PLOW_HOME=str(home), PLOW_REGISTRY=f"file://{reg}")
    rec = dict(recipe=str(recipe), recipe_sha256=sha(recipe), assets=str(assets), objects=str(objects), name=name,
               plowrt=str(plowrt), plowrt_sha256=sha(plowrt), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               commit=git("rev-parse", "HEAD"))
    def stage(step: str, cmd: list[str]) -> None:
        rc = run(cmd, env, out / f"{step}.log")
        rec[step] = rc
        if rc:
            (out / "dist-gate.json").write_text(json.dumps({**rec, "pass": False}, indent=1) + "\n")
            die(f"dist-gate {step} rc={rc}; see {out / (step + '.log')}")
    stage("push", [str(plowrt), "push", "--recipe", str(recipe), "--assets", str(assets), "--objects", str(objects),
                   "--to", f"file://{reg}"])
    ckpt = a.checkpoint
    src = r.get("checkpoint", {})
    if not ckpt and str(src.get("source", "")).startswith("hf:"):
        ckpt = expand("{hf:" + src["source"][3:] + "@" + src["revision"] + "}", out, lenient=True)
        ckpt = None if ckpt.startswith("{hf:") else ckpt
    stage("load", [str(plowrt), "load", name, *(["--checkpoint", str(ckpt)] if ckpt else [])])
    pins = json.loads(subprocess.run([str(plowrt), "ls", "--json"], env=env, capture_output=True, text=True, check=True).stdout)
    bundle = next((Path(p["dir"]) for p in pins if p["name"] == name), None)
    if bundle is None:
        die(f"dist-gate: {name} not in the clean store after load; see {out / 'load.log'}")
    rec["bundle"] = str(bundle)
    rec["tree"] = dist_tree(assets, objects, bundle)
    inv = [subprocess.run([str(plowrt), "inventory", str(d)], env=env, capture_output=True, text=True).stdout
           for d in (assets, bundle)]
    rec["inventory_equal"] = inv[0] == inv[1] and bool(inv[0])
    why = [f"{k}: {', '.join(rec['tree'][k][:8])}" for k in ("missing", "differ") if rec["tree"][k]]
    why += [] if rec["inventory_equal"] else ["plowrt inventory differs between the push input and the pulled bundle"]
    if not why:
        if a.gate:
            gate = argparse.Namespace(recipe=str(recipe), assets=str(bundle), out=str(out / "gate"), only=a.only,
                                      plowrt=str(plowrt), env=[f"PLOW_HOME={home}", f"PLOW_REGISTRY=file://{reg}"], label=f"dist-{name}",
                                      timeout=None, dry_run=False, score_only=False, model=name, queue=a.queue,
                                      libtpu=getattr(a, "libtpu", None), checkpoint=getattr(a, "checkpoint", None))
            cmd_gate(gate)
            rec["gate"] = json.loads((out / "gate" / "gates.json").read_text()).get("pass")
            served = out / "gate" / "serve.log"
            why += [] if rec["gate"] else ["recipe gates failed; see gate/gates.json"]
        else:
            served = out / "serve.log"
            serve = r.get("serve", {})
            penv = {k: str(v) for k, v in serve.get("env", {}).items()}
            penv.update({k: v for k, v in os.environ.items() if k.startswith("PLOW_")})
            penv.update(PLOW_HOME=str(home), PLOW_REGISTRY=f"file://{reg}")  # --model resolves against the registry
            lines = ["#!/usr/bin/env bash", "set -u", "source " + shlex.quote(str(REPO / "scripts/bench/plowbench.sh"))]
            lines += [f"export {k}={shlex.quote(v)}" for k, v in sorted(penv.items())]
            lines += ["PB_SERVER_PORT=$(pb_free_port)", "PB_SERVER_LOG=" + shlex.quote(str(served)),
                      shlex.join([str(plowrt), "serve", "--model", name]) + ' --port "$PB_SERVER_PORT" > "$PB_SERVER_LOG" 2>&1 &',
                      "PB_SERVER_PID=$!", "trap pb_serve_stop EXIT",
                      f"pb_serve_wait {int(r.get('gates', {}).get('ready_s', 900))} || exit 3",
                      "echo \"SMOKE model=$(pb_model_id)\""]
            (out / "smoke.sh").write_text("\n".join(lines) + "\n")
            rc = queued(f"dist-{name}", r.get("cell", {}).get("n_gpu", 1), ["bash", str(out / "smoke.sh")], out / "smoke.log", a.queue)
            rec["smoke"] = rc
            why += [] if rc == 0 else [f"serve --model smoke rc={rc}; see smoke.log"]
        faults = len(DIST_FAULTS.findall(served.read_text(errors="replace"))) if served.is_file() else -1
        rec["faults"] = faults
        why += [] if faults == 0 else [f"serve log faults={faults}"]
    rec["pass"], rec["why"] = not why, why
    (out / "dist-gate.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"dist-gate {name}: {'PASS' if not why else 'FAIL'} " + "; ".join(why) + f"\nrecord {out / 'dist-gate.json'}", file=sys.stderr)
    if why:
        sys.exit(1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    br = sp.add_parser("block-roofline", help="CPU-only floor from one modular decode packet")
    br.add_argument("recipe"); br.add_argument("--packet", required=True)
    br.add_argument("--program", type=int, default=1, help="compiled row width, as in plowrt disasm")
    br.add_argument("--ctx", type=int, required=True); br.add_argument("--out", required=True)
    br.add_argument("--plowrt", default=str(REPO / "target/release/plowrt"))
    br.add_argument("--router-table", help="captured rank act.tab.bin; uses actual selected-expert union")
    br.add_argument("--trace", help="complete single-invocation device trace; diagnostic priorities only")
    br.add_argument("--trace-clock-hz", type=float, help="explicit calibrated trace clock, not shader clock")
    br.add_argument("--trace-run-record", help="matching block run-record.json with packet/runtime identities")
    br.set_defaults(f=cmd_block_roofline)
    bb = sp.add_parser("block-bench", help="freeze, preflight and queue a numerically gated modular block")
    bb.add_argument("recipe"); bb.add_argument("--packet"); bb.add_argument("--objects", required=True)
    bb.add_argument("--inputs", required=True); bb.add_argument("--checkpoint", required=True)
    bb.add_argument("--ctx", type=int); bb.add_argument("--out", required=True)
    bb.add_argument("--repeat", type=int, default=30); bb.add_argument("--warmup", type=int, default=5)
    bb.add_argument("--plowrt", default=str(REPO / "target/release/plowrt"))
    bb.add_argument("--queue"); bb.set_defaults(f=cmd_block_bench)
    bb.add_argument("--libtpu"); bb.add_argument("--packet-bench"); bb.add_argument("--program")
    bb.add_argument("--state-bindings", help="initialize all TPU block state tensors from a JSON map before warmup")
    bb.add_argument("--chain-hidden", action="store_true", help="also time dependent hidden-to-hidden TPU launches with explicit step bindings")
    bb.add_argument("--bindings", action="store_true", help="TPU block step inputs as a JSON map of tensor names to raw files")
    bb.add_argument("--control-objects", help="TPU control object set at the same block shape for interleaved A/B")
    bb.add_argument("--control-bench", help="TPU control packet_bench for four interleaved runs")
    bb.add_argument("--reference", help="independent .f32 oracle or bit-exact BF16 reference")
    bb.add_argument("--max-relative-l2", type=float, help="FP32 oracle error limit")
    bb.add_argument("--ceilings")
    bb.add_argument("--trace", action="store_true", help="record device traces; instrumented timings are diagnostic only")
    bb.add_argument("--dstep-log", action="store_true", help="log host phase timings; diagnostic only, not A/B evidence")
    ba = sp.add_parser("block-ab", help="freeze and compare four block arms in one quiet GPU lease")
    ba.add_argument("recipe"); ba.add_argument("--control-build", required=True)
    ba.add_argument("--treatment-build", required=True); ba.add_argument("--inputs", required=True)
    ba.add_argument("--checkpoint", required=True); ba.add_argument("--ctx", type=int, required=True)
    ba.add_argument("--out", required=True); ba.add_argument("--note", required=True)
    ba.add_argument("--repeat", type=int, default=300); ba.add_argument("--warmup", type=int, default=30)
    ba.add_argument("--plowrt", default=str(REPO / "target/release/plowrt"))
    ba.add_argument("--queue", default="/tmp/plow-gpuq")
    ba.add_argument("--quiet-lock", default="/tmp/plow-campaign-quiet.lock")
    ba.add_argument("--require-bitwise", action="store_true", help="reject any control/candidate output difference")
    ba.add_argument("--routed-reference", help="passed pinned routed audit; validate atomic repeats before scoring")
    ba.set_defaults(f=cmd_block_ab)
    sb = sp.add_parser("serve-bench", help="freeze and queue plow or vLLM 0.29 with the same Docker client")
    sb.add_argument("recipe"); sb.add_argument("--server", choices=["plow", "vllm"], required=True)
    sb.add_argument("--assets"); sb.add_argument("--objects")
    sb.add_argument("--out", required=True); sb.add_argument("--in-lens"); sb.add_argument("--concs")
    sb.add_argument("--nprompt", type=int); sb.add_argument("--env", action="append", metavar="K=V")
    sb.add_argument("--plowrt", default=str(REPO / "target/release/plowrt"))
    sb.add_argument("--queue"); sb.add_argument("--dry-run", action="store_true")
    sb.add_argument("--quality-lens", help="comma-separated exact needle contexts, run before timing")
    sb.add_argument("--stream-concurrency", type=int, help="paced, concurrent Realtime sessions on the cohosted models")
    sb.add_argument("--stream-clips", type=int); sb.add_argument("--vad-packet")
    sb.add_argument("--peer-url", help="existing peer ASR server"); sb.add_argument("--peer-models", help="comma-separated peer aliases")
    sb.add_argument("--checkpoint"); sb.add_argument("--manifest"); sb.add_argument("--libtpu")
    sb.add_argument("--cohost", nargs=3, action="append", metavar=("MODEL", "OBJECTS", "CHECKPOINT"))
    sb.add_argument("--bucket-metrics", action="store_true", help="capture TPU ASR decoder rung occupancy around each traffic cell")
    sb.add_argument("--traffic", default="burst,sustained,random"); sb.add_argument("--model-weights")
    sb.add_argument("--arrival-rate", type=float, default=16.); sb.add_argument("--repeats", type=int, default=2)
    sb.add_argument("--slo-ms", type=float, default=1000.); sb.add_argument("--seed", type=int, default=1)
    sb.set_defaults(f=cmd_serve_bench)
    b = sp.add_parser("build"); b.add_argument("recipe"); b.add_argument("--out", required=True)
    b.add_argument("--env", action="append", metavar="K=V", help="one-variable override for the emit env; recorded")
    b.add_argument("--object-env", action="append", metavar="K=V", help="object-build-only env over [objects.env]: *_FLAGS append, other keys replace; recorded")
    b.add_argument("--rung-env", action="append", metavar="PHASE:ROWS:K=V",
                   help="per-rung override of a rung-eligible emit knob over [emit.rung_env], e.g. prefill:128:PLOW_NO_GLU_FUSE=0; recorded")
    b.add_argument("--no-probe", action="store_true", help="skip the leased cuBLASLt algorithm probe even with the GPU present")
    b.add_argument("--leased", action="store_true", help="the probe runs inside the caller's GPU lease (a gpuq job)")
    b.add_argument("--plowrt", help="plowrt the probe serves with (default [serve].plowrt, else target/release/plowrt)")
    b.add_argument("--store-cell", help="tune-store SKU cell for the probe (default: [target].sku folded, e.g. h100-sxm5)")
    b.add_argument("--hf-dir", help="checkpoint snapshot on this host, replacing [cell].hf_dir; recorded")
    b.add_argument("--block", metavar="L[..R]", help="emit only layers [L, R) as a block packet (block_run), "
                   "same emit env/objects/routes as the recipe; recorded")
    b.add_argument("--queue", help="gpuq root for the GPU job")
    b.add_argument("--decode-slots", type=int, help="independent requests in a TPU one-token decoder block")
    b.add_argument("--decoder-rows", type=int, help="emit this decoder row count for a TPU ASR --block")
    b.add_argument("--audio-rows", type=int, help="cross-attention memory length for a TPU ASR decoder block")
    b.add_argument("--libtpu"); b.set_defaults(f=cmd_build)
    nb = sp.add_parser("nv-block-ab", help="NVIDIA four-arm single-block A/B in one queued lease (block_run)")
    nb.add_argument("--control", required=True, help="production block assets (campaign.py build --block)")
    nb.add_argument("--treatment", required=True, help="candidate block assets")
    nb.add_argument("--verb", choices=["bench", "prefill-bench"], default="bench")
    nb.add_argument("--args", required=True, help='block_run arguments, e.g. "--batch 1,8 --ctx 4096 --iters 200"')
    nb.add_argument("--env", action="append", metavar="K=V", help="exported for every arm; recorded")
    nb.add_argument("--block-run", default=str(Path(os.environ.get("CARGO_TARGET_DIR", REPO / "target")) / "release/examples/block_run"))
    nb.add_argument("--plowrt", default=str(Path(os.environ.get("CARGO_TARGET_DIR", REPO / "target")) / "release/plowrt"),
                    help="plowrt used for the treatment packet's disassembly (floor)")
    nb.add_argument("--ceilings", help="calibrate_ceilings.py output (else registry, marked NOT calibrated)")
    nb.add_argument("--router-table", help="router_table.py output for MoE blocks")
    nb.add_argument("--out", required=True); nb.add_argument("--note", required=True)
    nb.add_argument("--queue", default="/tmp/plow-gpuq")
    nb.add_argument("--quiet-lock", default="/tmp/plow-campaign-quiet.lock")
    nb.add_argument("--dry-run", action="store_true", help="freeze and write run.sh, do not submit")
    nb.set_defaults(f=cmd_nv_block_ab)
    q = sp.add_parser("qualify", help="Lean receipt/media qualification of a bundle (plowc qualify)")
    q.add_argument("--assets", required=True); q.add_argument("--out", help="report (default <assets>/../lean-qualification.json)")
    q.add_argument("--strict", action="store_true", help="exit non-zero unless every packet qualifies")
    q.set_defaults(f=cmd_qualify)
    s = sp.add_parser("serve"); s.add_argument("recipe"); s.add_argument("--assets", required=True)
    s.add_argument("--profile", required=True, help="serving policy from [bench.profiles.*] (e.g. realtime, high_concurrency)")
    s.add_argument("--port", type=int, default=8080); s.add_argument("--plowrt", help="plowrt binary (default target/release/plowrt)")
    s.add_argument("--env", action="append", metavar="K=V", help="host-specific or policy override, e.g. PLOW_LIBCUDA=...")
    s.add_argument("--dry-run", action="store_true", help="print the env and command, do not start")
    s.set_defaults(f=cmd_serve)
    n = sp.add_parser("bench"); n.add_argument("recipe"); n.add_argument("--assets", required=True); n.add_argument("--out", required=True)
    n.add_argument("--concs"); n.add_argument("--in-lens"); n.add_argument("--label"); n.add_argument("--reference")
    n.add_argument("--nprompt", type=int, help="prompts per cell, overriding the recipe/profile")
    n.add_argument("--prefix-pct", type=int, help="percent of each input_len shared as a prefix by every request (see PREFIX_PCT); recorded")
    n.add_argument("--dataset-args", help="replaces the client's random-dataset block (see bench_plowrt_serve.sh DATASET_ARGS); recorded")
    n.add_argument("--quiet-lock", metavar="FILE", help="hold this lock exclusively for the bench session, inside the GPU lease (scripts/bench/quietx.sh; builds take it shared via quiets.sh)")
    n.add_argument("--env", action="append", metavar="K=V", help="one-variable override for the server env; recorded")
    n.add_argument("--profile", help="named workload from [bench.profiles.*] (e.g. realtime, throughput)")
    n.add_argument("--queue", default=QUEUE, help="gpuq root for the GPU job")
    n.set_defaults(f=cmd_bench)
    pr = sp.add_parser("probe"); pr.add_argument("recipe"); pr.add_argument("--assets", required=True)
    pr.add_argument("--store-cell", help="tune-store SKU cell under tuning/nvidia/<arch>/ (default: [target].sku folded)")
    pr.add_argument("--label"); pr.add_argument("--force", action="store_true"); pr.add_argument("--plowrt")
    pr.add_argument("--leased", action="store_true", help="the caller holds the GPU lease (a gpuq job): no nested gpulease")
    pr.add_argument("--env", action="append", metavar="K=V"); pr.add_argument("--queue", default=QUEUE, help="gpuq root for the GPU job"); pr.set_defaults(f=cmd_probe)
    ce = sp.add_parser("cert"); ce.add_argument("--knob", required=True); ce.add_argument("--job", required=True)
    ce.add_argument("--cell", required=True, help="cell name used in rung digests, e.g. gemma4-12b.h100.bf16")
    for arm in ("ctrl", "ctrl2", "treat", "treat2"):
        ce.add_argument(f"--{arm}", required=True, help=f"bench run dir of the {arm} arm")
    ce.add_argument("--knob-delta", action="append", metavar="K=V"); ce.add_argument("--numeric", action="store_true")
    ce.add_argument("--neutral", action="append", metavar="METRIC", help="metric expected unchanged (e.g. tpot_ms)")
    ce.add_argument("--neutral-evidence"); ce.add_argument("--fact", action="append")
    ce.add_argument("--out", required=True, help="work dir for ledger.jsonl and request.json"); ce.set_defaults(f=cmd_cert)
    c = sp.add_parser("compare"); c.add_argument("results"); c.add_argument("reference")
    c.add_argument("--roofline", action="store_true", help="display roofline analysis alongside comparison")
    c.add_argument("--recipe", help="optional recipe path to use for roofline geometry")
    c.set_defaults(f=cmd_compare)
    rp = sp.add_parser("report", help="strict final Infervisor vs baseline report from two llm_grid result dirs")
    rp.add_argument("--baseline"); rp.add_argument("--infervisor", required=True)
    rp.add_argument("--gate", help="gates.json from `gate --only llm_fp32_ref` on the served packet")
    rp.add_argument("--out", required=True); rp.add_argument("--cells")
    rp.add_argument("--baseline-provenance"); rp.add_argument("--infervisor-provenance")
    rp.add_argument("--asr-run", action="append", metavar="LABEL=DIR", help="another traffic mix on the same server, models and audio")
    rp.add_argument("--asr-gate", action="append", metavar="MODEL=JSON", help="accuracy gate on the served model object set")
    rp.add_argument("--asr-control-floor", action="append", metavar="MODEL=JSON", help="same-point control block timing")
    rp.add_argument("--asr-roofline", action="append", metavar="MODEL=JSON", help="absolute ASR report with calibrated block timings")
    rp.set_defaults(f=cmd_report)
    rf = sp.add_parser("roofline"); rf.add_argument("recipe"); rf.add_argument("--results"); rf.set_defaults(f=cmd_roofline)
    lp = sp.add_parser("loop"); lp.add_argument("recipe"); lp.add_argument("--out"); lp.add_argument("--profile")
    lp.add_argument("--concs"); lp.add_argument("--in-lens"); lp.add_argument("--label"); lp.add_argument("--reference")
    lp.add_argument("--env", action="append", metavar="K=V"); lp.add_argument("--no-probe", action="store_true")
    lp.add_argument("--skip-doctor", action="store_true"); lp.add_argument("--queue", default=QUEUE, help="gpuq root for the GPU job"); lp.set_defaults(f=cmd_loop)
    sw = sp.add_parser("sweep"); sw.add_argument("recipe"); sw.add_argument("--param", required=True)
    sw.add_argument("--values", required=True, help="comma-separated list of parameter values")
    sw.add_argument("--out"); sw.add_argument("--profile"); sw.add_argument("--concs"); sw.add_argument("--in-lens")
    sw.add_argument("--reference"); sw.add_argument("--env", action="append", metavar="K=V")
    sw.set_defaults(f=cmd_sweep)
    rs = sp.add_parser("rung-sweep", help="per-rung choice of one rung-eligible emit knob (build|run|score|verify)")
    rs.add_argument("recipe"); rs.add_argument("--knob", required=True, help="env name, e.g. PLOW_NO_GLU_FUSE")
    rs.add_argument("--values", required=True, help="comma-separated values, e.g. 0,1")
    rs.add_argument("--out", required=True); rs.add_argument("--stage", required=True, choices=("build", "run", "score", "verify"))
    rs.add_argument("--rungs", help="comma-separated prefill rows to time (default: every bucket)")
    rs.add_argument("--reference-build", help="existing campaign build of the unchanged recipe (default: build it)")
    rs.add_argument("--hf-dir"); rs.add_argument("--env", action="append", metavar="K=V", help="emit env for every build")
    rs.add_argument("--reps", type=int, default=6, help="packed prefill reps per run (rep 0 = capture, dropped)")
    rs.add_argument("--blocks", type=int, default=2, help="ABBA blocks per rung (even)")
    rs.add_argument("--timeout", type=int, default=600, help="per step_bench run, s")
    rs.add_argument("--step-bench", help="step_bench binary (default $CARGO_TARGET_DIR/release/examples/step_bench)")
    rs.add_argument("--run-env", action="append", metavar="K=V", help="env for every run (runtime libs, PLOW_LIVE_CTX, ...)")
    rs.add_argument("--no-serve-env", action="store_true", help="do not export the recipe's packet serve defaults to the runs")
    rs.add_argument("--kl-max", type=float, help="fail a non-bitwise arm whose KL(ref||arm) max exceeds this")
    rs.add_argument("--top1-min", type=float, help="fail a non-bitwise arm whose top-1 agreement is below this")
    rs.add_argument("--roofline", help="calibrated roofline record for the swept rungs (required for a qualified label)")
    rs.add_argument("--library-resources", help="library-kernel (cuBLASLt) resource record (required for a qualified label)")
    rs.add_argument("--cuobjdump"); rs.set_defaults(f=cmd_rung_sweep)
    ga = sp.add_parser("gate", help="run the recipe's [gates] (accuracy) in one lease and score them")
    ga.add_argument("recipe"); ga.add_argument("--assets", required=True); ga.add_argument("--out", required=True)
    ga.add_argument("--only", help="comma-separated gate kinds")
    ga.add_argument("--plowrt", help="plowrt binary (default [serve].plowrt, else $CARGO_TARGET_DIR/release/plowrt)")
    ga.add_argument("--env", action="append", metavar="K=V", help="server env override")
    ga.add_argument("--label"); ga.add_argument("--timeout", type=int, help="run timeout inside the lease, s")
    ga.add_argument("--dry-run", action="store_true", help="write and print run.sh; no lease")
    ga.add_argument("--libtpu"); ga.add_argument("--checkpoint")
    ga.add_argument("--model", help="serve this pulled model (`serve --model`, store at $PLOW_HOME) instead of --assets")
    ga.add_argument("--queue", help="gpuq root for the GPU job")
    ga.add_argument("--tag-sweep", action="store_true", help="tts_tags mode: position x native tag x language x >=5 seeds; strict mean CER improvement")
    ga.add_argument("--score-only", action="store_true", help="re-score an existing --out dir")
    ga.set_defaults(f=cmd_gate)
    dg = sp.add_parser("dist-gate", help="push -> load into a clean PLOW_HOME -> bundle == push input -> serve --model (smoke or --gate)")
    dg.add_argument("recipe"); dg.add_argument("--assets", required=True); dg.add_argument("--out", required=True)
    dg.add_argument("--objects", help="object dir pushed with the bundle (default <assets>/../objects, else --assets)")
    dg.add_argument("--plowrt", help="plowrt binary (default [serve].plowrt, else target/release/plowrt)")
    dg.add_argument("--checkpoint", help="HF snapshot for load (default the recipe's [checkpoint] hf: pin in the HF cache)")
    dg.add_argument("--name", help="registry model name (default the recipe's directory name)")
    dg.add_argument("--gate", action="store_true", help="run the recipe's [gates] against serve --model instead of the smoke")
    dg.add_argument("--only", help="comma-separated gate kinds (with --gate)")
    dg.add_argument("--queue", default=QUEUE, help="gpuq root for the GPU job"); dg.set_defaults(f=cmd_dist_gate)
    l = sp.add_parser("ledger"); l.add_argument("results"); l.add_argument("--cell", required=True); l.add_argument("--note", required=True)
    l.add_argument("--provisional", action="store_true"); l.set_defaults(f=cmd_ledger)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
