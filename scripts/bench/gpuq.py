#!/usr/bin/env python3
"""Persistent FIFO for campaign GPU jobs; gpulease owns device locks and audits.

The `aws` pool (Trainium) runs jobs side by side, one per free chip; other pools run one job at a time.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import platform
import signal
import sys
import time
import uuid

REPO = Path(__file__).resolve().parents[2]
LEASE = REPO / "perf-data/tools/gpulease"
# Seconds gpulease waits for the cards; a job queued behind a serving lease outlasts gpulease's own 1800 s default.
LEASE_TIMEOUT = 14400


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def gpu_count(vendor=None):
    """Cards in the vendor's pool as gpulease counts them (nvidia-smi -L lines; one amd-smi process entry per GPU)."""
    if vendor == "aws":
        return len(list(Path("/dev").glob("neuron[0-9]*"))) or None
    if Path("/dev/nvidiactl").exists() and vendor != "amd":
        smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        return None if smi.returncode else len(smi.stdout.splitlines())
    if Path("/dev/kfd").exists() and vendor != "nvidia":
        smi = subprocess.run(["amd-smi", "process", "--json"], capture_output=True, text=True)
        try:
            return None if smi.returncode else len([e for e in json.loads(smi.stdout) if "gpu" in e])
        except (ValueError, TypeError):
            return None
    return None


def tenant_blocks(audit, ngpu, vendor=None):
    """True unless `ngpu` cards are free of foreign processes (gpulease leases around them)."""
    if audit.strip() == "GPU: no foreign compute procs":
        return False
    total = gpu_count(vendor)
    if not total:
        return True
    busy = {line.split(":")[0] for line in audit.splitlines() if line.startswith("gpu")}
    return ngpu >= total or total - len(busy) < ngpu


def wait_process(child, cancellation):
    stopping = False
    while True:
        if cancellation.exists() and not stopping:
            child.terminate()
            stopping = True
        try:
            return child.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass


def wait_job(path, runner):
    cancellation = path.with_suffix(".cancel")
    interrupted = 0
    def stop(signum, frame):
        nonlocal interrupted
        interrupted = signum
        cancellation.touch()
    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    offset = 0
    try:
        while True:
            job = json.loads(path.read_text())
            log = path.with_suffix(".log")
            if log.exists():
                with log.open() as stream:
                    stream.seek(offset)
                    output = stream.read()
                    offset = stream.tell()
                if output:
                    print(output, end="", flush=True)
            if job["state"] in ("done", "failed", "cancelled"):
                rc = job.get("rc", 0)
                return 128 + interrupted if interrupted else (128 - rc if rc < 0 else rc)
            if runner.poll() not in (None, 0):
                cancellation.touch()
                return runner.returncode
            time.sleep(0.5)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def run_job(root, path, job):
    metal = platform.system() == "Darwin"
    cancellation = path.with_suffix(".cancel")
    vendor = ["--vendor", job["vendor"]] if job.get("vendor") else []
    devices = job.get("devices")
    with (root / (path.stem + ".log")).open("ab") as log:
        # The runner outlives submitters; a later job must not inherit the first job's Plow knobs.
        child_env = {key: value for key, value in os.environ.items() if not key.startswith("PLOW_")}
        child_env["GPU_LEASE_TIMEOUT"] = str(job.get("lease_timeout", LEASE_TIMEOUT))
        # Metal has no SMI process audit or gpulease/flock utility.
        # Share an advisory lock across queue roots on this Mac.
        metal_lock = None
        if metal:
            metal_lock = open("/tmp/plow-metal-gpu.lock", "a")
            fcntl.flock(metal_lock, fcntl.LOCK_EX)
        lease = ["--devices", devices] if devices else [*vendor, "-n", str(job["ngpu"])]
        command = job["command"] if metal else [str(LEASE), *lease, job["label"], *job["command"]]
        try:
            child = subprocess.Popen(command,
                                     cwd=job["cwd"], env=child_env, stdout=log, stderr=subprocess.STDOUT)
        except OSError as error:
            log.write(f"gpuq: did not start: {error}\n".encode())
            job.update(state="failed", rc=127, finished=time.time())
            return save(path, job)
        job["pid"] = child.pid
        save(path, job)
        rc = wait_process(child, cancellation) if job.get("wait") else child.wait()
        if metal_lock is not None:
            metal_lock.close()
    state = "cancelled" if cancellation.exists() else "done" if rc == 0 else "failed"
    job.update(state=state, rc=rc, finished=time.time())
    save(path, job)


def named_devices(job):
    return set(filter(None, (job.get("devices") or "").split(",")))


def work(root):
    render_nodes = list(Path("/dev/dri").glob("renderD*"))
    if Path("/dev/kfd").exists() and (not render_nodes or not all(os.access(p, os.R_OK | os.W_OK) for p in render_nodes)):
        raise SystemExit("queue runner needs render-device access; enter the render group before submit")
    with (root / "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        idle = time.monotonic()
        pool, running = ThreadPoolExecutor(max_workers=gpu_count("aws") or 1), {}
        while time.monotonic() - idle < 1800:
            for job in [job for job in running if job.done()]:
                del running[job]
                job.result()
            pending = []
            for path in sorted(root.glob("*.json")):
                job = json.loads(path.read_text())
                if job["state"] == "queued":
                    pending.append((path, job))
            if not pending:
                if running:
                    idle = time.monotonic()
                time.sleep(1)
                continue
            idle = time.monotonic()
            # Do not run a benchmark alongside a server that bypassed the lease locks.
            metal = platform.system() == "Darwin"
            # A job whose chip is taken waits here: in the pool it would hold the place of one whose chip is free.
            taken = set().union(*running.values())
            ready = [(path, job) for path, job in pending
                     if path.with_suffix(".cancel").exists() or not taken & named_devices(job)]
            if not ready:
                time.sleep(1)
                continue
            path, job = ready[0]
            cancellation = path.with_suffix(".cancel")
            if cancellation.exists():
                job.update(state="cancelled", rc=0, finished=time.time())
                save(path, job)
                continue
            # Mixed NVIDIA+AMD box: gpulease keeps one pool per vendor and refuses a lease without one.
            vendor = ["--vendor", job["vendor"]] if job.get("vendor") else []
            # Named cards (possibly both vendors): gpulease waits for exactly those and audits them.
            devices = job.get("devices")
            audit = None if metal or devices else subprocess.run([str(LEASE), *vendor, "--audit"], capture_output=True, text=True)
            if audit is not None and (audit.returncode or tenant_blocks(audit.stdout, job["ngpu"], job.get("vendor"))):
                time.sleep(5)
                continue
            job.update(state="running", runner_pid=os.getpid(), started=time.time())
            save(path, job)
            if job.get("vendor") == "aws":
                running[pool.submit(run_job, root, path, job)] = named_devices(job)
                continue
            run_job(root, path, job)
            idle = time.monotonic()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--vendor", choices=["nvidia", "amd", "aws"], default=os.environ.get("GPU_LEASE_VENDOR") or None,
                        help="lease pool: nvidia or amd on a mixed box, aws for Trainium chips; default queue root /tmp/plow-gpuq.<vendor>")
    parser.add_argument("--devices", help="exact cards, e.g. nvidia:0,amd:1 (either vendor or both) or aws:3; "
                        "the ngpu argument must equal their count; default queue root /tmp/plow-gpuq.devices")
    sub = parser.add_subparsers(dest="action", required=True)
    submit = sub.add_parser("submit")
    submit.add_argument("--enqueue-only", action="store_true",
                        help="queue for a host runner without starting a local runner")
    submit.add_argument("--wait", action="store_true",
                        help="stay in the foreground, stream logs, return the job's status; signals cancel the job")
    submit.add_argument("label")
    submit.add_argument("ngpu", type=int)
    submit.add_argument("command", nargs=argparse.REMAINDER)
    sub.add_parser("run")
    sub.add_parser("status")
    args = parser.parse_args()
    if args.devices and args.devices.startswith("aws:"):
        args.vendor = "aws"
    pool = args.vendor if args.vendor == "aws" else "devices" if args.devices else args.vendor
    root = (args.root or Path("/tmp/plow-gpuq" + (f".{pool}" if pool else ""))).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.action == "run":
        work(root)
    elif args.action == "status":
        for path in sorted(root.glob("*.json")):
            print(path.stem, json.loads(path.read_text()))
    else:
        in_nix = os.environ.get("ROCM_PATH") or (platform.system() == "Darwin" and os.environ.get("IN_NIX_SHELL"))
        if not in_nix and os.environ.get("PLOW_CAMPAIGN_NO_NIX") != "1":
            parser.error("submit inside nix develop (hand-built box without nix: PLOW_CAMPAIGN_NO_NIX=1)")
        if platform.system() == "Darwin" and args.ngpu != 1:
            parser.error("Metal uses one shared device")
        if args.ngpu < 1 or not args.command:
            parser.error("submit needs a positive GPU count and a command")
        if args.devices and len(args.devices.split(",")) != args.ngpu:
            parser.error("--devices names a different number of cards than ngpu")
        try:
            lease_timeout = int(os.environ.get("GPU_LEASE_TIMEOUT", LEASE_TIMEOUT))
        except ValueError:
            parser.error("GPU_LEASE_TIMEOUT must be whole seconds")
        job_id = f"{time.time_ns()}-{uuid.uuid4().hex[:8]}"
        save(root / (job_id + ".json"), dict(state="queued", label=args.label, ngpu=args.ngpu,
             command=args.command, cwd=os.getcwd(), submitted=time.time(), lease_timeout=lease_timeout,
             vendor=args.vendor, devices=args.devices, wait=args.wait))
        runner = None
        if not args.enqueue_only:
            with (root / "runner.log").open("ab") as log:
                runner = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--root", str(root), "run"],
                                          stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                          start_new_session=True)
        print(job_id, flush=True)
        if args.wait:
            sys.exit(wait_job(root / (job_id + ".json"), runner))


if __name__ == "__main__":
    main()
