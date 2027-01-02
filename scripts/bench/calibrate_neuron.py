#!/usr/bin/env python3
"""Measure a Trainium2 chip: FP8 decoding and overflow, matmul and HBM rates, loop and interpreter cost.

  calibrate_neuron.py --out core.json          one NeuronCore: dtypes, rates, HBM read, loop cost
  calibrate_neuron.py --chip --out chip.json   the 8 cores of one chip at once: HBM read only
  calibrate_neuron.py --collectives --out c.json   the chip's cores exchanging decode-sized tensors
  calibrate_neuron.py --sim --compile          no device: simulator values, NEFF builds only

The Neuron counterpart of calibrate_ceilings.py. Run it on an otherwise idle chip, picked with
NEURON_RT_VISIBLE_CORES (--chip needs the chip's whole range, e.g. 0-7; a gpuq lease sets it). Needs nki >= 0.8 and
neuronx-cc. Kernels compile under $TMPDIR."""

import json, os, subprocess, sys, time

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")
# NKI runs `neuronx-cc` by name; it is installed beside this interpreter.
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
os.environ.setdefault("NKI_LNC1_SHARED_HBM", "1")
import numpy as np, ml_dtypes as md
import nki, nki.language as nl, nki.isa as nisa

SIM = "--sim" in sys.argv
OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
CHIP = "--chip" in sys.argv
COLLECTIVES = "--collectives" in sys.argv
REC = {}
run = (lambda k: nki.simulate(k)) if SIM else (lambda k: lambda *a, **kw: nki.execute(k, *a, **kw))
E4, E4FN, E5, BF = md.float8_e4m3, md.float8_e4m3fn, md.float8_e5m2, md.bfloat16
NL = {E4: nl.float8_e4m3, E5: nl.float8_e5m2, BF: nl.bfloat16, np.float32: nl.float32}


# P1: what the vector engine thinks each FP8 byte means.
def k_cast(x):
    out = nl.ndarray((128, 16), dtype=nl.float32, buffer=nl.shared_hbm)
    t = nl.ndarray((128, 16), dtype=x.dtype, buffer=nl.sbuf)
    r = nl.ndarray((128, 16), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x)
    nisa.tensor_copy(dst=r, src=t, engine=nisa.engine.vector)
    nisa.dma_copy(dst=out, src=r)
    return out


# P2: what the vector engine writes when FP32 is narrowed to FP8 (rounding and overflow).
def k_narrow(x, e5=False):
    dt = nl.float8_e5m2 if e5 else nl.float8_e4m3
    out = nl.ndarray((128, 16), dtype=dt, buffer=nl.shared_hbm)
    t = nl.ndarray((128, 16), dtype=nl.float32, buffer=nl.sbuf)
    r = nl.ndarray((128, 16), dtype=dt, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x)
    nisa.tensor_copy(dst=r, src=t, engine=nisa.engine.vector)
    nisa.dma_copy(dst=out, src=r)
    return out


# P3/P4: matmul, any legal dtype pair; double=True is the K=256 FP8 mode. y = a.T @ b.
# reps/unroll > 1 is the rate measurement: each pass loads, runs `unroll` matmuls and evicts, because
# neuronx-cc rejects a PSUM tile that stays live across a run-time loop (SBUF tiles may).
def k_mm(a, b, double=False, reps=1, unroll=1):
    out = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.shared_hbm)
    sh = ((128, 2, 128), (128, 2, 512)) if double else ((128, 128), (128, 512))
    mode = nisa.matmul_perf_mode.double_row if double else nisa.matmul_perf_mode.none

    def body(i):
        sa = nl.ndarray(sh[0], dtype=a.dtype, buffer=nl.sbuf)
        sb = nl.ndarray(sh[1], dtype=b.dtype, buffer=nl.sbuf)
        so = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
        ps = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
        nisa.dma_copy(dst=sa, src=a)
        nisa.dma_copy(dst=sb, src=b)
        for j in range(unroll):
            nisa.nc_matmul(dst=ps, stationary=sa, moving=sb, accumulate=(j > 0), perf_mode=mode)
        nisa.tensor_copy(dst=so, src=ps)
        nisa.dma_copy(dst=out, src=so)

    if reps > 1:
        nl.fori_loop(0, reps, body)
    else:
        body(0)
    return out


# P5: loop whose trip count is read from a tensor at run time (padding-free KV and MoE blocks).
def k_dyn(n, x):
    out = nl.ndarray((128, 16), dtype=nl.float32, buffer=nl.shared_hbm)
    t = nl.ndarray((128, 16), dtype=nl.float32, buffer=nl.sbuf)
    acc = nl.ndarray((128, 16), dtype=nl.float32, buffer=nl.sbuf)
    cnt = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x)
    nisa.dma_copy(dst=cnt, src=n)
    nisa.memset(acc, 0.0)
    ub = nisa.scalar_load(cnt)

    def body(i):
        nisa.tensor_tensor(acc, acc, t, nl.add)

    nl.fori_loop(0, ub, body)
    nisa.dma_copy(dst=out, src=acc)
    return out


fails = []


def step(name, fn):
    t = time.time()
    try:
        msg = fn()
        REC[name] = str(msg)
        print(f"[{name}] {msg}  ({time.time() - t:.1f}s)", flush=True)
    except Exception as e:
        fails.append(name)
        print(f"[{name}] ERROR {type(e).__name__}: {str(e)[:600]}", flush=True)


def p1(dt, label):
    codes = np.tile(np.arange(256, dtype=np.uint8), 8).reshape(128, 16)
    got = np.asarray(run(k_cast)(codes.view(dt))).reshape(-1)[:256]
    want = np.arange(256, dtype=np.uint8).view(dt).astype(np.float32)
    bad = [i for i in range(256) if not (got[i] == want[i] or (np.isnan(got[i]) and np.isnan(want[i])))]
    top = {hex(c): float(got[c]) for c in range(0x76, 0x80)}
    return f"{label}: {256 - len(bad)}/256 codes match ml_dtypes; mismatches {[hex(i) for i in bad][:12]}; top codes {top}"


def p2(e5):
    v = np.array(
        [0, 1, 1.0625, 1.1875, 224, 232, 240, 247.9, 248, 256, 448, 1e6, -300, 2**-9, 2**-10, 3 * 2**-11],
        np.float32,
    )
    got = np.asarray(run(k_narrow)(np.tile(v, (128, 1)), e5=e5))[0].astype(np.float32)
    return ("E5M2 " if e5 else "E4M3 ") + str({float(a): float(b) for a, b in zip(v, got)})


rng = np.random.default_rng(0)


def rnd(dt, shape, scale):
    return (rng.standard_normal(shape).clip(-3.9, 3.9) * scale).astype(np.float32).astype(dt)


def mm(da, db, double):
    sh = ((128, 2, 128), (128, 2, 512)) if double else ((128, 128), (128, 512))
    scale = {E4: 60.0, E5: 60.0}
    a, b = rnd(da, sh[0], scale.get(da, 1.0)), rnd(db, sh[1], scale.get(db, 1.0))
    got = np.asarray(run(k_mm)(a, b, double=double))
    A, B = a.astype(np.float64).reshape(-1, 128), b.astype(np.float64).reshape(-1, 512)
    want = A.T @ B
    return f"{da.__name__} x {db.__name__} double_row={double}: max rel err vs FP64 {np.abs(got - want).max() / np.abs(want).max():.2e}"


def build(k, *args, birsim=False, **kw):
    """NKI kernel -> NEFF on disk, through the same steps nki.execute uses. Returns (CompiledKernel, inputs)."""
    from dataclasses import replace
    import tempfile
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend as front
    from nki.compiler.driver import _compile_bir_to_neff, _tensor_inputs
    from nki.framework.compiled import compile_kernel_to_nir
    from nki.framework.kernel import _set_active_top_level_kernel

    ker, fe = front(nki.jit(k), sys._getframe(0), *args, **kw)
    inp = ker._bind_args(args, kw)
    opts = replace(
        ker._compile_opts(),
        artifacts_dir=tempfile.mkdtemp(prefix="calibrate_neuron_"),
        enable_simulation=birsim,
    )
    with _set_active_top_level_kernel(ker):
        nir = compile_kernel_to_nir(ker, inputs=inp, compile_opts=opts, frontend=fe, enable_cache=False)
        return _compile_bir_to_neff(nir, opts, _tensor_inputs(inp)), _tensor_inputs(inp)


# P7: HBM read. Each pass loads `tiles` tiles of 128 partitions x `bytes_` contiguous bytes. The one-column
# matmul reads every tile, so no load is dead; it costs 64 Tensor clocks against a load of `bytes_`*128.
def k_read(src, w, reps=1, tiles=8):
    F = src.shape[2]
    out = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.shared_hbm)

    def body(i):
        sw = nl.ndarray((128, 128), dtype=w.dtype, buffer=nl.sbuf)
        so = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        ps = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.dma_copy(dst=sw, src=w)
        for j in range(tiles):
            t = nl.ndarray((128, F), dtype=src.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=t, src=src[j])
            nisa.nc_matmul(dst=ps, stationary=sw, moving=t[:, F - 1 : F], accumulate=(j > 0))
        nisa.tensor_copy(dst=so, src=ps)
        nisa.dma_copy(dst=out, src=so)

    nl.fori_loop(0, reps, body)
    return out


READ = {
    512: (16, 48),
    2048: (16, 48),
    4096: (16, 48),
    16384: (8, 24),
    32768: (4, 12),
}  # bytes per partition: tiles


def read_in(bytes_, tiles):
    return np.ones((tiles, 128, bytes_ // 2), BF), np.ones((128, 128), BF)


def hbm(bytes_, secs=0.5):
    """Differencing two tile counts removes the loop edge and the fixed load and evict."""
    lo, hi = READ[bytes_]
    reps = max(50, int(secs * 360e9 / (hi * 128 * bytes_)))
    t = []
    for n in (lo, hi):
        ck, inp = build(k_read, *read_in(bytes_, n), reps=reps, tiles=n)
        t.append(ck.benchmark(warmup=2, iterations=5, **ck.prepare_inputs(inp)).latency_min)
    moved = reps * (hi - lo) * 128 * bytes_
    gbps = moved / (t[1] - t[0]) / 1e9
    return {
        "bytes_per_partition": bytes_,
        "gbps": round(gbps, 1),
        "ns_per_load": round((t[1] - t[0]) / (reps * (hi - lo)) * 1e9, 1),
        "raw_s": t,
        "reps": reps,
    }


def hbm_all():
    return json.dumps([hbm(b) for b in READ])


def edge():
    """Cost of one device-side loop pass: the same load count in few long passes and in many short ones."""
    total, t = 4096, {}
    for n in (4, 16):
        reps = total // n
        ck, inp = build(k_read, *read_in(4096, n), reps=reps, tiles=n)
        t[reps] = ck.benchmark(warmup=2, iterations=10, **ck.prepare_inputs(inp)).latency_min
    (a, ta), (b, tb) = sorted(t.items())
    return f"{(tb - ta) / (b - a) * 1e6:.2f} us per pass, fixed load and evict included (raw {t})"


def chip():
    """One process per core, released together by a file, each timing the same 32 KiB-per-partition read."""
    import tempfile

    spans = [s.split("-") for s in os.environ["NEURON_RT_VISIBLE_CORES"].split(",")]
    cores = [c for s in spans for c in range(int(s[0]), int(s[-1]) + 1)]
    assert len(cores) == 8 and cores[0] % 8 == 0, "--chip needs the 8 cores of one chip"
    gate = os.path.join(tempfile.mkdtemp(prefix="calibrate_neuron_gate_"), "go")
    ps = [
        subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--core-read", gate],
            stdout=subprocess.PIPE,
            text=True,
            env={**os.environ, "NEURON_RT_VISIBLE_CORES": str(c)},
        )
        for c in cores
    ]
    while not all(os.path.exists(f"{gate}.{p.pid}") for p in ps):
        assert all(p.poll() is None for p in ps), "a core process died before the start gate"
        time.sleep(0.1)
    open(gate, "w").close()
    rows = [json.loads(p.communicate()[0].strip().splitlines()[-1]) for p in ps]
    assert all(p.returncode == 0 for p in ps)
    start, end = max(r["start"] for r in rows), min(r["end"] for r in rows)
    span = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    assert end > start, "the 8 cores never read at the same time"
    return json.dumps(
        {
            "sum_gbps": round(sum(r["gbps"] for r in rows), 1),
            "per_core": [r["gbps"] for r in rows],
            "overlap": round(max(0.0, end - start) / span, 3),
        }
    )


def core_read(gate):
    """Whole-kernel rate, not differenced: about 4 s of reads, so the edges are under 1%."""
    b, n = 32768, 12
    reps = int(4 * 360e9 / (n * 128 * b))
    ck, inp = build(k_read, *read_in(b, n), reps=reps, tiles=n)
    kw = ck.prepare_inputs(inp)
    ck.benchmark(warmup=0, iterations=1, **kw)
    open(f"{gate}.{os.getpid()}", "w").close()
    parent = os.getppid()
    while not os.path.exists(gate):
        if os.getppid() != parent:
            sys.exit("parent gone")  # do not keep the core
        time.sleep(0.001)
    s = time.time()
    r = ck.benchmark(warmup=0, iterations=1, **kw)
    e = time.time()
    print(json.dumps({"gbps": round(reps * n * 128 * b / r.latency_min / 1e9, 1), "start": s, "end": e}))


CASES = {
    "bf16 x bf16": (False, lambda: (rnd(BF, (128, 128), 1), rnd(BF, (128, 512), 1)), 128),
    "fp8 weight x bf16 act": (False, lambda: (rnd(E4, (128, 128), 60), rnd(BF, (128, 512), 1)), 128),
    "fp8 x fp8 double_row": (True, lambda: (rnd(E4, (128, 2, 128), 60), rnd(E4, (128, 2, 512), 60)), 256),
}
REPS, UNROLL = 2000, (32, 96)


# P10: a resident interpreter. One compiled kernel walks an instruction table [op, dst, a, b] read from HBM;
# operands are pages of one SBUF tile that outlive an instruction, and op 4 takes its row count from `b`.
NOP, GEMM, ADD, LOAD, GEMM_ROWS, STORE = range(6)
PAGE = 64  # columns


def k_interp(n_inst, prog, w, x, pages=4):
    hbm = nl.ndarray((pages, 128, PAGE), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    sram = nl.ndarray((128, pages * PAGE), dtype=nl.bfloat16, buffer=nl.sbuf)
    tw = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
    cnt = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(sram, 0.0)
    for s in range(pages):
        nisa.dma_copy(dst=hbm[s], src=x)
    nisa.dma_copy(dst=tw, src=w)
    nisa.dma_copy(dst=cnt, src=n_inst)

    def page(s, cols=PAGE):
        return sram.ap([[pages * PAGE, 128], [1, cols]], scalar_offset=s * PAGE, indirect_dim=1)

    def far(s):
        return hbm.ap([[PAGE, 128], [1, PAGE]], scalar_offset=s, indirect_dim=0)

    def gemm(d, a, cols):
        ps = nl.ndarray((128, PAGE), dtype=nl.float32, buffer=nl.psum)
        part = ps.ap([[PAGE, 128], [1, cols]])
        nisa.nc_matmul(dst=part, stationary=tw, moving=page(a, cols))
        nisa.tensor_copy(dst=page(d, cols), src=part)

    def body(pc):
        ins = nl.ndarray((1, 4), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ins, src=prog.ap([[4, 1], [1, 4]], scalar_offset=pc, indirect_dim=0))
        op, d, a, b = (nisa.scalar_load(ins[0:1, j : j + 1]) for j in range(4))
        for code, arm in (
            (GEMM, lambda: gemm(d, a, PAGE)),
            (ADD, lambda: nisa.tensor_tensor(page(d), page(a), page(b), nl.add)),
            (LOAD, lambda: nisa.dma_copy(dst=page(d), src=far(a))),
            (GEMM_ROWS, lambda: gemm(d, a, b)),
            (STORE, lambda: nisa.dma_copy(dst=far(d), src=page(a))),
        ):
            nl.if_else(op == code, lambda arm=arm: (arm(), None)[1])

    nl.fori_loop(0, nisa.scalar_load(cnt), body, unroll=False)
    return hbm


def interp_in(rows, cap=4096):
    prog = np.zeros((cap, 4), np.int32)
    prog[: len(rows)] = rows
    return np.array([[len(rows)]], np.int32), prog, rnd(BF, (128, 128), 0.08), rnd(BF, (128, PAGE), 1)


def interp():
    """Two different instruction lists through the same kernel, against FP64."""
    worst = 0.0
    for rows in (
        [(LOAD, 0, 0, 0), (GEMM, 1, 0, 0), (ADD, 2, 1, 0), (STORE, 3, 2, 0)],
        [(LOAD, 1, 0, 0), (GEMM_ROWS, 2, 1, 7), (NOP, 0, 0, 0), (GEMM, 3, 2, 0), (ADD, 0, 3, 1), (STORE, 2, 0, 0)],
    ):
        args = interp_in(rows)
        got = np.asarray(run(k_interp)(*args)).astype(np.float64)
        w, x = (v.astype(np.float64) for v in args[2:])
        ref, page = np.stack([x] * 4), np.zeros((4, 128, PAGE))
        for op, d, a, b in rows:
            if op == LOAD:
                page[d] = ref[a]
            elif op == STORE:
                ref[d] = page[a]
            elif op == ADD:
                page[d] = page[a] + page[b]
            elif op in (GEMM, GEMM_ROWS):
                cols = b if op == GEMM_ROWS else PAGE
                page[d][:, :cols] = (w.T @ page[a])[:, :cols]
        worst = max(worst, np.abs(got - ref).max() / np.abs(ref).max())
    assert worst < 0.02, f"wrong result, max rel err {worst:.2e}"
    return f"two programs, one kernel: max rel err {worst:.1e}"


def interp_rate():
    """Cost of one dispatched instruction, from the difference of two program lengths."""
    res = {}
    for name, row in (("nop", (NOP, 0, 0, 0)), ("gemm 64 cols", (GEMM, 1, 0, 0)), ("add 64 cols", (ADD, 1, 0, 0))):
        t = []
        for n in (1000, 4000):
            ck, inp = build(k_interp, *interp_in([row] * n))
            t.append(ck.benchmark(warmup=2, iterations=5, **ck.prepare_inputs(inp)).latency_min)
        res[name] = f"{(t[1] - t[0]) / 3000 * 1e6:.2f} us"
    return json.dumps(res)


def compile_only():
    r = []
    for nm, (dbl, mk, _) in CASES.items():
        ck, _i = build(k_mm, *mk(), double=dbl, reps=REPS, unroll=UNROLL[0])
        r.append(f"{nm}: NEFF {os.path.getsize(ck.neff_path)} B in {ck.compilation_time:.1f}s")
    ck, _i = build(k_dyn, np.array([[3]], np.int32), np.ones((128, 16), np.float32))
    for b in (4096, 32768):
        c2, _i = build(k_read, *read_in(b, READ[b][1]), reps=100, tiles=READ[b][1])
        r.append(f"HBM read {b} B: NEFF {os.path.getsize(c2.neff_path)} B")
    r.append(f"runtime loop: NEFF {os.path.getsize(ck.neff_path)} B")
    ck, _i = build(k_interp, *interp_in([(NOP, 0, 0, 0)]))
    r.append(f"interpreter: NEFF {os.path.getsize(ck.neff_path)} B")
    return "; ".join(r)


def rate():
    """Device latency at two unroll counts of one loop; the difference leaves only matmuls."""
    res = {}
    for nm, (dbl, mk, K) in CASES.items():
        t = []
        for U in UNROLL:
            ck, inp = build(k_mm, *mk(), double=dbl, reps=REPS, unroll=U)
            t.append(ck.benchmark(warmup=3, iterations=5, **ck.prepare_inputs(inp)).latency_min)
        n = REPS * (UNROLL[1] - UNROLL[0])
        res[nm] = (
            f"raw {t}; {2 * 128 * K * 512 * n / (t[1] - t[0]) / 1e12:.1f} TFLOPS, {(t[1] - t[0]) / n * 1e9:.0f} ns per matmul (if latency is in seconds)"
        )
    return str(res)


if "--core-read" in sys.argv:
    core_read(sys.argv[sys.argv.index("--core-read") + 1])
    sys.exit(0)


def finish():
    REC["failed"] = fails
    if OUT:
        json.dump(REC, open(OUT, "w"), indent=1)
    print("FAILED:" if fails else "ALL RAN", fails)
    sys.exit(bool(fails))


# P11: one exchange among the chip's ranks. `n` of them run back to back, each reading the one before.
def k_collective(x, kind, n, ranks):
    from nki.collectives import ReplicaGroup, all_gather, all_reduce

    P, F = x.shape
    group = ReplicaGroup([list(range(ranks))])
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    a = nl.ndarray((P, F), dtype=x.dtype, buffer=nl.sbuf)
    b = nl.ndarray((P, F), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=x)
    for _ in range(n):
        if kind == "all_reduce":
            all_reduce([a], [b], group, nl.maximum)
        else:
            all_gather([a[: P // ranks]], [b], group, 0)
        a, b = b, a
    nisa.dma_copy(dst=out, src=a)
    return out


def collectives():
    """Time per exchange from two chain lengths. `rows` tokens x 2816 features, features on partitions."""
    from nki.compiler.driver import multirank_run_from_compiled_kernel

    chip = os.environ.get("GPULEASE_DEVICES", "0")
    os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", f"127.0.0.1:{45600 + int(chip)}")
    lnc = int(os.environ["NEURON_LOGICAL_NC_CONFIG"])
    ranks, res = 8 // lnc, {"lnc": lnc}
    for kind in ("all_reduce", "all_gather"):
        for rows in (1, 8, 32, 128):
            x, t = rnd(BF, (128, 22 * rows), 1), []
            try:
                # Host clock: device tracing takes one core per process. Long chains outweigh the launch.
                for n in (10, 110):
                    ck, inp = build(k_collective, x, kind, n, ranks)
                    slow = [0.0] * ranks

                    def timed(c, inputs, _outputs, rank_id, world_size, slow=slow):
                        from nki.runtime import NrtpyTensor

                        model = c._ensure_loaded(rank_id, world_size)
                        at = {k: NrtpyTensor.from_numpy(v, name=k, core_id=rank_id) for k, v in inputs.items()}
                        slow[rank_id] = model.benchmark(at, warmup_iter=3, benchmark_iter=20, mode="host").min_ms / 1e3

                    _, errors = multirank_run_from_compiled_kernel(ck, [inp] * ranks, executor=timed)
                    assert not any(errors), errors
                    t.append(max(slow))
                res[f"{kind}, {rows} rows"] = f"{(t[1] - t[0]) / 100 * 1e6:.1f} us"
            except Exception as e:
                res[f"{kind}, {rows} rows"] = f"{type(e).__name__}: {str(e)[:200]}"
                fails.append(f"{kind}, {rows} rows")
    return json.dumps(res)


if COLLECTIVES:
    step("P11 collectives on one chip", collectives)
    finish()
if CHIP:
    step("P9 HBM read, 8 cores of one chip", chip)
    finish()
step("P1 E4M3 decode", lambda: p1(E4, "float8_e4m3"))
step("P1 E5M2 decode", lambda: p1(E5, "float8_e5m2"))
step("P2 FP32->E4M3", lambda: p2(False))
step("P2 FP32->E5M2", lambda: p2(True))
for da, db in ((BF, BF), (E4, BF), (E4, E4), (E5, E5)):
    step(f"P3 {da.__name__}x{db.__name__}", lambda da=da, db=db: mm(da, db, False))
for da, db in ((E4, E4), (E5, E5), (E4, E5)):
    step(f"P4 {da.__name__}x{db.__name__}", lambda da=da, db=db: mm(da, db, True))


def p5():
    x = np.ones((128, 16), np.float32)
    r = []
    for n in (1, 3, 37):
        r.append(float(np.asarray(run(k_dyn)(np.array([[n]], np.int32), x))[0, 0]))
    return f"runtime trip counts 1,3,37 -> {r}"


step("P5 runtime loop", p5)
step("P10 interpreter", interp)
if "--compile" in sys.argv:
    step("compile to NEFF", compile_only)
if not SIM:
    step("P6 rate (one NeuronCore)", rate)
    step("P7 HBM read (one NeuronCore)", hbm_all)
    step("P8 loop pass", edge)
    step("P10 interpreter dispatch", interp_rate)
finish()
