#!/usr/bin/env python3
"""Automated single-block roofline certification gate (Phase 2).

Enforces the hard empirical roofline qualification thresholds before promotion:
  - Memory-bound ops (Decode GEMV, linear recurrent scan): >= 80% empirical roofline
  - Compute-bound ops (Prefill GEMM, MoE dense): >= 75% empirical roofline

Usage:
    certify_kernel.py --input <block_roofline.json | measurement.json> [--out-record <record.json>]
"""
import argparse
import json
import math
import hashlib
import re
import sys
from pathlib import Path


def evaluate_efficiency(row, min_memory_eff=0.80, min_compute_eff=0.75, timing="synchronized"):
    key = row.get("key") or []
    point = row.get("point") or row.get("block") or row.get("name")
    phase = row.get("phase") or (key[0] if key else None)
    shape = re.fullmatch(r"(encoder|decoder)-([0-9]+)-([0-9]+)(?:-([0-9]+))?(?:-[a-z0-9]+)?", str(point))
    rows = row.get("rows")
    ctx = row.get("ctx")
    if shape:
        rows = int(shape[3])
        ctx = int(shape[4] or 0)
        phase = phase or ("encoder" if shape[1] == "encoder" else "decode" if rows == 1 else "prefill")
    bound = row.get("bound")
    if "bandwidth_floor_us" in row and "compute_floor_us" in row:
        bound = "memory" if row["bandwidth_floor_us"] >= row["compute_floor_us"] else "compute"
    bound = bound or ("compute" if phase in ("prefill", "encoder") else "memory")
    threshold = min_compute_eff if "compute" in bound.lower() else min_memory_eff
    reason = None
    eff = 0.
    def positive(v):
        value = float(v)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("expected finite, positive timing or efficiency")
        return value
    try:
        if "roofline_floor_us" in row:
            duration = row["chained_us" if timing == "chained" else "gpu_us"]
            eff = positive(row["roofline_floor_us"]) / positive(duration)
        elif timing == "chained":
            raise ValueError("missing chained timing")
        elif "time_ms" in row or "floor_ms" in row:
            eff = positive(row["floor_ms"]) / positive(row["time_ms"])
        elif "efficiency" in row:
            eff = positive(row["efficiency"])
        else:
            pct = next((row[k] for k in ("floor_efficiency_pct", "pct_of_floor", "pct_floor") if k in row), None)
            eff = positive(pct) / 100.
        if not phase:
            raise ValueError("missing phase")
        if eff > 1:
            reason = "measured time beats the modeled floor; review traffic and calibration"
        elif eff < threshold:
            reason = f"Efficiency {eff * 100:.1f}% below required threshold {threshold * 100:.1f}%"
    except (TypeError, KeyError, ValueError) as e:
        reason = f"invalid measurement: {e}"
    return dict(point=point or str(key), phase=phase, rows=rows, ctx=ctx, bound=bound, timing=timing,
                efficiency=eff, threshold=threshold, passed=reason is None, reason=reason)


def certify_data(data, min_memory_eff=0.80, min_compute_eff=0.75, timing="synchronized"):
    rows = data.get("rows", []) or ([data] if "efficiency" in data else [])
    results = [evaluate_efficiency(r, min_memory_eff, min_compute_eff, timing) for r in rows]
    return bool(results) and all(r["passed"] for r in results), results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="Input JSON report from block_roofline or micro-harness")
    ap.add_argument("--ceilings", help="Optional calibrated ceilings JSON (recorded for provenance)")
    ap.add_argument("--min-memory", type=float, default=0.80, help="Min memory-bound efficiency [default: 0.80]")
    ap.add_argument("--min-compute", type=float, default=0.75, help="Min compute-bound efficiency [default: 0.75]")
    ap.add_argument("--out-record", help="Optional output tunedb record JSON if qualified")
    ap.add_argument("--timing", choices=["synchronized", "chained"], default="synchronized")
    args = ap.parse_args()
    if not all(0 < x <= 1 for x in (args.min_memory, args.min_compute)):
        ap.error("thresholds must be in (0, 1]")

    in_path = Path(args.input)
    if not in_path.is_file():
        sys.exit(f"Input file not found: {args.input}")

    data = json.loads(in_path.read_text())
    calibration = data.get("ceilings_sha256")
    if args.ceilings:
        digest = hashlib.sha256(Path(args.ceilings).read_bytes()).hexdigest()
        if calibration and calibration != digest:
            ap.error("calibration digest differs from the measurement")
        if any("roofline_floor_us" in r for r in data.get("rows", [])) and not calibration:
            ap.error("regenerate the TPU floor with --ceilings to bind this calibration")
        calibration = digest
    all_passed, results = certify_data(data, args.min_memory, args.min_compute, args.timing)

    print(f"--- Single-Block Roofline Certification Gate ---")
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"[{status}] {r['point']} ({r['bound']}): efficiency {r['efficiency']*100:.2f}% (required >= {r['threshold']*100:.2f}%)")
        if not r["passed"]:
            print(f"       Reason: {r['reason']}")

    if not results:
        print("Certification: REJECTED (no roofline rows found in input)")
        sys.exit(2)
    if all_passed and any("roofline_floor_us" in row for row in data.get("rows", [])) and not calibration:
        sys.exit("Certification requires a TPU floor with a bound calibration digest")
    if not all_passed:
        print("\nCertification: REJECTED (one or more points failed roofline threshold)")
        sys.exit(1)

    print("\nCertification: QUALIFIED (all points meet empirical roofline thresholds)")
    if args.out_record:
        rec = {
            "state": "qualified",
            "certification": {
                "results": results,
                "ceilings_sha256": calibration,
                "verified": True,
            }
        }
        Path(args.out_record).write_text(json.dumps(rec, indent=2) + "\n")
        print(f"Wrote qualified record to {args.out_record}")


if __name__ == "__main__":
    main()
