//! Deterministic closed-loop scheduler simulation tests (DST).
//!
//! Exercises the real production `GpuMemoryBudget`, `ItlTracker`, and `RungController` across a
//! hardware × model × workload matrix on CPU in milliseconds to guard against:
//! 1. Tier-1 VRAM creep eroding GPU prefix cache (< 80% Tier-2 headroom) when KV rings shrink or
//!    host overflow tiers are armed.
//! 2. VRAM-derived `nominal_slots` locking concurrency above compute/ITL capacity on large-VRAM
//!    GPUs or compressed-KV packets.
//! 3. Limit-cycle rung-width oscillation (`32 <-> 48`) under periodic chunked prefill stalls.
//! 4. Non-monotonic burst draining or failure to re-arm after overload subsides.

use clap::{Args, FromArgMatches};

use crate::config::RuntimeConfig;
use crate::memory::budget::{GpuMemoryBudget, GpuMemoryBudgetParams};
use crate::sched::rungs::{DecodeRungs, ItlTracker, RungController, RungLoad};

fn default_cfg() -> RuntimeConfig {
    let cmd = RuntimeConfig::augment_args(clap::Command::new("test"));
    RuntimeConfig::from_arg_matches(&cmd.try_get_matches_from(["test"]).unwrap()).unwrap()
}

struct Profile {
    name: &'static str,
    vram_total_gib: u64,
    vram_free_gib: u64,
    ring_mib: u64,
    request_mib: u64,
    packet_batch: u32,
    host_cap_gib: u64,
}

#[test]
fn dst_multi_gpu_model_budget_preserves_prefix_headroom() {
    let gib = 1u64 << 30;
    let mib = 1u64 << 20;
    let cfg = default_cfg();

    let profiles = [
        Profile {
            name: "gemma26b-ring2048-h100-nohost",
            vram_total_gib: 80,
            vram_free_gib: 48,
            ring_mib: 200,
            request_mib: 280,
            packet_batch: 128,
            host_cap_gib: 0,
        },
        Profile {
            name: "gemma26b-ring2048-h100-host64g",
            vram_total_gib: 80,
            vram_free_gib: 48,
            ring_mib: 200,
            request_mib: 280,
            packet_batch: 128,
            host_cap_gib: 64,
        },
        Profile {
            name: "gemma26b-opta1-ring1088-h100-host64g",
            vram_total_gib: 80,
            vram_free_gib: 48,
            ring_mib: 106,
            request_mib: 186,
            packet_batch: 128,
            host_cap_gib: 64,
        },
        Profile {
            name: "gemma12b-ring1088-l4-host32g",
            vram_total_gib: 24,
            vram_free_gib: 10,
            ring_mib: 96,
            request_mib: 140,
            packet_batch: 64,
            host_cap_gib: 32,
        },
        Profile {
            name: "gemma31b-tight-h100-host64g",
            vram_total_gib: 80,
            vram_free_gib: 14,
            ring_mib: 800,
            request_mib: 880,
            packet_batch: 32,
            host_cap_gib: 64,
        },
        Profile {
            name: "gemma26b-opta1-b200-192g-host128g",
            vram_total_gib: 192,
            vram_free_gib: 158,
            ring_mib: 106,
            request_mib: 186,
            packet_batch: 128,
            host_cap_gib: 128,
        },
        Profile {
            name: "full-attn-70b-mi350x-288g",
            vram_total_gib: 288,
            vram_free_gib: 140,
            ring_mib: 0,
            request_mib: 256,
            packet_batch: 128,
            host_cap_gib: 128,
        },
    ];

    for p in profiles {
        let budget = GpuMemoryBudget::compute(GpuMemoryBudgetParams {
            total_bytes: p.vram_total_gib * gib,
            free_bytes: p.vram_free_gib * gib,
            packet_batch: p.packet_batch,
            ring_slot_charge: p.ring_mib * mib,
            config: &cfg,
        });
        let nom = budget.auto_nominal_slots(true, p.host_cap_gib * gib, p.request_mib * mib);
        if p.ring_mib == 0 {
            assert_eq!(nom, None, "{}: full-attention stays unconstrained", p.name);
        } else if let Some(slots) = nom {
            let per_slot = (p.request_mib * mib).max(p.ring_mib * mib);
            let tier1 = u64::from(slots) * per_slot;
            assert!(
                tier1 <= budget.usable_room_bytes / 5,
                "{}: Tier-1 ({tier1} B) exceeded 20% of usable_room ({} B)",
                p.name,
                budget.usable_room_bytes
            );
            assert!(slots < budget.concurrency_cap, "{}: slots < cap", p.name);
        }
    }
}

/// Deterministic tick-level MYA burst simulator coupling `ItlTracker` and `RungController`.
///
/// Models real GPU physics observed on H100 Gemma-4-26B FP8:
/// - Pure decode step latency grows slowly with width (`12 + 0.11 * w` ms).
/// - Under burst (`queued > 0`), prefill chunk stalls fire with probability and duration rising
///   with active concurrency `w` (e.g., 8192-row packed launches at `w >= 64` take ~200 ms and
///   occur every ~3-5 ticks; at `w <= 32`, smaller chunks take ~135 ms every ~16 ticks).
fn run_closed_loop_sim(
    rungs: &[u32],
    nominal: Option<usize>,
    itl_budget_ms: f64,
    burst_ticks: usize,
    recovery_ticks: usize,
) -> (usize, usize, usize, f64, usize) {
    let ladder = DecodeRungs::new(rungs, *rungs.last().unwrap() as usize).unwrap();
    let mut ctrl = RungController::new(ladder)
        .with_nominal_max(nominal)
        .with_elastic_max(Some(*rungs.last().unwrap() as usize))
        .with_elastic_wait_ms(200.0);
    // Seed step observations so the Utilization branch is active during simulation (mirroring
    // live serving where `observe_decode` populates every visited rung).
    for (idx, &w) in rungs.iter().enumerate() {
        ctrl.observe_decode(idx, 12.0 + 0.11 * w as f64, std::num::NonZeroUsize::MIN);
    }
    let mut itl = ItlTracker::default();

    let mut active = 1usize;
    let mut switches_steady = 0usize;
    let mut reversals = 0usize;
    let mut ever_contracted = false;
    let mut prev_admit = ctrl.admission_limit();

    // Phase 1: sustained 2.5x burst with realistic actuator lag (excess active slots take ~3 ticks
    // per slot to finish decoding after a contraction, rather than disappearing instantaneously).
    for tick in 0..burst_ticks {
        let admit = ctrl.admission_limit();
        if active < admit {
            active = admit.min(active + 4);
        } else if active > admit && tick % 3 == 0 {
            active -= 1;
        }

        // Deterministic prefill cadence & chunk duration scaling with active concurrency.
        let (pf_period, pf_ms) = if active >= 96 {
            (3usize, 225.0)
        } else if active >= 64 {
            (4, 210.0)
        } else if active >= 48 {
            (5, 195.0)
        } else {
            (18, 130.0)
        };
        let dec_ms = 12.0 + 0.11 * active as f64;
        let gap_ms = if tick % pf_period == 0 { pf_ms } else { dec_ms };
        itl.observe(gap_ms);

        // Prefix pressure rises with Tier-1 slot footprint (and reaches > 0.90 under heavy burst).
        let prefix_pressure = (0.35 + 0.008 * active as f64).min(0.94);
        let _ = ctrl.decide(RungLoad {
            occupied_extent: active,
            queued: 40,
            oldest_wait_ms: 400.0,
            arrival_rps: 35.0,
            mean_output_tokens: 46.0,
            slo_ms: 250.0,
            kv_used: 0.45,
            prefix_pressure,
            observed_itl_ms: itl.ms(),
            itl_target_ms: Some(itl_budget_ms),
        });

        let now_admit = ctrl.admission_limit();
        if now_admit < prev_admit {
            ever_contracted = true;
        } else if ever_contracted && now_admit > prev_admit {
            reversals += 1;
        }
        // Contractions with actuator-drain settling complete well before tick 450.
        if tick >= 450 && now_admit != prev_admit {
            switches_steady += 1;
        }
        prev_admit = now_admit;
    }

    let burst_end_admit = ctrl.admission_limit();
    let burst_end_itl = itl.ms();

    // Phase 2: burst subsides -> healthy decode-only recovery.
    for _ in 0..recovery_ticks {
        active = active.saturating_sub(2).max(4);
        itl.observe(14.0);
        let _ = ctrl.decide(RungLoad {
            occupied_extent: active,
            queued: 0,
            oldest_wait_ms: 0.0,
            arrival_rps: 6.0,
            mean_output_tokens: 46.0,
            slo_ms: 250.0,
            kv_used: 0.25,
            prefix_pressure: 0.30,
            observed_itl_ms: itl.ms(),
            itl_target_ms: Some(itl_budget_ms),
        });
    }

    // Confirm backoff cleared and normal capacity can re-arm when a healthy queue returns.
    let _ = ctrl.decide(RungLoad {
        occupied_extent: active,
        queued: 40,
        oldest_wait_ms: 40.0,
        arrival_rps: 12.0,
        mean_output_tokens: 46.0,
        slo_ms: 250.0,
        kv_used: 0.25,
        prefix_pressure: 0.30,
        observed_itl_ms: itl.ms(),
        itl_target_ms: Some(itl_budget_ms),
    });
    let rearmed_admit = ctrl.admission_limit();

    (
        burst_end_admit,
        switches_steady,
        reversals,
        burst_end_itl,
        rearmed_admit,
    )
}

#[test]
fn dst_large_vram_or_shrunk_ring_escapes_severe_itl_without_oscillation() {
    let ladder = &[1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128];

    // Even when VRAM fits nominal=96 (e.g., B200 192 GiB), severe ITL must step down
    // monotonically to nominal/2 (48) with zero windup, zero reversals, and zero oscillation.
    let (admit96, switches96, rev96, _itl96, rearmed96) =
        run_closed_loop_sim(ladder, Some(96), 60.0, 1400, 400);
    assert_eq!(
        admit96, 48,
        "nominal=96 should contract cleanly to itl_floor=48 (got {admit96})"
    );
    assert_eq!(rev96, 0, "oscillation reversal during burst ({rev96})");
    assert_eq!(
        switches96, 0,
        "steady-state rung oscillation detected ({switches96} switches)"
    );
    assert!(
        rearmed96 >= 32,
        "failed to re-arm after healthy recovery (rearmed={rearmed96})"
    );

    // At Option A1 20%-tier nominal=48 and Dec 16 nominal=32, controller settles at 32 with zero
    // actuator-lag windup down to 12/16 and zero sawtooth oscillation.
    for nom in [48usize, 32] {
        let (admit, switches, rev, itl, rearmed) =
            run_closed_loop_sim(ladder, Some(nom), 60.0, 1400, 400);
        assert_eq!(
            admit, 32,
            "nom={nom}: expected clean settle at 32 (got {admit}, itl={itl:.1}ms)"
        );
        assert!(itl < 80.0, "nom={nom}: ITL too high ({itl:.1}ms)");
        assert_eq!(rev, 0, "nom={nom}: oscillation reversal ({rev})");
        assert_eq!(
            switches, 0,
            "nom={nom}: rung oscillation detected ({switches} switches)"
        );
        assert!(rearmed >= 32, "nom={nom}: failed to re-arm ({rearmed})");
    }
}

#[test]
fn dst_utilization_never_bypasses_mem_or_itl_guard() {
    let ladder = DecodeRungs::new(&[1, 4, 8, 12, 16, 24, 32, 48, 64], 64).unwrap();
    let mut ctrl = RungController::new(ladder)
        .with_nominal_max(Some(48))
        .with_elastic_max(Some(64));
    for idx in 0..9 {
        ctrl.observe_decode(idx, 20.0, std::num::NonZeroUsize::MIN);
    }

    // Reach rung 32 cleanly.
    ctrl.decide(RungLoad {
        occupied_extent: 24,
        queued: 8,
        oldest_wait_ms: 40.0,
        arrival_rps: 20.0,
        mean_output_tokens: 46.0,
        slo_ms: 250.0,
        kv_used: 0.45,
        prefix_pressure: 0.40,
        observed_itl_ms: 25.0,
        itl_target_ms: Some(60.0),
    });
    assert_eq!(ctrl.admission_limit(), 32);

    // High arrival_rps drives utilization >> WIDEN_UTIL, yet mem_overloaded (pfx=0.93) MUST block
    // both Backlog and Utilization expansion 32 -> 48.
    for _ in 0..200 {
        ctrl.decide(RungLoad {
            occupied_extent: 32,
            queued: 30,
            oldest_wait_ms: 300.0,
            arrival_rps: 80.0,
            mean_output_tokens: 46.0,
            slo_ms: 250.0,
            kv_used: 0.50,
            prefix_pressure: 0.93,
            observed_itl_ms: 28.0,
            itl_target_ms: Some(60.0),
        });
        assert_eq!(
            ctrl.admission_limit(),
            32,
            "Utilization or Backlog bypassed mem_overloaded (pfx=93%)"
        );
    }
}

#[test]
fn dst_monotonic_burst_drain_and_prefix_hysteresis() {
    let ladders: &[(&str, &[u32], usize)] = &[
        ("L4-64", &[1, 4, 8, 16, 24, 32, 48, 64], 24),
        ("H100-128", &[1, 4, 8, 16, 24, 32, 48, 64, 96, 128], 48),
        ("B200-128", &[1, 4, 8, 16, 32, 64, 96, 128], 64),
    ];
    for &(name, widths, nom) in ladders {
        let ladder = DecodeRungs::new(widths, *widths.last().unwrap() as usize).unwrap();
        let mut ctrl = RungController::new(ladder)
            .with_nominal_max(Some(nom))
            .with_elastic_max(Some(*widths.last().unwrap() as usize))
            .with_elastic_wait_ms(200.0);

        // Ramp to nominal, then burst one rung above nominal.
        let healthy = RungLoad {
            occupied_extent: nom,
            queued: 40,
            oldest_wait_ms: 400.0,
            arrival_rps: 30.0,
            mean_output_tokens: 40.0,
            slo_ms: 250.0,
            kv_used: 0.40,
            prefix_pressure: 0.45,
            observed_itl_ms: 22.0,
            itl_target_ms: Some(60.0),
        };
        ctrl.decide(RungLoad {
            oldest_wait_ms: 20.0,
            ..healthy
        });
        for _ in 0..16 {
            ctrl.decide(healthy);
        }
        let burst_width = ctrl.admission_limit();
        assert!(burst_width > nom, "{name}: expected burst > {nom}");

        // Queue empties -> admission limit must drain monotonically down to nominal.
        let mut prev = burst_width;
        let mut active = burst_width;
        let drain_ticks = (burst_width - nom) * 4 + 40;
        for tick in 0..drain_ticks {
            if tick % 4 == 0 && active > nom {
                active -= 1;
            }
            ctrl.decide(RungLoad {
                occupied_extent: active,
                queued: 0,
                oldest_wait_ms: 0.0,
                ..healthy
            });
            let cur = ctrl.admission_limit();
            assert!(
                cur <= prev,
                "{name}: non-monotonic drain {prev} -> {cur} at active={active}"
            );
            assert!(cur >= nom, "{name}: drained below nominal {nom} ({cur})");
            prev = cur;
        }
        assert_eq!(ctrl.admission_limit(), nom, "{name}: did not finish drain");
    }
}

#[test]
#[ignore = "requires built plow_verify; CPU-only"]
fn dst_real_budget_outputs_satisfy_lean_kv_budget_contract() {
    let gib = 1u64 << 30;
    let mib = 1u64 << 20;
    let cfg = default_cfg();
    let mem_total = 256 * gib;
    let mem_avail = 234 * gib;
    let host_cap = 64 * gib;

    let cases = [
        (80 * gib, 48 * gib, 200 * mib, 280 * mib, 128u32), // Gemma-26B ring=2048 H100
        (80 * gib, 48 * gib, 106 * mib, 186 * mib, 128u32), // Gemma-26B Option A1 H100
        (24 * gib, 10 * gib, 96 * mib, 140 * mib, 64u32),   // Gemma-12B L4
        (192 * gib, 158 * gib, 106 * mib, 186 * mib, 128u32), // Gemma-26B Option A1 B200
        (288 * gib, 140 * gib, 0, 256 * mib, 128u32),       // Full-attention 70B MI350X
    ];

    let mut budgets = Vec::new();
    for (vram_total, vram_free, ring_charge, req_bytes, max_slots) in cases {
        let b = GpuMemoryBudget::compute(GpuMemoryBudgetParams {
            total_bytes: vram_total,
            free_bytes: vram_free,
            packet_batch: max_slots,
            ring_slot_charge: ring_charge,
            config: &cfg,
        });
        let nom = b
            .auto_nominal_slots(true, host_cap, req_bytes)
            .unwrap_or(max_slots);
        let weights = vram_total - vram_free;
        let parked = u64::from(nom) * ring_charge;
        let dev_cap = b.usable_room_bytes.saturating_sub(parked);
        budgets.push(serde_json::json!({
            "vram_total": vram_total,
            "vram_weights": weights,
            "vram_floor": b.floor_bytes,
            "ring_slot_charge": ring_charge,
            "nominal_slots": nom,
            "max_slots": max_slots,
            "dev_cap": dev_cap,
            "mem_total": mem_total,
            "mem_avail": mem_avail,
            "host_cap": host_cap,
            "spill_headroom": 2 * gib,
            "inflight_cap": 256 * mib,
        }));
    }

    let payload = serde_json::json!({
        "schema": 1,
        "budgets": budgets,
    });
    let cert = lean_verify::call("kv_budget.v1", payload).unwrap();
    assert!(
        cert.ok,
        "real GpuMemoryBudget outputs rejected by Lean: {:?}",
        cert.reason
    );
}

#[test]
#[ignore = "requires built plow_verify; CPU-only"]
fn dst_real_rung_controller_traces_satisfy_lean_mux_sched_contract() {
    let ladder = DecodeRungs::new(&[1, 4, 8, 16, 24, 32, 48, 64, 96, 128], 128).unwrap();
    let nom = 48usize;
    let mut ctrl = RungController::new(ladder)
        .with_nominal_max(Some(nom))
        .with_elastic_max(Some(128))
        .with_elastic_wait_ms(200.0);

    let dt_ms = 125u64;
    let base = RungLoad {
        occupied_extent: nom,
        queued: 48,
        oldest_wait_ms: 400.0,
        arrival_rps: 30.0,
        mean_output_tokens: 45.0,
        slo_ms: 250.0,
        kv_used: 0.40,
        prefix_pressure: 0.45,
        observed_itl_ms: 20.0,
        itl_target_ms: Some(60.0),
    };
    // Warm up to nominal steady state before starting the Lean trace (Lean's State.init starts
    // at `admitCap = nominal, rung = nominal`).
    ctrl.decide_at(
        RungLoad {
            oldest_wait_ms: 20.0,
            ..base
        },
        dt_ms as f64,
    );
    assert_eq!(ctrl.admission_limit(), nom);

    // Record real tick-by-tick controller transitions: every `decide_at` emits `tick`, every
    // observed admission increase emits `burst_expand` + `switch_rung` (upgrade), every
    // admission emits `admit`, and during drain every completion + observed contraction emits
    // `complete` + `switch_rung` (downgrade) with the actual elapsed ticks.
    let mut events = vec![
        serde_json::json!({"op": "arrive", "n": 128}),
        serde_json::json!({"op": "admit", "n": nom}),
    ];
    let mut active = nom;
    let mut queued = 128 - nom;
    let mut observed_upgrades = 0usize;
    let mut observed_downgrades = 0usize;

    // Phase 1: dwell at nominal steady state before burst arrives, then sustain backlog to drive
    // elastic expansion via real `RungController::decide_at`.
    for _ in 0..4 {
        ctrl.decide_at(
            RungLoad {
                occupied_extent: active,
                queued: 0,
                oldest_wait_ms: 0.0,
                ..base
            },
            dt_ms as f64,
        );
        events.push(serde_json::json!({"op": "tick", "dt_ms": dt_ms}));
        assert_eq!(ctrl.admission_limit(), nom);
    }

    for _ in 0..16 {
        let before = ctrl.admission_limit();
        ctrl.decide_at(
            RungLoad {
                occupied_extent: active,
                queued,
                ..base
            },
            dt_ms as f64,
        );
        events.push(serde_json::json!({"op": "tick", "dt_ms": dt_ms}));
        let after = ctrl.admission_limit();
        if after > before {
            observed_upgrades += 1;
            events.push(serde_json::json!({"op": "burst_expand", "target_cap": after}));
            events.push(serde_json::json!({
                "op": "switch_rung",
                "new_rung": after,
                "pressure_pct": 10,
                "upgrade": true
            }));
            let admit_n = (after - active).min(queued);
            if admit_n > 0 {
                events.push(serde_json::json!({"op": "admit", "n": admit_n}));
                active += admit_n;
                queued -= admit_n;
            }
        }
    }
    assert!(
        observed_upgrades >= 2 && active > nom,
        "expected multi-step burst expansion, got upgrades={observed_upgrades} active={active}"
    );

    // Phase 2: queue drains; observe real monotonic contractions and dwell timing.
    events.push(serde_json::json!({"op": "enter_drain"}));
    while active > nom {
        let step = (active - nom).min(8);
        active -= step;
        events.push(serde_json::json!({"op": "complete", "n": step}));
        for _ in 0..4 {
            let before = ctrl.admission_limit();
            ctrl.decide_at(
                RungLoad {
                    occupied_extent: active,
                    queued: 0,
                    oldest_wait_ms: 0.0,
                    ..base
                },
                dt_ms as f64,
            );
            events.push(serde_json::json!({"op": "tick", "dt_ms": dt_ms}));
            let after = ctrl.admission_limit();
            assert!(
                after <= before,
                "draining controller must contract monotonically: {before} -> {after}"
            );
            if after < before {
                observed_downgrades += 1;
                events.push(serde_json::json!({
                    "op": "switch_rung",
                    "new_rung": after,
                    "pressure_pct": 15,
                    "upgrade": false
                }));
            }
        }
    }
    assert_eq!(ctrl.admission_limit(), nom);
    assert!(
        observed_downgrades >= 2,
        "expected multi-step monotonic drain contractions, got {observed_downgrades}"
    );

    let payload = serde_json::json!({
        "schema": 1,
        "config": {
            "nominal": nom,
            "max_cap": 128,
            "dwell_ms": 500,
            "dwell_steps": 50,
            "itl_budget_ms": 60,
            "objective": "throughput"
        },
        "events": events
    });
    let cert = lean_verify::call("mux_sched.v1", payload).unwrap();
    assert!(
        cert.ok,
        "real RungController trace rejected by Lean: {:?}",
        cert.reason
    );
}

#[test]
fn dst_long_context_and_slow_hw_never_starves_below_itl_floor() {
    // Cold-start (width=1) with a 32K-64K chunked prefill driving ITL > 1.85x target must still
    // ramp up to itl_floor (nominal/2) rather than pinning the server at concurrency 1-2, while
    // never exceeding itl_floor under hot ITL and still halting immediately on kv_used >= 0.92.
    let cases: &[(&str, &[u32], usize, usize)] = &[
        ("L4-24G-12B", &[1, 2, 4, 6, 8, 12, 16, 24, 32], 12, 6),
        (
            "H100-80G-26B",
            &[1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128],
            48,
            24,
        ),
        ("B200-192G-26B", &[1, 4, 8, 16, 32, 64, 96, 128], 64, 32),
    ];
    for &(name, widths, nom, expected_floor) in cases {
        let ladder = DecodeRungs::new(widths, *widths.last().unwrap() as usize).unwrap();
        let mut ctrl = RungController::new(ladder)
            .with_nominal_max(Some(nom))
            .with_elastic_max(Some(*widths.last().unwrap() as usize));

        // Hot ITL (140 ms vs 60 ms target) from cold start with queued long-context prompts.
        let mut prev = ctrl.admission_limit();
        for _ in 0..200 {
            ctrl.decide(RungLoad {
                occupied_extent: prev.min(2),
                queued: nom,
                oldest_wait_ms: 400.0,
                arrival_rps: 10.0,
                mean_output_tokens: 128.0,
                slo_ms: 250.0,
                kv_used: 0.35,
                prefix_pressure: 0.20,
                observed_itl_ms: 140.0,
                itl_target_ms: Some(60.0),
            });
            let cur = ctrl.admission_limit();
            assert!(
                cur >= prev,
                "{name}: unexpected contraction below floor ({prev} -> {cur})"
            );
            assert!(
                cur <= expected_floor,
                "{name}: exceeded itl_floor {expected_floor} under hot ITL ({cur})"
            );
            prev = cur;
        }
        assert_eq!(
            ctrl.admission_limit(),
            expected_floor,
            "{name}: starved below itl_floor {expected_floor} under cold-start long-context prefill"
        );

        // Long-context KV saturation (kv_used = 0.95) must still block any widening even below floor.
        let ladder2 = DecodeRungs::new(widths, *widths.last().unwrap() as usize).unwrap();
        let mut ctrl2 = RungController::new(ladder2)
            .with_nominal_max(Some(nom))
            .with_elastic_max(Some(*widths.last().unwrap() as usize));
        // Reach width > 1 (second rung) first with moderate KV.
        ctrl2.decide(RungLoad {
            occupied_extent: 1,
            queued: 2,
            oldest_wait_ms: 20.0,
            arrival_rps: 2.0,
            mean_output_tokens: 128.0,
            slo_ms: 250.0,
            kv_used: 0.40,
            prefix_pressure: 0.0,
            observed_itl_ms: 30.0,
            itl_target_ms: Some(60.0),
        });
        let held = ctrl2.admission_limit();
        assert!(held > 1);
        for _ in 0..100 {
            ctrl2.decide(RungLoad {
                occupied_extent: held,
                queued: 16,
                oldest_wait_ms: 500.0,
                arrival_rps: 10.0,
                mean_output_tokens: 128.0,
                slo_ms: 250.0,
                kv_used: 0.95,
                prefix_pressure: 0.0,
                observed_itl_ms: 30.0,
                itl_target_ms: Some(60.0),
            });
            assert_eq!(
                ctrl2.admission_limit(),
                held,
                "{name}: widened past {held} despite long-context kv_used=0.95"
            );
        }
    }
}

#[test]
fn dst_full_attention_mla_long_context_kv_budget_and_tp_scaling() {
    let gib = 1u64 << 30;
    let mib = 1u64 << 20;
    let cfg = default_cfg();

    // Pure full-attention & MLA models (ring_slot_charge == 0) remain unconstrained by
    // auto_nominal_slots across H100 / MI300X / MI350X regardless of host tier size.
    for (vram_total, vram_free) in [
        (80 * gib, 45 * gib),
        (192 * gib, 120 * gib),
        (288 * gib, 180 * gib),
    ] {
        let b = GpuMemoryBudget::compute(GpuMemoryBudgetParams {
            total_bytes: vram_total,
            free_bytes: vram_free,
            packet_batch: 128,
            ring_slot_charge: 0,
            config: &cfg,
        });
        assert_eq!(b.auto_nominal_slots(true, 64 * gib, 256 * mib), None);
        assert_eq!(b.ring_park_slots, 0);
    }

    // TP scaling on hybrid models: sharding weights + KV heads across TP=2 / TP=4 increases
    // usable headroom and shrinks per-slot ring charge, scaling nominal capacity upward.
    let tp1 = GpuMemoryBudget::compute(GpuMemoryBudgetParams {
        total_bytes: 80 * gib,
        free_bytes: 38 * gib,
        packet_batch: 128,
        ring_slot_charge: 180 * mib,
        config: &cfg,
    });
    let tp2 = GpuMemoryBudget::compute(GpuMemoryBudgetParams {
        total_bytes: 80 * gib,
        free_bytes: 58 * gib,
        packet_batch: 128,
        ring_slot_charge: 90 * mib,
        config: &cfg,
    });
    let nom1 = tp1.auto_nominal_slots(true, 64 * gib, 240 * mib).unwrap();
    let nom2 = tp2.auto_nominal_slots(true, 64 * gib, 120 * mib).unwrap();
    assert!(
        nom2 >= nom1 * 2,
        "TP=2 nominal ({nom2}) should scale cleanly above 2x TP=1 ({nom1})"
    );
}

#[test]
fn dst_coupled_speech_pipeline_disables_throughput_narrowing() {
    let ladder = DecodeRungs::new(&[1, 4, 8, 16, 32, 64, 128, 192], 192).unwrap();
    let mut ctrl = RungController::new(ladder);
    ctrl.set_throughput(false);

    // Feed codec-lagged service samples that make narrow rungs look artificially faster.
    for _ in 0..8 {
        ctrl.observe_decode(3, 8.0, std::num::NonZeroUsize::MIN); // rung 16
        ctrl.observe_decode(7, 240.0, std::num::NonZeroUsize::MIN); // rung 192
    }

    let burst = RungLoad {
        occupied_extent: 128,
        queued: 64,
        oldest_wait_ms: 300.0,
        arrival_rps: 40.0,
        mean_output_tokens: 40.0,
        slo_ms: 250.0,
        kv_used: 0.40,
        prefix_pressure: 0.0,
        observed_itl_ms: 0.0,
        itl_target_ms: None,
    };
    for _ in 0..40 {
        ctrl.decide(burst);
    }
    assert_eq!(
        ctrl.admission_limit(),
        192,
        "coupled speech pipeline must hold demand seat 192 instead of falsely narrowing on codec lag"
    );
}

#[test]
fn dst_warm_lru_prefix_cache_never_traps_tts_asr_or_lull_recovery() {
    // 1. TTS / ASR / full-attention models with PLOW_VMM_PREFIX=1 (nominal_seat = None):
    // a warm LRU prefix cache naturally sits at >= 92% occupancy. After a quiet period narrows
    // the rung via LowLoad, incoming traffic must ramp cleanly back to full width (never trapped
    // at width 8 by reclaimable LRU cache occupancy) while still respecting kv_used >= 0.92.
    let speech_ladder = DecodeRungs::new(&[1, 4, 8, 16, 32, 64, 128, 192], 192).unwrap();
    let mut tts = RungController::new(speech_ladder);
    tts.set_throughput(false);
    // Start at rung 8 (e.g. after LowLoad).
    tts.decide(RungLoad {
        occupied_extent: 4,
        queued: 4,
        oldest_wait_ms: 20.0,
        arrival_rps: 8.0,
        mean_output_tokens: 60.0,
        slo_ms: 250.0,
        kv_used: 0.20,
        prefix_pressure: 0.50,
        observed_itl_ms: 15.0,
        itl_target_ms: None,
    });
    assert_eq!(tts.admission_limit(), 8);

    // Burst arrives while LRU prefix cache is 95% warm (kv_used only 0.30).
    for _ in 0..120 {
        tts.decide(RungLoad {
            occupied_extent: tts.admission_limit(),
            queued: 64,
            oldest_wait_ms: 200.0,
            arrival_rps: 40.0,
            mean_output_tokens: 60.0,
            slo_ms: 250.0,
            kv_used: 0.30,
            prefix_pressure: 0.95,
            observed_itl_ms: 20.0,
            itl_target_ms: None,
        });
    }
    assert_eq!(
        tts.admission_limit(),
        192,
        "warm LRU prefix cache trapped TTS/ASR rung below capacity"
    );

    // 2. Hybrid LLM (nominal=48, itl_floor=24) after a quiet lull narrowed it to 8 while LRU
    // prefix cache stayed 93% warm: must recover smoothly up to itl_floor (24), never trapped at
    // 8 and never overshooting into 32/48 while prefix_pressure >= 0.90.
    let llm_ladder = DecodeRungs::new(&[1, 4, 8, 12, 16, 24, 32, 48, 64], 64).unwrap();
    let mut llm = RungController::new(llm_ladder)
        .with_nominal_max(Some(48))
        .with_elastic_max(Some(64));
    llm.decide(RungLoad {
        occupied_extent: 4,
        queued: 4,
        oldest_wait_ms: 20.0,
        arrival_rps: 10.0,
        mean_output_tokens: 45.0,
        slo_ms: 250.0,
        kv_used: 0.20,
        prefix_pressure: 0.40,
        observed_itl_ms: 20.0,
        itl_target_ms: Some(60.0),
    });
    assert_eq!(llm.admission_limit(), 8);

    for _ in 0..120 {
        llm.decide(RungLoad {
            occupied_extent: llm.admission_limit(),
            queued: 32,
            oldest_wait_ms: 300.0,
            arrival_rps: 30.0,
            mean_output_tokens: 45.0,
            slo_ms: 250.0,
            kv_used: 0.40,
            prefix_pressure: 0.93,
            observed_itl_ms: 24.0,
            itl_target_ms: Some(60.0),
        });
    }
    assert_eq!(
        llm.admission_limit(),
        24,
        "hybrid LLM should recover from lull (8 -> 24) without overshooting into 32/48 under 93% prefix"
    );

    // 3. Co-resident voice pipeline (ASR + LLM + TTS via CoSched::Deadline): brief 12-tick
    // co-tenant GPU turns inflating observed_itl_ms to 130 ms must not trigger spurious LLM
    // contractions (filtered by MIN_DWELL_TICKS = 64).
    let voice_ladder = DecodeRungs::new(&[1, 4, 8, 16, 24, 32, 48, 64], 64).unwrap();
    let mut voice_llm = RungController::new(voice_ladder)
        .with_nominal_max(Some(32))
        .with_elastic_max(Some(64));
    voice_llm.decide(RungLoad {
        occupied_extent: 16,
        queued: 16,
        oldest_wait_ms: 20.0,
        arrival_rps: 15.0,
        mean_output_tokens: 40.0,
        slo_ms: 250.0,
        kv_used: 0.35,
        prefix_pressure: 0.50,
        observed_itl_ms: 22.0,
        itl_target_ms: Some(60.0),
    });
    assert_eq!(voice_llm.admission_limit(), 32);
    for _ in 0..12 {
        voice_llm.decide(RungLoad {
            occupied_extent: 32,
            queued: 4,
            oldest_wait_ms: 30.0,
            arrival_rps: 15.0,
            mean_output_tokens: 40.0,
            slo_ms: 250.0,
            kv_used: 0.35,
            prefix_pressure: 0.50,
            observed_itl_ms: 130.0,
            itl_target_ms: Some(60.0),
        });
    }
    assert_eq!(
        voice_llm.admission_limit(),
        32,
        "brief co-tenant ASR/TTS GPU turns must not falsely contract co-resident LLM rung"
    );
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

#[test]
fn dst_seeded_random_multiwave_chaos_and_cooldown_rearm() {
    // 16 deterministic chaos seeds x 4,500 simulated ticks each (72,000 ticks total):
    // multi-wave traffic (warm -> burst1 -> cooldown1 -> burst2 -> partial cooldown -> burst3 ->
    // idle) with random arrivals, bimodal short+long prompt prefill spikes, churn-aware prefix
    // pressure (warm LRU stays 94% full but quiesces on cooldown), and real actuator drain lag.
    let ladder = &[1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128];

    for seed in 1u64..=16 {
        let mut rng = XorShift64(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1));
        let rungs = DecodeRungs::new(ladder, 128).unwrap();
        let mut ctrl = RungController::new(rungs)
            .with_nominal_max(Some(48))
            .with_elastic_max(Some(128))
            .with_elastic_wait_ms(200.0);
        let mut itl = ItlTracker::default();

        let mut active = 1usize;
        let mut queue = 0usize;
        let mut queue_age_ms = 0.0f64;
        let mut churn_ewma = 0.0f64;
        let mut prev_admit = ctrl.admission_limit();
        let mut prev_dir = 0i8;
        let mut reversals = 0usize;
        let mut cooldown1_peak_admit = 0usize;
        let mut burst2_end_admit = 0usize;
        let mut max_admit_seen = 0usize;

        // 7 phases across 4,500 ticks (~112 s simulated wall time at 25 ms/tick):
        // 0..300: warm 0.8x
        // 300..1100: Wave 1 heavy burst 2.8x (random spikes + bimodal long prompts)
        // 1100..2000: Cooldown 1 (0.4x quiet, warm LRU cache stays 94% occupied, 0 churn)
        // 2000..2800: Wave 2 heavy burst 3.0x
        // 2800..3500: Cooldown 2 (0.6x moderate)
        // 3500..4100: Wave 3 random jitter burst (alternating 0.5x / 2.5x micro-bursts)
        // 4100..4500: Full idle drain
        for tick in 0..4500usize {
            let (arrival_prob, burst_mode, long_prompt_prob) = match tick {
                0..300 => (0.28, false, 0.02),
                300..1100 => (0.92, true, 0.14),
                1100..2000 => (0.14, false, 0.01),
                2000..2800 => (0.95, true, 0.16),
                2800..3500 => (0.22, false, 0.02),
                3500..4100 => {
                    if (tick / 60) % 2 == 0 {
                        (0.85, true, 0.12)
                    } else {
                        (0.18, false, 0.02)
                    }
                }
                _ => (0.0, false, 0.0),
            };

            let dt_ms = 18.0 + rng.next_f64() * 16.0; // jittered 18..34 ms wall ticks
            let mut arrivals = 0usize;
            for _ in 0..3 {
                if rng.next_f64() < arrival_prob * 0.45 {
                    arrivals += 1;
                }
            }
            queue = (queue + arrivals).min(512);
            if queue > 0 {
                queue_age_ms = (queue_age_ms + dt_ms).min(10_000.0);
            } else {
                queue_age_ms = 0.0;
            }

            // Stochastic completions (mean service ~45 ticks).
            let mut completed = 0usize;
            for _ in 0..active {
                if rng.next_f64() < (1.0 / 45.0) {
                    completed += 1;
                }
            }
            active = active.saturating_sub(completed);

            // Admit up to current admission_limit.
            let limit = ctrl.admission_limit();
            let free_slots = limit.saturating_sub(active);
            let admitted = free_slots.min(queue);
            active += admitted;
            queue -= admitted;

            // Physical ITL model: decode base + batch cost + stochastic prefill interference.
            let prefill_event = admitted > 0 || (burst_mode && rng.next_f64() < long_prompt_prob);
            let long_prompt = prefill_event && rng.next_f64() < long_prompt_prob;
            let gap_ms = if active == 0 {
                0.0
            } else {
                let base_dec = 16.0 + 0.22 * active as f64;
                let pf_cost = if !prefill_event {
                    0.0
                } else if long_prompt {
                    120.0 + 1.8 * active as f64
                } else if active > 32 {
                    48.0 + 2.8 * (active - 32) as f64
                } else {
                    24.0 + 0.5 * active as f64
                };
                base_dec + pf_cost
            };
            if active > 0 {
                itl.observe(gap_ms);
            } else {
                itl.reset();
            }

            // Churn-aware prefix pressure model: LRU occupancy stays 0.94 once warmed,
            // while churn_ewma rises on burst/wide admissions and decays with tau = 2.0 s.
            let warm_occ = if tick < 120 {
                (tick as f64 / 120.0) * 0.94
            } else {
                0.94
            };
            let churn_rate = if burst_mode && active >= 32 {
                6.0
            } else if admitted >= 2 && active >= 24 {
                3.0
            } else {
                0.0
            };
            let decay = (-(dt_ms / 1000.0) / 2.0).exp();
            churn_ewma = churn_ewma * decay + churn_rate * (1.0 - decay);
            let churn_w = (churn_ewma / 2.0).clamp(0.0, 1.0);
            let pfx_pressure = if warm_occ <= 0.60 {
                warm_occ
            } else {
                0.60 + (warm_occ - 0.60) * churn_w
            };

            let kv_used = ((active as f64) * 0.012).min(0.88);
            ctrl.decide_at(
                RungLoad {
                    occupied_extent: active.max(1),
                    queued: queue,
                    oldest_wait_ms: queue_age_ms,
                    arrival_rps: if burst_mode { 28.0 } else { 8.0 },
                    mean_output_tokens: 45.0,
                    slo_ms: 250.0,
                    kv_used,
                    prefix_pressure: pfx_pressure,
                    observed_itl_ms: if active > 0 { itl.ms() } else { 0.0 },
                    itl_target_ms: Some(60.0),
                },
                dt_ms,
            );

            let cur = ctrl.admission_limit();
            assert!(
                (1..=128).contains(&cur),
                "seed={seed}: out-of-bounds admission {cur}"
            );
            max_admit_seen = max_admit_seen.max(cur);

            if cur != prev_admit {
                let dir = if cur > prev_admit { 1i8 } else { -1i8 };
                // Only count rapid oscillation reversals during sustained Wave 1 / Wave 2 peaks.
                if ((500..1100).contains(&tick) || (2200..2800).contains(&tick))
                    && prev_dir != 0
                    && dir != prev_dir
                {
                    reversals += 1;
                }
                prev_dir = dir;
                prev_admit = cur;
            }
            if (1500..2000).contains(&tick) {
                cooldown1_peak_admit = cooldown1_peak_admit.max(cur);
            }
            if tick == 2799 {
                burst2_end_admit = cur;
            }
        }

        assert!(
            reversals <= 1,
            "seed={seed}: sawtooth oscillation during sustained waves ({reversals} reversals)"
        );
        assert!(
            burst2_end_admit >= 24 && burst2_end_admit <= 48,
            "seed={seed}: Wave 2 settled out of healthy [24, 48] band (got {burst2_end_admit})"
        );
        assert!(
            max_admit_seen >= 32,
            "seed={seed}: never utilized nominal capacity (max={max_admit_seen})"
        );
        assert!(
            cooldown1_peak_admit >= 24,
            "seed={seed}: stuck below floor in cooldown1 ({cooldown1_peak_admit})"
        );
    }
}

#[test]
fn dst_wall_clock_invariance_across_hw_tick_speeds() {
    // Same contraction and backoff cooldown must complete on wall-clock time (~1.6s dwell,
    // ~6.4s cooldown) across 5 ms/tick (fast B200), 25 ms/tick (H100), and 150 ms/tick (slow L4 /
    // long-context chunked prefill), instead of varying 30x in real seconds.
    let ladder = &[1, 4, 8, 16, 24, 32, 48, 64];
    for &(label, dt_ms) in &[("B200-5ms", 5.0), ("H100-25ms", 25.0), ("L4-150ms", 150.0)] {
        let rungs = DecodeRungs::new(ladder, 64).unwrap();
        let mut ctrl = RungController::new(rungs)
            .with_nominal_max(Some(48))
            .with_elastic_max(Some(64));

        let healthy = RungLoad {
            occupied_extent: 48,
            queued: 24,
            oldest_wait_ms: 40.0,
            arrival_rps: 20.0,
            mean_output_tokens: 45.0,
            slo_ms: 250.0,
            kv_used: 0.40,
            prefix_pressure: 0.40,
            observed_itl_ms: 22.0,
            itl_target_ms: Some(60.0),
        };
        ctrl.decide_at(healthy, dt_ms);
        assert_eq!(ctrl.admission_limit(), 48, "{label}: cold ramp failed");

        // Measure wall-clock ms until severe ITL triggers 48 -> 32 contraction.
        let mut contract_ms = 0.0;
        for _ in 0..1000 {
            contract_ms += dt_ms;
            ctrl.decide_at(
                RungLoad {
                    observed_itl_ms: 130.0,
                    ..healthy
                },
                dt_ms,
            );
            if ctrl.admission_limit() == 32 {
                break;
            }
        }
        assert_eq!(ctrl.admission_limit(), 32, "{label}: did not contract");
        assert!(
            (1500.0..=2000.0).contains(&contract_ms),
            "{label}: contraction dwell drifted to {contract_ms:.0} ms (expected ~1600 ms)"
        );

        // Measure wall-clock ms until cooldown clears and healthy traffic re-arms 32 -> 48.
        let mut rearm_ms = 0.0;
        for _ in 0..3000 {
            rearm_ms += dt_ms;
            ctrl.decide_at(
                RungLoad {
                    occupied_extent: 32,
                    observed_itl_ms: 22.0,
                    ..healthy
                },
                dt_ms,
            );
            if ctrl.admission_limit() == 48 {
                break;
            }
        }
        assert_eq!(ctrl.admission_limit(), 48, "{label}: did not re-arm");
        assert!(
            (6300.0..=7200.0).contains(&rearm_ms),
            "{label}: cooldown re-arm drifted to {rearm_ms:.0} ms (expected ~6400 ms)"
        );
    }
}

#[test]
fn dst_non_finite_telemetry_never_corrupts_controller_state() {
    let rungs = DecodeRungs::new(&[1, 4, 8, 16, 32, 48, 64], 64).unwrap();
    let mut ctrl = RungController::new(rungs)
        .with_nominal_max(Some(32))
        .with_elastic_max(Some(64));

    let poison = RungLoad {
        occupied_extent: 8,
        queued: 16,
        oldest_wait_ms: f64::NAN,
        arrival_rps: f64::INFINITY,
        mean_output_tokens: f64::NAN,
        slo_ms: f64::NAN,
        kv_used: f64::NAN,
        prefix_pressure: f64::INFINITY,
        observed_itl_ms: f64::NAN,
        itl_target_ms: Some(f64::NAN),
    };
    for &dt in &[f64::NAN, f64::INFINITY, -10.0, 0.0, 25.0] {
        let d = ctrl.decide_at(poison, dt);
        assert!(d.admission < 7);
        assert!((1..=64).contains(&ctrl.admission_limit()));
    }

    // Controller must still respond normally to healthy load right after non-finite telemetry.
    let healthy = RungLoad {
        occupied_extent: 16,
        queued: 16,
        oldest_wait_ms: 40.0,
        arrival_rps: 20.0,
        mean_output_tokens: 45.0,
        slo_ms: 250.0,
        kv_used: 0.35,
        prefix_pressure: 0.30,
        observed_itl_ms: 20.0,
        itl_target_ms: Some(60.0),
    };
    for _ in 0..16 {
        ctrl.decide_at(healthy, 25.0);
    }
    assert_eq!(ctrl.admission_limit(), 32);
}
