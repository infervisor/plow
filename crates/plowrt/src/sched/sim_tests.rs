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

    let load = RungLoad {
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
    ctrl.decide(RungLoad {
        oldest_wait_ms: 20.0,
        ..load
    });
    assert_eq!(ctrl.admission_limit(), nom);

    // Burst expand via real RungController.
    for _ in 0..10 {
        ctrl.decide(load);
    }
    let burst_cap = ctrl.admission_limit();
    assert!(burst_cap > nom);

    // Build Lean mux_sched.v1 trace from the real controller's observed burst & drain transitions.
    let mut events = vec![
        serde_json::json!({"op": "arrive", "n": burst_cap}),
        serde_json::json!({"op": "burst_expand", "target_cap": burst_cap}),
        serde_json::json!({"op": "admit", "n": burst_cap}),
        serde_json::json!({"op": "enter_drain"}),
    ];

    let mut active = burst_cap;
    while active > nom {
        let step = (active - nom).min(8);
        active -= step;
        for _ in 0..8 {
            ctrl.decide(RungLoad {
                occupied_extent: active,
                queued: 0,
                oldest_wait_ms: 0.0,
                ..load
            });
        }
        events.push(serde_json::json!({"op": "complete", "n": step}));
    }
    assert_eq!(ctrl.admission_limit(), nom);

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
