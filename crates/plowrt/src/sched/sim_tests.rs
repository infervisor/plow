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
