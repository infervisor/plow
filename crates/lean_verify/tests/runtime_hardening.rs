//! End-to-end Rust ↔ Lean checks for the three runtime-hardening endpoints:
//! * `kv_tier_trace.v1` (`Plow.KvTier`)
//! * `mux_sched.v1` (`Plow.MuxSched`)
//! * `kv_budget.v1` (`Plow.KvBudget`)

use serde_json::{json, Value};

#[test]
#[ignore = "requires built plow_verify; CPU-only"]
fn kv_tier_trace_accepts_valid_lifecycle_and_rejects_every_violation() {
    // 1. Valid trace: acquire shared + unique blocks, hold shared, busy spill does NOT evict host,
    //    unique spills cleanly, cancel-on-attach retains device slot, HostFull unlocks host eviction,
    //    OOM partial restore keeps boundary on host, completed restore returns to device, reclaim unheld.
    let valid = json!({
        "schema": 1,
        "events": [
            {"op": "acquire", "id": 1},
            {"op": "acquire", "id": 2},
            {"op": "acquire", "id": 3},
            {"op": "publish_boundary", "bid": 10, "blocks": [1, 2]},
            {"op": "publish_boundary", "bid": 11, "blocks": [3]},
            {"op": "hold", "id": 1},
            {"op": "spill_start", "bid": 10, "outcome": "busy"},
            {"op": "unhold", "id": 1},
            {"op": "spill_start", "bid": 10, "outcome": "spilled"},
            {"op": "cancel_spill", "id": 1},
            {"op": "reap_spill", "id": 1},
            {"op": "reap_spill", "id": 2},
            {"op": "restore_start", "bid": 10, "complete": false},
            {"op": "restore_start", "bid": 10, "complete": true},
            {"op": "reap_restore", "id": 2},
            {"op": "spill_start", "bid": 11, "outcome": "spilled"},
            {"op": "reap_spill", "id": 3},
            {"op": "spill_start", "bid": 10, "outcome": "host_full"},
            {"op": "evict_host", "bid": 11},
            {"op": "release_dep", "id": 2},
            {"op": "reclaim_device", "id": 2}
        ]
    });

    // 2. Negative: host eviction right after Busy spill must be rejected.
    let evict_after_busy = json!({
        "schema": 1,
        "events": [
            {"op": "acquire", "id": 1},
            {"op": "acquire", "id": 2},
            {"op": "publish_boundary", "bid": 10, "blocks": [1]},
            {"op": "publish_boundary", "bid": 11, "blocks": [2]},
            {"op": "spill_start", "bid": 11, "outcome": "spilled"},
            {"op": "reap_spill", "id": 2},
            {"op": "hold", "id": 1},
            {"op": "spill_start", "bid": 10, "outcome": "busy"},
            {"op": "evict_host", "bid": 11}
        ]
    });

    // 3. Negative: reclaiming a held block (DMA/UAF race) must be rejected.
    let reclaim_held = json!({
        "schema": 1,
        "events": [
            {"op": "acquire", "id": 1},
            {"op": "release_dep", "id": 1},
            {"op": "hold", "id": 1},
            {"op": "reclaim_device", "id": 1}
        ]
    });

    // 4. Negative: reaping an in-flight spill while still held must be rejected.
    let reap_held_spill = json!({
        "schema": 1,
        "events": [
            {"op": "acquire", "id": 1},
            {"op": "publish_boundary", "bid": 10, "blocks": [1]},
            {"op": "spill_start", "bid": 10, "outcome": "spilled"},
            {"op": "hold", "id": 1},
            {"op": "reap_spill", "id": 1}
        ]
    });

    // 5. Negative: calling `restore_start` on an already-device boundary must be rejected.
    let restore_device = json!({
        "schema": 1,
        "events": [
            {"op": "acquire", "id": 1},
            {"op": "publish_boundary", "bid": 10, "blocks": [1]},
            {"op": "restore_start", "bid": 10, "complete": true}
        ]
    });

    let cases: Vec<(&str, Value, bool)> = vec![
        ("valid lifecycle", valid, true),
        ("evict after busy spill", evict_after_busy, false),
        ("reclaim held block", reclaim_held, false),
        ("reap held spill", reap_held_spill, false),
        ("restore device boundary", restore_device, false),
    ];
    let requests: Vec<_> = cases
        .iter()
        .map(|(_, p, _)| ("kv_tier_trace.v1", p.clone()))
        .collect();
    let certs = lean_verify::call_batch(&requests).unwrap();
    for ((what, _, ok), cert) in cases.iter().zip(certs) {
        assert_eq!(cert.ok, *ok, "{what}: {:?}", cert.reason);
    }
}

#[test]
#[ignore = "requires built plow_verify; CPU-only"]
fn mux_sched_invariants_hold_and_reject_violations() {
    let valid_cfg = |obj: &str| {
        json!({
            "nominal": 32,
            "max_cap": 64,
            "dwell_ms": 500,
            "dwell_steps": 50,
            "itl_budget_ms": 40,
            "objective": obj
        })
    };

    // Valid burst -> drain -> monotonic contraction -> dwell -> hysteresis rung switch (throughput mode).
    let valid_throughput = json!({
        "schema": 1,
        "config": valid_cfg("throughput"),
        "events": [
            {"op": "arrive", "n": 48},
            {"op": "burst_expand", "target_cap": 48},
            {"op": "admit", "n": 48},
            {"op": "enter_drain"},
            {"op": "complete", "n": 8},
            {"op": "complete", "n": 8},
            {"op": "tick", "dt_ms": 500},
            {"op": "switch_rung", "new_rung": 48, "pressure_pct": 10, "upgrade": true},
            {"op": "tick", "dt_ms": 600},
            {"op": "switch_rung", "new_rung": 32, "pressure_pct": 15, "upgrade": false}
        ]
    });

    // Negative 1: zero ITL budget under throughput objective must be rejected (PR #160 invariant).
    let zero_itl_throughput = json!({
        "schema": 1,
        "config": {
            "nominal": 32,
            "max_cap": 64,
            "dwell_ms": 500,
            "dwell_steps": 50,
            "itl_budget_ms": 0,
            "objective": "throughput"
        },
        "events": []
    });

    // Negative 2: burst expansion while draining violates Monotonic Burst Draining.
    let expand_while_draining = json!({
        "schema": 1,
        "config": valid_cfg("latency"),
        "events": [
            {"op": "arrive", "n": 48},
            {"op": "burst_expand", "target_cap": 48},
            {"op": "admit", "n": 48},
            {"op": "enter_drain"},
            {"op": "burst_expand", "target_cap": 64}
        ]
    });

    // Negative 3: rung switch before minimum dwell time / steps must be rejected.
    let premature_rung_switch = json!({
        "schema": 1,
        "config": valid_cfg("throughput"),
        "events": [
            {"op": "tick", "dt_ms": 100},
            {"op": "switch_rung", "new_rung": 48, "pressure_pct": 20, "upgrade": true}
        ]
    });

    // Negative 4: downgrade below 12% hysteresis margin must be rejected.
    let weak_downgrade = json!({
        "schema": 1,
        "config": valid_cfg("latency"),
        "events": [
            {"op": "tick", "dt_ms": 500},
            {"op": "switch_rung", "new_rung": 32, "pressure_pct": 10, "upgrade": false}
        ]
    });

    let cases: Vec<(&str, Value, bool)> = vec![
        ("valid throughput trace", valid_throughput, true),
        ("zero itl under throughput", zero_itl_throughput, false),
        ("expand while draining", expand_while_draining, false),
        ("premature rung switch", premature_rung_switch, false),
        ("weak downgrade hysteresis", weak_downgrade, false),
    ];
    let requests: Vec<_> = cases
        .iter()
        .map(|(_, p, _)| ("mux_sched.v1", p.clone()))
        .collect();
    let certs = lean_verify::call_batch(&requests).unwrap();
    for ((what, _, ok), cert) in cases.iter().zip(certs) {
        assert_eq!(cert.ok, *ok, "{what}: {:?}", cert.reason);
    }
}

#[test]
#[ignore = "requires built plow_verify; CPU-only"]
fn kv_budget_accepts_production_models_and_rejects_overcommit() {
    let gib = 1024u64 * 1024 * 1024;
    let mib = 1024u64 * 1024;

    // Gemma-4 26B FP8 on 80 GiB H100 + 256 GiB host RAM
    let g26 = json!({
        "vram_total": 80 * gib,
        "vram_weights": 28 * gib,
        "vram_floor": 3200 * mib,
        "ring_slot_charge": 200 * mib,
        "nominal_slots": 33,
        "max_slots": 128,
        "dev_cap": 40 * gib,
        "mem_total": 256 * gib,
        "mem_avail": 234 * gib,
        "host_cap": 64 * gib,
        "spill_headroom": 2 * gib,
        "inflight_cap": 256 * mib
    });

    // Gemma-4 31B FP8 on 80 GiB H100 tight 6 GiB device cache
    let g31_tight = json!({
        "vram_total": 80 * gib,
        "vram_weights": 32 * gib,
        "vram_floor": 3200 * mib,
        "ring_slot_charge": 800 * mib,
        "nominal_slots": 7,
        "max_slots": 32,
        "dev_cap": 6 * gib,
        "mem_total": 256 * gib,
        "mem_avail": 234 * gib,
        "host_cap": 62 * gib,
        "spill_headroom": 2 * gib,
        "inflight_cap": 1536 * mib
    });

    // Pure full-attention model (zero sliding ring charge)
    let full_attn = json!({
        "vram_total": 80 * gib,
        "vram_weights": 30 * gib,
        "vram_floor": 3200 * mib,
        "ring_slot_charge": 0,
        "nominal_slots": 64,
        "max_slots": 64,
        "dev_cap": 40 * gib,
        "mem_total": 256 * gib,
        "mem_avail": 200 * gib,
        "host_cap": 64 * gib,
        "spill_headroom": 2 * gib,
        "inflight_cap": 512 * mib
    });

    // Negative 1: VRAM tier overcommit (weights + parked rings + dev_cap + floor > vram_total)
    let vram_overcommit = json!({
        "vram_total": 80 * gib,
        "vram_weights": 35 * gib,
        "vram_floor": 4 * gib,
        "ring_slot_charge": 800 * mib,
        "nominal_slots": 16,
        "max_slots": 32,
        "dev_cap": 35 * gib,
        "mem_total": 256 * gib,
        "mem_avail": 234 * gib,
        "host_cap": 64 * gib,
        "spill_headroom": 2 * gib,
        "inflight_cap": 512 * mib
    });

    // Negative 2: host cap exceeds MemTotal / 4
    let host_over_quarter = json!({
        "vram_total": 80 * gib,
        "vram_weights": 28 * gib,
        "vram_floor": 3200 * mib,
        "ring_slot_charge": 200 * mib,
        "nominal_slots": 33,
        "max_slots": 128,
        "dev_cap": 40 * gib,
        "mem_total": 256 * gib,
        "mem_avail": 234 * gib,
        "host_cap": 80 * gib,
        "spill_headroom": 2 * gib,
        "inflight_cap": 256 * mib
    });

    // Negative 3: host cap breaches MemAvailable - max(MemTotal/8, 16 GiB)
    let host_breaches_reserve = json!({
        "vram_total": 80 * gib,
        "vram_weights": 28 * gib,
        "vram_floor": 3200 * mib,
        "ring_slot_charge": 200 * mib,
        "nominal_slots": 33,
        "max_slots": 128,
        "dev_cap": 40 * gib,
        "mem_total": 256 * gib,
        "mem_avail": 80 * gib,
        "host_cap": 60 * gib,
        "spill_headroom": 2 * gib,
        "inflight_cap": 256 * mib
    });

    let cases: Vec<(&str, Value, bool)> = vec![
        (
            "prod shapes (g26 + g31 + full_attn)",
            json!({"schema": 1, "budgets": [g26, g31_tight, full_attn]}),
            true,
        ),
        (
            "vram overcommit",
            json!({"schema": 1, "budgets": [vram_overcommit]}),
            false,
        ),
        (
            "host cap > memTotal/4",
            json!({"schema": 1, "budgets": [host_over_quarter]}),
            false,
        ),
        (
            "host breaches reserve",
            json!({"schema": 1, "budgets": [host_breaches_reserve]}),
            false,
        ),
    ];
    let requests: Vec<_> = cases
        .iter()
        .map(|(_, p, _)| ("kv_budget.v1", p.clone()))
        .collect();
    let certs = lean_verify::call_batch(&requests).unwrap();
    for ((what, _, ok), cert) in cases.iter().zip(certs) {
        assert_eq!(cert.ok, *ok, "{what}: {:?}", cert.reason);
    }
}
