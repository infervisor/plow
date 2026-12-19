//! `kv_ring.v1`: the packed prefill launches the runtime planner binds for the production
//! sliding-ring shapes (4de53bf6 H100 bundles) are accepted; a ring too short for the rows a
//! launch writes, an unstaged or unmasked plan on a staged ring, a split slot and a context
//! overrun are rejected.

use plow_asset::kv_ring::{commit_launches, launch, launches, Ring, Shape};
use serde_json::{json, Value};

const RUNGS: &[u32] = &[512, 1024, 2048, 4096, 8192];

fn shape(
    max_request_rows: Option<u32>,
    stage_rows: Option<u32>,
    batch: usize,
    max_ctx: usize,
) -> Shape<'static> {
    Shape {
        rungs: RUNGS,
        max_request_rows,
        stage_rows,
        batch,
        max_ctx,
    }
}

fn payload(launches: Vec<Value>) -> Value {
    json!({"schema": 1, "launches": launches})
}

#[test]
#[ignore = "requires built plow_verify; CPU-only"]
fn production_ring_launches_hold_and_each_mutation_rejects() {
    let staged = |ctx| Ring {
        ring: 2048,
        window: 1024,
        capacity: ctx,
    };
    let e4b = Ring {
        ring: 4096,
        window: 512,
        capacity: 8192,
    };
    let build = |ring: Ring, s: Shape<'_>| payload(launches(&[ring], &s).unwrap());
    let mut cases = vec![
        (
            "12b",
            build(staged(16384), shape(Some(4096), Some(1024), 128, 16384)),
            true,
        ),
        (
            "26b",
            build(staged(131072), shape(Some(4096), Some(1024), 128, 131072)),
            true,
        ),
        (
            "31b",
            build(staged(16384), shape(Some(4096), Some(1024), 8, 16384)),
            true,
        ),
        ("e4b", build(e4b, shape(Some(2048), None, 128, 8192)), true),
        (
            "12b unstaged",
            build(staged(16384), shape(Some(4096), None, 128, 16384)),
            false,
        ),
        (
            "12b unmasked",
            build(staged(16384), shape(None, None, 128, 16384)),
            false,
        ),
        (
            "e4b half ring",
            build(
                Ring {
                    ring: 2048,
                    ..e4b
                },
                shape(Some(2048), None, 128, 8192),
            ),
            false,
        ),
        (
            "e4b wider window",
            build(
                Ring {
                    window: 2050,
                    ..e4b
                },
                shape(Some(2048), None, 128, 8192),
            ),
            false,
        ),
    ];
    let ring = staged(16384);
    let split = launch(ring, &[0, 0, 1, 0], &[0, 1, 0, 2]).unwrap();
    cases.push(("split slot", payload(vec![split]), false));
    let overrun = launch(
        Ring {
            capacity: 100,
            ..ring
        },
        &[0, 0],
        &[99, 100],
    )
    .unwrap();
    cases.push(("context overrun", payload(vec![overrun]), false));
    let ok = launch(ring, &[0, 0, -1, 3], &[99, 100, 0, 7]).unwrap();
    cases.push(("hand launch", payload(vec![ok]), true));

    // Schema 2: non-power-of-two 64-aligned ring (ring = 1280, stage = 256).
    let r1280 = Ring {
        ring: 1280,
        window: 1024,
        capacity: 131072,
    };
    cases.push((
        "schema2 r1280 s256",
        json!({"schema": 2, "launches": launches(&[r1280], &shape(Some(4096), Some(256), 128, 131072)).unwrap()}),
        true,
    ));
    cases.push((
        "schema2 r1280 s512 overflow",
        json!({"schema": 2, "launches": launches(&[r1280], &shape(Some(4096), Some(512), 128, 131072)).unwrap()}),
        false,
    ));

    // Schema 3: scratch-prefill tail commit (ring = 1088, zero staging, 4K chunk + riders).
    let r1088 = Ring {
        ring: 1088,
        window: 1024,
        capacity: 131072,
    };
    cases.push((
        "schema3 r1088 scratch commit",
        json!({"schema": 3, "launches": commit_launches(&[r1088], &shape(Some(4096), None, 128, 131072), 8192).unwrap()}),
        true,
    ));
    cases.push((
        "schema3 ring < window + k_max",
        json!({"schema": 3, "launches": [{
            "ring": 1024, "window": 1024, "k_max": 7, "capacity": 131072, "scratch_rows": 4096,
            "spans": [{"slot": 0, "q0": 0, "qlen": 4096, "kvlen": 4096}]
        }]}),
        false,
    ));
    cases.push((
        "schema3 overlapping scratch",
        json!({"schema": 3, "launches": [{
            "ring": 1088, "window": 1024, "k_max": 7, "capacity": 131072, "scratch_rows": 4096,
            "spans": [
                {"slot": 0, "q0": 0, "qlen": 64, "kvlen": 64},
                {"slot": 1, "q0": 32, "qlen": 64, "kvlen": 100}
            ]
        }]}),
        false,
    ));
    cases.push((
        "schema3 duplicate slot",
        json!({"schema": 3, "launches": [{
            "ring": 1088, "window": 1024, "k_max": 7, "capacity": 131072, "scratch_rows": 4096,
            "spans": [
                {"slot": 3, "q0": 0, "qlen": 1, "kvlen": 50},
                {"slot": 3, "q0": 1, "qlen": 64, "kvlen": 114}
            ]
        }]}),
        false,
    ));
    cases.push((
        "schema3 scratch overrun",
        json!({"schema": 3, "launches": [{
            "ring": 1088, "window": 1024, "k_max": 7, "capacity": 131072, "scratch_rows": 4096,
            "spans": [{"slot": 0, "q0": 4000, "qlen": 128, "kvlen": 4128}]
        }]}),
        false,
    ));

    let requests: Vec<_> = cases
        .iter()
        .map(|(_, p, _)| ("kv_ring.v1", p.clone()))
        .collect();
    let certs = lean_verify::call_batch(&requests).unwrap();
    for ((what, _, ok), cert) in cases.iter().zip(certs) {
        assert_eq!(cert.ok, *ok, "{what}: {:?}", cert.reason);
    }
}
