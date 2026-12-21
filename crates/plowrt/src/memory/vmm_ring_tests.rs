use super::*;
use std::collections::BTreeMap;
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Call {
    Reserve,
    Create,
    Map,
    Access,
}
#[derive(Default)]
struct Ledger {
    calls: Vec<Call>,
    fail: Option<(Call, usize)>,
    next_va: u64,
    next_handle: u64,
    reserved: BTreeMap<u64, u64>,
    handles: BTreeMap<u64, u64>,
    mapped: BTreeMap<u64, (u64, u64, bool)>,
    multi_map: bool,
    /// Successful driver calls, as `vmm_trace.v1` events (lean-plow `Plow/KvRing.lean`).
    trace: Vec<serde_json::Value>,
}
struct Mock(Mutex<Ledger>, u64);
impl Default for Mock {
    fn default() -> Self {
        Self(Mutex::new(Ledger::default()), 64)
    }
}
impl Mock {
    fn with_granularity(granularity: u64) -> Self {
        Self(Mutex::new(Ledger::default()), granularity)
    }
    fn call(&self, call: Call) -> Result<()> {
        let mut s = self.0.lock().unwrap();
        s.calls.push(call);
        if let Some((stage, remaining)) = s.fail.as_mut() {
            if *stage == call {
                *remaining -= 1;
                if *remaining == 0 {
                    s.fail = None;
                    return Err(RuntimeError::Oom("injected ring allocation failure".into()));
                }
            }
        }
        Ok(())
    }
    fn fail(&self, call: Call, after: usize) {
        self.0.lock().unwrap().fail = Some((call, after));
    }
    fn calls(&self) -> usize {
        self.0.lock().unwrap().calls.len()
    }
    fn empty(&self) {
        let s = self.0.lock().unwrap();
        assert!(s.reserved.is_empty() && s.handles.is_empty() && s.mapped.is_empty());
    }
}
impl VmmOps for Mock {
    fn granularity(&self) -> Result<u64> {
        Ok(self.1)
    }
    fn reserve(&self, bytes: u64) -> Result<u64> {
        self.call(Call::Reserve)?;
        let mut s = self.0.lock().unwrap();
        let va = 0x10000000 + s.next_va;
        s.next_va += bytes;
        assert_eq!(s.reserved.insert(va, bytes), None);
        s.trace
            .push(serde_json::json!({"op": "reserve", "va": va, "bytes": bytes}));
        Ok(va)
    }
    fn address_free(&self, va: u64, bytes: u64) {
        let mut s = self.0.lock().unwrap();
        assert!(!s.mapped.keys().any(|&p| p >= va && p < va + bytes));
        assert_eq!(s.reserved.remove(&va), Some(bytes));
        s.trace
            .push(serde_json::json!({"op": "address_free", "va": va, "bytes": bytes}));
    }
    fn create(&self, bytes: u64) -> Result<u64> {
        self.call(Call::Create)?;
        let mut s = self.0.lock().unwrap();
        s.next_handle += 1;
        let handle = s.next_handle;
        assert_eq!(s.handles.insert(handle, bytes), None);
        s.trace
            .push(serde_json::json!({"op": "create", "handle": handle, "bytes": bytes}));
        Ok(handle)
    }
    fn release(&self, handle: u64) {
        let mut s = self.0.lock().unwrap();
        assert!(!s.mapped.values().any(|&(_, h, _)| h == handle));
        assert!(s.handles.remove(&handle).is_some());
        s.trace
            .push(serde_json::json!({"op": "release", "handle": handle}));
    }
    fn map(&self, va: u64, bytes: u64, handle: u64) -> Result<()> {
        self.call(Call::Map)?;
        let mut s = self.0.lock().unwrap();
        assert_eq!(s.handles.get(&handle), Some(&bytes));
        assert!(s
            .reserved
            .iter()
            .any(|(&p, &n)| va >= p && va + bytes <= p + n));
        let multi = s.multi_map;
        assert!(!s
            .mapped
            .iter()
            .any(|(&p, &(n, h, _))| (h == handle && !multi) || (va < p + n && p < va + bytes)));
        assert_eq!(s.mapped.insert(va, (bytes, handle, false)), None);
        s.trace
            .push(serde_json::json!({"op": "map", "va": va, "bytes": bytes, "handle": handle}));
        Ok(())
    }
    fn unmap(&self, va: u64, bytes: u64) {
        let mut s = self.0.lock().unwrap();
        let (n, _, _) = s.mapped.remove(&va).expect("exact mapped range");
        assert_eq!(n, bytes);
        s.trace
            .push(serde_json::json!({"op": "unmap", "va": va, "bytes": bytes}));
    }
    fn set_access(&self, va: u64, bytes: u64) -> Result<()> {
        self.call(Call::Access)?;
        let mut s = self.0.lock().unwrap();
        let m = s.mapped.get_mut(&va).expect("mapped before access");
        assert_eq!(m.0, bytes);
        m.2 = true;
        s.trace
            .push(serde_json::json!({"op": "access", "va": va, "bytes": bytes}));
        Ok(())
    }
    fn alloc(&self, _: u64) -> Result<u64> {
        panic!("rings cannot allocate snapshots")
    }
    fn free(&self, _: u64) {
        panic!("rings cannot free snapshots")
    }
    fn copy_dtod(&self, _: u64, _: u64, _: u64) -> Result<()> {
        panic!("rings cannot copy prefixes")
    }
}

#[test]
fn sub_granularity_slots_share_aligned_backing() {
    let granularity = 2 << 20;
    let ops = Arc::new(Mock::with_granularity(granularity));
    let tensors = [LiveRingTensor {
        tensor: 3,
        slot_bytes: 1 << 20,
    }];
    let mut rings = VmmRings::new(ops.clone(), &tensors, 3).unwrap();
    assert_eq!(rings.stats().reserved_bytes, 2 * granularity);

    rings.ensure_slot(0).unwrap();
    rings.ensure_slot(1).unwrap();
    rings.ensure_slot(2).unwrap();

    let s = ops.0.lock().unwrap();
    assert_eq!(s.mapped.len(), 2);
    assert!(s
        .mapped
        .iter()
        .all(|(&va, &(bytes, _, _))| va % granularity == 0 && bytes == granularity));
    drop(s);
    drop(rings);
    ops.empty();
}

#[test]
fn releasing_shared_granules_waits_for_the_last_slot_and_remaps_cleanly() {
    let granularity = 2 << 20;
    let ops = Arc::new(Mock::with_granularity(granularity));
    let tensors = [LiveRingTensor {
        tensor: 3,
        slot_bytes: 1 << 20,
    }];
    let mut rings = VmmRings::new(ops.clone(), &tensors, 3).unwrap();
    for slot in 0..3 {
        rings.ensure_slot(slot).unwrap();
    }
    assert_eq!(rings.stats().resident_bytes, 2 * granularity);

    rings.release_slot(0);
    assert_eq!(rings.stats().resident_bytes, 2 * granularity);
    assert_eq!(ops.0.lock().unwrap().mapped.len(), 2);
    rings.release_slot(1);
    assert_eq!(rings.stats().resident_bytes, granularity);
    assert_eq!(ops.0.lock().unwrap().mapped.len(), 1);
    rings.release_slot(2);
    assert_eq!(rings.stats().resident_bytes, 0);
    assert_eq!(rings.stats().mapped_slots, 0);
    assert!(ops.0.lock().unwrap().mapped.is_empty());

    rings.ensure_slot(1).unwrap();
    assert_eq!(rings.stats().resident_bytes, granularity);
    assert_eq!(rings.stats().mapped_slots, 1);
    rings.release_slot(1);
    assert_eq!(rings.stats().resident_bytes, 0);
    drop(rings);
    ops.empty();
}

#[test]
fn failed_slot_mapping_rolls_back_shared_granule_references() {
    let granularity = 2 << 20;
    let ops = Arc::new(Mock::with_granularity(granularity));
    let tensors = [
        LiveRingTensor {
            tensor: 3,
            slot_bytes: 1 << 20,
        },
        LiveRingTensor {
            tensor: 8,
            slot_bytes: granularity,
        },
    ];
    let mut rings = VmmRings::new(ops.clone(), &tensors, 2).unwrap();
    rings.ensure_slot(0).unwrap();
    let stats = rings.stats();
    ops.fail(Call::Create, 1);
    assert!(rings.ensure_slot(1).is_err());
    assert_eq!(rings.stats(), stats);

    rings.release_slot(0);
    assert_eq!(rings.stats().resident_bytes, 0);
    assert!(ops.0.lock().unwrap().mapped.is_empty());
    drop(rings);
    ops.empty();
}

fn tensors() -> [LiveRingTensor; 2] {
    [
        LiveRingTensor {
            tensor: 3,
            slot_bytes: 128,
        },
        LiveRingTensor {
            tensor: 8,
            slot_bytes: 256,
        },
    ]
}

#[test]
fn release_reclaims_exclusive_slots_and_repairs_prefix_tracking() {
    let ops = Arc::new(Mock::default());
    let mut rings = VmmRings::new(ops.clone(), &tensors(), 4).unwrap();
    rings.ensure_prefix(4).unwrap();
    assert_eq!(rings.stats().resident_bytes, 4 * 384);

    rings.release_slot(1);
    assert_eq!(rings.stats().resident_bytes, 3 * 384);
    assert_eq!(rings.stats().mapped_slots, 3);
    assert_eq!(rings.stats().mapped_prefix, 1);
    rings.release_slot(1);
    assert_eq!(rings.stats().resident_bytes, 3 * 384);

    rings.ensure_prefix(4).unwrap();
    assert_eq!(rings.stats().resident_bytes, 4 * 384);
    assert_eq!(rings.stats().mapped_slots, 4);
    assert_eq!(rings.stats().mapped_prefix, 4);
    for slot in 0..4 {
        rings.release_slot(slot);
    }
    assert_eq!(rings.stats().resident_bytes, 0);
    assert_eq!(rings.stats().mapped_slots, 0);
    assert_eq!(rings.stats().mapped_prefix, 0);
    drop(rings);
    ops.empty();
}

#[test]
fn cold_prefill_holes_expand_to_actual_prefix_and_retain_without_driver_calls() {
    let ops = Arc::new(Mock::default());
    let mut rings = VmmRings::new(ops.clone(), &tensors(), 16).unwrap();
    let bases = [rings.tensor_va(3).unwrap(), rings.tensor_va(8).unwrap()];
    assert_eq!(rings.stats().reserved_bytes, 16 * 384);
    for (slot, rows, prefill_count) in [(0, 1, 1), (3, 4, 2), (15, 16, 5)] {
        rings.ensure_slot(slot).unwrap();
        assert_eq!(rings.stats().mapped_slots, prefill_count);
        rings.ensure_prefix(rows).unwrap();
        assert_eq!(rings.stats().mapped_prefix, rows);
        assert_eq!(rings.stats().resident_bytes, rows as u64 * 384);
    }
    let calls = ops.calls();
    for _ in 0..16 {
        for slot in 0..16 {
            rings.ensure_slot(slot).unwrap();
            rings.ensure_prefix(slot + 1).unwrap();
        }
    }
    assert_eq!(
        ops.calls(),
        calls,
        "retained reset/re-entry must not call the driver"
    );
    assert_eq!(
        bases,
        [rings.tensor_va(3).unwrap(), rings.tensor_va(8).unwrap()]
    );
    assert!(rings.ensure_slot(16).is_err() && rings.ensure_prefix(17).is_err());
    assert_eq!(ops.calls(), calls);
    let s = ops.0.lock().unwrap();
    assert_eq!(s.mapped.len(), 32);
    assert!(s.mapped.values().all(|m| m.2));
    drop(s);
    drop(rings);
    ops.empty();
}

#[test]
fn failed_new_slot_unwinds_every_partial_stage_without_disturbing_old_slots() {
    for stage in [Call::Create, Call::Map, Call::Access] {
        for nth in 1..=2 {
            let ops = Arc::new(Mock::default());
            let mut rings = VmmRings::new(ops.clone(), &tensors(), 16).unwrap();
            rings.ensure_slot(0).unwrap();
            let stats = rings.stats();
            let maps = ops.0.lock().unwrap().mapped.clone();
            ops.fail(stage, nth);
            assert!(rings.ensure_slot(3).is_err(), "{stage:?} {nth}");
            assert_eq!(rings.stats(), stats);
            assert_eq!(ops.0.lock().unwrap().mapped, maps);
            assert_eq!(ops.0.lock().unwrap().handles.len(), 2);
            rings.ensure_prefix(4).unwrap();
            assert_eq!(rings.stats().mapped_slots, 4);
            assert!(ops.0.lock().unwrap().mapped.values().all(|m| m.2));
            drop(rings);
            ops.empty();
        }
    }
}

#[test]
fn constructor_failure_and_invalid_geometry_leak_no_reservations() {
    for nth in 1..=2 {
        let ops = Arc::new(Mock::default());
        ops.fail(Call::Reserve, nth);
        assert!(VmmRings::new(ops.clone(), &tensors(), 16).is_err());
        ops.empty();
    }
    let cases = [
        (
            vec![LiveRingTensor {
                tensor: 0,
                slot_bytes: 0,
            }],
            16,
        ),
        (vec![tensors()[0], tensors()[0]], 16),
        (
            vec![LiveRingTensor {
                tensor: 0,
                slot_bytes: u64::MAX - 63,
            }],
            16,
        ),
        (tensors().to_vec(), 0),
    ];
    for (t, b) in cases {
        let ops = Arc::new(Mock::default());
        assert!(VmmRings::new(ops.clone(), &t, b).is_err());
        assert_eq!(ops.calls(), 0);
        ops.empty();
    }
}

#[test]
fn serialized_concurrent_ensure_calls_do_not_duplicate_backing() {
    let ops = Arc::new(Mock::default());
    let rings = Mutex::new(VmmRings::new(ops.clone(), &tensors(), 16).unwrap());
    std::thread::scope(|scope| {
        for rows in [4, 16, 1, 8, 16, 4] {
            let rings = &rings;
            scope.spawn(move || {
                rings.lock().unwrap().ensure_prefix(rows).unwrap();
            });
        }
    });
    assert_eq!(rings.lock().unwrap().stats().mapped_slots, 16);
    assert_eq!(ops.0.lock().unwrap().handles.len(), 32);
    drop(rings);
    ops.empty();
}

#[test]
fn failed_prefix_expansion_exposes_only_complete_accessible_slots() {
    let ops = Arc::new(Mock::default());
    let mut rings = VmmRings::new(ops.clone(), &tensors(), 16).unwrap();
    ops.fail(Call::Access, 5);
    assert!(rings.ensure_prefix(4).is_err());
    assert_eq!(rings.stats().mapped_prefix, 2);
    assert_eq!(rings.stats().mapped_slots, 2);
    assert_eq!(rings.stats().resident_bytes, 2 * 384);
    assert!(ops.0.lock().unwrap().mapped.values().all(|m| m.2));
    assert_eq!(ops.0.lock().unwrap().handles.len(), 4);
    rings.ensure_prefix(4).unwrap();
    assert_eq!(rings.stats().mapped_prefix, 4);
    drop(rings);
    ops.empty();
}

#[test]
#[ignore = "CPU actual ring packet; set TEST_LIVE_RING_PACKET"]
fn actual_packet_ring_prefix_reservations() {
    let path = std::env::var("TEST_LIVE_RING_PACKET").unwrap();
    let blob = crate::asset::devblob::DevBlob::parse(&std::fs::read(&path).unwrap()).unwrap();
    let layout = LiveKvLayout::from_blob(&blob).unwrap();
    assert_eq!(layout.geometry.batch, 16);
    assert!(!layout.ring_tensors.is_empty());
    let per_slot: u64 = layout.ring_tensors.iter().map(|t| t.slot_bytes).sum();
    for t in &layout.ring_tensors {
        assert_eq!(t.slot_bytes % (2 << 20), 0);
        assert_eq!(t.slot_bytes * 16, blob.tensors[t.tensor].bytes);
    }
    let ops = Arc::new(Mock::default());
    let mut rings = VmmRings::new(ops.clone(), &layout.ring_tensors, 16).unwrap();
    for (slot, prefix) in [(0, 1), (3, 4), (15, 16)] {
        rings.ensure_slot(slot).unwrap();
        rings.ensure_prefix(prefix).unwrap();
        assert_eq!(rings.stats().resident_bytes, per_slot * prefix as u64);
        assert_eq!(rings.stats().mapped_slots, prefix);
    }
    eprintln!(
        "{path}: {} ring tensors, {per_slot} bytes per physical slot, retained prefix1/4/16 passed",
        layout.ring_tensors.len()
    );
    drop(rings);
    ops.empty();
}

#[test]
#[ignore = "CPU actual FP8 KV packet; set TEST_LIVE_RING_PACKET"]
fn actual_fp8_packet_scale_slots_share_pages_without_changing_stride() {
    use std::collections::BTreeSet;
    let path = std::env::var("TEST_LIVE_RING_PACKET").unwrap();
    let blob = crate::asset::devblob::DevBlob::parse(&std::fs::read(&path).unwrap()).unwrap();
    let manifest = blob.with_packet_view(plow_asset::live_kv::emit).unwrap();
    assert!(manifest.caches.iter().any(|c| c.scales.is_some()));
    let layout = LiveKvLayout::from_manifest(&blob, &manifest).unwrap();
    assert_eq!(layout.geometry.batch, 16);
    assert_eq!(
        blob.decode_progs().iter().map(|p| p.t).collect::<Vec<_>>(),
        [1, 2, 4, 8, 16]
    );
    assert_eq!(
        blob.prefill_progs().iter().map(|p| p.t).collect::<Vec<_>>(),
        [128, 512, 1024]
    );
    let granularity = 2 << 20;
    assert!(layout
        .ring_tensors
        .iter()
        .any(|t| t.slot_bytes < granularity));
    let ops = Arc::new(Mock::with_granularity(granularity));
    let mut rings = VmmRings::new(ops.clone(), &layout.ring_tensors, 16).unwrap();
    let mut slots = BTreeSet::new();
    let expected = |slots: &BTreeSet<usize>| -> u64 {
        layout
            .ring_tensors
            .iter()
            .map(|t| {
                assert_eq!(t.slot_bytes * 16, blob.tensors[t.tensor].bytes);
                let pages: BTreeSet<_> = slots
                    .iter()
                    .flat_map(|&slot| {
                        let start = slot as u64 * t.slot_bytes;
                        start / granularity..(start + t.slot_bytes).div_ceil(granularity)
                    })
                    .collect();
                pages.len() as u64 * granularity
            })
            .sum()
    };
    for slot in [15, 0, 7, 3] {
        rings.ensure_slot(slot).unwrap();
        slots.insert(slot);
        assert_eq!(rings.stats().resident_bytes, expected(&slots));
        assert_eq!(rings.stats().mapped_slots, slots.len());
        let calls = ops.calls();
        rings.ensure_slot(slot).unwrap();
        assert_eq!(ops.calls(), calls);
    }
    for width in [1, 2, 4, 8, 16] {
        rings.ensure_prefix(width).unwrap();
        slots.extend(0..width);
        assert_eq!(rings.stats().resident_bytes, expected(&slots));
    }
    eprintln!("{path}: {} whole-slot KV/scale tensors, {} resident bytes; all rungs and out-of-order slots passed",
        layout.ring_tensors.len(), rings.stats().resident_bytes);
    drop(rings);
    ops.empty();
}

fn idle_tensors() -> [LiveRingTensor; 2] {
    [
        LiveRingTensor {
            tensor: 3,
            slot_bytes: 128,
        },
        LiveRingTensor {
            tensor: 8,
            slot_bytes: 32,
        },
    ]
}

fn all_mapped(ops: &Mock, units: usize) {
    let s = ops.0.lock().unwrap();
    assert_eq!(s.mapped.len(), units);
    assert!(s.mapped.values().all(|m| m.2));
}

#[test]
fn idle_backed_rings_map_every_unit_and_charge_only_claimed_slots() {
    let ops = Arc::new(Mock::default());
    ops.0.lock().unwrap().multi_map = true;
    let mut rings = VmmRings::new_idle_backed(ops.clone(), &idle_tensors(), 4).unwrap();
    // Four 128-byte slot units on the idle handle, the shared 32-byte window committed whole.
    all_mapped(&ops, 6);
    assert_eq!(rings.stats().resident_bytes, 128);
    assert_eq!(rings.slot_charge(), 128);

    let calls = ops.calls();
    rings.ensure_prefix(4).unwrap();
    assert_eq!(ops.calls(), calls, "idle rows need no mapping");

    rings.ensure_slot(2).unwrap();
    all_mapped(&ops, 6);
    assert_eq!(rings.stats().resident_bytes, 256);
    let base = rings.tensor_va(3).unwrap();
    let idle = ops.0.lock().unwrap().mapped[&base].1;
    assert_ne!(ops.0.lock().unwrap().mapped[&(base + 2 * 128)].1, idle);

    rings.release_slot(2);
    all_mapped(&ops, 6);
    assert_eq!(rings.stats().resident_bytes, 128);
    assert_eq!(ops.0.lock().unwrap().mapped[&(base + 2 * 128)].1, idle);
    drop(rings);
    ops.empty();
}

#[test]
fn idle_backed_slot_failure_restores_the_idle_mapping() {
    for stage in [Call::Create, Call::Map, Call::Access] {
        let ops = Arc::new(Mock::default());
        ops.0.lock().unwrap().multi_map = true;
        let mut rings = VmmRings::new_idle_backed(ops.clone(), &idle_tensors(), 4).unwrap();
        rings.ensure_slot(0).unwrap();
        let stats = rings.stats();
        ops.fail(stage, 1);
        assert!(rings.ensure_slot(1).is_err(), "{stage:?}");
        assert_eq!(rings.stats(), stats);
        all_mapped(&ops, 6);
        rings.ensure_slot(1).unwrap();
        assert_eq!(rings.stats().resident_bytes, 128 + 2 * 128);
        drop(rings);
        ops.empty();
    }
}

/// Prefix reuse off: the mux retires every empty slot each tick while each decode launch maps its
/// whole rung. Idle rows inside the rung stay mapped (no per-tick driver churn); rows past a
/// narrower launch are reclaimed.
#[test]
fn idle_rows_inside_the_launch_stay_mapped() {
    let ops = Arc::new(Mock::default());
    let mut rings = VmmRings::new(ops.clone(), &tensors(), 16).unwrap();
    rings.ensure_prefix(16).unwrap();
    let calls = ops.calls();
    for _ in 0..4 {
        for slot in 1..16 {
            rings.release_idle(slot);
        }
        rings.ensure_prefix(16).unwrap();
    }
    assert_eq!(
        ops.calls(),
        calls,
        "idle rung rows must not call the driver"
    );
    assert_eq!(rings.stats().mapped_prefix, 16);

    rings.ensure_prefix(4).unwrap();
    for slot in 1..16 {
        rings.release_idle(slot);
    }
    assert_eq!(rings.stats().mapped_slots, 4);
    assert_eq!(rings.stats().resident_bytes, 4 * 384);
    drop(rings);
    ops.empty();
}

#[test]
fn slot_granular_full_caches_commit_on_admission_only() {
    let ops = Arc::new(Mock::with_granularity(64));
    ops.0.lock().unwrap().multi_map = true;
    let committed = |ops: &Mock| ops.0.lock().unwrap().handles.values().sum::<u64>();
    // Two layers' K/V at two granules per slot, plus a sub-granule scale committed whole.
    let mut tensors: Vec<_> = (0..4)
        .map(|tensor| LiveRingTensor {
            tensor,
            slot_bytes: 128,
        })
        .collect();
    tensors.push(LiveRingTensor {
        tensor: 9,
        slot_bytes: 16,
    });
    let batch = 8;
    let mut rings = VmmRings::new_idle_backed(ops.clone(), &tensors, batch).unwrap();
    let startup = VmmRings::idle_backed_startup_bytes(&tensors, batch, 64);
    assert_eq!(startup, 128 + 128);
    assert_eq!(committed(&ops), startup);
    assert_eq!(rings.slot_charge(), 4 * 128);
    all_mapped(&ops, 4 * batch + 2);

    rings.ensure_prefix(batch).unwrap();
    assert_eq!(
        committed(&ops),
        startup,
        "padded and idle rows land on scratch"
    );
    for slot in [5, 0] {
        rings.ensure_slot(slot).unwrap();
    }
    assert_eq!(committed(&ops), startup + 2 * rings.slot_charge());

    // A slot short of memory fails whole and leaves its rows on scratch.
    ops.fail(Call::Create, 3);
    assert!(matches!(rings.ensure_slot(2), Err(RuntimeError::Oom(_))));
    assert_eq!(committed(&ops), startup + 2 * rings.slot_charge());
    all_mapped(&ops, 4 * batch + 2);

    rings.release_slot(5);
    rings.release_idle(0);
    assert_eq!(committed(&ops), startup);
    assert_eq!(rings.stats().mapped_slots, 0);

    // Recycled units: kept while any slot is mapped, trimmed to the idle cap when none is.
    rings.enable_handle_recycling(rings.slot_charge());
    let creates = |ops: &Mock| {
        ops.0
            .lock()
            .unwrap()
            .calls
            .iter()
            .filter(|&&c| c == Call::Create)
            .count()
    };
    for slot in [1, 3, 4] {
        rings.ensure_slot(slot).unwrap();
    }
    rings.release_slot(1);
    rings.release_slot(3);
    assert_eq!(
        committed(&ops),
        startup + 3 * rings.slot_charge(),
        "busy rings keep every unit"
    );
    let before = creates(&ops);
    rings.ensure_slot(6).unwrap();
    assert_eq!(creates(&ops), before, "a recycled slot creates nothing");
    rings.release_slot(6);
    rings.release_slot(4);
    assert_eq!(
        committed(&ops),
        startup + rings.slot_charge(),
        "idle rings keep the cap"
    );
    assert_eq!(rings.stats().resident_bytes, 128);
    drop(rings);
    ops.empty();
}

#[test]
fn bounded_park_readmits_without_driver_calls_and_holds_its_cap_while_busy() {
    let ops = Arc::new(Mock::with_granularity(64));
    ops.0.lock().unwrap().multi_map = true;
    let committed = |ops: &Mock| ops.0.lock().unwrap().handles.values().sum::<u64>();
    let tensors: Vec<_> = (0..4)
        .map(|tensor| LiveRingTensor {
            tensor,
            slot_bytes: 128,
        })
        .collect();
    let mut rings = VmmRings::new_idle_backed(ops.clone(), &tensors, 8).unwrap();
    let startup = committed(&ops);
    let charge = rings.slot_charge();
    rings.enable_bounded_park(2 * charge);
    for slot in 0..5 {
        rings.ensure_slot(slot).unwrap();
    }
    for slot in [1, 2, 3] {
        rings.release_slot(slot);
    }
    // Slots 0 and 4 stay live: the park keeps two released slots, not all three.
    assert_eq!(committed(&ops), startup + 4 * charge);
    assert_eq!(rings.spare_bytes(), 2 * charge);
    let before = ops.calls();
    rings.ensure_slot(1).unwrap();
    assert_eq!(
        ops.calls(),
        before,
        "a parked slot readmits with no driver call"
    );
    rings.release_slot(1);
    rings.release_slot(0);
    rings.release_slot(4);
    assert_eq!(
        committed(&ops),
        startup + 2 * charge,
        "idle rings keep the cap"
    );
    assert_eq!(rings.stats().mapped_slots, 0);
    all_mapped(&ops, 4 * 8);
    drop(rings);
    ops.empty();
}

#[test]
fn release_parked_upto_bounds_the_slots_per_call() {
    let ops = Arc::new(Mock::with_granularity(64));
    ops.0.lock().unwrap().multi_map = true;
    let tensors: Vec<_> = (0..4)
        .map(|tensor| LiveRingTensor {
            tensor,
            slot_bytes: 128,
        })
        .collect();
    let mut rings = VmmRings::new_idle_backed(ops.clone(), &tensors, 8).unwrap();
    let charge = rings.slot_charge();
    assert!(!rings.release_parked_upto(4), "parking off");
    rings.enable_bounded_park(8 * charge);
    for slot in 0..5 {
        rings.ensure_slot(slot).unwrap();
    }
    for slot in 0..5 {
        rings.release_slot(slot);
    }
    assert!(rings.release_parked_upto(2));
    assert_eq!(rings.spare_bytes(), 3 * charge);
    assert!(rings.release_parked_upto(4));
    assert_eq!(rings.spare_bytes(), 0);
    assert!(!rings.release_parked_upto(4), "nothing left");
    rings.ensure_slot(0).unwrap();
    rings.release_slot(0);
    assert_eq!(
        rings.spare_bytes(),
        charge,
        "the cap still parks after a bounded release"
    );
    drop(rings);
    ops.empty();
}

#[test]
fn release_parked_reports_whether_it_freed_memory() {
    let ops = Arc::new(Mock::with_granularity(64));
    ops.0.lock().unwrap().multi_map = true;
    let committed = |ops: &Mock| ops.0.lock().unwrap().handles.values().sum::<u64>();
    let tensors: Vec<_> = (0..4)
        .map(|tensor| LiveRingTensor {
            tensor,
            slot_bytes: 128,
        })
        .collect();
    let mut rings = VmmRings::new_idle_backed(ops.clone(), &tensors, 8).unwrap();
    let startup = committed(&ops);
    assert!(!rings.release_parked(), "parking off: nothing to release");
    rings.enable_bounded_park(2 * rings.slot_charge());
    assert!(!rings.release_parked(), "nothing parked yet");
    for slot in 0..3 {
        rings.ensure_slot(slot).unwrap();
    }
    rings.release_slot(1);
    rings.release_slot(2);
    assert!(
        rings.release_parked(),
        "two parked slots go back to the driver"
    );
    assert_eq!(rings.spare_bytes(), 0);
    assert_eq!(
        committed(&ops),
        startup + rings.slot_charge(),
        "only live slot 0 stays"
    );
    assert!(!rings.release_parked(), "a second release frees nothing");
    rings.release_slot(0);
    drop(rings);
    ops.empty();
}

#[test]
fn non_multiple_multi_granule_rings_idle_back_and_commit_lazily() {
    let ops = Arc::new(Mock::with_granularity(64));
    ops.0.lock().unwrap().multi_map = true;
    let committed = |ops: &Mock| ops.0.lock().unwrap().handles.values().sum::<u64>();
    // Two K/V tensors at 160 B/slot on 64 B granularity (2.5x granule, matching 2.5 MiB / 2 MiB
    // for ring=1280), plus a sub-granule scale tensor pinned whole.
    let tensors = [
        LiveRingTensor {
            tensor: 0,
            slot_bytes: 160,
        },
        LiveRingTensor {
            tensor: 1,
            slot_bytes: 160,
        },
        LiveRingTensor {
            tensor: 9,
            slot_bytes: 16,
        },
    ];
    let batch = 8;
    let mut rings = VmmRings::new_idle_backed(ops.clone(), &tensors, batch).unwrap();
    let startup = VmmRings::idle_backed_startup_bytes(&tensors, batch, 64);
    // 1 shared 64 B idle granule + 128 B pinned scale (8 * 16 = 128).
    assert_eq!(startup, 64 + 128);
    assert_eq!(committed(&ops), startup);
    assert_eq!(rings.slot_charge(), 2 * 160);
    // Each 160 B slot spans at most 3 * 64 = 192 B per tensor (e.g. offset 32..192 -> 3 granules?
    // gcd(160, 64) = 32 -> max_off = 32 -> (32 + 160).div_ceil(64) = 3 granules = 192 B).
    assert_eq!(rings.slot_max_commit(), 2 * 192);
    // 2 tensors * (8 * 160 / 64 = 20 units) + 2 scale units = 42 mapped ranges.
    all_mapped(&ops, 2 * 20 + 2);

    // Slot 0 spans units [0, 3): 3 * 64 = 192 B per tensor = 384 B dynamic.
    rings.ensure_slot(0).unwrap();
    assert_eq!(rings.dynamic_committed_bytes(), 2 * 192);
    assert_eq!(committed(&ops), startup + 2 * 192);

    // Slot 1 spans [160, 320) -> units [2, 5): shares unit 2 with slot 0, commits only 2 more!
    rings.ensure_slot(1).unwrap();
    assert_eq!(rings.dynamic_committed_bytes(), 2 * 320);
    assert_eq!(committed(&ops), startup + 2 * 320);

    // Slot 2 spans [320, 480) -> units [5, 8): commits 3 units.
    rings.ensure_slot(2).unwrap();
    assert_eq!(rings.dynamic_committed_bytes(), 2 * 512);

    // Bounded park: park slot 1 (units 2, 3, 4; unit 2 shared with slot 0, units 3, 4 private).
    rings.enable_bounded_park(2 * rings.slot_charge());
    rings.release_slot(1);
    assert!(rings.release_parked(), "unparking frees private units 3..5");
    assert_eq!(rings.dynamic_committed_bytes(), 2 * (192 + 192));
    assert_eq!(committed(&ops), startup + 2 * 384);

    // Failed isolated slot commit rolls back cleanly and keeps every unit mapped (idle or real).
    // With bounded parking active, rolled-back handles land in `spare` (within cap) and
    // `release_parked()` returns them to the driver immediately on OOM.
    ops.fail(Call::Create, 3);
    assert!(matches!(rings.ensure_slot(4), Err(RuntimeError::Oom(_))));
    all_mapped(&ops, 2 * 20 + 2);
    assert!(rings.release_parked());
    assert_eq!(committed(&ops), startup + 2 * 384);

    // Sandwiched slot whose units are all shared by neighbors: release_parked returns false.
    // With slot_bytes = 80 on granularity = 64 (1.25x granule):
    //   slot 0: [0, 80) -> units 0, 1
    //   slot 1: [80, 160) -> units 1, 2
    //   slot 2: [160, 240) -> units 2, 3
    //   parking slot 1 leaves units 1 and 2 pinned by slots 0 and 2 -> unparking frees 0 bytes!
    drop(rings);
    ops.empty();
    let sand_tensors = [LiveRingTensor {
        tensor: 0,
        slot_bytes: 80,
    }];
    let mut sand = VmmRings::new_idle_backed(ops.clone(), &sand_tensors, 4).unwrap();
    sand.enable_bounded_park(4 * sand.slot_charge());
    for s in [0, 1, 2] {
        sand.ensure_slot(s).unwrap();
    }
    sand.release_slot(1);
    assert!(
        !sand.release_parked(),
        "sandwiched parked slot frees 0 physical bytes and must report false"
    );
    sand.release_slot(0);
    sand.release_slot(2);
    assert!(sand.release_parked());
    assert_eq!(sand.dynamic_committed_bytes(), 0);
    drop(sand);
    ops.empty();
}

/// The driver traces of real `VmmRings` slot/prefix lifecycles, including an injected failure at
/// every stage, are accepted by `vmm_trace.v1` (`Plow.KvRing.traceOk_sound`: mappings stay on live
/// handles inside reservations, never overlap, and everything is returned once); mutated traces
/// that release a mapped handle, release twice, map outside a reservation, access an unmapped
/// range or leak a reservation are rejected.
#[test]
#[ignore = "requires built plow_verify; CPU-only"]
fn vmm_ring_driver_traces_satisfy_the_lean_lifecycle_model() {
    let granularity = 2 << 20;
    let mut traces = Vec::new();
    let mut run = |ops: Arc<Mock>, body: &dyn Fn(&Arc<Mock>)| {
        body(&ops);
        ops.empty();
        traces.push(std::mem::take(&mut ops.0.lock().unwrap().trace));
    };
    run(Arc::new(Mock::with_granularity(granularity)), &|ops| {
        let tensors = [LiveRingTensor {
            tensor: 3,
            slot_bytes: 1 << 20,
        }];
        let mut rings = VmmRings::new(ops.clone(), &tensors, 3).unwrap();
        for slot in [0, 1, 2] {
            rings.ensure_slot(slot).unwrap();
        }
        for slot in [1, 0, 2] {
            rings.release_slot(slot);
        }
        rings.ensure_slot(1).unwrap();
        rings.release_slot(1);
    });
    for stage in [Call::Create, Call::Map, Call::Access] {
        for nth in 1..=2 {
            run(Arc::new(Mock::default()), &|ops| {
                let mut rings = VmmRings::new(ops.clone(), &tensors(), 16).unwrap();
                rings.ensure_slot(0).unwrap();
                ops.fail(stage, nth);
                assert!(rings.ensure_slot(3).is_err());
                rings.ensure_prefix(4).unwrap();
                rings.release_slot(2);
            });
        }
    }
    run(Arc::new(Mock::with_granularity(granularity)), &|ops| {
        let tensors = [
            LiveRingTensor {
                tensor: 3,
                slot_bytes: 1 << 20,
            },
            LiveRingTensor {
                tensor: 8,
                slot_bytes: granularity,
            },
        ];
        let mut rings = VmmRings::new(ops.clone(), &tensors, 2).unwrap();
        rings.ensure_slot(0).unwrap();
        ops.fail(Call::Create, 1);
        assert!(rings.ensure_slot(1).is_err());
        rings.release_slot(0);
    });
    for nth in 1..=2 {
        run(Arc::new(Mock::default()), &|ops| {
            ops.fail(Call::Reserve, nth);
            assert!(VmmRings::new(ops.clone(), &tensors(), 16).is_err());
        });
    }
    let payload = |events: &[serde_json::Value]| serde_json::json!({"schema": 1, "quiesce": true, "events": events});
    let mut cases: Vec<(String, serde_json::Value, bool)> = traces
        .iter()
        .enumerate()
        .map(|(i, t)| (format!("trace {i}"), payload(t), true))
        .collect();
    let base = &traces[0];
    let op = |e: &serde_json::Value| e["op"].as_str().unwrap().to_string();
    let first = |name: &str| base.iter().position(|e| op(e) == name).unwrap();
    let mut mutations: Vec<(&str, Vec<serde_json::Value>)> = Vec::new();
    let release = first("release");
    let unmap = base[..release]
        .iter()
        .rposition(|e| op(e) == "unmap")
        .unwrap();
    let mut t = base.clone();
    t.remove(unmap);
    mutations.push(("release while mapped", t));
    let mut t = base.clone();
    t.insert(release + 1, base[release].clone());
    mutations.push(("double release", t));
    let mut t = base.clone();
    let map = first("map");
    t[map]["va"] = serde_json::json!(t[map]["va"].as_u64().unwrap() + (1u64 << 40));
    mutations.push(("map outside reservation", t));
    let mut t = base.clone();
    let access = first("access");
    t.insert(map, serde_json::json!({"op": "access", "va": base[access]["va"], "bytes": base[access]["bytes"]}));
    mutations.push(("access before map", t));
    let mut t = base.clone();
    t.pop();
    mutations.push(("leaked reservation", t));
    for (what, t) in mutations {
        cases.push((what.to_string(), payload(&t), false));
    }
    assert!(cases.iter().filter(|c| c.2).count() >= 10);
    let requests: Vec<_> = cases
        .iter()
        .map(|(_, p, _)| ("vmm_trace.v1", p.clone()))
        .collect();
    let certs = lean_verify::call_batch(&requests).unwrap();
    for ((what, _, ok), cert) in cases.iter().zip(certs) {
        assert_eq!(cert.ok, *ok, "{what}: {:?}", cert.reason);
    }
}
