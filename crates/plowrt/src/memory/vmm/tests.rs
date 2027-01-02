use super::*;
use std::sync::atomic::{AtomicI64, AtomicU64};

#[test]
fn host_tier_default_respects_cap_and_reserve() {
    const GIB: u64 = 1 << 30;
    // 248 GiB host, idle: a quarter, not everything above the 31 GiB reserve.
    assert_eq!(host_tier_default(240 * GIB, 248 * GIB), 62 * GIB);
    // Busy host: the reserve still binds below the quarter.
    assert_eq!(host_tier_default(60 * GIB, 248 * GIB), 29 * GIB);
    // Small host: the 16 GiB reserve floor.
    assert_eq!(host_tier_default(30 * GIB, 32 * GIB), 8 * GIB);
    assert_eq!(host_tier_default(20 * GIB, 32 * GIB), 4 * GIB);
    assert_eq!(host_tier_default(10 * GIB, 32 * GIB), 0);
}

fn live_blob() -> crate::asset::devblob::DevBlob {
    use crate::asset::devblob::{DevBlob, DevProg, DevTensor};
    use packet::dev::{DevInst64, DevOp, TENSOR_NONE16};
    let program = |rows, prefill| {
        let mut insts = Vec::new();
        for id in [1, 2] {
            let mut writer = DevInst64 {
                op: DevOp::HeadNormRope as u16,
                t: [TENSOR_NONE16; 8],
                ..Default::default()
            };
            writer.t[0] = id;
            writer.t[5] = 0;
            writer.i = [rows, 1, 256, 0, 0, 0, if prefill { 0 } else { rows }, 0];
            writer.fj = [0, 1024, u32::MAX];
            insts.push(writer);
        }
        let mut reader = DevInst64 {
            op: if prefill {
                DevOp::FlashPrefill
            } else {
                DevOp::FlashDecode
            } as u16,
            t: [TENSOR_NONE16; 8],
            ..Default::default()
        };
        reader.t[3] = 1;
        reader.t[4] = 2;
        if !prefill {
            reader.t[5] = 3;
        }
        reader.i = if prefill {
            [rows, rows, 8, 1, 0, 0, 256, 1]
        } else {
            [rows, 8, 1, 1024, 0, 33, 256, u32::MAX]
        };
        if prefill {
            reader.fj = [0, 1024, u32::MAX];
        }
        insts.push(reader);
        DevProg {
            t: rows,
            role: packet::devbuild::ProgramRole::PrefillBucket { rows },
            n_counter: 0,
            insts,
            stream: Vec::new(),
            stream_ofs: Vec::new(),
            stream_len: Vec::new(),
            waits: Vec::new(),
            succs: Vec::new(),
            gq_stream: Vec::new(),
            gq_seg_ofs: Vec::new(),
            l2_domains: 0,
        }
    };
    let mut blob = DevBlob {
        n_cu: 1,
        flags: 0,
        target: 0,
        tensors: vec![
            DevTensor {
                name: "in.pos".into(),
                bytes: 4096,
                init: None,
            },
            DevTensor {
                name: "cache.key".into(),
                bytes: 4 * 1024 * 256 * 2,
                init: None,
            },
            DevTensor {
                name: "cache.value".into(),
                bytes: 4 * 1024 * 256 * 2,
                init: None,
            },
            DevTensor {
                name: "in.kvlen".into(),
                bytes: 16,
                init: None,
            },
        ],
        init: Vec::new(),
        kvrow: Vec::new(),
        progs: vec![program(128, true), program(1, false), program(4, false)],
        sections: Vec::new(),
        gen: Vec::new(),
        tp: None,
        parent: None,
    };
    blob.stamp_roles();
    blob
}

#[test]
fn declared_geometry_matches_legacy_and_rejects_stale_accesses() {
    let mut blob = live_blob();
    let m = blob.with_packet_view(plow_asset::live_kv::emit).unwrap();
    let legacy = LiveKvLayout::from_blob(&blob).unwrap();
    let declared = LiveKvLayout::from_manifest(&blob, &m).unwrap();
    assert_eq!(legacy.full_tensors, declared.full_tensors);
    assert_eq!(legacy.cache_tensors, declared.cache_tensors);
    assert_eq!(legacy.geometry.batch, declared.geometry.batch);
    assert_eq!(legacy.geometry.max_ctx, declared.geometry.max_ctx);
    assert_eq!(legacy.geometry.kvh_full, declared.geometry.kvh_full);
    blob.progs[1].insts[0].fj[1] += 32;
    assert!(blob.with_packet_view(|p| m.validate(p)).is_err());
    let mut bad = m.clone();
    bad.programs[1] =
        blob.with_packet_view(|p| plow_asset::live_kv::program_digest(&p.programs[1]));
    assert!(blob.with_packet_view(|p| bad.validate(p)).is_err());
}
#[test]
fn fp8_live_geometry_tracks_cache_bytes_and_scale_slots() {
    use crate::asset::devblob::DevTensor;
    use packet::dev::DevOp;
    let mut blob = live_blob();
    for h in [1, 2] {
        blob.tensors[h].bytes /= 2;
    }
    for name in ["cache.key.scale", "cache.value.scale"] {
        blob.tensors.push(DevTensor {
            name: name.into(),
            bytes: 4 * 1024 * 4,
            init: None,
        });
    }
    for p in &mut blob.progs {
        for d in &mut p.insts {
            match DevOp::from_u16(d.op).unwrap() {
                DevOp::HeadNormRope => {
                    d.op = DevOp::HeadNormRopeFp8 as u16;
                    d.t[6] = if d.t[0] == 1 { 4 } else { 5 };
                }
                DevOp::FlashPrefill | DevOp::FlashDecode => {
                    d.op = if d.op == DevOp::FlashPrefill as u16 {
                        DevOp::FlashPrefillFp8 as u16
                    } else {
                        DevOp::FlashDecodeFp8 as u16
                    };
                    d.t[6..8].copy_from_slice(&[4, 5]);
                }
                _ => unreachable!(),
            }
        }
    }
    let manifest = blob.with_packet_view(plow_asset::live_kv::emit).unwrap();
    assert_eq!(manifest.version, 2);
    assert_eq!(manifest.caches[0].scales, Some([4, 5]));
    for operand in [6, 7] {
        let saved = blob.progs[0].insts[2].t[operand];
        blob.progs[0].insts[2].t[operand] = if operand == 6 { 5 } else { 4 };
        assert!(blob.with_packet_view(plow_asset::live_kv::emit).is_err());
        blob.progs[0].insts[2].t[operand] = saved;
    }
    let layout = LiveKvLayout::from_manifest(&blob, &manifest).unwrap();
    assert_eq!(layout.geometry.elem, 1);
    assert_eq!(layout.geometry.full_tensor_bytes(), blob.tensors[1].bytes);
    assert_eq!(layout.full_tensors, [[1, 2]]);
    assert_eq!(layout.cache_tensors, [1, 2, 4, 5]);
    assert_eq!(
        layout
            .ring_tensors
            .iter()
            .map(|t| (t.tensor, t.slot_bytes))
            .collect::<Vec<_>>(),
        [(4, 1024 * 4), (5, 1024 * 4)]
    );
    let ops = Arc::new(MockVmm::default());
    let mut scales = VmmRings::new(ops.clone(), &layout.ring_tensors, 4).unwrap();
    scales.ensure_slot(3).unwrap();
    assert_eq!(scales.stats().resident_bytes, 2 * 1024 * 4);
    scales.ensure_prefix(4).unwrap();
    assert_eq!(scales.stats().resident_bytes, 4 * 2 * 1024 * 4);
    scales.ensure_slot(3).unwrap();
    assert_eq!(ops.creates.load(Ordering::SeqCst), 8);
    drop(scales);
    assert_eq!(ops.releases.load(Ordering::SeqCst), 8);
}

#[test]
fn mixed_kv_layout_keeps_each_cache_and_scale_slot_extent() {
    use crate::asset::devblob::DevTensor;
    use packet::dev::{DevOp, TENSOR_NONE16};
    for full_fp8 in [false, true] {
        for slide_fp8 in [false, true] {
            let mut blob = live_blob();
            for (index, fp8) in [full_fp8, slide_fp8].into_iter().enumerate() {
                let bytes = 4 * 1024 * 256 * if fp8 { 1 } else { 2 };
                let pair = if index == 0 {
                    blob.tensors[1].bytes = bytes;
                    blob.tensors[2].bytes = bytes;
                    [1, 2]
                } else {
                    let h = blob.tensors.len() as u16;
                    for name in ["slide.key", "slide.value"] {
                        blob.tensors.push(DevTensor {
                            name: name.into(),
                            bytes,
                            init: None,
                        });
                    }
                    [h, h + 1]
                };
                let scales = if fp8 {
                    let h = blob.tensors.len() as u16;
                    for which in ["key", "value"] {
                        blob.tensors.push(DevTensor {
                            name: format!("scale.{index}.{which}"),
                            bytes: 4 * 1024 * 4,
                            init: None,
                        });
                    }
                    [h, h + 1]
                } else {
                    [TENSOR_NONE16; 2]
                };
                let window = if index == 0 { 0 } else { 512 };
                let mask = if index == 0 { u32::MAX } else { 1023 };
                for (pi, p) in blob.progs.iter_mut().enumerate() {
                    let mut ops = p.insts[..3].to_vec();
                    for k in 0..2 {
                        ops[k].op = if fp8 {
                            DevOp::HeadNormRopeFp8
                        } else {
                            DevOp::HeadNormRope
                        } as u16;
                        ops[k].t[0] = pair[k];
                        ops[k].t[6] = scales[k];
                        ops[k].fj[2] = mask;
                    }
                    let d = &mut ops[2];
                    d.op = match (pi == 0, fp8) {
                        (true, true) => DevOp::FlashPrefillFp8,
                        (true, false) => DevOp::FlashPrefill,
                        (false, true) => DevOp::FlashDecodeFp8,
                        (false, false) => DevOp::FlashDecode,
                    } as u16;
                    d.t[3..5].copy_from_slice(&pair);
                    d.t[6..8].copy_from_slice(&scales);
                    if pi == 0 {
                        d.i[5] = window;
                        d.fj[2] = mask;
                    } else {
                        d.i[4] = window;
                        d.i[7] = mask;
                    }
                    if index == 0 {
                        p.insts = ops;
                    } else {
                        p.insts.extend(ops);
                    }
                }
            }
            let manifest = blob.with_packet_view(plow_asset::live_kv::emit).unwrap();
            let layout = LiveKvLayout::from_manifest(&blob, &manifest).unwrap();
            assert_eq!(layout.geometry.elem, if full_fp8 { 1 } else { 2 });
            assert_eq!(layout.geometry.full_tensor_bytes(), blob.tensors[1].bytes);
            for c in &manifest.caches {
                for h in c.pair.into_iter().chain(c.scales.into_iter().flatten()) {
                    assert!(layout.cache_tensors.contains(&(h as usize)));
                    if c.window != 0 || c.scales.is_some_and(|pair| pair.contains(&h)) {
                        let region = layout
                            .ring_tensors
                            .iter()
                            .find(|t| t.tensor == h as usize)
                            .unwrap();
                        assert_eq!(region.slot_bytes * 4, blob.tensors[h as usize].bytes);
                    }
                }
            }
            for p in &mut blob.progs {
                for d in &mut p.insts[3..5] {
                    d.fj[2] = u32::MAX;
                }
                let d = &mut p.insts[5];
                if p.t == 128 {
                    d.i[5] = 0;
                    d.fj[2] = u32::MAX;
                } else {
                    d.i[4] = 0;
                    d.i[7] = u32::MAX;
                }
            }
            let manifest = blob.with_packet_view(plow_asset::live_kv::emit).unwrap();
            assert_eq!(
                LiveKvLayout::from_manifest(&blob, &manifest).is_ok(),
                full_fp8 == slide_fp8
            );
        }
    }
}

#[test]
fn sliding_only_manifest_is_valid_but_allocator_limitation_is_explicit() {
    let mut blob = live_blob();
    for p in &mut blob.progs {
        for d in &mut p.insts {
            if d.op == packet::dev::DevOp::HeadNormRope as u16 {
                d.fj[2] = 1023;
            }
            if d.op == packet::dev::DevOp::FlashPrefill as u16 {
                d.i[5] = 512;
                d.fj[2] = 1023;
            }
            if d.op == packet::dev::DevOp::FlashDecode as u16 {
                d.i[4] = 512;
                d.i[7] = 1023;
            }
        }
    }
    let manifest = blob.with_packet_view(plow_asset::live_kv::emit).unwrap();
    assert!(blob.with_packet_view(|p| manifest.validate(p)).is_ok());
    let error = LiveKvLayout::from_manifest(&blob, &manifest)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("allocator does not support sliding-only"));
}
#[test]
fn malformed_present_manifest_cannot_fall_back() {
    let mut blob = live_blob();
    assert!(LiveKvLayout::manifest(&blob, &[]).unwrap().is_none());
    blob.sections.push(crate::asset::devblob::DevSection {
        kind: packet::devbuild::SECT_METADATA,
        name: plow_asset::live_kv::SECTION.into(),
        offset: 0,
        size: 2,
    });
    assert!(LiveKvLayout::manifest(&blob, b"{}").is_err());
}

#[test]
fn live_geometry_comes_from_packet_handles_and_all_rungs() {
    let layout = LiveKvLayout::from_blob(&live_blob()).unwrap();
    assert_eq!(layout.full_tensors, [[1, 2]]);
    assert_eq!(layout.cache_tensors, [1, 2]);
    assert_eq!(layout.geometry.batch, 4);
    assert_eq!(layout.geometry.max_ctx, 1024);
    assert_eq!(layout.geometry.kvh_full, 1);
    assert_eq!(layout.geometry.hd_full, 256);
    assert_eq!(layout.geometry.full_tensor_bytes(), 4 * 1024 * 256 * 2);
}

// A row-interleaved cache maps one heads*hd row per position: one head window per slot.
#[test]
fn row_interleaved_caches_are_one_head_window() {
    let blob = live_blob();
    let mut m = blob.with_packet_view(plow_asset::live_kv::emit).unwrap();
    for c in &mut m.caches {
        (c.heads, c.hd, c.layout) = (4, 64, plow_asset::live_kv::LAYOUT_ROW_INTERLEAVED);
    }
    let g = LiveKvLayout::from_validated_manifest(&blob, &m)
        .unwrap()
        .geometry;
    assert_eq!((g.kvh_full, g.hd_full, g.row_bytes()), (1, 256, 512));
    assert_eq!(g.full_tensor_bytes(), 4 * 1024 * 4 * 64 * 2);
}

#[test]
fn sub_granule_head_windows_commit_full_caches_per_slot() {
    let (gran, hint) = (2u64 << 20, 2u64 << 20);
    let mut blob = live_blob();
    let mut layout = LiveKvLayout::from_blob(&blob).unwrap();
    // 512 KiB heads: one slot's single head is not whole granules either.
    assert!(layout.slot_granular_full(&blob, gran, hint).is_none());
    // Block-mappable heads keep the row-granular pool.
    assert!(layout
        .slot_granular_full(&blob, 512 << 10, 512 << 10)
        .is_none());
    // Qwen3-ASR shape: 8 heads x 2048 rows x hd128 bf16 = 4 MiB per slot.
    (
        layout.geometry.kvh_full,
        layout.geometry.hd_full,
        layout.geometry.max_ctx,
    ) = (8, 128, 2048);
    for t in [1, 2] {
        blob.tensors[t].bytes = 4 * 8 * 2048 * 128 * 2;
    }
    let full = layout.slot_granular_full(&blob, gran, hint).unwrap();
    assert_eq!(
        full.iter()
            .map(|t| (t.tensor, t.slot_bytes))
            .collect::<Vec<_>>(),
        [(1, 4 << 20), (2, 4 << 20)]
    );
    blob.tensors[2].bytes += 4;
    assert!(layout.slot_granular_full(&blob, gran, hint).is_none());
}

#[test]
fn live_geometry_rejects_conflicting_or_unbounded_access() {
    use packet::dev::DevOp;
    let mutations: &[fn(&mut crate::asset::devblob::DevBlob)] = &[
        |b| b.tensors[1].bytes /= 2,
        |b| b.tensors[3].bytes = 4,
        |b| b.progs[1].insts[2].t[5] = 0,
        |b| b.progs[1].insts[2].i[1] = 0,
        |b| b.tensors[2].init = Some(0..1),
        |b| b.progs[0].insts[2].fj[1] = 512,
        |b| b.progs[1].insts[2].i[6] = 512,
        |b| b.progs[1].insts[0].i[6] = 0,
        |b| b.progs[2].insts[0].fj[2] = 1023,
        |b| b.progs[0].insts[0].i[6] = 128,
        |b| b.progs[0].insts[0].t[7] = 0,
        |b| b.progs[2].insts[2].i[7] = 0,
        |b| b.progs[2].insts[0].t[1] = 2,
        |b| {
            b.progs[1].insts.pop();
        },
        |b| {
            b.progs[0].role = packet::devbuild::ProgramRole::PackedSibling {
                of_rows: b.progs[0].t,
            }
        },
        |b| b.progs[2].insts[2].op = DevOp::FlashDecodeFp8 as u16,
    ];
    for (i, mutate) in mutations.iter().enumerate() {
        let mut blob = live_blob();
        mutate(&mut blob);
        assert!(LiveKvLayout::from_blob(&blob).is_err(), "mutation {i}");
    }
}

#[test]
fn live_geometry_validates_tensormaps_across_batch_sizes() {
    use crate::asset::devblob::DevTensor;
    for batch in [1, 4, 16] {
        let fixture = || {
            let mut blob = live_blob();
            if batch == 1 {
                blob.progs.pop();
            }
            let decode = blob.progs.last_mut().unwrap();
            decode.t = batch;
            for writer in &mut decode.insts[..2] {
                writer.i[0] = batch;
                writer.i[6] = batch;
            }
            decode.insts[2].i[0] = batch;
            blob.tensors[3].bytes = u64::from(batch) * 4;
            for id in [1, 2] {
                blob.tensors[id].bytes = u64::from(batch) * 1024 * 256 * 2;
            }
            blob.tensors.push(DevTensor {
                name: "tmap.cache".into(),
                bytes: 256,
                init: None,
            });
            let mut map = packet::rope::GenTensor::tmap_kv_pair(1, 2, 1024, 256, 1);
            map.tensor = 4;
            blob.gen.push(map);
            blob.progs[0].insts[2].t[7] = 4;
            blob
        };
        let blob = fixture();
        let layout = LiveKvLayout::from_blob(&blob).unwrap();
        assert_eq!(layout.geometry.batch, batch);
        assert_eq!(layout.full_tensors, [[1, 2]]);
        let mutations: &[fn(&mut crate::asset::devblob::DevBlob)] = &[
            |b| b.gen[0].ctx = 512,
            |b| b.gen[0].hd = 128,
            |b| b.gen[0].frac = 2.0,
            |b| b.gen[0].scale = 1,
            |b| b.tensors[4].bytes = 128,
            |b| b.tensors[1].bytes /= 2,
            |b| b.progs[0].insts[2].t[7] = 3,
            |b| b.progs.last_mut().unwrap().insts[2].op = packet::dev::DevOp::FlashDecodeFp8 as u16,
        ];
        for (case, mutate) in mutations.iter().enumerate() {
            let mut invalid = fixture();
            mutate(&mut invalid);
            assert!(
                LiveKvLayout::from_blob(&invalid).is_err(),
                "batch={batch} case={case}"
            );
        }
    }
}

#[test]
fn live_allocator_never_hashes_attaches_or_publishes_and_releases_on_reset() {
    let ops = Arc::new(MockVmm::default());
    let geo = uniform_pool(ops.clone()).geometry().clone();
    let p = VmmKv::new_live(ops.clone(), geo, 64).unwrap();
    assert!(!p.prefix_reuse());
    for _ in 0..2 {
        p.ensure_rows(0, 17).unwrap();
        p.ensure_rows(1, 9).unwrap();
        let other_rows = p.mapped_rows(1);
        assert!(p.try_attach(1, &prompt(17)).unwrap().is_none());
        assert!(p
            .publish(0, &prompt(17), 4, |_| panic!("snapshot must not run"))
            .is_err());
        let inner = p.shared.inner.lock();
        assert!(inner.published.is_empty());
        assert!(inner.node_blocks.is_empty());
        assert!(inner
            .seqs
            .iter()
            .all(|s| s.hashes.is_empty() && s.tokens.is_empty()));
        drop(inner);
        p.begin_seq(0);
        assert_eq!(p.mapped_rows(0), 0);
        assert_eq!(p.mapped_rows(1), other_rows);
        assert!(p.stats().blocks_live > 0);
        p.begin_seq(1);
        assert_eq!(p.stats().blocks_live, 0);
    }
    assert_eq!(p.stats().attach_hits, 0);
    assert_eq!(p.stats().attach_misses, 0);
    assert_eq!(ops.allocs.load(Ordering::SeqCst), 0);
}

/// Records every driver call; `fail_creates` makes the next N creates
/// fail (the OOM path).
#[derive(Default)]
struct MockVmm {
    provenance: Mutex<crate::device::provenance::VmmProvenance>,
    next: AtomicU64,
    granularity: AtomicU64,
    reserves: AtomicU64,
    reserved_bytes: AtomicU64,
    address_frees: AtomicU64,
    creates: AtomicU64,
    releases: AtomicU64,
    maps: AtomicU64,
    unmaps: AtomicU64,
    /// Successful `set_access` calls (one per granted VA run).
    accesses: AtomicU64,
    allocs: AtomicU64,
    frees: AtomicU64,
    fail_creates: AtomicI64,
    fail_reserves: AtomicI64,
    fail_maps: AtomicI64,
    fail_access: AtomicI64,
    pool: std::sync::Mutex<Vec<(u64, u64)>>,
    /// `strict`: track mapped VAs. Mapping a mapped VA or unmapping an unmapped one counts a
    /// violation — the per-VA exclusivity the pool promises the driver.
    strict: std::sync::atomic::AtomicBool,
    mapped: std::sync::Mutex<std::collections::HashSet<u64>>,
    violations: AtomicU64,
    copies: AtomicU64,
    /// Latency model in µs: `[vmem call, unmap, copy per block]` ([`MockVmm::lag`]).
    lat_us: [AtomicU64; 3],
    /// Runs once, at the next `map`: a test's window into a job between its steps.
    map_hook: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// Runs once, at the next `copy_dtod`, with the source VA.
    copy_hook: std::sync::Mutex<Option<Box<dyn FnOnce(u64) + Send>>>,
    /// [`VmmOps::free_bytes`] override for pressure-eviction tests. `None` (the
    /// default) reproduces every real backend today: pressure mode reports
    /// "unsupported" and `trim_cache` falls back to `cache_cap`.
    free_bytes: std::sync::Mutex<Option<u64>>,
    /// Host tier: pinned chunks as byte vectors behind fake pointers, the device byte
    /// store spills copy through (`alloc` zero-fills, `copy_htod`/`copy_dtoh_async` copy
    /// for real), outstanding fences, and `hold_fences` keeps `fence_done` false so a
    /// test can see the spill in flight. `fail_fences` fails the next N fence calls.
    host: std::sync::Mutex<Vec<(u64, Vec<u8>)>>,
    dev: std::sync::Mutex<std::collections::HashMap<u64, Vec<u8>>>,
    fences: std::sync::Mutex<std::collections::HashSet<u64>>,
    hold_fences: std::sync::atomic::AtomicBool,
    fail_fences: AtomicI64,
    fail_host_allocs: AtomicI64,
    /// Fails the next N snapshot `alloc` calls with OOM.
    fail_allocs: AtomicI64,
    fail_htod: AtomicI64,
    host_allocs: AtomicU64,
    host_frees: AtomicU64,
    fence_waits: AtomicU64,
    fences_max: AtomicU64,
}

static MODEL_DRIVER: std::sync::Mutex<()> = std::sync::Mutex::new(());

impl MockVmm {
    fn dev_write(&self, va: u64, bytes: &[u8]) {
        let mut dev = self.dev.lock().unwrap();
        let buf = dev.get_mut(&va).expect("write to a live device buffer");
        buf[..bytes.len()].copy_from_slice(bytes);
    }

    fn dev_read(&self, va: u64) -> Vec<u8> {
        self.dev.lock().unwrap()[&va].clone()
    }

    fn host_slice(&self, ptr: u64, bytes: u64) -> std::ops::Range<usize> {
        let host = self.host.lock().unwrap();
        let (base, _) = host
            .iter()
            .find(|(base, chunk)| *base <= ptr && ptr + bytes <= *base + chunk.len() as u64)
            .expect("host pointer inside a pinned chunk");
        let off = (ptr - base) as usize;
        off..off + bytes as usize
    }

    /// ROCr's shape: vmem calls serialize process-wide, D2D copies do not.
    fn lag(&self, which: usize) {
        let us = self.lat_us[which].load(Ordering::Relaxed);
        if us == 0 {
            return;
        }
        let _driver = (which < 2).then(|| MODEL_DRIVER.lock().unwrap_or_else(|e| e.into_inner()));
        std::thread::sleep(std::time::Duration::from_micros(us));
    }
}

impl VmmOps for MockVmm {
    fn allocation_provenance(
        &self,
        va: u64,
        bytes: u64,
    ) -> Option<crate::device::provenance::MemoryRegion> {
        self.provenance.lock().region(va, bytes)
    }
    fn granularity(&self) -> Result<u64> {
        Ok(self.granularity.load(Ordering::SeqCst).max(16))
    }
    fn reserve(&self, bytes: u64) -> Result<u64> {
        if self.fail_reserves.load(Ordering::SeqCst) > 0
            && self.fail_reserves.fetch_sub(1, Ordering::SeqCst) == 1
        {
            return Err(RuntimeError::Oom("mock VA reservation failure".into()));
        }
        self.reserves.fetch_add(1, Ordering::SeqCst);
        self.reserved_bytes.fetch_add(bytes, Ordering::SeqCst);
        Ok(self.next.fetch_add(1 << 32, Ordering::SeqCst) + (1 << 32))
    }
    fn address_free(&self, _va: u64, _bytes: u64) {
        self.address_frees.fetch_add(1, Ordering::SeqCst);
    }
    fn create(&self, bytes: u64) -> Result<u64> {
        self.lag(0);
        if self.fail_creates.fetch_sub(1, Ordering::SeqCst) > 0 {
            return Err(RuntimeError::Oom("mock OOM".into()));
        }
        self.fail_creates.fetch_add(1, Ordering::SeqCst); // clamp at <=0
        self.creates.fetch_add(1, Ordering::SeqCst);
        let handle = self.next.fetch_add(1, Ordering::SeqCst);
        self.provenance.lock().created(handle, bytes);
        Ok(handle)
    }
    fn release(&self, handle: u64) {
        self.lag(0);
        self.provenance.lock().released(handle);
        self.releases.fetch_add(1, Ordering::SeqCst);
    }
    fn map(&self, va: u64, bytes: u64, handle: u64) -> Result<()> {
        let hook = self.map_hook.lock().unwrap().take();
        if let Some(hook) = hook {
            hook();
        }
        self.lag(0);
        // `fail_maps = k` makes the k-th upcoming map call fail, one-shot
        // (earlier calls succeed) — exercises PARTIALLY-mapped unwinds.
        if self.fail_maps.load(Ordering::SeqCst) > 0
            && self.fail_maps.fetch_sub(1, Ordering::SeqCst) == 1
        {
            return Err(RuntimeError::Device("mock map failure".into()));
        }
        self.maps.fetch_add(1, Ordering::SeqCst);
        if self.strict.load(Ordering::SeqCst) && !self.mapped.lock().unwrap().insert(va) {
            self.violations.fetch_add(1, Ordering::SeqCst);
        }
        self.provenance.lock().mapped(va, bytes, handle);
        Ok(())
    }
    fn unmap(&self, va: u64, bytes: u64) {
        self.lag(1);
        self.provenance.lock().unmapped(va, bytes);
        self.unmaps.fetch_add(1, Ordering::SeqCst);
        if self.strict.load(Ordering::SeqCst) && !self.mapped.lock().unwrap().remove(&va) {
            self.violations.fetch_add(1, Ordering::SeqCst);
        }
    }
    fn set_access(&self, _va: u64, _bytes: u64) -> Result<()> {
        self.lag(0);
        if self.fail_access.load(Ordering::SeqCst) > 0
            && self.fail_access.fetch_sub(1, Ordering::SeqCst) == 1
        {
            return Err(RuntimeError::Device("mock set-access failure".into()));
        }
        self.accesses.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    fn alloc(&self, bytes: u64) -> Result<u64> {
        if self.fail_allocs.load(Ordering::SeqCst) > 0 {
            self.fail_allocs.fetch_sub(1, Ordering::SeqCst);
            return Err(RuntimeError::Oom("mock snapshot OOM".into()));
        }
        self.allocs.fetch_add(1, Ordering::SeqCst);
        let va = self.next.fetch_add(1, Ordering::SeqCst);
        self.dev.lock().unwrap().insert(va, vec![0; bytes as usize]);
        Ok(va)
    }
    fn free(&self, va: u64) {
        self.frees.fetch_add(1, Ordering::SeqCst);
        self.dev.lock().unwrap().remove(&va);
    }
    fn host_tier_alloc(&self, bytes: u64) -> Result<u64> {
        if self.fail_host_allocs.fetch_sub(1, Ordering::SeqCst) > 0 {
            return Err(RuntimeError::Rejected("mock: no host tier".into()));
        }
        self.fail_host_allocs.fetch_add(1, Ordering::SeqCst);
        let n = self.host_allocs.fetch_add(1, Ordering::SeqCst) + 1;
        let ptr = n << 40;
        self.host
            .lock()
            .unwrap()
            .push((ptr, vec![0; bytes as usize]));
        Ok(ptr)
    }
    fn host_tier_free(&self, ptr: u64, _bytes: u64) {
        self.host_frees.fetch_add(1, Ordering::SeqCst);
        self.host.lock().unwrap().retain(|(base, _)| *base != ptr);
    }
    fn copy_dtoh_async(&self, host_ptr: u64, va: u64, bytes: u64) -> Result<u64> {
        let range = self.host_slice(host_ptr, bytes);
        let src = self.dev_read(va);
        let mut host = self.host.lock().unwrap();
        let (_, chunk) = host
            .iter_mut()
            .find(|(base, chunk)| *base <= host_ptr && host_ptr < *base + chunk.len() as u64)
            .unwrap();
        chunk[range].copy_from_slice(&src[..bytes as usize]);
        let fence = self.next.fetch_add(1, Ordering::SeqCst);
        let mut fences = self.fences.lock().unwrap();
        fences.insert(fence);
        self.fences_max
            .fetch_max(fences.len() as u64, Ordering::SeqCst);
        Ok(fence)
    }
    fn fence_done(&self, fence: u64) -> Result<bool> {
        if self.fail_fences.fetch_sub(1, Ordering::SeqCst) > 0 {
            return Err(RuntimeError::Device("mock: fence query failed".into()));
        }
        self.fail_fences.fetch_add(1, Ordering::SeqCst);
        if self.hold_fences.load(Ordering::SeqCst) {
            return Ok(false);
        }
        if self.fences.lock().unwrap().remove(&fence) {
            Ok(true)
        } else {
            Err(RuntimeError::Device("mock: unknown fence".into()))
        }
    }
    fn fence_wait(&self, fence: u64) -> Result<()> {
        self.fence_waits.fetch_add(1, Ordering::SeqCst);
        if self.fail_fences.fetch_sub(1, Ordering::SeqCst) > 0 {
            return Err(RuntimeError::Device("mock: fence wait failed".into()));
        }
        self.fail_fences.fetch_add(1, Ordering::SeqCst);
        if self.fences.lock().unwrap().remove(&fence) {
            Ok(())
        } else {
            Err(RuntimeError::Device("mock: unknown fence".into()))
        }
    }
    fn copy_htod(&self, va: u64, host_ptr: u64, bytes: u64) -> Result<()> {
        if self.fail_htod.fetch_sub(1, Ordering::SeqCst) > 0 {
            return Err(RuntimeError::Device("mock: htod failed".into()));
        }
        self.fail_htod.fetch_add(1, Ordering::SeqCst);
        let range = self.host_slice(host_ptr, bytes);
        let src = {
            let host = self.host.lock().unwrap();
            let (_, chunk) = host
                .iter()
                .find(|(base, chunk)| *base <= host_ptr && host_ptr < *base + chunk.len() as u64)
                .unwrap();
            chunk[range].to_vec()
        };
        self.dev_write(va, &src);
        Ok(())
    }
    fn copy_dtod(&self, _dst: u64, src: u64, _bytes: u64) -> Result<()> {
        let hook = self.copy_hook.lock().unwrap().take();
        if let Some(hook) = hook {
            hook(src);
        }
        self.lag(2);
        self.copies.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    fn free_bytes(&self) -> Option<u64> {
        *self.free_bytes.lock().unwrap()
    }
    fn pool_take(&self) -> Vec<(u64, u64)> {
        std::mem::take(&mut *self.pool.lock().unwrap())
    }
    fn pool_put(&self, mut chunks: Vec<(u64, u64)>) {
        self.pool.lock().unwrap().append(&mut chunks);
    }
}

/// 1 full layer, 1 kv head, hd 4 bf16 (8 B rows), 32-row context,
/// 64 B blocks → block_rows = 8, 4 blocks/head, 2 tracks (K, V).
fn pool(ops: Arc<MockVmm>) -> VmmKv {
    pool_with_cap(ops, 0)
}

fn pool_with_cap(ops: Arc<MockVmm>, cache_cap: u64) -> VmmKv {
    let geo = VmmGeometry {
        full_layers: vec![3],
        kvh_full: 1,
        hd_full: 4,
        slide_layers: vec![0, 1, 2],
        kvh_slide: 2,
        hd_slide: 4,
        window: 4,
        elem: 2,
        elem_slide: 2,
        max_ctx: 32,
        batch: 2,
    };
    VmmKv::new(ops, geo, 64, cache_cap).expect("pool")
}

#[test]
fn gemma_128k_live_kv_reserves_logical_windows_and_commits_on_demand() {
    const GRAN: u64 = 2 << 20;
    let ops = Arc::new(MockVmm::default());
    ops.granularity.store(GRAN, Ordering::SeqCst);
    let geometry = VmmGeometry {
        full_layers: (0..8).collect(),
        kvh_full: 1,
        hd_full: 512,
        slide_layers: (0..40).collect(),
        kvh_slide: 8,
        hd_slide: 256,
        window: 1024,
        elem: 2,
        elem_slide: 2,
        max_ctx: 131_072,
        batch: 16,
    };
    let full = VmmKv::new_live(ops.clone(), geometry, GRAN).unwrap();
    assert_eq!(ops.reserves.load(Ordering::SeqCst), 16);
    assert_eq!(ops.reserved_bytes.load(Ordering::SeqCst), 32 << 30);
    assert_eq!(ops.creates.load(Ordering::SeqCst), 0);
    assert_eq!(full.stats().blocks_live, 0);

    full.ensure_rows(0, 1).unwrap();
    assert_eq!(full.stats().blocks_live * GRAN, 32 << 20);
    full.ensure_rows(0, 4096).unwrap();
    assert_eq!(full.stats().blocks_live * GRAN, 64 << 20);

    let ring_slot_bytes = 8 * 2048 * 256 * 2;
    let tensors: Vec<_> = (0..80)
        .map(|tensor| LiveRingTensor {
            tensor,
            slot_bytes: ring_slot_bytes,
        })
        .collect();
    let ring_ops = Arc::new(MockVmm::default());
    ring_ops.granularity.store(GRAN, Ordering::SeqCst);
    let mut rings = VmmRings::new(ring_ops.clone(), &tensors, 16).unwrap();
    assert_eq!(rings.stats().reserved_bytes, 10 << 30);
    assert_eq!(ring_ops.reserved_bytes.load(Ordering::SeqCst), 10 << 30);
    assert_eq!(rings.stats().resident_bytes, 0);
    assert_eq!(ring_ops.creates.load(Ordering::SeqCst), 0);
    rings.ensure_slot(0).unwrap();
    assert_eq!(rings.stats().resident_bytes, 640 << 20);
    assert_eq!(
        ring_ops.creates.load(Ordering::SeqCst) * ring_slot_bytes,
        640 << 20
    );
    rings.release_slot(0);
    assert_eq!(rings.stats().resident_bytes, 0);
    assert_eq!(ring_ops.releases.load(Ordering::SeqCst), 80);
    rings.ensure_slot(0).unwrap();
    assert_eq!(rings.stats().resident_bytes, 640 << 20);
    assert_eq!(ring_ops.creates.load(Ordering::SeqCst), 160);
}

#[test]
fn ring_residency_survives_parking_but_not_reassignment_or_pressure() {
    let ops = Arc::new(MockVmm::default());
    ops.granularity.store(64, Ordering::SeqCst);
    let mut rings = VmmRings::new_idle_backed(
        ops,
        &[LiveRingTensor {
            tensor: 0,
            slot_bytes: 64,
        }],
        4,
    )
    .unwrap();
    rings.enable_bounded_park(256);
    assert_eq!(rings.residency(0), None);
    rings.ensure_slot(0).unwrap();
    let first = rings.residency(0).unwrap();
    rings.release_slot(0);
    assert_eq!(rings.residency(0), Some(first));
    rings.ensure_slot(0).unwrap();
    assert_eq!(rings.residency(0), Some(first));
    rings.release_slot(0);
    rings.ensure_slot(1).unwrap();
    assert_eq!(
        rings.residency(0),
        None,
        "the new slot stole the parked units"
    );
    rings.ensure_slot(0).unwrap();
    let second = rings.residency(0).unwrap();
    assert_ne!(first, second);
    rings.release_slot(0);
    assert!(rings.release_parked());
    assert_eq!(rings.residency(0), None);
    rings.ensure_slot(0).unwrap();
    assert_ne!(rings.residency(0), Some(second));
}

fn prompt(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| i * 7 + 3).collect()
}

#[test]
fn cache_track_reservation_failure_releases_prior_windows() {
    let geometry = pool(Arc::new(MockVmm::default())).geometry().clone();
    for failure in 1..=3 {
        let ops = Arc::new(MockVmm::default());
        ops.fail_reserves.store(failure, Ordering::SeqCst);
        assert!(VmmKv::new_tensors(
            ops.clone(),
            geometry.clone(),
            64,
            0,
            &[(3, 0), (3, 1), (3, 2)]
        )
        .is_err());
        assert_eq!(ops.reserves.load(Ordering::SeqCst), (failure - 1) as u64);
        assert_eq!(
            ops.address_frees.load(Ordering::SeqCst),
            (failure - 1) as u64
        );
        assert_eq!(ops.creates.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn unpaired_cache_tracks_share_prefix_and_allocate_private_suffix() {
    let ops = Arc::new(MockVmm::default());
    let geometry = VmmGeometry {
        full_layers: vec![0, 1, 2],
        kvh_full: 1,
        hd_full: 4,
        slide_layers: vec![],
        kvh_slide: 0,
        hd_slide: 0,
        window: 0,
        elem: 2,
        elem_slide: 2,
        max_ctx: 32,
        batch: 2,
    };
    for tensors in [&[][..], &[(0, 0), (0, 0)][..], &[(3, 0)][..]] {
        assert!(VmmKv::new_tensors(ops.clone(), geometry.clone(), 64, 0, tensors).is_err());
    }
    let p = VmmKv::new_tensors(ops.clone(), geometry, 64, 0, &[(0, 0), (1, 0), (2, 0)]).unwrap();
    for layer in 0..3 {
        assert!(p.tensor_va(layer, 0).is_some());
        assert!(p.tensor_va(layer, 1).is_none());
    }
    let tokens = prompt(25);
    assert!(p.try_attach(0, &tokens).unwrap().is_none());
    p.ensure_rows(0, 24).unwrap();
    p.publish_at(0, &tokens, 16, 16, |_| Ok(())).unwrap();
    assert_eq!(ops.creates.load(Ordering::SeqCst), 9);
    assert_eq!(p.try_attach(1, &tokens).unwrap().unwrap().rows, 16);
    assert_eq!(p.stats().blocks_shared_mapped, 6);
    assert_eq!(ops.creates.load(Ordering::SeqCst), 9);
    p.finish_attach(1);
    p.ensure_rows(1, 17).unwrap();
    assert_eq!(ops.creates.load(Ordering::SeqCst), 12);
    p.begin_seq(0);
    assert_eq!(p.mapped_rows(1), 24);
    p.begin_seq(1);
    assert_eq!(p.stats().blocks_live, 6);
    drop(p);
    assert_eq!(
        ops.creates.load(Ordering::SeqCst),
        ops.releases.load(Ordering::SeqCst)
    );
    assert_eq!(
        ops.maps.load(Ordering::SeqCst),
        ops.unmaps.load(Ordering::SeqCst)
    );
    assert_eq!(
        ops.allocs.load(Ordering::SeqCst),
        ops.frees.load(Ordering::SeqCst)
    );
}

/// Uniform full-attention geometry (Qwen-family): no rings, window 0.
fn uniform_pool(ops: Arc<MockVmm>) -> VmmKv {
    let geo = VmmGeometry {
        full_layers: vec![0, 1],
        kvh_full: 1,
        hd_full: 4,
        slide_layers: vec![],
        kvh_slide: 1,
        hd_slide: 4,
        window: 0,
        elem: 2,
        elem_slide: 2,
        max_ctx: 32,
        batch: 2,
    };
    VmmKv::new(ops, geo, 64, 0).expect("uniform pool")
}

#[test]
fn uniform_full_attention_attaches_without_snapshots() {
    // Qwen-family: every layer full attention. Publish gates on
    // window.max(block) = block only; the snapshot is a 4-byte stub.
    let ops = Arc::new(MockVmm::default());
    let p = uniform_pool(ops.clone());
    let pr = prompt(17);
    assert!(p.try_attach(0, &pr).unwrap().is_none());
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &pr, 4, |_va| Ok(())).unwrap();
    p.ensure_rows(1, 1).unwrap();
    let a = p.try_attach(1, &pr).unwrap().expect("published boundary");
    assert_eq!(a.rows, 16);
    assert_eq!(a.snap_bytes, 4);
}

fn route_pool() -> VmmKv {
    let ops = Arc::new(MockVmm::default());
    ops.granularity.store(64 << 10, Ordering::SeqCst);
    let geo = VmmGeometry {
        full_layers: vec![0, 1],
        kvh_full: 1,
        hd_full: 256,
        slide_layers: vec![],
        kvh_slide: 1,
        hd_slide: 256,
        window: 0,
        elem: 2,
        elem_slide: 2,
        max_ctx: 32 * 1024 + 256,
        batch: 2,
    };
    VmmKv::new(ops, geo, 64 << 10, 0).expect("pool")
}

/// DP router cost at dp=8: block hashing, route without the probe, route with it (hashing
/// included). One rank holds half the prompt, so every rank is probed. Run with
/// `cargo test --release -p plowrt --features cuda --lib dp_route_microbench -- --ignored --nocapture`.
#[test]
#[ignore = "microbench; run with --ignored"]
fn dp_route_microbench() {
    use crate::serve::dp::{DpSet, RouteCfg};
    fn pct(mut v: Vec<u64>) -> (u64, u64) {
        v.sort_unstable();
        (v[v.len() / 2], v[v.len() * 99 / 100])
    }
    let pools: Vec<VmmKv> = (0..8).map(|_| route_pool()).collect();
    let br = pools[0].block_rows();
    let set = DpSet::new(
        "m",
        (0..8)
            .map(|r| (r, r as usize, Arc::new(crate::obs::Metrics::default())))
            .collect(),
    );
    for (r, p) in pools.iter().enumerate() {
        set.ranks[r]
            .metrics
            .slots_capacity
            .store(16, Ordering::Relaxed);
        set.ranks[r].set_up(true);
        set.set_probe(r, p.prefix_probe().map(crate::serve::dp::RankProbe::Cache));
    }
    println!(
        "block_rows {br} stringzilla={}",
        cfg!(feature = "stringzilla")
    );
    println!(
        "{:>6} {:>16} {:>16} {:>16} {:>18}",
        "prompt", "hash p50/p99", "route p50/p99", "+probe p50/p99", "probe-hash p50/p99"
    );
    for len in [1024usize, 8192, 32768] {
        let mut prompt: Vec<u32> = (0..len as u32)
            .map(|i| (i ^ len as u32).wrapping_mul(2654435761) % 150_000)
            .collect();
        let half = (len / 2) as u32 / br * br;
        pools[3].ensure_rows(0, half + 1).unwrap();
        assert!(pools[3]
            .try_attach(0, &prompt[..half as usize + 1])
            .unwrap()
            .is_none());
        pools[3]
            .publish_at(0, &prompt, half, 4, |_| Ok(()))
            .unwrap();
        let cfg = RouteCfg::default();
        let n = 2000;
        let time = |f: &mut dyn FnMut()| -> Vec<u64> {
            (0..n)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_nanos() as u64
                })
                .collect()
        };
        let hash = time(&mut || {
            std::hint::black_box(PrefixKey::new(std::hint::black_box(&prompt), br));
        });
        let plain = time(&mut || {
            std::hint::black_box(set.route(&cfg, None, None, 0));
        });
        let mut hit = 0;
        // A fresh last token per request: no routed prompt's tail matches, so every request
        // walks the tail chain to its limit and then probes all eight caches (the worst case).
        let mut fresh = 0u32;
        let probed = time(&mut || {
            fresh += 1;
            *prompt.last_mut().unwrap() = 200_000 + fresh;
            let r = set.route(&cfg, None, Some(&prompt), 0).unwrap();
            hit += usize::from(r.rank == 3);
        });
        assert_eq!(hit, n, "the rank holding the prefix wins");
        let net: Vec<u64> = probed
            .iter()
            .zip(&hash)
            .map(|(p, h)| p.saturating_sub(*h))
            .collect();
        let (h, p, q, d) = (pct(hash), pct(plain), pct(probed), pct(net));
        println!(
            "{len:>6} {:>7}/{:<8} {:>7}/{:<8} {:>7}/{:<8} {:>8}/{:<9}",
            h.0, h.1, p.0, p.1, q.0, q.1, d.0, d.1
        );
        pools[3].begin_seq(0);
    }
    println!(
        "probes {} contended {}",
        set.stats.probes.load(Ordering::Relaxed),
        set.stats.probe_contended.load(Ordering::Relaxed)
    );
}

/// The DP router's keyed probe answers what `cached_rows` answers, never trusts a key hashed
/// for another prompt, and gives up instead of waiting on a held cache lock.
#[test]
fn keyed_probes_match_cached_rows_and_skip_a_held_lock() {
    let ops = Arc::new(MockVmm::default());
    let p = uniform_pool(ops.clone());
    let pr = prompt(17);
    assert!(p.try_attach(0, &pr).unwrap().is_none());
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &pr, 4, |_va| Ok(())).unwrap();
    let probe = p.prefix_probe().expect("prefix reuse");
    let key = probe.key(&pr);
    assert_eq!(p.cached_rows(&pr), 16);
    assert_eq!(probe.try_matched_rows(&key, &pr), Some(16));
    assert_eq!(probe.cached_rows_keyed(&pr, Some(&key)), 16);
    let wrong = probe.key(&prompt(18));
    assert_eq!(probe.cached_rows_keyed(&pr, Some(&wrong)), 16);
    assert_eq!(probe.try_matched_rows(&wrong, &pr), Some(0));
    {
        let _held = p.shared.inner.lock();
        assert_eq!(probe.try_matched_rows(&key, &pr), None);
    }
    p.ensure_rows(1, 1).unwrap();
    let a = p
        .try_attach_keyed(1, &pr, Some(key))
        .unwrap()
        .expect("keyed attach");
    assert_eq!(a.rows, 16);
}

/// The cache generation moves with every publish and retirement and with nothing a probe or
/// an attach does, and the mux's per-waiter rows follow it: unchanged rows are not re-read
/// (no lock, no hashing), changed ones are re-read under one lock.
#[test]
fn cached_rows_are_reread_only_when_the_cache_moves() {
    use crate::serve::mux::{refresh_cached_rows, Job, JobOpts};
    let ops = Arc::new(MockVmm::default());
    let p = uniform_pool(ops.clone());
    let probe = p.prefix_probe().expect("prefix reuse");
    let pr = prompt(17);
    let job = |prompt: Vec<u32>, prefix| {
        let (respond, rx) = crate::serve::stream::channel();
        let opts = JobOpts {
            prefix,
            ..Default::default()
        };
        (
            (
                Job {
                    prompt_ids: prompt,
                    gen: Default::default(),
                    arrived: std::time::Instant::now(),
                    respond,
                    opts,
                },
                std::time::Instant::now(),
            ),
            rx,
        )
    };
    let (a, _ra) = job(pr.clone(), Some(probe.key(&pr)));
    let (b, _rb) = job(prompt(9), None);
    let mut waiting: std::collections::VecDeque<_> = [a, b].into_iter().collect();
    let g0 = probe.generation();
    refresh_cached_rows(&mut waiting, &probe);
    assert_eq!(
        waiting
            .iter()
            .map(|(j, _)| j.opts.cached)
            .collect::<Vec<_>>(),
        [Some((g0, 0)), Some((g0, 0))]
    );
    assert!(
        waiting[1].0.opts.prefix.is_some(),
        "an unkeyed waiter is hashed once and keeps the key"
    );

    assert!(p.try_attach(0, &pr).unwrap().is_none());
    p.ensure_rows(0, 17).unwrap();
    assert_eq!(
        probe.generation(),
        g0,
        "attaching and mapping change nothing a probe matches"
    );
    p.publish(0, &pr, 4, |_va| Ok(())).unwrap();
    let g1 = probe.generation();
    assert_ne!(g1, g0);
    {
        let (mut c, _rc) = job(pr.clone(), None);
        c.0.opts.cached = Some((g1, 7));
        let mut current: std::collections::VecDeque<_> = [c].into_iter().collect();
        let _held = p.shared.inner.lock();
        refresh_cached_rows(&mut current, &probe); // rows at the current generation take no lock
        assert_eq!(current[0].0.opts.cached, Some((g1, 7)));
        assert!(current[0].0.opts.prefix.is_none(), "nor hash anything");
    }
    refresh_cached_rows(&mut waiting, &probe);
    assert_eq!(waiting[0].0.opts.cached, Some((g1, 16)));
    let locked = probe.rows_locked().rows(&pr, None);
    assert_eq!(locked, p.cached_rows(&pr));
}

/// Host time of one cache-aware admission pass over `n` waiters of `len`-token prompts:
/// the per-waiter rehash-and-lock it replaced, against `refresh_cached_rows` with the cache
/// unchanged and with it moved (handler keys present).
/// `cargo test --release -p plowrt --features cuda --lib admission_pass_microbench -- --ignored --nocapture`
#[test]
#[ignore = "microbench; run with --ignored"]
fn admission_pass_microbench() {
    for p in [uniform_pool(Arc::new(MockVmm::default())), route_pool()] {
        measure_admission_pass(p);
    }
}

fn measure_admission_pass(p: VmmKv) {
    use crate::serve::mux::{refresh_cached_rows, Job, JobOpts};
    let br = p.block_rows();
    println!(
        "block_rows {br} stringzilla={}",
        cfg!(feature = "stringzilla")
    );
    let probe = p.prefix_probe().expect("prefix reuse");
    let pr = prompt((2 * br + 1) as usize);
    assert!(p.try_attach(0, &pr).unwrap().is_none());
    p.ensure_rows(0, 2 * br + 1).unwrap();
    p.publish(0, &pr, 4, |_va| Ok(())).unwrap();
    let median = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    println!(
        "{:>5} {:>6} {:>12} {:>14} {:>12}",
        "n", "len", "rehash_us", "unchanged_us", "moved_us"
    );
    for (n, len) in [(128, 1024), (256, 2048), (512, 2048), (256, 8192)] {
        let mut keep = Vec::new();
        let mut waiting: std::collections::VecDeque<_> = (0..n)
            .map(|i| {
                let (respond, rx) = crate::serve::stream::channel();
                keep.push(rx);
                let mut toks = prompt(len);
                toks[len - 1] = i as u32;
                let opts = JobOpts {
                    prefix: Some(probe.key(&toks)),
                    ..Default::default()
                };
                let job = Job {
                    prompt_ids: toks,
                    gen: Default::default(),
                    arrived: std::time::Instant::now(),
                    respond,
                    opts,
                };
                (job, std::time::Instant::now())
            })
            .collect();
        let time = |f: &mut dyn FnMut()| {
            median(
                (0..15)
                    .map(|_| {
                        let t = std::time::Instant::now();
                        f();
                        t.elapsed().as_secs_f64() * 1e6
                    })
                    .collect(),
            )
        };
        let rehash = time(&mut || {
            let rows: Vec<u32> = waiting
                .iter()
                .map(|(j, _)| probe.cached_rows_keyed(&j.prompt_ids, None))
                .collect();
            std::hint::black_box(rows);
        });
        refresh_cached_rows(&mut waiting, &probe);
        let unchanged = time(&mut || refresh_cached_rows(&mut waiting, &probe));
        let moved = time(&mut || {
            cache_changed(&p.shared);
            refresh_cached_rows(&mut waiting, &probe);
        });
        println!("{n:>5} {len:>6} {rehash:>12.1} {unchanged:>14.1} {moved:>12.1}");
    }
}

/// Boundary tree: an unseen lead's prompt end publishes anyway (the first conversation's
/// turn 2 attaches it), least recently used: eviction takes it before any boundary that was
/// published normally or attached, older cold ones first; an attach makes it ordinary.
/// Other tailed kinds keep the gate.
#[test]
fn tree_publishes_a_first_sighting_prompt_end_cold() {
    let ops = Arc::new(MockVmm::default());
    let mut p = uniform_pool(ops.clone());
    p.enable_shared_publish();
    let warm = prompt(32);
    let first: Vec<u32> = warm.iter().map(|t| t + 1000).collect();
    let second: Vec<u32> = warm.iter().map(|t| t + 2000).collect();
    assert!(p.try_attach(0, &warm).unwrap().is_none());
    p.ensure_rows(1, 1).unwrap();
    assert!(p.try_attach(1, &warm).unwrap().is_none());
    p.ensure_rows(0, 32).unwrap();
    p.publish_at(0, &warm, 20, 4, |_| Ok(())).unwrap();
    p.begin_seq(0);
    p.begin_seq(1);
    for (i, pr) in [&first, &second].into_iter().enumerate() {
        p.ensure_rows(0, 1).unwrap();
        assert!(p.try_attach(0, pr).unwrap().is_none());
        p.ensure_rows(0, 32).unwrap();
        if i == 0 {
            p.publish_kind(0, pr, 23, Kind::CHECKPOINT, 4, |_| {
                panic!("a first-sighting checkpoint keeps the gate")
            })
            .unwrap();
        }
        p.publish_at(0, pr, 20, 4, |_| Ok(())).unwrap();
        p.begin_seq(0);
    }
    assert_eq!(p.stats().publishes_skipped, 1, "the checkpoint only");
    assert_eq!(p.stats().publishes_prompt_end, 3);
    p.ensure_rows(1, 1).unwrap();
    assert_eq!(
        p.try_attach(1, &first)
            .unwrap()
            .expect("first conversation's turn 2 attaches")
            .rows,
        20
    );
    p.begin_seq(1);
    let tails = |p: &VmmKv| {
        let inner = p.shared.inner.lock();
        let mut t: Vec<u32> = inner
            .published
            .values()
            .flatten()
            .map(|snap| snap.tail[0])
            .collect();
        t.sort();
        t
    };
    let evict_snapshot = |p: &VmmKv| {
        let n = tails(p).len();
        while tails(p).len() == n {
            assert!(evict_one(&p.shared, &mut p.shared.inner.lock(), false));
        }
    };
    assert_eq!(tails(&p), vec![warm[16], first[16], second[16]]);
    evict_snapshot(&p);
    assert_eq!(
        tails(&p),
        vec![warm[16], first[16]],
        "the unattached cold boundary goes first, before the older normal one"
    );
    evict_snapshot(&p);
    assert_eq!(tails(&p), vec![first[16]], "an attach made it the newest");
}

/// The producer's turn-end touch of its cold first-sighting prompt end keeps it cold: under
/// pressure it still goes before a boundary that was published normally.
#[test]
fn turn_end_touch_keeps_a_cold_prompt_end_cold() {
    let ops = Arc::new(MockVmm::default());
    let mut p = uniform_pool(ops.clone());
    p.enable_shared_publish();
    let warm = prompt(32);
    let unique: Vec<u32> = warm.iter().map(|t| t + 1000).collect();
    assert!(p.try_attach(0, &warm).unwrap().is_none());
    p.ensure_rows(1, 1).unwrap();
    assert!(p.try_attach(1, &warm).unwrap().is_none());
    p.ensure_rows(0, 32).unwrap();
    p.publish_at(0, &warm, 20, 4, |_| Ok(())).unwrap();
    p.begin_seq(0);
    p.begin_seq(1);
    p.ensure_rows(0, 1).unwrap();
    assert!(p.try_attach(0, &unique).unwrap().is_none());
    p.ensure_rows(0, 32).unwrap();
    p.publish_at(0, &unique, 20, 4, |_| Ok(())).unwrap();
    assert!(
        p.touch(0, &unique, 20, Kind::PROMPT_END),
        "the turn-end touch finds it"
    );
    p.begin_seq(0);
    assert!(evict_one(&p.shared, &mut p.shared.inner.lock(), false));
    assert_eq!(
        p.cached_rows(&unique),
        0,
        "the touched cold boundary goes first"
    );
    assert_eq!(p.cached_rows(&warm), 20);
}

/// A cold publish out of memory frees only other cold boundaries, and is skipped before
/// it would take a boundary that was used.
#[test]
fn cold_publish_on_oom_takes_only_cold_boundaries() {
    let ops = Arc::new(MockVmm::default());
    let mut p = uniform_pool(ops.clone());
    p.enable_shared_publish();
    let warm = prompt(32);
    assert!(p.try_attach(0, &warm).unwrap().is_none());
    p.ensure_rows(1, 1).unwrap();
    assert!(p.try_attach(1, &warm).unwrap().is_none());
    p.ensure_rows(0, 32).unwrap();
    p.publish_at(0, &warm, 20, 4, |_| Ok(())).unwrap();
    p.begin_seq(0);
    p.begin_seq(1);
    let cold = |p: &VmmKv, add: u32| {
        let pr: Vec<u32> = warm.iter().map(|t| t + add).collect();
        p.ensure_rows(0, 1).unwrap();
        assert!(p.try_attach(0, &pr).unwrap().is_none());
        p.ensure_rows(0, 32).unwrap();
        let r = p.publish_at(0, &pr, 20, 4, |_| Ok(()));
        p.begin_seq(0);
        (pr, r)
    };
    ops.fail_allocs.store(1, Ordering::SeqCst);
    let (x, r) = cold(&p, 1000);
    assert!(
        matches!(r, Err(RuntimeError::Oom(_))),
        "no cold victim: skipped"
    );
    assert_eq!(p.cached_rows(&warm), 20);
    assert!(p.cached_rows(&x) < 20, "x unpublished");
    let (y, r) = cold(&p, 2000);
    r.unwrap();
    assert_eq!(p.cached_rows(&y), 20);
    ops.fail_allocs.store(1, Ordering::SeqCst);
    let (z, r) = cold(&p, 3000);
    r.unwrap();
    assert_eq!(p.cached_rows(&z), 20);
    assert!(p.cached_rows(&y) < 20, "the older cold boundary made room");
    assert_eq!(p.cached_rows(&warm), 20, "the used one stays");
    policy::check_tree(&p.shared.inner.lock());
}

/// The second prompt sharing a 300-row head with a recent one names the shared end
/// (32-row aligned); a short common head names nothing.
#[test]
fn share_rows_names_where_a_recent_prompt_diverges() {
    let ops = Arc::new(MockVmm::default());
    let p = uniform_pool(ops);
    let head = prompt(300);
    let with = |tail: u32| -> Vec<u32> {
        head.iter()
            .copied()
            .chain((0..40).map(|i| tail + i))
            .collect()
    };
    assert!(p.try_attach(0, &with(100_000)).unwrap().is_none());
    assert_eq!(p.share_rows(0), 0);
    p.begin_seq(0);
    assert!(p.try_attach(1, &with(200_000)).unwrap().is_none());
    assert_eq!(p.share_rows(1), 288);
    p.begin_seq(1);
    assert!(p.try_attach(1, &prompt(100)).unwrap().is_none());
    assert_eq!(
        p.share_rows(1),
        0,
        "a 100-row common head is below SHARE_MIN_ROWS"
    );
}

/// A burst of prompts sharing a system prompt far below their prompt ends: later ones wait
/// for the prefilling owner's shared-prefix boundary instead of each recomputing it.
#[test]
fn inflight_prefix_waits_for_the_owners_shared_prefix_end() {
    let geo = VmmGeometry {
        max_ctx: 512,
        ..uniform_pool(Arc::new(MockVmm::default()))
            .geometry()
            .clone()
    };
    let p = VmmKv::new(Arc::new(MockVmm::default()), geo, 64, 0).expect("pool");
    let head = prompt(300);
    let with = |tail: u32| -> Vec<u32> {
        head.iter()
            .copied()
            .chain((0..40).map(|i| tail + i))
            .collect()
    };
    let (a, b) = (with(100_000), with(200_000));
    assert!(p.try_attach(0, &a).unwrap().is_none());
    assert_eq!(p.share_rows(0), 0, "no recent prompt yet");
    assert_eq!(
        p.inflight_prefix(1, &b, 16, &[296]),
        None,
        "the owner passed the shared end"
    );
    assert_eq!(p.share_rows(0), 0);
    assert_eq!(p.inflight_prefix(1, &b, 16, &[0]), Some((0, 288)));
    assert_eq!(
        p.share_rows(0),
        288,
        "the owner now publishes where the prompts diverge"
    );
    p.ensure_rows(0, 340).unwrap();
    p.publish_at(0, &a, 288, 4, |_| Ok(())).unwrap();
    assert_eq!(
        p.inflight_prefix(1, &b, 16, &[288]),
        None,
        "the boundary is attachable now"
    );
    p.ensure_rows(1, 1).unwrap();
    assert_eq!(p.try_attach(1, &b).unwrap().unwrap().rows, 288);

    // Prompts shorter than one KV block (FP8 KV on H100: 4096-row blocks).
    let geo = VmmGeometry {
        max_ctx: 2048,
        ..uniform_pool(Arc::new(MockVmm::default()))
            .geometry()
            .clone()
    };
    let p = VmmKv::new(Arc::new(MockVmm::default()), geo, 64 << 10, 0).expect("pool");
    assert!(p.block_rows() as usize > a.len());
    assert!(p.try_attach(0, &a).unwrap().is_none());
    assert_eq!(p.inflight_prefix(1, &b, 16, &[0]), Some((0, 288)));
}

/// An admission check that finds no owner to wait on must not count the prompt: its own
/// attach does, and a double count let every prompt pass the gate on its first sighting.
/// (A prompt end publishes on the first sighting anyway, cold; a checkpoint does not.)
#[test]
fn inflight_check_without_an_owner_leaves_the_sighting_to_the_attach() {
    let ops = Arc::new(MockVmm::default());
    let mut p = pool(ops);
    p.enable_shared_publish();
    let pr = prompt(21);
    assert_eq!(p.inflight_prefix(0, &pr, u32::MAX, &[]), None);
    p.begin_seq(0);
    assert!(p.try_attach(0, &pr).unwrap().is_none());
    p.ensure_rows(0, 21).unwrap();
    p.publish_kind(0, &pr, 20, Kind::CHECKPOINT, 4, |_| panic!("counted twice"))
        .unwrap();
    assert_eq!(p.stats().publishes_skipped, 1);
}

/// Attach-then-abort cycles (client disconnects mid-prefill) must return
/// every block: live count settles back to the cache-held baseline no
/// matter how many times the storm spins.
#[test]
fn cancel_storm_leaks_nothing() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    let pr = prompt(17);
    assert!(p.try_attach(0, &pr).unwrap().is_none());
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &pr, 128, |_va| Ok(())).unwrap();
    p.begin_seq(0);
    let baseline = p.stats().blocks_live;
    for i in 0..50usize {
        let seq = i % 2;
        p.ensure_rows(seq, 1).unwrap(); // begin_slot's row-0 pre-map
        p.try_attach(seq, &pr).unwrap().expect("cached prefix");
        p.begin_seq(seq); // abort before prefill completes
    }
    assert_eq!(
        p.stats().blocks_live,
        baseline,
        "attach/abort cycles leaked physical blocks"
    );
}

/// A driver map failure mid-attach (window 2 of 4 mappings in) must
/// unwind the borrower to an EMPTY window — a half-mapped window that
/// still claims `rows` would read unmapped VA on the next decode step —
/// and must not poison the cache: the same attach succeeds on retry.
#[test]
fn attach_map_failure_unwinds_to_empty_window() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    let pr = prompt(17);
    assert!(p.try_attach(0, &pr).unwrap().is_none());
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &pr, 128, |_va| Ok(())).unwrap();

    p.ensure_rows(1, 1).unwrap();
    let live = p.stats().blocks_live;
    let unmaps_before = ops.unmaps.load(Ordering::SeqCst);
    ops.fail_maps.store(3, Ordering::SeqCst); // 2 maps land, the 3rd fails
    assert!(p.try_attach(1, &pr).is_err());
    assert_eq!(
        p.mapped_rows(1),
        0,
        "failed attach must leave an empty window"
    );
    assert_eq!(
        p.stats().blocks_live,
        live - 2,
        "only the displaced row-0 private blocks may go"
    );
    // Exact-range contract (device/cuda.rs): unmap ONLY what was mapped —
    // the 2 displaced row-0 blocks plus the 2 maps that landed, never the
    // 2 slots whose maps failed.
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst) - unmaps_before,
        4,
        "unwind must unmap exactly the displaced + successfully-mapped ranges"
    );

    p.ensure_rows(1, 1).unwrap();
    let a = p.try_attach(1, &pr).unwrap().expect("retry must hit");
    assert_eq!(a.rows, 16);
    assert_eq!(p.mapped_rows(1), 16);
}

/// Multi-turn: after decode extends a sequence past its prompt, a second
/// publish with prompt+generated tokens must make the GENERATED blocks
/// attachable — the follow-up turn embedding this turn's output pays
/// only for its new input.
#[test]
fn tail_publish_extends_the_attachable_prefix() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    let pr = prompt(17); // prompt: 2 whole blocks
    assert!(p.try_attach(0, &pr).unwrap().is_none());
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &pr, 128, |_va| Ok(())).unwrap();

    // Decode extends the same slot to 24 rows (3 whole blocks); the tail
    // publish at sequence end covers prompt + generated.
    let full = prompt(24); // prompt(n) streams are prefix-consistent
    p.ensure_rows(0, 24).unwrap();
    p.publish(0, &full, 128, |_va| Ok(())).unwrap();
    p.begin_seq(0);

    // Turn 2: the next prompt embeds the whole first turn. All 3 blocks
    // attach — including the generated one.
    let mut pr2 = prompt(24);
    pr2.push(999);
    p.ensure_rows(1, 1).unwrap();
    let a = p
        .try_attach(1, &pr2)
        .unwrap()
        .expect("generated blocks attach");
    assert_eq!(a.rows, 24);
}

#[test]
fn inflight_prefix_names_the_prefilling_owner_until_its_publish_lands() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops);
    let a = prompt(17); // two whole blocks and a tail
    assert!(p.try_attach(0, &a).unwrap().is_none());
    let mut b = prompt(16);
    b.extend([901, 902]);
    assert_eq!(p.inflight_prefix(1, &b, u32::MAX, &[]), Some((0, 16)));
    let mut c = prompt(8);
    c.extend((0..9).map(|i| 700 + i));
    assert_eq!(
        p.inflight_prefix(1, &c, u32::MAX, &[]),
        Some((0, 8)),
        "shares the first block only"
    );
    let d: Vec<u32> = (0..17).map(|i| 100_000 + i).collect();
    assert_eq!(
        p.inflight_prefix(1, &d, u32::MAX, &[]),
        None,
        "nothing shared"
    );
    assert_eq!(
        p.inflight_prefix(1, &prompt(8), u32::MAX, &[]),
        None,
        "no row left to recompute"
    );
    assert_eq!(
        p.inflight_prefix(0, &b, u32::MAX, &[]),
        None,
        "never waits on itself"
    );
    // The owner's rings keep 4 rows behind its 17-row prompt end: it can publish the
    // boundary at 16 but not the one at 8.
    assert_eq!(p.inflight_prefix(1, &b, 4, &[]), Some((0, 16)));
    assert_eq!(
        p.inflight_prefix(1, &c, 4, &[]),
        None,
        "the shared boundary is unpublishable"
    );

    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &a, 128, |_| Ok(())).unwrap();
    p.prefill_done(0);
    assert_eq!(
        p.inflight_prefix(1, &b, u32::MAX, &[]),
        None,
        "the checkpoint is attachable now"
    );
    p.ensure_rows(1, 1).unwrap();
    assert_eq!(p.try_attach(1, &b).unwrap().unwrap().rows, 16);
}

#[test]
fn inflight_prefix_clears_when_the_owner_retires_without_publishing() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops);
    let a = prompt(17);
    assert!(p.try_attach(0, &a).unwrap().is_none());
    let mut b = prompt(16);
    b.push(901);
    assert_eq!(p.inflight_prefix(1, &b, u32::MAX, &[]), Some((0, 16)));
    p.begin_seq(0); // cancelled mid-prefill
    assert_eq!(p.inflight_prefix(1, &b, u32::MAX, &[]), None);
}

#[test]
fn inflight_wait_counts_as_a_sighting_for_shared_publish() {
    let ops = Arc::new(MockVmm::default());
    // The uniform pool's geometry with room past one 32-token lead.
    let geo = VmmGeometry {
        full_layers: vec![0, 1],
        kvh_full: 1,
        hd_full: 4,
        slide_layers: vec![],
        kvh_slide: 1,
        hd_slide: 4,
        window: 0,
        elem: 2,
        elem_slide: 2,
        max_ctx: 64,
        batch: 2,
    };
    let mut p = VmmKv::new(ops, geo, 64, 0).expect("pool");
    p.enable_shared_publish();
    let a = prompt(41); // five whole blocks and a tail
    assert!(p.try_attach(0, &a).unwrap().is_none());
    let mut b = prompt(32);
    b.push(901);
    assert_eq!(p.inflight_prefix(1, &b, u32::MAX, &[]), Some((0, 32)));
    p.ensure_rows(0, 41).unwrap();
    // The engine publishes every whole-block boundary below the prompt end, then the end.
    p.publish_at(0, &a, 32, 4, |_| Ok(())).unwrap();
    p.publish_at(0, &a, 40, 4, |_| Ok(())).unwrap();
    p.publish_at(0, &a, 36, 4, |_| Ok(())).unwrap();
    assert_eq!(
        p.stats().publishes_skipped,
        0,
        "the waiter's sighting publishes the tailed end"
    );
    p.prefill_done(0);
    p.ensure_rows(1, 1).unwrap();
    assert_eq!(p.try_attach(1, &b).unwrap().unwrap().rows, 32);
}

/// A conversation's prompt end inside a block is its next turn's attach point, without
/// `X-Session-Id` too: the older whole-block checkpoint under it is retired structurally
/// once the prompt end continues it, and the blocks stay.
/// AMD's shared prefix under the boundary tree: a chunk end below the prompt end is a
/// shared end, so the prompt end continuing it does not retire it; it stays while an attach
/// holds it, survives pressure while it is the most recently used, and is an ordinary LRU
/// victim once idle.
#[test]
fn shared_chunk_end_is_kept_while_used_and_evicted_by_lru_when_idle() {
    let ops = Arc::new(MockVmm::default());
    let p = pool_with_cap(ops, 512);
    let a = prompt(17);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish_kind(0, &a, 8, Kind::SHARED_END, 48, |_| Ok(()))
        .unwrap();
    p.publish_at(0, &a, 16, 48, |_| Ok(())).unwrap();
    p.begin_seq(0);
    assert_eq!(p.stats().snapshots_retired, 0);
    let mut b = a[..8].to_vec();
    b.extend((0..9).map(|i| 900 + i));
    let hit = p.try_attach(1, &b).unwrap().expect("chunk end attachable");
    assert_eq!(hit.rows, 8);
    // Unique prompts push the pool past its cap while seq 1 still holds the chunk end.
    let mut ever_evicted = 0;
    for first in 100..110u32 {
        let mut u = prompt(17);
        u[0] = first;
        p.begin_seq(0);
        p.try_attach(0, &u).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_at(0, &u, 16, 48, |_| Ok(())).unwrap();
        ever_evicted = p.stats().snapshots_evicted;
    }
    p.begin_seq(0);
    assert!(ever_evicted > 0, "no pressure");
    assert_eq!(p.cached_rows(&b), 8, "held chunk end evicted");
    p.finish_attach(1);
    p.begin_seq(1);
    for first in 200..210u32 {
        let mut u = prompt(17);
        u[0] = first;
        p.begin_seq(0);
        p.try_attach(0, &u).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_at(0, &u, 16, 48, |_| Ok(())).unwrap();
    }
    p.begin_seq(0);
    assert_eq!(p.cached_rows(&b), 0, "idle chunk end outlived LRU pressure");
    assert!(p.stats().cache_bytes <= 512);
    policy::check_tree(&p.shared.inner.lock());
}

/// A shared end that served two attaches is shielded like a session inside its TTL: idle
/// unique prompts push the pool past its cap, and it stays while any unshielded boundary
/// is left to evict.
#[test]
fn shared_end_in_use_outlives_unshielded_boundaries_under_pressure() {
    let ops = Arc::new(MockVmm::default());
    let p = pool_with_cap(ops, 512);
    let a = prompt(17);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish_kind(0, &a, 8, Kind::SHARED_END, 48, |_| Ok(()))
        .unwrap();
    p.begin_seq(0);
    let mut b = a[..8].to_vec();
    b.extend((0..9).map(|i| 900 + i));
    for _ in 0..2 {
        assert_eq!(p.try_attach(1, &b).unwrap().expect("shared end").rows, 8);
        p.finish_attach(1);
        p.begin_seq(1);
    }
    let mut ever_evicted = 0;
    for first in 100..120u32 {
        let mut u = prompt(17);
        u[0] = first;
        p.begin_seq(0);
        p.try_attach(0, &u).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_at(0, &u, 16, 48, |_| Ok(())).unwrap();
        ever_evicted = p.stats().snapshots_evicted;
    }
    p.begin_seq(0);
    assert!(ever_evicted > 0, "no pressure");
    assert_eq!(
        p.cached_rows(&b),
        8,
        "shared end in use evicted under pressure"
    );
    assert!(p.stats().cache_bytes <= 512);
    policy::check_tree(&p.shared.inner.lock());
}

struct NoopBlocks;
impl SnapBlocks for NoopBlocks {
    fn release(&self, _handle: u64) {}
    fn spill(&self, _handle: u64) -> SpillOutcome {
        SpillOutcome::HostFull
    }
    fn restore(&self, _handle: u64) -> Result<bool> {
        Ok(true)
    }
    fn reap(&self) {}
    fn pending_spill_bytes(&self) -> u64 {
        0
    }
    fn shrink(&self, _bytes: u64) -> u64 {
        0
    }
}

/// Prefix mode: a publish takes no block references and an attach multi-maps nothing;
/// the boundary is found by its radix node and hands back the store handle.
#[test]
fn prefix_mode_publishes_and_attaches_without_multi_mapping() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    p.enable_block_store(Arc::new(NoopBlocks), true);
    let a = prompt(17);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish_blocks(0, &a, 16, Kind::PROMPT_END, || Ok((7, 100)))
        .unwrap();
    assert_eq!(p.stats().cache_blocks, 0, "no shared block references");
    p.begin_seq(0);
    let maps = ops.maps.load(Ordering::SeqCst);
    let hit = p.try_attach(1, &a).unwrap().expect("hit");
    assert_eq!((hit.rows, hit.blocks), (16, Some(7)));
    assert_eq!(
        ops.maps.load(Ordering::SeqCst),
        maps,
        "nothing multi-mapped"
    );
    p.ensure_rows(1, 17).unwrap();
    assert!(
        ops.maps.load(Ordering::SeqCst) > maps,
        "the slot grows its own blocks"
    );
    p.finish_attach(1);
    policy::check_tree(&p.shared.inner.lock());
}

/// Counts shrink requests and grants each in full.
#[derive(Default)]
struct ShrinkBlocks {
    shrinks: AtomicU64,
}
impl SnapBlocks for ShrinkBlocks {
    fn release(&self, _handle: u64) {}
    fn spill(&self, _handle: u64) -> SpillOutcome {
        SpillOutcome::HostFull
    }
    fn restore(&self, _handle: u64) -> Result<bool> {
        Ok(true)
    }
    fn reap(&self) {}
    fn pending_spill_bytes(&self) -> u64 {
        0
    }
    fn shrink(&self, bytes: u64) -> u64 {
        self.shrinks.fetch_add(1, Ordering::SeqCst);
        bytes
    }
}

/// A slot block the driver cannot create asks the store for memory before any boundary
/// is evicted: evicting only feeds the store's reclaim list, which frees nothing.
#[test]
fn slot_growth_oom_shrinks_the_store_before_evicting_a_boundary() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    let hook = Arc::new(ShrinkBlocks::default());
    p.enable_block_store(hook.clone(), true);
    let a = prompt(17);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish_blocks(0, &a, 16, Kind::PROMPT_END, || Ok((7, 100)))
        .unwrap();
    let hit = p.try_attach(1, &a).unwrap().expect("hit");
    assert_eq!(hit.rows, 16);
    ops.fail_creates.store(1, Ordering::SeqCst);
    p.ensure_rows(1, 17).unwrap();
    assert_eq!(
        hook.shrinks.load(Ordering::SeqCst),
        1,
        "one shrink for the failed create"
    );
    let st = p.stats();
    assert_eq!(
        (st.snapshots_live, st.nodes_evicted),
        (1, 0),
        "nothing evicted"
    );
    p.finish_attach(1);
    policy::check_tree(&p.shared.inner.lock());
}

/// Spills every boundary it is asked to.
struct SpillBlocks;
impl SnapBlocks for SpillBlocks {
    fn release(&self, _handle: u64) {}
    fn spill(&self, _handle: u64) -> SpillOutcome {
        SpillOutcome::Spilled
    }
    fn restore(&self, _handle: u64) -> Result<bool> {
        Ok(true)
    }
    fn reap(&self) {}
    fn pending_spill_bytes(&self) -> u64 {
        0
    }
    fn shrink(&self, _bytes: u64) -> u64 {
        0
    }
}

/// A host-resident store boundary occupies no device bytes: device pressure spills the
/// used device boundary instead of first evicting the cold host one (the pool's own tier
/// did that to free a host slot; the store's host cap is enforced at the spill).
#[test]
fn device_pressure_keeps_host_resident_store_boundaries() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    p.enable_block_store(Arc::new(SpillBlocks), true);
    let a = prompt(17);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish_blocks(0, &a, 16, Kind::PROMPT_END, || Ok((7, 100)))
        .unwrap();
    p.begin_seq(0);
    assert!(p.reclaim_one(), "a (cold) spills");
    assert_eq!(p.stats().host_snapshots, 1);
    let b: Vec<u32> = (500..517).collect();
    p.try_attach(0, &b).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish_blocks(0, &b, 16, Kind::PROMPT_END, || Ok((8, 100)))
        .unwrap();
    p.begin_seq(0);
    let hit = p.try_attach(1, &b).unwrap().expect("hit");
    assert_eq!(hit.rows, 16, "b is used once: no longer cold");
    p.finish_attach(1);
    p.begin_seq(1);
    assert!(p.reclaim_one(), "b spills; the host boundary a stays");
    let st = p.stats();
    assert_eq!((st.host_snapshots, st.snapshots_live), (2, 2));
    assert_eq!(p.cached_rows(&a), 16);
    policy::check_tree(&p.shared.inner.lock());
}

/// With every store boundary on the host, device pressure has nothing to take: the radix
/// leaf fallback must not drop host-resident boundaries (it freed no device bytes and emptied
/// the host tier, one leaf per retry of a refused publish).
#[test]
fn reclaim_never_drops_host_resident_store_boundaries() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    p.enable_block_store(Arc::new(SpillBlocks), true);
    for (i, base) in [0u32, 500].into_iter().enumerate() {
        let t: Vec<u32> = (base..base + 17).collect();
        p.try_attach(0, &t).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_blocks(0, &t, 16, Kind::PROMPT_END, || Ok((7 + i as u64, 100)))
            .unwrap();
        p.begin_seq(0);
    }
    assert!(p.reclaim_one());
    assert!(p.reclaim_one());
    assert_eq!(p.stats().host_snapshots, 2);
    assert!(!p.reclaim_one(), "nothing on the device");
    let st = p.stats();
    assert_eq!((st.snapshots_live, st.nodes_evicted), (2, 0));
    assert_eq!(p.cached_rows(&(500..517).collect::<Vec<u32>>()), 16);
    policy::check_tree(&p.shared.inner.lock());
}

/// Spill-ahead moves the LRU device boundary to the host before any allocation needs
/// the bytes; the boundary stays attachable; nothing on the device left = nothing spilled.
#[test]
fn spill_ahead_moves_the_lru_device_boundary_to_the_host() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    assert!(!p.spill_ahead_one(), "no block store");
    p.enable_block_store(Arc::new(SpillBlocks), true);
    let a = prompt(17);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish_blocks(0, &a, 16, Kind::PROMPT_END, || Ok((7, 100)))
        .unwrap();
    p.begin_seq(0);
    let b: Vec<u32> = (500..517).collect();
    p.try_attach(0, &b).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish_blocks(0, &b, 16, Kind::PROMPT_END, || Ok((8, 100)))
        .unwrap();
    p.begin_seq(0);
    assert!(p.spill_ahead_one());
    let st = p.stats();
    assert_eq!((st.host_snapshots, st.snapshots_live), (1, 2));
    assert_eq!(
        p.cached_rows(&a),
        16,
        "a (the LRU) is on the host, still attachable"
    );
    assert!(p.spill_ahead_one());
    assert!(!p.spill_ahead_one(), "nothing left on the device");
    assert_eq!(p.stats().host_snapshots, 2);
    policy::check_tree(&p.shared.inner.lock());
}

/// P0 #5: when a host tier is armed, `demote_expired` demotes expired session boundaries to
/// the cold LRU band instead of hard-deleting them, so idle host RAM retains them.
#[test]
fn demote_expired_preserves_host_tier_boundaries_in_cold_band() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    p.enable_block_store(Arc::new(SpillBlocks), true);
    p.shared.host_armed.store(true, Ordering::Release);
    let a = prompt(17);
    p.try_attach(0, &a).unwrap();
    p.hold_session(0, std::time::Duration::from_millis(10));
    p.ensure_rows(0, 17).unwrap();
    p.publish_blocks(0, &a, 16, Kind::PROMPT_END, || Ok((7, 100)))
        .unwrap();
    p.begin_seq(0);
    assert!(p.spill_ahead_one(), "spilled to host tier");
    assert_eq!(p.stats().host_snapshots, 1);
    std::thread::sleep(std::time::Duration::from_millis(20));
    // Force sweep by clearing `session_sweep` and invoking `begin_seq` -> `trim_cache`.
    p.shared.inner.lock().session_sweep = None;
    p.begin_seq(1);
    let st = p.stats();
    assert_eq!(st.session_demotions, 1);
    assert_eq!(
        st.host_snapshots, 1,
        "expired boundary must remain attachable in host tier"
    );
    assert_eq!(p.cached_rows(&a), 16, "still attachable after TTL");
    policy::check_tree(&p.shared.inner.lock());
}

/// P0 #2: when `SnapBlocks::restore` reports `Ok(false)` (device slab OOM left blocks on
/// host), `VmmKv` keeps the boundary `BlockState::Host` instead of falsely marking it
/// `Device` and corrupting `host_snapshots`.
#[test]
fn restore_oom_keeps_boundary_on_host_instead_of_marking_device() {
    struct OomRestoreBlocks;
    impl SnapBlocks for OomRestoreBlocks {
        fn release(&self, _handle: u64) {}
        fn spill(&self, _handle: u64) -> SpillOutcome {
            SpillOutcome::Spilled
        }
        fn restore(&self, _handle: u64) -> Result<bool> {
            Ok(false)
        }
        fn reap(&self) {}
        fn pending_spill_bytes(&self) -> u64 {
            0
        }
        fn shrink(&self, _bytes: u64) -> u64 {
            0
        }
    }
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    p.enable_block_store(Arc::new(OomRestoreBlocks), true);
    let a = prompt(17);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish_blocks(0, &a, 16, Kind::PROMPT_END, || Ok((7, 100)))
        .unwrap();
    p.begin_seq(0);
    assert!(p.spill_ahead_one());
    assert_eq!(p.stats().host_snapshots, 1);
    // Prefetch restore gets `Ok(false)`: boundary stays Host, stats stay honest.
    let snap_id = *p
        .shared
        .inner
        .lock()
        .by_id
        .keys()
        .next()
        .expect("published snap");
    assert!(restore_snapshot_blocks(&p.shared, snap_id));
    assert_eq!(p.stats().host_snapshots, 1);
    assert_eq!(p.stats().snapshots_restored, 0);
    // Attach still succeeds (gathers remaining blocks in-place) while keeping Host state.
    let hit = p.try_attach(1, &a).unwrap().expect("hit");
    assert_eq!(hit.rows, 16);
    assert_eq!(p.stats().host_snapshots, 1);
    p.finish_attach(1);
    policy::check_tree(&p.shared.inner.lock());
}

/// A `SpillOutcome::Busy` boundary must never trigger `host_lru` evictions or
/// `spill_fallbacks`; `spill_ahead_one` skips it and spills the next LRU candidate.
#[test]
fn busy_spill_never_evicts_host_boundaries() {
    struct BusyHandle2;
    impl SnapBlocks for BusyHandle2 {
        fn release(&self, _handle: u64) {}
        fn spill(&self, handle: u64) -> SpillOutcome {
            if handle == 2 {
                SpillOutcome::Busy
            } else {
                SpillOutcome::Spilled
            }
        }
        fn restore(&self, _handle: u64) -> Result<bool> {
            Ok(true)
        }
        fn reap(&self) {}
        fn pending_spill_bytes(&self) -> u64 {
            0
        }
        fn shrink(&self, _bytes: u64) -> u64 {
            0
        }
    }
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    p.enable_block_store(Arc::new(BusyHandle2), true);
    let p1 = prompt(17);
    let p2: Vec<u32> = (100..117).collect();
    let p3: Vec<u32> = (200..217).collect();
    for (toks, h) in [(p1, 1u64), (p2, 2u64), (p3, 3u64)] {
        p.try_attach(0, &toks).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_blocks(0, &toks, 16, Kind::PROMPT_END, || Ok((h, 100)))
            .unwrap();
        p.begin_seq(0);
    }
    // First spill moves handle 1 to host.
    assert!(p.spill_ahead_one());
    assert_eq!(p.stats().host_snapshots, 1);
    // Next LRU is handle 2 (Busy): must NOT evict handle 1 from host; must skip to handle 3!
    assert!(p.spill_ahead_one());
    let st = p.stats();
    assert_eq!(
        st.host_evictions, 0,
        "busy spill must never evict host boundaries"
    );
    assert_eq!(
        st.spill_fallbacks, 0,
        "busy spill is not a host-full fallback"
    );
    assert_eq!(
        st.host_snapshots, 2,
        "handle 1 stays on host and handle 3 spilled"
    );
    policy::check_tree(&p.shared.inner.lock());
}

/// Real `host_tier_default` and `eff_headroom` derivations verified against Lean `kv_budget.v1`.
#[test]
#[ignore = "requires built plow_verify; CPU-only"]
fn kv_budget_host_default_satisfies_lean_model() {
    let gib = 1024u64 * 1024 * 1024;
    let mib = 1024u64 * 1024;
    let mem_total = 256 * gib;
    let mem_avail = 234 * gib;
    let host_cap = host_tier_default(mem_total, mem_avail);
    let payload = serde_json::json!({
        "schema": 1,
        "budgets": [
            {
                "vram_total": 80 * gib,
                "vram_weights": 28 * gib,
                "vram_floor": 3200 * mib,
                "ring_slot_charge": 200 * mib,
                "nominal_slots": 33,
                "max_slots": 128,
                "dev_cap": 40 * gib,
                "mem_total": mem_total,
                "mem_avail": mem_avail,
                "host_cap": host_cap,
                "spill_headroom": 2 * gib,
                "inflight_cap": SPILL_AHEAD_INFLIGHT_BYTES
            },
            {
                "vram_total": 80 * gib,
                "vram_weights": 32 * gib,
                "vram_floor": 3200 * mib,
                "ring_slot_charge": 800 * mib,
                "nominal_slots": 7,
                "max_slots": 32,
                "dev_cap": 6 * gib,
                "mem_total": mem_total,
                "mem_avail": mem_avail,
                "host_cap": host_cap,
                "spill_headroom": 2 * gib,
                "inflight_cap": 1536 * mib
            }
        ]
    });
    let cert = lean_verify::call("kv_budget.v1", payload).unwrap();
    assert!(
        cert.ok,
        "Lean rejected kv_budget derivation: {:?}",
        cert.reason
    );
}

/// An arrival prefetch of a host-resident block-store boundary restores it through the
/// store's hook (lock released) and marks it on the device; the attach then finds it there
/// and a second prefetch does nothing.
#[test]
fn spill_ahead_keeps_a_quarter_headroom_while_restores_run() {
    let h = 2u64 << 30;
    assert!(spill_ahead_wanted(0, h - 1, h, false));
    assert!(!spill_ahead_wanted(0, h, h, false));
    assert!(!spill_ahead_wanted(0, h / 4, h, true));
    assert!(spill_ahead_wanted(0, h / 4 - 1, h, true));
    assert!(!spill_ahead_wanted(h / 8, h / 8, h, true));
    assert!(!spill_ahead_wanted(SPILL_AHEAD_INFLIGHT_BYTES, 0, h, false));
}

#[test]
fn prefetch_restores_a_host_block_boundary_through_the_store() {
    #[derive(Default)]
    struct RestoreBlocks {
        restores: AtomicU64,
        in_flight: std::sync::atomic::AtomicBool,
    }
    impl SnapBlocks for RestoreBlocks {
        fn release(&self, _handle: u64) {}
        fn spill(&self, _handle: u64) -> SpillOutcome {
            SpillOutcome::Spilled
        }
        fn restore(&self, _handle: u64) -> Result<bool> {
            self.restores.fetch_add(1, Ordering::SeqCst);
            Ok(true)
        }
        fn restoring(&self, _handle: u64) -> bool {
            self.in_flight.load(Ordering::SeqCst)
        }
        fn reap(&self) {}
        fn pending_spill_bytes(&self) -> u64 {
            0
        }
        fn shrink(&self, _bytes: u64) -> u64 {
            0
        }
    }
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    let hook = Arc::new(RestoreBlocks::default());
    p.enable_block_store(hook.clone(), true);
    let a = prompt(17);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish_blocks(0, &a, 16, Kind::PROMPT_END, || Ok((7, 100)))
        .unwrap();
    p.begin_seq(0);
    assert!(p.spill_ahead_one());
    assert_eq!(p.stats().host_snapshots, 1);
    let probe = p.prefix_probe().unwrap();
    let key = probe.key(&a);
    assert!(probe.prefetch(&a, Some(&key)));
    assert_eq!(hook.restores.load(Ordering::SeqCst), 1);
    let s = p.stats();
    assert_eq!(
        (s.host_prefetches, s.snapshots_restored, s.host_snapshots),
        (1, 1, 0)
    );
    assert!(!probe.prefetch(&a, Some(&key)), "on the device already");
    assert_eq!(
        hook.restores.load(Ordering::SeqCst),
        2,
        "a device boundary's shared host blocks are restored too"
    );
    // Admission holds the request while the store reports the restore in flight.
    assert!(!probe.restore_pending(&a, Some(&key)));
    hook.in_flight.store(true, Ordering::SeqCst);
    assert!(probe.restore_pending(&a, Some(&key)));
    assert!(
        !probe.restore_pending(&prompt(5), None),
        "a miss waits for nothing"
    );
    hook.in_flight.store(false, Ordering::SeqCst);
    assert_eq!(p.stats().restore_holds, 1);
    let hit = p.try_attach(1, &a).unwrap().expect("hit");
    assert_eq!((hit.rows, hit.blocks), (16, Some(7)));
    assert_eq!(
        hook.restores.load(Ordering::SeqCst),
        2,
        "found on the device"
    );
    p.finish_attach(1);
    policy::check_tree(&p.shared.inner.lock());
}

#[test]
fn prompt_end_outlives_the_older_checkpoint_under_it() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops);
    let a = prompt(21);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 21).unwrap();
    p.publish_at(0, &a, 16, 48, |_| Ok(())).unwrap();
    p.publish_at(0, &a, 20, 48, |_| Ok(())).unwrap();
    p.begin_seq(0);
    let s = p.stats();
    assert_eq!((s.snapshot_bytes, s.snapshots_retired), (48, 1));
    assert_eq!((s.cache_blocks, s.nodes_evicted), (4, 0));
    let mut b = a[..20].to_vec();
    b.extend([900, 901, 902]);
    p.ensure_rows(1, 1).unwrap();
    assert_eq!(p.try_attach(1, &b).unwrap().unwrap().rows, 20);
}

/// The mock never changes `free_bytes`, like a real backend whose evicted blocks sit on
/// the reclaimer's queue: one floor must not flush the whole cache.
#[test]
fn pressure_trim_credits_bytes_the_driver_has_not_freed_yet() {
    let ops = Arc::new(MockVmm::default());
    let mut p = pool_with_cap(ops.clone(), 1 << 20);
    p.enable_deferred_reclaim();
    let a = prompt(17);
    let c: Vec<u32> = a.iter().map(|t| t + 1).collect();
    for (seq, pr) in [(0, &a), (1, &c)] {
        p.try_attach(seq, pr).unwrap();
        p.ensure_rows(seq, 17).unwrap();
        p.publish(seq, pr, 48, |_| Ok(())).unwrap();
        p.begin_seq(seq);
    }
    p.sync_reclaim(); // the slots' stale columns are unmapped: the cache holds the only refs
    assert_eq!(p.stats().cache_blocks, 8);
    *ops.free_bytes.lock().unwrap() = Some(200);
    p.enable_pressure_eviction(300);
    p.release_prefix(1); // a trim: one prefix's 4 blocks (256) queued for release + 200 free
    assert_eq!(p.stats().eviction_units, 1);
    assert_eq!(p.stats().cache_blocks, 4, "the other prefix stays cached");
}

/// A commit outside the pool (a live ring) asks for `bytes` more than is free: the same trim
/// evicts only until that is free or on its way, and reports whether it did.
#[test]
fn reclaim_above_floor_evicts_only_for_the_requested_bytes() {
    let ops = Arc::new(MockVmm::default());
    let mut p = pool_with_cap(ops.clone(), 1 << 20);
    p.enable_deferred_reclaim();
    let a = prompt(17);
    let c: Vec<u32> = a.iter().map(|t| t + 1).collect();
    for (seq, pr) in [(0, &a), (1, &c)] {
        p.try_attach(seq, pr).unwrap();
        p.ensure_rows(seq, 17).unwrap();
        p.publish(seq, pr, 48, |_| Ok(())).unwrap();
        p.begin_seq(seq);
    }
    p.sync_reclaim();
    assert!(
        !p.reclaim_above_floor(256),
        "no pressure floor: nothing to do"
    );
    *ops.free_bytes.lock().unwrap() = Some(400);
    p.enable_pressure_eviction(300);
    assert!(p.reclaim_above_floor(100), "one prefix (256 B) queued");
    assert_eq!(p.stats().eviction_units, 1);
    assert_eq!(p.stats().cache_blocks, 4, "the other prefix stays cached");
    // Each call asks beyond what is free now; the caller re-reads free memory in between.
    assert!(p.reclaim_above_floor(100));
    assert_eq!(p.stats().cache_blocks, 0);
    assert!(!p.reclaim_above_floor(100), "nothing left to give");
}

#[test]
fn from_config_uniform_layers_fallback() {
    // No layer_types (Qwen/Llama-family config): every layer is full
    // attention, window 0. With layer_types (Gemma), sliding_window is
    // still required.
    let dir = std::env::temp_dir().join(format!("plow-vmm-cfg-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        br#"{"num_hidden_layers": 3, "num_key_value_heads": 8, "head_dim": 128}"#,
    )
    .unwrap();
    let g = VmmGeometry::from_config(&dir, 4096, 2).expect("uniform fallback");
    assert_eq!(g.full_layers, vec![0, 1, 2]);
    assert!(g.slide_layers.is_empty());
    assert_eq!(g.window, 0);
    assert_eq!((g.kvh_full, g.hd_full), (8, 128));

    // Gemma-style still needs sliding_window.
    std::fs::write(
        dir.join("config.json"),
        br#"{"layer_types": ["full_attention", "sliding_attention"],
             "num_key_value_heads": 4, "head_dim": 256}"#,
    )
    .unwrap();
    assert!(
        VmmGeometry::from_config(&dir, 4096, 2).is_none(),
        "sliding layers without sliding_window must refuse"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn from_config_muse_spark_text_config() {
    // Muse Spark: full (NoPE) attention every 4th layer from the last, 2048-window
    // sliding elsewhere, one GQA shape for both families.
    let dir = std::env::temp_dir().join(format!("plow-vmm-muse-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let layer_types: Vec<_> = (0..62u32)
        .map(|l| {
            if (61 - l).is_multiple_of(4) {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    let cfg = serde_json::json!({
        "model_type": "muse_spark",
        "text_config": {
            "model_type": "muse_spark_text", "num_hidden_layers": 62,
            "num_key_value_heads": 16, "head_dim": 64, "sliding_window": 2048,
            "layer_types": layer_types
        }
    });
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    let g = VmmGeometry::from_config(&dir, 4096, 2).expect("muse_spark geometry");
    assert_eq!(g.full_layers, (1..62).step_by(4).collect::<Vec<u32>>());
    assert_eq!(g.slide_layers.len(), 46);
    assert_eq!(g.window, 2048);
    assert_eq!((g.kvh_full, g.hd_full), (16, 64));
    assert_eq!((g.kvh_slide, g.hd_slide), (16, 64));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn frontier_growth_maps_whole_blocks() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    p.ensure_rows(0, 20).unwrap(); // ceil(20/8) = 3 blocks × 2 tracks
    assert_eq!(p.mapped_rows(0), 24);
    assert_eq!(ops.creates.load(Ordering::SeqCst), 6);
    assert_eq!(p.stats().blocks_live, 6);
    // Idempotent below the frontier.
    p.ensure_rows(0, 10).unwrap();
    assert_eq!(ops.creates.load(Ordering::SeqCst), 6);
}

#[test]
fn stale_premap_hint_cannot_recreate_a_released_window() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    p.ensure_rows(0, 20).unwrap();
    let generation = p.shared.generation[0].load(Ordering::Acquire);
    p.begin_seq(0);
    assert_eq!(p.mapped_rows(0), 0);
    assert_eq!(p.stats().blocks_live, 0);
    ensure_rows(&p.shared, 0, 32, Some(generation)).unwrap();
    assert_eq!(p.mapped_rows(0), 0);
    assert_eq!(p.stats().blocks_live, 0);
    p.ensure_rows(0, 1).unwrap();
    ensure_rows(&p.shared, 0, 32, Some(generation)).unwrap();
    assert_eq!(p.mapped_rows(0), 8);
    let generation = p.shared.generation[0].load(Ordering::Acquire);
    ensure_rows(&p.shared, 0, 16, Some(generation)).unwrap();
    assert_eq!(p.mapped_rows(0), 16);
}

#[test]
fn incomplete_mapping_column_can_be_retried_without_remapping_live_heads() {
    let ops = Arc::new(MockVmm::default());
    let p = uniform_pool(ops.clone());
    ops.fail_maps.store(2, Ordering::SeqCst);
    assert!(p.ensure_rows(0, 1).is_err());
    assert_eq!(p.mapped_rows(0), 0);
    assert_eq!(p.stats().blocks_live, 1);
    p.ensure_rows(0, 1).unwrap();
    assert_eq!(p.mapped_rows(0), 8);
    assert_eq!(p.stats().blocks_live, 4);
    assert_eq!(ops.maps.load(Ordering::SeqCst), 4);
    p.begin_seq(0);
    assert_eq!(p.stats().blocks_live, 0);
    assert_eq!(
        ops.maps.load(Ordering::SeqCst),
        ops.unmaps.load(Ordering::SeqCst)
    );
}

#[test]
fn ensure_rows_unwinds_map_and_access_failures() {
    for fail_access in [false, true] {
        let ops = Arc::new(MockVmm::default());
        let p = uniform_pool(ops.clone());
        if fail_access {
            ops.fail_access.store(1, Ordering::SeqCst);
        } else {
            ops.fail_maps.store(1, Ordering::SeqCst);
        }

        assert!(p.ensure_rows(0, 1).is_err());
        assert_eq!(p.mapped_rows(0), 0);
        assert_eq!(p.stats().blocks_live, 0);
        assert_eq!(
            ops.maps.load(Ordering::SeqCst),
            ops.unmaps.load(Ordering::SeqCst),
            "every successful mapping must be unwound"
        );
        assert_eq!(
            ops.creates.load(Ordering::SeqCst),
            ops.releases.load(Ordering::SeqCst),
            "every created block must be released"
        );
    }
}

/// The engine's map-ahead is `ensure_rows(end + 1)` between a chunk's enqueue and drain,
/// where `end` is the chunk's last written row. On a block boundary that maps one block per
/// track — the block the following decode's `ensure_rows(frontier + 1)` would map — and the
/// decode then makes no driver call. `uniform_pool`: 4 tracks (2 layers x K/V), block_rows 8,
/// max_ctx 32.
#[test]
fn map_ahead_at_a_block_boundary_maps_the_next_block_once() {
    let ops = Arc::new(MockVmm::default());
    let p = uniform_pool(ops.clone());
    p.ensure_rows(0, 8).unwrap(); // the chunk: rows [0, 8)
    assert_eq!(ops.creates.load(Ordering::SeqCst), 4);
    assert_eq!(p.mapped_rows(0), 8);

    p.ensure_rows(0, 9).unwrap(); // map-ahead under the drain
    assert_eq!(ops.creates.load(Ordering::SeqCst), 8);
    assert_eq!(ops.maps.load(Ordering::SeqCst), 8);
    assert_eq!(p.mapped_rows(0), 16);
    assert_eq!(
        p.stats().blocks_live,
        8,
        "exactly one block per track ahead of the chunk"
    );

    // The same tick's decode, then the next chunk's prefill_prepare: both free.
    p.ensure_rows(0, 9).unwrap();
    p.ensure_rows(0, 16).unwrap();
    assert_eq!(ops.creates.load(Ordering::SeqCst), 8);
    assert_eq!(ops.maps.load(Ordering::SeqCst), 8);
}

#[test]
fn map_ahead_mid_block_and_at_max_ctx_maps_nothing() {
    let ops = Arc::new(MockVmm::default());
    let p = uniform_pool(ops.clone());
    p.ensure_rows(0, 5).unwrap();
    p.ensure_rows(0, 6).unwrap();
    assert_eq!(ops.creates.load(Ordering::SeqCst), 4);
    assert_eq!(p.mapped_rows(0), 8);

    p.ensure_rows(0, 32).unwrap();
    assert_eq!(ops.creates.load(Ordering::SeqCst), 16);
    p.ensure_rows(0, 33).unwrap(); // clamped: nothing past the reservation
    assert_eq!(ops.creates.load(Ordering::SeqCst), 16);
    assert_eq!(ops.maps.load(Ordering::SeqCst), 16);
    assert_eq!(p.mapped_rows(0), 32);
}

/// `--amd-kv-map-next-chunk`: under chunk [0, 16)'s drain the engine ensures the next
/// chunk's rows [16, 32) rather than only row 16. That is exactly the set the next chunk's
/// `prefill_prepare` and the same tick's decode would map, so both become frontier reads,
/// no block is created that the one-row map-ahead run does not also create, and the slot
/// never holds more than its plan covers. `uniform_pool`: 4 tracks, block_rows 8, max_ctx 32.
#[test]
fn map_ahead_of_the_next_chunk_moves_its_maps_without_adding_any() {
    // (prepare, map-ahead, decode) ensure_rows targets per chunk, as the engine issues them.
    let run = |next_chunk: bool| {
        let ops = Arc::new(MockVmm::default());
        let p = uniform_pool(ops.clone());
        let mut prepare_maps = Vec::new();
        for (c0, next_end) in [(0u32, Some(32u32)), (16, None)] {
            let end = c0 + 16;
            let before = ops.maps.load(Ordering::SeqCst);
            p.ensure_rows(0, end).unwrap();
            prepare_maps.push(ops.maps.load(Ordering::SeqCst) - before);
            let ahead = (end + 1).max(next_end.filter(|_| next_chunk).unwrap_or(0));
            p.ensure_rows(0, ahead).unwrap();
            assert!(p.mapped_rows(0) <= 32, "never past the plan's last row");
            let before = ops.maps.load(Ordering::SeqCst);
            p.ensure_rows(0, end + 1).unwrap();
            assert_eq!(
                ops.maps.load(Ordering::SeqCst),
                before,
                "the decode maps nothing"
            );
        }
        (
            prepare_maps,
            ops.creates.load(Ordering::SeqCst),
            p.stats().blocks_live,
        )
    };
    let (control, control_creates, control_live) = run(false);
    let (ahead, ahead_creates, ahead_live) = run(true);
    assert_eq!(
        control,
        vec![8, 4],
        "the second chunk's prepare maps its second block"
    );
    assert_eq!(
        ahead,
        vec![8, 0],
        "with the next chunk mapped ahead it maps nothing"
    );
    assert_eq!((ahead_creates, ahead_live), (control_creates, control_live));
}

/// A refused map-ahead leaves the slot at its budget (no block beyond the frontier held)
/// and the decode's backstop `ensure_rows` completes the block without over-mapping.
#[test]
fn refused_map_ahead_holds_the_budget_and_the_decode_finishes_it() {
    let ops = Arc::new(MockVmm::default());
    let mut p = uniform_pool(ops.clone());
    p.enable_block_recycling(64 * 8);
    p.ensure_rows(0, 8).unwrap();
    ops.fail_creates.store(1, Ordering::SeqCst);
    assert!(p.ensure_rows(0, 9).is_err());
    assert_eq!(p.mapped_rows(0), 8);
    assert_eq!(p.stats().blocks_live, 4);
    assert_eq!(
        ops.creates.load(Ordering::SeqCst) - ops.releases.load(Ordering::SeqCst),
        4,
        "no physical block is held beyond the chunk's rows"
    );

    p.ensure_rows(0, 9).unwrap();
    assert_eq!(p.mapped_rows(0), 16);
    assert_eq!(p.stats().blocks_live, 8);
    assert_eq!(ops.creates.load(Ordering::SeqCst), 8);

    // A retired slot's blocks recycle into the next slot's map-ahead: no driver create.
    p.begin_seq(0);
    assert_eq!(p.stats().blocks_pooled, 8);
    p.ensure_rows(1, 8).unwrap();
    p.ensure_rows(1, 9).unwrap();
    assert_eq!(ops.creates.load(Ordering::SeqCst), 8);
    assert_eq!(p.stats().blocks_reused, 8);
    assert_eq!(p.stats().blocks_pooled, 0);
}

#[test]
fn attach_shares_blocks_without_new_creates() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    let pr = prompt(17); // 2 whole blocks + 1-token tail

    // Owner: no cache yet, prefills privately, publishes 2 blocks.
    assert!(p.try_attach(0, &pr).unwrap().is_none());
    p.ensure_rows(0, 17).unwrap(); // 3 blocks × 2 tracks = 6 creates
    p.publish(0, &pr, 128, |_va| Ok(())).unwrap();
    assert_eq!(ops.creates.load(Ordering::SeqCst), 6);
    assert_eq!(p.stats().cache_blocks, 4); // 2 blocks × 2 tracks

    // Borrower: identical prompt attaches the 2 published blocks —
    // zero new physical blocks for the shared span (the dedup). The
    // engine pre-maps row 0 at begin_slot (idle-row garbage writes);
    // attach must displace that private block, not double-map over it.
    p.ensure_rows(1, 1).unwrap();
    let created_before = ops.creates.load(Ordering::SeqCst);
    let a = p.try_attach(1, &pr).unwrap().expect("published boundary");
    assert_eq!(
        ops.releases.load(Ordering::SeqCst),
        2,
        "attach must release the displaced row-0 private blocks"
    );
    assert_eq!(a.rows, 16);
    assert_eq!(p.mapped_rows(1), 16);
    assert_eq!(ops.creates.load(Ordering::SeqCst), created_before);
    assert_eq!(p.stats().blocks_shared_mapped, 4);
    // The borrower's tail block is private again.
    p.ensure_rows(1, 17).unwrap();
    assert_eq!(ops.creates.load(Ordering::SeqCst), created_before + 2);
}

#[test]
fn divergent_prompt_attaches_shared_prefix_only() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    let a = prompt(25); // 3 whole blocks
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 25).unwrap();
    p.publish(0, &a, 64, |_| Ok(())).unwrap();

    // Same first 2 blocks, divergent third → published boundary exists
    // only at 3 (the full publish), so LCP 2 has no snapshot → miss.
    let mut b = a.clone();
    b[20] ^= 1;
    assert!(p.try_attach(1, &b).unwrap().is_none());
    // Exact-prefix extension DOES attach at the published boundary.
    p.begin_seq(1);
    let mut c = a.clone();
    c.push(999);
    let at = p.try_attach(1, &c).unwrap().expect("boundary at 3 blocks");
    assert_eq!(at.rows, 24);
}

#[test]
fn release_then_oom_evicts_cache_and_reuses_hbm() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    let pr = prompt(16); // exactly 2 blocks; attach limit keeps 1 shareable
    p.try_attach(0, &pr).unwrap();
    p.ensure_rows(0, 16).unwrap();
    p.publish(0, &pr, 32, |_| Ok(())).unwrap();
    // Owner sequence ends: windows unmapped, cache keeps the blocks.
    p.begin_seq(0);
    assert_eq!(
        ops.releases.load(Ordering::SeqCst),
        0,
        "cache must pin blocks"
    );
    assert_eq!(p.stats().blocks_live, 4);

    // Driver OOM on the next create → LRU eviction frees the cached unit (the boundary
    // and the blocks only it kept attachable), then the create succeeds.
    ops.fail_creates.store(1, Ordering::SeqCst);
    p.ensure_rows(1, 8).unwrap();
    assert!(
        ops.releases.load(Ordering::SeqCst) > 0,
        "eviction must free"
    );
    assert!(p.stats().nodes_evicted > 0);
    assert_eq!(p.mapped_rows(1), 8);
}

/// The scale/KV desync hazard: a snapshot evicted while its whole blocks survive must
/// never be silently replaced by a later, unrelated publish's own (possibly
/// differently-valued) snapshot at the same node identity — that would pair the OLD
/// blocks with a NEW snapshot's per-row scales/tail, computed by a DIFFERENT prefill run.
#[test]
fn publish_declines_to_replace_a_snapshot_whose_blocks_it_did_not_attach_to() {
    let ops = Arc::new(MockVmm::default());
    let mut p = pool(ops.clone());
    p.enable_strict_publish();
    let a = prompt(17);
    // seq 0: cold miss, publish -> 2 whole blocks (block_rows=8) plus a boundary snapshot.
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &a, 192, |_| Ok(())).unwrap();
    assert!(
        ops.allocs.load(Ordering::SeqCst) > 0,
        "the first publish must allocate a snapshot"
    );

    // Surgically evict just the snapshot, leaving the (still node_blocks-referenced)
    // whole blocks in place -- simulating exactly what `evict_one`'s snapshot-only
    // fallback can do under pressure, without engineering the full eviction-order dance.
    {
        let mut inner = p.shared.inner.lock();
        let node = inner
            .published
            .keys()
            .next()
            .copied()
            .expect("a snapshot was published");
        remove_snapshot(&p.shared, &mut inner, node, 0);
        assert!(inner.published.get(&node).is_none_or(|v| v.is_empty()));
        assert!(!inner.node_blocks.is_empty(), "blocks must still be cached");
    }

    // A fresh sequence on the same content now misses -- blocks exist but no snapshot
    // survives at any depth. That is today's accepted, separate behaviour (stranded
    // blocks), not the bug this test targets.
    assert!(p.try_attach(1, &a).unwrap().is_none());
    p.ensure_rows(1, 17).unwrap();

    // seq 1 re-prefills independently (it missed) and republishes the identical content.
    // Before the fix this would happily create a new snapshot at the SAME node identity
    // sourced from seq 1's own live window; the fix must decline before ever touching the
    // `fill` closure (a device copy), not merely discard its result afterward.
    let allocs_before = ops.allocs.load(Ordering::SeqCst);
    p.publish(1, &a, 192, |_| {
        panic!("must not fill a snapshot for this hazard")
    })
    .unwrap();
    assert_eq!(
        ops.allocs.load(Ordering::SeqCst),
        allocs_before,
        "declined: no new snapshot allocated over blocks this sequence did not itself attach to"
    );
}

/// The recovery path `SharedPrefix::publish_rows` uses: resolving the hazard before
/// republishing evicts the orphaned blocks, so THIS SAME publish (not some later one)
/// creates a fresh, consistent snapshot immediately — a busy prefix must not stay
/// uncacheable forever just because ordinary LRU pressure never reaches an orphaned path
/// that other, unrelated paths keep the tree warm around. A third sequence then attaches
/// successfully on the very first try: at most one miss (seq 1's) after the eviction.
#[test]
fn resolve_prefix_hazard_lets_a_republish_succeed_immediately() {
    let ops = Arc::new(MockVmm::default());
    let mut p = pool(ops.clone());
    p.enable_strict_publish();
    let a = prompt(17);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &a, 192, |_| Ok(())).unwrap();
    // Release seq 0's own hold (as a real request completing / its slot recycling would):
    // the orphaned blocks must be UNREFERENCED for eviction to be safe at all.
    p.release_prefix(0);

    {
        let mut inner = p.shared.inner.lock();
        let node = inner
            .published
            .keys()
            .next()
            .copied()
            .expect("a snapshot was published");
        remove_snapshot(&p.shared, &mut inner, node, 0);
    }
    assert!(
        p.try_attach(1, &a).unwrap().is_none(),
        "blocks survive but no snapshot: today's accepted miss"
    );
    p.ensure_rows(1, 17).unwrap();

    assert!(
        p.resolve_prefix_hazard(1, &a, 16),
        "nothing else references the orphaned blocks: eviction must fully succeed"
    );

    let mut filled = false;
    p.publish(1, &a, 192, |_| {
        filled = true;
        Ok(())
    })
    .unwrap();
    assert!(
        filled,
        "hazard resolved: this publish must create a fresh snapshot from seq 1's own prefill"
    );

    // `pool`'s test geometry has `batch: 2` (only slots 0/1 exist); slot 0 is free again
    // (its hold was released above), so reuse it for the third, independent attacher.
    let attach = p.try_attach(0, &a).unwrap();
    assert!(attach.is_some(), "a third sequence attaches on the first try: blocks and snapshot are both from seq 1's prefill now");
}

#[test]
fn cache_budget_includes_boundary_snapshots() {
    let ops = Arc::new(MockVmm::default());
    let p = pool_with_cap(ops.clone(), 512);
    let a = prompt(17);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &a, 192, |_| Ok(())).unwrap();
    p.begin_seq(0);
    assert_eq!(p.stats().cache_bytes, 448);

    let mut b = a.clone();
    b[0] ^= 1;
    p.try_attach(1, &b).unwrap();
    p.ensure_rows(1, 17).unwrap();
    p.publish(1, &b, 192, |_| Ok(())).unwrap();
    let stats = p.stats();
    assert!(stats.cache_bytes <= 512);
    assert_eq!(stats.snapshot_bytes, 192);
    assert_eq!(ops.frees.load(Ordering::SeqCst), 1);
    assert!(p.try_attach(0, &a).unwrap().is_none());
}

#[test]
fn cache_budget_trims_after_active_radix_leases_release() {
    let ops = Arc::new(MockVmm::default());
    let p = pool_with_cap(ops.clone(), 448);
    let a = prompt(17);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &a, 192, |_| Ok(())).unwrap();
    p.try_attach(1, &a).unwrap().expect("shared prefix");
    p.ensure_rows(0, 25).unwrap();
    p.publish(0, &prompt(25), 64, |_| Ok(())).unwrap();
    // Over the cap while seq 1's attach holds the 16-row boundary its continuation supersedes.
    assert_eq!(p.stats().cache_bytes, 640);
    assert_eq!(p.stats().snapshot_bytes, 256);
    assert_eq!(ops.frees.load(Ordering::SeqCst), 0);

    p.finish_attach(1);
    assert_eq!(p.stats().cache_bytes, 448);
    assert_eq!(p.stats().snapshot_bytes, 64);
    p.begin_seq(0);
    assert!(p.stats().cache_bytes <= 448);
    assert_eq!(ops.frees.load(Ordering::SeqCst), 1);
}

/// The direct proof for the eviction-policy ask: a cache soft cap that would ordinarily
/// trim a fresh publish is not consulted at all once pressure mode is on and the device
/// reports ample free memory — the entry is KEPT, not dropped at a fixed byte count.
#[test]
fn pressure_eviction_keeps_entries_the_static_cap_would_have_trimmed() {
    let ops = Arc::new(MockVmm::default());
    let mut p = pool_with_cap(ops.clone(), 64); // one block's worth: trips on the first publish
    p.enable_pressure_eviction(500);
    *ops.free_bytes.lock().unwrap() = Some(1 << 30); // far above the floor: no real pressure
    let a = prompt(17);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &a, 192, |_| Ok(())).unwrap();
    p.begin_seq(0);
    assert_eq!(
        p.stats().cache_bytes,
        448,
        "cache_cap=64 must not fire while pressure mode reports ample free memory"
    );
    assert_eq!(ops.frees.load(Ordering::SeqCst), 0);
}

/// The other half: pressure mode evicts even when the static cap is nowhere close,
/// because it is real free memory — not `cache_bytes` — that trim_cache now watches.
#[test]
fn pressure_eviction_evicts_below_the_static_cap_when_memory_is_short() {
    let ops = Arc::new(MockVmm::default());
    let mut p = pool_with_cap(ops.clone(), 1 << 20); // cap alone would never trip here
    p.enable_pressure_eviction(500);
    *ops.free_bytes.lock().unwrap() = Some(100); // already short of the 500-byte floor
    let a = prompt(17);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &a, 192, |_| Ok(())).unwrap();
    p.begin_seq(0);
    assert_eq!(
        p.stats().cache_bytes,
        0,
        "a scarce-memory report must evict although cache_cap was nowhere near its limit"
    );
    assert_eq!(ops.frees.load(Ordering::SeqCst), 1);
}

#[test]
fn vmm_device_pressure_is_churn_aware_without_block_store() {
    let t0 = std::time::Instant::now();

    // 1. Unconstrained pool (no cap, no pressure floor, no block_store) reports 0.0.
    let ops_free = Arc::new(MockVmm::default());
    let p_free = pool(ops_free);
    let probe_free = p_free.prefix_probe().expect("prefix probe");
    let a = prompt(17);
    p_free.try_attach(0, &a).unwrap();
    p_free.ensure_rows(0, 17).unwrap();
    p_free.publish(0, &a, 192, |_| Ok(())).unwrap();
    p_free.begin_seq(0);
    assert_eq!(probe_free.device_pressure_at(t0), 0.0);

    // 2. Static cache_cap (AMD SharedPrefix path without block_store): warm full cache stays at
    // WARM_QUIESCENT_CAP (0.60) until evictions occur, rises sharply under churn, then decays.
    let ops = Arc::new(MockVmm::default());
    let p = pool_with_cap(ops.clone(), 448);
    let probe = p.prefix_probe().expect("prefix probe");
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &a, 192, |_| Ok(())).unwrap();
    p.begin_seq(0);
    assert_eq!(p.stats().cache_bytes, 448);

    let p_quiet = probe.device_pressure_at(t0);
    assert!(
        (p_quiet - 0.60).abs() < 1e-6,
        "full quiescent VmmKv cache should cap at 0.60, got {p_quiet}"
    );

    // Publish a second distinct prompt to trigger eviction churn under the 448-byte cap.
    let b: Vec<u32> = (500..517).collect();
    p.try_attach(0, &b).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &b, 192, |_| Ok(())).unwrap();
    p.begin_seq(0);
    assert!(p.stats().nodes_evicted + p.stats().snapshots_evicted > 0);
    assert_eq!(p.stats().cache_bytes, 448);

    let p_churn = probe.device_pressure_at(t0 + std::time::Duration::from_millis(100));
    assert!(
        p_churn > 0.85,
        "active VmmKv eviction churn must push pressure above 0.85, got {p_churn}"
    );

    let mut p_cool = p_churn;
    for sec in 1..=12 {
        p_cool = probe.device_pressure_at(t0 + std::time::Duration::from_secs(sec));
    }
    assert!(
        p_cool <= 0.62,
        "quiescent VmmKv cache must decay back toward 0.60, got {p_cool}"
    );

    // 3. Pressure-eviction mode uses free_bytes headroom over cache_min_free.
    let ops_p = Arc::new(MockVmm::default());
    let mut p_min = pool_with_cap(ops_p.clone(), 1 << 20);
    p_min.enable_pressure_eviction(500);
    *ops_p.free_bytes.lock().unwrap() = Some(948); // 448 headroom above floor
    p_min.try_attach(0, &a).unwrap();
    p_min.ensure_rows(0, 17).unwrap();
    p_min.publish(0, &a, 192, |_| Ok(())).unwrap();
    p_min.begin_seq(0);
    let probe_p = p_min.prefix_probe().expect("prefix probe");
    let p_half = probe_p.device_pressure_at(t0);
    assert!(
        (p_half - 0.5).abs() < 1e-6,
        "448 used / (448 used + 448 headroom) should be 0.5, got {p_half}"
    );

    // 4. Stale sampling (>10s unpolled gap) resets historical churn instead of attributing old
    // evictions to a new burst, and empty cache still advances baseline counters.
    let mut cp = crate::memory::ChurnPressure::default();
    assert_eq!(cp.evaluate(t0, 0.0, 0, false), 0.0);
    // Empty cache advances baseline past 100 historical evictions.
    assert_eq!(
        cp.evaluate(t0 + std::time::Duration::from_secs(1), 0.0, 100, false),
        0.0
    );
    // After a 30s unpolled gap with 50 historical evictions, a fresh burst starts quiescent (0.60).
    let stale_p = cp.evaluate(t0 + std::time::Duration::from_secs(31), 0.95, 150, false);
    assert!(
        (stale_p - 0.60).abs() < 1e-6,
        "stale >10s gap must re-baseline instead of attributing old churn, got {stale_p}"
    );
}

#[test]
fn vmm_device_pressure_aggregates_sibling_groups_and_forwards_clock() {
    let t0 = std::time::Instant::now();
    // Two VMM groups (e.g. AMD SharedPrefix krot + ckv) sharing device headroom once.
    let ops = Arc::new(MockVmm::default());
    let mut g0 = pool_with_cap(ops.clone(), 1 << 20);
    let mut g1 = pool_with_cap(ops.clone(), 1 << 20);
    g0.enable_pressure_eviction(500);
    g1.enable_pressure_eviction(500);
    // 448 bytes in g0 + 448 bytes in g1 = 896 used; 448 headroom above floor => 896 / (896 + 448) = 2/3.
    *ops.free_bytes.lock().unwrap() = Some(948);
    let a = prompt(17);
    for g in [&g0, &g1] {
        g.try_attach(0, &a).unwrap();
        g.ensure_rows(0, 17).unwrap();
        g.publish(0, &a, 192, |_| Ok(())).unwrap();
        g.begin_seq(0);
    }
    let combined = g0
        .prefix_probe()
        .unwrap()
        .with_siblings([g1.prefix_probe().unwrap()]);
    let p_quiet = combined.device_pressure_at(t0);
    // Quiescent occupancy is 2/3 (~0.667), capped at 0.60 until churn occurs.
    assert!(
        (p_quiet - 0.60).abs() < 1e-6,
        "quiescent aggregated pressure should cap at 0.60, got {p_quiet}"
    );
    // Trigger eviction churn ONLY in sibling group g1 (group 0 untouched): combined pressure rises!
    g1.reclaim_one();
    // Re-publish in g1 so occupancy stays 2/3 while g1 has eviction churn.
    let b: Vec<u32> = (500..517).collect();
    g1.try_attach(0, &b).unwrap();
    g1.ensure_rows(0, 17).unwrap();
    g1.publish(0, &b, 192, |_| Ok(())).unwrap();
    g1.begin_seq(0);
    let p_sib_churn = combined.device_pressure_at(t0 + std::time::Duration::from_millis(100));
    assert!(
        p_sib_churn > 0.64,
        "sibling group eviction churn must lift aggregated pressure toward 2/3, got {p_sib_churn}"
    );

    // P3: CUDA block_store path forwards synthetic `now` through `SnapBlocks::device_pressure_at`.
    struct ClockBlocks {
        origin: std::time::Instant,
    }
    impl SnapBlocks for ClockBlocks {
        fn release(&self, _handle: u64) {}
        fn spill(&self, _handle: u64) -> crate::memory::kv_store::SpillOutcome {
            crate::memory::kv_store::SpillOutcome::Busy
        }
        fn restore(&self, _handle: u64) -> Result<bool> {
            Ok(true)
        }
        fn reap(&self) {}
        fn pending_spill_bytes(&self) -> u64 {
            0
        }
        fn shrink(&self, _bytes: u64) -> u64 {
            0
        }
        fn device_pressure_at(&self, now: std::time::Instant) -> f64 {
            (now.saturating_duration_since(self.origin).as_secs_f64() / 10.0).clamp(0.0, 1.0)
        }
    }
    let ops_bs = Arc::new(MockVmm::default());
    let p_bs = pool(ops_bs);
    p_bs.enable_block_store(Arc::new(ClockBlocks { origin: t0 }), true);
    let probe_bs = p_bs.prefix_probe().unwrap();
    assert!(
        (probe_bs.device_pressure_at(t0 + std::time::Duration::from_secs(7)) - 0.7).abs() < 1e-6
    );
}

/// A graph instantiation that ran out of memory gets the cache back: `relieve` evicts while
/// the device is short of floor + request, and reports when there was nothing to free.
#[test]
fn relieve_evicts_the_cache_for_an_outside_allocation() {
    let ops = Arc::new(MockVmm::default());
    let mut p = pool_with_cap(ops.clone(), 1 << 20);
    p.enable_pressure_eviction(500);
    *ops.free_bytes.lock().unwrap() = Some(1 << 30);
    let a = prompt(17);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &a, 192, |_| Ok(())).unwrap();
    p.begin_seq(0);
    assert!(p.stats().cache_bytes > 0);
    assert!(!p.relieve(256), "ample free memory: nothing to evict");
    assert!(p.stats().cache_bytes > 0);
    *ops.free_bytes.lock().unwrap() = Some(600); // above the floor, short of floor + 256
    assert!(p.relieve(256));
    assert_eq!(p.stats().cache_bytes, 0);
    assert!(!p.relieve(256), "an empty cache cannot help");
}

/// A backend that cannot answer `free_bytes` (every real one, today) must not silently
/// disable eviction just because pressure mode was requested: `trim_cache` falls back to
/// `cache_cap`, unchanged from before this feature existed.
#[test]
fn pressure_eviction_without_backend_support_falls_back_to_the_static_cap() {
    let ops = Arc::new(MockVmm::default());
    let mut p = pool_with_cap(ops.clone(), 64);
    p.enable_pressure_eviction(500); // requested, but MockVmm::free_bytes defaults to None
    let a = prompt(17);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &a, 192, |_| Ok(())).unwrap();
    p.begin_seq(0);
    assert!(
        p.stats().cache_bytes <= 64,
        "no free_bytes support: must fall back to trimming by cache_cap"
    );
    assert_eq!(ops.frees.load(Ordering::SeqCst), 1);
}

/// `pool_with_cap` plus a host tier of `slots` slots of `slot_bytes`.
fn host_pool(ops: Arc<MockVmm>, cache_cap: u64, slots: u64, slot_bytes: u64) -> VmmKv {
    let mut p = pool_with_cap(ops, cache_cap);
    p.enable_host_tier(slots * slot_bytes, slot_bytes).unwrap();
    p
}

/// Publish a 17-token prompt (`tokens[0] = first`) at row 12: one shared block (128 B)
/// plus a 192-byte tailed snapshot filled with `byte`.
/// `PLOW_PFX_TRACE`: the hooks report attaches, publishes and each drop's mechanism and
/// memory trigger at the real sites (a chain publish retires its parent; the free-memory
/// floor evicts an LRU unit).
#[test]
fn pfx_trace_reports_attach_publish_and_drop_causes() {
    use crate::obs::pfx_trace::{capture, Event};
    let ops = Arc::new(MockVmm::default());
    let mut p = pool_with_cap(ops.clone(), 1 << 20);
    let a = prompt(17);
    let b = prompt(24);
    let ((), evs) = capture(|| {
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_at(0, &a, 12, 192, |_| Ok(())).unwrap();
        p.begin_seq(0);
        assert_eq!(p.try_attach(0, &b).unwrap().unwrap().rows, 12);
        p.ensure_rows(0, 24).unwrap();
        p.publish_at(0, &b, 20, 192, |_| Ok(())).unwrap();
    });
    let mut ids = Vec::new();
    let mut seen = Vec::new();
    for ev in &evs {
        match ev {
            Event::Attach(x) => seen.push(format!("attach {} {:?}", x.rows, x.snap.is_some())),
            Event::Publish { id, rows, .. } => {
                ids.push(*id);
                seen.push(format!("publish {rows}"));
            }
            Event::Drop {
                id,
                mechanism,
                trigger,
                ..
            } => seen.push(format!(
                "drop {} {mechanism:?} {trigger:?}",
                ids.iter().position(|i| i == id).unwrap()
            )),
            _ => {}
        }
    }
    assert_eq!(
        seen,
        [
            "attach 0 false",
            "publish 12",
            "attach 12 true",
            "publish 20",
            "drop 0 Retire None"
        ]
    );
    p.enable_pressure_eviction(500);
    *ops.free_bytes.lock().unwrap() = Some(100);
    let ((), evs) = capture(|| p.begin_seq(0));
    let drops: Vec<String> = evs
        .iter()
        .filter_map(|ev| match ev {
            Event::Drop {
                rows,
                mechanism,
                trigger,
                ..
            } => Some(format!("{rows} {mechanism:?} {trigger:?}")),
            _ => None,
        })
        .collect();
    assert_eq!(drops, ["20 Lru MinFree"]);
    let (_, evs) = capture(|| p.try_attach(1, &b).unwrap());
    let Some(Event::Attach(x)) = evs.first() else {
        panic!("no attach event");
    };
    assert_eq!((x.rows, x.gauges.free_bytes), (0, Some(100)));
}

fn publish_tailed(p: &VmmKv, ops: &MockVmm, seq: usize, first: u32, byte: u8) -> Vec<u32> {
    let mut tokens = prompt(17);
    tokens[0] = first;
    p.try_attach(seq, &tokens).unwrap();
    p.ensure_rows(seq, 17).unwrap();
    p.publish_at(seq, &tokens, 12, 192, |va| {
        ops.dev_write(va, &[byte; 192]);
        Ok(())
    })
    .unwrap();
    p.begin_seq(seq);
    tokens
}

/// Cap pressure spills the LRU snapshot to the host tier instead of freeing it: device
/// snapshot bytes drop, host bytes rise, the node and its blocks stay, and the boundary
/// still counts as cached.
#[test]
fn host_tier_spills_the_evicted_snapshot_instead_of_freeing_it() {
    let ops = Arc::new(MockVmm::default());
    let p = host_pool(ops.clone(), 448, 2, 192);
    let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    assert_eq!(p.stats().cache_bytes, 320);
    let b = publish_tailed(&p, &ops, 0, 20, 0xB2);
    // The trim queued a's spill and credited it; the next trim reaps the fence.
    assert_eq!(p.stats().snapshots_spilled, 1);
    p.begin_seq(1);
    let s = p.stats();
    assert_eq!(s.snapshots_evicted, 0);
    assert_eq!(s.host_snapshots, 1);
    assert_eq!(s.host_snapshot_bytes, 192);
    assert_eq!(s.snapshot_bytes, 192, "only b's snapshot is on the device");
    assert_eq!(
        s.cache_bytes, 448,
        "a's block stays: the node is still attachable"
    );
    assert_eq!(s.cache_blocks, 4);
    assert_eq!(s.host_capacity_bytes, 384);
    assert_eq!(
        ops.frees.load(Ordering::SeqCst),
        1,
        "a's device buffer freed after the fence"
    );
    assert_eq!(p.cached_rows(&a), 12);
    assert_eq!(p.cached_rows(&b), 12);
    policy::check_tree(&p.shared.inner.lock());
}

/// A cold device victim (a first-sighting prompt end nobody attached) never displaces a
/// used boundary from a full host tier: it is freed instead.
#[test]
fn cold_victim_does_not_displace_a_used_host_boundary() {
    let ops = Arc::new(MockVmm::default());
    let mut p = host_pool(ops.clone(), 576, 1, 192);
    p.enable_shared_publish();
    // 17-token prompts have no 32-token lead: every publish here is cold until attached.
    // The cap leaves room for c's blocks, which its request still maps after the trim.
    let used = |t: &[u32]| {
        assert_eq!(p.try_attach(1, t).unwrap().expect("published").rows, 12);
        p.finish_attach(1);
        p.begin_seq(1);
    };
    let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    used(&a);
    let b = publish_tailed(&p, &ops, 0, 20, 0xB2);
    used(&b);
    let s = p.stats();
    assert_eq!(s.host_snapshots, 1, "the tier is full");
    let held = (p.cached_rows(&a), p.cached_rows(&b));
    assert!(held.0 == 12 || held.1 == 12);
    let c = publish_tailed(&p, &ops, 0, 30, 0xC3);
    p.begin_seq(1);
    let t = p.stats();
    assert_eq!(t.host_snapshots, 1);
    assert_eq!(
        t.host_evictions, s.host_evictions,
        "no used boundary displaced"
    );
    assert!(t.spill_fallbacks > s.spill_fallbacks);
    assert_eq!((p.cached_rows(&a), p.cached_rows(&b)), held);
    assert!(p.cached_rows(&c) < 12, "the cold one was freed");
    policy::check_tree(&p.shared.inner.lock());
}

/// At a tight static cap a cold publish trims only itself: its blocks stay charged while its
/// request maps them, and the trim stops there instead of taking the used boundary.
#[test]
fn cold_publish_at_a_tight_cap_does_not_evict_a_used_boundary() {
    let ops = Arc::new(MockVmm::default());
    let mut p = pool_with_cap(ops.clone(), 320);
    p.enable_shared_publish();
    let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    assert_eq!(p.try_attach(1, &a).unwrap().expect("published").rows, 12);
    p.finish_attach(1);
    p.begin_seq(1);
    let c = publish_tailed(&p, &ops, 0, 30, 0xC3);
    p.begin_seq(1);
    assert_eq!(p.cached_rows(&a), 12, "the used boundary stays");
    assert!(p.cached_rows(&c) < 12, "the cold one went");
    assert!(
        p.stats().cache_bytes <= 320,
        "c's blocks went once released"
    );
    policy::check_tree(&p.shared.inner.lock());
}

/// A cold boundary resident in the host tier goes before a used device boundary is spilled.
#[test]
fn cold_host_boundary_goes_before_a_used_device_boundary_spills() {
    let ops = Arc::new(MockVmm::default());
    let mut p = host_pool(ops.clone(), 320, 2, 192);
    p.enable_shared_publish();
    let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    assert_eq!(p.try_attach(1, &a).unwrap().expect("published").rows, 12);
    p.finish_attach(1);
    p.begin_seq(1);
    let c = publish_tailed(&p, &ops, 0, 30, 0xC3);
    p.begin_seq(1);
    let s = p.stats();
    assert_eq!(p.cached_rows(&a), 12);
    assert_eq!(s.snapshot_bytes, 192, "a stays on the device");
    assert!(s.cache_bytes <= 320);
    assert!(p.cached_rows(&c) < 12 || s.host_snapshots == 1);
    policy::check_tree(&p.shared.inner.lock());
}

/// An attach to a host-resident boundary restores it to a fresh device buffer with the
/// published bytes, and the slot goes back to the tier.
#[test]
fn attach_restores_a_host_snapshot_byte_for_byte() {
    let ops = Arc::new(MockVmm::default());
    let p = host_pool(ops.clone(), 448, 2, 192);
    let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
    p.begin_seq(1);
    assert_eq!(p.stats().host_snapshots, 1);
    let hit = p.try_attach(1, &a).unwrap().unwrap();
    assert_eq!(hit.rows, 12);
    assert_eq!(hit.snap_bytes, 192);
    assert_eq!(ops.dev_read(hit.snap_va), vec![0xA1; 192]);
    let s = p.stats();
    assert_eq!(s.snapshots_restored, 1);
    assert_eq!(s.host_snapshots, 0);
    assert_eq!(s.host_snapshot_bytes, 0);
    assert_eq!(s.snapshot_bytes, 384);
    assert_eq!(s.attach_hits, 1);
    assert_eq!(s.attach_prompt_end, 1);
    p.finish_attach(1);
    p.begin_seq(1);
    // Over the cap again: b (not the just-reused a) spills into the freed slot.
    let s = p.stats();
    assert_eq!(s.snapshots_spilled, 2);
    assert_eq!(s.host_snapshots, 1);
    assert_eq!(s.spill_fallbacks, 0);
    assert_eq!(ops.dev_read(hit.snap_va), vec![0xA1; 192]);
}

/// A full host tier evicts its least recently used snapshot entirely (slot, node, dead
/// blocks) before the next spill takes the slot; it never piles up beyond the cap.
#[test]
fn full_host_tier_evicts_its_lru_snapshot_before_spilling_more() {
    let ops = Arc::new(MockVmm::default());
    let p = host_pool(ops.clone(), 448, 1, 192);
    let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    let b = publish_tailed(&p, &ops, 0, 20, 0xB2);
    p.begin_seq(1);
    assert_eq!(p.stats().host_snapshots, 1, "a holds the single slot");
    assert_eq!(p.try_attach(1, &b).unwrap().unwrap().rows, 12);
    p.finish_attach(1);
    p.begin_seq(1);
    let c = publish_tailed(&p, &ops, 0, 30, 0xC3);
    p.begin_seq(1);
    let s = p.stats();
    assert_eq!(s.host_evictions, 1, "a left the tier");
    assert_eq!(s.snapshots_spilled, 2, "b took its slot");
    assert_eq!(s.host_snapshots, 1);
    assert_eq!(s.snapshot_bytes, 192, "c is the only device snapshot");
    assert_eq!(s.cache_bytes, 448, "a's block went with it");
    assert_eq!(p.cached_rows(&a), 0);
    assert_eq!(p.cached_rows(&b), 12);
    assert_eq!(p.cached_rows(&c), 12);
    policy::check_tree(&p.shared.inner.lock());
}

/// A snapshot a request is restoring from (`users > 0`) is never spilled: its device
/// buffer is being read. The just-published one goes instead (no MRU exemption).
#[test]
fn an_attached_snapshot_is_never_spilled() {
    let ops = Arc::new(MockVmm::default());
    let p = host_pool(ops.clone(), 448, 4, 192);
    let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    let hit = p.try_attach(1, &a).unwrap().unwrap();
    let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
    p.release_prefix(0);
    let s = p.stats();
    assert_eq!(s.snapshots_spilled, 1);
    assert_eq!(s.host_snapshots, 1, "b spilled, not a");
    assert_eq!(s.snapshot_bytes, 192);
    assert_eq!(ops.dev_read(hit.snap_va), vec![0xA1; 192]);
    p.finish_attach(1);
    assert_eq!(p.try_attach(0, &a).unwrap().unwrap().snap_va, hit.snap_va);
    assert_eq!(p.stats().snapshots_restored, 0);
}

/// A host-resident boundary retires like a device one when its continuations drop to
/// one (the lazy single-child rule): the slot is reusable. Two continuations are published
/// while the boundary is held (a parallel pair), so it is a branch point first.
#[test]
fn retired_parent_frees_its_host_slot() {
    let ops = Arc::new(MockVmm::default());
    let p = host_pool(ops.clone(), 0, 1, 192);
    let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    let _hold = p.try_attach(1, &a).unwrap().unwrap();
    let mut c = prompt(24);
    c[0] = 10;
    p.try_attach(0, &c).unwrap().unwrap();
    p.ensure_rows(0, 24).unwrap();
    p.publish_at(0, &c, 20, 192, |_| Ok(())).unwrap();
    let mut d = c.clone();
    d[18] ^= 1;
    p.ensure_rows(1, 24).unwrap();
    p.publish_at(1, &d, 20, 192, |_| Ok(())).unwrap();
    let s = p.stats();
    assert_eq!(s.snapshots_live, 3);
    assert_eq!(s.snapshots_retired, 0, "two continuations: a branch point");
    assert_eq!(s.snapshots_branch, 1);
    {
        let mut inner = p.shared.inner.lock();
        assert!(
            evict_one(&p.shared, &mut inner, false),
            "a (the LRU) spills"
        );
    }
    p.begin_seq(0);
    p.begin_seq(1);
    assert_eq!(p.stats().host_snapshots, 1);
    let c_id = {
        let inner = p.shared.inner.lock();
        inner
            .published
            .values()
            .flatten()
            .find(|snap| snap.rows == 20 && snap.tail == c[16..20])
            .map(|snap| snap.id)
            .unwrap()
    };
    {
        let mut inner = p.shared.inner.lock();
        policy::evict_unit(&p.shared, &mut inner, c_id);
    }
    let s = p.stats();
    assert_eq!(
        s.snapshots_retired, 1,
        "one continuation left: a retires from the host"
    );
    assert_eq!(s.host_snapshots, 0);
    assert_eq!(s.host_snapshot_bytes, 0);
    assert_eq!(s.host_evictions, 1);
    assert_eq!(p.cached_rows(&a), 0, "a is gone, d answers for it");
    assert_eq!(p.cached_rows(&d), 20);
    // The slot is reusable.
    let _e = publish_tailed(&p, &ops, 0, 30, 0xE5);
    {
        let mut inner = p.shared.inner.lock();
        assert!(evict_one(&p.shared, &mut inner, false));
    }
    p.begin_seq(0);
    assert_eq!(p.stats().host_snapshots, 1);
    assert_eq!(p.stats().spill_fallbacks, 0);
    policy::check_tree(&p.shared.inner.lock());
}

/// A snapshot larger than a slot is freed as before and counted as a fallback; a
/// backend without pinned memory cannot enable the tier at all.
#[test]
fn host_tier_falls_back_to_freeing_when_it_cannot_take_a_snapshot() {
    let ops = Arc::new(MockVmm::default());
    let p = host_pool(ops.clone(), 448, 4, 64);
    let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
    let s = p.stats();
    assert_eq!(s.spill_fallbacks, 1);
    assert_eq!(s.snapshots_spilled, 0);
    assert_eq!(s.snapshots_evicted, 1);
    assert_eq!(s.host_snapshots, 0);
    assert_eq!(p.cached_rows(&a), 0);
    assert_eq!(ops.frees.load(Ordering::SeqCst), 1);

    let ops = Arc::new(MockVmm::default());
    ops.fail_host_allocs.store(1, Ordering::SeqCst);
    let mut p = pool_with_cap(ops.clone(), 448);
    assert!(p.enable_host_tier(4 * 192, 192).is_err());
    let _a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
    assert_eq!(p.stats().snapshots_evicted, 1);
    assert_eq!(p.stats().snapshots_spilled, 0);
}

/// With copies still in flight: the trim credits them and returns without waiting, the
/// in-flight cap forces a wait on the oldest, and an attach to a spilling boundary keeps
/// the device copy (no restore) and hands the slot back.
#[test]
fn spills_in_flight_are_credited_capped_and_unspilled_by_an_attach() {
    let ops = Arc::new(MockVmm::default());
    ops.hold_fences.store(true, Ordering::SeqCst);
    let p = host_pool(ops.clone(), 448, 8, 192);
    let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
    p.begin_seq(1);
    let s = p.stats();
    assert_eq!(s.snapshots_spilled, 1);
    assert_eq!(s.host_snapshots, 0, "the fence is still pending");
    assert_eq!(
        s.snapshot_bytes, 384,
        "the device buffer outlives the fence"
    );
    assert_eq!(
        ops.fence_waits.load(Ordering::SeqCst),
        0,
        "a trim never waits"
    );
    assert_eq!(p.cached_rows(&a), 12);

    let hit = p.try_attach(1, &a).unwrap().unwrap();
    assert_eq!(ops.fence_waits.load(Ordering::SeqCst), 1);
    assert_eq!(ops.dev_read(hit.snap_va), vec![0xA1; 192]);
    let s = p.stats();
    assert_eq!(s.snapshots_restored, 0);
    assert_eq!(s.host_snapshots, 0);
    p.finish_attach(1);
    p.begin_seq(1);

    for (i, first) in (30..).step_by(10).take(6).enumerate() {
        let _ = publish_tailed(&p, &ops, 0, first, 0xC0 + i as u8);
    }
    assert!(ops.fences_max.load(Ordering::SeqCst) <= SPILL_INFLIGHT as u64);
    assert!(
        ops.fence_waits.load(Ordering::SeqCst) > 1,
        "the cap waited on the oldest"
    );
    ops.hold_fences.store(false, Ordering::SeqCst);
    p.begin_seq(1);
    assert!(p.stats().host_snapshots > 0);
    assert_eq!(ops.fences.lock().unwrap().len(), 0, "every fence retired");
}

/// OOM reclamation takes the bytes of a spill in flight first (a wait on its fence)
/// instead of queueing another copy that frees nothing yet.
#[test]
fn oom_reclaim_finishes_a_spill_in_flight_before_spilling_more() {
    let ops = Arc::new(MockVmm::default());
    ops.hold_fences.store(true, Ordering::SeqCst);
    let p = host_pool(ops.clone(), 448, 8, 192);
    let _a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
    assert_eq!(p.stats().snapshots_spilled, 1);
    assert_eq!(ops.fence_waits.load(Ordering::SeqCst), 0);
    let mut inner = p.shared.inner.lock();
    assert!(evict_one(&p.shared, &mut inner, false));
    drop(inner);
    assert_eq!(ops.fence_waits.load(Ordering::SeqCst), 1);
    let s = p.stats();
    assert_eq!(s.snapshots_spilled, 1, "no second copy queued");
    assert_eq!(s.host_snapshots, 1);
    assert_eq!(s.snapshot_bytes, 192);
}

/// A fence that fails quarantines the spill: the device buffer stays valid and is never
/// freed or spilled again, the host slot is never reused, and the attach still hits.
#[test]
fn failed_fence_quarantines_both_buffers() {
    let ops = Arc::new(MockVmm::default());
    ops.hold_fences.store(true, Ordering::SeqCst);
    let p = host_pool(ops.clone(), 448, 1, 192);
    let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
    assert_eq!(p.stats().snapshots_spilled, 1);
    ops.fail_fences.store(1, Ordering::SeqCst);
    let hit = p.try_attach(1, &a).unwrap().unwrap();
    assert_eq!(ops.dev_read(hit.snap_va), vec![0xA1; 192]);
    let s = p.stats();
    assert_eq!(s.spill_fence_failures, 1);
    assert_eq!(s.host_snapshots, 0);
    ops.hold_fences.store(false, Ordering::SeqCst);
    let frees = ops.frees.load(Ordering::SeqCst);
    p.finish_attach(1);
    // Pressure again: the quarantined snapshot is skipped by the tier and, when evicted,
    // its device buffer is not freed; the lone host slot stays taken.
    let _c = publish_tailed(&p, &ops, 0, 30, 0xC3);
    let _d = publish_tailed(&p, &ops, 0, 40, 0xD4);
    p.begin_seq(1);
    let s = p.stats();
    assert_eq!(
        s.spill_fallbacks,
        s.snapshots_evicted - 1,
        "no slot for the others; the quarantined one is no fallback"
    );
    assert_eq!(s.host_snapshots, 0, "the slot is never reused");
    assert_eq!(s.snapshots_spilled, 1);
    assert_eq!(
        ops.frees.load(Ordering::SeqCst) - frees,
        s.snapshots_evicted - 1,
        "the quarantined buffer stays allocated"
    );
    assert_eq!(p.cached_rows(&a), 0);
    policy::check_tree(&p.shared.inner.lock());
    // The quarantined snapshot is gone from the cache, its copy is not proven: teardown
    // keeps the pinned chunks.
    drop(p);
    assert_eq!(
        ops.host_frees.load(Ordering::SeqCst),
        0,
        "pinned chunks leaked"
    );
}

/// A fence that cannot be queried is terminal: the reap quarantines the spill (nothing
/// freed, slot never reused) instead of leaving it in flight ahead of every later copy.
#[test]
fn fence_query_failure_quarantines_instead_of_blocking_the_reap() {
    let ops = Arc::new(MockVmm::default());
    let p = host_pool(ops.clone(), 448, 2, 192);
    let frees = ops.frees.load(Ordering::SeqCst);
    ops.fail_fences.store(1, Ordering::SeqCst);
    let _a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
    let _c = publish_tailed(&p, &ops, 0, 30, 0xC3);
    let s = p.stats();
    assert_eq!(s.spill_fence_failures, 1);
    assert_eq!(s.snapshots_spilled, 2);
    assert_eq!(
        s.host_snapshots, 1,
        "the later spill retired behind the failed one"
    );
    assert_eq!(
        ops.frees.load(Ordering::SeqCst) - frees,
        1,
        "only the good spill's buffer"
    );
    policy::check_tree(&p.shared.inner.lock());
    drop(p);
    assert_eq!(ops.host_frees.load(Ordering::SeqCst), 0);
}

/// A restore that fails (H2D refused, or no device memory) leaves the snapshot on the
/// host and answers the attach as a miss with an empty window; the next attach retries.
#[test]
fn failed_restore_is_a_miss_that_keeps_the_host_snapshot() {
    let ops = Arc::new(MockVmm::default());
    let p = host_pool(ops.clone(), 448, 2, 192);
    let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
    p.begin_seq(1);
    assert_eq!(p.stats().host_snapshots, 1);
    ops.fail_htod.store(1, Ordering::SeqCst);
    assert!(p.try_attach(1, &a).unwrap().is_none());
    let s = p.stats();
    assert_eq!(s.host_snapshots, 1);
    assert_eq!(s.snapshots_restored, 0);
    assert_eq!(s.attach_misses, 3, "a's and b's first sightings, then this");
    assert_eq!(s.attach_hits, 0);
    assert_eq!(
        s.attach_prompt_end + s.attach_shared + s.attach_block,
        0,
        "no attach kind counts the miss"
    );
    assert_eq!(s.tokens_attached_prompt_end + s.tokens_attached_block, 0);
    assert_eq!(s.tokens_lost_miss, 3 * a.len() as u64);
    assert_eq!(s.blocks_shared_mapped, 0, "the window was unwound");
    p.ensure_rows(1, 17).unwrap();
    p.begin_seq(1);
    let hit = p.try_attach(1, &a).unwrap().unwrap();
    assert_eq!(ops.dev_read(hit.snap_va), vec![0xA1; 192]);
    assert_eq!(p.stats().snapshots_restored, 1);
    p.finish_attach(1);
}

/// A prefetch restores the host snapshot on the tier thread before the attach, which then
/// finds it on the device; while the restore is in flight the snapshot is held.
#[test]
fn prefetch_restores_ahead_of_the_attach() {
    let ops = Arc::new(MockVmm::default());
    let p = host_pool(ops.clone(), 448, 2, 192);
    let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
    p.begin_seq(1);
    assert_eq!(p.stats().host_snapshots, 1);
    let probe = p.prefix_probe().unwrap();
    let key = probe.key(&a);
    assert!(probe.prefetch(&a, Some(&key)));
    assert!(
        !probe.prefetch(&a, Some(&key)),
        "queued or restored already"
    );
    let hit = p.try_attach(1, &a).unwrap().unwrap();
    assert_eq!(ops.dev_read(hit.snap_va), vec![0xA1; 192]);
    let s = p.stats();
    assert_eq!(s.host_prefetches, 1);
    assert_eq!(s.snapshots_restored, 1);
    assert_eq!(s.host_snapshots, 0);
    assert_eq!(s.attach_prompt_end, 1);
    p.finish_attach(1);
    p.release_prefix(1);
    let inner = p.shared.inner.lock();
    assert!(inner
        .published
        .values()
        .flatten()
        .all(|snap| snap.users == 0));
    drop(inner);
    assert!(
        !probe.prefetch(&prompt(5), None),
        "a miss prefetches nothing"
    );
}

/// Teardown with a tier: spills in flight are waited for, chunks freed, nothing leaked.
#[test]
fn drop_with_a_host_tier_frees_every_chunk() {
    let ops = Arc::new(MockVmm::default());
    ops.hold_fences.store(true, Ordering::SeqCst);
    let p = host_pool(ops.clone(), 448, 2, 192);
    let _a = publish_tailed(&p, &ops, 0, 10, 0xA1);
    let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
    assert_eq!(p.stats().snapshots_spilled, 1);
    drop(p);
    assert_eq!(ops.fences.lock().unwrap().len(), 0);
    assert_eq!(ops.host_frees.load(Ordering::SeqCst), 1);
    assert_eq!(
        ops.dev.lock().unwrap().len(),
        0,
        "every device buffer freed"
    );
}

/// Sub-`block_rows` matching ([`VmmKv::enable_fine_matching`]) — the direct test for
/// design-review-vllm-throughput.md §7's cross-conversation system-prompt case. Two
/// sequences share the first `fine_rows`-multiple depth of their content and diverge
/// after it; the SECOND must attach the shared depth even though NEITHER prompt ever
/// reaches the test pool's own `block_rows` (8) — the whole point of this mechanism.
#[test]
fn fine_matching_shares_a_common_prefix_below_the_physical_floor() {
    let ops = Arc::new(MockVmm::default());
    let mut p = pool(ops);
    p.enable_fine_matching(2, 100); // ceiling far above every prompt below, and above block_rows=8
    let shared = prompt(6); // 3 fine chunks of 2
    let mut a = shared.clone();
    a.extend(prompt(9).into_iter().map(|t| t + 1000)); // diverges after row 6
    p.try_attach(0, &a).unwrap(); // cold miss: nothing published yet
    p.publish_fine(&a, 2, 3, 8, |_, _| Ok(())).unwrap(); // 3 chunks x 2 rows = 6 rows shared

    let mut b = shared;
    b.extend(prompt(9).into_iter().map(|t| t + 2000)); // a DIFFERENT divergence
    let attach = p
        .try_attach(1, &b)
        .unwrap()
        .expect("shares the first 6 rows with `a`");
    assert_eq!(attach.rows, 6);
    assert_eq!(attach.segments.len(), 3);
    assert_eq!(attach.snap_bytes, 3 * 8);
}

/// A 9-chunk chain (mirroring 9,216 = 9 x 1,024 in the real deployment) well past the
/// test pool's own native `block_rows` (8) — proving fine matching's depth is bounded
/// only by `fine_ceiling`, not by any sibling native granularity.
#[test]
fn fine_matching_matches_a_nine_chunk_chain_past_the_native_block_size() {
    let ops = Arc::new(MockVmm::default());
    let mut p = pool(ops);
    p.enable_fine_matching(2, 100);
    let shared = prompt(18); // 9 fine chunks of 2, far past block_rows=8
    let mut a = shared.clone();
    a.push(999);
    p.try_attach(0, &a).unwrap();
    p.publish_fine(&a, 2, 9, 8, |_, _| Ok(())).unwrap();

    let mut b = shared;
    b.push(111);
    let attach = p.try_attach(1, &b).unwrap().expect("shares all 18 rows");
    assert_eq!(attach.rows, 18);
    assert_eq!(attach.segments.len(), 9);
}

/// The remainder past the longest matched EXACT multiple of `fine_rows` is left for
/// prefill, the same boundary quantisation `hash_blocks`'s own doc accepts for whole
/// `block_rows` blocks — not a bug, a deliberately bounded scope (see
/// `try_attach_fine`'s doc).
#[test]
fn fine_matching_does_not_credit_a_partial_final_chunk() {
    let ops = Arc::new(MockVmm::default());
    let mut p = pool(ops);
    p.enable_fine_matching(2, 100);
    let shared = prompt(6);
    let mut a = shared.clone();
    a.push(1); // row 6: an extra row NOT aligned to another fine chunk
    a.push(2);
    p.try_attach(0, &a).unwrap();
    p.publish_fine(&a, 2, 3, 8, |_, _| Ok(())).unwrap(); // only the aligned 6 rows published

    let mut b = shared;
    b.push(9); // diverges at row 6, same as `a` up to there
    b.push(9);
    let attach = p
        .try_attach(1, &b)
        .unwrap()
        .expect("the aligned 6-row prefix still matches");
    assert_eq!(
        attach.rows, 6,
        "must not credit rows 6-7, published only as part of an unaligned remainder"
    );
}

/// Dedup: two sequences publishing the IDENTICAL shared prefix must not double-allocate
/// — the copy-on-write point [`crate::memory::prefix::PrefixCache::insert`] documents for
/// whole blocks applies here too.
#[test]
fn fine_matching_deduplicates_across_publishers() {
    let ops = Arc::new(MockVmm::default());
    let mut p = pool(ops.clone());
    p.enable_fine_matching(2, 100);
    let shared = prompt(6);
    let mut a = shared.clone();
    a.push(1);
    p.try_attach(0, &a).unwrap();
    p.publish_fine(&a, 2, 3, 8, |_, _| Ok(())).unwrap();
    assert_eq!(ops.allocs.load(Ordering::SeqCst), 3, "3 new chunks");

    let mut b = shared;
    b.push(2);
    p.try_attach(1, &b).unwrap();
    p.publish_fine(&b, 2, 3, 8, |_, _| Ok(())).unwrap();
    assert_eq!(
        ops.allocs.load(Ordering::SeqCst),
        3,
        "publishing the identical 3-chunk prefix again must allocate nothing new"
    );
}

/// Off by default: without `enable_fine_matching`, `publish_fine` is a pure no-op and
/// `try_attach` never takes the fine branch — every existing caller of this crate is
/// unaffected by this feature existing.
#[test]
fn fine_matching_off_by_default_is_a_no_op() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    let a = prompt(6);
    p.publish_fine(&a, 2, 3, 8, |_, _| Ok(())).unwrap();
    assert_eq!(
        ops.allocs.load(Ordering::SeqCst),
        0,
        "fine matching is off: publish_fine must do nothing"
    );
    assert!(
        p.try_attach(0, &a).unwrap().is_none(),
        "nothing published on the (unchanged) native path either"
    );
}

/// Fine chunks count toward `cache_cap` and get evicted LRU under it, exactly like whole
/// blocks and boundary snapshots — the bound the eviction-policy ask requires before this
/// can ever be a default. Four distinct single-chunk prefixes, cap room for three: the
/// fourth publish evicts the oldest (`a`), which must then miss; the newest still hits.
#[test]
fn fine_matching_evicts_lru_under_the_cache_cap_then_misses_correctly() {
    let ops = Arc::new(MockVmm::default());
    let mut p = pool_with_cap(ops.clone(), 24); // exactly 3 chunks x 8 B
    p.enable_fine_matching(2, 100);

    // Widely separated values, not `prompt(2)` plus a low-bit tweak: with only 2 u32s per
    // chunk, FxHasher (fast, non-cryptographic — `hash_blocks`'s own choice) has little
    // input to avalanche on, and a near-identical low-bit difference risks a genuine
    // 64-bit hash collision between two of these tiny test chunks (found the hard way:
    // this test originally used `prompt(2)` + `^= small`, and `insert()` correctly
    // detected the collision and refused the later chunk, which is the RIGHT behaviour
    // for a real hash collision — this test wants four independent chunks, not that).
    let a = vec![10_000u32, 10_001];
    let b = vec![20_000u32, 20_001];
    let c = vec![30_000u32, 30_001];
    // `pool_with_cap`'s test geometry has `batch: 2` (only slots 0/1 exist); every
    // `try_attach` call here is independent (a fresh cold check or a one-shot hit test),
    // so reusing slot 0 throughout is fine — nothing depends on per-slot identity.
    for content in [&a, &b, &c] {
        p.try_attach(0, content).unwrap();
        p.publish_fine(content, 2, 1, 8, |_, _| Ok(())).unwrap();
    }
    assert_eq!(
        p.stats().cache_bytes,
        24,
        "3 distinct chunks fit exactly at the cap"
    );
    assert_eq!(
        ops.frees.load(Ordering::SeqCst),
        0,
        "cap not yet exceeded: nothing evicted"
    );

    let d = vec![40_000u32, 40_001];
    p.try_attach(0, &d).unwrap();
    p.publish_fine(&d, 2, 1, 8, |_, _| Ok(())).unwrap();
    assert!(
        p.stats().cache_bytes <= 24,
        "still bounded after a 4th distinct chunk"
    );
    assert_eq!(
        ops.frees.load(Ordering::SeqCst),
        1,
        "the LRU chunk (a, published first) was evicted"
    );

    // An attach must leave at least one token for prefill to recompute (the same
    // invariant the native path enforces), so query with one extra trailing token beyond
    // each published chunk — exactly at chunk length, `rows >= prompt.len()` and a
    // correct chunk would still (correctly) report a miss.
    let mut a_query = a.clone();
    a_query.push(1);
    let mut d_query = d.clone();
    d_query.push(1);
    assert!(
        p.try_attach(0, &a_query).unwrap().is_none(),
        "a's only chunk was evicted: must miss now"
    );
    assert!(
        p.try_attach(0, &d_query).unwrap().is_some(),
        "d is the most recent: must still hit"
    );
}

#[test]
fn idle_slot_releases_cache_holds_without_unmapping_writable_kv() {
    let ops = Arc::new(MockVmm::default());
    let p = pool_with_cap(ops.clone(), 448);
    let tokens = prompt(17);
    p.try_attach(0, &tokens).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &tokens, 192, |_| Ok(())).unwrap();
    p.try_attach(1, &tokens).unwrap().expect("shared prefix");
    let mapped = p.mapped_rows(0);

    p.release_prefix(0);
    assert_eq!(p.stats().snapshot_bytes, 192);
    p.release_prefix(1);
    {
        let mut inner = p.shared.inner.lock();
        while evict_one(&p.shared, &mut inner, false) {}
    }
    assert_eq!(p.stats().snapshot_bytes, 0);
    assert_eq!(p.stats().cache_bytes, 0);
    assert_eq!(p.mapped_rows(0), mapped);
    assert!(p.stats().blocks_live > 0);
    assert_eq!(ops.releases.load(Ordering::SeqCst), 0);
    p.release_prefix(0);
    p.begin_seq(0);
    p.begin_seq(1);
    assert_eq!(p.mapped_rows(0), 0);
    assert_eq!(p.mapped_rows(1), 0);
    let stats = p.stats();
    assert_eq!(stats.blocks_live, stats.cache_blocks);
}

#[test]
fn short_boundaries_match_tokens_and_leave_a_token_to_recompute() {
    let ops = Arc::new(MockVmm::default());
    let p = pool_with_cap(ops, 256);
    let tokens = prompt(7);
    p.try_attach(0, &tokens).unwrap();
    p.ensure_rows(0, 7).unwrap();
    p.publish_kind(0, &tokens, 4, Kind::SHARED_END, 32, |_| Ok(()))
        .unwrap();
    p.publish_at(0, &tokens, 6, 48, |_| Ok(())).unwrap();
    p.begin_seq(0);

    assert_eq!(p.try_attach(1, &tokens).unwrap().unwrap().rows, 6);
    assert_eq!(p.mapped_rows(1), 0);
    assert_eq!(p.stats().blocks_shared_mapped, 0);
    p.finish_attach(1);
    p.ensure_rows(1, 7).unwrap();
    assert_eq!(p.mapped_rows(1), 8);
    p.begin_seq(1);
    assert_eq!(p.try_attach(1, &tokens[..6]).unwrap().unwrap().rows, 4);
    p.begin_seq(1);
    let mut changed = tokens.clone();
    changed[5] ^= 1;
    assert_eq!(p.try_attach(1, &changed).unwrap().unwrap().rows, 4);
    p.begin_seq(1);
    changed[0] ^= 1;
    assert!(p.try_attach(1, &changed).unwrap().is_none());
}

#[test]
fn partial_boundary_shares_only_complete_blocks() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    let tokens = prompt(25);
    p.try_attach(0, &tokens).unwrap();
    p.ensure_rows(0, 25).unwrap();
    p.publish_kind(0, &tokens, 16, Kind::SHARED_END, 64, |_| Ok(()))
        .unwrap();
    p.publish_at(0, &tokens, 21, 96, |_| Ok(())).unwrap();
    p.begin_seq(0);
    assert_eq!(p.try_attach(0, &tokens[..21]).unwrap().unwrap().rows, 16);
    let hit = p.try_attach(1, &tokens).unwrap().unwrap();
    assert_eq!(hit.rows, 21);
    assert_eq!(p.mapped_rows(1), 16);
    assert_eq!(p.stats().blocks_shared_mapped, 8);
    ops.fail_creates.store(1, Ordering::SeqCst);
    assert!(p.ensure_rows(1, 22).is_err());
    p.ensure_rows(1, 22).unwrap();
    assert_eq!(p.mapped_rows(1), 24);
    p.finish_attach(1);
    p.begin_seq(1);
    p.begin_seq(0);
    let mut changed = tokens.clone();
    changed[20] ^= 1;
    assert_eq!(p.try_attach(1, &changed).unwrap().unwrap().rows, 16);
}

#[test]
fn reused_snapshots_leave_room_for_a_new_prefix() {
    let ops = Arc::new(MockVmm::default());
    let p = pool_with_cap(ops, 96);
    for first in [10, 20, 30] {
        let mut tokens = prompt(7);
        tokens[0] = first;
        p.begin_seq(0);
        p.try_attach(0, &tokens).unwrap();
        p.ensure_rows(0, 7).unwrap();
        p.publish_at(0, &tokens, 6, 48, |_| Ok(())).unwrap();
        p.begin_seq(1);
        assert_eq!(p.try_attach(1, &tokens).unwrap().unwrap().rows, 6);
        p.finish_attach(1);
    }
    p.begin_seq(1);
    let mut oldest = prompt(7);
    oldest[0] = 10;
    assert!(p.try_attach(1, &oldest).unwrap().is_none());
    assert_eq!(p.stats().cache_bytes, 96);
    assert_eq!(p.stats().snapshots_evicted, 1);
}

#[test]
fn oom_reclamation_can_evict_the_last_reused_snapshot() {
    let ops = Arc::new(MockVmm::default());
    let p = pool_with_cap(ops, 176);
    let tokens = prompt(7);
    p.try_attach(0, &tokens).unwrap();
    p.ensure_rows(0, 7).unwrap();
    p.publish_at(0, &tokens, 6, 48, |_| Ok(())).unwrap();
    p.begin_seq(0);
    p.try_attach(1, &tokens).unwrap().unwrap();
    p.finish_attach(1);
    p.begin_seq(1);
    let long = prompt(17);
    p.try_attach(0, &long).unwrap().unwrap();
    p.finish_attach(0);
    p.ensure_rows(0, 17).unwrap();
    p.publish_at(0, &long, 16, 48, |_| Ok(())).unwrap();
    assert_eq!(p.stats().cache_bytes, 304);
    let mut inner = p.shared.inner.lock();
    assert!(evict_one(&p.shared, &mut inner, false));
    assert_eq!(inner.stats.snapshot_bytes, 0);
}

#[test]
fn short_snapshot_stays_pinned_until_restore_finishes() {
    let ops = Arc::new(MockVmm::default());
    let p = pool_with_cap(ops.clone(), 48);
    let a = prompt(7);
    p.try_attach(0, &a).unwrap();
    p.ensure_rows(0, 7).unwrap();
    p.publish_at(0, &a, 6, 48, |_| Ok(())).unwrap();
    let hit = p.try_attach(1, &a).unwrap().unwrap();
    p.begin_seq(0);
    let mut b = a.clone();
    b[0] ^= 1;
    p.try_attach(0, &b).unwrap();
    p.ensure_rows(0, 7).unwrap();
    p.publish_at(0, &b, 6, 48, |_| Ok(())).unwrap();
    let inner = p.shared.inner.lock();
    assert!(inner.published[&None]
        .iter()
        .any(|snap| snap.device_va() == Some(hit.snap_va) && snap.users == 1));
    drop(inner);
    p.finish_attach(1);
    p.release_prefix(1);
    assert_eq!(p.stats().cache_bytes, 48);
    assert_eq!(ops.frees.load(Ordering::SeqCst), 1);
}

#[test]
fn partial_publication_rejects_changed_or_uncomputed_tokens() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    let tokens = prompt(17);
    p.try_attach(0, &tokens).unwrap();
    p.ensure_rows(0, 8).unwrap();
    assert!(p.publish_at(0, &tokens, 15, 48, |_| Ok(())).is_err());
    p.ensure_rows(0, 17).unwrap();
    let mut changed = tokens.clone();
    changed[0] ^= 1;
    assert!(p.publish_at(0, &changed, 15, 48, |_| Ok(())).is_err());
    assert!(p
        .publish_at(0, &tokens, 15, 48, |_| {
            Err(RuntimeError::Device("snapshot copy failed".into()))
        })
        .is_err());
    assert_eq!(p.stats().snapshot_bytes, 0);
    assert_eq!(ops.frees.load(Ordering::SeqCst), 1);
    p.begin_seq(0);
    assert!(p.try_attach(1, &tokens).unwrap().is_none());
}

#[test]
fn snapshot_fill_runs_without_the_pool_lock() {
    let p = pool(Arc::new(MockVmm::default()));
    let tokens = prompt(17);
    p.try_attach(0, &tokens).unwrap();
    p.ensure_rows(0, 17).unwrap();
    p.publish_at(0, &tokens, 15, 48, |_| {
        assert!(p.shared.inner.try_lock().is_some());
        Ok(())
    })
    .unwrap();
}

#[test]
fn concurrent_snapshot_publish_keeps_one_buffer() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    let tokens = prompt(17);
    p.try_attach(0, &tokens).unwrap();
    p.ensure_rows(0, 17).unwrap();
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                p.publish_at(0, &tokens, 15, 48, |_| {
                    barrier.wait();
                    Ok(())
                })
                .unwrap();
            });
        }
    });
    assert_eq!(p.stats().snapshot_bytes, 48);
    assert_eq!(ops.allocs.load(Ordering::SeqCst), 2);
    assert_eq!(ops.frees.load(Ordering::SeqCst), 1);
}

#[test]
fn drop_returns_everything() {
    let ops = Arc::new(MockVmm::default());
    {
        let p = pool(ops.clone());
        let pr = prompt(17);
        p.try_attach(0, &pr).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &pr, 64, |_| Ok(())).unwrap();
        p.try_attach(1, &pr).unwrap().expect("attach");
        p.ensure_rows(1, 17).unwrap();
    }
    // Every created block released, every snapshot freed, maps unmapped.
    assert_eq!(
        ops.creates.load(Ordering::SeqCst),
        ops.releases.load(Ordering::SeqCst),
        "physical blocks leaked"
    );
    assert_eq!(
        ops.allocs.load(Ordering::SeqCst),
        ops.frees.load(Ordering::SeqCst),
        "snapshots leaked"
    );
}

/// The slab maps everything (granularity-rounded), the watermark wait
/// returns, and Drop releases exactly what was created.
#[test]
fn slab_maps_all_and_tears_down() {
    let ops = Arc::new(MockVmm::default());
    // gran 16: 100 B → reserved 112; chunk hint 30 → 32-B chunks
    // (32, 32, 32, 16).
    let slab = VmmSlab::new(ops.clone() as Arc<dyn VmmOps>, 100, 30).expect("slab");
    slab.wait_mapped(100).expect("mapped");
    assert_eq!(ops.creates.load(Ordering::SeqCst), 4);
    assert_eq!(ops.maps.load(Ordering::SeqCst), 4);
    let view = slab.view(16, 64).unwrap();
    let evidence = view.allocation_evidence().unwrap();
    assert_eq!(evidence.len(), 3);
    assert_eq!(evidence.iter().map(|r| r.bytes).sum::<u64>(), 64);
    assert!(slab.view(96, 5).is_err());
    assert!(slab.view(u64::MAX, 1).is_err());
    drop(slab);
    assert!(view.allocation_evidence().is_none());
    assert_eq!(ops.unmaps.load(Ordering::SeqCst), 4);
    assert_eq!(ops.releases.load(Ordering::SeqCst), 4);
}

/// A commit failure mid-slab reaches the waiter as an error instead of a
/// hang, and Drop still balances create/release for the chunks that DID
/// commit.
#[test]
fn slab_commit_error_reaches_waiter() {
    let ops = Arc::new(MockVmm::default());
    ops.fail_creates.store(1, Ordering::SeqCst);
    let slab = VmmSlab::new(ops.clone() as Arc<dyn VmmOps>, 64, 16).expect("slab");
    assert!(slab.wait_mapped(64).is_err(), "commit error must propagate");
    drop(slab);
    assert_eq!(
        ops.creates.load(Ordering::SeqCst),
        ops.releases.load(Ordering::SeqCst),
        "created chunks leaked"
    );
}

/// Pooled chunks with matching sizes are re-mapped instead of created:
/// 100 B at chunk 32 needs (32, 32, 32, 16); a pool holding one 32 and
/// one 16 leaves exactly two creates. The pool is drained either way.
#[test]
fn slab_reuses_pooled_chunks() {
    let ops = Arc::new(MockVmm::default());
    ops.pool
        .lock()
        .unwrap()
        .extend([(9001u64, 32u64), (9002, 16)]);
    let slab = VmmSlab::new(ops.clone() as Arc<dyn VmmOps>, 100, 30).expect("slab");
    slab.wait_mapped(100).expect("mapped");
    assert_eq!(
        ops.creates.load(Ordering::SeqCst),
        2,
        "two chunks missing from pool"
    );
    assert_eq!(ops.maps.load(Ordering::SeqCst), 4, "all four chunks mapped");
    assert!(ops.pool.lock().unwrap().is_empty(), "pool drained");
    drop(slab); // PLOW_SLAB_KEEP unset → all four released
    assert_eq!(ops.releases.load(Ordering::SeqCst), 4);
}

#[test]
fn slab_provenance_preserves_pooled_physical_identity_not_old_binding() {
    let ops = Arc::new(MockVmm::default());
    let handle = ops.create(64).unwrap();
    let va = ops.reserve(64).unwrap();
    ops.map(va, 64, handle).unwrap();
    let old = ops.allocation_provenance(va, 64).unwrap();
    let before = old.evidence(va, 64).unwrap();
    ops.unmap(va, 64);
    ops.address_free(va, 64);
    ops.pool_put(vec![(handle, 64)]);
    let slab = VmmSlab::new(ops.clone(), 64, 64).unwrap();
    let view = slab.view(0, 64).unwrap();
    let after = view.allocation_evidence().unwrap();
    assert_eq!(before[0].physical_id, after[0].physical_id);
    assert_ne!(before[0].binding_generation, after[0].binding_generation);
    assert!(old.evidence(va, 64).is_none());
    assert_eq!(ops.creates.load(Ordering::SeqCst), 1);
    drop(slab);
    assert!(view.allocation_evidence().is_none());
}

#[test]
fn slab_provenance_driver_failures_never_publish_a_carve() {
    for fail_access in [false, true] {
        let ops = Arc::new(MockVmm::default());
        if fail_access {
            ops.fail_access.store(1, Ordering::SeqCst);
        } else {
            ops.fail_maps.store(1, Ordering::SeqCst);
        }
        let slab = VmmSlab::new(ops.clone(), 64, 16).unwrap();
        assert!(slab.view(0, 16).is_err());
        assert!(ops.allocation_provenance(slab.base(), 16).is_none());
        drop(slab);
        assert_eq!(
            ops.creates.load(Ordering::SeqCst),
            ops.releases.load(Ordering::SeqCst)
        );
    }
}

/// Spin until the pre-creator has parked `want` blocks (it runs on its
/// own thread; the tests need a settled pool before asserting counters).
fn wait_pooled(p: &VmmKv, want: u64) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while p.stats().blocks_pooled < want {
        assert!(
            std::time::Instant::now() < deadline,
            "pre-creator never reached {want} pooled blocks"
        );
        std::thread::yield_now();
    }
}

/// `enable_block_pool`: the pre-creator fills the pool off the request
/// path, `ensure_rows` draws from it instead of the driver, zero-ref
/// blocks park back in the pool, and Drop releases every parked handle.
#[test]
fn kv_block_pool_recycles_and_precreates() {
    let ops = Arc::new(MockVmm::default());
    // uniform_pool: 2 full layers × K/V = 4 tracks, 1 kv head, 64 B
    // blocks → pre-create target = 4 × 1 × 2 = 8 blocks.
    let mut p = uniform_pool(ops.clone());
    p.enable_block_pool(8 * 64);
    wait_pooled(&p, 8);
    assert_eq!(ops.creates.load(Ordering::SeqCst), 8);

    // One window column (8 rows) = 4 blocks — all served from the pool.
    p.ensure_rows(0, 8).unwrap();
    assert_eq!(ops.creates.load(Ordering::SeqCst), 8, "no driver create");
    let st = p.stats();
    assert_eq!(st.blocks_reused, 4);
    assert_eq!(st.blocks_pooled, 4);
    assert_eq!(st.blocks_live, 4);

    // Window reset derefs to zero refs → blocks park, none released.
    p.begin_seq(0);
    p.ensure_rows(0, 8).unwrap();
    assert_eq!(
        ops.creates.load(Ordering::SeqCst),
        8,
        "recycled, not created"
    );
    p.begin_seq(0);
    assert_eq!(p.stats().blocks_pooled, 8);
    assert_eq!(ops.releases.load(Ordering::SeqCst), 0);

    drop(p);
    assert_eq!(
        ops.releases.load(Ordering::SeqCst),
        8,
        "every parked handle released at drop"
    );
}

#[test]
fn live_kv_recycles_blocks_without_load_time_commit() {
    let ops = Arc::new(MockVmm::default());
    let geo = uniform_pool(ops.clone()).geometry().clone();
    let mut p = VmmKv::new_live(ops.clone(), geo, 64).unwrap();
    p.enable_block_recycling(8 * 64);
    assert_eq!(ops.creates.load(Ordering::SeqCst), 0);
    assert_eq!(p.stats().blocks_pooled, 0);
    assert_eq!(p.stats().blocks_live, 0);

    p.ensure_rows(0, 8).unwrap();
    assert_eq!(ops.creates.load(Ordering::SeqCst), 4);
    p.begin_seq(0);
    assert_eq!(p.stats().blocks_pooled, 4);
    p.ensure_rows(0, 8).unwrap();
    assert_eq!(ops.creates.load(Ordering::SeqCst), 4);
    assert_eq!(p.stats().blocks_reused, 4);

    p.begin_seq(0);
    drop(p);
    assert_eq!(ops.releases.load(Ordering::SeqCst), 4);
}

#[test]
fn live_kv_reuses_blocks_across_sequences() {
    let ops = Arc::new(MockVmm::default());
    let geo = uniform_pool(ops.clone()).geometry().clone();
    let mut p = VmmKv::new_live(ops.clone(), geo, 64).unwrap();
    p.enable_block_pool(8 * 64);
    wait_pooled(&p, 8);
    let created = ops.creates.load(Ordering::SeqCst);

    p.ensure_rows(0, 1).unwrap();
    p.begin_seq(0);
    p.ensure_rows(0, 1).unwrap();

    assert_eq!(
        ops.creates.load(Ordering::SeqCst),
        created,
        "live sequence reset must reuse pooled blocks"
    );
}

/// The pool cap bounds parked VRAM: overflowing zero-ref blocks release
/// to the driver instead of parking.
#[test]
fn kv_block_pool_cap_bounds_parked_blocks() {
    let ops = Arc::new(MockVmm::default());
    let mut p = uniform_pool(ops.clone());
    // Cap = 2 blocks; pre-create target = min(2, 8) = 2.
    p.enable_block_pool(2 * 64);
    wait_pooled(&p, 2);

    // Full window: 4 columns × 4 tracks = 16 blocks (2 reused, 14 fresh).
    p.ensure_rows(0, 32).unwrap();
    assert_eq!(ops.creates.load(Ordering::SeqCst), 16);
    assert_eq!(p.stats().blocks_reused, 2);

    // All 16 hit zero refs: 2 park (cap), 14 release.
    p.begin_seq(0);
    let st = p.stats();
    assert_eq!(st.blocks_pooled, 2);
    assert_eq!(ops.releases.load(Ordering::SeqCst), 14);
}

/// The OOM path with pooling on: eviction's zero-ref blocks PARK in the
/// pool (they don't free VRAM), so `create_block`'s retry loop must draw
/// the pool on every iteration. Checking it only on entry spun
/// create-fail/evict until the cache ran dry and reported OOM with
/// reusable handles in hand.
#[test]
fn oom_eviction_feeds_the_pool_not_the_driver() {
    let ops = Arc::new(MockVmm::default());
    let mut p = uniform_pool(ops.clone());
    p.enable_block_pool(2 * 64); // cap 2 blocks; pre-creates 2
    wait_pooled(&p, 2);

    // Two cache-published columns on seq 0 (8 blocks held by the radix
    // cache after the window drops), then release the window.
    let pr = prompt(17);
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &pr, 4, |_| Ok(())).unwrap();
    p.begin_seq(0);

    // Every driver create now fails. Growing seq 1 by one column (4
    // blocks) must succeed anyway: 2 from the pool, then an eviction
    // parks its zero-ref blocks and the loop reuses them.
    ops.fail_creates.store(1 << 20, Ordering::SeqCst);
    let created_before = ops.creates.load(Ordering::SeqCst);
    p.ensure_rows(1, 8).unwrap();
    assert_eq!(
        ops.creates.load(Ordering::SeqCst),
        created_before,
        "no driver create can have succeeded"
    );
    assert!(
        p.stats().blocks_reused >= 4,
        "growth must have been served from pooled handles"
    );
}

/// Deferred reclaim: `begin_seq` keeps a private row-0 block in place,
/// leaves the rest mapped-but-stale for the pool thread, and the next
/// occupant's row-0 pre-map is free. The block budget is the synchronous
/// path's: the stale blocks park in the pool and regrowth draws them.
#[test]
fn deferred_recycle_keeps_private_column_zero_and_retires_the_rest_off_thread() {
    let ops = Arc::new(MockVmm::default());
    let mut p = uniform_pool(ops.clone());
    p.enable_block_recycling(16 * 64);
    p.enable_deferred_reclaim();
    // Full window: 4 columns × 4 tracks = 16 private blocks.
    p.ensure_rows(0, 32).unwrap();
    assert_eq!(ops.creates.load(Ordering::SeqCst), 16);
    assert_eq!(ops.maps.load(Ordering::SeqCst), 16);

    p.begin_seq(0);
    let st = p.stats();
    assert_eq!(st.blocks_kept, 4, "column 0 handed over in place");
    assert_eq!(p.mapped_rows(0), 8, "row 0 writable before any ensure_rows");
    assert_eq!(
        st.blocks_live, 16,
        "nothing dereferenced on the caller's thread"
    );
    p.ensure_rows(0, 1).unwrap();
    assert_eq!(
        ops.maps.load(Ordering::SeqCst),
        16,
        "begin_slot's pre-map is free"
    );
    assert_eq!(ops.creates.load(Ordering::SeqCst), 16);

    p.sync_reclaim();
    let st = p.stats();
    assert_eq!(st.blocks_stale, 0);
    assert_eq!(st.blocks_reclaimed, 12);
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst),
        12,
        "columns 1..3 unmapped by the reclaimer"
    );
    assert_eq!(st.blocks_pooled, 12);
    assert_eq!(st.blocks_live, 4);
    assert_eq!(ops.releases.load(Ordering::SeqCst), 0);

    p.ensure_rows(0, 32).unwrap();
    assert_eq!(
        ops.creates.load(Ordering::SeqCst),
        16,
        "regrowth draws the pool, no new HBM"
    );
    assert_eq!(p.stats().blocks_reused, 12);
    assert_eq!(p.stats().blocks_live, 16);
    drop(p);
    assert_eq!(ops.unmaps.load(Ordering::SeqCst), 12 + 16);
    assert_eq!(ops.releases.load(Ordering::SeqCst), 16, "no leak at drop");
}

/// A window's columns of one (track, head) are VA-adjacent: growing it grants access once per
/// run, not once per block.
#[test]
fn ensure_rows_grants_access_once_per_contiguous_run() {
    let ops = Arc::new(MockVmm::default());
    let p = uniform_pool(ops.clone());
    p.ensure_rows(0, 32).unwrap(); // 4 columns x 4 tracks
    assert_eq!(ops.maps.load(Ordering::SeqCst), 16);
    assert_eq!(
        ops.accesses.load(Ordering::SeqCst),
        4,
        "one grant per (track, head)"
    );
    assert_eq!(p.mapped_rows(0), 32);
    p.ensure_rows(1, 9).unwrap(); // 2 columns
    assert_eq!(ops.accesses.load(Ordering::SeqCst), 8);
    p.ensure_rows(1, 17).unwrap(); // grows by one column
    assert_eq!(ops.maps.load(Ordering::SeqCst), 16 + 8 + 4);
    assert_eq!(ops.accesses.load(Ordering::SeqCst), 12);
}

/// A failed grant on a later run unmaps that run and keeps the frontier where it was.
#[test]
fn a_failed_run_grant_unwinds_the_run_and_keeps_the_frontier() {
    let ops = Arc::new(MockVmm::default());
    let p = uniform_pool(ops.clone());
    ops.fail_access.store(2, Ordering::SeqCst); // the second (track, head) run
    assert!(p.ensure_rows(0, 32).is_err());
    assert_eq!(p.mapped_rows(0), 0);
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst),
        4,
        "the ungranted run only"
    );
    assert_eq!(p.stats().blocks_live, 4, "the granted run stays mapped");
    p.ensure_rows(0, 32).unwrap();
    assert_eq!(p.mapped_rows(0), 32);
    assert_eq!(ops.maps.load(Ordering::SeqCst), 8 + 12);
}

/// With the stale reserve, a retired window's private columns stay mapped for the slot's next
/// occupant: its regrowth makes no driver call.
#[test]
fn stale_reserve_keeps_private_columns_for_the_next_occupant() {
    let ops = Arc::new(MockVmm::default());
    let mut p = uniform_pool(ops.clone());
    p.enable_block_recycling(16 * 64);
    p.enable_deferred_reclaim();
    p.enable_stale_reserve();
    p.ensure_rows(0, 32).unwrap();
    p.begin_seq(0);
    p.sync_reclaim();
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst),
        0,
        "private columns kept mapped"
    );
    assert_eq!(p.stats().blocks_stale, 12);
    p.ensure_rows(0, 32).unwrap();
    assert_eq!(
        ops.maps.load(Ordering::SeqCst),
        16,
        "regrowth reuses in place"
    );
    assert_eq!(p.stats().blocks_stale, 0);
    assert_eq!(p.stats().blocks_live, 16);
}

/// A retire is kept only while kept plus parked blocks fit the pool cap; past it the
/// reclaimer unmaps as before (parking up to the cap, releasing the rest).
#[test]
fn stale_reserve_is_bounded_by_the_pool_cap() {
    let ops = Arc::new(MockVmm::default());
    let mut p = uniform_pool(ops.clone());
    p.enable_block_recycling(8 * 64);
    p.enable_deferred_reclaim();
    p.enable_stale_reserve();
    p.ensure_rows(0, 32).unwrap();
    p.begin_seq(0);
    p.sync_reclaim();
    let st = p.stats();
    assert_eq!(
        st.blocks_stale, 0,
        "a retire that does not fit is reclaimed as before"
    );
    assert_eq!(ops.unmaps.load(Ordering::SeqCst), 12);
    assert_eq!(st.blocks_pooled, 8);
}

/// Memory the reserve holds is never an OOM: a create that fails unmaps a kept block of any
/// slot and reuses its handle.
#[test]
fn stale_reserve_yields_its_blocks_before_an_admission_oom() {
    let ops = Arc::new(MockVmm::default());
    let mut p = uniform_pool(ops.clone());
    p.enable_block_recycling(16 * 64);
    p.enable_deferred_reclaim();
    p.enable_stale_reserve();
    p.ensure_rows(0, 32).unwrap();
    p.begin_seq(0);
    p.sync_reclaim();
    assert_eq!(p.stats().blocks_stale, 12);
    ops.fail_creates.store(1_000, Ordering::SeqCst);
    p.ensure_rows(1, 24).unwrap(); // 12 blocks, all taken from seq 0's reserve
    assert_eq!(ops.creates.load(Ordering::SeqCst), 16);
    assert_eq!(p.stats().blocks_stale, 0);
    assert_eq!(p.mapped_rows(1), 24);
    assert!(p.ensure_rows(1, 32).is_err(), "nothing left to yield");
}

/// A published (cache-shared) column 0 cannot be handed over — the next
/// occupant would overwrite every sharer — so it is unmapped inline and
/// `ensure_rows(seq, 1)` maps a private block. Shared columns above it are
/// dereferenced by the reclaimer; the cache keeps the blocks.
#[test]
fn deferred_recycle_swaps_a_shared_column_zero_inline() {
    let ops = Arc::new(MockVmm::default());
    let mut p = uniform_pool(ops.clone());
    p.enable_block_recycling(16 * 64);
    p.enable_deferred_reclaim();
    let pr = prompt(17); // 2 whole blocks + 1 row → 3 columns mapped
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &pr, 4, |_| Ok(())).unwrap(); // columns 0, 1 shared with the cache
    assert_eq!(p.stats().cache_blocks, 8);
    assert_eq!(ops.creates.load(Ordering::SeqCst), 12);

    p.begin_seq(0);
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst),
        4,
        "only column 0 on the caller's thread"
    );
    assert_eq!(p.stats().blocks_kept, 0);
    assert_eq!(p.mapped_rows(0), 0);
    p.ensure_rows(0, 1).unwrap();
    assert_eq!(
        ops.creates.load(Ordering::SeqCst),
        16,
        "fresh private column 0"
    );
    assert_eq!(p.mapped_rows(0), 8);

    p.sync_reclaim();
    let st = p.stats();
    assert_eq!(ops.unmaps.load(Ordering::SeqCst), 12);
    assert_eq!(st.blocks_stale, 0);
    assert_eq!(
        st.cache_blocks, 8,
        "the published prefix survives the recycle"
    );
    assert_eq!(st.blocks_live, 8 + 4, "cache blocks + the new column 0");
    assert_eq!(st.blocks_pooled, 4, "the private tail column parked");
    assert_eq!(ops.releases.load(Ordering::SeqCst), 0);
}

/// If the new occupant grows into a stale column before the reclaimer
/// reaches it, `ensure_rows` settles the column itself: a private block is
/// reused in place (no driver call), a shared one is unmapped and replaced.
#[test]
fn ensure_rows_settles_stale_columns_the_reclaimer_has_not_reached() {
    let ops = Arc::new(MockVmm::default());
    let mut p = uniform_pool(ops.clone());
    p.enable_block_recycling(16 * 64);
    let _stalled = p.stall_reclaim();
    p.ensure_rows(0, 24).unwrap(); // 3 private columns, 12 blocks
    p.publish(0, &prompt(9), 4, |_| Ok(())).unwrap(); // column 0 shared
    assert_eq!(ops.creates.load(Ordering::SeqCst), 12);

    p.begin_seq(0);
    assert_eq!(ops.unmaps.load(Ordering::SeqCst), 4, "column 0 swapped out");
    assert_eq!(p.stats().blocks_stale, 8);
    // Column 0 fresh; columns 1–2 private and stale → reused in place.
    p.ensure_rows(0, 24).unwrap();
    assert_eq!(ops.creates.load(Ordering::SeqCst), 16);
    assert_eq!(ops.maps.load(Ordering::SeqCst), 16);
    assert_eq!(ops.unmaps.load(Ordering::SeqCst), 4);
    assert_eq!(p.stats().blocks_kept, 8);
    assert_eq!(p.stats().blocks_stale, 0);
    assert_eq!(p.mapped_rows(0), 24);

    // Publish two columns. Column 0 re-matches the node from the first
    // publish (same first block of tokens), so the window's fresh column-0
    // block stays private; column 1 becomes shared; column 2 stays private.
    p.publish(0, &prompt(17), 4, |_| Ok(())).unwrap();
    p.begin_seq(0);
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst),
        4,
        "private column 0 kept again"
    );
    assert_eq!(p.stats().blocks_kept, 12);
    assert_eq!(p.stats().blocks_stale, 8);
    p.ensure_rows(0, 24).unwrap();
    // column 1 (shared, stale): 4 unmaps + 4 creates + 4 maps; column 2 (private, stale): kept.
    assert_eq!(ops.unmaps.load(Ordering::SeqCst), 8);
    assert_eq!(ops.creates.load(Ordering::SeqCst), 20);
    assert_eq!(ops.maps.load(Ordering::SeqCst), 20);
    assert_eq!(p.stats().blocks_kept, 16);
    assert_eq!(p.stats().blocks_stale, 0);
}

/// An attach hit on a recycled slot drops the mappings in the prefix's columns (the private
/// column 0 and another occupant's stale block) before multi-mapping the shared prefix over
/// the same VAs; the stale column past the prefix is left to the reclaimer.
#[test]
fn try_attach_drops_stale_mappings_before_multi_mapping() {
    let ops = Arc::new(MockVmm::default());
    let mut p = uniform_pool(ops.clone());
    p.enable_block_recycling(16 * 64);
    let _stalled = p.stall_reclaim();
    let pr = prompt(17);
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &pr, 4, |_| Ok(())).unwrap(); // 2 shared columns on seq 0

    p.ensure_rows(1, 24).unwrap(); // seq 1: 3 private columns
    p.begin_seq(1);
    assert_eq!(p.stats().blocks_stale, 8);
    let unmaps = ops.unmaps.load(Ordering::SeqCst);
    let maps = ops.maps.load(Ordering::SeqCst);
    let hit = p.try_attach(1, &pr).unwrap().expect("hit");
    assert_eq!(hit.rows, 16);
    assert_eq!(
        p.stats().blocks_stale,
        4,
        "column 2, past the prefix, stays for the reclaimer"
    );
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst),
        unmaps + 8,
        "column 0 + stale column 1"
    );
    assert_eq!(ops.maps.load(Ordering::SeqCst), maps + 8);
    assert_eq!(p.mapped_rows(1), 16);
}

/// Zero-ref handles past the pool cap are released on the pool thread —
/// here from the cache eviction `begin_seq`'s trim performs.
#[test]
fn deferred_reclaim_releases_evicted_blocks_off_thread() {
    let ops = Arc::new(MockVmm::default());
    let mut p = pool_with_cap(ops.clone(), 64); // cache soft cap: one block
    p.enable_deferred_reclaim();
    p.ensure_rows(0, 9).unwrap(); // 2 columns × 2 tracks
                                  // Column 0 shared: 128 B of cache over a 64 B cap, pinned by the lease.
    p.publish(0, &prompt(9), 4, |_| Ok(())).unwrap();
    assert_eq!(p.stats().cache_blocks, 2);

    p.begin_seq(0); // lease dropped → trim evicts the node; column 1 → stale
    p.sync_reclaim();
    let st = p.stats();
    assert_eq!(st.nodes_evicted, 1);
    assert_eq!(st.blocks_live, 0);
    assert_eq!(ops.unmaps.load(Ordering::SeqCst), 4);
    assert_eq!(ops.releases.load(Ordering::SeqCst), 4);
}

fn strict_ops() -> Arc<MockVmm> {
    let ops = Arc::new(MockVmm::default());
    ops.strict.store(true, Ordering::SeqCst);
    ops
}

/// Every mapping torn down exactly once, and every block handle released exactly once.
fn assert_balanced(ops: &MockVmm) {
    assert_eq!(
        ops.violations.load(Ordering::SeqCst),
        0,
        "a VA mapped twice or unmapped while unmapped"
    );
    assert!(
        ops.mapped.lock().unwrap().is_empty(),
        "a mapping outlived the pool"
    );
    assert_eq!(
        ops.releases.load(Ordering::SeqCst),
        ops.creates.load(Ordering::SeqCst)
    );
}

/// Turn 2 in turn 1's slot: the slot's stale column IS the published block the attach maps
/// there, so it is kept in place (no unmap, no map, refcount unchanged); only the private
/// column 0 `begin_slot` pre-mapped is swapped, and the stale column past the prefix is left to
/// the reclaimer, whose pass then takes it — never the kept, now live, column.
#[test]
fn try_attach_keeps_a_stale_slot_that_already_maps_the_prefix_block() {
    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    p.enable_block_recycling(16 * 64);
    let stalled = p.stall_reclaim();
    let pr = prompt(17);
    p.ensure_rows(0, 24).unwrap(); // 3 private columns x 4 tracks
    p.publish(0, &pr, 4, |_| Ok(())).unwrap(); // columns 0, 1 now shared with the cache
    p.begin_seq(0); // shared column 0 unmapped inline; columns 1 (shared), 2 (private) stale
    assert_eq!(p.stats().blocks_stale, 8);
    p.ensure_rows(0, 1).unwrap(); // begin_slot's fresh private column 0
    let (unmaps, maps) = (
        ops.unmaps.load(Ordering::SeqCst),
        ops.maps.load(Ordering::SeqCst),
    );
    let hit = p.try_attach(0, &pr).unwrap().expect("hit");
    assert_eq!(hit.rows, 16);
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst) - unmaps,
        4,
        "only the private column 0"
    );
    assert_eq!(ops.maps.load(Ordering::SeqCst) - maps, 4, "only column 0");
    assert_eq!(p.stats().blocks_attach_kept, 4, "column 1 kept in place");
    assert_eq!(p.stats().blocks_stale, 4, "column 2 left for the reclaimer");
    assert_eq!(p.mapped_rows(0), 16);
    reclaim_stale(&p.shared, 0);
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst) - unmaps,
        8,
        "the reclaimer took column 2 only"
    );
    assert_eq!(p.stats().blocks_stale, 0);
    assert_eq!(p.mapped_rows(0), 16, "the kept column is still mapped");
    drop(stalled);
    drop(p);
    assert_balanced(&ops);
}

/// The keep path against a live reclaimer thread: every `begin_seq` retires the window to the
/// pool thread, and the attach that follows races it for the stale column holding the prefix
/// block (kept if the attach gets there first, re-mapped if the reclaimer did). Either way no
/// VA is mapped twice or unmapped while unmapped, and every block is released exactly once.
#[test]
fn attach_keep_races_the_reclaimer_without_unmapping_a_live_block() {
    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    p.enable_block_recycling(16 * 64);
    p.enable_deferred_reclaim();
    let pr = prompt(17);
    p.ensure_rows(0, 24).unwrap();
    p.publish(0, &pr, 4, |_| Ok(())).unwrap();
    for _ in 0..200 {
        p.begin_seq(0);
        p.ensure_rows(0, 1).unwrap();
        assert_eq!(p.try_attach(0, &pr).unwrap().expect("hit").rows, 16);
        p.finish_attach(0);
        p.ensure_rows(0, 24).unwrap();
    }
    p.sync_reclaim();
    assert_eq!(ops.violations.load(Ordering::SeqCst), 0);
    assert_eq!(p.stats().blocks_stale, 0);
    assert_eq!(p.mapped_rows(0), 24);
    drop(p);
    assert_balanced(&ops);
}

/// A failed map mid-attach unwinds to an empty window. Unmapped are exactly the slots still
/// mapped (the kept column and the stale column past the prefix included), never a VA the
/// failed map never reached.
#[test]
fn a_failed_attach_unmaps_kept_and_stale_columns_exactly_once() {
    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    p.enable_block_recycling(16 * 64);
    let stalled = p.stall_reclaim();
    let pr = prompt(17);
    p.ensure_rows(0, 24).unwrap();
    p.publish(0, &pr, 4, |_| Ok(())).unwrap();
    p.begin_seq(0);
    p.ensure_rows(0, 1).unwrap();
    ops.fail_maps.store(2, Ordering::SeqCst); // the attach's second map fails; one landed
    assert!(p.try_attach(0, &pr).is_err());
    assert_eq!(ops.violations.load(Ordering::SeqCst), 0);
    assert_eq!(p.mapped_rows(0), 0);
    assert_eq!(p.stats().blocks_stale, 0);
    drop(stalled);
    drop(p);
    assert_balanced(&ops);
}

/// Leaving stale columns past the prefix to the reclaimer holds nothing the retired windows
/// did not: with the reclaimer stalled through 50 grow-recycle-attach rounds on two slots the
/// stale count never exceeds one retired window per slot, and one pass per slot clears it.
#[test]
fn deferred_stale_columns_stay_within_one_window_per_slot() {
    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    p.enable_block_recycling(16 * 64);
    let stalled = p.stall_reclaim();
    let pr = prompt(17);
    p.ensure_rows(0, 17).unwrap();
    p.publish(0, &pr, 4, |_| Ok(())).unwrap();
    let bound = 2 * 4 * 3; // slots x tracks x columns 1..bph
    for round in 0..50 {
        let seq = round % 2;
        p.ensure_rows(seq, 32).unwrap();
        p.begin_seq(seq);
        p.ensure_rows(seq, 1).unwrap();
        if let Some(hit) = p.try_attach(seq, &pr).unwrap() {
            assert_eq!(hit.rows, 16);
            p.finish_attach(seq);
        }
        assert!(
            p.stats().blocks_stale <= bound,
            "round {round}: {}",
            p.stats().blocks_stale
        );
    }
    for seq in 0..2 {
        reclaim_stale(&p.shared, seq);
    }
    assert_eq!(p.stats().blocks_stale, 0);
    drop(stalled);
    drop(p);
    assert_balanced(&ops);
}

/// Seq 0 with 3 private columns, columns 0 and 1 published, request released and its
/// copy-out queued to a stalled reclaimer; returns the generation the job carries.
fn released_with_shared_row_zero(p: &mut VmmKv, pr: &[u32]) -> u64 {
    p.enable_block_recycling(16 * 64);
    p.enable_release_retire();
    p.ensure_rows(0, 24).unwrap();
    p.publish(0, pr, 4, |_| Ok(())).unwrap();
    p.release_prefix(0);
    p.retire_released(0);
    assert!(p.shared.inner.lock().copying[0]);
    p.shared.generation[0].load(Ordering::Acquire)
}

fn spares(p: &VmmKv) -> u32 {
    p.shared.inner.lock().spares
}

/// Bounded [`VmmKv::sync_reclaim`], twice: the jobs queued so far, then the refill a
/// copy-out queues behind them. True once both ran within `limit` each.
fn reclaim_settled_within(p: &VmmKv, limit: std::time::Duration) -> bool {
    let Some(tx) = &p.premap_tx else { return true };
    (0..2).all(|_| {
        let (reply, done) = std::sync::mpsc::channel();
        tx.send(Job::Sync(reply)).is_ok() && done.recv_timeout(limit).is_ok()
    })
}

/// The copy-out gives the cache copies of the released slot's shared row 0 without a single
/// unmap: the next occupant keeps row 0 in place, and another slot attaches the copies.
#[test]
fn release_retire_copies_shared_row_zero_so_admission_keeps_it() {
    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    let stalled = p.stall_reclaim();
    let pr = prompt(17);
    let generation = released_with_shared_row_zero(&mut p, &pr);
    copy_out(&p.shared, 0, generation);
    let st = p.stats();
    assert_eq!(st.blocks_copied_out, 4, "column 0 of every track");
    assert_eq!(ops.copies.load(Ordering::SeqCst), 4);
    assert_eq!(st.cache_blocks, 8);
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst),
        0,
        "copies stay mapped at their copy slot"
    );
    assert!(!p.shared.inner.lock().copying[0]);

    p.begin_seq(0);
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst),
        0,
        "row 0 kept, nothing unmapped inline"
    );
    assert_eq!(p.stats().blocks_kept, 4);
    assert_eq!(p.mapped_rows(0), 8);
    p.ensure_rows(1, 1).unwrap();
    assert_eq!(p.try_attach(1, &pr).unwrap().expect("hit").rows, 16);
    p.finish_attach(1);
    drop(stalled);
    drop(p);
    assert_balanced(&ops);
}

/// Steady state: the cache evicts a copied prefix, its copies become mapped spares, and the
/// next copy-out lands in them with no create, map or unmap.
#[test]
fn release_retire_reuses_evicted_copies_without_driver_calls() {
    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    let stalled = p.stall_reclaim();
    let generation = released_with_shared_row_zero(&mut p, &prompt(17));
    copy_out(&p.shared, 0, generation);
    {
        let mut inner = p.shared.inner.lock();
        while evict_one(&p.shared, &mut inner, false) {}
    }
    assert_eq!(spares(&p), 4);
    assert_eq!(ops.unmaps.load(Ordering::SeqCst), 0);

    p.begin_seq(0);
    p.ensure_rows(0, 24).unwrap();
    let other: Vec<u32> = prompt(17).iter().map(|t| t + 1000).collect();
    p.publish(0, &other, 4, |_| Ok(())).unwrap();
    p.release_prefix(0);
    p.retire_released(0);
    let generation = p.shared.generation[0].load(Ordering::Acquire);
    let calls =
        |ops: &MockVmm| [&ops.creates, &ops.maps, &ops.unmaps].map(|c| c.load(Ordering::SeqCst));
    let before = calls(&ops);
    copy_out(&p.shared, 0, generation);
    assert_eq!(calls(&ops), before, "copy only");
    assert_eq!(ops.copies.load(Ordering::SeqCst), 8);
    assert_eq!(p.stats().blocks_copied_out, 8);
    assert_eq!(spares(&p), 0);
    drop(stalled);
    drop(p);
    assert_balanced(&ops);
}

/// The spare pool: mapped to its per-track target, drained by copy-outs with no refill in
/// between (once empty, a copy-out maps its own targets), refilled back to the target.
#[test]
fn release_retire_spare_pool_exhausts_then_refills() {
    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    p.enable_block_recycling(16 * 64);
    let stalled = p.stall_reclaim();
    p.enable_release_retire();
    refill_spares(&p.shared);
    assert_eq!(spares(&p), 8, "SPARE_COLUMNS per track, 4 tracks");
    for round in 0..3u32 {
        p.begin_seq(0);
        p.ensure_rows(0, 24).unwrap();
        let pr: Vec<u32> = prompt(17).iter().map(|t| t + round * 1000).collect();
        p.publish(0, &pr, 4, |_| Ok(())).unwrap();
        p.release_prefix(0);
        p.retire_released(0);
        let maps = ops.maps.load(Ordering::SeqCst);
        copy_out(&p.shared, 0, p.shared.generation[0].load(Ordering::Acquire));
        let want = if round < 2 { 0 } else { 4 };
        assert_eq!(
            ops.maps.load(Ordering::SeqCst) - maps,
            want,
            "round {round}"
        );
    }
    assert_eq!(p.stats().blocks_copied_out, 12);
    assert_eq!(spares(&p), 0);
    refill_spares(&p.shared);
    assert_eq!(spares(&p), 8);
    assert_eq!(ops.violations.load(Ordering::SeqCst), 0);
    drop(stalled);
    drop(p);
    assert_balanced(&ops);
}

/// Admission arriving while its copy-out is still queued waits for the commit instead of
/// swapping row 0 inline.
#[test]
fn release_retire_admission_waits_for_a_pending_copy_out() {
    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    let stalled = p.stall_reclaim();
    let generation = released_with_shared_row_zero(&mut p, &prompt(17));
    p.shared
        .admission_wait_us
        .store(10_000_000, Ordering::Relaxed);
    let shared = Arc::clone(&p.shared);
    let job = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(20));
        copy_out(&shared, 0, generation);
    });
    p.begin_seq(0);
    job.join().unwrap();
    assert_eq!(p.stats().blocks_copied_out, 4);
    assert_eq!(p.stats().blocks_kept, 4, "row 0 kept after the wait");
    assert_eq!(ops.unmaps.load(Ordering::SeqCst), 0);
    drop(stalled);
    drop(p);
    assert_balanced(&ops);
}

/// CPU model of C1 back-to-back at TP8: 8 pools x 78 tracks, spare pool mapped at enable, every
/// pool thread live. ROCr's shape: vmem calls serialize on one process-wide lock (map, set_access,
/// create, release 15 µs; unmap 120 µs), copies do not (30 µs per block). A 500 ms request, then
/// a 25 ms finish-to-admission gap (35 ms measured). Every admission after a published occupant
/// must find row 0 private on every rank: no rank ever swaps it inline.
#[test]
fn release_retire_c1_model_admission_never_meets_an_uncommitted_rank() {
    let ranks: Vec<(Arc<MockVmm>, VmmKv)> = (0..8)
        .map(|_| {
            let ops = Arc::new(MockVmm::default());
            for (lat, us) in ops.lat_us.iter().zip([15, 120, 30]) {
                lat.store(us, Ordering::Relaxed);
            }
            let geo = VmmGeometry {
                full_layers: (0..78).collect(),
                kvh_full: 1,
                hd_full: 4,
                slide_layers: vec![],
                kvh_slide: 1,
                hd_slide: 4,
                window: 0,
                elem: 2,
                elem_slide: 2,
                max_ctx: 32,
                batch: 2,
            };
            let tensors: Vec<(u32, u32)> = (0..78).map(|layer| (layer, 0)).collect();
            let mut p = VmmKv::new_tensors(ops.clone(), geo, 64, 0, &tensors).expect("pool");
            p.enable_block_recycling(4 * 78 * 64);
            p.enable_deferred_reclaim();
            p.enable_release_retire();
            (ops, p)
        })
        .collect();
    for (_, p) in &ranks {
        p.sync_reclaim();
        assert_eq!(spares(p), 2 * 78, "spare pool mapped at enable");
    }
    let mut worst = std::time::Duration::ZERO;
    for request in 0..8u32 {
        let pr: Vec<u32> = (0..17).map(|i| request * 1000 + i).collect();
        for (rank, (_, p)) in ranks.iter().enumerate() {
            let kept = p.stats().blocks_kept;
            let t = std::time::Instant::now();
            p.begin_seq(0);
            worst = worst.max(t.elapsed());
            if request > 0 {
                assert_eq!(
                    p.stats().blocks_kept - kept,
                    78,
                    "request {request} rank {rank}: row 0 swapped inline"
                );
            }
            p.ensure_rows(0, 24).unwrap();
        }
        for (_, p) in &ranks {
            p.publish(0, &pr, 4, |_| Ok(())).unwrap();
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
        for (_, p) in &ranks {
            p.release_prefix(0);
            p.retire_released(0);
        }
        // The think time, then the reclaimer's turn: a loaded host can starve its thread
        // past 25 ms, which is scheduling, not the admission path under test.
        std::thread::sleep(std::time::Duration::from_millis(25));
        for (rank, (_, p)) in ranks.iter().enumerate() {
            assert!(
                reclaim_settled_within(p, std::time::Duration::from_secs(5)),
                "request {request} rank {rank}: reclaim not settled (5 s per round)"
            );
        }
    }
    println!("C1 model: worst begin_seq across ranks {worst:?}");
    for (ops, p) in ranks {
        p.sync_reclaim();
        assert_eq!(
            p.stats().blocks_copied_out,
            8 * 78,
            "every finish committed on every rank"
        );
        drop(p);
        assert_eq!(
            ops.releases.load(Ordering::SeqCst),
            ops.creates.load(Ordering::SeqCst)
        );
    }
}

/// A full cache (every publish evicts the previous prefix): the evicted copies park as spares,
/// the next copy-out consumes them, so no request queues a spare drop and neither the copy-out
/// nor the refill maps anything. Charging spares to the reuse pool cap (v3) queued a drop for
/// every evicted copy.
#[test]
fn release_retire_full_cache_evictions_feed_the_next_copy_out_without_drops() {
    let ops = strict_ops();
    let geo = VmmGeometry {
        full_layers: vec![0, 1],
        kvh_full: 1,
        hd_full: 4,
        slide_layers: vec![],
        kvh_slide: 1,
        hd_slide: 4,
        window: 0,
        elem: 2,
        elem_slide: 2,
        max_ctx: 32,
        batch: 2,
    };
    // One prefix (2 blocks x 4 tracks + snapshot) fits; the next publish evicts it.
    let mut p = VmmKv::new(ops.clone(), geo, 64, 600).expect("pool");
    p.enable_block_recycling(16 * 64);
    let stalled = p.stall_reclaim();
    p.enable_release_retire();
    refill_spares(&p.shared);
    assert_eq!(spares(&p), 8);
    let drops = |rx: &std::sync::mpsc::Receiver<Job>| {
        rx.try_iter()
            .filter(|job| matches!(job, Job::DropSpare { .. }))
            .count()
    };
    drops(&stalled);
    for request in 0..6u32 {
        p.begin_seq(0);
        p.ensure_rows(0, 24).unwrap();
        let pr: Vec<u32> = prompt(17).iter().map(|t| t + request * 1000).collect();
        p.publish(0, &pr, 4, |_| Ok(())).unwrap();
        p.release_prefix(0);
        p.retire_released(0);
        let maps = ops.maps.load(Ordering::SeqCst);
        copy_out(&p.shared, 0, p.shared.generation[0].load(Ordering::Acquire));
        refill_spares(&p.shared);
        let (queued, mapped) = (drops(&stalled), ops.maps.load(Ordering::SeqCst) - maps);
        if request >= 1 {
            assert!(
                p.stats().nodes_evicted > 0,
                "request {request}: the cache must be full"
            );
            assert_eq!(queued, 0, "request {request}: spare drops queued");
            assert_eq!(mapped, 0, "request {request}: copy-out or refill mapped");
        }
    }
    assert_eq!(p.stats().blocks_copied_out, 6 * 4);
    assert_eq!(p.stats().spares_dropped, 0);
    drop(stalled);
    drop(p);
    assert_balanced(&ops);
}

/// The 4096 C1 cost of slotclear-t4-arms4-v4r on CPU: copied (8192-like) prefixes fill the cache, then
/// snapshot-only (4096-like, below one block) publishes evict them. No copy-out runs to consume the
/// returned copies, so once the one-column slack is used every evicted copied prefix queues one drop per
/// track (78 per rank in production: 1638 drops per rank over that cell = 21 prefixes).
#[test]
fn release_retire_snapshot_only_publishes_drop_the_copies_they_evict() {
    let ops = strict_ops();
    let geo = VmmGeometry {
        full_layers: vec![0, 1],
        kvh_full: 1,
        hd_full: 4,
        slide_layers: vec![],
        kvh_slide: 1,
        hd_slide: 4,
        window: 0,
        elem: 2,
        elem_slide: 2,
        max_ctx: 32,
        batch: 2,
    };
    // Three copied prefixes (2 blocks x 4 tracks + snapshot, 516 B each) fit under 1600 B.
    let mut p = VmmKv::new(ops.clone(), geo, 64, 1600).expect("pool");
    p.enable_block_recycling(16 * 64);
    let stalled = p.stall_reclaim();
    p.enable_release_retire();
    refill_spares(&p.shared);
    let drops = |rx: &std::sync::mpsc::Receiver<Job>| {
        rx.try_iter()
            .filter(|job| matches!(job, Job::DropSpare { .. }))
            .count()
    };
    for request in 0..3u32 {
        p.begin_seq(0);
        p.ensure_rows(0, 24).unwrap();
        let pr: Vec<u32> = prompt(17).iter().map(|t| t + request * 1000).collect();
        p.publish(0, &pr, 4, |_| Ok(())).unwrap();
        p.release_prefix(0);
        p.retire_released(0);
        copy_out(&p.shared, 0, p.shared.generation[0].load(Ordering::Acquire));
        refill_spares(&p.shared);
    }
    assert_eq!(p.stats().blocks_copied_out, 12);
    assert_eq!(spares(&p), 8);
    drops(&stalled);
    let mut per_publish = Vec::new();
    for request in 0..3u32 {
        p.begin_seq(1);
        p.ensure_rows(1, 8).unwrap();
        let tokens: Vec<u32> = (0..8).map(|i| 50_000 + request * 100 + i).collect();
        p.publish_at(1, &tokens, 7, 520, |_| Ok(())).unwrap();
        p.release_prefix(1);
        p.retire_released(1);
        copy_out(&p.shared, 1, p.shared.generation[1].load(Ordering::Acquire));
        per_publish.push(drops(&stalled));
    }
    assert_eq!(
        p.stats().blocks_copied_out,
        12,
        "snapshot-only publishes copy nothing"
    );
    assert_eq!(
        per_publish,
        vec![0, 4, 4],
        "slack column first, then one drop per track per evicted prefix"
    );
    drop(stalled);
    drop(p);
    assert_balanced(&ops);
}

/// A publish flush holds an engine section: a spare drop already queued does not unmap until it ends.
#[test]
fn release_retire_spare_drop_waits_for_the_publish_section() {
    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    let stalled = p.stall_reclaim();
    let generation = released_with_shared_row_zero(&mut p, &prompt(17));
    refill_spares(&p.shared);
    copy_out(&p.shared, 0, generation);
    {
        let mut inner = p.shared.inner.lock();
        while evict_one(&p.shared, &mut inner, false) {}
    }
    assert_eq!(spares(&p), 8);
    // Pool cap to zero: the spare cap falls to one per track (4), so every drop proceeds.
    p.shared.pool_cap.store(0, Ordering::Relaxed);
    let (track, slot) = {
        let inner = p.shared.inner.lock();
        (0..inner.tracks.len())
            .find_map(|t| {
                let slots = inner.tracks[t].copy.first()?;
                let i = slots
                    .1
                    .iter()
                    .position(|s| matches!(s, CopySlot::Spare(_)))?;
                Some((t, i as u32))
            })
            .expect("a spare")
    };
    let unmaps = ops.unmaps.load(Ordering::SeqCst);
    let section = EngineSection::enter();
    let shared = Arc::clone(&p.shared);
    let job = std::thread::spawn(move || drop_spare(&shared, track, slot));
    std::thread::sleep(std::time::Duration::from_millis(30));
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst),
        unmaps,
        "drop unmapped inside the section"
    );
    drop(section);
    job.join().unwrap();
    assert_eq!(ops.unmaps.load(Ordering::SeqCst), unmaps + 1);
    assert_eq!(p.stats().spares_dropped, 1);
    drop(stalled);
    drop(p);
    assert_balanced(&ops);
}

/// Copies run with the pool lock released, so publish / ensure_rows / map-ahead never wait on
/// them; a `begin_seq` racing a chunk in flight waits it out before its inline swap unmaps the
/// source, and the job's next chunk and its commit see the new generation.
#[test]
fn release_retire_copies_off_the_pool_lock_and_admission_waits_out_the_chunk() {
    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    let stalled = p.stall_reclaim();
    let generation = released_with_shared_row_zero(&mut p, &prompt(17));
    p.shared.admission_wait_us.store(0, Ordering::Relaxed);
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (shared, mock) = (Arc::clone(&p.shared), Arc::clone(&ops));
    *ops.copy_hook.lock().unwrap() = Some(Box::new(move |src| {
        entered_tx.send(shared.inner.try_lock().is_some()).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(
            mock.mapped.lock().unwrap().contains(&src),
            "copy source unmapped mid-copy"
        );
    }));
    let shared = Arc::clone(&p.shared);
    let job = std::thread::spawn(move || copy_out(&shared, 0, generation));
    assert!(entered_rx.recv().unwrap(), "pool lock held during the copy");
    p.begin_seq(0);
    job.join().expect("copy source stayed mapped");
    assert_eq!(p.stats().blocks_copied_out, 0, "the new generation won");
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst),
        4,
        "shared row 0 swapped inline after the chunk"
    );
    assert_eq!(spares(&p), 4);
    assert!(!p.shared.inner.lock().copy_reading[0]);
    drop(stalled);
    drop(p);
    assert_balanced(&ops);
}

/// Re-admitted before the job runs: `begin_seq` swaps the shared row 0 inline as without the
/// knob, and the job, carrying the old generation, does nothing.
#[test]
fn release_retire_job_is_a_no_op_once_the_slot_is_readmitted() {
    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    let stalled = p.stall_reclaim();
    let pr = prompt(17);
    let generation = released_with_shared_row_zero(&mut p, &pr);
    p.begin_seq(0);
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst),
        4,
        "shared row 0 unmapped inline"
    );
    p.ensure_rows(0, 1).unwrap();
    let calls = (
        ops.maps.load(Ordering::SeqCst),
        ops.unmaps.load(Ordering::SeqCst),
    );
    copy_out(&p.shared, 0, generation);
    assert_eq!(
        (
            ops.maps.load(Ordering::SeqCst),
            ops.unmaps.load(Ordering::SeqCst)
        ),
        calls
    );
    assert_eq!(ops.copies.load(Ordering::SeqCst), 0);
    assert_eq!(p.stats().blocks_copied_out, 0);
    assert!(!p.shared.inner.lock().copying[0]);
    drop(stalled);
    drop(p);
    assert_balanced(&ops);
}

/// A new occupant beginning between the job's maps and its copy: the copy re-checks the
/// generation under the pool lock, copies and commits nothing, and keeps its targets as spares.
#[test]
fn release_retire_discards_the_copy_when_a_new_occupant_begins_mid_job() {
    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    let stalled = p.stall_reclaim();
    let pr = prompt(17);
    let generation = released_with_shared_row_zero(&mut p, &pr);
    let shared = Arc::clone(&p.shared);
    *ops.map_hook.lock().unwrap() = Some(Box::new(move || {
        shared.generation[0].fetch_add(1, Ordering::Release);
    }));
    copy_out(&p.shared, 0, generation);
    let st = p.stats();
    assert_eq!(ops.copies.load(Ordering::SeqCst), 0);
    assert_eq!(st.blocks_copied_out, 0);
    assert_eq!(st.cache_blocks, 8);
    assert_eq!(
        spares(&p),
        4,
        "the unused copy targets stay mapped as spares"
    );
    assert_eq!(ops.unmaps.load(Ordering::SeqCst), 0);
    p.begin_seq(0);
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst),
        4,
        "shared row 0 inline, as without the knob"
    );
    drop(stalled);
    drop(p);
    assert_balanced(&ops);
}

/// Another slot attached the prefix before the job ran: row 0 is mapped by two windows, so it
/// is not the released slot's to take, and admission swaps it inline as before.
#[test]
fn release_retire_skips_row_zero_another_attached_slot_still_maps() {
    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    let stalled = p.stall_reclaim();
    let pr = prompt(17);
    p.enable_block_recycling(16 * 64);
    p.enable_release_retire();
    p.ensure_rows(0, 24).unwrap();
    p.publish(0, &pr, 4, |_| Ok(())).unwrap();
    p.ensure_rows(1, 1).unwrap();
    assert_eq!(p.try_attach(1, &pr).unwrap().expect("hit").rows, 16);
    p.finish_attach(1);
    p.release_prefix(0);
    p.retire_released(0);
    let generation = p.shared.generation[0].load(Ordering::Acquire);
    copy_out(&p.shared, 0, generation);
    assert_eq!(ops.copies.load(Ordering::SeqCst), 0);
    assert_eq!(p.stats().blocks_copied_out, 0);
    let unmaps = ops.unmaps.load(Ordering::SeqCst);
    p.begin_seq(0);
    assert_eq!(ops.unmaps.load(Ordering::SeqCst), unmaps + 4);
    drop(stalled);
    drop(p);
    assert_balanced(&ops);
}

/// Turn 2 in turn 1's slot after a copy-out: the attach maps the copies over the kept private
/// row 0 and still keeps the stale column that is the published block itself.
#[test]
fn release_retire_then_same_slot_attach_remaps_only_row_zero() {
    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    let stalled = p.stall_reclaim();
    let pr = prompt(17);
    let generation = released_with_shared_row_zero(&mut p, &pr);
    copy_out(&p.shared, 0, generation);
    p.begin_seq(0);
    let (maps, unmaps) = (
        ops.maps.load(Ordering::SeqCst),
        ops.unmaps.load(Ordering::SeqCst),
    );
    assert_eq!(p.try_attach(0, &pr).unwrap().expect("hit").rows, 16);
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst) - unmaps,
        4,
        "the private row 0"
    );
    assert_eq!(ops.maps.load(Ordering::SeqCst) - maps, 4, "the copies");
    assert_eq!(p.stats().blocks_attach_kept, 4, "column 1 kept in place");
    p.finish_attach(0);
    reclaim_stale(&p.shared, 0);
    assert_eq!(p.stats().blocks_stale, 0);
    drop(stalled);
    drop(p);
    assert_balanced(&ops);
}

/// Eviction before the commit (the prefix is gone, nothing commits, the released slot's row 0
/// became private through the eviction itself) and pressure eviction after it (the copies
/// are the cache's only references and park in the pool).
#[test]
fn release_retire_survives_eviction_during_and_after_the_copy() {
    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    let stalled = p.stall_reclaim();
    let pr = prompt(17);
    let generation = released_with_shared_row_zero(&mut p, &pr);
    let shared = Arc::clone(&p.shared);
    *ops.map_hook.lock().unwrap() = Some(Box::new(move || {
        let mut inner = shared.inner.lock();
        while evict_one(&shared, &mut inner, false) {}
    }));
    copy_out(&p.shared, 0, generation);
    let st = p.stats();
    assert_eq!(st.blocks_copied_out, 0);
    assert_eq!(st.cache_blocks, 0);
    assert_eq!(spares(&p), 4);
    let unmaps = ops.unmaps.load(Ordering::SeqCst);
    p.begin_seq(0);
    assert_eq!(
        ops.unmaps.load(Ordering::SeqCst),
        unmaps,
        "row 0 private after the eviction"
    );
    drop(stalled);
    drop(p);
    assert_balanced(&ops);

    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    let stalled = p.stall_reclaim();
    let generation = released_with_shared_row_zero(&mut p, &pr);
    copy_out(&p.shared, 0, generation);
    assert_eq!(p.stats().blocks_copied_out, 4);
    *ops.free_bytes.lock().unwrap() = Some(0);
    p.enable_pressure_eviction(1);
    p.begin_seq(0);
    let st = p.stats();
    assert_eq!(st.cache_blocks, 0);
    assert!(st.nodes_evicted >= 2);
    assert_eq!(st.blocks_kept, 4, "row 0 still the slot's own");
    assert_eq!(spares(&p), 4, "the evicted copies stay mapped as spares");
    drop(stalled);
    drop(p);
    assert_balanced(&ops);
}

/// The copy-out against a live reclaimer thread, racing admission, attach, regrowth and spare
/// trimming on two slots (a 4-block pool cap forces `DropSpare`): no VA mapped twice or
/// unmapped while unmapped, every block released exactly once.
#[test]
fn release_retire_races_admission_attach_and_the_reclaimer() {
    let ops = strict_ops();
    let mut p = uniform_pool(ops.clone());
    p.enable_block_recycling(4 * 64);
    p.enable_deferred_reclaim();
    p.enable_release_retire();
    let pr = prompt(17);
    p.ensure_rows(0, 24).unwrap();
    p.publish(0, &pr, 4, |_| Ok(())).unwrap();
    for round in 0..400 {
        let seq = round % 2;
        p.release_prefix(seq);
        p.retire_released(seq);
        if round % 3 == 0 {
            p.sync_reclaim();
        }
        p.begin_seq(seq);
        p.ensure_rows(seq, 1).unwrap();
        if let Some(hit) = p.try_attach(seq, &pr).unwrap() {
            assert_eq!(hit.rows, 16);
            p.finish_attach(seq);
        }
        p.ensure_rows(seq, 24).unwrap();
    }
    p.sync_reclaim();
    assert_eq!(ops.violations.load(Ordering::SeqCst), 0);
    drop(p);
    assert_balanced(&ops);
}

#[test]
fn hash_blocks_covers_whole_blocks_and_chains_changes() {
    for rows in [16, 127, 128, 129, 2048] {
        let mut ids = prompt(3 * rows + 1);
        let hashes = hash_blocks(&ids, rows as u32);
        assert_eq!(hashes.len(), 3);
        assert_eq!(hash_blocks(&ids[..2 * rows], rows as u32), hashes[..2]);
        ids[3 * rows] ^= 1;
        assert_eq!(hash_blocks(&ids, rows as u32), hashes);
        for offset in [0, rows / 2, rows - 1] {
            ids[rows + offset] ^= 1 << 24;
            let changed = hash_blocks(&ids, rows as u32);
            assert_eq!(changed[0], hashes[0]);
            assert_ne!(changed[1], hashes[1]);
            assert_ne!(changed[2], hashes[2]);
            ids[rows + offset] ^= 1 << 24;
        }
    }
}

#[test]
fn hash_blocks_is_chained_and_positional() {
    let a = hash_blocks(&prompt(32), 8);
    assert_eq!(a.len(), 4);
    // Same block content at a different position must hash differently
    // (chained), so the radix can never alias positions.
    let mut two = prompt(8);
    two.extend(prompt(8));
    let b = hash_blocks(&two, 8);
    assert_eq!(b[0], a[0]);
    assert_ne!(b[1], a[1]);
}

#[test]
fn test_vmm_slab_hibernate_awaken_preserves_va() {
    let ops = Arc::new(MockVmm::default());
    let slab_bytes = 1024 * 1024;
    let slab = VmmSlab::new(ops.clone(), slab_bytes, 256 * 1024).expect("slab creation");
    let initial_va = slab.base();
    assert_ne!(initial_va, 0);
    assert!(!slab.is_hibernated());
    slab.wait_mapped(slab_bytes).expect("wait mapped");

    let freed = slab.hibernate().expect("hibernate");
    assert!(freed >= slab_bytes);
    assert!(slab.is_hibernated());
    assert_eq!(
        slab.base(),
        initial_va,
        "VA reservation must not change during hibernation"
    );

    slab.awaken(256 * 1024).expect("awaken");
    assert!(!slab.is_hibernated());
    assert_eq!(
        slab.base(),
        initial_va,
        "VA reservation must not change after awaken"
    );
    slab.wait_mapped(slab_bytes)
        .expect("wait mapped after awaken");
}

#[test]
fn test_vmm_kv_evict_all_preserves_tracks() {
    let ops = Arc::new(MockVmm::default());
    let p = pool(ops.clone());
    p.ensure_rows(0, 16).expect("ensure rows");
    assert!(p.mapped_rows(0) >= 16);
    p.evict_all();
    assert_eq!(p.mapped_rows(0), 0);
    // After evict_all, tracks remain intact and new rows can be mapped at same tracks
    p.ensure_rows(0, 16).expect("ensure rows after evict_all");
    assert!(p.mapped_rows(0) >= 16);
}
