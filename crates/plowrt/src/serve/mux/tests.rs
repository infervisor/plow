/// The reported defect: a stop string split across two deltas leaked its own prefix.
///
/// With stop "STOP" and deltas "abcST" then "OPdef", the match is only findable on the
/// second — by which time "abcST" has been sent. `stop_prefix_held` is what withholds the
/// "ST" so the client sees "abc".
#[test]
fn speech_overlay_index_is_chunk_relative_and_compacted() {
    // Audio rows at prompt positions 3..9 of a prompt chunked 4 rows at a time.
    let pos: Vec<u32> = (3..9).collect();
    let mut index = Vec::new();
    assert_eq!(
        speech_overlay_index(&pos, 0, 4, u32::MAX, &mut index),
        (0, 1)
    );
    assert_eq!(index, [u32::MAX, u32::MAX, u32::MAX, 0]);
    assert_eq!(
        speech_overlay_index(&pos, 4, 4, u32::MAX, &mut index),
        (1, 5)
    );
    assert_eq!(index, [0, 1, 2, 3]);
    assert_eq!(
        speech_overlay_index(&pos, 8, 4, u32::MAX, &mut index),
        (5, 6)
    );
    assert_eq!(index, [0, u32::MAX, u32::MAX, u32::MAX]);
    assert_eq!(
        speech_overlay_index(&pos, 12, 4, u32::MAX, &mut index),
        (6, 6)
    );
    assert!(index.iter().all(|&i| i == u32::MAX));
    // A cloning prompt's reference frames keep their frame embedding.
    assert_eq!(
        speech_overlay_index(&pos, 8, 4, OVERLAY_KEEP, &mut index),
        (5, 6)
    );
    assert_eq!(index, [0, OVERLAY_KEEP, OVERLAY_KEEP, OVERLAY_KEEP]);
}

#[cfg(feature = "cuda")]
#[test]
fn raw_token_jobs_stream_ids_without_text() {
    let (mut slot, mut rx) = prefill_test_slot();
    slot.as_mut().unwrap().raw_tokens = true;
    let bundle = prefill_test_bundle("raw-tokens");
    let mut n = 0;
    assert!(!handle_produced_token(
        &mut slot,
        &None,
        &bundle,
        104,
        1,
        &mut n,
        Some(&[])
    ));
    match rx.try_recv().unwrap() {
        StreamChunk::Token { id, text, .. } => assert_eq!((id, text.as_str()), (104, "")),
        _ => panic!("expected a token"),
    }
}

#[test]
fn a_stop_string_split_across_deltas_does_not_leak_its_prefix() {
    let stops = vec!["STOP".to_string()];
    // First delta: no match yet, but "ST" is a live prefix and must be held back.
    assert_eq!(super::earliest_stop_cut("abcST", 0, 5, &stops), None);
    assert_eq!(super::stop_prefix_held("abcST", &stops, 5), 2);
    // Second delta completes it: nothing of "OPdef" survives.
    assert_eq!(
        super::earliest_stop_cut("abcSTOPdef", 5, 5, &stops),
        Some(0)
    );
}

#[cfg(feature = "cuda")]
#[test]
fn co_scheduled_prefill_rows_never_collapse_to_one_token() {
    // No prefill object (`pf_max_rows() == 0`) with interleaving unbounded:
    // the bound has to come from the decode-only cap, not from 1.
    assert_eq!(
        super::co_sched_prefill_rows(0, usize::MAX),
        super::CO_SCHED_DECODE_ONLY_ROWS
    );
    // A tighter interleave setting still wins.
    assert_eq!(super::co_sched_prefill_rows(0, 32), 32);
    // With a prefill object, one bucket's rows, capped by interleave.
    assert_eq!(super::co_sched_prefill_rows(8192, usize::MAX), 8192);
    assert_eq!(super::co_sched_prefill_rows(8192, 512), 512);
    // Never zero: the caller uses this as a chunk width.
    assert_eq!(super::co_sched_prefill_rows(0, 0), 1);
}

/// `trim_for_riders` before any rung is measured.
#[cfg(feature = "cuda")]
fn unmeasured_trim(
    bucket: usize,
    spilled: usize,
    decode: usize,
    rows: usize,
    beyond: usize,
) -> bool {
    super::trim_for_riders(bucket, spilled, decode, rows, beyond, |_| None)
}

#[cfg(feature = "cuda")]
#[test]
fn riders_trim_wide_launches_that_spill_a_rung() {
    assert!(unmeasured_trim(4096, 4160, 63, 4096, 4096));
    assert!(unmeasured_trim(1024, 1088, 1, 1024, 1024));
    assert!(
        unmeasured_trim(4224, 8192, 3, 4224, 0),
        "a wide spill costs more than a tail"
    );
    assert!(
        !unmeasured_trim(4096, 4096, 63, 4000, 0),
        "riders fit the bucket"
    );
    assert!(!unmeasured_trim(4096, 4160, 0, 4096, 0));
    assert!(
        !unmeasured_trim(128, 256, 63, 128, 0),
        "a narrow spill beats a tail launch"
    );
    assert!(
        !unmeasured_trim(1024, 1088, 3, 1024, 0),
        "no waiting row would join the tail"
    );
    assert!(
        unmeasured_trim(1024, 1088, 3, 1024, 600),
        "the tail joins waiting rows"
    );
    // The 128/1024/4096 ladder: 16 riders on a full 1024 launch spill into 4096 (the
    // pack budget would have planned [1024, 128] and reported no spill).
    assert!(unmeasured_trim(1024, 4096, 16, 1024, 3072));
    assert!(
        unmeasured_trim(1024, 4096, 16, 1024, 0),
        "a 3072-row spill beats a tail launch"
    );
    assert!(
        unmeasured_trim(1024, usize::MAX, 16, 1024, 0),
        "no bucket holds the riders"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn a_rider_spill_is_judged_on_the_rung_the_launch_runs() {
    let ladder = [
        128, 256, 512, 1024, 1088, 1152, 2048, 2112, 4096, 4160, 4224, 8192,
    ];
    let cover = |rows| crate::exec::gpu::cover_rung(ladder.iter().copied(), rows);
    // 4224 prompt rows + 60 riders run the 8192 rung (the cheapest cover's first launch,
    // 4160, is narrower than the rows): the riders are trimmed into the next launch.
    assert_eq!(cover(4224 + 60), 8192);
    assert!(unmeasured_trim(4224, cover(4224 + 60), 60, 4224, 0));
    // 2112 + 20 riders spill to 4096, 1152 + 10 to 2048.
    assert!(unmeasured_trim(2112, cover(2112 + 20), 20, 2112, 0));
    assert!(unmeasured_trim(1152, cover(1152 + 10), 10, 1152, 600));
    // Riders that fit the bucket keep it.
    assert_eq!(cover(1100 + 10), 1152);
    assert!(!unmeasured_trim(1152, cover(1100 + 10), 10, 1100, 0));
    assert_eq!(cover(9000), 8192);
    assert_eq!(crate::exec::gpu::cover_rung(std::iter::empty(), 10), 0);
    // A spilled rung below the bucket is not an underflow.
    assert!(!unmeasured_trim(1152, 128, 10, 1152, 0));
}

#[cfg(feature = "cuda")]
#[test]
fn a_measured_spill_trims_only_when_it_costs_more_than_the_tail() {
    let cover = |ladder: &'static [usize]| {
        move |rows| crate::exec::gpu::cover_rung(ladder.iter().copied(), rows)
    };
    // Qwen3.8-27B FP8 on H100 (prod mix): 128 / 1024 rungs at 31 / 80 ms. 128 prompt rows + 3
    // riders spill to 1024: 49 ms more than a lone 3-row tail launch of 31 ms.
    let qwen = cover(&[128, 1024, 4096, 8192]);
    let qwen_ms = |r| match qwen(r) {
        128 => Some(31.0),
        1024 => Some(80.0),
        _ => None,
    };
    assert!(super::trim_for_riders(
        128,
        qwen(128 + 3),
        3,
        128,
        0,
        qwen_ms
    ));
    assert!(
        unmeasured_trim(128, qwen(128 + 3), 3, 128, 0),
        "an 896-row spill"
    );
    // 26B at C4: 1024 + 3 riders in 1088 (32.6 ms) beats 1021 rows (31.1 ms) + a lone tail (16 ms).
    let g26 = cover(&[
        128, 256, 512, 1024, 1088, 1152, 2048, 2112, 4096, 4160, 4224, 8192,
    ]);
    let g26_ms = |r| match g26(r) {
        128 => Some(16.0),
        1024 => Some(31.1),
        1088 => Some(32.6),
        4096 => Some(117.1),
        4160 => Some(127.0),
        _ => None,
    };
    assert!(!super::trim_for_riders(
        1024,
        g26(1024 + 3),
        3,
        1024,
        0,
        g26_ms
    ));
    // Narrow spills keep the row rule whatever was measured.
    let g26_cheap_dense = |r| match g26(r) {
        128 => Some(16.0),
        256 => Some(18.0),
        _ => None,
    };
    assert!(!super::trim_for_riders(
        128,
        g26(128 + 3),
        3,
        128,
        600,
        g26_cheap_dense
    ));
    assert!(!unmeasured_trim(128, g26(128 + 3), 3, 128, 600));
    assert!(super::trim_for_riders(
        4096,
        g26(4096 + 63),
        63,
        4096,
        4096,
        g26_ms
    ));
    assert!(super::trim_for_riders(1024, 1088, 3, 1024, 600, |r| (r
        >= 1024)
        .then_some(31.1)));
    // A bucket of the cost rows or more keeps the row rule whatever was measured: Gemma-4-12B's
    // 512 + riders in 1024 trims (a wide spill) even when 1024 measured as cheap as 512.
    assert!(super::trim_for_riders(512, 1024, 3, 512, 0, |r| Some(
        if r > 512 { 20.0 } else { 19.9 }
    )));
    // A wide spill of equal cost to its lone tail keeps the spill.
    assert!(!super::trim_for_riders(128, 1024, 3, 128, 0, |r| Some(
        if r > 128 { 62.0 } else { 31.0 }
    )));
    // A wide spill with an unmeasured rung trims.
    assert!(super::trim_for_riders(128, 1024, 3, 128, 0, |r| (r
        >= 1024)
        .then_some(80.0)));
}

/// Every Gemma packet's ladder (E4B, 12B, 26B) decides every bucket / spill pair exactly as the
/// row rule did before measured rung costs, whatever the measurements say.
#[cfg(feature = "cuda")]
#[test]
fn gemma_ladders_keep_the_row_rule_for_every_bucket_and_spill() {
    fn row_rule(bucket: usize, spilled: usize, decode: usize, rows: usize, beyond: usize) -> bool {
        let cost = super::pf_chunk_cost_rows();
        let tail = (rows + decode).saturating_sub(bucket);
        let lone_tail = tail + beyond < cost && spilled.saturating_sub(bucket) < cost;
        decode > 0 && spilled > bucket && bucket >= cost && !lone_tail
    }
    let ladders: [(&[usize], usize); 2] = [
        (&[64, 128, 256, 512, 1024, 2048, 4096, 8192], 128),
        (
            &[
                128, 256, 512, 1024, 1088, 1152, 2048, 2112, 4096, 4160, 4224, 8192,
            ],
            128,
        ),
    ];
    let costs: [&dyn Fn(usize) -> Option<f64>; 4] =
        [&|_| None, &|_| Some(10.0), &|r| Some(r as f64), &|r| {
            Some(1e6 / r as f64)
        }];
    let mut checked = 0usize;
    for (ladder, decode_max) in ladders {
        let cover = |rows| crate::exec::gpu::cover_rung(ladder.iter().copied(), rows);
        for &bucket in ladder {
            for decode in 1..=decode_max {
                for rows in [1, bucket / 2, bucket - decode.min(bucket - 1), bucket] {
                    let spilled = cover(rows.min(bucket) + decode);
                    for beyond in [0, 1, 100, 511, 512, 4096] {
                        let want = row_rule(bucket, spilled, decode, rows, beyond);
                        for cost in costs {
                            assert_eq!(
                                super::trim_for_riders(bucket, spilled, decode, rows, beyond, |r| {
                                    cost(cover(r))
                                }),
                                want,
                                "bucket {bucket} spilled {spilled} decode {decode} rows {rows} beyond {beyond}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 10_000);
    // A planned pack is never cut on these ladders.
    for (ladder, decode_max) in ladders {
        let cover = |rows| crate::exec::gpu::cover_rung(ladder.iter().copied(), rows);
        for rows in 1..=8192 {
            for decode in 1..=decode_max {
                for beyond in [0, 512, 4096] {
                    for cost in costs {
                        assert_eq!(
                            super::rider_cut(rows, decode, beyond, cover, |r| cost(cover(r))),
                            0,
                            "rows {rows} decode {decode} beyond {beyond}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn a_planned_pack_leaves_its_riders_room_when_the_spill_costs_more() {
    let ladder = [128, 1024, 4096, 8192];
    let cover = |rows| crate::exec::gpu::cover_rung(ladder.iter().copied(), rows);
    let ms = |r| match cover(r) {
        128 => Some(31.0),
        1024 => Some(80.0),
        _ => None,
    };
    // 128 planned rows + 1 rider: one row waits for the next launch.
    assert_eq!(super::rider_cut(128, 1, 0, cover, ms), 1);
    assert_eq!(super::rider_cut(126, 3, 900, cover, ms), 1);
    assert_eq!(super::rider_cut(100, 3, 0, cover, ms), 0, "the riders fit");
    assert_eq!(
        super::rider_cut(10, 200, 0, cover, ms),
        0,
        "a cut would empty the pack"
    );
    // A cheap spill rung keeps the pack whole.
    let dense = [128, 256, 1024, 1088];
    let dcover = |rows| crate::exec::gpu::cover_rung(dense.iter().copied(), rows);
    let dms = |r| match dcover(r) {
        128 => Some(16.0),
        1024 => Some(31.1),
        1088 => Some(32.6),
        _ => None,
    };
    assert_eq!(super::rider_cut(1024, 3, 0, dcover, dms), 0);
    // The cut walks back across spans.
    let mut pack = vec![(0, 0, 126), (1, 0, 2)];
    super::cut_pack_tail(&mut pack, 3);
    assert_eq!(pack, vec![(0, 0, 125)]);
    let mut pack = vec![(0, 0, 120), (1, 64, 8)];
    super::cut_pack_tail(&mut pack, 1);
    assert_eq!(pack, vec![(0, 0, 120), (1, 64, 7)]);
}

#[cfg(feature = "cuda")]
#[test]
fn admission_room_under_the_itl_budget_is_the_budget_rung() {
    // 1000 rows admitted and 4 riders: an unbudgeted 8192-row launch still has room for a
    // 3000-row prompt; the budget's 1152-row launch does not, so its admission waits for the
    // launch's host window instead of running in front of it.
    let unbudgeted = super::AdmitRoom::new(1000, super::admit_launch_rows(8192, None), 4);
    assert!(unbudgeted.fits(3000));
    let budgeted = super::AdmitRoom::new(1000, super::admit_launch_rows(8192, Some(1152)), 4);
    assert!(!budgeted.fits(3000));
    assert!(budgeted.fits(148));
    assert_eq!(super::admit_launch_rows(1024, Some(2048)), 1024);
    // Nothing admitted yet: the first admission always runs before the launch.
    assert!(super::AdmitRoom::new(0, 1152, 4).fits(6000));
}

#[cfg(feature = "cuda")]
#[test]
fn a_prompt_longer_than_its_chunk_is_admitted_when_its_slice_fits() {
    // 900 rows ready in a 1152-row launch with 4 riders leave 248: a 6000-row prompt sends
    // only its 128-row chunk into this launch, so it is admitted in front of it.
    let room = super::AdmitRoom::new(900, 1152, 4);
    assert!(room.fits_prompt(6000, 128));
    assert!(!room.fits(6000));
    assert!(
        !room.fits_prompt(6000, 512),
        "a 512-row slice does not fit 248 rows"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn ride_cost_takes_the_measured_admissions_out_of_the_launch() {
    use super::{ride_launch_ms, WindowMode, WindowTime};
    let w = |admit_ms, mode| Some(WindowTime { admit_ms, mode });
    assert_eq!(ride_launch_ms(30.0, None), Some(30.0));
    assert_eq!(
        ride_launch_ms(42.0, w(12.0, WindowMode::Serial)),
        Some(30.0)
    );
    assert_eq!(ride_launch_ms(5.0, w(12.0, WindowMode::Serial)), Some(0.0));
    assert_eq!(
        ride_launch_ms(30.0, w(12.0, WindowMode::Hidden)),
        Some(30.0)
    );
    assert_eq!(ride_launch_ms(40.0, w(35.0, WindowMode::Overran)), None);
}

#[cfg(feature = "cuda")]
#[test]
fn overflow_counts_waiting_rows_once_every_reachable_slot_is_full() {
    use super::overflow_rows;
    let occ = |full: usize, cap: usize| (0..cap).map(move |i| i < full);
    // (a) The ladder tops out at 64 of 128 slots: slots 0..64 full and a queue is overload.
    assert_eq!(
        overflow_rows(occ(64, 128), 64, [3000, 2000].into_iter()),
        5000
    );
    // (b) A rung hold at 32 below the 64 ceiling: slots 32..64 are still reachable.
    assert_eq!(overflow_rows(occ(32, 128), 64, [3000].into_iter()), 0);
    // (c) No controller: the ceiling is every slot, as before.
    assert_eq!(overflow_rows(occ(127, 128), 128, [3000].into_iter()), 0);
    assert_eq!(overflow_rows(occ(128, 128), 128, [3000].into_iter()), 3000);
    assert_eq!(overflow_rows(occ(4, 4), 4, std::iter::empty()), 0);
}

#[test]
fn codel_queue_guard_ignores_brief_spikes_and_recovers_with_hysteresis() {
    let mut g = CodelQueueGuard::new(6_000.0);
    let t0 = Instant::now();
    // Normal traffic or deep short burst (< 2s sojourn): never sheds.
    assert!(!g.update(t0, 6_500.0, 120, 32, 32, 128));
    assert!(!g.update(
        t0 + std::time::Duration::from_millis(1_500),
        7_000.0,
        120,
        32,
        32,
        128
    ));
    // Brief dip clears sojourn timer.
    assert!(!g.update(
        t0 + std::time::Duration::from_millis(1_800),
        4_000.0,
        120,
        32,
        32,
        128
    ));
    assert!(!g.update(
        t0 + std::time::Duration::from_millis(3_000),
        6_500.0,
        120,
        32,
        32,
        128
    ));
    // Small queue (< admission) never sheds even if one slow prompt waits.
    assert!(!g.update(
        t0 + std::time::Duration::from_secs(10),
        10_000.0,
        12,
        32,
        32,
        128
    ));
    // Closed-loop c <= capacity (live + queued <= capacity) never sheds even on slow prefills.
    assert!(!g.update(
        t0 + std::time::Duration::from_secs(12),
        12_000.0,
        96,
        32,
        32,
        128
    ));
    assert!(!g.update(
        t0 + std::time::Duration::from_secs(16),
        12_000.0,
        96,
        32,
        32,
        128
    ));

    // Sustained open-loop overload (live + queued > capacity, >= 6s wait for >= 2s): arms.
    let t1 = t0 + std::time::Duration::from_secs(20);
    assert!(!g.update(t1, 6_500.0, 110, 32, 32, 128));
    assert!(g.update(
        t1 + std::time::Duration::from_secs(2),
        6_500.0,
        110,
        32,
        32,
        128
    ));
    // Hysteresis holds shedding between 4.5s and 6.0s while still above capacity.
    assert!(g.update(
        t1 + std::time::Duration::from_secs(3),
        5_000.0,
        100,
        32,
        32,
        128
    ));
    // Recovers cleanly once wait drops below 0.75 * target (4.5s).
    assert!(!g.update(
        t1 + std::time::Duration::from_secs(4),
        4_400.0,
        100,
        32,
        32,
        128
    ));
    // Also recovers once total in-flight drops below 0.75 * capacity (96), while holding across
    // the exact capacity boundary (128) to prevent 1-request shedding flap.
    let t2 = t0 + std::time::Duration::from_secs(30);
    assert!(!g.update(t2, 7_000.0, 110, 32, 32, 128));
    assert!(g.update(
        t2 + std::time::Duration::from_secs(2),
        7_000.0,
        110,
        32,
        32,
        128
    ));
    assert!(g.update(
        t2 + std::time::Duration::from_secs(3),
        7_000.0,
        96,
        32,
        32,
        128
    ));
    assert!(!g.update(
        t2 + std::time::Duration::from_secs(4),
        7_000.0,
        64,
        32,
        32,
        128
    ));
}

#[cfg(feature = "cuda")]
#[test]
fn effective_itl_budget_yields_past_one_launch() {
    use super::effective_itl_budget_ms;
    assert_eq!(effective_itl_budget_ms(0.0, 1000, 4096, false), None);
    assert_eq!(effective_itl_budget_ms(50.0, 1000, 0, false), None);
    assert_eq!(effective_itl_budget_ms(50.0, 4096, 4096, false), Some(50.0));
    // Graduated relaxation across 2x and 4x backlog avoids a binary latency cliff.
    assert_eq!(effective_itl_budget_ms(50.0, 4097, 4096, false), Some(75.0));
    assert_eq!(effective_itl_budget_ms(50.0, 8192, 4096, false), Some(75.0));
    assert_eq!(
        effective_itl_budget_ms(50.0, 8193, 4096, false),
        Some(100.0)
    );
    assert_eq!(
        effective_itl_budget_ms(50.0, 16384, 4096, false),
        Some(100.0)
    );
    assert_eq!(effective_itl_budget_ms(50.0, 16385, 4096, false), None);
    // Overflow-safe saturating_mul on large budget_max.
    assert_eq!(
        effective_itl_budget_ms(50.0, usize::MAX, usize::MAX / 2, false),
        Some(100.0)
    );
    // Force holds base budget at any backlog.
    assert_eq!(effective_itl_budget_ms(50.0, 50000, 4096, true), Some(50.0));
}

#[cfg(feature = "cuda")]
#[test]
fn a_waiting_admission_hands_its_prefix_key_back() {
    let key = crate::memory::vmm::PrefixKey::new(&[1, 2, 3, 4], 2);
    let mut request = None;
    super::restore_prefix(&mut request, Some(key.clone()));
    assert_eq!(
        request.as_ref().map(|k| k.hashes.len()),
        Some(key.hashes.len())
    );
    // A key the request already holds is kept.
    let other = crate::memory::vmm::PrefixKey::new(&[9, 9], 2);
    super::restore_prefix(&mut request, Some(other));
    assert_eq!(request.map(|k| k.hashes), Some(key.hashes));
}

#[cfg(feature = "cuda")]
#[test]
fn itl_backlog_counts_remainders_and_queue_not_capped_slices() {
    // Two seated 6K prompts sliced to 2048 each (4096 of candidates) under an 8192-row
    // launch: the slices fit one launch, the backlog does not.
    let full_launch = 8192;
    let slices = 2048 + 2048;
    assert!(slices <= full_launch);
    assert!(super::itl_backlog_rows([6000, 6000], 0) > full_launch);
    // Seated rows fit, the queue behind them does not.
    assert!(super::itl_backlog_rows([1000], 0) <= full_launch);
    assert!(super::itl_backlog_rows([1000], 7500) > full_launch);
    assert_eq!(super::itl_backlog_rows(std::iter::empty(), 0), 0);
    assert_eq!(super::itl_backlog_rows([usize::MAX], 1), usize::MAX);
}

#[cfg(feature = "cuda")]
#[test]
fn queue_pack_rows_pack_short_prompts_and_run_long_ones_alone() {
    // An empty queue leaves the static bound; a lone prompt takes its rows.
    assert_eq!(super::queue_pack_rows(&[], 256, 4224), 4224);
    assert_eq!(super::queue_pack_rows(&[1024], 256, 4224), 1024);
    // Long prompts run alone: packing a second delays the first by more than it saves.
    assert_eq!(super::queue_pack_rows(&[1024; 4], 256, 4224), 1024);
    // Short prompts share a launch, more of them the deeper the queue.
    assert_eq!(super::queue_pack_rows(&[128; 4], 256, 4224), 384);
    assert_eq!(super::queue_pack_rows(&[128; 16], 256, 4224), 1408);
    // Never past the bound, and the oldest prompt is cut to it rather than dropped.
    assert_eq!(super::queue_pack_rows(&[128; 16], 256, 512), 512);
    assert_eq!(super::queue_pack_rows(&[8192, 128], 256, 4224), 4224);
    // A long prompt's tail is topped up by the next long prompt: neither finishes sooner alone.
    assert_eq!(super::queue_pack_rows(&[2328, 4224], 256, 4221), 4221);
    // A prompt that a later launch holds whole is not split to top this one up.
    assert_eq!(super::queue_pack_rows(&[1024; 16], 512, 4224), 4096);
    assert_eq!(super::queue_pack_rows(&[4096, 4096], 512, 4224), 4096);
    // Shortest first: a long prompt behind short ones still fills the launch they lead.
    assert_eq!(
        super::queue_pack_rows(&[128, 128, 1024, 8192], 512, 4224),
        4224
    );
}

/// A held prefix that turns out not to begin a match is released, not dropped.
#[test]
fn a_prefix_that_does_not_complete_is_released() {
    let stops = vec!["STOP".to_string()];
    assert_eq!(super::stop_prefix_held("abcST", &stops, 5), 2);
    // "STx" is no longer a prefix of "STOP", so nothing is withheld and the earlier
    // "ST" is released ahead of this delta by the caller.
    assert_eq!(super::stop_prefix_held("abcSTx", &stops, 1), 0);
    assert_eq!(super::earliest_stop_cut("abcSTx", 5, 1, &stops), None);
}

/// Drive the whole hold/release/cut sequence over a token stream, which is where both of
/// this function's bugs lived — each helper was already unit-tested and still correct.
fn run_stops(stops: &[&str], tokens: &[&str]) -> (String, bool) {
    let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
    let (mut tail, mut pending, mut out) = (String::new(), String::new(), String::new());
    for t in tokens {
        let (emit, stopped) =
            super::apply_stop_strings(&mut tail, &mut pending, t.to_string(), &stops);
        out.push_str(&emit);
        if stopped {
            return (out, true);
        }
    }
    (out, false)
}

/// A hold must not be released by the very call that created it. Stop "three" over
/// "Count: " withholds the final "t" (a live prefix) and used to emit "tCoun".
#[test]
fn a_hold_is_not_released_into_its_own_token() {
    let (out, stopped) = run_stops(&["three"], &["Count", ":", " one", " two"]);
    assert_eq!(out, "Count: one two");
    assert!(!stopped);
}

/// The same stream, now actually reaching the stop string.
#[test]
fn the_held_prefix_is_dropped_when_the_match_completes() {
    let (out, stopped) = run_stops(&["three"], &["Count", ":", " one", " two", " three", "!"]);
    assert_eq!(out, "Count: one two ");
    assert!(stopped);
}

/// A match that STARTS inside the held bytes must drop them, not re-emit them. Stop
/// "France is" over tokens " France" + " is" returned " France" once the cut was rebased
/// onto the run by adding the carried length to a clamped 0.
#[test]
fn a_match_starting_inside_the_held_bytes_drops_them() {
    let (out, stopped) = run_stops(&["France is"], &[" France", " is", " Paris"]);
    assert_eq!(out, " ");
    assert!(stopped);
}

/// A stop string spanning two tokens, cutting mid-token.
#[test]
fn a_stop_spanning_several_tokens_cuts_at_its_start() {
    let (out, stopped) = run_stops(&["STOP"], &["abcST", "OPdef"]);
    assert_eq!(out, "abc");
    assert!(stopped);
}

/// Nothing is lost when no stop ever matches.
#[test]
fn a_stream_with_no_match_emits_every_byte() {
    let (out, stopped) = run_stops(&["zzz"], &["hello", " wor", "ld", "!"]);
    assert_eq!(out, "hello world!");
    assert!(!stopped);
}

/// Multibyte text must not be split inside a character.
#[test]
fn multibyte_text_survives_the_hold() {
    let (out, stopped) = run_stops(&["END"], &["\u{65e5}\u{672c}\u{8a9e}", "E", "ND", "x"]);
    assert_eq!(out, "\u{65e5}\u{672c}\u{8a9e}");
    assert!(stopped);
}

/// `stop` is a set: the cut is the earliest match in the TEXT, not the first pattern listed.
#[test]
fn multiple_stops_cut_at_the_earliest_match_not_the_first_listed() {
    let stops = vec!["BB".to_string(), "A".to_string()];
    // "A" at 2 precedes "BB" at 5; list order would have returned 5.
    assert_eq!(super::earliest_stop_cut("xxAyyBB", 0, 7, &stops), Some(2));
}

/// Longest live prefix wins when several stops share a lead, and a stop already fully
/// matched withholds nothing (the cut handles it).
#[test]
fn the_longest_live_prefix_is_the_one_withheld() {
    let stops = vec!["END".to_string(), "ENDING".to_string()];
    assert_eq!(super::stop_prefix_held("textEN", &stops, 6), 2);
    // Capped at the delta: bytes from earlier deltas are already sent.
    assert_eq!(super::stop_prefix_held("textEN", &stops, 1), 1);
    // No stop and no prefix.
    assert_eq!(super::stop_prefix_held("plain", &stops, 5), 0);
}

use super::*;
use crate::exec::indirection::slots as ind_slots;
use crate::serve::RunObserver;
use plow_asset::{KvLayerPaging, KvPaging};

/// Every ingress event deposits into λ, and the gauge reports what the rung controller
/// reads. A one-per-second stream must settle on ~1/s, not on the reciprocal EWMA's answer.
#[test]
fn arrival_rate_is_updated_once_per_ingress_event() {
    let metrics = Metrics::default();
    let mut load = LoadEstimator::default();
    let first = Instant::now();

    note_arrival(first, &mut load, &metrics);
    assert_eq!(metrics.lambda_milli.load(Ordering::Relaxed), 500);
    for i in 1..30 {
        note_arrival(
            first + std::time::Duration::from_secs(i),
            &mut load,
            &metrics,
        );
    }
    let lambda = metrics.lambda_milli.load(Ordering::Relaxed) as f64 / 1000.0;
    assert!(
        (lambda - 1.0).abs() < 0.3,
        "1 req/s should read ~1, got {lambda}"
    );
}

/// Idle time alone must move λ, and with it the utilization gauge — the whole point of the
/// decaying estimator. Nothing calls `note_arrival` between the two reads here.
#[test]
fn utilization_falls_during_a_quiet_period_with_no_ingress_event() {
    let mut load = LoadEstimator::default();
    let t0 = Instant::now();
    for i in 0..20 {
        load.lambda
            .observe(t0 + std::time::Duration::from_millis(100 * i));
    }
    load.service_ms.update(40.0);
    let busy = load.utilization(t0 + std::time::Duration::from_millis(2_000));
    let quiet = load.utilization(t0 + std::time::Duration::from_secs(12));
    assert!(
        busy > 0.0 && quiet < busy * 0.01,
        "busy {busy} quiet {quiet}"
    );
}

fn test_job() -> Job {
    let (respond, _rx) = crate::serve::stream::channel();
    Job {
        prompt_ids: vec![1],
        gen: GenParams::default(),
        arrived: Instant::now(),
        respond,
        opts: Default::default(),
    }
}

#[test]
fn deferred_token_ring_is_row_major_and_bounds_checked() {
    let ring = [10, 11, 12, 20, 21, 22];
    assert_eq!(deferred_token(&ring, 1, 2, 3).unwrap(), 22);
    assert!(deferred_token(&ring, 2, 0, 3).is_err());
}

/// §B1. The AMD deferred-read quantum must not collapse at the batch sizes continuous
/// batching actually runs at. `MultiStep::for_batch` returns 1 for every B > 8, so routing
/// the AMD request through it made `quantum >= 2` unreachable at C16 and decode paid a full
/// host turnaround on every token.
#[cfg(feature = "hsa")]
#[test]
fn the_amd_quantum_survives_a_batch_wider_than_eight() {
    // The defect, stated as the old call would have computed it.
    for batch in [9, 16, 32, 70] {
        let collapsed = multistep_requested(512, MultiStep::for_batch(batch).steps as usize, 8);
        assert_eq!(collapsed, 1, "control: for_batch collapses at B={batch}");
    }
    // Batch size no longer bounds it; the knob does.
    assert_eq!(amd_multistep_requested(512, true, 8), 8);
    assert_eq!(amd_multistep_requested(512, true, 4), 4);
    // `--multi-step` off still means single-step, which `steps == 1` could not express.
    assert_eq!(amd_multistep_requested(512, false, 8), 1);
    // The client's remaining output still bounds it, and a zero knob cannot wedge it.
    assert_eq!(amd_multistep_requested(3, true, 8), 3);
    assert_eq!(amd_multistep_requested(0, true, 8), 0);
    assert_eq!(amd_multistep_requested(512, true, 0), 1);
    // And the nominal default is now reachable on this backend, which a ceiling of 4 made
    // impossible: `decode_quantum` clamps the request to DEFERRED_TOKEN_MAX_STEPS.
    let positions = [0u32; 16];
    assert_eq!(
        crate::sched::multistep::decode_quantum(
            0..16,
            &positions,
            81_920,
            amd_multistep_requested(512, true, 8),
            crate::exec::amd::DEFERRED_TOKEN_MAX_STEPS,
        ),
        Ok(8)
    );
}

#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
#[test]
fn multistep_honors_scheduler_runtime_and_output_caps() {
    for (batch, expected) in [(1, 4), (4, 2), (16, 1)] {
        let steps = MultiStep::for_batch(batch).steps as usize;
        assert_eq!(multistep_requested(16, steps, 8), expected);
    }
    assert_eq!(multistep_requested(16, 1, 8), 1);
    assert_eq!(multistep_requested(16, 8, 4), 4);
    assert_eq!(multistep_requested(16, 8, 1), 1);
    assert_eq!(multistep_requested(16, 8, 0), 1);
    assert_eq!(multistep_requested(3, 8, 4), 3);
    assert_eq!(multistep_requested(0, 8, 4), 0);
}

fn queued_test_mux(metrics: Arc<Metrics>, capacity: usize) -> (ModelMux, mpsc::Receiver<MuxMsg>) {
    let (tx, rx) = mpsc::channel(capacity + CONTROL_SLACK);
    (
        ModelMux {
            retiring: Default::default(),
            completed: Default::default(),
            tx,
            metrics,
            preempt: Arc::default(),
            preempt_notify: Arc::default(),
            arrival_notify: Arc::default(),
            ingress: Arc::default(),
            preempted: Arc::default(),
            queue_cap: capacity,
            prefix_block_rows: 0,
            mapped_rows: false,
            slot_resume_supported: false,
            overload_shed: Arc::default(),
        },
        rx,
    )
}

#[tokio::test]
async fn pd_source_handoff_completes_while_actual_decode_admission_is_blocked() {
    use crate::serve::pd::{KvImage, Outcome};
    let now = Instant::now();
    let source = Arc::new(Metrics::default());
    let decode = Arc::new(Metrics::default());
    let (mux, mut rx) = queued_test_mux(decode.clone(), 1);
    assert!(mux.submit(test_job()).is_ok());
    mux.arrival_notify.notified().await;
    let (respond, mut client) = crate::serve::stream::channel();
    let mut job = test_job();
    job.respond = respond;
    job.prompt_ids = vec![1, 2, 3];
    job.gen.params.logprobs = Some(crate::text::logprobs::LogprobRequest {
        top: 1,
        raw_logits: false,
    });
    let (ptx, prx) = crate::serve::stream::channel();
    let expected = crate::text::logprobs::TokenLogprobs {
        logprob: -0.125,
        top: vec![(120, -0.125)],
    };
    ptx.try_send(StreamChunk::Token {
        id: 120,
        text: String::new(),
        logprobs: Some(Box::new(expected.clone())),
        frame: None,
    })
    .unwrap();
    ptx.try_send(StreamChunk::Done {
        executed: 1,
        reason: FinishReason::Length,
        usage: crate::serve::stream::TokenUsage {
            cached_tokens: 2,
            ..Default::default()
        },
    })
    .unwrap();
    drop(ptx);
    let (image_tx, image_rx) = tokio::sync::oneshot::channel();
    assert!(image_tx
        .send(Ok(KvImage {
            key: "key".into(),
            rows: 3,
            bytes: vec![42].into(),
            handoff_started: now
        }))
        .is_ok());
    let mut worker = Box::pin(crate::serve::pd::drive_handoff(
        &mux,
        job,
        now,
        prx,
        image_rx,
        Outcome::new(source.clone(), now),
        None,
    ));
    tokio::select! {
        _ = &mut worker => panic!("decode queue must still be full"),
        result = tokio::time::timeout(std::time::Duration::from_secs(1), mux.arrival_notify.notified()) => result.unwrap(),
    }
    // Only the completed handoff notifies while admission is blocked.
    assert_eq!(decode.queued_requests.load(Ordering::Relaxed), 1);
    let before_room = Instant::now();
    let filler = rx.try_recv().unwrap();
    note_dequeued(&filler, &decode);
    tokio::time::timeout(std::time::Duration::from_secs(1), worker)
        .await
        .unwrap();
    let msg = rx.try_recv().unwrap();
    note_dequeued(&msg, &decode);
    let MuxMsg::Job(mut queued, _) = msg else {
        panic!("missing decode job");
    };
    let import = queued.opts.import.as_mut().unwrap();
    import.poll();
    let payload = import.payload().unwrap();
    assert!(payload.first >= now && payload.first <= before_room);
    assert_eq!((payload.token, payload.cached_tokens), (120, 2));
    assert_eq!(payload.logprobs.as_deref(), Some(&expected));
    import.outcome.settle();
    assert!(client.try_recv().is_err());
    assert_eq!(decode.requests.load(Ordering::Relaxed), 1);
    assert_eq!(decode.queued_requests.load(Ordering::Relaxed), 0);
    assert_eq!(source.serving.aborted.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn bounded_ingress_reports_full_closed_and_depth() {
    let metrics = Arc::new(Metrics::default());
    let (mux, mut rx) = queued_test_mux(metrics.clone(), 1);

    let (a, b) = (mux.ingress(), mux.ingress());
    assert_eq!(mux.ingress.pending(), 2);
    drop(a);
    assert_eq!(mux.ingress.pending(), 1);
    drop(b);
    assert_eq!(mux.ingress.pending(), 0);

    assert!(mux.submit(test_job()).is_ok());
    assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);
    assert!(matches!(mux.submit(test_job()), Err(SubmitError::Full(_))));
    assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);

    assert!(tokio::time::timeout(
        std::time::Duration::from_millis(5),
        mux.submit_wait_arrived(test_job(), Instant::now(), Some(mux.ingress())),
    )
    .await
    .is_err());
    assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);
    assert_eq!(mux.ingress.pending(), 0);
    let submissions: Vec<_> = (0..16)
        .map(|_| {
            let mux = mux.clone();
            tokio::spawn(async move { mux.submit_wait(test_job()).await })
        })
        .collect();
    let msg = rx.try_recv().unwrap();
    note_dequeued(&msg, &metrics);
    for _ in 0..16 {
        let msg = tokio::time::timeout(std::time::Duration::from_secs(5), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);
        note_dequeued(&msg, &metrics);
    }
    for task in submissions {
        assert!(task.await.unwrap().is_ok());
    }
    assert_eq!(metrics.requests.load(Ordering::Relaxed), 19);
    assert_eq!(metrics.rejected.load(Ordering::Relaxed), 1);
    assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 0);

    let now = Instant::now();
    let import_job = |prefill, respond| {
        let mut job = test_job();
        job.respond = respond;
        job.opts.import = Some(Box::new(crate::serve::pd::KvImport::ready(
            crate::serve::pd::ReadyImport {
                image: crate::serve::pd::KvImage {
                    key: "key".into(),
                    rows: 1,
                    bytes: vec![0].into(),
                    handoff_started: now,
                },
                token: 1,
                logprobs: None,

                first: now,

                cached_tokens: 0,
            },
            now,
            crate::serve::pd::Outcome::new(prefill, now),
        )));
        job
    };
    let imported = import_job(metrics.clone(), crate::serve::stream::channel().0);
    imported.opts.import.as_ref().unwrap().outcome.settle();
    assert!(mux.submit_wait_arrived(imported, now, None).await.is_ok());
    assert_eq!(metrics.requests.load(Ordering::Relaxed), 19);
    note_dequeued(&rx.try_recv().unwrap(), &metrics);

    assert!(mux.submit(test_job()).is_ok());
    let prefill = Arc::new(Metrics::default());
    let (respond, receiver) = crate::serve::stream::channel();
    let imported = import_job(prefill.clone(), respond);
    let outcome = Arc::downgrade(&imported.opts.import.as_ref().unwrap().outcome);
    let mut waiting = Box::pin(crate::serve::pd::submit_decode(&mux, imported, now));
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(5), waiting.as_mut())
            .await
            .is_err()
    );
    drop(receiver);
    assert!(
        tokio::time::timeout(std::time::Duration::from_secs(5), waiting)
            .await
            .unwrap()
            .is_none()
    );
    assert!(outcome.upgrade().is_none());
    assert_eq!(prefill.serving.aborted.load(Ordering::Relaxed), 1);
    assert_eq!(
        prefill.serving.aborted_before_first.load(Ordering::Relaxed),
        1
    );
    assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);
    assert_eq!(metrics.requests.load(Ordering::Relaxed), 20);
    assert_eq!(metrics.rejected.load(Ordering::Relaxed), 1);
    note_dequeued(&rx.try_recv().unwrap(), &metrics);
    drop(rx);
    assert!(matches!(
        mux.submit(test_job()),
        Err(SubmitError::Closed(_))
    ));
    assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 0);
}

/// `--serve-max-queued-requests N` holds N, however many of them the dispatcher already moved
/// off the channel; a job leaving the queue makes room for one more.
#[test]
fn the_queue_bound_counts_jobs_off_the_channel_too() {
    let metrics = Arc::new(Metrics::default());
    let (mux, mut rx) = queued_test_mux(metrics.clone(), 3);
    let (mut waiting, mut load) = (std::collections::VecDeque::new(), LoadEstimator::default());
    let (mut draining, mut drain_done, mut late) = (false, None, Vec::new());
    for _ in 0..3 {
        assert!(mux.submit(test_job()).is_ok());
    }
    assert!(matches!(mux.submit(test_job()), Err(SubmitError::Full(_))));
    assert_eq!(
        drain_channel(
            &mut rx,
            &mut waiting,
            &mut load,
            &metrics,
            &mut draining,
            &mut drain_done,
            &mut late,
            None,
        ),
        3
    );
    assert_eq!((waiting.len(), mux.pending()), (3, 3));
    assert!(
        matches!(mux.submit(test_job()), Err(SubmitError::Full(_))),
        "the channel is empty, the queue is not"
    );
    waiting.pop_front();
    note_left(&metrics);
    assert!(mux.submit(test_job()).is_ok());
    assert_eq!(mux.pending(), 3);
    assert_eq!(metrics.rejected.load(Ordering::Relaxed), 2);
}

/// An ASR final submitted behind normal jobs is in `waiting` the same loop: the next free slot
/// is its, and the device deadline (`tick_due`) carries its class.
#[test]
fn a_final_behind_normal_jobs_takes_the_next_slot_and_sets_the_deadline() {
    use crate::serve::cosched::{Band, Urgency};
    let metrics = Arc::new(Metrics::default());
    let (tx, mut rx) = mpsc::channel(8 + CONTROL_SLACK);
    let (mut waiting, mut load) = (std::collections::VecDeque::new(), LoadEstimator::default());
    let (mut draining, mut drain_done, mut late) = (false, None, Vec::new());
    let mut keep = Vec::new();
    let now = Instant::now();
    for class in [
        JobClass::Normal,
        JobClass::Normal,
        JobClass::Normal,
        JobClass::Final,
    ] {
        let ((mut job, arrived), rx) = queued_job(10, now);
        job.opts.class = class;
        keep.push(rx);
        tx.try_send(MuxMsg::Job(job, arrived)).ok().unwrap();
        Metrics::inc(&metrics.queued_requests);
    }
    drain_channel(
        &mut rx,
        &mut waiting,
        &mut load,
        &metrics,
        &mut draining,
        &mut drain_done,
        &mut late,
        None,
    );
    let mut slots: Vec<Option<Slot>> = (0..1).map(|_| None).collect();
    let due = tick_due(&slots, &waiting, 0, now);
    assert_eq!(due.band, Band::from(Urgency::Final));
    drain_waiting(
        &mut waiting,
        &mut slots,
        1,
        now,
        250.0,
        None,
        &metrics,
        &EngineHealth::Healthy,
        None,
        false,
    );
    assert_eq!(slots[0].as_ref().map(|s| s.class), Some(JobClass::Final));
    assert_eq!(
        (
            waiting.len(),
            metrics.queued_requests.load(Ordering::Relaxed)
        ),
        (3, 3)
    );
}

#[cfg(any(feature = "cuda", feature = "cpu"))]
fn idle_test_mux(name: &str) -> ModelMux {
    let backend: Arc<dyn crate::device::Backend> = Arc::new(crate::device::cpu::CpuBackend::new(1));
    let execset = Arc::new(crate::exec::ExecutorSet::bringup(backend).unwrap());
    let state = Arc::new(AppState::new(crate::orch::Registry::new(), execset));
    spawn(
        name.into(),
        Arc::new(prefill_test_bundle(name)),
        state,
        MuxConfig::default(),
    )
}

#[cfg(feature = "cpu")]
#[tokio::test]
async fn fenced_drain_survives_a_cancelled_waiter_and_can_be_retried() {
    let mux = idle_test_mux("fenced-drain-retry");
    let held = mux.ingress_owned();
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(5), mux.drain_fenced())
            .await
            .is_err()
    );
    drop(held);
    assert!(
        tokio::time::timeout(std::time::Duration::from_secs(5), mux.drain_fenced())
            .await
            .unwrap()
    );
    assert!(
        mux.drain_fenced().await,
        "successful completion persists after channel close"
    );
    assert!(
        mux.preempt_fenced().await,
        "a later preempt observes the same completion"
    );
}

#[tokio::test]
async fn dropped_acknowledgement_is_not_a_completion_fence() {
    let mut mux = scripted_mux(|_| Vec::new());
    let (tx, rx) = mpsc::channel(1);
    drop(rx);
    mux.tx = tx;
    assert!(!mux.drain_fenced().await);
    assert!(!mux.preempt_fenced().await);
}

#[cfg(feature = "cpu")]
#[tokio::test]
async fn retiring_mux_leaves_routing_but_survives_cancelled_eviction() {
    let backend: Arc<dyn crate::device::Backend> = Arc::new(crate::device::cpu::CpuBackend::new(1));
    let execset = Arc::new(crate::exec::ExecutorSet::bringup(backend).unwrap());
    let state = Arc::new(AppState::new(crate::orch::Registry::new(), execset));
    let mux = idle_test_mux("retiring-routing");
    state.install_mux("m".into(), mux.clone());
    let held = mux.ingress_owned();
    let retiring = state.mux_for_retirement("m").unwrap();
    assert!(state.mux("m").is_none());
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(5), retiring.drain_fenced())
            .await
            .is_err()
    );
    drop(retiring);
    drop(held);
    let resumed = state
        .mux_for_retirement("m")
        .expect("cancellation must retain the fence handle");
    assert!(resumed.drain_fenced().await);
    assert!(state.remove_mux("m").is_some());
    assert!(state.remove_mux("m").is_none());
}

/// A DP rank taken out mid-burst: the router stops choosing it the moment its dispatcher leaves
/// the table, and a job already holding its (now closed) dispatcher is resubmitted to the other
/// rank instead of failing.
#[cfg(feature = "cuda")]
#[tokio::test]
async fn a_rank_removed_mid_burst_loses_no_request() {
    use crate::serve::dp::{DpRouter, DpSet, RouteCfg};
    let backend: Arc<dyn crate::device::Backend> = Arc::new(crate::device::cpu::CpuBackend::new(1));
    let execset = Arc::new(crate::exec::ExecutorSet::bringup(backend).unwrap());
    let state = Arc::new(AppState::new(crate::orch::Registry::new(), execset));
    let router = DpRouter::new(RouteCfg::default());
    let _ = router.add(DpSet::new(
        "m",
        (0..2)
            .map(|r| (r as u32, r, state.model_metrics(&format!("m#{r}"))))
            .collect(),
    ));
    state.install_dp(router);
    for r in 0..2 {
        let key = format!("m#{r}");
        let mux = spawn(
            key.clone(),
            Arc::new(prefill_test_bundle(&format!("dp-burst-{r}"))),
            Arc::clone(&state),
            MuxConfig::default(),
        );
        state.install_mux(key, mux);
    }
    let set = Arc::clone(state.dp_set("m").unwrap());
    let mut seen = [0usize; 2];
    for _ in 0..6 {
        let (rank, mux, _, _pick) = state
            .dp_route(&set, None, Some(&[1, 2, 3]), 0, false)
            .unwrap();
        seen[rank] += 1;
        assert!(state
            .submit_routed(
                Some((&set, rank)),
                None,
                &mux,
                test_job(),
                Instant::now(),
                None
            )
            .await
            .is_ok());
    }
    assert!(
        seen.iter().all(|&n| n > 0),
        "both ranks take work: {seen:?}"
    );

    let stale = state.mux("m#0").unwrap();
    let removed = state.remove_mux("m#0").unwrap();
    removed.drain().await;
    assert!(stale.is_closed());
    for _ in 0..16 {
        let (rank, _, _, _) = state.dp_route(&set, Some("s"), None, 0, false).unwrap();
        assert_eq!(rank, 1, "a removed rank is never routed to");
    }
    assert!(state
        .submit_routed(
            Some((&set, 0)),
            None,
            &stale,
            test_job(),
            Instant::now(),
            None
        )
        .await
        .is_ok());
    assert_eq!(set.stats.retries.load(Ordering::Relaxed), 1);
    state.remove_mux("m#1");
    assert!(state.dp_route(&set, None, None, 0, false).is_none());
    assert!(matches!(
        state
            .submit_routed(
                Some((&set, 0)),
                None,
                &stale,
                test_job(),
                Instant::now(),
                None
            )
            .await,
        Err(SubmitError::Closed(_))
    ));
}

/// An idle stream holding ingress must not hold a preempt: it completes, and the held work's
/// later submission is told the model was preempted.
#[cfg(feature = "cuda")]
#[tokio::test]
async fn preempt_does_not_wait_for_held_ingress() {
    let mux = idle_test_mux("preempt-held-ingress");
    let held = mux.ingress_owned();
    tokio::time::timeout(std::time::Duration::from_secs(5), mux.preempt())
        .await
        .expect("preempt waited on ingress");
    assert!(mux.preempted());
    assert!(matches!(
        mux.submit_wait(test_job()).await,
        Err(SubmitError::Closed(_))
    ));
    drop(held);
}

/// A graceful drain held only by ingress completes once that request leaves without submitting.
#[cfg(feature = "cuda")]
#[tokio::test]
async fn graceful_drain_wakes_when_ingress_leaves() {
    let mux = idle_test_mux("drain-ingress-leaves");
    let held = mux.ingress_owned();
    let draining = {
        let mux = mux.clone();
        tokio::spawn(async move { mux.drain().await })
    };
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert!(
        !draining.is_finished(),
        "a graceful drain closed on a request past model lookup"
    );
    drop(held);
    tokio::time::timeout(std::time::Duration::from_secs(5), draining)
        .await
        .expect("drain never woke")
        .unwrap();
    assert!(!mux.preempted());
}

/// A request holding ingress through a graceful drain submits into a live dispatcher: the
/// count reaches zero only once its job is on the channel, so the drain serves it.
#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graceful_drain_serves_the_job_that_held_ingress() {
    let mux = idle_test_mux("drain-ingress-submits");
    let held = mux.ingress();
    let draining = {
        let mux = mux.clone();
        tokio::spawn(async move { mux.drain().await })
    };
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert!(!draining.is_finished());
    let ((job, arrived), _rx) = queued_job(1, Instant::now());
    assert!(
        mux.submit_arrived(job, arrived, Some(held)).is_ok(),
        "the drain closed on a request past model lookup"
    );
    assert_eq!(mux.ingress.pending(), 0);
    tokio::time::timeout(std::time::Duration::from_secs(5), draining)
        .await
        .expect("drain never finished")
        .unwrap();
}

#[test]
fn disconnected_job_is_not_admitted() {
    let metrics = Arc::new(Metrics::default());
    let mut slots: Vec<Option<Slot>> = std::iter::once_with(|| None).collect();

    assert!(admit_into(
        &mut slots,
        1,
        test_job(),
        Instant::now(),
        None,
        &metrics,
        &EngineHealth::Healthy,
        None,
        false,
    )
    .is_none());
    assert!(slots[0].is_none());
}

/// Run a test of the SLO-derived queue TTL under the latency objective. The serving class
/// is process-wide under `auto`: a tick in another test can observe load and switch it to
/// high concurrency, where nothing waiting is ever shed, while this test runs.
fn under_the_slo_ttl<R>(f: impl FnOnce() -> R) -> R {
    let mut config = crate::config::RuntimeConfig::get().clone();
    config.objective = crate::serve::policy::Objective::Latency;
    crate::config::scoped(Some(Box::leak(Box::new(config))), f)
}

/// A queued job whose client is still connected; the caller must keep the receiver alive.
fn queued_job(
    prompt: usize,
    arrived: Instant,
) -> ((Job, Instant), crate::serve::stream::ChunkReceiver) {
    let (respond, rx) = crate::serve::stream::channel();
    let job = Job {
        prompt_ids: vec![1; prompt],
        gen: GenParams {
            max_tokens: 1,
            ..GenParams::default()
        },
        arrived,
        respond,
        opts: Default::default(),
    };
    ((job, arrived), rx)
}

/// 1000 rows of budget at one byte per row; a slot table nothing else is using.
fn starvation_fixture() -> (
    Arc<Metrics>,
    Vec<Option<Slot>>,
    crate::sched::admission::KvBudget,
    Vec<crate::serve::stream::ChunkReceiver>,
) {
    let metrics = Arc::new(Metrics::default());
    let budget = crate::sched::admission::KvBudget::linear(1, 1_000);
    let mut slots: Vec<Option<Slot>> = (0..8).map(|_| None).collect();
    // One live sequence already holding 301 rows, so a 701-row request cannot be seated
    // until something retires, but a 101-row one can.
    let ((job, arrived), rx) = queued_job(300, Instant::now());
    assert!(admit_into(
        &mut slots,
        8,
        job,
        arrived,
        None,
        &metrics,
        &EngineHealth::Healthy,
        Some(budget),
        false,
    )
    .is_none());
    (metrics, slots, budget, vec![rx])
}

/// A standing queue alone keeps the K-step quantum; prefill, a seatable waiter, or (with no
/// queue) a slot freed last tick drop it to one step.
#[test]
fn the_quantum_yields_only_to_work_that_can_start() {
    let never = || -> bool { panic!("not consulted") };
    assert!(quantum_yields(true, false, true, never));
    assert!(
        !quantum_yields(false, true, true, || false),
        "saturated: a freed slot went to a waiter"
    );
    assert!(quantum_yields(false, false, true, || true));
    assert!(quantum_yields(false, true, false, never));
    assert!(!quantum_yields(false, false, false, never));

    let (_metrics, mut slots, budget, mut keep) = starvation_fixture();
    let mut waiting = std::collections::VecDeque::new();
    assert!(!waiter_seatable(&waiting, &slots, 8, Some(budget), false));
    let (entry, rx) = queued_job(700, Instant::now());
    keep.push(rx);
    waiting.push_back(entry);
    assert!(
        !waiter_seatable(&waiting, &slots, 8, Some(budget), false),
        "701 rows behind 301 of 1000"
    );
    waiting[0].0.prompt_ids.truncate(100);
    assert!(waiter_seatable(&waiting, &slots, 8, Some(budget), false));
    assert!(waiter_seatable(&waiting, &slots, 8, None, false));
    assert!(
        !waiter_seatable(&waiting, &slots, 8, Some(budget), true),
        "downstream full"
    );
    assert!(
        !waiter_seatable(&waiting, &slots, 1, Some(budget), false),
        "no idle slot in the window"
    );
    slots.truncate(1);
    assert!(!waiter_seatable(&waiting, &slots, 8, Some(budget), false));
}

/// The backfill is a throughput win and stays on until the head has actually waited. Both
/// halves are the contract, so both are asserted here.
#[test]
fn a_young_head_yields_to_backfill_and_an_aged_one_stops_it() {
    let now = Instant::now();
    let aging = queue_aging_ms(250.0);
    let young = now - std::time::Duration::from_millis(10);
    let aged = now - std::time::Duration::from_secs_f64(aging / 1e3 + 1.0);

    for (head_arrived, admitted_behind, remaining) in [(young, 3, 1), (aged, 0, 4)] {
        let (metrics, mut slots, budget, mut keep) = starvation_fixture();
        let live_before = slots.iter().flatten().count();
        let mut waiting: std::collections::VecDeque<(Job, Instant)> =
            std::collections::VecDeque::new();
        // A 701-row head that does not fit behind the live sequence...
        let (entry, rx) = queued_job(700, head_arrived);
        keep.push(rx);
        waiting.push_back(entry);
        // ...and three 101-row requests that do.
        for _ in 0..3 {
            let (entry, rx) = queued_job(100, now - std::time::Duration::from_millis(5));
            keep.push(rx);
            waiting.push_back(entry);
        }

        drain_waiting(
            &mut waiting,
            &mut slots,
            8,
            now,
            250.0,
            None,
            &metrics,
            &EngineHealth::Healthy,
            Some(budget),
            false,
        );

        assert_eq!(
            slots.iter().flatten().count() - live_before,
            admitted_behind,
            "younger requests admitted past the head"
        );
        assert_eq!(waiting.len(), remaining);
        // The head keeps its place either way — aging reorders nothing.
        assert_eq!(waiting.front().unwrap().0.prompt_ids.len(), 700);
    }
}

/// Repeated passes must not starve the aged head: once it blocks the backfill, the only
/// thing it waits on is retirement, and it takes the slot the moment one frees.
#[test]
fn an_aged_head_is_seated_as_soon_as_a_live_sequence_retires() {
    let now = Instant::now();
    let (metrics, mut slots, budget, mut keep) = starvation_fixture();
    let mut waiting: std::collections::VecDeque<(Job, Instant)> = std::collections::VecDeque::new();
    let (entry, rx) = queued_job(700, now - std::time::Duration::from_secs(5));
    keep.push(rx);
    waiting.push_back(entry);
    for _ in 0..3 {
        let (entry, rx) = queued_job(100, now);
        keep.push(rx);
        waiting.push_back(entry);
    }

    let mut pass = |slots: &mut Vec<Option<Slot>>, waiting: &mut _| {
        drain_waiting(
            waiting,
            slots,
            8,
            now,
            250.0,
            None,
            &metrics,
            &EngineHealth::Healthy,
            Some(budget),
            false,
        );
    };
    pass(&mut slots, &mut waiting);
    assert_eq!(waiting.len(), 4, "blocked while the budget is held");

    // The live sequence retires, freeing its 301 rows. The head takes them, and the
    // backfill resumes behind it for as many of the 101-row requests as still fit
    // (701 + 101 + 101 = 903 of 1000; the fourth is held again, this time fairly).
    slots[0] = None;
    pass(&mut slots, &mut waiting);
    assert!(
        slots.iter().flatten().any(|s| s.prompt_ids.len() == 700),
        "the aged head goes first"
    );
    assert_eq!(waiting.len(), 1);
    assert_eq!(waiting.front().unwrap().0.prompt_ids.len(), 100);
}

/// A queued entry whose client vanished must be swept even when no slot is free — the
/// per-request check inside `admit_into` only runs when there is somewhere to put it.
#[test]
fn waiting_entries_are_swept_for_disconnects_with_a_full_slot_table() {
    let now = Instant::now();
    let metrics = Arc::new(Metrics::default());
    let mut slots: Vec<Option<Slot>> = Vec::new();
    let mut waiting: std::collections::VecDeque<(Job, Instant)> = std::collections::VecDeque::new();
    metrics.queued_requests.store(2, Ordering::Relaxed);
    let (gone, rx) = queued_job(10, now);
    drop(rx);
    waiting.push_back(gone);
    let (live, keep) = queued_job(10, now);
    waiting.push_back(live);

    drain_waiting(
        &mut waiting,
        &mut slots,
        0,
        now,
        250.0,
        None,
        &metrics,
        &EngineHealth::Healthy,
        None,
        false,
    );

    assert_eq!(waiting.len(), 1, "the disconnected entry is gone");
    assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);
    assert_eq!(metrics.admit_shed.load(Ordering::Relaxed), 0, "not a shed");
    drop(keep);
}

/// The TTL is the one shed plow performs, and it only ever touches a request that has not
/// started. It answers the stream rather than dropping it silently.
#[test]
fn queue_ttl_override_sets_or_disables_the_shed() {
    under_the_slo_ttl(|| {
        assert_eq!(queue_ttl_with(250.0, None), QUEUE_TTL_FLOOR_MS);
        assert_eq!(queue_ttl_with(1_000.0, None), 40_000.0);
        assert_eq!(queue_ttl_with(250.0, Some(600_000.0)), 600_000.0);
        assert!(queue_ttl_with(250.0, Some(0.0)).is_infinite());
        assert_eq!(
            queue_verdict(false, 1e9, 250.0, JobClass::Normal),
            Queued::Expired
        );
    });
}

#[test]
fn a_request_past_the_queue_ttl_is_shed_with_an_answer() {
    under_the_slo_ttl(|| {
        let now = Instant::now();
        let metrics = Arc::new(Metrics::default());
        let mut slots: Vec<Option<Slot>> = Vec::new();
        let mut waiting: std::collections::VecDeque<(Job, Instant)> =
            std::collections::VecDeque::new();
        metrics.queued_requests.store(1, Ordering::Relaxed);
        let ttl = queue_ttl_ms(250.0);
        let (stale, mut rx) = queued_job(
            10,
            now - std::time::Duration::from_secs_f64(ttl / 1e3 + 1.0),
        );
        waiting.push_back(stale);

        drain_waiting(
            &mut waiting,
            &mut slots,
            0,
            now,
            250.0,
            None,
            &metrics,
            &EngineHealth::Healthy,
            None,
            false,
        );

        assert!(waiting.is_empty());
        assert_eq!(metrics.admit_shed.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 0);
        assert!(matches!(
            rx.try_recv(),
            Ok(StreamChunk::Err(crate::RuntimeError::Rejected(_)))
        ));
    });
}

/// A critical arrival is seated ahead of older normal ones; a bulk one past its (shorter)
/// TTL is shed while a normal one of the same age still waits.
#[test]
fn waiting_is_served_by_class_and_bulk_goes_stale_first() {
    under_the_slo_ttl(|| {
        let now = Instant::now();
        let metrics = Arc::new(Metrics::default());
        let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(1).collect();
        let mut waiting = std::collections::VecDeque::new();
        let ms = |v: f64| std::time::Duration::from_secs_f64(v / 1e3);
        let (normal, _rx_n) = queued_job(10, now - ms(50.0));
        let ((mut critical, t), _rx_c) = queued_job(20, now - ms(10.0));
        critical.opts.class = JobClass::Critical;
        let stale = now - ms(queue_ttl_ms(250.0) * 0.5);
        let ((mut bulk, tb), mut rx_b) = queued_job(30, stale);
        bulk.opts.class = JobClass::Bulk;
        let (old_normal, _rx_o) = queued_job(40, stale);
        waiting.extend([normal, (critical, t), (bulk, tb), old_normal]);
        metrics.queued_requests.store(4, Ordering::Relaxed);
        drain_waiting(
            &mut waiting,
            &mut slots,
            1,
            now,
            250.0,
            None,
            &metrics,
            &EngineHealth::Healthy,
            None,
            false,
        );
        assert_eq!(slots[0].as_ref().unwrap().prompt_ids.len(), 20);
        assert!(matches!(rx_b.try_recv(), Ok(StreamChunk::Err(_))));
        let left: Vec<_> = waiting.iter().map(|(j, _)| j.prompt_ids.len()).collect();
        assert_eq!(left, [40, 10], "oldest first within a class");
    });
}

#[test]
fn cache_first_seats_the_most_cached_waiter_by_a_block_within_the_head_class() {
    use super::{cache_first, JobClass::*, CACHE_FIRST_WAIT_MS};
    let n = |w: f64| (Normal, w);
    // A block better than the head wins; ties go to the earlier waiter.
    assert_eq!(
        cache_first(&[n(5.0), n(4.0), n(3.0)], &[1536, 6144, 6144], 2048),
        Some(1)
    );
    // Less than a block better: FIFO.
    assert_eq!(cache_first(&[n(5.0), n(4.0)], &[1536, 3500], 2048), None);
    // The head already holds the most cache.
    assert_eq!(cache_first(&[n(5.0), n(4.0)], &[8192, 2048], 2048), None);
    // Only the head's class competes: a cached bulk waiter never overtakes it.
    assert_eq!(cache_first(&[n(5.0), (Bulk, 9.0)], &[0, 8192], 2048), None);
    // The head keeps its seat once it has waited the bound.
    assert_eq!(
        cache_first(&[n(CACHE_FIRST_WAIT_MS), n(1.0)], &[0, 8192], 2048),
        None
    );
    assert_eq!(cache_first(&[], &[], 2048), None);
}

/// A continuing session turn takes the slot ahead of a session opening, but only until the
/// opening request has waited the bound; past it, arrival order decides.
#[test]
fn continuing_turns_go_first_within_the_wait_bound() {
    let now = Instant::now();
    let bound = crate::serve::cosched::max_wait();
    let seat = |opening_waited: std::time::Duration| {
        let metrics = Arc::new(Metrics::default());
        let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(1).collect();
        let (opening, _rx_o) = queued_job(10, now - opening_waited);
        let ((mut next, t), _rx_c) = queued_job(20, now);
        next.opts.continuing = true;
        let mut waiting: std::collections::VecDeque<_> = [opening, (next, t)].into();
        metrics.queued_requests.store(2, Ordering::Relaxed);
        drain_waiting(
            &mut waiting,
            &mut slots,
            1,
            now,
            250.0,
            None,
            &metrics,
            &EngineHealth::Healthy,
            None,
            false,
        );
        slots[0].as_ref().unwrap().prompt_ids.len()
    };
    assert_eq!(
        seat(bound / 2),
        20,
        "the continuing turn overtakes a young opening"
    );
    assert_eq!(
        seat(bound + std::time::Duration::from_millis(1)),
        10,
        "never past the bound"
    );

    let o = |continuing, ago_ms| {
        seat_order(
            JobClass::Normal,
            continuing,
            1,
            now - std::time::Duration::from_millis(ago_ms),
            now,
            bound,
        )
    };
    let aged = bound.as_millis() as u64 + 10;
    assert!(
        o(false, aged + 5) < o(false, aged),
        "aged requests are oldest first"
    );
    assert!(o(false, aged) < o(true, 0));
    assert!(o(true, 0) < o(false, 500));
    assert!(o(false, 500) < o(false, 100));
    let critical = seat_order(JobClass::Critical, false, 9, now, now, bound);
    assert!(critical < o(false, aged), "class still comes first");
}

/// Tenant A queues four jobs, then B and C one each: within the class they are seated A, B, C,
/// A, A, A (one seat per tenant per round), A's in arrival order. Untagged jobs keep FIFO.
#[test]
fn tenants_are_seated_round_robin_within_a_class() {
    let now = Instant::now();
    let metrics = Arc::new(Metrics::default());
    let mut fair = Fair::default();
    let mut waiting = std::collections::VecDeque::new();
    let mut keep = Vec::new();
    for (i, (tenant, class)) in [
        (1, JobClass::Normal),
        (1, JobClass::Normal),
        (1, JobClass::Normal),
        (1, JobClass::Normal),
        (2, JobClass::Normal),
        (3, JobClass::Normal),
        (4, JobClass::Final),
    ]
    .into_iter()
    .enumerate()
    {
        let ((mut job, _), rx) = queued_job(1 + i, now);
        job.opts.tenant = Some(tenant);
        job.opts.class = class;
        keep.push(rx);
        waiting.push_back((job, now - std::time::Duration::from_millis(100 - i as u64)));
    }
    let mut seated = Vec::new();
    let policy = crate::serve::policy::PolicyState::new(crate::serve::policy::objective());
    for _ in 0..7 {
        let mut slots: Vec<Option<Slot>> = (0..1).map(|_| None).collect();
        drain_waiting_session(
            &mut waiting,
            &mut slots,
            1,
            now,
            250.0,
            None,
            &metrics,
            &EngineHealth::Healthy,
            None,
            false,
            &mut Retention::off(),
            None,
            &mut fair,
            &policy,
        );
        seated.push(slots[0].as_ref().unwrap().prompt_ids.len());
    }
    assert_eq!(
        seated,
        [7, 1, 5, 6, 2, 3, 4],
        "the final first, then A B C A A A"
    );

    let mut fifo = Fair::default();
    let rounds: Vec<u64> = (0..4).map(|_| fifo.start(None)).collect();
    assert!(rounds.windows(2).all(|w| w[0] <= w[1]));
    fifo.seated(rounds[3]);
    assert_eq!(
        fifo.start(Some(9)),
        fifo.start(None),
        "a new tenant starts at the current round"
    );
}

fn cfg_job(prompt: usize) -> ((Job, Instant), crate::serve::stream::ChunkReceiver) {
    let ((mut job, t), rx) = queued_job(prompt, Instant::now());
    job.opts.speech = Some(Box::new(SpeechJob {
        cfg: Some(CfgJob {
            uncond_overlay: Vec::new(),
            params: crate::text::sample::CfgParams {
                cfg_weight: 0.5,
                temperature: 1.0,
                min_p: 0.0,
                top_p: 1.0,
                repetition_penalty: 1.0,
            },
            history: Vec::new(),
            seed: None,
            uncond_ids: Vec::new(),
            uncond_overlay_pos: Vec::new(),
        }),
        ..Default::default()
    }));
    ((job, t), rx)
}

/// A CFG pair takes an even slot and its odd partner, charges KV for both, and keeps the
/// partner from every other job while the owner lives; a job that finds only such slots
/// waits instead of being refused.
#[test]
fn cfg_pairs_seat_on_even_odd_slots_and_reserve_the_partner() {
    let metrics = Arc::new(Metrics::default());
    let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(4).collect();
    let admit = |slots: &mut Vec<Option<Slot>>, (job, t): (Job, Instant), budget| {
        admit_into(
            slots,
            4,
            job,
            t,
            None,
            &metrics,
            &EngineHealth::Healthy,
            budget,
            false,
        )
    };
    let (plain, _r0) = queued_job(10, Instant::now());
    assert!(admit(&mut slots, plain, None).is_none());
    let (pair, _r1) = cfg_job(10);
    assert!(admit(&mut slots, pair, None).is_none());
    assert!(slots[2].as_ref().is_some_and(|s| s.cfg.is_some()) && slots[3].is_none());
    assert!(!slot_free(&slots, 3) && slot_free(&slots, 1));
    let (plain, _r2) = queued_job(10, Instant::now());
    assert!(admit(&mut slots, plain, None).is_none());
    assert!(slots[1].is_some() && slots[3].is_none());
    // Only the reserved partner is idle: both kinds wait.
    let (pair, mut r3) = cfg_job(10);
    assert!(admit(&mut slots, pair, None).is_some());
    let (plain, mut r4) = queued_job(10, Instant::now());
    assert!(admit(&mut slots, plain, None).is_some());
    assert!(r3.try_recv().is_err() && r4.try_recv().is_err());
    // The pair's KV is charged twice: 3 live rows-holders x 11 + a new pair's 22 > 50.
    slots[1] = None;
    let budget = crate::sched::admission::KvBudget::linear(1, 50);
    let (pair, _r5) = cfg_job(10);
    assert!(admit(&mut slots, pair, Some(budget)).is_some());
}

/// The partner steps on its owner's token, right after it.
#[cfg(feature = "cuda")]
#[test]
fn cfg_owners_feed_their_partner() {
    let (mut owner, _rx) = prefill_test_slot();
    {
        let s = owner.as_mut().unwrap();
        s.step = 1;
        s.out_ids.push(7);
        s.cfg = Some(Box::new(CfgRun {
            rng: None,
            partner_pf: 0,
            cond: Vec::new(),
            uncond: Vec::new(),
            scratch: Vec::new(),
            dev_seeded: false,
            uncond_hidden: Vec::new(),
        }));
    }
    let slots = vec![owner, None];
    assert_eq!(gpu_decode_feeds(&slots, 2), [(0, 7), (1, 7)]);
}

/// A failed launch fans out to each row's owner: a CFG partner row to its owner, an empty
/// row (slot 0 included) to nobody, never to an unrelated neighbour.
#[test]
fn pack_owner_names_the_cfg_owner_and_nobody_else() {
    let (mut owner, _rx) = prefill_test_slot();
    owner.as_mut().unwrap().cfg = Some(Box::new(CfgRun {
        rng: None,
        partner_pf: 0,
        cond: Vec::new(),
        uncond: Vec::new(),
        scratch: Vec::new(),
        dev_seeded: false,
        uncond_hidden: Vec::new(),
    }));
    let (plain, _rx2) = prefill_test_slot();
    let slots = vec![None, owner, None, plain, None];
    assert_eq!(pack_owner(&slots, 0), None);
    assert_eq!(pack_owner(&slots, 1), Some(1));
    assert_eq!(pack_owner(&slots, 2), Some(1));
    assert_eq!(pack_owner(&slots, 3), Some(3));
    assert_eq!(pack_owner(&slots, 4), None);
    assert_eq!(pack_owner(&slots, 9), None);
}

/// A packed launch stages each member's overlay rows at its launch offset, in pack order: a
/// pair's partner reads the unconditional rows, and a row no member overlays is unmapped.
#[test]
fn packed_overlay_rows_land_at_each_members_launch_offset() {
    let metrics = Arc::new(Metrics::default());
    let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(4).collect();
    // Slot 0: an audio job, overlay rows at prompt positions 1..3, hidden 2.
    let ((mut job, t), _r0) = queued_job(6, Instant::now());
    job.opts.speech = Some(Box::new(SpeechJob {
        overlay: vec![1.0, 1.0, 2.0, 2.0],
        overlay_pos: vec![1, 2],
        ..Default::default()
    }));
    assert!(admit_into(
        &mut slots,
        4,
        job,
        t,
        None,
        &metrics,
        &EngineHealth::Healthy,
        None,
        false
    )
    .is_none());
    // Slots 2/3: a CFG pair whose every row is an overlay.
    let ((mut job, t), _r1) = cfg_job(3);
    {
        let sp = job.opts.speech.as_mut().unwrap();
        sp.overlay = vec![10.0, 10.0, 11.0, 11.0, 12.0, 12.0];
        sp.overlay_pos = vec![0, 1, 2];
        sp.cfg.as_mut().unwrap().uncond_overlay = vec![20.0, 20.0, 21.0, 21.0, 22.0, 22.0];
    }
    assert!(admit_into(
        &mut slots,
        4,
        job,
        t,
        None,
        &metrics,
        &EngineHealth::Healthy,
        None,
        false
    )
    .is_none());
    assert!(slots[2].as_ref().is_some_and(|s| s.cfg.is_some()) && slots[3].is_none());

    // Launch: slot 0 rows [0, 2), partner rows [1, 3), owner rows [0, 2).
    let pack = [(0, 0, 2), (3, 1, 2), (2, 0, 2)];
    let (mut rows, mut index) = (Vec::new(), Vec::new());
    speech_pack_overlay(&slots, &pack, 8, &mut rows, &mut index);
    assert_eq!(index, [u32::MAX, 0, 1, 2, 3, 4, u32::MAX, u32::MAX]);
    assert_eq!(
        rows,
        [1.0, 1.0, 21.0, 21.0, 22.0, 22.0, 10.0, 10.0, 11.0, 11.0]
    );

    // Frontiers: the partner's lives in its owner; the pair is done when both members are.
    assert_eq!(pack_row(&slots, 3).map(|(_, pf)| pf), Some(0));
    set_pack_frontier(&mut slots, 2, 2);
    assert!(!packed_prompt_done(&slots, 2, 1));
    set_pack_frontier(&mut slots, 3, 2);
    assert_eq!(pack_row(&slots, 3).map(|(_, pf)| pf), Some(2));
    assert!(packed_prompt_done(&slots, 2, 1) && !packed_prompt_done(&slots, 2, 0));
    assert!(pack_row(&slots, 1).is_none());
}

#[test]
fn packed_speech_keeps_prompt_and_decode_frame_embeddings_between_overlays() {
    let (mut a, _rx) = prefill_test_slot();
    a.as_mut().unwrap().speech = Some(Box::new(prefix_test_speech()));
    let (mut b, _rx_b) = prefill_test_slot();
    b.as_mut().unwrap().speech = Some(Box::new(SpeechJob {
        overlay: vec![9.0, 8.0],
        overlay_pos: vec![0],
        ..prefix_test_speech()
    }));
    let slots = [a, None, b];
    let mut rows = Vec::new();
    let mut index = Vec::new();
    // Decode slot 0 at a position past all prompt overlays, then a new prompt on slot 2.
    speech_pack_overlay(&slots, &[(0, 100, 1), (2, 0, 2)], 5, &mut rows, &mut index);
    assert_eq!(index, [OVERLAY_KEEP, 0, OVERLAY_KEEP, u32::MAX, u32::MAX]);
    assert_eq!(rows, [9.0, 8.0]);
}

#[test]
fn audio_overlay_decode_riders_embed_from_the_token_table() {
    let audio = |overlay: Vec<f32>, overlay_pos: Vec<u32>| {
        let (mut slot, rx) = prefill_test_slot();
        slot.as_mut().unwrap().speech = Some(Box::new(SpeechJob {
            overlay,
            overlay_pos,
            ..Default::default()
        }));
        (slot, rx)
    };
    let (a, _rx_a) = audio(vec![1.0, 1.0, 2.0, 2.0], vec![1, 2]);
    let (b, _rx_b) = audio(vec![5.0, 5.0, 6.0, 6.0], vec![1, 2]);
    let slots = [a, b];
    let (mut rows, mut index) = (Vec::new(), Vec::new());
    // Slot 0 decodes past its prompt as a one-row rider; slot 1 prefills rows [1, 3).
    speech_pack_overlay(&slots, &[(0, 7, 1), (1, 1, 2)], 4, &mut rows, &mut index);
    assert_eq!(index, [u32::MAX, 0, 1, u32::MAX]);
    assert_eq!(rows, [5.0, 5.0, 6.0, 6.0]);
}

/// A full downstream stage keeps a request queued, answered with nothing.
#[test]
fn a_full_downstream_keeps_the_request_queued() {
    let metrics = Arc::new(Metrics::default());
    let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(1).collect();
    let ((job, arrived), mut rx) = queued_job(10, Instant::now());
    let held = admit_into(
        &mut slots,
        1,
        job,
        arrived,
        None,
        &metrics,
        &EngineHealth::Healthy,
        None,
        true,
    );
    assert!(held.is_some() && slots[0].is_none());
    assert!(rx.try_recv().is_err());
}

/// A raw-token consumer that falls behind is parked, not cut: its tokens are held in order,
/// the slot leaves the decode feeds, and they are delivered with the terminal once it drains.
#[cfg(feature = "cuda")]
#[test]
fn a_slow_raw_token_consumer_is_parked_then_drained() {
    let (mut slot, mut rx) = prefill_test_slot();
    {
        let s = slot.as_mut().unwrap();
        s.raw_tokens = true;
        s.gen.max_tokens = 40;
    }
    let bundle = prefill_test_bundle("park");
    let mut n = 0;
    for t in 0..34u32 {
        assert!(!handle_produced_token(
            &mut slot,
            &None,
            &bundle,
            t,
            1,
            &mut n,
            Some(&[99])
        ));
    }
    let s = slot.as_ref().unwrap();
    assert!(s.parked_at.is_some() && s.held.len() == 2);
    assert!(gpu_decode_feeds(std::slice::from_ref(&slot), 1).is_empty());
    assert!(!handle_produced_token(
        &mut slot,
        &None,
        &bundle,
        99,
        1,
        &mut n,
        Some(&[99])
    ));
    let mut got = Vec::new();
    while let Ok(StreamChunk::Token { id, .. }) = rx.try_recv() {
        got.push(id);
    }
    assert!(!flush_parked(&mut slot, &None) || slot.is_none());
    while let Ok(c) = rx.try_recv() {
        match c {
            StreamChunk::Token { id, .. } => got.push(id),
            StreamChunk::Done { reason, .. } => assert!(matches!(reason, FinishReason::Stop)),
            StreamChunk::Err(e) => panic!("{e}"),
        }
    }
    assert!(slot.is_none(), "finished after the drain");
    assert_eq!(got, (0..34).collect::<Vec<_>>());
}

/// A parked consumer that never drains is cut after the park timeout.
#[cfg(feature = "cuda")]
#[test]
fn a_parked_consumer_is_cut_after_the_timeout() {
    let (mut slot, _rx) = prefill_test_slot();
    slot.as_mut().unwrap().raw_tokens = true;
    let bundle = prefill_test_bundle("park-timeout");
    let mut n = 0;
    for t in 0..40u32 {
        handle_produced_token(&mut slot, &None, &bundle, t, 1, &mut n, Some(&[]));
    }
    assert!(!flush_parked(&mut slot, &None));
    slot.as_mut().unwrap().parked_at = Some(Instant::now() - PARK_TIMEOUT - PARK_TIMEOUT);
    assert!(flush_parked(&mut slot, &None));
    assert!(slot.is_none());
}

/// A text consumer that falls behind is parked too, not cut at the 33rd chunk: every delta
/// arrives in order, then the terminal.
#[cfg(feature = "cuda")]
#[test]
fn a_slow_text_consumer_is_parked_then_drained() {
    let (mut slot, mut rx) = prefill_test_slot();
    slot.as_mut().unwrap().gen.max_tokens = 40;
    let bundle = prefill_test_bundle("park-text");
    let mut n = 0;
    for _ in 0..40 {
        assert!(!handle_produced_token(
            &mut slot,
            &None,
            &bundle,
            u32::from(b'a'),
            1,
            &mut n,
            Some(&[])
        ));
    }
    assert!(slot
        .as_ref()
        .is_some_and(|s| s.parked_at.is_some() && s.held_finish.is_some()));
    assert!(gpu_decode_feeds(std::slice::from_ref(&slot), 1).is_empty());
    let (mut text, mut done) = (String::new(), false);
    for _ in 0..4 {
        while let Ok(c) = rx.try_recv() {
            match c {
                StreamChunk::Token { text: t, .. } => text.push_str(&t),
                StreamChunk::Done { reason, .. } => done = matches!(reason, FinishReason::Length),
                StreamChunk::Err(e) => panic!("{e}"),
            }
        }
        flush_parked(&mut slot, &None);
    }
    assert!(done && slot.is_none());
    assert_eq!(text, "a".repeat(40));
}

/// Aging must always come first, or a request would be shed before it ever blocks the
/// backfill and the fairness rule would be unreachable.
#[test]
fn the_aging_bound_is_always_inside_the_ttl() {
    under_the_slo_ttl(|| {
        for slo in [0.0, 1.0, 250.0, 5_000.0, 1e9] {
            assert!(
                queue_aging_ms(slo) < queue_ttl_ms(slo),
                "slo {slo}: aging {} ttl {}",
                queue_aging_ms(slo),
                queue_ttl_ms(slo)
            );
        }
        // A disconnect outranks a TTL expiry: there is nobody left to answer 429.
        assert_eq!(
            queue_verdict(true, 1e9, 250.0, JobClass::Normal),
            Queued::Disconnected
        );
        assert_eq!(
            queue_verdict(false, 1e9, 250.0, JobClass::Normal),
            Queued::Expired
        );
        assert_eq!(
            queue_verdict(false, 0.0, 250.0, JobClass::Normal),
            Queued::Retry
        );
        // A nonsensical SLO must not produce a zero or negative bound.
        assert!(queue_aging_ms(f64::NAN).is_finite() && queue_aging_ms(-1.0) > 0.0);
    });
}

fn fault(fatal: bool) -> crate::DeviceErrorInfo {
    crate::DeviceErrorInfo {
        operation: "cuStreamSynchronize".into(),
        code: 719,
        name: "CUDA_ERROR_LAUNCH_FAILED".into(),
        fatal,
    }
}

#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
#[test]
fn fatal_tick_fault_overrides_recoverable_errors_in_either_order() {
    let recoverable = crate::RuntimeError::DeviceFault { info: fault(false) };
    let fatal = crate::RuntimeError::DeviceFault { info: fault(true) };
    for errors in [[&recoverable, &fatal], [&fatal, &recoverable]] {
        let mut tick = None;
        for error in errors {
            note_fault(&mut tick, error);
        }
        note_fault(&mut tick, &crate::RuntimeError::Msg("later message".into()));
        assert!(tick.unwrap().fatal);
    }
}

#[test]
fn unretired_tick_retains_resources_and_closes_full_and_empty_client_queues() {
    let (empty, mut rx_empty) = prefill_test_slot();
    let (full, mut rx_full) = prefill_test_slot();
    let full = full.unwrap();
    for id in 0..full.respond.capacity() {
        full.respond
            .try_send(StreamChunk::Token {
                id: id as u32,
                text: String::new(),
                logprobs: None,
                frame: None,
            })
            .unwrap();
    }
    let resource = Arc::new(());
    let mut slots = [empty, Some(full)];
    quarantine_tick_resources(
        &mut slots,
        resource.clone(),
        &crate::RuntimeError::DeviceFault { info: fault(true) },
    );
    assert!(slots.iter().all(Option::is_none));
    assert_eq!(Arc::strong_count(&resource), 2);
    assert!(matches!(rx_empty.try_recv().unwrap(), StreamChunk::Err(e) if e.is_fatal()));
    assert!(matches!(
        rx_empty.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    ));
    while rx_full.try_recv().is_ok() {}
    assert!(matches!(
        rx_full.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    ));
}

#[test]
fn health_degrades_on_nonfatal_and_recovers_on_success() {
    let h = advance_health(EngineHealth::Healthy, Some(fault(false)));
    assert!(matches!(
        h,
        EngineHealth::Degraded {
            consecutive_failures: 1
        }
    ));
    let h = advance_health(h, Some(fault(false)));
    assert!(matches!(
        h,
        EngineHealth::Degraded {
            consecutive_failures: 2
        }
    ));
    let h = advance_health(h, None);
    assert!(matches!(h, EngineHealth::Healthy));
}

#[test]
fn health_dies_on_fatal_and_stays_dead() {
    let h = advance_health(EngineHealth::Healthy, Some(fault(true)));
    assert!(matches!(h, EngineHealth::Dead(_)));
    // Terminal: neither a clean tick nor a non-fatal fault revives it.
    let h = advance_health(h, None);
    assert!(matches!(h, EngineHealth::Dead(_)));
    let h = advance_health(h, Some(fault(false)));
    assert!(matches!(h, EngineHealth::Dead(_)));
}

#[test]
fn health_ignores_clean_ticks() {
    assert!(matches!(
        advance_health(EngineHealth::Healthy, None),
        EngineHealth::Healthy
    ));
}

/// A batch failure fans out to every fed slot — the typed fault must
/// survive the copy (a fatal fault maps to 503; a Msg would read as 500).
#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
#[test]
fn fanout_preserves_the_typed_fault() {
    let f = crate::RuntimeError::DeviceFault { info: fault(true) };
    assert!(fanout_err(&f, "ignored").is_fatal());
    let plain = crate::RuntimeError::Msg("boom".into());
    assert!(matches!(
        fanout_err(&plain, "boom"),
        crate::RuntimeError::Msg(m) if m == "boom"
    ));
}

fn paging_2layers(max_seqs: i64) -> KvPaging {
    KvPaging {
        block_tokens: 4,
        block_bytes: 64,
        kv_heads: 2,
        head_dim: 8,
        kv_factor: 2,
        max_seqs,
        head_slot_bytes: 64,
        per_layer: vec![
            KvLayerPaging {
                layer_idx: 0,
                buffer_name: "kv_cache_L0".into(),
                initial_blocks: 4,
            },
            KvLayerPaging {
                layer_idx: 1,
                buffer_name: "kv_cache_L1".into(),
                initial_blocks: 4,
            },
        ],
    }
}

/// Prefill ticks must never enter the decode-service EWMA: the rung
/// controller floors its SLO at eight service ticks, so one 420 ms prefill
/// tick moves that floor past a 250 ms target on its own.
#[test]
fn service_sample_excludes_prefill_ticks() {
    assert_eq!(service_sample(420.0, true), None);
    assert_eq!(service_sample(18.3, false), Some(18.3));
    assert_eq!(service_sample(0.0, false), None);

    let mut svc = crate::sched::admission::Ewma::new(0.2);
    for _ in 0..16 {
        svc.update(service_sample(420.0, true).unwrap_or(18.0));
    }
    assert!(svc.get() < 250.0, "decode EWMA stays under the SLO");
    let mut poisoned = crate::sched::admission::Ewma::new(0.2);
    for _ in 0..16 {
        poisoned.update(420.0);
    }
    assert!(poisoned.get() > 250.0, "control: unfiltered EWMA blows it");
}

#[test]
fn kv_reservation_keeps_generated_rows() {
    assert_eq!(reserved_kv_rows(70_000, 700, 0), 70_256);
    assert_eq!(reserved_kv_rows(70_000, 700, 512), 70_640);
    assert_eq!(reserved_kv_rows(4, 0, 0), 5);
    assert_eq!(reserved_kv_rows(4, 2, 9), 13);
}

#[test]
fn decode_rung_attribution_uses_only_fed_slots() {
    let controller = RungController::new(DecodeRungs::new(&[1, 4], 4).unwrap());
    let live_slots = [0usize, 3];
    let feeds = [(live_slots[0], 7u32)];
    let extent = decode_feed_extent(&feeds).unwrap();

    assert_eq!(controller.width(controller.covering(extent)), 1);
    assert_eq!(decode_feed_extent(&[]), None);
}

#[test]
fn decode_progress_uses_completed_steps_and_physical_extent() {
    let feeds = [(0, 7), (3, 9)];
    let progress = completed_decode(&feeds, 2).unwrap();
    assert_eq!(progress.extent, 4);
    assert_eq!(progress.steps.get(), 2);
    assert_eq!(completed_decode(&feeds, 0), None);
    assert_eq!(completed_decode(&[], 4), None);
}

fn prefill_test_bundle(name: &str) -> ModelBundle {
    let dir = std::env::temp_dir().join(format!("plowrt-prefill-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("weights.json"),
        r#"{"network":"prefill-test","gpu":"cpu","num_gpus":1,"parallel":"none","weight_shared":false,"buckets":[]}"#,
    )
    .unwrap();
    let bundle = ModelBundle::load(&dir).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    bundle
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
mod seq_pd {
    use super::*;
    use crate::serve::engine::SeqEngine;
    use crate::serve::pd::{KvExport, KvImage, KvImport, Outcome, ReadyImport};

    #[derive(Default)]
    struct Engine {
        stop: Arc<Vec<u32>>,
        live: bool,
        exports: usize,
        imports: usize,
        capacity: usize,
        seed: Option<u32>,
        logits: Vec<f32>,
        export_fault: bool,
        on_export: Option<Arc<dyn Fn() + Send + Sync>>,
        host_sampling: bool,
    }

    impl SeqEngine for Engine {
        fn logits_row(&self, _: usize, out: &mut Vec<f32>) -> bool {
            out.extend_from_slice(&self.logits);
            !self.logits.is_empty()
        }
        fn host_sampling(&self) -> bool {
            self.host_sampling
        }
        fn stop_ids(&self) -> &Arc<Vec<u32>> {
            &self.stop
        }
        fn batch(&self) -> usize {
            self.capacity.max(1)
        }
        fn release(&mut self, _: usize) {
            self.live = false;
        }
        fn kv_image_key(&self) -> Option<String> {
            Some("key".into())
        }
        fn export_kv_image(
            &mut self,
            _: usize,
            n: u32,
            out: &mut crate::serve::pd::KvBytes,
        ) -> Result<()> {
            assert!(self.live, "export must precede release");
            assert_eq!(n, 3);
            if self.export_fault {
                return Err(crate::RuntimeError::DeviceFault { info: fault(true) });
            }
            self.exports += 1;
            *out = vec![42].into();
            Ok(())
        }
        fn export_kv_image_stream(
            &mut self,
            slot: usize,
            n: u32,
            out: &mut crate::serve::pd::KvBytes,
            publish: &mut dyn FnMut(crate::serve::pd::KvBytes),
        ) -> Result<()> {
            self.export_kv_image(slot, n, out)?;
            if let Some(hook) = &self.on_export {
                publish(vec![42].into());
                hook();
                assert!(self.live, "publication precedes source release");
            }
            Ok(())
        }
        fn import_kv_image(
            &mut self,
            _: usize,
            prompt: &[u32],
            image: &crate::serve::pd::KvBytes,
            first: u32,
        ) -> Result<()> {
            assert_eq!(prompt, [1, 2, 3]);
            assert_eq!(&**image, [42]);
            self.live = true;
            self.imports += 1;
            self.seed = Some(first);
            Ok(())
        }
        fn prefill_turn(&self) -> usize {
            0
        }
        fn advance_prefill_turn(&mut self, _: usize) {
            unreachable!()
        }
        fn prefill_prog_t(&self, _: usize) -> Option<u32> {
            None
        }
        fn packable_prefill_span(&self, _: usize, _: u32) -> Option<packet::dev::PrefillSpan> {
            None
        }
        fn advance_packed_prefill(&mut self, _: &[(usize, &[u32])]) -> Result<()> {
            unreachable!()
        }
        fn prefill_frontier(&self, _: usize) -> Option<usize> {
            None
        }
        fn prefill_chunked_at_most(&mut self, _: usize, _: &[u32], _: u32) -> Result<Option<u32>> {
            unreachable!("import must skip prefill")
        }
        fn multistep_quantum(&self, _: &[(usize, u32)], _: usize) -> Option<usize> {
            None
        }
        fn multi_step(&mut self, _: &[(usize, u32)], _: usize, _: &mut Vec<u32>) -> Result<usize> {
            unreachable!()
        }
        fn step_batch(&mut self, _: &[(usize, u32)]) -> Result<Vec<(usize, u32)>> {
            unreachable!()
        }
    }

    #[test]
    fn every_import_state_is_excluded_from_prefill_and_parks_only_when_safe() {
        let now = Instant::now();
        let (mut slot, client) = prefill_test_slot();
        let s = slot.as_mut().unwrap();
        assert!(s.needs_prefill());
        let (import, deliver) = KvImport::pending(now, Outcome::new(Arc::default(), now));
        s.import = Some(Box::new(import));
        assert!(!s.needs_prefill() && s.waiting_import(false) && !s.waiting_import(true));
        assert!(!s.changes_import());
        s.import.as_mut().unwrap().prepare_with(|| Ok(())).unwrap();
        assert!(s.waiting_import(true) && !s.changes_import());
        assert!(deliver
            .send(ReadyImport {
                image: KvImage {
                    key: "key".into(),
                    rows: 3,
                    bytes: vec![42].into(),
                    handoff_started: now
                },
                token: 120,
                logprobs: None,
                first: now,
                cached_tokens: 0,
            })
            .is_ok());
        assert!(
            !s.changes_import(),
            "the channel is snapshotted before pipeline drain"
        );
        s.import.as_mut().unwrap().poll();
        assert!(s.changes_import() && !s.waiting_import(true) && !s.needs_prefill());
        let (import, deliver) = KvImport::pending(now, Outcome::new(Arc::default(), now));
        s.import = Some(Box::new(import));
        drop(deliver);
        s.import.as_mut().unwrap().poll();
        assert!(s.changes_import() && !s.waiting_import(false) && !s.needs_prefill());
        let (mut import, _deliver) = KvImport::pending(now, Outcome::new(Arc::default(), now));
        import.prepare_with(|| Ok(())).unwrap();
        s.import = Some(Box::new(import));
        drop(client);
        assert!(s.changes_import() && !s.waiting_import(true) && !s.needs_prefill());
    }

    #[test]
    fn the_sequential_slo_planner_never_prefills_a_pending_ready_or_abandoned_import() {
        let now = Instant::now();
        for state in ["pending", "prepared", "ready", "abandoned"] {
            let (slot, _client) = prefill_test_slot();
            let (mut active, _active_client) = prefill_test_slot();
            active.as_mut().unwrap().step = 1;
            active.as_mut().unwrap().out_ids.push(120);
            let mut slots = vec![slot, active];
            let (import, deliver) = KvImport::pending(now, Outcome::new(Arc::default(), now));
            slots[0].as_mut().unwrap().import = Some(Box::new(import));
            if state == "prepared" {
                slots[0]
                    .as_mut()
                    .unwrap()
                    .import
                    .as_mut()
                    .unwrap()
                    .prepare_with(|| Ok(()))
                    .unwrap();
            }
            if state == "ready" {
                assert!(deliver
                    .send(ReadyImport {
                        image: KvImage {
                            key: "key".into(),
                            rows: 3,
                            bytes: vec![42].into(),
                            handoff_started: now
                        },
                        token: 120,
                        logprobs: None,
                        first: now,
                        cached_tokens: 0,
                    })
                    .is_ok());
                slots[0].as_mut().unwrap().import.as_mut().unwrap().poll();
            } else if state == "abandoned" {
                drop(deliver);
                slots[0].as_mut().unwrap().import.as_mut().unwrap().poll();
            }
            #[cfg(feature = "cuda")]
            assert_eq!(gpu_decode_feeds(&slots, 2), [(1, 120)]);
            let plan = amd_slo_plan(
                &Engine {
                    capacity: 2,
                    ..Default::default()
                },
                &slots,
                Default::default(),
                crate::sched::step::Tick {
                    cap_rows: 128,
                    packing: false,
                    rotate: false,
                    turn: 0,
                    slots: 2,
                },
                crate::sched::slo::Targets {
                    ttft_ms: Some(100.),
                    tbt_ms: Some(10.),
                },
                &mut Default::default(),
                now,
            );
            assert!(
                plan.launches
                    .iter()
                    .all(|l| l.spans.iter().all(|s| s.slot != 0))
                    && plan.decodes == [1],
                "{state}: {plan:?}"
            );
        }
    }

    #[test]
    fn engine_dead_pending_fanout_preserves_one_typed_terminal_and_abort() {
        for source_first in [false, true] {
            let now = Instant::now();
            let source = Arc::new(Metrics::default());
            let decode = Arc::new(Metrics::default());
            let outcome = Outcome::new(source.clone(), now);
            let (mut slot, mut client) = prefill_test_slot();
            let (mut import, _deliver) = KvImport::pending(now, outcome.clone());
            import.metrics = Some(decode.clone());
            slot.as_mut().unwrap().import = Some(Box::new(import));
            if source_first {
                assert!(outcome.report_abort());
                slot.as_ref()
                    .unwrap()
                    .respond
                    .try_send(StreamChunk::Err(crate::RuntimeError::Unavailable(
                        "source failed".into(),
                    )))
                    .unwrap();
            }
            fail_slot(
                &mut slot,
                &None,
                crate::RuntimeError::DeviceFault { info: fault(true) },
            );
            assert!(slot.is_none());
            let StreamChunk::Err(error) = client.try_recv().unwrap() else {
                panic!("missing failure");
            };
            assert_eq!(error.is_fatal(), !source_first);
            assert!(client.try_recv().is_err());
            drop(outcome);
            assert_eq!(source.serving.aborted.load(Ordering::Relaxed), 1);
            assert_eq!(decode.serving.aborted.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn pending_import_waits_without_prefill_then_seats_and_counts_decode_once() {
        let now = Instant::now();
        let source = Arc::new(Metrics::default());
        let decode = Arc::new(Metrics::default());
        let bundle = prefill_test_bundle("seq-pending-import");
        let (slot, mut rx) = prefill_test_slot();
        let mut slots = vec![slot];
        let s = slots[0].as_mut().unwrap();
        s.gen.max_tokens = 2;
        s.raw_tokens = true;
        let (mut import, deliver) = KvImport::pending(now, Outcome::new(source.clone(), now));
        import.metrics = Some(decode.clone());
        s.import = Some(Box::new(import));
        let mut e = Engine::default();
        assert!(!seq_seat_imports(
            &mut e,
            &mut slots,
            &None,
            &bundle,
            &[],
            &mut None
        ));
        assert_eq!(e.imports, 0);
        assert!(slots[0].as_ref().unwrap().telemetry.is_none());
        assert_eq!(decode.serving.running.load(Ordering::Relaxed), 0);
        assert!(rx.try_recv().is_err());
        assert!(deliver
            .send(ReadyImport {
                image: KvImage {
                    key: "key".into(),
                    rows: 3,
                    bytes: vec![42].into(),
                    handoff_started: now
                },
                token: 120,
                logprobs: None,
                first: now,
                cached_tokens: 2,
            })
            .is_ok());
        let import_work = seq_seat_imports(&mut e, &mut slots, &None, &bundle, &[], &mut None);
        assert!(import_work && service_sample(12.0, import_work).is_none());
        assert_eq!(e.imports, 1);
        assert_eq!(e.seed, Some(120));
        assert!(matches!(
            rx.try_recv().unwrap(),
            StreamChunk::Token { id: 120, .. }
        ));
        assert!(slots[0].as_ref().unwrap().telemetry.is_some());
        handle_produced_token(&mut slots[0], &None, &bundle, 121, 1, &mut 0, Some(&[]));
        assert!(slots[0].is_none());
        let snapshot = crate::obs::serving::snapshot(&[("m".into(), decode, true)]);
        let m = &snapshot.models[0];
        assert_eq!(
            (
                m.completed,
                m.generated_tokens,
                m.running,
                m.aborted,
                m.e2e.count
            ),
            (1, 2, 0, 0, 1)
        );
        assert_eq!(source.serving.aborted.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_source_failure_closes_the_pending_decode_without_a_second_error_or_abort() {
        let now = Instant::now();
        let source = Arc::new(Metrics::default());
        let decode = Arc::new(Metrics::default());
        let bundle = prefill_test_bundle("seq-abandoned-import");
        let (slot, mut rx) = prefill_test_slot();
        let mut slots = vec![slot];
        let outcome = Outcome::new(source.clone(), now);
        let (mut import, deliver) = KvImport::pending(now, outcome.clone());
        import.metrics = Some(decode.clone());
        slots[0].as_mut().unwrap().import = Some(Box::new(import));
        outcome.settle();
        Metrics::inc(&source.rejected);
        slots[0]
            .as_ref()
            .unwrap()
            .respond
            .try_send(StreamChunk::Err(crate::RuntimeError::Unavailable(
                "source failed".into(),
            )))
            .unwrap();
        drop(deliver);
        let mut e = Engine::default();
        seq_seat_imports(&mut e, &mut slots, &None, &bundle, &[], &mut None);
        assert!(slots[0].is_none());
        assert_eq!(e.imports, 0);
        assert!(matches!(rx.try_recv().unwrap(), StreamChunk::Err(_)));
        assert!(rx.try_recv().is_err());
        drop(outcome);
        assert_eq!(source.rejected.load(Ordering::Relaxed), 1);
        assert_eq!(source.serving.aborted.load(Ordering::Relaxed), 0);
        assert_eq!(decode.serving.aborted.load(Ordering::Relaxed), 0);
        assert_eq!(decode.serving.running.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn preempting_an_admitted_pending_leg_counts_once_and_cancels_its_source() {
        let now = Instant::now();
        let source = Arc::new(Metrics::default());
        let decode = Arc::new(Metrics::default());
        let (slot, mut rx) = prefill_test_slot();
        let mut slots = vec![slot];
        let (mut import, mut deliver) = KvImport::pending(now, Outcome::new(source.clone(), now));
        import.metrics = Some(decode.clone());
        slots[0].as_mut().unwrap().import = Some(Box::new(import));
        preempt_slots(&mut slots, &None).await;
        assert!(slots[0].is_none());
        tokio::time::timeout(std::time::Duration::from_secs(1), deliver.closed())
            .await
            .unwrap();
        assert!(matches!(
            rx.try_recv().unwrap(),
            StreamChunk::Done {
                reason: FinishReason::Preempted,
                ..
            }
        ));
        assert!(rx.try_recv().is_err());
        assert_eq!(decode.serving.preempted.load(Ordering::Relaxed), 1);
        assert_eq!(source.serving.aborted.load(Ordering::Relaxed), 0);
        assert_eq!(decode.serving.aborted.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn fatal_export_fault_reaches_tick_and_handoff() {
        let outcome = Outcome::new(Arc::default(), Instant::now());
        let (sink, mut image) = KvExport::new(outcome);
        let mut e = Engine {
            live: true,
            export_fault: true,
            ..Default::default()
        };
        let mut tick_fault = None;
        seq_release_slot(&mut e, 0, &mut [Some((sink, 3))], &mut tick_fault);
        assert!(tick_fault.unwrap().fatal);
        assert!(matches!(image.try_recv().unwrap(), Err(error) if error.is_fatal()));
        assert!(!e.live);
    }

    #[test]
    fn source_done_and_usage_are_closed_before_early_image_publication() {
        let now = Instant::now();
        let outcome = Outcome::new(Arc::default(), now);
        let (sink, image) = KvExport::new(outcome);
        let (mut prefill, prx) = prefill_test_slot();
        let s = prefill.as_mut().unwrap();
        s.gen.max_tokens = 1;
        s.cached_tokens = 2;
        s.raw_tokens = true;
        s.export = Some(sink.clone());
        handle_produced_token(
            &mut prefill,
            &None,
            &prefill_test_bundle("source-stream-closed"),
            120,
            1,
            &mut 0,
            Some(&[]),
        );
        assert!(prefill.is_none());
        let observed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = observed.clone();
        let channels = parking_lot::Mutex::new((prx, image));
        let mut engine = Engine {
            live: true,
            on_export: Some(Arc::new(move || {
                let mut channels = channels.lock();
                assert!(matches!(
                    channels.0.try_recv().unwrap(),
                    StreamChunk::Token { id: 120, .. }
                ));
                assert!(
                    matches!(channels.0.try_recv().unwrap(), StreamChunk::Done { usage, .. } if usage.cached_tokens == 2)
                );
                assert!(matches!(
                    channels.0.try_recv(),
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected)
                ));
                let image = channels.1.try_recv().unwrap().unwrap();
                assert_eq!((image.rows, &*image.bytes), (3, &[42][..]));
                flag.store(true, Ordering::Release);
            })),
            ..Default::default()
        };
        seq_release_slot(&mut engine, 0, &mut [Some((sink, 3))], &mut None);
        assert!(observed.load(Ordering::Acquire) && !engine.live);
    }

    /// A guided row's host draw stays inside its grammar however the model ranks the
    /// vocabulary, and the request ends on the engine's stop once the value is complete.
    #[cfg(feature = "hf-tokenizer")]
    #[test]
    fn guided_rows_sample_inside_their_grammar_and_stop_when_complete() {
        let bundle = prefill_test_bundle("seq-guided");
        let stop = 256u32;
        let mut pieces: Vec<Option<Vec<u8>>> = (0..=255u8).map(|b| Some(vec![b])).collect();
        pieces.push(None);
        let env = crate::text::guided::GrammarEnv::new(pieces, 257, Vec::new()).unwrap();
        let schema = serde_json::json!({"type": "object", "required": ["intent"],
            "additionalProperties": false,
            "properties": {"intent": {"enum": ["book", "cancel"]}}});
        // The model wants prose, then to stop: the grammar overrules both until it is done.
        let mut e = Engine {
            live: true,
            stop: Arc::new(vec![stop]),
            logits: vec![0.0; 257],
            host_sampling: true,
            ..Default::default()
        };
        for (b, l) in [
            (b'S', 9.0),
            (b'c', 3.0),
            (b'"', 2.0),
            (b'{', 1.0),
            (b'}', 1.0),
        ] {
            e.logits[b as usize] = l;
        }
        for ws in [b' ', b'\n', b'\t', b'\r'] {
            e.logits[ws as usize] = -5.0;
        }
        e.logits[stop as usize] = 8.0;
        for temperature in [0.0, 0.7] {
            let (mut slot, mut rx) = prefill_test_slot();
            let s = slot.as_mut().unwrap();
            s.gen.max_tokens = 64;
            s.gen.params.temperature = temperature;
            s.gen.params.guided = true;
            s.gen.guide = Some(Box::new(env.guide(schema.clone()).unwrap()));
            let mut text = String::new();
            for _ in 0..64 {
                let token = seq_host_token(&e, 0, &mut slot, b'S' as u32);
                handle_produced_token(&mut slot, &None, &bundle, token, 1, &mut 0, Some(&[stop]));
                while let Ok(c) = rx.try_recv() {
                    if let StreamChunk::Token { text: t, .. } = c {
                        text.push_str(&t);
                    }
                }
                if slot.is_none() {
                    break;
                }
            }
            assert!(slot.is_none(), "ended on the stop: {text:?}");
            let v: serde_json::Value = serde_json::from_str(&text).unwrap();
            crate::serve::tools::schema::validate(&schema, &v).unwrap();
            assert_eq!(v["intent"], "cancel", "the model's best allowed choice");
        }
    }

    #[test]
    fn handoff_preserves_prefill_logprobs_then_uses_decode_rows() {
        use crate::text::logprobs::{LogprobRequest, RowStats};

        let bundle = prefill_test_bundle("seq-pd-logprobs");
        let now = Instant::now();
        let outcome = Outcome::new(Arc::default(), now);
        let (sink, mut image) = KvExport::new(outcome.clone());
        let request = LogprobRequest {
            top: 20,
            raw_logits: false,
        };
        let mut e = Engine {
            live: true,
            logits: vec![0.0; 128],
            ..Default::default()
        };
        e.logits[120] = 3.0;
        let expected_first = RowStats::of(&e.logits, request).finish(e.logits[120]);
        let (mut prefill, mut prx) = prefill_test_slot();
        let s = prefill.as_mut().unwrap();
        s.gen.max_tokens = 1;
        s.gen.params.logprobs = Some(request);
        s.raw_tokens = true;
        s.export = Some(sink.clone());
        let token = seq_host_token(&e, 0, &mut prefill, 120);
        handle_produced_token(&mut prefill, &None, &bundle, token, 1, &mut 0, Some(&[]));
        seq_release_slot(&mut e, 0, &mut [Some((sink, 3))], &mut None);
        let StreamChunk::Token { id, logprobs, .. } = prx.try_recv().unwrap() else {
            panic!("prefill token missing");
        };
        assert_eq!(logprobs.as_deref(), Some(&expected_first));

        let (decode, mut drx) = prefill_test_slot();
        let mut slots = vec![decode];
        let s = slots[0].as_mut().unwrap();
        s.gen.max_tokens = 3;
        s.gen.params.logprobs = Some(request);
        s.raw_tokens = true;
        s.import = Some(Box::new(KvImport::ready(
            ReadyImport {
                image: image.try_recv().unwrap().unwrap(),
                token: id,
                logprobs,

                first: now,

                cached_tokens: 0,
            },
            now,
            outcome,
        )));
        // The importing rank has no logits for token 1.
        e.logits.clear();
        seq_seat_imports(&mut e, &mut slots, &None, &bundle, &[], &mut None);
        let StreamChunk::Token { id, logprobs, .. } = drx.try_recv().unwrap() else {
            panic!("imported token missing");
        };
        assert_eq!(id, 120);
        assert_eq!(logprobs.as_deref(), Some(&expected_first));
        assert!(slots[0].as_ref().unwrap().lp.is_none());
        for id in [121, 122] {
            e.logits = vec![0.0; 128];
            e.logits[id as usize] = 5.0;
            let expected = RowStats::of(&e.logits, request).finish(e.logits[id as usize]);
            let token = seq_host_token(&e, 0, &mut slots[0], id);
            handle_produced_token(&mut slots[0], &None, &bundle, token, 1, &mut 0, Some(&[]));
            let StreamChunk::Token {
                id: got, logprobs, ..
            } = drx.try_recv().unwrap()
            else {
                panic!("decode token missing");
            };
            assert_eq!(got, id);
            assert_eq!(logprobs.as_deref(), Some(&expected));
            assert_ne!(logprobs.as_deref(), Some(&expected_first));
        }
        assert!(slots[0].is_none());
    }

    #[test]
    fn handoff_streams_the_prefill_token_and_counts_one_request() {
        let bundle = prefill_test_bundle("seq-pd");
        let (p, d) = (Arc::new(Metrics::default()), Arc::new(Metrics::default()));
        let now = Instant::now();
        let outcome = Outcome::new(p.clone(), now);
        let (sink, mut image) = KvExport::new(outcome.clone());
        let mut exports = vec![Some((sink.clone(), 3))];
        let (mut prefill, mut prx) = prefill_test_slot();
        let s = prefill.as_mut().unwrap();
        s.gen.max_tokens = 1;
        s.raw_tokens = true;
        s.export = Some(sink);
        s.telemetry = Some(RequestMetrics::leg(p.clone(), Leg::Prefill, now, now, 3, 1));
        let mut e = Engine {
            live: true,
            ..Default::default()
        };
        let mut tokens = 0;
        handle_produced_token(&mut prefill, &None, &bundle, 120, 1, &mut tokens, Some(&[]));
        assert!(prefill.is_none());
        seq_release_slot(&mut e, 0, &mut exports, &mut None);
        assert_eq!(e.exports, 1);
        assert!(!e.live);
        assert!(matches!(
            prx.try_recv().unwrap(),
            StreamChunk::Token { id: 120, .. }
        ));
        let image = image.try_recv().unwrap().unwrap();

        let (decode, mut drx) = prefill_test_slot();
        let mut slots = vec![decode];
        let s = slots[0].as_mut().unwrap();
        s.gen.max_tokens = 2;
        s.raw_tokens = true;
        outcome.settle();
        s.telemetry = Some(RequestMetrics::leg(
            d.clone(),
            Leg::Decode { first: now },
            now,
            now,
            3,
            2,
        ));
        s.import = Some(Box::new(KvImport::ready(
            ReadyImport {
                image,
                token: 120,
                logprobs: None,

                first: now,

                cached_tokens: 2,
            },
            now,
            outcome,
        )));
        let mut fault = None;
        seq_seat_imports(&mut e, &mut slots, &None, &bundle, &[], &mut fault);
        let s = slots[0].as_ref().unwrap();
        assert_eq!((s.step, s.pf_pos, s.cached_tokens), (1, 3, 2));
        assert_eq!(s.out_ids, [120]);
        assert!(s.import.is_none());
        assert_eq!(e.seed, Some(120));
        assert!(fault.is_none());
        assert!(matches!(
            drx.try_recv().unwrap(),
            StreamChunk::Token { id: 120, .. }
        ));
        handle_produced_token(
            &mut slots[0],
            &None,
            &bundle,
            121,
            1,
            &mut tokens,
            Some(&[]),
        );
        assert!(slots[0].is_none());
        seq_release_slot(&mut e, 0, &mut exports, &mut None);
        assert_eq!(e.exports, 1);
        assert_eq!(tokens, 2);
        let snap =
            crate::obs::serving::snapshot(&[("m#0".into(), p, true), ("m#1".into(), d, true)]);
        let m = &snap.models[0];
        assert_eq!(
            (m.completed, m.running, m.ttft.count, m.e2e.count),
            (1, 0, 1, 1)
        );
    }

    #[test]
    fn incompatible_images_fail_without_seeding_and_cancelled_exports_are_skipped() {
        let bundle = prefill_test_bundle("seq-pd-refuse");
        for (key, rows) in [("wrong", 3), ("key", 2)] {
            let (slot, mut rx) = prefill_test_slot();
            let mut slots = vec![slot];
            let now = Instant::now();
            slots[0].as_mut().unwrap().import = Some(Box::new(KvImport::ready(
                ReadyImport {
                    image: KvImage {
                        key: key.into(),
                        rows,
                        bytes: vec![42].into(),
                        handoff_started: now,
                    },
                    token: 120,
                    logprobs: None,

                    first: now,

                    cached_tokens: 0,
                },
                now,
                Outcome::new(Arc::default(), now),
            )));
            let mut e = Engine::default();
            seq_seat_imports(&mut e, &mut slots, &None, &bundle, &[], &mut None);
            assert!(slots[0].is_none());
            assert!(e.seed.is_none());
            assert!(!e.live);
            assert!(matches!(rx.try_recv().unwrap(), StreamChunk::Err(_)));
        }
        let (sink, rx) = KvExport::new(Outcome::new(Arc::default(), Instant::now()));
        drop(rx);
        let mut e = Engine {
            live: true,
            ..Default::default()
        };
        seq_release_slot(&mut e, 0, &mut [Some((sink, 3))], &mut None);
        assert_eq!(e.exports, 0);
        assert!(!e.live);
    }
}

/// Thinking control on committed ids: a spent budget commits the forced end in place of the
/// sampled tokens, and the reply cap ends the request as `ReplyCap` with the controller's report.
#[test]
fn thinking_control_forces_the_end_and_caps_the_reply() {
    use crate::serve::think::{ThinkCtl, ThinkLimits, ThinkMarkers, ThinkReport};
    let bundle = prefill_test_bundle("think");
    let (mut slot, mut rx) = prefill_test_slot();
    let s = slot.as_mut().unwrap();
    s.gen.max_tokens = 64;
    s.gen.think = Some(Box::new(ThinkCtl::new(
        Arc::new(ThinkMarkers {
            open: u32::from(b'{'),
            close: u32::from(b'}'),
            channel_label: None,
            newline: vec![u32::from(b'\n')],
        }),
        ThinkLimits {
            budget: Some(3),
            reply_cap: Some(2),
            forced_end: [b'O', b'K', b'}'].map(u32::from).into(),
            grace: 0,
            stop_blank_line: false,
            live: None,
            bias: Default::default(),
            spec_forced: false,
        },
        true,
    )));
    let mut tokens = 0;
    for b in *b"abcdefXYZ" {
        handle_produced_token(
            &mut slot,
            &None,
            &bundle,
            u32::from(b),
            1,
            &mut tokens,
            Some(&[]),
        );
        if slot.is_none() {
            break;
        }
    }
    assert!(slot.is_none(), "the reply cap ended the request");
    let (mut text, mut done) = (String::new(), None);
    while let Ok(chunk) = rx.try_recv() {
        match chunk {
            StreamChunk::Token { text: t, .. } => text.push_str(&t),
            StreamChunk::Done { reason, usage, .. } => done = Some((reason, usage)),
            StreamChunk::Err(e) => panic!("{e}"),
        }
    }
    assert_eq!(text, "abcOK}XY");
    let (reason, usage) = done.unwrap();
    assert!(matches!(reason, FinishReason::ReplyCap));
    assert_eq!(usage.completion_tokens, 8);
    assert_eq!(
        usage.think,
        Some(ThinkReport {
            blocks: 1,
            forced: 1,
            grace_tokens: 0,
            guard_moved: false
        })
    );
}

#[test]
fn a_channel_switch_ends_the_budget_and_starts_the_reply_cap() {
    use crate::serve::think::{ThinkCtl, ThinkLimits, ThinkMarkers};
    let bundle = prefill_test_bundle("think-channel");
    let (mut slot, mut rx) = prefill_test_slot();
    let s = slot.as_mut().unwrap();
    s.gen.max_tokens = 64;
    s.gen.think = Some(Box::new(ThinkCtl::new(
        Arc::new(ThinkMarkers {
            open: u32::from(b'{'),
            close: u32::from(b'}'),
            channel_label: Some("thought".into()),
            newline: vec![u32::from(b'\n')],
        }),
        ThinkLimits {
            budget: Some(2),
            reply_cap: Some(2),
            forced_end: [b'X', b'}'].map(u32::from).into(),
            ..Default::default()
        },
        true,
    )));
    let mut tokens = 0;
    for &b in b"a{response\nHiMore" {
        handle_produced_token(
            &mut slot,
            &None,
            &bundle,
            u32::from(b),
            1,
            &mut tokens,
            Some(&[]),
        );
        if slot.is_none() {
            break;
        }
    }
    assert!(slot.is_none());
    let mut text = String::new();
    let mut done = false;
    while let Ok(chunk) = rx.try_recv() {
        match chunk {
            StreamChunk::Token { text: t, .. } => text.push_str(&t),
            StreamChunk::Done { reason, usage, .. } => {
                assert!(matches!(reason, FinishReason::ReplyCap));
                assert_eq!(usage.think.unwrap().forced, 0);
                done = true;
            }
            StreamChunk::Err(e) => panic!("{e}"),
        }
    }
    assert_eq!(text, "a{response\nHi");
    assert!(done);
}

/// Steering lands in the slot's `logit_bias` for the next sample, over the request's own.
#[test]
fn steering_sets_the_next_samples_logit_bias() {
    use crate::serve::think::{ThinkBias, ThinkCtl, ThinkLimits, ThinkMarkers};
    let bundle = prefill_test_bundle("think-steer");
    let (mut slot, _rx) = prefill_test_slot();
    let s = slot.as_mut().unwrap();
    s.gen.max_tokens = 64;
    s.gen.params.logit_bias = vec![(42, 1.0)];
    s.gen.think = Some(Box::new(ThinkCtl::new(
        Arc::new(ThinkMarkers {
            open: u32::from(b'{'),
            close: u32::from(b'}'),
            channel_label: None,
            newline: vec![u32::from(b'\n')],
        }),
        ThinkLimits {
            forced_end: [u32::from(b'}')].into(),
            bias: ThinkBias {
                base: vec![(42, 1.0)],
                ban_reopen: true,
                ..Default::default()
            },
            ..Default::default()
        },
        true,
    )));
    let mut tokens = 0;
    for b in *b"a}" {
        handle_produced_token(
            &mut slot,
            &None,
            &bundle,
            u32::from(b),
            1,
            &mut tokens,
            Some(&[]),
        );
    }
    let bias = &slot.as_ref().unwrap().gen.params.logit_bias;
    assert_eq!(bias, &[(42, 1.0), (u32::from(b'{'), -100.0)]);
    assert!(slot.as_ref().unwrap().gen.params.needs_host_logits());
}

/// `reply_stop_blank_line`: a blank line after reply text ends the request there, as a stop.
#[test]
fn a_blank_line_in_the_reply_stops_the_request() {
    use crate::serve::think::{ThinkCtl, ThinkLimits, ThinkMarkers};
    let bundle = prefill_test_bundle("think-blank");
    let (mut slot, mut rx) = prefill_test_slot();
    let s = slot.as_mut().unwrap();
    s.gen.max_tokens = 64;
    s.gen.think = Some(Box::new(ThinkCtl::new(
        Arc::new(ThinkMarkers {
            open: u32::from(b'{'),
            close: u32::from(b'}'),
            channel_label: None,
            newline: vec![u32::from(b'\n')],
        }),
        ThinkLimits {
            forced_end: [u32::from(b'}')].into(),
            stop_blank_line: true,
            ..Default::default()
        },
        true,
    )));
    let mut tokens = 0;
    for b in *b"a\n\nb}Hi.\n\nMore" {
        handle_produced_token(
            &mut slot,
            &None,
            &bundle,
            u32::from(b),
            1,
            &mut tokens,
            Some(&[]),
        );
        if slot.is_none() {
            break;
        }
    }
    assert!(slot.is_none());
    let (mut text, mut reason) = (String::new(), None);
    while let Ok(chunk) = rx.try_recv() {
        match chunk {
            StreamChunk::Token { text: t, .. } => text.push_str(&t),
            StreamChunk::Done { reason: r, .. } => reason = Some(r),
            StreamChunk::Err(e) => panic!("{e}"),
        }
    }
    assert_eq!(text, "a\n\nb}Hi.\n");
    assert!(matches!(reason, Some(FinishReason::Stop)));
}

fn prefill_test_slot() -> (Option<Slot>, crate::serve::stream::ChunkReceiver) {
    let (respond, rx) = crate::serve::stream::channel();
    (
        Some(Slot {
            output_cap: 0,
            session_end: false,
            telemetry: None,
            prompt_ids: vec![1, 2, 3],
            out_ids: Vec::new(),
            draw_history: Default::default(),
            first_due: false,
            dev_pen_counted: usize::MAX,
            gen: GenParams::default(),
            respond: respond.into(),
            prefix_offset: 0,
            read_offset: 0,
            executed: 0,
            step: 0,
            pf_pos: 2,
            cached_tokens: 0,
            slot_prefix_keys: None,
            kv: None,
            arrived: Instant::now(),
            stop_tail: String::new(),
            stop_pending: String::new(),
            class: JobClass::Normal,
            raw_tokens: false,
            turn: None,
            turn_key: None,
            speech: None,
            first_out: false,
            first_handoff: 0,
            mm: None,
            export: None,
            import: None,
            cfg: None,
            held: Vec::new(),
            held_finish: None,
            parked_at: None,
            session: None,
            resume: 0,
            lp: None,
            frame: None,
            prefix: None,
        }),
        rx,
    )
}

fn prefix_test_speech() -> SpeechJob {
    SpeechJob {
        slot_prefix_reuse: true,
        frame_codes: vec![10, 11, 20, 21, 30, 31],
        frame_codes_per_row: 2,
        depth: Some(DepthJob {
            seed: 1,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 1,
            ras_temperature: 1.0,
            ras_top_p: 1.0,
            repetition_penalty: 1.0,
            cfg_scale: None,
            semantic_base: 0,
            stop_class: 2048,
            stop_token: 2048,
            maya2: None,
        }),
        ..Default::default()
    }
}

#[test]
fn speech_prefix_keys_cover_tokens_frames_and_speaker_overlays() {
    let (mut slot, _rx) = prefill_test_slot();
    let s = slot.as_mut().unwrap();
    s.speech = Some(Box::new(prefix_test_speech()));
    let a = speech_prefix_keys(s).unwrap();
    s.speech.as_mut().unwrap().frame_codes[3] += 1;
    let b = speech_prefix_keys(s).unwrap();
    assert_eq!(a[0], b[0]);
    assert_ne!(a[1], b[1]);
    s.prompt_ids[0] += 1;
    let c = speech_prefix_keys(s).unwrap();
    assert_ne!(b[0], c[0]);
    assert_eq!(b[1..], c[1..]);
    let sp = s.speech.as_mut().unwrap();
    sp.overlay_pos = vec![1];
    sp.overlay = vec![0.5, 0.75];
    let d = speech_prefix_keys(s).unwrap();
    assert_eq!(c[0], d[0]);
    assert_ne!(c[1], d[1]);
    s.speech.as_mut().unwrap().overlay[1] += 1.0;
    assert_ne!(d[1], speech_prefix_keys(s).unwrap()[1]);
}

#[test]
fn speech_prefix_reuse_rejects_unfinalized_or_unkeyed_inputs() {
    let (mut slot, _rx) = prefill_test_slot();
    let s = slot.as_mut().unwrap();
    s.speech = Some(Box::new(prefix_test_speech()));
    s.speech.as_mut().unwrap().slot_prefix_reuse = false;
    assert!(speech_prefix_keys(s).is_none());
    s.speech.as_mut().unwrap().slot_prefix_reuse = true;
    s.speech.as_mut().unwrap().encode = Some(Box::new(|_, _| Ok(())));
    assert!(speech_prefix_keys(s).is_none());
    s.speech.as_mut().unwrap().encode = None;
    s.speech.as_mut().unwrap().frame_codes.pop();
    assert!(speech_prefix_keys(s).is_none());
    s.speech.as_mut().unwrap().frame_codes.clear();
    assert!(
        speech_prefix_keys(s).is_some(),
        "plain token prompts are keyed too"
    );
    s.speech.as_mut().unwrap().overlay_pos = vec![1];
    assert!(speech_prefix_keys(s).is_none());
    s.speech.as_mut().unwrap().overlay = vec![0.5];
    assert!(speech_prefix_keys(s).is_some());
    s.speech.as_mut().unwrap().overlay_pos = vec![3];
    assert!(speech_prefix_keys(s).is_none());
}

#[test]
fn slot_prefix_fault_epoch_cancels_a_prepared_resume() {
    let (mut slot, _rx) = prefill_test_slot();
    let s = slot.as_mut().unwrap();
    s.resume = 2;
    s.slot_prefix_keys = Some((7, vec![1, 2, 3]));
    reconcile_slot_prefix(s, 7);
    assert_eq!(s.resume, 2);
    reconcile_slot_prefix(s, 8);
    assert_eq!(s.resume, 0);
    assert!(s.slot_prefix_keys.is_none());
    s.resume = 2;
    reconcile_slot_prefix(s, 9);
    assert_eq!(s.resume, 2, "session retention has separate provenance");
}

#[test]
fn depth_packing_requires_the_terminal_decode_embedding_to_match_prefill() {
    let (mut slot, _rx) = prefill_test_slot();
    let s = slot.as_mut().unwrap();
    s.speech = Some(Box::new(prefix_test_speech()));
    assert!(depth_prompt_can_pack(s));
    s.speech.as_mut().unwrap().overlay_pos = vec![2];
    assert!(
        !depth_prompt_can_pack(s),
        "terminal speaker anchor must be prefilled"
    );
    s.speech.as_mut().unwrap().overlay_pos = vec![1];
    assert!(
        depth_prompt_can_pack(s),
        "earlier overlays are staged by packed prefill"
    );
    s.speech.as_mut().unwrap().encode = Some(Box::new(|_, _| Ok(())));
    assert!(
        !depth_prompt_can_pack(s),
        "pending encoders may create terminal overlays"
    );
    s.speech.as_mut().unwrap().encode = None;
    s.speech.as_mut().unwrap().depth = None;
    assert!(!depth_prompt_can_pack(s));
}

#[test]
fn depth_pack_opt_out_keeps_warm_and_simultaneous_prompts_serial() {
    let (mut a, _ra) = prefill_test_slot();
    let (mut b, _rb) = prefill_test_slot();
    for s in [&mut a, &mut b].into_iter().flatten() {
        s.pf_pos = 0;
        s.speech = Some(Box::new(prefix_test_speech()));
    }
    // Two simultaneous prompts, one resuming a reused prefix: the packed route's best case.
    a.as_mut().unwrap().resume = 2;
    let mut slots = vec![a, b];
    assert!(depth_route_packs(true, true, &slots, 2, |_| false));
    assert!(!depth_route_packs(false, true, &slots, 2, |_| false));
    assert!(!depth_route_packs(true, false, &slots, 2, |_| false));
    // Serial prefill then advances each prompt to completion without a route change.
    for done in 1..=2 {
        slots[0].as_mut().unwrap().pf_pos = done;
        assert!(!depth_route_packs(false, true, &slots, 2, |_| false));
    }
    slots[0].as_mut().unwrap().step = 1;
    slots[1].as_mut().unwrap().step = 1;
    assert!(!depth_route_packs(false, true, &slots, 2, |_| false));
}

#[test]
fn depth_packing_admits_a_warm_single_prompt_without_waiting_for_a_peer() {
    let (mut a, _ra) = prefill_test_slot();
    let (mut b, _rb) = prefill_test_slot();
    for s in [&mut a, &mut b].into_iter().flatten() {
        s.pf_pos = 0;
        s.speech = Some(Box::new(prefix_test_speech()));
    }
    let mut slots = vec![a, None];
    assert!(
        !depth_prompts_pack(&slots, 2, |_| false),
        "a cold single prompt stays serial"
    );
    let (mut live, _rl) = prefill_test_slot();
    live.as_mut().unwrap().step = 1;
    slots[1] = live;
    assert!(
        depth_prompts_pack(&slots, 2, |_| false),
        "a single prompt beside a decoding row packs"
    );
    slots[1] = None;
    slots[0].as_mut().unwrap().resume = 2;
    assert!(depth_prompts_pack(&slots, 2, |_| false));
    slots[0].as_mut().unwrap().resume = 1;
    assert!(!depth_prompts_pack(&slots, 2, |_| false));
    slots[1] = b;
    assert!(depth_prompts_pack(&slots, 2, |_| false));
    slots[0].as_mut().unwrap().pf_pos = 1;
    assert!(
        !depth_prompts_pack(&slots, 2, |_| false),
        "serial work cannot change routes mid-prompt"
    );
    assert!(depth_prompts_pack(&slots, 2, |i| i == 0));
    slots[1]
        .as_mut()
        .unwrap()
        .speech
        .as_mut()
        .unwrap()
        .overlay_pos = vec![2];
    assert!(!depth_prompts_pack(&slots, 2, |_| true));
}

#[test]
fn cached_speech_tails_join_native_decode_without_prefilling_cold_peers() {
    let (mut a, _ra) = prefill_test_slot();
    let (mut b, _rb) = prefill_test_slot();
    for s in [&mut a, &mut b].into_iter().flatten() {
        s.pf_pos = 0;
        s.resume = s.prompt_ids.len() - 1;
        s.speech = Some(Box::new(prefix_test_speech()));
    }
    let mut slots = vec![a, None];
    assert!(depth_cached_tails(&slots, 2, |_| false, |_| true));
    assert!(!depth_cached_tails(&slots, 0, |_| false, |_| true));
    slots[1] = b;
    assert!(depth_cached_tails(&slots, 2, |_| false, |_| true));
    slots[1].as_mut().unwrap().resume = 0;
    assert!(!depth_cached_tails(&slots, 2, |_| false, |_| true));
    slots[1].as_mut().unwrap().pf_pos = 2;
    assert!(!depth_cached_tails(&slots, 2, |_| false, |_| true));
    assert!(depth_cached_tails(&slots, 2, |i| i == 1, |_| true));
    slots[1].as_mut().unwrap().pf_pos = 0;
    slots[1].as_mut().unwrap().step = 1;
    assert!(depth_cached_tails(&slots, 2, |_| false, |_| true));
    slots[0].as_mut().unwrap().step = 1;
    assert!(!depth_cached_tails(&slots, 2, |_| false, |_| true));
}

#[test]
fn cached_speech_tails_keep_embedding_and_prefix_safety_guards() {
    let (mut slot, rx) = prefill_test_slot();
    let s = slot.as_mut().unwrap();
    s.pf_pos = 0;
    s.resume = s.prompt_ids.len() - 1;
    s.speech = Some(Box::new(prefix_test_speech()));
    let mut slots = vec![slot];
    assert!(!depth_cached_tails(&slots, 1, |_| false, |_| false));
    assert!(depth_cached_tails(&slots, 1, |_| false, |_| true));
    assert!(
        !depth_cached_tails(&slots, 1, |_| true, |_| true),
        "admitted cache misses must prefill their actual frontier"
    );
    slots[0].as_mut().unwrap().resume = usize::MAX;
    assert!(!depth_cached_tails(&slots, 1, |_| false, |_| true));
    let s = slots[0].as_mut().unwrap();
    s.resume = s.prompt_ids.len() - 1;
    s.speech.as_mut().unwrap().overlay_pos = vec![2];
    assert!(!depth_cached_tails(&slots, 1, |_| false, |_| true));
    slots[0]
        .as_mut()
        .unwrap()
        .speech
        .as_mut()
        .unwrap()
        .overlay_pos
        .clear();
    drop(rx);
    assert!(!depth_cached_tails(&slots, 1, |_| false, |_| true));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU correctness; SPEECH_BATCH_TEST_ASSETS, PLOW_VMM_PREFIX=1, RUST_MIN_STACK=67108864; run through gpuq"]
fn cached_speech_tail_uses_native_decode_at_serving_widths() {
    use crate::asset::devblob::DevBlob;
    use crate::device::cuda::CudaBackend;
    use crate::exec::gpu::{GpuEngine, PfBatchReq};
    use plow_asset::fish_depth::Manifest;

    let assets = std::path::PathBuf::from(std::env::var("SPEECH_BATCH_TEST_ASSETS").unwrap());
    let raw = std::fs::read(assets.join("model.pkt")).unwrap();
    let blob = DevBlob::parse(&raw).unwrap();
    let m: Manifest = serde_json::from_slice(
        blob.reserved_metadata(&raw, plow_asset::fish_depth::SECTION)
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    let contract = m.packed.as_ref().unwrap();
    let mut e = GpuEngine::load(
        Arc::new(CudaBackend::new(0).unwrap()),
        &assets,
        &assets.join("checkpoint"),
    )
    .unwrap();
    assert!(e.pf_compact() && e.slot_prefix_reuse_supported());
    let live = crate::config::RuntimeConfig::get().nv.vmm_live;
    assert_eq!(!e.slot_resume_supported(), live);
    let k = m.codebooks as usize;
    for n in [1, 8, 32] {
        let warm = if live { 1 } else { n };
        let mut slots = Vec::new();
        let mut receivers = Vec::new();
        for i in 0..n {
            let (mut slot, rx) = prefill_test_slot();
            let s = slot.as_mut().unwrap();
            s.prompt_ids = (0..14 + i % 3)
                .map(|p| (31 + (i * 17 + p * 7919) as u32) % contract.input_vocab)
                .collect();
            *s.prompt_ids.last_mut().unwrap() = m.semantic_base;
            assert!(e.depth_prompt_tail_can_decode(m.semantic_base));
            s.pf_pos = 0;
            s.gen.max_tokens = 2;
            let mut speech = prefix_test_speech();
            speech.frame_codes_per_row = k;
            speech.frame_codes = (0..s.prompt_ids.len() * k)
                .map(|c| (i + c) as u32 % 16)
                .collect();
            s.speech = Some(Box::new(speech));
            assert_eq!(
                e.admit_packed_slot(i, &s.prompt_ids, s.prompt_ids.len() + 2)
                    .unwrap(),
                Some(0)
            );
            slots.push(slot);
            receivers.push(rx);
        }
        let pack: Vec<_> = (0..n)
            .rev()
            .map(|i| (i, 0, slots[i].as_ref().unwrap().prompt_ids.len() - 1))
            .collect();
        if e.tensor_bytes("in.encoder_overlay_index").is_some() {
            gpu_speech_pack_inputs(&mut e, &slots, &pack).unwrap();
        }
        gpu_speech_pack_codes(&mut e, &slots, &pack).unwrap();
        let reqs: Vec<_> = pack
            .iter()
            .map(|&(slot, c0, len)| PfBatchReq {
                slot,
                prompt: &slots[slot].as_ref().unwrap().prompt_ids,
                c0,
                len,
            })
            .collect();
        e.prefill_batched(&reqs).unwrap();
        for s in slots.iter_mut().flatten() {
            s.pf_pos = s.prompt_ids.len() - 1;
        }
        e.fish_seed_slots(&depth_seed_rows(&slots, n, |i| e.packed_slot_ready(i)))
            .unwrap();
        let feeds: Vec<_> = (0..n)
            .rev()
            .map(|i| (i, *slots[i].as_ref().unwrap().prompt_ids.last().unwrap()))
            .collect();
        let mut tokens = Vec::new();
        e.step_slots(&feeds, &mut tokens).unwrap();
        let mut reference = vec![Vec::new(); n];
        for (i, row) in reference.iter_mut().enumerate() {
            e.logits_row(i, row).unwrap();
            let s = slots[i].as_mut().unwrap();
            if i >= warm {
                e.rewind_slot(i, s.prompt_ids.len() - 1).unwrap();
                s.step = 1;
                continue;
            }
            let keys = speech_prefix_keys(s).unwrap();
            e.keep_slot_prefix(i, e.slot_prefix_epoch(), keys.clone());
            e.retire_slot(i, false);
            s.pf_pos = 0;
            s.resume = e.reuse_slot_prefix(i, &keys);
            assert_eq!(s.resume, s.prompt_ids.len() - 1, "c{n} slot{i}");
            s.slot_prefix_keys = Some((e.slot_prefix_epoch(), keys));
        }
        assert!(gpu_depth_packs(&e, &slots, n));
        let compact = e.pf_compact()
            && !depth_cached_tails(
                &slots,
                n,
                |i| e.packed_slot_ready(i),
                |token| e.depth_prompt_tail_can_decode(token),
            );
        assert!(
            !compact,
            "a cached compatible tail must stay on native decode"
        );
        let mut completed = Vec::new();
        let mut pending_feeds: Vec<_> = feeds.iter().copied().filter(|&(i, _)| i >= warm).collect();
        let cold = pending_feeds.is_empty();
        let live_feeds = pending_feeds.clone();
        let mut unified = Vec::new();
        let mut sampled = false;
        assert!(gpu_prefill_batched_pass(
            &mut e,
            &mut slots,
            n,
            &None,
            cold,
            compact,
            false,
            &mut completed,
            &mut pending_feeds,
            &mut unified,
            &mut sampled,
            &mut crate::sched::ride::RideCost::default(),
            std::time::Duration::ZERO,
            0,
            &mut Vec::new(),
            &crate::obs::Metrics::default(),
            &crate::serve::policy::PolicyState::new(crate::serve::policy::objective()),
        )
        .is_none());
        assert!(completed.is_empty() && unified.is_empty());
        assert_eq!(pending_feeds, live_feeds);
        let seeds = depth_seed_rows(&slots, n, |i| e.packed_slot_ready(i));
        assert_eq!(seeds.len(), warm);
        e.fish_seed_slots(&seeds).unwrap();
        e.step_slots(&feeds, &mut tokens).unwrap();
        for (i, expected) in reference.iter().enumerate() {
            let mut actual = Vec::new();
            e.logits_row(i, &mut actual).unwrap();
            assert_eq!(
                actual, *expected,
                "c{n} slot{i} cached native logits differ"
            );
            e.retire_slot(i, false);
        }
        eprintln!(
            "c{n}: {warm} cached tails join {} live rows without prefill; native full logits exact",
            n - warm
        );
    }
}

#[test]
fn depth_packing_host_controller_requires_the_packet_capability() {
    let controller = crate::tts::maya2::Controller::parse(
        r#"{"cb0":{"temperature":0.9,"top_k":64,"top_p":1.0,"presence_penalty":0.8,
        "penalty_window":12,"stop_p":0.35,"stop_hazard":0.6,"min_frames_floor":4},
        "guard":{"dur_k":2.2,"dur_margin_s":1.2,"stall":32,"period_win":64,"period_thr":0.7,
        "pmin":2,"pmax":16,"start":32,"every":2,"boost":4.0,"backstop":24,"hist":96,"hard_cap":1500},
        "frame_s":0.08,"chunk_s":20.0,"gap_s":0.15,"frames_prior":{},"duration_prior":{}}"#,
    ).unwrap();
    let (mut slot, _rx) = prefill_test_slot();
    let s = slot.as_mut().unwrap();
    let mut sp = prefix_test_speech();
    sp.depth.as_mut().unwrap().maya2 =
        Some(controller.plan("Hello.", "en", None, controller.cb0, 1));
    sp.slot_prefix_reuse = false;
    s.speech = Some(Box::new(sp));
    assert!(!depth_prompt_can_pack(s));
    s.speech.as_mut().unwrap().slot_prefix_reuse = true;
    assert!(depth_prompt_can_pack(s));
    s.speech.as_mut().unwrap().overlay_pos = vec![2];
    assert!(!depth_prompt_can_pack(s));
}

#[test]
fn depth_seed_rows_include_only_live_completed_prompt_tails_in_slot_order() {
    let mut slots = Vec::new();
    let mut receivers = Vec::new();
    for _ in 0..6 {
        let (mut slot, rx) = prefill_test_slot();
        slot.as_mut().unwrap().speech = Some(Box::new(prefix_test_speech()));
        slots.push(slot);
        receivers.push(rx);
    }
    slots[0].as_mut().unwrap().pf_pos = 1;
    slots[2].as_mut().unwrap().step = 1;
    receivers[3].close();
    slots[4]
        .as_mut()
        .unwrap()
        .speech
        .as_mut()
        .unwrap()
        .frame_codes
        .clear();
    let rows = depth_seed_rows(&slots, 6, |i| i != 5);
    assert_eq!(rows.as_slice(), [(1, &[30, 31][..]), (4, &[][..])]);
    assert!(depth_seed_rows(&slots, 1, |_| true).is_empty());
    assert!(depth_seed_rows(&slots, 6, |_| false).is_empty());
}

#[cfg(feature = "cuda")]
#[test]
fn tick_due_takes_turn_deadlines_and_keeps_classes_without_turns() {
    use crate::serve::cosched::{Due, Urgency};
    let model = crate::sched::cost::id("mux-test-tick-due");
    let waiting = std::collections::VecDeque::new();
    let (mut prompt, _rx) = prefill_test_slot();
    let (mut fin, _rx2) = prefill_test_slot();
    let now = Instant::now();
    let arrived = prompt.as_ref().unwrap().arrived;
    fin.as_mut().unwrap().class = JobClass::Final;
    // No turns: the class mapping, anchored at the oldest job of the winning class.
    let slots = vec![prompt.take(), None];
    assert_eq!(
        tick_due(&slots, &waiting, model, now).deadline,
        Due::from_urgency(Urgency::Deadline, arrived).deadline
    );
    let mut slots = slots;
    slots[1] = fin;
    assert_eq!(
        tick_due(&slots, &waiting, model, now).deadline,
        Due::from_urgency(Urgency::Final, slots[1].as_ref().unwrap().arrived).deadline
    );
    // A prompt whose turn ended speech 1.4 s ago is tighter than a fresh ASR final.
    let speech_end = now
        .checked_sub(std::time::Duration::from_millis(1400))
        .unwrap();
    slots[0].as_mut().unwrap().turn = Some(crate::serve::turns::TurnTimes {
        speech_end: Some(speech_end),
        budget: std::time::Duration::from_millis(1500),
        ..Default::default()
    });
    let d = tick_due(&slots, &waiting, model, now);
    assert!(d.deadline <= speech_end + std::time::Duration::from_millis(1500));
    assert!(d.slack(now) < Due::from_urgency(Urgency::Final, now).slack(now));
    // The same turn with time to spare yields to the final.
    slots[0].as_mut().unwrap().turn.as_mut().unwrap().speech_end = Some(now);
    let d = tick_due(&slots, &waiting, model, now);
    assert_eq!(
        d.deadline,
        Due::from_urgency(Urgency::Final, slots[1].as_ref().unwrap().arrived).deadline
    );
}

#[test]
fn a_live_slot_sees_its_turns_first_audio() {
    use crate::serve::turns::{table, Kind, Stage};
    let now = Instant::now();
    let session: Arc<str> = "mux-test-refresh-turn".into();
    let key = table()
        .join(&session, None, Kind::Llm, now, None, None, None)
        .key;
    let (mut slot, _rx) = prefill_test_slot();
    let s = slot.as_mut().unwrap();
    s.turn = table().times(&key);
    s.turn_key = Some(key.clone());
    let mut slots = vec![slot];
    refresh_turns(&mut slots);
    assert!(slots[0]
        .as_ref()
        .unwrap()
        .turn
        .unwrap()
        .tts_first_audio
        .is_none());
    table().stamp(&key, Stage::TtsFirst, now);
    refresh_turns(&mut slots);
    assert_eq!(
        slots[0].as_ref().unwrap().turn.unwrap().tts_first_audio,
        Some(now)
    );
}

/// A stateful-codec stream hands its downstream step the device at each frame count that
/// step waits for until audio is heard; a plain one once, at its first tokens.
#[test]
fn first_audio_hands_off_at_each_step_until_heard() {
    let fa = Arc::new(FirstAudio::new(2));
    let job = SpeechJob {
        first_tokens: 2,
        first_audio: Some(fa.clone()),
        ..Default::default()
    };
    let (mut out, mut last) = (true, 0);
    let mut due = |n| first_handoff(Some(&job), n, &mut out, &mut last);
    assert!(!due(1));
    assert!(due(2));
    assert!(!due(2), "one handoff per boundary");
    assert!(!due(3), "a growing count at the same boundary");
    fa.set_next(4);
    assert!(!due(3));
    assert!(due(4));
    fa.hear();
    fa.set_next(5);
    assert!(!due(5));
    assert!(!out);
    let plain = SpeechJob {
        first_tokens: 2,
        ..Default::default()
    };
    let (mut out, mut last) = (true, 0);
    assert!(!first_handoff(Some(&plain), 1, &mut out, &mut last));
    assert!(out);
    assert!(first_handoff(Some(&plain), 2, &mut out, &mut last));
    assert!(!out);
}

/// A turn's speech stream is its first audio only until the tokens that audio renders from;
/// after them its ticks are stream decode, behind the first render.
#[test]
fn a_speech_stream_is_first_audio_until_its_first_tokens() {
    use crate::serve::cosched::Band;
    let (model, now) = (
        crate::sched::cost::id("mux-test-first-tokens"),
        Instant::now(),
    );
    let t = crate::serve::turns::TurnTimes {
        speech_end: Some(now),
        ..Default::default()
    };
    let e = crate::serve::deadlines::Ests::default();
    let zero = std::time::Duration::ZERO;
    let band = |first: Option<usize>, step| {
        turn_job_due(
            model,
            JobClass::Critical,
            first,
            step,
            zero,
            zero,
            now,
            &t,
            &e,
            now,
        )
        .band
    };
    assert_eq!(band(Some(20), 19), Band::First);
    assert_eq!(band(Some(20), 20), Band::Stream);
    assert_eq!(band(None, 0), Band::First, "an LLM prompt");
    assert_eq!(band(None, 1), Band::Stream, "LLM decode");
    let asr = turn_job_due(
        model,
        JobClass::Final,
        Some(CRITICAL_TOKENS),
        3,
        zero,
        zero,
        now,
        &t,
        &e,
        now,
    );
    assert_eq!(asr.band, Band::Final, "an ASR final, every step");
}

#[cfg(feature = "cuda")]
#[test]
fn device_argmax_requires_unmodified_greedy_logits() {
    let mut params = crate::text::sample::SamplingParams::default();
    assert!(!gpu_argmax_eligible(&params));
    params.temperature = 0.0;
    assert!(gpu_argmax_eligible(&params));
    params.temperature = 1.0;
    params.top_k = 1;
    assert!(gpu_argmax_eligible(&params));
    params.repetition_penalty = 1.1;
    assert!(!gpu_argmax_eligible(&params));
    params.repetition_penalty = 1.0;
    params.logit_bias.push((1, 10.0));
    assert!(!gpu_argmax_eligible(&params));
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_cold_prefill_yields_after_first_token_without_advancing_twice() {
    let bundle = prefill_test_bundle("ready");
    let (mut slot, mut rx) = prefill_test_slot();
    let feeds: Vec<(usize, u32)> = Vec::new();
    let mut tokens = 0;
    assert!(!gpu_prefill_should_yield(false, false, slot.as_ref()));
    assert!(gpu_prefill_should_yield(true, false, slot.as_ref()));

    slot.as_mut().unwrap().pf_pos = 3;
    assert!(!handle_produced_token(
        &mut slot,
        &None,
        &bundle,
        65,
        1,
        &mut tokens,
        Some(&[])
    ));
    assert!(gpu_prefill_should_yield(
        !feeds.is_empty(),
        false,
        slot.as_ref()
    ));
    assert!(!gpu_prefill_should_yield(
        !feeds.is_empty(),
        true,
        slot.as_ref()
    ));
    assert!(feeds.is_empty(), "new decoder waits for the next tick");
    let ready = slot.as_ref().unwrap();
    assert_eq!((ready.step, ready.executed, tokens), (1, 1, 1));
    assert_eq!(ready.out_ids, [65]);
    assert!(matches!(
        rx.try_recv().unwrap(),
        StreamChunk::Token { id: 65, .. }
    ));
    assert!(matches!(
        rx.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    ));

    rx.close();
    assert!(!gpu_prefill_should_yield(false, false, slot.as_ref()));
}

/// Bytes held back as a possible stop-string prefix are released when the request ends on
/// its budget or on a stop token instead of being dropped.
#[cfg(feature = "cuda")]
#[test]
fn held_stop_prefix_is_released_at_finish() {
    let bundle = prefill_test_bundle("stop-held");
    // "STOP" never completes: "ST" is held, then the budget (2) or the stop token (0) ends it.
    for (ids, max_tokens) in [
        (&[b'S' as u32, b'T' as u32][..], 2),
        (&[b'S' as u32, b'T' as u32, 0][..], 8),
    ] {
        let (mut slot, mut rx) = prefill_test_slot();
        let s = slot.as_mut().unwrap();
        s.gen.max_tokens = max_tokens;
        s.gen.stop = vec!["STOP".into()];
        let mut tokens = 0;
        for &id in ids {
            handle_produced_token(&mut slot, &None, &bundle, id, 1, &mut tokens, Some(&[0]));
        }
        assert!(slot.is_none(), "the request finished");
        let mut text = String::new();
        let mut done = false;
        while let Ok(chunk) = rx.try_recv() {
            match chunk {
                StreamChunk::Token { text: t, .. } => text.push_str(&t),
                StreamChunk::Done { .. } => done = true,
                StreamChunk::Err(e) => panic!("{e}"),
            }
        }
        assert!(done);
        assert_eq!(text, "ST", "max_tokens {max_tokens}");
    }
}

/// A partial UTF-8 sequence held for its continuation is emitted when the stream ends on its
/// budget or a stop token, once, and the stop token's own text stays out.
#[cfg(feature = "cuda")]
#[test]
fn a_held_partial_utf8_tail_is_flushed_at_finish() {
    let bundle = prefill_test_bundle("fffd-held");
    for (ids, max_tokens) in [
        (&[u32::from(b'a'), 0xC3][..], 2),
        (&[u32::from(b'a'), 0xC3, u32::from(b'Z')][..], 8),
    ] {
        let (mut slot, mut rx) = prefill_test_slot();
        slot.as_mut().unwrap().gen.max_tokens = max_tokens;
        let mut tokens = 0;
        for &id in ids {
            handle_produced_token(
                &mut slot,
                &None,
                &bundle,
                id,
                1,
                &mut tokens,
                Some(&[u32::from(b'Z')]),
            );
        }
        assert!(slot.is_none(), "the request finished");
        let (mut text, mut done) = (String::new(), false);
        while let Ok(chunk) = rx.try_recv() {
            match chunk {
                StreamChunk::Token { text: t, .. } => text.push_str(&t),
                StreamChunk::Done { .. } => done = true,
                StreamChunk::Err(e) => panic!("{e}"),
            }
        }
        assert!(done);
        assert_eq!(text, "a\u{FFFD}", "max_tokens {max_tokens}");
    }
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_cold_prefill_continues_after_first_token_finishes_or_cancels() {
    let bundle = prefill_test_bundle("finished");
    for (stop_ids, max_tokens, cancel) in [
        (&[65][..], 4, false),
        (&[][..], 1, false),
        (&[][..], 4, true),
    ] {
        let (mut slot, mut rx) = prefill_test_slot();
        slot.as_mut().unwrap().gen.max_tokens = max_tokens;
        if cancel {
            rx.close();
        }
        let mut tokens = 0;
        let disconnected = handle_produced_token(
            &mut slot,
            &None,
            &bundle,
            65,
            1,
            &mut tokens,
            Some(stop_ids),
        );
        assert_eq!(disconnected, cancel);
        assert!(slot.is_none());
        assert!(!gpu_prefill_should_yield(false, false, slot.as_ref()));
        assert!(!gpu_prefill_should_yield(false, true, slot.as_ref()));
        assert!(gpu_prefill_should_yield(true, false, slot.as_ref()));
    }
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
#[test]
fn amd_mixed_admission_obeys_rotation_age_and_total_prefill_budget() {
    let now = Instant::now();
    let candidates = vec![
        (0, now, 512),
        (2, now - std::time::Duration::from_secs(1), 512),
        (3, now, 0),
    ];
    assert_eq!(
        amd_mixed_prefill_pack(candidates.clone(), 700, true, 1, 4),
        [(2, 512), (0, 188)]
    );
    assert_eq!(
        amd_mixed_prefill_pack(candidates.clone(), 127, false, 0, 4),
        [(2, 127)]
    );
    assert!(amd_mixed_prefill_pack(candidates, 0, true, 0, 4).is_empty());
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
#[test]
fn amd_token_batch_pack_takes_whole_chunks_in_pool_order_and_never_cuts() {
    let now = Instant::now();
    let pool = vec![
        (4, now, 700),
        (1, now, 300),
        (7, now, 2048),
        (2, now, 0),
        (9, now, 900),
    ];
    // 700 + 300 fit; 2048 does not and is skipped, not sliced; 900 fits what is left.
    assert_eq!(
        amd_token_batch_pack(&pool, 2028),
        [(4, 700), (1, 300), (9, 900)]
    );
    // Exactly full.
    assert_eq!(amd_token_batch_pack(&pool, 1000), [(4, 700), (1, 300)]);
    let suffixes = vec![(0, now, 512), (1, now, 512)];
    assert_eq!(amd_token_batch_pack(&suffixes, 1024), [(0, 512), (1, 512)]);
    // Nothing fits: no member is cut to fit.
    assert!(amd_token_batch_pack(&pool, 299).is_empty());
    assert!(amd_token_batch_pack(&[], 4096).is_empty());
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
#[test]
fn pf_hold_waits_for_rows_or_age_and_only_under_decode() {
    use super::{amd_pf_hold, PfHold};
    let spec = Some((8192u32, 400.0, 16usize));
    let ones = |n: usize| std::iter::repeat((1024usize, false, 1.0f64)).take(n);
    assert_eq!(amd_pf_hold(None, 128, ones(1)), PfHold::Off);
    assert_eq!(amd_pf_hold(spec, 8, ones(1)), PfHold::Off);
    assert_eq!(amd_pf_hold(spec, 128, ones(5)), PfHold::Held);
    assert_eq!(amd_pf_hold(spec, 128, ones(6)), PfHold::Release(8192));
    assert_eq!(
        amd_pf_hold(
            spec,
            128,
            [(1024, false, 10.0), (1024, false, 401.0)].into_iter()
        ),
        PfHold::Release(8192)
    );
    assert_eq!(
        amd_pf_hold(spec, 128, [(4096, false, 1.0)].into_iter()),
        PfHold::Held
    );
    assert_eq!(
        amd_pf_hold(
            spec,
            128,
            [(4096, false, 1.0), (4096, false, 1.0)].into_iter()
        ),
        PfHold::Release(8192)
    );
    assert_eq!(
        amd_pf_hold(spec, 128, [(1024, true, 1.0)].into_iter()),
        PfHold::Release(8192)
    );
    assert_eq!(
        amd_pf_hold(spec, 128, std::iter::empty()),
        PfHold::Release(8192)
    );
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
#[test]
fn amd_prefill_scheduler_controls_are_bounded() {
    assert_eq!(amd_prefill_tick_cap(false, false, 2048), u32::MAX);
    assert_eq!(amd_prefill_tick_cap(true, false, 0), u32::MAX);
    assert_eq!(amd_prefill_tick_cap(true, true, 2048), u32::MAX);
    assert_eq!(amd_prefill_tick_cap(true, false, 2048), 2048);
    assert!(amd_defer_decode(true, true));
    assert!(!amd_defer_decode(true, false));
    assert!(!amd_defer_decode(false, true));

    let t0 = Instant::now();
    let t1 = t0 + std::time::Duration::from_millis(1);
    let candidates = || [(0, t0), (1, t1), (2, t1)];
    assert_eq!(amd_prefill_pick(candidates(), false, 2, 3), Some(0));
    assert_eq!(amd_prefill_pick(candidates(), true, 1, 3), Some(1));
    assert_eq!(amd_prefill_pick(candidates(), true, 2, 3), Some(2));
    assert_eq!(amd_prefill_pick(candidates(), true, 3, 3), Some(0));
    assert_eq!(amd_prefill_pick([(3, t0), (2, t0)], false, 0, 4), Some(2));
}

#[cfg(feature = "hsa")]
#[test]
fn amd_prefill_pack_rotates_filters_and_respects_budget() {
    use packet::dev::{PrefillSpan, PREFILL_SPAN_RESET_STATE};

    let span = |slot, rows, program| PrefillSpan {
        row0: 99,
        n_rows: rows,
        slot,
        flags: if slot == 0 {
            PREFILL_SPAN_RESET_STATE
        } else {
            0
        },
        kv_row0: slot * 10,
        kv_len: slot * 10 + rows,
        state_slot: slot,
        program,
    };

    // Fair rotation starts at slot 2. Its program defines compatibility;
    // program 4 is excluded and the remaining rows are densely rebased.
    let pack = amd_prefill_pack(
        [span(0, 4, 3), span(1, 2, 4), span(2, 3, 3), span(3, 2, 3)],
        7,
        2,
        4,
        |_| Some(7),
        |_| u32::MAX,
    );
    assert_eq!(pack.iter().map(|s| s.slot).collect::<Vec<_>>(), [2, 3]);
    assert_eq!(pack.iter().map(|s| s.row0).collect::<Vec<_>>(), [0, 3]);
    assert!(pack.iter().all(|s| s.program == 3));

    // A candidate that does not fit is skipped rather than exceeding the
    // token budget, allowing a later compatible short span to fill it.
    let pack = amd_prefill_pack(
        [span(0, 5, 7), span(1, 2, 7), span(2, 1, 7)],
        3,
        0,
        3,
        |_| Some(3),
        |_| u32::MAX,
    );
    assert_eq!(pack.iter().map(|s| s.slot).collect::<Vec<_>>(), [1, 2]);
    assert_eq!(pack.iter().map(|s| s.row0).collect::<Vec<_>>(), [0, 2]);
    assert_eq!(pack.iter().map(|s| s.n_rows).sum::<u32>(), 3);

    let pack = amd_prefill_pack(
        [span(0, 3, 7), span(1, 3, 7), span(2, 1, 7)],
        8,
        0,
        3,
        |_| Some(4),
        |_| u32::MAX,
    );
    assert_eq!(pack.iter().map(|s| s.slot).collect::<Vec<_>>(), [0, 2]);
    assert_eq!(pack.iter().map(|s| s.n_rows).sum::<u32>(), 4);

    // §5.4's D-class limit reaches admission: the same candidates, capped to one span. It
    // is the FIRST span in rotation order that survives, so the request that loses its span
    // is simply not admitted this tick -- and `packed.len() >= 2` at the call site then
    // routes the tick to the isolated prefill path instead of staging a plan the engine
    // would refuse.
    let pack = amd_prefill_pack(
        [span(0, 3, 7), span(1, 3, 7), span(2, 1, 7)],
        8,
        0,
        3,
        |_| Some(4),
        |_| 1,
    );
    assert_eq!(pack.iter().map(|s| s.slot).collect::<Vec<_>>(), [0]);
    assert!(
        amd_prefill_pack([span(0, 3, 7), span(1, 3, 7)], 8, 0, 3, |_| Some(4), |_| 0,).is_empty()
    );
}

#[cfg(feature = "hsa")]
#[test]
fn amd_prefill_pack_rejects_invalid_descriptors() {
    use packet::dev::PrefillSpan;

    let valid = PrefillSpan {
        row0: 0,
        n_rows: 2,
        slot: 1,
        flags: 0,
        kv_row0: 8,
        kv_len: 10,
        state_slot: 1,
        program: 5,
    };
    let mut zero = valid;
    zero.n_rows = 0;
    let mut wrong_state = valid;
    wrong_state.state_slot = 0;
    let mut wrong_len = valid;
    wrong_len.kv_len = 11;
    let mut past_capacity = valid;
    past_capacity.slot = 4;
    past_capacity.state_slot = 4;

    assert_eq!(
        amd_prefill_pack(
            [zero, wrong_state, wrong_len, past_capacity],
            8,
            0,
            4,
            |_| Some(8),
            |_| u32::MAX,
        ),
        []
    );
    assert_eq!(
        amd_prefill_pack([valid], 0, 0, 4, |_| Some(8), |_| u32::MAX),
        []
    );
    assert_eq!(
        amd_prefill_pack([valid], 8, 0, 4, |_| None, |_| u32::MAX),
        []
    );
}

#[cfg(feature = "hsa")]
#[test]
fn packed_prefill_frontiers_are_all_or_error_in_member_order() {
    let updates = amd_packed_frontier_updates([2, 0, 3], |slot| Some(slot + 10)).unwrap();
    assert_eq!(updates, [(2, 12), (0, 10), (3, 13)]);
    assert_eq!(
        amd_packed_frontier_updates([2, 0, 3], |slot| (slot != 0).then_some(slot + 10)),
        Err(0)
    );
}

#[cfg(feature = "hsa")]
#[test]
fn a_failed_mixed_pack_terminates_its_decode_riders_too() {
    assert_eq!(
        amd_failed_pack_slots([4, 5], &[(0, 7), (2, 9)]),
        [4, 5, 0, 2]
    );
    assert_eq!(amd_failed_pack_slots([4, 5], &[]), [4, 5]);
}

#[cfg(feature = "hsa")]
#[test]
fn rejected_pack_slot_extracts_slot() {
    assert_eq!(rejected_pack_slot("invalid mixed decode slot 3"), Some(3));
    assert_eq!(
        rejected_pack_slot("packed prefill slot 12 has no initialized cursor"),
        Some(12)
    );
    assert_eq!(
        rejected_pack_slot("no packed prefill rung covers 128 rows"),
        None
    );
}

#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
#[test]
fn arrival_key_orders_older_requests_first() {
    let now = Instant::now();
    let older = now - std::time::Duration::from_millis(50);
    let newer = now - std::time::Duration::from_millis(5);
    assert!(arrival_key(older, now) < arrival_key(newer, now));
    assert_eq!(arrival_key(now, now), u64::MAX);
}

/// The incremental (windowed) detokenizer must reconstruct exactly the
/// full decode, including multibyte UTF-8 split across ids, streaming the
/// held-back bytes once the sequence completes.
#[test]
fn incremental_delta_matches_full_decode() {
    use crate::text::tokenizer::{ByteTokenizer, Tokenize};
    let tok = ByteTokenizer;
    let text = "héllo wörld — ok\n";
    let ids: Vec<u32> = text.bytes().map(u32::from).collect();

    let (mut prefix, mut read) = (0usize, 0usize);
    let mut streamed = String::new();
    let mut fed: Vec<u32> = Vec::new();
    for &id in &ids {
        fed.push(id);
        streamed.push_str(&incremental_delta(
            &tok,
            &fed,
            &mut prefix,
            &mut read,
            false,
            false,
        ));
    }
    assert_eq!(streamed, tok.decode(&ids));
    // The window stays bounded: prefix has advanced with the stream.
    assert!(
        prefix >= ids.len() - 4,
        "window failed to advance: {prefix}"
    );
}

#[test]
fn kv_state_keeps_address_space_alive() {
    use crate::device::cpu::CpuBackend;
    use crate::device::Backend;
    use plow_asset::{MemoryMap, Segment};

    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new(1));
    let weak_backend = Arc::downgrade(&backend);
    let map = MemoryMap {
        arena_bytes: 64,
        growable_base: 64,
        segments: vec![Segment {
            device: 0,
            global_base: 0,
            size: 64,
            growable_base: 64,
        }],
        entries: Vec::new(),
        kv_paging: None,
    };
    let addr_space = AddressSpace::allocate(Arc::clone(&backend), map).unwrap();
    let state = KvState {
        arena: KvArena::new(paging_2layers(4), &[0x1000, 0x2000]),
        _addr_space: Some(addr_space),
    };

    drop(backend);
    assert!(weak_backend.upgrade().is_some());
    drop(state);
    assert!(weak_backend.upgrade().is_none());
}

#[test]
fn refresh_populates_all_entries_for_32_layers_batch_4() {
    let mut paging = paging_2layers(4);
    paging.per_layer = (0..32)
        .map(|layer_idx| KvLayerPaging {
            layer_idx,
            buffer_name: format!("kv_cache_L{layer_idx}"),
            initial_blocks: 4,
        })
        .collect();
    let bases: Vec<u64> = (0..32).map(|layer| 0x1000 + layer * 0x10000).collect();
    let arena = Some(Arc::new(Mutex::new(KvState {
        arena: KvArena::new(paging, &bases),
        _addr_space: None,
    })));
    let handles: Vec<SlotHandle> = {
        let mut state = arena.as_ref().unwrap().lock();
        (0..4)
            .map(|_| state.arena.allocate_slot(8).unwrap())
            .collect()
    };

    let kv_pages = ind_slots::kv_pages(32, 4);
    let mut obs = RunObserver::new(false, ind_slots::table_size(32, 4));
    obs.set_kv_pages_range(kv_pages.clone());
    refresh_indirection(&mut obs, handles, &arena, kv_pages.clone());

    let populated: Vec<u64> = kv_pages.map(|slot| obs.indirection.get(slot)).collect();
    assert_eq!(populated.len(), 128);
    assert!(populated.iter().all(|&addr| addr != 0));
    for row in 0..4 {
        for layer in 0..32 {
            assert_eq!(populated[row * 32 + layer], bases[layer] + row as u64 * 64);
        }
    }
}

#[test]
fn refresh_wipes_stale_kv_entries() {
    // Prior tick left non-zero KV_PAGES; refresh with zero live rows must
    // wipe them.
    let arena_inner = KvArena::new(paging_2layers(4), &[0x1000, 0x2000]);
    let arena = Some(Arc::new(Mutex::new(KvState {
        arena: arena_inner,
        _addr_space: None,
    })));
    let kv_pages = ind_slots::kv_pages(2, 4);
    let mut obs = RunObserver::new(false, ind_slots::table_size(2, 4));
    obs.set_kv_pages_range(kv_pages.clone());
    for i in kv_pages.clone() {
        obs.indirection.set(i, 0xDEADBEEF);
    }
    refresh_indirection(&mut obs, std::iter::empty(), &arena, kv_pages.clone());
    for i in kv_pages {
        assert_eq!(obs.indirection.get(i), 0, "slot {i} not wiped");
    }
}

#[test]
fn refresh_without_arena_is_a_wipe() {
    let kv_pages = ind_slots::kv_pages(2, 4);
    let mut obs = RunObserver::new(false, ind_slots::table_size(2, 4));
    obs.set_kv_pages_range(kv_pages.clone());
    for i in kv_pages.clone() {
        obs.indirection.set(i, 0xDEADBEEF);
    }
    refresh_indirection(
        &mut obs,
        std::iter::empty::<SlotHandle>(),
        &None,
        kv_pages.clone(),
    );
    for i in kv_pages {
        assert_eq!(obs.indirection.get(i), 0);
    }
}

/// FLASH → indirection → observer trace (§4b1). Populate `KV_PAGES` by
/// hand, run a tiny program with a `Body::Flash` gated on a `Body::Host`
/// producer, and assert `obs.kv_writes` captured the exact snapshot the
/// interpreter saw at fire time. Guards the compiler → runtime seam:
/// whatever `refresh_indirection` writes reaches the FLASH consumer.
#[test]
fn flash_records_kv_pages_snapshot() {
    use crate::device::cpu::CpuBackend;
    use crate::device::Backend;
    use crate::exec::ExecutorSet;
    use packet::{Body, Counter, Inst, Program, ResourceKind};

    // A tiny program: one Host op producing counter 0, then a Flash op
    // gated on it. The Flash body values are arbitrary — the interpreter
    // fires it and the observer records the indirection snapshot.
    let program = Program {
        insts: vec![
            Inst {
                resource: ResourceKind::Sm,
                unit: 0,
                index: 0,
                body: Body::Host,
                wait: vec![],
                succ: vec![0],
            },
            Inst {
                resource: ResourceKind::Sm,
                unit: 0,
                index: 1,
                body: Body::Flash {
                    coord: [0, 0],
                    seq_q: 1,
                    seq_kv: 1,
                    head_dim: 8,
                    bq: 1,
                    bkv: 1,
                    heads: 1,
                    kv_heads: 1,
                    window: 0,
                    out: 0,
                    tmem: 0,
                    variant: packet::Opcode::VARIANT_FLASH_CAUSAL_BF16,
                },
                wait: vec![0],
                succ: vec![],
            },
        ],
        counters: vec![Counter {
            id: 0,
            threshold: 1,
            scope: 1,
            _pad: [0; 3],
        }],
        bucket_id: 0,
        plan_gen: 0,
        flags: 0,
    };

    // Populate KV_PAGES with a distinctive pattern before firing so the
    // captured snapshot has content the assertion can pin.
    let kv_pages = ind_slots::kv_pages(2, 4);
    let mut obs = RunObserver::new(false, ind_slots::table_size(2, 4));
    obs.set_kv_pages_range(kv_pages.clone());
    let expected: Vec<u64> = kv_pages
        .clone()
        .enumerate()
        .map(|(i, slot)| {
            let addr = 0x1000 + i as u64 * 64;
            obs.indirection.set(slot, addr);
            addr
        })
        .collect();

    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new(1));
    let execset = ExecutorSet::bringup(backend).unwrap();
    let pool = execset.counter_pool(&program);
    let mut streams = crate::device::cpu::StreamSet::new(&program, pool.len());
    execset.run_reference_traced_reuse(&program, &pool, &mut obs, &mut streams);

    // Exactly one FLASH fired.
    assert_eq!(obs.kv_writes.len(), 1);
    let write = &obs.kv_writes[0];
    assert_eq!(write.packet_index, 1);
    assert_eq!(write.addresses, expected);
}

#[test]
fn no_flash_leaves_kv_writes_empty() {
    // Programs with no attention (only Host / Token) must produce zero
    // kv_writes entries — the observer only records on FLASH fire.
    use crate::device::cpu::CpuBackend;
    use crate::device::Backend;
    use crate::exec::ExecutorSet;
    use packet::{Body, Counter, Inst, Program, ResourceKind};

    let program = Program {
        insts: vec![
            Inst {
                resource: ResourceKind::Sm,
                unit: 0,
                index: 0,
                body: Body::Host,
                wait: vec![],
                succ: vec![0],
            },
            Inst {
                resource: ResourceKind::Sm,
                unit: 0,
                index: 1,
                body: Body::Host,
                wait: vec![0],
                succ: vec![],
            },
        ],
        counters: vec![Counter {
            id: 0,
            threshold: 1,
            scope: 1,
            _pad: [0; 3],
        }],
        bucket_id: 0,
        plan_gen: 0,
        flags: 0,
    };

    let kv_pages = ind_slots::kv_pages(2, 4);
    let mut obs = RunObserver::new(false, ind_slots::table_size(2, 4));
    obs.set_kv_pages_range(kv_pages.clone());
    for slot in kv_pages {
        obs.indirection.set(slot, 0xDEADBEEF);
    }
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new(1));
    let execset = ExecutorSet::bringup(backend).unwrap();
    let pool = execset.counter_pool(&program);
    let mut streams = crate::device::cpu::StreamSet::new(&program, pool.len());
    execset.run_reference_traced_reuse(&program, &pool, &mut obs, &mut streams);

    assert!(obs.kv_writes.is_empty());
}

#[test]
fn prefix_reuse_gate_bypasses_zero_reuse_and_rearms_when_hits_return() {
    let mut gate = PrefixReuseGate::new();
    // Warmup (< 4,096 tokens): stays active by default.
    assert!(gate.is_active(2_000, 0));
    // Zero-reuse window (8,000 computed, 100 cached = 1.2% < 5%): bypasses prefix pressure.
    assert!(!gate.is_active(8_000, 100));
    // Roll past 32,768 tokens to reset window, then transition to prefix-heavy traffic (50% hit).
    assert!(!gate.is_active(36_000, 100));
    assert!(gate.is_active(38_500, 2_600));
}

#[test]
fn prefix_reuse_gate_from_counters_ignores_historical_baseline() {
    // Dispatcher recreation starts from cumulative server counters (e.g. 100k historical zero-reuse
    // computed tokens) without immediately tripping zero-reuse before new traffic arrives.
    let mut gate = PrefixReuseGate::from_counters(100_000, 0);
    assert!(gate.is_active(102_000, 0));
    // New window with 50% hit rate stays active despite historical 100k computed baseline.
    assert!(gate.is_active(104_000, 4_000));
    // Subsequent zero-reuse traffic (> 4,096 new tokens) still bypasses once delta hit rate < 5%.
    let mut gate2 = PrefixReuseGate::from_counters(100_000, 50_000);
    assert!(!gate2.is_active(106_000, 50_000));
}

#[test]
fn codel_clears_on_capacity_one_and_idle_reset() {
    let t0 = Instant::now();
    let mut g = CodelQueueGuard::new(6_000.0);
    // Capacity=1: 1 live + 1 queued => total_inflight=2 > 1 arms after 2s sojourn.
    assert!(!g.update(t0, 8_000.0, 1, 1, 1, 1));
    assert!(g.update(t0 + std::time::Duration::from_secs(2), 10_000.0, 1, 1, 1, 1));
    // When both live and queued reach 0 (idle), update and reset both clear shedding.
    assert!(!g.update(t0 + std::time::Duration::from_secs(3), 10_000.0, 0, 1, 0, 1));
    assert!(!g.shedding);

    // Re-arm and verify explicit reset() before parking clears shedding immediately.
    assert!(!g.update(t0 + std::time::Duration::from_secs(4), 8_000.0, 1, 1, 1, 1));
    assert!(g.update(t0 + std::time::Duration::from_secs(6), 10_000.0, 1, 1, 1, 1));
    g.reset();
    assert!(!g.shedding);
}

#[test]
fn codel_requires_continuous_overload_before_shedding() {
    let mut g = CodelQueueGuard::new(6_000.0);
    let start = Instant::now();
    let mut update = |seconds, wait| {
        g.update(
            start + std::time::Duration::from_secs(seconds),
            wait,
            120,
            32,
            32,
            128,
        )
    };
    assert!(!update(0, 6_500.0));
    assert!(!update(1, 5_500.0));
    assert!(!update(2, 6_500.0));
    assert!(update(4, 8_500.0));
    assert!(update(5, 5_500.0));
}

#[test]
fn codel_capacity_boundary_hysteresis_prevents_one_request_flap() {
    let t0 = Instant::now();
    let mut g = CodelQueueGuard::new(6_000.0);
    // Arm past capacity (live=32, queued=120 => 152 > 128) for 2s sojourn.
    assert!(!g.update(t0, 10_000.0, 120, 32, 32, 128));
    assert!(g.update(
        t0 + std::time::Duration::from_secs(2),
        12_000.0,
        120,
        32,
        32,
        128
    ));

    // Crossing capacity by 1 request (live=31, queued=97 => 128 <= 128) while oldest_wait_ms is
    // still 12s (> 0.75 * 6s) must NOT flap shedding off.
    assert!(g.update(
        t0 + std::time::Duration::from_secs(3),
        12_000.0,
        97,
        32,
        31,
        128
    ));

    // Draining below 75% capacity (31 + 64 = 95 <= 96) clears shedding cleanly.
    assert!(!g.update(
        t0 + std::time::Duration::from_secs(4),
        12_000.0,
        64,
        32,
        31,
        128
    ));
}

/// Whole ticks on a slot engine that has one step queued ahead.
#[cfg(feature = "cpu")]
mod queued_ahead {
    use super::*;
    use crate::serve::cpu_serve::tests::{
        breaking, limited, queue, refusing, sampling_and_keeping, splitting, stepping, POISON,
    };

    const SLUG: &str = "queue";

    fn state() -> AppState {
        let backend: Arc<dyn crate::device::Backend> =
            Arc::new(crate::device::cpu::CpuBackend::new(1));
        let execset = Arc::new(crate::exec::ExecutorSet::bringup(backend).unwrap());
        let state = AppState::new(crate::orch::Registry::new(), execset);
        let engine = crate::serve::engine::ServeEngine::Cpu(queue().0);
        state.install_gpu_engine(SLUG.into(), engine);
        state
    }

    fn bundle() -> &'static ModelBundle {
        static BUNDLE: std::sync::OnceLock<ModelBundle> = std::sync::OnceLock::new();
        BUNDLE.get_or_init(|| prefill_test_bundle("queued-ahead"))
    }

    fn tick(
        state: &AppState,
        slots: &mut Vec<Option<Slot>>,
    ) -> (Option<crate::DeviceErrorInfo>, Option<DecodeProgress>) {
        #[cfg(feature = "cuda")]
        let cut = QuantumCut { turn: None };
        #[cfg(not(feature = "cuda"))]
        let cut = QuantumCut;
        let out = run_one_tick(
            state,
            SLUG,
            bundle(),
            None,
            0,
            std::mem::take(slots),
            None,
            RunObserver::new(false, 64),
            None,
            0..0,
            1,
            false,
            false,
            cut,
            std::time::Duration::from_secs(1),
            crate::serve::policy::PolicyState::new(crate::serve::policy::Objective::Latency),
        );
        *slots = out.0;
        (out.5, out.6)
    }

    fn request(rows: usize, tokens: usize) -> (Option<Slot>, crate::serve::stream::ChunkReceiver) {
        let (mut slot, rx) = prefill_test_slot();
        let s = slot.as_mut().unwrap();
        (s.prompt_ids, s.pf_pos, s.raw_tokens) = (vec![1; rows], 0, true);
        (s.gen.max_tokens, s.gen.params.temperature) = (tokens, 0.0);
        (slot, rx)
    }

    /// The tokens of a request in slot 0.
    fn answer(state: &AppState, slots: &mut Vec<Option<Slot>>, rows: usize) -> Vec<u32> {
        let (slot, mut rx) = request(rows, 4);
        slots[0] = slot;
        let mut ids = Vec::new();
        for _ in 0..20 {
            assert!(tick(state, slots).0.is_none());
            while let Ok(chunk) = rx.try_recv() {
                match chunk {
                    StreamChunk::Token { id, .. } => ids.push(id),
                    StreamChunk::Done { .. } => return ids,
                    StreamChunk::Err(e) => panic!("{e}"),
                }
            }
        }
        panic!("no end after {ids:?}")
    }

    fn empty() -> Vec<Option<Slot>> {
        (0..4).map(|_| None).collect()
    }

    /// The next turn has the history of this one, and not its last message.
    #[test]
    fn an_engine_that_keeps_copies_learns_where_the_last_message_begins() {
        for (history, rows) in [(Some(40), 32), (None, 0)] {
            let (state, mut slots) = (state(), empty());
            let engine = crate::serve::engine::ServeEngine::Cpu(sampling_and_keeping());
            state.install_gpu_engine(SLUG.into(), engine);
            assert!(state.keeps_copies(SLUG));
            for last in [5, 6] {
                let (slot, _rx) = request(60, 1);
                slots[0] = slot;
                let slot = slots[0].as_mut().unwrap();
                slot.prompt_ids[40..].fill(last);
                slot.gen.history = history;
                (0..9).for_each(|_| assert!(tick(&state, &mut slots).0.is_none()));
                assert!(slots[0].is_none());
            }
            let engine = state.gpu_engine(SLUG).unwrap();
            let counts = (engine.lock().seq_engine_mut().unwrap()).take_store_counts();
            assert_eq!(counts.rows, rows);
        }
    }

    /// A client stops reading and leaves while a step is queued for it. Whatever the length of the next
    /// prompt in its slot, that step is not its answer.
    #[test]
    fn a_parked_client_that_leaves_frees_its_slot_on_the_engine() {
        for rows in 1..16 {
            let alone = answer(&state(), &mut empty(), rows);
            let (state, mut slots) = (state(), empty());
            let (slot, rx) = request(6, 30);
            slots[0] = slot;
            (0..6).for_each(|_| assert!(tick(&state, &mut slots).0.is_none()));
            slots[0].as_mut().unwrap().parked_at = Some(Instant::now());
            drop(rx);
            tick(&state, &mut slots);
            assert!(slots[0].is_none());
            assert_eq!(answer(&state, &mut slots, rows), alone, "{rows} rows");
        }
    }

    fn splits(parts: usize) -> (AppState, Arc<std::sync::Mutex<String>>) {
        let (state, (serve, log)) = (state(), splitting(parts));
        let engine = crate::serve::engine::ServeEngine::Cpu(serve);
        state.install_gpu_engine(SLUG.into(), engine);
        (state, log)
    }

    /// What a client got so far.
    fn tokens(rx: &mut crate::serve::stream::ChunkReceiver) -> Vec<u32> {
        let chunks = std::iter::from_fn(|| rx.try_recv().ok());
        let id = |chunk| match chunk {
            StreamChunk::Token { id, .. } => Some(id),
            StreamChunk::Done { .. } => None,
            StreamChunk::Err(e) => panic!("{e}"),
        };
        chunks.filter_map(id).collect()
    }

    #[test]
    fn a_step_runs_between_the_parts_of_a_prefill() {
        let mut answers = Vec::new();
        for (parts, long, short) in [
            (1, "p+-p0>0 +-", "0:128+22. 2:0+20. +-f"),
            (3, "p+-~+-", "p+-f~+-p0>0 +-~+-~+-p+-f"),
        ] {
            let ((state, log), mut slots) = (splits(parts), empty());
            let mut clients = Vec::new();
            // While one decodes, a long prompt comes, and a short one while that is under way.
            for (slot, rows, most, ticks) in [(1, 16, 50, 4), (0, 150, 4, 2), (2, 20, 4, 60)] {
                let (request, rx) = request(rows, most);
                slots[slot] = request;
                clients.push((rx, Vec::new()));
                log.lock().unwrap().clear();
                for _ in 0..ticks {
                    assert!(tick(&state, &mut slots).0.is_none());
                    for (rx, got) in &mut clients {
                        got.extend(tokens(rx));
                    }
                }
                let ran = log.lock().unwrap().clone();
                match slot {
                    0 => assert_eq!(ran, long),
                    2 => assert!(ran.starts_with(short), "{ran}"),
                    _ => {}
                }
            }
            assert!(slots.iter().all(Option::is_none));
            let metrics = state.model_metrics(SLUG);
            assert_eq!(metrics.prefill_restarts.load(Ordering::Relaxed), 0);
            answers.push(clients.into_iter().map(|c| c.1).collect::<Vec<_>>());
        }
        let lengths: Vec<_> = answers[0].iter().map(Vec::len).collect();
        assert_eq!(lengths, [50, 4, 4]);
        assert_eq!(answers[0], answers[1]);
    }

    #[test]
    fn a_client_can_leave_while_its_prefill_is_under_way() {
        for rows in [1, 20, 100] {
            let alone = answer(&splits(1).0, &mut empty(), rows);
            for ticks in 1..5 {
                let ((state, _), mut slots) = (splits(3), empty());
                let (slot, rx) = request(40, 30);
                slots[0] = slot;
                (0..ticks).for_each(|_| assert!(tick(&state, &mut slots).0.is_none()));
                slots[0].as_mut().unwrap().parked_at = Some(Instant::now());
                drop(rx);
                tick(&state, &mut slots);
                assert!(slots[0].is_none());
                let next = answer(&state, &mut slots, rows);
                assert_eq!(next, alone, "{rows} rows after {ticks} ticks");
            }
        }
    }

    /// Two rows cost more than two steps of one here, so the rung controller would rather let a request wait
    /// for the end of the other one.
    #[tokio::test]
    async fn a_request_gets_a_slot_while_another_one_decodes() {
        let state = state();
        let engine = crate::serve::engine::ServeEngine::Cpu(stepping([1, 5]));
        state.install_gpu_engine(SLUG.into(), engine);
        let bundle = Arc::new(prefill_test_bundle("picks-rung"));
        let mux = spawn(SLUG.into(), bundle, Arc::new(state), MuxConfig::default());
        let ask = |tokens| {
            let (respond, rx) = crate::serve::stream::channel();
            let mut job = test_job();
            (job.prompt_ids, job.respond, job.opts.raw_tokens) = (vec![1; 20], respond, true);
            (job.gen.max_tokens, job.gen.params.temperature) = (tokens, 0.0);
            (job, rx)
        };
        let (job, mut long) = ask(3000);
        mux.submit_wait(job).await.ok().unwrap();
        long.recv().await.unwrap();
        // The first one is long enough for the controller to measure both rungs.
        for tokens in [60, 4, 4, 4] {
            let (job, mut short) = ask(tokens);
            mux.submit_wait(job).await.ok().unwrap();
            while !matches!(short.recv().await.unwrap(), StreamChunk::Done { .. }) {}
            while let Ok(chunk) = long.try_recv() {
                let ended = !matches!(chunk, StreamChunk::Token { .. });
                assert!(!ended, "it waited for the long request");
            }
        }
    }

    #[test]
    fn a_model_takes_the_sampling_limit_of_the_engine_it_has_now() {
        use crate::text::sample::{SamplingLimit, SamplingParams};
        let state = state();
        let install = |limit| {
            let engine = crate::serve::engine::ServeEngine::Cpu(limited(limit));
            state.install_gpu_engine(SLUG.into(), engine);
        };
        let warm = SamplingParams {
            temperature: 0.7,
            ..Default::default()
        };
        install(Some(SamplingLimit::Argmax));
        assert!(state.refuse_sampling(SLUG, &warm).is_some());
        // A request can come before the model is loaded again.
        state.remove_gpu_engine(SLUG);
        assert!(state.refuse_sampling(SLUG, &warm).is_some());
        install(None);
        assert!(state.refuse_sampling(SLUG, &warm).is_none());
    }

    #[test]
    fn a_prompt_that_starts_over_before_its_end_is_counted() {
        let (state, mut slots) = (state(), empty());
        let engine = crate::serve::engine::ServeEngine::Cpu(refusing(0, 1));
        state.install_gpu_engine(SLUG.into(), engine);
        assert_eq!(answer(&state, &mut slots, 224).len(), 4);
        let metrics = state.model_metrics(SLUG);
        assert_eq!(metrics.prefill_restarts.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn nan_fails_its_own_request_with_an_error() {
        let (state, mut slots) = (state(), empty());
        let engine = crate::serve::engine::ServeEngine::Cpu(breaking(1, 22));
        state.install_gpu_engine(SLUG.into(), engine);
        let mut clients = Vec::new();
        for (slot, rows) in [20, 20, 24].into_iter().enumerate() {
            let (request, rx) = request(rows, 6);
            slots[slot] = request;
            clients.push(rx);
        }
        slots[2].as_mut().unwrap().prompt_ids[9] = POISON;
        for _ in 0..30 {
            assert!(tick(&state, &mut slots).0.is_none());
        }
        assert!(slots.iter().all(Option::is_none));
        let ends = clients.iter_mut().map(|rx| {
            let mut tokens = 0;
            loop {
                match rx.try_recv().unwrap() {
                    StreamChunk::Token { .. } => tokens += 1,
                    StreamChunk::Done { .. } => return (tokens, None),
                    StreamChunk::Err(e) => return (tokens, Some(e.to_string())),
                }
            }
        });
        let nan = || Some(crate::RuntimeError::NotFinite.to_string());
        assert_eq!(
            ends.collect::<Vec<_>>(),
            [(6, None), (3, nan()), (0, nan())]
        );
        let metrics = state.model_metrics(SLUG);
        assert_eq!(metrics.nan_requests.load(Ordering::Relaxed), 2);
        assert!(metrics.prefill_restarts.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn a_step_counts_the_rows_it_ran_not_the_highest_slot() {
        let (state, mut slots) = (state(), empty());
        let (slot, _rx) = request(6, 30);
        slots[3] = slot;
        let extents = (0..6).filter_map(|_| tick(&state, &mut slots).1.map(|p| p.extent));
        let extents: Vec<_> = extents.collect();
        assert!(
            extents.len() > 2 && extents.iter().all(|&e| e == 1),
            "{extents:?}"
        );
    }
}
