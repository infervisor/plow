use super::*;
use crate::serve::session::{RetainTable, SessionTicket};
use std::time::Duration;

fn retention() -> Retention {
    // One launch width covering the whole table: seating never widens it.
    Retention::with_table(RetainTable::new(Duration::from_secs(60), 0), &[16], 0)
}

fn job(
    prompt: &[u32],
    session: Option<&str>,
) -> ((Job, Instant), crate::serve::stream::ChunkReceiver) {
    let (respond, rx) = crate::serve::stream::channel();
    let t = Instant::now();
    let job = Job {
        prompt_ids: prompt.to_vec(),
        gen: GenParams {
            max_tokens: 4,
            ..GenParams::default()
        },
        arrived: t,
        respond,
        opts: JobOpts {
            session: session.map(|s| {
                Box::new(SessionTicket {
                    session: s.into(),
                    request: "r".into(),
                    keys: crate::serve::session::row_keys(prompt, &[], &[]),
                    report: None,
                })
            }),
            ..Default::default()
        },
    };
    ((job, t), rx)
}

fn admit(
    slots: &mut [Option<Slot>],
    r: &mut Retention,
    (job, t): (Job, Instant),
    budget: Option<crate::sched::admission::KvBudget>,
) -> Option<(Job, Instant)> {
    let metrics = Arc::new(Metrics::default());
    admit_session(
        slots,
        slots.len(),
        job,
        t,
        None,
        &metrics,
        &EngineHealth::Healthy,
        budget,
        false,
        r,
    )
}

/// Run slot `i` to one produced token and free it, as a finished request would.
fn finish(slots: &mut [Option<Slot>], r: &mut Retention, i: usize) {
    let mut slot = slots[i].take().expect("live");
    if let Some(seat) = slot.session.as_mut() {
        seat.on_token(99, 0);
    }
    drop(slot);
    r.collect(Instant::now());
}

#[test]
fn a_session_resumes_its_retained_slot_and_other_requests_keep_off_it() {
    let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(4).collect();
    let mut r = retention();
    let (a, _ra) = job(&[1, 2, 3, 4, 5, 6], Some("s"));
    assert!(admit(&mut slots, &mut r, a, None).is_none());
    assert_eq!(slots[0].as_ref().unwrap().resume, 0);
    finish(&mut slots, &mut r, 0);
    assert!(r.table.holds(0), "the finished session request is retained");

    let (plain, _rp) = job(&[1, 2, 3], None);
    assert!(admit(&mut slots, &mut r, plain, None).is_none());
    assert!(
        slots[0].is_none() && slots[1].is_some(),
        "a live request takes a free slot first"
    );
    let (other, _ro) = job(&[1, 2, 3, 4, 5, 6, 7], Some("t"));
    assert!(admit(&mut slots, &mut r, other, None).is_none());
    assert_eq!(
        slots[2].as_ref().unwrap().resume,
        0,
        "sessions never share rows"
    );

    let (next, _rn) = job(&[1, 2, 3, 4, 9, 9, 9], Some("s"));
    assert!(admit(&mut slots, &mut r, next, None).is_none());
    assert_eq!(
        slots[0].as_ref().unwrap().resume,
        4,
        "the shared prefix resumes"
    );
    assert!(!r.table.holds(0));
}

#[test]
fn retained_slots_yield_to_live_requests_and_the_evicted_session_recomputes() {
    let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(2).collect();
    let mut r = retention();
    for (i, s) in ["a", "b"].into_iter().enumerate() {
        let (j, _rx) = job(&[1, 2, 3], Some(s));
        assert!(admit(&mut slots, &mut r, j, None).is_none());
        finish(&mut slots, &mut r, i);
    }
    assert_eq!(r.table.len(), 2);
    let (plain, _rp) = job(&[5, 6], None);
    assert!(
        admit(&mut slots, &mut r, plain, None).is_none(),
        "retained KV never queues a live request"
    );
    assert!(
        slots[0].is_some() && !r.table.holds(0),
        "the least recently used session went"
    );
    let (again, _rg) = job(&[1, 2, 3], Some("a"));
    assert!(admit(&mut slots, &mut r, again, None).is_none());
    assert_eq!(
        slots[1].as_ref().unwrap().resume,
        0,
        "evicted: a plain recompute"
    );
    assert!(r.table.is_empty());
}

#[test]
fn retained_slots_never_push_a_live_request_past_the_slack() {
    let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(16).collect();
    let mut r = Retention::with_table(
        RetainTable::new(Duration::from_secs(60), 0),
        &[1, 2, 4, 8, 16],
        0,
    );
    // Ten sessions live at once (the launch is 16 wide), then all idle.
    for i in 0..10 {
        let (j, _rx) = job(&[1, 2, 3], Some(&format!("s{i}")));
        assert!(admit(&mut slots, &mut r, j, None).is_none());
    }
    for i in 0..10 {
        finish(&mut slots, &mut r, i);
    }
    assert_eq!(r.table.len(), 10);
    // Slots 0..10 are retained; the next free one (10) would widen the idle launch (1) to 16:
    // the least recently used retained slot (0) goes and the request decodes at width 1.
    let (plain, _rp) = job(&[5, 6], None);
    assert!(admit(&mut slots, &mut r, plain, None).is_none());
    assert!(slots[0].is_some() && r.table.len() == 9);
}

#[test]
fn retained_rows_count_against_the_kv_budget_and_are_evicted_for_it() {
    let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(4).collect();
    let mut r = retention();
    let (a, _ra) = job(&[1; 20], Some("a"));
    assert!(admit(&mut slots, &mut r, a, None).is_none());
    finish(&mut slots, &mut r, 0);
    assert_eq!(r.table.rows(), 20);
    // 20 retained + 24 wanted > 40: the retained rows go, the request is seated.
    let budget = crate::sched::admission::KvBudget::linear(1, 40);
    let (b, _rb) = job(&[2; 20], None);
    assert!(admit(&mut slots, &mut r, b, Some(budget)).is_none());
    assert!(r.table.is_empty());
}

#[test]
fn without_a_ticket_or_with_retention_off_nothing_is_retained() {
    let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(2).collect();
    let mut r = retention();
    let (a, _ra) = job(&[1, 2, 3], None);
    assert!(admit(&mut slots, &mut r, a, None).is_none());
    finish(&mut slots, &mut r, 0);
    let mut off = Retention::off();
    let (b, _rb) = job(&[1, 2, 3], Some("s"));
    assert!(admit(&mut slots, &mut off, b, None).is_none());
    assert!(slots[0].as_ref().unwrap().session.is_none());
    finish(&mut slots, &mut off, 0);
    assert!(r.table.is_empty() && off.table.is_empty());
}
