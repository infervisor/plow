use parking_lot::Mutex;
use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::oneshot;

struct Waiting {
    id: u64,
    profile: usize,
    arrived: Instant,
    ready: oneshot::Sender<usize>,
}

#[derive(Clone, Default)]
struct Worker {
    active: Option<u64>,
    warm: Option<usize>,
}

struct State {
    next_id: u64,
    workers: Vec<Worker>,
    waiting: VecDeque<Waiting>,
}

pub(super) struct Admission {
    state: Mutex<State>,
    affinity: Duration,
}

impl Admission {
    pub fn new(workers: usize, affinity: Duration) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(State {
                next_id: 0,
                workers: vec![Worker::default(); workers],
                waiting: VecDeque::new(),
            }),
            affinity,
        })
    }

    pub fn enter(
        self: &Arc<Self>,
        profile: usize,
        arrived: Instant,
    ) -> (Ticket, oneshot::Receiver<usize>) {
        let mut state = self.state.lock();
        let id = state.next_id;
        state.next_id = id.wrapping_add(1);
        let (ready, receiver) = oneshot::channel();
        let idle = state
            .workers
            .iter()
            .enumerate()
            .filter(|(_, w)| w.active.is_none())
            .min_by_key(|(_, w)| (w.warm != Some(profile), w.warm.is_some()))
            .map(|(index, _)| index);
        if let Some(index) = idle {
            state.workers[index].active = Some(id);
            let _ = ready.send(index);
        } else {
            state.waiting.push_back(Waiting {
                id,
                profile,
                arrived,
                ready,
            });
        }
        (
            Ticket {
                queue: self.clone(),
                id,
            },
            receiver,
        )
    }
}

// The handler owns its ticket while waiting and moves it to the worker on dispatch.
pub(super) struct Ticket {
    queue: Arc<Admission>,
    id: u64,
}

impl Ticket {
    pub fn set_resident(&self, index: usize, profile: Option<usize>) {
        self.queue.state.lock().workers[index].warm = profile;
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let mut state = self.queue.state.lock();
        let Some(index) = state.workers.iter().position(|w| w.active == Some(self.id)) else {
            state.waiting.retain(|entry| entry.id != self.id);
            return;
        };
        state.workers[index].active = None;
        while !state.waiting.is_empty() {
            let oldest = state
                .waiting
                .iter()
                .enumerate()
                .min_by_key(|(_, w)| w.arrived)
                .unwrap()
                .0;
            let next = if state.waiting[oldest].arrived.elapsed() >= self.queue.affinity {
                oldest
            } else {
                state
                    .waiting
                    .iter()
                    .position(|entry| Some(entry.profile) == state.workers[index].warm)
                    .unwrap_or(oldest)
            };
            let entry = state.waiting.remove(next).unwrap();
            if entry.ready.send(index).is_ok() {
                state.workers[index].active = Some(entry.id);
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuses_an_idle_replica_with_the_requested_profile() {
        let queue = Admission::new(2, Duration::ZERO);
        let now = Instant::now();
        let (a, mut ready_a) = queue.enter(3, now);
        let (b, mut ready_b) = queue.enter(9, now);
        assert_eq!(ready_a.try_recv().unwrap(), 0);
        assert_eq!(ready_b.try_recv().unwrap(), 1);
        a.set_resident(0, Some(3));
        b.set_resident(1, Some(9));
        drop(a);
        drop(b);
        let (_again, mut ready) = queue.enter(9, now);
        assert_eq!(ready.try_recv().unwrap(), 1);
    }

    #[test]
    fn selects_warm_until_an_older_request_ages_out() {
        let queue = Admission::new(1, Duration::from_secs(2));
        let now = Instant::now();
        let (first, mut r) = queue.enter(1, now);
        r.try_recv().unwrap();
        first.set_resident(0, Some(1));
        let (cold, mut cold_ready) = queue.enter(2, now);
        let (warm, mut warm_ready) = queue.enter(1, now);
        drop(first);
        warm_ready.try_recv().unwrap();
        assert!(cold_ready.try_recv().is_err());
        let (expired_affinity, mut old_ready) = queue.enter(3, now - Duration::from_secs(3));
        let (_other_warm, mut other_ready) = queue.enter(1, now);
        drop(warm);
        old_ready.try_recv().unwrap();
        assert!(other_ready.try_recv().is_err());
        drop(cold);
        drop(expired_affinity);
        other_ready.try_recv().unwrap();
    }

    #[test]
    fn cancelled_waiters_and_dispatched_tickets_release_slots() {
        let queue = Admission::new(1, Duration::ZERO);
        let now = Instant::now();
        let (active, _) = queue.enter(0, now);
        let (cancelled, _) = queue.enter(1, now);
        let (abandoned, receiver) = queue.enter(2, now);
        let (_last, mut ready) = queue.enter(3, now);
        drop(cancelled);
        drop(receiver);
        drop(active);
        ready.try_recv().unwrap();
        drop(abandoned);
    }
}
