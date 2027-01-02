//! Beginnings of prompts that an engine keeps, each as a whole copy of a slot's caches. A copy is good at
//! one length only: the sliding caches are rings, and hold nothing from before their window. So a prompt
//! that shares a part of an entry cannot use it. The second prompt with a long beginning that no entry
//! ends at leaves one that does.

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::memory::prefix::BlockHash;
use crate::memory::vmm::{hash_blocks, PrefixKey};

/// Rows that a shared beginning must save beyond the entry there is.
const LEAST_SHARED: usize = 1024;
/// Tokens at the end of a prompt that the next turn may not repeat, whatever its last message is: a chat
/// template can close it with an empty thought, say, and leave that out of the history.
const CLOSING: usize = 8;
/// Later turns that tell what becomes of last messages, and how many of them are enough.
const TURNS: (usize, usize) = (256, 64);
/// Prompts that a new one is compared with to find what it shares.
const SEEN: usize = 256;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreCounts {
    /// Prompts that went on from an entry, and the rows they did not prefill.
    pub hits: u64,
    pub rows: u64,
    pub saved: u64,
    /// Entries that made room for one of those.
    pub replaced: u64,
}

impl StoreCounts {
    pub fn add_to(self, metrics: &crate::obs::Metrics) {
        let counters = [
            (&metrics.prefix_store_hits, self.hits),
            (&metrics.prefix_store_tokens, self.rows),
            (&metrics.prefix_store_saved, self.saved),
            (&metrics.prefix_store_replaced, self.replaced),
        ];
        for (counter, n) in counters {
            counter.fetch_add(n, Ordering::Relaxed);
        }
    }
}

#[derive(Default)]
struct Entry {
    /// Empty: free.
    tokens: Box<[u32]>,
    end: BlockHash,
    /// The slot it is a copy of, until that prompt's rows are known to be right.
    unread: Option<usize>,
    /// Prompts that went on from it and may have to do so again.
    held: u32,
    used: u64,
    /// Where prompts part, and not where one ended.
    shared: bool,
}

/// The longest entry that a prompt can go on from, and its rows. At least one row is left to prefill, for
/// the first token.
fn longest(
    entries: &[Entry],
    block: usize,
    hashes: &[BlockHash],
    prompt: &[u32],
) -> Option<(usize, usize)> {
    let fits = |e: &Entry| {
        let rows = e.tokens.len();
        (1..prompt.len()).contains(&rows)
            && e.unread.is_none()
            && hashes.get(rows / block - 1) == Some(&e.end)
            && prompt[..rows] == *e.tokens
    };
    let found = entries.iter().enumerate().filter(|(_, e)| fits(e));
    found.map(|(i, e)| (i, e.tokens.len())).max_by_key(|f| f.1)
}

/// What a router may ask of a store that an engine is using.
#[derive(Clone)]
pub struct StoreProbe {
    block: usize,
    entries: Arc<Mutex<Vec<Entry>>>,
}

impl StoreProbe {
    pub fn block_rows(&self) -> u32 {
        self.block as u32
    }

    /// The rows that a prefill of `prompt` would skip now. `None` while the engine has the entries: a router
    /// must not wait for it.
    pub fn try_matched_rows(&self, key: &PrefixKey, prompt: &[u32]) -> Option<u32> {
        let entries = self.entries.try_lock()?;
        let found = longest(&entries, self.block, &key.hashes, prompt);
        Some(found.map_or(0, |(_, rows)| rows as u32))
    }
}

/// A slot's prompt.
#[derive(Default)]
struct User {
    started: bool,
    /// Its tokens before its last message, if that is known.
    history: Option<usize>,
    /// Where the next turn goes on from it.
    turn: usize,
    hashes: Vec<BlockHash>,
    from: Option<usize>,
    /// Where it parts from an earlier prompt, if an entry should end there.
    parts: Option<usize>,
}

pub struct PrefixStore {
    block: usize,
    /// Only the engine's thread changes them.
    entries: Arc<Mutex<Vec<Entry>>>,
    users: Vec<User>,
    /// With the whole blocks of each before its last message, and before its last [`CLOSING`] tokens.
    seen: VecDeque<(Vec<BlockHash>, [usize; 2])>,
    /// By later turn, about the prompt before it: whether a copy with its last message was of no use, and
    /// whether one without it takes a run more.
    turns: VecDeque<[bool; 2]>,
    clock: u64,
    counts: StoreCounts,
}

impl PrefixStore {
    pub fn new(entries: usize, slots: usize, block: u32) -> Self {
        PrefixStore {
            block: block as usize,
            entries: Arc::new(Mutex::new((0..entries).map(|_| Entry::default()).collect())),
            users: (0..slots).map(|_| User::default()).collect(),
            seen: VecDeque::with_capacity(SEEN),
            turns: VecDeque::with_capacity(TURNS.0),
            clock: 0,
            counts: StoreCounts::default(),
        }
    }

    pub fn probe(&self) -> StoreProbe {
        StoreProbe {
            block: self.block,
            entries: Arc::clone(&self.entries),
        }
    }

    /// The next prompt of `slot` has `history` tokens before its last message. An application may write that
    /// message differently once it is history, so the next turn is only sure to repeat what is before it.
    pub fn expect(&mut self, slot: usize, history: Option<usize>) {
        self.users[slot].history = history;
    }

    /// Whether copies end before the last message, and not with it.
    fn before_last(&self) -> bool {
        let count = |k: usize| self.turns.iter().filter(|t| t[k]).count();
        // To find no copy costs about 250 ms of prefill, and a run more 24.
        self.turns.len() < TURNS.1 || count(0) * 10 > count(1)
    }

    /// The entry that `slot`'s new `prompt` goes on from, and its rows.
    pub fn start(&mut self, slot: usize, prompt: &[u32]) -> Option<(usize, u32)> {
        if std::mem::replace(&mut self.users[slot].started, true) {
            return None;
        }
        self.clock += 1;
        let hashes = hash_blocks(prompt, self.block as u32);
        let history = self.users[slot].history;
        let most = prompt.len().saturating_sub(CLOSING);
        let ends = [history.map_or(most, |h| h.min(most)), most].map(|n| n / self.block);
        let parts = self.remember(&hashes, ends) * self.block;
        let turn = if self.before_last() { ends[0] } else { ends[1] } * self.block;
        let mut entries = self.entries.lock();
        let found = longest(&entries, self.block, &hashes, prompt);
        if let Some((i, _)) = found {
            entries[i].used = self.clock;
            entries[i].held += 1;
        }
        let rows = found.map_or(0, |(_, rows)| rows);
        self.users[slot] = User {
            started: true,
            history,
            turn,
            hashes,
            from: found.map(|(i, _)| i),
            parts: Some(parts).filter(|p| *p >= rows + LEAST_SHARED && *p < prompt.len()),
        };
        found.map(|(i, rows)| (i, rows as u32))
    }

    /// The blocks a prompt shares with an earlier one that goes on differently. A prompt that goes on
    /// where an earlier one ended parts from nothing.
    fn remember(&mut self, hashes: &[BlockHash], ends: [usize; 2]) -> usize {
        // The hashes are chained: equal ones have equal beginnings.
        let common = |s: &Vec<BlockHash>| {
            let (mut low, mut high) = (0, s.len().min(hashes.len()));
            while low < high {
                let middle = (low + high) / 2;
                match s[middle] == hashes[middle] {
                    true => low = middle + 1,
                    false => high = middle,
                }
            }
            low
        };
        // A later turn has more history. Another conversation with the same beginning does not.
        let before = self.seen.iter().map(|(s, e)| (common(s), e));
        let before = before.filter(|(n, e)| e[0] < ends[0] && *n >= e[0]);
        if let Some((n, e)) = before.max_by_key(|(n, e)| (*n, *n >= e[1])) {
            self.turns.truncate(TURNS.0 - 1);
            self.turns.push_front([n < e[1], e[0] < e[1]]);
        }
        let shared = (self.seen.iter().map(|(s, _)| (common(s), s.len()))).enumerate();
        let most = shared.max_by_key(|&(_, (blocks, of))| (blocks, blocks < of));
        let (at, blocks, parts) = most.map_or((0, 0, false), |(i, (n, of))| (i, n, n < of));
        // Another conversation does not take the place of this one.
        let next = |e: [usize; 2]| e[0] < ends[0] || e == ends;
        if blocks > 0 && !parts && next(self.seen[at].1) {
            self.seen.remove(at);
        } else if self.seen.len() == SEEN {
            self.seen.pop_front();
        }
        self.seen.push_back((hashes.to_vec(), ends));
        match parts {
            true => blocks,
            false => 0,
        }
    }

    /// The rows of `slot`'s prompt that are worth a copy: what the next turn will repeat, and where it parts
    /// from another prompt.
    fn ends(&self, slot: usize) -> impl Iterator<Item = usize> {
        let User { turn, parts, .. } = self.users[slot];
        [Some(turn), parts].into_iter().flatten().filter(|&e| e > 0)
    }

    /// The row after `done` at which a run of `slot`'s prompt of `len` tokens has to end. A copy may be
    /// taken with a part of a block behind its end, but not with a whole one: that takes the oldest block,
    /// which a prompt that goes on from the copy still needs, out of the rings.
    pub fn stop(&self, slot: usize, done: u32, len: u32) -> Option<u32> {
        let (done, len) = (done as usize, len as usize);
        let ends = self.ends(slot);
        let next = ends.filter(|&e| e > done && len - e >= self.block).min();
        next.map(|e| e as u32)
    }

    /// Where to copy `slot`, whose prefill up to `done` is queued, if a copy is due. Nobody uses it before
    /// [`Self::accept`].
    pub fn keep(&mut self, slot: usize, prompt: &[u32], done: u32) -> Option<usize> {
        let (done, len) = (done as usize, prompt.len());
        let due = |e: &usize| done == *e || done == len && len - e < self.block;
        let rows = self.ends(slot).filter(due).max()?;
        let user = &self.users[slot];
        let end = *user.hashes.get(rows / self.block - 1)?;
        let shared = user.parts == Some(rows);
        let tokens = &prompt[..rows];
        let same = |e: &&mut Entry| e.end == end && *e.tokens == *tokens;
        let mut entries = self.entries.lock();
        if let Some(e) = entries.iter_mut().find(same) {
            e.shared |= shared;
            return None;
        }
        let free = |e: &Entry| e.tokens.is_empty();
        let may_go = |e: &Entry| e.held == 0 && e.unread.is_none();
        let can = (entries.iter().enumerate()).filter(|(_, e)| may_go(e));
        let (at, e) = can.min_by_key(|(_, e)| (!free(e), e.used))?;
        self.counts.replaced += u64::from(!free(e));
        entries[at] = Entry {
            tokens: tokens.into(),
            end,
            unread: Some(slot),
            held: 0,
            used: self.clock,
            shared,
        };
        Some(at)
    }

    /// `slot`'s prompt is in, and no row of it was lost.
    pub fn accept(&mut self, slot: usize) {
        let mut longer = false;
        let mut entries = self.entries.lock();
        for e in entries.iter_mut() {
            if e.unread == Some(slot) {
                e.unread = None;
                longer |= !e.shared;
                self.counts.saved += 1;
            }
        }
        if let Some(from) = self.users[slot].from.take() {
            let e = &mut entries[from];
            e.held -= 1;
            self.counts.hits += 1;
            self.counts.rows += e.tokens.len() as u64;
            // The conversation goes on from its new entry.
            if longer && !e.shared {
                e.used = 0;
            }
        }
    }

    /// Rows of it were lost: what it left is no good. It goes on from the same entry again.
    pub fn reject(&mut self, slot: usize) -> Option<(usize, u32)> {
        let mut entries = self.entries.lock();
        for e in entries.iter_mut() {
            if e.unread == Some(slot) {
                *e = Entry::default();
            }
        }
        let from = self.users[slot].from?;
        let rows = entries[from].tokens.len() as u32;
        // None are left if another prompt that went on from it condemned it.
        (rows > 0).then_some((from, rows))
    }

    /// Its values became NaN: nothing it left is good, and no prompt goes on from its entry again. Its place is
    /// free as soon as no other prompt holds it.
    pub fn condemn(&mut self, slot: usize) {
        self.reject(slot);
        if let Some(from) = self.let_go(slot) {
            self.entries.lock()[from].tokens = Box::default();
        }
    }

    fn let_go(&mut self, slot: usize) -> Option<usize> {
        let from = self.users[slot].from.take()?;
        self.entries.lock()[from].held -= 1;
        Some(from)
    }

    pub fn release(&mut self, slot: usize) {
        self.reject(slot);
        self.let_go(slot);
        self.users[slot] = User::default();
    }

    /// Since the last call.
    pub fn take_counts(&mut self) -> StoreCounts {
        std::mem::take(&mut self.counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: u32 = 128;

    fn store(entries: usize) -> PrefixStore {
        PrefixStore::new(entries, 4, BLOCK)
    }

    /// `n` tokens that depend on `seed`.
    fn text(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| seed * 100_000 + i).collect()
    }

    /// Prefill `prompt` in whole runs. Returns where it started, and the copies it made: `(rows, entry)`.
    fn run(s: &mut PrefixStore, slot: usize, prompt: &[u32]) -> (u32, Vec<(u32, usize)>) {
        let n = prompt.len() as u32;
        let from = s.start(slot, prompt).map_or(0, |f| f.1);
        let (mut done, mut kept) = (from, vec![]);
        while done < n {
            done = (done + 4 * BLOCK).min(s.stop(slot, done, n).unwrap_or(n));
            kept.extend(s.keep(slot, prompt, done).map(|e| (done, e)));
        }
        (from, kept)
    }

    /// A whole request.
    fn serve(s: &mut PrefixStore, prompt: &[u32]) -> (u32, usize) {
        let (from, kept) = run(s, 0, prompt);
        s.accept(0);
        s.release(0);
        (from, kept.len())
    }

    #[test]
    fn a_conversation_goes_on_from_its_last_whole_block() {
        let mut s = store(4);
        let mut chat = text(1, 1000);
        assert_eq!(serve(&mut s, &chat), (0, 1));
        // The same prompt again has all its whole blocks, and needs no second copy.
        assert_eq!(serve(&mut s, &chat), (896, 0));
        chat.extend(text(2, 300));
        assert_eq!(serve(&mut s, &chat), (896, 1));
        chat.extend(text(3, 10));
        assert_eq!(serve(&mut s, &chat), (1280, 0));
        // An entry must leave a row to prefill.
        assert_eq!(serve(&mut s, &chat[..1280]), (896, 1));
        let want = StoreCounts {
            hits: 4,
            rows: 896 + 896 + 1280 + 896,
            saved: 3,
            replaced: 0,
        };
        assert_eq!(s.take_counts(), want);
        assert_eq!(s.take_counts(), StoreCounts::default());
    }

    #[test]
    fn nobody_goes_on_from_an_entry_that_led_to_nan() {
        let mut s = store(2);
        let chat = text(1, 1000);
        serve(&mut s, &chat);
        let longer = [&chat[..], &text(2, 300)].concat();
        assert_eq!(run(&mut s, 0, &longer).0, 896);
        assert_eq!(run(&mut s, 1, &longer).0, 896);
        s.condemn(0);
        assert_eq!(s.reject(1), None, "it starts over from nothing too");
        s.release(0);
        s.release(1);
        assert!(s.entries.lock().iter().all(|e| e.held == 0));
        assert_eq!(serve(&mut s, &longer), (0, 1));
        assert_eq!(serve(&mut s, &longer), (1280, 0));
    }

    #[test]
    fn a_router_sees_what_a_prompt_would_start_from() {
        let mut s = store(2);
        let (probe, chat) = (s.probe(), text(1, 1000));
        let rows = |prompt: &[u32]| {
            probe.try_matched_rows(&PrefixKey::new(prompt, probe.block_rows()), prompt)
        };
        run(&mut s, 0, &chat);
        // Not while it is unknown whether its rows are right.
        assert_eq!(rows(&chat), Some(0));
        s.accept(0);
        s.release(0);
        assert_eq!((rows(&chat), rows(&chat[..896])), (Some(896), Some(0)));
        let busy = s.entries.lock();
        assert_eq!(rows(&chat), None);
        drop(busy);
        // To ask is not to use: the older entry still goes first.
        serve(&mut s, &text(2, 1000));
        assert_eq!(rows(&chat), Some(896));
        serve(&mut s, &text(3, 1000));
        assert_eq!((rows(&chat), rows(&text(2, 1000))), (Some(0), Some(896)));
        assert_eq!(s.start(1, &text(2, 1000)).map(|f| f.1), Some(896));
    }

    #[test]
    fn the_second_prompt_with_a_long_beginning_leaves_it_for_the_third() {
        let mut s = store(8);
        let with = |system: &[u32], user| [system, &text(user, 700)].concat();
        let system = text(9, 2200);
        assert_eq!(serve(&mut s, &with(&system, 1)), (0, 1));
        let (from, kept) = run(&mut s, 0, &with(&system, 2));
        let rows: Vec<_> = kept.iter().map(|k| k.0).collect();
        // Cut short at block 17.
        assert_eq!((from, rows), (0, vec![2176, 2900]));
        s.accept(0);
        s.release(0);
        assert_eq!(serve(&mut s, &with(&system, 3)), (2176, 1));
        // Too short to be worth an entry.
        let short = text(8, 1000);
        assert_eq!(serve(&mut s, &with(&short, 1)), (0, 1));
        assert_eq!(serve(&mut s, &with(&short, 2)), (0, 1));
        assert_eq!(serve(&mut s, &with(&short, 3)), (0, 1));
    }

    #[test]
    fn the_next_turn_need_not_repeat_the_end_of_a_prompt() {
        let mut s = store(4);
        let chat = text(1, 2818);
        // Block 22 ends two tokens before the prompt, so the copy ends at block 21 and the run is cut there.
        let (from, kept) = run(&mut s, 0, &chat);
        assert_eq!((from, &kept[..]), (0, &[(2688, 0)][..]));
        s.accept(0);
        s.release(0);
        let next = [&chat[..2814], &text(2, 200)].concat();
        assert_eq!(serve(&mut s, &next), (2688, 1));
    }

    #[test]
    fn a_last_message_may_be_written_differently_once_it_is_history() {
        let mut s = store(4);
        let mut history = text(1, 1000);
        // Short of a block, over the end of one, and longer than some.
        for (i, last) in [20, 60, 700].into_iter().enumerate() {
            let before = history.len() / 128 * 128;
            let prompt = [&history[..], &text(2, last)].concat();
            s.expect(0, Some(history.len()));
            let from = serve(&mut s, &prompt).0;
            assert_eq!(from as usize, if i == 0 { 0 } else { 896 + 128 * (i - 1) });
            let found = s
                .probe()
                .try_matched_rows(&PrefixKey::new(&prompt, BLOCK), &prompt);
            assert_eq!(found, Some(before as u32), "{last} tokens");
            history.extend(text(3 + i as u32, 100));
        }
        // It is for one prompt: the next one may come without messages.
        assert_eq!(serve(&mut s, &text(9, 1000)), (0, 1));
        assert_eq!(serve(&mut s, &text(9, 1000)), (896, 0));
    }

    #[test]
    fn a_copy_has_the_last_message_where_it_is_hardly_ever_rewritten() {
        let mut s = store(64);
        // Turns of four conversations with the same beginning. After every `nth` its last message is rewritten.
        let talk = |s: &mut PrefixStore, seed: u32, turns: u32, nth: u32| {
            let mut chats: Vec<_> = (0..4).map(|_| text(seed, 1300)).collect();
            for turn in 0..turns {
                for (i, chat) in (0u32..).zip(&mut chats) {
                    let n = seed + 10 * turn + i + 1;
                    s.expect(0, Some(chat.len()));
                    let last = text(n, 150);
                    serve(s, &[&chat[..], &last].concat());
                    let same = (4 * turn + i) % nth != nth - 1;
                    chat.extend(if same { last } else { text(n + 5000, 150) });
                    chat.extend(text(n + 7000, 20));
                }
            }
            s.before_last()
        };
        // New conversations are no later turns: their last messages differ because they are others.
        assert!(talk(&mut s, 1000, 1, u32::MAX));
        assert_eq!(s.turns.len(), 0);
        assert!(talk(&mut s, 2000, 16, u32::MAX), "it has seen too little");
        assert!(!talk(&mut s, 3000, 2, u32::MAX));
        assert!(s.turns.iter().all(|t| !t[0]));
        assert!(talk(&mut s, 4000, 40, 4));
        assert!(!talk(&mut s, 5000, 70, 20));
        assert_eq!(s.turns.len(), TURNS.0);
    }

    #[test]
    fn a_later_turn_is_compared_with_the_turn_before_it() {
        let mut s = store(8);
        let history = text(1, 1300);
        let ask = |s: &mut PrefixStore, history: &[u32], last: &[u32]| {
            s.expect(0, Some(history.len()));
            serve(s, &[history, last].concat());
        };
        // The last message of the other conversation goes over the end of a block.
        ask(&mut s, &history, &text(2, 20));
        ask(&mut s, &history, &text(2, 20));
        assert_eq!(s.seen.len(), 1);
        ask(&mut s, &history, &text(3, 150));
        ask(
            &mut s,
            &[&history[..], &text(2, 20), &text(4, 120)].concat(),
            &[5],
        );
        assert_eq!(s.turns, [[false; 2]]);
        // None of the turns before it was served here.
        ask(&mut s, &text(6, 2000), &text(7, 150));
        assert_eq!(s.turns.len(), 1);
    }

    #[test]
    fn a_conversation_that_lost_its_entry_is_not_taken_for_a_shared_beginning() {
        let mut s = store(1);
        let chat = text(1, 3000);
        assert_eq!(serve(&mut s, &chat), (0, 1));
        assert_eq!(serve(&mut s, &text(2, 500)), (0, 1));
        let longer = [&chat[..], &text(3, 500)].concat();
        assert_eq!(serve(&mut s, &longer), (0, 1));
    }

    #[test]
    fn a_copy_counts_only_when_its_prompt_was_right() {
        let mut s = store(4);
        let chat = text(1, 1000);
        serve(&mut s, &chat);
        let longer = [&chat[..], &text(2, 600)].concat();
        let (from, kept) = run(&mut s, 1, &longer);
        assert_eq!((from, kept.len()), (896, 1));
        // Another prompt does not see it yet.
        assert_eq!(s.start(2, &longer), Some((0, 896)));
        s.release(2);
        // It lost rows: back to the entry it came from, which nobody may replace.
        assert_eq!(s.reject(1), Some((0, 896)));
        for seed in 3..9 {
            serve(&mut s, &text(seed, 300));
        }
        assert_eq!(s.reject(1), Some((0, 896)));
        assert_eq!(s.keep(1, &longer, 1600).map(|_| ()), Some(()));
        s.accept(1);
        s.release(1);
        assert_eq!(s.start(2, &longer).map(|f| f.1), Some(1536));
    }

    #[test]
    fn a_request_that_goes_away_leaves_nothing() {
        let mut s = store(2);
        let chat = text(1, 1000);
        run(&mut s, 0, &chat);
        s.release(0);
        assert_eq!(s.start(1, &chat), None);
        assert_eq!(s.take_counts(), StoreCounts::default());
    }

    #[test]
    fn what_was_not_used_for_longest_makes_room() {
        let mut s = store(3);
        let chats: Vec<_> = (1..=3).map(|seed| text(seed, 300)).collect();
        for chat in &chats {
            serve(&mut s, chat);
        }
        // The first goes on. The second makes room, as the first may still need its old entry: that one
        // goes next.
        let longer = [&chats[0][..], &text(9, 300)].concat();
        assert_eq!(serve(&mut s, &longer), (256, 1));
        assert_eq!(s.take_counts().replaced, 1);
        assert_eq!(s.start(0, &chats[1]), None);
        s.release(0);
        assert_eq!(serve(&mut s, &text(5, 300)), (0, 1));
        let left = |s: &mut PrefixStore, p: &[u32]| {
            let found = s.start(0, p).map(|f| f.1);
            s.release(0);
            found
        };
        assert_eq!(left(&mut s, &chats[0]), None);
        assert_eq!(left(&mut s, &chats[2]), Some(256));
        assert_eq!(left(&mut s, &longer), Some(512));
    }

    #[test]
    fn a_full_store_of_entries_in_use_takes_no_more() {
        let mut s = store(1);
        serve(&mut s, &text(1, 300));
        assert_eq!(s.start(1, &text(1, 300)), Some((0, 256)));
        assert_eq!(serve(&mut s, &text(2, 300)), (0, 0));
        s.release(1);
        assert_eq!(serve(&mut s, &text(3, 300)), (0, 1));
    }
}
