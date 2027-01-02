//! Decode of a Trainium packet on one chip through the serving wrapper, from caches saved for already
//! prefilled prompts: `neuron_decode PACKET_DIR CACHES MIRRORED [--steps N] [--save FILE]
//! [--temperature T] [--top-k K] [--top-p P]`, greedy by default. Each of the two directories holds the
//! packet's cache tensors and `start.json`, one entry per slot: `{"prompt": I, "position": P, "token": T,
//! "expect": {"<rows>": [..]}}`, with the tokens a reference gave for the prompt in a run of that many rows.
//! CACHES has prompt I in slot I, and MIRRORED the same prompts in other slots.
//!
//! Runs each of the first prompts alone, all of them together, all in other slots, the same slots with
//! prompts joining and leaving at different steps, and one prompt that others join and leave in waves, so
//! that the steps go through every rung; each waiting for every step and with one step queued ahead. Prints
//! a JSON line per run and fails when the steps queued ahead give other tokens than the same steps one at a
//! time. A prompt's tokens may depend on its slot and on the other prompts: they decide which core adds
//! which part of a sum, and so its last bit.
//! And they may depend on the rung of each step: with one step queued ahead a prompt changes rungs a step
//! later than without.
//!
//! A packet with a prefill gets one more run: prompts that arrive between queued steps. If it has limited
//! programs, the same once more with every step run again on the one without a limit, and another step queued
//! behind it: the tokens must be the same.
//!
//! `neuron_decode PACKET_DIR --store` checks the copies that a packet keeps of its slots, and needs no saved
//! caches: a prompt that goes on from a copy in another slot must leave the same bytes in the caches as one
//! that was never copied.
//!
//! `neuron_decode PACKET_DIR --split N` checks that the stages of the widest prefill may have other runs between
//! them: in parts of N stages, with a step after each and a short prompt in between, a long prompt must leave
//! the same bytes and tokens as in whole runs, and so must the others. Prints how long the steps wait.
//!
//! `--save` writes the tokens of every run. Two packets that differ only in their limited programs must
//! give the same file.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use plowrt::device::neuron::Nrt;
use plowrt::exec::cpu::engine::{Chunk, PackMember};
use plowrt::exec::neuron::NeuronEngine;
use plowrt::serve::cpu_serve::{CpuServe, First, SlotEngine, SlotStep};
use plowrt::serve::engine::{Ahead, SeqEngine};
use plowrt::text::sample::{Draw, SamplingParams};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, serde::Deserialize)]
struct Start {
    prompt: usize,
    position: u32,
    token: u32,
    expect: HashMap<String, Vec<u32>>,
}

/// The caches with every prompt prefilled.
struct Image {
    dir: PathBuf,
    /// By slot.
    starts: Vec<Start>,
}

impl Image {
    fn read(dir: PathBuf) -> Result<Image> {
        let starts = serde_json::from_slice(&std::fs::read(dir.join("start.json"))?)?;
        Ok(Image { dir, starts })
    }

    fn slot_of(&self, prompt: usize) -> Option<usize> {
        self.starts.iter().position(|s| s.prompt == prompt)
    }
}

enum Event {
    Prefill { slot: usize },
    Step(Vec<SlotStep>),
}

/// The engine with saved caches in place of a prefill, and what it was asked to do.
struct Recorder {
    engine: NeuronEngine,
    image: Arc<Image>,
    events: Vec<Event>,
    /// By step.
    tokens: Vec<Vec<u32>>,
}

impl Recorder {
    /// Every prompt is there from the start: a slot that is not stepped keeps what it holds.
    fn restore(&mut self) -> plowrt::Result<()> {
        let starts = self.image.starts.iter().enumerate();
        let prompts: Vec<_> = starts.map(|(i, s)| (i, s.position, s.token)).collect();
        self.engine.restore_for_test(&self.image.dir, &prompts)
    }

    /// Whether the recorded steps give the same tokens when each is alone on the device. Forgets them.
    fn agrees_one_at_a_time(&mut self) -> plowrt::Result<bool> {
        let mut recorded = std::mem::take(&mut self.tokens).into_iter();
        let mut last = vec![0; self.engine.batch()];
        let mut out = last.clone();
        self.restore()?;
        for event in std::mem::take(&mut self.events) {
            let step = match event {
                Event::Prefill { slot } => {
                    last[slot] = self.image.starts[slot].token;
                    continue;
                }
                Event::Step(step) => step,
            };
            let known = step.iter().zip(&last).map(|(s, &last)| match *s {
                SlotStep::Feed { pos, id, draw } => SlotStep::Feed {
                    pos,
                    id: id.or(Some(last)),
                    draw,
                },
                park => park,
            });
            self.engine.submit_step(&known.collect::<Vec<_>>())?;
            self.engine.complete_step(&mut out)?;
            let Some(tokens) = recorded.next() else {
                return Ok(false);
            };
            for (slot, s) in step.iter().enumerate() {
                if matches!(s, SlotStep::Feed { .. }) {
                    if out[slot] != tokens[slot] {
                        return Ok(false);
                    }
                    last[slot] = out[slot];
                }
            }
        }
        Ok(recorded.next().is_none())
    }
}

struct Replay {
    at: Arc<Mutex<Recorder>>,
    token: u32,
}

impl Replay {
    fn at(&self) -> std::sync::MutexGuard<'_, Recorder> {
        self.at.lock().expect("one thread")
    }
}

impl SlotEngine for Replay {
    fn prefill_buckets(&self) -> Vec<(usize, u32)> {
        vec![(0, self.at().engine.context())]
    }
    fn prefill_slot(&mut self, slot: usize, _: &[u32]) -> plowrt::Result<u32> {
        let mut at = self.at();
        at.events.push(Event::Prefill { slot });
        let token = at.image.starts[slot].token;
        drop(at);
        self.token = token;
        Ok(token)
    }
    fn prefill_slot_chunk(&mut self, slot: usize, prompt: &[u32], _: Chunk) -> plowrt::Result<()> {
        self.prefill_slot(slot, prompt).map(|_| ())
    }
    fn last_token(&self) -> plowrt::Result<u32> {
        Ok(self.token)
    }
    fn decode_step_batched_at(
        &mut self,
        pos: &[u32],
        kvlen: &[u32],
        ids: &[u32],
        dp: usize,
    ) -> plowrt::Result<Vec<u32>> {
        self.at().engine.decode_step_batched_at(pos, kvlen, ids, dp)
    }
    fn lookahead(&self) -> usize {
        self.at().engine.lookahead()
    }
    fn submit_step(&mut self, slots: &[SlotStep]) -> plowrt::Result<()> {
        let mut at = self.at();
        at.events.push(Event::Step(slots.to_vec()));
        at.engine.submit_step(slots)
    }
    fn complete_step(&mut self, out: &mut [u32]) -> plowrt::Result<()> {
        let mut at = self.at();
        at.engine.complete_step(out)?;
        at.tokens.push(out.to_vec());
        Ok(())
    }
    fn batch(&self) -> usize {
        self.at().engine.batch()
    }
    fn decode_rungs(&self) -> Vec<u32> {
        self.at().engine.decode_rungs()
    }
    fn decode_prog_for(&self, rows: usize) -> (usize, u32) {
        self.at().engine.decode_prog_for(rows)
    }
    fn ring_slack(&self) -> u32 {
        self.at().engine.ring_slack()
    }
    fn max_ctx(&self) -> usize {
        self.at().engine.max_ctx()
    }
    fn describe(&self) -> String {
        self.at().engine.describe()
    }
}

/// A prompt in `slot` from step `from` on, for `tokens` tokens.
#[derive(Clone, Copy)]
struct Turn {
    prompt: usize,
    slot: usize,
    from: usize,
    tokens: usize,
}

struct Run {
    /// By turn.
    ids: Vec<Vec<u32>>,
    steps: usize,
    ms_per_step: f64,
}

/// The draw for token `n` of a prompt: the same wherever and whenever it runs.
fn draw(params: &SamplingParams, start: usize, n: usize) -> Draw {
    let mut h = (start as u64) << 32 | n as u64;
    h = (h ^ h >> 29)
        .wrapping_add(1)
        .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ h >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
    Draw::new(params, (h >> 40) as f32 / (1 << 24) as f32)
}

/// The mux's decode loop without the mux.
fn run(
    serve: &mut CpuServe,
    image: &Image,
    turns: &[Turn],
    params: &SamplingParams,
    ahead: bool,
) -> Result<Run> {
    let mut ids = vec![Vec::new(); turns.len()];
    let mut feed = vec![None; turns.len()];
    let (mut step, mut seconds, mut joined) = (0, 0.0, 0);
    loop {
        for (i, t) in turns.iter().enumerate() {
            if feed[i].is_none() && ids[i].is_empty() && t.from <= step {
                let prompt = vec![0; image.starts[t.slot].position as usize];
                feed[i] = Some(serve.prefill(t.slot, &prompt)?);
                joined += 1;
            }
        }
        let live: Vec<usize> = (0..turns.len()).filter(|&i| feed[i].is_some()).collect();
        if live.is_empty() && joined == turns.len() {
            break;
        }
        let clock = Instant::now();
        let feeds = live.iter().map(|&i| Ahead {
            slot: turns[i].slot,
            token: feed[i].expect("live"),
            goes_on: ahead && turns[i].tokens - ids[i].len() > 1,
            draws: [0, 1].map(|k| draw(params, turns[i].prompt, ids[i].len() + k)),
        });
        let feeds: Vec<_> = feeds.collect();
        for (slot, id) in serve.step_batch_ahead(&feeds)? {
            let at = live.iter().copied().find(|&i| turns[i].slot == slot);
            let i = at.ok_or("a token for a slot that is not live")?;
            ids[i].push(id);
            feed[i] = Some(id);
            if ids[i].len() == turns[i].tokens {
                feed[i] = None;
                serve.release(slot);
            }
        }
        seconds += clock.elapsed().as_secs_f64();
        step += 1;
    }
    Ok(Run {
        ids,
        steps: step,
        ms_per_step: seconds * 1e3 / step as f64,
    })
}

/// Every third step a slot takes a new prompt while a step is queued, in turn one that this step feeds and
/// one it does not. The next step feeds the prompt's first token before the host has read it. The schedule
/// does not depend on time, so that two packets can be compared. By prompt, then the tokens.
fn arriving(
    engine: &mut NeuronEngine,
    prompts: &[Vec<u32>],
    steps: usize,
    params: &SamplingParams,
) -> plowrt::Result<Vec<Vec<u32>>> {
    let slots = engine.batch();
    let (prog, _) = engine.prefill_buckets()[0];
    let mut ids = Vec::<Vec<u32>>::new();
    // By slot: its prompt, how many of its tokens were fed, and the position of the next.
    let mut at = vec![(0, 0, 0); slots];
    let mut queued = VecDeque::new();
    let mut out = vec![0; slots];
    let arrives = |step: usize| (step % 3 == 2).then_some(step / 3 % slots);
    for step in 0..steps {
        let start = (0..slots).filter(|_| step == 0);
        for slot in start.chain(arrives(step)) {
            let text = &prompts[ids.len() % prompts.len()];
            let prompt = &text[..text.len() - ids.len() * 13 % text.len().min(64)];
            engine.first_draw(slot, draw(params, ids.len(), 0));
            let (c0, clen) = (0, prompt.len() as u32);
            engine.prefill_slot_chunk(slot, prompt, Chunk { prog, c0, clen })?;
            at[slot] = (ids.len(), 0, clen);
            ids.push(Vec::new());
        }
        let parked = arrives(step + 1).filter(|slot| slot % 2 == 1);
        let feeds: Vec<_> = (at.iter_mut().enumerate())
            .map(|(slot, (prompt, fed, pos))| {
                if parked == Some(slot) {
                    return SlotStep::Park { pos: *pos };
                }
                (*fed, *pos) = (*fed + 1, *pos + 1);
                SlotStep::Feed {
                    pos: *pos - 1,
                    id: None,
                    draw: draw(params, *prompt, *fed),
                }
            })
            .collect();
        engine.submit_step(&feeds)?;
        queued.push_back((feeds, at.clone()));
        if step + 1 < steps && queued.len() <= engine.lookahead() {
            continue;
        }
        while queued.len() > usize::from(step + 1 < steps) {
            engine.complete_step(&mut out)?;
            for (slot, first) in engine.first_tokens()? {
                let First::Token(token) = first else {
                    let what = format!("the prompt in slot {slot} dropped rows");
                    return Err(plowrt::RuntimeError::Device(what));
                };
                ids[at[slot].0].insert(0, token);
            }
            let (feeds, at) = queued.pop_front().expect("one is queued");
            for (slot, feed) in feeds.iter().enumerate() {
                if matches!(feed, SlotStep::Feed { .. }) {
                    ids[at[slot].0].push(out[slot]);
                }
            }
        }
    }
    Ok(ids)
}

/// Queue the prefill of `prompt[from..to]` in whole runs.
fn prefill(
    engine: &mut NeuronEngine,
    slot: usize,
    prompt: &[u32],
    (from, to): (usize, usize),
) -> plowrt::Result<()> {
    let run = engine.pack_rows().expect("a packet with a prefill") as usize;
    for at in (from..to).step_by(run) {
        let end = (at + run).min(to);
        engine.prefill_packed(&[PackMember {
            slot,
            c0: at as u32,
            rows: &prompt[at..end],
            sample: end == to && end % run != 0,
        }])?;
    }
    Ok(())
}

type Copy = Vec<(String, Vec<u8>)>;

/// Print what differs, and whether nothing does.
fn same(what: &str, a: &Copy, b: &Copy) -> bool {
    let differ = a.iter().zip(b).filter(|(a, b)| a != b);
    let differ: Vec<_> = differ.map(|(a, _)| &a.0).collect();
    let bytes: usize = a.iter().map(|t| t.1.len()).sum();
    println!(
        "{}",
        serde_json::json!({ "check": what, "bytes": bytes, "different": differ })
    );
    differ.is_empty() && a.len() == b.len() && bytes > 0
}

/// End `slot`'s prompt a few tokens after `edge` and decode alone until the block is full and sealed.
fn finish(engine: &mut NeuronEngine, slot: usize, prompt: &[u32], edge: usize) -> Result<Vec<u32>> {
    let block = engine.prefill_block().expect("a packet with a prefill") as usize;
    let tail = 10;
    prefill(engine, slot, &prompt[..edge + tail], (edge, edge + tail))?;
    let first = engine.first_tokens()?.into_iter().find(|t| t.0 == slot);
    let Some((_, First::Token(mut token))) = first else {
        return Err("no first token".into());
    };
    let (mut tokens, mut out) = (vec![token], vec![0; engine.batch()]);
    for pos in edge + tail..edge + block + tail {
        let mut steps = vec![SlotStep::Park { pos: 0 }; engine.batch()];
        steps[slot] = SlotStep::Feed {
            pos: pos as u32,
            id: Some(token),
            draw: Draw::GREEDY,
        };
        engine.submit_step(&steps)?;
        engine.complete_step(&mut out)?;
        token = out[slot];
        tokens.push(token);
    }
    Ok(tokens)
}

fn text(seed: usize, n: usize) -> Vec<u32> {
    let id = |i: usize| (1000 + (i * seed) % 50_000) as u32;
    (0..n).map(id).collect()
}

fn check_split(engine: &mut NeuronEngine, stages: u32) -> Result<()> {
    let run = engine.pack_rows().unwrap_or(0) as usize;
    let (long, short, decoding) = (9, 10, 8);
    if run == 0 || engine.places() < 3 || engine.batch() <= short {
        return Err("no prefill, or too few copies or slots".into());
    }
    let prompt = text(7919, 4 * run + 52);
    let (steps, start) = (100, 200);
    let mut passes = Vec::new();
    for stages in [0, stages] {
        engine.split_prefill(stages);
        for slot in 0..decoding {
            prefill(engine, slot, &text(slot + 1, start), (0, start))?;
        }
        engine.first_tokens()?;
        let mut tokens = Vec::new();
        let (mut done, mut parts, mut waits) = (0, 0, Vec::new());
        let mut last = Instant::now();
        for step in 0..steps {
            if engine.under_way() {
                engine.go_on()?;
                parts += 1;
            } else if done < prompt.len() {
                let end = (done + run).min(prompt.len());
                prefill(engine, long, &prompt, (done, end))?;
                done = end;
            }
            if step == 1 {
                prefill(engine, short, &text(31, 100), (0, 100))?;
            }
            let feed = |slot| match slot < decoding {
                true => SlotStep::Feed {
                    pos: (start + step) as u32,
                    id: None,
                    draw: Draw::GREEDY,
                },
                false => SlotStep::Park { pos: 0 },
            };
            engine.submit_step(&(0..engine.batch()).map(feed).collect::<Vec<_>>())?;
            for _ in 0..usize::from(step > 0) + usize::from(step + 1 == steps) {
                let mut out = vec![0; engine.batch()];
                engine.complete_step(&mut out)?;
                tokens.extend_from_slice(&out[..decoding]);
                waits.push(last.elapsed().as_secs_f64() * 1e3);
                last = Instant::now();
            }
        }
        if engine.under_way() || done < prompt.len() || (parts == 0) != (stages == 0) {
            return Err(
                format!("{parts} parts behind the first of a run, {done} tokens in").into(),
            );
        }
        let mut firsts = engine.first_tokens()?;
        firsts.sort_by_key(|f| f.0);
        let slots = [long, short, 0];
        for (place, slot) in slots.into_iter().enumerate() {
            engine.save(slot, place)?;
        }
        let copies = (0..slots.len()).map(|place| engine.copy_for_test(place));
        let copies = copies.collect::<plowrt::Result<Vec<_>>>()?;
        waits.sort_by(f64::total_cmp);
        let longest = waits[waits.len() - 1];
        println!(
            "{}",
            serde_json::json!({ "stages": stages, "parts": parts, "longest_wait_ms": longest })
        );
        passes.push((copies, firsts, tokens));
    }
    let [(a, firsts, tokens), (b, others, more)] = &passes[..] else {
        unreachable!("two passes");
    };
    let mut ok = firsts == others && firsts.len() == 2 && tokens == more;
    println!(
        "{}",
        serde_json::json!({ "check": "the tokens", "steps": steps, "same": ok })
    );
    for (what, (a, b)) in ["the long prompt", "the short one", "one that decoded"]
        .into_iter()
        .zip(a.iter().zip(b))
    {
        ok &= same(what, a, b);
    }
    match ok {
        true => Ok(()),
        false => Err("a run in parts gives something else than a whole one".into()),
    }
}

fn check_store(engine: &mut NeuronEngine) -> Result<()> {
    let (places, run) = (engine.places(), engine.pack_rows().unwrap_or(0) as usize);
    if run == 0 || places < 4 {
        return Err(format!("{places} copies and prefills of {run} rows: nothing to check").into());
    }
    let edge = (engine.context() as usize / 2).min(4 * run);
    let prompt = text(7919, edge + run + run / 2 + 52);
    let (last, spare) = (places - 1, places - 2);
    let (never, source, target, alone) = (5, 3, 9, 6);
    let untouched = engine.copy_for_test(spare)?;
    let mut ok = true;

    // The target held another prompt.
    prefill(engine, target, &text(31, edge + 300), (0, edge + 300))?;
    prefill(engine, never, &prompt, (0, edge))?;
    prefill(engine, source, &prompt, (0, edge))?;
    engine.save(source, last)?;
    engine.restore(last, target, edge as u32)?;
    engine.save(target, 0)?;
    engine.save(never, 1)?;
    let (start, loaded) = (engine.copy_for_test(1)?, engine.copy_for_test(0)?);
    ok &= same(
        "a loaded slot, and one that was never copied",
        &loaded,
        &start,
    );

    // Now the source goes on for a part of a block before it is copied. Its values are in the ring already,
    // in place of the oldest block. Nobody may read them.
    prefill(engine, source, &prompt[..edge + 52], (edge, edge + 52))?;
    engine.save(source, last)?;
    engine.restore(last, target, edge as u32)?;
    let copy = engine.copy_for_test(last)?;
    engine.first_tokens()?;
    for (slot, place) in [(never, 1), (target, 0)] {
        prefill(engine, slot, &prompt, (edge, prompt.len()))?;
        engine.save(slot, place)?;
    }
    let (a, b) = (engine.copy_for_test(1)?, engine.copy_for_test(0)?);
    ok &= same("both after the same runs", &a, &b);
    let moved = a != start;
    let tokens = engine.first_tokens()?;
    let token = |slot| match tokens.iter().find(|t| t.0 == slot) {
        Some((_, First::Token(token))) => Some(*token),
        _ => None,
    };
    ok &= token(never).is_some() && token(never) == token(target);

    // With a short rest the steps run beside those values. In one slot: a step's last bits depend on it. And
    // in a new one: a slot keeps the masked blocks of a longer prompt before, and a load replaces them.
    prefill(engine, alone, &prompt, (0, edge))?;
    let a = finish(engine, alone, &prompt, edge)?;
    engine.save(alone, 1)?;
    engine.restore(last, alone, edge as u32)?;
    let b = finish(engine, alone, &prompt, edge)?;
    engine.save(alone, 0)?;
    let (x, y) = (engine.copy_for_test(1)?, engine.copy_for_test(0)?);
    ok &= same("both after a short rest and a block of steps", &x, &y) && a == b;
    println!(
        "{}",
        serde_json::json!({ "check": "their tokens", "steps": a.len(), "same": a == b })
    );

    ok &= same(
        "the copy itself since then",
        &copy,
        &engine.copy_for_test(last)?,
    );
    ok &= same(
        "a copy that nobody wrote",
        &untouched,
        &engine.copy_for_test(spare)?,
    );
    if !moved || x == start {
        return Err("the runs changed nothing, so the comparison shows nothing".into());
    }
    match ok {
        true => Ok(()),
        false => Err("a prompt does not go on from a copy as from its own caches".into()),
    }
}

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

fn main() -> Result<()> {
    let (mut dirs, mut steps, mut save) = (Vec::<PathBuf>::new(), 96, None);
    let (mut store, mut split) = (false, None);
    let mut params = SamplingParams {
        temperature: 0.0,
        ..Default::default()
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--steps" => steps = value()?.parse()?,
            "--save" => save = Some(value()?),
            "--store" => store = true,
            "--split" => split = Some(value()?.parse()?),
            "--temperature" => params.temperature = value()?.parse()?,
            "--top-k" => params.top_k = value()?.parse()?,
            "--top-p" => params.top_p = value()?.parse()?,
            _ => dirs.push(arg.into()),
        }
    }
    if let ([packet], true) = (&dirs[..], store || split.is_some()) {
        let mut engine = NeuronEngine::load(&Nrt::open()?, 0, packet)?;
        if let Some(stages) = split {
            check_split(&mut engine, stages)?;
        }
        return match store {
            true => check_store(&mut engine),
            false => Ok(()),
        };
    }
    let [packet, caches, mirrored] = &dirs[..] else {
        let usage =
            "neuron_decode PACKET_DIR (--store | --split N | CACHES MIRRORED [--steps N] [--save FILE])";
        return Err(format!("usage: {usage}").into());
    };
    let caches = Arc::new(Image::read(caches.clone())?);
    let mirrored = Arc::new(Image::read(mirrored.clone())?);
    let nrt = Nrt::open()?;
    let clock = Instant::now();
    let engine = NeuronEngine::load(&nrt, 0, packet)?;
    let load_s = clock.elapsed().as_secs_f64();
    let recorder = Arc::new(Mutex::new(Recorder {
        engine,
        image: caches.clone(),
        events: Vec::new(),
        tokens: Vec::new(),
    }));
    let replay = Replay {
        at: recorder.clone(),
        token: 0,
    };
    let mut serve = CpuServe::from_engine(Box::new(replay), packet)?;
    let (engine, slots) = (serve.engine().describe(), serve.batch());
    println!(
        "{}",
        serde_json::json!({ "engine": engine, "load_s": load_s })
    );

    let whole = |prompt: usize, slot: usize| Turn {
        prompt,
        slot,
        from: 0,
        tokens: steps,
    };
    let fewer = |tokens: usize, prompt: usize| tokens.saturating_sub(prompt % 7).max(1);
    let count = caches.starts.len();
    let other: Option<Vec<_>> = (0..count).map(|i| mirrored.slot_of(i)).collect();
    let numbered = (0..count).all(|i| caches.starts[i].prompt == i);
    let Some(other) = other.filter(|_| numbered && count <= slots) else {
        return Err("the two directories do not hold the same prompts".into());
    };
    let mut runs = Vec::new();
    for prompt in 0..count.min(4) {
        runs.push(("alone", &caches, vec![whole(prompt, prompt)]));
    }
    if count > 1 {
        let all = (0..count).map(|i| whole(i, i));
        runs.push(("together", &caches, all.collect()));
        let all = (0..count).map(|i| whole(i, other[i]));
        runs.push(("moved", &mirrored, all.collect()));
        // Two prompts always live, so every step is on the widest rung.
        let staggered = (0..count).map(|i| Turn {
            prompt: i,
            slot: other[i],
            from: if i < 2 { 0 } else { i * 5 % 31 },
            tokens: if i < 2 { steps } else { fewer(steps / 2, i) },
        });
        runs.push(("staggered", &mirrored, staggered.collect()));
        // 1 prompt, then 4, 12 and all, and back to 1 within a few steps.
        let visitor = |i: usize| {
            let wave = [4, 12].iter().filter(|n| i >= **n).count() + 1;
            Turn {
                prompt: i,
                slot: i,
                from: wave * steps / 6,
                tokens: fewer((4 - wave) * steps / 6, i),
            }
        };
        let switching = [whole(0, 0)].into_iter().chain((1..count).map(visitor));
        runs.push(("switching", &caches, switching.collect()));
    }

    let agrees_one_at_a_time = || {
        let mut at = recorder.lock().expect("one thread");
        at.agrees_one_at_a_time()
    };
    let mut together = Vec::<Vec<u32>>::new();
    let mut failed = Vec::new();
    let mut saved = Vec::new();
    for (name, image, turns) in runs {
        let restore = || {
            let mut at = recorder.lock().expect("one thread");
            at.image = image.clone();
            at.restore()
        };
        let reruns = || recorder.lock().expect("one thread").engine.reruns();
        let before_it = reruns();
        let before = together.clone();
        restore()?;
        let waiting = run(&mut serve, image, &turns, &params, false)?;
        if !agrees_one_at_a_time()? {
            failed.push(format!("{name}: a step is not repeatable"));
        }
        let between = reruns();
        restore()?;
        let ahead = run(&mut serve, image, &turns, &params, true)?;
        let after = reruns();
        let same_steps = agrees_one_at_a_time()?;
        // In the others a prompt joins a step later when one is queued ahead.
        let same_batches = !["staggered", "switching"].contains(&name);
        if !same_steps || (same_batches && waiting.ids != ahead.ids) {
            failed.push(format!("{name}: queueing ahead changed the tokens"));
        }
        if ["together", "moved"].contains(&name) {
            together = waiting.ids.clone();
        }
        let moved = (together.iter().zip(&before))
            .filter(|(a, b)| a != b)
            .count();
        let same = turns.iter().zip(&waiting.ids).filter(|(t, ids)| {
            together
                .get(t.prompt)
                .is_some_and(|all| all.starts_with(ids))
        });
        let same = same.count();
        let mut equal = serde_json::Map::new();
        for rows in ["1", "32", "fp32"] {
            let with = turns.iter().zip(&waiting.ids).filter_map(|(t, ids)| {
                let expect = image.starts[t.slot]
                    .expect
                    .get(rows)
                    .filter(|e| !e.is_empty())?;
                Some((common(ids, expect), ids.len().min(expect.len())))
            });
            let (equal_, of) = with.fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
            equal.insert(rows.into(), format!("{equal_}/{of}").into());
        }
        println!(
            "{}",
            serde_json::json!({
                "run": name,
                "prompts": turns.iter().map(|t| t.prompt).collect::<Vec<_>>(),
                "steps": waiting.steps,
                "ms_per_step_waiting": waiting.ms_per_step,
                "ms_per_step_one_ahead": ahead.ms_per_step,
                "ahead_agrees": waiting.ids == ahead.ids,
                "reruns_waiting_twice": between - before_it,
                "reruns_one_ahead": after - between,
                "ahead_agrees_step_by_step": same_steps,
                "prompts_as_together": same,
                "prompts_changed_by_slot": moved,
                "equal_before_first_difference": equal,
            })
        );
        saved.push(
            serde_json::json!({ "run": name, "waiting": waiting.ids, "one_ahead": ahead.ids }),
        );
    }
    let mut at = recorder.lock().expect("one thread");
    if !at.engine.prefill_buckets().is_empty() && !together.is_empty() {
        let before = at.engine.reruns();
        let clock = Instant::now();
        let ids = arriving(&mut at.engine, &together, steps, &params)?;
        let seconds = clock.elapsed().as_secs_f64();
        println!(
            "{}",
            serde_json::json!({
                "run": "arriving",
                "prompts": ids.len(),
                "steps": steps,
                "ms_per_step_with_prefills": seconds * 1e3 / steps as f64,
                "reruns": at.engine.reruns() - before,
            })
        );
        if at.engine.rerun_for_test() > 0 {
            let before = at.engine.reruns();
            let again = arriving(&mut at.engine, &together, steps, &params)?;
            let (reruns, same) = (at.engine.reruns() - before, again == ids);
            println!(
                "{}",
                serde_json::json!({ "run": "arriving, every step twice", "reruns": reruns, "same": same })
            );
            if !same || reruns == 0 {
                failed.push("arriving: steps that ran again gave other tokens".into());
            }
        }
        saved.push(serde_json::json!({ "run": "arriving", "waiting": [], "one_ahead": ids }));
    }
    if let Some(file) = save {
        std::fs::write(file, serde_json::to_vec(&saved)?)?;
    }
    if !failed.is_empty() {
        return Err(failed.join("; ").into());
    }
    Ok(())
}
