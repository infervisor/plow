//! Decode of a Trainium packet on one chip through the serving wrapper, from caches saved for already
//! prefilled prompts: `neuron_decode PACKET_DIR START_DIR.. [--steps N] [--save FILE] [--temperature T]
//! [--top-k K] [--top-p P]`, greedy by default. A start directory
//! holds the one-slot cache tensors and `start.json`: `{"position": P, "token": T, "expect": {"<rows>":
//! [..]}}`, with the tokens a reference gave for it in a run of that many rows.
//!
//! Runs each of the first prompts alone, all of them together, all in other slots, the same slots with
//! prompts joining and leaving at different steps, and one prompt that others join and leave; each
//! waiting for every step and with one step queued ahead. Prints a JSON line per run and fails when the
//! steps queued ahead give other tokens than the same steps one at a time. A prompt's tokens may depend on
//! its slot and on the other prompts: they decide which core adds which part of a sum, and so its last bit.
//! And they may depend on the rung of each step: with one step queued ahead a prompt changes rungs a step
//! later than without.
//!
//! A packet with a prefill gets one more run: prompts that arrive between queued steps.
//!
//! `--save` writes the tokens of every run. Two packets that differ only in their limited programs must
//! give the same file.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use plowrt::device::neuron::Nrt;
use plowrt::exec::cpu::engine::Chunk;
use plowrt::exec::neuron::NeuronEngine;
use plowrt::serve::cpu_serve::{CpuServe, First, SlotEngine, SlotStep};
use plowrt::serve::engine::{Ahead, SeqEngine};
use plowrt::text::sample::{Draw, SamplingParams};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, serde::Deserialize)]
struct Start {
    #[serde(skip)]
    dir: PathBuf,
    position: u32,
    token: u32,
    expect: HashMap<String, Vec<u32>>,
}

enum Event {
    Prefill { slot: usize, start: usize },
    Step(Vec<SlotStep>),
}

/// The engine with saved caches in place of a prefill, and what it was asked to do.
struct Recorder {
    engine: NeuronEngine,
    starts: Vec<Start>,
    events: Vec<Event>,
    /// By step.
    tokens: Vec<Vec<u32>>,
}

impl Recorder {
    fn restore(&mut self, slot: usize, start: usize) -> plowrt::Result<u32> {
        let s = &self.starts[start];
        self.engine
            .restore_for_test(slot, &s.dir, s.position, s.token)?;
        Ok(s.token)
    }

    /// Whether the recorded steps give the same tokens when each is alone on the device. Forgets them.
    fn agrees_one_at_a_time(&mut self) -> plowrt::Result<bool> {
        let mut recorded = std::mem::take(&mut self.tokens).into_iter();
        let mut last = vec![0; self.engine.batch()];
        let mut out = last.clone();
        for event in std::mem::take(&mut self.events) {
            let step = match event {
                Event::Prefill { slot, start } => {
                    last[slot] = self.restore(slot, start)?;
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

/// A prompt's first id picks the start.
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
    fn prefill_slot(&mut self, slot: usize, prompt: &[u32]) -> plowrt::Result<u32> {
        let start = prompt[0] as usize;
        let mut at = self.at();
        at.events.push(Event::Prefill { slot, start });
        let token = at.restore(slot, start)?;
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
    start: usize,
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
    starts: &[Start],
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
                let prompt = vec![t.start as u32; starts[t.start].position as usize];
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
            draws: [0, 1].map(|k| draw(params, turns[i].start, ids[i].len() + k)),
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
            let prompt = &text[..text.len() - ids.len() * 13 % 64];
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

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

fn main() -> Result<()> {
    let (mut dirs, mut steps, mut save) = (Vec::<PathBuf>::new(), 96, None);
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
            "--temperature" => params.temperature = value()?.parse()?,
            "--top-k" => params.top_k = value()?.parse()?,
            "--top-p" => params.top_p = value()?.parse()?,
            _ => dirs.push(arg.into()),
        }
    }
    let [packet, dirs @ ..] = &dirs[..] else {
        return Err("usage: neuron_decode PACKET_DIR START_DIR.. [--steps N] [--save FILE]".into());
    };
    let mut starts = Vec::new();
    for dir in dirs {
        let start: Start = serde_json::from_slice(&std::fs::read(dir.join("start.json"))?)?;
        starts.push(Start {
            dir: dir.clone(),
            ..start
        });
    }
    let nrt = Nrt::open()?;
    let clock = Instant::now();
    let engine = NeuronEngine::load(&nrt, packet)?;
    let load_s = clock.elapsed().as_secs_f64();
    let recorder = Arc::new(Mutex::new(Recorder {
        engine,
        starts: starts.clone(),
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

    let whole = |start: usize, slot: usize| Turn {
        start,
        slot,
        from: 0,
        tokens: steps,
    };
    let count = starts.len().min(slots);
    let mut runs = Vec::new();
    for start in 0..count.min(4) {
        runs.push(("alone", vec![whole(start, start)]));
    }
    if count > 1 {
        runs.push(("together", (0..count).map(|i| whole(i, i)).collect()));
        let other = |i: usize| count - 1 - i;
        runs.push(("moved", (0..count).map(|i| whole(i, other(i))).collect()));
        // Two prompts always live, so every step is on the widest rung.
        let staggered = (0..count).map(|i| Turn {
            start: i,
            slot: other(i),
            from: if i < 2 { 0 } else { i * 5 % 31 },
            tokens: if i < 2 { steps } else { steps / 2 - i % 7 },
        });
        runs.push(("staggered", staggered.collect()));
        let visitor = |i: usize| Turn {
            start: i,
            slot: i + 1,
            from: steps / 3,
            tokens: steps / 3 - i,
        };
        let switching = [whole(0, 0)]
            .into_iter()
            .chain((1..count.min(4)).map(visitor));
        runs.push(("switching", switching.collect()));
    }

    let agrees_one_at_a_time = || {
        let mut at = recorder.lock().expect("one thread");
        at.agrees_one_at_a_time()
    };
    let mut together = Vec::<Vec<u32>>::new();
    let mut failed = Vec::new();
    let mut saved = Vec::new();
    for (name, turns) in runs {
        let reruns = || recorder.lock().expect("one thread").engine.reruns();
        let before_it = reruns();
        let before = together.clone();
        let waiting = run(&mut serve, &starts, &turns, &params, false)?;
        if !agrees_one_at_a_time()? {
            failed.push(format!("{name}: a step is not repeatable"));
        }
        let between = reruns();
        let ahead = run(&mut serve, &starts, &turns, &params, true)?;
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
                .get(t.start)
                .is_some_and(|all| all.starts_with(ids))
        });
        let same = same.count();
        let mut equal = serde_json::Map::new();
        for rows in ["1", "32", "fp32"] {
            let with = turns.iter().zip(&waiting.ids).filter_map(|(t, ids)| {
                let expect = starts[t.start].expect.get(rows).filter(|e| !e.is_empty())?;
                Some((common(ids, expect), ids.len().min(expect.len())))
            });
            let (equal_, of) = with.fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
            equal.insert(rows.into(), format!("{equal_}/{of}").into());
        }
        println!(
            "{}",
            serde_json::json!({
                "run": name,
                "prompts": turns.iter().map(|t| t.start).collect::<Vec<_>>(),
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
