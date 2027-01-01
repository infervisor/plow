//! Greedy decode of a Trainium packet on one chip, from caches saved for already prefilled prompts:
//! `neuron_decode PACKET_DIR START_DIR.. [--steps N]`. A start directory holds the cache tensors and
//! `start.json`: `{"position": P, "token": T, "expect": [..]}`, with the reference continuation.
//! Each prompt is decoded twice, waiting for every step and with one step queued ahead. Prints one JSON
//! line per prompt; exits non-zero when the two disagree. A difference from the reference is reported,
//! not judged: FP8 and FP32 part at near-ties.

use std::path::{Path, PathBuf};
use std::time::Instant;

use plowrt::device::neuron::Nrt;
use plowrt::exec::neuron::NeuronEngine;
use plowrt::serve::cpu_serve::SlotEngine;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(serde::Deserialize)]
struct Start {
    position: u32,
    token: u32,
    expect: Vec<u32>,
}

fn main() -> Result<()> {
    let (mut dirs, mut steps) = (Vec::<PathBuf>::new(), 96u32);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--steps" => steps = args.next().ok_or("--steps needs a value")?.parse()?,
            _ => dirs.push(arg.into()),
        }
    }
    let [packet, starts @ ..] = &dirs[..] else {
        return Err("usage: neuron_decode PACKET_DIR START_DIR.. [--steps N]".into());
    };
    let nrt = Nrt::open()?;
    let load = Instant::now();
    let mut engine = NeuronEngine::load(&nrt, packet)?;
    let load_s = load.elapsed().as_secs_f64();
    println!(
        "{}",
        serde_json::json!({ "engine": engine.describe(), "load_s": load_s })
    );
    let mut differ = false;
    for dir in starts {
        let report = run(&mut engine, dir, steps)?;
        differ |= report["ahead_agrees"] != true;
        println!("{report}");
    }
    if differ {
        return Err("queueing ahead changed the tokens".into());
    }
    Ok(())
}

fn run(engine: &mut NeuronEngine, dir: &Path, steps: u32) -> Result<serde_json::Value> {
    let start: Start = serde_json::from_slice(&std::fs::read(dir.join("start.json"))?)?;
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3 / f64::from(steps);

    engine.restore_cache_for_test(dir)?;
    let (program, _) = engine.decode_prog_for(1);
    let (mut ids, mut id) = (Vec::with_capacity(steps as usize), start.token);
    let clock = Instant::now();
    for position in start.position..start.position + steps {
        id = engine.decode_step_batched_at(&[position], &[position + 1], &[id], program)?[0];
        ids.push(id);
    }
    let waiting = ms(clock);

    engine.restore_cache_for_test(dir)?;
    let clock = Instant::now();
    let ahead = engine.decode_ahead(start.position, start.token, steps)?;
    let queued = ms(clock);

    let equal = ids.iter().zip(&start.expect).take_while(|(a, b)| a == b);
    Ok(serde_json::json!({
        "start": dir.display().to_string(),
        "position": start.position,
        "steps": steps,
        "equal_to_reference": equal.count(),
        "compared": ids.len().min(start.expect.len()),
        "ms_per_step_waiting": waiting,
        "ms_per_step_one_ahead": queued,
        "ahead_agrees": ahead == ids,
        "ids": ids,
    }))
}
