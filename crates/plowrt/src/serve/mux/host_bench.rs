use super::*;
use crate::serve::openai::{CompletionChoice, CompletionRequest, CompletionResponse};
use crate::text::tokenizer::{HfTokenizer, Tokenize};
use std::time::Duration;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn p90(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() * 9 / 10]
}

fn spin(d: Duration) -> Duration {
    let t = Instant::now();
    while t.elapsed() < d {
        std::hint::spin_loop();
    }
    t.elapsed()
}

fn strings(path: &std::path::Path) -> Vec<String> {
    serde_json::from_slice(&std::fs::read(path).expect("read input")).expect("string array")
}

pub(crate) fn compare<T>(
    op: &str,
    size: usize,
    iterations: usize,
    mut a: impl FnMut() -> T,
    mut b: impl FnMut() -> T,
) {
    use std::hint::black_box;
    let time = |f: &mut dyn FnMut() -> T| {
        let start = Instant::now();
        for _ in 0..iterations {
            black_box(f());
        }
        start.elapsed().as_secs_f64() * 1e9 / iterations as f64
    };
    let (mut control, mut candidate) = (Vec::new(), Vec::new());
    for i in 0..9 {
        if i % 2 == 0 {
            control.push(time(&mut a));
            candidate.push(time(&mut b));
        } else {
            candidate.push(time(&mut b));
            control.push(time(&mut a));
        }
    }
    let (a, b) = (median(control), median(candidate));
    println!(
        "HOSTBENCH {op} size={size} rust_ns={a:.1} candidate_ns={b:.1} speedup={:.2}x",
        a / b
    );
}

#[test]
#[ignore = "CPU-only, run in release with --nocapture"]
fn host_reductions_microbench() {
    use crate::memory::{kv_store::chain_hashes, vmm::hash_blocks};
    use crate::text::sample::{argmax, argmax_scalar};
    use std::hint::black_box;

    println!(
        "HOSTBENCH numkong={} stringzilla={}",
        cfg!(feature = "numkong"),
        cfg!(feature = "stringzilla")
    );
    for n in [128, 256, 1024, 32_000, 131_072, 262_144] {
        let row: Vec<_> = (0..n).map(|i| ((i * 37) % 7919) as f32).collect();
        assert_eq!(argmax(&row), argmax_scalar(&row));
        compare(
            "argmax",
            n,
            2_097_152 / n,
            || argmax_scalar(black_box(&row)),
            || argmax(black_box(&row)),
        );
        compare(
            "max_f32",
            n,
            2_097_152 / n,
            || {
                black_box(&row)
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max)
            },
            || crate::ops::max_f32(black_box(&row)),
        );
    }
    let ids: Vec<u32> = (0..8192).map(|i| i * 37 % 7919).collect();
    for rows in [16, 64, 128, 256, 512, 2048] {
        compare(
            "hash_8192_tokens",
            rows,
            256,
            || {
                chain_hashes::<rustc_hash::FxHasher>(
                    black_box(&ids),
                    rows as u32,
                    0xcbf2_9ce4_8422_2325,
                )
            },
            || hash_blocks(black_box(&ids), rows as u32),
        );
    }
}

#[test]
#[ignore]
fn host_path_microbench() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let tok = HfTokenizer::from_file(std::path::Path::new(&var("HOSTBENCH_TOKENIZER")))
        .expect("tokenizer");
    let prompts_dir = std::path::PathBuf::from(var("HOSTBENCH_PROMPTS"));

    println!("HOSTBENCH request path (median of 8 prompts x 5 runs)");
    for len in [128usize, 1024, 4096, 8192, 15000] {
        let prompts = strings(&prompts_dir.join(format!("prompts-{len}.json")));
        let (mut enc, mut parse, mut ids_n) = (Vec::new(), Vec::new(), 0);
        for p in prompts.iter().take(8) {
            let body = serde_json::to_vec(&serde_json::json!({
                "model": "m", "prompt": p, "max_tokens": 128, "stream": true,
                "ignore_eos": true, "temperature": 0.0,
                "stream_options": {"include_usage": true},
            }))
            .unwrap();
            for _ in 0..5 {
                let t = Instant::now();
                let req: CompletionRequest = serde_json::from_slice(&body).unwrap();
                parse.push(t.elapsed().as_secs_f64() * 1e3);
                drop(req);
                let t = Instant::now();
                ids_n = tok.encode_with_special_tokens(p, true).len();
                enc.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        println!(
            "  L={len:>5} ids={ids_n:>6} json_parse_ms={:.3} encode_ms={:.3} (p90 {:.3})",
            median(parse),
            median(enc.clone()),
            p90(enc)
        );
        // The chat path's extra step: the checkpoint template over one user turn.
        if let Some(t) = std::env::var("HOSTBENCH_ASSETS")
            .ok()
            .and_then(|d| crate::serve::template::load(std::path::Path::new(&d)))
        {
            let msgs = vec![serde_json::json!({"role": "user", "content": prompts[0]})];
            let render: Vec<f64> = (0..20)
                .map(|_| {
                    let t0 = Instant::now();
                    std::hint::black_box(t.render(&msgs).unwrap());
                    t0.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            println!("  L={len:>5} chat_template_render_ms={:.3}", median(render));
        }
    }

    // Per-token detokenize over real generations, and the SSE frame the handler builds.
    let texts = strings(std::path::Path::new(&var("HOSTBENCH_TEXTS")));
    let (mut detok_ns, mut n_tok) = (0u128, 0usize);
    for text in &texts {
        let ids: Vec<u32> = tok.encode(text).into_iter().take(128).collect();
        let (mut prefix, mut read) = (0usize, 0usize);
        let mut fed = Vec::with_capacity(ids.len());
        let t = Instant::now();
        for &id in &ids {
            fed.push(id);
            std::hint::black_box(incremental_delta(
                &tok,
                &fed,
                &mut prefix,
                &mut read,
                false,
                false,
            ));
        }
        detok_ns += t.elapsed().as_nanos();
        n_tok += ids.len();
    }
    let (model, id) = (
        "gemma-4-26b-a4b-it".to_string(),
        "cmpl-0123456789abcdef".to_string(),
    );
    let frames = 20_000;
    let t = Instant::now();
    for i in 0..frames {
        let frame = CompletionResponse {
            id: id.clone(),
            object: "text_completion",
            created: 1_789_920_673,
            model: model.clone(),
            system_fingerprint: crate::serve::openai::SYSTEM_FINGERPRINT,
            choices: vec![CompletionChoice {
                index: 0,
                text: if i % 2 == 0 {
                    " the".into()
                } else {
                    ".".into()
                },
                logprobs: None,
                finish_reason: None,
                x_plow_finish_reason: None,
            }],
            usage: None,
            token_ids: None,
        };
        let _ = std::hint::black_box(
            axum::response::sse::Event::default().data(crate::serve::stream::chunk_data(&frame)),
        );
    }
    let serde_event_us = t.elapsed().as_secs_f64() * 1e6 / frames as f64;
    // The served path: the stream's fixed head serialized once, one choice per frame.
    let head = crate::serve::stream::FrameHead::new(&id, "text_completion", 1_789_920_673, &model);
    let t = Instant::now();
    for i in 0..frames {
        let choice = CompletionChoice {
            index: 0,
            text: if i % 2 == 0 {
                " the".into()
            } else {
                ".".into()
            },
            logprobs: None,
            finish_reason: None,
            x_plow_finish_reason: None,
        };
        let _ = std::hint::black_box(head.frame(&choice));
    }
    println!(
        "HOSTBENCH per token: detok_us={:.2} ({n_tok} tokens) sse_frame_us={:.2} (serde+Event {:.2})",
        detok_ns as f64 / 1e3 / n_tok.max(1) as f64,
        t.elapsed().as_secs_f64() * 1e6 / frames as f64,
        serde_event_us,
    );

    // Per-tick dispatcher <-> engine handoff around a 2 ms tick body, the mux's own shape.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let tick = Duration::from_millis(2);
    let handoff: Vec<f64> = rt.block_on(async {
        let eng = crate::exec::engine_thread::EngineThread::spawn("hostbench-eng".into());
        let mut v = Vec::new();
        for _ in 0..300 {
            let t = Instant::now();
            let body = eng.run(move || spin(tick)).await.unwrap();
            v.push((t.elapsed() - body).as_secs_f64() * 1e6);
        }
        v
    });
    let inline: Vec<f64> = (0..300)
        .map(|_| {
            let t = Instant::now();
            let body = crate::exec::engine_thread::run_inline(|| spin(tick)).unwrap();
            (t.elapsed() - body).as_secs_f64() * 1e6
        })
        .collect();
    println!(
        "HOSTBENCH per tick: engine_thread_handoff_us={:.1} (p90 {:.1}) inline_us={:.2}",
        median(handoff.clone()),
        p90(handoff),
        median(inline)
    );

    // Engine-thread emit: one try_send per live stream to a parked handler task.
    for streams in [1usize, 16] {
        let (lat_tx, mut lat_rx) = tokio::sync::mpsc::unbounded_channel::<f64>();
        let mut txs = Vec::new();
        for _ in 0..streams {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<(Instant, String)>(33);
            let lat_tx = lat_tx.clone();
            rt.spawn(async move {
                while let Some((sent, text)) = rx.recv().await {
                    std::hint::black_box(text);
                    let _ = lat_tx.send(sent.elapsed().as_secs_f64() * 1e6);
                }
            });
            txs.push(tx);
        }
        drop(lat_tx);
        let send_us: Vec<f64> = std::thread::spawn(move || {
            let mut v = Vec::new();
            for _ in 0..200 {
                spin(tick);
                let t = Instant::now();
                for tx in &txs {
                    tx.try_send((Instant::now(), " the".to_string())).unwrap();
                }
                v.push(t.elapsed().as_secs_f64() * 1e6 / txs.len() as f64);
            }
            v
        })
        .join()
        .unwrap();
        let wake: Vec<f64> = rt.block_on(async {
            let mut v = Vec::new();
            while let Some(x) = lat_rx.recv().await {
                v.push(x);
            }
            v
        });
        println!(
            "HOSTBENCH emit streams={streams}: try_send_us/token={:.2} (p90 {:.2}) handler_wake_us={:.1} (p90 {:.1})",
            median(send_us.clone()),
            p90(send_us),
            median(wake.clone()),
            p90(wake)
        );
    }
}
