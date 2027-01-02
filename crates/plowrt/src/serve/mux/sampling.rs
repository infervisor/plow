use super::*;
use crate::text::sample::Draw;

/// The per-step stochastic draw for one slot, with the request's OpenAI `seed`
/// mixed in.
///
/// EVERY sampling site goes through this. The three that mattered each called
/// a seedless draw helper directly, so `seed` was honoured only on the
/// no-bucket reference path — i.e. only where there is no model to sample from.
pub(super) fn slot_rng01(slot: &Slot) -> f32 {
    crate::serve::seeded_unit_with(&slot.prompt_ids, &slot.out_ids, slot.step, slot.gen.seed)
}

/// The draws for a slot's next token and the one after it, on an engine that queues steps. The second
/// is drawn before the first token is known, so each keys on the history without the token it is fed:
/// a seeded request repeats whether or not its steps were queued ahead.
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn slot_draws_ahead(slot: &mut Slot) -> [Draw; 2] {
    let params = &slot.gen.params;
    if params.is_greedy() {
        return [Draw::GREEDY; 2];
    }
    [0, 1].map(|k| {
        let known = (slot.out_ids.len() + k).saturating_sub(1);
        let (out, step) = (&slot.out_ids[..known], slot.step + k);
        let history = &mut slot.draw_history;
        Draw::new(
            params,
            history.unit(&slot.prompt_ids, out, step, slot.gen.seed),
        )
    })
}

/// The draw for the `k`-th token of a device multi-step quantum. Tokens produced inside the
/// quantum are not on the host yet, so the draw keys on the quantum-start history and the step.
#[cfg(feature = "cuda")]
pub(super) fn slot_rng01_at(slot: &Slot, k: usize) -> f32 {
    crate::serve::seeded_unit_with(
        &slot.prompt_ids,
        &slot.out_ids,
        slot.step + k,
        slot.gen.seed,
    )
}

/// Device-sampling eligibility for a slot (plan stage 4). `Some(spec)` when the
/// row is `temperature>0` and needs no host logits — the device sampler handles
/// temperature/top_k/top_p/min_p and, when `pen` ([`GpuEngine::dev_penalty`]) on a non-CFG
/// row, the repetition penalty; the other penalties and the logit bias keep the host path (see
/// [`SamplingParams::needs_host_logits`]). `rng01` is the same per-step seeded
/// draw the host uses, so a fixed seed stays reproducible. Greedy rows return
/// `None` (the device argmax already equals `ARGMAX_FIN`).
#[cfg(feature = "cuda")]
pub(super) fn dev_sample_spec(slot: &Slot, pen: bool) -> Option<crate::exec::gpu::DevSample> {
    let p = &slot.gen.params;
    let dev_pen = pen && slot.cfg.is_none();
    if p.is_greedy()
        || p.needs_host_logits_except_repetition()
        || (p.repetition_penalty != 1.0 && !dev_pen)
    {
        return None;
    }
    Some(crate::exec::gpu::DevSample {
        temp: p.temperature,
        top_k: p.top_k as i32,
        top_p: p.top_p,
        min_p: p.min_p,
        rng01: slot_rng01(slot),
        penalty: p.repetition_penalty,
    })
}

/// The spec a token-batch row is drawn with on the device: a stochastic, non-CFG row that needs
/// no host logits. `None` keeps the argmax and the host path.
#[cfg(feature = "cuda")]
pub(super) fn dev_row_spec(slot: &Slot, pen: bool) -> Option<crate::exec::gpu::DevSample> {
    if slot.speech.as_ref().is_some_and(|s| s.depth.is_some()) {
        return None;
    }
    slot.cfg
        .is_none()
        .then(|| dev_sample_spec(slot, pen))
        .flatten()
}

/// Whether `slot` draws on the device with its repetition penalty, over the engine's history of
/// its tokens.
#[cfg(feature = "cuda")]
pub(super) fn dev_pen_row(slot: &Slot) -> bool {
    dev_row_spec(slot, true).is_some_and(|s| s.penalty != 1.0)
}

/// Before a device draw: reseed the device penalty history of a penalized slot unless it counts
/// exactly the slot's emitted tokens (a new slot, a host-sampled step, a discarded suffix).
#[cfg(feature = "cuda")]
pub(super) fn gpu_pen_sync_slot(
    e: &mut crate::exec::gpu::GpuEngine,
    i: usize,
    slot: &mut Slot,
) -> Result<()> {
    if e.dev_penalty() && dev_pen_row(slot) && slot.dev_pen_counted != slot.out_ids.len() {
        e.pen_seed_history(i, &slot.out_ids)?;
        slot.dev_pen_counted = slot.out_ids.len();
    }
    Ok(())
}

#[cfg(feature = "cuda")]
pub(super) fn gpu_pen_sync(
    e: &mut crate::exec::gpu::GpuEngine,
    slots: &mut [Option<Slot>],
    rows: impl IntoIterator<Item = usize>,
) -> Result<()> {
    for i in rows {
        if let Some(slot) = slots.get_mut(i).and_then(Option::as_mut) {
            gpu_pen_sync_slot(e, i, slot)?;
        }
    }
    Ok(())
}

/// After a device draw of `steps` tokens per row: `plow_count` added them to the history.
#[cfg(feature = "cuda")]
pub(super) fn gpu_pen_counted(
    e: &crate::exec::gpu::GpuEngine,
    slots: &mut [Option<Slot>],
    rows: impl IntoIterator<Item = usize>,
    steps: usize,
) {
    if !e.dev_penalty() {
        return;
    }
    for i in rows {
        if let Some(slot) = slots
            .get_mut(i)
            .and_then(Option::as_mut)
            .filter(|s| dev_pen_row(s))
        {
            slot.dev_pen_counted = slot.dev_pen_counted.saturating_add(steps);
        }
    }
}

/// Unmodified greedy requests keep the device argmax. Sampling adjustments
/// download logits row `row` and use the host sampler.
#[cfg(feature = "cuda")]
pub(super) fn gpu_finish_token(
    e: &mut crate::exec::gpu::GpuEngine,
    row: usize,
    slot: &mut Slot,
    argmax_tok: u32,
) -> Result<u32> {
    if slot
        .speech
        .as_ref()
        .and_then(|s| s.depth.as_ref())
        .is_some()
    {
        return Ok(argmax_tok);
    }
    if let Some(run) = slot.cfg.as_mut() {
        e.logits_row(row + 1, &mut run.uncond)?;
        e.logits_row(row, &mut run.cond)?;
        return Ok(cfg_draw(slot));
    }
    if !gpu_argmax_eligible(&slot.gen.params) {
        // Filled for this step by `gpu_batch_logprobs`.
        if slot.lp.is_some() && greedy_stats_k(&slot.gen.params).is_some() {
            return Ok(argmax_tok);
        }
        if let Some(lp) = greedy_device_logprobs(e, row, &slot.gen.params, argmax_tok)? {
            slot.lp = Some(Box::new(lp));
            return Ok(argmax_tok);
        }
        let mut logits = e.take_logits_buf();
        logits.clear();
        e.logits_row(row, &mut logits)?;
        let p = &slot.gen.params;
        let stats = p
            .logprobs
            .map(|r| crate::text::logprobs::RowStats::of(&logits, r));
        let adjusted = sampling_adjusted(p);
        // Greedy logprobs rows keep the device argmax (same bf16 row, same lowest-id tie-break).
        // `early_exit_rank`: at a trace line end, close when the marker ranks high enough. This
        // runs on a plain host-fed step only, so the choice is the sampled token, not a replacement.
        let close_now = slot
            .gen
            .think
            .as_ref()
            .and_then(|t| t.probe_close())
            .filter(|&(c, r)| {
                let at = logits[c as usize];
                (logits.iter().filter(|&&x| x > at).count() as u32) < r
            });
        let tok = if let Some((close, _)) = close_now {
            close
        } else if p.is_greedy() && !adjusted {
            argmax_tok
        } else {
            thread_local! {
                static RAW_SCRATCH: std::cell::RefCell<Vec<f32>> =
                    const { std::cell::RefCell::new(Vec::new()) };
            }
            let save_raw = stats.is_some() && adjusted;
            RAW_SCRATCH.with_borrow_mut(|raw| {
                if save_raw {
                    raw.clear();
                    raw.extend_from_slice(&logits);
                }
                guide_mask(slot, e.stop_ids(), &mut logits);
                crate::text::sample::apply_penalties(&mut logits, &slot.out_ids, &slot.gen.params);
                let tok =
                    crate::text::sample::sample(&logits, &slot.gen.params, None, slot_rng01(slot));
                if save_raw {
                    std::mem::swap(&mut logits, raw);
                }
                tok
            })
        };
        if let Some(stats) = stats {
            slot.lp = Some(Box::new(stats.finish(logits[tok as usize])));
        }
        e.return_logits_buf(logits);
        return Ok(tok);
    }
    Ok(argmax_tok)
}

/// The served token for a single-sequence engine (AMD, CPU, CUDA rank group) whose step returned `token` (the
/// device argmax). Only rows that asked for logprobs or host sampling pay the vocab read. When
/// the engine exposes every sampled row (`host_sampling`), a non-greedy or penalised request is
/// drawn by the same host sampler the CUDA path uses; otherwise the argmax is served.
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn seq_host_token(
    e: &dyn crate::serve::engine::SeqEngine,
    i: usize,
    slot: &mut Option<Slot>,
    token: u32,
) -> u32 {
    let Some(s) = slot.as_mut() else {
        return token;
    };
    if !seq_needs_host_row(e, &s.gen.params) {
        return token;
    }
    let adjusted = sampling_adjusted(&s.gen.params);
    let sample = (!s.gen.params.is_greedy() || adjusted) && e.host_sampling();
    let logprobs_k = s.gen.params.logprobs;
    thread_local! {
        static LOGITS_SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    LOGITS_SCRATCH.with_borrow_mut(|(logits, raw)| {
        logits.clear();
        if !e.logits_row(i, logits) || (token as usize) >= logits.len() {
            if sample {
                tracing::warn!(
                    slot = i,
                    "host sampling: no logits row for this token; serving the device argmax"
                );
            }
            return token;
        }
        let stats = logprobs_k.map(|r| crate::text::logprobs::RowStats::of(logits, r));
        let tok = if sample {
            let save_raw = stats.is_some() && adjusted;
            if save_raw {
                raw.clear();
                raw.extend_from_slice(logits);
            }
            let rng = slot_rng01(s);
            guide_mask(s, e.stop_ids(), logits);
            crate::text::sample::apply_penalties(logits, &s.out_ids, &s.gen.params);
            let tok = crate::text::sample::sample(logits, &s.gen.params, None, rng);
            if save_raw {
                std::mem::swap(logits, raw);
            }
            tok
        } else {
            token
        };
        if let Some(stats) = stats {
            s.lp = Some(Box::new(stats.finish(logits[tok as usize])));
        }
        tok
    })
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn sampling_adjusted(p: &crate::text::sample::SamplingParams) -> bool {
    p.repetition_penalty != 1.0
        || p.presence_penalty != 0.0
        || p.frequency_penalty != 0.0
        || !p.logit_bias.is_empty()
        || p.guided
}

/// `response_format`'s grammar over a host-sampled row; `stop`: the engine's stop ids.
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn guide_mask(slot: &Slot, stop: &[u32], logits: &mut [f32]) {
    #[cfg(feature = "hf-tokenizer")]
    if let Some(Err(e)) = slot.gen.guide.as_deref().map(|g| g.mask(logits, stop)) {
        // Not reachable with a working grammar; the handler's final check reports the output.
        tracing::warn!(error = %e, "constrained decoding: no mask for this step");
    }
    #[cfg(not(feature = "hf-tokenizer"))]
    let _ = (slot, stop, logits);
}

/// Whether a seq-engine row's token needs its logits row on the host: logprobs, or a
/// non-greedy / penalised request on an engine that samples on the host.
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn seq_needs_host_row(
    e: &dyn crate::serve::engine::SeqEngine,
    p: &crate::text::sample::SamplingParams,
) -> bool {
    p.logprobs.is_some() || ((!p.is_greedy() || sampling_adjusted(p)) && e.host_sampling())
}

/// The top-k a greedy, unadjusted logprobs row asks the device stats kernel for; `None` when the
/// row needs the host path.
#[cfg(feature = "cuda")]
pub(super) fn greedy_stats_k(p: &crate::text::sample::SamplingParams) -> Option<u32> {
    let req = p.logprobs?;
    (p.is_greedy() && !sampling_adjusted(p))
        .then(|| u32::from(req.top.min(crate::text::logprobs::MAX_TOP_LOGPROBS)))
}

/// Logprobs from device statistics `out` (`plow_logprob_stats` layout) for `k` alternatives.
#[cfg(feature = "cuda")]
pub(super) fn stats_logprobs(
    out: &[f32],
    k: usize,
    raw_logits: bool,
) -> crate::text::logprobs::TokenLogprobs {
    let top = (0..k)
        .map(|i| (out[3 + i].to_bits(), out[3 + k + i]))
        .filter(|&(t, _)| t != u32::MAX)
        .collect();
    crate::text::logprobs::RowStats::from_parts(out[0], raw_logits, top).finish(out[1])
}

/// Every greedy logprobs row of a step through one `plow_logprob_stats_rows` launch and one
/// readback, instead of a launch and a synchronous read per row. `rows` = (logits row, slot,
/// token). Fills `slot.lp` for the rows it serves; the rest (an inexact top-k, an object without
/// the batched kernel) keep [`gpu_finish_token`]'s per-row path.
#[cfg(feature = "cuda")]
pub(super) fn gpu_batch_logprobs(
    e: &mut crate::exec::gpu::GpuEngine,
    rows: impl Iterator<Item = (usize, usize, u32)>,
    slots: &mut [Option<Slot>],
) -> Result<()> {
    let mut reqs: smallvec::SmallVec<[(u32, u32, u32); 32]> = Default::default();
    let mut owners: smallvec::SmallVec<[usize; 32]> = Default::default();
    for (row, i, tok) in rows {
        let Some(slot) = slots[i].as_ref().filter(|s| s.cfg.is_none()) else {
            continue;
        };
        if let Some(k) = greedy_stats_k(&slot.gen.params) {
            reqs.push((row as u32, tok, k));
            owners.push(i);
        }
    }
    if reqs.is_empty() {
        return Ok(());
    }
    let mut out = Vec::with_capacity(reqs.len());
    if !e.logprob_stats_rows(&reqs, &mut out)? {
        return Ok(());
    }
    for ((&i, &(_, _, k)), stats) in owners.iter().zip(&reqs).zip(&out) {
        if stats[2] != 0.0 {
            continue;
        }
        let slot = slots[i].as_mut().expect("checked Some");
        let raw = slot.gen.params.logprobs.is_some_and(|r| r.raw_logits);
        slot.lp = Some(Box::new(stats_logprobs(stats, k as usize, raw)));
    }
    Ok(())
}

/// A greedy, unadjusted logprobs row: its statistics come from `plow_logprob_stats` on device
/// (43 floats back instead of the 512 KiB row). `None` when the row needs the host path, the
/// sampler object has no stats kernel, or its top-k is flagged inexact.
#[cfg(feature = "cuda")]
pub(super) fn greedy_device_logprobs(
    e: &mut crate::exec::gpu::GpuEngine,
    row: usize,
    p: &crate::text::sample::SamplingParams,
    tok: u32,
) -> Result<Option<crate::text::logprobs::TokenLogprobs>> {
    let (Some(req), Some(k)) = (p.logprobs, greedy_stats_k(p)) else {
        return Ok(None);
    };
    let mut out = [0f32; crate::exec::gpu::LOGPROB_STATS_MAX];
    if !e.logprob_stats(row, tok, k, &mut out)? || out[2] != 0.0 {
        return Ok(None);
    }
    Ok(Some(stats_logprobs(&out, k as usize, req.raw_logits)))
}

/// Sample compact backbone outputs through the packet's physical-slot depth interface.
#[cfg(feature = "cuda")]
pub(super) fn gpu_compact_depth_frames(
    e: &mut crate::exec::gpu::GpuEngine,
    slots: &mut [Option<Slot>],
    completed: &mut [(usize, u32)],
) -> Result<()> {
    type Bufs = (
        Vec<u32>,
        Vec<(usize, DepthJob)>,
        Vec<crate::exec::gpu::FishRow>,
        Vec<u32>,
    );
    thread_local! {
        static BUFS: std::cell::RefCell<Bufs> = const {
            std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new()))
        };
    }
    BUFS.with_borrow_mut(|(owners, rows, fish, codes)| {
        owners.clear();
        owners.extend(completed.iter().map(|c| c.0 as u32));
        rows.clear();
        fish.clear();
        for (k, &(i, _)) in completed.iter().enumerate() {
            let Some(s) = slots[i].as_mut() else { continue };
            let Some(job) = s.speech.as_ref().and_then(|sp| sp.depth) else {
                continue;
            };
            if s.step == 0 {
                e.fish_reset_slot(i)?;
                if let Some(plan) = job.maya2 {
                    e.maya2_bind(
                        i,
                        plan,
                        s.speech.as_ref().and_then(|sp| sp.maya2_memory.as_ref()),
                    )?;
                }
                if let Some((epoch, keys)) = s.slot_prefix_keys.take() {
                    e.keep_slot_prefix(i, epoch, keys);
                }
            }
            rows.push((k, job));
            fish.push(job.row(i, i as u32, s.step, None));
        }
        if fish.is_empty() {
            return Ok(());
        }
        codes.clear();
        let retain = rows.iter().any(|&(k, _)| {
            slots[completed[k].0]
                .as_ref()
                .and_then(|s| s.speech.as_ref())
                .is_some_and(|s| s.device_frames)
        });
        let retained = if retain {
            e.fish_depth_step_retained(fish, Some(owners), codes)?
        } else {
            e.fish_depth_step_compact(fish, owners, codes)?;
            None
        };
        let n = codes.len() / rows.len();
        for (r, &(k, job)) in rows.iter().enumerate() {
            let (token, mut frame) = job.token(&codes[r * n..(r + 1) * n]);
            completed[k].1 = token;
            if let Some(slot) = slots[completed[k].0].as_mut() {
                if slot.speech.as_ref().is_some_and(|s| s.device_frames) {
                    attach_device_frame(&mut frame, retained.as_ref(), completed[k].0)?;
                }
                slot.frame = frame;
            }
        }
        Ok(())
    })
}

#[cfg(feature = "cuda")]
pub(super) fn attach_device_frame(
    frame: &mut Option<SpeechFrame>,
    retained: Option<&crate::exec::packet_runtime::PacketBuffer>,
    slot: usize,
) -> crate::Result<()> {
    if let (Some(frame), Some(buffer)) = (frame, retained) {
        let bytes = frame.len() * 4;
        let SpeechFrame::Codes { device, .. } = frame else {
            return Err(crate::RuntimeError::Rejected(
                "cannot attach code storage to completed PCM".into(),
            ));
        };
        *device = Some(buffer.slice(slot * bytes..(slot + 1) * bytes)?);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
pub(super) fn gpu_depth_frames(
    e: &mut crate::exec::gpu::GpuEngine,
    feeds: &[(usize, u32)],
    slots: &mut [Option<Slot>],
    toks: &mut [u32],
) -> crate::Result<()> {
    type Bufs = (
        Vec<(usize, DepthJob)>,
        Vec<crate::exec::gpu::FishRow>,
        Vec<u32>,
    );
    thread_local! {
        static BUFS: std::cell::RefCell<Bufs> = const {
            std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new()))
        };
    }
    BUFS.with_borrow_mut(|(rows, fish, codes)| {
        rows.clear();
        rows.extend(feeds.iter().enumerate().filter_map(|(k, &(i, _))| {
            let s = slots[i].as_ref()?;
            Some((k, s.speech.as_ref()?.depth?))
        }));
        if rows.is_empty() {
            return Ok(());
        }
        fish.clear();
        fish.extend(rows.iter().map(|&(k, job)| {
            let i = feeds[k].0;
            let uncond = job.cfg_scale.map(|_| i as u32 + 1);
            job.row(i, i as u32, slots[i].as_ref().map_or(0, |s| s.step), uncond)
        }));
        codes.clear();
        let t = crate::obs::host::on().then(Instant::now);
        let retain = rows.iter().any(|&(k, _)| {
            slots[feeds[k].0]
                .as_ref()
                .and_then(|s| s.speech.as_ref())
                .is_some_and(|s| s.device_frames)
        });
        let retained = if retain {
            e.fish_depth_step_retained(fish, None, codes)?
        } else {
            e.fish_depth_step(fish, codes)?;
            None
        };
        if let Some(t) = t {
            let width = fish
                .iter()
                .map(|r| r.slot + 1 + usize::from(r.cfg.is_some()))
                .max();
            crate::obs::host::depth_step(t.elapsed(), fish.len(), width.unwrap_or(0));
        }
        let n = codes.len() / rows.len();
        for (r, &(k, job)) in rows.iter().enumerate() {
            let (tok, mut frame) = job.token(&codes[r * n..(r + 1) * n]);
            toks[k] = tok;
            if let Some(slot) = slots[feeds[k].0].as_mut() {
                if slot.speech.as_ref().is_some_and(|s| s.device_frames) {
                    attach_device_frame(&mut frame, retained.as_ref(), feeds[k].0)?;
                }
                slot.frame = frame;
            }
        }
        Ok(())
    })
}

/// Draw every fed CFG owner's token from ONE download of the step's logits rows (instead of two
/// synchronous row reads per pair) into its `toks` entry. Returns whether any was drawn.
#[cfg(feature = "cuda")]
pub(super) fn gpu_cfg_draws(
    e: &mut crate::exec::gpu::GpuEngine,
    feeds: &[(usize, u32)],
    slots: &mut [Option<Slot>],
    toks: &mut [u32],
) -> Result<bool> {
    if !feeds
        .iter()
        .any(|&(i, _)| slots[i].as_ref().is_some_and(host_cfg))
    {
        return Ok(false);
    }
    thread_local! {
        static RAW: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let vocab = e.vocab();
    let rows = decode_feed_extent(feeds).unwrap_or(0);
    RAW.with_borrow_mut(|raw| {
        raw.resize(rows * vocab * 2, 0);
        e.read_tensor_range("act.logits", 0, raw)?;
        let raw: &[u8] = raw;
        let row = |r: usize| &raw[r * vocab * 2..(r + 1) * vocab * 2];
        // The owners' draws are independent (each reads its own rows, writes its own slot) and
        // ~40 us each at vocab 8194, serial they were 2.4 ms of GPU-idle time per step at 64
        // pairs: spread them over the rayon pool.
        let mut at = vec![usize::MAX; slots.len()];
        for (k, &(i, _)) in feeds.iter().enumerate() {
            at[i] = k;
        }
        let mut owners: Vec<(usize, &mut Slot)> = slots
            .iter_mut()
            .enumerate()
            .filter_map(|(i, s)| {
                let s = s.as_mut().filter(|s| host_cfg(s) && at[i] != usize::MAX)?;
                Some((i, s))
            })
            .collect();
        use rayon::prelude::*;
        let drawn: Vec<(usize, u32)> = owners
            .par_iter_mut()
            .map(|(i, slot)| (at[*i], cfg_draw_bf16(slot, row(*i), row(*i + 1))))
            .collect();
        for (k, tok) in drawn {
            toks[k] = tok;
        }
        Ok(true)
    })
}

/// A CFG owner whose draws are the generic sampler's (not a depth-stage pair's).
#[cfg(feature = "cuda")]
pub(super) fn host_cfg(s: &Slot) -> bool {
    s.cfg.is_some()
        && !s
            .speech
            .as_ref()
            .and_then(|sp| sp.depth)
            .is_some_and(|d| d.cfg_scale.is_some())
}

/// A CFG owner's next token from its (cond, uncond) rows of the step's bf16 logits.
#[cfg(feature = "cuda")]
pub(super) fn cfg_draw_bf16(slot: &mut Slot, cond: &[u8], uncond: &[u8]) -> u32 {
    let (Some(run), Some(cfg)) = (
        slot.cfg.as_mut(),
        slot.speech.as_ref().and_then(|s| s.cfg.as_ref()),
    ) else {
        unreachable!("cfg_draw on a CFG owner")
    };
    let u = run.rng.as_mut().map(|r| r.unit());
    let history = cfg.history.iter().chain(&slot.out_ids).copied();
    crate::text::sample::sample_cfg_bf16(&cfg.params, cond, uncond, history, u, &mut run.scratch)
}

/// A CFG owner's next token from its stashed (cond, uncond) logits.
#[cfg(feature = "cuda")]
pub(super) fn cfg_draw(slot: &mut Slot) -> u32 {
    let (Some(run), Some(cfg)) = (
        slot.cfg.as_mut(),
        slot.speech.as_ref().and_then(|s| s.cfg.as_ref()),
    ) else {
        unreachable!("cfg_draw on a CFG owner")
    };
    let u = run.rng.as_mut().map(|r| r.unit());
    let history = cfg.history.iter().chain(&slot.out_ids).copied();
    crate::text::sample::sample_cfg(
        &cfg.params,
        &run.cond,
        &run.uncond,
        history,
        u,
        &mut run.scratch,
    )
}

#[cfg(feature = "cuda")]
pub(super) fn gpu_argmax_eligible(params: &crate::text::sample::SamplingParams) -> bool {
    params.is_greedy() && !params.needs_host_logits()
}

/// §HOSTT: close a timed decode engine call and open its emit loop (`tokens` = the tick's count
/// so far).
pub(super) fn host_engine_call(
    t_call: Option<Instant>,
    rows: usize,
    tokens: usize,
) -> Option<(Instant, usize)> {
    let t = t_call?;
    crate::obs::host::engine_call(t.elapsed().as_nanos() as u64, rows);
    Some((Instant::now(), tokens))
}

pub(super) fn host_emit_done(t_emit: Option<(Instant, usize)>, tokens: usize) {
    if let Some((t, before)) = t_emit {
        crate::obs::host::emit(t.elapsed().as_nanos() as u64, tokens - before);
    }
}

#[cfg(feature = "cuda")]
pub(super) fn gpu_emit_slot_token(
    slot_opt: &mut Option<Slot>,
    arena: &Option<SharedKvState>,
    bundle: &ModelBundle,
    token: u32,
    tokens_this_tick: &mut usize,
    stop: &[u32],
) -> bool {
    handle_produced_token(
        slot_opt,
        arena,
        bundle,
        token,
        1,
        tokens_this_tick,
        Some(stop),
    )
}

#[cfg(feature = "cuda")]
pub(super) fn gpu_finish_and_emit_token(
    e: &mut crate::exec::gpu::GpuEngine,
    row: usize,
    slot_idx: usize,
    slot_opt: &mut Option<Slot>,
    arena: &Option<SharedKvState>,
    bundle: &ModelBundle,
    raw_token: u32,
    skip_host_sample: bool,
    tokens_this_tick: &mut usize,
    stop: &[u32],
    tick_fault: &mut Option<crate::DeviceErrorInfo>,
    disconnected: &mut [bool],
) {
    let Some(slot) = slot_opt.as_mut() else {
        return;
    };
    let finished = if skip_host_sample {
        Ok(raw_token)
    } else {
        gpu_finish_token(e, row, slot, raw_token)
    };
    match finished {
        Ok(token) => {
            tracing::debug!(token, slot = slot_idx, step = slot.step, "gpu: token");
            disconnected[slot_idx] |=
                gpu_emit_slot_token(slot_opt, arena, bundle, token, tokens_this_tick, stop);
        }
        Err(err) => {
            tracing::warn!(
                slot = slot_idx,
                error = %err,
                error_code = ?err.device_code(),
                fatal = err.is_fatal(),
                model = bundle.network(),
                "gpu: sample failed"
            );
            note_fault(tick_fault, &err);
            fail_slot(slot_opt, arena, err);
        }
    }
}

/// Greedy rows whose token is the verify argmax (logprobs are read from each emitted token's
/// verify row); penalties and logit bias reshape the logits and decode plainly.
#[cfg(feature = "cuda")]
pub(super) fn gpu_spec_draftable(p: &crate::text::sample::SamplingParams) -> bool {
    p.is_greedy() && !sampling_adjusted(p)
}

/// Rows that draft: greedy ones, and with `PLOW_SPEC_SAMPLED` every row without logprobs.
#[cfg(feature = "cuda")]
pub(super) fn gpu_spec_drafts(p: &crate::text::sample::SamplingParams) -> bool {
    // A guided row's mask is for its next token only; it rides a verify undrafted.
    gpu_spec_draftable(p)
        || (crate::config::RuntimeConfig::get().nv.spec_sampled
            && p.logprobs.is_none()
            && !p.guided)
}

/// How a drafting row's verify rows choose tokens: plain decode's own sampler and draws for the
/// row (device `plow_sample` where plain decode samples on the device, else the host sampler
/// with the penalties over the row's history and the span's drafts).
#[cfg(feature = "cuda")]
pub(super) fn gpu_spec_draw(
    e: &crate::exec::gpu::GpuEngine,
    s: &Slot,
) -> crate::exec::gpu::spec::SpecDraw {
    use crate::exec::gpu::spec::SpecDraw;
    if gpu_spec_draftable(&s.gen.params) {
        return SpecDraw::Argmax;
    }
    match dev_sample_spec(s, false).filter(|_| e.dev_sample_enabled()) {
        Some(d) => SpecDraw::Device(d),
        None => SpecDraw::Host,
    }
}

/// Plain decode's draws for the verify rows of sampled spans (span `i` = `rows[i]`).
#[cfg(feature = "cuda")]
pub(super) struct SlotSpecSampler<'a> {
    slots: &'a [Option<Slot>],
    rows: &'a [crate::exec::gpu::SpecRow],
    prior: Vec<u32>,
    /// The engine's stop ids, for a guided row's mask.
    stop: &'a [u32],
    /// The last host span's draws, so its rows hash the history once.
    host_draws: Option<(usize, [f32; crate::orch::speculative::SPEC_KMAX + 1])>,
}

#[cfg(feature = "cuda")]
impl SlotSpecSampler<'_> {
    fn slot(&self, i: usize) -> &Slot {
        self.slots[self.rows[i].slot].as_ref().expect("fed slot")
    }
}

#[cfg(feature = "cuda")]
impl crate::exec::gpu::spec::SpecSampler for SlotSpecSampler<'_> {
    fn draws(&mut self, i: usize, tokens: &[u32], out: &mut [f32]) {
        let s = self.slot(i);
        crate::serve::seeded_units_ext(
            &s.prompt_ids,
            &s.out_ids,
            &tokens[1..],
            s.step,
            s.gen.seed,
            out,
        );
    }

    fn host(&mut self, i: usize, tokens: &[u32], j: usize, logits: &mut [f32]) -> u32 {
        let u = match self.host_draws {
            Some((at, u)) if at == i => u,
            _ => {
                let mut u = [0f32; crate::orch::speculative::SPEC_KMAX + 1];
                self.draws(i, tokens, &mut u[..tokens.len()]);
                self.host_draws = Some((i, u));
                u
            }
        };
        let s = self.slots[self.rows[i].slot].as_ref().expect("fed slot");
        if j == 0 {
            guide_mask(s, self.stop, logits);
        }
        crate::orch::speculative::host_row_sample(
            logits,
            &s.gen.params,
            &s.out_ids,
            &tokens[1..=j],
            u[j],
            &mut self.prior,
        )
    }
}

/// Per fed row, the most drafts a speculative tick may give it (0 = it rides the verify as a
/// plain row, sampled on the host when it needs to be). `Err` names the first row that cannot
/// ride a verify at all (CFG pairs, speech rows, seeded sampled rows); such rows get cap 0.
/// `ready` = the drafter holds the row's hidden.
#[cfg(feature = "cuda")]
pub(super) fn gpu_spec_caps(
    e: &crate::exec::gpu::GpuEngine,
    feeds: &[(usize, u32)],
    slots: &[Option<Slot>],
    kmax: u32,
    ready: bool,
    caps: &mut smallvec::SmallVec<[u32; 16]>,
) -> std::result::Result<(), crate::obs::serving::SpecSkip> {
    use crate::obs::serving::SpecSkip;
    caps.clear();
    let mut blocker = None;
    for &(i, _) in feeds {
        // A seeded sampled row is reproducible only at plain decode's rung: riding a verify (even
        // undrafted) changes its logits' numerics, so its ticks stay plain.
        let blocked = match slots[i].as_ref() {
            None => Some(SpecSkip::CfgRow),
            Some(s) if s.cfg.is_some() => Some(SpecSkip::CfgRow),
            Some(s) if s.plain_decode() => Some(SpecSkip::PlainRow),
            Some(s) if s.gen.seed.is_some() && !gpu_spec_draftable(&s.gen.params) => {
                Some(SpecSkip::SeededSampledRow)
            }
            Some(_) => None,
        };
        let Some(s) = slots[i].as_ref().filter(|_| blocked.is_none()) else {
            blocker = blocker.or(blocked);
            caps.push(0);
            continue;
        };
        let room = e.max_ctx().saturating_sub(e.slot_pos(i) + 1);
        // A forcing row drafts its forced ids (`spec_forced_end`); they need no drafter state.
        if let Some(f) = s.forced_drafts().filter(|_| gpu_spec_drafts(&s.gen.params)) {
            let left = s.gen.max_tokens.max(1).saturating_sub(s.step + 1);
            caps.push((kmax as usize).min(f.len()).min(left).min(room) as u32);
            continue;
        }
        let left = s
            .gen
            .max_tokens
            .max(1)
            .saturating_sub(s.step)
            .min(s.chain_left())
            .saturating_sub(1);
        let cap = if gpu_spec_drafts(&s.gen.params) && (!ready || e.spec_draft_ready(i)) {
            let kmax = if gpu_spec_draftable(&s.gen.params) {
                kmax
            } else {
                kmax.min(crate::config::RuntimeConfig::get().nv.spec_sampled_kmax)
            };
            (kmax as usize).min(left).min(room) as u32
        } else {
            0
        };
        caps.push(cap);
    }
    blocker.map_or(Ok(()), Err)
}

/// Whether a decode tick over `feeds` may speculate at all (before the policy weighs it); `caps`
/// gets [`gpu_spec_caps`] as if every drafter state were ready.
#[cfg(feature = "cuda")]
pub(super) fn gpu_spec_gate(
    e: &crate::exec::gpu::GpuEngine,
    feeds: &[(usize, u32)],
    slots: &[Option<Slot>],
    limits: &crate::exec::gpu::SpecLimits,
    caps: &mut smallvec::SmallVec<[u32; 16]>,
) -> std::result::Result<(), crate::obs::serving::SpecSkip> {
    use crate::obs::serving::SpecSkip;
    gpu_spec_caps(e, feeds, slots, limits.kmax, false, caps)?;
    if feeds.len() >= limits.max_rows {
        return Err(SpecSkip::RowsOverLimit);
    }
    if caps.iter().all(|&c| c == 0) {
        return Err(SpecSkip::NoGreedyRows);
    }
    Ok(())
}

/// The tick's speculation plan for a tick [`gpu_spec_gate`] opened, or `None` for a plain tick:
/// the measured plan does not beat the plain step. Planned as if every greedy row's drafter
/// state were ready; [`gpu_spec_tick`] drafts only the rows whose is.
#[cfg(feature = "cuda")]
pub(super) fn gpu_spec_plan(
    e: &crate::exec::gpu::GpuEngine,
    feeds: &[(usize, u32)],
    slots: &[Option<Slot>],
    host: &mut crate::exec::host::HostExecutor,
    limits: &crate::exec::gpu::SpecLimits,
) -> Option<crate::sched::spec::Plan> {
    let mut caps = smallvec::SmallVec::new();
    gpu_spec_caps(e, feeds, slots, limits.kmax, false, &mut caps).ok()?;
    gpu_spec_policy(e, host, limits).plan(&caps)
}

/// The engine's speculation policy, built at the first pure decode tick so it measures plain
/// steps from then on.
#[cfg(feature = "cuda")]
pub(super) fn gpu_spec_policy<'h>(
    e: &crate::exec::gpu::GpuEngine,
    host: &'h mut crate::exec::host::HostExecutor,
    limits: &crate::exec::gpu::SpecLimits,
) -> &'h mut crate::sched::spec::SpecPolicy {
    host.spec.get_or_insert_with(|| {
        let widths: Vec<usize> = e
            .effective_decode_rungs()
            .iter()
            .map(|&w| w as usize)
            .collect();
        crate::sched::spec::SpecPolicy::new(
            &widths,
            limits.max_rows,
            limits.kmax,
            &limits.draft_rows,
        )
    })
}

/// One speculative decode tick over `feeds` (no prefill this tick, decode pipeline drained):
/// draft, verify, commit, then stream each row's tokens through the same funnel plain decode
/// uses. Drafting rows emit their accepted drafts plus the verify row's token (argmax, or the
/// plain-decode sample with `PLOW_SPEC_SAMPLED`); other rows take their one token from the
/// verify row's logits like a plain step. `false` leaves the tick to the
/// plain path (speculation does not pay, or the engine refused before touching any slot).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_spec_tick(
    e: &mut crate::exec::gpu::GpuEngine,
    plan: crate::sched::spec::Plan,
    feeds: &[(usize, u32)],
    slots: &mut [Option<Slot>],
    host: &mut crate::exec::host::HostExecutor,
    metrics: &Metrics,
    arena: &Option<SharedKvState>,
    bundle: &ModelBundle,
    stop: &[u32],
    tokens_this_tick: &mut usize,
    tick_fault: &mut Option<crate::DeviceErrorInfo>,
    disconnected: &mut [bool],
) -> bool {
    use crate::exec::gpu::{SpecRow, SpecTick};
    use crate::obs::serving::SpecSkip;
    let Some(limits) = e.spec_serving() else {
        return false;
    };
    let mut caps = smallvec::SmallVec::new();
    if let Err(why) = gpu_spec_caps(e, feeds, slots, limits.kmax, true, &mut caps) {
        metrics.serving.spec.skip(why);
        return false;
    }
    let mut ks = Vec::with_capacity(feeds.len());
    crate::sched::spec::SpecPolicy::depths(&caps, plan, &mut ks);
    // `None`: the row rides the verify as a plain step finished on the host.
    let draws: Vec<Option<crate::exec::gpu::spec::SpecDraw>> = feeds
        .iter()
        .map(|&(i, _)| {
            let s = slots[i].as_ref().expect("fed slot");
            gpu_spec_drafts(&s.gen.params).then(|| gpu_spec_draw(e, s))
        })
        .collect();
    let mut fixed = Vec::new();
    let rows: Vec<SpecRow> = feeds
        .iter()
        .zip(&ks)
        .zip(&draws)
        .map(|((&(slot, token), &k), d)| {
            let forced = slots[slot]
                .as_ref()
                .and_then(Slot::forced_drafts)
                .filter(|f| k > 0 && d.is_some() && f.len() >= k as usize);
            if let Some(f) = forced {
                fixed.extend_from_slice(&f[..k as usize]);
            }
            SpecRow {
                slot,
                token,
                k,
                draw: d.unwrap_or(crate::exec::gpu::spec::SpecDraw::Argmax),
                fixed: forced.is_some(),
            }
        })
        .collect();
    let mut out = SpecTick::default();
    let mut sampler = SlotSpecSampler {
        slots,
        rows: &rows,
        prior: Vec::new(),
        stop,
        host_draws: None,
    };
    if let Err(err) = e.spec_tick(&rows, &fixed, stop, Some(&mut sampler), &mut out) {
        // A refusal that committed nothing leaves every slot as it was: the plain path serves the tick.
        if matches!(err, crate::RuntimeError::Rejected(_)) && out.committed == 0 {
            tracing::warn!(error = %err, "spec tick refused; plain step");
            metrics.serving.spec.skip(SpecSkip::Refused);
            return false;
        }
        tracing::warn!(
            error = %err,
            error_code = ?err.device_code(),
            fatal = err.is_fatal(),
            fed = feeds.len(),
            model = bundle.network(),
            "gpu: speculative decode failed"
        );
        note_fault(tick_fault, &err);
        fail_feeds(slots, feeds, arena, &err);
        metrics.serving.spec.skip(SpecSkip::Refused);
        return true;
    }
    if out.draft_rows > 0 {
        metrics.serving.spec.ticks.fetch_add(1, Ordering::Relaxed);
    } else {
        metrics.serving.spec.skip(SpecSkip::NotReady);
    }
    if let Some(p) = host.spec.as_mut() {
        p.observe_step(out.rows, out.verify_ms);
        if out.draft_rows > 0 {
            p.observe_draft(out.draft_rows, out.draft_k, out.draft_ms);
        }
    }
    for (((r, &row0), v), draw) in rows.iter().zip(&out.row0).zip(&out.verdicts).zip(&draws) {
        let i = r.slot;
        let Some(logprobs) = slots[i].as_ref().map(|s| s.gen.params.logprobs.is_some()) else {
            continue;
        };
        if r.k > 0 {
            metrics.serving.spec.record(r.k, u32::from(v.n_acc));
            if let Some(p) = host.spec.as_mut() {
                p.observe_verdict(r.k, u32::from(v.n_acc));
            }
        }
        if draw.is_none() {
            gpu_finish_and_emit_token(
                e,
                row0 as usize,
                i,
                &mut slots[i],
                arena,
                bundle,
                v.tokens[0],
                false,
                tokens_this_tick,
                stop,
                tick_fault,
                disconnected,
            );
            continue;
        }
        // Emitted token `j` is verify row `row0 + j`'s argmax or plain-decode sample.
        for (j, &token) in v.tokens[..usize::from(v.n_emit)].iter().enumerate() {
            if slots[i].is_none() {
                break;
            }
            tracing::debug!(token, slot = i, "gpu: token (speculative)");
            if logprobs {
                gpu_finish_and_emit_token(
                    e,
                    row0 as usize + j,
                    i,
                    &mut slots[i],
                    arena,
                    bundle,
                    token,
                    false,
                    tokens_this_tick,
                    stop,
                    tick_fault,
                    disconnected,
                );
            } else {
                disconnected[i] |= gpu_emit_slot_token(
                    &mut slots[i],
                    arena,
                    bundle,
                    token,
                    tokens_this_tick,
                    stop,
                );
            }
        }
    }
    true
}

/// `PLOW_SPEC_RIDE`: per decode feed riding a prefill launch, its pending token plus drafts that
/// fit `slack` padded rows, when it may draft and its tokens come from the device (argmax or
/// `plow_sample`); empty when it rides plainly.
#[cfg(feature = "cuda")]
pub(super) fn gpu_spec_riders(
    e: &mut crate::exec::gpu::GpuEngine,
    feeds: &[(usize, u32)],
    slots: &[Option<Slot>],
    slack: usize,
    out: &mut Vec<smallvec::SmallVec<[u32; 8]>>,
) {
    out.clear();
    let ride_k = crate::config::RuntimeConfig::get().nv.spec_ride;
    if ride_k == 0 {
        return;
    }
    let Some(limits) = e.spec_serving() else {
        return;
    };
    let mut caps = smallvec::SmallVec::new();
    if gpu_spec_caps(e, feeds, slots, limits.kmax, true, &mut caps).is_err() {
        return;
    }
    let dev = e.dev_sample_enabled();
    for (&(i, _), cap) in feeds.iter().zip(caps.iter_mut()) {
        // Riders draft with the device drafter; a forcing row's drafts must be its forced ids.
        if slots[i]
            .as_ref()
            .is_some_and(|s| s.forced_drafts().is_some())
        {
            *cap = 0;
            continue;
        }
        let device = slots[i].as_ref().is_some_and(|s| {
            s.gen.params.logprobs.is_none()
                && (gpu_spec_draftable(&s.gen.params) || (dev && dev_row_spec(s, false).is_some()))
        });
        if !device {
            *cap = 0;
        }
    }
    // One draft launch: at most its widest program's rows draft.
    let widest = limits.draft_rows.last().copied().unwrap_or(0);
    for cap in caps.iter_mut().filter(|c| **c > 0).skip(widest) {
        *cap = 0;
    }
    // Depths within `slack` rows: every drafting row one deeper per round while rows remain.
    let mut depth: smallvec::SmallVec<[u32; 16]> = smallvec::smallvec![0; caps.len()];
    let mut left = slack;
    for d in 1..=ride_k.min(limits.kmax) {
        if left == 0 {
            break;
        }
        for (x, &c) in depth.iter_mut().zip(&caps) {
            if left > 0 && c >= d {
                *x = d;
                left -= 1;
            }
        }
    }
    let caps = depth;
    // Drafted before the launch: the draft delays the prompts in it.
    let rows: smallvec::SmallVec<[(usize, u32); 16]> = feeds
        .iter()
        .zip(&caps)
        .filter(|(_, &cap)| cap > 0)
        .map(|(&f, _)| f)
        .collect();
    let k = caps.iter().copied().max().unwrap_or(0);
    let (mut drafted, mut drafts) = (Vec::new(), Vec::new());
    if !rows.is_empty() {
        if let Err(err) = e.spec_draft_rows(&rows, k, &mut drafted, &mut drafts) {
            tracing::warn!(error = %err, "gpu: rider draft failed");
            drafted.clear();
        }
    }
    let mut at = 0;
    let mut row = 0;
    for (&(_, token), &cap) in feeds.iter().zip(&caps) {
        let mut tokens = smallvec::SmallVec::new();
        if cap > 0 {
            if drafted.get(row).copied().unwrap_or(false) {
                tokens.push(token);
                tokens.extend_from_slice(&drafts[at..at + cap as usize]);
                at += k as usize;
            }
            row += 1;
        }
        out.push(tokens);
    }
}

/// The device draw of sample row `j` of `slot` in a token batch: plain decode's, and for a verify
/// span (`spans`, per feed) the one plain decode would use at that output position once the
/// span's earlier drafts were emitted.
#[cfg(feature = "cuda")]
pub(super) fn ride_row_spec(
    slots: &[Option<Slot>],
    feeds: &[(usize, u32)],
    spans: &[smallvec::SmallVec<[u32; 8]>],
    pen: bool,
    slot: u32,
    j: u32,
) -> Option<crate::exec::gpu::DevSample> {
    let s = slots.get(slot as usize)?.as_ref()?;
    let span = feeds
        .iter()
        .zip(spans)
        .find(|((i, _), t)| *i == slot as usize && t.len() > 1)
        .map(|(_, t)| t);
    // The device penalty history lacks a span's drafts: penalised span rows draw on the host.
    let mut spec = dev_row_spec(s, pen && span.is_none())?;
    if let Some(t) = span {
        let mut u = [0f32; crate::orch::speculative::SPEC_KMAX + 1];
        let n = (j as usize + 1).min(t.len());
        crate::serve::seeded_units_ext(
            &s.prompt_ids,
            &s.out_ids,
            &t[1..],
            s.step,
            s.gen.seed,
            &mut u[..n],
        );
        spec.rng01 = u[n - 1];
    }
    Some(spec)
}

/// Stream the tokens of the verify spans token batches committed since the last call.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_emit_ride_verdicts(
    e: &mut crate::exec::gpu::GpuEngine,
    slots: &mut [Option<Slot>],
    host: &mut crate::exec::host::HostExecutor,
    metrics: &Metrics,
    arena: &Option<SharedKvState>,
    bundle: &ModelBundle,
    stop: &[u32],
    tokens_this_tick: &mut usize,
    disconnected: &mut [bool],
) {
    let mut verdicts = std::mem::take(&mut host.ride_verdicts);
    e.take_token_batch_verdicts(&mut verdicts);
    for &(i, k, ref v) in &verdicts {
        if e.slot_generation(i) != Some(v.req_gen) {
            continue;
        }
        metrics.serving.spec.record(k, u32::from(v.n_acc));
        if let Some(p) = host.spec.as_mut() {
            p.observe_verdict(k, u32::from(v.n_acc));
        }
        for &token in &v.tokens[..usize::from(v.n_emit)] {
            if slots[i].is_none() {
                break;
            }
            disconnected[i] |=
                gpu_emit_slot_token(&mut slots[i], arena, bundle, token, tokens_this_tick, stop);
        }
    }
    host.ride_verdicts = verdicts;
}

/// Incremental detokenize over a bounded window (TGI scheme): decode only
/// `out_ids[*prefix..]` — O(window) per token instead of O(total) — and emit
/// the bytes past the `*prefix..*read` span's decode. The window advances only
/// when new visible bytes appear; a trailing replacement char (partial UTF-8
/// sequence mid-multibyte-token) holds the delta back until the sequence
/// completes, unless `last`: the stream ends here and nothing will complete it.
/// Free-standing so tests can drive it without a mux.
pub(super) fn incremental_delta(
    tok: &dyn crate::text::tokenizer::Tokenize,
    out_ids: &[u32],
    prefix: &mut usize,
    read: &mut usize,
    last: bool,
    keep_special: bool,
) -> String {
    let len = out_ids.len();
    // Tier 1 fast path: single-token standalone UTF-8 text with no pending multi-byte sequence.
    if len > 0 && *read == len - 1 {
        let token = out_ids[len - 1];
        if let Some(text) = tok.fast_token_text(token, keep_special) {
            if !text.is_empty() && (last || !text.ends_with('\u{FFFD}')) {
                *prefix = *read;
                *read = len;
                return text.to_string();
            }
        }
    }
    // Tier 2: windowed detokenize for multi-byte sequences, byte fallbacks, or partial UTF-8.
    const MAX_DETOKENIZE_WINDOW: usize = 16;
    let safe_start = len
        .saturating_sub(MAX_DETOKENIZE_WINDOW)
        .max((*prefix).min(len));
    let effective_read = (*read).clamp(safe_start, len);
    thread_local! {
        static TEXT: std::cell::RefCell<(String, String)> = const { std::cell::RefCell::new((String::new(), String::new())) };
    }
    TEXT.with_borrow_mut(|(prefix_text, new_text)| {
        prefix_text.clear();
        new_text.clear();
        tok.decode_append(
            &out_ids[safe_start..effective_read],
            keep_special,
            prefix_text,
        );
        tok.decode_append(&out_ids[safe_start..], keep_special, new_text);
        match new_text.get(prefix_text.len()..) {
            Some(d) if !d.is_empty() && (last || !new_text.ends_with('\u{FFFD}')) => {
                let d = d.to_string();
                *prefix = effective_read;
                *read = len;
                d
            }
            _ => String::new(),
        }
    })
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn set_cached(slot: &mut Slot, rows: usize) {
    crate::obs::tick::trace_hit(rows.saturating_sub(slot.cached_tokens));
    slot.cached_tokens = rows;
}

/// Common per-slot bookkeeping for a produced token: append to `out_ids`,
/// stream the incremental delta, and close/free the slot on stop conditions.
/// Shared by the batched, fallback, and GPU paths so error/exit semantics
/// stay identical. `stop_ids` overrides the reference path's newline-byte
/// heuristic with the model's real eos set (GPU path).
pub(super) fn handle_produced_token(
    slot_opt: &mut Option<Slot>,
    arena: &Option<SharedKvState>,
    bundle: &ModelBundle,
    token: u32,
    exec: usize,
    tokens_this_tick: &mut usize,
    stop_ids: Option<&[u32]>,
) -> bool {
    // A finished slot parked on its consumer only drains; a token past its end is not output.
    let Some(slot) = slot_opt.as_mut().filter(|s| s.held_finish.is_none()) else {
        return false;
    };
    if let Some(telemetry) = slot.telemetry.as_mut() {
        telemetry.token(slot.cached_tokens);
    }
    crate::obs::tick::trace_token(slot.arrived, slot.step == 0);
    let mut token = token;
    let mut reply_capped = false;
    if let Some(t) = slot.gen.think.as_mut() {
        let text = t
            .needs_channel_text()
            .then(|| bundle.tokenizer().decode_keep_special(&[token]));
        let c = t.commit(token, text.as_deref().unwrap_or(""));
        if c.replaced {
            // Sampled for the replaced id: neither its logprobs nor the device penalty
            // history's count describe the output any more.
            slot.lp = None;
            slot.dev_pen_counted = usize::MAX;
        }
        token = c.token;
        reply_capped = c.capped;
    }
    #[cfg(feature = "hf-tokenizer")]
    if let Some(g) = slot.gen.guide.as_mut() {
        if let Err(e) = g.advance(token, stop_ids.unwrap_or(&[])) {
            // Not reachable through the mask; the handler's final check reports the output.
            tracing::warn!(error = %e, token, "constrained decoding: token outside the grammar");
            slot.gen.guide = None;
        }
    }
    slot.out_ids.push(token);
    slot.executed += exec;
    slot.step += 1;
    if let Some(seat) = slot.session.as_mut() {
        seat.on_token(token, slot.cached_tokens);
    }
    *tokens_this_tick += 1;

    // Token sends leave one channel entry for Done/Err. Backpressure ends
    // this request explicitly without blocking another model's submission thread.
    // Stop conditions: the model's eos set when known (GPU path), else the
    // reference path's newline-byte heuristic; and max_tokens.
    //
    // COMPUTED BEFORE THE SEND, because a stop token's TEXT is framing and must not
    // reach the caller. It used to be computed after, which was invisible while every
    // stop id rendered as the empty string — `skip_special_tokens` drops a token flagged
    // `special`. Kimi-K3's turn ends at `<|close|>`, which its own
    // `added_tokens_decoder` flags `"special": false`, so it renders literally and the
    // answer came back as `The capital of France is Paris.<|close|>`.
    // `min_tokens` holds EVERY stop condition off, not just the eos set: a
    // request that asks for at least N tokens and is cut short by a `stop`
    // string at token 3 has had the parameter ignored just as surely.
    let below_min = slot.out_ids.len() < slot.gen.min_tokens;
    let stop_token = !slot.gen.ignore_eos
        && !below_min
        && (slot.gen.stop_token_ids.contains(&token)
            || match stop_ids {
                Some(ids) => ids.contains(&token),
                None => token % 256 == u32::from(b'\n'),
            });
    let stop_max = slot.step >= slot.gen.max_tokens.max(1) || reply_capped;
    // A stop token's own text stays out of the decode; the stream's last token flushes bytes held
    // for a UTF-8 continuation that will now never come.
    let delta = if slot.raw_tokens {
        String::new()
    } else {
        let n = slot.out_ids.len() - usize::from(stop_token);
        incremental_delta(
            bundle.tokenizer().as_ref(),
            &slot.out_ids[..n],
            &mut slot.prefix_offset,
            &mut slot.read_offset,
            stop_token || stop_max,
            slot.gen.keep_special_tokens,
        )
    };
    if let Some(t) = slot.gen.think.as_mut() {
        t.arm(&slot.out_ids, slot.read_offset < slot.out_ids.len());
        // Steering rides the next sample's `logit_bias`; a biased step samples on the host.
        if t.steering() {
            t.next_bias(&mut slot.gen.params.logit_bias);
        }
    }

    // OPENAI `stop` STRINGS. The request field was not parsed at all before, so
    // a client that relied on `stop` to end a step — every LangChain ReAct or
    // structured-output chain does — got an over-generated answer it then
    // mis-parsed. Matched on the streamed TEXT, not on ids, because a stop
    // sequence need not be a token and can straddle a token boundary.
    //
    // `ignore_eos` suppresses this too: a benchmark that asks for exactly
    // `--random-output-len` tokens must not be cut short by an accidental match.
    // Stop-string bookkeeping over the run of generated-but-unemitted bytes. Extracted so it
    // can be driven token by token in a test: both bugs it has carried lived in the SEQUENCING
    // of hold, release and cut, not in either helper, and nothing exercised that.
    // `reply_stop_blank_line`: a blank line after the reply began ends the request there.
    let mut delta = delta;
    let stop_blank = !stop_token
        && !below_min
        && slot
            .gen
            .think
            .as_mut()
            .and_then(|t| t.blank_line(&delta))
            .map(|cut| delta.truncate(cut))
            .is_some();
    let (delta, stop_string) = if !slot.gen.ignore_eos && !below_min && !slot.gen.stop.is_empty() {
        apply_stop_strings(
            &mut slot.stop_tail,
            &mut slot.stop_pending,
            delta,
            &slot.gen.stop,
        )
    } else {
        (delta, false)
    };
    // Held bytes are text once the request ends without a stop-string match; dropping them
    // truncated the answer.
    let delta = if (stop_token || stop_max || stop_blank)
        && !stop_string
        && !slot.stop_pending.is_empty()
    {
        let mut d = delta;
        d.push_str(&std::mem::take(&mut slot.stop_pending));
        d
    } else {
        delta
    };
    // A stop token's chunk carries only bytes released by the end of the stream.
    if !stop_token || !delta.is_empty() {
        let (id, lp, frame) = if stop_token {
            (crate::serve::stream::TEXT_ONLY, None, None)
        } else {
            (token, slot.lp.take(), slot.frame.take())
        };
        if send_or_hold(slot, (id, delta, lp, frame)) {
            if let Some(taken) = slot_opt.take() {
                release_kv(arena, taken.kv);
            }
            return true;
        }
    }
    if slot.step == 1 && crate::obs::host::on() {
        crate::obs::host::first_token(slot.prompt_ids.len(), slot.arrived.elapsed());
    }
    if stop_token || stop_max || stop_string || stop_blank {
        let ended = stop_token || stop_string || stop_blank;
        let reason = if reply_capped && !ended {
            FinishReason::ReplyCap
        } else if stop_max && !ended {
            FinishReason::Length
        } else {
            FinishReason::Stop
        };
        if slot.parked_at.is_some() {
            slot.held_finish = Some(reason);
            return false;
        }
        if let Some(telemetry) = slot.telemetry.as_mut() {
            telemetry.finish(reason, slot.executed);
        }
        let disconnected = slot
            .respond
            .try_send(StreamChunk::Done {
                executed: slot.executed,
                reason,
                usage: crate::serve::stream::TokenUsage {
                    prompt_tokens: slot.prompt_ids.len(),
                    cached_tokens: slot.cached_tokens,
                    completion_tokens: slot.out_ids.len(),
                    think: slot
                        .gen
                        .think
                        .as_deref()
                        .map(crate::serve::think::ThinkCtl::report),
                },
            })
            .is_err();
        if let Some(taken) = slot_opt.take() {
            release_kv(arena, taken.kv);
        }
        return disconnected;
    }
    false
}

/// Send one token chunk, or hold it and park the slot while the consumer is behind or earlier
/// chunks still wait; one channel entry stays free for the terminal. True when the consumer is
/// gone.
pub(super) fn send_or_hold(slot: &mut Slot, (id, text, logprobs, frame): HeldToken) -> bool {
    if slot.parked_at.is_none() && slot.respond.capacity() > 1 {
        return slot
            .respond
            .try_send(StreamChunk::Token {
                id,
                text,
                logprobs,
                frame,
            })
            .is_err();
    }
    slot.held.push((id, text, logprobs, frame));
    slot.parked_at.get_or_insert_with(Instant::now);
    false
}

/// Drain a parked slot into its consumer's free capacity (one entry stays reserved for
/// the terminal). Returns true when the slot was freed: finished, disconnected, or parked past
/// [`PARK_TIMEOUT`].
pub(super) fn flush_parked(slot_opt: &mut Option<Slot>, arena: &Option<SharedKvState>) -> bool {
    let Some(slot) = slot_opt.as_mut() else {
        return false;
    };
    let Some(since) = slot.parked_at else {
        return false;
    };
    if slot.respond.is_closed() {
        if let Some(taken) = slot_opt.take() {
            release_kv(arena, taken.kv);
        }
        return true;
    }
    let room = slot
        .respond
        .capacity()
        .saturating_sub(1)
        .min(slot.held.len());
    for (id, text, logprobs, frame) in slot.held.drain(..room) {
        let _ = slot.respond.try_send(StreamChunk::Token {
            id,
            text,
            logprobs,
            frame,
        });
    }
    // PARK_TIMEOUT bounds a consumer that stopped reading, not one that reads slowly.
    if room > 0 && !slot.held.is_empty() {
        slot.parked_at = Some(Instant::now());
        return false;
    }
    if slot.held.is_empty() {
        let Some(reason) = slot.held_finish.take() else {
            slot.parked_at = None;
            return false;
        };
        if let Some(telemetry) = slot.telemetry.as_mut() {
            telemetry.finish(reason, slot.executed);
        }
        let _ = slot.respond.try_send(StreamChunk::Done {
            executed: slot.executed,
            reason,
            usage: crate::serve::stream::TokenUsage {
                prompt_tokens: slot.prompt_ids.len(),
                cached_tokens: slot.cached_tokens,
                completion_tokens: slot.out_ids.len(),
                think: slot
                    .gen
                    .think
                    .as_deref()
                    .map(crate::serve::think::ThinkCtl::report),
            },
        });
    } else if since.elapsed() > PARK_TIMEOUT {
        let _ = slot
            .respond
            .try_send(StreamChunk::Err(crate::RuntimeError::Rejected(
                "response consumer is too slow".into(),
            )));
    } else {
        return false;
    }
    if let Some(taken) = slot_opt.take() {
        release_kv(arena, taken.kv);
    }
    true
}

/// One token's worth of stop-string bookkeeping.
///
/// `pending` is the run of bytes GENERATED BUT NOT YET EMITTED: whatever an earlier token
/// withheld because it could still begin a stop string. This token's `delta` goes on the END of
/// that run, and every decision is taken over the whole run, in stream order. Returns the text
/// to emit and whether a stop string ended generation.
///
/// ONE FUNCTION, because two ordering bugs lived in the seam between the steps:
///
///   * holding and releasing used to be separate blocks in that order, so a token that withheld
///     a tail met the release block in the SAME call and got those bytes prepended back in
///     front of what remained — stop "three" against "Count: " withheld the final "t" and
///     emitted "tCoun";
///   * and the cut was an index into THIS token's delta while it was applied to the run, which
///     is a different string.
///
/// The cut is computed against the run directly. `earliest_stop_cut` clamps a match that STARTS
/// before the run to 0, which is the right answer and the subtle half: those bytes are the
/// beginning of the stop string itself, so the run is dropped rather than emitted. Adding the
/// carried length back to that 0 re-emitted them — stop "France is" over " France is" returned
/// " France" instead of " ".
pub(super) fn apply_stop_strings(
    tail: &mut String,
    pending: &mut String,
    delta: String,
    stops: &[String],
) -> (String, bool) {
    let carried = std::mem::take(pending);
    let carried_len = carried.len();
    let mut run = if carried.is_empty() {
        delta
    } else {
        let mut run = carried;
        run.push_str(&delta);
        run
    };
    if run.is_empty() {
        return (run, false);
    }
    let keep = stops
        .iter()
        .map(|s| s.len())
        .max()
        .unwrap_or(0)
        .saturating_sub(1);
    // Only this token's own bytes are new to the match window; the carried ones entered it when
    // they first arrived.
    tail.push_str(&run[carried_len..]);
    // The run is a suffix of the tail (the tail keeps at least `keep` bytes and a hold never
    // exceeds `keep`), so this maps a tail offset onto a run offset.
    let run_start = tail.len().saturating_sub(run.len());
    if let Some(cut) = earliest_stop_cut(tail, run_start, run.len(), stops) {
        let cut = (0..=cut)
            .rev()
            .find(|&c| run.is_char_boundary(c))
            .unwrap_or(0);
        run.truncate(cut);
        return (run, true);
    }
    if tail.len() > keep {
        let cut = tail.len() - keep;
        let cut = (0..=cut)
            .rev()
            .find(|&c| tail.is_char_boundary(c))
            .unwrap_or(0);
        tail.drain(..cut);
    }
    // WITHHOLD A TRAILING STOP PREFIX. Matching alone is not enough: the tail of the run may be
    // the start of a stop string whose remainder has not been generated yet, and sent bytes
    // cannot be recalled.
    let held = stop_prefix_held(tail, stops, run.len());
    if held > 0 {
        let keep_to = (0..=run.len() - held)
            .rev()
            .find(|&c| run.is_char_boundary(c))
            .unwrap_or(0);
        *pending = run[keep_to..].to_string();
        run.truncate(keep_to);
    }
    (run, false)
}

/// Byte offset within THIS delta at which output must stop, or `None` for no match.
///
/// `stop` is a SET, not a priority order: the cut is the earliest match in the text, over every
/// pattern. Scanning in list order and breaking on the first pattern that matched anywhere
/// returned text past an earlier stop — with `["BB", "A"]` over "xxAyyBB", "xxAyy" instead of
/// "xx". `base` is the accumulated tail's length before this delta was appended.
pub(super) fn earliest_stop_cut(
    tail: &str,
    base: usize,
    delta_len: usize,
    stops: &[String],
) -> Option<usize> {
    stops
        .iter()
        .filter_map(|pat| tail.find(pat.as_str()))
        .map(|i| i.saturating_sub(base).min(delta_len))
        .min()
}

/// Trailing bytes of this delta that must be withheld because they are a proper prefix of some
/// stop string whose remainder may still be generated.
///
/// Matching alone is not enough. Sent bytes cannot be recalled, so with stop "STOP" the deltas
/// "abcST" then "OPdef" match correctly on the second while the first has already emitted the
/// stop string's own prefix. Returns the longest such suffix, capped at this delta's length —
/// a prefix reaching back into earlier deltas was already sent and is not recoverable here.
pub(super) fn stop_prefix_held(tail: &str, stops: &[String], delta_len: usize) -> usize {
    stops
        .iter()
        .filter_map(|pat| {
            (1..pat.len())
                .rev()
                .find(|&n| pat.is_char_boundary(n) && tail.ends_with(&pat[..n]))
        })
        .max()
        .unwrap_or(0)
        .min(delta_len)
}
