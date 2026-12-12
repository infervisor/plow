use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

use super::{
    audio_lm::{AudioChunking, AudioLmPrompt},
    frontend::PacketLogMelFrontend,
    LoadedPacketTranscriber, PackedDecoder, Transcriber, Transcript,
};
use crate::{
    asset::Checkpoint,
    device::pjrt::{Buf, ElemTy, PjrtDevice},
    exec::tpu::{ArgKind, TpuPrograms},
    text::tokenizer::{load_tokenizer, Tokenize},
    Result, RuntimeError,
};
use plow_asset::tpu_object::{AsrConditioning, TpuAsrPipeline};

fn invalid(s: impl Into<String>) -> RuntimeError {
    RuntimeError::Rejected(s.into())
}

enum Prompt {
    Inline(AudioLmPrompt),
    Cross {
        frontend: PacketLogMelFrontend,
        prefix: Vec<u32>,
        languages: BTreeMap<String, u32>,
        automatic: u32,
        tokenizer: Arc<dyn Tokenize>,
        eos: u32,
        max_tokens: usize,
        keys: usize,
    },
}

struct ParallelDecode {
    widths: Vec<u32>,
    programs: BTreeMap<usize, usize>,
    banks: Vec<Vec<(usize, usize)>>,
}

type GreedyTokens = smallvec::SmallVec<[u32; 4]>;

struct Generation {
    token: u32,
    pos: usize,
    audio_rows: usize,
    audio_rows_buf: Option<Buf>,
    audio: Option<Buf>,
    language: Option<String>,
    limit: usize,
    generated: Vec<u32>,
    pending: GreedyTokens,
}

impl Generation {
    fn accept_step(&mut self, mut tokens: GreedyTokens) {
        self.pos += tokens.len();
        tokens.reverse();
        self.token = tokens.pop().unwrap();
        self.pending = tokens;
    }
}

struct Engine {
    set: TpuPrograms,
    encoders: BTreeMap<usize, usize>,
    enc_frames: usize,
    chunking: AudioChunking,
    ctx: usize,
    steps: BTreeMap<usize, usize>,
    prefill_kv: BTreeMap<usize, usize>,
    initial: Option<(usize, usize)>,
    prompt: Prompt,
    parallel: Option<ParallelDecode>,
    scalar_greedy: Option<(usize, usize)>,
    active: Vec<Generation>,
    zero_i32: Buf,
    packed_audio_rows: Option<(usize, Buf)>,
    mel_scratch: Vec<u16>,
}

pub(super) fn load(objects: &Path, checkpoint: &Path) -> Result<LoadedPacketTranscriber> {
    let path = objects.join("asr.json");
    let spec: TpuAsrPipeline =
        serde_json::from_slice(&std::fs::read(&path).map_err(|source| RuntimeError::Io {
            path: path.clone(),
            source,
        })?)
        .map_err(|source| RuntimeError::Json { path, source })?;
    let lib = crate::config::RuntimeConfig::get()
        .tpu_lib
        .as_deref()
        .ok_or_else(|| invalid("TPU speech needs --tpu-lib"))?;
    let ckpt = Checkpoint::open(checkpoint)?;
    let set = TpuPrograms::load(PjrtDevice::open(Path::new(lib))?, 0, objects, &ckpt)?;
    let encoder = set
        .program(&spec.encoder)
        .ok_or_else(|| invalid("missing acoustic encoder"))?;
    spec.validate_decoder_programs(|name| set.program(name).map(|id| set.signature(id).rows))
        .map_err(invalid)?;
    let tokens_input = |sig: &plow_asset::tpu_object::ObjectSig| {
        sig.args.iter().any(|a| {
            a.kind == ArgKind::Step
                && a.name == "in.tokens"
                && a.dtype == "s32"
                && a.shape == [sig.rows as i64]
        })
    };
    let mut ctx = None;
    let mut steps = BTreeMap::new();
    for (rows, name) in &spec.decoder {
        let id = set
            .program(name)
            .ok_or_else(|| invalid(format!("missing ASR decoder program {name}")))?;
        let sig = set.signature(id);
        if sig.rows != *rows || sig.results.last().map(String::as_str) != Some("out.tokens") {
            return Err(invalid(format!(
                "incompatible ASR decoder signature {name}"
            )));
        }
        if sig.ctx < sig.rows || sig.rows == 0 || ctx.replace(sig.ctx).is_some_and(|c| c != sig.ctx)
        {
            return Err(invalid("incompatible ASR decoder capacities"));
        }
        steps.insert(sig.rows, id);
        if !tokens_input(sig) {
            return Err(invalid(
                "ASR decoder needs a token-id input; re-emit the object set",
            ));
        }
    }
    if !steps.contains_key(&1) {
        return Err(invalid("ASR needs a single-token decoder step"));
    }
    let scalar_greedy = spec
        .scalar_greedy
        .as_ref()
        .map(|greedy| {
            let id = set
                .program(&greedy.program)
                .ok_or_else(|| invalid("missing greedy decoder"))?;
            let chunk = set.signature(id);
            let base = set.signature(steps[&1]);
            if chunk.ctx != base.ctx
                || chunk.slots != 1
                || chunk.args != base.args
                || greedy.steps > chunk.ctx
                || chunk.results.len() != base.results.len()
                || chunk.results.last().map(String::as_str) != Some("out.greedy_tokens")
                || chunk
                    .results
                    .iter()
                    .rev()
                    .skip(1)
                    .ne(base.results.iter().rev().skip(1))
            {
                return Err(invalid("incompatible multi-token greedy decoder"));
            }
            Ok((greedy.steps, id))
        })
        .transpose()?;
    let mut prefill_kv = BTreeMap::new();
    for (&rows, name) in &spec.prefill_kv {
        let id = set
            .program(name)
            .ok_or_else(|| invalid("missing KV prefill program"))?;
        let sig = set.signature(id);
        let normal = steps
            .get(&rows)
            .ok_or_else(|| invalid("KV prefill has no token rung"))?;
        let full = set.signature(*normal);
        if sig.rows != rows
            || sig.ctx != full.ctx
            || sig.results != full.results[..full.results.len() - 1]
            || !tokens_input(sig)
        {
            return Err(invalid("incompatible KV prefill signature"));
        }
        prefill_kv.insert(rows, id);
    }
    let initial = spec
        .initial
        .as_ref()
        .map(|name| {
            let id = set
                .program(name)
                .ok_or_else(|| invalid("missing initial decoder program"))?;
            let sig = set.signature(id);
            if sig.rows == 0
                || Some(sig.ctx) != ctx
                || sig.rows > sig.ctx
                || sig.results != set.signature(steps[&1]).results
                || !tokens_input(sig)
            {
                return Err(invalid("incompatible initial decoder signature"));
            }
            Ok((sig.rows, id))
        })
        .transpose()?;
    let parallel = spec
        .parallel_decode
        .as_ref()
        .map(|name| {
            let id = set
                .program(name)
                .ok_or_else(|| invalid("missing parallel decoder"))?;
            let sig = set.signature(id);
            let scalar = set.signature(steps[&1]);
            let slots = sig.slots;
            if slots < 2
                || sig.rows != 1
                || sig.ctx != scalar.ctx
                || sig.results.last().map(String::as_str) != Some("out.tokens")
            {
                return Err(invalid("incompatible parallel decode signature"));
            }
            let expected = if matches!(spec.prompt, AsrConditioning::CrossAttention { .. }) {
                &["in.tokens", "in.pos", "in.audio_rows"][..]
            } else {
                &["in.tokens", "in.pos"][..]
            };
            let shape = [slots as i64];
            if !sig
                .args
                .iter()
                .filter(|a| a.kind == ArgKind::Step)
                .map(|a| (a.name.as_str(), a.dtype.as_str(), a.shape.as_slice()))
                .eq(expected.iter().map(|&name| (name, "s32", &shape[..])))
            {
                return Err(invalid("invalid parallel decoder inputs"));
            }
            let states: Vec<_> = scalar
                .args
                .iter()
                .filter(|a| a.kind == ArgKind::State)
                .collect();
            if sig.args.iter().filter(|a| a.kind == ArgKind::State).count()
                != slots
                    .checked_mul(states.len())
                    .ok_or_else(|| invalid("invalid parallel state count"))?
            {
                return Err(invalid("invalid parallel decoder states"));
            }
            let mut banks = Vec::new();
            for slot in 0..slots {
                let mut bank = Vec::new();
                for a in &states {
                    let dst = format!("slot.{slot}.{}", a.name);
                    if !sig.args.iter().any(|b| {
                        b.kind == ArgKind::State
                            && b.name == dst
                            && b.shape == a.shape
                            && b.dtype == a.dtype
                    }) {
                        return Err(invalid("incompatible parallel decoder state"));
                    }
                    bank.push((set.state_id(&a.name).unwrap(), set.state_id(&dst).unwrap()));
                }
                banks.push(bank);
            }
            let mut programs = BTreeMap::from([(slots, id)]);
            for (&width, name) in &spec.parallel_rungs {
                let rung = set
                    .program(name)
                    .ok_or_else(|| invalid("missing parallel rung"))?;
                let narrow = set.signature(rung);
                if !(2..slots).contains(&width)
                    || narrow.slots != width
                    || narrow.rows != 1
                    || narrow.ctx != sig.ctx
                    || narrow.results.last() != sig.results.last()
                {
                    return Err(invalid("invalid parallel rung dimensions"));
                }
                let kinds = |kind| narrow.args.iter().filter(move |a| a.kind == kind);
                let dims = [width as i64];
                if !kinds(ArgKind::Step)
                    .map(|a| (a.name.as_str(), a.dtype.as_str(), a.shape.as_slice()))
                    .eq(expected.iter().map(|&n| (n, "s32", dims.as_slice())))
                {
                    return Err(invalid("invalid parallel rung inputs"));
                }
                let expected_states: std::collections::HashSet<_> = banks[..width]
                    .iter()
                    .flatten()
                    .map(|&(_, dst)| dst)
                    .collect();
                let actual: std::collections::HashSet<_> = kinds(ArgKind::State)
                    .filter_map(|a| set.state_id(&a.name))
                    .collect();
                if actual != expected_states
                    || kinds(ArgKind::State).count() != expected_states.len()
                {
                    return Err(invalid("parallel rung uses different KV banks"));
                }
                programs.insert(width, rung);
            }
            let widths = std::iter::once(1)
                .chain(programs.keys().map(|n| *n as u32))
                .collect();
            Ok(ParallelDecode {
                programs,
                widths,
                banks,
            })
        })
        .transpose()?;
    let signature = set.signature(encoder);
    let mel = signature
        .args
        .iter()
        .find(|a| a.name == "in.mel")
        .ok_or_else(|| invalid("missing encoder mel input"))?;
    if signature.results != ["out.hidden"]
        || spec.frames == 0
        || mel.shape.len() != 2
        || mel.dtype != "bf16"
        || mel.shape[0] != spec.frames as i64
        || mel.shape[1] <= 0
        || spec.frontend.get("audio.frontend.bins") != Some(&(mel.shape[1] as u64))
    {
        return Err(invalid("inconsistent encoder capacity"));
    }
    let mut encoders = BTreeMap::from([(spec.frames, encoder)]);
    for (&cap, name) in &spec.encoder_rungs {
        let id = set
            .program(name)
            .ok_or_else(|| invalid(format!("missing encoder {name}")))?;
        let sig = set.signature(id);
        if cap == 0
            || cap >= spec.frames
            || sig.rows != signature.rows
            || sig.results != signature.results
            || !sig.args.iter().any(|a| {
                a.name == "in.mel" && a.dtype == "bf16" && a.shape == [cap as i64, mel.shape[1]]
            })
        {
            return Err(invalid(format!("incompatible encoder capacity {name}")));
        }
        encoders.insert(cap, id);
    }
    let frontend = PacketLogMelFrontend::from_parameters(
        |k| spec.frontend.get(k).copied(),
        bytemuck::cast_slice(&spec.filterbank),
    )?;
    let chunking = AudioChunking::from_pipeline(|k| spec.frontend.get(k).copied())?;
    if chunking.rows(spec.frames) != signature.rows {
        return Err(invalid("encoder rows disagree with frontend subsampling"));
    }
    let prompt = match spec.prompt {
        AsrConditioning::AudioTokens { pipeline } => {
            let width = pipeline.parameters.get("hidden").copied().unwrap_or(0);
            for &id in steps.values().chain(prefill_kv.values()) {
                if !set.signature(id).args.iter().any(|a| {
                    a.name == "in.audio"
                        && a.dtype == "bf16"
                        && a.shape == [signature.rows as i64, width as i64]
                }) {
                    return Err(invalid("encoder/decoder acoustic window mismatch"));
                }
            }
            Prompt::Inline(AudioLmPrompt::for_objects(
                &pipeline, frontend, chunking, checkpoint,
            )?)
        }
        AsrConditioning::CrossAttention {
            projection,
            prefix,
            languages,
            automatic,
            eos,
            max_tokens,
        } => {
            let keys = set
                .program(&projection)
                .ok_or_else(|| invalid("missing cross-attention projection"))?;
            if set.signature(keys).rows != signature.rows {
                return Err(invalid(
                    "cross-attention memory length differs from encoder rows",
                ));
            }
            let tokenizer = load_tokenizer(checkpoint);
            if tokenizer.is_byte_fallback() {
                return Err(invalid("ASR needs a real tokenizer"));
            }
            Prompt::Cross {
                frontend,
                prefix,
                languages,
                automatic,
                eos,
                max_tokens,
                tokenizer,
                keys,
            }
        }
    };
    let zero_i32 = set
        .device()
        .buffer_from_host(0, ElemTy::S32, &[], &0i32.to_ne_bytes())?;
    let engine = Engine {
        set,
        encoders,
        enc_frames: spec.frames,
        chunking,
        ctx: ctx.unwrap(),
        steps,
        prefill_kv,
        initial,
        parallel,
        scalar_greedy,
        active: Vec::new(),
        zero_i32,
        packed_audio_rows: None,
        mel_scratch: Vec::new(),
        prompt,
    };
    Ok(LoadedPacketTranscriber {
        pipeline: "audio.transcribe".into(),
        driver: "tpu.asr".into(),
        backend: "tpu",
        engine: Box::new(engine),
    })
}

impl Engine {
    fn int(&self, v: usize) -> Result<Buf> {
        let v = i32::try_from(v).map_err(|_| invalid("ASR position exceeds i32"))?;
        self.set
            .device()
            .buffer_from_host(0, ElemTy::S32, &[], &v.to_ne_bytes())
    }
    fn encode(&mut self, features: &[f32], bins: usize) -> Result<(Buf, usize)> {
        let n = features.len() / bins;
        let (&cap, &encoder) = self
            .encoders
            .range(n..)
            .next()
            .ok_or_else(|| invalid("acoustic window exceeds encoder capacity"))?;
        let total = cap * bins;
        if self.mel_scratch.len() < total {
            self.mel_scratch.resize(total, 0);
        }
        let mel = &mut self.mel_scratch[..total];
        for (dst, &src) in mel.iter_mut().zip(features) {
            let bits = src.to_bits();
            *dst = ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16;
        }
        if features.len() < total {
            mel[features.len()..].fill(0);
        }
        let x = self.set.device().buffer_from_host(
            0,
            ElemTy::Bf16,
            &[cap as i64, bins as i64],
            bytemuck::cast_slice(mel),
        )?;
        let count = self.int(n)?;
        let mut results = self
            .set
            .launch_no_event(encoder, &[("in.mel", &x), ("in.frames", &count)])?;
        Ok((results.remove(0), self.chunking.rows(n)))
    }

    fn step(
        &mut self,
        tokens: &[i32],
        n: usize,
        pos: usize,
        audio_rows: usize,
        audio_rows_buf: Option<&Buf>,
        audio: Option<&Buf>,
        output: &mut [u32],
    ) -> Result<()> {
        let read = !output.is_empty();
        let rows = tokens.len();
        let x = self.set.device().buffer_from_host(
            0,
            ElemTy::S32,
            &[rows as i64],
            bytemuck::cast_slice(tokens),
        )?;
        let initial = self
            .initial
            .filter(|&(r, _)| pos == 0 && n == rows && r == n && read);
        let kv_only = (!read)
            .then(|| self.prefill_kv.get(&rows).copied())
            .flatten();
        let program = if output.len() > 1 {
            self.scalar_greedy.unwrap().1
        } else {
            initial
                .map(|(_, id)| id)
                .or(kv_only)
                .unwrap_or_else(|| self.steps[&rows])
        };
        let (p, last, valid);
        let mut step = smallvec::SmallVec::<[(&str, &Buf); 5]>::new();
        step.push(("in.tokens", &x));
        if initial.is_none() {
            p = self.int(pos)?;
            step.push(("in.pos", &p));
            if kv_only.is_none() {
                if n == 1 {
                    step.push(("in.last", &self.zero_i32));
                } else {
                    last = self.int(n - 1)?;
                    step.push(("in.last", &last));
                }
            }
        }
        if let Some(buf) = audio {
            step.push(("in.audio", buf));
        }
        if matches!(self.prompt, Prompt::Cross { .. }) {
            if let Some(buf) = audio_rows_buf {
                step.push(("in.audio_rows", buf));
            } else {
                valid = self.int(audio_rows)?;
                step.push(("in.audio_rows", &valid));
            }
        }
        let out = self.set.launch_no_event(program, &step)?;
        if read {
            self.set
                .device()
                .to_host_1d(&out[0], bytemuck::cast_slice_mut(output))?;
        }
        Ok(())
    }

    fn greedy_tokens(
        &mut self,
        token: u32,
        pos: usize,
        rows: usize,
        audio_rows_buf: Option<&Buf>,
        audio: Option<&Buf>,
        remaining: usize,
    ) -> Result<GreedyTokens> {
        let steps = self.scalar_greedy.map_or(1, |(steps, _)| {
            if steps <= remaining && steps <= self.ctx - pos {
                steps
            } else {
                1
            }
        });
        let mut tokens = smallvec::smallvec![0; steps];
        self.step(
            &[token as i32],
            1,
            pos,
            rows,
            audio_rows_buf,
            audio,
            &mut tokens,
        )?;
        Ok(tokens)
    }

    fn prefill(
        &mut self,
        ids: &[u32],
        audio_slots: &[usize],
        windows: &[Buf],
        audio_rows: usize,
        language: Option<String>,
        cancel: &AtomicBool,
    ) -> Result<Generation> {
        if ids.is_empty() || ids.len() >= self.ctx {
            return Err(RuntimeError::ContextLength(
                "ASR prompt outside decoder capacity".into(),
            ));
        }
        let mut input: Vec<i32> = ids
            .iter()
            .map(|&id| i32::try_from(id).map_err(|_| invalid("token id exceeds i32")))
            .collect::<Result<_>>()?;
        let window_rows = self.chunking.rows(self.enc_frames);
        if windows.len() != audio_slots.len().div_ceil(window_rows) {
            return Err(invalid("audio window count disagrees with prompt"));
        }
        for (i, &slot) in audio_slots.iter().enumerate() {
            input[slot] = -1 - (i % window_rows) as i32;
        }
        let mut pos = 0;
        let mut token = 0;
        let mut window = 0;
        let mut boundaries = audio_slots
            .iter()
            .step_by(window_rows)
            .skip(1)
            .copied()
            .peekable();
        let audio_rows_buf = if matches!(self.prompt, Prompt::Cross { .. }) {
            Some(self.int(audio_rows)?)
        } else {
            None
        };
        while pos < ids.len() {
            if cancel.load(Ordering::Relaxed) {
                return Err(invalid("transcription cancelled"));
            }
            if boundaries.next_if_eq(&pos).is_some() {
                window += 1;
            }
            let remaining = boundaries.peek().copied().unwrap_or(ids.len()) - pos;
            let initial_rows = self
                .initial
                .filter(|&(r, _)| pos == 0 && r == ids.len() && r == remaining);
            let rows = initial_rows.map(|(r, _)| r).unwrap_or_else(|| {
                self.steps
                    .range(..=self.ctx - pos)
                    .map(|(&r, _)| r)
                    .find(|&r| r >= remaining)
                    .unwrap_or_else(|| *self.steps.range(..=self.ctx - pos).next_back().unwrap().0)
            });
            let n = remaining.min(rows);
            let mut values = vec![0; rows];
            values[..n].copy_from_slice(&input[pos..pos + n]);
            self.step(
                &values,
                n,
                pos,
                audio_rows,
                audio_rows_buf.as_ref(),
                windows.get(window),
                if pos + n == ids.len() {
                    std::slice::from_mut(&mut token)
                } else {
                    &mut []
                },
            )?;
            pos += n;
        }
        let limit = match &self.prompt {
            Prompt::Inline(p) => p.max_tokens(),
            Prompt::Cross { max_tokens, .. } => max_tokens.saturating_sub(ids.len()),
        };
        Ok(Generation {
            token,
            pos,
            audio_rows,
            audio_rows_buf,
            audio: None,
            language,
            limit: limit.min(self.ctx - ids.len()),
            generated: Vec::new(),
            pending: GreedyTokens::new(),
        })
    }

    fn take_token(prompt: &Prompt, g: &mut Generation) -> bool {
        let stop = match prompt {
            Prompt::Inline(p) => p.stop().contains(&g.token),
            Prompt::Cross { eos, .. } => g.token == *eos,
        };
        if stop || g.generated.len() >= g.limit {
            return false;
        }
        g.generated.push(g.token);
        g.generated.len() < g.limit
    }

    fn transcribe_audio(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        context: &str,
        cancel: &AtomicBool,
        mut on_text: Option<&mut dyn FnMut(&str)>,
    ) -> Result<Transcript> {
        let mut g = self.prepare(samples, language, context, cancel)?;
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(invalid("transcription cancelled"));
            }
            let n = g.generated.len();
            let more = Self::take_token(&self.prompt, &mut g);
            if g.generated.len() == n {
                break;
            }
            if let Some(emit) = on_text.as_mut() {
                self.emit_partial(&g, emit);
            }
            if !more {
                break;
            }
            if let Some(token) = g.pending.pop() {
                g.token = token;
            } else {
                let tokens = self.greedy_tokens(
                    g.token,
                    g.pos,
                    g.audio_rows,
                    g.audio_rows_buf.as_ref(),
                    g.audio.as_ref(),
                    g.limit - g.generated.len(),
                )?;
                g.accept_step(tokens);
            }
        }
        self.finish(&g)
    }

    fn emit_partial(&self, g: &Generation, emit: &mut dyn FnMut(&str)) {
        let text = match &self.prompt {
            Prompt::Inline(p) => p.text_so_far(&g.generated, g.language.as_deref()),
            Prompt::Cross { tokenizer, .. } => Some(tokenizer.decode(&g.generated)),
        };
        if let Some(text) = text {
            let stable = text.trim_end_matches('\u{fffd}').trim();
            if !stable.is_empty() {
                emit(stable);
            }
        }
    }

    fn finish(&self, g: &Generation) -> Result<Transcript> {
        match &self.prompt {
            Prompt::Inline(p) => p.transcript(&g.generated, g.language.as_deref()),
            Prompt::Cross { tokenizer, .. } => Ok(Transcript {
                text: tokenizer.decode(&g.generated).trim().into(),
                language: g.language.clone(),
            }),
        }
    }
}

impl Engine {
    fn decode_batch(
        &mut self,
        requests: &[super::TranscriptionInput<'_>],
        mut on_text: Option<&mut dyn FnMut(usize, &str)>,
    ) -> Result<Vec<Result<Transcript>>> {
        if requests.is_empty() || requests.len() > self.batch_capacity() {
            return Err(invalid("invalid TPU transcription batch size"));
        }
        if requests.len() == 1 {
            let r = &requests[0];
            return Ok(vec![if let Some(emit) = on_text {
                self.transcribe_streaming(r.samples, r.language, r.context, r.cancel, &mut |text| {
                    emit(0, text)
                })
            } else {
                self.transcribe(r.samples, r.language, r.context, r.cancel)
            }]);
        }
        let mut answers: Vec<_> = (0..requests.len()).map(|_| None).collect();
        let mut lanes = Vec::new();
        for (i, &request) in requests.iter().enumerate() {
            match self.push(request) {
                Ok(()) => lanes.push(i),
                Err(e) => answers[i] = Some(Err(e)),
            }
        }
        while !lanes.is_empty() {
            let mut row = 0;
            while row < lanes.len() {
                let i = lanes[row];
                let result = if requests[i].cancel.load(Ordering::Relaxed) {
                    Some(Err(invalid("transcription cancelled")))
                } else if let Some(emit) = on_text.as_deref_mut() {
                    PackedDecoder::advance(self, row, Some(&mut |text| emit(i, text)))
                } else {
                    PackedDecoder::advance(self, row, None)
                };
                if let Some(result) = result {
                    answers[i] = Some(result);
                    self.remove(row);
                    lanes.swap_remove(row);
                } else {
                    row += 1;
                }
            }
            if !lanes.is_empty() {
                if let Err(e) = PackedDecoder::step(self) {
                    self.active.clear();
                    return Err(e);
                }
            }
        }
        Ok(answers
            .into_iter()
            .map(|r| r.expect("completed request"))
            .collect())
    }
}

impl PackedDecoder for Engine {
    fn widths(&self) -> &[u32] {
        &self.parallel.as_ref().unwrap().widths
    }

    fn push(&mut self, r: super::TranscriptionInput<'_>) -> Result<()> {
        let cap = self.parallel.as_ref().unwrap().banks.len();
        if self.active.len() >= cap {
            return Err(invalid("parallel decoder slots exhausted"));
        }
        let g = self.prepare(r.samples, r.language, r.context, r.cancel)?;
        self.set
            .swap_states(&self.parallel.as_ref().unwrap().banks[self.active.len()]);
        self.active.push(g);
        self.packed_audio_rows = None;
        Ok(())
    }

    fn remove(&mut self, row: usize) {
        let last = self.active.len() - 1;
        if row != last {
            let banks = &self.parallel.as_ref().unwrap().banks;
            self.set.swap_banks(&banks[row], &banks[last]);
        }
        self.active.swap_remove(row);
        self.packed_audio_rows = None;
    }

    fn advance(
        &mut self,
        row: usize,
        partial: Option<&mut dyn FnMut(&str)>,
    ) -> Option<Result<Transcript>> {
        let mut partial = partial;
        loop {
            let g = &mut self.active[row];
            let before = g.generated.len();
            let more = Self::take_token(&self.prompt, g);
            if before != g.generated.len() {
                if let Some(emit) = partial.as_deref_mut() {
                    self.emit_partial(&self.active[row], emit);
                }
            }
            if !more {
                return Some(self.finish(&self.active[row]));
            }
            let g = &mut self.active[row];
            g.token = g.pending.pop()?;
        }
    }

    fn step(&mut self) -> Result<usize> {
        let program = self.parallel.as_ref().unwrap();
        if self.active.len() == 1 {
            let g = &mut self.active[0];
            let (token, pos, rows, audio_rows_buf, audio) = (
                g.token,
                g.pos,
                g.audio_rows,
                g.audio_rows_buf.take(),
                g.audio.take(),
            );
            self.set.swap_states(&program.banks[0]);
            let remaining = g.limit - g.generated.len();
            let result = self.greedy_tokens(
                token,
                pos,
                rows,
                audio_rows_buf.as_ref(),
                audio.as_ref(),
                remaining,
            );
            self.set
                .swap_states(&self.parallel.as_ref().unwrap().banks[0]);
            let g = &mut self.active[0];
            g.audio_rows_buf = audio_rows_buf;
            g.audio = audio;
            let tokens = result?;
            let steps = tokens.len();
            g.accept_step(tokens);
            return Ok(steps);
        }
        let (&width, &id) = program.programs.range(self.active.len()..).next().unwrap();
        let mut tokens: smallvec::SmallVec<[i32; 32]> = smallvec::smallvec![0; width];
        let mut positions = tokens.clone();
        for (row, g) in self.active.iter().enumerate() {
            tokens[row] = g.token as i32;
            positions[row] = g.pos as i32;
        }
        let ids = self.set.device().buffer_from_host(
            0,
            ElemTy::S32,
            &[width as i64],
            bytemuck::cast_slice(&tokens),
        )?;
        let pos = self.set.device().buffer_from_host(
            0,
            ElemTy::S32,
            &[width as i64],
            bytemuck::cast_slice(&positions),
        )?;
        let mut inputs: smallvec::SmallVec<[(&str, &Buf); 3]> =
            smallvec::smallvec![("in.tokens", &ids), ("in.pos", &pos)];
        if matches!(self.prompt, Prompt::Cross { .. }) {
            let need_upload = self
                .packed_audio_rows
                .as_ref()
                .is_none_or(|(cached_width, _)| *cached_width != width);
            if need_upload {
                let mut audio_rows: smallvec::SmallVec<[i32; 32]> = smallvec::smallvec![0; width];
                for (row, g) in self.active.iter().enumerate() {
                    audio_rows[row] = g.audio_rows as i32;
                }
                let buf = self.set.device().buffer_from_host(
                    0,
                    ElemTy::S32,
                    &[width as i64],
                    bytemuck::cast_slice(&audio_rows),
                )?;
                self.packed_audio_rows = Some((width, buf));
            }
            inputs.push((
                "in.audio_rows",
                &self.packed_audio_rows.as_ref().unwrap().1,
            ));
        }
        let out = self.set.launch_no_event(id, &inputs)?;
        self.set
            .device()
            .to_host_1d(&out[0], bytemuck::cast_slice_mut(&mut tokens))?;
        for (g, &token) in self.active.iter_mut().zip(&tokens) {
            g.token = token as u32;
            g.pos += 1;
        }
        Ok(1)
    }
}
impl Transcriber for Engine {
    fn packed_decoder(&mut self) -> Option<&mut dyn PackedDecoder> {
        if self.parallel.is_some() {
            Some(self)
        } else {
            None
        }
    }

    fn transcribe_batch(
        &mut self,
        requests: &[super::TranscriptionInput<'_>],
    ) -> Result<Vec<Result<Transcript>>> {
        self.decode_batch(requests, None)
    }
    fn transcribe_batch_streaming(
        &mut self,
        requests: &[super::TranscriptionInput<'_>],
        on_text: &mut dyn FnMut(usize, &str),
    ) -> Result<Vec<Result<Transcript>>> {
        self.decode_batch(requests, Some(on_text))
    }
    fn batch_capacity(&self) -> usize {
        self.parallel.as_ref().map_or(1, |p| p.banks.len())
    }

    fn language(&self, requested: Option<&str>) -> Result<Option<String>> {
        match &self.prompt {
            Prompt::Inline(p) => p.language(requested),
            Prompt::Cross { languages, .. } => requested
                .map(|s| {
                    languages
                        .get_key_value(&s.to_ascii_lowercase())
                        .map(|(k, _)| k.clone())
                        .ok_or_else(|| invalid(format!("unsupported language {s}")))
                })
                .transpose(),
        }
    }
    fn finalization_policy(&self) -> super::FinalizationPolicy {
        match &self.prompt {
            Prompt::Inline(p) => p.finalization_policy(),
            Prompt::Cross { .. } => super::FinalizationPolicy::default(),
        }
    }
    fn accepts_context(&self) -> bool {
        matches!(self.prompt, Prompt::Inline(_))
    }
    fn transcribe(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        context: &str,
        cancel: &AtomicBool,
    ) -> Result<Transcript> {
        self.transcribe_audio(samples, language, context, cancel, None)
    }

    fn transcribe_streaming(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        context: &str,
        cancel: &AtomicBool,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Transcript> {
        self.transcribe_audio(samples, language, context, cancel, Some(on_text))
    }
}

impl Engine {
    fn prepare(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        context: &str,
        cancel: &AtomicBool,
    ) -> Result<Generation> {
        let language = self.language(language)?;
        let features = match &self.prompt {
            Prompt::Inline(p) => p.frontend().extract(samples)?,
            Prompt::Cross { frontend, .. } => {
                if !context.is_empty() {
                    return Err(invalid(super::CONTEXT_UNSUPPORTED));
                }
                frontend.extract(samples)?
            }
        };
        let mut inline = Vec::new();
        let mut total = 0;
        if features.frames == 0 || features.values.is_empty() {
            return Err(invalid("no acoustic frames"));
        }
        if matches!(self.prompt, Prompt::Cross { .. }) && features.frames > self.enc_frames {
            return Err(invalid(
                "utterance exceeds the cross-attention encoder window",
            ));
        }
        for chunk in features.values.chunks(self.enc_frames * features.bins) {
            if cancel.load(Ordering::Relaxed) {
                return Err(invalid("transcription cancelled"));
            }
            let (hidden, rows) = self.encode(chunk, features.bins)?;
            match &self.prompt {
                Prompt::Inline(_) => {
                    inline.push(hidden);
                    total += rows;
                }
                Prompt::Cross {
                    prefix,
                    languages,
                    automatic,
                    keys,
                    ..
                } => {
                    let mut ids = prefix.clone();
                    ids.push(language.as_ref().map_or(*automatic, |l| languages[l]));
                    self.set.launch_no_event(*keys, &[("in.audio", &hidden)])?;
                    return self.prefill(&ids, &[], &[], rows, language, cancel);
                }
            }
        }
        if let Prompt::Inline(p) = &self.prompt {
            let (ids, slots) = p.prompt(total, language.as_deref(), context, self.ctx)?;
            let mut g = self.prefill(&ids, &slots, &inline, total, language, cancel)?;
            g.audio = inline.into_iter().next();
            return Ok(g);
        }
        Err(invalid("no acoustic frames"))
    }
}
