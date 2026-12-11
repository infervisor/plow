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
    LoadedPacketTranscriber, Transcriber, Transcript,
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
    id: usize,
    banks: Vec<Vec<(usize, usize)>>,
}

struct Generation {
    token: u32,
    pos: usize,
    audio_rows: usize,
    audio: Option<Buf>,
    language: Option<String>,
    limit: usize,
    generated: Vec<u32>,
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
            Ok(ParallelDecode { id, banks })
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
        let mut mel = vec![0u16; cap * bins];
        for (dst, &src) in mel.iter_mut().zip(features) {
            let bits = src.to_bits();
            *dst = ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16;
        }
        let x = self.set.device().buffer_from_host(
            0,
            ElemTy::Bf16,
            &[cap as i64, bins as i64],
            bytemuck::cast_slice(&mel),
        )?;
        let count = self.int(n)?;
        let (mut results, _done) = self
            .set
            .launch(encoder, &[("in.mel", &x), ("in.frames", &count)])?;
        Ok((results.remove(0), self.chunking.rows(n)))
    }

    fn step(
        &mut self,
        tokens: &[i32],
        n: usize,
        pos: usize,
        audio_rows: usize,
        audio: Option<&Buf>,
        read: bool,
    ) -> Result<u32> {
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
        let program = initial
            .map(|(_, id)| id)
            .or(kv_only)
            .unwrap_or_else(|| self.steps[&rows]);
        let (p, last, valid);
        let mut step = smallvec::SmallVec::<[(&str, &Buf); 5]>::new();
        step.push(("in.tokens", &x));
        if initial.is_none() {
            p = self.int(pos)?;
            step.push(("in.pos", &p));
            if kv_only.is_none() {
                last = self.int(n - 1)?;
                step.push(("in.last", &last));
            }
        }
        if let Some(buf) = audio {
            step.push(("in.audio", buf));
        }
        if matches!(self.prompt, Prompt::Cross { .. }) {
            valid = self.int(audio_rows)?;
            step.push(("in.audio_rows", &valid));
        }
        let (out, _done) = self.set.launch(program, &step)?;
        let mut result = [0; 4];
        if read {
            self.set.device().to_host(&out[0], &mut result)?;
        }
        Ok(u32::from_ne_bytes(result))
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
            token = self.step(
                &values,
                n,
                pos,
                audio_rows,
                windows.get(window),
                pos + n == ids.len(),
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
            audio: None,
            language,
            limit: limit.min(self.ctx - ids.len()),
            generated: Vec::new(),
        })
    }

    fn advance(&self, g: &mut Generation) -> bool {
        let stop = match &self.prompt {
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
            let more = self.advance(&mut g);
            if g.generated.len() == n {
                break;
            }
            if let Some(emit) = on_text.as_mut() {
                self.emit_partial(&g, emit);
            }
            if !more {
                break;
            }
            g.token = self.step(
                &[g.token as i32],
                1,
                g.pos,
                g.audio_rows,
                g.audio.as_ref(),
                true,
            )?;
            g.pos += 1;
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
        let mut answers = Vec::with_capacity(requests.len());
        let mut active = Vec::new();
        for (slot, r) in requests.iter().enumerate() {
            match self.prepare(r.samples, r.language, r.context, r.cancel) {
                Ok(mut g) => {
                    let bank = &self.parallel.as_ref().unwrap().banks[slot];
                    self.set.swap_states(bank);
                    g.audio = None;
                    active.push((slot, g));
                    answers.push(None);
                }
                Err(err) => answers.push(Some(Err(err))),
            }
        }
        let program = self.parallel.as_ref().unwrap().id;
        let slots = self.batch_capacity();
        let mut tokens = vec![0i32; slots];
        let mut positions = vec![0i32; slots];
        let mut audio_rows = vec![0i32; slots];
        while !active.is_empty() {
            active.retain_mut(|(slot, g)| {
                let cancel = requests[*slot].cancel;
                if cancel.load(Ordering::Relaxed) {
                    answers[*slot] = Some(Err(invalid("transcription cancelled")));
                    return false;
                }
                let before = g.generated.len();
                let more = self.advance(g);
                if let Some(emit) = on_text.as_deref_mut() {
                    if before != g.generated.len() {
                        self.emit_partial(g, &mut |text| emit(*slot, text));
                    }
                }
                if !more {
                    answers[*slot] = Some(self.finish(g));
                    return false;
                }
                tokens[*slot] = g.token as i32;
                positions[*slot] = g.pos as i32;
                audio_rows[*slot] = g.audio_rows as i32;
                true
            });
            if active.is_empty() {
                break;
            }
            let upload = |values: &[i32]| {
                self.set.device().buffer_from_host(
                    0,
                    ElemTy::S32,
                    &[slots as i64],
                    bytemuck::cast_slice(values),
                )
            };
            let ids = upload(&tokens)?;
            let pos = upload(&positions)?;
            let counts;
            let mut inputs: smallvec::SmallVec<[(&str, &Buf); 3]> =
                smallvec::smallvec![("in.tokens", &ids), ("in.pos", &pos)];
            if matches!(self.prompt, Prompt::Cross { .. }) {
                counts = upload(&audio_rows)?;
                inputs.push(("in.audio_rows", &counts));
            }
            let (out, _ready) = self.set.launch(program, &inputs)?;
            self.set
                .device()
                .to_host(&out[0], bytemuck::cast_slice_mut(&mut tokens))?;
            for (slot, g) in &mut active {
                g.token = tokens[*slot] as u32;
                g.pos += 1;
            }
        }
        Ok(answers
            .into_iter()
            .map(|r| r.expect("every request finished"))
            .collect())
    }
}
impl Transcriber for Engine {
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
                    self.set.launch(*keys, &[("in.audio", &hidden)])?;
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
