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
    exec::tpu::TpuPrograms,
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

struct Engine {
    set: TpuPrograms,
    encoders: BTreeMap<usize, usize>,
    enc_frames: usize,
    chunking: AudioChunking,
    ctx: usize,
    steps: BTreeMap<usize, usize>,
    prompt: Prompt,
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
        if !sig
            .args
            .iter()
            .any(|a| a.name == "in.tokens" && a.dtype == "s32" && a.shape == [sig.rows as i64])
        {
            return Err(invalid(
                "ASR decoder needs a token-id input; re-emit the object set",
            ));
        }
    }
    if !steps.contains_key(&1) {
        return Err(invalid("ASR needs a single-token decoder step"));
    }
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
            for &id in steps.values() {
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
        let p = self.int(pos)?;
        let last = self.int(n - 1)?;
        let mut step = vec![("in.tokens", &x), ("in.pos", &p), ("in.last", &last)];
        if let Some(buf) = audio {
            step.push(("in.audio", buf));
        }
        let valid;
        if matches!(self.prompt, Prompt::Cross { .. }) {
            valid = self.int(audio_rows)?;
            step.push(("in.audio_rows", &valid));
        }
        let (out, _done) = self.set.launch(self.steps[&rows], &step)?;
        let mut result = [0; 4];
        if read {
            self.set.device().to_host(&out[0], &mut result)?;
        }
        Ok(u32::from_ne_bytes(result))
    }

    fn decode(
        &mut self,
        ids: &[u32],
        audio_slots: &[usize],
        windows: &[Buf],
        audio_rows: usize,
        language: Option<&str>,
        cancel: &AtomicBool,
        mut on_text: Option<&mut dyn FnMut(&str)>,
    ) -> Result<Transcript> {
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
            let rows = self
                .steps
                .range(..=self.ctx - pos)
                .map(|(&r, _)| r)
                .find(|&r| r >= remaining)
                .unwrap_or_else(|| *self.steps.range(..=self.ctx - pos).next_back().unwrap().0);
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
        let mut generated = vec![];
        let limit = limit.min(self.ctx - ids.len());
        while generated.len() < limit {
            if cancel.load(Ordering::Relaxed) {
                return Err(invalid("transcription cancelled"));
            }
            let eos = match &self.prompt {
                Prompt::Inline(p) => p.stop().contains(&token),
                Prompt::Cross { eos, .. } => token == *eos,
            };
            if eos {
                break;
            }
            generated.push(token);
            if let Some(emit) = on_text.as_mut() {
                let text = match &self.prompt {
                    Prompt::Inline(p) => p.text_so_far(&generated, language),
                    Prompt::Cross { tokenizer, .. } => Some(tokenizer.decode(&generated)),
                };
                if let Some(text) = text {
                    // A byte-fallback token may end mid-character. The final transcript also trims whitespace.
                    let stable = text.trim_end_matches('\u{fffd}').trim();
                    if !stable.is_empty() {
                        emit(stable);
                    }
                }
            }
            if generated.len() == limit {
                break;
            }
            token = self.step(&[token as i32], 1, pos, audio_rows, windows.first(), true)?;
            pos += 1;
        }
        match &self.prompt {
            Prompt::Inline(p) => p.transcript(&generated, language),
            Prompt::Cross { tokenizer, .. } => Ok(Transcript {
                text: tokenizer.decode(&generated).trim().into(),
                language: language.map(str::to_owned),
            }),
        }
    }
}

impl Transcriber for Engine {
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
    fn transcribe_audio(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        context: &str,
        cancel: &AtomicBool,
        on_text: Option<&mut dyn FnMut(&str)>,
    ) -> Result<Transcript> {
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
                    return self.decode(&ids, &[], &[], rows, language.as_deref(), cancel, on_text);
                }
            }
        }
        if let Prompt::Inline(p) = &self.prompt {
            let (ids, slots) = p.prompt(total, language.as_deref(), context, self.ctx)?;
            return self.decode(
                &ids,
                &slots,
                &inline,
                total,
                language.as_deref(),
                cancel,
                on_text,
            );
        }
        Err(invalid("no acoustic frames"))
    }
}
