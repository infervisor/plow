//! The model-independent speech API. Every speech model declares a [`SpeechSpec`] (from its
//! packet), and every `POST /v1/audio/speech` request is checked against it the same way, in one
//! order, with one set of messages, before it reaches the model's engine. A model's specifics
//! (voices, languages, sample rate, sampling defaults, token budget, which optional controls it
//! takes) live in the spec; the engines only see a [`Checked`] request. An optional control a model
//! does not take (`top_k`, `repetition_penalty`, `cfg_weight`, `instructions`, `ref_audio`) is a
//! 400 naming the field,
//! never silently dropped.

use super::serving::SpeechRequest;
use super::stretch::{MAX_SPEED, MIN_SPEED};
use super::MAX_INPUT_CHARS;

/// Response formats every speech model serves.
pub const FORMATS: [&str; 2] = ["wav", "pcm"];

/// Rates a reply may be resampled to, the range the resampler covers.
pub const MIN_OUT_RATE: u32 = crate::asr::frontend::MIN_INPUT_RATE;
pub const MAX_OUT_RATE: u32 = crate::asr::frontend::MAX_INPUT_RATE;

#[derive(Clone, Debug, PartialEq)]
pub struct SpeechSpec {
    pub(super) presets: super::presets::Catalog,
    pub tags: Option<std::sync::Arc<plow_asset::speech_tags::SpeechTags>>,
    /// Sorted.
    pub voices: Vec<String>,
    /// Sorted ISO 639-1 codes; empty: the model has no language selection.
    pub languages: Vec<String>,
    pub default_language: Option<String>,
    pub sample_rate: u32,
    /// Default temperature; `None`: model does not sample with temperature (e.g. continuous CFM).
    pub temperature: Option<f32>,
    /// Default top-p; `None`: model does not sample with nucleus top-p.
    pub top_p: Option<f32>,
    /// Default multiplicative repetition penalty; `None`: the model's sampler has no repetition penalty.
    pub repetition_penalty: Option<f32>,
    /// Default additive presence penalty (e.g. Maya 2 cb0); `None`: model has no presence penalty.
    pub presence_penalty: Option<f32>,
    /// Largest `max_tokens`: the model's audio-token/patch budget of one segment.
    pub max_tokens: usize,
    /// Default `min_tokens` (aliases `min_len`, `min_frames`); `None`: model has no configurable minimum.
    pub min_tokens: Option<usize>,
    /// Default `top_k` (0: off); `None`: the model's sampler has no top-k.
    pub top_k: Option<usize>,
    /// The largest `top_k` the sampler takes; set, top-k cannot be turned off.
    pub top_k_max: Option<usize>,
    /// Default classifier-free guidance weight (aliases `cfg_value`, `guidance_scale`); `None`: not guided.
    pub cfg_weight: Option<f32>,
    /// Diffusion/CFM Euler step count `(default, min, max)` (aliases `steps`, `nfe_steps`); `None`: not applicable.
    pub inference_timesteps: Option<(usize, usize, usize)>,
    /// Emotion/prosody exaggeration default (e.g. Chatterbox); `None`: model has no exaggeration control.
    pub exaggeration: Option<f32>,
    /// Takes `instructions` (aliases `instruct`, `control_instruction`, `description`).
    pub instructions: bool,
    /// Takes `ref_audio` (aliases `reference_audio`, `prompt_audio`): zero-shot cloning.
    pub voice_cloning: bool,
    /// Cloning also takes the reference's transcript `ref_text` (aliases `reference_text`, `prompt_text`).
    pub clone_transcript: bool,
    /// Cloning from `ref_audio` alone is also accepted (`ref_text` optional).
    pub clone_audio_only: bool,
    /// The input is normalised for speech (numbers, dates, currency, ...); `normalize: false`
    /// turns it off per request. Unset, `normalize` is refused.
    pub text_normalization: bool,
}

/// The request's sampling and model-specific generation controls, spec defaults filled in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub repetition_penalty: f32,
    /// Set when the spec declares an additive presence penalty (e.g. Maya 2).
    pub presence_penalty: Option<f32>,
    /// Per segment; `None`: the model's own budget for the segment's text.
    pub max_tokens: Option<usize>,
    /// Set when the spec declares a configurable minimum token/patch floor.
    pub min_tokens: Option<usize>,
    /// Set when the spec has a top-k (0: off).
    pub top_k: Option<usize>,
    /// Set when the spec is guided.
    pub cfg_weight: Option<f32>,
    /// Set when the spec declares diffusion/CFM steps (e.g. VoxCPM2).
    pub inference_timesteps: Option<usize>,
    /// Set when the spec declares exaggeration (e.g. Chatterbox).
    pub exaggeration: Option<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Checked {
    pub(super) preset: Option<std::sync::Arc<super::presets::Preset>>,
    pub wav: bool,
    /// The reply's sample rate: the request's, else the model's own.
    pub sample_rate: u32,
    /// The reply's speed; 1.0 leaves the audio unstretched.
    pub speed: f32,
    pub voice: String,
    pub language: Option<String>,
    /// Resolved free-text voice/delivery instructions (from `instructions` or its native aliases).
    pub instructions: Option<String>,
    /// Resolved reference audio base64 (from `ref_audio` or its native aliases).
    pub ref_audio: Option<String>,
    /// Resolved reference transcript (from `ref_text` or its native aliases).
    pub ref_text: Option<String>,
    pub sampling: Sampling,
    /// The request's seed, or a fresh one: an unseeded request samples anew every time.
    pub seed: u64,
}

#[derive(Debug, PartialEq)]
pub struct Invalid {
    pub message: String,
    pub param: &'static str,
}

fn invalid(message: impl Into<String>, param: &'static str) -> Invalid {
    Invalid {
        message: message.into(),
        param,
    }
}

fn resolve_alias_opt<T: PartialEq + Copy>(
    canonical_name: &'static str,
    canonical: Option<T>,
    aliases: &[(&'static str, Option<T>)],
) -> Result<Option<(T, &'static str)>, Invalid> {
    let mut chosen: Option<(T, &'static str)> = canonical.map(|v| (v, canonical_name));
    for &(name, val) in aliases {
        if let Some(v) = val {
            match chosen {
                Some((prev, prev_name)) if prev != v => {
                    return Err(invalid(
                        format!("conflicting values for `{prev_name}` and `{name}`; set only one"),
                        name,
                    ));
                }
                None => chosen = Some((v, name)),
                _ => {}
            }
        }
    }
    Ok(chosen)
}

fn resolve_alias_str<'a>(
    canonical_name: &'static str,
    canonical: &'a Option<String>,
    aliases: &[(&'static str, &'a Option<String>)],
) -> Result<Option<(&'a str, &'static str)>, Invalid> {
    let mut chosen: Option<(&'a str, &'static str)> =
        canonical.as_deref().map(|v| (v, canonical_name));
    for &(name, val) in aliases {
        if let Some(v) = val.as_deref() {
            match chosen {
                Some((prev, prev_name)) if prev != v => {
                    return Err(invalid(
                        format!("conflicting values for `{prev_name}` and `{name}`; set only one"),
                        name,
                    ));
                }
                None => chosen = Some((v, name)),
                _ => {}
            }
        }
    }
    Ok(chosen)
}

impl SpeechSpec {
    /// Keeps only the voices `allowed` names (`--tts-voice`), so a deployment serves a subset of
    /// what the model has. A name the model lacks is warned about; no name matching leaves the
    /// list alone, which is how one flat list narrows one model of several without emptying the
    /// others. Empty `allowed` keeps the model's own list.
    pub fn narrow_voices(&mut self, allowed: &[String]) {
        let allowed: Vec<&str> = allowed
            .iter()
            .map(|v| v.trim())
            .filter(|v| !v.is_empty())
            .collect();
        if allowed.is_empty() {
            return;
        }
        let mine = |v: &str| self.voices.iter().any(|m| m == v);
        if !allowed.iter().copied().any(mine) {
            return;
        }
        for v in allowed.iter().copied().filter(|v| !mine(v)) {
            tracing::warn!(
                voice = v,
                "tts: --tts-voice names a voice this model does not have"
            );
        }
        self.voices.retain(|v| allowed.contains(&v.as_str()));
    }

    /// `req` against this model, first failing field first: format, sample rate, input, speed,
    /// language, voice, instructions, reference, sampling, cfg_weight, max_tokens.
    pub fn check(&self, req: &SpeechRequest) -> Result<Checked, Invalid> {
        let wav = match req.response_format.as_deref().unwrap_or("wav") {
            "wav" => true,
            "pcm" => false,
            f => {
                return Err(invalid(
                    format!(
                        "response_format {f:?} is not supported; use one of: {}",
                        FORMATS.join(", ")
                    ),
                    "response_format",
                ))
            }
        };
        let sample_rate = match req.sample_rate {
            None => self.sample_rate,
            Some(r) if (MIN_OUT_RATE..=MAX_OUT_RATE).contains(&r) => r,
            Some(r) => {
                return Err(invalid(
                    format!("sample_rate {r} is outside {MIN_OUT_RATE}..={MAX_OUT_RATE} Hz"),
                    "sample_rate",
                ))
            }
        };
        if req.input.trim().is_empty() {
            return Err(invalid("`input` is empty", "input"));
        }
        let n = req.input.chars().count();
        if n > MAX_INPUT_CHARS {
            return Err(invalid(
                format!("`input` is {n} characters; at most {MAX_INPUT_CHARS} are accepted"),
                "input",
            ));
        }
        let speed = match req.speed {
            None => 1.0,
            Some(s) if (MIN_SPEED..=MAX_SPEED).contains(&s) => s,
            Some(s) => {
                return Err(invalid(
                    format!("speed {s} is outside {MIN_SPEED}..={MAX_SPEED}"),
                    "speed",
                ))
            }
        };
        let language = match req.language.as_deref().map(str::to_lowercase) {
            None => self.default_language.clone(),
            Some(l) if self.languages.is_empty() => {
                return Err(invalid(
                    format!(
                        "language {l:?}: this model has no language selection; omit `language`"
                    ),
                    "language",
                ))
            }
            Some(l) if self.languages.contains(&l) => Some(l),
            Some(l) => {
                return Err(invalid(
                    format!(
                        "unsupported language {l:?}; languages: {}",
                        self.languages.join(", ")
                    ),
                    "language",
                ))
            }
        };
        let req_voice_raw = match (&req.voice, &req.speaker) {
            (v, Some(s)) if !v.is_empty() && v != s => {
                return Err(invalid(
                    "conflicting values for `voice` and `speaker`; set only one",
                    "speaker",
                ))
            }
            (v, Some(s)) if v.is_empty() => s.as_str(),
            (v, _) => v.as_str(),
        };
        let voice = if (req_voice_raw == "default" || req_voice_raw.is_empty())
            && !self.voices.iter().any(|v| v == req_voice_raw)
        {
            self.voices
                .iter()
                .find(|v| !self.presets.contains_key(*v))
                .cloned()
                .unwrap_or_else(|| req_voice_raw.to_owned())
        } else if self.voices.iter().any(|v| v == req_voice_raw) {
            req_voice_raw.to_owned()
        } else {
            let mut same = self
                .voices
                .iter()
                .filter(|v| v.eq_ignore_ascii_case(req_voice_raw));
            match (same.next(), same.next()) {
                (Some(v), None) => v.clone(),
                _ => req_voice_raw.to_owned(),
            }
        };
        let req_instructions = resolve_alias_str(
            "instructions",
            &req.instructions,
            &[
                ("instruct", &req.instruct),
                ("control_instruction", &req.control_instruction),
                ("description", &req.description),
            ],
        )?;
        let req_ref_audio = resolve_alias_str(
            "ref_audio",
            &req.ref_audio,
            &[
                ("reference_audio", &req.reference_audio),
                ("prompt_audio", &req.prompt_audio),
            ],
        )?;
        let req_ref_text = resolve_alias_str(
            "ref_text",
            &req.ref_text,
            &[
                ("reference_text", &req.reference_text),
                ("prompt_text", &req.prompt_text),
            ],
        )?;
        let external_voice =
            self.voice_cloning && self.voices.iter().all(|v| self.presets.contains_key(v));
        let preset = self.presets.get(&voice);
        if preset.is_some() && (req_ref_audio.is_some() || req_ref_text.is_some()) {
            return Err(invalid(
                "use either a named voice or a reference",
                if req_ref_audio.is_some() {
                    "ref_audio"
                } else {
                    "ref_text"
                },
            ));
        }
        if external_voice && req_ref_audio.is_none() && preset.is_none() {
            return Err(invalid(
                "this model requires `ref_audio` to condition its voice",
                "ref_audio",
            ));
        }
        if !self.voices.contains(&voice)
            && !(external_voice && (voice.is_empty() || voice == "default"))
        {
            return Err(invalid(
                format!(
                    "unknown voice {:?}; voices: {}",
                    req_voice_raw,
                    self.voices.join(", ")
                ),
                "voice",
            ));
        }
        if req.normalize.is_some() && !self.text_normalization {
            return Err(invalid(
                "this model does not normalise text; omit `normalize`",
                "normalize",
            ));
        }
        if let Some((_, param)) = req_instructions {
            if !self.instructions {
                return Err(invalid(
                    format!("this model takes no `{param}`; omit it"),
                    param,
                ));
            }
        }
        for (resolved, canonical) in [
            (req_instructions, "instructions"),
            (req_ref_text, "ref_text"),
        ] {
            if let Some((text, param)) = resolved {
                let n = text.chars().count();
                if n > MAX_INPUT_CHARS {
                    return Err(invalid(
                        format!(
                            "`{canonical}` is {n} characters; at most {MAX_INPUT_CHARS} are accepted"
                        ),
                        param,
                    ));
                }
            }
        }
        if req_ref_audio.is_some() || req_ref_text.is_some() {
            if !self.voice_cloning {
                let param = req_ref_audio.map_or("ref_audio", |(_, p)| p);
                return Err(invalid(
                    "this model has no voice cloning; omit `ref_audio` and `ref_text`",
                    param,
                ));
            }
            if !self.clone_transcript {
                if let Some((_, param)) = req_ref_text {
                    return Err(invalid(
                        "this model clones from `ref_audio` alone; omit `ref_text`",
                        param,
                    ));
                }
            }
            if external_voice && req_ref_text.is_some_and(|(t, _)| t.trim().is_empty()) {
                return Err(invalid(
                    "`ref_text` must contain the reference transcript",
                    req_ref_text.map_or("ref_text", |(_, p)| p),
                ));
            }
            if req_ref_audio.is_none()
                || (self.clone_transcript && !self.clone_audio_only && req_ref_text.is_none())
            {
                return Err(invalid(
                    "voice cloning needs both `ref_audio` and its transcript `ref_text`",
                    if req_ref_audio.is_none() {
                        "ref_audio"
                    } else {
                        "ref_text"
                    },
                ));
            }
        }
        let fields = crate::serve::openai::SamplingFields {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            repetition_penalty: req.repetition_penalty,
            ..Default::default()
        };
        if let Err(e) = fields.validate() {
            return Err(invalid(e.message, e.field));
        }
        if req.temperature.is_some() && self.temperature.is_none() {
            return Err(invalid(
                "this model does not use `temperature`; omit `temperature`",
                "temperature",
            ));
        }
        if req.top_p.is_some() && self.top_p.is_none() {
            return Err(invalid(
                "this model does not use `top_p`; omit `top_p`",
                "top_p",
            ));
        }
        if req.top_k.is_some() && self.top_k.is_none() {
            return Err(invalid(
                "this model's sampler has no top-k; omit `top_k`",
                "top_k",
            ));
        }
        if let (Some(k), Some(max)) = (req.top_k, self.top_k_max) {
            if k < 1 || k as usize > max {
                return Err(invalid(
                    format!("`top_k` must be in [1, {max}] for this model; got {k}"),
                    "top_k",
                ));
            }
        }
        if req.repetition_penalty.is_some() && self.repetition_penalty.is_none() {
            return Err(invalid(
                "this model's sampler has no repetition penalty; omit `repetition_penalty`",
                "repetition_penalty",
            ));
        }
        match req.presence_penalty {
            Some(_) if self.presence_penalty.is_none() => {
                return Err(invalid(
                    "this model's sampler has no presence penalty; omit `presence_penalty`",
                    "presence_penalty",
                ))
            }
            Some(p) if !(-2.0..=2.0).contains(&p) || !p.is_finite() => {
                return Err(invalid(
                    format!("`presence_penalty` must be in [-2, 2]; got {p}"),
                    "presence_penalty",
                ))
            }
            _ => {}
        }
        let req_cfg = resolve_alias_opt(
            "cfg_weight",
            req.cfg_weight,
            &[
                ("cfg_value", req.cfg_value),
                ("guidance_scale", req.guidance_scale),
            ],
        )?;
        match req_cfg {
            Some((_, param)) if self.cfg_weight.is_none() => {
                return Err(invalid(
                    format!("this model has no classifier-free guidance; omit `{param}`"),
                    param,
                ))
            }
            Some((w, param)) if !(0.0..=10.0).contains(&w) || !w.is_finite() => {
                return Err(invalid(
                    format!("`{param}` must be in [0, 10]; got {w}"),
                    param,
                ))
            }
            _ => {}
        }
        let req_steps = resolve_alias_opt(
            "inference_timesteps",
            req.inference_timesteps,
            &[("steps", req.steps), ("nfe_steps", req.nfe_steps)],
        )?;
        match (req_steps, self.inference_timesteps) {
            (Some((_, param)), None) => {
                return Err(invalid(
                    format!("this model has no diffusion step count; omit `{param}`"),
                    param,
                ))
            }
            (Some((s, param)), Some((_, lo, hi))) if s < lo || s > hi => {
                return Err(invalid(
                    format!("`{param}` must be in [{lo}, {hi}] for this model; got {s}"),
                    param,
                ))
            }
            _ => {}
        }
        match req.exaggeration {
            Some(_) if self.exaggeration.is_none() => {
                return Err(invalid(
                    "this model has no `exaggeration` control; omit `exaggeration`",
                    "exaggeration",
                ))
            }
            Some(e) if !(0.0..=2.0).contains(&e) || !e.is_finite() => {
                return Err(invalid(
                    format!("`exaggeration` must be in [0, 2]; got {e}"),
                    "exaggeration",
                ))
            }
            _ => {}
        }
        let req_max_tokens = resolve_alias_opt(
            "max_tokens",
            req.max_tokens,
            &[
                ("max_len", req.max_len),
                ("max_new_tokens", req.max_new_tokens),
                ("max_frames", req.max_frames),
            ],
        )?;
        match req_max_tokens {
            Some((0, param)) => {
                return Err(invalid(format!("`{param}` must be at least 1"), param))
            }
            Some((m, param)) if m > self.max_tokens => {
                return Err(invalid(
                    format!(
                        "`{param}` is {m}; this model generates at most {} per segment",
                        self.max_tokens
                    ),
                    param,
                ))
            }
            _ => {}
        }
        let req_min_tokens = resolve_alias_opt(
            "min_tokens",
            req.min_tokens,
            &[("min_len", req.min_len), ("min_frames", req.min_frames)],
        )?;
        match req_min_tokens {
            Some((_, param)) if self.min_tokens.is_none() => {
                return Err(invalid(
                    format!("this model has no `{param}` floor; omit `{param}`"),
                    param,
                ))
            }
            Some((m, param)) if m > self.max_tokens => {
                return Err(invalid(
                    format!("`{param}` is {m}; exceeds model limit {}", self.max_tokens),
                    param,
                ))
            }
            Some((min_m, param)) if req_max_tokens.is_some_and(|(max_m, _)| min_m > max_m) => {
                return Err(invalid(
                    format!("`{param}` ({min_m}) exceeds `max_tokens`"),
                    param,
                ))
            }
            _ => {}
        }
        Ok(Checked {
            wav,
            sample_rate,
            speed,
            voice,
            language,
            instructions: req_instructions.map(|(s, _)| s.to_owned()),
            ref_audio: req_ref_audio.map(|(s, _)| s.to_owned()),
            preset: preset.cloned(),
            ref_text: req_ref_text
                .map(|(s, _)| s.to_owned())
                .or_else(|| preset.and_then(|p| p.transcript.clone())),
            sampling: Sampling {
                temperature: req.temperature.or(self.temperature).unwrap_or(0.0),
                top_p: req.top_p.or(self.top_p).unwrap_or(1.0),
                repetition_penalty: req
                    .repetition_penalty
                    .or(self.repetition_penalty)
                    .unwrap_or(1.0),
                presence_penalty: self
                    .presence_penalty
                    .map(|d| req.presence_penalty.unwrap_or(d)),
                max_tokens: req_max_tokens.map(|(m, _)| m),
                min_tokens: self
                    .min_tokens
                    .map(|d| req_min_tokens.map_or(d, |(m, _)| m)),
                top_k: self
                    .top_k
                    .map(|d| req.top_k.map_or(d, |k| k.max(0) as usize)),
                cfg_weight: self.cfg_weight.map(|d| req_cfg.map_or(d, |(w, _)| w)),
                inference_timesteps: self
                    .inference_timesteps
                    .map(|(d, _, _)| req_steps.map_or(d, |(s, _)| s)),
                exaggeration: self.exaggeration.map(|d| req.exaggeration.unwrap_or(d)),
            },
            seed: req.seed.unwrap_or_else(fresh_seed),
        })
    }

    /// The `/v1/models` card's `x_plow_speech`: what a client may send this model.
    pub fn card(&self) -> serde_json::Value {
        let mut settings = serde_json::Map::new();
        if let Some(t) = self.temperature {
            settings.insert(
                "temperature".into(),
                serde_json::json!({"default": t, "min": 0.0, "max": 2.0}),
            );
        }
        if let Some(p) = self.top_p {
            settings.insert(
                "top_p".into(),
                serde_json::json!({"default": p, "min": 0.0, "max": 1.0}),
            );
        }
        if let Some(k) = self.top_k {
            let mut obj = serde_json::json!({
                "default": k,
                "min": if self.top_k_max.is_some() { 1 } else { 0 }
            });
            if let Some(max) = self.top_k_max {
                obj["max"] = max.into();
            }
            settings.insert("top_k".into(), obj);
        }
        if let Some(rp) = self.repetition_penalty {
            settings.insert(
                "repetition_penalty".into(),
                serde_json::json!({"default": rp, "min": 0.01}),
            );
        }
        if let Some(pp) = self.presence_penalty {
            settings.insert(
                "presence_penalty".into(),
                serde_json::json!({"default": pp, "min": -2.0, "max": 2.0}),
            );
        }
        if let Some(w) = self.cfg_weight {
            settings.insert(
                "cfg_weight".into(),
                serde_json::json!({
                    "default": w, "min": 0.0, "max": 10.0,
                    "aliases": ["cfg_value", "guidance_scale"]
                }),
            );
        }
        if let Some((def, lo, hi)) = self.inference_timesteps {
            settings.insert(
                "inference_timesteps".into(),
                serde_json::json!({
                    "default": def, "min": lo, "max": hi,
                    "aliases": ["steps", "nfe_steps"]
                }),
            );
        }
        if let Some(e) = self.exaggeration {
            settings.insert(
                "exaggeration".into(),
                serde_json::json!({"default": e, "min": 0.0, "max": 2.0}),
            );
        }
        if let Some(m) = self.min_tokens {
            settings.insert(
                "min_tokens".into(),
                serde_json::json!({
                    "default": m, "min": 0, "max": self.max_tokens,
                    "aliases": ["min_len", "min_frames"]
                }),
            );
        }
        settings.insert(
            "max_tokens".into(),
            serde_json::json!({
                "min": 1, "max": self.max_tokens,
                "aliases": ["max_len", "max_new_tokens", "max_frames"]
            }),
        );
        if self.text_normalization {
            settings.insert("normalize".into(), serde_json::json!({"default": true}));
        }
        if self.instructions {
            settings.insert(
                "instructions".into(),
                serde_json::json!({
                    "aliases": ["instruct", "control_instruction", "description"]
                }),
            );
        }
        if self.voice_cloning {
            settings.insert(
                "ref_audio".into(),
                serde_json::json!({"aliases": ["reference_audio", "prompt_audio"]}),
            );
            if self.clone_transcript {
                settings.insert(
                    "ref_text".into(),
                    serde_json::json!({
                        "optional": self.clone_audio_only,
                        "aliases": ["reference_text", "prompt_text"]
                    }),
                );
            }
        }
        let mut card = serde_json::json!({
            "voices": self.voices,
            "languages": self.languages,
            "default_language": self.default_language,
            "sample_rate": self.sample_rate,
            "response_formats": FORMATS,
            "stream": true,
            "max_input_chars": MAX_INPUT_CHARS,
            "max_tokens": self.max_tokens,
            "instructions": self.instructions,
            "voice_cloning": self.voice_cloning,
            "clone_transcript": self.voice_cloning && self.clone_transcript,
            "clone_audio_only": self.voice_cloning && self.clone_audio_only,
            "text_normalization": self.text_normalization,
            "defaults": {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "repetition_penalty": self.repetition_penalty,
                "presence_penalty": self.presence_penalty,
                "cfg_weight": self.cfg_weight,
                "inference_timesteps": self.inference_timesteps.map(|(d, _, _)| d),
                "min_tokens": self.min_tokens,
                "exaggeration": self.exaggeration,
            },
            "limits": {
                "top_k_max": self.top_k_max,
                "inference_timesteps_min": self.inference_timesteps.map(|(_, lo, _)| lo),
                "inference_timesteps_max": self.inference_timesteps.map(|(_, _, hi)| hi),
            },
            "settings": settings,
        });
        if let Some(map) = &self.tags {
            card["tags"] = super::tags::card(map);
        }
        card
    }
}

fn fresh_seed() -> u64 {
    mix(std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(1, |d| d.as_nanos() as u64))
}

/// splitmix64's finalizer: nearby inputs give unrelated outputs.
pub fn mix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(languages: &[&str]) -> SpeechSpec {
        SpeechSpec {
            presets: Default::default(),
            tags: None,
            voices: vec!["a".into(), "b".into()],
            languages: languages.iter().map(|s| s.to_string()).collect(),
            default_language: languages.first().map(|s| s.to_string()),
            sample_rate: 24000,
            temperature: Some(0.6),
            top_p: Some(0.8),
            repetition_penalty: Some(1.1),
            presence_penalty: None,
            max_tokens: 1000,
            min_tokens: None,
            top_k: Some(0),
            top_k_max: None,
            cfg_weight: None,
            inference_timesteps: None,
            exaggeration: None,
            instructions: false,
            voice_cloning: false,
            clone_transcript: true,
            clone_audio_only: false,
            text_normalization: false,
        }
    }

    fn req(json: serde_json::Value) -> SpeechRequest {
        let mut base = serde_json::json!({"model": "m", "input": "hello", "voice": "a"});
        base.as_object_mut()
            .unwrap()
            .extend(json.as_object().unwrap().clone());
        serde_json::from_value(base).unwrap()
    }

    #[test]
    fn external_voice_requires_audio_and_accepts_optional_nonempty_transcript() {
        let mut s = spec(&[]);
        s.voices.clear();
        s.voice_cloning = true;
        s.clone_audio_only = true;
        assert_eq!(
            s.check(&req(serde_json::json!({"voice":"default"})))
                .unwrap_err()
                .param,
            "ref_audio"
        );
        for voice in ["", "default"] {
            for transcript in [None, Some("reference words")] {
                let mut r = req(serde_json::json!({"voice":voice,"ref_audio":"YQ=="}));
                r.ref_text = transcript.map(str::to_owned);
                assert!(s.check(&r).is_ok());
            }
        }
        assert_eq!(
            s.check(&req(
                serde_json::json!({"voice":"preset","ref_audio":"YQ=="})
            ))
            .unwrap_err()
            .param,
            "voice"
        );
        assert_eq!(
            s.check(&req(
                serde_json::json!({"voice":"default","ref_audio":"YQ==","ref_text":" "})
            ))
            .unwrap_err()
            .param,
            "ref_text"
        );
    }

    #[test]
    fn defaults_fill_in_and_the_request_overrides_them() {
        let c = spec(&[]).check(&req(serde_json::json!({}))).unwrap();
        assert!(c.wav);
        assert_eq!(c.language, None);
        assert_eq!(
            c.sampling,
            Sampling {
                temperature: 0.6,
                top_p: 0.8,
                repetition_penalty: 1.1,
                presence_penalty: None,
                max_tokens: None,
                min_tokens: None,
                top_k: Some(0),
                cfg_weight: None,
                inference_timesteps: None,
                exaggeration: None,
            }
        );
        let c = spec(&[])
            .check(&req(serde_json::json!({
                "temperature": 0.0, "top_p": 0.5, "repetition_penalty": 1.3, "max_tokens": 10,
                "seed": 7, "response_format": "pcm"
            })))
            .unwrap();
        assert!(!c.wav);
        assert_eq!(c.seed, 7);
        assert_eq!(c.sampling.temperature, 0.0);
        assert_eq!(c.sampling.max_tokens, Some(10));
    }

    #[test]
    fn a_voice_matches_ignoring_case_when_unambiguous() {
        let s = spec(&[]);
        let voice = |s: &SpeechSpec, v: &str| {
            s.check(&req(serde_json::json!({ "voice": v })))
                .map(|c| c.voice)
        };
        assert_eq!(voice(&s, "B").unwrap(), "b");
        let mut two = spec(&[]);
        two.voices.push("A".into());
        assert_eq!(voice(&two, "A").unwrap(), "A");
        assert!(voice(&two, "a").is_ok());
        two.voices.retain(|v| v != "a" && v != "A");
        two.voices.extend(["x".into(), "X".into()]);
        assert!(voice(&two, "x").is_ok());
        assert!(voice(&two, "x ").is_err());
    }

    #[test]
    fn unseeded_requests_draw_fresh_seeds() {
        let s = spec(&[]);
        let r = req(serde_json::json!({}));
        assert_ne!(s.check(&r).unwrap().seed, s.check(&r).unwrap().seed);
    }

    #[test]
    fn languages_resolve_the_same_way_on_every_model() {
        let multi = spec(&["en", "fr"]);
        assert_eq!(
            multi.check(&req(serde_json::json!({}))).unwrap().language,
            Some("en".into())
        );
        assert_eq!(
            multi
                .check(&req(serde_json::json!({"language": "FR"})))
                .unwrap()
                .language,
            Some("fr".into())
        );
        let e = multi
            .check(&req(serde_json::json!({"language": "de"})))
            .unwrap_err();
        assert_eq!(e.param, "language");
        assert!(e.message.contains("en, fr"), "{}", e.message);
        let e = spec(&[])
            .check(&req(serde_json::json!({"language": "en"})))
            .unwrap_err();
        assert_eq!(e.param, "language");
    }

    /// One order on every model: the first failing field is the one reported.
    #[test]
    fn the_first_failing_field_is_reported() {
        let s = spec(&[]);
        let all_bad = serde_json::json!({
            "response_format": "mp3", "sample_rate": 100, "input": " ", "speed": 3.0,
            "language": "en", "voice": "z", "instructions": "calm", "ref_text": "hi",
            "temperature": 9.0, "cfg_weight": 0.5, "max_tokens": 0
        });
        let order = [
            "response_format",
            "sample_rate",
            "input",
            "speed",
            "language",
            "voice",
            "instructions",
            "ref_audio",
            "temperature",
            "cfg_weight",
            "max_tokens",
        ];
        let mut r = all_bad;
        for (i, field) in order.iter().enumerate() {
            let e = s.check(&req(r.clone())).unwrap_err();
            assert_eq!(e.param, *field);
            let fix = match i {
                0 => ("response_format", serde_json::json!("wav")),
                1 => ("sample_rate", serde_json::Value::Null),
                2 => ("input", serde_json::json!("hello")),
                3 => ("speed", serde_json::json!(1.0)),
                4 => ("language", serde_json::Value::Null),
                5 => ("voice", serde_json::json!("b")),
                6 => ("instructions", serde_json::Value::Null),
                7 => ("ref_text", serde_json::Value::Null),
                8 => ("temperature", serde_json::json!(0.5)),
                9 => ("cfg_weight", serde_json::Value::Null),
                _ => ("max_tokens", serde_json::json!(5)),
            };
            r[fix.0] = fix.1;
        }
        assert!(s.check(&req(r)).is_ok());
    }

    /// The optional controls are taken only where the spec declares them.
    #[test]
    fn optional_controls_follow_the_spec() {
        let mut guided = spec(&[]);
        guided.top_k = None;
        guided.cfg_weight = Some(0.5);
        let c = guided
            .check(&req(serde_json::json!({"cfg_weight": 0.8})))
            .unwrap();
        assert_eq!((c.sampling.cfg_weight, c.sampling.top_k), (Some(0.8), None));
        assert_eq!(
            guided
                .check(&req(serde_json::json!({"top_k": 30})))
                .unwrap_err()
                .param,
            "top_k"
        );
        let plain = spec(&[]);
        let c = plain.check(&req(serde_json::json!({"top_k": -1}))).unwrap();
        assert_eq!(c.sampling.top_k, Some(0));
        // A depth-stage sampler: top-k always on and bounded, no repetition penalty.
        let mut depth = spec(&[]);
        depth.top_k = Some(30);
        depth.top_k_max = Some(64);
        depth.repetition_penalty = None;
        for body in [
            serde_json::json!({"top_k": 0}),
            serde_json::json!({"top_k": -1}),
            serde_json::json!({"top_k": 65}),
        ] {
            assert_eq!(depth.check(&req(body)).unwrap_err().param, "top_k");
        }
        let c = depth.check(&req(serde_json::json!({"top_k": 64}))).unwrap();
        assert_eq!(
            (c.sampling.top_k, c.sampling.repetition_penalty),
            (Some(64), 1.0)
        );
        assert_eq!(
            depth
                .check(&req(serde_json::json!({"repetition_penalty": 1.1})))
                .unwrap_err()
                .param,
            "repetition_penalty"
        );
        let mut cloning = spec(&[]);
        cloning.voice_cloning = true;
        assert_eq!(
            cloning
                .check(&req(serde_json::json!({"ref_audio": "UklGRg=="})))
                .unwrap_err()
                .param,
            "ref_text"
        );
        assert!(cloning
            .check(&req(
                serde_json::json!({"ref_audio": "UklGRg==", "ref_text": "hi"})
            ))
            .is_ok());
        cloning.clone_transcript = false;
        assert!(cloning
            .check(&req(serde_json::json!({"ref_audio": "UklGRg=="})))
            .is_ok());
        assert_eq!(
            cloning
                .check(&req(
                    serde_json::json!({"ref_audio": "UklGRg==", "ref_text": "hi"})
                ))
                .unwrap_err()
                .param,
            "ref_text"
        );
    }

    #[test]
    fn input_and_max_tokens_limits() {
        let mut s = spec(&[]);
        s.instructions = true;
        s.voice_cloning = true;
        let long = "a".repeat(MAX_INPUT_CHARS + 1);
        for param in ["instructions", "ref_text"] {
            let mut body = serde_json::json!({"ref_audio": "UklGRg==", "ref_text": "hi"});
            body[param] = long.clone().into();
            assert_eq!(s.check(&req(body)).unwrap_err().param, param);
        }
        assert_eq!(
            s.check(&req(serde_json::json!({"input": long})))
                .unwrap_err()
                .param,
            "input"
        );
        assert_eq!(
            s.check(&req(serde_json::json!({"max_tokens": 1001})))
                .unwrap_err()
                .param,
            "max_tokens"
        );
        assert!(s
            .check(&req(serde_json::json!({"max_tokens": 1000})))
            .is_ok());
    }

    #[test]
    fn a_reply_takes_the_requested_sample_rate() {
        let s = spec(&[]);
        assert_eq!(
            s.check(&req(serde_json::json!({}))).unwrap().sample_rate,
            24000
        );
        assert_eq!(
            s.check(&req(serde_json::json!({"sample_rate": 8000})))
                .unwrap()
                .sample_rate,
            8000
        );
        for bad in [MIN_OUT_RATE - 1, MAX_OUT_RATE + 1] {
            assert_eq!(
                s.check(&req(serde_json::json!({"sample_rate": bad})))
                    .unwrap_err()
                    .param,
                "sample_rate"
            );
        }
    }

    #[test]
    fn a_reply_takes_the_requested_speed() {
        let s = spec(&[]);
        assert_eq!(s.check(&req(serde_json::json!({}))).unwrap().speed, 1.0);
        for ok in [MIN_SPEED, 0.9, MAX_SPEED] {
            assert_eq!(
                s.check(&req(serde_json::json!({"speed": ok})))
                    .unwrap()
                    .speed,
                ok
            );
        }
        for bad in [MIN_SPEED - 0.01, MAX_SPEED + 0.01] {
            assert_eq!(
                s.check(&req(serde_json::json!({"speed": bad})))
                    .unwrap_err()
                    .param,
                "speed"
            );
        }
    }

    #[test]
    fn a_deployment_narrows_the_voices_a_model_serves() {
        let mut s = spec(&[]);
        s.narrow_voices(&[]);
        assert_eq!(s.voices, ["a", "b"]);

        let mut s = spec(&[]);
        s.narrow_voices(&["b".into(), "  ".into()]);
        assert_eq!(s.voices, ["b"]);
        assert_eq!(
            s.check(&req(serde_json::json!({"voice": "a"})))
                .unwrap_err()
                .param,
            "voice"
        );

        let mut s = spec(&[]);
        s.narrow_voices(&["a".into(), "absent".into()]);
        assert_eq!(s.voices, ["a"]);

        let mut s = spec(&[]);
        s.narrow_voices(&["another-model".into()]);
        assert_eq!(s.voices, ["a", "b"]);
    }

    #[test]
    fn model_specific_settings_and_native_aliases_are_honoured_or_rejected() {
        let vox = SpeechSpec {
            presets: Default::default(),
            tags: None,
            voices: vec!["default".into()],
            languages: Vec::new(),
            default_language: None,
            sample_rate: 48000,
            temperature: None,
            top_p: None,
            repetition_penalty: None,
            presence_penalty: None,
            max_tokens: 2000,
            min_tokens: Some(2),
            top_k: None,
            top_k_max: None,
            cfg_weight: Some(2.0),
            inference_timesteps: Some((10, 1, 50)),
            exaggeration: None,
            instructions: true,
            voice_cloning: true,
            clone_transcript: true,
            clone_audio_only: true,
            text_normalization: false,
        };
        let r: SpeechRequest = serde_json::from_value(serde_json::json!({
            "model": "voxcpm2",
            "input": "hello world",
            "cfg_value": 2.5,
            "inference_timesteps": 15,
            "min_len": 4,
            "max_len": 300,
            "control_instruction": "warm narrator",
            "reference_audio": "UklGRg=="
        }))
        .unwrap();
        let c = vox.check(&r).unwrap();
        assert_eq!(c.voice, "default");
        assert_eq!(c.sampling.cfg_weight, Some(2.5));
        assert_eq!(c.sampling.inference_timesteps, Some(15));
        assert_eq!(c.sampling.min_tokens, Some(4));
        assert_eq!(c.sampling.max_tokens, Some(300));
        assert_eq!(c.instructions.as_deref(), Some("warm narrator"));
        assert_eq!(c.ref_audio.as_deref(), Some("UklGRg=="));
        assert_eq!(c.ref_text, None);

        for (body, expected_param) in [
            (serde_json::json!({"temperature": 0.7}), "temperature"),
            (serde_json::json!({"top_p": 0.9}), "top_p"),
            (
                serde_json::json!({"presence_penalty": 0.5}),
                "presence_penalty",
            ),
            (serde_json::json!({"exaggeration": 0.7}), "exaggeration"),
            (serde_json::json!({"steps": 0}), "steps"),
            (serde_json::json!({"steps": 51}), "steps"),
            (
                serde_json::json!({"cfg_weight": 2.0, "cfg_value": 3.0}),
                "cfg_value",
            ),
        ] {
            let mut full = serde_json::json!({"model": "voxcpm2", "input": "hi"});
            full.as_object_mut()
                .unwrap()
                .extend(body.as_object().unwrap().clone());
            let r: SpeechRequest = serde_json::from_value(full).unwrap();
            assert_eq!(vox.check(&r).unwrap_err().param, expected_param);
        }

        let mut maya = spec(&["en", "hi"]);
        maya.repetition_penalty = None;
        maya.presence_penalty = Some(0.8);
        maya.min_tokens = Some(4);
        maya.instructions = true;
        maya.text_normalization = true;
        let r: SpeechRequest = serde_json::from_value(serde_json::json!({
            "model": "maya2",
            "input": "hello",
            "speaker": "b",
            "presence_penalty": 0.0,
            "min_frames": 6,
            "max_frames": 200,
            "description": "calm female voice",
            "normalize": false
        }))
        .unwrap();
        let c = maya.check(&r).unwrap();
        assert_eq!(c.voice, "b");
        assert_eq!(c.sampling.presence_penalty, Some(0.0));
        assert_eq!(c.sampling.min_tokens, Some(6));
        assert_eq!(c.sampling.max_tokens, Some(200));
        assert_eq!(c.instructions.as_deref(), Some("calm female voice"));
        assert_eq!(
            maya.check(&req(serde_json::json!({"repetition_penalty": 1.1})))
                .unwrap_err()
                .param,
            "repetition_penalty"
        );
        let card = vox.card();
        assert_eq!(card["settings"]["cfg_weight"]["default"], 2.0);
        assert_eq!(card["settings"]["inference_timesteps"]["max"], 50);
        assert!(card["settings"].get("temperature").is_none());
    }
}
