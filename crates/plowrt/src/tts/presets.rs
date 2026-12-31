//! Reference voices shared by the speech frontends.
use std::collections::BTreeMap;
use std::sync::Arc;

use serde::Deserialize;
use serde_json::{json, Value};

use crate::serve::mm::media;

pub(super) type Catalog = BTreeMap<String, Arc<Preset>>;

#[derive(Debug, PartialEq)]
pub(super) struct Preset {
    pub transcript: Option<String>,
    pub pcm: Vec<f32>,
    pub gain: f32,
    pub card: Value,
}

impl super::api::SpeechSpec {
    pub(super) fn bind_voices(
        &mut self,
        root: &std::path::Path,
        input: Option<(u32, usize)>,
    ) -> Result<(), String> {
        self.presets = load(root, input, self)?;
        self.voices.extend(self.presets.keys().cloned());
        self.narrow_voices(&crate::config::RuntimeConfig::get().tts_voices);
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    voice_id: String,
    name: String,
    category: String,
    gender: String,
    languages: Vec<String>,
    #[serde(default)]
    gain_db: f32,
    ref_text: Option<String>,
}

fn valid_id(id: &str) -> bool {
    let alnum = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    id.len() <= 64
        && id.bytes().next().is_some_and(alnum)
        && id.bytes().all(|b| alnum(b) || matches!(b, b'_' | b'-'))
}

fn load(
    root: &std::path::Path,
    input: Option<(u32, usize)>,
    spec: &super::api::SpeechSpec,
) -> Result<Catalog, String> {
    let dir = root.join("voices");
    let bytes = match std::fs::read(dir.join("catalog.json")) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(e) => return Err(format!("voice catalog: {e}")),
    };
    let (rate, max) = input
        .filter(|(rate, max)| *rate > 0 && *max > 0 && spec.voice_cloning)
        .ok_or("voice catalog requires a reference encoder")?;
    let max = max.min(30 * rate as usize);
    let entries: Vec<Entry> =
        serde_json::from_slice(&bytes).map_err(|e| format!("voice catalog: {e}"))?;
    let mut presets = BTreeMap::new();
    for entry in entries {
        let id = entry.voice_id;
        if !valid_id(&id)
            || id == "default"
            || spec.voices.iter().any(|v| v.eq_ignore_ascii_case(&id))
            || presets.contains_key(&id)
            || !(-12.0..=12.0).contains(&entry.gain_db)
        {
            return Err(format!("invalid or duplicate voice {id:?}"));
        }
        if entry.ref_text.as_ref().is_some_and(|text| {
            !spec.clone_transcript
                || text.trim().is_empty()
                || text.chars().count() > super::MAX_INPUT_CHARS
        }) || (spec.clone_transcript && !spec.clone_audio_only && entry.ref_text.is_none())
        {
            return Err(format!(
                "voice {id}: ref_text does not match the packet's cloning contract"
            ));
        }
        let path = dir.join(format!("{id}.wav"));
        let bytes = std::fs::read(path).map_err(|e| format!("voice {id}: {e}"))?;
        let (pcm, from) =
            media::decode_audio(&bytes, "wav", 30.0).map_err(|e| format!("voice {id}: {e}"))?;
        let pcm = media::resample(&pcm, from, rate)?;
        if pcm.is_empty() || pcm.len() > max {
            return Err(format!(
                "voice {id}: expected 1..={max} reference samples at {rate} Hz"
            ));
        }
        let card = json!({"voice_id":id,"name":entry.name,"category":entry.category,
            "labels":{"gender":entry.gender,"languages":entry.languages.join(",")}});
        presets.insert(
            id,
            Arc::new(Preset {
                transcript: entry.ref_text,
                pcm,
                gain: 10.0_f32.powf(entry.gain_db / 20.0),
                card,
            }),
        );
    }
    Ok(presets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_ids_cannot_escape_catalog() {
        assert!(valid_id("demo-1_a"));
        for id in ["", "-bad", "../clip", "Foo", &"a".repeat(65)] {
            assert!(!valid_id(id));
        }
    }
}
