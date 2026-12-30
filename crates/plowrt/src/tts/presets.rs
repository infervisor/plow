//! Reference voices shared by the speech frontends.
use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::{json, Value};

use crate::serve::mm::media;

pub(super) struct Preset {
    pub pcm: Vec<f32>,
    pub gain: f32,
    pub card: Value,
}

pub(super) fn apply_gain(samples: &mut [f32], gain: f32) {
    if gain != 1.0 {
        for s in samples {
            *s = (*s * gain).clamp(-1.0, 1.0);
        }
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
}

fn valid_id(id: &str) -> bool {
    let alnum = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    id.len() <= 64
        && id.bytes().next().is_some_and(alnum)
        && id.bytes().all(|b| alnum(b) || matches!(b, b'_' | b'-'))
}

pub(super) fn load(
    root: &std::path::Path,
    rate: Option<u32>,
) -> Result<BTreeMap<String, Preset>, String> {
    let dir = root.join("voices");
    let bytes = match std::fs::read(dir.join("catalog.json")) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(e) => return Err(format!("voice catalog: {e}")),
    };
    let rate = rate.ok_or("voice catalog requires a reference encoder")?;
    let entries: Vec<Entry> =
        serde_json::from_slice(&bytes).map_err(|e| format!("voice catalog: {e}"))?;
    let mut presets = BTreeMap::new();
    for entry in entries {
        let id = entry.voice_id;
        if !valid_id(&id)
            || id == "default"
            || presets.contains_key(&id)
            || !(-12.0..=12.0).contains(&entry.gain_db)
        {
            return Err(format!("invalid or duplicate voice {id:?}"));
        }
        let path = dir.join(format!("{id}.wav"));
        let bytes = std::fs::read(path).map_err(|e| format!("voice {id}: {e}"))?;
        let (pcm, from) =
            media::decode_audio(&bytes, "wav", 30.0).map_err(|e| format!("voice {id}: {e}"))?;
        let pcm = media::resample(&pcm, from, rate)?;
        if pcm.is_empty() || pcm.len() > 30 * rate as usize {
            return Err(format!("voice {id}: expected up to 30 seconds of audio"));
        }
        let card = json!({"voice_id":id,"name":entry.name,"category":entry.category,
            "labels":{"gender":entry.gender,"languages":entry.languages.join(",")}});
        presets.insert(
            id,
            Preset {
                pcm,
                gain: 10.0_f32.powf(entry.gain_db / 20.0),
                card,
            },
        );
    }
    Ok(presets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_ids_cannot_escape_catalog_and_gain_clips() {
        assert!(valid_id("demo-1_a"));
        for id in ["", "-bad", "../clip", "Foo", &"a".repeat(65)] {
            assert!(!valid_id(id));
        }
        let mut samples = [0.25, -0.8, 0.8];
        apply_gain(&mut samples, 2.0);
        assert_eq!(samples, [0.5, -1.0, 1.0]);
    }
}
