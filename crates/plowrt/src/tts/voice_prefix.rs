//! Device cache of the KV rows a voice's reference clip leaves at the head of a cloning prompt.
//!
//! In a prompt `[reference, text]` on causal language models the rows before the text depend on the
//! voice alone. A cached voice costs one device copy, and its text joins a packed prefill at the
//! position after them. Any speech driver with a slotted KV cache can hold one; the block store of
//! the language-model engine (docs/arch/26-kv-block-store.md) needs that engine's KV layout.
use crate::exec::packet_runtime::{PacketRuntime, PacketTensor};
use crate::Result;

/// A reference clip's samples and their SHA-256. A driver looks its clips up several times a step,
/// so the samples are read once, on the request's own thread.
pub(super) struct Clip {
    pub pcm: Vec<f32>,
    pub key: [u8; 32],
}

impl Clip {
    pub fn new(pcm: Vec<f32>) -> Self {
        use sha2::{Digest as _, Sha256};
        let key = Sha256::digest(bytemuck::cast_slice::<f32, u8>(&pcm)).into();
        Self { pcm, key }
    }
}

struct Prefix {
    key: [u8; 32],
    state: PacketTensor,
    rows: usize,
}

/// One entry per voice, keyed by its reference clip, most recently used last.
pub(super) struct VoicePrefixes {
    kv: Vec<PacketTensor>,
    row_bytes: usize,
    slot_bytes: usize,
    entries: Vec<Prefix>,
}

impl VoicePrefixes {
    const VOICES: usize = 32;
    /// 30 s of reference audio at 160 ms per patch, plus marker tokens.
    const MAX_ROWS: usize = 192;

    /// `kv`: every layer's `[slots, K | V, max_ctx, row]` cache. Empty (or of mixed sizes) caches
    /// nothing.
    pub fn new(mut kv: Vec<PacketTensor>, slots: usize, max_ctx: usize) -> Self {
        let rows = slots * 2 * max_ctx;
        let bytes = kv.first().map_or(0, |t| t.bytes);
        if rows == 0 || bytes % rows != 0 || kv.iter().any(|t| t.bytes != bytes) {
            kv.clear();
        }
        Self {
            kv,
            row_bytes: bytes / rows.max(1),
            slot_bytes: bytes / slots.max(1),
            entries: Vec::new(),
        }
    }

    fn find(&self, clip: &Clip) -> Option<usize> {
        self.entries.iter().position(|e| e.key == clip.key)
    }

    pub fn contains(&self, clip: &Clip) -> bool {
        self.find(clip).is_some()
    }

    fn copy(
        &self,
        rt: &mut dyn PacketRuntime,
        entry: &Prefix,
        slot: u32,
        restore: bool,
    ) -> Result<()> {
        let bytes = entry.rows * self.row_bytes;
        for (l, &kv) in self.kv.iter().enumerate() {
            for half in 0..2 {
                let at = slot as usize * self.slot_bytes + half * self.slot_bytes / 2;
                let held = (2 * l + half) * Self::MAX_ROWS * self.row_bytes;
                if restore {
                    rt.copy_tensor(entry.state, held, kv, at, bytes)?;
                } else {
                    rt.copy_tensor(kv, at, entry.state, held, bytes)?;
                }
            }
        }
        Ok(())
    }

    /// Places the voice's rows in `slot`; the text's first position, or `None` for a voice not held.
    pub fn restore(
        &mut self,
        rt: &mut dyn PacketRuntime,
        clip: &Clip,
        slot: u32,
    ) -> Result<Option<u32>> {
        let Some(i) = self.find(clip) else {
            return Ok(None);
        };
        let entry = self.entries.remove(i);
        let copied = self.copy(rt, &entry, slot, true);
        let rows = entry.rows as u32;
        self.entries.push(entry);
        copied.map(|()| Some(rows))
    }

    /// Keeps the first `rows` rows that a full prefill of this voice just wrote in `slot`.
    pub fn store(&mut self, rt: &mut dyn PacketRuntime, clip: &Clip, slot: u32, rows: usize) {
        if self.kv.is_empty() || rows == 0 || rows > Self::MAX_ROWS || self.contains(clip) {
            return;
        }
        // Runtime tensors are never freed: a full cache reuses its oldest entry's.
        let state = if self.entries.len() < Self::VOICES {
            match rt.create_tensor(self.kv.len() * 2 * Self::MAX_ROWS * self.row_bytes) {
                Ok(t) => t,
                Err(e) => {
                    tracing::warn!(error = %e, "tts: voice prefix not cached");
                    if self.entries.is_empty() {
                        return;
                    }
                    self.entries.remove(0).state
                }
            }
        } else {
            self.entries.remove(0).state
        };
        let entry = Prefix {
            key: clip.key,
            state,
            rows,
        };
        match self.copy(rt, &entry, slot, false) {
            Ok(()) => self.entries.push(entry),
            Err(e) => tracing::warn!(error = %e, "tts: voice prefix not cached"),
        }
    }
}
