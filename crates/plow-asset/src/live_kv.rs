use crate::program::{Packet, Program};
use crate::splitk::ProjectionAccess;
use packet::dev::{DevInst64, DevOp, ROPE_PAIR_HALF, TENSOR_NONE16};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub const SECTION: &str = "live_kv";
type Result<T> = std::result::Result<T, String>;
fn require(ok: bool, reason: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(format!("live KV manifest: {reason}"))
    }
}
/// Valid sliding-window KV ring stride: either a power of two (bitmask `& (stride - 1)`)
/// or a non-power-of-two multiple of 64 (modulo wrap aligned to 32-row KV blocks and 64-row
/// prefill attention tiles so no tile straddles the ring wrap).
#[inline]
pub fn valid_sliding_stride(stride: u32) -> bool {
    stride > 0 && (stride.is_power_of_two() || stride % 64 == 0)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cache {
    pub pair: [u16; 2],
    // E4M3 bytes with per-row F32 scales; absent means BF16 cache elements.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scales: Option<[u16; 2]>,
    pub heads: u32,
    pub hd: u32,
    pub stride: u32,
    pub window: u32,
    pub mask: u32,
    /// Row layout: [`LAYOUT_HEAD_MAJOR`] or [`LAYOUT_ROW_INTERLEAVED`], declared by the cache
    /// writer (`QwenHeadNormRope` i7).
    #[serde(default, skip_serializing_if = "is_head_major")]
    pub layout: u32,
}
/// `[slot][head][stride][hd]`.
pub const LAYOUT_HEAD_MAJOR: u32 = 0;
/// `[slot][stride][head][hd]`: one position's heads are contiguous, so a slot's live rows are
/// one prefix of its extent (the live-KV allocator charges `heads * hd` bytes per row).
pub const LAYOUT_ROW_INTERLEAVED: u32 = 1;
fn is_head_major(layout: &u32) -> bool {
    *layout == LAYOUT_HEAD_MAJOR
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Map {
    pub handle: u32,
    pub pair: [u16; 2],
}
/// Minimum slack rows past `window` for a scratch-prefill sliding ring (`spec k_max = 7` + 1),
/// matching the Lean `kv_ring.v1` Schema 3 contract.
pub const SLIDING_SCRATCH_MIN_SLACK: u32 = 8;

/// Layer-shared transient FP8-KV scratch written by sliding prefill `HeadNormRopeFp8`
/// (`act.pf.sk/sv`, `act.pf.sks/svs`) instead of the persistent sliding rings. Sliding
/// `FlashPrefillFp8` reads older positions from the persistent ring and current-chunk positions
/// from this scratch, and the runtime commits only the last `min(qlen, ring)` rows per request
/// back into the persistent ring after attention finishes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KvScratch {
    pub pair: [u16; 2],
    pub scales: [u16; 2],
    pub heads: u32,
    pub hd: u32,
    pub rows: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub version: u32,
    pub n_cu: u32,
    pub batch: u32,
    pub max_ctx: u32,
    pub position: u16,
    pub kv_length: u16,
    /// Span-mode decode (`PLOW_EMIT_SPAN_VERIFY`): `in.rowslot`, the per-row KV slot map every
    /// decode cache writer takes in t7 and every decode reader in j1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_slot: Option<u16>,
    /// Transient layer-shared FP8-KV scratch for sliding prefill (`PLOW_SLIDING_PREFILL_SCRATCH`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_scratch: Option<KvScratch>,
    pub caches: Vec<Cache>,
    pub maps: Vec<Map>,
    pub programs: Vec<String>,
    pub splitk: Vec<ProjectionAccess>,
}

pub fn program_digest(p: &Program<'_>) -> String {
    let mut h = Sha256::new();
    h.update(b"plow-live-kv-program-v1");
    for v in [
        p.rows,
        p.role.is_packed_sibling() as u32,
        p.n_counter,
        p.l2_domains,
    ] {
        h.update(v.to_le_bytes());
    }
    h.update((p.insts.len() as u64).to_le_bytes());
    for d in p.insts {
        h.update(d.op.to_le_bytes());
        h.update(d.blocks.to_le_bytes());
        for x in d.fj {
            h.update(x.to_le_bytes());
        }
        for x in d.t {
            h.update(x.to_le_bytes());
        }
        for x in d.i {
            h.update(x.to_le_bytes());
        }
    }
    for table in [p.stream, p.gq_stream] {
        h.update((table.len() as u64).to_le_bytes());
        for e in table {
            for x in [e.inst, e.slice, e.wait_ofs, e.succ_ofs] {
                h.update(x.to_le_bytes());
            }
            for x in [e.wait_len, e.succ_len, e.flags, e.seg] {
                h.update(x.to_le_bytes());
            }
        }
    }
    for table in [p.stream_ofs, p.stream_len, p.succs, p.gq_seg_ofs] {
        h.update((table.len() as u64).to_le_bytes());
        for x in table {
            h.update(x.to_le_bytes());
        }
    }
    h.update((p.waits.len() as u64).to_le_bytes());
    for w in p.waits {
        h.update(w.id.to_le_bytes());
        h.update(w.threshold.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

// Compiler-only extraction. Runtime validation below uses the declared geometry.
pub fn emit(packet: &Packet<'_>) -> Result<Manifest> {
    let widest = packet.programs.last().ok_or("missing decode program")?;
    let handle = |name| {
        packet
            .tensors
            .iter()
            .position(|t| t.name == name)
            .and_then(|i| u16::try_from(i).ok())
            .filter(|&i| i != TENSOR_NONE16)
            .ok_or("missing runtime tensor")
    };
    let position = handle("in.pos")?;
    let max_ctx = u32::try_from(packet.tensors[position as usize].bytes / 4)
        .map_err(|_| "context overflow")?;
    let mut caches: Vec<Cache> = Vec::new();
    for c in widest
        .insts
        .iter()
        .filter_map(|d| match DevOp::from_u16(d.op) {
            Some(DevOp::FlashDecode | DevOp::FlashDecodeFp8) => Some(Cache {
                pair: [d.t[3], d.t[4]],
                scales: (d.op == DevOp::FlashDecodeFp8 as u16).then_some([d.t[6], d.t[7]]),
                heads: d.i[2],
                hd: d.i[6],
                stride: d.i[3],
                window: d.i[4],
                mask: d.i[7],
                layout: widest
                    .insts
                    .iter()
                    .find(|w| w.op == DevOp::QwenHeadNormRope as u16 && w.t[0] == d.t[3])
                    .map_or(LAYOUT_HEAD_MAJOR, |w| w.i[7]),
            }),
            Some(DevOp::Qwen4Qsa) if d.i[5] == 4 => Some(Cache {
                pair: [d.t[2], d.t[3]],
                scales: None,
                heads: d.i[2],
                hd: 256,
                stride: d.i[3],
                window: 0,
                mask: u32::MAX,
                layout: widest
                    .insts
                    .iter()
                    .find(|w| w.op == DevOp::QwenHeadNormRope as u16 && w.t[0] == d.t[2])
                    .map_or(LAYOUT_HEAD_MAJOR, |w| w.i[7]),
            }),
            _ => None,
        })
    {
        // KV sharing (Gemma-4 E-series): later layers read an earlier layer's cache with the same
        // geometry. A second reader with different geometry stays and fails validation.
        if !caches.contains(&c) {
            caches.push(c);
        }
    }
    let mut maps = Vec::new();
    for g in packet
        .generated
        .iter()
        .filter(|g| g.kind == packet::rope::GEN_TMAP_KV_PAIR)
    {
        maps.push(Map {
            handle: g.tensor,
            pair: [
                u16::try_from(g.aux).map_err(|_| "map handle overflow")?,
                u16::try_from(g.scale).map_err(|_| "map handle overflow")?,
            ],
        });
    }
    let kv_scratch = if let (Ok(sk), Ok(sv), Ok(sks), Ok(svs)) = (
        handle("act.pf.sk"),
        handle("act.pf.sv"),
        handle("act.pf.sks"),
        handle("act.pf.svs"),
    ) {
        let slide = caches
            .iter()
            .find(|c| c.window > 0 && c.stride < max_ctx)
            .ok_or("kv_scratch requires at least one sliding cache")?;
        let denom = u64::from(slide.heads)
            .checked_mul(u64::from(slide.hd))
            .filter(|&d| d > 0)
            .ok_or("kv_scratch geometry overflow")?;
        let sk_bytes = packet.tensors[sk as usize].bytes;
        require(sk_bytes % denom == 0, "kv_scratch extent alignment")?;
        let rows = u32::try_from(sk_bytes / denom).map_err(|_| "kv_scratch rows overflow")?;
        Some(KvScratch {
            pair: [sk, sv],
            scales: [sks, svs],
            heads: slide.heads,
            hd: slide.hd,
            rows,
        })
    } else {
        None
    };
    let splitk = crate::splitk::validate(packet)?.map_or_else(Vec::new, |p| p.access);
    let m = Manifest {
        version: if caches.iter().any(|c| c.scales.is_some()) {
            2
        } else {
            1
        },
        n_cu: packet.n_cu,
        batch: widest.rows,
        max_ctx,
        position,
        kv_length: handle("in.kvlen")?,
        row_slot: handle("in.rowslot").ok(),
        kv_scratch,
        caches,
        maps,
        programs: packet.programs.iter().map(program_digest).collect(),
        splitk,
    };
    m.validate(packet)?;
    Ok(m)
}

impl Manifest {
    /// Whether the full-attention caches (no window) keep head-interleaved rows
    /// ([`LAYOUT_ROW_INTERLEAVED`]); `None` when they disagree. `Some(false)` with no full cache.
    pub fn full_rows_interleaved(&self) -> Option<bool> {
        let mut full = self.caches.iter().filter(|c| c.window == 0);
        let first = full.next().map_or(LAYOUT_HEAD_MAJOR, |c| c.layout);
        full.all(|c| c.layout == first)
            .then_some(first == LAYOUT_ROW_INTERLEAVED)
    }

    pub fn validate(&self, packet: &Packet<'_>) -> Result<()> {
        require(
            self.version
                == if self.caches.iter().any(|c| c.scales.is_some()) {
                    2
                } else {
                    1
                }
                && self.n_cu == packet.n_cu
                && self.n_cu > 0
                && !packet.tp,
            "version, grid or TP mismatch",
        )?;
        require(
            packet.prefill_count < packet.programs.len()
                && self.batch > 0
                && self.max_ctx >= self.batch
                && packet.programs.last().is_some_and(|p| p.rows == self.batch),
            "invalid batch/context",
        )?;
        require(
            self.programs.len() == packet.programs.len()
                && self
                    .programs
                    .iter()
                    .zip(packet.programs)
                    .all(|(digest, p)| *digest == program_digest(p)),
            "program identity mismatch",
        )?;
        let proof = crate::splitk::validate(packet)?;
        require(
            proof.as_ref().map_or(&[][..], |p| p.access.as_slice()) == self.splitk,
            "splitK access proof mismatch",
        )?;
        let tensor = |h: u16| {
            packet
                .tensors
                .get(h as usize)
                .filter(|_| h != TENSOR_NONE16)
                .ok_or("invalid tensor handle")
        };
        require(
            self.position != self.kv_length
                && tensor(self.position)?.name == "in.pos"
                && tensor(self.position)?.bytes == self.max_ctx as u64 * 4
                && tensor(self.kv_length)?.name == "in.kvlen"
                && tensor(self.kv_length)?.bytes == self.batch as u64 * 4,
            "runtime position/length extent",
        )?;
        if let Some(h) = self.row_slot {
            require(
                h != self.position
                    && h != self.kv_length
                    && tensor(h)?.name == "in.rowslot"
                    && tensor(h)?.bytes == self.batch as u64 * 4
                    && !tensor(h)?.initialized,
                "runtime row-slot extent",
            )?;
        }
        let mut caches = BTreeMap::new();
        let mut handles = BTreeSet::new();
        let mut scales = BTreeMap::new();
        for c in &self.caches {
            require(
                c.pair[0] != c.pair[1]
                    && !c.pair.contains(&self.position)
                    && !c.pair.contains(&self.kv_length)
                    && c.heads > 0
                    && matches!(c.hd, 64 | 128 | 256 | 512)
                    && c.stride > 0
                    && match c.layout {
                        LAYOUT_HEAD_MAJOR => true,
                        LAYOUT_ROW_INTERLEAVED => c.scales.is_none() && c.window == 0,
                        _ => false,
                    }
                    && if c.window == 0 {
                        c.stride == self.max_ctx && c.mask == u32::MAX
                    } else {
                        valid_sliding_stride(c.stride)
                            && c.window <= c.stride
                            && c.mask == c.stride - 1
                    },
                "cache geometry",
            )?;
            let bytes = (self.batch as u64)
                .checked_mul(c.heads as u64)
                .and_then(|v| v.checked_mul(c.stride as u64))
                .and_then(|v| v.checked_mul(c.hd as u64 * if c.scales.is_some() { 1 } else { 2 }))
                .ok_or("cache extent overflow")?;
            for &h in &c.pair {
                require(
                    handles.insert(h) && tensor(h)?.bytes == bytes && !tensor(h)?.initialized,
                    "cache alias/extent/initialization",
                )?;
            }
            if let Some(pair) = c.scales {
                let scale_bytes = bytes / u64::from(c.hd) * 4;
                for (h, cache) in pair.into_iter().zip(c.pair) {
                    require(
                        h != self.position
                            && h != self.kv_length
                            && handles.insert(h)
                            && tensor(h)?.bytes == scale_bytes
                            && !tensor(h)?.initialized
                            && scales.insert(h, cache).is_none(),
                        "scale alias/extent/initialization",
                    )?;
                }
            }
            require(caches.insert(c.pair, c).is_none(), "duplicate cache")?;
        }
        require(!caches.is_empty(), "no declared cache")?;
        let mut scratch_handles = BTreeSet::new();
        let mut sliding_handles = BTreeSet::new();
        for c in &self.caches {
            if c.window > 0 && c.stride < self.max_ctx {
                sliding_handles.insert(c.pair[0]);
                sliding_handles.insert(c.pair[1]);
                if let Some(sc) = c.scales {
                    sliding_handles.insert(sc[0]);
                    sliding_handles.insert(sc[1]);
                }
            }
        }
        if let Some(ks) = self.kv_scratch {
            require(
                packet.prefill_count > 0 && !sliding_handles.is_empty(),
                "kv_scratch requires prefill programs and sliding caches",
            )?;
            let max_pf_rows = packet.programs[..packet.prefill_count]
                .iter()
                .map(|p| p.rows)
                .max()
                .unwrap_or(0);
            require(
                ks.heads > 0 && matches!(ks.hd, 64 | 128 | 256 | 512) && ks.rows >= max_pf_rows,
                "kv_scratch geometry",
            )?;
            let kv_bytes = u64::from(ks.heads)
                .checked_mul(u64::from(ks.rows))
                .and_then(|v| v.checked_mul(u64::from(ks.hd)))
                .ok_or("kv_scratch extent overflow")?;
            let sc_bytes = u64::from(ks.heads)
                .checked_mul(u64::from(ks.rows))
                .and_then(|v| v.checked_mul(4))
                .ok_or("kv_scratch scale extent overflow")?;
            for (h, name, bytes) in [
                (ks.pair[0], "act.pf.sk", kv_bytes),
                (ks.pair[1], "act.pf.sv", kv_bytes),
                (ks.scales[0], "act.pf.sks", sc_bytes),
                (ks.scales[1], "act.pf.svs", sc_bytes),
            ] {
                let t = tensor(h)?;
                require(
                    h != self.position
                        && h != self.kv_length
                        && self.row_slot != Some(h)
                        && !handles.contains(&h)
                        && scratch_handles.insert(h)
                        && t.name == name
                        && t.bytes == bytes
                        && !t.initialized,
                    "kv_scratch handle/extent/initialization",
                )?;
            }
            for c in self
                .caches
                .iter()
                .filter(|c| c.window > 0 && c.stride < self.max_ctx)
            {
                require(
                    c.scales.is_some()
                        && c.heads == ks.heads
                        && c.hd == ks.hd
                        && c.layout == LAYOUT_HEAD_MAJOR,
                    "kv_scratch requires uniform FP8-KV head-major sliding caches",
                )?;
            }
        }
        let mut patched = BTreeSet::new();
        let widest = packet.programs.last().ok_or("missing widest program")?;
        for &pc in packet.kv_row_insts {
            let d = widest
                .insts
                .get(pc as usize)
                .ok_or("KV row patch out of range")?;
            require(
                patched.insert(pc)
                    && matches!(
                        DevOp::from_u16(d.op),
                        Some(DevOp::HeadNormRope | DevOp::HeadNormRopeFp8)
                    )
                    && self.caches.iter().any(|c| c.pair.contains(&d.t[0])),
                "KV row patch must target a declared cache writer",
            )?;
        }
        let mut maps = BTreeMap::new();
        for m in &self.maps {
            require(
                caches.contains_key(&m.pair)
                    && m.handle < TENSOR_NONE16 as u32
                    && !handles.contains(&(m.handle as u16))
                    && maps.insert(m.handle, m.pair).is_none(),
                "map alias or pair",
            )?;
        }
        let mut generated_maps = BTreeMap::new();
        for g in packet.generated {
            require(
                g.kind <= packet::rope::GEN_TMAP_KV_PAIR,
                "unknown generator access contract",
            )?;
            require(
                !handles.iter().any(|&h| u32::from(h) == g.tensor),
                "generated cache contents",
            )?;
            if g.kind == packet::rope::GEN_TMAP_KV_PAIR {
                let pair = *maps.get(&g.tensor).ok_or("undeclared KV map")?;
                let c = caches[&pair];
                let box_rows = if g.factor == 0.0 {
                    32
                } else if g.factor.is_finite() && g.factor.fract() == 0.0 {
                    g.factor as u32
                } else {
                    0
                };
                require(
                    c.scales.is_none()
                        && g.aux == u32::from(pair[0])
                        && g.scale == u32::from(pair[1])
                        && g.ctx == c.stride
                        && g.hd == c.hd
                        && g.frac == c.heads as f64
                        && g.low == c.layout as f64
                        && matches!(box_rows, 16 | 32 | 64)
                        && c.stride % box_rows == 0
                        && tensor(g.tensor as u16)?.bytes == 256
                        && generated_maps.insert(g.tensor, pair).is_none(),
                    "KV map geometry",
                )?;
            } else if maps.contains_key(&g.tensor) {
                return Err("non-KV generator aliases a KV map".into());
            } else if matches!(
                g.kind,
                packet::rope::GEN_TMAP_BF16 | packet::rope::GEN_TMAP_E4M3
            ) {
                require(
                    !handles.iter().any(|&h| u32::from(h) == g.aux),
                    "unaudited indirect cache access",
                )?;
            }
        }
        require(generated_maps == maps, "missing generated KV map")?;
        for (pi, p) in packet.programs.iter().enumerate() {
            let prefill = p.role.is_prefill_side();
            require(
                !p.role.is_packed_sibling() && p.rows > 0 && p.rows <= self.max_ctx,
                "program row contract",
            )?;
            let mut reads = BTreeSet::new();
            let mut writes = BTreeSet::new();
            let mut slide_fa_pcs = Vec::new();
            let mut slide_fa_pairs = BTreeSet::new();
            let mut scratch_wk = Vec::new();
            let mut scratch_wv = Vec::new();
            // Only staged writers, proven in segment order, may repeat; the loader also requires
            // the packed-prefill manifest to declare `stage_rows` for them.
            let stages = if prefill {
                crate::packed_prefill::repeated_writers(p)
                    .map_err(|e| format!("cache writer contract: {e}"))?
            } else {
                Vec::new()
            };
            let staged = |pc: usize| stages.get(pc).copied().unwrap_or(false);
            for (pc, d) in p.insts.iter().enumerate() {
                let op = DevOp::from_u16(d.op).ok_or("unknown opcode access contract")?;
                direct_operands(op, d, packet).map_err(|e| format!("{e}: {op:?}"))?;
                if prefill {
                    if let Some(ks) = self.kv_scratch {
                        let touches_scratch = d.t.iter().any(|h| scratch_handles.contains(h));
                        if touches_scratch {
                            require(
                                op == DevOp::HeadNormRopeFp8
                                    && ((d.t[0] == ks.pair[0] && d.t[6] == ks.scales[0])
                                        || (d.t[0] == ks.pair[1] && d.t[6] == ks.scales[1]))
                                    && d.i[0] == p.rows
                                    && d.i[1] == ks.heads
                                    && d.i[2] == ks.hd
                                    && d.i[3] == 0
                                    && d.i[5] == 0
                                    && d.i[6] == 0
                                    && d.i[7] == 0
                                    && d.fj[1] == ks.rows
                                    && d.fj[2] == u32::MAX
                                    && d.t[5] == self.position
                                    && d.t[7] == TENSOR_NONE16
                                    && !d.t[1..6].iter().any(|h| scratch_handles.contains(h)),
                                "kv_scratch writer contract",
                            )?;
                            if d.t[0] == ks.pair[0] {
                                scratch_wk.push(pc);
                            } else {
                                scratch_wv.push(pc);
                            }
                        }
                    }
                } else if self.kv_scratch.is_some() {
                    require(
                        !d.t.iter().any(|h| scratch_handles.contains(h)),
                        "decode program must not access kv_scratch",
                    )?;
                }
                if matches!(
                    op,
                    DevOp::FlashDecode
                        | DevOp::FlashPrefill
                        | DevOp::FlashDecodeFp8
                        | DevOp::FlashPrefillFp8
                ) {
                    let pair = [d.t[3], d.t[4]];
                    let c = caches.get(&pair).ok_or("undeclared attention cache pair")?;
                    let qh = d.i[if prefill { 2 } else { 1 }];
                    require(qh > 0 && qh % c.heads == 0, "invalid query grouping")?;
                    let fp8 = c.scales.is_some();
                    // devgen PLOW_DECODE_HNR_FOLD: t7 is the layer's fold descriptor and this
                    // packet writes both halves' new rows at pos[b] (HeadNormRope's address).
                    let hnr_fold = !prefill
                        && op == DevOp::FlashDecode
                        && !fp8
                        && c.layout == LAYOUT_HEAD_MAJOR
                        && c.hd == 128
                        && d.t[7] != TENSOR_NONE16
                        && tensor(d.t[7]).is_ok_and(|t| {
                            t.name.starts_with("in.hnr_fold.desc.")
                                && t.bytes == 44
                                && t.initialized
                        });
                    let valid = if prefill {
                        op == if fp8 {
                            DevOp::FlashPrefillFp8
                        } else {
                            DevOp::FlashPrefill
                        } && match c.scales {
                            Some(scales) => d.t[6..8] == scales,
                            None => {
                                d.t[6] == TENSOR_NONE16
                                    && (d.t[7] == TENSOR_NONE16
                                        || maps.get(&u32::from(d.t[7])) == Some(&pair))
                            }
                        } && d.i[0] == p.rows
                            && d.i[1] == p.rows
                            && d.i[3] == c.heads
                            && d.i[4] == 0
                            && d.i[5] == c.window
                            && d.i[6] == c.hd
                            && d.fj[1] == c.stride
                            && d.fj[2] == c.mask
                    } else {
                        op == if fp8 {
                            DevOp::FlashDecodeFp8
                        } else {
                            DevOp::FlashDecode
                        } && d.t[5] == self.kv_length
                            && match c.scales {
                                Some(scales) => d.t[6..8] == scales,
                                None => {
                                    (d.t[7] == TENSOR_NONE16 || hnr_fold)
                                        && crate::mixed_step::validate_decode_slot_tensor(
                                            d.t[6],
                                            p.rows,
                                            tensor(d.t[6]).ok().map(|slot_map| {
                                                crate::mixed_step::TensorContract {
                                                    name: slot_map.name,
                                                    bytes: slot_map.bytes,
                                                    initialized: slot_map.initialized,
                                                }
                                            }),
                                        )
                                        .is_ok()
                                }
                            }
                            && d.i[0] == p.rows
                            && (d.i[2], d.i[6], d.i[3], d.i[4], d.i[7])
                                == (c.heads, c.hd, c.stride, c.window, c.mask)
                            && (!fp8
                                || match self.row_slot {
                                    Some(rs) => d.fj[2] == u32::from(rs),
                                    None => d.fj[2] == 0 || (d.fj[2] >> 16) != 0,
                                })
                    };
                    // A repeated reader of one pair is KV sharing (Gemma-4 E-series), same geometry.
                    require(valid, "attention reader contract")?;
                    if hnr_fold {
                        require(
                            writes.insert(pair[0]) && writes.insert(pair[1]),
                            "cache writer contract",
                        )?;
                    }
                    if prefill
                        && self.kv_scratch.is_some()
                        && c.window > 0
                        && c.stride < self.max_ctx
                    {
                        require(
                            op == DevOp::FlashPrefillFp8
                                && d.t[5] != TENSOR_NONE16
                                && packet::dev::flash_nsplit(d.i[7]) == 1
                                && slide_fa_pairs.insert(pair),
                            "kv_scratch sliding attention contract (fused single-split, no KV sharing/staging)",
                        )?;
                        slide_fa_pcs.push(pc);
                    }
                    reads.insert(pair);
                } else if op == DevOp::Qwen4Qsa && d.i[5] == 4 {
                    let pair = [d.t[2], d.t[3]];
                    let c = caches
                        .get(&pair)
                        .ok_or("undeclared QSA attention cache pair")?;
                    let qh = d.i[1];
                    require(qh > 0 && qh % c.heads == 0, "invalid QSA query grouping")?;
                    let valid = c.scales.is_none()
                        && d.i[0] == p.rows
                        && d.i[4] == u32::from(prefill)
                        && (d.i[2], 256, d.i[3], 0, u32::MAX)
                            == (c.heads, c.hd, c.stride, c.window, c.mask)
                        && d.t[5]
                            == if prefill {
                                self.position
                            } else {
                                self.kv_length
                            };
                    require(valid, "QSA attention reader contract")?;
                    reads.insert(pair);
                }
                let span = (op == DevOp::FlashPrefillFp8)
                    .then(|| packet::dev::flash_span(d.i[7]))
                    .flatten();
                // `direct_operands` bounded the fold handles, so the narrowing is exact.
                let fold = fold_handles(op, d);
                for (slot, h) in
                    d.t.iter()
                        .copied()
                        .enumerate()
                        .chain(span.map(|h| (8, h)))
                        .chain(fold.iter().map(|&h| (9, h as u16)))
                {
                    require(
                        h == TENSOR_NONE16 || (h as usize) < packet.tensors.len(),
                        "operand handle out of range",
                    )?;
                    require(
                        !maps.contains_key(&u32::from(h))
                            || (op == DevOp::FlashPrefill && slot == 7),
                        "map operand access",
                    )?;
                    if !handles.contains(&h) {
                        continue;
                    }
                    match op {
                        DevOp::FlashDecode
                        | DevOp::FlashPrefill
                        | DevOp::FlashDecodeFp8
                        | DevOp::FlashPrefillFp8
                            if slot == 3 || slot == 4 => {}
                        DevOp::Qwen4Qsa if d.i[5] == 4 && (slot == 2 || slot == 3) => {}
                        DevOp::FlashDecodeFp8 | DevOp::FlashPrefillFp8
                            if slot == 6 || slot == 7 => {}
                        DevOp::HeadNormRopeFp8 if slot == 6 => {
                            require(
                                scales.get(&h) == Some(&d.t[0]) && (writes.insert(h) || staged(pc)),
                                "scale writer contract",
                            )?;
                        }
                        // FUSED KV PAIR (devgen `fuse_kv`, i[7]=1): ONE HeadNormRope writes both
                        // halves of a layer's cache — k at slot 0, v here at slot 6, with v's
                        // source activation in slot 7. bf16 only: under fp8 slot 6 is the scale
                        // handle, which is why that arm above matches the fp8 opcode alone.
                        // The k half at slot 0 checks the shared immediates; this checks that the
                        // two halves are the SAME declared pair, and registers v's write so
                        // `cache access coverage` still sees every handle written exactly once.
                        DevOp::HeadNormRope if slot == 6 && d.i[7] == 1 => {
                            let c = self
                                .caches
                                .iter()
                                .find(|c| c.pair.contains(&h))
                                .ok_or("fused KV pair writer targets scale")?;
                            require(
                                c.scales.is_none()
                                    && c.pair.contains(&d.t[0])
                                    && d.t[0] != h
                                    && writes.insert(h),
                                "fused KV pair writer contract",
                            )?;
                        }
                        DevOp::HeadNormRope | DevOp::HeadNormRopeFp8 if slot == 0 => {
                            let c = self
                                .caches
                                .iter()
                                .find(|c| c.pair.contains(&h))
                                .ok_or("cache writer targets scale")?;
                            let encoding = match c.scales {
                                Some(pair) => {
                                    op == DevOp::HeadNormRopeFp8
                                        && scales.get(&d.t[6]) == Some(&h)
                                        && pair.contains(&d.t[6])
                                }
                                None => op == DevOp::HeadNormRope,
                            };
                            let legacy = pi + 1 == packet.programs.len()
                                && p.rows == 1
                                && packet.kv_row_insts.contains(&(pc as u32));
                            require(
                                encoding
                                    && c.layout == LAYOUT_HEAD_MAJOR
                                    && d.i[0] == p.rows
                                    && d.i[1] == c.heads
                                    && d.i[2] == c.hd
                                    && d.i[5]
                                        == if c.scales.is_none() && c.hd == 64 && h == c.pair[0] {
                                            ROPE_PAIR_HALF
                                        } else {
                                            0
                                        }
                                    && d.i[3] == 0
                                    && d.fj[1] == c.stride
                                    && d.fj[2] == c.mask
                                    && d.t[5] == self.position
                                    && (if d.i[7] == 1 {
                                        // fused KV pair: t[6]/t[7] are v's (cache, source);
                                        // the slot-6 arm above validates the cache half.
                                        op == DevOp::HeadNormRope && c.scales.is_none()
                                    } else {
                                        // Span mode: every decode FP8 writer carries the map.
                                        d.t[7]
                                            == match self.row_slot {
                                                Some(r)
                                                    if !prefill && op == DevOp::HeadNormRopeFp8 =>
                                                {
                                                    r
                                                }
                                                _ => TENSOR_NONE16,
                                            }
                                    })
                                    && (if prefill {
                                        d.i[6] == 0
                                    } else {
                                        d.i[6] == p.rows || (legacy && d.i[6] == 0)
                                    })
                                    && (writes.insert(h) || staged(pc)),
                                "cache writer contract",
                            )?;
                        }
                        // Qwen3.5 KV writer (devgen qwen35.rs `headnorm`, cache = true): t0 = the
                        // cache, t1 = source, t2 = gamma, t3/t4 = cos/sin, t5 = position,
                        // t6 = per-slot active flags; i0 = kv heads, i1 = hd, i2 = rotary dims,
                        // i3 = rows, i4 = per-slot row stride (the context: full attention only,
                        // no ring), i5 = normalize, i6 = prefill, i7 = the cache's layout. BF16
                        // cache, one writer per half.
                        DevOp::QwenHeadNormRope if slot == 0 => {
                            let c = self
                                .caches
                                .iter()
                                .find(|c| c.pair.contains(&h))
                                .ok_or("Qwen cache writer targets scale")?;
                            require(
                                c.scales.is_none()
                                    && c.window == 0
                                    && d.i[0] == c.heads
                                    && d.i[1] == c.hd
                                    && d.i[3] == p.rows
                                    && d.i[4] == c.stride
                                    && d.i[6] == u32::from(prefill)
                                    && d.i[7] == c.layout
                                    && d.t[5] == self.position
                                    && d.t[7] == TENSOR_NONE16
                                    && (writes.insert(h) || staged(pc)),
                                "Qwen cache writer contract",
                            )?;
                        }
                        _ => return Err("unsupported cache operand access".into()),
                    }
                }
            }
            if prefill && self.kv_scratch.is_some() {
                let segment = |pc: usize| {
                    p.gq_seg_ofs.windows(2).position(|w| {
                        p.gq_stream
                            .get(w[0] as usize..w[1] as usize)
                            .is_some_and(|e| e.iter().any(|x| x.inst as usize == pc))
                    })
                };
                require(
                    !slide_fa_pcs.is_empty()
                        && scratch_wk.len() == slide_fa_pcs.len()
                        && scratch_wv.len() == slide_fa_pcs.len(),
                    "kv_scratch writer/reader count mismatch",
                )?;
                let mut prev_fa: Option<usize> = None;
                for k in 0..slide_fa_pcs.len() {
                    let (r, w0, w1) = (
                        segment(slide_fa_pcs[k]),
                        segment(scratch_wk[k]),
                        segment(scratch_wv[k]),
                    );
                    require(
                        r.is_some()
                            && w0.is_some()
                            && w1.is_some()
                            && w0 < r
                            && w1 < r
                            && prev_fa.is_none_or(|prev| Some(prev) < w0 && Some(prev) < w1),
                        "kv_scratch segment ordering",
                    )?;
                    prev_fa = r;
                }
                let expected_direct_writes: BTreeSet<u16> =
                    handles.difference(&sliding_handles).copied().collect();
                require(
                    reads.len() == caches.len() && writes == expected_direct_writes,
                    "cache access coverage",
                )?;
            } else {
                require(
                    reads.len() == caches.len() && writes.len() == handles.len(),
                    "cache access coverage",
                )?;
            }
        }
        Ok(())
    }
}

/// Folded residual + RMSNorm prologue (devgen qwen35.rs `Fold::fields`, i[3] == 4): the residual
/// stream in (Gemv i[5], GemvGlu i[4]), an optional addend (i[6], 0 = none) and gamma (i[7])
/// ride in integer slots; the interpreter dereferences gamma without a NONE check.
fn fold_handles(op: DevOp, d: &DevInst64) -> Vec<u32> {
    let a = match op {
        DevOp::Gemv if d.i[3] == 4 => d.i[5],
        DevOp::GemvGlu if d.i[3] == 4 => d.i[4],
        _ => return Vec::new(),
    };
    let mut handles = vec![a, d.i[7]];
    if d.i[6] != 0 {
        handles.push(d.i[6]);
    }
    handles
}

fn direct_operands(op: DevOp, d: &DevInst64, packet: &Packet<'_>) -> Result<()> {
    match op {
        DevOp::Gemv | DevOp::GemvGlu if d.i[3] == 4 => {
            let k = u64::from(d.i[2]) * 2;
            let rows_k = u64::from(d.i[0]) * k;
            let extent = |h: u32, bytes: u64| {
                packet
                    .tensors
                    .get(h as usize)
                    .is_some_and(|t| t.bytes >= bytes)
            };
            let [a, gamma] = [fold_handles(op, d)[0], d.i[7]];
            require(
                extent(a, rows_k) && (d.i[6] == 0 || extent(d.i[6], rows_k)) && extent(gamma, k),
                "folded norm operands",
            )?;
        }
        DevOp::GemmFp8 | DevOp::GemmMedFp8 | DevOp::GemmSmallFp8 => {
            if d.i[6] == 0 && d.i[7] == 0 {
                return Ok(());
            }
            // The M=1 TMA path streams activations without a map and tiles weights at 64 rows.
            let m1 = op == DevOp::GemmFp8 && d.i[0] == 1 && d.i[6] == 0;
            require(d.i[6] != 0 || m1, "missing FP8 GEMM tensor-map operands")?;
            for (handle, source, rows) in [
                (d.i[6], d.t[1], u64::from(d.i[0]) + u64::from(d.i[4])),
                (d.i[7], d.t[2], u64::from(d.i[1])),
            ] {
                if handle == 0 && m1 {
                    continue;
                }
                let mut generators = packet.generated.iter().filter(|g| g.tensor == handle);
                let g = generators
                    .next()
                    .ok_or("missing FP8 GEMM tensor-map operands")?;
                require(
                    handle != 0
                        && handle < u32::from(TENSOR_NONE16)
                        && handle != u32::from(source)
                        && generators.next().is_none()
                        && g.kind == packet::rope::GEN_TMAP_E4M3
                        && g.aux == u32::from(source)
                        && g.hd == d.i[2]
                        && g.hd > 0
                        && g.hd % 128 == 0
                        && rows > 0
                        && rows <= u64::from(g.ctx)
                        && g.scale == if m1 { 64 } else { 128 }
                        && packet
                            .tensors
                            .get(handle as usize)
                            .is_some_and(|t| t.bytes == 128)
                        && packet
                            .tensors
                            .get(source as usize)
                            .is_some_and(|t| t.bytes >= u64::from(g.ctx) * u64::from(g.hd)),
                    "FP8 GEMM tensor-map operands disagree with direct operands",
                )?;
            }
            return Ok(());
        }
        DevOp::GemmGluFp8 => {
            if d.i[3] == 0 && d.i[6] == 0 && d.i[7] == 0 {
                return Ok(());
            }
            for (handle, source, rows) in [
                (d.i[6], d.t[1], u64::from(d.i[0])),
                (d.i[7], d.t[2], u64::from(d.i[1])),
                (d.i[3], d.t[5], u64::from(d.i[1])),
            ] {
                let mut generators = packet.generated.iter().filter(|g| g.tensor == handle);
                let g = generators
                    .next()
                    .ok_or("missing FP8 GLU tensor-map operands")?;
                require(
                    handle != 0
                        && handle < u32::from(TENSOR_NONE16)
                        && handle != u32::from(source)
                        && generators.next().is_none()
                        && g.kind == packet::rope::GEN_TMAP_E4M3
                        && g.aux == u32::from(source)
                        && g.hd == d.i[2]
                        && g.hd > 0
                        && g.hd % 128 == 0
                        && rows > 0
                        && rows <= u64::from(g.ctx)
                        && g.scale == 128
                        && packet
                            .tensors
                            .get(handle as usize)
                            .is_some_and(|t| t.bytes == 128)
                        && packet
                            .tensors
                            .get(source as usize)
                            .is_some_and(|t| t.bytes >= u64::from(g.ctx) * u64::from(g.hd)),
                    "FP8 GLU tensor-map operands disagree with direct operands",
                )?;
            }
            return Ok(());
        }
        DevOp::GemvGluFp8 => {
            return require(d.fj[2] == 0, "unaudited FP8 GLU folded operands");
        }
        DevOp::GemvFp8 | DevOp::QuantFp8 => return Ok(()),
        // The media-span extent (`i7` high half) is a `u32[rows]` operand outside `t`.
        DevOp::FlashPrefillFp8 => {
            if let Some(span) = packet::dev::flash_span(d.i[7]) {
                let t = packet
                    .tensors
                    .get(span as usize)
                    .ok_or("operand handle out of range")?;
                require(
                    !d.t.contains(&span) && !t.initialized && t.bytes >= u64::from(d.i[0]) * 4,
                    "media span operand",
                )?;
            }
        }
        // The kernel probes `table[id & (cap-1)]` and gathers `slab[row]`.
        DevOp::MmRowsBf16 => {
            let [rows, width, cap, slab_rows] = [d.i[0], d.i[1], d.i[2], d.i[3]].map(u64::from);
            let extent = |h: u16, bytes: Option<u64>| {
                packet
                    .tensors
                    .get(h as usize)
                    .zip(bytes)
                    .is_some_and(|(t, bytes)| t.bytes >= bytes)
            };
            require(
                cap.is_power_of_two()
                    && extent(d.t[0], rows.checked_mul(width * 2))
                    && extent(d.t[1], Some(rows * 4))
                    && extent(d.t[2], Some(cap * 8))
                    && extent(d.t[3], slab_rows.checked_mul(width * 2)),
                "multimodal row operands",
            )?;
        }
        _ => {}
    }
    require(
        matches!(
            op,
            DevOp::Nop
                | DevOp::RmsNorm
                | DevOp::RowRms
                | DevOp::HeadNormRope
                | DevOp::HeadNormRopeFp8
                | DevOp::Residual
                | DevOp::Glu
                | DevOp::GluPitched
                // Gemma-4 E-series per-layer input gate: activations only (gate, table, out).
                | DevOp::GluStrided
                | DevOp::Gemm
                | DevOp::GemmMed
                | DevOp::GemmSmall
                | DevOp::GemmWide
                | DevOp::GemmC5
                | DevOp::GemmNorm
                | DevOp::Gemv
                | DevOp::FlashPrefill
                | DevOp::FlashPrefillFp8
                | DevOp::FlashDecode
                | DevOp::FlashDecodeFp8
                | DevOp::FlashMerge
                | DevOp::NormResidual
                | DevOp::NormResidualNorm
                | DevOp::AddNorm
                | DevOp::GemmGlu
                | DevOp::GemvGlu
                | DevOp::GemvQkv
                | DevOp::GemvArgmax
                | DevOp::Embed
                // Speech embeddings: a token gather plus host overlay rows (by launch row) or a
                // learned position at a per-slot base. Neither names a cache or a generated map.
                | DevOp::EmbedOverlayBf16
                | DevOp::EmbedPosBf16
                | DevOp::EmbedFrameBf16
                | DevOp::SampleFishBf16
                | DevOp::GemvF32Out
                | DevOp::SampleSmallF32
                | DevOp::MmRowsBf16
                | DevOp::MmSpanExtent
                | DevOp::Argmax
                | DevOp::ArgmaxFin
                | DevOp::SoftCap
                | DevOp::ZeroF32
                | DevOp::GemmSplitK
                | DevOp::CastF32Bf16
                | DevOp::MoeRouter
                | DevOp::MoeRouterTopkPf
                | DevOp::MoeAlignPf
                | DevOp::MoeCombinePf
                | DevOp::MoeGluMx
                | DevOp::MoeDownMx
                | DevOp::MoeGluMxPf
                | DevOp::MoeDownMxPf
                // Gemma-4 26B-A4B MoE, decode (61-72) and grouped prefill (73-77).
                // Audited against the operand contracts in packet::dev: every one of these
                // reads and writes only hidden-state activations, routing metadata
                // (table/meta/row_token/row_partidx/row_gate/score) and expert weights
                // (`ewt`/`proj`/`est`). None names a KV cache pair, and none takes a
                // generated tensor map, so none can reach the cache the manifest guards.
                // Same class as the mxfp4 MoE ops listed above.
                | DevOp::MoeRouterGemma
                | DevOp::MoeExpertGluGemma
                | DevOp::MoeExpertDownGemma
                | DevOp::MoeCombineGemma
                | DevOp::MoeRouterGemmaScore
                | DevOp::MoeRouterGemmaScoreFast
                | DevOp::MoeRouterGemmaTopk
                | DevOp::MoeCombineNormGemma
                | DevOp::MoeExpertGluNormGemma
                | DevOp::MoeCombineResidNormGemma
                | DevOp::MoeRouterGemmaPf
                | DevOp::MoeAlignGemmaPf
                | DevOp::MoeGroupGluGemmaPf
                | DevOp::MoeGroupDownGemmaPf
                | DevOp::MoeCombineNormGemmaPf
                // FP8 twins: e4m3 activations (`xq8`/`fu8`) with f32 row scales
                // (`ascale`/`fscale`), routing metadata and e4m3 expert weights + f32 channel
                // scales (`ewt`/`est`). Same class: no KV pair, no generated tensor map.
                | DevOp::MoeExpertGluGemmaFp8
                | DevOp::MoeExpertDownGemmaFp8
                | DevOp::MoeGroupGluGemmaPfW8a8
                | DevOp::MoeGroupDownGemmaPfW8a8
                // Qwen3.5 Gated DeltaNet (136-146): activations, weights, the per-slot
                // `state.qwen.*` recurrent/conv state (slot-strided, never a declared pair),
                // `in.active` and `in.pos`. QwenHeadNormRope is the one that names a KV cache
                // (slot 0; the writer arm above audits it). None takes a generated tensor map.
                | DevOp::QwenGdnConv
                | DevOp::QwenGdnStep
                | DevOp::QwenGatedNorm
                | DevOp::QwenQGateSplit
                | DevOp::QwenSigmoidGate
                | DevOp::QwenRmsNorm
                | DevOp::QwenHeadNormRope
                | DevOp::QwenGdnConvPrefill
                | DevOp::QwenGdnQkvPrep
                | DevOp::QwenGdnGatePrep
                | DevOp::QwenGdnPrefill
                | DevOp::Qwen4Hc
                | DevOp::Qwen4Ple
                | DevOp::Qwen4Qsa
        ),
        "opcode has no audited direct-operand access contract",
    )
}

#[cfg(test)]
#[path = "live_kv_tests.rs"]
mod tests;
