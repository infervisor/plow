//! Ahead-of-time plan of what persists on the device: the cache layout and how many sequence
//! slots fit beside the weights. Memory inside one program belongs to the device compiler; the
//! plan budgets it per prefill bucket and the compile confirms the fit.

use super::hlo::{Elem, Ty};
use crate::config::Cfg;

const GIB: u64 = 1 << 30;

/// Memory a v6e offers one program (weights + state + temporaries), as its compiler reports it.
pub const V6E_USABLE: u64 = (31.24 * GIB as f64) as u64;

/// Usable per-chip HBM available to one TPU program, derived from `spec.mem.capacity`.
pub fn usable_bytes_for(spec: &hwspec::GpuSpec) -> u64 {
    match spec.arch {
        hwspec::Arch::TpuV6e => V6E_USABLE,
        _ => (spec.mem.capacity.0 as f64 * (31.24 / 32.0)) as u64,
    }
}

/// Temporaries of a prefill program per chunk row, measured on the 128-expert routed decoder
/// with a hidden size of 2816 (512 rows: 0.44-0.56 GiB, 1024 rows: 0.85-1.19 GiB). An estimate
/// for other geometries until their own compiles are recorded.
pub const PREFILL_ROW_TEMPORARIES: u64 = 1258 << 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvLayer {
    pub kv_heads: u32,
    pub head_dim: u32,
    /// Attends the whole context; otherwise a sliding window held in a ring.
    pub full: bool,
}

/// The layers that own a cache, in order.
pub(crate) fn kv_layers(cfg: &Cfg) -> Vec<KvLayer> {
    (0..cfg.layers as usize)
        .filter(|&l| !cfg.kv_is_shared(l))
        .map(|l| {
            let full = cfg.is_full[l];
            KvLayer {
                kv_heads: if full { cfg.kvh_full } else { cfg.kvh_slide },
                head_dim: if full { cfg.hd_full } else { cfg.hd_slide },
                full,
            }
        })
        .collect()
}

/// Rows of a sliding layer's ring: power-of-two holding `window + widest_chunk - 1` rows so a
/// prefill chunk never overwrites ring entries its own earlier rows still read.
pub fn ring_rows(window: u32, widest_chunk: u32) -> u32 {
    if window == 0 {
        return 0;
    }
    let need = window
        .saturating_add(widest_chunk.max(1))
        .saturating_sub(1);
    need.checked_next_power_of_two()
        .unwrap_or(1u32 << 31)
}

fn cap(layer: &KvLayer, ring: u32, ctx: u32) -> u32 {
    if layer.full {
        ctx
    } else {
        ring
    }
}

/// Bytes one slot holds: K and V heads of every layer, 8-bit elements plus an f32 scale per
/// (head, row).
pub fn slot_bytes(layers: &[KvLayer], ring: u32, ctx: u32) -> u64 {
    layers
        .iter()
        .map(|l| 2 * l.kv_heads as u64 * cap(l, ring, ctx) as u64 * (l.head_dim as u64 + 4))
        .sum()
}

pub fn prefill_temporaries(rows: u32) -> u64 {
    rows as u64 * PREFILL_ROW_TEMPORARIES
}

/// The most slots that fit beside the weights and the widest prefill bucket's temporaries.
pub fn max_slots(usable: u64, weights: u64, slot: u64, widest_prefill: u32) -> Option<u32> {
    if slot == 0 {
        return None;
    }
    let used = weights.checked_add(prefill_temporaries(widest_prefill))?;
    let room = usable.checked_sub(used)?;
    u32::try_from(room / slot).ok().filter(|&s| s > 0)
}

/// Every persistent tensor, in argument order: each layer's cache (K heads then V heads), then
/// each layer's scales. All programs of a set take exactly these.
pub fn state(layers: &[KvLayer], slots: u32, ring: u32, ctx: u32) -> Vec<(String, Ty)> {
    let dims = |l: &KvLayer| {
        [
            slots as i64,
            2 * l.kv_heads as i64,
            cap(l, ring, ctx) as i64,
        ]
    };
    let caches = layers.iter().enumerate().map(|(i, l)| {
        let [s, h, r] = dims(l);
        (
            format!("kv.c.{i}"),
            Ty::new(Elem::F8E4M3B11Fnuz, &[s, h, r, l.head_dim as i64]),
        )
    });
    let scales = layers
        .iter()
        .enumerate()
        .map(|(i, l)| (format!("kv.s.{i}"), Ty::new(Elem::F32, &dims(l))));
    caches.chain(scales).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 30 layers, every sixth full: the 128-expert routed decoder the measurements are from.
    fn routed_decoder() -> Vec<KvLayer> {
        (0..30)
            .map(|l| {
                if l % 6 == 5 {
                    KvLayer {
                        kv_heads: 2,
                        head_dim: 512,
                        full: true,
                    }
                } else {
                    KvLayer {
                        kv_heads: 8,
                        head_dim: 256,
                        full: false,
                    }
                }
            })
            .collect()
    }

    const WEIGHTS: u64 = (23.57 * GIB as f64) as u64;

    #[test]
    fn ring_holds_the_window_and_a_chunk() {
        assert_eq!(ring_rows(1024, 1024), 2048);
        assert_eq!(ring_rows(1024, 128), 2048);
        assert_eq!(ring_rows(1024, 2048), 4096);
        assert_eq!(ring_rows(512, 1), 512);
        assert_eq!(ring_rows(0, 128), 0);
        assert_eq!(max_slots(V6E_USABLE, 0, 0, 128), None);
    }

    #[test]
    fn slot_bytes_match_the_built_sets() {
        let l = routed_decoder();
        let mib = |ctx| (slot_bytes(&l, 2048, ctx) as f64 / (1 << 20) as f64).round() as u64;
        assert_eq!((mib(8192), mib(12288), mib(16384)), (284, 324, 364));
    }

    #[test]
    fn slots_and_bucket_trade_as_measured_on_the_device() {
        let slot = slot_bytes(&routed_decoder(), 2048, 12288);
        // compiled: 20 slots with 1024-row chunks, 23 slots with 256-row chunks
        assert!(max_slots(V6E_USABLE, WEIGHTS, slot, 1024).unwrap() >= 20);
        assert!(max_slots(V6E_USABLE, WEIGHTS, slot, 256).unwrap() >= 23);
        // refused by the compiler: 23 slots with 512-row or 1024-row chunks
        assert!(max_slots(V6E_USABLE, WEIGHTS, slot, 512).unwrap() < 23);
        assert!(max_slots(V6E_USABLE, WEIGHTS, slot, 1024).unwrap() < 23);
        assert_eq!(max_slots(V6E_USABLE, V6E_USABLE, slot, 128), None);
    }

    #[test]
    fn state_lists_caches_then_scales_at_full_capacity() {
        let s = state(&routed_decoder(), 20, 2048, 12288);
        assert_eq!(s.len(), 60);
        assert_eq!(s[0].0, "kv.c.0");
        assert_eq!(s[0].1.to_string(), "tensor<20x16x2048x256xf8E4M3B11FNUZ>");
        assert_eq!(s[5].1.to_string(), "tensor<20x4x12288x512xf8E4M3B11FNUZ>");
        assert_eq!(s[30].0, "kv.s.0");
        assert_eq!(s[35].1.to_string(), "tensor<20x4x12288xf32>");
    }
}
