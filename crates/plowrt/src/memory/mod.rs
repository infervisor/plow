//! §C Memory & weights — physical allocation, weight loading, KV paging, the
//! DMA plane (§M) and the tiered streamer (§N).

pub mod budget;
pub mod container;
pub mod dma;
pub mod kv;
pub mod kv_store;
pub mod pool;
pub mod prefix;
pub mod sram;
pub mod streamer;
pub mod tile_ref;
pub mod vmm;
pub mod weights;

/// Churn-aware device prefix-cache pressure estimator shared across `KvStore` (CUDA block-store
/// path) and `VmmKv` (AMD `SharedPrefix` / standalone VMM path).
///
/// A warm, healthy LRU cache naturally fills to 90–98% of its device cap without evicting active
/// prefixes. Raw `occupancy = used / (used + headroom)` alone cannot distinguish a quiescent warm
/// cache from an actively thrashing one. Above [`Self::WARM_QUIESCENT_CAP`], interpolate toward
/// full occupancy using the wall-clock-decayed rate of churn events (or immediately report full
/// occupancy while device-to-host spills are in flight).
#[derive(Default)]
pub(crate) struct ChurnPressure {
    last_at: Option<std::time::Instant>,
    prev_churn: u64,
    churn_ewma_per_s: f64,
}

impl ChurnPressure {
    pub(crate) const WARM_QUIESCENT_CAP: f64 = 0.60;
    pub(crate) const CHURN_HOT_PER_S: f64 = 2.0;
    const CHURN_CAP_PER_S: f64 = Self::CHURN_HOT_PER_S * 4.0;
    const CHURN_TAU_S: f64 = 2.0;
    /// Gaps longer than `5 * CHURN_TAU_S` (where `exp(-5) < 0.007`) indicate sparse/unpolled
    /// periods (e.g. quiet intervals with `queued == 0`). Re-baseline the counter window rather
    /// than attributing historical churn accumulated across the idle span to a fresh burst.
    const CHURN_STALE_S: f64 = Self::CHURN_TAU_S * 5.0;

    pub(crate) fn evaluate(
        &mut self,
        now: std::time::Instant,
        occupancy: f64,
        churn: u64,
        spilling_active: bool,
    ) -> f64 {
        let occupancy = occupancy.clamp(0.0, 1.0);
        if let Some(prev_at) = self.last_at {
            let dt = now.saturating_duration_since(prev_at).as_secs_f64();
            if dt > Self::CHURN_STALE_S {
                self.churn_ewma_per_s = 0.0;
                self.last_at = Some(now);
                self.prev_churn = churn;
            } else if dt >= 0.05 {
                let delta = churn.saturating_sub(self.prev_churn);
                let rate = (delta as f64 / dt).min(Self::CHURN_CAP_PER_S);
                let decay = (-dt / Self::CHURN_TAU_S).exp();
                let next = if rate > self.churn_ewma_per_s {
                    let attack_decay = decay * 0.5;
                    self.churn_ewma_per_s * attack_decay + rate * (1.0 - attack_decay)
                } else {
                    self.churn_ewma_per_s * decay + rate * (1.0 - decay)
                };
                self.churn_ewma_per_s = next.min(Self::CHURN_CAP_PER_S);
                self.last_at = Some(now);
                self.prev_churn = churn;
            }
        } else {
            self.last_at = Some(now);
            self.prev_churn = churn;
            if churn > 0 && occupancy > 0.0 {
                self.churn_ewma_per_s = Self::CHURN_HOT_PER_S;
            }
        }

        if occupancy <= Self::WARM_QUIESCENT_CAP || spilling_active {
            return occupancy;
        }
        let churn_weight = (self.churn_ewma_per_s / Self::CHURN_HOT_PER_S).clamp(0.0, 1.0);
        Self::WARM_QUIESCENT_CAP + (occupancy - Self::WARM_QUIESCENT_CAP) * churn_weight
    }
}

use std::sync::Arc;

use plow_asset::{KvPaging, MemEntry, MemoryMap};

use crate::device::{Backend, DeviceMem};
use crate::{Result, RuntimeError};

// Carving stride; the backend allocation determines the base address alignment.
#[cfg(any(feature = "hsa", feature = "cuda"))]
pub(crate) const SLAB_ALIGN: u64 = 4096;

#[cfg(any(feature = "hsa", feature = "cuda"))]
#[inline]
pub(crate) fn slab_pad(bytes: u64) -> u64 {
    bytes.div_ceil(SLAB_ALIGN) * SLAB_ALIGN
}

/// Bytes one tensor takes out of the weight slab. `bytes.max(1)`: a zero-byte tensor still gets
/// an address of its own, or a zero-length carve hands the next tensor the same base. Both the
/// sizing pass and the carve cursor must use this, on every backend.
#[cfg(any(feature = "hsa", feature = "cuda"))]
#[inline]
pub(crate) fn slab_carve(bytes: u64) -> u64 {
    slab_pad(bytes.max(1))
}

/// Physical backing for a compiled address map: one arena per device segment,
/// plus the slot → physical-address rebase table.
///
/// "Allocation" at runtime is deliberately thin — one big arena per device (not
/// one per buffer), then a pure offset rebase. Aliases (overlapping `[offset,
/// reserved)` ranges) need no special handling; the map is pre-resolved.
pub struct AddressSpace {
    backend: Arc<dyn Backend>,
    /// One arena per device, indexed by device id.
    arenas: Vec<DeviceMem>,
    map: MemoryMap,
}

impl AddressSpace {
    /// Allocate every segment's arena and validate the map.
    pub fn allocate(backend: Arc<dyn Backend>, map: MemoryMap) -> Result<Self> {
        map.validate().map_err(RuntimeError::AddressMap)?;
        let max_device = map.segments.iter().map(|s| s.device).max().unwrap_or(0);
        let mut arenas: Vec<Option<DeviceMem>> = (0..=max_device).map(|_| None).collect();
        for seg in &map.segments {
            let mem = backend.alloc(seg.device, seg.size)?;
            arenas[seg.device as usize] = Some(mem);
        }
        let arenas = arenas
            .into_iter()
            .enumerate()
            .map(|(d, m)| {
                m.ok_or_else(|| RuntimeError::AddressMap(format!("no segment for device {d}")))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(AddressSpace {
            backend,
            arenas,
            map,
        })
    }

    pub fn map(&self) -> &MemoryMap {
        &self.map
    }

    /// Rebase a map entry to its physical device address:
    /// `arena_base(device) + (entry.offset − segment.global_base)`.
    pub fn phys_addr(&self, entry: &MemEntry) -> Result<u64> {
        let seg = self
            .map
            .segment_of(entry)
            .ok_or_else(|| RuntimeError::AddressMap(format!("no segment for '{}'", entry.name)))?;
        let local = entry.offset - seg.global_base;
        Ok(self.arenas[entry.device as usize].base + local)
    }

    /// Physical address of a named buffer's replica on `device`.
    pub fn addr_of(&self, name: &str, device: u8) -> Result<u64> {
        let entry = self
            .map
            .on_device(name, device)
            .ok_or_else(|| RuntimeError::AddressMap(format!("'{name}' not on device {device}")))?;
        self.phys_addr(entry)
    }

    /// The arena for `device` (for upload/download).
    pub fn arena(&self, device: u8) -> &DeviceMem {
        &self.arenas[device as usize]
    }

    pub fn backend(&self) -> &Arc<dyn Backend> {
        &self.backend
    }

    /// Resolve per-layer physical base addresses for the KV cache. Each entry
    /// is the `phys_addr` of the `kv_cache_L{i}` buffer the compiler emitted
    /// (matched by `KvLayerPaging::buffer_name`). Missing entries default to
    /// zero so the runtime can still construct a `KvArena` for a partial map
    /// (test bundles that don't declare the layers), and OOB layers return
    /// zero rather than panicking — the mux logs a warning at spawn if any
    /// layer is unmapped.
    pub fn kv_layer_bases(&self, paging: &KvPaging) -> Vec<u64> {
        paging
            .per_layer
            .iter()
            .map(|lp| {
                self.map
                    .get(&lp.buffer_name)
                    .and_then(|entry| self.phys_addr(entry).ok())
                    .unwrap_or(0)
            })
            .collect()
    }
}
