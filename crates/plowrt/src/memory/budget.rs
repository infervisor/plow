//! GPU Memory Headroom and Ring Park Sizing.
//!
//! Sizes sliding-ring reservations and emergency free-memory eviction floors at engine load.
//! Parked sliding rings and the block store dynamically share usable headroom above the floor,
//! with ring parking bounded to at most half the headroom and clamped to admitted concurrency.

use crate::config::RuntimeConfig;

#[derive(Clone, Copy, Debug)]
pub struct GpuMemoryBudgetParams<'a> {
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub packet_batch: u32,
    pub ring_slot_charge: u64,
    pub config: &'a RuntimeConfig,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuMemoryBudget {
    /// Minimum emergency free memory floor (typically 2-4% of total).
    pub floor_bytes: u64,
    /// Guaranteed elastic burst headroom reserve (5% of total physical memory).
    pub burst_reserve_bytes: u64,
    /// Usable headroom above the emergency floor (`free_bytes.saturating_sub(floor_bytes)`).
    pub usable_room_bytes: u64,
    /// Concurrency cap: bounded by `decode_max_rung` if specified, else `packet_batch`.
    pub concurrency_cap: u32,
    /// Per-slot sliding ring memory charge in bytes (0 if full attention only).
    pub ring_slot_charge: u64,
    /// Maximum memory committed by parked sliding rings in bytes.
    pub ring_park_cap_bytes: u64,
    /// Max slots allowed to park sliding rings.
    pub ring_park_slots: u32,
}

impl GpuMemoryBudget {
    /// Compute the memory headroom and sliding ring park limits.
    pub fn compute(params: GpuMemoryBudgetParams<'_>) -> Self {
        // 1. Minimum emergency floor: derived from config or sensible default (typically 2-4% of total).
        let floor_bytes = params
            .config
            .vmm_cache_min_free_bytes(params.total_bytes, Some(params.free_bytes))
            .unwrap_or(0);

        // Tier 3: Guaranteed 5% physical pool reserve for elastic burst headroom
        let burst_reserve_bytes = (params.total_bytes * 5) / 100;

        // 2. Usable headroom above the emergency floor.
        let usable_room_bytes = params.free_bytes.saturating_sub(floor_bytes);

        // 3. Concurrency cap: bounded by decode_max_rung if specified, else packet batch.
        let concurrency_cap = params
            .config
            .decode_max_rung
            .or(params.config.decode_elastic_rung)
            .or(params.config.decode_nominal_rung)
            .unwrap_or(params.packet_batch)
            .min(params.packet_batch);

        // 4. Sliding ring park cap:
        // When ring_slot_charge == 0 (e.g. full-attention LLMs, TTS models), park cap is 0.
        // When ring_slot_charge > 0 (Gemma hybrid), cap to nominal concurrency (preserving prefix cache headroom)
        // and at most half of usable room.
        let park_nominal = params
            .config
            .decode_nominal_rung
            .unwrap_or(concurrency_cap)
            .min(concurrency_cap);
        let (ring_park_slots, ring_park_cap_bytes) = if params.ring_slot_charge > 0 {
            let max_slots_in_half_room = (usable_room_bytes / 2) / params.ring_slot_charge.max(1);
            let slots = max_slots_in_half_room
                .min(params.packet_batch as u64)
                .min(park_nominal as u64) as u32;
            (slots, slots as u64 * params.ring_slot_charge)
        } else {
            (0, 0)
        };

        Self {
            floor_bytes,
            burst_reserve_bytes,
            usable_room_bytes,
            concurrency_cap,
            ring_slot_charge: params.ring_slot_charge,
            ring_park_cap_bytes,
            ring_park_slots,
        }
    }

    /// Check whether an elastic burst slot can be safely admitted without encroaching on Tier 2 KV blocks.
    pub fn can_admit_burst_slot(&self, active_slots: u32, burst_allocated_bytes: u64) -> bool {
        if active_slots <= self.ring_park_slots {
            return true;
        }
        if self.ring_slot_charge == 0 {
            return active_slots < self.concurrency_cap;
        }
        let needed = burst_allocated_bytes.saturating_add(self.ring_slot_charge);
        needed <= self.burst_reserve_bytes && active_slots < self.concurrency_cap
    }

    /// Memory-derived nominal steady-state concurrency when no manual cap is configured.
    ///
    /// For hybrid sliding-window models with prefix reuse active, each active slot claims
    /// `request_bytes.max(ring_slot_charge)` (sliding ring plus full-layer KV block) out of the
    /// same `usable_room_bytes` that holds the Tier-2 prefix cache. Without a substantial host
    /// overflow tier, bounding Tier-1 nominal working set to 20% of usable headroom preserves
    /// >= 80% of device room for prefix retention. When `host_cap_bytes >= usable_room_bytes / 2`
    /// (enough host RAM to absorb overflow cleanly), 40% Tier-1 keeps >= 60% of device room hot on
    /// GPU while spilling cold prefixes to host RAM.
    pub fn auto_nominal_slots(
        &self,
        prefix_reuse: bool,
        host_cap_bytes: u64,
        request_bytes: u64,
    ) -> Option<u32> {
        if !prefix_reuse || self.ring_slot_charge == 0 || self.usable_room_bytes == 0 {
            return None;
        }
        let per_slot = request_bytes.max(self.ring_slot_charge);
        let host_backed = host_cap_bytes >= self.usable_room_bytes / 2;
        let tier1_bytes = if host_backed {
            (self.usable_room_bytes / 5).saturating_mul(2)
        } else {
            self.usable_room_bytes / 5
        };
        let slots = (tier1_bytes / per_slot).clamp(1, self.concurrency_cap.max(1) as u64) as u32;
        (slots < self.concurrency_cap).then_some(slots)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{Args, FromArgMatches};

    fn test_config() -> RuntimeConfig {
        let command = RuntimeConfig::augment_args(clap::Command::new("test"));
        RuntimeConfig::from_arg_matches(&command.try_get_matches_from(["test"]).unwrap()).unwrap()
    }

    #[test]
    fn test_budget_hybrid_gemma26b() {
        let total = 81559u64 << 20; // 80 GB H100
        let free = 51000u64 << 20;
        let ring_charge = 200u64 << 20;
        let batch = 128;
        let mut cfg = test_config();
        cfg.decode_max_rung = Some(32);

        let b = GpuMemoryBudget::compute(GpuMemoryBudgetParams {
            total_bytes: total,
            free_bytes: free,
            packet_batch: batch,
            ring_slot_charge: ring_charge,
            config: &cfg,
        });
        assert_eq!(b.concurrency_cap, 32);
        assert_eq!(b.ring_park_slots, 32);
        assert_eq!(b.ring_park_cap_bytes, 32 * ring_charge);
        assert!(b.usable_room_bytes > 45u64 << 30);
    }

    #[test]
    fn test_budget_full_attention_tts_or_qwen() {
        let total = 81559u64 << 20;
        let free = 52000u64 << 20;
        let ring_charge = 0u64; // No sliding layers
        let batch = 128;
        let cfg = test_config();

        let b = GpuMemoryBudget::compute(GpuMemoryBudgetParams {
            total_bytes: total,
            free_bytes: free,
            packet_batch: batch,
            ring_slot_charge: ring_charge,
            config: &cfg,
        });
        assert_eq!(b.ring_park_slots, 0);
        assert_eq!(b.ring_park_cap_bytes, 0);
        assert_eq!(b.usable_room_bytes, free - b.floor_bytes);
    }

    #[test]
    fn test_budget_constrained_memory_guards() {
        // High pressure: only 4 GB free remaining.
        let total = 81559u64 << 20;
        let free = 4000u64 << 20;
        let ring_charge = 200u64 << 20;
        let batch = 128;
        let cfg = test_config();

        let b = GpuMemoryBudget::compute(GpuMemoryBudgetParams {
            total_bytes: total,
            free_bytes: free,
            packet_batch: batch,
            ring_slot_charge: ring_charge,
            config: &cfg,
        });
        // Floor is preserved (free/8 = 500 MiB)
        assert!(b.floor_bytes > 0);
        // Ring park is strictly capped to at most half of usable room
        assert!(b.ring_park_cap_bytes <= b.usable_room_bytes / 2);
    }

    #[test]
    fn test_budget_tiny_ring_charge_no_wrap() {
        // Guard against u32 wrap when ring charge is tiny (e.g. 1 byte)
        let total = 81559u64 << 20;
        let free = 51000u64 << 20;
        let ring_charge = 1u64;
        let batch = 64;
        let cfg = test_config();

        let b = GpuMemoryBudget::compute(GpuMemoryBudgetParams {
            total_bytes: total,
            free_bytes: free,
            packet_batch: batch,
            ring_slot_charge: ring_charge,
            config: &cfg,
        });
        assert_eq!(b.ring_park_slots, 64);
        assert_eq!(b.ring_park_cap_bytes, 64);
    }

    #[test]
    fn test_auto_nominal_slots_preserves_prefix_headroom() {
        let total = 81559u64 << 20;
        let free = 48840u64 << 20;
        let ring_charge = 200u64 << 20;
        let request_bytes = 280u64 << 20;
        let cfg = test_config();
        let b = GpuMemoryBudget::compute(GpuMemoryBudgetParams {
            total_bytes: total,
            free_bytes: free,
            packet_batch: 128,
            ring_slot_charge: ring_charge,
            config: &cfg,
        });
        let host_cap_large = 64u64 << 30;
        let host_cap_tiny = 1u64 << 30;
        assert_eq!(b.auto_nominal_slots(false, 0, request_bytes), None);
        assert_eq!(
            b.auto_nominal_slots(false, host_cap_large, request_bytes),
            None
        );
        let nom_dev_only = b
            .auto_nominal_slots(true, 0, request_bytes)
            .expect("sliding+prefix caps nominal without host tier");
        assert!(nom_dev_only >= 1 && nom_dev_only < 128);
        assert!(u64::from(nom_dev_only) * request_bytes <= b.usable_room_bytes / 5);

        // A tiny host tier (< usable_room_bytes / 2) keeps the conservative 20% Tier-1 cap.
        assert_eq!(
            b.auto_nominal_slots(true, host_cap_tiny, request_bytes),
            Some(nom_dev_only)
        );

        // With a substantial host tier (>= usable_room_bytes / 2), nominal concurrency doubles
        // (40% Tier-1, >= 60% GPU prefix cache).
        let nom_host = b
            .auto_nominal_slots(true, host_cap_large, request_bytes)
            .expect("sliding+prefix+host caps nominal below 128");
        assert!(nom_host >= 64 && nom_host < 128);
        assert!(nom_host >= nom_dev_only * 2);
        assert!(u64::from(nom_host) * request_bytes <= (b.usable_room_bytes * 2) / 5);

        // Full-attention model (no sliding rings) stays unconstrained.
        let full = GpuMemoryBudget::compute(GpuMemoryBudgetParams {
            total_bytes: total,
            free_bytes: free,
            packet_batch: 128,
            ring_slot_charge: 0,
            config: &cfg,
        });
        assert_eq!(full.auto_nominal_slots(true, 0, request_bytes), None);
        assert_eq!(
            full.auto_nominal_slots(true, host_cap_large, request_bytes),
            None
        );
    }
}
