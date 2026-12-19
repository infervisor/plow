use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveRingTensor {
    pub tensor: usize,
    pub slot_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveRingStats {
    pub reserved_bytes: u64,
    pub resident_bytes: u64,
    pub mapped_slots: usize,
    pub mapped_prefix: usize,
}

pub(super) struct RingWindow {
    tensor: usize,
    va: u64,
    bytes: u64,
    slot_bytes: u64,
    map_bytes: u64,
    handles: Vec<Option<u64>>,
    refs: Vec<usize>,
    /// Units currently mapped to the shared idle handle.
    idle: Vec<bool>,
    /// Committed whole at construction (idle-backed rings whose slots share mapping units).
    pinned: bool,
}

/// Whole-slot ring backing is committed while at least one logical slot uses each mapping unit.
pub struct VmmRings {
    ops: Arc<dyn VmmOps>,
    windows: Vec<RingWindow>,
    mapped: Vec<bool>,
    generations: Vec<u64>,
    prefix: usize,
    /// Rows the latest [`Self::ensure_prefix`] mapped for a launch; [`Self::release_idle`] keeps them.
    launch_rows: usize,
    stats: LiveRingStats,
    /// `(unit bytes, handle)`: one physical unit per size, mapped under every unit no slot owns.
    /// Decode and padded prefill rows write garbage into slots without a request; with this
    /// backing those writes land in shared scratch instead of forcing a real ring per idle row.
    idle: Vec<(u64, u64)>,
    /// `(unit bytes, handle)` released units kept for the next commit: a fresh `cuMemCreate`
    /// pays the driver's page commit (~17 ms a 224 MiB slot) on the admission path. Unbounded
    /// while any slot is mapped, trimmed to `spare_cap` bytes once none is.
    spare: Vec<(u64, u64)>,
    spare_cap: u64,
    recycle: bool,
    /// [`Self::enable_bounded_park`]: `spare_cap` holds on every release, not only once no slot
    /// is mapped.
    bounded: bool,
    /// Released slots whose units stay mapped in place (recycling): readmitting the slot costs no
    /// driver call, and another slot takes them over only when no spare unit is left.
    parked: Vec<bool>,
}

impl VmmRings {
    pub fn new(ops: Arc<dyn VmmOps>, tensors: &[LiveRingTensor], batch: usize) -> Result<Self> {
        let reject = |slot_bytes: u64, granularity: u64| {
            RuntimeError::Rejected(format!(
                "invalid live ring allocation geometry: slot_bytes={slot_bytes}, granularity={granularity}"
            ))
        };
        if batch == 0 {
            return Err(reject(0, 0));
        }
        let granularity = ops.granularity()?;
        if granularity == 0 {
            return Err(reject(0, granularity));
        }
        let mut reserved_bytes = 0u64;
        for (i, t) in tensors.iter().enumerate() {
            if t.slot_bytes == 0 || tensors[..i].iter().any(|p| p.tensor == t.tensor) {
                return Err(reject(t.slot_bytes, granularity));
            }
            let logical_bytes = t
                .slot_bytes
                .checked_mul(batch as u64)
                .ok_or_else(|| reject(t.slot_bytes, granularity))?;
            let bytes = logical_bytes
                .checked_add(granularity - 1)
                .map(|n| n / granularity * granularity)
                .ok_or_else(|| reject(t.slot_bytes, granularity))?;
            reserved_bytes = reserved_bytes
                .checked_add(bytes)
                .ok_or_else(|| reject(t.slot_bytes, granularity))?;
        }
        let mut rings = Self {
            ops,
            windows: Vec::with_capacity(tensors.len()),
            mapped: vec![false; batch],
            generations: vec![0; batch],
            prefix: 0,
            launch_rows: 0,
            stats: LiveRingStats {
                reserved_bytes,
                resident_bytes: 0,
                mapped_slots: 0,
                mapped_prefix: 0,
            },
            idle: Vec::new(),
            spare: Vec::new(),
            spare_cap: 0,
            recycle: false,
            bounded: false,
            parked: vec![false; batch],
        };
        for t in tensors {
            let logical_bytes = t.slot_bytes * batch as u64;
            let bytes = (logical_bytes + granularity - 1) / granularity * granularity;
            let map_bytes = if t.slot_bytes % granularity == 0 {
                t.slot_bytes
            } else {
                granularity
            };
            let va = rings.ops.reserve(bytes)?;
            if va == 0 || va % granularity != 0 || va.checked_add(bytes).is_none() {
                rings.ops.address_free(va, bytes);
                return Err(reject(t.slot_bytes, granularity));
            }
            rings.windows.push(RingWindow {
                tensor: t.tensor,
                va,
                bytes,
                slot_bytes: t.slot_bytes,
                map_bytes,
                handles: vec![None; (bytes / map_bytes) as usize],
                refs: vec![0; (bytes / map_bytes) as usize],
                idle: vec![false; (bytes / map_bytes) as usize],
                pinned: false,
            });
        }
        Ok(rings)
    }

    /// Rings whose every unit stays mapped: multi-granule windows (`slot_bytes >= granularity`)
    /// map unreferenced units to shared idle scratch until a slot claims them (at `slot_bytes`
    /// units when aligned, or `granularity` units when straddling); sub-granule windows
    /// (`slot_bytes < granularity`, e.g. per-row FP8 scales) are committed whole. A slot then
    /// costs [`Self::slot_charge`] amortized and no execution path has to map rows it does not own.
    pub fn new_idle_backed(
        ops: Arc<dyn VmmOps>,
        tensors: &[LiveRingTensor],
        batch: usize,
    ) -> Result<Self> {
        let mut rings = Self::new(ops, tensors, batch)?;
        for i in 0..rings.windows.len() {
            let (slot_bytes, map_bytes) = (rings.windows[i].slot_bytes, rings.windows[i].map_bytes);
            if slot_bytes < map_bytes {
                rings.windows[i].pinned = true;
                for unit in 0..rings.windows[i].handles.len() {
                    rings.commit_unit(i, unit)?;
                    rings.windows[i].refs[unit] = 1;
                }
                continue;
            }
            if !rings.idle.iter().any(|&(bytes, _)| bytes == map_bytes) {
                let handle = rings.ops.create(map_bytes)?;
                rings.idle.push((map_bytes, handle));
            }
            for unit in 0..rings.windows[i].handles.len() {
                rings.back_idle(i, unit)?;
            }
        }
        Ok(rings)
    }

    /// Device bytes [`Self::new_idle_backed`] commits before any slot is claimed: one idle unit
    /// per distinct lazy mapping span, plus sub-granule windows committed whole.
    pub fn idle_backed_startup_bytes(
        tensors: &[LiveRingTensor],
        batch: usize,
        granularity: u64,
    ) -> u64 {
        let mut idle: Vec<u64> = Vec::new();
        let mut pinned = 0u64;
        for t in tensors {
            if granularity != 0 && t.slot_bytes >= granularity {
                let map_bytes = if t.slot_bytes % granularity == 0 {
                    t.slot_bytes
                } else {
                    granularity
                };
                if !idle.contains(&map_bytes) {
                    idle.push(map_bytes);
                }
            } else {
                pinned += (t.slot_bytes * batch as u64).next_multiple_of(granularity.max(1));
            }
        }
        pinned + idle.iter().sum::<u64>()
    }

    /// Keep released units for reuse instead of returning them to the driver: all of them while
    /// the rings serve any slot, `idle_cap_bytes` once they serve none.
    pub fn enable_handle_recycling(&mut self, idle_cap_bytes: u64) {
        self.recycle = true;
        self.spare_cap = idle_cap_bytes;
    }

    /// Handle recycling whose kept units (parked slots and spare units) never exceed `cap_bytes`,
    /// trimmed on every release: readmitting a parked slot costs no driver call, and the memory
    /// held outside any request stays bounded while slots are live.
    pub fn enable_bounded_park(&mut self, cap_bytes: u64) {
        self.enable_handle_recycling(cap_bytes);
        self.bounded = true;
    }

    /// Slots the rings serve.
    pub fn slots(&self) -> usize {
        self.mapped.len()
    }

    pub fn residency(&self, slot: usize) -> Option<u64> {
        (self.mapped.get(slot).copied().unwrap_or(false)
            || self.parked.get(slot).copied().unwrap_or(false))
        .then(|| self.generations[slot])
    }

    /// What released units the rings keep: `(recycle, bounded, cap)`.
    pub fn retention(&self) -> (bool, bool, u64) {
        (self.recycle, self.bounded, self.spare_cap)
    }

    /// Restore a [`Self::retention`]; `(true, true, 0)` returns every parked slot and spare unit
    /// to the driver and keeps none released after.
    pub fn set_retention(&mut self, (recycle, bounded, cap): (bool, bool, u64)) {
        self.recycle = recycle;
        self.bounded = bounded;
        self.spare_cap = cap;
        self.trim_spare();
    }

    /// Set the bounded park's cap, releasing what it holds above it.
    pub fn set_park_cap(&mut self, cap_bytes: u64) {
        if self.bounded {
            self.spare_cap = cap_bytes;
            self.trim_spare();
        }
    }

    fn spare_handle_bytes(&self) -> u64 {
        self.spare.iter().map(|&(bytes, _)| bytes).sum()
    }

    fn pinned_bytes(&self) -> u64 {
        self.windows
            .iter()
            .filter(|w| w.pinned)
            .map(|w| w.bytes)
            .sum()
    }

    /// Actual device bytes currently committed beyond construction-time pinned/idle residency
    /// (mapped slots, parked slots, and spare handles).
    pub fn dynamic_committed_bytes(&self) -> u64 {
        self.stats
            .resident_bytes
            .saturating_sub(self.pinned_bytes())
            + self.spare_handle_bytes()
    }

    /// Released units kept for reuse ([`Self::enable_handle_recycling`]), parked ones included.
    pub fn spare_bytes(&self) -> u64 {
        let parked = self.parked.iter().filter(|&&p| p).count() as u64;
        self.spare_handle_bytes() + parked * self.slot_charge()
    }

    /// Hand a parked slot's units to the spare list, its rows back to idle scratch.
    fn unpark(&mut self, slot: usize) {
        self.generations[slot] = self.generations[slot].wrapping_add(1);
        self.parked[slot] = false;
        self.for_slot_units(slot, |rings, window, unit| rings.release_unit(window, unit));
    }

    fn for_slot_units(&mut self, slot: usize, mut f: impl FnMut(&mut Self, usize, usize)) {
        for i in 0..self.windows.len() {
            if self.windows[i].pinned {
                continue;
            }
            let (slot_bytes, map_bytes) = (self.windows[i].slot_bytes, self.windows[i].map_bytes);
            let first = slot as u64 * slot_bytes / map_bytes;
            let last = ((slot as u64 + 1) * slot_bytes).div_ceil(map_bytes);
            for unit in first..last {
                f(self, i, unit as usize);
            }
        }
    }

    /// Amortized bytes one slot commits beyond the construction-time residency.
    pub fn slot_charge(&self) -> u64 {
        self.windows
            .iter()
            .filter(|w| !w.pinned)
            .map(|w| w.slot_bytes)
            .sum()
    }

    /// Worst-case bytes a single isolated slot may commit across unpinned windows (accounts for
    /// granule straddling when `slot_bytes` is not a multiple of `map_bytes`).
    pub fn slot_max_commit(&self) -> u64 {
        fn gcd(mut a: u64, mut b: u64) -> u64 {
            while b != 0 {
                let r = a % b;
                a = b;
                b = r;
            }
            a
        }
        self.windows
            .iter()
            .filter(|w| !w.pinned)
            .map(|w| {
                let g = gcd(w.slot_bytes, w.map_bytes);
                let max_off = w.map_bytes - g;
                let units = (max_off + w.slot_bytes)
                    .div_ceil(w.map_bytes)
                    .min(w.handles.len() as u64);
                units * w.map_bytes
            })
            .sum()
    }

    fn back_idle(&mut self, window: usize, unit: usize) -> Result<()> {
        let w = &self.windows[window];
        let Some(&(_, handle)) = self.idle.iter().find(|&&(bytes, _)| bytes == w.map_bytes) else {
            return Ok(());
        };
        debug_assert!(w.handles[unit].is_none() && !w.idle[unit]);
        let (va, bytes) = (w.va + unit as u64 * w.map_bytes, w.map_bytes);
        self.ops.map(va, bytes, handle)?;
        if let Err(e) = self.ops.set_access(va, bytes) {
            self.ops.unmap(va, bytes);
            return Err(e);
        }
        self.windows[window].idle[unit] = true;
        Ok(())
    }

    fn commit_unit(&mut self, window: usize, unit: usize) -> Result<()> {
        let w = &self.windows[window];
        let (va, map_bytes, was_idle) =
            (w.va + unit as u64 * w.map_bytes, w.map_bytes, w.idle[unit]);
        if was_idle {
            self.ops.unmap(va, map_bytes);
            self.windows[window].idle[unit] = false;
        }
        let spare = self.spare.iter().position(|&(bytes, _)| bytes == map_bytes);
        let spare = spare.map(|i| self.spare.swap_remove(i).1);
        let result = (|| {
            let handle = match spare {
                Some(handle) => handle,
                None => self.ops.create(map_bytes)?,
            };
            if let Err(e) = self.ops.map(va, map_bytes, handle) {
                self.ops.release(handle);
                return Err(e);
            }
            if let Err(e) = self.ops.set_access(va, map_bytes) {
                self.ops.unmap(va, map_bytes);
                self.ops.release(handle);
                return Err(e);
            }
            Ok(handle)
        })();
        match result {
            Ok(handle) => {
                self.windows[window].handles[unit] = Some(handle);
                self.stats.resident_bytes += map_bytes;
                Ok(())
            }
            Err(e) => {
                if was_idle {
                    if let Err(remap) = self.back_idle(window, unit) {
                        tracing::error!(error = %remap, "live ring idle backing lost");
                    }
                }
                Err(e)
            }
        }
    }

    pub fn tensor_va(&self, tensor: usize) -> Option<u64> {
        self.windows
            .iter()
            .find(|w| w.tensor == tensor)
            .map(|w| w.va)
    }

    pub fn stats(&self) -> LiveRingStats {
        self.stats
    }

    pub fn ensure_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.mapped.len() {
            return Err(RuntimeError::Rejected(
                "live ring slot out of bounds".into(),
            ));
        }
        if self.mapped[slot] {
            return Ok(());
        }
        if std::mem::take(&mut self.parked[slot]) {
            self.mark_mapped(slot);
            return Ok(());
        }
        self.generations[slot] = self.generations[slot].wrapping_add(1);
        while self.spare.is_empty() {
            let Some(parked) = self.parked.iter().rposition(|&p| p) else {
                break;
            };
            self.unpark(parked);
        }
        let mut touched = Vec::new();
        for i in 0..self.windows.len() {
            if self.windows[i].pinned {
                continue;
            }
            let slot_bytes = self.windows[i].slot_bytes;
            let map_bytes = self.windows[i].map_bytes;
            let first = slot as u64 * slot_bytes / map_bytes;
            let end = (slot as u64 + 1) * slot_bytes;
            let last = (end + map_bytes - 1) / map_bytes;
            for unit in first..last {
                let unit = unit as usize;
                if self.windows[i].refs[unit] == 0 {
                    debug_assert!(self.windows[i].handles[unit].is_none());
                    if let Err(e) = self.commit_unit(i, unit) {
                        for &(window, unit) in touched.iter().rev() {
                            self.release_unit(window, unit);
                        }
                        if self.bounded {
                            self.trim_spare();
                        }
                        return Err(e);
                    }
                }
                self.windows[i].refs[unit] += 1;
                touched.push((i, unit));
            }
        }
        self.mark_mapped(slot);
        Ok(())
    }

    fn mark_mapped(&mut self, slot: usize) {
        self.mapped[slot] = true;
        while self.prefix < self.mapped.len() && self.mapped[self.prefix] {
            self.prefix += 1;
        }
        self.stats.mapped_slots += 1;
        self.stats.mapped_prefix = self.prefix;
    }

    pub fn release_slot(&mut self, slot: usize) {
        if slot >= self.mapped.len() || !self.mapped[slot] {
            return;
        }
        if self.recycle {
            self.parked[slot] = true;
        } else {
            self.generations[slot] = self.generations[slot].wrapping_add(1);
            self.for_slot_units(slot, |rings, window, unit| rings.release_unit(window, unit));
        }
        self.mapped[slot] = false;
        self.prefix = self.prefix.min(slot);
        self.stats.mapped_slots -= 1;
        self.stats.mapped_prefix = self.prefix;
        if self.bounded {
            self.trim_spare();
        } else if self.stats.mapped_slots == 0 {
            for parked in 0..self.parked.len() {
                if self.parked[parked] {
                    self.unpark(parked);
                }
            }
            self.trim_spare();
        }
    }

    /// Return all mapped slots, parked slots, and spare units to the driver:
    /// leaves zero physical device memory committed while preserving the VA reservations.
    pub fn release_all(&mut self) {
        for slot in 0..self.mapped.len() {
            if self.mapped[slot] {
                self.generations[slot] = self.generations[slot].wrapping_add(1);
                self.for_slot_units(slot, |rings, window, unit| rings.release_unit(window, unit));
                self.mapped[slot] = false;
            }
            if self.parked[slot] {
                self.unpark(slot);
            }
        }
        self.prefix = 0;
        self.launch_rows = 0;
        self.stats.mapped_slots = 0;
        self.stats.mapped_prefix = 0;
        while let Some((_, handle)) = self.spare.pop() {
            self.ops.release(handle);
        }
    }

    /// [`Self::enable_bounded_park`]: return every parked slot and spare unit to the driver;
    /// device memory pressure outranks the next admission's saved driver calls.
    /// Returns whether any kept memory went back to the driver.
    pub fn release_parked(&mut self) -> bool {
        if !self.bounded {
            return false;
        }
        let before = self.dynamic_committed_bytes();
        let cap = std::mem::replace(&mut self.spare_cap, 0);
        self.trim_spare();
        self.spare_cap = cap;
        self.dynamic_committed_bytes() < before
    }

    /// [`Self::release_parked`] for at most `max_slots` slots' worth of kept units (bounded
    /// driver work per call). Returns whether any kept memory went back to the driver.
    pub fn release_parked_upto(&mut self, max_slots: usize) -> bool {
        if !self.bounded {
            return false;
        }
        let before_committed = self.dynamic_committed_bytes();
        let before = self.spare_bytes();
        let cap = before.saturating_sub(max_slots as u64 * self.slot_charge());
        let cap = cap.min(self.spare_cap);
        let saved = std::mem::replace(&mut self.spare_cap, cap);
        self.trim_spare();
        self.spare_cap = saved;
        self.dynamic_committed_bytes() < before_committed
    }

    /// Return kept units to the driver until they fit `spare_cap`: spare units first, then the
    /// highest-indexed parked slots (the mux seats the lowest free slot first).
    fn trim_spare(&mut self) {
        let mut spare = self.spare_bytes();
        while spare > self.spare_cap {
            if let Some((bytes, handle)) = self.spare.pop() {
                spare -= bytes;
                self.ops.release(handle);
            } else if let Some(parked) = self.parked.iter().rposition(|&p| p) {
                self.unpark(parked);
                spare = self.spare_bytes();
            } else {
                break;
            }
        }
    }

    /// Release a slot with no request unless the latest launch covered it: the next launch at that
    /// width maps it again, so releasing it every tick costs a driver unmap/create/map per idle row.
    pub fn release_idle(&mut self, slot: usize) {
        if slot >= self.launch_rows {
            self.release_slot(slot);
        }
    }

    fn release_unit(&mut self, window: usize, unit: usize) {
        let w = &mut self.windows[window];
        debug_assert!(w.refs[unit] > 0);
        w.refs[unit] -= 1;
        if w.refs[unit] != 0 {
            return;
        }
        let handle = w.handles[unit].take().expect("referenced ring mapping");
        let bytes = w.map_bytes;
        self.ops.unmap(w.va + unit as u64 * bytes, bytes);
        if self.recycle {
            self.spare.push((bytes, handle));
        } else {
            self.ops.release(handle);
        }
        self.stats.resident_bytes -= bytes;
        if let Err(e) = self.back_idle(window, unit) {
            tracing::error!(error = %e, "live ring idle backing lost");
        }
    }

    pub fn ensure_prefix(&mut self, rows: usize) -> Result<()> {
        if rows > self.mapped.len() {
            return Err(RuntimeError::Rejected(
                "live ring prefix out of bounds".into(),
            ));
        }
        if !self.idle.is_empty() {
            return Ok(());
        }
        self.launch_rows = rows;
        while self.prefix < rows {
            self.ensure_slot(self.prefix)?;
        }
        Ok(())
    }
}

impl Drop for VmmRings {
    fn drop(&mut self) {
        for w in &mut self.windows {
            for (slot, handle) in w.handles.iter_mut().enumerate() {
                if let Some(handle) = handle.take() {
                    self.ops
                        .unmap(w.va + slot as u64 * w.map_bytes, w.map_bytes);
                    self.ops.release(handle);
                } else if std::mem::take(&mut w.idle[slot]) {
                    self.ops
                        .unmap(w.va + slot as u64 * w.map_bytes, w.map_bytes);
                }
            }
            self.ops.address_free(w.va, w.bytes);
        }
        for (_, handle) in self.idle.drain(..).chain(self.spare.drain(..)) {
            self.ops.release(handle);
        }
    }
}
