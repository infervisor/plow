/-
# Plow.KvBudget — Tier 0–3 VRAM and host-RAM budget safety (`kv_budget.v1`).

Models the memory governance equations in `memory/budget.rs`, `exec/gpu.rs`
(`auto_nominal_slots`, `park_slots`), and `memory/vmm.rs` (`host_tier_default`,
`spawn_spill_ahead` `eff_headroom`):

1. **Non-overlapping VRAM tiers** (`tiers_fit_vram`): static weights + Tier 1 parked rings
   + Tier 2 device prefix/KV pool + VRAM floor fit within total GPU VRAM without overflow.
2. **Host-tier reserve safety** (`host_respects_reserve`): when armed (`hostCap > 0`),
   `hostCap ≤ memTotal / 4` and `hostCap + max(memTotal / 8, 16 GiB) ≤ memAvail`.
3. **Zero-ring concurrency safety** (`zero_ring_safe`): `safeNominalSlots` handles
   pure full-attention models (`ringSlotCharge = 0`) cleanly without division by zero,
   and parked ring bytes never exceed `usableRoom`.
4. **Spill-ahead headroom cap** (`effHeadroom_bounded`): `effHeadroom` never drains
   more than `devCap / 2` of a tight device cache.
-/
import Lean.Data.Json

namespace Plow.KvBudget

def HOST_MIN_RESERVE_BYTES : Nat := 16 * 1024 * 1024 * 1024

def hostReserve (memTotal : Nat) : Nat :=
  max (memTotal / 8) HOST_MIN_RESERVE_BYTES

/-- Safe nominal slot derivation matching `exec/gpu.rs` with explicit zero-ring guard. -/
def safeNominalSlots (usableRoom ringSlotCharge maxSlots : Nat) : Nat :=
  if ringSlotCharge == 0 then maxSlots
  else min maxSlots (usableRoom / ringSlotCharge)

/-- Spill-ahead effective headroom matching `vmm.rs:spawn_spill_ahead`. -/
def effHeadroom (devCap headroom inflightCap : Nat) : Nat :=
  if devCap == 0 then headroom
  else max (min headroom (devCap / 3)) (min inflightCap (devCap / 2))

structure BudgetSpec where
  vramTotal : Nat
  vramWeights : Nat
  vramFloor : Nat
  ringSlotCharge : Nat
  nominalSlots : Nat
  maxSlots : Nat
  devCap : Nat
  memTotal : Nat
  memAvail : Nat
  hostCap : Nat
  spillHeadroom : Nat
  inflightCap : Nat
  deriving DecidableEq, Repr

def checkBudget (b : BudgetSpec) : Bool :=
  let parkedBytes := b.ringSlotCharge * b.nominalSlots
  let vramOk := b.vramWeights + parkedBytes + b.devCap + b.vramFloor ≤ b.vramTotal
  let slotsOk := b.nominalSlots ≤ b.maxSlots && b.maxSlots > 0
  let hostOk :=
    b.hostCap == 0 ||
      (b.hostCap ≤ b.memTotal / 4 && b.hostCap + hostReserve b.memTotal ≤ b.memAvail)
  let headroomOk := b.devCap == 0 || effHeadroom b.devCap b.spillHeadroom b.inflightCap ≤ b.devCap / 2
  vramOk && slotsOk && hostOk && headroomOk

theorem tiers_fit_vram (b : BudgetSpec) (h : checkBudget b = true) :
    b.vramWeights + b.ringSlotCharge * b.nominalSlots + b.devCap + b.vramFloor ≤ b.vramTotal := by
  simp only [checkBudget, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.1.1

theorem host_respects_reserve (b : BudgetSpec) (h : checkBudget b = true) (ha : b.hostCap > 0) :
    b.hostCap ≤ b.memTotal / 4 ∧ b.hostCap + hostReserve b.memTotal ≤ b.memAvail := by
  simp only [checkBudget, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  rcases h.1.2 with hz | hok
  · omega
  · exact hok

theorem zero_ring_safe (usableRoom ringSlotCharge maxSlots : Nat) :
    safeNominalSlots usableRoom ringSlotCharge maxSlots ≤ maxSlots ∧
      ringSlotCharge * safeNominalSlots usableRoom ringSlotCharge maxSlots ≤ usableRoom := by
  unfold safeNominalSlots
  cases h0 : ringSlotCharge == 0 with
  | true =>
    have hr : ringSlotCharge = 0 := beq_iff_eq.mp h0
    simp [hr]
  | false =>
    have hpos : 0 < ringSlotCharge := by
      have hne : ringSlotCharge ≠ 0 := by
        intro heq; rw [heq] at h0; simp at h0
      omega
    refine ⟨Nat.min_le_left _ _, ?_⟩
    have hle : min maxSlots (usableRoom / ringSlotCharge) ≤ usableRoom / ringSlotCharge :=
      Nat.min_le_right _ _
    have hmul : ringSlotCharge * min maxSlots (usableRoom / ringSlotCharge) ≤
        ringSlotCharge * (usableRoom / ringSlotCharge) :=
      Nat.mul_le_mul_left ringSlotCharge hle
    exact Nat.le_trans hmul (Nat.mul_div_le usableRoom ringSlotCharge)

theorem effHeadroom_bounded (devCap headroom inflightCap : Nat) (hpos : 0 < devCap) :
    effHeadroom devCap headroom inflightCap ≤ devCap / 2 := by
  unfold effHeadroom
  have hne : (devCap == 0) = false := by
    cases h0 : devCap == 0
    · rfl
    · have := beq_iff_eq.mp h0; omega
  simp only [hne, Bool.false_eq_true, ↓reduceIte]
  apply Nat.max_le.mpr
  refine ⟨?_, Nat.min_le_right _ _⟩
  have h3 : devCap / 3 ≤ devCap / 2 := by omega
  exact Nat.le_trans (Nat.min_le_right _ _) h3

theorem checkBudget_sound (b : BudgetSpec) (h : checkBudget b = true) :
    (b.vramWeights + b.ringSlotCharge * b.nominalSlots + b.devCap + b.vramFloor ≤ b.vramTotal) ∧
    (b.nominalSlots ≤ b.maxSlots) ∧
    (b.hostCap > 0 → b.hostCap ≤ b.memTotal / 4 ∧ b.hostCap + hostReserve b.memTotal ≤ b.memAvail) ∧
    (0 < b.devCap → effHeadroom b.devCap b.spillHeadroom b.inflightCap ≤ b.devCap / 2) := by
  refine ⟨tiers_fit_vram b h, ?_, fun ha => host_respects_reserve b h ha,
    fun hpos => effHeadroom_bounded b.devCap b.spillHeadroom b.inflightCap hpos⟩
  simp only [checkBudget, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.1.2.1

/-! ## JSON -/

open Lean (Json)

private def exactKeys (j : Json) (keys : List String) : Except String Unit := do
  let obj ← j.getObj?
  let present := obj.toArray.map (·.1) |>.toList
  for k in present do
    if !keys.contains k then throw s!"unknown field {k}"
  for k in keys do
    if !present.contains k then throw s!"missing field {k}"

private def nat (j : Json) (k : String) : Except String Nat := j.getObjValAs? Nat k

private def parseSpec (j : Json) : Except String BudgetSpec := do
  exactKeys j [
    "vram_total", "vram_weights", "vram_floor", "ring_slot_charge",
    "nominal_slots", "max_slots", "dev_cap", "mem_total", "mem_avail",
    "host_cap", "spill_headroom", "inflight_cap"
  ]
  return {
    vramTotal := (← nat j "vram_total"),
    vramWeights := (← nat j "vram_weights"),
    vramFloor := (← nat j "vram_floor"),
    ringSlotCharge := (← nat j "ring_slot_charge"),
    nominalSlots := (← nat j "nominal_slots"),
    maxSlots := (← nat j "max_slots"),
    devCap := (← nat j "dev_cap"),
    memTotal := (← nat j "mem_total"),
    memAvail := (← nat j "mem_avail"),
    hostCap := (← nat j "host_cap"),
    spillHeadroom := (← nat j "spill_headroom"),
    inflightCap := (← nat j "inflight_cap")
  }

def run (j : Json) : Except String String := do
  exactKeys j ["schema", "budgets"]
  if (← nat j "schema") != 1 then throw "unsupported kv_budget schema"
  let raw ← j.getObjValAs? (List Json) "budgets"
  if raw.isEmpty then throw "no budgets"
  let specs ← raw.mapM parseSpec
  for (b, i) in specs.zip (List.range specs.length) do
    if !checkBudget b then throw s!"budget {i}: Tier 0-3 VRAM or host reserve contract violated"
  return s!"checkBudget_sound + tiers_fit_vram + host_respects_reserve + zero_ring_safe: {specs.length} budgets satisfy VRAM tier isolation and host reserve bounds"

end Plow.KvBudget
