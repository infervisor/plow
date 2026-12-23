import Lean.Data.Json
import Plow.Basic

namespace Plow.MlaLayout

def paddedAddress (row head column : Nat) : Nat := ((row * 8 + head) * 1024) + column

def unpad {rows : Nat} (source : Nat → UInt16) : Fin rows → Fin 8 → Fin 512 → UInt16 :=
  fun row head column => source (paddedAddress row.val head.val column.val)

def directInput {rows : Nat} (source : Nat → UInt16) : Fin rows → Fin 8 → Fin 512 → UInt16 :=
  fun row head column => source (((row.val * 8 + head.val) * 1024) + column.val)

theorem address_in_bounds (rows row head column : Nat)
    (hr : row < rows) (hh : head < 8) (hc : column < 512) :
    paddedAddress row head column < rows * 8192 := by
  unfold paddedAddress
  omega

theorem odd_heads_not_read (row head column : Nat) (hc : column < 512) :
    paddedAddress row head column % 1024 < 512 := by
  simp [paddedAddress, Nat.add_mod, Nat.mul_mod, Nat.mod_eq_of_lt (by omega : column < 1024)]
  exact hc

theorem consumer_input_bits_unchanged {rows : Nat} (source : Nat → UInt16) :
    unpad (rows := rows) source = directInput source := by rfl

theorem same_consumer_output {rows : Nat} {Result : Type}
    (consumer : (Fin rows → Fin 8 → Fin 512 → UInt16) → Result) (source : Nat → UInt16) :
    consumer (unpad source) = consumer (directInput source) :=
  congrArg consumer (consumer_input_bits_unchanged source)

theorem ignored_padding {rows : Nat} (a b : Nat → UInt16)
    (equal : ∀ row : Fin rows, ∀ head : Fin 8, ∀ column : Fin 512,
      a (paddedAddress row.val head.val column.val) = b (paddedAddress row.val head.val column.val)) :
    directInput (rows := rows) a = directInput b := by
  funext row head column
  exact equal row head column

open Lean (Json)

structure Params where
  rows : Nat
  heads : Nat
  n : Nat
  k : Nat
  headStride : Nat
  capacityElements : Nat
  boundary : String
  weightScale : String
  activationGroup : Nat
  inactiveRows : Bool
  deriving Repr

def checkParams (p : Params) : Bool :=
  decide (0 < p.rows) && decide (p.rows < 32) &&
  decide (p.heads = 8) && decide (p.n = 256) && decide (p.k = 512) &&
  decide (p.headStride = 1024) && decide (p.rows * 8192 ≤ p.capacityElements) &&
  decide (p.boundary = "bf16_rne") && decide (p.weightScale = "scalar_after_group_sum") &&
  decide (p.activationGroup = 128) && !p.inactiveRows

theorem checkParams_sound (p : Params) (h : checkParams p = true) :
    0 < p.rows ∧ p.rows < 32 ∧ p.heads = 8 ∧ p.k = 512 ∧ p.headStride = 1024 ∧
    ∀ row head column, row < p.rows → head < p.heads → column < p.k →
      paddedAddress row head column < p.capacityElements ∧
      paddedAddress row head column % p.headStride < p.k := by
  simp only [checkParams, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hpos, hlt⟩, hheads⟩, _⟩, hk⟩, hstride⟩, hcap⟩, _⟩, _⟩, _⟩, _⟩ := h
  refine ⟨hpos, hlt, hheads, hk, hstride, fun row head column hr hh hc => ?_⟩
  rw [hheads] at hh
  rw [hk] at hc
  have hb := address_in_bounds p.rows row head column hr hh hc
  have ho := odd_heads_not_read row head column hc
  rw [hstride, hk]
  exact ⟨Nat.lt_of_lt_of_le hb hcap, ho⟩

def run (j : Json) : Except String String := do
  let p : Params := {
    rows := ← j.getObjValAs? Nat "rows"
    heads := ← j.getObjValAs? Nat "heads"
    n := ← j.getObjValAs? Nat "n"
    k := ← j.getObjValAs? Nat "k"
    headStride := ← j.getObjValAs? Nat "head_stride"
    capacityElements := ← j.getObjValAs? Nat "capacity_elements"
    boundary := ← j.getObjValAs? String "boundary"
    weightScale := ← j.getObjValAs? String "weight_scale"
    activationGroup := ← j.getObjValAs? Nat "activation_group"
    inactiveRows := ← j.getObjValAs? Bool "inactive_rows"
  }
  if !checkParams p then
    throw "unsupported MLA layout/precision domain"
  return "checkParams_sound, address_in_bounds, odd_heads_not_read, consumer_input_bits_unchanged: same BF16 input bits for an unchanged consumer; not a floating-point kernel or machine-code implementation proof"

end Plow.MlaLayout
