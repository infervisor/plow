/-
# Plow.MuxSched — formal runtime stability invariants for the serve mux (`mux_sched.v1`).

Models the three runtime stability invariants from `docs/bringup/06-runtime-opt.md` and
the closed-loop ITL governance invariant from `serve/mux.rs` / `sched/rungs.rs`:

1. **Monotonic Burst Draining** (`drain_monotonic`): while draining a burst above
   `nominal`, `admitCap = max nominal active`, and every completion contracts
   `admitCap` monotonically (`s'.admitCap ≤ s.admitCap`) with no new admissions
   expanding capacity above `nominal`.
2. **Nominal Steady-State Floor** (`steady_state_floor`): under non-empty queued demand,
   `admitCap ≥ nominal`, so the scheduler never artificially throttles below `nominal`.
3. **Dwell Time & Directional Hysteresis** (`switchRung`): rung changes require
   `dwellElapsedMs ≥ dwellMs ∨ dwellElapsedSteps ≥ dwellSteps` (with `dwellMs ≥ 500`,
   `dwellSteps ≥ 50`) and directional pressure margins (`≥ 8%` upgrade, `≥ 12%` downgrade).
4. **Objective-Invariant ITL Guard** (`objective_preserves_itl_guard`): valid configs
   keep a strictly positive closed-loop ITL budget (`0 < itlBudgetMs`) for every
   `Objective` (both `latency` and `throughput`).
-/
import Lean.Data.Json

namespace Plow.MuxSched

inductive Objective where
  | latency
  | throughput
  deriving DecidableEq, Repr

structure Config where
  nominal : Nat
  maxCap : Nat
  dwellMs : Nat
  dwellSteps : Nat
  itlBudgetMs : Nat
  objective : Objective
  deriving DecidableEq, Repr

def Config.valid (c : Config) : Bool :=
  c.nominal > 0 && c.nominal ≤ c.maxCap && c.dwellMs ≥ 500 && c.dwellSteps ≥ 50 && c.itlBudgetMs > 0

structure State where
  active : Nat
  admitCap : Nat
  queued : Nat
  draining : Bool
  rung : Nat
  dwellElapsedMs : Nat
  dwellElapsedSteps : Nat
  deriving DecidableEq, Repr

def State.init (c : Config) : State :=
  { active := 0, admitCap := c.nominal, queued := 0, draining := false,
    rung := c.nominal, dwellElapsedMs := 0, dwellElapsedSteps := 0 }

structure State.Inv (c : Config) (s : State) : Prop where
  cfg_valid : c.valid = true
  active_le_cap : s.active ≤ s.admitCap
  cap_ge_nominal : c.nominal ≤ s.admitCap
  cap_le_max : s.admitCap ≤ c.maxCap
  drain_eq : s.draining = true → s.admitCap = max c.nominal s.active

theorem init_inv {c : Config} (hv : c.valid = true) : (State.init c).Inv c := by
  have hle : c.nominal ≤ c.maxCap := by
    simp only [Config.valid, Bool.and_eq_true, decide_eq_true_eq] at hv
    omega
  refine ⟨hv, ?_, Nat.le_refl _, hle, ?_⟩
  · simp [State.init]
  · intro h; simp [State.init] at h

inductive Event where
  | arrive (n : Nat)
  | burstExpand (targetCap : Nat)
  | admit (n : Nat)
  | enterDrain
  | complete (n : Nat)
  | tick (dtMs : Nat)
  | switchRung (newRung : Nat) (pressurePct : Nat) (upgrade : Bool)
  deriving DecidableEq, Repr

def step (c : Config) (s : State) : Event → Option State
  | .arrive n =>
    some { s with queued := s.queued + n }
  | .burstExpand targetCap =>
    -- Burst expansion is disallowed while draining, and bounded by `[nominal, maxCap]`.
    if s.draining then none
    else if targetCap < s.admitCap || targetCap > c.maxCap then none
    else some { s with admitCap := targetCap }
  | .admit n =>
    if n > s.queued then none
    else if s.active + n > s.admitCap then none
    else if s.draining && s.active + n > c.nominal then none
    else
      let active' := s.active + n
      let draining' := s.draining && active' > c.nominal
      let cap' := if draining' then max c.nominal active' else s.admitCap
      some { s with active := active', queued := s.queued - n, admitCap := cap', draining := draining' }
  | .enterDrain =>
    if s.active ≤ c.nominal then none
    else some { s with draining := true, admitCap := max c.nominal s.active }
  | .complete n =>
    if n > s.active then none
    else
      let active' := s.active - n
      let cap' := if s.draining then max c.nominal active' else s.admitCap
      let draining' := s.draining && active' > c.nominal
      some { s with active := active', admitCap := cap', draining := draining' }
  | .tick dtMs =>
    some { s with dwellElapsedMs := s.dwellElapsedMs + dtMs, dwellElapsedSteps := s.dwellElapsedSteps + 1 }
  | .switchRung newRung pressurePct upgrade =>
    let dwelled := s.dwellElapsedMs ≥ c.dwellMs || s.dwellElapsedSteps ≥ c.dwellSteps
    let hysteresis := (upgrade && pressurePct ≥ 8) || (!upgrade && pressurePct ≥ 12)
    if !dwelled || !hysteresis then none
    else if newRung < c.nominal || newRung > c.maxCap then none
    else some { s with rung := newRung, dwellElapsedMs := 0, dwellElapsedSteps := 0 }

theorem step_preserves {c : Config} {s s' : State} {e : Event}
    (hi : s.Inv c) (h : step c s e = some s') : s'.Inv c := by
  have hcn : c.nominal ≤ c.maxCap := by
    have hv := hi.cfg_valid
    simp only [Config.valid, Bool.and_eq_true, decide_eq_true_eq] at hv
    omega
  cases e with
  | arrive n =>
    simp only [step, Option.some.injEq] at h; subst h
    exact ⟨hi.cfg_valid, hi.active_le_cap, hi.cap_ge_nominal, hi.cap_le_max, hi.drain_eq⟩
  | burstExpand targetCap =>
    simp only [step] at h
    split at h
    · simp at h
    · rename_i hnd
      split at h
      · simp at h
      · rename_i hbounds
        simp only [Option.some.injEq] at h; subst h
        have hge : s.admitCap ≤ targetCap := by
          simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at hbounds
          omega
        have hle : targetCap ≤ c.maxCap := by
          simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at hbounds
          omega
        refine ⟨hi.cfg_valid, ?_, ?_, hle, ?_⟩
        · dsimp only; have := hi.active_le_cap; omega
        · dsimp only; have := hi.cap_ge_nominal; omega
        · intro hd; exfalso; exact hnd hd
  | admit n =>
    simp only [step] at h
    split at h
    · simp at h
    · split at h
      · simp at h
      · rename_i hcap
        split at h
        · simp at h
        · rename_i hdn
          simp only [Option.some.injEq] at h; subst h
          have hact : s.active + n ≤ s.admitCap := by omega
          have hnd : (s.draining && decide (s.active + n > c.nominal)) = false := by
            cases h0 : s.draining
            · simp
            · simp only [Bool.true_and, decide_eq_false_iff_not]
              intro hgt
              exact hdn (by simp [h0, hgt])
          refine ⟨hi.cfg_valid, ?_, ?_, ?_, ?_⟩
          · simp [hnd]; exact hact
          · simp [hnd]; exact hi.cap_ge_nominal
          · simp [hnd]; exact hi.cap_le_max
          · intro hd; simp [hnd] at hd
  | enterDrain =>
    simp only [step] at h
    split at h
    · simp at h
    · simp only [Option.some.injEq] at h; subst h
      have hact : s.active ≤ c.maxCap := Nat.le_trans hi.active_le_cap hi.cap_le_max
      refine ⟨hi.cfg_valid, ?_, ?_, ?_, ?_⟩
      · exact Nat.le_max_right _ _
      · exact Nat.le_max_left _ _
      · exact Nat.max_le.mpr ⟨hcn, hact⟩
      · intro _; rfl
  | complete n =>
    simp only [step] at h
    split at h
    · simp at h
    · simp only [Option.some.injEq] at h; subst h
      have hact : s.active - n ≤ s.admitCap := Nat.le_trans (Nat.sub_le _ _) hi.active_le_cap
      have hactMax : s.active - n ≤ c.maxCap := Nat.le_trans hact hi.cap_le_max
      refine ⟨hi.cfg_valid, ?_, ?_, ?_, ?_⟩
      · cases s.draining
        · simpa using hact
        · simpa using Nat.le_max_right c.nominal (s.active - n)
      · cases s.draining
        · simpa using hi.cap_ge_nominal
        · simpa using Nat.le_max_left c.nominal (s.active - n)
      · cases s.draining
        · simpa using hi.cap_le_max
        · simpa using Nat.max_le.mpr ⟨hcn, hactMax⟩
      · intro hd
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hd
        simp [hd.1]
  | tick dtMs =>
    simp only [step, Option.some.injEq] at h; subst h
    exact ⟨hi.cfg_valid, hi.active_le_cap, hi.cap_ge_nominal, hi.cap_le_max, hi.drain_eq⟩
  | switchRung newRung pressurePct upgrade =>
    simp only [step] at h
    split at h
    · simp at h
    · split at h
      · simp at h
      · simp only [Option.some.injEq] at h; subst h
        exact ⟨hi.cfg_valid, hi.active_le_cap, hi.cap_ge_nominal, hi.cap_le_max, hi.drain_eq⟩

/-- Invariant 1 (Monotonic Burst Draining): while draining, every completion contracts
    `admitCap` monotonically (`s'.admitCap ≤ s.admitCap`). -/
theorem drain_monotonic {c : Config} {s s' : State} {n : Nat}
    (hi : s.Inv c) (hd : s.draining = true) (h : step c s (.complete n) = some s') :
    s'.admitCap ≤ s.admitCap := by
  simp only [step] at h
  split at h
  · simp at h
  · simp only [Option.some.injEq] at h; subst h
    have hcap := hi.drain_eq hd
    simp only [hd, ↓reduceIte, hcap]
    exact Nat.max_le.mpr ⟨Nat.le_max_left _ _, Nat.le_trans (Nat.sub_le _ _) (Nat.le_max_right _ _)⟩

/-- Invariant 2 (Nominal Steady-State Floor): under every reachable state, `admitCap ≥ nominal`. -/
theorem steady_state_floor {c : Config} {s : State} (hi : s.Inv c) :
    c.nominal ≤ s.admitCap :=
  hi.cap_ge_nominal

/-- Objective-Invariant ITL Guard: every valid config—whether `latency` or `throughput`—keeps
    a strictly positive closed-loop ITL budget (`0 < itlBudgetMs`). -/
theorem objective_preserves_itl_guard (c : Config) (hv : c.valid = true) :
    0 < c.itlBudgetMs := by
  simp only [Config.valid, Bool.and_eq_true, decide_eq_true_eq] at hv
  omega

def run (c : Config) : State → List Event → Option State
  | s, [] => some s
  | s, e :: es => (step c s e).bind fun s' => run c s' es

def traceOk (c : Config) (events : List Event) : Bool :=
  c.valid && (run c (State.init c) events).isSome

theorem run_preserves (c : Config) :
    ∀ (es : List Event) {s s' : State}, s.Inv c → run c s es = some s' → s'.Inv c
  | [], _, _, hi, h => by simp only [run, Option.some.injEq] at h; exact h ▸ hi
  | e :: es, s, s', hi, h => by
    simp only [run] at h
    cases hs : step c s e with
    | none => simp [hs] at h
    | some t =>
      simp only [hs, Option.bind_some] at h
      exact run_preserves c es (step_preserves hi hs) h

theorem traceOk_sound (c : Config) (events : List Event) (h : traceOk c events = true) :
    ∀ n, ∃ s, run c (State.init c) (events.take n) = some s ∧ s.Inv c := by
  intro n
  simp only [traceOk, Bool.and_eq_true] at h
  obtain ⟨hv, hsome⟩ := h
  have prefix_ok : ∀ (es : List Event) (s : State) (k : Nat), (run c s es).isSome →
      (run c s (es.take k)).isSome := by
    intro es
    induction es with
    | nil => intro s k _; simp [run]
    | cons e rest ih =>
      intro s k hs0
      cases k with
      | zero => simp [run]
      | succ k =>
        simp only [run, List.take_succ_cons] at hs0 ⊢
        cases hs : step c s e with
        | none => simp [hs] at hs0
        | some t => simp only [hs, Option.bind_some] at hs0 ⊢; exact ih t k hs0
  have hpref := prefix_ok events (State.init c) n hsome
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.mp hpref
  exact ⟨t, ht, run_preserves c _ (init_inv hv) ht⟩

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

private def parseObjective (s : String) : Except String Objective :=
  match s with
  | "latency" => return .latency
  | "throughput" => return .throughput
  | other => throw s!"unknown objective {other}"

private def parseConfig (j : Json) : Except String Config := do
  exactKeys j ["nominal", "max_cap", "dwell_ms", "dwell_steps", "itl_budget_ms", "objective"]
  return {
    nominal := (← nat j "nominal"),
    maxCap := (← nat j "max_cap"),
    dwellMs := (← nat j "dwell_ms"),
    dwellSteps := (← nat j "dwell_steps"),
    itlBudgetMs := (← nat j "itl_budget_ms"),
    objective := (← parseObjective (← j.getObjValAs? String "objective"))
  }

private def parseEvent (j : Json) : Except String Event := do
  match ← j.getObjValAs? String "op" with
  | "arrive" => exactKeys j ["op", "n"]; return .arrive (← nat j "n")
  | "burst_expand" => exactKeys j ["op", "target_cap"]; return .burstExpand (← nat j "target_cap")
  | "admit" => exactKeys j ["op", "n"]; return .admit (← nat j "n")
  | "enter_drain" => exactKeys j ["op"]; return .enterDrain
  | "complete" => exactKeys j ["op", "n"]; return .complete (← nat j "n")
  | "tick" => exactKeys j ["op", "dt_ms"]; return .tick (← nat j "dt_ms")
  | "switch_rung" =>
    exactKeys j ["op", "new_rung", "pressure_pct", "upgrade"]
    return .switchRung (← nat j "new_rung") (← nat j "pressure_pct") (← j.getObjValAs? Bool "upgrade")
  | other => throw s!"unknown mux_sched op {other}"

def runTrace (j : Json) : Except String String := do
  exactKeys j ["schema", "config", "events"]
  if (← nat j "schema") != 1 then throw "unsupported mux_sched schema"
  let cfg ← parseConfig (← j.getObjVal? "config")
  if !cfg.valid then throw "invalid mux_sched config (nominal, dwell, or ITL budget guard violated)"
  let raw ← j.getObjValAs? (List Json) "events"
  let events ← raw.mapM parseEvent
  let mut s := State.init cfg
  for (e, i) in events.zip (List.range events.length) do
    match step cfg s e with
    | some t => s := t
    | none => throw s!"event {i} ({repr e}) violated stability invariant"
  if !traceOk cfg events then throw "mux_sched trace rejected"
  return s!"traceOk_sound + drain_monotonic + steady_state_floor + objective_preserves_itl_guard: {events.length} events satisfy Invariants 1-3 and ITL guard under {repr cfg.objective}"

end Plow.MuxSched
