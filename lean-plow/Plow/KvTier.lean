/-
# Plow.KvTier — two-tier KV block store and VMM boundary lifecycle (`kv_tier_trace.v1`).

Models the runtime contract between `memory/kv_store.rs` and `memory/vmm.rs`:

* Blocks live in `device`, `spilling (retainDev)`, `host`, or `restoring (fence)` with
  reference counts (`deps`) and active transfer holds (`holds`).
* Boundaries track whether the pool considers them host-resident (`onHost`) and their
  referenced block ids.
* `reclaimable` tracks the exact number of `device`-resident blocks with `deps = 0`
  (matching `Inner::reclaimable_slots`).

Proved invariants (`State.Inv`):
1. **Exact reclaimable headroom**: `s.reclaimable = countReclaimable s.blocks` at every step.
2. **DMA / UAF safety**: `reclaimDevice` requires `tier = device`, `deps = 0`, `holds = 0`;
   `reapSpill` and `reapRestore` require `holds = 0`; `evictHost` requires `holds = 0` on
   dropped blocks.
3. **Spurious-eviction freedom** (`busy_spill_no_host_eviction`): `SpillOutcome.busy` never
   increments `hostEvictions` and never alters boundaries; `evictHost` is enabled only after
   `SpillOutcome.hostFull`.
4. **Honest partial-restore accounting** (`oom_restore_keeps_host`): a partial/OOM restore
   (`complete = false`) keeps `onHost = true` rather than falsely flipping to `Device`.
-/
import Lean.Data.Json

namespace Plow.KvTier

inductive Tier where
  | device
  | spilling (retainDev : Bool)
  | host
  | restoring (fence : Bool)
  deriving DecidableEq, Repr

inductive SpillOutcome where
  | spilled
  | hostFull
  | busy
  deriving DecidableEq, Repr

structure Block where
  id : Nat
  tier : Tier
  deps : Nat
  holds : Nat
  deriving DecidableEq, Repr

structure Boundary where
  id : Nat
  onHost : Bool
  blocks : List Nat
  deriving DecidableEq, Repr

structure State where
  blocks : List Block
  boundaries : List Boundary
  reclaimable : Nat
  hostEvictions : Nat
  lastHostFull : Bool
  deriving DecidableEq, Repr

def State.empty : State :=
  { blocks := [], boundaries := [], reclaimable := 0, hostEvictions := 0, lastHostFull := false }

def Block.isReclaimable (b : Block) : Bool :=
  b.tier == .device && b.deps == 0

def countReclaimable (bs : List Block) : Nat :=
  bs.foldl (fun acc b => if b.isReclaimable then acc + 1 else acc) 0

def countReclaimableRec : List Block → Nat
  | [] => 0
  | b :: rest => (if b.isReclaimable then 1 else 0) + countReclaimableRec rest

theorem countReclaimable_eq_rec (bs : List Block) :
    countReclaimable bs = countReclaimableRec bs := by
  have go : ∀ (l : List Block) (acc : Nat),
      l.foldl (fun a b => if b.isReclaimable then a + 1 else a) acc =
        acc + countReclaimableRec l := by
    intro l
    induction l with
    | nil => intro acc; simp [countReclaimableRec]
    | cons b rest ih =>
      intro acc
      simp only [List.foldl, countReclaimableRec]
      cases h : b.isReclaimable
      · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
        exact ih acc
      · simp only [↓reduceIte]
        rw [ih (acc + 1)]
        omega
  simpa [countReclaimable] using go bs 0

def findBlock (bs : List Block) (id : Nat) : Option Block :=
  bs.find? (·.id == id)

def findBoundary (bds : List Boundary) (id : Nat) : Option Boundary :=
  bds.find? (·.id == id)

def updateBlock (bs : List Block) (id : Nat) (f : Block → Block) : List Block :=
  bs.map (fun b => if b.id == id then f b else b)

def removeBlock (bs : List Block) (id : Nat) : List Block :=
  bs.filter (·.id != id)

def updateBoundary (bds : List Boundary) (id : Nat) (f : Boundary → Boundary) : List Boundary :=
  bds.map (fun b => if b.id == id then f b else b)

def removeBoundary (bds : List Boundary) (id : Nat) : List Boundary :=
  bds.filter (·.id != id)

def blockFreeToSpill (b : Block) : Bool :=
  b.tier == .device && b.holds == 0

def blockIsBusy (b : Block) : Bool :=
  b.holds > 0 || b.tier == .spilling true || b.tier == .restoring false || b.tier == .restoring true

def allHostOrSpilling (bs : List Block) (ids : List Nat) : Bool :=
  ids.all fun id =>
    match findBlock bs id with
    | some b => b.tier != .host
    | none => true

/-- State invariant checked at every prefix of an accepted trace. -/
structure State.Inv (s : State) : Prop where
  reclaimable_exact : s.reclaimable = countReclaimableRec s.blocks
  ids_nodup : (s.blocks.map (·.id)).Nodup
  boundary_ids_nodup : (s.boundaries.map (·.id)).Nodup

theorem empty_inv : State.empty.Inv := by
  exact ⟨by simp [State.empty, countReclaimableRec], by simp [State.empty], by simp [State.empty]⟩

inductive Event where
  | acquire (id : Nat)
  | addDep (id : Nat)
  | releaseDep (id : Nat)
  | hold (id : Nat)
  | unhold (id : Nat)
  | publishBoundary (bid : Nat) (blocks : List Nat)
  | spillStart (bid : Nat) (outcome : SpillOutcome)
  | cancelSpill (id : Nat)
  | reapSpill (id : Nat)
  | evictHost (bid : Nat)
  | restoreStart (bid : Nat) (complete : Bool)
  | reapRestore (id : Nat)
  | reclaimDevice (id : Nat)
  deriving DecidableEq, Repr

private theorem map_id_updateBlock (bs : List Block) (id : Nat) (f : Block → Block)
    (hf : ∀ b, (f b).id = b.id) :
    (updateBlock bs id f).map (·.id) = bs.map (·.id) := by
  induction bs with
  | nil => rfl
  | cons b rest ih =>
    simp only [updateBlock, List.map_cons]
    split
    · simp only [hf, List.cons.injEq, true_and]; exact ih
    · simp only [List.cons.injEq, true_and]; exact ih

private theorem map_id_updateBoundary (bds : List Boundary) (id : Nat) (f : Boundary → Boundary)
    (hf : ∀ b, (f b).id = b.id) :
    (updateBoundary bds id f).map (·.id) = bds.map (·.id) := by
  induction bds with
  | nil => rfl
  | cons b rest ih =>
    simp only [updateBoundary, List.map_cons]
    split
    · simp only [hf, List.cons.injEq, true_and]; exact ih
    · simp only [List.cons.injEq, true_and]; exact ih

private theorem nodup_updateBlock (bs : List Block) (id : Nat) (f : Block → Block)
    (hf : ∀ b, (f b).id = b.id) (hnd : (bs.map (·.id)).Nodup) :
    ((updateBlock bs id f).map (·.id)).Nodup := by
  rw [map_id_updateBlock bs id f hf]
  exact hnd

private theorem nodup_updateBoundary (bds : List Boundary) (id : Nat) (f : Boundary → Boundary)
    (hf : ∀ b, (f b).id = b.id) (hnd : (bds.map (·.id)).Nodup) :
    ((updateBoundary bds id f).map (·.id)).Nodup := by
  rw [map_id_updateBoundary bds id f hf]
  exact hnd

private theorem nodup_filter_map_id {α : Type} (l : List α) (g : α → Nat) (p : α → Bool)
    (h : (l.map g).Nodup) : ((l.filter p).map g).Nodup := by
  exact h.sublist (List.Sublist.map g (List.filter_sublist l))

private theorem nodup_cons_of_not_any {α : Type} (l : List α) (g : α → Nat) (x : α)
    (hnd : (l.map g).Nodup) (habs : l.any (fun y => g y == g x) = false) :
    ((x :: l).map g).Nodup := by
  simp only [List.map_cons, List.nodup_cons]
  refine ⟨?_, hnd⟩
  intro hmem
  rw [List.mem_map] at hmem
  obtain ⟨y, hy, hgy⟩ := hmem
  have : l.any (fun z => g z == g x) = true := by
    rw [List.any_eq_true]
    exact ⟨y, hy, by simp [hgy]⟩
  rw [habs] at this
  exact Bool.false_ne_true this

private theorem map_id_map_same (bs : List Block) (f : Block → Block)
    (hf : ∀ b, (f b).id = b.id) :
    (bs.map f).map (·.id) = bs.map (·.id) := by
  induction bs with
  | nil => rfl
  | cons b rest ih =>
    simp only [List.map_cons, hf, List.cons.injEq, true_and]
    exact ih

def step (s : State) : Event → Option State
  | .acquire id =>
    if s.blocks.any (·.id == id) then none
    else
      let b : Block := { id, tier := .device, deps := 1, holds := 0 }
      let bs := b :: s.blocks
      some { s with blocks := bs, reclaimable := countReclaimable bs, lastHostFull := false }
  | .addDep id =>
    match findBlock s.blocks id with
    | none => none
    | some _ =>
      let bs := updateBlock s.blocks id (fun b => { b with deps := b.deps + 1 })
      some { s with blocks := bs, reclaimable := countReclaimable bs }
  | .releaseDep id =>
    match findBlock s.blocks id with
    | none => none
    | some b =>
      if b.deps == 0 then none
      else
        let bs := updateBlock s.blocks id (fun x => { x with deps := x.deps - 1 })
        some { s with blocks := bs, reclaimable := countReclaimable bs }
  | .hold id =>
    match findBlock s.blocks id with
    | none => none
    | some _ =>
      let bs := updateBlock s.blocks id (fun b => { b with holds := b.holds + 1 })
      some { s with blocks := bs, reclaimable := countReclaimable bs }
  | .unhold id =>
    match findBlock s.blocks id with
    | none => none
    | some b =>
      if b.holds == 0 then none
      else
        let bs := updateBlock s.blocks id (fun x => { x with holds := x.holds - 1 })
        some { s with blocks := bs, reclaimable := countReclaimable bs }
  | .publishBoundary bid bids =>
    if s.boundaries.any (·.id == bid) then none
    else if !bids.all (fun id => (findBlock s.blocks id).isSome) then none
    else
      let bd : Boundary := { id := bid, onHost := false, blocks := bids }
      some { s with boundaries := bd :: s.boundaries, lastHostFull := false }
  | .spillStart bid outcome =>
    match findBoundary s.boundaries bid with
    | none => none
    | some bd =>
      if bd.onHost then none
      else
        match outcome with
        | .spilled =>
          let bs := s.blocks.map fun b =>
            if bd.blocks.contains b.id && blockFreeToSpill b then
              { b with tier := .spilling false }
            else b
          let bds := updateBoundary s.boundaries bid (fun x => { x with onHost := true })
          some { s with
            blocks := bs,
            boundaries := bds,
            reclaimable := countReclaimable bs,
            lastHostFull := false }
        | .hostFull =>
          -- Atomic rollback: staged host slots revert; boundary remains on device; enables host LRU eviction.
          some { s with lastHostFull := true }
        | .busy =>
          -- Busy requires at least one referenced block to be held, restoring, or spill-cancelled;
          -- never modifies boundaries or hostEvictions and never arms `lastHostFull`.
          let hasBusy := bd.blocks.any fun id =>
            match findBlock s.blocks id with
            | some b => blockIsBusy b
            | none => false
          if hasBusy then some { s with lastHostFull := false } else none
  | .cancelSpill id =>
    match findBlock s.blocks id with
    | some b =>
      if b.tier == .spilling false then
        let bs := updateBlock s.blocks id (fun x => { x with tier := .spilling true })
        some { s with blocks := bs, reclaimable := countReclaimable bs }
      else none
    | none => none
  | .reapSpill id =>
    match findBlock s.blocks id with
    | some b =>
      if b.holds != 0 then none
      else
        match b.tier with
        | .spilling retainDev =>
          let nextTier := if retainDev then Tier.device else Tier.host
          let bs := updateBlock s.blocks id (fun x => { x with tier := nextTier })
          some { s with blocks := bs, reclaimable := countReclaimable bs }
        | _ => none
    | none => none
  | .evictHost bid =>
    -- Host eviction is ONLY enabled after `SpillOutcome.hostFull`, never after `Busy`.
    if !s.lastHostFull then none
    else
      match findBoundary s.boundaries bid with
      | none => none
      | some bd =>
        if !bd.onHost then none
        else
          let safe := bd.blocks.all fun id =>
            match findBlock s.blocks id with
            | some b => b.holds == 0
            | none => true
          if !safe then none
          else
            let bds := removeBoundary s.boundaries bid
            some { s with boundaries := bds, hostEvictions := s.hostEvictions + 1 }
  | .restoreStart bid complete =>
    match findBoundary s.boundaries bid with
    | none => none
    | some bd =>
      if !bd.onHost then none
      else if complete then
        let bs := s.blocks.map fun b =>
          if bd.blocks.contains b.id then
            match b.tier with
            | .host => { b with tier := .restoring true }
            | .spilling false => { b with tier := .spilling true }
            | _ => b
          else b
        let bds := updateBoundary s.boundaries bid (fun x => { x with onHost := false })
        some { s with
          blocks := bs,
          boundaries := bds,
          reclaimable := countReclaimable bs,
          lastHostFull := false }
      else
        -- Device OOM left blocks on host: boundary MUST stay `onHost = true`.
        some { s with lastHostFull := false }
  | .reapRestore id =>
    match findBlock s.blocks id with
    | some b =>
      if b.holds != 0 then none
      else if b.tier == .restoring true then
        let bs := updateBlock s.blocks id (fun x => { x with tier := .device })
        some { s with blocks := bs, reclaimable := countReclaimable bs }
      else none
    | none => none
  | .reclaimDevice id =>
    match findBlock s.blocks id with
    | some b =>
      if b.tier == .device && b.deps == 0 && b.holds == 0 then
        let bs := removeBlock s.blocks id
        some { s with blocks := bs, reclaimable := countReclaimable bs }
      else none
    | none => none

theorem step_preserves {s s' : State} {e : Event} (hi : s.Inv) (h : step s e = some s') :
    s'.Inv := by
  cases e with
  | acquire id =>
    simp only [step] at h
    split at h
    · simp at h
    · rename_i habs
      simp only [Option.some.injEq] at h; subst h
      have hf : s.blocks.any (fun y => y.id == id) = false := by
        cases h0 : s.blocks.any (fun y => y.id == id)
        · rfl
        · exfalso; exact habs h0
      refine ⟨countReclaimable_eq_rec _, ?_, hi.boundary_ids_nodup⟩
      exact nodup_cons_of_not_any s.blocks (·.id) { id, tier := .device, deps := 1, holds := 0 }
        hi.ids_nodup hf
  | addDep id =>
    simp only [step] at h
    cases hf : findBlock s.blocks id with
    | none => simp [hf] at h
    | some b =>
      simp only [hf, Option.some.injEq] at h; subst h
      refine ⟨countReclaimable_eq_rec _, ?_, hi.boundary_ids_nodup⟩
      dsimp only
      exact nodup_updateBlock _ _ _ (fun _ => rfl) hi.ids_nodup
  | releaseDep id =>
    simp only [step] at h
    cases hf : findBlock s.blocks id with
    | none => simp [hf] at h
    | some b =>
      simp only [hf] at h
      split at h
      · simp at h
      · simp only [Option.some.injEq] at h; subst h
        refine ⟨countReclaimable_eq_rec _, ?_, hi.boundary_ids_nodup⟩
        dsimp only
        exact nodup_updateBlock _ _ _ (fun _ => rfl) hi.ids_nodup
  | hold id =>
    simp only [step] at h
    cases hf : findBlock s.blocks id with
    | none => simp [hf] at h
    | some b =>
      simp only [hf, Option.some.injEq] at h; subst h
      refine ⟨countReclaimable_eq_rec _, ?_, hi.boundary_ids_nodup⟩
      dsimp only
      exact nodup_updateBlock _ _ _ (fun _ => rfl) hi.ids_nodup
  | unhold id =>
    simp only [step] at h
    cases hf : findBlock s.blocks id with
    | none => simp [hf] at h
    | some b =>
      simp only [hf] at h
      split at h
      · simp at h
      · simp only [Option.some.injEq] at h; subst h
        refine ⟨countReclaimable_eq_rec _, ?_, hi.boundary_ids_nodup⟩
        dsimp only
        exact nodup_updateBlock _ _ _ (fun _ => rfl) hi.ids_nodup
  | publishBoundary bid bids =>
    simp only [step] at h
    split at h
    · simp at h
    · rename_i habs
      split at h
      · simp at h
      · simp only [Option.some.injEq] at h; subst h
        have hf : s.boundaries.any (fun y => y.id == bid) = false := by
          cases h0 : s.boundaries.any (fun y => y.id == bid)
          · rfl
          · exfalso; exact habs h0
        refine ⟨hi.reclaimable_exact, hi.ids_nodup, ?_⟩
        exact nodup_cons_of_not_any s.boundaries (·.id) { id := bid, onHost := false, blocks := bids }
          hi.boundary_ids_nodup hf
  | spillStart bid outcome =>
    simp only [step] at h
    cases hf : findBoundary s.boundaries bid with
    | none => simp [hf] at h
    | some bd =>
      simp only [hf] at h
      split at h
      · simp at h
      · cases outcome with
        | spilled =>
          simp only [Option.some.injEq] at h; subst h
          refine ⟨countReclaimable_eq_rec _, ?_, ?_⟩
          · dsimp only
            rw [map_id_map_same]
            · exact hi.ids_nodup
            · intro b; split <;> rfl
          · dsimp only
            exact nodup_updateBoundary _ _ _ (fun _ => rfl) hi.boundary_ids_nodup
        | hostFull =>
          simp only [Option.some.injEq] at h; subst h
          exact ⟨hi.reclaimable_exact, hi.ids_nodup, hi.boundary_ids_nodup⟩
        | busy =>
          simp only at h
          split at h
          · simp only [Option.some.injEq] at h; subst h
            exact ⟨hi.reclaimable_exact, hi.ids_nodup, hi.boundary_ids_nodup⟩
          · simp at h
  | cancelSpill id =>
    simp only [step] at h
    cases hf : findBlock s.blocks id with
    | none => simp [hf] at h
    | some b =>
      simp only [hf] at h
      split at h
      · simp only [Option.some.injEq] at h; subst h
        refine ⟨countReclaimable_eq_rec _, ?_, hi.boundary_ids_nodup⟩
        dsimp only
        exact nodup_updateBlock _ _ _ (fun _ => rfl) hi.ids_nodup
      · simp at h
  | reapSpill id =>
    simp only [step] at h
    cases hf : findBlock s.blocks id with
    | none => simp [hf] at h
    | some b =>
      simp only [hf] at h
      split at h
      · simp at h
      · cases ht : b.tier with
        | spilling retainDev =>
          simp only [ht, Option.some.injEq] at h; subst h
          refine ⟨countReclaimable_eq_rec _, ?_, hi.boundary_ids_nodup⟩
          dsimp only
          exact nodup_updateBlock _ _ _ (fun _ => rfl) hi.ids_nodup
        | device => simp [ht] at h
        | host => simp [ht] at h
        | restoring _ => simp [ht] at h
  | evictHost bid =>
    simp only [step] at h
    split at h
    · simp at h
    · cases hf : findBoundary s.boundaries bid with
      | none => simp [hf] at h
      | some bd =>
        simp only [hf] at h
        split at h
        · simp at h
        · split at h
          · simp at h
          · simp only [Option.some.injEq] at h; subst h
            exact ⟨hi.reclaimable_exact, hi.ids_nodup,
              nodup_filter_map_id s.boundaries (·.id) _ hi.boundary_ids_nodup⟩
  | restoreStart bid complete =>
    simp only [step] at h
    cases hf : findBoundary s.boundaries bid with
    | none => simp [hf] at h
    | some bd =>
      simp only [hf] at h
      split at h
      · simp at h
      · cases complete with
        | true =>
          simp only [↓reduceIte, Option.some.injEq] at h; subst h
          refine ⟨countReclaimable_eq_rec _, ?_, ?_⟩
          · dsimp only
            rw [map_id_map_same]
            · exact hi.ids_nodup
            · intro b
              split
              · cases b.tier with
                | spilling r => cases r <;> rfl
                | device => rfl
                | host => rfl
                | restoring _ => rfl
              · rfl
          · dsimp only
            exact nodup_updateBoundary _ _ _ (fun _ => rfl) hi.boundary_ids_nodup
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at h; subst h
          exact ⟨hi.reclaimable_exact, hi.ids_nodup, hi.boundary_ids_nodup⟩
  | reapRestore id =>
    simp only [step] at h
    cases hf : findBlock s.blocks id with
    | none => simp [hf] at h
    | some b =>
      simp only [hf] at h
      split at h
      · simp at h
      · split at h
        · simp only [Option.some.injEq] at h; subst h
          refine ⟨countReclaimable_eq_rec _, ?_, hi.boundary_ids_nodup⟩
          dsimp only
          exact nodup_updateBlock _ _ _ (fun _ => rfl) hi.ids_nodup
        · simp at h
  | reclaimDevice id =>
    simp only [step] at h
    cases hf : findBlock s.blocks id with
    | none => simp [hf] at h
    | some b =>
      simp only [hf] at h
      split at h
      · simp only [Option.some.injEq] at h; subst h
        exact ⟨countReclaimable_eq_rec _,
          nodup_filter_map_id s.blocks (·.id) _ hi.ids_nodup, hi.boundary_ids_nodup⟩
      · simp at h

/-- Key safety lemma: `SpillOutcome.busy` never evicts host boundaries and never arms `lastHostFull`. -/
theorem busy_spill_no_host_eviction {s s' : State} {bid : Nat}
    (h : step s (.spillStart bid .busy) = some s') :
    s'.hostEvictions = s.hostEvictions ∧ s'.boundaries = s.boundaries ∧ s'.lastHostFull = false := by
  simp only [step] at h
  cases hf : findBoundary s.boundaries bid with
  | none => simp [hf] at h
  | some bd =>
    simp only [hf] at h
    split at h
    · simp at h
    · split at h
      · simp only [Option.some.injEq] at h; subst h
        exact ⟨rfl, rfl, rfl⟩
      · simp at h

/-- Key safety lemma: a partial/OOM restore (`complete = false`) leaves boundaries untouched
    (the target boundary remains `onHost = true`). -/
theorem oom_restore_keeps_host {s s' : State} {bid : Nat}
    (h : step s (.restoreStart bid false) = some s') :
    s'.boundaries = s.boundaries ∧
      ∃ bd, findBoundary s'.boundaries bid = some bd ∧ bd.onHost = true := by
  simp only [step] at h
  cases hf : findBoundary s.boundaries bid with
  | none => simp [hf] at h
  | some bd =>
    simp only [hf] at h
    split at h
    · simp at h
    · rename_i hnot
      simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at h; subst h
      have hon : bd.onHost = true := by
        cases h0 : bd.onHost
        · exfalso; exact hnot (by simp [h0])
        · rfl
      exact ⟨rfl, bd, hf, hon⟩

/-- Run the trace; `none` = some step violated the protocol. -/
def run : State → List Event → Option State
  | s, [] => some s
  | s, e :: es => (step s e).bind fun s' => run s' es

def traceOk (events : List Event) : Bool :=
  (run State.empty events).isSome

theorem run_preserves : ∀ (es : List Event) {s s' : State}, s.Inv → run s es = some s' → s'.Inv
  | [], _, _, hi, h => by simp only [run, Option.some.injEq] at h; exact h ▸ hi
  | e :: es, s, s', hi, h => by
    simp only [run] at h
    cases hs : step s e with
    | none => simp [hs] at h
    | some t =>
      simp only [hs, Option.bind_some] at h
      exact run_preserves es (step_preserves hi hs) h

theorem traceOk_sound (events : List Event) (h : traceOk events = true) :
    ∀ n, ∃ s, run State.empty (events.take n) = some s ∧ s.Inv := by
  intro n
  have prefix_ok : ∀ (es : List Event) (s : State) (k : Nat), (run s es).isSome →
      (run s (es.take k)).isSome := by
    intro es
    induction es with
    | nil => intro s k _; simp [run]
    | cons e rest ih =>
      intro s k hsome
      cases k with
      | zero => simp [run]
      | succ k =>
        simp only [run, List.take_succ_cons] at hsome ⊢
        cases hs : step s e with
        | none => simp [hs] at hsome
        | some t => simp only [hs, Option.bind_some] at hsome ⊢; exact ih t k hsome
  have hpref := prefix_ok events State.empty n h
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.mp hpref
  exact ⟨t, ht, run_preserves _ empty_inv ht⟩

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

private def parseOutcome (s : String) : Except String SpillOutcome :=
  match s with
  | "spilled" => return .spilled
  | "host_full" => return .hostFull
  | "busy" => return .busy
  | other => throw s!"unknown spill outcome {other}"

private def parseEvent (j : Json) : Except String Event := do
  match ← j.getObjValAs? String "op" with
  | "acquire" => exactKeys j ["op", "id"]; return .acquire (← nat j "id")
  | "add_dep" => exactKeys j ["op", "id"]; return .addDep (← nat j "id")
  | "release_dep" => exactKeys j ["op", "id"]; return .releaseDep (← nat j "id")
  | "hold" => exactKeys j ["op", "id"]; return .hold (← nat j "id")
  | "unhold" => exactKeys j ["op", "id"]; return .unhold (← nat j "id")
  | "publish_boundary" =>
    exactKeys j ["op", "bid", "blocks"]
    return .publishBoundary (← nat j "bid") (← j.getObjValAs? (List Nat) "blocks")
  | "spill_start" =>
    exactKeys j ["op", "bid", "outcome"]
    return .spillStart (← nat j "bid") (← parseOutcome (← j.getObjValAs? String "outcome"))
  | "cancel_spill" => exactKeys j ["op", "id"]; return .cancelSpill (← nat j "id")
  | "reap_spill" => exactKeys j ["op", "id"]; return .reapSpill (← nat j "id")
  | "evict_host" => exactKeys j ["op", "bid"]; return .evictHost (← nat j "bid")
  | "restore_start" =>
    exactKeys j ["op", "bid", "complete"]
    return .restoreStart (← nat j "bid") (← j.getObjValAs? Bool "complete")
  | "reap_restore" => exactKeys j ["op", "id"]; return .reapRestore (← nat j "id")
  | "reclaim_device" => exactKeys j ["op", "id"]; return .reclaimDevice (← nat j "id")
  | other => throw s!"unknown kv_tier op {other}"

def runTrace (j : Json) : Except String String := do
  exactKeys j ["schema", "events"]
  if (← nat j "schema") != 1 then throw "unsupported kv_tier_trace schema"
  let raw ← j.getObjValAs? (List Json) "events"
  let events ← raw.mapM parseEvent
  let mut s := State.empty
  for (e, i) in events.zip (List.range events.length) do
    match step s e with
    | some t => s := t
    | none => throw s!"event {i} ({repr e}) is not enabled"
  if !traceOk events then throw "kv_tier_trace rejected"
  return s!"traceOk_sound + busy_spill_no_host_eviction + oom_restore_keeps_host: {events.length} events satisfy exact reclaimable headroom, DMA/hold safety, busy-spill isolation, and honest partial-restore state"

end Plow.KvTier
