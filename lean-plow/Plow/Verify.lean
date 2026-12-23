/-
# Plow.Verify — executable address-map verifier.

Provides a decidable check on a concrete `AddrEntry` list + `CounterProtocol`:
every byte-overlapping pair has the bridging happens-before chain required by
`AddressMapSound`. The Bool verifier is proven sound against
`Plow.Memory.AddressMapSound`.

This is the "given an address map dumped from Rust, is it safe?" function.
The Rust FFI/IPC layer will feed JSON in; this module decides.
-/
import Plow.Basic
import Plow.Protocol
import Plow.Memory

namespace Plow.Verify

open Plow Plow.Protocol Plow.Memory

/-! ## Decidable primitives. -/

/-- Bool version of `bytesOverlap`. -/
def bytesOverlapB (off1 sz1 off2 sz2 : Nat) : Bool :=
  decide (off1 < off2 + sz2) && decide (off2 < off1 + sz1)

theorem bytesOverlapB_iff (off1 sz1 off2 sz2 : Nat) :
    bytesOverlapB off1 sz1 off2 sz2 = true ↔ bytesOverlap off1 sz1 off2 sz2 := by
  simp [bytesOverlapB, bytesOverlap]

/-- A direct edge `a → b` in the (counter ∪ resource-order) graph. -/
def directEdgeB {tg : TaskGraph} (p : CounterProtocol tg)
    (a b : Fin tg.n) : Bool :=
  (p.succs a).any (fun c => decide (c ∈ p.waits b))
  || (decide (p.resource a = p.resource b)
      && decide (p.streamIdx a < p.streamIdx b))

theorem directEdgeB_sound {tg : TaskGraph} (p : CounterProtocol tg)
    (a b : Fin tg.n) (h : directEdgeB p a b = true) :
    happensBefore p a b := by
  simp [directEdgeB] at h
  rcases h with hcnt | ⟨hres, hidx⟩
  · -- counter-gated
    obtain ⟨c, hc_succ, hc_wait⟩ := hcnt
    exact happensBefore.counter ⟨c, hc_succ, hc_wait⟩
  · exact happensBefore.resource ⟨hres, hidx⟩

/-! ## Fuel-bounded reachability. -/

/-- One iteration of reachability: extend the frontier with every node that
    has a direct edge from somewhere in the frontier. -/
def stepReach {tg : TaskGraph} (p : CounterProtocol tg)
    (reached : List (Fin tg.n)) : List (Fin tg.n) :=
  let candidates := (List.finRange tg.n).filter (fun b =>
    !reached.contains b && reached.any (fun a => directEdgeB p a b))
  reached ++ candidates

/-- Iterate `stepReach` `fuel` times from `[source]`. With `fuel = tg.n` this
    saturates (every reachable node is found). -/
def reachableUpTo {tg : TaskGraph} (p : CounterProtocol tg)
    (source : Fin tg.n) : Nat → List (Fin tg.n)
  | 0     => [source]
  | n + 1 => stepReach p (reachableUpTo p source n)

/-- Decidable happens-before via fuel-bounded reachability. Use
    `fuel = tg.n` for completeness; finite graphs saturate in n steps. -/
def happensBeforeB {tg : TaskGraph} (p : CounterProtocol tg)
    (a b : Fin tg.n) : Bool :=
  (reachableUpTo p a tg.n).contains b

/-- Soundness of `reachableUpTo`: every node in the reachable list is either
    the source, or reachable through some direct-edge chain. -/
theorem mem_reachableUpTo {tg : TaskGraph} (p : CounterProtocol tg)
    (a : Fin tg.n) (n : Nat) : ∀ (b : Fin tg.n),
    b ∈ reachableUpTo p a n → b = a ∨ happensBefore p a b := by
  induction n with
  | zero =>
    intro b h
    simp [reachableUpTo] at h
    exact Or.inl h
  | succ k ih =>
    intro b h
    simp [reachableUpTo, stepReach, List.mem_append, List.mem_filter,
          List.any_eq_true] at h
    rcases h with hin | ⟨_hin_range, _hnotin, hany⟩
    · exact ih b hin
    · obtain ⟨mid, hmid_in, hmid_edge⟩ := hany
      have hmid_step : happensBefore p mid b := directEdgeB_sound p mid b hmid_edge
      rcases ih mid hmid_in with heqa | hmid_hb
      · subst heqa; exact Or.inr hmid_step
      · exact Or.inr (happensBefore.trans hmid_hb hmid_step)

/-- Soundness of `happensBeforeB`: if it returns true, then `happensBefore`
    holds — unless `a = b`, which is also fine since the proof of
    `protocol_covers_deps` doesn't need `a ≠ b`. -/
theorem happensBeforeB_sound {tg : TaskGraph} (p : CounterProtocol tg)
    (a b : Fin tg.n) (h : happensBeforeB p a b = true) :
    a = b ∨ happensBefore p a b := by
  unfold happensBeforeB at h
  have hmem : b ∈ reachableUpTo p a tg.n := by
    simpa [List.contains, List.elem_eq_mem] using h
  rcases mem_reachableUpTo p a tg.n b hmem with heq | hhb
  · exact Or.inl heq.symm
  · exact Or.inr hhb

def verifyDependencies {tg : TaskGraph} (p : CounterProtocol tg) : Bool :=
  tg.edges.all fun (a, b) => a != b && happensBeforeB p a b

theorem verifyDependencies_sound {tg : TaskGraph} (p : CounterProtocol tg)
    (h : verifyDependencies p = true) :
    ∀ a b, (a, b) ∈ tg.edges → happensBefore p a b := by
  intro a b hab
  have edge := List.all_eq_true.mp h (a, b) hab
  simp only [Bool.and_eq_true, bne_iff_ne] at edge
  rcases happensBeforeB_sound p a b edge.2 with eq | hb
  · exact False.elim (edge.1 eq)
  · exact hb

def checkPath {tg : TaskGraph} (p : CounterProtocol tg)
    (a b : Fin tg.n) : List (Fin tg.n) → Bool
  | [] => directEdgeB p a b
  | mid :: rest => directEdgeB p a mid && checkPath p mid b rest

theorem checkPath_sound {tg : TaskGraph} (p : CounterProtocol tg)
    (a b : Fin tg.n) (path : List (Fin tg.n))
    (h : checkPath p a b path = true) : happensBefore p a b := by
  induction path generalizing a with
  | nil => exact directEdgeB_sound p a b h
  | cons mid rest ih =>
    simp only [checkPath, Bool.and_eq_true] at h
    exact happensBefore.trans (directEdgeB_sound p a mid h.1) (ih mid h.2)

def checkPaths {tg : TaskGraph} (p : CounterProtocol tg) :
    List (Fin tg.n × Fin tg.n) → List (List (Fin tg.n)) → Bool
  | [], [] => true
  | (a, b) :: edges, path :: paths => checkPath p a b path && checkPaths p edges paths
  | _, _ => false

theorem checkPaths_sound {tg : TaskGraph} (p : CounterProtocol tg)
    (edges : List (Fin tg.n × Fin tg.n)) (paths : List (List (Fin tg.n)))
    (h : checkPaths p edges paths = true) :
    ∀ a b, (a, b) ∈ edges → happensBefore p a b := by
  induction edges generalizing paths with
  | nil => simp
  | cons edge rest ih =>
    cases paths with
    | nil => simp [checkPaths] at h
    | cons path paths =>
      obtain ⟨a, b⟩ := edge
      simp only [checkPaths, Bool.and_eq_true] at h
      intro x y hxy
      rcases List.mem_cons.mp hxy with same | tail
      · cases same
        exact checkPath_sound p a b path h.1
      · exact ih paths h.2 x y tail


structure PathWitness (tg : TaskGraph) where
  source : Fin tg.n
  target : Fin tg.n
  via : List (Fin tg.n)

def witnessedBefore {tg : TaskGraph} (p : CounterProtocol tg)
    (paths : List (PathWitness tg)) (a b : Fin tg.n) : Bool :=
  paths.any fun w => decide (w.source = a) && decide (w.target = b) &&
    checkPath p w.source w.target w.via

theorem witnessedBefore_sound {tg : TaskGraph} (p : CounterProtocol tg)
    (paths : List (PathWitness tg)) (a b : Fin tg.n)
    (h : witnessedBefore p paths a b = true) : happensBefore p a b := by
  simp only [witnessedBefore, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨w, _, ⟨hs, ht⟩, hp⟩ := h
  have checked := checkPath_sound p w.source w.target w.via hp
  simpa [hs, ht] using checked

/-- Parent-pointer reachability certificate rooted at `a`: `parent[v] = some q` with `q < v`
    and a direct edge `q → v`. Parents strictly decrease, so every chain ends; the certificate
    is `n` numbers per source instead of one explicit path per queried pair. -/
def treeChain {tg : TaskGraph} (p : CounterProtocol tg) (a : Fin tg.n)
    (parent : Array (Option Nat)) (b : Fin tg.n) : Bool :=
  if a = b then true else
  match parent[b.val]? with
  | some (some q) =>
    if h : q < b.val then
      directEdgeB p ⟨q, Nat.lt_trans h b.isLt⟩ b && treeChain p a parent ⟨q, Nat.lt_trans h b.isLt⟩
    else false
  | _ => false
termination_by b.val

theorem treeChain_sound {tg : TaskGraph} (p : CounterProtocol tg) (a : Fin tg.n)
    (parent : Array (Option Nat)) (b : Fin tg.n) (h : treeChain p a parent b = true) :
    a = b ∨ happensBefore p a b := by
  rw [treeChain] at h
  by_cases hab : a = b
  · exact Or.inl hab
  · simp only [hab, if_false] at h
    split at h
    · rename_i q _
      split at h
      · rename_i hlt
        simp only [Bool.and_eq_true] at h
        have edge := directEdgeB_sound p _ b h.1
        rcases treeChain_sound p a parent ⟨q, Nat.lt_trans hlt b.isLt⟩ h.2 with same | before
        · rw [same]; exact Or.inr edge
        · exact Or.inr (happensBefore.trans before edge)
      · simp at h
    · simp at h
termination_by b.val

/-- `trees[a]` is the parent array of the certificate rooted at `a`, if supplied. -/
def treeBefore {tg : TaskGraph} (p : CounterProtocol tg) (trees : Array (Option (Array (Option Nat))))
    (a b : Fin tg.n) : Bool :=
  decide (a ≠ b) && match trees[a.val]? with
    | some (some parent) => treeChain p a parent b
    | _ => false

theorem treeBefore_sound {tg : TaskGraph} (p : CounterProtocol tg)
    (trees : Array (Option (Array (Option Nat)))) (a b : Fin tg.n)
    (h : treeBefore p trees a b = true) : happensBefore p a b := by
  simp only [treeBefore, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨hne, h⟩ := h
  split at h
  · rename_i parent _
    rcases treeChain_sound p a parent b h with same | before
    · exact absurd same hne
    · exact before
  · simp at h

/-- A decidable happens-before oracle together with its soundness. -/
structure Witness {tg : TaskGraph} (p : CounterProtocol tg) where
  before : Fin tg.n → Fin tg.n → Bool
  sound : ∀ a b, before a b = true → happensBefore p a b

def Witness.ofPaths {tg : TaskGraph} (p : CounterProtocol tg) (paths : List (PathWitness tg)) :
    Witness p := ⟨witnessedBefore p paths, witnessedBefore_sound p paths⟩

def Witness.ofTrees {tg : TaskGraph} (p : CounterProtocol tg)
    (trees : Array (Option (Array (Option Nat)))) : Witness p :=
  ⟨treeBefore p trees, treeBefore_sound p trees⟩

def entryBeforeVia {tg : TaskGraph} (p : CounterProtocol tg)
    (paths : List (PathWitness tg)) (a b : AddrEntry tg) : Bool :=
  (a.readers.all fun r => b.writers.all fun w => witnessedBefore p paths r w) &&
  (a.writers.all fun w => b.readers.all fun r => witnessedBefore p paths w r) &&
  (a.writers.all fun w₁ => b.writers.all fun w₂ => witnessedBefore p paths w₁ w₂)

def verifyAddressMapVia {tg : TaskGraph} (p : CounterProtocol tg)
    (entries : List (AddrEntry tg)) (paths : List (PathWitness tg)) : Bool :=
  entries.all fun a => entries.all fun b =>
    decide (a.name = b.name) || !bytesOverlapB a.offset a.size b.offset b.size
    || entryBeforeVia p paths a b
    || entryBeforeVia p paths b a

theorem verifyAddressMapVia_sound {tg : TaskGraph} (p : CounterProtocol tg)
    (entries : List (AddrEntry tg)) (paths : List (PathWitness tg))
    (h : verifyAddressMapVia p entries paths = true) : AddressMapSound p entries := by
  intro a b ha hb hne hov
  have pair := (List.all_eq_true.mp ((List.all_eq_true.mp h) a ha)) b hb
  have name : decide (a.name = b.name) = false := by simp [hne]
  have overlap : bytesOverlapB a.offset a.size b.offset b.size = true :=
    (bytesOverlapB_iff a.offset a.size b.offset b.size).mpr hov
  rw [name, overlap] at pair
  simp only [Bool.false_or, Bool.not_true, Bool.or_eq_true] at pair
  rcases pair with forward | backward
  · left
    simp only [entryBeforeVia, Bool.and_eq_true] at forward
    refine ⟨?_, ?_, ?_⟩
    · intro r hr w hw
      exact witnessedBefore_sound p paths r w
        ((List.all_eq_true.mp ((List.all_eq_true.mp forward.1.1) r hr)) w hw)
    · intro w hw r hr
      exact witnessedBefore_sound p paths w r
        ((List.all_eq_true.mp ((List.all_eq_true.mp forward.1.2) w hw)) r hr)
    · intro w₁ hw₁ w₂ hw₂
      exact witnessedBefore_sound p paths w₁ w₂
        ((List.all_eq_true.mp ((List.all_eq_true.mp forward.2) w₁ hw₁)) w₂ hw₂)
  · right
    simp only [entryBeforeVia, Bool.and_eq_true] at backward
    refine ⟨?_, ?_, ?_⟩
    · intro r hr w hw
      exact witnessedBefore_sound p paths r w
        ((List.all_eq_true.mp ((List.all_eq_true.mp backward.1.1) r hr)) w hw)
    · intro w hw r hr
      exact witnessedBefore_sound p paths w r
        ((List.all_eq_true.mp ((List.all_eq_true.mp backward.1.2) w hw)) r hr)
    · intro w₁ hw₁ w₂ hw₂
      exact witnessedBefore_sound p paths w₁ w₂
        ((List.all_eq_true.mp ((List.all_eq_true.mp backward.2) w₁ hw₁)) w₂ hw₂)

/-! ## The address-map verifier. -/

/-- Non-vacuous one-way ordering check: WAR (`a.readers → b.writers`),
    RAW (`a.writers → b.readers`), and WAW (`a.writers → b.writers`). -/
def entryBeforeB {tg : TaskGraph} (p : CounterProtocol tg)
    (a b : AddrEntry tg) : Bool :=
  (a.readers.all fun r => b.writers.all fun w => happensBeforeB p r w) &&
  (a.writers.all fun w => b.readers.all fun r => happensBeforeB p w r) &&
  (a.writers.all fun w₁ => b.writers.all fun w₂ => happensBeforeB p w₁ w₂)

/-- The verifier: for every distinct-name byte-overlapping pair, all
    conflicting accesses are ordered in at least one direction. -/
def verifyAddressMap {tg : TaskGraph} (p : CounterProtocol tg)
    (entries : List (AddrEntry tg)) : Bool :=
  entries.all fun a => entries.all fun b =>
    decide (a.name = b.name)
    || !bytesOverlapB a.offset a.size b.offset b.size
    || entryBeforeB p a b
    || entryBeforeB p b a

/-! ## Soundness theorem. -/

def entryBeforeLoose {tg : TaskGraph} (p : CounterProtocol tg)
    (a b : AddrEntry tg) : Prop :=
  (∀ r ∈ a.readers, ∀ w ∈ b.writers, r = w ∨ happensBefore p r w) ∧
  (∀ w ∈ a.writers, ∀ r ∈ b.readers, w = r ∨ happensBefore p w r) ∧
  (∀ w₁ ∈ a.writers, ∀ w₂ ∈ b.writers, w₁ = w₂ ∨ happensBefore p w₁ w₂)

def mayReclaimLoose {tg : TaskGraph} (p : CounterProtocol tg)
    (a b : AddrEntry tg) : Prop :=
  entryBeforeLoose p a b ∨ entryBeforeLoose p b a

def AddressMapSoundLoose {tg : TaskGraph} (p : CounterProtocol tg)
    (entries : List (AddrEntry tg)) : Prop :=
  ∀ a b, a ∈ entries → b ∈ entries → a.name ≠ b.name →
    bytesOverlap a.offset a.size b.offset b.size →
    mayReclaimLoose p a b

theorem verifyAddressMap_sound {tg : TaskGraph} (p : CounterProtocol tg)
    (entries : List (AddrEntry tg))
    (h : verifyAddressMap p entries = true) :
    AddressMapSoundLoose p entries := by
  intro a b ha hb hne hov
  have hpair : (
      decide (a.name = b.name)
      || !bytesOverlapB a.offset a.size b.offset b.size
      || entryBeforeB p a b
      || entryBeforeB p b a
    ) = true := by
    have h1 := (List.all_eq_true.mp h) a ha
    exact (List.all_eq_true.mp h1) b hb
  have hname_false : decide (a.name = b.name) = false := by
    simp [hne]
  have hov_true : bytesOverlapB a.offset a.size b.offset b.size = true :=
    (bytesOverlapB_iff a.offset a.size b.offset b.size).mpr hov
  rw [hname_false, hov_true] at hpair
  simp only [Bool.false_or, Bool.not_true, Bool.or_eq_true] at hpair
  rcases hpair with hfwd | hbwd
  · left
    simp only [entryBeforeB, Bool.and_eq_true] at hfwd
    refine ⟨?_, ?_, ?_⟩
    · intro r hr w hw
      exact happensBeforeB_sound p r w ((List.all_eq_true.mp ((List.all_eq_true.mp hfwd.1.1) r hr)) w hw)
    · intro w hw r hr
      exact happensBeforeB_sound p w r ((List.all_eq_true.mp ((List.all_eq_true.mp hfwd.1.2) w hw)) r hr)
    · intro w₁ hw₁ w₂ hw₂
      exact happensBeforeB_sound p w₁ w₂ ((List.all_eq_true.mp ((List.all_eq_true.mp hfwd.2) w₁ hw₁)) w₂ hw₂)
  · right
    simp only [entryBeforeB, Bool.and_eq_true] at hbwd
    refine ⟨?_, ?_, ?_⟩
    · intro r hr w hw
      exact happensBeforeB_sound p r w ((List.all_eq_true.mp ((List.all_eq_true.mp hbwd.1.1) r hr)) w hw)
    · intro w hw r hr
      exact happensBeforeB_sound p w r ((List.all_eq_true.mp ((List.all_eq_true.mp hbwd.1.2) w hw)) r hr)
    · intro w₁ hw₁ w₂ hw₂
      exact happensBeforeB_sound p w₁ w₂ ((List.all_eq_true.mp ((List.all_eq_true.mp hbwd.2) w₁ hw₁)) w₂ hw₂)

/-! ## Conflicting-access disjointness — the bridge from Loose to Strict. -/

def readersWritersDisjointB {tg : TaskGraph} (entries : List (AddrEntry tg)) :
    Bool :=
  entries.all fun a => entries.all fun b =>
    decide (a.name = b.name)
    || !bytesOverlapB a.offset a.size b.offset b.size
    || ((a.readers.all fun r => decide (r ∉ b.writers))
        && (b.readers.all fun r => decide (r ∉ a.writers))
        && (a.writers.all fun w => decide (w ∉ b.writers)))

/-- Prop-level statement of conflicting-access disjointness, on co-located pairs only. -/
def ReadersWritersDisjoint {tg : TaskGraph}
    (entries : List (AddrEntry tg)) : Prop :=
  ∀ a b, a ∈ entries → b ∈ entries → a.name ≠ b.name →
    bytesOverlap a.offset a.size b.offset b.size →
    (∀ r ∈ a.readers, r ∉ b.writers) ∧
    (∀ r ∈ b.readers, r ∉ a.writers) ∧
    (∀ w ∈ a.writers, w ∉ b.writers)

/-- Soundness of the Bool disjointness check. -/
theorem readersWritersDisjointB_sound {tg : TaskGraph}
    (entries : List (AddrEntry tg))
    (h : readersWritersDisjointB entries = true) :
    ReadersWritersDisjoint entries := by
  intro a b ha hb hne hov
  have hpair : (
      decide (a.name = b.name)
      || !bytesOverlapB a.offset a.size b.offset b.size
      || ((a.readers.all fun r => decide (r ∉ b.writers))
          && (b.readers.all fun r => decide (r ∉ a.writers))
          && (a.writers.all fun w => decide (w ∉ b.writers)))
    ) = true := by
    have h1 := (List.all_eq_true.mp h) a ha
    exact (List.all_eq_true.mp h1) b hb
  have hname_false : decide (a.name = b.name) = false := by
    simp [hne]
  have hov_true : bytesOverlapB a.offset a.size b.offset b.size = true :=
    (bytesOverlapB_iff a.offset a.size b.offset b.size).mpr hov
  rw [hname_false, hov_true] at hpair
  simp only [Bool.false_or, Bool.not_true, Bool.and_eq_true, List.all_eq_true,
    decide_eq_true_eq] at hpair
  exact ⟨hpair.1.1, hpair.1.2, hpair.2⟩

/-- **Loose ∧ Disjoint ⟹ Strict**: every `u = v` disjunct in `entryBeforeLoose`
    is excluded by conflicting-access disjointness, yielding strict `mayReclaim`. -/
theorem addressMapSound_of_loose_and_disjoint {tg : TaskGraph}
    (p : CounterProtocol tg) (entries : List (AddrEntry tg))
    (h_loose : AddressMapSoundLoose p entries)
    (h_disj : ReadersWritersDisjoint entries) :
    AddressMapSound p entries := by
  intro a b ha hb hne hov
  have ⟨hd_ab, hd_ba, hd_ww⟩ := h_disj a b ha hb hne hov
  rcases h_loose a b ha hb hne hov with ⟨hf1, hf2, hf3⟩ | ⟨hb1, hb2, hb3⟩
  · refine Or.inl ⟨?_, ?_, ?_⟩
    · intro r hr w hw
      rcases hf1 r hr w hw with heq | hhb
      · exfalso; apply hd_ab r hr; rw [heq]; exact hw
      · exact hhb
    · intro w hw r hr
      rcases hf2 w hw r hr with heq | hhb
      · exfalso; apply hd_ba r hr; rw [← heq]; exact hw
      · exact hhb
    · intro w₁ hw₁ w₂ hw₂
      rcases hf3 w₁ hw₁ w₂ hw₂ with heq | hhb
      · exfalso; apply hd_ww w₁ hw₁; rw [heq]; exact hw₂
      · exact hhb
  · refine Or.inr ⟨?_, ?_, ?_⟩
    · intro r hr w hw
      rcases hb1 r hr w hw with heq | hhb
      · exfalso; apply hd_ba r hr; rw [heq]; exact hw
      · exact hhb
    · intro w hw r hr
      rcases hb2 w hw r hr with heq | hhb
      · exfalso; apply hd_ab r hr; rw [← heq]; exact hw
      · exact hhb
    · intro w₁ hw₁ w₂ hw₂
      rcases hb3 w₁ hw₁ w₂ hw₂ with heq | hhb
      · exfalso; apply hd_ww w₂ hw₂; rw [← heq]; exact hw₁
      · exact hhb

/-- **Strict verifier**: `verifyAddressMap ∧ readersWritersDisjointB ⟹
    AddressMapSound`. -/
theorem verifyAddressMap_sound_strict {tg : TaskGraph} (p : CounterProtocol tg)
    (entries : List (AddrEntry tg))
    (h_verify : verifyAddressMap p entries = true)
    (h_disj : readersWritersDisjointB entries = true) :
    AddressMapSound p entries :=
  addressMapSound_of_loose_and_disjoint p entries
    (verifyAddressMap_sound p entries h_verify)
    (readersWritersDisjointB_sound entries h_disj)

/-! ## Proven O(V + E) acyclicity checker.

    Verifies an untrusted topological ranking witness (computed by FastCheckD's
    Kahn sort) against the counter and resource-stream edges in linear time and
    O(1) stack space, proving `∀ t, ¬ happensBefore p t t`. -/

structure AcyclicWitness where
  taskRank    : Array Nat
  counterRank : Nat → Nat
  order       : Array Nat
  inv         : Array Nat
  gLo         : Array Nat
  gHi         : Array Nat

private def checkAllRange (lo hi : Nat) (f : Nat → Bool) : Bool :=
  if lo < hi then
    if f lo then checkAllRange (lo + 1) hi f else false
  else
    true
termination_by hi - lo

private theorem checkAllRange_sound (lo hi : Nat) (f : Nat → Bool)
    (h : checkAllRange lo hi f = true) :
    ∀ i, lo ≤ i → i < hi → f i = true := by
  intro i hlo hhi
  unfold checkAllRange at h
  have hlt : lo < hi := Nat.lt_of_le_of_lt hlo hhi
  simp only [hlt, ite_true] at h
  cases hf : f lo
  · simp [hf] at h
  · simp only [hf, ite_true] at h
    rcases Nat.eq_or_lt_of_le hlo with rfl | hgt
    · exact hf
    · exact checkAllRange_sound (lo + 1) hi f h i hgt hhi
termination_by hi - lo

private def atNat (a : Array Nat) (i : Nat) : Nat := a.getD i 0

private def checkCounterRanks {tg : TaskGraph} (p : CounterProtocol tg)
    (w : AcyclicWitness) : Bool :=
  checkAllRange 0 tg.n fun t =>
    if ht : t < tg.n then
      ((p.succs ⟨t, ht⟩).all fun c => decide (atNat w.taskRank t < w.counterRank c)) &&
      ((p.waits ⟨t, ht⟩).all fun c => decide (w.counterRank c < atNat w.taskRank t))
    else false

private def checkBijection (n : Nat) (w : AcyclicWitness) : Bool :=
  checkAllRange 0 n fun t =>
    let pos := atNat w.inv t
    decide (pos < n) && decide (atNat w.order pos = t)

private def checkOrderStep {tg : TaskGraph} (p : CounterProtocol tg)
    (w : AcyclicWitness) (i : Nat) : Bool :=
  if ht1 : atNat w.order i < tg.n then
    decide (atNat w.gLo i < atNat w.taskRank (atNat w.order i)) &&
    decide (atNat w.taskRank (atNat w.order i) < atNat w.gHi i) &&
    if i + 1 < tg.n then
      if ht2 : atNat w.order (i + 1) < tg.n then
        decide (p.resource ⟨atNat w.order i, ht1⟩ < p.resource ⟨atNat w.order (i + 1), ht2⟩) ||
        (decide (p.resource ⟨atNat w.order i, ht1⟩ = p.resource ⟨atNat w.order (i + 1), ht2⟩) &&
          ((decide (p.streamIdx ⟨atNat w.order i, ht1⟩ = p.streamIdx ⟨atNat w.order (i + 1), ht2⟩) &&
            decide (atNat w.gLo i = atNat w.gLo (i + 1)) &&
            decide (atNat w.gHi i = atNat w.gHi (i + 1))) ||
           (decide (p.streamIdx ⟨atNat w.order i, ht1⟩ < p.streamIdx ⟨atNat w.order (i + 1), ht2⟩) &&
            decide (atNat w.gHi i ≤ atNat w.gLo (i + 1)))))
      else false
    else true
  else false

def checkAcyclic {tg : TaskGraph} (p : CounterProtocol tg)
    (w : AcyclicWitness) : Bool :=
  checkCounterRanks p w &&
  checkBijection tg.n w &&
  checkAllRange 0 tg.n (checkOrderStep p w)

private theorem orderChain {tg : TaskGraph} (p : CounterProtocol tg)
    (w : AcyclicWitness)
    (hstep : ∀ i, i < tg.n → checkOrderStep p w i = true) :
    ∀ d i, i + d < tg.n →
      ∃ (hi : atNat w.order i < tg.n) (hj : atNat w.order (i + d) < tg.n),
        p.resource ⟨atNat w.order i, hi⟩ ≤ p.resource ⟨atNat w.order (i + d), hj⟩ ∧
        (p.resource ⟨atNat w.order i, hi⟩ = p.resource ⟨atNat w.order (i + d), hj⟩ →
          (p.streamIdx ⟨atNat w.order i, hi⟩ = p.streamIdx ⟨atNat w.order (i + d), hj⟩ ∧
            atNat w.gHi i = atNat w.gHi (i + d)) ∨
          (p.streamIdx ⟨atNat w.order i, hi⟩ < p.streamIdx ⟨atNat w.order (i + d), hj⟩ ∧
            atNat w.gHi i ≤ atNat w.gLo (i + d))) := by
  intro d
  induction d with
  | zero =>
    intro i hi
    have hs := hstep i hi
    unfold checkOrderStep at hs
    by_cases ht1 : atNat w.order i < tg.n
    · exact ⟨ht1, ht1, Nat.le_refl _, fun _ => Or.inl ⟨rfl, rfl⟩⟩
    · simp [ht1] at hs
  | succ d ih =>
    intro i hid
    rw [← Nat.add_assoc]
    have hprev := ih i (by omega)
    obtain ⟨hi, hk, hres_ik, hs_ik⟩ := hprev
    have hstep_k := hstep (i + d) (by omega)
    unfold checkOrderStep at hstep_k
    have hk_lt : i + d + 1 < tg.n := by omega
    simp only [hk, dite_true, hk_lt, ite_true, Bool.and_eq_true] at hstep_k
    obtain ⟨⟨hlo_k, hhi_k⟩, hnext⟩ := hstep_k
    by_cases hj : atNat w.order (i + d + 1) < tg.n
    · simp only [hj, dite_true, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hlo_k hhi_k hnext
      refine ⟨hi, hj, ?_, ?_⟩
      · rcases hnext with hrlt | ⟨hreq, _⟩
        · exact Nat.le_trans hres_ik (Nat.le_of_lt hrlt)
        · exact hreq ▸ hres_ik
      · intro hreq_ij
        have hreq_ik : p.resource ⟨atNat w.order i, hi⟩ = p.resource ⟨atNat w.order (i + d), hk⟩ := by
          rcases hnext with hrlt | ⟨hreq, _⟩
          · exact absurd (Nat.lt_of_le_of_lt hres_ik hrlt) (by rw [hreq_ij]; exact Nat.lt_irrefl _)
          · exact hreq_ij.trans hreq.symm
        have hnext' :
            (p.streamIdx ⟨atNat w.order (i + d), hk⟩ = p.streamIdx ⟨atNat w.order (i + d + 1), hj⟩ ∧
             atNat w.gLo (i + d) = atNat w.gLo (i + d + 1) ∧
             atNat w.gHi (i + d) = atNat w.gHi (i + d + 1)) ∨
            (p.streamIdx ⟨atNat w.order (i + d), hk⟩ < p.streamIdx ⟨atNat w.order (i + d + 1), hj⟩ ∧
             atNat w.gHi (i + d) ≤ atNat w.gLo (i + d + 1)) := by
          rcases hnext with hrlt | ⟨_, hbody⟩
          · exact absurd (Nat.lt_of_le_of_lt hres_ik hrlt) (by rw [hreq_ij]; exact Nat.lt_irrefl _)
          · rcases hbody with ⟨⟨hs, hgl⟩, hgh⟩ | ⟨hs, hle⟩
            · exact Or.inl ⟨hs, hgl, hgh⟩
            · exact Or.inr ⟨hs, hle⟩
        rcases hs_ik hreq_ik with ⟨hseq, hgh_eq⟩ | ⟨hslt, hgh_le⟩
        · rcases hnext' with ⟨hseq2, _, hgh2⟩ | ⟨hslt2, hle2⟩
          · exact Or.inl ⟨by omega, by omega⟩
          · exact Or.inr ⟨by omega, by omega⟩
        · rcases hnext' with ⟨hseq2, hgl2, _⟩ | ⟨hslt2, hle2⟩
          · exact Or.inr ⟨by omega, by omega⟩
          · exact Or.inr ⟨by omega, by omega⟩
    · simp [hj] at hnext

private theorem checkAcyclic_rank_lt {tg : TaskGraph} (p : CounterProtocol tg)
    (w : AcyclicWitness) (h : checkAcyclic p w = true) :
    ∀ a b : Fin tg.n, happensBefore p a b →
      atNat w.taskRank a.val < atNat w.taskRank b.val := by
  simp only [checkAcyclic, Bool.and_eq_true] at h
  obtain ⟨⟨hcnt, hbij⟩, hord⟩ := h
  have hcntAll := checkAllRange_sound 0 tg.n _ hcnt
  have hbijAll := checkAllRange_sound 0 tg.n _ hbij
  have hordAll := checkAllRange_sound 0 tg.n _ hord
  intro a b hhb
  induction hhb with
  | @counter a b hc =>
    obtain ⟨c, hsucc, hwait⟩ := hc
    have ha := hcntAll a.val (Nat.zero_le _) a.isLt
    have hb := hcntAll b.val (Nat.zero_le _) b.isLt
    simp only [a.isLt, b.isLt, dite_true, Bool.and_eq_true, List.all_eq_true,
      decide_eq_true_eq] at ha hb
    have h1 := ha.1 c hsucc
    have h2 := hb.2 c hwait
    omega
  | @resource a b hr =>
    obtain ⟨hres, hsidx⟩ := hr
    have hbiA := hbijAll a.val (Nat.zero_le _) a.isLt
    have hbiB := hbijAll b.val (Nat.zero_le _) b.isLt
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hbiA hbiB
    obtain ⟨hposA, hordA⟩ := hbiA
    obtain ⟨hposB, hordB⟩ := hbiB
    let i := atNat w.inv a.val
    let j := atNat w.inv b.val
    have hstepAll : ∀ k, k < tg.n → checkOrderStep p w k = true :=
      fun k hk => hordAll k (Nat.zero_le _) hk
    have hij : i < j := by
      by_cases hle : j ≤ i
      · have ⟨hj', hi', _, hchain⟩ := orderChain p w hstepAll (i - j) j (by omega)
        have heq_idx : j + (i - j) = i := by omega
        have ha_eq : (⟨atNat w.order (j + (i - j)), hi'⟩ : Fin tg.n) = a := by
          ext; simp [heq_idx, hordA]
        have hb_eq : (⟨atNat w.order j, hj'⟩ : Fin tg.n) = b := by
          ext; exact hordB
        rw [ha_eq, hb_eq] at hchain
        rcases hchain hres.symm with ⟨hseq, _⟩ | ⟨hslt, _⟩ <;> omega
      · omega
    have ⟨hi', hj', _, hchain⟩ := orderChain p w hstepAll (j - i) i (by omega)
    have heq_idx : i + (j - i) = j := by omega
    have ha_eq : (⟨atNat w.order i, hi'⟩ : Fin tg.n) = a := by
      ext; exact hordA
    have hb_eq : (⟨atNat w.order (i + (j - i)), hj'⟩ : Fin tg.n) = b := by
      ext; simp [heq_idx, hordB]
    rw [ha_eq, hb_eq] at hchain
    have hgh_le : atNat w.gHi i ≤ atNat w.gLo j := by
      rcases hchain hres with ⟨hseq, _⟩ | ⟨_, hle⟩
      · omega
      · simpa [heq_idx] using hle
    have hsi := hstepAll i hposA
    have hsj := hstepAll j hposB
    unfold checkOrderStep at hsi hsj
    simp only [hi', dite_true, Bool.and_eq_true, decide_eq_true_eq] at hsi
    have hlt_j : atNat w.order j < tg.n := by rw [hordB]; exact b.isLt
    simp only [hlt_j, dite_true, Bool.and_eq_true, decide_eq_true_eq] at hsj
    have hrankA : atNat w.taskRank a.val < atNat w.gHi i := by
      simpa [hordA] using hsi.1.2
    have hrankB : atNat w.gLo j < atNat w.taskRank b.val := by
      simpa [hordB] using hsj.1.1
    omega
  | trans _ _ ih1 ih2 => omega

/-- **Proven O(V+E) acyclicity**: any accepted `AcyclicWitness` proves the
    protocol's happens-before relation is strictly irreflexive (deadlock-free). -/
theorem checkAcyclic_sound {tg : TaskGraph} (p : CounterProtocol tg)
    (w : AcyclicWitness) (h : checkAcyclic p w = true) :
    ∀ t : Fin tg.n, ¬ happensBefore p t t := by
  intro t hcyc
  have hlt := checkAcyclic_rank_lt p w h t t hcyc
  exact Nat.lt_irrefl _ hlt

/-! ## Unit tests.

    These check the verifier on small concrete address maps so the executable
    contract is exercised at build time (`#guard` makes the build fail if the
    Bool evaluates to false). When wired to JSON IPC, the same predicate
    `verifyAddressMap` runs against Rust-supplied data. -/

section Test

/-- A 4-task graph with one data-dependency edge `0 → 2` (reader of buf "a"
    before writer of buf "b"). Tasks 0, 1 are on resource 0; tasks 2, 3 on
    resource 1. Counter `0` is incremented by task 0 and waited on by task 2,
    so the counter-gated edge backs the data dep. -/
private def tgEx : TaskGraph := {
  n := 4
  edges := [
    (⟨0, by decide⟩, ⟨2, by decide⟩)
  ]
}

private def pEx : CounterProtocol tgEx := {
  waits     := fun t => if t.val = 2 then [0] else []
  succs     := fun t => if t.val = 0 then [0] else []
  threshold := fun _ => 1
  resource  := fun t => if t.val ≤ 1 then 0 else 1
  streamIdx := fun t => t.val
}

/-- Both buffers have real writers and readers. Buffer "a" is written at task
    0 and read at task 1 (last read). Buffer "b" is written at task 2 (first
    writer, reclaiming "a"'s bytes) and read at task 3. They overlap at
    offset 0, size 100.

    Task 1 → task 2 must be ordered. Counter `0` is succ'd by task 0 and
    waited by task 2 (so 0 ⇒ 2 directly). But task 1 → 2 needs the resource
    chain: tasks 0, 1 are on resource 0 (streamIdx 0, 1); tasks 2, 3 on
    resource 1 (streamIdx 2, 3). Resource doesn't bridge across.

    The schedule must therefore route the dep `1 → 2` through some chain.
    Here counter 0 only relates 0 → 2, not 1 → 2. So even the "safe" map
    actually has no `1 → 2` happens-before path — and the verifier should
    reject it. To make it pass, we attach a `last-read counter` from task 1
    that task 2 also waits on. -/
private def pSafe : CounterProtocol tgEx := {
  waits     := fun t => if t.val = 2 then [0, 1] else []
  succs     := fun t =>
    if t.val = 0 then [0]
    else if t.val = 1 then [1]
    else []
  threshold := fun c => match c with | 0 => 1 | 1 => 1 | _ => 0
  resource  := fun t => if t.val ≤ 1 then 0 else 1
  streamIdx := fun t => t.val
}

private def safeMap : List (AddrEntry tgEx) := [
  { name := "a", offset := 0, size := 100, cls := BufClass.Scratch,
    writers := [⟨0, by decide⟩], readers := [⟨1, by decide⟩] },
  { name := "b", offset := 0, size := 100, cls := BufClass.Scratch,
    writers := [⟨2, by decide⟩], readers := [⟨3, by decide⟩] }
]

#guard verifyAddressMap pSafe safeMap

/- Same buffers; protocol `pEx` only has a counter from task 0 (not task 1)
   to task 2. So task 1 (last reader of "a") has no happens-before path to
   task 2 (first writer of "b"). The verifier must reject. -/
#guard ¬ verifyAddressMap pEx safeMap

/- Disjoint byte ranges: the verifier accepts regardless of ordering. -/
private def disjointMap : List (AddrEntry tgEx) := [
  { name := "a", offset := 0, size := 100, cls := BufClass.Scratch,
    writers := [⟨0, by decide⟩], readers := [⟨1, by decide⟩] },
  { name := "b", offset := 200, size := 100, cls := BufClass.Scratch,
    writers := [⟨2, by decide⟩], readers := [⟨3, by decide⟩] }
]

#guard verifyAddressMap pEx disjointMap

/- Regression tests for non-vacuous `mayReclaim`: overlapping write-only or
   read-only+write-only buffers without ordering must be rejected; concurrent
   read-only buffers are allowed. -/
private def pNoEdge : CounterProtocol tgEx := {
  waits     := fun _ => []
  succs     := fun _ => []
  threshold := fun _ => 0
  resource  := fun t => t.val
  streamIdx := fun _ => 0
}

private def writeOnlyOverlap : List (AddrEntry tgEx) := [
  { name := "a", offset := 0, size := 100, cls := BufClass.Scratch,
    writers := [⟨0, by decide⟩], readers := [] },
  { name := "b", offset := 0, size := 100, cls := BufClass.Scratch,
    writers := [⟨2, by decide⟩], readers := [] }
]

private def writeReadOverlap : List (AddrEntry tgEx) := [
  { name := "a", offset := 0, size := 100, cls := BufClass.Scratch,
    writers := [⟨0, by decide⟩], readers := [] },
  { name := "b", offset := 0, size := 100, cls := BufClass.Scratch,
    writers := [], readers := [⟨2, by decide⟩] }
]

private def readReadOverlap : List (AddrEntry tgEx) := [
  { name := "a", offset := 0, size := 100, cls := BufClass.Persistent,
    writers := [], readers := [⟨0, by decide⟩] },
  { name := "b", offset := 0, size := 100, cls := BufClass.Persistent,
    writers := [], readers := [⟨2, by decide⟩] }
]

#guard ¬ verifyAddressMap pNoEdge writeOnlyOverlap
#guard ¬ verifyAddressMap pNoEdge writeReadOverlap
#guard verifyAddressMap pNoEdge readReadOverlap
#guard verifyAddressMap pEx writeOnlyOverlap

end Test

end Plow.Verify
