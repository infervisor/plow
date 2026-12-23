import Plow.Verify

namespace Plow.Effects

open Plow Plow.Protocol Plow.Verify

structure Lease (tg : TaskGraph) where
  pool : Nat
  allocation : Nat
  generation : Nat
  owner : Nat
  offset : Nat
  size : Nat
  acquire : Fin tg.n
  retire : Fin tg.n
  cancel : Option (Fin tg.n)

structure Access (tg : TaskGraph) where
  task : Fin tg.n
  pool : Nat
  allocation : Nat
  generation : Nat
  owner : Nat
  offset : Nat
  size : Nat
  write : Bool

def containsAccess {tg : TaskGraph} (lease : Lease tg) (access : Access tg) : Bool :=
  decide (lease.pool = access.pool) && decide (lease.allocation = access.allocation) &&
  decide (lease.generation = access.generation) && decide (lease.owner = access.owner) &&
  decide (lease.offset ≤ access.offset) && decide (access.offset + access.size ≤ lease.offset + lease.size)

def activeAccess {tg : TaskGraph} (p : CounterProtocol tg) (w : Witness p)
    (lease : Lease tg) (access : Access tg) : Bool :=
  containsAccess lease access &&
  (decide (lease.acquire = access.task) || w.before lease.acquire access.task) &&
  w.before access.task lease.retire

def conflict {tg : TaskGraph} (a b : Access tg) : Bool :=
  decide (a.pool = b.pool) && bytesOverlapB a.offset a.size b.offset b.size && (a.write || b.write)

def checkConflicts {tg : TaskGraph} (p : CounterProtocol tg)
    (w : Witness p) (accesses : List (Access tg)) : Bool :=
  accesses.all fun a => accesses.all fun b =>
    !(decide (a.task.val < b.task.val) && conflict a b) || w.before a.task b.task

def ConflictsOrdered {tg : TaskGraph} (p : CounterProtocol tg) (accesses : List (Access tg)) : Prop :=
  ∀ a ∈ accesses, ∀ b ∈ accesses, a.task.val < b.task.val → conflict a b = true →
    happensBefore p a.task b.task

theorem checkConflicts_sound {tg : TaskGraph} (p : CounterProtocol tg)
    (w : Witness p) (accesses : List (Access tg))
    (h : checkConflicts p w accesses = true) : ConflictsOrdered p accesses := by
  intro a ha b hb order overlaps
  have pair := (List.all_eq_true.mp ((List.all_eq_true.mp h) a ha)) b hb
  simp only [order, decide_true, overlaps, Bool.true_and, Bool.not_true, Bool.false_or] at pair
  exact w.sound a.task b.task pair

def checkAccesses {tg : TaskGraph} (p : CounterProtocol tg) (w : Witness p)
    (leases : List (Lease tg)) (accesses : List (Access tg)) : Bool :=
  accesses.all fun access => decide (0 < access.size) &&
    leases.any fun lease => activeAccess p w lease access

def AccessesLive {tg : TaskGraph} (p : CounterProtocol tg)
    (leases : List (Lease tg)) (accesses : List (Access tg)) : Prop :=
  ∀ access ∈ accesses, ∃ lease ∈ leases, containsAccess lease access = true ∧
    (lease.acquire = access.task ∨ happensBefore p lease.acquire access.task) ∧
    happensBefore p access.task lease.retire

theorem checkAccesses_sound {tg : TaskGraph} (p : CounterProtocol tg)
    (w : Witness p) (leases : List (Lease tg)) (accesses : List (Access tg))
    (h : checkAccesses p w leases accesses = true) : AccessesLive p leases accesses := by
  intro access ha
  have checked := List.all_eq_true.mp h access ha
  simp only [Bool.and_eq_true, List.any_eq_true, activeAccess, Bool.or_eq_true,
    decide_eq_true_eq] at checked
  obtain ⟨_, lease, hl, ⟨hc, hbegin⟩, hend⟩ := checked
  refine ⟨lease, hl, hc, ?_, w.sound access.task lease.retire hend⟩
  rcases hbegin with same | ordered
  · exact Or.inl same
  · exact Or.inr (w.sound lease.acquire access.task ordered)

def sameGeneration {tg : TaskGraph} (a b : Lease tg) : Bool :=
  decide (a.pool = b.pool) && decide (a.allocation = b.allocation) && decide (a.generation = b.generation)

def leasesOverlap {tg : TaskGraph} (a b : Lease tg) : Bool :=
  decide (a.pool = b.pool) && bytesOverlapB a.offset a.size b.offset b.size

def checkReuse {tg : TaskGraph} (p : CounterProtocol tg)
    (w : Witness p) (leases : List (Lease tg)) : Bool :=
  leases.all fun a => leases.all fun b =>
    sameGeneration a b || !leasesOverlap a b ||
    w.before a.retire b.acquire || w.before b.retire a.acquire

def ReuseRetired {tg : TaskGraph} (p : CounterProtocol tg) (leases : List (Lease tg)) : Prop :=
  ∀ a ∈ leases, ∀ b ∈ leases, sameGeneration a b = false → leasesOverlap a b = true →
    happensBefore p a.retire b.acquire ∨ happensBefore p b.retire a.acquire

theorem checkReuse_sound {tg : TaskGraph} (p : CounterProtocol tg)
    (w : Witness p) (leases : List (Lease tg))
    (h : checkReuse p w leases = true) : ReuseRetired p leases := by
  intro a ha b hb different overlap
  have pair := (List.all_eq_true.mp ((List.all_eq_true.mp h) a ha)) b hb
  simp only [different, overlap, Bool.not_true, Bool.false_or, Bool.or_eq_true] at pair
  rcases pair with forward | backward
  · exact Or.inl (w.sound a.retire b.acquire forward)
  · exact Or.inr (w.sound b.retire a.acquire backward)

def checkRetirements {tg : TaskGraph} (p : CounterProtocol tg)
    (w : Witness p) (leases : List (Lease tg)) : Bool :=
  leases.all fun lease => decide (0 < lease.size) && w.before lease.acquire lease.retire &&
    match lease.cancel with
    | none => true
    | some cancel => w.before cancel lease.retire

theorem cancellation_retired {tg : TaskGraph} (p : CounterProtocol tg)
    (w : Witness p) (leases : List (Lease tg))
    (h : checkRetirements p w leases = true) (lease : Lease tg) (hl : lease ∈ leases)
    (cancel : Fin tg.n) (hc : lease.cancel = some cancel) : happensBefore p cancel lease.retire := by
  have checked := List.all_eq_true.mp h lease hl
  simp only [Bool.and_eq_true, hc] at checked
  exact w.sound cancel lease.retire checked.2

/-- Completion-counter ordering check: every task has a distinct resource (so
    resource-order edges cannot substitute for completion), emits each counter
    at most once, and every waited counter is a declared fence with threshold
    equal to its producer count (> 0). -/
def checkCompletionCounters {tg : TaskGraph} (p : CounterProtocol tg)
    (fences : List Nat) : Bool :=
  let tasks := List.finRange tg.n
  (tasks.all fun a => (p.succs a).all fun counter =>
    decide (((p.succs a).filter (· == counter)).length = 1)) &&
  (tasks.all fun a => tasks.all fun b => decide (a = b) || decide (p.resource a ≠ p.resource b)) &&
  (tasks.all fun t => (p.waits t).all fun counter =>
    let producers := tasks.filter fun source => decide (counter ∈ p.succs source)
    decide (counter ∈ fences) && decide (0 < producers.length) &&
    decide (p.threshold counter = producers.length))

private theorem mem_finRange {n : Nat} (i : Fin n) : i ∈ List.finRange n := by
  have hlt : i.val < (List.finRange n).length := by simp
  have heq : (List.finRange n)[i.val]'hlt = i := by simp
  rw [← heq]
  exact List.getElem_mem hlt

theorem checkCompletionCounters_no_resource_edges {tg : TaskGraph} (p : CounterProtocol tg)
    (fences : List Nat) (h : checkCompletionCounters p fences = true)
    (a b : Fin tg.n) (hne : a ≠ b) : p.resource a ≠ p.resource b := by
  simp only [checkCompletionCounters, Bool.and_eq_true] at h
  have hres := List.all_eq_true.mp (List.all_eq_true.mp h.1.2 a (mem_finRange a)) b (mem_finRange b)
  simp only [Bool.or_eq_true, decide_eq_true_eq] at hres
  rcases hres with heq | hne'
  · exact absurd heq hne
  · exact hne'

/-- Single-stream FIFO ordering check (`stream_fifo` mode): zero counters,
    every task resides on resource 0 with `streamIdx t = t.val`. External
    obligation: kernels on the single CUDA stream complete in FIFO order. -/
def checkStreamFifo {tg : TaskGraph} (p : CounterProtocol tg) : Bool :=
  (List.finRange tg.n).all fun t =>
    (p.waits t).isEmpty && (p.succs t).isEmpty &&
    decide (p.resource t = 0) && decide (p.streamIdx t = t.val)

theorem checkStreamFifo_sound {tg : TaskGraph} (p : CounterProtocol tg)
    (h : checkStreamFifo p = true) :
    (∀ t : Fin tg.n, p.waits t = [] ∧ p.succs t = [] ∧ p.resource t = 0) ∧
    (∀ a b : Fin tg.n, a.val < b.val → happensBefore p a b) := by
  have hall : ∀ t : Fin tg.n, p.waits t = [] ∧ p.succs t = [] ∧
      p.resource t = 0 ∧ p.streamIdx t = t.val := by
    intro t
    have ht := List.all_eq_true.mp h t (mem_finRange t)
    simp only [Bool.and_eq_true, List.isEmpty_eq_true, decide_eq_true_eq] at ht
    exact ⟨ht.1.1.1, ht.1.1.2, ht.1.2, ht.2⟩
  refine ⟨fun t => let ⟨hw, hs, hr, _⟩ := hall t; ⟨hw, hs, hr⟩, fun a b hlt => ?_⟩
  have ⟨_, _, hra, hsa⟩ := hall a
  have ⟨_, _, hrb, hsb⟩ := hall b
  exact happensBefore.resource ⟨hra.trans hrb.symm, by omega⟩

end Plow.Effects
