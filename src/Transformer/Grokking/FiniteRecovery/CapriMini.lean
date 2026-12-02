module

public import Transformer.Rotate90.CapriMini.Training
public import Transformer.Grokking.Protocol.Decision

/-!
# Finite recovery of division modulo 97 by capri-mini

Sources: `experiments/rotate90_analytic/src/data.rs` and the capri-mini,
W12 × 8 terminal-stability and training-set size sections of the experiment
README. The task quantifies over the 9,312 equations with nonzero denominator
and evaluates the fixed 4,656 held-out slots from the shuffled table.

First attainment, a perfect suffix ending at the budget, eventual accuracy
and convergence of the weights to a full-table solution are distinct
questions about the seeded AdamW trajectory.
-/

@[expose] public section

namespace Transformer.Grokking.FiniteRecovery.CapriMini

open Transformer.Rotate90
open Transformer.Rotate90.CapriMini
open Filter
open scoped Topology

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- Every enumerated answer is the unique field quotient. Equivalently,
`q * b = a` in `ZMod 97`, including for the zero numerator. -/
theorem quotient_eq_iff (slot : Fin 9312) (q : Fin 97) :
    Reference.quotient (Reference.operands slot) = q ↔
      (q.val : ZMod 97) * ((Reference.operands slot).2.val : ZMod 97) =
        ((Reference.operands slot).1.val : ZMod 97) := by
  let row := Reference.operands slot
  have hb : (row.2.val : ZMod 97) ≠ 0 := by
    intro h
    have hv := congrArg ZMod.val h
    rw [ZMod.val_natCast_of_lt row.2.isLt] at hv
    change slot.val % 96 + 1 = 0 at hv
    omega
  have hq : (q.val : ZMod 97) = q := Fin.ext (ZMod.val_natCast_of_lt q.isLt)
  change ((row.1.val : ZMod 97) / (row.2.val : ZMod 97)) = q ↔
    (q.val : ZMod 97) * (row.2.val : ZMod 97) = (row.1.val : ZMod 97)
  rw [hq]
  exact (div_eq_iff (a := (row.1.val : ZMod 97)) (c := q) hb).trans eq_comm

example : Reference.quotient (Reference.operands 97) = 49 :=
  (quotient_eq_iff 97 49).2 (by decide)

/-- Every input with nonzero denominator occurs in the numerator-major table
from `experiments/rotate90_analytic/src/data.rs`. -/
theorem exists_slot (a b : Fin 97) (hb : b ≠ 0) :
    ∃ slot : Fin 9312, Reference.operands slot = (a, b) := by
  have ha := a.isLt
  have hblt := b.isLt
  have hbpos : 0 < b.val := by
    by_contra! h
    exact hb (Fin.ext (by omega))
  refine ⟨⟨96 * a.val + (b.val - 1), by omega⟩, ?_⟩
  apply Prod.ext
  · apply Fin.ext
    change (96 * a.val + (b.val - 1)) / 96 = a.val
    omega
  · apply Fin.ext
    change (96 * a.val + (b.val - 1)) % 96 + 1 = b.val
    omega

example : ∃ slot : Fin 9312, Reference.operands slot = (0, 1) :=
  exists_slot 0 1 (by decide)

abbrev Table := Vector (Fin 9312) 9312

abbrev Weights (cfg : RunConfig) := Paired.Weights cfg.pairs cfg.depth

variable {cfg : RunConfig}

/-- Logits for a legal input, enumerated by its slot in the unshuffled table. -/
noncomputable def rowLogits (w : Weights cfg) (slot : Fin 9312) : Fin 97 → ℝ :=
  let row := Reference.operands slot
  Paired.logit w row.1 row.2

def target (slot : Fin 9312) : Fin 97 := Reference.quotient (Reference.operands slot)

/-- Exact generalization on the entire modular division table. -/
def SolvesDivision (w : Weights cfg) : Prop :=
  ∀ slot, Protocol.predict (rowLogits w slot) = target slot

/-- The test set remains the second half, even when the training prefix shrinks. -/
def heldoutSlot (table : Table) (i : Fin 4656) : Fin 9312 :=
  table.get ⟨4656 + i.val, by omega⟩

def Perfect (table : Table) (w : Weights cfg) : Prop :=
  ∀ i, Protocol.predict (rowLogits w (heldoutSlot table i)) = target (heldoutSlot table i)

noncomputable def heldoutAccuracy (table : Table) (w : Weights cfg) : ℝ :=
  Protocol.accuracy (fun i => rowLogits w (heldoutSlot table i))
    (fun i => target (heldoutSlot table i)) Finset.univ

/-- On the fixed held-out half, accuracy tends to one exactly when
all 4,656 predictions are correct at every sufficiently late update. -/
theorem tendsto_heldoutAccuracy_one_iff (table : Table) (w : ℕ → Weights cfg) :
    Tendsto (fun t => heldoutAccuracy table (w t)) atTop (𝓝 1) ↔
      ∃ first, ∀ t, first ≤ t → Perfect table (w t) := by
  unfold heldoutAccuracy
  rw [Protocol.tendsto_accuracy_one_iff (⟨0, Finset.mem_univ _⟩ : (Finset.univ : Finset (Fin 4656)).Nonempty),
    Filter.eventually_atTop]
  simp [Perfect]

/-- The actual seeded trajectory has perfect held-out accuracy at this update. -/
def PerfectAt (cfg : RunConfig) (t : ℕ) : Prop :=
  ∃ s, run cfg t = some s ∧ Perfect s.table s.weights

/-- First perfect evaluation within the declared budget. The initialized
state at step zero is scored, as is the state after each update. -/
def FirstPerfect (cfg : RunConfig) (t : ℕ) : Prop :=
  t ≤ (cfg.budget : ℕ) ∧ PerfectAt cfg t ∧
    ∀ earlier, earlier < t → ¬ PerfectAt cfg earlier

/-- The real-arithmetic stopping rule for the finite experiment. Fast can
stop at its first perfect evaluation; the other profiles run to the budget. -/
def StopsAt (cfg : RunConfig) (t : ℕ) : Prop :=
  t ≤ (cfg.budget : ℕ) ∧
    (t = (cfg.budget : ℕ) ∨ (cfg.schedule.stopAtPerfect = true ∧ PerfectAt cfg t)) ∧
    ∃ s, run cfg t = some s ∧
      (cfg.schedule.stopAtPerfect = true →
        ∀ earlier, earlier < t → ¬ PerfectAt cfg earlier)

/-- Perfect throughout the observed suffix, including the budget endpoint. -/
def StableThroughBudget (cfg : RunConfig) (first : ℕ) : Prop :=
  first ≤ (cfg.budget : ℕ) ∧ StopsAt cfg cfg.budget ∧
    ∀ t, first ≤ t → t ≤ (cfg.budget : ℕ) → PerfectAt cfg t

/-- Eventual exact recovery on the held-out half along the full
trajectory of the stated schedule. -/
def RecoversEventually (cfg : RunConfig) : Prop :=
  ∃ first, ∀ t, first ≤ t → PerfectAt cfg t

/-- The whole weight vector converges to a finite limit that solves
every division equation. This is a convergence goal about the actual
optimizer trajectory, with each iterate required to exist. -/
def ConvergesToDivision (cfg : RunConfig) : Prop :=
  ∃ (w : ℕ → Weights cfg) (limit : Weights cfg),
    (∀ t, (run cfg t).map RunState.weights = some (w t)) ∧
      Tendsto w atTop (𝓝 limit) ∧ SolvesDivision limit

end Transformer.Grokking.FiniteRecovery.CapriMini
