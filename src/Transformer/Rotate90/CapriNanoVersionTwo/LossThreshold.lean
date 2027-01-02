module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Data.Finset.Lattice.Fold
public import Mathlib.Data.Fintype.EquivFin
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity

/-!
# An exact cross-entropy threshold from unlabeled scores

Source `experiments/capri_nano/loss_threshold.md`, §§1–2. The cutoff
depends on the scores and a maximizing class on each row. It applies
to arbitrary labels, including the addition training and held-out sets.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Finset

variable {Row Class : Type*} [Fintype Row] [Fintype Class]

/-- Loss threshold note, (1). Cross-entropy at a specified class. -/
noncomputable def classLoss (score : Class → ℝ) (label : Class) : ℝ :=
  Real.log (∑ token, Real.exp (score token)) - score label

/-- Loss threshold note, (1). Sum the losses before dividing by the
number of rows, keeping the same units as a logit gap. -/
noncomputable def tableLoss (score : Row → Class → ℝ) (label : Row → Class) : ℝ :=
  ∑ row, classLoss (score row) (label row)

/-- Loss threshold note, §1. One positive term in the partition sum
already gives a lower bound for its logarithm. -/
theorem classLossNonnegative (score : Class → ℝ) (label : Class) :
    0 ≤ classLoss score label := by
  have lower := single_le_sum (s := univ) (f := fun token => Real.exp (score token))
    (fun _ _ => (Real.exp_pos _).le) (mem_univ label)
  have estimate := Real.log_le_log (Real.exp_pos _) lower
  rw [Real.log_exp] at estimate
  exact sub_nonneg.mpr estimate

/-- Loss threshold note, (2). A tie costs at least as much as one
binary mistake on the boundary. -/
theorem classLossOfFailure (score : Class → ℝ) {label rival : Class}
    (different : label ≠ rival) (losing : score label ≤ score rival) :
    Real.log 2 ≤ classLoss score label := by
  classical
  have subset := sum_le_sum_of_subset_of_nonneg
    (f := fun token => Real.exp (score token)) (subset_univ ({label, rival} : Finset Class))
    (fun _ _ _ => (Real.exp_pos _).le)
  rw [sum_pair different] at subset
  have bound : 2 * Real.exp (score label) ≤ ∑ token, Real.exp (score token) := by
    linarith only [subset, Real.exp_le_exp.mpr losing]
  have result := Real.log_le_log (by positivity) bound
  rw [Real.log_mul (by norm_num) (Real.exp_pos _).ne', Real.log_exp] at result
  unfold classLoss
  linarith only [result]

example := classLossOfFailure (fun _ : Fin 2 => 0) (label := 0) (rival := 1)
  (by decide) (by norm_num)

/-- Loss threshold note, (2). The same total threshold applies on any
finite table, whatever the distribution of the scores. -/
theorem tableLossBelowLogTwo {score : Row → Class → ℝ} {label : Row → Class}
    (low : tableLoss score label < Real.log 2) :
    ∀ row rival, rival ≠ label row → score row rival < score row (label row) := by
  intro row rival different
  by_contra! losing
  have component := single_le_sum (s := univ)
    (f := fun index => classLoss (score index) (label index))
    (fun _ _ => classLossNonnegative _ _) (mem_univ row)
  exact low.not_ge (le_trans (classLossOfFailure _ different.symm losing) component)

example := tableLossBelowLogTwo (score := fun _ : Fin 1 => fun _ : Fin 1 => 0)
  (label := fun _ => 0) (by
    simp [tableLoss, classLoss]
    exact Real.log_pos (by norm_num))

/-- Loss threshold note, (3). The two log partition sums cancel exactly. -/
theorem tableLossDifference (score : Row → Class → ℝ) (label prediction : Row → Class) :
    tableLoss score label - tableLoss score prediction =
      ∑ row, (score row (prediction row) - score row (label row)) := by
  unfold tableLoss
  rw [← sum_sub_distrib]
  apply sum_congr rfl
  intro row _
  unfold classLoss
  ring

variable [Nonempty Row] [DecidableEq Class] [Nontrivial Class]

/-- Loss threshold note, (4). Minimize the lead over all rival classes
and rows. The ground truth does not appear here. -/
noncomputable def smallestPredictionLead (score : Row → Class → ℝ)
    (prediction : Row → Class) : ℝ :=
  univ.inf' univ_nonempty fun row =>
    (univ.erase (prediction row)).inf'
      ((erase_nonempty (mem_univ _)).mpr univ_nontrivial)
      fun rival => score row (prediction row) - score row rival

/-- Loss threshold note, (4). A lower bound on the smallest lead is
equivalent to the same lower bound at every possible competitor. -/
theorem belowSmallestLead (score : Row → Class → ℝ) (prediction : Row → Class)
    (level : ℝ) :
    level < smallestPredictionLead score prediction ↔
      ∀ row rival, rival ≠ prediction row →
        level < score row (prediction row) - score row rival := by
  simp [smallestPredictionLead, lt_inf'_iff]

/-- Loss threshold note, (5). A fixed score array supplies an exact
threshold for all possible labelings. Ties fail the strict test. -/
theorem exactTableLossThreshold (score : Row → Class → ℝ) (label prediction : Row → Class)
    (maximal : ∀ row token, score row token ≤ score row (prediction row)) :
    tableLoss score label < tableLoss score prediction + smallestPredictionLead score prediction ↔
      ∀ row rival, rival ≠ label row → score row rival < score row (label row) := by
  rw [add_comm (tableLoss score prediction), ← sub_lt_iff_lt_add,
    tableLossDifference, belowSmallestLead]
  constructor
  · intro bound
    have equal : label = prediction := by
      funext row
      by_contra different
      have component := single_le_sum (s := univ)
        (f := fun index => score index (prediction index) - score index (label index))
        (fun index _ => sub_nonneg.mpr (maximal index _)) (mem_univ row)
      exact (bound row (label row) different).not_ge component
    subst label
    intro row rival different
    have strict := bound row rival different
    simp only [sub_self, sum_const_zero] at strict
    linarith only [strict]
  · intro strict
    have equal : prediction = label := by
      funext row
      by_contra different
      exact (strict row (prediction row) different).not_ge (maximal row _)
    subst prediction
    intro row rival different
    simp only [sub_self, sum_const_zero]
    linarith only [strict row rival different]

example := exactTableLossThreshold (fun _ : Fin 2 => fun token : Fin 3 =>
    if token = 0 then 1 else 0) (fun _ => 0) (fun _ => 0)
    (by intro row token; split <;> norm_num)

/-- Loss threshold note, (6). For these fixed scores, some labeling
with at least one failure attains the boundary. Thus increasing the
cutoff would accept an error. The boundary is at least log two. -/
theorem sharpTableLossThreshold (score : Row → Class → ℝ) (prediction : Row → Class)
    (maximal : ∀ row token, score row token ≤ score row (prediction row)) :
    let cutoff := tableLoss score prediction + smallestPredictionLead score prediction
    Real.log 2 ≤ cutoff ∧ ∃ label : Row → Class, tableLoss score label = cutoff ∧
      ∃ row rival, rival ≠ label row ∧ score row (label row) ≤ score row rival := by
  classical
  intro cutoff
  have attained : ∃ row rival, rival ≠ prediction row ∧
      smallestPredictionLead score prediction =
        score row (prediction row) - score row rival := by
    unfold smallestPredictionLead
    obtain ⟨row, _, first⟩ := exists_mem_eq_inf' (univ_nonempty (α := Row)) (fun row =>
      (univ.erase (prediction row)).inf' ((erase_nonempty (mem_univ _)).mpr univ_nontrivial)
        fun rival => score row (prediction row) - score row rival)
    obtain ⟨rival, member, second⟩ := exists_mem_eq_inf'
      ((erase_nonempty (mem_univ (prediction row))).mpr univ_nontrivial)
      (fun rival => score row (prediction row) - score row rival)
    exact ⟨row, rival, (mem_erase.mp member).1, first.trans second⟩
  obtain ⟨row, rival, different, lead⟩ := attained
  let label := fun index => if index = row then rival else prediction index
  have changed : label row = rival := by simp [label]
  have boundary : tableLoss score label = cutoff := by
    have identity := tableLossDifference score label prediction
    rw [sum_eq_single_of_mem row (mem_univ row) (by
      intro index _ other
      simp [label, other]), changed] at identity
    dsimp only [cutoff]
    linarith only [identity, lead]
  have wrong : prediction row ≠ label row := by rw [changed]; exact different.symm
  refine ⟨?_, label, boundary, row, prediction row, wrong, maximal _ _⟩
  rw [← boundary]
  exact le_trans (classLossOfFailure _ wrong.symm (maximal _ _))
    (single_le_sum (s := univ) (f := fun index => classLoss (score index) (label index))
      (fun _ _ => classLossNonnegative _ _) (mem_univ row))

example := sharpTableLossThreshold (fun _ : Fin 1 => fun _ : Fin 2 => 0)
  (fun _ => 0) (by intro row token; norm_num)

end Transformer.Rotate90.CapriNanoVersionTwo
