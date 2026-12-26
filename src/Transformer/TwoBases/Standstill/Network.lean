module

public import Transformer.TwoBases.SelfFound.TrainingJointEmpty
public import Transformer.TwoBases.Standstill.Flow
public import Transformer.TwoBases.Standstill.Parts
public import Transformer.TwoBases.Standstill.Signal

/-!
# Two layers of product units beside tables of any two of the numbers

Source: `experiments/capri_milli_convergence/task.md`, *The standstill* and hypothesis A.

The network is the two layers of product units of `SelfFound.TrainingJoint`, with any numbers of
units, beside three tables: of `(a, b)`, of `(a, c)` and of `(b, c)`, each with the candidate
(`PairTables`). The tables can say all that needs only two of the three numbers. The error is half
the squared one against the plain labels of all questions (`networkLoss`), and everything is trained
at once by gradient flow. `table = 0` means that the tables say the guess of the standstill, which
is the best they can do without the units.

* `networkLoss_eq`: this is the loss of `Flow` for what the guess misses, `missedTable`.
* `inner_missedTable_pairScores`, `inner_missedTable_unitTable_le`: the tables hold nothing of it,
  and the units at most `√97` times the sixth power of `partMean`.
* `norm_sq_missedTable`: its squared size is 884,640.

`Standing` and `OneMode` draw the conclusions. The error is a sum over the 903,264 questions, and
the times of `Standing` and `OneMode` are those of this sum. For the mean over the questions, which
training uses, each of them is 903,264 times as long.

**What is chosen by hand:** squared error in place of cross-entropy, complex weights, units that
multiply their inputs, tables beside them, gradient flow on all questions in place of AdamW on
batches, and no weight decay.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Transformer.TwoBases.SelfFound (AllWeights contDiff_jointScores jointScores)

attribute [local instance] fact97

/-- A complex number for each question and candidate. -/
abbrev ScoreTable := EuclideanSpace ℂ (Question × ZMod 97)

/-- Three tables: of `(a, b)`, of `(a, c)` and of `(b, c)`, each with the candidate. -/
abbrev PairTables := EuclideanSpace ℂ ((ZMod 97 × (ZMod 97)ˣ × ZMod 97) ⊕
  (ZMod 97 × ZMod 97 × ZMod 97) ⊕ ((ZMod 97)ˣ × ZMod 97 × ZMod 97))

/-- What the three tables add to the scores. -/
noncomputable def pairScores : PairTables →L[ℝ] ScoreTable :=
  LinearMap.toContinuousLinearMap
    { toFun := fun table => WithLp.toLp 2 fun place =>
        table (.inl (place.1.1.1, place.1.1.2, place.2)) +
          table (.inr (.inl (place.1.1.1, place.1.2, place.2))) +
            table (.inr (.inr (place.1.1.2, place.1.2, place.2)))
      map_add' := fun first second => by
        ext place
        simp only [PiLp.add_apply]
        ring
      map_smul' := fun factor table => by
        ext place
        simp only [PiLp.smul_apply, smul_add, RingHom.id_apply] }

lemma pairScores_apply (table : PairTables) (question : Question) (candidate : ZMod 97) :
    pairScores table (question, candidate) =
      table (.inl (question.1.1, question.1.2, candidate)) +
        table (.inr (.inl (question.1.1, question.2, candidate))) +
          table (.inr (.inr (question.1.2, question.2, candidate))) := rfl

/-- What the guess of the standstill misses, as a table of scores. -/
noncomputable def missedTable : ScoreTable :=
  WithLp.toLp 2 fun place => (missed place.1 place.2 : ℂ)

variable {k l : Type*} [Fintype k] [Fintype l]

/-- The scores of the two layers, as a table. -/
noncomputable def unitTable (weights : AllWeights k l) : ScoreTable :=
  WithLp.toLp 2 fun place => jointScores weights place.1 place.2

/-- **The loss of the network**: half the squared error against the plain labels of all questions,
for the guess of the standstill plus the changes `table` of the three tables plus the two layers. -/
noncomputable def networkLoss (table : PairTables) (weights : AllWeights k l) : ℝ :=
  1 / 2 * ∑ question, ∑ candidate, ‖(guess question candidate + pairScores table
    (question, candidate) +
    jointScores weights question candidate : ℂ) - label question candidate‖ ^ 2

/-- What is left at one question and one candidate. -/
lemma score_difference (table : PairTables) (weights : AllWeights k l) (question : Question)
    (candidate : ZMod 97) :
    (pairScores table + unitTable weights - missedTable) (question, candidate) =
      (guess question candidate + pairScores table (question, candidate) +
        jointScores weights question candidate : ℂ) - label question candidate := by
  change pairScores table (question, candidate) + jointScores weights question candidate -
    ((label question candidate - guess question candidate : ℝ) : ℂ) = _
  push_cast
  ring

/-- This is the loss of `Flow`: the tables and the units against what the guess misses. -/
theorem networkLoss_eq :
    (networkLoss : PairTables → AllWeights k l → ℝ) = restLoss pairScores unitTable
      missedTable := by
  funext table weights
  rw [networkLoss, restLoss, EuclideanSpace.norm_sq_eq]
  refine congrArg (1 / 2 * ·) ((Fintype.sum_prod_type _).trans ?_).symm
  exact sum_congr rfl fun question _ => sum_congr rfl fun candidate _ => by rw [score_difference]

/-- What some scores hold of what the guess misses. -/
lemma inner_missedTable (scores : ScoreTable) : ⟪missedTable, scores⟫_ℝ =
    (∑ question, ∑ candidate, (missed question candidate : ℂ) * scores
      (question, candidate)).re := by
  rw [PiLp.inner_apply, Fintype.sum_prod_type, Complex.re_sum]
  refine sum_congr rfl fun question _ => ?_
  rw [Complex.re_sum]
  refine sum_congr rfl fun candidate _ => ?_
  rw [Complex.inner]
  simp [missedTable, mul_comm]

/-- **The tables hold nothing of it.** -/
theorem inner_missedTable_pairScores (table : PairTables) :
    ⟪missedTable, pairScores table⟫_ℝ = 0 := by
  have lacks : LacksJointUse fun question candidate => (pairScores table
    (question, candidate)).re :=
    ⟨fun numerator denominator candidate => (table (.inl (numerator, denominator, candidate))).re,
      fun numerator summand candidate => (table (.inr (.inl (numerator, summand, candidate)))).re,
      fun _ denominator summand candidate =>
        (table (.inr (.inr (denominator, summand, candidate)))).re, fun question candidate => by
      change (pairScores table (question, candidate)).re = _
      rw [pairScores_apply, Complex.add_re, Complex.add_re]⟩
  rw [inner_missedTable, ← signal_eq_zero lacks]
  simp [signal, Complex.re_sum]

/-- The units hold at most `√97` times the sixth power of `partMean`. -/
theorem inner_missedTable_unitTable_le (weights : AllWeights k l) :
    ⟪missedTable, unitTable weights⟫_ℝ ≤ √97 * partMean 6 weights ^ 6 := by
  rw [inner_missedTable, partMean, show 6 = 2 * 3 from rfl, pow_mul, Real.sq_sqrt (by positivity)]
  have bound := norm_sum_missed_mul_jointScores_le weights
  rw [show (6 : ℝ) = ((2 * 3 : ℕ) : ℝ) by norm_num] at bound
  exact (Complex.re_le_norm _).trans bound

/-- What the guess misses has the squared size 884,640. -/
lemma norm_sq_missedTable : ‖missedTable‖ ^ 2 = 884640 := by
  have single (question : Question) : ∑ candidate, ‖(missed question candidate : ℂ)‖ ^ 2 =
      if question.1.1 = 0 then 0 else 95 / 96 := by
    simp only [Complex.norm_real, Real.norm_eq_abs, sq_abs]
    by_cases zero : question.1.1 = 0
    · simp [missed_of_zero zero, zero]
    · have other : answer question ≠ question.2 := by simp [answer, zero]
      have squares (candidate : ZMod 97) : missed question candidate ^ 2 =
          label question candidate * (1 - 2 * guess question (answer question)) +
            guess question candidate * (1 / 96) := by
        by_cases right : candidate = answer question
        · simp [missed, label, guess, zero, right, other]
          norm_num
        · by_cases same : candidate = question.2
          · simp [missed, label, guess, zero, same, other.symm]
          · simp [missed, label, guess, zero, right, same]
            norm_num
      simp only [squares, sum_add_distrib, ← sum_mul, sum_label_candidate, zero, ite_false]
      simp only [guess, zero, other, ite_false, sum_ite_card]
      norm_num
  rw [EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type]
  change ∑ question, ∑ candidate, ‖(missed question candidate : ℂ)‖ ^ 2 = _
  rw [sum_congr rfl fun question _ => single question, sum_by_numerator]
  norm_num

lemma differentiable_unitTable : Differentiable ℝ (unitTable : AllWeights k l → ScoreTable) := by
  exact (PiLp.continuousLinearEquiv 2 ℝ fun _ : Question × ZMod 97 => ℂ).symm.differentiable.comp
    (differentiable_pi.2 fun place =>
      (contDiff_jointScores place.1 place.2).differentiable one_ne_zero)

/-- Six parts: the scores grow by the sixth power of a common factor. -/
lemma unitTable_smul (factor : ℝ) (weights : AllWeights k l) :
    unitTable (factor • weights) = factor ^ 6 • unitTable weights := by
  ext place
  simp only [unitTable, jointScores, SelfFound.twoLayerScores, PiLp.smul_apply, Complex.real_smul,
    mul_sum, sum_mul, Complex.ofReal_pow]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

end Transformer.TwoBases.Standstill
