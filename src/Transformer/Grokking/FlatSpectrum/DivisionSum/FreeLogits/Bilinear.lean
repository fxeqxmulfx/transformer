module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.LineForm
public import Transformer.Grokking.FlatSpectrum.Training.Logits

/-!
# Free logits from a product of two real matrices, and their cross-entropy

Source: the cross-entropy over the `97` residues that the programs of `experiments/capri_milli_v3`
are trained with; openai/grok at 3d64b1d8, `grok/training.py`, `_step`. The model is not there.

A pair has a row of `width` real numbers, its code, and each summand has such a row for every
candidate answer. The logit of a candidate is the dot product of the two (`bilinearLogit`). No wave is
given: the readout is trained with the codes, and the loss is the cross-entropy of the seen questions
(`bilinearLoss`, the sum over them).

`residual` is the gradient of the loss in a logit, the probability of the candidate, minus `1` for the
right one. Along a direction the logits change by `time · firstChange + time² · bilinearLogit
direction`, and the cross-entropy lies between its tangent and a quadratic. So

* the gradient against a direction is the sum of the residuals against `firstChange`
  (`sum_lossField_bilinearLoss_mul`);
* the second-order form is at most twice the residuals against the logits of the direction, plus the
  squares of bounds on `firstChange` (`sum_fderiv_bilinearLoss_le`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Geometry (probability)
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Landscape.Neural (crossEntropy analyticAt_crossEntropy)

variable {pair summand candidate width : Type*} [Fintype candidate] [Fintype width]

/-- The weights: a row for each pair, and one for each summand and candidate. -/
abbrev RowPlace (pair summand candidate width : Type*) := (pair ⊕ summand × candidate) × width

/-- The logit of a candidate for a question. -/
def bilinearLogit (weights : RowPlace pair summand candidate width → ℝ) (question : pair × summand)
    (option : candidate) : ℝ :=
  ∑ unit, weights (.inl question.1, unit) * weights (.inr (question.2, option), unit)

/-- **The loss**: the sum of the cross-entropies of the seen questions. -/
noncomputable def bilinearLoss [Fintype pair] [Fintype summand] (seen : Finset (pair × summand))
    (label : pair × summand → candidate)
    (weights : EuclideanSpace ℝ (RowPlace pair summand candidate width)) : ℝ :=
  ∑ question ∈ seen, crossEntropy (bilinearLogit (WithLp.ofLp weights) question) (label question)

/-- The gradient of the cross-entropy in the logit of a candidate: its probability, minus `1` for the
label. -/
noncomputable def residual [DecidableEq candidate] (label : pair × summand → candidate)
    (weights : RowPlace pair summand candidate width → ℝ) (question : pair × summand)
    (option : candidate) : ℝ :=
  probability (bilinearLogit weights question) option - if option = label question then 1 else 0

/-- The change of a logit to the first order. -/
def firstChange (weights direction : RowPlace pair summand candidate width → ℝ)
    (question : pair × summand) (option : candidate) : ℝ :=
  ∑ unit, (direction (.inl question.1, unit) * weights (.inr (question.2, option), unit) +
    weights (.inl question.1, unit) * direction (.inr (question.2, option), unit))

omit [Fintype candidate] in
lemma bilinearLogit_line (weights direction : RowPlace pair summand candidate width → ℝ) (time : ℝ)
    (question : pair × summand) (option : candidate) :
    bilinearLogit (weights + time • direction) question option =
      bilinearLogit weights question option + (time * firstChange weights direction question option +
        time ^ 2 * bilinearLogit direction question option) := by
  simp only [bilinearLogit, firstChange, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.mul_sum,
    ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun unit _ => by ring

/-- **The cross-entropy lies between its tangent and a quadratic.** -/
lemma crossEntropy_line_bounds [DecidableEq candidate] (label : pair × summand → candidate)
    (weights direction : RowPlace pair summand candidate width → ℝ) (question : pair × summand)
    (time : ℝ) {size : ℝ} (small : ∀ option, |time * firstChange weights direction question option +
      time ^ 2 * bilinearLogit direction question option| ≤ size) :
    let change := crossEntropy (bilinearLogit (weights + time • direction) question)
      (label question) - crossEntropy (bilinearLogit weights question) (label question) -
        (time * ∑ option, residual label weights question option *
            firstChange weights direction question option +
          time ^ 2 * ∑ option, residual label weights question option *
            bilinearLogit direction question option)
    0 ≤ change ∧ change ≤ size ^ 2 / 2 := by
  have tangent : ∑ option, probability (bilinearLogit weights question) option *
      (bilinearLogit (weights + time • direction) question option -
        bilinearLogit weights question option) -
      (bilinearLogit (weights + time • direction) question (label question) -
        bilinearLogit weights question (label question)) =
      time * ∑ option, residual label weights question option *
          firstChange weights direction question option +
        time ^ 2 * ∑ option, residual label weights question option *
          bilinearLogit direction question option := by
    simp only [bilinearLogit_line, add_sub_cancel_left, residual, sub_mul, Finset.sum_sub_distrib,
      ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true, mul_sub,
      Finset.mul_sum, mul_add, Finset.sum_add_distrib]
    simp only [mul_left_comm]
    ring
  have lower := crossEntropy_first_order (bilinearLogit weights question)
    (bilinearLogit (weights + time • direction) question) (label question)
  have upper := crossEntropy_le_add (bilinearLogit weights question)
    (bilinearLogit (weights + time • direction) question) (label question) (r := size)
      fun option => by rw [bilinearLogit_line, add_sub_cancel_left]; exact small option
  rw [tangent] at lower upper
  exact ⟨by linarith, by linarith⟩

variable [Fintype pair] [Fintype summand]

/-- The loss is analytic: the logits are polynomials in the weights. -/
theorem analyticAt_bilinearLoss (seen : Finset (pair × summand)) (label : pair × summand → candidate)
    (weights : EuclideanSpace ℝ (RowPlace pair summand candidate width)) :
    AnalyticAt ℝ (bilinearLoss seen label) weights := by
  have entry (place : RowPlace pair summand candidate width) : AnalyticAt ℝ
      (fun point : EuclideanSpace ℝ (RowPlace pair summand candidate width) => point place) weights :=
    (EuclideanSpace.proj place :
      EuclideanSpace ℝ (RowPlace pair summand candidate width) →L[ℝ] ℝ).analyticAt weights
  exact Finset.analyticAt_fun_sum _ fun question _ => analyticAt_crossEntropy (fun option =>
    Finset.analyticAt_fun_sum _ fun unit _ => (entry _).fun_mul (entry _)) _

variable [DecidableEq candidate]

/-- **The gradient against a direction** is the sum of the residuals against the first change of the
logits. -/
theorem sum_lossField_bilinearLoss_mul (seen : Finset (pair × summand))
    (label : pair × summand → candidate)
    (weights direction : RowPlace pair summand candidate width → ℝ) :
    ∑ place, lossField (bilinearLoss seen label) weights place * direction place =
      ∑ question ∈ seen, ∑ option, residual label weights question option *
        firstChange weights direction question option := by
  set reach : pair × summand → ℝ := fun question => ∑ option,
    (|firstChange weights direction question option| + |bilinearLogit direction question option|)
  refine sum_lossField_mul_eq (fun point => (analyticAt_bilinearLoss seen label point).differentiableAt)
    weights direction (room := ∑ question ∈ seen, (|∑ option, residual label weights question option *
      bilinearLogit direction question option| + reach question ^ 2 / 2)) fun time time_le => ?_
  simp only [bilinearLoss, Finset.mul_sum (s := seen), ← Finset.sum_sub_distrib, Finset.sum_mul]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun question _ => ?_)
  have small (option : candidate) : |time * firstChange weights direction question option +
      time ^ 2 * bilinearLogit direction question option| ≤ |time| * reach question := by
    have single := Finset.single_le_sum (f := fun option =>
      |firstChange weights direction question option| + |bilinearLogit direction question option|)
        (fun option _ => by positivity) (Finset.mem_univ option)
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_pow, sq]
    have shrink : |time| * |time| * |bilinearLogit direction question option| ≤
        |time| * |bilinearLogit direction question option| :=
      mul_le_mul_of_nonneg_right (mul_le_of_le_one_left (abs_nonneg _) time_le) (abs_nonneg _)
    have := mul_le_mul_of_nonneg_left single (abs_nonneg time)
    linarith
  obtain ⟨lower, upper⟩ := crossEntropy_line_bounds label weights direction question time small
  rw [mul_pow, sq_abs] at upper
  have size := abs_le.1 (le_refl |∑ option, residual label weights question option *
    bilinearLogit direction question option|)
  have square := sq_nonneg time
  rw [abs_le]
  constructor <;> nlinarith [mul_le_mul_of_nonneg_left size.1 square,
    mul_le_mul_of_nonneg_left size.2 square, mul_nonneg square (sq_nonneg (reach question))]

/-- **The second-order form of the loss** is at most twice the residuals against the logits of the
direction, plus the squares of bounds on the first changes. -/
theorem sum_fderiv_bilinearLoss_le (seen : Finset (pair × summand))
    (label : pair × summand → candidate)
    (weights direction : RowPlace pair summand candidate width → ℝ) {size : pair × summand → ℝ}
    (changes : ∀ question ∈ seen, ∀ option,
      |firstChange weights direction question option| ≤ size question) :
    ∑ place, fderiv ℝ (lossField (bilinearLoss seen label)) weights direction place *
        direction place ≤
      2 * ∑ question ∈ seen, (∑ option, residual label weights question option *
        bilinearLogit direction question option + size question ^ 2 / 2) := by
  set reach : pair × summand → ℝ := fun question =>
    ∑ option, |bilinearLogit direction question option|
  refine sum_fderiv_lossField_mul_le (analyticAt_bilinearLoss seen label) weights direction
    (room := ∑ question ∈ seen, (size question * reach question + reach question ^ 2 / 2))
      fun time time_le => ?_
  rw [sum_lossField_bilinearLoss_mul]
  simp only [bilinearLoss, Finset.mul_sum (s := seen), ← Finset.sum_add_distrib, Finset.sum_mul]
  refine Finset.sum_le_sum fun question member => ?_
  have reach_nonneg : 0 ≤ reach question := by positivity
  have small (option : candidate) : |time * firstChange weights direction question option +
      time ^ 2 * bilinearLogit direction question option| ≤
        |time| * size question + time ^ 2 * reach question := by
    have single := Finset.single_le_sum (f := fun option =>
      |bilinearLogit direction question option|) (fun option _ => abs_nonneg _)
        (Finset.mem_univ option)
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_of_nonneg (sq_nonneg time)]
    exact add_le_add (mul_le_mul_of_nonneg_left (changes question member option) (abs_nonneg _))
      (mul_le_mul_of_nonneg_left single (sq_nonneg _))
  have upper := (crossEntropy_line_bounds label weights direction question time small).2
  have fourth : |time| ^ 4 ≤ |time| ^ 3 := pow_le_pow_of_le_one (abs_nonneg _) time_le (by norm_num)
  have scaled := mul_le_mul_of_nonneg_right fourth (by positivity : 0 ≤ reach question ^ 2 / 2)
  have expand : (|time| * size question + time ^ 2 * reach question) ^ 2 / 2 =
      time ^ 2 * (size question ^ 2 / 2) + |time| ^ 3 * (size question * reach question) +
        |time| ^ 4 * (reach question ^ 2 / 2) := by
    rw [← sq_abs time]
    ring
  rw [expand] at upper
  linarith

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
