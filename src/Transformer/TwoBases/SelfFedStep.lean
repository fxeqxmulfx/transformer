module

public import Transformer.DirichletClocks.Certificate
public import Mathlib.Analysis.Calculus.ContDiff.Operations
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.MeasureTheory.Integral.Bochner.Basic

/-!
# What a seen pair asks for, and what a step of a fixed size takes

Source: `experiments/capri_milli_mixed/README.md`, §§ *What the loss pushes* and *What makes the
clock grow by its share*. The two assumptions of `SelfFedEven.lean`, on the loss and on the steps.

* `crossEntropy_of_margin`: a question whose answer stands `margin` above each of `rivals` other
  candidates has the cross-entropy `seenLoss rivals margin = log (1 + rivals · e^(−margin))`.
* `hasDerivAt_seenLoss`: it pulls the margin up by `seenPull`, the probability that the rivals hold,
  which is never below 0 (`seenPull_nonneg`). So a pair whose label is right never asks for less
  margin.
* `reading_step`, `integral_reading_step`: weights that are seen through their direction, moved by a
  step at a right angle whose size against them is `step`. Whatever the direction in which they are
  read, a clock or a table, the reading loses the same factor `1 / √(1 + step²)`, and the move adds
  what it has in that direction. On the mean over the noise only the mean move adds.
* `half_log_le`, `le_half_log`: in the log that is `step² / 2`, up to a fourth power of the step.

So for one layer that is read linearly the blur of a part goes by the square of the step and not by
the part's size. If a part is a product of readings of several layers, each takes its factor; that
is how the models here count the layers, and it is not proved for a network. There a step takes
eight times as much of the clock as of the table.
-/

@[expose] public section

namespace Transformer.TwoBases

open MeasureTheory

section Loss

variable {rivals : ℝ}

/-- The cross-entropy of a question whose answer stands `margin` above each of `rivals` others. -/
noncomputable def seenLoss (rivals margin : ℝ) : ℝ := Real.log (1 + rivals * Real.exp (-margin))

/-- The probability that the rivals hold, by which such a question pulls its margin up. -/
noncomputable def seenPull (rivals margin : ℝ) : ℝ := rivals / (rivals + Real.exp margin)

/-- `seenLoss` is the cross-entropy of the scores, for any number of candidates. -/
theorem crossEntropy_of_margin {Candidate : Type*} [Fintype Candidate] [DecidableEq Candidate]
    (answer : Candidate) (top margin : ℝ) :
    DirichletClocks.crossEntropy (fun q => if q = answer then top else top - margin) answer =
      seenLoss (Fintype.card Candidate - 1) margin := by
  have hcard : 1 ≤ Fintype.card Candidate := Fintype.card_pos_iff.mpr ⟨answer⟩
  have hsum : ∑ q, Real.exp (if q = answer then top else top - margin) =
      Real.exp top * (1 + (Fintype.card Candidate - 1) * Real.exp (-margin)) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ answer), ite_eq_left rfl,
      Finset.sum_congr rfl fun q hq => by rw [ite_eq_right (Finset.ne_of_mem_erase hq)],
      Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ answer), Finset.card_univ,
      nsmul_eq_mul, Nat.cast_sub hcard, Nat.cast_one, sub_eq_add_neg top, Real.exp_add]
    ring
  have hpositive : 0 < 1 + (Fintype.card Candidate - 1 : ℝ) * Real.exp (-margin) := by
    have : (1 : ℝ) ≤ Fintype.card Candidate := by exact_mod_cast hcard
    have := Real.exp_pos (-margin)
    nlinarith
  rw [DirichletClocks.crossEntropy, hsum, ite_eq_left rfl, Real.log_mul (Real.exp_pos _).ne'
    hpositive.ne', Real.log_exp, add_sub_cancel_left, seenLoss]

lemma seenPull_nonneg (hrivals : 0 ≤ rivals) (margin : ℝ) : 0 ≤ seenPull rivals margin := by
  unfold seenPull
  positivity

lemma seenPull_le_one (hrivals : 0 ≤ rivals) (margin : ℝ) : seenPull rivals margin ≤ 1 :=
  div_le_one_of_le₀ (le_add_of_nonneg_right (Real.exp_pos _).le) (by positivity)

lemma contDiff_seenPull (hrivals : 0 ≤ rivals) {order : WithTop ℕ∞} :
    ContDiff ℝ order (seenPull rivals) :=
  contDiff_const.div (contDiff_const.add Real.contDiff_exp) fun margin =>
    (add_pos_of_nonneg_of_pos hrivals (Real.exp_pos margin)).ne'

/-- The pull is minus the derivative of the loss. -/
theorem hasDerivAt_seenLoss (hrivals : 0 ≤ rivals) (margin : ℝ) :
    HasDerivAt (seenLoss rivals) (-seenPull rivals margin) margin := by
  have hinner : HasDerivAt (fun m => 1 + rivals * Real.exp (-m)) (rivals * -Real.exp (-margin))
      margin := by
    simpa using (((hasDerivAt_neg margin).exp).const_mul rivals).const_add 1
  have hpositive : 0 < 1 + rivals * Real.exp (-margin) := by positivity
  refine (hinner.log hpositive.ne').congr_deriv ?_
  have : rivals + Real.exp margin ≠ 0 := by positivity
  rw [seenPull, Real.exp_neg] at *
  field_simp
  ring

/-- **The pull fades as the margin grows**, in proportion to itself where it is small. -/
theorem hasDerivAt_seenPull (hrivals : 0 ≤ rivals) (margin : ℝ) :
    HasDerivAt (seenPull rivals) (-(seenPull rivals margin * (1 - seenPull rivals margin)))
      margin := by
  have hne : rivals + Real.exp margin ≠ 0 := by positivity
  refine ((hasDerivAt_const margin rivals).div ((Real.hasDerivAt_exp margin).const_add rivals)
    hne).congr_deriv ?_
  rw [seenPull]
  field_simp
  ring

/-- Capri's 97 candidates are 96 rivals. -/
example (margin : ℝ) : DirichletClocks.crossEntropy
    (fun q : Fin 97 => if q = 5 then 0 else 0 - margin) 5 = seenLoss 96 margin := by
  rw [crossEntropy_of_margin]
  norm_num

example : HasDerivAt (seenLoss 96) (-seenPull 96 3) 3 := hasDerivAt_seenLoss (by norm_num) 3

end Loss

section Step

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {weights move read : E}

/-- **A step takes the same part of every reading.** Weights seen through their direction, after a
step at a right angle to them of the size `step` against them. -/
theorem reading_step (hweights : weights ≠ 0) (hangle : inner ℝ weights move = 0)
    (hunit : ‖move‖ = 1) (step : ℝ) :
    inner ℝ read (weights + (step * ‖weights‖) • move) / ‖weights + (step * ‖weights‖) • move‖ =
      (inner ℝ read weights / ‖weights‖ + step * inner ℝ read move) / √(1 + step ^ 2) := by
  have hnorm : ‖weights‖ ≠ 0 := norm_ne_zero_iff.mpr hweights
  have hroot : 0 < √(1 + step ^ 2) := Real.sqrt_pos.mpr (by positivity)
  have hsize : ‖weights + (step * ‖weights‖) • move‖ = ‖weights‖ * √(1 + step ^ 2) := by
    refine (sq_eq_sq₀ (norm_nonneg _) (by positivity)).mp ?_
    rw [norm_add_sq_real, inner_smul_right, hangle, norm_smul, hunit, mul_one, Real.norm_eq_abs,
      sq_abs, mul_pow, mul_pow, Real.sq_sqrt (by positivity)]
    ring
  rw [hsize, inner_add_right, inner_smul_right]
  field_simp

/-- **On the mean over the noise** of the move only the mean move adds to a reading. -/
theorem integral_reading_step {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] {moves : Ω → E} (hweights : weights ≠ 0)
    (hangle : ∀ ω, inner ℝ weights (moves ω) = 0) (hunit : ∀ ω, ‖moves ω‖ = 1)
    (hintegrable : Integrable (fun ω => (inner ℝ read (moves ω) : ℝ)) μ) (step : ℝ) :
    ∫ ω, inner ℝ read (weights + (step * ‖weights‖) • moves ω) /
        ‖weights + (step * ‖weights‖) • moves ω‖ ∂μ =
      (inner ℝ read weights / ‖weights‖ + step * ∫ ω, inner ℝ read (moves ω) ∂μ) /
        √(1 + step ^ 2) := by
  simp_rw [reading_step hweights (hangle _) (hunit _)]
  rw [integral_div, integral_add (integrable_const _) (hintegrable.const_mul step),
    integral_const_mul]
  simp

/-- What a layer takes from the log of a part is `step² / 2` at most, -/
theorem half_log_le (step : ℝ) : Real.log √(1 + step ^ 2) ≤ step ^ 2 / 2 := by
  rw [Real.log_sqrt (by positivity)]
  linarith [Real.log_le_sub_one_of_pos (show 0 < 1 + step ^ 2 by positivity)]

/-- and that up to a fourth power of the step at least. -/
theorem le_half_log (step : ℝ) : step ^ 2 / 2 - step ^ 4 / 2 ≤ Real.log √(1 + step ^ 2) := by
  have hpositive : 0 < 1 + step ^ 2 := by positivity
  have hlog := Real.one_sub_inv_le_log_of_pos hpositive
  have hinverse : (1 + step ^ 2)⁻¹ ≤ 1 - step ^ 2 + step ^ 4 := by
    rw [inv_le_iff_one_le_mul₀ hpositive]
    nlinarith [show 0 ≤ step ^ 6 by positivity]
  rw [Real.log_sqrt hpositive.le]
  linarith

/-- Weights along the first axis and a move along the second: read along the first, the step takes
`1 / √(1 + step²)`. -/
example : inner ℝ (1 : ℂ) (1 + ((3 / 4 : ℝ) * ‖(1 : ℂ)‖) • Complex.I) /
    ‖(1 : ℂ) + ((3 / 4 : ℝ) * ‖(1 : ℂ)‖) • Complex.I‖ =
      (inner ℝ (1 : ℂ) (1 : ℂ) / ‖(1 : ℂ)‖ + 3 / 4 * inner ℝ (1 : ℂ) Complex.I) /
        √(1 + (3 / 4) ^ 2) :=
  reading_step one_ne_zero (by simp [Complex.inner]) Complex.norm_I (3 / 4)

/-- A move that is always the same is its own mean. -/
example := integral_reading_step (μ := Measure.dirac ()) (weights := (1 : ℂ)) (read := (1 : ℂ))
  (moves := fun _ => Complex.I) one_ne_zero (fun _ => by simp [Complex.inner])
  (fun _ => Complex.norm_I) (integrable_const _) (3 / 4)

end Step

end Transformer.TwoBases
