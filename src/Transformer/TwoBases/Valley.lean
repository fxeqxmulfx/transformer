module

public import Mathlib.MeasureTheory.Function.L2Space
public import Mathlib.MeasureTheory.Integral.Bochner.Set
public import Mathlib.MeasureTheory.Integral.Bochner.SumMeasure

/-!
# Why the drift along a road goes by the square of the step

Source: `experiments/capri_milli_mixed/README.md`, § *Where the square comes from*. The simplest
road with walls: `place` is how far along it the weights are, `error` how far up the wall, and the
loss is `wall place · error² / 2`. The gradient comes with the noise of its batch, and the optimizer
divides it by its root mean square, as Adam does, and takes a step of size `step`.

* `integral_gradient_sq`: the mean square of the gradient, `wall² · E error² + noise²`.
* `integral_error_sq_step`: one update changes the mean square of the error by
  `step² − 2 · step · wall · E error² / N`, `N` the gradient's root mean square.
* `atRest_iff`: so the error is at rest when `wall · E error² = step · N / 2`.
* `drift_atRest`: there the mean move along the road is `−(step² / 4) · wall' / wall`. `N` cancels:
  the drift goes by the square of the step and does not hang on the noise, so not on the batch
  either.
* `loss_atRest`: if the noise goes to 0 with the error, as on a table that can be learned whole, the
  mean loss there goes by the square of the step too; `loss_atRest_ge`: if a noise stays, it is no
  less than a first power.

The first power of the step pushes against the error, and the error is itself as large as a step
leaves it; the square is what is left along the road. It points to where the wall is less steep. For
SGD, and for whole trajectories, see Li, Wang and Arora, arXiv 2110.06914. Here there is one wall,
at rest, no momentum, and the gradient's root mean square is its exact one. For weights whose scale
the scores do not see (`HiddenScale.lean`), `place` and `error` are directions, and `step` is the
step against the weights: this is the pace of `Pace.lean`.
-/

@[expose] public section

namespace Transformer.TwoBases

open MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {error draw : Ω → ℝ}

section Update

variable (herror : MemLp error 2 μ) (hdraw : MemLp draw 2 μ) (hapart : ∫ ω, error ω * draw ω ∂μ = 0)
  (hunit : ∫ ω, draw ω ^ 2 ∂μ = 1)

include herror hdraw hapart hunit

/-- The mean square of a sum of the error and the draw of the batch, which do not go together. -/
lemma integral_combination_sq (a b : ℝ) :
    ∫ ω, (a * error ω + b * draw ω) ^ 2 ∂μ = a ^ 2 * ∫ ω, error ω ^ 2 ∂μ + b ^ 2 := by
  have h1 : Integrable (fun ω => a ^ 2 * error ω ^ 2) μ := herror.integrable_sq.const_mul _
  have h2 : Integrable (fun ω => 2 * a * b * (error ω * draw ω)) μ :=
    (herror.integrable_mul hdraw).const_mul _
  have h3 : Integrable (fun ω => b ^ 2 * draw ω ^ 2) μ := hdraw.integrable_sq.const_mul _
  have h12 : Integrable (fun ω => a ^ 2 * error ω ^ 2 + 2 * a * b * (error ω * draw ω)) μ :=
    h1.add h2
  calc ∫ ω, (a * error ω + b * draw ω) ^ 2 ∂μ
      = ∫ ω, (a ^ 2 * error ω ^ 2 + 2 * a * b * (error ω * draw ω)) + b ^ 2 * draw ω ^ 2 ∂μ :=
        integral_congr_ae (.of_forall fun ω => by ring)
    _ = a ^ 2 * ∫ ω, error ω ^ 2 ∂μ + b ^ 2 := by
        rw [integral_add h12 h3, integral_add h1 h2, integral_const_mul, integral_const_mul,
          integral_const_mul, hapart, hunit]
        ring

/-- The mean square of the gradient `wall · error + noise · draw`. -/
theorem integral_gradient_sq (wall noise : ℝ) :
    ∫ ω, (wall * error ω + noise * draw ω) ^ 2 ∂μ =
      wall ^ 2 * ∫ ω, error ω ^ 2 ∂μ + noise ^ 2 :=
  integral_combination_sq herror hdraw hapart hunit wall noise

/-- **One update of the error**, by a gradient over its root mean square `size`. -/
theorem integral_error_sq_step {wall noise step size : ℝ} (hsize : 0 < size)
    (hmean : size ^ 2 = wall ^ 2 * ∫ ω, error ω ^ 2 ∂μ + noise ^ 2) :
    ∫ ω, (error ω - step * ((wall * error ω + noise * draw ω) / size)) ^ 2 ∂μ =
      ∫ ω, error ω ^ 2 ∂μ + (step ^ 2 - 2 * step * (wall * ∫ ω, error ω ^ 2 ∂μ) / size) := by
  have h := integral_combination_sq herror hdraw hapart hunit (1 - step * wall / size)
    (-(step * noise / size))
  rw [show (fun ω => (error ω - step * ((wall * error ω + noise * draw ω) / size)) ^ 2) =
    fun ω => ((1 - step * wall / size) * error ω + -(step * noise / size) * draw ω) ^ 2 from
      funext fun ω => by ring, h]
  have hunitSize : step ^ 2 = step ^ 2 *
      (wall ^ 2 * ∫ ω, error ω ^ 2 ∂μ + noise ^ 2) / size ^ 2 := by
    rw [← hmean, mul_div_cancel_right₀ _ (pow_pos hsize 2).ne']
  rw [hunitSize]
  field_simp
  ring

/-- **The error is at rest** exactly when the push of the gradient makes up for what a step adds. -/
theorem atRest_iff {wall noise step size : ℝ} (hsize : 0 < size) (hstep : 0 < step)
    (hmean : size ^ 2 = wall ^ 2 * ∫ ω, error ω ^ 2 ∂μ + noise ^ 2) :
    ∫ ω, (error ω - step * ((wall * error ω + noise * draw ω) / size)) ^ 2 ∂μ =
        ∫ ω, error ω ^ 2 ∂μ ↔
      wall * ∫ ω, error ω ^ 2 ∂μ = step * size / 2 := by
  rw [integral_error_sq_step herror hdraw hapart hunit hsize hmean, add_eq_left, sub_eq_zero,
    eq_div_iff hsize.ne']
  refine ⟨fun h => ?_, fun h => by rw [mul_assoc, h]; ring⟩
  have h2 : step * (2 * (wall * ∫ ω, error ω ^ 2 ∂μ)) = step * (step * size) := by linarith
  linarith [mul_left_cancel₀ hstep.ne' h2]

end Update

section Rest

variable {wall slope step size meanSquare noise : ℝ}

/-- **The drift goes by the square of the step**, and the noise cancels from it. The gradient along
the road is `slope · error² / 2`, `slope` the derivative of `wall`, and goes over the same `size`.
-/
theorem drift_atRest (hwall : wall ≠ 0) (hsize : size ≠ 0)
    (hrest : wall * meanSquare = step * size / 2) :
    -(step * (slope * meanSquare / 2 / size)) = -(step ^ 2 / 4) * (slope / wall) := by
  have hmean : meanSquare = step * size / 2 / wall := by rw [← hrest, mul_div_cancel_left₀ _ hwall]
  rw [hmean]
  field_simp
  ring

/-- **The loss goes by the square of the step too** when the noise is in proportion to the error,
`noise² = ratio² · wall² · E error²`. -/
theorem loss_atRest {ratio : ℝ} (hsize : 0 < size)
    (hmean : size ^ 2 = wall ^ 2 * meanSquare + ratio ^ 2 * (wall ^ 2 * meanSquare))
    (hrest : wall * meanSquare = step * size / 2) :
    wall * meanSquare / 2 = wall * (1 + ratio ^ 2) * step ^ 2 / 8 := by
  have hsizeEq : size = wall * (1 + ratio ^ 2) * step / 2 := by
    refine mul_left_cancel₀ hsize.ne' ?_
    calc size * size = wall * (1 + ratio ^ 2) * (wall * meanSquare) := by rw [← sq, hmean]; ring
      _ = size * (wall * (1 + ratio ^ 2) * step / 2) := by rw [hrest]; ring
  rw [hrest, hsizeEq]
  ring

/-- **A noise that stays keeps the loss at the first power** of the step, or above. -/
theorem loss_atRest_ge (hsize : 0 < size) (hstep : 0 < step)
    (hmean : size ^ 2 = wall ^ 2 * meanSquare + noise ^ 2) (hsquare : 0 ≤ meanSquare)
    (hrest : wall * meanSquare = step * size / 2) : step * noise / 4 ≤ wall * meanSquare / 2 := by
  have hnoise : noise ≤ size := by
    refine le_of_sq_le_sq ?_ hsize.le
    rw [hmean]
    exact le_add_of_nonneg_left (by positivity)
  rw [hrest]
  nlinarith

end Rest

/-! An error of 1 and a draw of a fair coin, on a wall of steepness 3 with a noise of 4: the
gradient's root mean square is 5, and a step of 6/5 leaves the error where it is. -/

section Coin

/-- A fair coin. -/
noncomputable def coin : Measure Bool :=
  (2⁻¹ : NNReal) • (Measure.dirac true + Measure.dirac false)

instance : IsFiniteMeasure coin := by
  unfold coin
  infer_instance

/-- 1 on one side, −1 on the other. -/
def side (face : Bool) : ℝ := if face then 1 else -1

lemma integral_coin (f : Bool → ℝ) : ∫ face, f face ∂coin = (f true + f false) / 2 := by
  rw [coin, integral_smul_nnreal_measure, integral_add_measure .of_finite .of_finite,
    integral_dirac, integral_dirac, NNReal.smul_def, smul_eq_mul]
  push_cast
  ring

/-- The error is at rest there. -/
example : ∫ face, ((1 : ℝ) - 6 / 5 * ((3 * 1 + 4 * side face) / 5)) ^ 2 ∂coin =
    ∫ _, (1 : ℝ) ^ 2 ∂coin :=
  (atRest_iff (error := fun _ => 1) (draw := side) .of_discrete .of_discrete
    (by norm_num [integral_coin, side]) (by rw [integral_coin]; norm_num [side]) (by norm_num)
    (by norm_num) (by rw [integral_coin]; norm_num)).mpr (by rw [integral_coin]; norm_num)

/-- On a wall that gets less steep by 2 a unit, the weights go up the road by `(6/5)² / 4 · 2/3`. -/
example : -((6 / 5 : ℝ) * (-2 * 1 / 2 / 5)) = -((6 / 5) ^ 2 / 4) * (-2 / 3) :=
  drift_atRest (by norm_num) (by norm_num) (by norm_num)

example : (3 : ℝ) * 1 / 2 = 3 * (1 + (4 / 3) ^ 2) * (6 / 5) ^ 2 / 8 :=
  loss_atRest (size := 5) (by norm_num) (by norm_num) (by norm_num)

example : (6 / 5 : ℝ) * 4 / 4 ≤ 3 * 1 / 2 :=
  loss_atRest_ge (size := 5) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

end Coin

end Transformer.TwoBases
