module

public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# A loss whose slope along the mode is the signal of the model

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. The model says
that the slope along the mode is `signal * share`, over the size of the weights. The simplest loss of
which this is true is `modeLoss`: minus half the curvature times the square of the cosine between the
weights and the mode. It does not see the scale of the weights (`modeLoss_smul`), it is level at
weights without a share of the mode, and it bends down from there.

* `hasDerivAt_modeLoss`: its slope along the mode.
* `modeSlope_eq`: for `weights` weights of the root mean square `size` that slope is
  `- bendSignal * share / size`, with `bendSignal = curvature / weights * (1 - share ^ 2 / weights)`.
* `bendSignal_mem`: so the signal is the same up to a quarter as long as the share is at most half of
  its largest, `√weights`. The closed cases of `Recipe` have this signal.

This is a loss made for the model. That the loss of a network looks like this is not shown. Its
gradient is at a right angle to the weights, as the law of the size in `Model` asks, and the factor
`1 - share ^ 2 / weights` is what this takes from the slope along the mode.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open scoped RealInnerProductSpace

variable {Weights : Type*} [NormedAddCommGroup Weights] [InnerProductSpace ℝ Weights]

/-- Minus half the curvature times the square of the cosine between the weights and the mode. -/
noncomputable def modeLoss (curvature : ℝ) (mode weight : Weights) : ℝ :=
  -(curvature / 2) * (⟪mode, weight⟫ ^ 2 / ‖weight‖ ^ 2)

/-- The signal of `modeLoss` at a share of the mode in `weights` weights. -/
noncomputable def bendSignal (curvature weights share : ℝ) : ℝ :=
  curvature / weights * (1 - share ^ 2 / weights)

lemma continuous_bendSignal (curvature weights : ℝ) : Continuous (bendSignal curvature weights) := by
  unfold bendSignal
  fun_prop

/-- **The signal falls by at most a quarter** while the share is at most half of its largest. -/
theorem bendSignal_mem {curvature weights share : ℝ} (curvature_nonneg : 0 ≤ curvature)
    (weights_pos : 0 < weights) (small : share ^ 2 ≤ weights / 4) :
    3 / 4 * (curvature / weights) ≤ bendSignal curvature weights share ∧
      bendSignal curvature weights share ≤ curvature / weights := by
  have level : 0 ≤ curvature / weights := by positivity
  have ratio : share ^ 2 / weights ≤ 1 / 4 := by
    rw [div_le_iff₀ weights_pos]
    linarith
  have ratio_nonneg : 0 ≤ share ^ 2 / weights := by positivity
  rw [bendSignal]
  constructor <;> nlinarith

example : 3 / 4 * (2 / 16) ≤ bendSignal 2 16 (2 : ℝ) ∧ bendSignal 2 16 (2 : ℝ) ≤ 2 / 16 :=
  bendSignal_mem (by norm_num) (by norm_num) (by norm_num)

/-- The loss does not see the scale of the weights. -/
theorem modeLoss_smul (curvature : ℝ) (mode weight : Weights) {scale : ℝ} (scale_ne : scale ≠ 0) :
    modeLoss curvature mode (scale • weight) = modeLoss curvature mode weight := by
  rw [modeLoss, modeLoss, real_inner_smul_right, norm_smul, mul_pow, mul_pow, Real.norm_eq_abs,
    sq_abs, mul_div_mul_left _ _ (pow_ne_zero 2 scale_ne)]

/-- **The slope of the loss along the mode.** -/
theorem hasDerivAt_modeLoss (curvature : ℝ) {mode weight : Weights} (unit : ‖mode‖ = 1)
    (weight_ne : weight ≠ 0) :
    HasDerivAt (fun shift : ℝ => modeLoss curvature mode (weight + shift • mode))
      (-(curvature * ⟪mode, weight⟫ / ‖weight‖ ^ 2 * (1 - ⟪mode, weight⟫ ^ 2 / ‖weight‖ ^ 2))) 0 := by
  have norm_pos : 0 < ‖weight‖ := norm_pos_iff.2 weight_ne
  have along : (fun shift : ℝ => ⟪mode, weight + shift • mode⟫) =
      fun shift => ⟪mode, weight⟫ + shift := funext fun shift => by
    rw [inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq, unit, one_pow, mul_one]
  have length : (fun shift : ℝ => ‖weight + shift • mode‖ ^ 2) =
      fun shift => ‖weight‖ ^ 2 + 2 * shift * ⟪mode, weight⟫ + shift ^ 2 := funext fun shift => by
    rw [norm_add_sq_real, real_inner_smul_right, norm_smul, unit, mul_one, Real.norm_eq_abs, sq_abs,
      real_inner_comm]
    ring
  have identity : HasDerivAt (fun shift : ℝ => shift) 1 0 := hasDerivAt_id 0
  have moved : HasDerivAt (fun shift : ℝ => ⟪mode, weight⟫ + shift) 1 0 :=
    identity.const_add ⟪mode, weight⟫
  have above : HasDerivAt (fun shift : ℝ => (⟪mode, weight⟫ + shift) ^ 2) (2 * ⟪mode, weight⟫) 0 := by
    simpa using HasDerivAt.fun_pow moved 2
  have linear : HasDerivAt (fun shift : ℝ => ‖weight‖ ^ 2 + 2 * shift * ⟪mode, weight⟫)
      (2 * 1 * ⟪mode, weight⟫) 0 :=
    (HasDerivAt.mul_const (HasDerivAt.const_mul 2 identity) ⟪mode, weight⟫).const_add (‖weight‖ ^ 2)
  have below : HasDerivAt (fun shift : ℝ => ‖weight‖ ^ 2 + 2 * shift * ⟪mode, weight⟫ + shift ^ 2)
      (2 * ⟪mode, weight⟫) 0 := by
    refine (HasDerivAt.add linear (HasDerivAt.fun_pow identity 2)).congr_deriv ?_
    simp
  have whole := HasDerivAt.const_mul (-(curvature / 2))
    (HasDerivAt.fun_div above below (by simpa using norm_pos.ne'))
  have form : (fun shift : ℝ => modeLoss curvature mode (weight + shift • mode)) = fun shift =>
      -(curvature / 2) * ((⟪mode, weight⟫ + shift) ^ 2 /
        (‖weight‖ ^ 2 + 2 * shift * ⟪mode, weight⟫ + shift ^ 2)) := funext fun shift => by
    rw [modeLoss, congrFun along shift, congrFun length shift]
  rw [form]
  refine whole.congr_deriv ?_
  simp only [add_zero, mul_zero, zero_mul, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow]
  field_simp

/-- **In the numbers of the model.** With `weights` weights of the root mean square `size`, and the
share `⟪mode, weight⟫ / size`. -/
theorem modeSlope_eq (curvature : ℝ) {mode weight : Weights} {weights size : ℝ}
    (weights_pos : 0 < weights) (size_pos : 0 < size) (length : ‖weight‖ ^ 2 = weights * size ^ 2) :
    -(curvature * ⟪mode, weight⟫ / ‖weight‖ ^ 2 * (1 - ⟪mode, weight⟫ ^ 2 / ‖weight‖ ^ 2)) =
      -(bendSignal curvature weights (⟪mode, weight⟫ / size) * (⟪mode, weight⟫ / size) / size) := by
  rw [length, bendSignal]
  field_simp

/-- A closed case: the weights `(1, 1)` and the mode `(1, 0)` have the slope `- curvature / 4`. -/
example : HasDerivAt (fun shift : ℝ => modeLoss 1 (EuclideanSpace.single (0 : Fin 2) 1)
    ((!₂[1, 1] : EuclideanSpace ℝ (Fin 2)) + shift • EuclideanSpace.single (0 : Fin 2) 1))
      (-(1 / 4)) 0 := by
  have weight_ne : (!₂[1, 1] : EuclideanSpace ℝ (Fin 2)) ≠ 0 := fun equal => by
    simpa using congrFun (congrArg (WithLp.ofLp) equal) 0
  refine (hasDerivAt_modeLoss 1 (by simp) weight_ne).congr_deriv ?_
  rw [EuclideanSpace.real_norm_sq_eq]
  simp [EuclideanSpace.inner_single_left]
  norm_num

/-- The same case in the numbers of the model: two weights of the root mean square `1`. -/
example : -(1 * ⟪EuclideanSpace.single (0 : Fin 2) (1 : ℝ), !₂[1, 1]⟫ /
      ‖(!₂[1, 1] : EuclideanSpace ℝ (Fin 2))‖ ^ 2 * (1 -
        ⟪EuclideanSpace.single (0 : Fin 2) (1 : ℝ), !₂[1, 1]⟫ ^ 2 /
          ‖(!₂[1, 1] : EuclideanSpace ℝ (Fin 2))‖ ^ 2)) =
    -(bendSignal 1 2 (⟪EuclideanSpace.single (0 : Fin 2) (1 : ℝ), !₂[1, 1]⟫ / 1) *
      (⟪EuclideanSpace.single (0 : Fin 2) (1 : ℝ), !₂[1, 1]⟫ / 1) / 1) :=
  modeSlope_eq 1 two_pos one_pos (by
    rw [EuclideanSpace.real_norm_sq_eq]
    norm_num)

example : modeLoss 1 (1 : ℝ) ((3 : ℝ) • (2 : ℝ)) = modeLoss 1 1 (2 : ℝ) :=
  modeLoss_smul 1 1 2 three_ne_zero

end Transformer.TwoBases.AdaptiveStandstill
