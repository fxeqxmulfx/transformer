module

public import Transformer.TwoBases.Standstill.Ray
public import Transformer.TwoBases.TwoRoads.Defs

/-!
# The slope of a network of two roads, when each road stands on a line

Source: `experiments/capri_milli_convergence/tracks/roads.md`: the race of the two roads.

`IsLine units rest gain mode`: the scores `units` are sums of products of three parts, no weights
hold more than `gain` times the third power of their size of what is left to learn, and `mode` holds
so much. Then along `mode` the loss depends on the size alone (`Standstill.Ray`). Here a second road
stands beside, whose scores are `other`. If no small change of the first road near its line feels
them, the slope is as if the first road were by itself:

* `gradient_line`: at `size • mode` descent moves the first road along `mode`, at the `speed`
  `gain · size ^ 2 - size ^ 5 - decay · size`;
* `gradient_line_zero`: a road without weights feels nothing, for a product of three parts that are
  all `0` has no slope.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open InnerProductSpace
open Transformer.TwoBases.Standstill (fderiv_self gradient_ray partMean restLoss)

/-- The speed at which a line grows: the pull of what is left to learn, less what the line has
learnt already, less the weight decay. -/
def speed (gain decay size : ℝ) : ℝ := gain * size ^ 2 - size ^ 5 - decay * size

variable {Weight Other Score : Type*} [NormedAddCommGroup Weight] [InnerProductSpace ℝ Weight]
  [NormedAddCommGroup Other] [NormedAddCommGroup Score] [InnerProductSpace ℝ Score]

/-- **A steepest line of a road**: `units` are sums of products of three parts, `mode` has parts of
the size `1`, and no weights hold more of `rest` for their size than `mode` does, `gain`. -/
structure IsLine (units : Weight → Score) (rest : Score) (gain : ℝ) (mode : Weight) : Prop where
  /-- The scores move smoothly with the weights. -/
  smooth : ContDiff ℝ 2 units
  /-- Three parts. -/
  products : ∀ (factor : ℝ) weight, units (factor • weight) = factor ^ 3 • units weight
  /-- The scores are no longer than the third power of the size. -/
  short : ∀ weight, ‖units weight‖ ≤ partMean 3 weight ^ 3
  /-- No weights hold more than `gain` for their size. -/
  weak : ∀ weight, ⟪rest, units weight⟫_ℝ ≤ gain * partMean 3 weight ^ 3
  /-- The mode has the size `1`. -/
  long : ‖mode‖ ^ 2 = 3
  /-- The mode holds as much as any weights of its size. -/
  holds : ⟪rest, units mode⟫_ℝ = gain
  /-- The scores of the mode have the size `1`. -/
  one : ‖units mode‖ = 1

variable {units : Weight → Score} {rest : Score} {gain : ℝ} {mode : Weight}

/-- Three parts that are all `0` have no slope. -/
lemma hasFDerivAt_products_zero (smooth : ContDiff ℝ 2 units)
    (products : ∀ (factor : ℝ) weight, units (factor • weight) = factor ^ 3 • units weight) :
    HasFDerivAt units (0 : Weight →L[ℝ] Score) 0 := by
  have moves := (smooth.differentiable (by norm_num) 0).hasFDerivAt
  refine moves.congr_fderiv ?_
  ext weight
  have line : HasDerivAt (fun factor : ℝ => factor • weight) weight 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).smul_const weight
  have first : HasDerivAt (fun factor : ℝ => units (factor • weight)) (fderiv ℝ units 0 weight)
      0 := HasFDerivAt.comp_hasDerivAt 0 (by simpa using moves) line
  have second : HasDerivAt (fun factor : ℝ => units (factor • weight)) 0 0 := by
    simp only [products]
    simpa using (hasDerivAt_pow 3 (0 : ℝ)).smul_const (units weight)
  exact first.unique second

omit [InnerProductSpace ℝ Weight] in
/-- The loss of two roads, sorted by what the first road does. -/
lemma roadsLoss_eq (units : Weight → Score) (two : Other → Score) (rest : Score) (decay : ℝ)
    (weight : Weight) (other : Other) : roadsLoss units two rest decay weight other =
      1 / 2 * ‖units weight - rest‖ ^ 2 + ⟪units weight, two other⟫_ℝ + decay / 2 * ‖weight‖ ^ 2 +
        (1 / 2 * ‖two other‖ ^ 2 - ⟪rest, two other⟫_ℝ + decay / 2 * ‖other‖ ^ 2) := by
  rw [roadsLoss, show units weight + two other - rest = units weight - rest + two other by abel,
    norm_add_sq_real, inner_sub_left]
  ring

omit [InnerProductSpace ℝ Weight] [InnerProductSpace ℝ Score] in
/-- The two roads may be named in either order. -/
lemma roadsLoss_comm (units : Weight → Score) (two : Other → Score) (rest : Score) (decay : ℝ)
    (weight : Weight) (other : Other) :
    roadsLoss units two rest decay weight other = roadsLoss two units rest decay other weight := by
  rw [roadsLoss, roadsLoss, add_comm (units weight), add_comm (‖weight‖ ^ 2)]

variable [CompleteSpace Weight]

/-- **On its line a road is pulled along the line**, at the speed that it has by itself, if near the
line it does not feel the scores of the other road. -/
theorem gradient_line (line : IsLine units rest gain mode) (two : Other → Score) (decay : ℝ)
    (other : Other) {size : ℝ} (size_pos : 0 < size) (quiet : HasFDerivAt (fun weight =>
      ⟪units weight, two other⟫_ℝ) (0 : Weight →L[ℝ] ℝ) (size • mode)) :
    gradient (fun weight => roadsLoss units two rest decay weight other) (size • mode) =
      -speed gain decay size • mode := by
  have pull := gradient_ray (tables := (0 : ℝ →L[ℝ] Score)) (degree := 3) (by norm_num)
    (line.smooth.differentiable (by norm_num)) (by simp) line.weak line.short line.products
    (by exact_mod_cast line.long) line.holds line.one size_pos
  have same : restLoss (0 : ℝ →L[ℝ] Score) units rest 0 =
      fun weight => 1 / 2 * ‖units weight - rest‖ ^ 2 := by
    funext weight
    rw [restLoss, zero_apply, zero_add]
  have alone : HasGradientAt (fun weight => 1 / 2 * ‖units weight - rest‖ ^ 2)
      (-(gain * size ^ 2 - size ^ 5) • mode) (size • mode) := by
    have moves : DifferentiableAt ℝ (fun weight => 1 / 2 * ‖units weight - rest‖ ^ 2)
        (size • mode) := by
      have smooth := (line.smooth.differentiable (by norm_num)) (size • mode)
      exact ((smooth.sub_const rest).norm_sq ℝ).const_mul _
    have value := moves.hasGradientAt
    rw [same] at pull
    rwa [pull] at value
  have shrinks := (hasStrictFDerivAt_norm_sq (size • mode)).hasFDerivAt.const_mul (decay / 2)
  refine HasGradientAt.gradient (hasGradientAt_iff_hasFDerivAt.2 ?_)
  simp only [roadsLoss_eq]
  refine (((hasGradientAt_iff_hasFDerivAt.1 alone).fun_add quiet).fun_add shrinks).add_const _
    |>.congr_fderiv ?_
  ext direction
  simp only [speed, add_apply, smul_apply, zero_apply, toDual_apply_apply, innerSL_apply_apply,
    smul_eq_mul, nsmul_eq_mul, real_inner_smul_left]
  push_cast
  ring

/-- **A road without weights is at rest**, whatever the other one does. -/
theorem gradient_line_zero (smooth : ContDiff ℝ 2 units)
    (products : ∀ (factor : ℝ) weight, units (factor • weight) = factor ^ 3 • units weight)
    (two : Other → Score) (decay : ℝ) (other : Other) :
    gradient (fun weight => roadsLoss units two rest decay weight other) 0 = 0 := by
  have moves := hasFDerivAt_products_zero smooth products
  have total := ((((moves.add_const (two other)).sub_const rest).norm_sq.const_mul
    (1 / 2 : ℝ)).fun_add (((hasStrictFDerivAt_norm_sq (0 : Weight)).hasFDerivAt.add_const
      (‖other‖ ^ 2)).const_mul (decay / 2)))
  refine HasGradientAt.gradient (hasGradientAt_iff_hasFDerivAt.2 ?_)
  refine total.congr_fderiv ?_
  ext direction
  simp

/-- `gradient_line` with the size `0` as well. -/
theorem gradient_line_nonneg (line : IsLine units rest gain mode) (two : Other → Score)
    (decay : ℝ) (other : Other) {size : ℝ} (size_nonneg : 0 ≤ size) (quiet : HasFDerivAt
      (fun weight => ⟪units weight, two other⟫_ℝ) (0 : Weight →L[ℝ] ℝ) (size • mode)) :
    gradient (fun weight => roadsLoss units two rest decay weight other) (size • mode) =
      -speed gain decay size • mode := by
  rcases size_nonneg.eq_or_lt with zero | positive
  · rw [← zero, zero_smul, gradient_line_zero line.smooth line.products]
    simp [speed]
  · exact gradient_line line two decay other positive quiet

end Transformer.TwoBases.TwoRoads
