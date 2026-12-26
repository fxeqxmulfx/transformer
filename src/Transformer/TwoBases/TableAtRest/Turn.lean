module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
public import Transformer.TwoBases.TableAtRest.Weights

/-!
# Two units that write the same can be turned into one another

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3: is a table of the
pairs a local minimum of loss plus decay? Its units for two pairs with one answer write the same.
Mix what the two read of `x` by a rotation, and what they read of `c` by the same rotation: neither
the scores nor the squares of the weights change. On this free way the two units come to read each
other's pairs, and then a difference in what they write reaches pairs that neither had.

* `turned`: two units turned by an angle, and what they write moved apart by a direction.
* `scores_turned`, `squares_turned`: what that does to the scores and to the squares.
* `slope_crossed_eq_zero`: so at a local minimum the loss has no slope along the crossed product, the
  one that reads as the first unit reads of `x` and as the second reads of `c`, with its mirror.

The loss is any function of the scores with a derivative there, and the decay any number.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology

variable {k G : Type*} [DecidableEq k]

/-- **Two units turned into one another**, with what they write moved apart. The first two functions
of the units `first` and `second` are mixed by a rotation, and `height` times the direction is added
to what the first writes and taken from what the second writes. -/
noncomputable def turned (weights : Weights k G) (first second : k) (direction : G → ℝ)
    (place : ℝ × ℝ) : Weights k G :=
  (fun j x => if j = first then
      Real.cos place.1 * weights.1 first x + Real.sin place.1 * weights.1 second x
    else if j = second then
      -Real.sin place.1 * weights.1 first x + Real.cos place.1 * weights.1 second x
    else weights.1 j x,
  fun j c => if j = first then
      Real.cos place.1 * weights.2.1 first c + Real.sin place.1 * weights.2.1 second c
    else if j = second then
      -Real.sin place.1 * weights.2.1 first c + Real.cos place.1 * weights.2.1 second c
    else weights.2.1 j c,
  fun j q => if j = first then weights.2.2 first q + place.2 * direction q
    else if j = second then weights.2.2 second q - place.2 * direction q
    else weights.2.2 j q)

lemma continuous_turned (weights : Weights k G) (first second : k) (direction : G → ℝ) :
    Continuous (turned weights first second direction) := by
  unfold turned
  refine (continuous_pi fun j => continuous_pi fun x => ?_).prodMk
    ((continuous_pi fun j => continuous_pi fun x => ?_).prodMk
      (continuous_pi fun j => continuous_pi fun x => ?_)) <;>
    split_ifs <;> fun_prop

lemma turned_zero (weights : Weights k G) (first second : k) (direction : G → ℝ) :
    turned weights first second direction (0, 0) = weights := by
  refine Prod.ext ?_ (Prod.ext ?_ ?_) <;>
  · ext j x
    simp only [turned, Real.cos_zero, Real.sin_zero, neg_zero, one_mul, zero_mul, add_zero,
      zero_add, sub_zero]
    split_ifs with here there
    · rw [here]
    · rw [there]
    · rfl

variable [Fintype k]

omit [DecidableEq k] in
/-- Two sums that differ in two places. -/
lemma sum_two_places [DecidableEq k] {new old : k → ℝ} {first second : k} (apart : first ≠ second)
    (others : ∀ j, j ≠ first → j ≠ second → new j = old j) :
    ∑ j, new j = ∑ j, old j + ((new first - old first) + (new second - old second)) := by
  rw [← sub_eq_iff_eq_add', ← sum_sub_distrib]
  exact Fintype.sum_eq_add first second apart fun j other =>
    sub_eq_zero.mpr (others j other.1 other.2)

/-- How the scores of two turned units move when what they write moves apart. -/
noncomputable def turnedSlope (weights : Weights k G) (first second : k) (direction : G → ℝ)
    (angle : ℝ) : Scores G :=
  Real.cos (2 * angle) • (unitProduct (weights.1 first) (weights.2.1 first) direction -
      unitProduct (weights.1 second) (weights.2.1 second) direction) +
    Real.sin (2 * angle) • (unitProduct (weights.1 first) (weights.2.1 second) direction +
      unitProduct (weights.1 second) (weights.2.1 first) direction)

variable {weights : Weights k G} {first second : k}

/-- **Turning alone changes no score.** Moving the two outputs apart moves the scores along
`turnedSlope`. -/
lemma scores_turned (apart : first ≠ second) (same : weights.2.2 first = weights.2.2 second)
    (direction : G → ℝ) (place : ℝ × ℝ) :
    layerScores (turned weights first second direction place) =
      layerScores weights + place.2 • turnedSlope weights first second direction place.1 := by
  ext x c q
  simp only [layerScores, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  rw [sum_two_places (old := fun j => unitProduct (weights.1 j) (weights.2.1 j) (weights.2.2 j) x c q)
    apart fun j one two => by simp only [turned, unitProduct, ite_eq_right one, ite_eq_right two]]
  congr 1
  have circle := Real.sin_sq_add_cos_sq place.1
  simp only [turned, unitProduct, turnedSlope, ite_true, ite_eq_right apart.symm, same, Pi.add_apply,
    Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Real.cos_two_mul', Real.sin_two_mul]
  linear_combination weights.2.2 second q *
    (weights.1 first x * weights.2.1 first c + weights.1 second x * weights.2.1 second c) * circle

variable [Fintype G]

/-- **Turning alone changes no square of the weights**, and moving apart what the two write costs
in the second order only. -/
lemma squares_turned (apart : first ≠ second) (same : weights.2.2 first = weights.2.2 second)
    (direction : G → ℝ) (place : ℝ × ℝ) :
    layerSquares (turned weights first second direction place) =
      layerSquares weights + place.2 ^ 2 * (2 * ∑ q, direction q ^ 2) := by
  rw [layerSquares, layerSquares, sum_two_places
    (old := fun j => unitSquares (weights.1 j) (weights.2.1 j) (weights.2.2 j)) apart
    fun j one two => by simp only [turned, ite_eq_right one, ite_eq_right two]]
  congr 1
  simp only [unitSquares, ← sum_sub_distrib, ← sum_add_distrib, mul_sum]
  refine sum_congr rfl fun x _ => ?_
  have circle := Real.sin_sq_add_cos_sq place.1
  simp only [turned, ite_true, ite_eq_right apart.symm, same]
  linear_combination (weights.1 first x ^ 2 + weights.1 second x ^ 2 + weights.2.1 first x ^ 2 +
    weights.2.1 second x ^ 2) * circle

variable {loss : Scores G → ℝ} {decay : ℝ}

/-- **What a local minimum of loss plus decay asks of two units that write the same**: the loss has
no slope along the product that reads as the first of the two does of `x` and as the second does of
`c`, added to its mirror, whatever it writes. -/
theorem slope_crossed_eq_zero (smooth : DifferentiableAt ℝ loss (layerScores weights))
    (rest : IsLocalMin (objective loss decay) weights) (apart : first ≠ second)
    (same : weights.2.2 first = weights.2.2 second) (direction : G → ℝ) :
    fderiv ℝ loss (layerScores weights)
      (unitProduct (weights.1 first) (weights.2.1 second) direction +
        unitProduct (weights.1 second) (weights.2.1 first) direction) = 0 := by
  set slope := fderiv ℝ loss (layerScores weights)
  have least : ∀ᶠ place in 𝓝 ((0 : ℝ), (0 : ℝ)), objective loss decay weights ≤
      objective loss decay (turned weights first second direction place) := by
    have h : Tendsto (turned weights first second direction) (𝓝 (0, 0)) (𝓝 weights) := by
      have h := (continuous_turned weights first second direction).tendsto (0, 0)
      rwa [turned_zero] at h
    exact h.eventually rest
  -- At each small angle the loss is level where the two outputs move apart.
  have level : ∀ᶠ angle in 𝓝 (0 : ℝ),
      slope (turnedSlope weights first second direction angle) = 0 := by
    filter_upwards [least.curry_nhds] with angle near
    have square : HasDerivAt (fun height : ℝ => height ^ 2) 0 0 := by
      simpa using hasDerivAt_pow 2 (0 : ℝ)
    have moves := (hasDerivAt_line smooth (turnedSlope weights first second direction angle)).add
      (((square.mul_const (2 * ∑ q, direction q ^ 2)).const_add
        (layerSquares weights)).const_mul (decay / 2))
    have value : ∀ height, objective loss decay (turned weights first second direction
        (angle, height)) = loss (layerScores weights + height •
          turnedSlope weights first second direction angle) + decay / 2 * (layerSquares weights +
            height ^ 2 * (2 * ∑ q, direction q ^ 2)) := fun height => by
      rw [objective, scores_turned apart same, squares_turned apart same]
    have low : IsLocalMin (fun height : ℝ => objective loss decay
        (turned weights first second direction (angle, height))) 0 := by
      filter_upwards [near] with height h
      refine le_trans (le_of_eq ?_) h
      rw [value]
      simp [objective]
    have zero := low.hasDerivAt_eq_zero (moves.congr_of_eventuallyEq (.of_forall value))
    simpa using zero
  -- That is an identity in the angle, and its derivative at the angle `0` is the claim.
  have inner : HasDerivAt (fun angle : ℝ => 2 * angle) 2 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).const_mul 2
  have turns := (inner.cos.mul_const (slope
      (unitProduct (weights.1 first) (weights.2.1 first) direction -
        unitProduct (weights.1 second) (weights.2.1 second) direction))).add
    (inner.sin.mul_const (slope (unitProduct (weights.1 first) (weights.2.1 second) direction +
      unitProduct (weights.1 second) (weights.2.1 first) direction)))
  have constant := (hasDerivAt_const (0 : ℝ) (0 : ℝ)).congr_of_eventuallyEq (f₁ := fun angle =>
    slope (turnedSlope weights first second direction angle)) (level.mono fun _ h => h)
  have equal := constant.unique (turns.congr_of_eventuallyEq (.of_forall fun angle => by
    simp only [turnedSlope, map_add, map_smul, smul_eq_mul, Pi.add_apply]))
  simp only [mul_zero, Real.sin_zero, Real.cos_zero, neg_zero, zero_mul, one_mul, zero_add] at equal
  linarith

end Transformer.TwoBases.TableAtRest
