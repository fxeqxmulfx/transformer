module

public import Transformer.TwoBases.Standstill.Ray
public import Transformer.TwoBases.Standstill.Size
public import Transformer.TwoBases.TwoRoads.Defs

/-!
# Sums of products of three parts

Source: `experiments/capri_milli_convergence/tracks/roads.md`; the arithmetic of `roadScores`, for
any way to cut a place into three.

* `roadScores_smul`: three parts, so the scores grow by the third power of a common factor.
* `norm_roadScores_le`: the scores are at most the third power of `partMean 3`, the root mean square
  of the sizes of the three kinds of part.
* `inner_roadScores_le`: if a product of three parts holds at most `gain` times the three sizes of
  something, all units together hold at most `gain` times the third power of `partMean 3`.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.TwoBases.Standstill (partMean sum_mul_three_le)

/-- The Euclidean size of a real part. -/
noncomputable def realSize {index : Type*} [Fintype index] (part : index → ℝ) : ℝ :=
  √(∑ place, part place ^ 2)

section Size

variable {index : Type*} [Fintype index]

lemma realSize_nonneg (part : index → ℝ) : 0 ≤ realSize part := Real.sqrt_nonneg _

lemma sq_realSize (part : index → ℝ) : realSize part ^ 2 = ∑ place, part place ^ 2 :=
  Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)

end Size

variable {unit place first second third : Type*} [Fintype unit]

/-- One product of three parts, as scores. -/
def product (cut : place ≃ first × second × third) (one : first → ℝ) (two : second → ℝ)
    (three : third → ℝ) : EuclideanSpace ℝ place :=
  WithLp.toLp 2 fun spot => one (cut spot).1 * two (cut spot).2.1 * three (cut spot).2.2

lemma product_apply (cut : place ≃ first × second × third) (one : first → ℝ) (two : second → ℝ)
    (three : third → ℝ) (spot : place) : product cut one two three spot =
      one (cut spot).1 * two (cut spot).2.1 * three (cut spot).2.2 := rfl

/-- The scores of a road are the sum of its products. -/
lemma roadScores_eq_sum (cut : place ≃ first × second × third)
    (weights : RoadWeights unit first second third) : roadScores cut weights =
      ∑ which, product cut (firstPart weights which) (secondPart weights which)
        (thirdPart weights which) := by
  ext spot
  rw [WithLp.ofLp_sum, Finset.sum_apply]
  rfl

/-- Three parts: the scores grow by the third power of a common factor. -/
lemma roadScores_smul (cut : place ≃ first × second × third) (factor : ℝ)
    (weights : RoadWeights unit first second third) :
    roadScores cut (factor • weights) = factor ^ 3 • roadScores cut weights := by
  ext spot
  simp only [roadScores, firstPart, secondPart, thirdPart, PiLp.smul_apply, smul_eq_mul, mul_sum]
  exact sum_congr rfl fun _ _ => by ring

variable [Fintype place] [Fintype first] [Fintype second] [Fintype third]

/-- The square of all weights, by the parts. -/
lemma norm_sq_weights (weights : RoadWeights unit first second third) : ‖weights‖ ^ 2 =
    ∑ which, (realSize (firstPart weights which) ^ 2 + realSize (secondPart weights which) ^ 2 +
      realSize (thirdPart weights which) ^ 2) := by
  rw [EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type]
  refine sum_congr rfl fun which _ => ?_
  rw [Fintype.sum_sum_type, Fintype.sum_sum_type, sq_realSize, sq_realSize, sq_realSize,
    ← add_assoc]
  simp only [Real.norm_eq_abs, sq_abs, firstPart, secondPart, thirdPart]

/-- **The size of a product is the product of the sizes.** -/
lemma norm_product (cut : place ≃ first × second × third) (one : first → ℝ) (two : second → ℝ)
    (three : third → ℝ) :
    ‖product cut one two three‖ = realSize one * realSize two * realSize three := by
  have square : ‖product cut one two three‖ ^ 2 =
      (realSize one * realSize two * realSize three) ^ 2 := by
    rw [mul_pow, mul_pow, sq_realSize, sq_realSize, sq_realSize, EuclideanSpace.norm_sq_eq,
      ← Equiv.sum_comp cut.symm, Fintype.sum_prod_type, mul_assoc, sum_mul]
    refine sum_congr rfl fun here _ => ?_
    rw [Fintype.sum_prod_type, sum_mul_sum, mul_sum]
    refine sum_congr rfl fun there _ => ?_
    rw [mul_sum]
    refine sum_congr rfl fun last _ => ?_
    rw [product_apply, Equiv.apply_symm_apply, Real.norm_eq_abs, sq_abs]
    ring
  exact (pow_left_inj₀ (norm_nonneg _) (mul_nonneg (mul_nonneg (realSize_nonneg _)
    (realSize_nonneg _)) (realSize_nonneg _)) two_ne_zero).1 square

/-- The products of the sizes, over all units, are at most the third power of `partMean 3`. -/
lemma sum_sizes_le (weights : RoadWeights unit first second third) :
    ∑ which, realSize (firstPart weights which) * realSize (secondPart weights which) *
      realSize (thirdPart weights which) ≤ partMean 3 weights ^ 3 := by
  refine (sum_mul_three_le (fun _ => realSize_nonneg _) (fun _ => realSize_nonneg _)
    fun _ => realSize_nonneg _).trans_eq ?_
  rw [partMean, norm_sq_weights, ← sum_div]
  norm_num

/-- **The scores of a road are at most the third power of `partMean 3`.** -/
theorem norm_roadScores_le (cut : place ≃ first × second × third)
    (weights : RoadWeights unit first second third) :
    ‖roadScores cut weights‖ ≤ partMean 3 weights ^ 3 := by
  rw [roadScores_eq_sum]
  refine (norm_sum_le _ _).trans (le_trans (le_of_eq ?_) (sum_sizes_le weights))
  exact sum_congr rfl fun which _ => norm_product cut _ _ _

/-- **What the units of a road hold together** is at most what one product of the same size can. -/
theorem inner_roadScores_le {cut : place ≃ first × second × third} {rest : EuclideanSpace ℝ place}
    {gain : ℝ} (gain_nonneg : 0 ≤ gain) (single : ∀ one two three, ⟪rest, product cut one two
      three⟫_ℝ ≤ gain * (realSize one * realSize two * realSize three))
    (weights : RoadWeights unit first second third) :
    ⟪rest, roadScores cut weights⟫_ℝ ≤ gain * partMean 3 weights ^ 3 := by
  rw [roadScores_eq_sum, inner_sum]
  refine (sum_le_sum fun which _ => single _ _ _).trans ?_
  rw [← mul_sum]
  exact mul_le_mul_of_nonneg_left (sum_sizes_le weights) gain_nonneg

lemma contDiff_roadScores (cut : place ≃ first × second × third) {order : WithTop ℕ∞} :
    ContDiff ℝ order (roadScores (unit := unit) cut) := by
  refine contDiff_euclidean.2 fun spot => ?_
  have read (here : unit × (first ⊕ second ⊕ third)) : ContDiff ℝ order
      fun weights : RoadWeights unit first second third => weights here :=
    contDiff_euclidean.1 contDiff_id here
  exact ContDiff.sum fun which _ => ((read _).mul (read _)).mul (read _)

example (weights : RoadWeights (Fin 2) (Fin 3) (Fin 4) (Fin 5)) :
    ⟪(0 : EuclideanSpace ℝ (Fin 3 × Fin 4 × Fin 5)), roadScores (Equiv.refl _) weights⟫_ℝ ≤
      1 * partMean 3 weights ^ 3 :=
  inner_roadScores_le zero_le_one (fun one two three => by
    rw [inner_zero_left, one_mul]
    exact mul_nonneg (mul_nonneg (realSize_nonneg _) (realSize_nonneg _)) (realSize_nonneg _))
    weights

end Transformer.TwoBases.TwoRoads
