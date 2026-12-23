module

public import Transformer.TwoBases.SelfFound.DynamicsCritical

/-!
# The loss of a unit is at least that of an even unit with one place

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

`meanSize` is the sixth root `t` of `S₀ S₁ S₂`. By Cauchy and Schwarz the gain on the labels is at
most `gain · t³` (`sq_sum_product_le`), and the arithmetic mean of the three squared sizes is at
least the geometric mean `t²`. So the loss is at least `½ t⁶ - gain · t³ + 3/2 · decay · t²`
(`meanSize_le_modeLoss`), the loss of a unit whose three functions have size `t` at one place.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset

variable {mode : Type*} [Fintype mode] {gain decay : ℝ}

/-- The correlation is at most the product of the three sizes. -/
lemma sq_sum_product_le (weights : RoleWeights mode) :
    (∑ place, weights (0, place) * weights (1, place) * weights (2, place)).re ^ 2 ≤
      roleSquare weights 0 * roleSquare weights 1 * roleSquare weights 2 := by
  have h1 : |(∑ place, weights (0, place) * weights (1, place) * weights (2, place)).re| ≤
      ∑ place, ‖weights (0, place)‖ * (‖weights (1, place)‖ * ‖weights (2, place)‖) :=
    (Complex.abs_re_le_norm _).trans ((norm_sum_le _ _).trans_eq
      (Finset.sum_congr rfl fun place _ => by rw [norm_mul, norm_mul, mul_assoc]))
  have h2 := Finset.sum_mul_sq_le_sq_mul_sq univ (fun place => ‖weights (0, place)‖)
    (fun place => ‖weights (1, place)‖ * ‖weights (2, place)‖)
  have h3 : ∑ place, (‖weights (1, place)‖ * ‖weights (2, place)‖) ^ 2 ≤
      roleSquare weights 1 * roleSquare weights 2 := by
    rw [roleSquare, Finset.sum_mul]
    refine Finset.sum_le_sum fun place _ => ?_
    rw [mul_pow]
    exact mul_le_mul_of_nonneg_left (sq_norm_le_roleSquare weights 2 place) (sq_nonneg _)
  calc (∑ place, weights (0, place) * weights (1, place) * weights (2, place)).re ^ 2
      ≤ (∑ place, ‖weights (0, place)‖ * (‖weights (1, place)‖ * ‖weights (2, place)‖)) ^ 2 := by
        rw [← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) h1 2
    _ ≤ roleSquare weights 0 * ∑ place, (‖weights (1, place)‖ * ‖weights (2, place)‖) ^ 2 := h2
    _ ≤ roleSquare weights 0 * (roleSquare weights 1 * roleSquare weights 2) :=
        mul_le_mul_of_nonneg_left h3 (roleSquare_nonneg _ _)
    _ = _ := by ring

/-- The mean size of the unit: the sixth root of the product of the three squared sizes. -/
noncomputable def meanSize (weights : RoleWeights mode) : ℝ :=
  (roleSquare weights 0 * roleSquare weights 1 * roleSquare weights 2) ^ (1 / 6 : ℝ)

/-- The mean size is not negative. -/
lemma meanSize_nonneg (weights : RoleWeights mode) : 0 ≤ meanSize weights :=
  Real.rpow_nonneg (mul_nonneg (mul_nonneg (roleSquare_nonneg _ _) (roleSquare_nonneg _ _))
    (roleSquare_nonneg _ _)) _

/-- The sixth power of the mean size. -/
lemma meanSize_pow (weights : RoleWeights mode) : meanSize weights ^ 6 =
    roleSquare weights 0 * roleSquare weights 1 * roleSquare weights 2 := by
  rw [meanSize, ← Real.rpow_natCast, ← Real.rpow_mul (mul_nonneg (mul_nonneg
    (roleSquare_nonneg _ _) (roleSquare_nonneg _ _)) (roleSquare_nonneg _ _))]
  norm_num

/-- The squared sizes are continuous. -/
lemma continuous_roleSquare (role : Fin 3) :
    Continuous fun weights : RoleWeights mode => roleSquare weights role := by
  unfold roleSquare
  fun_prop

/-- The mean size is continuous. -/
lemma continuous_meanSize : Continuous (meanSize (mode := mode)) :=
  (((continuous_roleSquare 0).mul (continuous_roleSquare 1)).mul
    (continuous_roleSquare 2)).rpow_const fun _ => Or.inr (by norm_num)

/-- **The loss is at least the loss of a unit with one place and three equal sizes.** -/
lemma meanSize_le_modeLoss (gain_nonneg : 0 ≤ gain) (decay_nonneg : 0 ≤ decay)
    (weights : RoleWeights mode) :
    1 / 2 * meanSize weights ^ 6 - gain * meanSize weights ^ 3 +
      3 / 2 * decay * meanSize weights ^ 2 ≤ modeLoss gain decay weights := by
  have hsix := meanSize_pow weights
  have hsum : (∑ place, weights (0, place) * weights (1, place) * weights (2, place)).re ≤
      meanSize weights ^ 3 := by
    refine le_of_sq_le_sq ?_ (pow_nonneg (meanSize_nonneg weights) 3)
    calc _ ≤ _ := sq_sum_product_le weights
      _ = _ := by rw [← hsix]; ring
  have hmean : 3 * meanSize weights ^ 2 ≤
      roleSquare weights 0 + roleSquare weights 1 + roleSquare weights 2 := by
    have h0 := roleSquare_nonneg weights 0
    have h1 := roleSquare_nonneg weights 1
    have h2 := roleSquare_nonneg weights 2
    refine le_of_pow_le_pow_left₀ three_ne_zero (by positivity) ?_
    calc (3 * meanSize weights ^ 2) ^ 3 = 27 * meanSize weights ^ 6 := by ring
      _ ≤ _ := by
        rw [hsix]
        nlinarith [mul_nonneg h0 (sq_nonneg (roleSquare weights 1 - roleSquare weights 2)),
          mul_nonneg h1 (sq_nonneg (roleSquare weights 0 - roleSquare weights 2)),
          mul_nonneg h2 (sq_nonneg (roleSquare weights 0 - roleSquare weights 1)),
          mul_nonneg h0 (sq_nonneg (roleSquare weights 0 - roleSquare weights 1)),
          mul_nonneg h0 (sq_nonneg (roleSquare weights 0 - roleSquare weights 2)),
          mul_nonneg h1 (sq_nonneg (roleSquare weights 0 - roleSquare weights 1)),
          mul_nonneg h1 (sq_nonneg (roleSquare weights 1 - roleSquare weights 2)),
          mul_nonneg h2 (sq_nonneg (roleSquare weights 0 - roleSquare weights 2)),
          mul_nonneg h2 (sq_nonneg (roleSquare weights 1 - roleSquare weights 2))]
  rw [modeLoss, ← hsix]
  nlinarith [mul_le_mul_of_nonneg_left hsum gain_nonneg,
    mul_le_mul_of_nonneg_left hmean decay_nonneg]

/-- The empty unit has loss zero. -/
lemma modeLoss_zero (gain decay : ℝ) : modeLoss gain decay (0 : RoleWeights mode) = 0 := by
  simp [modeLoss, roleSquare]

end Transformer.TwoBases.SelfFound
