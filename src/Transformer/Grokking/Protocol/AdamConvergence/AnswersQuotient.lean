module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersMemory

/-!
# The linear part of the normalized direction of AdamW

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`review/flat_spectrum.md`, items WD13 and WD17. The direction of an update is `m / (s + ε)` with
the corrected first moment `m` and the root `s` of the corrected second moment. Near a point with
the gradient `slope` in this coordinate both runs that are compared have `m ≈ slope` and
`s ≈ |slope|`. If the first moments differ by about `change` and the roots by about
`sign slope · change`, the directions differ by about `ε / (|slope| + ε)² · change`, the
derivative of `g ↦ g / (|g| + ε)` (`abs_direction_sub_linear_le`).

The root is not differentiable in the gradients where they vanish. The condition on the roots is
therefore stated as `|slope| · (s - s') ≈ slope · change`, which asks nothing at `slope = 0`: there
the difference of the roots enters the direction only multiplied by the small `m`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

/-- The inverse of a denominator `s + ε` is nearly that of `|slope| + ε`. -/
lemma abs_inv_sub_inv_le {eps root size error : ℝ} (eps_pos : 0 < eps) (root_nonneg : 0 ≤ root)
    (size_nonneg : 0 ≤ size) (near : |root - size| ≤ error) :
    |(root + eps)⁻¹ - (size + eps)⁻¹| ≤ error * eps⁻¹ ^ 2 := by
  have root_pos : 0 < root + eps := by positivity
  have size_pos : 0 < size + eps := by positivity
  have split : (root + eps)⁻¹ - (size + eps)⁻¹ =
      (size - root) * ((root + eps)⁻¹ * (size + eps)⁻¹) := by
    field_simp
    ring
  have first : (root + eps)⁻¹ ≤ eps⁻¹ := inv_anti₀ eps_pos (by linarith)
  have second : (size + eps)⁻¹ ≤ eps⁻¹ := inv_anti₀ eps_pos (by linarith)
  rw [split, abs_mul, abs_sub_comm, abs_of_pos (by positivity : 0 < (root + eps)⁻¹ * (size + eps)⁻¹),
    sq]
  exact mul_le_mul near (mul_le_mul first second (by positivity) (by positivity)) (by positivity)
    ((abs_nonneg _).trans near)

/-- `slope · c - |slope| · b` and `|slope| · c - slope · b` have the same absolute value. -/
lemma abs_slope_mul_sub (slope first second : ℝ) :
    |slope * first - |slope| * second| = |(|slope| * first - slope * second)| := by
  rcases abs_cases slope with ⟨equal, -⟩ | ⟨equal, -⟩
  · rw [equal]
  · rw [equal, ← abs_neg]
    congr 1
    ring

/-- **The linear part of the direction** (`review/flat_spectrum.md`, item WD17): if up to `error`
the first moments are `slope` and differ by `change`, and the roots are `|slope|` and differ by
`sign slope · change`, the directions differ by `ε / (|slope| + ε)² · change`, up to a constant
times `error · distance`. -/
theorem abs_direction_sub_linear_le {eps first second root other slope change error distance : ℝ}
    {linear roots mixed bound : ℝ} (eps_pos : 0 < eps) (root_nonneg : 0 ≤ root)
    (other_nonneg : 0 ≤ other) (error_nonneg : 0 ≤ error) (distance_nonneg : 0 ≤ distance)
    (linear_nonneg : 0 ≤ linear) (roots_nonneg : 0 ≤ roots) (mixed_nonneg : 0 ≤ mixed)
    (slope_le : |slope| ≤ bound) (change_le : |change| ≤ linear * distance)
    (roots_le : |root - other| ≤ roots * distance)
    (moments : |first - second - change| ≤ error * distance) (second_near : |second - slope| ≤ error)
    (root_near : |(root - |slope|)| ≤ error) (other_near : |(other - |slope|)| ≤ error)
    (aligned : |(|slope| * (root - other) - slope * change)| ≤ error * mixed * distance) :
    |first / (root + eps) - second / (other + eps) - eps / (|slope| + eps) ^ 2 * change| ≤
      (eps⁻¹ + (linear + roots + mixed) * eps⁻¹ ^ 2 + 2 * bound * linear * eps⁻¹ ^ 3) *
        (error * distance) := by
  have root_pos : 0 < root + eps := by positivity
  have other_pos : 0 < other + eps := by positivity
  have size_pos : 0 < |slope| + eps := by positivity
  have inverse_root := abs_inv_sub_inv_le eps_pos root_nonneg (abs_nonneg slope) root_near
  have inverse_other := abs_inv_sub_inv_le eps_pos other_nonneg (abs_nonneg slope) other_near
  have bound_nonneg : 0 ≤ bound := (abs_nonneg _).trans slope_le
  have split : first / (root + eps) - second / (other + eps) -
      eps / (|slope| + eps) ^ 2 * change =
      (first - second - change) * (root + eps)⁻¹ +
        change * ((root + eps)⁻¹ - (|slope| + eps)⁻¹) -
        ((second - slope) * (root - other) + (slope * (root - other) - |slope| * change)) *
          ((root + eps)⁻¹ * (other + eps)⁻¹) -
        |slope| * change * (((root + eps)⁻¹ - (|slope| + eps)⁻¹) * (other + eps)⁻¹ +
          (|slope| + eps)⁻¹ * ((other + eps)⁻¹ - (|slope| + eps)⁻¹)) := by
    rw [direction_sub_eq eps_pos root_nonneg other_nonneg]
    field_simp
    ring
  set first_inverse := (root + eps)⁻¹
  set second_inverse := (other + eps)⁻¹
  set size_inverse := (|slope| + eps)⁻¹
  have first_bound : |first_inverse| ≤ eps⁻¹ := by
    rw [abs_of_pos (inv_pos.2 root_pos)]
    exact inv_anti₀ eps_pos (by linarith)
  have second_bound : |second_inverse| ≤ eps⁻¹ := by
    rw [abs_of_pos (inv_pos.2 other_pos)]
    exact inv_anti₀ eps_pos (by linarith)
  have size_bound : |size_inverse| ≤ eps⁻¹ := by
    rw [abs_of_pos (inv_pos.2 size_pos)]
    exact inv_anti₀ eps_pos (by linarith [abs_nonneg slope])
  have inverse_nonneg : 0 ≤ eps⁻¹ := (inv_pos.2 eps_pos).le
  have piece1 : |(first - second - change) * first_inverse| ≤ error * distance * eps⁻¹ := by
    rw [abs_mul]
    exact mul_le_mul moments first_bound (abs_nonneg _) (by positivity)
  have piece2 : |change * (first_inverse - size_inverse)| ≤
      linear * distance * (error * eps⁻¹ ^ 2) := by
    rw [abs_mul]
    exact mul_le_mul change_le inverse_root (abs_nonneg _) (by positivity)
  have piece3 : |((second - slope) * (root - other) + (slope * (root - other) - |slope| * change)) *
      (first_inverse * second_inverse)| ≤
      (error * (roots * distance) + error * mixed * distance) * (eps⁻¹ * eps⁻¹) := by
    rw [abs_mul, abs_mul first_inverse]
    refine mul_le_mul ((abs_add_le _ _).trans (add_le_add ?_ ?_))
      (mul_le_mul first_bound second_bound (abs_nonneg _) inverse_nonneg) (by positivity)
      (by positivity)
    · rw [abs_mul]
      exact mul_le_mul second_near roots_le (abs_nonneg _) error_nonneg
    · rwa [abs_slope_mul_sub]
  have piece4 : |(|slope| * change * ((first_inverse - size_inverse) * second_inverse +
      size_inverse * (second_inverse - size_inverse)))| ≤
      bound * (linear * distance) * (error * eps⁻¹ ^ 2 * eps⁻¹ + eps⁻¹ * (error * eps⁻¹ ^ 2)) := by
    rw [abs_mul, abs_mul, abs_abs]
    refine mul_le_mul (mul_le_mul slope_le change_le (abs_nonneg _) bound_nonneg)
      ((abs_add_le _ _).trans (add_le_add ?_ ?_)) (abs_nonneg _) (by positivity)
    · rw [abs_mul]
      exact mul_le_mul inverse_root second_bound (abs_nonneg _) (by positivity)
    · rw [abs_mul]
      exact mul_le_mul size_bound inverse_other (abs_nonneg _) inverse_nonneg
  rw [split]
  refine (abs_sub _ _).trans ((add_le_add ((abs_sub _ _).trans (add_le_add ((abs_add_le _ _).trans
    (add_le_add piece1 piece2)) piece3)) piece4).trans (le_of_eq ?_))
  ring

/-- Two runs at the slope `0` with equal first moments and roots `1/2` and `0`. -/
example := abs_direction_sub_linear_le (eps := 1) (first := 0) (second := 0) (root := 1 / 2)
  (other := 0) (slope := 0) (change := 0) (error := 1 / 2) (distance := 1) (linear := 0)
  (roots := 1 / 2) (mixed := 0) (bound := 0) one_pos (by norm_num) le_rfl (by norm_num) zero_le_one
  le_rfl (by norm_num) le_rfl (by simp) (by simp) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
