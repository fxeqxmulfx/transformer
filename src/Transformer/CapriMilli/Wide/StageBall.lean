module

public import Transformer.CapriMilli.Wide.StageNorm

/-!
# A stage of the much wider Capri-Milli: the condition of Karush, Kuhn and Tucker with errors

Target T9b. The normalized writes of `C` channels fill the open ball of mean square below `1`. At a
resting point of a stage the gradient `slope` of the cross-entropy in the write has two properties:

* its pairing with every change of the write is small, `error` times the length of the change of
  the product (`small`), because the training rests;
* it does not point along the write by more than `excess` (`aligned`), because the resting point is
  no strict saddle.

Then no `other` write of mean square at most `1` lies far down the slope
(`dotProduct_sub_le_of_nearly_critical`): the pairing of `slope` with `write - other` is at most
`3 √C root error + 2 excess`, where `root` is the divisor of RMSNorm. With `error = excess = 0` this
is the condition of Karush, Kuhn and Tucker for a least value of a convex function on the ball, and
both errors tend to `0` with the weight decay (`StageResting`).

The proof needs no case distinction between a bounded and a growing product: where `slope` points
against the write, the error is the pairing with the change along the product itself, in which the
factor `eps / root²` of RMSNorm is the distance of the write from the sphere.
-/

@[expose] public section

open Transformer.Landscape.Neural (meanSquare rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {channel : Type*} [Fintype channel]

/-- The squared length of a real row is not negative. -/
theorem dotProduct_self_nonneg (vector : channel → ℝ) : 0 ≤ vector ⬝ᵥ vector :=
  Finset.sum_nonneg fun index _ => mul_self_nonneg (vector index)

/-- Cauchy's inequality for real rows, with roots. -/
theorem abs_dotProduct_le (left right : channel → ℝ) :
    |left ⬝ᵥ right| ≤ √(left ⬝ᵥ left) * √(right ⬝ᵥ right) := by
  rw [← Real.sqrt_mul (dotProduct_self_nonneg left)]
  refine Real.abs_le_sqrt ?_
  simpa only [dotProduct, sq] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ left right

/-- Twice a pairing lies between the sum of the squared lengths and its negative. -/
theorem abs_two_mul_dotProduct_le (left right : channel → ℝ) :
    |2 * (left ⬝ᵥ right)| ≤ left ⬝ᵥ left + right ⬝ᵥ right := by
  have sum := dotProduct_self_nonneg (left + right)
  have difference := dotProduct_self_nonneg (left - right)
  simp only [add_dotProduct, dotProduct_add, sub_dotProduct, dotProduct_sub,
    dotProduct_comm right left] at sum difference
  rw [abs_le]
  constructor <;> linarith

variable [Nonempty channel] {eps : ℝ} {vector slope other : channel → ℝ}

/-- **The condition of Karush, Kuhn and Tucker with errors.** If `slope` nearly rests under every
change of the normalized write and points along the write by at most `excess`, then no write of mean
square at most `1` lies farther down the slope than the stated error. -/
theorem dotProduct_sub_le_of_nearly_critical (eps_pos : 0 < eps) {error excess : ℝ}
    (error_nonneg : 0 ≤ error) (excess_nonneg : 0 ≤ excess)
    (small : ∀ direction : channel → ℝ, |slope ⬝ᵥ normalizedChange eps vector direction| ≤
      error * √(direction ⬝ᵥ direction))
    (aligned : slope ⬝ᵥ rmsNorm eps vector ≤ excess) (bounded : meanSquare other ≤ 1) :
    slope ⬝ᵥ (rmsNorm eps vector - other) ≤
      3 * √(Fintype.card channel) * (rootSize eps vector * error) + 2 * excess := by
  have channels : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  set count : ℝ := (Fintype.card channel : ℝ) with count_def
  have root_pos := rootSize_pos vector eps_pos
  set root := rootSize eps vector with root_def
  set write := rmsNorm eps vector with write_def
  have write_square : write ⬝ᵥ write = count * (1 - eps / root ^ 2) :=
    dotProduct_rmsNorm_self vector eps_pos
  have ratio_nonneg : 0 ≤ eps / root ^ 2 := by positivity
  have write_le : write ⬝ᵥ write ≤ count := by rw [write_square]; nlinarith
  have other_le : other ⬝ᵥ other ≤ count := by
    rwa [meanSquare_eq_dotProduct, div_le_one channels] at bounded
  have cross := abs_le.1 (abs_two_mul_dotProduct_le write other)
  have distance : √((write - other) ⬝ᵥ (write - other)) ≤ 2 * √count := by
    refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
    rw [mul_pow, Real.sq_sqrt channels.le]
    simp only [sub_dotProduct, dotProduct_sub, dotProduct_comm other write]
    linarith [cross.1]
  have first : root * (slope ⬝ᵥ normalizedChange eps vector (write - other)) ≤
      2 * √count * (root * error) := by
    calc _ ≤ root * (error * (2 * √count)) := by
          gcongr
          exact (le_abs_self _).trans ((small _).trans (by gcongr))
      _ = _ := by ring
  have along : |eps / root ^ 2 * (slope ⬝ᵥ write)| ≤ √count * (root * error) := by
    rw [← dotProduct_normalizedChange_self vector slope eps_pos]
    refine (small vector).trans ?_
    have length : √(vector ⬝ᵥ vector) ≤ √count * root := by
      refine (Real.sqrt_le_sqrt (dotProduct_self_le vector eps_pos)).trans_eq ?_
      rw [Real.sqrt_mul channels.le, Real.sqrt_sq root_pos.le]
    calc _ ≤ error * (√count * root) := by gcongr
      _ = _ := by ring
  have second : slope ⬝ᵥ write * (write ⬝ᵥ (write - other)) / count ≤
      √count * (root * error) + 2 * excess := by
    rw [dotProduct_sub]
    have error_term : 0 ≤ √count * (root * error) := by positivity
    rcases le_total (slope ⬝ᵥ write) 0 with against | along_write
    · have gap : -(count * (eps / root ^ 2)) ≤ write ⬝ᵥ write - write ⬝ᵥ other := by
        nlinarith [cross.2]
      calc _ ≤ slope ⬝ᵥ write * -(count * (eps / root ^ 2)) / count := by
            gcongr ?_ / _
            exact mul_le_mul_of_nonpos_left gap against
        _ = -(eps / root ^ 2 * (slope ⬝ᵥ write)) := by field_simp
        _ ≤ _ := by linarith [neg_abs_le (eps / root ^ 2 * (slope ⬝ᵥ write))]
    · have gap : write ⬝ᵥ write - write ⬝ᵥ other ≤ 2 * count := by linarith [cross.1]
      calc _ ≤ slope ⬝ᵥ write * (2 * count) / count := by gcongr
        _ = 2 * (slope ⬝ᵥ write) := by field_simp
        _ ≤ _ := by linarith
  rw [dotProduct_eq_normalizedChange vector (write - other) slope eps_pos]
  linarith

/-- The witness: at the slope `0` both errors are `0`, for any product and any other write of mean
square at most `1`. -/
example := dotProduct_sub_le_of_nearly_critical (eps := 1e-5) (vector := ![1, -1]) (slope := 0)
  (other := ![1, 1]) (by norm_num) le_rfl le_rfl (by simp) (by simp)
  (by simp [meanSquare])

end Transformer.CapriMilli.Wide
