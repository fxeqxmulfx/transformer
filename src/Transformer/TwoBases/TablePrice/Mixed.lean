module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity

/-!
# Mixing characters does not pay

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; the arithmetic of
`Certificate.lean`. The three functions of a unit are cut into the part along one character, of the
sizes `leftAlong`, `rightAlong`, `outAlong`, and the rest, of the sizes `leftRest`, `rightRest`,
`outRest`. `second` bounds what `out` has of any other character.

* `mixed_le_one`: for functions of size `1` a unit gets at most `1` out of the pairs, when the extra
  weights of the pairs give it at most a fifth of its sizes and nothing where two of the three
  functions are along the character. Whatever is not along the character is lost.
* `mixed_le`: the same for functions of any size, with the case of equality.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

/-- **Functions of size `1` get at most `1`**, and less by a two hundredth of the squares of what is
not along the character. -/
lemma mixed_le_one {leftAlong leftRest rightAlong rightRest outAlong outRest second : ℝ}
    (outAlong_nonneg : 0 ≤ outAlong) (second_nonneg : 0 ≤ second)
    (left_one : leftAlong ^ 2 + leftRest ^ 2 = 1) (right_one : rightAlong ^ 2 + rightRest ^ 2 = 1)
    (out_one : outAlong ^ 2 + outRest ^ 2 = 1) (second_le : second ≤ outAlong)
    (second_sq_le : second ^ 2 ≤ outRest ^ 2) :
    leftAlong * rightAlong * outAlong + second * (leftRest * rightRest) + 1 / 5 *
        (leftRest * rightRest + leftAlong * rightRest * outRest +
          leftRest * rightAlong * outRest) +
      1 / 200 * (leftRest ^ 2 + rightRest ^ 2 + (outRest * leftAlong) ^ 2 +
        (outRest * rightAlong) ^ 2) ≤ 1 := by
  have second_small : second ≤ 7072 / 10000 := by nlinarith
  have out_le : outAlong ≤ 1 := by nlinarith [sq_nonneg outRest]
  have out_gap : outRest ^ 2 / 2 ≤ 1 - outAlong := by nlinarith
  have edge : ∀ along rest : ℝ, 0 ≤ 1 / 2 * along ^ 2 - 2 / 5 * (along * rest) +
      928 / 10000 * rest ^ 2 - 1 / 100 * (along ^ 2 + rest ^ 2) := fun along rest => by
    nlinarith [sq_nonneg (along - 20 / 49 * rest), sq_nonneg rest]
  have left_edge := edge (outRest * leftAlong) rightRest
  have right_edge := edge (outRest * rightAlong) leftRest
  have left_gap := mul_le_mul_of_nonneg_right out_gap (sq_nonneg leftAlong)
  have right_gap := mul_le_mul_of_nonneg_right out_gap (sq_nonneg rightAlong)
  have along_mean := mul_nonneg outAlong_nonneg (sq_nonneg (leftAlong - rightAlong))
  have rest_mean := mul_nonneg (add_nonneg second_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 5))
    (sq_nonneg (leftRest - rightRest))
  have left_slack := mul_nonneg (sub_nonneg.mpr second_small) (sq_nonneg leftRest)
  have right_slack := mul_nonneg (sub_nonneg.mpr second_small) (sq_nonneg rightRest)
  linarith

example := mixed_le_one (leftAlong := 1) (leftRest := 0) (rightAlong := 1) (rightRest := 0)
  (outAlong := 1) (outRest := 0) (second := 0) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num)

/-- **A unit gets at most the product of its sizes**, and only one along the character gets it. -/
theorem mixed_le
    {leftAlong leftRest rightAlong rightRest outAlong outRest second left right out : ℝ}
    (outAlong_nonneg : 0 ≤ outAlong) (second_nonneg : 0 ≤ second)
    (left_pos : 0 < left) (right_pos : 0 < right) (out_pos : 0 < out)
    (left_sq : leftAlong ^ 2 + leftRest ^ 2 = left ^ 2)
    (right_sq : rightAlong ^ 2 + rightRest ^ 2 = right ^ 2)
    (out_sq : outAlong ^ 2 + outRest ^ 2 = out ^ 2) (second_le : second ≤ outAlong)
    (second_sq_le : second ^ 2 ≤ outRest ^ 2) :
    leftAlong * rightAlong * outAlong + second * (leftRest * rightRest) + 1 / 5 *
        (leftRest * rightRest * out + leftAlong * rightRest * outRest +
          leftRest * rightAlong * outRest) ≤ left * right * out ∧
    (left * right * out ≤ leftAlong * rightAlong * outAlong + second * (leftRest * rightRest) +
        1 / 5 * (leftRest * rightRest * out + leftAlong * rightRest * outRest +
          leftRest * rightAlong * outRest) → leftRest = 0 ∧ rightRest = 0 ∧ outRest = 0) := by
  have h := mixed_le_one (leftAlong := leftAlong / left) (leftRest := leftRest / left)
    (rightAlong := rightAlong / right) (rightRest := rightRest / right)
    (outAlong := outAlong / out) (outRest := outRest / out) (second := second / out)
    (by positivity) (by positivity)
    (by rw [div_pow, div_pow, ← add_div, left_sq, div_self (by positivity)])
    (by rw [div_pow, div_pow, ← add_div, right_sq, div_self (by positivity)])
    (by rw [div_pow, div_pow, ← add_div, out_sq, div_self (by positivity)])
    (by gcongr) (by rw [div_pow, div_pow]; gcongr)
  set lost := (leftRest / left) ^ 2 + (rightRest / right) ^ 2 +
    (outRest / out * (leftAlong / left)) ^ 2 + (outRest / out * (rightAlong / right)) ^ 2
    with lost_def
  have scaled : leftAlong * rightAlong * outAlong + second * (leftRest * rightRest) + 1 / 5 *
      (leftRest * rightRest * out + leftAlong * rightRest * outRest +
        leftRest * rightAlong * outRest) = left * right * out *
      (leftAlong / left * (rightAlong / right) * (outAlong / out) +
        second / out * (leftRest / left * (rightRest / right)) + 1 / 5 *
          (leftRest / left * (rightRest / right) +
            leftAlong / left * (rightRest / right) * (outRest / out) +
            leftRest / left * (rightAlong / right) * (outRest / out))) := by
    field_simp
  have product_pos : 0 < left * right * out := by positivity
  have lost_nonneg : 0 ≤ lost := by positivity
  rw [scaled]
  refine ⟨mul_le_of_le_one_right product_pos.le (by linarith), fun attained => ?_⟩
  have one_le := le_of_mul_le_mul_left ((mul_one _).trans_le attained) product_pos
  have none : lost = 0 := by linarith
  have first : (leftRest / left) ^ 2 = 0 := by
    refine le_antisymm ?_ (sq_nonneg _)
    rw [← none, lost_def]
    linarith [sq_nonneg (rightRest / right), sq_nonneg (outRest / out * (leftAlong / left)),
      sq_nonneg (outRest / out * (rightAlong / right))]
  have second : (rightRest / right) ^ 2 = 0 := by
    refine le_antisymm ?_ (sq_nonneg _)
    rw [← none, lost_def]
    linarith [sq_nonneg (leftRest / left), sq_nonneg (outRest / out * (leftAlong / left)),
      sq_nonneg (outRest / out * (rightAlong / right))]
  have third : (outRest / out * (leftAlong / left)) ^ 2 = 0 := by
    refine le_antisymm ?_ (sq_nonneg _)
    rw [← none, lost_def]
    linarith [sq_nonneg (leftRest / left), sq_nonneg (rightRest / right),
      sq_nonneg (outRest / out * (rightAlong / right))]
  have left_zero : leftRest = 0 := by
    simpa [left_pos.ne'] using first
  have right_zero : rightRest = 0 := by
    simpa [right_pos.ne'] using second
  have along_ne : leftAlong ≠ 0 := fun zero => by
    rw [zero, left_zero] at left_sq
    nlinarith [sq_pos_of_pos left_pos]
  refine ⟨left_zero, right_zero, ?_⟩
  simpa [out_pos.ne', left_pos.ne', along_ne] using third

example := mixed_le (leftAlong := 2) (leftRest := 0) (rightAlong := 3) (rightRest := 0)
  (outAlong := 5) (outRest := 0) (second := 0) (left := 2) (right := 3) (out := 5) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num)

end Transformer.TwoBases.TablePrice
