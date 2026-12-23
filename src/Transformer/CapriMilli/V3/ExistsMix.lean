module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

/-!
# Weights that answer: three heads separate three positions

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, the softmax of the attention at the last of
three positions. The gains of the heads are fixed at `1`, so the scores are bounded and no head
looks at one position alone. Three heads together separate the positions exactly, not in a limit:
one that looks nowhere, one at position `1` and one at position `2` have linearly independent
weights (`exists_mix`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

/-- The scores of the head `look` at position `2`: head `0` looks nowhere, head `1` and head `2` at
the position of their number. -/
noncomputable def lookScore (sharp : ℝ) (look earlier : Fin 3) : ℝ :=
  if look = 0 then 0 else sharp * Real.cos ((look : ℕ) - (earlier : ℕ))

/-- **Three heads separate three positions exactly**: some mixture of the three averages is the
value at position `0` minus the value at position `1`, for all values. -/
theorem exists_mix {sharp : ℝ} (sharp_pos : 0 < sharp) : ∃ mix : Fin 3 → ℝ,
    ∀ value : Fin 3 → ℝ, ∑ look, mix look * ∑ earlier, Real.exp (lookScore sharp look earlier) /
      (∑ other, Real.exp (lookScore sharp look other)) * value earlier = value 0 - value 1 := by
  have cos_one : Real.cos 1 < 1 := by
    simpa using Real.cos_lt_cos_of_nonneg_of_le_pi le_rfl
      (by linarith [Real.two_le_pi]) one_pos
  have cos_two : Real.cos 2 < 1 := by
    simpa using Real.cos_lt_cos_of_nonneg_of_le_pi le_rfl Real.two_le_pi two_pos
  have negated : Real.cos (1 - 2) = Real.cos 1 := by rw [← Real.cos_neg]; norm_num
  set side := Real.exp (sharp * Real.cos 1)
  set far := Real.exp (sharp * Real.cos 2)
  set top := Real.exp sharp
  have side_lt : side < top := Real.exp_lt_exp.2 (mul_lt_of_lt_one_right sharp_pos cos_one)
  have far_lt : far < top := Real.exp_lt_exp.2 (mul_lt_of_lt_one_right sharp_pos cos_two)
  have total_one : 0 < side + top + side := by positivity
  have total_two : 0 < far + side + top := by positivity
  set last := (far / (far + side + top) - top / (far + side + top))⁻¹
  set middle := (-1 - last * (side / (far + side + top) - top / (far + side + top))) *
    (top / (side + top + side) - side / (side + top + side))⁻¹
  have first_row : last * (far / (far + side + top) - top / (far + side + top)) = 1 :=
    inv_mul_cancel₀ (sub_neg.2 (div_lt_div_of_pos_right far_lt total_two)).ne
  have second_row : middle * (top / (side + top + side) - side / (side + top + side)) =
      -1 - last * (side / (far + side + top) - top / (far + side + top)) :=
    inv_mul_cancel_right₀ (sub_pos.2 (div_lt_div_of_pos_right side_lt total_one)).ne' _
  refine ⟨![-3 * (middle * (side / (side + top + side)) + last * (top / (far + side + top))),
    middle, last], fun value => ?_⟩
  have zero_look (earlier : Fin 3) : Real.exp (lookScore sharp 0 earlier) = 1 := by
    simp [lookScore]
  have one_look : (fun earlier => Real.exp (lookScore sharp 1 earlier)) = ![side, top, side] := by
    funext earlier
    fin_cases earlier <;> simp [lookScore, side, top, negated]
  have two_look : (fun earlier => Real.exp (lookScore sharp 2 earlier)) = ![far, side, top] := by
    funext earlier
    fin_cases earlier <;> norm_num [lookScore, side, far, top]
  have one_at := congrFun one_look
  have two_at := congrFun two_look
  simp only [Fin.sum_univ_three, zero_look, one_at, two_at, Matrix.cons_val]
  linear_combination value 0 * first_row + value 1 * second_row

example := exists_mix (sharp := 1) one_pos

end Transformer.CapriMilli.V3
