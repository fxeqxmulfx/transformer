module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

/-!
# Weights that answer: heads together separate three positions

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, the softmax of the attention at the last of
three positions. The gains of the heads are fixed at `1`, so the scores are bounded and no head
looks at one position alone. Heads together separate the positions exactly, not in a limit.

A head's gaze is the place at which its scores `S cos(gaze - t)` are largest, or `none` for a head
that weighs all positions alike. Heads with no gaze, the gaze `1` and the gaze `2` give the value at
position `0` minus the value at position `1` (`exists_difference_mix`). Heads with no gaze and the
gaze `1/2`, which cannot tell the positions `0` and `1` apart, give the value at position `2`
(`exists_last_mix`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

/-- The score of a position for a head with a gaze. -/
noncomputable def gazeScore (sharp : ℝ) : Option ℝ → Fin 3 → ℝ
  | none, _ => 0
  | some gaze, position => sharp * Real.cos (gaze - (position : ℕ))

/-- The softmax of the scores. -/
noncomputable def gazeWeight (sharp : ℝ) (gaze : Option ℝ) (position : Fin 3) : ℝ :=
  Real.exp (gazeScore sharp gaze position) / ∑ other, Real.exp (gazeScore sharp gaze other)

/-- The three heads that read a difference. -/
noncomputable def differenceGaze : Fin 3 → Option ℝ := ![none, some 1, some 2]

/-- The two heads that read the last position. -/
noncomputable def lastGaze : Fin 2 → Option ℝ := ![none, some (1 / 2)]

/-- An average over three positions, written out. -/
private theorem sum_gazeWeight {sharp : ℝ} {gaze : Option ℝ} {scores : Fin 3 → ℝ}
    (exp_eq : ∀ position, Real.exp (gazeScore sharp gaze position) = scores position)
    (value : Fin 3 → ℝ) : ∑ position, gazeWeight sharp gaze position * value position =
      (scores 0 * value 0 + scores 1 * value 1 + scores 2 * value 2) /
        (scores 0 + scores 1 + scores 2) := by
  simp only [gazeWeight, exp_eq, Fin.sum_univ_three]
  ring

private theorem none_eq (sharp : ℝ) (position : Fin 3) :
    Real.exp (gazeScore sharp none position) = (fun _ => 1) position := Real.exp_zero

/-- **Three heads read a difference exactly.** -/
theorem exists_difference_mix {sharp : ℝ} (sharp_pos : 0 < sharp) : ∃ mix : Fin 3 → ℝ,
    ∀ value : Fin 3 → ℝ, ∑ look, mix look * ∑ position,
      gazeWeight sharp (differenceGaze look) position * value position = value 0 - value 1 := by
  have cos_one : Real.cos 1 < 1 := by
    simpa using Real.cos_lt_cos_of_nonneg_of_le_pi le_rfl (by linarith [Real.two_le_pi]) one_pos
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
  have one_eq (position : Fin 3) : Real.exp (gazeScore sharp (some 1) position) =
      ![side, top, side] position := by
    fin_cases position <;> simp [gazeScore, side, top, negated]
  have two_eq (position : Fin 3) : Real.exp (gazeScore sharp (some 2) position) =
      ![far, side, top] position := by
    fin_cases position <;> norm_num [gazeScore, side, far, top]
  rw [Fin.sum_univ_three]
  simp only [differenceGaze, Matrix.cons_val,
    sum_gazeWeight (none_eq sharp), sum_gazeWeight one_eq, sum_gazeWeight two_eq]
  linear_combination value 0 * first_row + value 1 * second_row

/-- **Two heads read the last position exactly.** -/
theorem exists_last_mix {sharp : ℝ} (sharp_pos : 0 < sharp) : ∃ mix : Fin 2 → ℝ,
    ∀ value : Fin 3 → ℝ, ∑ look, mix look * ∑ position,
      gazeWeight sharp (lastGaze look) position * value position = value 2 := by
  have turned : Real.cos (3 / 2) < Real.cos (1 / 2) :=
    Real.cos_lt_cos_of_nonneg_of_le_pi (by norm_num) (by linarith [Real.two_le_pi]) (by norm_num)
  have negated : Real.cos (1 / 2 - 1) = Real.cos (1 / 2) := by rw [← Real.cos_neg]; norm_num
  have opposite : Real.cos (1 / 2 - 2) = Real.cos (3 / 2) := by rw [← Real.cos_neg]; norm_num
  set near := Real.exp (sharp * Real.cos (1 / 2))
  set far := Real.exp (sharp * Real.cos (3 / 2))
  have far_lt : far < near := Real.exp_lt_exp.2 (mul_lt_mul_of_pos_left turned sharp_pos)
  have total : 0 < near + near + far := by positivity
  set factor := (far / (near + near + far) - near / (near + near + far))⁻¹
  have row : factor * (far / (near + near + far) - near / (near + near + far)) = 1 :=
    inv_mul_cancel₀ (sub_neg.2 (div_lt_div_of_pos_right far_lt total)).ne
  refine ⟨![-3 * (factor * (near / (near + near + far))), factor], fun value => ?_⟩
  have half_eq (position : Fin 3) : Real.exp (gazeScore sharp (some (1 / 2)) position) =
      ![near, near, far] position := by
    fin_cases position
    · simp [gazeScore, near]
    · simp only [gazeScore, near]
      simpa using congrArg (fun cosine => sharp * cosine) negated
    · simp only [gazeScore, far]
      simpa using congrArg (fun cosine => sharp * cosine) opposite
  simp only [Fin.sum_univ_two, lastGaze, Matrix.cons_val, sum_gazeWeight (none_eq sharp),
    sum_gazeWeight half_eq]
  linear_combination value 2 * row

/-! The witnesses. -/

example := exists_difference_mix (sharp := 1) one_pos

example := exists_last_mix (sharp := 1) one_pos

end Transformer.CapriMilli.V3
