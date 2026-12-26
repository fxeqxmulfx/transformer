module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Wave

/-!
# Two real units have an orientation, and right answers need the same one for every summand

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`. The model is that of
`Wave` at the width `2`. The statements are not there.

At the width `2` the two rows of a summand are a square matrix, and `turnOf` is its determinant. The
outputs of two pairs at one summand span the area of their codes times this number (`cross_output`).
Right answers to two pairs whose quotients follow each other span a positive area
(`cross_pos_of_answers`). So if two summands have determinants of different signs, they cannot both be
right on the same two pairs (`exists_wrong_of_turns`): one of the four questions is answered wrongly,
whatever the codes are.

Nothing of this kind is left at the width `3`, where the two rows of a summand can be turned over in
the third dimension.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix

attribute [local instance] fact97

/-- The determinant of the two rows of a summand at the width `2`. -/
def turnOf (weights : RealPlace (ZMod 97) Pair (Fin 2) → ℝ) (summand : ZMod 97) : ℝ :=
  weights (.inl ((summand, 0), false)) * weights (.inl ((summand, 1), true)) -
    weights (.inl ((summand, 1), false)) * weights (.inl ((summand, 0), true))

/-- The area that the outputs of two pairs span is that of their codes times the determinant of the
summand. -/
lemma cross_output (weights : RealPlace (ZMod 97) Pair (Fin 2) → ℝ) (first second : Pair)
    (summand : ZMod 97) :
    (realOutput weights first summand).re * (realOutput weights second summand).im -
        (realOutput weights first summand).im * (realOutput weights second summand).re =
      turnOf weights summand * (weights (.inr (first, 0)) * weights (.inr (second, 1)) -
        weights (.inr (first, 1)) * weights (.inr (second, 0))) := by
  simp only [realOutput, of_apply, Fin.sum_univ_two, turnOf]
  ring

/-- One step of the wave: its real part is nearly `1`, its imaginary part is positive, and its
length is `1`. -/
lemma step_bounds : 399 / 400 ≤ (ZMod.stdAddChar (1 : ZMod 97) : ℂ).re ∧
    0 < (ZMod.stdAddChar (1 : ZMod 97) : ℂ).im ∧
      (ZMod.stdAddChar (1 : ZMod 97) : ℂ).re ^ 2 + (ZMod.stdAddChar (1 : ZMod 97) : ℂ).im ^ 2 = 1 := by
  have small := Real.pi_lt_d2
  have positive := Real.pi_pos
  rw [stdAddChar_eq_exp, Complex.exp_ofReal_mul_I_re, Complex.exp_ofReal_mul_I_im, ZMod.val_one]
  push_cast
  refine ⟨?_, Real.sin_pos_of_pos_of_lt_pi (by positivity) ?_, Real.cos_sq_add_sin_sq _⟩
  · have := Real.one_sub_sq_div_two_le_cos (x := 2 * Real.pi * 1 / 97)
    nlinarith
  · rw [div_lt_iff₀ (by norm_num)]
    linarith

/-- The scores of the right residue and of its two neighbours, in the coordinates of the output that
are turned by the right wave. -/
lemma sector_of_answers {output : Matrix Pair (ZMod 97) ℂ} {question : Question}
    (right : Answers output question) {turned : ℂ}
    (turned_eq : output question.1 question.2 = ZMod.stdAddChar (answer question) * turned) :
    0 < turned.re * (1 - (ZMod.stdAddChar (1 : ZMod 97) : ℂ).re) -
        turned.im * (ZMod.stdAddChar (1 : ZMod 97) : ℂ).im ∧
      0 < turned.re * (1 - (ZMod.stdAddChar (1 : ZMod 97) : ℂ).re) +
        turned.im * (ZMod.stdAddChar (1 : ZMod 97) : ℂ).im := by
  have value (shift : ZMod 97) : score (output question.1 question.2) (answer question + shift) =
      (star (ZMod.stdAddChar shift : ℂ) * turned).re := by
    have unit : star (ZMod.stdAddChar (answer question) : ℂ) * ZMod.stdAddChar (answer question) =
        1 := by
      rw [Complex.star_def, Complex.conj_mul', AddChar.norm_apply]
      simp
    rw [score, turned_eq, AddChar.map_add_eq_mul, star_mul']
    linear_combination (norm := skip) congrArg Complex.re
      (congrArg (fun factor => star (ZMod.stdAddChar shift : ℂ) * turned * factor) unit)
    simp only [mul_one]
    ring_nf
  have one_ne : (1 : ZMod 97) ≠ 0 := by decide
  have after := right (answer question + 1) (by simp [one_ne])
  have before := right (answer question + -1) (by simp)
  have own := value 0
  rw [add_zero] at own
  rw [value, own] at after before
  rw [AddChar.map_neg_eq_conj] at before
  simp only [AddChar.map_zero_eq_one, star_one, one_mul, Complex.star_def, Complex.mul_re,
    Complex.conj_re, Complex.conj_im, neg_neg] at after before
  constructor <;> linarith

/-- **Right answers to two neighbouring residues span a positive area.** -/
theorem cross_pos_of_answers {output : Matrix Pair (ZMod 97) ℂ} {first second : Question}
    (next : answer second = answer first + 1) (firstRight : Answers output first)
    (secondRight : Answers output second) :
    0 < (output first.1 first.2).re * (output second.1 second.2).im -
      (output first.1 first.2).im * (output second.1 second.2).re := by
  have turned (question : Question) : ∃ turned : ℂ,
      output question.1 question.2 = ZMod.stdAddChar (answer question) * turned :=
    ⟨output question.1 question.2 / ZMod.stdAddChar (answer question),
      (mul_div_cancel₀ _ (by rw [← norm_pos_iff, AddChar.norm_apply]; exact one_pos)).symm⟩
  obtain ⟨start, start_eq⟩ := turned first
  obtain ⟨later, later_eq⟩ := turned second
  obtain ⟨startBelow, startAbove⟩ := sector_of_answers firstRight start_eq
  obtain ⟨laterBelow, laterAbove⟩ := sector_of_answers secondRight later_eq
  obtain ⟨large, up, unit⟩ := step_bounds
  have length : (ZMod.stdAddChar (answer first) : ℂ).re ^ 2 +
      (ZMod.stdAddChar (answer first) : ℂ).im ^ 2 = 1 := by
    have := Complex.sq_norm (ZMod.stdAddChar (answer first) : ℂ)
    rw [AddChar.norm_apply, Complex.normSq_apply] at this
    linarith
  rw [start_eq, later_eq, next, AddChar.map_add_eq_mul]
  set step := (ZMod.stdAddChar (1 : ZMod 97) : ℂ)
  set low := start.re * (1 - step.re) - start.im * step.im with low_def
  set high := later.re * (1 - step.re) + later.im * step.im with high_def
  have start_pos : 0 < start.re := by nlinarith
  have low_le : low ≤ start.re := by nlinarith
  have scaled : step.im * (start.re * (step * later).im - start.im * (step * later).re) =
      high * start.re + low * later.re - low * high := by
    rw [low_def, high_def]
    simp only [Complex.mul_re, Complex.mul_im]
    linear_combination start.re * later.re * unit
  have area : 0 < start.re * (step * later).im - start.im * (step * later).re := by
    have later_pos : 0 < later.re := by nlinarith
    refine pos_of_mul_pos_right ?_ up.le
    rw [scaled]
    nlinarith [mul_pos startBelow later_pos, mul_le_mul_of_nonneg_right low_le laterAbove.le]
  refine lt_of_lt_of_eq area ?_
  rw [mul_assoc]
  simp only [Complex.mul_re (ZMod.stdAddChar (answer first) : ℂ),
    Complex.mul_im (ZMod.stdAddChar (answer first) : ℂ)]
  linear_combination (-(start.re * (step * later).im - start.im * (step * later).re)) * length

/-- **Two summands with determinants of different signs are not both right on two pairs whose
quotients follow each other.** The width is `2`. -/
theorem exists_wrong_of_turns {weights : RealPlace (ZMod 97) Pair (Fin 2) → ℝ}
    {summand other : ZMod 97} (negative : turnOf weights summand < 0)
    (positive : 0 < turnOf weights other) {first second : Pair}
    (next : second.1 / (second.2 : ZMod 97) = first.1 / (first.2 : ZMod 97) + 1) :
    ∃ question ∈ ({(first, summand), (second, summand), (first, other), (second, other)} :
      Set Question), ¬ Answers (realOutput weights) question := by
  by_contra! right
  have follows (column : ZMod 97) : answer (second, column) = answer (first, column) + 1 := by
    simp only [answer, next]
    ring
  have reversed := cross_pos_of_answers (follows summand) (right _ (by simp)) (right _ (by simp))
  have straight := cross_pos_of_answers (follows other) (right _ (by simp)) (right _ (by simp))
  rw [cross_output] at reversed straight
  have area : 0 < weights (.inr (first, 0)) * weights (.inr (second, 1)) -
      weights (.inr (first, 1)) * weights (.inr (second, 0)) := pos_of_mul_pos_right straight positive.le
  exact absurd (mul_neg_of_neg_of_pos negative area) reversed.not_gt

/-- The table itself answers everything, so neighbouring answers span a positive area in it. -/
example := cross_pos_of_answers (first := ((0, 1), 0)) (second := ((1, 1), 0)) (by simp [answer])
  (answers_answerKernel _) (answers_answerKernel _)

/-- The summand `0` has the rows `(1, 0)` and `(0, -1)`, and all others `(1, 0)` and `(0, 1)`. -/
example := exists_wrong_of_turns (summand := 0) (other := 1) (first := (0, 1)) (second := (1, 1))
  (weights := Sum.elim (fun place => if place.1.2 = 0 then (if place.2 then 0 else 1) else
    if place.2 then (if place.1.1 = 0 then -1 else 1) else 0) fun _ => 0)
  (by simp [turnOf]) (by simp [turnOf]) (by simp)

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
