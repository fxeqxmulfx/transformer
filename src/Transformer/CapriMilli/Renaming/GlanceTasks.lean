module

public import Transformer.CapriMilli.Renaming.GlanceSlope

/-!
# Capri-Milli v3: the reading of the head tells the tasks `m (a / b) + c` apart

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, for the network, at any
shape. The theorems are not in the source.

`GlanceSlope`: a larger gain changes the reading of the head only if `c = 1` and exactly one of `a`
and `b` is `1`. Look at the triples whose answer is the number `2`. For `a / b + c = 2` and `c = 1`
one has `a = b`, so the gain never does anything (`glance_of_answer`). For `m (a / b) + c = 2` and
`c = 1` one has `b = m a`, and for `m ≠ 1` the triples `(1, m, 1)` and `(1 / m, 1, 1)` have exactly
one of `a` and `b` equal to `1` (`exists_slope_of_multipliedAnswer`).
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open TwoBases (quotientOf)

variable {shape : Shape}

/-- The marks of a question whose answer is `2` do not let the gain do anything. -/
theorem glance_of_answer {question : Question} (two : answer question = 2) (gain : ℝ) :
    glance shape gain (questionMarks shape question) =
      glance shape 1 (questionMarks shape question) := by
  by_cases one : question.2 = 1
  · have quotient : question.1.1 = (question.1.2 : ZMod 97) := by
      let := fact97
      rw [answer, one, ← one_add_one_eq_two] at two
      exact (div_eq_one_iff_eq question.1.2.ne_zero).1 (add_right_cancel two)
    by_cases both : question.1.1 = 1
    · have alike : ∀ key, questionMarks shape question key = questionMarks shape question 2 := by
        intro key
        fin_cases key <;> simp [questionMarks, one, both, ← quotient]
      rw [glance_alike alike, glance_alike alike]
    · refine glance_quiet (fun key => ?_) gain
      fin_cases key <;>
        simp [questionMarks, one, both, ← quotient, glanceScore, squash_zero_value]
  · exact glance_quiet (fun key => by
      simp [questionMarks, one, glanceScore, squash_zero_value]) gain

/-- When `m (a / b) + c = 2` for an `m ≠ 1`, a larger gain never brings less of the mark, and it
brings more of it for the question `(1, m, 1)`. -/
theorem exists_slope_of_multipliedAnswer {multiplier : (ZMod 97)ˣ} (moved : multiplier ≠ 1)
    {question : Question} (two : multipliedAnswer multiplier question = 2) :
    ∃ slope ≥ 0, HasDerivAt (fun gain => glance shape gain (questionMarks shape question)) slope 1 ∧
      (question = ((1, multiplier), 1) → 0 < slope) := by
  let := fact97
  by_cases one : question.2 = 1
  · have product : multiplier * question.1.1 = (question.1.2 : ZMod 97) := by
      rw [multipliedAnswer, one, ← one_add_one_eq_two, quotientOf, ← mul_div_assoc] at two
      exact (div_eq_one_iff_eq question.1.2.ne_zero).1 (add_right_cancel two)
    by_cases first : question.1.1 = 1
    · have second : (question.1.2 : ZMod 97) ≠ 1 := fun same => moved (Units.ext (by
        rw [← product, first, mul_one] at same
        exact same))
      obtain ⟨slope, slope_pos, derivative⟩ := exists_hasDerivAt_glance (shape := shape)
        (marks := questionMarks shape question) (marked := 0) (other := 1) (by decide) (by decide)
          (by decide) (by simp [questionMarks, first]) (by simp [questionMarks, second])
            (by simp [questionMarks, one])
      exact ⟨slope, slope_pos.le, derivative, fun _ => slope_pos⟩
    · by_cases second : (question.1.2 : ZMod 97) = 1
      · obtain ⟨slope, slope_pos, derivative⟩ := exists_hasDerivAt_glance (shape := shape)
          (marks := questionMarks shape question) (marked := 1) (other := 0) (by decide)
            (by decide) (by decide) (by simp [questionMarks, second])
              (by simp [questionMarks, first]) (by simp [questionMarks, one])
        exact ⟨slope, slope_pos.le, derivative, fun _ => slope_pos⟩
      · refine ⟨0, le_rfl, ?_, fun same => absurd (congrArg (fun one => one.1.1) same) first⟩
        rw [funext (glance_quiet (shape := shape) (marks := questionMarks shape question)
          fun key => by fin_cases key <;>
            simp [questionMarks, one, first, second, glanceScore, squash_zero_value])]
        exact hasDerivAt_const _ _
  · refine ⟨0, le_rfl, ?_, fun same => absurd (congrArg Prod.snd same) one⟩
    rw [funext (glance_quiet (shape := shape) (marks := questionMarks shape question) fun key => by
      simp [questionMarks, one, glanceScore, squash_zero_value])]
    exact hasDerivAt_const _ _

/-! The witnesses: the triple `(1, 1, 1)` with `a / b + c = 2`, and the triple `(1, -1, 1)` with
`- (a / b) + c = 2`. -/

example (gain : ℝ) := glance_of_answer (shape := trainedShape) (question := ((1, 1), 1)) (by
  let := fact97
  simp only [answer, Units.val_one, div_one]
  decide) gain

example := exists_slope_of_multipliedAnswer (shape := trainedShape) (multiplier := -1) (by decide)
  (question := ((1, -1), 1)) (by
    let := fact97
    simp only [multipliedAnswer, quotientOf, Units.val_neg, Units.val_one]
    norm_num)

end Transformer.CapriMilli.Renaming
