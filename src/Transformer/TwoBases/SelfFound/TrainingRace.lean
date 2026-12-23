module

public import Mathlib.NumberTheory.Real.GoldenRatio
public import Transformer.TwoBases.SelfFound.TrainingRound

/-!
# The race between two characters

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
recurrence `growth` of `TrainingRound`.

Let `first` be the ratio of the components of two characters in the function of the first input,
and `second` the ratio of their amounts in the function of the second input. One round turns them
into `first · second ^ 2` and `second ^ 3 · first ^ 2`. In logarithms this is the matrix with rows
`(1, 2)` and `(2, 3)`. Its left eigenvectors are `(1, φ)` and `(1, ψ)`, with the golden ratio `φ`
and its conjugate `ψ`, and the eigenvalues `1 + 2 φ = 4.23…` and `1 + 2 ψ = -0.23…`. So
`first · second ^ φ` decides the race: when it is less than `1`, both ratios go to `0`
(`race_tendsto_zero`), and faster than every geometric sequence.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter Topology Real

/-- A solution of the recurrence in logarithms, along an eigenvector `(1, root)`. -/
private lemma eigen_iterate {first second : ℕ → ℝ} {root : ℝ} (square : root ^ 2 = root + 1)
    (firstStep : ∀ t, first (t + 1) = first t + 2 * second t)
    (secondStep : ∀ t, second (t + 1) = 2 * first t + 3 * second t) (t : ℕ) :
    first t + root * second t = (1 + 2 * root) ^ t * (first 0 + root * second 0) := by
  induction t with
  | zero => simp
  | succ t ih =>
    rw [firstStep, secondStep, pow_succ, mul_right_comm, ← ih]
    linear_combination (-2 * second t) * square

private lemma tendsto_log_atBot {first second : ℕ → ℝ}
    (firstStep : ∀ t, first (t + 1) = first t + 2 * second t)
    (secondStep : ∀ t, second (t + 1) = 2 * first t + 3 * second t)
    (behind : first 0 + goldenRatio * second 0 < 0) :
    Tendsto first atTop atBot ∧ Tendsto second atTop atBot := by
  have large := eigen_iterate goldenRatio_sq firstStep secondStep
  have small := eigen_iterate goldenConj_sq firstStep secondStep
  have large_tendsto : Tendsto (fun t => (1 + 2 * goldenRatio) ^ t *
      (first 0 + goldenRatio * second 0)) atTop atBot :=
    (tendsto_pow_atTop_atTop_of_one_lt (by linarith [goldenRatio_pos])).atTop_mul_const_of_neg
      behind
  have small_tendsto : Tendsto (fun t => (1 + 2 * goldenConj) ^ t *
      (first 0 + goldenConj * second 0)) atTop (𝓝 0) := by
    have h := tendsto_pow_atTop_nhds_zero_of_abs_lt_one (r := 1 + 2 * goldenConj)
      (abs_lt.mpr ⟨by linarith [neg_one_lt_goldenConj], by linarith [goldenConj_neg]⟩)
    simpa using h.mul_const (first 0 + goldenConj * second 0)
  have gap : 0 < goldenRatio - goldenConj := by linarith [goldenRatio_pos, goldenConj_neg]
  constructor
  · have h := ((small_tendsto.const_mul goldenRatio).add_atBot
      (large_tendsto.const_mul_atBot (neg_pos.mpr goldenConj_neg))).atBot_div_const gap
    refine h.congr fun t => ?_
    rw [← large, ← small]
    field_simp
    ring
  · have h := (small_tendsto.neg.add_atBot large_tendsto).atBot_div_const gap
    refine h.congr fun t => ?_
    rw [← large, ← small]
    field_simp
    ring

/-- **The golden ratio decides the race.** When `first · second ^ φ` is less than `1` at the start,
both ratios go to `0`. -/
theorem race_tendsto_zero {first second : ℕ → ℝ} (first_nonneg : 0 ≤ first 0)
    (second_nonneg : 0 ≤ second 0) (firstStep : ∀ t, first (t + 1) = first t * second t ^ 2)
    (secondStep : ∀ t, second (t + 1) = second t ^ 3 * first t ^ 2)
    (behind : first 0 * second 0 ^ goldenRatio < 1) :
    Tendsto first atTop (𝓝 0) ∧ Tendsto second atTop (𝓝 0) := by
  by_cases zero : first 0 = 0 ∨ second 0 = 0
  · have h (t : ℕ) : first (t + 1) = 0 ∧ second (t + 1) = 0 := by
      induction t with
      | zero => rw [firstStep, secondStep]; rcases zero with h | h <;> simp [h]
      | succ t ih => exact ⟨by rw [firstStep, ih.1, zero_mul], by simp [secondStep, ih.1]⟩
    exact ⟨(tendsto_add_atTop_iff_nat 1).mp (by simp [h]),
      (tendsto_add_atTop_iff_nat 1).mp (by simp [h])⟩
  · rw [not_or] at zero
    have pos (t : ℕ) : 0 < first t ∧ 0 < second t := by
      induction t with
      | zero => exact ⟨first_nonneg.lt_of_ne' zero.1, second_nonneg.lt_of_ne' zero.2⟩
      | succ t ih =>
        have := ih.1
        have := ih.2
        rw [firstStep, secondStep]
        constructor <;> positivity
    have logs := tendsto_log_atBot (first := fun t => log (first t))
      (second := fun t => log (second t))
      (fun t => by
        rw [firstStep, log_mul (pos t).1.ne' (pow_pos (pos t).2 _).ne', log_pow]
        norm_num)
      (fun t => by
        rw [secondStep, log_mul (pow_pos (pos t).2 _).ne' (pow_pos (pos t).1 _).ne', log_pow,
          log_pow]
        push_cast
        ring)
      (by
        have h := log_neg (mul_pos (pos 0).1 (rpow_pos_of_pos (pos 0).2 goldenRatio)) behind
        rwa [log_mul (pos 0).1.ne' (rpow_pos_of_pos (pos 0).2 _).ne', log_rpow (pos 0).2] at h)
    exact ⟨(tendsto_exp_atBot.comp logs.1).congr fun t => exp_log (pos t).1,
      (tendsto_exp_atBot.comp logs.2).congr fun t => exp_log (pos t).2⟩

/-- Halves at the start: `1/2 · (1/2) ^ φ < 1`. -/
example : ∃ first second : ℕ → ℝ, first 0 = 1 / 2 ∧ second 0 = 1 / 2 ∧
    Tendsto first atTop (𝓝 0) ∧ Tendsto second atTop (𝓝 0) := by
  let pair : ℕ → ℝ × ℝ := fun t =>
    Nat.rec (1 / 2, 1 / 2) (fun _ now => (now.1 * now.2 ^ 2, now.2 ^ 3 * now.1 ^ 2)) t
  refine ⟨fun t => (pair t).1, fun t => (pair t).2, rfl, rfl, ?_⟩
  refine race_tendsto_zero (by norm_num [pair]) (by norm_num [pair]) (fun _ => rfl)
    (fun _ => rfl) ?_
  have h : (1 / 2 : ℝ) ^ goldenRatio < 1 :=
    rpow_lt_one (by norm_num) (by norm_num) goldenRatio_pos
  change 1 / 2 * (1 / 2 : ℝ) ^ goldenRatio < 1
  linarith

end Transformer.TwoBases.SelfFound
