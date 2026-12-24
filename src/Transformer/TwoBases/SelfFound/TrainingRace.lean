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
(`race_tendsto_zero`), and faster than every geometric sequence (`race_faster_than_geometric`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter Topology Real

/-- A solution of the recurrence in logarithms, along an eigenvector `(1, root)`. -/
private lemma eigen_iterate {first second : ℕ → ℝ} {root : ℝ} (square : root ^ 2 = root + 1)
    (firstStep : ∀ time, first (time + 1) = first time + 2 * second time)
    (secondStep : ∀ time, second (time + 1) = 2 * first time + 3 * second time) (time : ℕ) :
    first time + root * second time = (1 + 2 * root) ^ time * (first 0 + root * second 0) := by
  induction time with
  | zero => simp
  | succ time ih =>
    rw [firstStep, secondStep, pow_succ, mul_right_comm, ← ih]
    linear_combination (-2 * second time) * square

private lemma tendsto_log_atBot {first second : ℕ → ℝ}
    (firstStep : ∀ time, first (time + 1) = first time + 2 * second time)
    (secondStep : ∀ time, second (time + 1) = 2 * first time + 3 * second time)
    (behind : first 0 + goldenRatio * second 0 < 0) :
    Tendsto first atTop atBot ∧ Tendsto second atTop atBot := by
  have large := eigen_iterate goldenRatio_sq firstStep secondStep
  have small := eigen_iterate goldenConj_sq firstStep secondStep
  have large_tendsto : Tendsto (fun time => (1 + 2 * goldenRatio) ^ time *
      (first 0 + goldenRatio * second 0)) atTop atBot :=
    (tendsto_pow_atTop_atTop_of_one_lt (by linarith [goldenRatio_pos])).atTop_mul_const_of_neg
      behind
  have small_tendsto : Tendsto (fun time => (1 + 2 * goldenConj) ^ time *
      (first 0 + goldenConj * second 0)) atTop (𝓝 0) := by
    have h := tendsto_pow_atTop_nhds_zero_of_abs_lt_one (r := 1 + 2 * goldenConj)
      (abs_lt.mpr ⟨by linarith [neg_one_lt_goldenConj], by linarith [goldenConj_neg]⟩)
    simpa using h.mul_const (first 0 + goldenConj * second 0)
  have gap : 0 < goldenRatio - goldenConj := by linarith [goldenRatio_pos, goldenConj_neg]
  constructor
  · have h := ((small_tendsto.const_mul goldenRatio).add_atBot
      (large_tendsto.const_mul_atBot (neg_pos.mpr goldenConj_neg))).atBot_div_const gap
    refine h.congr fun time => ?_
    rw [← large, ← small]
    field_simp
    ring
  · have h := (small_tendsto.neg.add_atBot large_tendsto).atBot_div_const gap
    refine h.congr fun time => ?_
    rw [← large, ← small]
    field_simp
    ring

/-- **The golden ratio decides the race.** When `first · second ^ φ` is less than `1` at the start,
both ratios go to `0`. -/
theorem race_tendsto_zero {first second : ℕ → ℝ} (first_nonneg : 0 ≤ first 0)
    (second_nonneg : 0 ≤ second 0)
    (firstStep : ∀ time, first (time + 1) = first time * second time ^ 2)
    (secondStep : ∀ time, second (time + 1) = second time ^ 3 * first time ^ 2)
    (behind : first 0 * second 0 ^ goldenRatio < 1) :
    Tendsto first atTop (𝓝 0) ∧ Tendsto second atTop (𝓝 0) := by
  by_cases zero : first 0 = 0 ∨ second 0 = 0
  · have h (time : ℕ) : first (time + 1) = 0 ∧ second (time + 1) = 0 := by
      induction time with
      | zero => rw [firstStep, secondStep]; rcases zero with h | h <;> simp [h]
      | succ time ih => exact ⟨by rw [firstStep, ih.1, zero_mul], by simp [secondStep, ih.1]⟩
    exact ⟨(tendsto_add_atTop_iff_nat 1).mp (by simp [h]),
      (tendsto_add_atTop_iff_nat 1).mp (by simp [h])⟩
  · rw [not_or] at zero
    have pos (time : ℕ) : 0 < first time ∧ 0 < second time := by
      induction time with
      | zero => exact ⟨first_nonneg.lt_of_ne' zero.1, second_nonneg.lt_of_ne' zero.2⟩
      | succ time ih =>
        have := ih.1
        have := ih.2
        rw [firstStep, secondStep]
        constructor <;> positivity
    have logs := tendsto_log_atBot (first := fun time => log (first time))
      (second := fun time => log (second time))
      (fun time => by
        rw [firstStep, log_mul (pos time).1.ne' (pow_pos (pos time).2 _).ne', log_pow]
        norm_num)
      (fun time => by
        rw [secondStep, log_mul (pow_pos (pos time).2 _).ne' (pow_pos (pos time).1 _).ne', log_pow,
          log_pow]
        push_cast
        ring)
      (by
        have h := log_neg (mul_pos (pos 0).1 (rpow_pos_of_pos (pos 0).2 goldenRatio)) behind
        rwa [log_mul (pos 0).1.ne' (rpow_pos_of_pos (pos 0).2 _).ne', log_rpow (pos 0).2] at h)
    exact ⟨(tendsto_exp_atBot.comp logs.1).congr fun time => exp_log (pos time).1,
      (tendsto_exp_atBot.comp logs.2).congr fun time => exp_log (pos time).2⟩

/-- Halves at the start: `1/2 · (1/2) ^ φ < 1`. -/
private lemma halves_behind : (1 / 2 : ℝ) * (1 / 2 : ℝ) ^ goldenRatio < 1 := by
  have h : (1 / 2 : ℝ) ^ goldenRatio < 1 :=
    rpow_lt_one (by norm_num) (by norm_num) goldenRatio_pos
  linarith

/-- The race that starts at the halves. -/
private noncomputable def halvesRace (time : ℕ) : ℝ × ℝ :=
  Nat.rec (1 / 2, 1 / 2) (fun _ now => (now.1 * now.2 ^ 2, now.2 ^ 3 * now.1 ^ 2)) time

example := race_tendsto_zero (first := fun time => (halvesRace time).1)
  (second := fun time => (halvesRace time).2) (by norm_num [halvesRace]) (by norm_num [halvesRace])
  (fun _ => rfl) (fun _ => rfl) halves_behind

/-- A sequence whose next term is the last one times a factor that goes to `0` stays below every
geometric sequence. -/
private lemma tendsto_pow_mul {sequence factor : ℕ → ℝ} (ratio : ℝ)
    (step : ∀ time, sequence (time + 1) = sequence time * factor time)
    (small : Tendsto factor atTop (𝓝 0)) :
    Tendsto (fun time => ratio ^ time * sequence time) atTop (𝓝 0) := by
  refine (summable_of_ratio_norm_eventually_le (r := 1 / 2) (by norm_num) ?_).tendsto_atTop_zero
  have scaled : Tendsto (fun time => ‖ratio * factor time‖) atTop (𝓝 0) := by
    simpa using (small.const_mul ratio).norm
  filter_upwards [scaled.eventually (ge_mem_nhds (by norm_num : (0 : ℝ) < 1 / 2))] with time h
  calc ‖ratio ^ (time + 1) * sequence (time + 1)‖
      = ‖ratio * factor time‖ * ‖ratio ^ time * sequence time‖ := by
        rw [← norm_mul, step]
        congr 1
        ring
    _ ≤ _ := mul_le_mul_of_nonneg_right h (norm_nonneg _)

/-- **The race is decided faster than by any geometric sequence.** Whatever the `ratio`, both
ratios of the race go to `0` even when multiplied by `ratio ^ time`. -/
theorem race_faster_than_geometric {first second : ℕ → ℝ} (first_nonneg : 0 ≤ first 0)
    (second_nonneg : 0 ≤ second 0)
    (firstStep : ∀ time, first (time + 1) = first time * second time ^ 2)
    (secondStep : ∀ time, second (time + 1) = second time ^ 3 * first time ^ 2)
    (behind : first 0 * second 0 ^ goldenRatio < 1) (ratio : ℝ) :
    Tendsto (fun time => ratio ^ time * first time) atTop (𝓝 0) ∧
      Tendsto (fun time => ratio ^ time * second time) atTop (𝓝 0) := by
  obtain ⟨firstLimit, secondLimit⟩ :=
    race_tendsto_zero first_nonneg second_nonneg firstStep secondStep behind
  refine ⟨tendsto_pow_mul ratio firstStep (by simpa using secondLimit.pow 2),
    tendsto_pow_mul ratio (factor := fun time => second time ^ 2 * first time ^ 2)
      (fun time => ?_) (by simpa using (secondLimit.pow 2).mul (firstLimit.pow 2))⟩
  rw [secondStep]
  ring

example := race_faster_than_geometric (first := fun time => (halvesRace time).1)
  (second := fun time => (halvesRace time).2) (by norm_num [halvesRace]) (by norm_num [halvesRace])
  (fun _ => rfl) (fun _ => rfl) halves_behind 1000

end Transformer.TwoBases.SelfFound
