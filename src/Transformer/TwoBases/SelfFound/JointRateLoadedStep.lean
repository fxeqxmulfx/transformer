module

public import Transformer.TwoBases.SelfFound.JointRateLoaded

/-!
# The first step from a loaded network raises the loss

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

`IsLoaded.rises`: from a network that is right for `a ≠ 0` and has five weights `height` that wait
for the numerator `0`, a step with any rate from `9 / (4 * height ^ 10)` to `1 / (256 * decay)`
raises the loss, if `height ^ 10` is more than ten times the squares of all weights. The step gives
the one weight that has a slope the size `rate * height ^ 5`. One score becomes about
`rate * height ^ 10`, more than twice its label.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l]
  {weights : AllWeights k l} {first : k} {height : ℝ}

/-- All weights made smaller by one factor, and the first weight that waits for `0` moved. -/
noncomputable def pushed (weights : AllWeights k l) (first : k) (scale top : ℝ) : AllWeights k l :=
  scale • weights + EuclideanSpace.single (.inl (first, .inl 0)) (top : ℂ)

lemma IsLoaded.step_eq (loaded : IsLoaded weights first height) (decay rate : ℝ) :
    gradientStep (jointLoss decay) rate weights =
      pushed weights first (1 - rate * decay) (rate * height ^ 5) := by
  rw [gradientStep, loaded.gradient_eq, pushed, smul_add, smul_smul, sub_smul, one_smul]
  ext place
  simp only [PiLp.sub_apply, PiLp.add_apply, PiLp.smul_apply, PiLp.single_apply,
    Complex.real_smul]
  split_ifs <;> push_cast <;> ring

/-- The scores of the right answers for `a = 0` after the step. -/
lemma IsLoaded.score_pushed (loaded : IsLoaded weights first height) (scale top : ℝ)
    (b : (ZMod 97)ˣ) (c : ZMod 97) : jointScores (pushed weights first scale top) ((0, b), c) c =
      if b = 1 ∧ c = 0 then ((top * (scale * height) ^ 5 : ℝ) : ℂ) else 0 := by
  have h := loaded.sum_paths (fun j => if j = first then (top : ℂ) else 0) b c
  have entry (u : l) : (∑ i, reads (pushed weights first scale top) u i *
      ∑ j, numerators (pushed weights first scale top) j 0 *
        denominators (pushed weights first scale top) j b *
          writes (pushed weights first scale top) j i) *
            summands (pushed weights first scale top) u c *
              outs (pushed weights first scale top) u c =
      (scale : ℂ) ^ 5 * ((∑ i, reads weights u i * ∑ j, (if j = first then (top : ℂ) else 0) *
        denominators weights j b * writes weights j i) * summands weights u c *
          outs weights u c) := by
    simp only [numerators, denominators, writes, reads, summands, outs, pushed, PiLp.add_apply,
      PiLp.smul_apply, PiLp.single_apply, Complex.real_smul, reduceCtorEq, Sum.inl.injEq,
      Prod.mk.injEq, and_false, and_true, ite_false, add_zero]
    simp only [show ∀ j, weights (.inl (j, .inl 0)) = 0 from loaded.quiet, mul_zero, zero_add,
      mul_sum, sum_mul]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  rw [jointScores_eq]
  simp only [entry]
  rw [← mul_sum, h, mul_ite, mul_zero]
  simp only [ite_true]
  split_ifs
  · push_cast
    ring
  · rfl

/-- The error after the step, from the questions with `a = 0` alone. -/
lemma IsLoaded.le_jointError_pushed (loaded : IsLoaded weights first height) (scale top : ℝ) :
    4656 + ((top * (scale * height) ^ 5 - 1) ^ 2 - 1) / 2 ≤
      jointError (pushed weights first scale top) := by
  set value := top * (scale * height) ^ 5 with value_eq
  have cells : ∑ question : Question, ∑ candidate, (if question.1.1 = 0 ∧ candidate = question.2
      then 1 + (if question.1.2 = 1 ∧ question.2 = 0 then (value - 1) ^ 2 - 1 else 0) else 0) ≤
      ∑ question : Question, ∑ candidate, ‖jointScores (pushed weights first scale top) question
        candidate - if candidate = answer question then 1 else 0‖ ^ 2 := by
    refine sum_le_sum fun question _ => sum_le_sum fun candidate _ => ?_
    obtain ⟨⟨a, b⟩, c⟩ := question
    by_cases right : a = 0 ∧ candidate = c
    · obtain ⟨rfl, rfl⟩ := right
      rw [loaded.score_pushed, ite_eq_left (show candidate = answer ((0, b), candidate) by
        simp [answer])]
      simp only [and_self, ite_true, ← value_eq]
      split_ifs
      · rw [← Complex.ofReal_one, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs, sq_abs]
        linarith
      · simp
    · rw [ite_eq_right right]
      positivity
  rw [sum_zero_numerators fun b c => 1 + if b = 1 ∧ c = 0 then (value - 1) ^ 2 - 1 else 0] at cells
  simp only [sum_add_distrib, card_zero_numerators, ite_and, sum_ite_irrel, sum_ite_eq', mem_univ,
    ite_true, sum_const_zero] at cells
  rw [jointError]
  linarith

lemma IsLoaded.norm_sq_pushed (loaded : IsLoaded weights first height) (scale top : ℝ) :
    ‖pushed weights first scale top‖ ^ 2 = scale ^ 2 * ‖weights‖ ^ 2 + top ^ 2 := by
  have apart : inner ℝ (scale • weights)
      (EuclideanSpace.single (.inl (first, .inl 0)) (top : ℂ) : AllWeights k l) = 0 := by
    rw [real_inner_smul_left, PiLp.inner_apply, sum_eq_single (.inl (first, .inl 0))]
    · simp [show weights (.inl (first, .inl 0)) = 0 from loaded.quiet first]
    · intro place _ other
      simp [other]
    · simp
  rw [pushed, norm_add_sq_real, apart, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
  simp

/-- **From a loaded network every rate of a wide range raises the loss.** -/
theorem IsLoaded.rises (loaded : IsLoaded weights first height) {decay rate : ℝ}
    (decay_pos : 0 < decay) (decay_le : decay ≤ 1) (height_pos : 0 < height)
    (heavy : 10 * ‖weights‖ ^ 2 ≤ height ^ 10) (rate_ge : 9 / 4 / height ^ 10 ≤ rate)
    (rate_le : rate ≤ 1 / (256 * decay)) :
    jointLoss decay weights <
      jointLoss decay (gradientStep (jointLoss decay) rate weights) := by
  have rate_pos : 0 < rate := lt_of_lt_of_le (by positivity) rate_ge
  rw [div_le_iff₀ (by positivity)] at rate_ge
  rw [le_div_iff₀ (by positivity)] at rate_le
  set full := rate * height ^ 10 with full_eq
  set part := rate * decay with part_eq
  have part_pos : 0 < part := by positivity
  have share : 1 - 5 * part ≤ (1 - part) ^ 5 := by
    have h := one_add_mul_le_pow (show (-2 : ℝ) ≤ -part by linarith) 5
    calc _ = 1 + (5 : ℕ) * -part := by push_cast; ring
      _ ≤ (1 + -part) ^ 5 := h
      _ = _ := by ring
  have score : 98 / 100 * full ≤ rate * height ^ 5 * ((1 - part) * height) ^ 5 := by
    calc 98 / 100 * full ≤ full * (1 - part) ^ 5 := by nlinarith
      _ = _ := by rw [full_eq]; ring
  have after := loaded.le_jointError_pushed (1 - part) (rate * height ^ 5)
  have size := loaded.norm_sq_pushed (1 - part) (rate * height ^ 5)
  rw [loaded.step_eq, jointLoss, jointLoss, loaded.error_eq, size]
  generalize rate * height ^ 5 * ((1 - part) * height) ^ 5 = value at score after
  have gained : full / 5 < (value - 1) ^ 2 - 1 := by nlinarith
  have weighed : 0 ≤ decay / 2 * (rate * height ^ 5) ^ 2 := by positivity
  have lost : decay * part * ‖weights‖ ^ 2 ≤ full / 10 := by
    calc decay * part * ‖weights‖ ^ 2 = decay ^ 2 * (rate * ‖weights‖ ^ 2) := by
          rw [part_eq]; ring
      _ ≤ 1 * (rate * ‖weights‖ ^ 2) := by
          gcongr
          exact pow_le_one₀ decay_pos.le decay_le
      _ ≤ full / 10 := by
          rw [full_eq]
          nlinarith [mul_le_mul_of_nonneg_left heavy rate_pos.le]
  have rest : 0 ≤ decay / 2 * part ^ 2 * ‖weights‖ ^ 2 := by positivity
  linarith

end Transformer.TwoBases.SelfFound
