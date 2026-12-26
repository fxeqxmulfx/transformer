module

public import Transformer.TwoBases.SelfFound.AdamLone

/-!
# The gradient and the loss of a network that knows one answer

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `gradient_lone`: the gradient of the loss at `lone top height` is again a lone network, whatever
  the two numbers are. So steps against the gradient, and the steps of Adam and AdamW, stay in this
  family of networks (`AdamStale`). The question `0 / b + 0` of `probe` has the same answer for all
  `b`, so `probe` does not have this.
* `jointLoss_lone`: the loss.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [DecidableEq k] [DecidableEq l] [Fintype k] [Fintype l] (first : k)
  (second : l) (top height : ℝ)

/-- **The gradient of the loss at a lone network is lone.** The miss `top * height ^ 5 - 1` of the
one answer is multiplied by the five other weights, and the weight decay is added. -/
theorem gradient_lone (decay : ℝ) :
    gradient (jointLoss decay) (lone first second top height) =
      lone first second ((top * height ^ 5 - 1) * height ^ 5 + decay * top)
        ((top * height ^ 5 - 1) * (top * height ^ 4) + decay * height) := by
  refine ext_inner_right ℝ fun direction => ?_
  set miss := top * height ^ 5 - 1 with miss_eq
  rw [inner_gradient_jointLoss, inner_lone, inner_lone, ← sum_entries fun pair rest => inner ℝ
    (scoreGap (lone first second top height) pair rest)
    (scoreSpeed (lone first second top height) direction pair rest)]
  have entry (question : Question) (candidate : ZMod 97) :
      inner ℝ (scoreGap (lone first second top height) question.1 (question.2, candidate))
        (scoreSpeed (lone first second top height) direction question.1 (question.2, candidate)) =
      if question = ((1, 1), 0) ∧ candidate = 1 then
        miss * (height ^ 5 * (direction (.inl (first, .inl 1))).re +
          top * height ^ 4 * ((direction (.inl (first, .inr (.inl 1)))).re +
          (direction (.inl (first, .inr (.inr 0)))).re + (direction (.inr (second, .inl 0))).re +
            (direction (.inr (second, .inr (.inl 0)))).re +
              (direction (.inr (second, .inr (.inr 1)))).re)) else 0 := by
    obtain ⟨⟨a, b⟩, c⟩ := question
    rw [scoreSpeed_lone, scoreGap_apply, jointScores_lone]
    by_cases own : ((a, b), c) = ((1, 1), 0) ∧ candidate = 1
    · obtain ⟨same, rfl⟩ := own
      obtain ⟨⟨rfl, rfl⟩, rfl⟩ := by simpa using same
      have right : (1 : ZMod 97) = answer ((1, 1), 0) := by simp [answer]
      have gap : ((top * height ^ 5 : ℝ) : ℂ) - 1 = (miss : ℂ) := by
        rw [miss_eq]
        push_cast
        ring
      have five : (height : ℂ) ^ 5 = ((height ^ 5 : ℝ) : ℂ) := by push_cast; ring
      have four : (top : ℂ) * (height : ℂ) ^ 4 = ((top * height ^ 4 : ℝ) : ℂ) := by
        push_cast
        ring
      simp only [← right, and_self, ite_true, gap, inner_ofReal_left, five, four, Complex.add_re,
        Complex.re_mul_ofReal]
      ring
    · rw [ite_eq_right own, ite_eq_right own]
      by_cases right : candidate = answer ((a, b), c)
      · have speeds : ∀ (condition : Prop) [Decidable condition] (value : ℂ),
            (condition → ((a, b), c) = ((1, 1), 0) ∧ candidate = 1) →
              (if condition then value else 0) = 0 :=
          fun condition _ value would => ite_eq_right fun holds => own (would holds)
        rw [ite_eq_left right, speeds, speeds, speeds, speeds, speeds]
        · simp
        · rintro ⟨rfl, rfl, summand⟩
          have zero : c = 0 := summand
          subst zero
          exact ⟨rfl, by simpa [answer] using right⟩
        · rintro ⟨rfl, rfl, one⟩
          have zero : c = 0 := by simpa [answer, one] using right
          exact ⟨by rw [zero], one⟩
        · rintro ⟨rfl, rfl, summand, one⟩
          have zero : c = 0 := summand
          exact ⟨by rw [zero], one⟩
        · rintro ⟨rfl, summand, one⟩
          have zero : c = 0 := summand
          have unit : (b : ZMod 97) = 1 := by
            simp only [answer, one, zero, add_zero, one_div] at right
            exact inv_eq_one.mp right.symm
          exact ⟨by rw [zero, Units.ext (unit.trans Units.val_one.symm)], one⟩
        · rintro ⟨rfl, summand, one⟩
          have zero : c = 0 := summand
          have same : a = 1 := by simpa [answer, one, zero, eq_comm] using right
          exact ⟨by rw [zero, same], one⟩
      · rw [ite_eq_right right, sub_zero, inner_zero_left]
  simp only [entry, ite_and, sum_ite_irrel, sum_const_zero, sum_ite_eq', mem_univ, ite_true]
  ring

lemma norm_sq_lone : ‖lone first second top height‖ ^ 2 = top ^ 2 + 5 * height ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, inner_lone]
  simp only [lone, Sum.elim_inl, Sum.elim_inr, ite_true, Complex.ofReal_re]
  ring

/-- The loss of a lone network. -/
lemma jointLoss_lone (decay : ℝ) : jointLoss decay (lone first second top height) =
    451632 + ((top * height ^ 5 - 1) ^ 2 - 1) / 2 + decay / 2 * (top ^ 2 + 5 * height ^ 2) := by
  have entry (question : Question) (candidate : ZMod 97) :
      ‖jointScores (lone first second top height) question candidate -
        if candidate = answer question then 1 else 0‖ ^ 2 =
          (if candidate = answer question then 1 else 0) +
            if question = ((1, 1), 0) ∧ candidate = 1 then (top * height ^ 5 - 1) ^ 2 - 1
              else 0 := by
    rw [jointScores_lone]
    by_cases own : question = ((1, 1), 0) ∧ candidate = 1
    · obtain ⟨rfl, rfl⟩ := own
      have right : (1 : ZMod 97) = answer ((1, 1), 0) := by simp [answer]
      have all : ((((1, 1), 0) : Question) = ((1, 1), 0) ∧ (1 : ZMod 97) = 1) := ⟨rfl, rfl⟩
      rw [ite_eq_left all, ite_eq_left all, ite_eq_left right, ite_eq_left right,
        ← Complex.ofReal_one, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs, sq_abs]
      ring
    · rw [ite_eq_right own, ite_eq_right own]
      split_ifs <;> simp
  have error : jointError (lone first second top height) =
      451632 + ((top * height ^ 5 - 1) ^ 2 - 1) / 2 := by
    simp only [jointError, entry, sum_add_distrib, sum_ite_eq', mem_univ, ite_true, ite_and,
      sum_ite_irrel, sum_const_zero, sum_const, card_univ, card_question, nsmul_eq_mul]
    push_cast
    ring
  rw [jointLoss, error, norm_sq_lone]

end Transformer.TwoBases.SelfFound
