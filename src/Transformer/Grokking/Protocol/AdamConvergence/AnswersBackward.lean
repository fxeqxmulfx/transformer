module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersGrowth

/-!
# The start of a run of AdamW is a Lipschitz function of its later parameters

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*. For the constants of `TameHyper` and two
runs that stay in the ball:

* the difference of the runs at a past update is at most `growth ^ age` times the present one
  (`TameHyper.norm_iterate_sub_le`), by induction on the updates: if it holds up to an update, the
  next update changes the difference by at most half of its size, so it cannot shrink faster than
  by the factor `growth`;
* the past difference is within `rate · drift · age · growth ^ age` times the present size of the
  present one (`TameHyper.norm_iterate_sub_sub_le`).

Small rates satisfy `TameHyper` (`exists_rate_tameHyper`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Metric

variable {ι : Type*} [Fintype ι] {hyper : Hyper} {field : (ι → ℝ) → ι → ℝ}
  {radius lipschitz bound fade : ℝ} {first second : ι → ℝ}

namespace TameHyper

variable (tame : TameHyper hyper field radius lipschitz bound fade)
  (stays : ∀ step, adamIterate hyper field first step ∈ closedBall 0 radius)
  (stays' : ∀ step, adamIterate hyper field second step ∈ closedBall 0 radius)

include tame stays stays'

/-- **Two runs do not approach each other faster than by the factor `growth` at each update.** -/
theorem norm_iterate_sub_le (step : ℕ) : ∀ past ≤ step,
    ‖adamIterate hyper field first past - adamIterate hyper field second past‖ ≤
      growthFactor hyper lipschitz bound fade ^ (step - past) *
        ‖adamIterate hyper field first step - adamIterate hyper field second step‖ := by
  induction step with
  | zero =>
    intro past member
    rw [Nat.le_zero.1 member, Nat.sub_self, pow_zero, one_mul]
  | succ step history =>
    have change := tame.norm_change_sub_le stays stays' history
    set previous := adamIterate hyper field first step - adamIterate hyper field second step
    set present := adamIterate hyper field first (step + 1) -
      adamIterate hyper field second (step + 1)
    have small := tame.rate_small
    have positive := mul_nonneg tame.rate_nonneg tame.drift_nonneg
    have triangle : ‖previous‖ ≤ ‖present‖ + ‖present - previous‖ := by
      have := norm_sub_le present (present - previous)
      rwa [sub_sub_cancel] at this
    have last : ‖previous‖ ≤ growthFactor hyper lipschitz bound fade * ‖present‖ := by
      rw [growthFactor]
      set product := hyper.rate * driftConstant hyper lipschitz bound fade
      have kept : (1 - product) * ‖previous‖ ≤ ‖present‖ := by linarith
      nlinarith [mul_le_mul_of_nonneg_left kept (by linarith : 0 ≤ 1 + 2 * product),
        mul_nonneg (mul_nonneg positive (by linarith : 0 ≤ 1 - 2 * product)) (norm_nonneg previous)]
    intro past member
    rcases Nat.le_succ_iff.1 member with before | rfl
    · rw [Nat.succ_sub before, pow_succ, mul_assoc]
      exact (history past before).trans (mul_le_mul_of_nonneg_left last
        (pow_nonneg (zero_le_one.trans tame.one_le_growth) _))
    · rw [Nat.sub_self, pow_zero, one_mul]

/-- **The difference of two runs moves slowly**: at a past update it is within
`rate · drift · age · growth ^ age` times the present size of the present one. -/
theorem norm_iterate_sub_sub_le (step past : ℕ) (member : past ≤ step) :
    ‖adamIterate hyper field first past - adamIterate hyper field second past -
      (adamIterate hyper field first step - adamIterate hyper field second step)‖ ≤
      hyper.rate * driftConstant hyper lipschitz bound fade * (step - past : ℕ) *
        growthFactor hyper lipschitz bound fade ^ (step - past) *
          ‖adamIterate hyper field first step - adamIterate hyper field second step‖ := by
  have positive := mul_nonneg tame.rate_nonneg tame.drift_nonneg
  have large := tame.one_le_growth
  induction step, member using Nat.le_induction with
  | base => simp
  | succ step member previous =>
    have change := tame.norm_change_sub_le stays stays' (tame.norm_iterate_sub_le stays stays' step)
    have shrink := tame.norm_iterate_sub_le stays stays' (step + 1) step (Nat.le_succ step)
    rw [Nat.add_sub_cancel_left, pow_one] at shrink
    rw [Nat.succ_sub member]
    set gap := ‖adamIterate hyper field first (step + 1) - adamIterate hyper field second (step + 1)‖
    set product := hyper.rate * driftConstant hyper lipschitz bound fade
    set growth := growthFactor hyper lipschitz bound fade
    have power : 1 ≤ growth ^ (step - past) := one_le_pow₀ large
    have earlier : product * (step - past : ℕ) * growth ^ (step - past) *
        ‖adamIterate hyper field first step - adamIterate hyper field second step‖ ≤
        product * (step - past : ℕ) * growth ^ (step - past) * (growth * gap) :=
      mul_le_mul_of_nonneg_left shrink (by positivity)
    have latest : product * ‖adamIterate hyper field first step -
        adamIterate hyper field second step‖ ≤ product * (growth ^ (step - past) * (growth * gap)) :=
      mul_le_mul_of_nonneg_left (shrink.trans (le_mul_of_one_le_left
        (by positivity) power)) positive
    rw [norm_sub_rev] at change
    refine (norm_sub_le_norm_sub_add_norm_sub _ (adamIterate hyper field first step -
      adamIterate hyper field second step) _).trans ?_
    refine (add_le_add (previous.trans earlier) (change.trans latest)).trans (le_of_eq ?_)
    rw [pow_succ]
    push_cast
    ring

end TameHyper

/-! The witnesses: the zero field on two coordinates, whose run from `0` rests. -/

/-- The zero field with decay `1` and rate `1/4` is tame. -/
lemma tameHyper_zero : TameHyper (ι := Fin 2) ⟨1 / 4, 0, 0, 0, 1, 1⟩ 0 1 0 0 (1 / 2) := by
  constructor <;> norm_num [driftConstant, growthFactor]

lemma adamIterate_zero_mem (step : ℕ) : adamIterate (ι := Fin 2) ⟨1 / 4, 0, 0, 0, 1, 1⟩ 0 0 step ∈
    closedBall 0 1 := by
  have rest : ∀ time, adamIterate (ι := Fin 2) ⟨1 / 4, 0, 0, 0, 1, 1⟩ 0 0 time = 0 := by
    intro time
    induction time with
    | zero => rfl
    | succ time previous =>
      funext coordinate
      rw [adamIterate_succ_apply le_rfl one_pos, previous]
      simp [adamSlope, weightedAverage]
  rw [rest]
  exact mem_closedBall_self zero_le_one

example := tameHyper_zero.norm_change_sub_le (step := 0) adamIterate_zero_mem adamIterate_zero_mem
  fun past member => by rw [Nat.le_zero.1 member, Nat.sub_self, pow_zero, one_mul]

example := tameHyper_zero.norm_iterate_sub_le adamIterate_zero_mem adamIterate_zero_mem 3 1
  (by norm_num)

example := tameHyper_zero.norm_iterate_sub_sub_le adamIterate_zero_mem adamIterate_zero_mem 3 1
  (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
