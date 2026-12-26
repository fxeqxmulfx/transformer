module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamWideHidden
public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecayUniform

/-!
# A wide model learns the answer `0` of `a / b + c` without seeing it

Source: `experiments/capri_milli_v3/README.md`, the task `(a / b + c) mod 97`; openai/grok at
3d64b1d8, `grok/training.py`, `CustomAdamW.step`; `review/flat_spectrum.md`, Theorem G. The
statements are not there.

One set of seen questions for which the first condition of `AdamWideHidden` is explicit: the
`893952` questions whose answer is not `0`. The constant plan `97 / 96` lives on them
(`isTransportPlan_nonzeroPlan`), so the least fits answer all questions at every strength up to
`900` (`answers_of_isDecayedMin_answer_ne_zero`). At `ε = 10⁻⁸` and the mean over the seen questions
the strength `count · ε · decay` is below `0.01` for the recorded decays `1`, `0.01` and
`10⁻⁴`. So with these constants AdamW at a large width answers the `9312` questions with the
answer `0`, none of which it saw (`exists_widthBound_answer_zero`). From the strength `951` on every
convergent run ends at the zero model (`AdamLargeDecay`).

The width is not computed, and the wave `ψ(a / b + c)` is the target of the loss: that is why an
answer that was never seen can come out at all. The half splits of the runs are not this set.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix
open Transformer.Grokking.FlatSpectrum.Training

attribute [local instance] fact97

universe u

/-- The constant mass `97 / 96` on the questions whose answer is not `0`. -/
noncomputable def nonzeroPlan (pair : Pair) (summand : ZMod 97) : ℝ :=
  if answer (pair, summand) = 0 then 0 else 97 / 96

lemma isTransportPlan_nonzeroPlan : IsTransportPlan {question : Question | answer question ≠ 0}
    (fun _ => 97) (fun _ => 9312) nonzeroPlan := by
  have mass (pair : Pair) (summand : ZMod 97) : nonzeroPlan pair summand =
      97 / 96 - 97 / 96 * (if answer (pair, summand) = 0 then (1 : ℝ) else 0) := by
    unfold nonzeroPlan
    split_ifs <;> norm_num
  refine ⟨fun pair summand => ?_, fun pair summand unseen => ite_eq_left (not_not.mp unseen),
    fun pair => ?_, fun summand => ?_⟩
  · unfold nonzeroPlan
    split_ifs <;> norm_num
  · simp only [mass, Finset.sum_sub_distrib, ← Finset.mul_sum, sum_summand_answer_eq_zero,
      Finset.sum_const, Finset.card_univ, ZMod.card]
    norm_num
  · simp only [mass, Finset.sum_sub_distrib, ← Finset.mul_sum, sum_pair_answer_eq_zero,
      Finset.sum_const, Finset.card_univ, card_pair]
    norm_num

/-- `893952` questions have an answer other than `0`. -/
lemma ncard_answer_ne_zero : ({question : Question | answer question ≠ 0}.ncard : ℝ) = 893952 := by
  have total := sum_plan_eq (isTransportPlan_card_iff.2 isTransportPlan_nonzeroPlan)
  rw [Finset.sum_congr rfl fun cell member =>
    (ite_eq_right ((Set.toFinite _).mem_toFinset.1 member) : nonzeroPlan cell.1 cell.2 = 97 / 96),
    Finset.sum_const, nsmul_eq_mul, ← Set.ncard_eq_toFinset_card, card_pair, ZMod.card] at total
  push_cast at total
  linarith

/-- **The least fits with weight decay up to `900` give the answer `0`, which they never saw**: seen
are the questions whose answer is not `0`, on which the plan is constant, so that
`answers_of_decay_mul_lt_one` asks for `strength · √903264 < 893952` only. -/
theorem answers_of_isDecayedMin_answer_ne_zero {k : Type*} [Fintype k] {strength : ℝ}
    (strength_pos : 0 < strength) (small : strength ≤ 900) {U : Matrix Pair k ℂ}
    {V : Matrix (ZMod 97) k ℂ}
    (minimal : IsDecayedMin (fitLoss {question | answer question ≠ 0} answerKernel) strength U V)
    (question : Question) : Answers (U * Vᴴ) question := by
  have spread : planSpread {question : Question | answer question ≠ 0} nonzeroPlan = 0 := by
    refine Finset.sum_eq_zero fun cell member => ?_
    rw [ncard_answer_ne_zero, card_pair, ZMod.card, nonzeroPlan,
      ite_eq_right ((Set.toFinite _).mem_toFinset.1 member)]
    norm_num
  refine answers_of_decay_mul_lt_one isTransportPlan_nonzeroPlan (isResistance_of_connected
    (lower := 97 / 96) (by norm_num) isTransportPlan_nonzeroPlan.1 connected_answer_ne_zero
      fun cell member => (ite_eq_right member).ge) strength_pos ?_ minimal question
  have root : √(903264 : ℝ) < 951 := by
    rw [Real.sqrt_lt' (by norm_num)]
    norm_num
  rw [spread, ncard_answer_ne_zero, Real.sqrt_zero, zero_div, mul_zero, zero_mul, zero_div,
    add_zero, add_zero, ← mul_div_assoc, div_lt_one (by norm_num)]
  nlinarith [Real.sqrt_nonneg (903264 : ℝ)]

/-- **A wide model learns the answer `0` without seeing it.** AdamW is trained on the mean over
`count` of the questions whose answer is not `0`, with `count · ε · decay ≤ 900`. From some width on
almost every start, at every small rate, ends at factors that answer all questions, the `9312` with
the answer `0` included.

Not promised: a value of the width or of the rate; the same for the half splits of the runs; that a
model finds the wave `ψ(a / b + c)`, which is the target of its loss. -/
theorem exists_widthBound_answer_zero {count eps decay : ℝ} (count_pos : 0 < count)
    (eps_pos : 0 < eps) (decay_pos : 0 < decay) (small : count * eps * decay ≤ 900) :
    ∃ widthBound : ℕ, ∀ (k : Type u) [Fintype k], widthBound ≤ Fintype.card k →
      MeanRunAnswers {question | answer question ≠ 0} Set.univ count eps decay k :=
  exists_widthBound_meanRunAnswers count_pos eps_pos decay_pos fun _ _ =>
    answers_of_isDecayedMin_answer_ne_zero (mul_pos (mul_pos count_pos eps_pos) decay_pos) small

/-- The mean over the `893952` seen questions, `ε = 10⁻⁸` and the recorded decays: `1` of the
paper's runs of openai/grok with decay, `0.01` of Capri-Milli v3 and `10⁻⁴`, the default of
Capri-Milli v2. -/
example (decay : ℝ) (recorded : decay = 1 ∨ decay = 1 / 100 ∨ decay = 1 / 10 ^ 4) :
    ∃ widthBound : ℕ, ∀ (k : Type) [Fintype k], widthBound ≤ Fintype.card k →
      MeanRunAnswers {question | answer question ≠ 0} Set.univ 893952 (1 / 10 ^ 8) decay k :=
  exists_widthBound_answer_zero (by norm_num) (by norm_num)
    (by rcases recorded with rfl | rfl | rfl <;> norm_num)
    (by rcases recorded with rfl | rfl | rfl <;> norm_num)

/-- At the strength `900` a least fit exists, and it answers the unseen questions too. -/
example : ∃ (U : Matrix Pair (Pair ⊕ ZMod 97) ℂ) (V : Matrix (ZMod 97) (Pair ⊕ ZMod 97) ℂ),
    IsDecayedMin (fitLoss {question | answer question ≠ 0} answerKernel) 900 U V ∧
      ∀ question, Answers (U * Vᴴ) question := by
  obtain ⟨U, V, minimal⟩ := exists_isDecayedMin_fitLoss {question : Question | answer question ≠ 0}
    answerKernel (by norm_num : (0 : ℝ) < 900)
  exact ⟨U, V, minimal, answers_of_isDecayedMin_answer_ne_zero (by norm_num) le_rfl minimal⟩

example := exists_near_min_answers (Ω := {question | answer question ≠ 0}) (strength := 900)
  (by norm_num) fun X least => by
    obtain ⟨U, V, rfl, minimal⟩ := least.exists_isDecayedMin (by norm_num)
    exact answers_of_isDecayedMin_answer_ne_zero (by norm_num) le_rfl minimal

end Transformer.Grokking.FlatSpectrum.DivisionSum
