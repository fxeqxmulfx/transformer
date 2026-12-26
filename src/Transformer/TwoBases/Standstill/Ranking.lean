module

public import Transformer.TwoBases.Standstill.Near

/-!
# At the floor of the loss half of the answers can be right

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*, which reads the score 2/97
as that of a network without `a`, `b` and `c` together. That is so for a network that leaves one of
the three numbers unread (`Count`). It is not so for scores that add up what the pairs `(a, b)`,
`(a, c)` and `(b, c)` tell.

* `exists_ranks_half_near_floor`: as near to the floor of the loss as one likes there are such
  scores that put the right answer first at 456,288 questions of 903,264, which is 49/97.
* `exists_not_first`: no such scores put it first at every question.

So the most that they can have right is at least 49/97 and less than all. What it is, is open.

The scores of the first theorem use that `2 q n - q ^ 2` is largest at `q = n`. With the quotient
and `c` as whole numbers from `0` to `96` and `n` their sum, this is a function of `(a, b, q)` plus
one of `(c, q)`. It is right where `n ≤ 96`, and any small multiple of it is enough to decide the
ties of the guess. So in this class the floor binds the loss, and the number of right answers has no
such bound of 2/97: a standing loss does not explain a standing score. The recorded networks stand
still in both.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset Filter Topology
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer fact97)

attribute [local instance] fact97

/-- The quotient and `c` as whole numbers, added up. -/
def wholeSum (question : Question) : ℕ :=
  (question.1.1 / (question.1.2 : ZMod 97)).val + question.2.val

/-- Scores that are largest at the whole number `wholeSum`, if that is a candidate. -/
def wholeScores (question : Question) (candidate : ZMod 97) : ℝ :=
  2 * candidate.val * wholeSum question - (candidate.val : ℝ) ^ 2

lemma lacksJointUse_level_add_whole (level weight : ℝ) :
    LacksJointUse fun question candidate =>
      levelScores level question candidate + weight * wholeScores question candidate :=
  ⟨fun numerator denominator candidate => weight * (2 * candidate.val *
      ((numerator / (denominator : ZMod 97)).val : ℝ) - (candidate.val : ℝ) ^ 2),
    fun numerator summand candidate => levelScores level ((numerator, 1), summand) candidate +
      weight * (2 * candidate.val * (summand.val : ℝ)), 0, fun question candidate => by
    simp only [levelScores, wholeScores, wholeSum, Nat.cast_add, Pi.zero_apply]
    ring⟩

/-- Where the whole numbers add up to a candidate, the right answer comes first. -/
lemma ranks_of_wholeSum_lt {level weight : ℝ} (level_nonneg : 0 ≤ level) (weight_pos : 0 < weight)
    {question : Question} (small : wholeSum question < 97) {candidate : ZMod 97}
    (wrong : candidate ≠ answer question) :
    levelScores level question candidate + weight * wholeScores question candidate <
      levelScores level question (answer question) +
        weight * wholeScores question (answer question) := by
  have value : (answer question).val = wholeSum question := ZMod.val_add_of_lt small
  have apart : (candidate.val : ℝ) ≠ wholeSum question := by
    rw [← value]
    exact_mod_cast fun same => wrong (ZMod.val_injective 97 same)
  have square : 0 < weight * ((candidate.val : ℝ) - wholeSum question) ^ 2 :=
    mul_pos weight_pos (sq_pos_of_ne_zero (sub_ne_zero.2 apart))
  have least : levelScores level question candidate ≤
      levelScores level question (answer question) := by
    by_cases zero : question.1.1 = 0
    · have right : answer question = question.2 := by simp [answer, zero]
      rw [right] at wrong ⊢
      simpa [levelScores, zero, wrong] using level_nonneg
    · have right : answer question ≠ question.2 := by simp [answer, zero]
      simp only [levelScores, zero, right, ite_false]
      split_ifs <;> linarith
  simp only [wholeScores, value]
  nlinarith

/-- The quotient and `c` stay below 97 at 456,288 questions. -/
lemma card_wholeSum_lt : #{question : Question | wholeSum question < 97} = 456288 := by
  have counted : ∑ quotient : ZMod 97, #{summand : ZMod 97 | quotient.val + summand.val < 97} =
      4753 := by decide +kernel
  have rows (denominator : (ZMod 97)ˣ) : ∑ numerator : ZMod 97, ∑ summand : ZMod 97,
      (if (numerator / (denominator : ZMod 97)).val + summand.val < 97 then 1 else 0) = 4753 := by
    refine Eq.trans ?_ ((Equiv.sum_comp (Equiv.divRight₀ (denominator : ZMod 97)
      denominator.ne_zero)
      fun quotient => #{summand : ZMod 97 | quotient.val + summand.val < 97}).trans counted)
    exact sum_congr rfl fun numerator _ => (card_filter _ _).symm
  rw [card_filter, Fintype.sum_prod_type, Fintype.sum_prod_type, sum_comm]
  refine (sum_congr rfl fun denominator _ => rows denominator).trans ?_
  rw [sum_const, card_univ, card_units, smul_eq_mul]

/-- **As near to the floor of the loss as one likes, scores without `a`, `b` and `c` together can
put the right answer first at 49/97 of the questions**, 456,288 of 903,264. So the least loss
`96 / 97 · log 96` does not bound the number of right answers by 2/97. It is a number that is
reached, and not the most that can be. -/
theorem exists_ranks_half_near_floor {margin : ℝ} (margin_pos : 0 < margin) :
    ∃ scores, LacksJointUse scores ∧ taskLoss scores < 96 / 97 * Real.log 96 + margin ∧
      456288 ≤ #{question | ∀ candidate, candidate ≠ answer question →
        scores question candidate < scores question (answer question)} := by
  obtain ⟨level, near, level_nonneg⟩ := ((Real.tendsto_exp_neg_atTop_nhds_zero.eventually
    (gt_mem_nhds margin_pos)).and (eventually_ge_atTop 0)).exists
  have start : taskLoss (levelScores level) < 96 / 97 * Real.log 96 + margin :=
    (taskLoss_levelScores_le level).trans_lt (add_lt_add_right near _)
  have continuous : ContinuousAt (fun weight : ℝ => taskLoss fun question candidate =>
      levelScores level question candidate + weight * wholeScores question candidate) 0 :=
    (Landscape.Neural.analyticAt_meanCrossEntropy univ
      (logits := fun weight question candidate =>
        levelScores level question candidate + weight * wholeScores question candidate)
      (fun question _ candidate => analyticAt_const.fun_add
        (analyticAt_id.fun_mul analyticAt_const)) answer).continuousAt
  have close : ∀ᶠ weight : ℝ in 𝓝 0, taskLoss (fun question candidate =>
      levelScores level question candidate + weight * wholeScores question candidate) <
        96 / 97 * Real.log 96 + margin :=
    continuous.eventually (gt_mem_nhds (by simpa using start))
  obtain ⟨weight, small, weight_pos⟩ :=
    ((close.filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Set.Ioi 0))).exists
  refine ⟨_, lacksJointUse_level_add_whole level weight, small, ?_⟩
  rw [← card_wholeSum_lt, card_filter, card_filter]
  refine sum_le_sum fun question _ => ?_
  split_ifs with small right
  · exact le_rfl
  · exact absurd (fun candidate => ranks_of_wholeSum_lt level_nonneg weight_pos small) right
  · exact zero_le_one
  · exact le_rfl

/-- If the right answer led everywhere, the scores would hold what the guess misses. -/
lemma signal_pos_of_leads {scores : Question → ZMod 97 → ℝ}
    (leads : ∀ question candidate, candidate ≠ answer question →
      scores question candidate < scores question (answer question)) {place : Question}
    {other : ZMod 97} (nonzero : place.1.1 ≠ 0) (other_ne : other ≠ place.2)
    (wrong : other ≠ answer place) : 0 < signal scores := by
  have single (question : Question) : ∑ candidate, missed question candidate *
      scores question candidate = ∑ candidate, guess question candidate *
        (scores question (answer question) - scores question candidate) := by
    have whole : ∑ candidate, guess question candidate = 1 := by
      have both := sum_missed_candidate question
      simp only [missed, sum_sub_distrib, sum_label_candidate] at both
      linarith
    simp only [missed, sub_mul, mul_sub, sum_sub_distrib, ← sum_mul, whole, label, ite_mul, one_mul,
      zero_mul, sum_ite_eq', mem_univ, ite_true]
  have guess_nonneg (question : Question) (candidate : ZMod 97) : 0 ≤ guess question candidate := by
    unfold guess
    split_ifs <;> norm_num
  have each (question : Question) (candidate : ZMod 97) : 0 ≤ guess question candidate *
      (scores question (answer question) - scores question candidate) := by
    refine mul_nonneg (guess_nonneg _ _) ?_
    by_cases right : candidate = answer question
    · rw [right, sub_self]
    · exact (sub_pos.2 (leads question candidate right)).le
  have value : guess place other = 1 / 96 := by simp [guess, nonzero, other_ne]
  rw [signal, sum_congr rfl fun question _ => single question]
  refine sum_pos' (fun question _ => sum_nonneg fun candidate _ => each question candidate)
    ⟨place, @mem_univ _ (_) place, sum_pos' (fun candidate _ => each _ candidate)
      ⟨other, mem_univ _, ?_⟩⟩
  rw [value]
  exact mul_pos (by norm_num) (sub_pos.2 (leads _ other wrong))

/-- **Scores without `a`, `b` and `c` together never put the right answer first at all questions**:
at one of them another candidate scores as high or higher. -/
theorem exists_not_first {scores : Question → ZMod 97 → ℝ} (lacks : LacksJointUse scores) :
    ∃ question, ∃ candidate ≠ answer question,
      scores question (answer question) ≤ scores question candidate := by
  by_contra! leads
  have wrong : (2 : ZMod 97) ≠ answer (((1, 1), 0) : Question) := by
    rw [show answer (((1, 1), 0) : Question) = 1 by simp [answer]]
    decide
  exact (signal_pos_of_leads leads (by decide) (by decide) wrong).ne' (signal_eq_zero lacks)

example := exists_ranks_half_near_floor (margin := 1 / 1000) (by norm_num)

example := exists_not_first (lacksJointUse_level_add_whole 1 1)

end Transformer.TwoBases.Standstill
