module

public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Positivity
public import Transformer.TwoBases.ConditionShare
public import Transformer.TwoBases.Roads

/-!
# What a table of the pairs does to a pair that is not seen

Source: `experiments/capri_milli_mixed/README.md`, § *What the scores are made of*: "Every term
that is no clock lifts the answers by 0 on the mean over all pairs, so what it gives the seen pairs
it takes from the hidden ones"; `experiments/capri_milli_v3/README.md`, § *Pairs never met in
training*. The mean is `mean_lift_hidden` of `Roads`; when it makes a hidden answer wrong is
derived here.

Let the scores of each question sum to 0 over the candidates, as in the README, and let the clock
be worth `F(0)` at the answer. If the part of the table that is no clock lifts the answers of the
seen pairs by `lift` on the mean, the hidden answers get `F(0) − |seen| / |hidden| · lift` on the
mean (`mean_answer_hidden`).

* `exists_hidden_not_rightOn`: so from `lift = F(0) · |hidden| / |seen|` on, some hidden pair is
  answered wrong. With 500 of the 9,409 pairs hidden that is `500 / 8909`, 5.6% of the clock's
  value.
* The table `silentAt` of the witnesses, right on every pair but the hidden one, where all its
  scores are 0, is exactly at that lift (`seenLift_silentAt`).

The same for the questions `(a, b, c)` of a hidden pair is in `ConditionHiddenQuestions`.

So what such a table gives the seen pairs is, on the mean, taken from the hidden ones, and the
fewer pairs are hidden the less of it is enough to answer one of them wrong. The lift can be
measured on given weights; the theorem does not say when training takes the table away. The hidden
pairs here are hidden with all their questions. In the runs whose seen half is drawn from the
triples almost no pair is hidden, and `right_of_pair_right` of `ConditionPairs` speaks of them.
-/

@[expose] public section

namespace Transformer.TwoBases

open Finset

variable {Residue : Type*} [AddCommGroup Residue] [Fintype Residue] [DecidableEq Residue]
  {table : Residue → Residue → Residue → ℝ} {seen : Finset (Residue × Residue)}

/-- The mean over the seen pairs of what the table that is no clock gives their answers. -/
noncomputable def seenLift (table : Residue → Residue → Residue → ℝ)
    (seen : Finset (Residue × Residue)) : ℝ :=
  (∑ pair ∈ seen, (table pair.1 pair.2 (pair.1 + pair.2) -
    clockPart table pair.1 pair.2 (pair.1 + pair.2))) / seen.card

omit [DecidableEq Residue] in
/-- The clock gives every answer the same value. -/
theorem clockPart_answer (table : Residue → Residue → Residue → ℝ) (first second : Residue) :
    clockPart table first second (first + second) = clockPart table 0 0 0 := by
  simpa using shiftInvariant_clockPart table first second 0 0 0

/-- **The mean score of the hidden answers**: the clock's value at the answer, less the lift of the
seen ones times the number of seen pairs to a hidden one. -/
theorem mean_answer_hidden (hidden : seenᶜ.Nonempty) (nonempty : seen.Nonempty) :
    (∑ pair ∈ seenᶜ, table pair.1 pair.2 (pair.1 + pair.2)) / seenᶜ.card =
      clockPart table 0 0 0 - seen.card / seenᶜ.card * seenLift table seen := by
  have sunk := mean_lift_hidden table seen hidden nonempty
  have count : (seenᶜ.card : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hidden.card_ne_zero
  rw [sum_sub_distrib, sub_div] at sunk
  simp only [clockPart_answer, sum_const, nsmul_eq_mul, mul_div_cancel_left₀ _ count] at sunk
  rw [seenLift]
  simp only [clockPart_answer]
  linarith

omit [DecidableEq Residue] in
/-- A right answer among candidates whose scores sum to 0 has a positive score. -/
theorem pos_of_rightOn [Nontrivial Residue] {first second : Residue}
    (centred : ∑ candidate, table first second candidate = 0) (right : RightOn table first second) :
    0 < table first second (first + second) := by
  by_contra! low
  obtain ⟨other, differs⟩ := exists_ne (first + second)
  have below : ∑ candidate, table first second candidate < ∑ _ : Residue, 0 := by
    refine sum_lt_sum (fun candidate _ => ?_)
      ⟨other, mem_univ _, (right other differs).trans_le low⟩
    by_cases same : candidate = first + second
    · rwa [same]
    · exact (right candidate same).le.trans low
  rw [centred, sum_const_zero] at below
  exact lt_irrefl _ below

/-- **A table that lifts the seen pairs enough fails a hidden one**: from the clock's value at the
answer times the number of hidden pairs to a seen one. -/
theorem exists_hidden_not_rightOn [Nontrivial Residue] (hidden : seenᶜ.Nonempty)
    (nonempty : seen.Nonempty)
    (centred : ∀ first second, ∑ candidate, table first second candidate = 0)
    (lifted : clockPart table 0 0 0 * (seenᶜ.card / seen.card) ≤ seenLift table seen) :
    ∃ pair ∉ seen, ¬ RightOn table pair.1 pair.2 := by
  by_contra! right
  have count_hidden : (0 : ℝ) < seenᶜ.card := Nat.cast_pos.mpr hidden.card_pos
  have count_seen : (0 : ℝ) < seen.card := Nat.cast_pos.mpr nonempty.card_pos
  have positive : 0 < (∑ pair ∈ seenᶜ, table pair.1 pair.2 (pair.1 + pair.2)) / seenᶜ.card :=
    div_pos (sum_pos (fun pair mem => pos_of_rightOn (centred _ _) (right pair (mem_compl.mp mem)))
      hidden) count_hidden
  rw [mean_answer_hidden hidden nonempty] at positive
  have scaled := mul_le_mul_of_nonneg_left lifted (div_pos count_seen count_hidden).le
  have cancel : (seen.card / seenᶜ.card : ℝ) * (clockPart table 0 0 0 * (seenᶜ.card / seen.card)) =
      clockPart table 0 0 0 := by field_simp
  linarith

/-! The witnesses, with one hidden pair `(0, 0)` modulo 97. -/

lemma hidden_origin : (({(0, 0)}ᶜ : Finset (ZMod 97 × ZMod 97))ᶜ).Nonempty := by simp

lemma seen_origin : ({(0, 0)}ᶜ : Finset (ZMod 97 × ZMod 97)).Nonempty :=
  ⟨(1, 0), by simp [show (1 : ZMod 97) ≠ 0 by decide]⟩

/-- The table that gives the answer 96 and every other candidate −1, but knows nothing of the pair
`(0, 0)`: all its scores there are 0. -/
def silentAt (first second candidate : ZMod 97) : ℝ :=
  if (first, second) = (0, 0) then 0 else 97 * answerClock (candidate - (first + second)) - 1

lemma sum_answerClock (total : ZMod 97) :
    ∑ candidate, (97 * answerClock (candidate - total) - 1) = 0 := by
  have moved := Equiv.sum_comp (Equiv.subRight total) answerClock
  simp only [Equiv.subRight_apply] at moved
  rw [sum_sub_distrib, ← mul_sum, moved]
  simp [answerClock, ZMod.card]

lemma sum_silentAt (first second : ZMod 97) : ∑ candidate, silentAt first second candidate = 0 := by
  by_cases origin : (first, second) = (0, 0)
  · simp [silentAt, origin]
  · simp only [silentAt, ite_eq_right origin, sum_answerClock]

lemma rightOn_silentAt {first second : ZMod 97} (seen : (first, second) ≠ (0, 0)) :
    RightOn silentAt first second := fun candidate wrong => by
  simp only [silentAt, ite_eq_right seen, answerClock, sub_self, sub_ne_zero.mpr wrong, ite_true,
    ite_false]
  norm_num

/-- The seen pairs are lifted by exactly the clock's value times the hidden pairs to a seen one. -/
lemma seenLift_silentAt : clockPart silentAt 0 0 0 *
    ((({(0, 0)}ᶜ : Finset (ZMod 97 × ZMod 97))ᶜ).card /
      ({(0, 0)}ᶜ : Finset (ZMod 97 × ZMod 97)).card) = seenLift silentAt {(0, 0)}ᶜ := by
  have mean := mean_answer_hidden (table := silentAt) hidden_origin seen_origin
  have count_hidden : ((({(0, 0)}ᶜ : Finset (ZMod 97 × ZMod 97))ᶜ).card : ℝ) ≠ 0 :=
    Nat.cast_ne_zero.mpr hidden_origin.card_ne_zero
  have count_seen : (({(0, 0)}ᶜ : Finset (ZMod 97 × ZMod 97)).card : ℝ) ≠ 0 :=
    Nat.cast_ne_zero.mpr seen_origin.card_ne_zero
  have none : ∑ pair ∈ ({(0, 0)}ᶜ : Finset (ZMod 97 × ZMod 97))ᶜ,
      silentAt pair.1 pair.2 (pair.1 + pair.2) = 0 := by
    rw [compl_compl, sum_singleton]
    simp [silentAt]
  rw [none, zero_div, eq_comm, sub_eq_zero] at mean
  rw [mean]
  field_simp

example :=
  haveI : Fact (1 < 97) := ⟨by decide⟩
  exists_hidden_not_rightOn hidden_origin seen_origin sum_silentAt seenLift_silentAt.le

example :=
  haveI : Fact (1 < 97) := ⟨by decide⟩
  pos_of_rightOn (sum_silentAt 0 1) (rightOn_silentAt (by decide))

end Transformer.TwoBases
