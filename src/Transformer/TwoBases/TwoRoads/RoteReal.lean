module

public import Transformer.TwoBases.TwoRoads.OneUnit
public import Transformer.TwoBases.TwoRoads.Rote

/-!
# The rote theorem has networks to speak of

Source: `experiments/capri_milli_convergence/tracks/roads.md`, *Which half is by rote*.

`Rote` says what a road does at a critical point. Here each road has critical points other than `0`,
for any seen questions and any weight decay below `1 / 3` (`exists_common_critical`,
`exists_other_critical`): the weights of the least loss. The two closed examples have one sum or one
division hidden and all other questions seen.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question answer fact97)
open Transformer.TwoBases.Standstill (label)

attribute [local instance] fact97

/-- A row or a table with a `1` at one place and `0` elsewhere. -/
def spike {index : Type*} [DecidableEq index] (here place : index) : ℝ :=
  if place = here then 1 else 0

lemma realSize_spike {index : Type*} [Fintype index] [DecidableEq index] (here : index) :
    realSize (spike here) = 1 := by
  simp only [realSize, spike, ite_pow, one_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
    zero_pow]
  rw [sum_ite_eq' univ, ite_eq_left (mem_univ _), Real.sqrt_one]

/-- The square of a unit with three such parts. -/
lemma norm_sq_spikes {unit first second third : Type*} [Fintype unit] [DecidableEq unit]
    [Fintype first] [Fintype second] [Fintype third] [DecidableEq first] [DecidableEq second]
    [DecidableEq third] (here : unit) (one : first) (two : second) (three : third) :
    ‖oneUnit here (spike one) (spike two) (spike three)‖ ^ 2 = 3 := by
  rw [norm_sq_oneUnit, realSize_spike, realSize_spike, realSize_spike]
  norm_num

/-- No weights have no scores. -/
lemma roadScores_zero {unit place first second third : Type*} [Fintype unit]
    (cut : place ≃ first × second × third) :
    roadScores cut (0 : RoadWeights unit first second third) = 0 := by
  simpa using roadScores_smul cut 0 (0 : RoadWeights unit first second third)

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **The common road has critical points other than `0`.** -/
theorem exists_common_critical [Nonempty k] {seen : Finset Question} (some_seen : seen.Nonempty)
    {decay : ℝ} (decay_pos : 0 < decay) (decay_small : decay < 1 / 3) :
    ∃ weights : CommonWeights k, weights ≠ 0 ∧
      HasFDerivAt (seenLoss commonScores seen decay) (0 : CommonWeights k →L[ℝ] ℝ) weights := by
  classical
  obtain ⟨question, member⟩ := some_seen
  refine exists_nonzero_critical (contDiff_roadScores commonCut) (roadScores_zero commonCut) member
    (good := oneUnit (Classical.arbitrary k) (spike question.1.1) (spike question.1.2)
      (spike (question.2, answer question))) (fun here candidate => ?_)
      (norm_sq_spikes _ _ _ _) decay_pos decay_small
  have scores : commonScores (oneUnit (Classical.arbitrary k) (spike question.1.1)
      (spike question.1.2) (spike (question.2, answer question))) (here, candidate) =
      spike question.1.1 here.1.1 * spike question.1.2 here.1.2 *
        spike (question.2, answer question) (here.2, candidate) :=
    congrArg (fun scores : Scores => scores (here, candidate)) (roadScores_oneUnit _ _ _ _ _)
  refine scores.trans ?_
  by_cases same : here = question
  · subst same
    simp only [spike, label, Prod.mk.injEq, true_and, ite_true, mul_one, one_mul]
  · rw [ite_eq_right same]
    simp only [spike, Prod.mk.injEq]
    split_ifs with one two three
    · exact absurd (Prod.ext (Prod.ext one two) three.1) same
    all_goals simp

/-- **The other road has critical points other than `0`.** -/
theorem exists_other_critical [Nonempty l] {seen : Finset Question} (some_seen : seen.Nonempty)
    {decay : ℝ} (decay_pos : 0 < decay) (decay_small : decay < 1 / 3) :
    ∃ weights : OtherWeights l, weights ≠ 0 ∧
      HasFDerivAt (seenLoss otherScores seen decay) (0 : OtherWeights l →L[ℝ] ℝ) weights := by
  classical
  obtain ⟨question, member⟩ := some_seen
  refine exists_nonzero_critical (contDiff_roadScores otherCut) (roadScores_zero otherCut) member
    (good := oneUnit (Classical.arbitrary l) (spike question.1) (spike question.2)
      (spike (answer question))) (fun here candidate => ?_)
      (norm_sq_spikes _ _ _ _) decay_pos decay_small
  have scores : otherScores (oneUnit (Classical.arbitrary l) (spike question.1)
      (spike question.2) (spike (answer question))) (here, candidate) =
      spike question.1 here.1 * spike question.2 here.2 *
        spike (answer question) candidate :=
    congrArg (fun scores : Scores => scores (here, candidate)) (roadScores_oneUnit _ _ _ _ _)
  refine scores.trans ?_
  by_cases same : here = question
  · subst same
    simp only [spike, label, ite_true, mul_one, one_mul]
  · rw [ite_eq_right same]
    simp only [spike]
    split_ifs with one two three
    · exact absurd (Prod.ext one two) same
    all_goals simp

/-- The set of what a condition allows. -/
lemma exists_seen {index : Type*} [Fintype index] (allowed : index → Prop) :
    ∃ seen : Finset index, ∀ here, here ∈ seen ↔ allowed here := by
  classical
  exact ⟨univ.filter allowed, fun here => by rw [mem_filter, and_iff_right (mem_univ here)]⟩

/-- All questions but those of the hidden sum `2 + 5` are seen. The common road has critical points
other than `0`, and there it gives the right answer `7` to `(2 / 1) + 5` the score `0`. -/
example : ∃ seen : Finset Question, (∀ question, question ∈ seen ↔
      ¬ (question.2 = 5 ∧ question.1.1 / (question.1.2 : ZMod 97) = 2)) ∧
    ∃ weights : CommonWeights (Fin 3), weights ≠ 0 ∧
      HasFDerivAt (seenLoss commonScores seen (1 / 100)) (0 : CommonWeights (Fin 3) →L[ℝ] ℝ)
        weights ∧ commonScores weights (((2, 1), 5), 7) = 0 := by
  obtain ⟨seen, allowed⟩ := exists_seen fun question : Question =>
    ¬ (question.2 = 5 ∧ question.1.1 / (question.1.2 : ZMod 97) = 2)
  have positive : (0 : ℝ) < 1 / 100 := by norm_num
  have small : (1 : ℝ) / 100 < 1 / 3 := by norm_num
  have zero_ne : (0 : ZMod 97) ≠ 5 := by decide
  obtain ⟨weights, other, critical⟩ := exists_common_critical (k := Fin 3)
    ⟨((0, 1), 0), (allowed _).2 fun both => zero_ne both.1⟩ positive small
  refine ⟨seen, allowed, weights, other, critical, ?_⟩
  have silent := (common_silent (quotient := 2) (summand := 5) positive
    (fun question member same equal => (allowed question).1 member ⟨same, equal⟩) critical).2 (2, 1)
      (by rw [Units.val_one, div_one])
  have right : answer ((2, 1), 5) = 7 := by
    rw [answer, Units.val_one, div_one]
    decide
  rwa [right] at silent

/-- All questions but those with the division `2 / 1` are seen. The other road has critical points
other than `0`, and there it gives every answer to `(2 / 1) + 5` the score `0`. -/
example : ∃ seen : Finset Question, (∀ question, question ∈ seen ↔ question.1 ≠ (2, 1)) ∧
    ∃ weights : OtherWeights (Fin 3), weights ≠ 0 ∧
      HasFDerivAt (seenLoss otherScores seen (1 / 100)) (0 : OtherWeights (Fin 3) →L[ℝ] ℝ)
        weights ∧ ∀ candidate, otherScores weights (((2, 1), 5), candidate) = 0 := by
  obtain ⟨seen, allowed⟩ := exists_seen fun question : Question => question.1 ≠ (2, 1)
  have positive : (0 : ℝ) < 1 / 100 := by norm_num
  have small : (1 : ℝ) / 100 < 1 / 3 := by norm_num
  have zero_ne : (0 : ZMod 97) ≠ 2 := by decide
  obtain ⟨weights, other, critical⟩ := exists_other_critical (l := Fin 3)
    ⟨((0, 1), 0), (allowed _).2 fun same => zero_ne (Prod.mk.inj same).1⟩ positive small
  exact ⟨seen, allowed, weights, other, critical, (other_silent positive
    (fun question member => (allowed question).1 member) critical).2 5⟩

end Transformer.TwoBases.TwoRoads
