module

public import Transformer.TwoBases.TwoRoads.NeverAsked

/-!
# Which half is learnt by rote: what each road says about what it never saw

Source: `experiments/capri_milli_convergence/tracks/roads.md`, *Which half is by rote*. On the
common road the hidden pairs `(x, c)` stay wrong and the divisions `a / b` left out of training come
right; on the other road it is the other way round, 1% of the left-out divisions are right.

One road by itself, with any number of units, is trained against the plain labels of some questions,
with half the squared error and a positive weight decay (`seenLoss`). This is another network than
that of `networkLoss`: there is no second road and the guess of the standstill is not given.

* `common_silent`: let a pair of a quotient and a summand be hidden, so that no seen question has
  it. At every critical point the table of the sums is `0` at the entry of its answer, in each unit.
  So the common road gives that answer the score `0`.
* `other_silent`: let a pair `(a, b)` be left out, so that no seen question has it. At every
  critical point the table of the divisions is `0` there, in each unit. So the other road gives
  every answer to a question with this division the score `0`.

The reason is the same in both: the seen questions only push such an entry down, and so does the
weight decay. It is a statement on critical points and not on the way to them.

**What this does not say.** It is about the half with the table. That the half with the rows
answers what is hidden from it is seen in the runs and not proved here. With both roads in one
network the other road may answer what one is silent on. A score `0` for the right answer is a wrong
answer only if another candidate has a larger score. `RoteReal` has critical points other than `0`.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question answer fact97)
open Transformer.TwoBases.Standstill (label)

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

/-- The entries of the table of the sums at one pair of `c` and the candidate, in all units. -/
def sumEntries (weights : CommonWeights k) (place : ZMod 97 × ZMod 97) : CommonWeights k :=
  WithLp.toLp 2 fun
    | (which, .inr (.inr pair)) => if pair = place then thirdPart weights which pair else 0
    | _ => 0

/-- The entries of the table of the divisions at one pair, in all units. -/
def divisionEntries (weights : OtherWeights l) (place : Pair) : OtherWeights l :=
  WithLp.toLp 2 fun
    | (which, .inl pair) => if pair = place then firstPart weights which pair else 0
    | _ => 0

/-- **The common road is silent on a hidden sum.** The pair of `quotient` and `summand` is hidden:
no seen question with this summand has this quotient. At every critical point of the loss, with a
positive weight decay, the table of the sums has the entry `0` at the answer, in every unit, and the
right answer to each hidden question has the score `0`. -/
theorem common_silent {seen : Finset Question} {decay : ℝ} (decay_pos : 0 < decay)
    {quotient summand : ZMod 97} (hidden : ∀ question ∈ seen, question.2 = summand →
      question.1.1 / (question.1.2 : ZMod 97) ≠ quotient) {weights : CommonWeights k}
    (critical : HasFDerivAt (seenLoss commonScores seen decay) (0 : CommonWeights k →L[ℝ] ℝ)
      weights) : (∀ which, thirdPart weights which (summand, quotient + summand) = 0) ∧
        ∀ pair : Pair, pair.1 / (pair.2 : ZMod 97) = quotient →
          commonScores weights ((pair, summand), answer (pair, summand)) = 0 := by
  set place := (summand, quotient + summand) with place_eq
  have entry (here : k × (ZMod 97 ⊕ (ZMod 97)ˣ ⊕ (ZMod 97 × ZMod 97))) :
      sumEntries weights place here = 0 ∨ sumEntries weights place here = weights here := by
    rcases here with ⟨unit, numerator | denominator | pair⟩
    · exact Or.inl rfl
    · exact Or.inl rfl
    · by_cases same : pair = place
      · exact Or.inr (ite_eq_left same)
      · exact Or.inl (ite_eq_right same)
  have third (step : ℝ) (which : k) (pair : ZMod 97 × ZMod 97) :
      thirdPart (weights + step • sumEntries weights place) which pair =
        thirdPart weights which pair + step *
          if pair = place then thirdPart weights which pair else 0 := rfl
  have first (step : ℝ) (which : k) (numerator : ZMod 97) :
      firstPart (weights + step • sumEntries weights place) which numerator =
        firstPart weights which numerator := by
    change firstPart weights which numerator + step * 0 = _
    ring
  have second (step : ℝ) (which : k) (denominator : (ZMod 97)ˣ) :
      secondPart (weights + step • sumEntries weights place) which denominator =
        secondPart weights which denominator := by
    change secondPart weights which denominator + step * 0 = _
    ring
  have zero := eq_zero_of_never_asked decay_pos entry
    (fun question candidate => (question.2, candidate) = place)
    (fun question candidate here step => by
      rw [commonScores_apply, commonScores_apply, mul_sum]
      refine sum_congr rfl fun which _ => ?_
      rw [first, second, third, ite_eq_left here]
      ring) (fun question candidate here step => by
      rw [commonScores_apply, commonScores_apply]
      refine sum_congr rfl fun which _ => ?_
      rw [first, second, third, ite_eq_right here]
      ring) (fun question member candidate here => by
      obtain ⟨same, right⟩ := Prod.mk.inj here
      refine ite_eq_right fun equal => hidden question member same ?_
      rw [equal, answer, same] at right
      exact add_right_cancel right) critical
  have silent (which : k) : thirdPart weights which place = 0 := by
    have read := congrArg (fun way : CommonWeights k => way (which, .inr (.inr place))) zero
    exact (ite_eq_left (rfl : place = place)).symm.trans read
  refine ⟨silent, fun pair same => ?_⟩
  rw [commonScores_apply]
  refine sum_eq_zero fun which _ => ?_
  have spot : (summand, answer (pair, summand)) = place := by rw [answer, same]
  rw [spot, silent, mul_zero]

/-- **The other road is silent on a division that it never saw.** No seen question has the pair
`place`. At every critical point of the loss, with a positive weight decay, the table of the
divisions has the entry `0` there, in every unit, and every answer to a question with this division
has the score `0`. -/
theorem other_silent {seen : Finset Question} {decay : ℝ} (decay_pos : 0 < decay) {place : Pair}
    (hidden : ∀ question ∈ seen, question.1 ≠ place) {weights : OtherWeights l}
    (critical : HasFDerivAt (seenLoss otherScores seen decay) (0 : OtherWeights l →L[ℝ] ℝ)
      weights) : (∀ which, firstPart weights which place = 0) ∧
        ∀ summand candidate, otherScores weights ((place, summand), candidate) = 0 := by
  have entry (here : l × (Pair ⊕ ZMod 97 ⊕ ZMod 97)) :
      divisionEntries weights place here = 0 ∨
        divisionEntries weights place here = weights here := by
    rcases here with ⟨unit, pair | summand | candidate⟩
    · by_cases same : pair = place
      · exact Or.inr (ite_eq_left same)
      · exact Or.inl (ite_eq_right same)
    · exact Or.inl rfl
    · exact Or.inl rfl
  have first (step : ℝ) (which : l) (pair : Pair) :
      firstPart (weights + step • divisionEntries weights place) which pair =
        firstPart weights which pair + step *
          if pair = place then firstPart weights which pair else 0 := rfl
  have second (step : ℝ) (which : l) (summand : ZMod 97) :
      secondPart (weights + step • divisionEntries weights place) which summand =
        secondPart weights which summand := by
    change secondPart weights which summand + step * 0 = _
    ring
  have third (step : ℝ) (which : l) (candidate : ZMod 97) :
      thirdPart (weights + step • divisionEntries weights place) which candidate =
        thirdPart weights which candidate := by
    change thirdPart weights which candidate + step * 0 = _
    ring
  have zero := eq_zero_of_never_asked decay_pos entry (fun question _ => question.1 = place)
    (fun question candidate here step => by
      rw [otherScores_apply, otherScores_apply, mul_sum]
      refine sum_congr rfl fun which _ => ?_
      rw [first, second, third, ite_eq_left here]
      ring) (fun question candidate here step => by
      rw [otherScores_apply, otherScores_apply]
      refine sum_congr rfl fun which _ => ?_
      rw [first, second, third, ite_eq_right here]
      ring) (fun question member _ here => absurd here (hidden question member)) critical
  have silent (which : l) : firstPart weights which place = 0 := by
    have read := congrArg (fun way : OtherWeights l => way (which, .inl place)) zero
    exact (ite_eq_left (rfl : place = place)).symm.trans read
  refine ⟨silent, fun summand candidate => ?_⟩
  rw [otherScores_apply]
  refine sum_eq_zero fun which _ => ?_
  rw [silent, zero_mul, zero_mul]

end Transformer.TwoBases.TwoRoads
