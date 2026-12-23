module

public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.ZMod.Basic
public import Mathlib.Tactic.Linarith

/-!
# When a clock with a rest answers every question

Source: `experiments/capri_milli_mixed/README.md`, § *Reading a trained model*: the additive clock
`F(q − s)` is "the mean over the triples of the candidate's score at each distance from the
answer", and what it leaves is the rest. The inequalities here are not in that file.

A model gives the candidate `q` of a question the score `scores question q`, over any finite set of
questions and any abelian group of candidates (`ZMod 97` for `a / b + c`). `clockMean` is the mean
of the scores at a distance `d` from the answer over all questions, `clockRest` the scores less it.

* `sum_clockRest`: at each distance the rest sums to 0 over the questions.
* `rightAt_iff`: a question is right exactly when the clock's gap `F(0) − F(d)` beats what the rest
  gives the candidate at `d` over the answer, for each `d ≠ 0`.
* `right_of_rest_sub_lt`: so a gap above what the rest gives any candidate over the answer is
  enough. `right_of_two_mul_lt`: a gap of more than twice the largest rest is, for every question
  at once, and two is the best constant (`exists_gap_eq_two_mul` in `ConditionTilt`).
* `margin_le_clockMean`, `clockMean_lt_of_right`: if every question is right, the clock is right.

These are conditions on the scores, so they can be checked on given weights, at the price of all
the scores. That is no less than the price of the answers themselves: what the conditions add is a
reason, two numbers that are enough. They do not say that training ends at such scores, and they
are not needed: every question can be right with a small gap and a large rest
(`exists_right_large_rest` in `ConditionTilt`).
-/

@[expose] public section

namespace Transformer.TwoBases

open Finset

variable {Question Residue : Type*}

/-- The question is answered right: its answer beats every other candidate. -/
def RightAt (answer : Question → Residue) (scores : Question → Residue → ℝ) (question : Question) :
    Prop :=
  ∀ candidate, candidate ≠ answer question →
    scores question candidate < scores question (answer question)

variable [AddCommGroup Residue]

/-- A question is right when the answer beats the candidate at each distance `d ≠ 0` from it. -/
theorem rightAt_iff_distance {answer : Question → Residue} {scores : Question → Residue → ℝ}
    {question : Question} : RightAt answer scores question ↔ ∀ distance, distance ≠ 0 →
      scores question (answer question + distance) < scores question (answer question) := by
  constructor
  · exact fun right distance nonzero => right _ (by simpa using nonzero)
  · intro right candidate wrong
    simpa using right (candidate - answer question) (sub_ne_zero.mpr wrong)

variable [Fintype Question]

/-- The clock of the scores: the mean over all questions of the score at a distance from the
answer. -/
noncomputable def clockMean (answer : Question → Residue) (scores : Question → Residue → ℝ)
    (distance : Residue) : ℝ :=
  (∑ question, scores question (answer question + distance)) / Fintype.card Question

/-- What the clock leaves of the scores. -/
noncomputable def clockRest (answer : Question → Residue) (scores : Question → Residue → ℝ)
    (question : Question) (candidate : Residue) : ℝ :=
  scores question candidate - clockMean answer scores (candidate - answer question)

variable {answer : Question → Residue} {scores : Question → Residue → ℝ}

theorem clockRest_add (question : Question) (distance : Residue) :
    clockRest answer scores question (answer question + distance) =
      scores question (answer question + distance) - clockMean answer scores distance := by
  rw [clockRest, add_sub_cancel_left]

theorem clockRest_answer (question : Question) :
    clockRest answer scores question (answer question) =
      scores question (answer question) - clockMean answer scores 0 := by
  rw [clockRest, sub_self]

/-- **At each distance from the answer the rest sums to 0 over the questions.** -/
theorem sum_clockRest (distance : Residue) :
    ∑ question, clockRest answer scores question (answer question + distance) = 0 := by
  simp only [clockRest_add, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, clockMean]
  rcases isEmpty_or_nonempty Question with empty | nonempty
  · simp
  · rw [mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr Fintype.card_ne_zero), sub_self]

/-- **A question is right exactly when the clock's gap beats the rest**: `F(0) − F(d)` is more than
what the rest gives the candidate at the distance `d` over the answer, for each `d ≠ 0`. -/
theorem rightAt_iff {question : Question} : RightAt answer scores question ↔
    ∀ candidate, candidate ≠ answer question →
      clockRest answer scores question candidate -
          clockRest answer scores question (answer question) <
        clockMean answer scores 0 - clockMean answer scores (candidate - answer question) := by
  refine forall₂_congr fun candidate _ => ?_
  rw [clockRest_answer, clockRest]
  constructor <;> intro lt <;> linarith

/-- If the rest gives no candidate more than `spread` over the answer, a clock's gap of more than
`spread` answers the question. A number added to all the scores of the question changes neither. -/
theorem right_of_rest_sub_lt {question : Question} {spread : ℝ}
    (below : ∀ candidate, clockRest answer scores question candidate -
      clockRest answer scores question (answer question) ≤ spread)
    (gap : ∀ distance, distance ≠ 0 →
      spread < clockMean answer scores 0 - clockMean answer scores distance) :
    RightAt answer scores question :=
  rightAt_iff.mpr fun candidate wrong =>
    (below candidate).trans_lt (gap _ (sub_ne_zero.mpr wrong))

/-- **A clock's gap of more than twice the largest rest answers every question.** -/
theorem right_of_two_mul_lt {delta : ℝ}
    (small : ∀ question candidate, |clockRest answer scores question candidate| ≤ delta)
    (gap : ∀ distance, distance ≠ 0 →
      2 * delta < clockMean answer scores 0 - clockMean answer scores distance)
    (question : Question) : RightAt answer scores question := by
  refine right_of_rest_sub_lt (fun candidate => ?_) gap
  linarith [(abs_le.mp (small question candidate)).2,
    (abs_le.mp (small question (answer question))).1]

/-- **If every question is right with a margin, the clock has it.** The clock's gap is the mean of
the questions' leads. -/
theorem margin_le_clockMean [Nonempty Question] {margin : ℝ} {distance : Residue}
    (right : ∀ question, margin ≤
      scores question (answer question) - scores question (answer question + distance)) :
    margin ≤ clockMean answer scores 0 - clockMean answer scores distance := by
  have count : (0 : ℝ) < Fintype.card Question := Nat.cast_pos.mpr Fintype.card_pos
  rw [clockMean, clockMean, ← sub_div, le_div_iff₀ count, ← sum_sub_distrib, mul_comm]
  simpa using card_nsmul_le_sum univ _ margin fun question _ => right question

/-- **If every question is right, the clock is right**: `F(0)` beats `F(d)` for each `d ≠ 0`. The
other way fails: `exists_gap_eq_two_mul` in `ConditionTilt` has a clock with a gap and a wrong
question. -/
theorem clockMean_lt_of_right [Nonempty Question]
    (right : ∀ question, RightAt answer scores question)
    {distance : Residue} (nonzero : distance ≠ 0) :
    clockMean answer scores distance < clockMean answer scores 0 := by
  have count : (0 : ℝ) < Fintype.card Question := Nat.cast_pos.mpr Fintype.card_pos
  refine div_lt_div_of_pos_right (sum_lt_sum_of_nonempty univ_nonempty fun question _ => ?_) count
  simpa using rightAt_iff_distance.mp (right question) distance nonzero

/-- The clock of scores that are a clock `F(q − answer)` is `F`. -/
theorem clockMean_clock [Nonempty Question] (answer : Question → Residue) (clock : Residue → ℝ) :
    clockMean answer (fun question candidate => clock (candidate - answer question)) = clock := by
  funext distance
  simp [clockMean]

/-- Scores that are a clock have no rest. -/
theorem clockRest_clock [Nonempty Question] (answer : Question → Residue) (clock : Residue → ℝ) :
    clockRest answer (fun question candidate => clock (candidate - answer question)) = 0 := by
  funext question candidate
  rw [clockRest, clockMean_clock, sub_self, Pi.zero_apply, Pi.zero_apply]

/-! The witnesses: the clock that is 1 at the answer and 0 elsewhere, on the pairs `(x, c)` modulo
97 with the answer `x + c`. -/

example : ∀ question : ZMod 97 × ZMod 97, RightAt (fun pair => pair.1 + pair.2)
    (fun pair candidate => if candidate - (pair.1 + pair.2) = 0 then 1 else 0) question :=
  right_of_two_mul_lt (delta := 1 / 4)
    (fun question candidate => by
      rw [clockRest_clock (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2)
        fun distance => if distance = 0 then 1 else 0]
      norm_num)
    fun distance nonzero => by
      rw [clockMean_clock (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2)
        fun distance => if distance = 0 then 1 else 0]
      norm_num [nonzero]

example : RightAt (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2)
    (fun pair candidate => if candidate - (pair.1 + pair.2) = 0 then 1 else 0) (3, 4) :=
  right_of_rest_sub_lt (spread := 0)
    (fun candidate => by
      rw [clockRest_clock (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2)
        fun distance => if distance = 0 then 1 else 0]
      simp)
    fun distance nonzero => by
      rw [clockMean_clock (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2)
        fun distance => if distance = 0 then 1 else 0]
      norm_num [nonzero]

example : clockMean (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2)
      (fun pair candidate => if candidate - (pair.1 + pair.2) = 0 then 1 else 0) 5 <
    clockMean (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2)
      (fun pair candidate => if candidate - (pair.1 + pair.2) = 0 then 1 else 0) 0 :=
  clockMean_lt_of_right (fun question candidate wrong => by simp [sub_eq_zero, wrong]) (by decide)

example : (1 : ℝ) ≤ clockMean (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2)
      (fun pair candidate => if candidate - (pair.1 + pair.2) = 0 then 1 else 0) 0 -
    clockMean (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2)
      (fun pair candidate => if candidate - (pair.1 + pair.2) = 0 then 1 else 0) 5 :=
  margin_le_clockMean fun question => by simp [show (5 : ZMod 97) ≠ 0 by decide]

end Transformer.TwoBases
