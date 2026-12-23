module

public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring
public import Transformer.TwoBases.ConditionTilt

/-!
# The clock's share of the scores

Source: `experiments/capri_milli_mixed/README.md`, § *Reading a trained model*: the scores "less
each triple's mean" (`centredScores`), and the clock's "share of the scores' mean square"
(`clockShare` of those). The identities are proved here; no number of that file is used.

* `clockMean_centredScores_sub`, `clockRest_centredScores_sub`: centring changes neither the gaps
  of the clock nor how far the rest of a candidate is from that of the answer, so
  `right_of_rest_sub_lt` and `right_of_seen_margin` ask the same of the README's scores as of the
  raw ones.
* `sum_sq_eq`: the squares of the scores are those of the clock and those of the rest, added.
  So the share is between 0 and 1, and the rest has `1 − share` of the squares
  (`one_sub_clockShare_mul`).
* `clockShare_clock`: scores that are a clock have the share 1.

Every part of the README's ledger that is no clock is in the rest here, whatever it is made of.
`ConditionErrors` bounds the wrong answers by the share and by the clock's gap, and shows that the
share alone does not tell whether the answers are right.
-/

@[expose] public section

namespace Transformer.TwoBases

open Finset

variable {Question Residue : Type*} [Fintype Residue] {answer : Question → Residue}
  {scores : Question → Residue → ℝ}

/-- The scores less their mean over the candidates, question by question. -/
noncomputable def centredScores (scores : Question → Residue → ℝ) (question : Question)
    (candidate : Residue) : ℝ :=
  scores question candidate - (∑ other, scores question other) / Fintype.card Residue

/-- Centring changes no answer. -/
theorem rightAt_centredScores {question : Question} :
    RightAt answer (centredScores scores) question ↔ RightAt answer scores question := by
  simp only [RightAt, centredScores, sub_lt_sub_iff_right]

/-- The centred scores of a question sum to 0. -/
theorem sum_centredScores [Nonempty Residue] (scores : Question → Residue → ℝ)
    (question : Question) : ∑ candidate, centredScores scores question candidate = 0 := by
  simp only [centredScores, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul]
  rw [mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr Fintype.card_ne_zero), sub_self]

variable [AddCommGroup Residue] [Fintype Question]

/-- Centring changes no gap of the clock. -/
theorem clockMean_centredScores_sub (distance other : Residue) :
    clockMean answer (centredScores scores) distance -
        clockMean answer (centredScores scores) other =
      clockMean answer scores distance - clockMean answer scores other := by
  simp only [clockMean, centredScores, sum_sub_distrib, sub_div]
  ring

/-- Centring changes no difference of two rests of a question. -/
theorem clockRest_centredScores_sub (question : Question) (candidate other : Residue) :
    clockRest answer (centredScores scores) question candidate -
        clockRest answer (centredScores scores) question other =
      clockRest answer scores question candidate - clockRest answer scores question other := by
  have clock := clockMean_centredScores_sub (answer := answer) (scores := scores)
    (candidate - answer question) (other - answer question)
  simp only [clockRest, centredScores] at clock ⊢
  linarith

/-- The clock's share of the scores' squares over all questions and candidates. -/
noncomputable def clockShare (answer : Question → Residue) (scores : Question → Residue → ℝ) : ℝ :=
  (Fintype.card Question * ∑ distance, clockMean answer scores distance ^ 2) /
    ∑ question, ∑ candidate, scores question candidate ^ 2

/-- **The squares of the clock and of the rest add up to those of the scores.** -/
theorem sum_sq_eq (answer : Question → Residue) (scores : Question → Residue → ℝ) :
    ∑ question, ∑ candidate, scores question candidate ^ 2 =
      Fintype.card Question * ∑ distance, clockMean answer scores distance ^ 2 +
        ∑ question, ∑ candidate, clockRest answer scores question candidate ^ 2 := by
  have by_distance : ∀ values : Question → Residue → ℝ,
      ∑ question, ∑ candidate, values question candidate =
        ∑ distance, ∑ question, values question (answer question + distance) := fun values =>
    (sum_congr rfl fun question _ =>
      (Equiv.sum_comp (Equiv.addLeft (answer question)) _).symm).trans sum_comm
  rw [by_distance, by_distance, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun distance _ => ?_
  have balanced := sum_clockRest (answer := answer) (scores := scores) distance
  have square : ∀ question, scores question (answer question + distance) ^ 2 =
      clockMean answer scores distance ^ 2 +
        2 * clockMean answer scores distance *
          clockRest answer scores question (answer question + distance) +
        clockRest answer scores question (answer question + distance) ^ 2 := fun question => by
    rw [clockRest_add]
    ring
  simp only [square, sum_add_distrib, ← mul_sum, balanced, mul_zero, add_zero, sum_const, card_univ,
    nsmul_eq_mul]

omit [AddCommGroup Residue] in
theorem sum_sq_pos {clock : Residue → ℝ} (nonzero : clock ≠ 0) :
    0 < ∑ distance, clock distance ^ 2 := by
  obtain ⟨distance, value⟩ := Function.ne_iff.mp nonzero
  exact sum_pos' (fun _ _ => sq_nonneg _) ⟨distance, mem_univ _, sq_pos_of_ne_zero value⟩

omit [AddCommGroup Residue] in
theorem sum_sq_nonneg (values : Question → Residue → ℝ) :
    0 ≤ ∑ question, ∑ candidate, values question candidate ^ 2 :=
  sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _

/-- The clock has its share of the squares. -/
theorem clockShare_mul (answer : Question → Residue) (scores : Question → Residue → ℝ) :
    clockShare answer scores * ∑ question, ∑ candidate, scores question candidate ^ 2 =
      Fintype.card Question * ∑ distance, clockMean answer scores distance ^ 2 := by
  rw [clockShare]
  refine div_mul_cancel_of_imp fun zero => ?_
  have parts := sum_sq_eq answer scores
  have rest := sum_sq_nonneg (clockRest answer scores)
  have clock : 0 ≤ (Fintype.card Question : ℝ) * ∑ distance, clockMean answer scores distance ^ 2 :=
    by positivity
  linarith

/-- **The rest has `1 − share` of the squares.** -/
theorem one_sub_clockShare_mul (answer : Question → Residue) (scores : Question → Residue → ℝ) :
    (1 - clockShare answer scores) * ∑ question, ∑ candidate, scores question candidate ^ 2 =
      ∑ question, ∑ candidate, clockRest answer scores question candidate ^ 2 := by
  rw [sub_mul, one_mul, clockShare_mul]
  linarith [sum_sq_eq answer scores]

/-- The share is between 0 and 1. -/
theorem clockShare_mem_Icc (answer : Question → Residue) (scores : Question → Residue → ℝ) :
    clockShare answer scores ∈ Set.Icc 0 1 := by
  rw [clockShare]
  refine ⟨div_nonneg (by positivity) (sum_sq_nonneg scores),
    div_le_one_of_le₀ ?_ (sum_sq_nonneg scores)⟩
  linarith [sum_sq_eq answer scores, sum_sq_nonneg (clockRest answer scores)]

/-- Scores that are a clock, not all 0, have the share 1. -/
theorem clockShare_clock [Nonempty Question] (answer : Question → Residue) {clock : Residue → ℝ}
    (nonzero : clock ≠ 0) :
    clockShare answer (fun question candidate => clock (candidate - answer question)) = 1 := by
  have parts := sum_sq_eq answer fun question candidate => clock (candidate - answer question)
  rw [clockRest_clock] at parts
  simp only [Pi.zero_apply, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, sum_const_zero,
    add_zero] at parts
  rw [clockShare, parts, div_self]
  rw [clockMean_clock]
  exact (mul_pos (Nat.cast_pos.mpr Fintype.card_pos) (sum_sq_pos nonzero)).ne'

omit [Fintype Question] in
/-- The candidates of a question are at all the distances from its answer, once each. -/
theorem sum_sub_answer (answer : Question → Residue) (question : Question) (values : Residue → ℝ) :
    ∑ candidate, values (candidate - answer question) = ∑ distance, values distance :=
  Equiv.sum_comp (Equiv.subRight (answer question)) values

omit [Fintype Question] in
/-- Centring scores that are a clock centres the clock. -/
theorem centredScores_clock (answer : Question → Residue) (clock : Residue → ℝ) :
    centredScores (fun question candidate => clock (candidate - answer question)) =
      fun question candidate =>
        (fun distance => clock distance - (∑ other, clock other) / Fintype.card Residue)
          (candidate - answer question) := by
  funext question candidate
  simp only [centredScores]
  rw [sum_sub_answer answer question clock]

/-! The witness: the clock that is 1 at the answer, on the pairs `(x, c)` modulo 97. -/

/-- The clock that is 1 at the answer and 0 elsewhere, modulo 97. -/
def answerClock (distance : ZMod 97) : ℝ := if distance = 0 then 1 else 0

lemma answerClock_ne_zero : answerClock ≠ 0 := fun zero => by
  simpa [answerClock] using congrFun zero 0

example := sum_sq_pos answerClock_ne_zero

example := clockShare_clock (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2) answerClock_ne_zero

end Transformer.TwoBases
