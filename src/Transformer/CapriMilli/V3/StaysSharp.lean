module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Transformer.CapriMilli.V3.StaysTwin

/-!
# What the loss alone cannot tell: a wrong triple just above the threshold

Source: `experiments/capri_milli_mixed/src/model.rs`, the network of the ten seeds of
`experiments/capri_milli_convergence/task.md`, in real arithmetic; `StaysWrong` for the threshold
`log 2 / N` of the mean loss.

`StaysWrong` and `StaysWhile` find right answers through the mean loss alone, and for seven of the
ten seeds that loss is above `log 2 / N` even after the last update. Could a larger threshold serve?
Not for all weights and all sets of triples, if it is larger by a fiftieth: `twinTable` has a loss
within a fiftieth of `log 2 / N` on `N = 9121` seen triples and answers one of them wrong
(`exists_wrong_near_threshold`).

The example is small: all matrices of these weights are `0`, and the wrong answer is a tie between
the classes `0` and `1` at `(0, 1, 1)`. The program, which takes the first of the largest, is wrong
there too. These `9121` triples are not the seen ones of a seed, and for `N = 451632` nothing is
proved: whether a loss like that of the seven seeds, `4.5` to `4.9` times `log 2 / N`, leaves room
for a wrong answer on their seen half is open here. Nor does it say that such weights lie on the way
of a training.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Token rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (crossEntropy silu)

/-- The triple `(0, 1, 1)`, whose answer is `1`. -/
def tiedTriple : Question := ((0, 1), 1)

open scoped Classical in
/-- The triples with `a = 0` and `c` neither `0` nor `1`, and `tiedTriple`. -/
noncomputable def nearlyRightTriples : Finset Question :=
  insert tiedTriple (({0} ×ˢ Finset.univ) ×ˢ (Finset.univ \ {0, 1}))

theorem mem_nearlyRightTriples (question : Question) : question ∈ nearlyRightTriples ↔
    question = tiedTriple ∨ question.1.1 = 0 ∧ question.2 ≠ 0 ∧ question.2 ≠ 1 := by
  simp only [nearlyRightTriples, Finset.mem_insert, Finset.mem_product, Finset.mem_singleton,
    Finset.mem_univ, and_true, Finset.mem_sdiff, true_and, not_or, ne_eq]

theorem card_nearlyRightTriples : nearlyRightTriples.card = 9121 := by
  classical
  have away : tiedTriple ∉ (({0} ×ˢ Finset.univ) ×ˢ (Finset.univ \ {0, 1}) : Finset Question) := by
    simp [tiedTriple]
  have pair : ({0, 1} : Finset (ZMod 97)).card = 2 := by decide
  rw [nearlyRightTriples, Finset.card_insert_of_notMem (by convert away), Finset.card_product,
    Finset.card_product, Finset.card_singleton, Finset.card_univ, ZMod.card_units_eq_totient,
    Nat.totient_prime (by norm_num), Finset.card_univ_sdiff, ZMod.card, pair]

-- Lean would otherwise unfold the 9121 triples when it reads a proof of membership.
attribute [irreducible] nearlyRightTriples

private theorem large_logit : 100 ≤ 1 / (rowEps + 1 / 128) := by
  norm_num [rowEps]

attribute [local instance] Grokking.FlatSpectrum.DivisionSum.fact97 in
/-- For `a = 0` and a `c` with a row of its own the answer leads by over `100`. -/
theorem twinTable_leads {question : Question} (numerator : question.1.1 = 0)
    (not_zero : question.2 ≠ 0) (not_one : question.2 ≠ 1) (token : Token trainedShape.toShape)
    (wrong : token ≠ residueToken (shape := trainedShape) (answer question)) :
    questionLogitsWith (shape := trainedShape) silu twinTable question token + 100 ≤
      questionLogitsWith (shape := trainedShape) silu twinTable question
        (residueToken (answer question)) := by
  have right : answer question = question.2 := by simp [answer, numerator]
  rw [right] at wrong ⊢
  have keeps : twin (residueToken (shape := trainedShape) question.2) = residueToken question.2 :=
    ite_eq_right fun same => not_one (residueToken_injective same)
  have apart : twin token ≠ twin (residueToken (shape := trainedShape) question.2) := by
    rw [keeps, twin]
    split_ifs
    · exact fun same => not_zero (residueToken_injective same).symm
    · exact wrong
  rw [questionLogitsWith_twinTable, questionLogitsWith_twinTable, ite_eq_right apart,
    ite_eq_left rfl, zero_add]
  exact large_logit

attribute [local instance] Grokking.FlatSpectrum.DivisionSum.fact97 in
/-- At `(0, 1, 1)` the classes `0` and `1` have the same logit, and the others are below. -/
theorem twinTable_tie : questionLogitsWith (shape := trainedShape) silu twinTable tiedTriple
      (residueToken 0) = questionLogitsWith (shape := trainedShape) silu twinTable tiedTriple
        (residueToken (answer tiedTriple)) ∧
    ∀ token, token ≠ residueToken (shape := trainedShape) (answer tiedTriple) →
      token ≠ residueToken 0 →
        questionLogitsWith (shape := trainedShape) silu twinTable tiedTriple token + 100 ≤
          questionLogitsWith (shape := trainedShape) silu twinTable tiedTriple
            (residueToken (answer tiedTriple)) := by
  have right : answer tiedTriple = 1 := by simp [answer, tiedTriple]
  have second : tiedTriple.2 = 1 := rfl
  have one : twin (residueToken (shape := trainedShape) 1) =
      residueToken (shape := trainedShape) 0 := ite_eq_left rfl
  have zero : twin (residueToken (shape := trainedShape) 0) =
      residueToken (shape := trainedShape) 0 := by
    rw [twin]
    split_ifs <;> rfl
  simp only [right, questionLogitsWith_twinTable, second, one, zero, ite_true, true_and]
  intro token not_one not_zero
  rw [ite_eq_right (by rw [twin, ite_eq_right not_one]; exact not_zero), zero_add]
  exact large_logit

attribute [local instance] Grokking.FlatSpectrum.DivisionSum.fact97 in
/-- **A loss within a fiftieth of `log 2 / N` leaves room for a wrong answer**: for the network of
the seeds some weights of size at most `1`, on some `N = 9121` triples, have a mean loss of at most
`(1 + 1 / 50) log 2 / N` and answer exactly one of the triples wrong. The wrong answer is a tie of
two classes, and all matrices of these weights are zero. So a condition on the mean loss alone that
serves all weights and all sets of triples cannot let this much pass. For other sets, the seen half
of a seed among them, this says nothing. -/
theorem exists_wrong_near_threshold : ∃ (weights : Weights trainedShape) (seen : Finset Question),
    (∀ coordinate, |weights coordinate| ≤ 1) ∧ seen.card = 9121 ∧
      meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 weights) ≤
        (1 + 1 / 50) * (Real.log 2 / seen.card) ∧
      (wrongTriples (shape := trainedShape) silu seen weights).card = 1 := by
  have small : Real.exp (-100) ≤ 1 / 10 ^ 9 := by
    have large : (2 : ℝ) ^ 100 ≤ Real.exp 100 := by
      rw [show (100 : ℝ) = (100 : ℕ) * 1 by norm_num, Real.exp_natCast_mul]
      exact pow_le_pow_left₀ two_pos.le (by linarith [Real.add_one_le_exp (1 : ℝ)]) _
    rw [Real.exp_neg, inv_eq_one_div]
    exact one_div_le_one_div_of_le (by norm_num) ((by norm_num : (10 : ℝ) ^ 9 ≤ 2 ^ 100).trans
      large)
  have classes : (Fintype.card (Token trainedShape.toShape) : ℝ) = 97 := by
    exact_mod_cast Fintype.card_fin 97
  obtain ⟨tie, below⟩ := twinTable_tie
  have different : residueToken (shape := trainedShape) 0 ≠ residueToken (answer tiedTriple) :=
    fun same => absurd (residueToken_injective same) (by simp [answer, tiedTriple])
  have cost (question : Question) (member : question ∈ nearlyRightTriples) :
      crossEntropy (questionLogitsWith (shape := trainedShape) silu twinTable question)
        (residueToken (answer question)) ≤
          (if question = tiedTriple then Real.log 2 else 0) + 1 / 10 ^ 6 := by
    split_ifs with here
    · subst here
      have loss_le := crossEntropy_le_of_tie different tie below
      rw [classes] at loss_le
      linarith
    · obtain ⟨numerator, not_zero, not_one⟩ :=
        ((mem_nearlyRightTriples question).1 member).resolve_left here
      have loss_le := crossEntropy_le_of_margin (twinTable_leads numerator not_zero not_one)
      rw [classes] at loss_le
      linarith
  refine ⟨twinTable, nearlyRightTriples, abs_twinTable_le, card_nearlyRightTriples, ?_, ?_⟩
  · have total := Finset.sum_le_sum cost
    rw [Finset.sum_add_distrib, Finset.sum_ite_eq', ite_eq_left ((mem_nearlyRightTriples _).2
      (Or.inl rfl)), Finset.sum_const, card_nearlyRightTriples, nsmul_eq_mul] at total
    rw [meanLossWith, Landscape.Neural.meanCrossEntropy, card_nearlyRightTriples, mul_div_assoc',
      div_le_div_iff_of_pos_right (by norm_num)]
    have := Real.log_two_gt_d9
    refine total.trans ?_
    norm_num
    linarith
  · rw [Finset.card_eq_one]
    refine ⟨tiedTriple, Finset.ext fun question => ?_⟩
    rw [mem_wrongTriples, Finset.mem_singleton]
    constructor
    · rintro ⟨member, wrong⟩
      by_contra other
      obtain ⟨numerator, not_zero, not_one⟩ :=
        ((mem_nearlyRightTriples question).1 member).resolve_left other
      exact wrong fun token away => lt_of_lt_of_le (by linarith)
        (twinTable_leads numerator not_zero not_one token away)
    · rintro rfl
      exact ⟨(mem_nearlyRightTriples _).2 (Or.inl rfl), fun right => (right _ different).ne tie⟩

/-! The witness of `twinTable_leads`: the triple `(0, 1, 5)`. -/

example := twinTable_leads (question := ((0, 1), 5)) rfl (by decide) (by decide)

end Transformer.CapriMilli.V3
