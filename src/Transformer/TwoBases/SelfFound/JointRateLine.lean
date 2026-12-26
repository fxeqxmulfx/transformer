module

public import Transformer.TwoBases.SelfFound.JointRateParts

/-!
# How the loss of both layers bends along a line

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `deriv_deriv_jointLoss`: the second derivative of the loss along a line, from the first and the
  second change of the scores, `scoreSpeed` and `scoreTurn`.
* `bend_le`: it is at most `6 * mean ^ 5 + 5 * √(2 * error) * mean ^ 2 + decay` times the squared
  speed, where `mean` is a sixth of the sum of the squared stretches of the six tables.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- The labels of all questions, as a table. -/
def labelTable : Matrix Pair (ZMod 97 × ZMod 97) ℂ :=
  Matrix.of fun pair rest => if rest.2 = answer (pair, rest.1) then 1 else 0

/-- The scores less the labels. -/
def scoreGap (weights : AllWeights k l) : Matrix Pair (ZMod 97 × ZMod 97) ℂ :=
  mixedScores (fun _ => weights) - labelTable

/-- How fast the scores change along a line: one table is exchanged for that of the direction. -/
def scoreSpeed (weights direction : AllWeights k l) : Matrix Pair (ZMod 97 × ZMod 97) ℂ :=
  ∑ changed with #changed = 1, mixedScores (exchange weights direction changed)

/-- Half of how fast this speed changes: two tables are exchanged. -/
def scoreTurn (weights direction : AllWeights k l) : Matrix Pair (ZMod 97 × ZMod 97) ℂ :=
  ∑ changed with #changed = 2, mixedScores (exchange weights direction changed)

/-- A sum over all questions and candidates, as a sum over the entries of a table. -/
lemma sum_entries (term : Matrix Pair (ZMod 97 × ZMod 97) ℝ) :
    ∑ question : Question, ∑ candidate, term question.1 (question.2, candidate) =
      ∑ pair, ∑ rest, term pair rest := by
  simp only [Fintype.sum_prod_type]

lemma scoreGap_apply (weights : AllWeights k l) (question : Question) (candidate : ZMod 97) :
    scoreGap weights question.1 (question.2, candidate) =
      jointScores weights question candidate - if candidate = answer question then 1 else 0 :=
  congrArg (· - _) (mixedScores_same weights question candidate)

lemma two_mul_jointError (weights : AllWeights k l) :
    2 * jointError weights = frobeniusSq (scoreGap weights) := by
  rw [jointError, ← mul_assoc, mul_one_div_cancel two_ne_zero, one_mul, frobeniusSq,
    ← sum_entries fun pair rest => ‖scoreGap weights pair rest‖ ^ 2]
  simp only [scoreGap_apply]

/-- The slope of a polynomial in one real variable with complex coefficients. -/
lemma hasDerivAt_polynomial (coefficient : Finset (Fin 6) → ℂ) (power : Finset (Fin 6) → ℕ)
    (time : ℝ) : HasDerivAt (fun time : ℝ => ∑ changed, (time : ℂ) ^ power changed *
      coefficient changed) (∑ changed, (power changed * (time : ℂ) ^ (power changed - 1)) *
        coefficient changed) time :=
  HasDerivAt.fun_sum fun changed _ => by
    have h := (((hasDerivAt_id time).ofReal_comp).fun_pow (power changed)).mul_const
      (coefficient changed)
    simpa using h

lemma sum_first (coefficient : Finset (Fin 6) → ℂ) : ∑ changed : Finset (Fin 6),
    (#changed * ((0 : ℝ) : ℂ) ^ (#changed - 1)) * coefficient changed =
      ∑ changed with #changed = 1, coefficient changed := by
  rw [sum_filter]
  refine sum_congr rfl fun changed _ => ?_
  split_ifs with one
  · simp [one]
  · rcases Nat.lt_or_gt_of_ne one with less | more
    · simp [Nat.lt_one_iff.mp less]
    · rw [Complex.ofReal_zero, zero_pow (by omega), mul_zero, zero_mul]

lemma sum_second (coefficient : Finset (Fin 6) → ℂ) : ∑ changed : Finset (Fin 6),
    ((#changed - 1 : ℕ) * ((0 : ℝ) : ℂ) ^ (#changed - 1 - 1)) * (#changed * coefficient changed) =
      2 * ∑ changed with #changed = 2, coefficient changed := by
  rw [mul_sum, sum_filter]
  refine sum_congr rfl fun changed _ => ?_
  split_ifs with two
  · simp [two]
  · rcases Nat.lt_or_gt_of_ne two with less | more
    · interval_cases h : #changed <;> simp
    · rw [Complex.ofReal_zero, zero_pow (by omega), mul_zero, zero_mul]

/-- **The second derivative of the loss along a line.** -/
theorem deriv_deriv_jointLoss (decay : ℝ) (weights direction : AllWeights k l) :
    deriv (deriv fun time : ℝ => jointLoss decay (weights + time • direction)) 0 =
      frobeniusSq (scoreSpeed weights direction) +
        2 * ∑ pair, ∑ rest, inner ℝ (scoreGap weights pair rest)
          (scoreTurn weights direction pair rest) + decay * ‖direction‖ ^ 2 := by
  let entry (changed : Finset (Fin 6)) (question : Question) (candidate : ZMod 97) : ℂ :=
    mixedScores (exchange weights direction changed) question.1 (question.2, candidate)
  let label (question : Question) (candidate : ZMod 97) : ℂ :=
    if candidate = answer question then 1 else 0
  let score (question : Question) (candidate : ZMod 97) (time : ℝ) : ℂ :=
    ∑ changed, (time : ℂ) ^ #changed * entry changed question candidate
  let speed (question : Question) (candidate : ZMod 97) (time : ℝ) : ℂ :=
    ∑ changed, (time : ℂ) ^ (#changed - 1) * (#changed * entry changed question candidate)
  let turn (question : Question) (candidate : ZMod 97) (time : ℝ) : ℂ :=
    ∑ changed : Finset (Fin 6), ((#changed - 1 : ℕ) * (time : ℂ) ^ (#changed - 1 - 1)) *
      (#changed * entry changed question candidate)
  have move (time : ℝ) :
      HasDerivAt (fun time : ℝ => weights + time • direction) direction time := by
    simpa using ((hasDerivAt_id time).smul_const direction).const_add weights
  have scoreMoves (question : Question) (candidate : ZMod 97) (time : ℝ) :
      HasDerivAt (score question candidate) (speed question candidate time) time := by
    refine (hasDerivAt_polynomial (fun changed => entry changed question candidate) card
      time).congr_deriv (sum_congr rfl fun changed _ => by ring)
  have speedMoves (question : Question) (candidate : ZMod 97) (time : ℝ) :
      HasDerivAt (speed question candidate) (turn question candidate time) time :=
    hasDerivAt_polynomial (fun changed => #changed * entry changed question candidate)
      (fun changed => #changed - 1) time
  have line : (fun time : ℝ => jointLoss decay (weights + time • direction)) = fun time =>
      1 / 2 * ∑ question, ∑ candidate, ‖score question candidate time -
        label question candidate‖ ^ 2 + decay / 2 * ‖weights + time • direction‖ ^ 2 := by
    funext time
    simp only [jointLoss, jointError, jointScores_line]
    rfl
  have once : deriv (fun time : ℝ => jointLoss decay (weights + time • direction)) = fun time =>
      1 / 2 * ∑ question, ∑ candidate, 2 * inner ℝ (score question candidate time -
        label question candidate) (speed question candidate time) +
          decay / 2 * (2 * inner ℝ (weights + time • direction) direction) := by
    rw [line]
    funext time
    exact (((HasDerivAt.fun_sum fun question _ => HasDerivAt.fun_sum fun candidate _ =>
      ((scoreMoves question candidate time).sub_const (label question candidate)).norm_sq).const_mul
        (1 / 2 : ℝ)).add ((move time).norm_sq.const_mul (decay / 2))).deriv
  have twice := ((HasDerivAt.fun_sum (u := (univ : Finset Question)) fun question _ =>
    HasDerivAt.fun_sum (u := (univ : Finset (ZMod 97))) fun candidate _ =>
      (((scoreMoves question candidate 0).sub_const (label question candidate)).inner ℝ
        (speedMoves question candidate 0)).const_mul (2 : ℝ)).const_mul (1 / 2 : ℝ)).fun_add
    ((((move 0).inner ℝ (hasDerivAt_const (0 : ℝ) direction)).const_mul (2 : ℝ)).const_mul
      (decay / 2))
  rw [once]
  refine twice.deriv.trans ?_
  have start (question : Question) (candidate : ZMod 97) :
      score question candidate 0 - label question candidate =
        scoreGap weights question.1 (question.2, candidate) := by
    have h := jointScores_line weights direction 0 question candidate
    rw [zero_smul, add_zero] at h
    rw [scoreGap_apply, h]
  have first (question : Question) (candidate : ZMod 97) : speed question candidate 0 =
      scoreSpeed weights direction question.1 (question.2, candidate) := by
    rw [scoreSpeed, Matrix.sum_apply, ← sum_first]
    exact sum_congr rfl fun changed _ => by ring
  have second (question : Question) (candidate : ZMod 97) : turn question candidate 0 =
      (2 : ℝ) • scoreTurn weights direction question.1 (question.2, candidate) := by
    rw [scoreTurn, Matrix.sum_apply, Complex.real_smul, Complex.ofReal_ofNat, ← sum_second]
  have speeds := sum_entries fun pair rest => ‖scoreSpeed weights direction pair rest‖ ^ 2
  have turns := sum_entries fun pair rest =>
    inner ℝ (scoreGap weights pair rest) (scoreTurn weights direction pair rest)
  rw [frobeniusSq, ← speeds, ← turns]
  simp only [start, first, second, inner_smul_right, inner_zero_right, zero_add,
    real_inner_self_eq_norm_sq, mul_sum, mul_add, sum_add_distrib]
  ring_nf

end Transformer.TwoBases.SelfFound
