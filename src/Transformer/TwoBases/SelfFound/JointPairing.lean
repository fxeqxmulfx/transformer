module

public import Transformer.TwoBases.SelfFound.SizeQuotientWaves
public import Transformer.TwoBases.SelfFound.TrainingSum

/-!
# What the labels say about a layer that a single unit reads

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `norm_labelPairing_le`: a function of `a` and `b`, times a function of `c`, times one of the
  answer, meets the labels by at most the largest amount of an additive wave of `a / b` in the
  first, times the sizes of the other two.
* `half_error_product`: the squared error of such a product of three functions.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

/-- A product of a function of `a` and `b`, one of `c` and one of the answer, summed over the right
answers of all questions. -/
def labelPairing (first : Pair → ℂ) (summand out : ZMod 97 → ℂ) : ℂ :=
  ∑ pair : Pair, ∑ c, first pair * summand c * out (pair.1 / (pair.2 : ZMod 97) + c)

/-- A function of the answer from its amounts of the waves. -/
lemma eq_sum_waves (function : ZMod 97 → ℂ) (y : ZMod 97) :
    function y = (97 : ℂ)⁻¹ * ∑ wave : AddChar (ZMod 97) ℂ,
      (∑ q, function q * wave q) * conj (wave y) := by
  have h : ∑ wave : AddChar (ZMod 97) ℂ, (∑ q, function q * wave q) * conj (wave y) =
      ∑ q, function q * if y = q then (97 : ℂ) else 0 := by
    simp only [sum_mul]
    rw [sum_comm]
    refine sum_congr rfl fun q _ => ?_
    have labels := sum_character_labels q 0 y
    simp only [AddChar.map_zero_eq_one, mul_one, add_zero, ZMod.card] at labels
    push_cast at labels
    rw [← labels, mul_sum]
    exact sum_congr rfl fun wave _ => by ring
  rw [h]
  simp only [mul_ite, mul_zero, sum_ite_eq, mem_univ, ite_true]
  rw [mul_comm (function y), inv_mul_cancel_left₀ (by norm_num)]

/-- The pairing with the labels, wave by wave. -/
lemma labelPairing_eq (first : Pair → ℂ) (summand out : ZMod 97 → ℂ) :
    labelPairing first summand out = (97 : ℂ)⁻¹ * ∑ wave : AddChar (ZMod 97) ℂ,
      (∑ pair : Pair, first pair * conj (wave (pair.1 / (pair.2 : ZMod 97)))) *
        ((∑ c, summand c * conj (wave c)) * ∑ q, out q * wave q) := by
  have term (pair : Pair) (c : ZMod 97) :
      first pair * summand c * out (pair.1 / (pair.2 : ZMod 97) + c) =
        ∑ wave : AddChar (ZMod 97) ℂ, (97 : ℂ)⁻¹ * (first pair *
          conj (wave (pair.1 / (pair.2 : ZMod 97))) * (summand c * conj (wave c) *
            ∑ q, out q * wave q)) := by
    rw [eq_sum_waves out, mul_sum, mul_sum]
    refine sum_congr rfl fun wave _ => ?_
    rw [AddChar.map_add_eq_mul, map_mul]
    ring
  rw [labelPairing, mul_sum]
  simp only [term]
  calc _ = ∑ pair : Pair, ∑ wave : AddChar (ZMod 97) ℂ, ∑ c, (97 : ℂ)⁻¹ * (first pair *
          conj (wave (pair.1 / (pair.2 : ZMod 97))) * (summand c * conj (wave c) *
            ∑ q, out q * wave q)) := sum_congr rfl fun pair _ => sum_comm
    _ = _ := by
      rw [sum_comm]
      refine sum_congr rfl fun wave _ => ?_
      rw [sum_mul, mul_sum]
      refine sum_congr rfl fun pair _ => ?_
      rw [sum_mul, mul_sum, mul_sum]

/-- **The labels are met by one wave at a time**: the pairing is at most the largest amount of a
wave of the quotient in the first function, times the sizes of the other two. -/
lemma norm_labelPairing_le {first : Pair → ℂ} {summand out : ZMod 97 → ℂ} {most : ℝ}
    (most_nonneg : 0 ≤ most) (amount_le : ∀ wave : AddChar (ZMod 97) ℂ,
      ‖∑ pair : Pair, first pair * conj (wave (pair.1 / (pair.2 : ZMod 97)))‖ ≤ most) :
    ‖labelPairing first summand out‖ ≤ most * (size summand * size out) := by
  rw [labelPairing_eq, norm_mul, norm_inv, Complex.norm_ofNat]
  have summandSquares : ∑ wave : AddChar (ZMod 97) ℂ, ‖∑ c, summand c * conj (wave c)‖ ^ 2 =
      97 * size summand ^ 2 := by
    have h := sum_norm_sq_character_sum fun c => conj (summand c)
    rw [size_sq_conj, ZMod.card] at h
    push_cast at h
    rw [← h]
    refine sum_congr rfl fun wave _ => ?_
    rw [← RCLike.norm_conj, map_sum]
    simp only [map_mul, Complex.conj_conj]
  have outSquares : ∑ wave : AddChar (ZMod 97) ℂ, ‖∑ q, out q * wave q‖ ^ 2 =
      97 * size out ^ 2 := by
    have h := sum_norm_sq_character_sum out
    rw [ZMod.card] at h
    exact_mod_cast h
  have schwarz : ∑ wave : AddChar (ZMod 97) ℂ, ‖∑ c, summand c * conj (wave c)‖ *
      ‖∑ q, out q * wave q‖ ≤ 97 * (size summand * size out) := by
    refine (Real.sum_mul_le_sqrt_mul_sqrt univ _ _).trans_eq ?_
    rw [summandSquares, outSquares, ← Real.sqrt_mul (by positivity)]
    rw [show 97 * size summand ^ 2 * (97 * size out ^ 2) = (97 * (size summand * size out)) ^ 2 by
      ring, Real.sqrt_sq (mul_nonneg (by norm_num)
        (mul_nonneg (zero_le_size _) (zero_le_size _)))]
  calc _ ≤ (97 : ℝ)⁻¹ * ∑ wave : AddChar (ZMod 97) ℂ,
        most * (‖∑ c, summand c * conj (wave c)‖ * ‖∑ q, out q * wave q‖) := by
        refine mul_le_mul_of_nonneg_left ((norm_sum_le _ _).trans (sum_le_sum fun wave _ => ?_))
          (by norm_num)
        rw [norm_mul, norm_mul]
        exact mul_le_mul_of_nonneg_right (amount_le wave) (by positivity)
    _ ≤ (97 : ℝ)⁻¹ * (most * (97 * (size summand * size out))) := by
        rw [← mul_sum]
        exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left schwarz most_nonneg)
          (by norm_num)
    _ = _ := by ring

/-- The squared error of a product of three functions against the labels of all questions. -/
lemma half_error_product (first : Pair → ℂ) (summand out : ZMod 97 → ℂ) :
    1 / 2 * ∑ question : Question, ∑ candidate : ZMod 97,
      ‖first question.1 * summand question.2 * out candidate -
        if candidate = answer question then 1 else 0‖ ^ 2 =
      1 / 2 * ((∑ pair : Pair, ‖first pair‖ ^ 2) * (size summand ^ 2 * size out ^ 2)) -
        (labelPairing first summand out).re + 1 / 2 * 903264 := by
  have term (z : ℂ) (right : Prop) [Decidable right] : ‖z - if right then 1 else 0‖ ^ 2 =
      ‖z‖ ^ 2 - 2 * (if right then z.re else 0) + if right then 1 else 0 := by
    rw [Complex.sq_norm, Complex.sq_norm, Complex.normSq_apply, Complex.normSq_apply]
    split_ifs
    · simp only [Complex.sub_re, Complex.sub_im, Complex.one_re, Complex.one_im]
      ring
    · simp
  have card : (Fintype.card Question : ℝ) = 903264 := by
    rw [Fintype.card_prod, Fintype.card_prod, ZMod.card, card_nonzero]
    norm_num
  simp only [term, sum_add_distrib, sum_sub_distrib, ← mul_sum, sum_ite_eq', mem_univ, ite_true,
    sum_const, card_univ, nsmul_eq_mul, mul_one, card]
  have squares : ∑ question : Question, ∑ candidate : ZMod 97,
      ‖first question.1 * summand question.2 * out candidate‖ ^ 2 =
      (∑ pair : Pair, ‖first pair‖ ^ 2) * (size summand ^ 2 * size out ^ 2) := by
    simp only [norm_mul, mul_pow, ← mul_sum]
    rw [← size_sq_eq_sum out, ← sum_mul, Fintype.sum_prod_type]
    simp only [← mul_sum]
    rw [← size_sq_eq_sum summand, ← sum_mul, mul_assoc]
  have right : ∑ question : Question,
      (first question.1 * summand question.2 * out (answer question)).re =
      (labelPairing first summand out).re := by
    rw [labelPairing, Complex.re_sum, Fintype.sum_prod_type]
    exact sum_congr rfl fun pair _ => (Complex.re_sum _ _).symm
  rw [squares, right]
  ring

end Transformer.TwoBases.SelfFound
