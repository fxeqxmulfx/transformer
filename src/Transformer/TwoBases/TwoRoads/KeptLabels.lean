module

public import Transformer.TwoBases.TwoRoads.CharacterShares
public import Transformer.TwoBases.TwoRoads.KeptFamilies

/-!
# What the labels keep, and what the part of them keeps that the guess misses

Source: `experiments/capri_milli_convergence/tracks/roads.md`: what each road costs. A tool of
`DecayPrice`.

* `label_keeps`: summed over the quotients and the differences the labels keep every function of the
  quotient, `9312` times. That is a family of 97.
* `missed_keeps`: what the guess of the standstill misses of them keeps every function that is `0`
  at `0` and adds up to `0`.
* `orthonormal_characterVector`: the 95 characters that are not constant are an orthonormal family
  of such functions.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open scoped ComplexConjugate
open Transformer.DirichletClocks (chi chi_zero sum_chi_mul_conj)
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question answer fact97)
open Transformer.TwoBases.Standstill (card_units guess label missed partSize)

attribute [local instance] fact97

/-- The labels keep every function of the quotient. -/
lemma label_keeps (vector : Quotients) (quotient : ZMod 97) :
    ∑ difference, blockSum (fun question candidate => (label question candidate : ℂ)) quotient
      difference * vector difference = 9312 * vector quotient := by
  simp only [blockSum_label, ite_mul, zero_mul, sum_ite_eq', mem_univ, ite_true]

/-- The table that the guess of the standstill leaves. -/
lemma blockSum_guess (quotient difference : ZMod 97) :
    blockSum (fun question candidate => (guess question candidate : ℂ)) quotient difference =
      if quotient = 0 then (if difference = 0 then 9312 else 0) else
        (if difference = 0 then 0 else 97) := by
  have term (denominator : (ZMod 97)ˣ) (summand : ZMod 97) :
      (guess ((quotient * denominator, denominator), summand) (difference + summand) : ℂ) =
        if quotient = 0 then (if difference = 0 then 1 else 0) else
          (if difference = 0 then 0 else 1 / 96) := by
    simp only [guess, mul_eq_zero, denominator.ne_zero, or_false, add_eq_right]
    split_ifs <;> simp
  simp only [blockSum, term, sum_const, card_univ, ZMod.card, card_units, nsmul_eq_mul]
  split_ifs <;> norm_num

/-- **What the guess misses keeps every function that is `0` at `0` and adds up to `0`.** -/
lemma missed_keeps {vector : Quotients} (zero : vector 0 = 0) (total : ∑ place, vector place = 0)
    (quotient : ZMod 97) : ∑ difference, blockSum (fun question candidate =>
      (missed question candidate : ℂ)) quotient difference * vector difference =
        9312 * vector quotient := by
  have apart (difference : ZMod 97) : blockSum (fun question candidate =>
      (missed question candidate : ℂ)) quotient difference =
        blockSum (fun question candidate => (label question candidate : ℂ)) quotient difference -
          blockSum (fun question candidate => (guess question candidate : ℂ)) quotient
            difference := by
    simp only [blockSum, missed, Complex.ofReal_sub, sum_sub_distrib]
  have none : ∑ difference, blockSum (fun question candidate => (guess question candidate : ℂ))
      quotient difference * vector difference = 0 := by
    have term (difference : ZMod 97) : blockSum (fun question candidate =>
        (guess question candidate : ℂ)) quotient difference * vector difference =
          if quotient = 0 then 0 else 97 * vector difference := by
      rw [blockSum_guess]
      by_cases here : difference = 0
      · simp [here, zero]
      · simp [here]
    rw [sum_congr rfl fun difference _ => term difference]
    split_ifs
    · exact sum_const_zero
    · rw [← mul_sum, total, mul_zero]
  simp only [apart, sub_mul, sum_sub_distrib, label_keeps, none, sub_zero]

/-- A character as a function of the quotient, of size `1`. -/
noncomputable def characterVector (character : ZMod 96) : Quotients :=
  WithLp.toLp 2 fun quotient => chi character quotient / √96

/-- **The 96 characters are an orthonormal family.** -/
lemma orthonormal_characterVector : Orthonormal ℂ characterVector := by
  classical
  have root : ((√96 : ℝ) : ℂ) * (√96 : ℝ) = 96 := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt (by norm_num)]
    norm_num
  refine orthonormal_iff_ite.2 fun first second => ?_
  have term (quotient : ZMod 97) : ⟪characterVector first quotient,
      characterVector second quotient⟫_ℂ =
        chi second quotient * conj (chi first quotient) / 96 := by
    rw [RCLike.inner_apply, characterVector, characterVector, map_div₀, Complex.conj_ofReal,
      div_mul_div_comm, root]
  rw [PiLp.inner_apply, sum_congr rfl fun quotient _ => term quotient, ← sum_div,
    sum_chi_mul_conj]
  simp only [eq_comm (a := first)]
  split_ifs <;> norm_num

lemma characterVector_zero (character : ZMod 96) : characterVector character 0 = 0 := by
  simp [characterVector, chi_zero]

lemma sum_characterVector {character : ZMod 96} (nontrivial : character ≠ 0) :
    ∑ place, characterVector character place = 0 := by
  simp only [characterVector, ← sum_div]
  rw [MulChar.sum_eq_zero_of_ne_one (chi_ne_one nontrivial), zero_div]

/-- Units of which `KeptFamilies` speaks: one for each quotient, with the divisions that give it and
the sums that it takes part in. -/
example : 97 * √9312 ≤ ∑ number : ZMod 97,
    partSize (fun pair : Pair => if pair.1 / pair.2 = number then (1 : ℂ) else 0) *
      partSize fun pair : ZMod 97 × ZMod 97 => if pair.2 = number + pair.1 then (1 : ℂ) else 0 := by
  have price := price_ge_of_family (EuclideanSpace.basisFun (ZMod 97) ℂ).orthonormal
    (first := fun number (pair : Pair) => if pair.1 / pair.2 = number then (1 : ℂ) else 0)
    (second := fun number (pair : ZMod 97 × ZMod 97) =>
      if pair.2 = number + pair.1 then (1 : ℂ) else 0)
    (scores := fun question candidate => (label question candidate : ℂ))
    (fun question candidate => by
      simp only [ite_mul, one_mul, zero_mul, sum_ite_eq, mem_univ, ite_true]
      rw [label]
      by_cases right : candidate = answer question
      · exact (ite_eq_left right).trans (by rw [ite_eq_left right, Complex.ofReal_one])
      · exact (ite_eq_right right).trans (by rw [ite_eq_right right, Complex.ofReal_zero]))
    fun which => label_keeps _
  rw [ZMod.card] at price
  exact_mod_cast price

end Transformer.TwoBases.TwoRoads
