module

public import Transformer.TwoBases.TwoRoads.RealRows

/-!
# The real part of a character divides too

Source: `experiments/capri_milli_convergence/tracks/roads.md`, the common road, which divides by one
Dirichlet character. A tool of `CosineCharacter`.

* `sum_realCharacter_mul`: the real part of a character that is not real, read at `a` and at `b`
  and summed over the pairs with one quotient, is 48 times the real part at the quotient. A real
  character has 96 in place of 48.
* `sum_realCharacter_mul_legendre`: it holds nothing of the Legendre symbol.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open scoped ComplexConjugate
open Transformer.DirichletClocks (chi chi_mul chi_zero sum_chi_mul_conj)
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)
open Transformer.TwoBases.Standstill (sum_units)

attribute [local instance] fact97

/-- The real part of a character. -/
noncomputable def realCharacter (character : ZMod 96) (number : ZMod 97) : ℝ :=
  (chi character number).re

variable {character : ZMod 96}

lemma realCharacter_zero (character : ZMod 96) : realCharacter character 0 = 0 := by
  rw [realCharacter, chi_zero, Complex.zero_re]

/-- Twice a product of two real parts. -/
lemma two_mul_realCharacter_mul (character : ZMod 96) (first second : ZMod 97) :
    2 * (realCharacter character first * realCharacter character second) =
      (chi character first * conj (chi character second)).re +
        (chi character first * chi character second).re := by
  simp only [realCharacter, Complex.mul_re, Complex.conj_re, Complex.conj_im]
  ring

/-- **The real parts of a character divide**: a row of `a` times a row of `b`, summed over the pairs
with one quotient, is 48 times the real part at the quotient. -/
lemma sum_realCharacter_mul (not_real : character + character ≠ 0) (quotient : ZMod 97) :
    ∑ number, realCharacter character (quotient * number) * realCharacter character number =
      48 * realCharacter character quotient := by
  have one : ∑ number, chi character (quotient * number) * conj (chi character number) =
      96 * chi character quotient := by
    have total := sum_chi_mul_conj character character
    rw [ite_eq_left rfl] at total
    rw [mul_comm, ← total, mul_sum]
    exact sum_congr rfl fun number _ => by rw [chi_mul, mul_assoc]
  have two : ∑ number, chi character (quotient * number) * chi character number = 0 := by
    have total := sum_chi_mul_conj character (-character)
    rw [ite_eq_right fun same => not_real (by nth_rewrite 1 [same]; exact neg_add_cancel _)]
      at total
    simp only [← conj_chi, Complex.conj_conj] at total
    rw [← mul_zero (chi character quotient), ← total, mul_sum]
    exact sum_congr rfl fun number _ => by rw [chi_mul, mul_assoc]
  have both : 2 * ∑ number, realCharacter character (quotient * number) *
      realCharacter character number = 96 * realCharacter character quotient := by
    simp only [mul_sum, two_mul_realCharacter_mul, sum_add_distrib, ← Complex.re_sum]
    rw [one, two, Complex.zero_re, add_zero, realCharacter]
    simp
  linarith

lemma sum_realCharacter_sq (not_real : character + character ≠ 0) :
    ∑ number, realCharacter character number ^ 2 = 48 := by
  have total := sum_realCharacter_mul not_real 1
  have one : realCharacter character 1 = 1 := by rw [realCharacter, map_one, Complex.one_re]
  simp only [one_mul, one, mul_one, ← sq] at total
  exact total

lemma sum_realCharacter (nontrivial : character ≠ 0) :
    ∑ number, realCharacter character number = 0 := by
  simp only [realCharacter, ← Complex.re_sum]
  rw [MulChar.sum_eq_zero_of_ne_one (chi_ne_one nontrivial), Complex.zero_re]

lemma sum_realCharacter_sq_units (not_real : character + character ≠ 0) :
    ∑ number : (ZMod 97)ˣ, realCharacter character number ^ 2 = 48 := by
  rw [sum_units (function := fun number => realCharacter character number ^ 2)
    (by simp [realCharacter_zero]), sum_realCharacter_sq not_real]

/-- The real part of such a character holds nothing of the Legendre symbol. -/
lemma sum_realCharacter_mul_legendre (not_real : character + character ≠ 0) :
    ∑ number, realCharacter character number * legendre number = 0 := by
  have total := sum_chi_mul_conj character 48
  rw [ite_eq_right fun same => not_real (by rw [same]; decide)] at total
  have term (number : ZMod 97) : (chi character number * conj (chi 48 number)).re =
      realCharacter character number * legendre number := by
    rw [chi_48_eq_legendre, Complex.conj_ofReal, Complex.re_mul_ofReal, realCharacter]
  have nothing := congrArg Complex.re total
  simpa only [Complex.re_sum, term, Complex.zero_re] using nothing

end Transformer.TwoBases.TwoRoads
