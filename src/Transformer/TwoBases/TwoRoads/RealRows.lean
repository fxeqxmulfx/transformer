module

public import Transformer.TwoBases.TwoRoads.CharacterShares
public import Transformer.TwoBases.TwoRoads.Legendre

/-!
# What two real rows can divide without the Legendre symbol

Source: `experiments/capri_milli_convergence/tracks/roads.md`, the common road, which divides by a
character. A tool of `WithoutLegendre`.

`sum_sq_quotients_le`: a real row of `a` times a real row of `b`, summed over the pairs with one
quotient, is a function of the quotient. If the row of `b` adds up to `0` and one of the two rows
holds nothing of the Legendre symbol, the square of this function is at most `48` times the squares
of the two rows. With complex rows, or with the symbol, it can be `96` times as large.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open scoped ComplexConjugate
open Transformer.DirichletClocks (chi chi_zero chi_48_eq_legendreSym)
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)

attribute [local instance] fact97

/-- The character 48 is the Legendre symbol. -/
lemma chi_48_eq_legendre (number : ZMod 97) : chi 48 number = legendre number := by
  have same := chi_48_eq_legendreSym (number.val : ℤ)
  rw [Int.cast_natCast, ZMod.natCast_zmod_val] at same
  rw [same, legendreSym, Int.cast_natCast, ZMod.natCast_zmod_val, legendre, Complex.ofReal_intCast]

/-- What a real row holds of the character 48. -/
lemma characterShare_48 (row : (ZMod 97)ˣ → ℝ) :
    characterShare (fun number => (row number : ℂ)) 48 =
      ((∑ number : (ZMod 97)ˣ, row number * legendre number : ℝ) : ℂ) := by
  simp only [characterShare, chi_48_eq_legendre, Complex.conj_ofReal]
  push_cast
  rfl

/-- What a real row holds of the constant character is its sum. -/
lemma characterShare_zero (row : (ZMod 97)ˣ → ℝ) :
    characterShare (fun number => (row number : ℂ)) 0 =
      ((∑ number : (ZMod 97)ˣ, row number : ℝ) : ℂ) := by
  have one (number : (ZMod 97)ˣ) : chi 0 number = 1 := by
    rw [(Transformer.DirichletClocks.chi_eq_one_iff 0).2 rfl, MulChar.one_apply_coe]
  simp only [characterShare, one, map_one, mul_one]
  push_cast
  rfl

/-- **Two real rows without the Legendre symbol, summed over the pairs with one quotient**: a row of
`b` whose sum is `0` keeps at most half of the square that the sizes allow. -/
theorem sum_sq_quotients_le {numerator denominator : (ZMod 97)ˣ → ℝ}
    (mean : ∑ number, denominator number = 0)
    (none : ∑ number : (ZMod 97)ˣ, numerator number * legendre number = 0 ∨
      ∑ number : (ZMod 97)ˣ, denominator number * legendre number = 0) :
    ∑ quotient, (∑ place, numerator (quotient * place) * denominator place) ^ 2 ≤
      48 * (∑ number, numerator number ^ 2) * ∑ number, denominator number ^ 2 := by
  set one := characterShare fun number => (numerator number : ℂ) with one_eq
  set two := characterShare fun number => (denominator number : ℂ) with two_eq
  have total := sum_norm_sq_characterShare fun quotient => ∑ place,
    (numerator (quotient * place) : ℂ) * denominator place
  simp only [characterShare_quotients (fun number => (numerator number : ℂ))
    (fun number => (denominator number : ℂ)), ← one_eq, ← two_eq, norm_mul, mul_pow] at total
  have cast (quotient : (ZMod 97)ˣ) : ‖∑ place, (numerator (quotient * place) : ℂ) *
      denominator place‖ ^ 2 = (∑ place, numerator (quotient * place) * denominator place) ^ 2 := by
    rw [← sq_abs (∑ place, _), ← Real.norm_eq_abs, ← Complex.norm_real]
    push_cast
    rfl
  simp only [cast] at total
  have whole : ∑ character, ‖two (-character)‖ ^ 2 = 96 * ∑ number, denominator number ^ 2 := by
    refine (Equiv.sum_comp (Equiv.neg (ZMod 96)) fun character => ‖two character‖ ^ 2).trans ?_
    rw [two_eq, sum_norm_sq_characterShare]
    simp only [Complex.norm_real, Real.norm_eq_abs, sq_abs]
  have single (character : ZMod 96) : ‖one character‖ ^ 2 * ‖two (-character)‖ ^ 2 ≤
      48 * (∑ number, numerator number ^ 2) * ‖two (-character)‖ ^ 2 := by
    by_cases zero : character = 0
    · rw [zero, neg_zero, two_eq, characterShare_zero, mean]
      simp
    by_cases real : character = 48
    · subst real
      have turned : -(48 : ZMod 96) = 48 := by decide
      rw [turned]
      rcases none with nothing | nothing
      · rw [one_eq, characterShare_48, nothing, Complex.ofReal_zero, norm_zero, zero_pow two_ne_zero,
          zero_mul]
        positivity
      · rw [two_eq, characterShare_48, nothing, Complex.ofReal_zero, norm_zero, zero_pow two_ne_zero,
          mul_zero, mul_zero]
    · refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
      linarith [two_mul_norm_sq_characterShare_le numerator zero real]
  have bound := sum_le_sum fun character (_ : character ∈ univ) => single character
  rw [total, ← mul_sum, whole] at bound
  linarith

end Transformer.TwoBases.TwoRoads
