module

public import Transformer.DirichletClocks.Legendre
public import Transformer.TwoBases.Gauss
public import Transformer.TwoBases.Standstill.Defs

/-!
# What a row holds of each character

Source: `experiments/capri_milli_convergence/tracks/roads.md`, the common road, which divides by a
character. A tool of `WithoutLegendre` and `PriceCommon`.

* `sum_characters_apart`: the 96 characters part the nonzero numbers.
* `characterShare`: what a row of the nonzero numbers holds of a character.
  `sum_norm_sq_characterShare` is Parseval's identity for it.
* `characterShare_quotients`: a row of `a` times a row of `b`, summed over the pairs with one
  quotient, holds of a character the product of what the two rows hold.
* `two_mul_norm_sq_characterShare_le`: a real row holds as much of a character as of its conjugate.
  So it has at most half of its square at one of them, unless they are the same. They are for two
  characters only, the constant one and the Legendre symbol, 48 (`neg_ne_character`).
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open scoped ComplexConjugate
open Transformer.DirichletClocks (chi chi_mul chi_zero norm_chi)
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)

attribute [local instance] fact97

/-- The characters part the numbers: they add up at `first = second` only. -/
lemma sum_characters_apart (first : ZMod 97) {second : ZMod 97} (second_ne : second ≠ 0) :
    ∑ character, chi character first * conj (chi character second) / 96 =
      if first = second then 1 else 0 := by
  by_cases zero : first = 0
  · simp [zero, chi_zero, second_ne.symm]
  · have written := eq_sum_chi (fun number => if number = second then 1 else 0) zero
    simp only [ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ, ite_true] at written
    rw [written]
    exact sum_congr rfl fun character _ => by ring

/-- What a row of the nonzero numbers holds of a character. -/
noncomputable def characterShare (row : (ZMod 97)ˣ → ℂ) (character : ZMod 96) : ℂ :=
  ∑ number : (ZMod 97)ˣ, row number * conj (chi character number)

/-- **Parseval's identity for the 96 characters.** -/
theorem sum_norm_sq_characterShare (row : (ZMod 97)ˣ → ℂ) :
    ∑ character, ‖characterShare row character‖ ^ 2 = 96 * ∑ number, ‖row number‖ ^ 2 := by
  have square (value : ℂ) : ((‖value‖ ^ 2 : ℝ) : ℂ) = value * conj value := by
    rw [Complex.mul_conj', Complex.ofReal_pow]
  have apart (first second : (ZMod 97)ˣ) : ∑ character, chi character second *
      conj (chi character first) = if second = first then 96 else 0 := by
    have written := sum_characters_apart (second : ZMod 97) first.ne_zero
    rw [← sum_div, div_eq_iff (by norm_num)] at written
    rw [written]
    simp only [Units.val_inj, ite_mul, one_mul, zero_mul]
  refine Complex.ofReal_injective ?_
  rw [Complex.ofReal_sum, Complex.ofReal_mul, Complex.ofReal_sum]
  simp only [square]
  calc _ = ∑ character, ∑ first : (ZMod 97)ˣ, ∑ second : (ZMod 97)ˣ, row first *
        conj (row second) * (chi character second * conj (chi character first)) := by
        refine sum_congr rfl fun character _ => ?_
        rw [characterShare, map_sum, sum_mul_sum]
        refine sum_congr rfl fun first _ => sum_congr rfl fun second _ => ?_
        rw [map_mul, Complex.conj_conj]
        ring
    _ = ∑ first : (ZMod 97)ˣ, ∑ second : (ZMod 97)ˣ, row first * conj (row second) *
        ∑ character, chi character second * conj (chi character first) := by
        rw [sum_comm]
        refine sum_congr rfl fun first _ => ?_
        rw [sum_comm]
        exact sum_congr rfl fun second _ => (mul_sum _ _ _).symm
    _ = _ := by
        simp only [apart, mul_ite, mul_zero, sum_ite_eq', mem_univ, ite_true, Complex.ofReal_ofNat]
        rw [mul_sum]
        exact sum_congr rfl fun first _ => mul_comm _ _

/-- **A product of two rows, summed over the pairs with one quotient**, holds of a character the
product of the two shares, the second one read at the conjugate character. -/
theorem characterShare_quotients (numerator denominator : (ZMod 97)ˣ → ℂ) (character : ZMod 96) :
    characterShare (fun quotient => ∑ place, numerator (quotient * place) * denominator place)
      character = characterShare numerator character * characterShare denominator (-character) := by
  simp only [characterShare, sum_mul]
  rw [sum_comm]
  simp only [mul_sum]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun place _ => ?_
  rw [← Equiv.sum_comp (Equiv.mulRight place) fun number : (ZMod 97)ˣ => numerator number *
    conj (chi character number) * (denominator place * conj (chi (-character) place))]
  refine sum_congr rfl fun quotient _ => ?_
  have turn : conj (chi character place) * chi character place = 1 := by
    rw [Complex.conj_mul', norm_chi character place.ne_zero]
    norm_num
  rw [Equiv.coe_mulRight, Units.val_mul, chi_mul, map_mul, ← conj_chi, Complex.conj_conj]
  linear_combination (-numerator (quotient * place) * denominator place *
    conj (chi character quotient)) * turn

/-- A real row holds of the conjugate character the conjugate. -/
lemma characterShare_neg {row : (ZMod 97)ˣ → ℝ} (character : ZMod 96) :
    characterShare (fun number => (row number : ℂ)) (-character) =
      conj (characterShare (fun number => (row number : ℂ)) character) := by
  simp only [characterShare, map_sum, map_mul, Complex.conj_ofReal, ← conj_chi]

/-- Only two characters are their own conjugates. -/
lemma neg_ne_character : ∀ {character : ZMod 96}, character ≠ 0 → character ≠ 48 →
    -character ≠ character := by
  decide

/-- **A real row has at most half of its square at one character**, unless the character is real. -/
theorem two_mul_norm_sq_characterShare_le (row : (ZMod 97)ˣ → ℝ) {character : ZMod 96}
    (nontrivial : character ≠ 0) (other : character ≠ 48) :
    2 * ‖characterShare (fun number => (row number : ℂ)) character‖ ^ 2 ≤
      96 * ∑ number, row number ^ 2 := by
  have total := sum_norm_sq_characterShare fun number => (row number : ℂ)
  simp only [Complex.norm_real, Real.norm_eq_abs, sq_abs] at total
  rw [← total]
  calc _ = ∑ place ∈ {-character, character},
        ‖characterShare (fun number => (row number : ℂ)) place‖ ^ 2 := by
        rw [sum_pair (neg_ne_character nontrivial other), characterShare_neg, RCLike.norm_conj]
        ring
    _ ≤ _ := sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _

/-- The row that is `1` at `1` and `0` elsewhere, at the first character. -/
example := two_mul_norm_sq_characterShare_le (Pi.single 1 1) (character := 1) (by decide)
  (by decide)

end Transformer.TwoBases.TwoRoads
