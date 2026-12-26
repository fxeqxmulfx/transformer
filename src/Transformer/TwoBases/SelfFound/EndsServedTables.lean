module

public import Transformer.TwoBases.SelfFound.EndsServed

/-!
# Without the product the waves say nothing of the characters

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`), for units that are no product of a function of `a` and one of `b`. Most of those of
the trained transformer (`experiments/capri_milli_convergence/tracks/units-and-waves.md`) are none.

* `tableService`, `tableHolding`: the service and the holdings of any function of `a` and `b`. For a
  product they are `service` and `holding` (`tableService_product`, `tableHolding_product`).
* `products_are_needed`: the wave `ψ (a / b)` itself has the mean service `1` over all `96` waves
  and holds all characters evenly. For a product this mean leaves one character alone
  (`one_character_of_all_waves`). What is lost is `sum_norm_holding_le`: the moduli of the holdings
  add up to `√96` here and not to at most `1`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

/-- How well any function of `a` and `b` serves a wave of `a / b`, with `1` for the most that a
product of this size can have. -/
noncomputable def tableService (wave : AddChar (ZMod 97) ℂ) (table : Pair → ℂ) : ℝ :=
  (‖∑ pair : Pair, table pair * conj (wave (pair.1 / (pair.2 : ZMod 97)))‖ /
    (√97 * size table)) ^ 2

/-- The unit of size `1` with one character and its best numerators for the first wave. -/
noncomputable def characterTable (character : MulChar (ZMod 97) ℂ) (pair : Pair) : ℂ :=
  partner ZMod.stdAddChar (fun b => ((√96 : ℝ) : ℂ)⁻¹ * character (b : ZMod 97)) pair.1 *
    (((√96 : ℝ) : ℂ)⁻¹ * character (pair.2 : ZMod 97))

/-- What any function of `a` and `b` holds of a character. -/
noncomputable def tableHolding (table : Pair → ℂ) (character : MulChar (ZMod 97) ℂ) : ℂ :=
  (∑ pair : Pair, table pair * conj (characterTable character pair)) / ((size table : ℝ) : ℂ)

lemma size_product (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ) :
    size (fun pair : Pair => numerator pair.1 * denominator pair.2) =
      size numerator * size denominator := by
  rw [size, size, size, ← Real.sqrt_mul (sum_nonneg fun _ _ => sq_nonneg _), sum_mul_sum,
    Fintype.sum_prod_type]
  simp only [norm_mul, mul_pow]

lemma tableService_product (wave : AddChar (ZMod 97) ℂ) (numerator : ZMod 97 → ℂ)
    (denominator : (ZMod 97)ˣ → ℂ) :
    tableService wave (fun pair => numerator pair.1 * denominator pair.2) =
      service wave numerator denominator := by
  rw [tableService, service, size_product, wavePairing, Fintype.sum_prod_type]

lemma tableHolding_product (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ)
    (character : MulChar (ZMod 97) ℂ) :
    tableHolding (fun pair => numerator pair.1 * denominator pair.2) character =
      holding numerator denominator character := by
  have parts : ∑ pair : Pair, numerator pair.1 * denominator pair.2 *
      conj (characterTable character pair) =
        characterPart denominator character * numeratorPart numerator character := by
    rw [characterPart, numeratorPart, PiLp.inner_apply, Fintype.sum_prod_type, mul_sum]
    refine sum_congr rfl fun a _ => ?_
    rw [mul_sum, sum_mul]
    refine sum_congr rfl fun b _ => ?_
    rw [characterTable, map_mul, map_mul, map_inv₀, Complex.conj_ofReal, RCLike.inner_apply]
    ring
  rw [tableHolding, holding, size_product, parts]

/-- The first wave of the quotient, as a function of `a` and `b`. -/
noncomputable def waveOfQuotient (pair : Pair) : ℂ :=
  ZMod.stdAddChar (pair.1 / (pair.2 : ZMod 97))

lemma size_waveOfQuotient : size waveOfQuotient = √9312 := by
  have count : Fintype.card Pair = 9312 := by
    rw [Fintype.card_prod, ZMod.card, card_nonzero]
  simp only [size, waveOfQuotient, AddChar.norm_apply, one_pow, sum_const, card_univ, count,
    nsmul_eq_mul, mul_one]
  norm_num

/-- **A function of `a` and `b` that is no product can serve all waves with `1` in the mean and hold
every character with the same share.** So the theorems of `EndsServed` need the product. -/
theorem products_are_needed :
    (∑ r, tableService (waveAt r) waveOfQuotient) / 96 = 1 ∧
      ∀ character, ‖tableHolding waveOfQuotient character‖ ^ 2 = 1 / 96 := by
  constructor
  · have first : waveAt 1 = ZMod.stdAddChar := by
      rw [waveAt, Units.val_one, AddChar.mulShift_one]
    have each (r : (ZMod 97)ˣ) :
        tableService (waveAt r) waveOfQuotient = if r = 1 then 96 else 0 := by
      have pairing : ∑ pair : Pair, waveOfQuotient pair *
          conj (waveAt r (pair.1 / (pair.2 : ZMod 97))) = if r = 1 then 9312 else 0 := by
        have h := sum_pair_waves (waveAt r) (waveAt 1)
        simp only [waveAt_injective.eq_iff] at h
        rw [← h, first]
        exact sum_congr rfl fun pair _ => mul_comm _ _
      rw [tableService, pairing, size_waveOfQuotient, div_pow, mul_pow, Real.sq_sqrt (by norm_num),
        Real.sq_sqrt (by norm_num)]
      split_ifs <;> norm_num
    simp only [each, sum_ite_eq', mem_univ, ite_true]
    norm_num
  · intro character
    set line : (ZMod 97)ˣ → ℂ := fun b => ((√96 : ℝ) : ℂ)⁻¹ * character (b : ZMod 97) with hline
    have unit : size line = 1 := by
      have root : ‖((√96 : ℝ) : ℂ)⁻¹‖ ^ 2 = 96⁻¹ := by
        rw [norm_inv, Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _), inv_pow,
          Real.sq_sqrt (by norm_num)]
      simp only [hline, size, norm_mul, norm_character, mul_one, root, sum_const, card_univ,
        card_nonzero, nsmul_eq_mul]
      norm_num
    have own := wavePairing_partner stdAddChar_ne line
    rw [unit, one_pow, mul_one, wavePairing] at own
    have pairing : ∑ pair : Pair, waveOfQuotient pair * conj (characterTable character pair) =
        ((√97 : ℝ) : ℂ) := by
      rw [← Complex.conj_ofReal, ← own, map_sum, Fintype.sum_prod_type]
      refine sum_congr rfl fun a _ => ?_
      rw [map_sum]
      refine sum_congr rfl fun b _ => ?_
      rw [map_mul, Complex.conj_conj, mul_comm]
      rfl
    rw [tableHolding, pairing, size_waveOfQuotient, norm_div, Complex.norm_real, Complex.norm_real,
      Real.norm_of_nonneg (Real.sqrt_nonneg _), Real.norm_of_nonneg (Real.sqrt_nonneg _), div_pow,
      Real.sq_sqrt (by norm_num), Real.sq_sqrt (by norm_num)]
    norm_num

end Transformer.TwoBases.SelfFound
