module

public import Transformer.TwoBases.TwoRoads.CharacterShares
public import Transformer.TwoBases.TwoRoads.Price

/-!
# The common road answers the whole task at the lowest price too

Source: `experiments/capri_milli_convergence/tracks/roads.md`. The second half of `Price`: one unit
for each of the 96 characters and one for `a = 0` answer every question with the plain labels, and
their products have the sizes `√9312` each, together `97 · √9312`.

The characters divide only where `a ≠ 0`. The last unit has the row `1` at `a = 0`, the row `1` for
every `b`, and the table of the 97 sums `0 + c = c`.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open scoped ComplexConjugate
open Transformer.DirichletClocks (chi chi_zero norm_chi)
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question answer fact97)
open Transformer.TwoBases.Standstill (card_units label partSize partSize_single sum_units)

attribute [local instance] fact97

/-- The row of `a`. -/
noncomputable def priceNumerator : Option (ZMod 96) → ZMod 97 → ℂ
  | some character => chi character
  | none => fun numerator => if numerator = 0 then 1 else 0

/-- The row of `b`. -/
noncomputable def priceDenominator : Option (ZMod 96) → (ZMod 97)ˣ → ℂ
  | some character => fun denominator => conj (chi character denominator)
  | none => fun _ => 1

/-- The table of the sums. -/
noncomputable def priceSums : Option (ZMod 96) → ZMod 97 × ZMod 97 → ℂ
  | some character => fun pair => conj (chi character (pair.2 - pair.1)) / 96
  | none => fun pair => if pair.2 - pair.1 = 0 then 1 else 0

/-- These units give the plain labels. -/
lemma price_fits (question : Question) (candidate : ZMod 97) :
    ∑ which, priceNumerator which question.1.1 * priceDenominator which question.1.2 *
      priceSums which (question.2, candidate) = (label question candidate : ℂ) := by
  obtain ⟨⟨numerator, denominator⟩, summand⟩ := question
  have right : candidate = answer ((numerator, denominator), summand) ↔
      numerator = denominator * (candidate - summand) := by
    rw [answer, ← sub_eq_iff_eq_add, eq_div_iff denominator.ne_zero, mul_comm, eq_comm]
  have wanted : (label ((numerator, denominator), summand) candidate : ℂ) =
      if numerator = denominator * (candidate - summand) then 1 else 0 := by
    rw [label]
    simp only [right]
    split_ifs <;> simp
  rw [wanted, Fintype.sum_option]
  simp only [priceNumerator, priceDenominator, priceSums]
  by_cases same : candidate - summand = 0
  · simp [same, chi_zero]
  · have term (character : ZMod 96) : chi character numerator * conj (chi character denominator) *
        (conj (chi character (candidate - summand)) / 96) = chi character numerator *
          conj (chi character (denominator * (candidate - summand))) / 96 := by
      rw [map_mul (chi character), map_mul]
      ring
    simp only [same, ite_false, mul_zero, zero_add, term]
    exact sum_characters_apart _ (mul_ne_zero denominator.ne_zero same)

/-- A function with the values `0` at `0` and of the size `value` elsewhere, at the difference of a
pair. -/
lemma partSize_difference {function : ZMod 97 → ℂ} {total : ℝ}
    (sum : ∑ number, ‖function number‖ ^ 2 = total) :
    partSize (fun pair : ZMod 97 × ZMod 97 => function (pair.2 - pair.1)) = √(97 * total) := by
  rw [partSize, Fintype.sum_prod_type]
  have row (summand : ZMod 97) : ∑ candidate, ‖function (candidate - summand)‖ ^ 2 = total :=
    (Equiv.sum_comp (Equiv.subRight summand) fun number => ‖function number‖ ^ 2).trans sum
  rw [sum_congr rfl fun summand _ => row summand, sum_const, card_univ, ZMod.card, nsmul_eq_mul]
  norm_num

lemma sum_norm_chi_sq (character : ZMod 96) : ∑ number, ‖chi character number‖ ^ 2 = 96 := by
  have single (number : ZMod 97) : ‖chi character number‖ ^ 2 = if number = 0 then 0 else 1 := by
    split_ifs with zero
    · simp [zero, chi_zero]
    · rw [norm_chi character zero, one_pow]
  simp only [single, Standstill.sum_ite_card]
  norm_num

/-- **The common road answers the whole task with 97 units of the product `√9312` each**, one for
each character and one for `a = 0`: a row of `a`, a row of `b` and a table of the sums. -/
theorem common_units : ∃ (numerator : Option (ZMod 96) → ZMod 97 → ℂ)
    (denominator : Option (ZMod 96) → (ZMod 97)ˣ → ℂ)
    (sums : Option (ZMod 96) → ZMod 97 × ZMod 97 → ℂ), (∀ question candidate,
      ∑ which, numerator which question.1.1 * denominator which question.1.2 *
        sums which (question.2, candidate) = (label question candidate : ℂ)) ∧
      ∀ which, partSize (numerator which) * partSize (denominator which) * partSize (sums which) =
        √9312 := by
  refine ⟨priceNumerator, priceDenominator, priceSums, price_fits, ?_⟩
  have root := Real.mul_self_sqrt (show (0 : ℝ) ≤ 96 by norm_num)
  have split : √97 * √96 = √9312 := by
    rw [← Real.sqrt_mul (by norm_num)]
    norm_num
  have of_character (character : ZMod 96) : partSize (priceNumerator (some character)) *
      partSize (priceDenominator (some character)) * partSize (priceSums (some character)) =
        √9312 := by
    have one : partSize (priceNumerator (some character)) = √96 :=
      congrArg Real.sqrt (sum_norm_chi_sq character)
    have two : partSize (priceDenominator (some character)) = √96 := by
      refine congrArg Real.sqrt (Eq.trans ?_ (sum_norm_chi_sq character))
      simp only [priceDenominator, RCLike.norm_conj]
      exact sum_units (function := fun number : ZMod 97 => ‖chi character number‖ ^ 2)
        (by simp [chi_zero])
    have three : partSize (priceSums (some character)) = √97 * (√96 / 96) := by
      refine (partSize_difference (function := fun number => conj (chi character number) / 96)
        (total := 96 / 96 ^ 2) ?_).trans ?_
      · simp only [norm_div, RCLike.norm_conj, div_pow, ← sum_div, sum_norm_chi_sq]
        norm_num
      · rw [Real.sqrt_mul (by norm_num), Real.sqrt_div (by norm_num),
          Real.sqrt_sq (by norm_num)]
    rw [one, two, three, root, ← split]
    ring
  have of_zero : partSize (priceNumerator none) * partSize (priceDenominator none) *
      partSize (priceSums none) = √9312 := by
    have one : partSize (priceNumerator none) = 1 := (partSize_single 0 1).trans (by norm_num)
    have two : partSize (priceDenominator none) = √96 := by
      refine (partSize_const zero_le_one fun _ => norm_one).trans ?_
      rw [card_units, mul_one]
      norm_num
    have three : partSize (priceSums none) = √97 := by
      refine (partSize_difference (function := fun number => if number = 0 then 1 else 0)
        (total := 1) ?_).trans (by rw [mul_one])
      have single (number : ZMod 97) : ‖if number = 0 then (1 : ℂ) else 0‖ ^ 2 =
          if number = 0 then 1 else 0 := by
        split_ifs <;> simp
      simp only [single, Standstill.sum_ite_card]
      norm_num
    rw [one, two, three, one_mul, mul_comm, split]
  intro which
  cases which with
  | none => exact of_zero
  | some character => exact of_character character

/-- **The common road answers the whole task at the least price** too. -/
theorem common_price : ∃ (numerator : Option (ZMod 96) → ZMod 97 → ℂ)
    (denominator : Option (ZMod 96) → (ZMod 97)ˣ → ℂ)
    (sums : Option (ZMod 96) → ZMod 97 × ZMod 97 → ℂ), (∀ question candidate,
      ∑ which, numerator which question.1.1 * denominator which question.1.2 *
        sums which (question.2, candidate) = (label question candidate : ℂ)) ∧
      ∑ which, partSize (numerator which) * partSize (denominator which) * partSize (sums which) =
        97 * √9312 := by
  obtain ⟨numerator, denominator, sums, fits, sizes⟩ := common_units
  refine ⟨numerator, denominator, sums, fits, ?_⟩
  rw [sum_congr rfl fun which _ => sizes which, sum_const, card_univ, Fintype.card_option,
    ZMod.card, nsmul_eq_mul]
  norm_num

end Transformer.TwoBases.TwoRoads
