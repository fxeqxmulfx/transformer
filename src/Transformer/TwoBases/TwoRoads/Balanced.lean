module

public import Transformer.TwoBases.TwoRoads.ComplexRoads
public import Transformer.TwoBases.TwoRoads.PriceCommon

/-!
# Units of one product, brought to one size

Source: `experiments/capri_milli_convergence/tracks/roads.md`: what each road costs. A tool of
`LeastRoads` and `DecayPrice`.

`Price` and `PriceCommon` have 97 units of either road with the product `√9312` each that write the
labels. The three parts of such a unit can be made longer and shorter at will, as long as their
product stays. `exists_balanced`: there are weights in which all parts have one given size, and
their scores are the labels times a number.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)
open Transformer.TwoBases.Standstill (partSize partSize_nonneg)

attribute [local instance] fact97

variable {unit first second third : Type*} [Fintype unit] [Fintype first] [Fintype second]
  [Fintype third]

lemma partSize_smul {index : Type*} [Fintype index] {factor : ℝ} (nonneg : 0 ≤ factor)
    (part : index → ℂ) :
    partSize (fun place => (factor : ℂ) * part place) = factor * partSize part := by
  rw [partSize, partSize]
  simp only [norm_mul, mul_pow, ← mul_sum, Complex.norm_real, Real.norm_eq_abs, sq_abs]
  rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq nonneg]

/-- **Units of one product can be brought to one size.** If units of the product `√9312` each write
the labels, there are weights with three parts of the size `size` in every unit that write
`size ^ 3 / √9312` times the labels. -/
lemma exists_balanced (cut : Place ≃ first × second × third) (one : unit → first → ℂ)
    (two : unit → second → ℂ) (three : unit → third → ℂ)
    (fits : ∀ place, ∑ which, one which (cut place).1 * two which (cut place).2.1 *
      three which (cut place).2.2 = labelScores place)
    (sizes : ∀ which, partSize (one which) * partSize (two which) * partSize (three which) = √9312)
    {size : ℝ} (size_nonneg : 0 ≤ size) :
    ∃ weights : ComplexWeights unit first second third,
      complexRoadScores cut weights = ((size ^ 3 / √9312 : ℝ) : ℂ) • labelScores ∧
        ‖weights‖ ^ 2 = Fintype.card unit * (3 * size ^ 2) := by
  have positive : (0 : ℝ) < √9312 := by positivity
  have parts (which : unit) : partSize (one which) ≠ 0 ∧ partSize (two which) ≠ 0 ∧
      partSize (three which) ≠ 0 := by
    have product := positive.ne'
    rw [← sizes which] at product
    exact ⟨left_ne_zero_of_mul (left_ne_zero_of_mul product),
      right_ne_zero_of_mul (left_ne_zero_of_mul product), right_ne_zero_of_mul product⟩
  refine ⟨ofParts (fun which spot => ((size / partSize (one which) : ℝ) : ℂ) * one which spot)
    (fun which spot => ((size / partSize (two which) : ℝ) : ℂ) * two which spot)
    (fun which spot => ((size / partSize (three which) : ℝ) : ℂ) * three which spot), ?_, ?_⟩
  · ext place
    rw [PiLp.smul_apply, ← fits, smul_eq_mul, mul_sum]
    refine sum_congr rfl fun which _ => ?_
    change ((size / partSize (one which) : ℝ) : ℂ) * one which _ *
      (((size / partSize (two which) : ℝ) : ℂ) * two which _) *
        (((size / partSize (three which) : ℝ) : ℂ) * three which _) = _
    have factor : size / partSize (one which) * (size / partSize (two which)) *
        (size / partSize (three which)) = size ^ 3 / √9312 := by
      rw [← sizes which]
      field_simp
    rw [← factor]
    push_cast
    ring
  · have scaled {part : ℝ} (part_nonneg : 0 ≤ part) (part_ne : part ≠ 0) :
        size / part * part = size ∧ 0 ≤ size / part :=
      ⟨div_mul_cancel₀ _ part_ne, div_nonneg size_nonneg part_nonneg⟩
    have term (which : unit) :
        partSize (fun spot => ((size / partSize (one which) : ℝ) : ℂ) * one which spot) ^ 2 +
          partSize (fun spot => ((size / partSize (two which) : ℝ) : ℂ) * two which spot) ^ 2 +
          partSize (fun spot => ((size / partSize (three which) : ℝ) : ℂ) * three which spot) ^ 2 =
            3 * size ^ 2 := by
      have first := scaled (partSize_nonneg _) (parts which).1
      have second := scaled (partSize_nonneg _) (parts which).2.1
      have third := scaled (partSize_nonneg _) (parts which).2.2
      rw [partSize_smul first.2, partSize_smul second.2, partSize_smul third.2, first.1, second.1,
        third.1]
      ring
    rw [norm_sq_ofParts, sum_congr rfl fun which _ => term which, sum_const, card_univ,
      nsmul_eq_mul]

/-- The 97 units of the other road with all parts of the size `2`. -/
example : ∃ other : ComplexOther (ZMod 97),
    complexRoadScores otherCut other = ((2 ^ 3 / √9312 : ℝ) : ℂ) • labelScores ∧
      ‖other‖ ^ 2 = Fintype.card (ZMod 97) * (3 * 2 ^ 2) := by
  obtain ⟨divisions, summand, candidate, fits, sizes⟩ := other_units
  exact exists_balanced otherCut divisions summand candidate (fun place =>
    (sum_congr rfl fun _ _ => mul_assoc _ _ _).trans (fits place.1 place.2)) sizes zero_le_two

end Transformer.TwoBases.TwoRoads
