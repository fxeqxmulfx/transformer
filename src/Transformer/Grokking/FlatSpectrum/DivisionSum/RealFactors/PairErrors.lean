module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Readings

/-!
# The form in the direction of one pair bounds its errors

Source: `review/flat_spectrum.md`, items WD10 and WD20, for the directions `(a zᴴ, b zᴴ)`. The
statement is not there.

One pair moves by `z`, a unit vector that all codes send to zero, and the readout of every summand
moves by `z` against its error at this pair. The loss falls with the squares of these errors. Against
that stand what the rows of the readout send to `z`, and the cost of `z` in the code of the pair and
in the rows (`pair_errors_le`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence

variable {summand pair width index : Type*} [Fintype summand] [Fintype pair] [Fintype width]
  [Fintype index] {seen : Set (summand × pair)} {eps decay margin : ℝ}
  {readout : Matrix summand width ℂ} {code : Matrix pair width ℝ} {vectors : index → width → ℝ}

/-- **The errors of one pair** are at most what all rows of the readout send to the frame and what
the frame costs in the code of the pair, times a bound `most` on what it costs in the readout. -/
theorem pair_errors_le {table : Matrix summand pair ℂ}
    (isFrame : IsKernelFrame (asComplex code) fun index place => (vectors index place : ℂ))
    (eps_pos : 0 < eps) (decay_pos : 0 < decay) (margin_nonneg : 0 ≤ margin)
    (curved : RealCurved seen table eps decay margin readout code) {most : ℝ} (most_pos : 0 < most)
    (costs : ∀ column, frameCost (firstWeight eps decay margin
      (mask seen (readout * (asComplex code)ᴴ - table)) (asComplex code) column)
        (fun index place => (vectors index place : ℂ)) ≤ most) (chosen : pair) :
    (Fintype.card index : ℝ) ^ 2 *
        ∑ column, ‖mask seen (readout * (asComplex code)ᴴ - table) column chosen‖ ^ 2 ≤
      most * (∑ column, ∑ vector, ‖∑ place, readout column place * vectors vector place‖ ^ 2 +
        ∑ vector, codeCost eps decay margin (mask seen (readout * (asComplex code)ᴴ - table)) readout
          (vectors vector) chosen) := by
  classical
  set gradient := mask seen (readout * (asComplex code)ᴴ - table) with gradient_def
  set turn : ℝ := Fintype.card index / most with turn_def
  have single (vector : index) := form_nonneg curved (real_frame_facts isFrame vector).1
    (real_frame_facts isFrame vector).2 (fun column => -(turn : ℂ) * gradient column chosen)
      (Pi.single chosen 1) fun _ => 0
  simp only [← gradient_def, LinearMap.zero_apply, Complex.ofReal_zero, zero_mul, add_zero, zero_add]
    at single
  have each (vector : index) : 0 ≤ ∑ column, (-(2 * turn * ‖gradient column chosen‖ ^ 2) +
        ‖∑ place, readout column place * (vectors vector place : ℂ)‖ ^ 2 +
        turn ^ 2 * ‖gradient column chosen‖ ^ 2 * vectorCost (firstWeight eps decay margin gradient
          (asComplex code) column) (vectors vector)) +
      codeCost eps decay margin gradient readout (vectors vector) chosen := by
    refine (single vector).trans (add_le_add (Finset.sum_le_sum fun column _ => ?_) (le_of_eq ?_))
    · have picked : ∑ row, gradient column row * ((Pi.single chosen 1 : pair → ℝ) row : ℂ) =
          gradient column chosen := by
        rw [Finset.sum_eq_single chosen (fun row _ different => by simp [different]) (by simp)]
        simp
      have one : ∑ row, ‖mask seen (of fun (_ : summand) row =>
          ((Pi.single chosen 1 : pair → ℝ) row : ℂ)) column row‖ ^ 2 ≤ 1 := by
        rw [Finset.sum_eq_single chosen (fun row _ different => by simp [mask, different]) (by simp)]
        simp only [mask, of_apply, Pi.single_eq_same]
        split_ifs <;> simp
      have cost : rowCost (firstWeight eps decay margin gradient (asComplex code) column)
          (fun place => -(turn : ℂ) * gradient column chosen * vectors vector place) ≤
            turn ^ 2 * ‖gradient column chosen‖ ^ 2 * vectorCost (firstWeight eps decay margin
              gradient (asComplex code) column) (vectors vector) := by
        have both := rowCost_two_steps (firstWeight eps decay margin gradient (asComplex code) column)
          (vectors vector) (-(turn : ℂ) * gradient column chosen)
        rw [norm_neg_mul_sq] at both
        have other : 0 ≤ rowCost (firstWeight eps decay margin gradient (asComplex code) column)
            fun place => -(turn : ℂ) * gradient column chosen * star Complex.I *
              vectors vector place :=
          Finset.sum_nonneg fun place _ => Finset.sum_nonneg fun part _ => mul_nonneg
            (coordinateWeight_nonneg eps_pos decay_pos margin_nonneg _) (sq_nonneg _)
        linarith
      rw [picked, re_star_mul_neg]
      have := mul_le_mul_of_nonneg_left one
        (sq_nonneg ‖∑ place, readout column place * (vectors vector place : ℂ)‖)
      linarith
    · rw [Finset.sum_eq_single chosen (fun row _ different => by simp [different]) (by simp)]
      simp
  have total := Finset.sum_nonneg fun vector (_ : vector ∈ Finset.univ) => each vector
  rw [Finset.sum_add_distrib, Finset.sum_comm] at total
  have rows (column : summand) : ∑ vector, (-(2 * turn * ‖gradient column chosen‖ ^ 2) +
        ‖∑ place, readout column place * (vectors vector place : ℂ)‖ ^ 2 +
        turn ^ 2 * ‖gradient column chosen‖ ^ 2 * vectorCost (firstWeight eps decay margin gradient
          (asComplex code) column) (vectors vector)) ≤
      -(Fintype.card index ^ 2 / most) * ‖gradient column chosen‖ ^ 2 +
        ∑ vector, ‖∑ place, readout column place * (vectors vector place : ℂ)‖ ^ 2 := by
    have paid := mul_le_mul_of_nonneg_left (costs column)
      (by positivity : 0 ≤ turn ^ 2 * ‖gradient column chosen‖ ^ 2)
    change _ * ∑ vector, vectorCost (firstWeight eps decay margin gradient (asComplex code) column)
      (vectors vector) ≤ _ at paid
    simp only [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ,
      nsmul_eq_mul]
    have value : turn ^ 2 * ‖gradient column chosen‖ ^ 2 * most =
        Fintype.card index ^ 2 / most * ‖gradient column chosen‖ ^ 2 := by
      rw [turn_def]
      field_simp
    have twice : (Fintype.card index : ℝ) * -(2 * turn * ‖gradient column chosen‖ ^ 2) =
        -(2 * (Fintype.card index ^ 2 / most * ‖gradient column chosen‖ ^ 2)) := by
      rw [turn_def]
      ring
    rw [value] at paid
    rw [twice]
    linarith
  have summed := total.trans (add_le_add_left (Finset.sum_le_sum fun column _ => rows column) _)
  rw [Finset.sum_add_distrib, ← Finset.mul_sum] at summed
  have cleared : Fintype.card index ^ 2 / most * ∑ column, ‖gradient column chosen‖ ^ 2 ≤
      ∑ column, ∑ vector, ‖∑ place, readout column place * (vectors vector place : ℂ)‖ ^ 2 +
        ∑ vector, codeCost eps decay margin gradient readout (vectors vector) chosen := by
    linarith
  rwa [div_mul_eq_mul_div, div_le_iff₀' most_pos] at cleared

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
