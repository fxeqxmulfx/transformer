module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.PairErrors
public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.RowsFit

/-!
# The seen errors at a second-order limit with one real and one complex factor

Source: `review/flat_spectrum.md`, items WD10 and WD20; openai/grok at 3d64b1d8,
`grok/training.py`, `CustomAdamW.step`, for the identity of a limit; `AnswersSeen` for two complex
factors. The statements are not there.

Let the codes send a frame of `count` real vectors to zero, and let the constants satisfy
`RealRowsFit`. Then at a second-order limit of AdamW for a table of phases

* the frame costs little in the codes, whatever the readout is (`sum_codeCost_le`);
* so the readings of all summands are small together, and what their rows send to the frame is
  (`exists_summand_bound`, `sum_sent_le`);
* so the errors of every pair are (`pair_errors_le`, put together in `Answers`).

The frame is the only thing that is asked of the width. How a real factor of the width `128` comes to
have one is in `Rank`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence

variable {summand pair width index : Type*} [Fintype summand] [Fintype pair] [Fintype width]
  [Fintype index] {seen : Set (summand × pair)} {left : summand → ℂ} {right : pair → ℂ}
  {eps decay gain : ℝ} {readout : Matrix summand width ℂ} {code : Matrix pair width ℝ}
  {vectors : index → width → ℝ}

/-- The identity `decay · θ = -g / (|g| + ε)` of a limit of AdamW on the numbers that are weights:
both parts of the readout, and the real numbers of the codes. -/
structure RealLimit (seen : Set (summand × pair)) (table : Matrix summand pair ℂ) (eps decay : ℝ)
    (readout : Matrix summand width ℂ) (code : Matrix pair width ℝ) : Prop where
  /-- The identity on the readout. -/
  readouts : ∀ (column : summand) (place : width × Bool),
    decay * reIm (readout column place.1) place.2 =
      -(reIm ((mask seen (readout * (asComplex code)ᴴ - table) * asComplex code) column place.1)
          place.2 /
        (|reIm ((mask seen (readout * (asComplex code)ᴴ - table) * asComplex code) column place.1)
          place.2| + eps))
  /-- The identity on the codes. -/
  codes : ∀ (row : pair) (place : width), decay * code row place =
    -((((mask seen (readout * (asComplex code)ᴴ - table))ᴴ * readout) row place).re /
      (|(((mask seen (readout * (asComplex code)ᴴ - table))ᴴ * readout) row place).re| + eps))

omit [Fintype index] in
/-- The energy of the code of a pair is at most a quarter of the number of the summands. -/
lemma code_energy_le (left_unit : ∀ column, ‖left column‖ = 1) (right_unit : ∀ row, ‖right row‖ = 1)
    (row : pair) :
    -∑ place, (((mask seen (readout * (asComplex code)ᴴ - vecMulVec left right))ᴴ * readout) row
      place).re * code row place ≤ Fintype.card summand / 4 := by
  have bound := neg_sum_slope_mul_column_le seen (vecMulVec left right) readout (asComplex code) row
  have size : ∑ column, ‖vecMulVec left right column row‖ ^ 2 = Fintype.card summand := by
    simp [vecMulVec_apply, left_unit, right_unit]
  rw [size] at bound
  refine le_trans (le_of_eq ?_) bound
  rw [pairField_pairCoords, Fintype.sum_prod_type]
  congr 1
  refine Finset.sum_congr rfl fun place _ => ?_
  simp [pairCoords, reIm]

/-- **What the frame costs in the code of a pair**: little, for the energy of the code is at most a
quarter of the number of the summands. -/
theorem sum_codeCost_le
    (isFrame : IsKernelFrame (asComplex code) fun index place => (vectors index place : ℂ))
    (eps_pos : 0 < eps) (decay_pos : 0 < decay) (left_unit : ∀ column, ‖left column‖ = 1)
    (right_unit : ∀ row, ‖right row‖ = 1)
    (limit : RealLimit seen (vecMulVec left right) eps decay readout code) (row : pair) :
    ∑ vector, codeCost eps decay (eps * decay / 100)
        (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) readout (vectors vector) row ≤
      eps * decay * (2 * (Fintype.card summand / 4 * (decay / eps)) ^ 2 +
        4 * (Fintype.card summand / 4 * (decay / eps)) + 201 / 100 * Fintype.card index) := by
  set gradient := mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)
  set slope : width → ℝ := fun place => ((gradientᴴ * readout) row place).re with slope_def
  have slopes := sum_slope_sq_le (slope := slope) (point := code row) eps_pos decay_pos
    (limit.codes row) (code_energy_le left_unit right_unit row)
  have units (vector : index) := (real_frame_facts isFrame vector).2
  have narrow (place : width) : ∑ vector, vectors vector place ^ 2 ≤ 1 := by
    simpa using isFrame.sum_norm_sq_le_one place
  have each (vector : index) : codeCost eps decay (eps * decay / 100) gradient readout
      (vectors vector) row ≤ ∑ place, vectors vector place ^ 2 * (2 * decay / eps * slope place ^ 2) +
        201 / 100 * (eps * decay) := by
    have weight (place : width) : secondWeight eps decay (eps * decay / 100) gradient readout row
        place false ≤ 2 * decay / eps * slope place ^ 2 + 201 / 100 * (eps * decay) := by
      have expand : (|slope place| + eps) ^ 2 ≤ 2 * slope place ^ 2 + 2 * eps ^ 2 := by
        nlinarith [sq_nonneg (|slope place| - eps), sq_abs (slope place)]
      have scaled := mul_le_mul_of_nonneg_left expand (by positivity : 0 ≤ decay / eps)
      have value : decay * ((|slope place| + eps) ^ 2 / eps) =
          decay / eps * (|slope place| + eps) ^ 2 := by ring
      have constant : decay / eps * (2 * slope place ^ 2 + 2 * eps ^ 2) =
          2 * decay / eps * slope place ^ 2 + 2 * (eps * decay) := by field_simp
      change decay * ((|slope place| + eps) ^ 2 / eps) + eps * decay / 100 ≤ _
      rw [value]
      linarith
    rw [codeCost]
    refine (Finset.sum_le_sum fun place _ =>
      mul_le_mul_of_nonneg_left (weight place) (sq_nonneg _)).trans_eq ?_
    simp only [mul_add, Finset.sum_add_distrib]
    rw [← Finset.sum_mul, units, one_mul]
  refine (Finset.sum_le_sum fun vector _ => each vector).trans ?_
  rw [Finset.sum_add_distrib, Finset.sum_comm, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have collected : ∑ place, ∑ vector, vectors vector place ^ 2 * (2 * decay / eps * slope place ^ 2) ≤
      2 * decay / eps * ∑ place, slope place ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun place _ => ?_
    rw [← Finset.sum_mul]
    exact mul_le_of_le_one_left (by positivity) (narrow place)
  have bounded := mul_le_mul_of_nonneg_left slopes (by positivity : 0 ≤ 2 * decay / eps)
  refine (add_le_add_left (collected.trans bounded) _).trans_eq ?_
  field_simp
  ring

/-- **At a second-order limit all summands send little to the frame.** With `paid` a bound on what
the frame costs in one code, the squares of all readings have a sum of at most
`ε decay · pairs · paid / gain`, and what all rows of the readout send to the frame is at most
`4 / (27 ε²)` times that. -/
theorem sum_sent_le
    (isFrame : IsKernelFrame (asComplex code) fun index place => (vectors index place : ℂ))
    (count_pos : 0 < Fintype.card index) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (gain_pos : 0 < gain) (left_unit : ∀ column, ‖left column‖ = 1)
    (right_unit : ∀ row, ‖right row‖ = 1)
    (limit : RealLimit seen (vecMulVec left right) eps decay readout code)
    (curved : RealCurved seen (vecMulVec left right) eps decay (eps * decay / 100) readout code)
    (fits : RealRowsFit (Fintype.card pair) (Fintype.card index) (eps / decay) gain) {paid : ℝ}
    (paid_ge : ∀ row, ∑ vector, codeCost eps decay (eps * decay / 100)
      (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) readout (vectors vector) row ≤
        paid) :
    ∑ column, ∑ vector, ‖∑ place, readout column place * (vectors vector place : ℂ)‖ ^ 2 ≤
      4 / 27 * (decay / eps * (Fintype.card pair * paid) / gain) := by
  have unit_pos : 0 < eps * decay := mul_pos eps_pos decay_pos
  have rows (column : summand) := exists_summand_bound isFrame count_pos eps_pos decay_pos left_unit
    right_unit column (limit.readouts column) fits
  have form := reading_form_nonneg isFrame left_unit right_unit eps_pos decay_pos (by positivity)
    curved fun column => (rows column).1
  set gradient := mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)
  have codes : ∑ vector, ∑ row, codeCost eps decay (eps * decay / 100) gradient readout
      (vectors vector) row ≤ Fintype.card pair * paid := by
    rw [Finset.sum_comm]
    refine (Finset.sum_le_sum fun row _ => paid_ge row).trans_eq ?_
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [Finset.sum_neg_distrib, ← Finset.sum_div, ← Finset.mul_sum] at form
  have read : ∑ column, ‖reading gradient right column‖ ^ 2 ≤
      eps * decay * (Fintype.card pair * paid) / gain := by
    have spent : gain * (∑ column, ‖reading gradient right column‖ ^ 2) / (eps * decay) ≤
        Fintype.card pair * paid := by linarith
    rw [div_le_iff₀ unit_pos] at spent
    rw [le_div_iff₀ gain_pos]
    linarith
  have each := Finset.sum_le_sum fun column (_ : column ∈ Finset.univ) => (rows column).2.1
  rw [← Finset.sum_div, ← Finset.mul_sum] at each
  refine each.trans ?_
  rw [div_le_iff₀ (by positivity)]
  refine (mul_le_mul_of_nonneg_left read (by norm_num)).trans_eq ?_
  field_simp

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
