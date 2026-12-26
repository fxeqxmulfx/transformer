module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Frame
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersTurn

/-!
# The second-order form of AdamW for one real and one complex factor

Source: `review/flat_spectrum.md`, items WD10, WD17 and WD20, for the directions `(a zᴴ, b zᴴ)`;
`AnswersTurn` for two complex factors. The statements are not there.

The table `X = readout · codeᵀ` has a complex number for a summand and a pair: `readout` is a row of
complex numbers for each summand, two rows of real numbers, and `code` a row of real numbers for each
pair. Let `code` send the unit vector `z` to zero, and let `e` be the product of a row of `readout`
with `z`. The direction moves

* the row of a pair by `turn · z`, with a real number `turn`;
* the row of a summand by `step · z + mix (row - e z) · e`, with a real linear form `mix`.

The part along `z` changes no entry of the table to the first order, so `mix` can be chosen to
cancel the change `turn · e` that comes from the moved codes. Because `row - e z` is orthogonal to
`z`, the correction does not meet the moved codes in the second order (`form_nonneg`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence

variable {summand pair width : Type*} [Fintype summand] [Fintype pair] [Fintype width]

/-- **The second-order form is at least `-margin · |d|²`** along every direction whose second factor
is real. -/
def RealCurved (seen : Set (summand × pair)) (table : Matrix summand pair ℂ)
    (eps decay margin : ℝ) (readout : Matrix summand width ℂ) (code : Matrix pair width ℝ) : Prop :=
  ∀ (first : Matrix summand width ℂ) (second : Matrix pair width ℝ),
    -margin * ∑ place, pairCoords first (asComplex second) place ^ 2 ≤
      penalizedCurvature (pairField fun product => mask seen (product - table)) eps decay
        (pairCoords readout (asComplex code)) (pairCoords first (asComplex second))

/-- What the row of a pair pays for the direction `z`: only its real numbers are weights. -/
noncomputable def codeCost (eps decay margin : ℝ) (gradient : Matrix summand pair ℂ)
    (readout : Matrix summand width ℂ) (vector : width → ℝ) (row : pair) : ℝ :=
  ∑ place, vector place ^ 2 * secondWeight eps decay margin gradient readout row place false

variable {seen : Set (summand × pair)} {table : Matrix summand pair ℂ} {eps decay margin : ℝ}
  {readout : Matrix summand width ℂ} {code : Matrix pair width ℝ}

omit [Fintype summand] [Fintype pair] in
/-- The change of the table to the first order. -/
lemma first_order_change {vector : width → ℝ} (kernel : code *ᵥ vector = 0) (step : summand → ℂ)
    (turn : pair → ℝ) (mix : summand → ℂ →ₗ[ℝ] ℝ) :
    (of fun column place => step column * vector place + mix column (readout column place -
        (∑ other, readout column other * vector other) * vector place) *
          ∑ other, readout column other * vector other) * (asComplex code)ᴴ +
      readout * (asComplex (of fun row place => turn row * vector place))ᴴ =
    of fun column row => (∑ other, readout column other * vector other) *
      (mix column ((readout * (asComplex code)ᴴ) column row) + turn row : ℝ) := by
  ext column row
  set sent := ∑ other, readout column other * (vector other : ℂ) with sent_def
  have blind : ∑ place, (vector place : ℂ) * code row place = 0 := by
    have entry := congrFun kernel row
    simp only [mulVec, dotProduct, Pi.zero_apply] at entry
    exact_mod_cast (Finset.sum_congr rfl fun place _ => mul_comm _ _).trans entry
  have mixed : mix column ((readout * (asComplex code)ᴴ) column row) =
      ∑ place, mix column (readout column place - sent * vector place) * code row place := by
    have value : (readout * (asComplex code)ᴴ) column row =
        ∑ place, code row place • (readout column place - sent * vector place) := by
      have split (place : width) : code row place • (readout column place - sent * vector place) =
          readout column place * code row place - sent * (vector place * code row place) := by
        rw [Complex.real_smul]
        ring
      simp only [split, Finset.sum_sub_distrib, ← Finset.mul_sum, blind, mul_zero, sub_zero,
        Matrix.mul_apply, conjTranspose_apply, asComplex_apply, Complex.star_def, Complex.conj_ofReal]
    rw [value, map_sum]
    exact Finset.sum_congr rfl fun place _ => by rw [map_smul, smul_eq_mul, mul_comm]
  simp only [Matrix.add_apply, Matrix.mul_apply, of_apply, conjTranspose_apply, asComplex_apply,
    Complex.star_def, Complex.conj_ofReal] at mixed ⊢
  rw [mixed]
  push_cast
  simp only [add_mul, mul_assoc, Finset.sum_add_distrib, ← Finset.mul_sum, blind, mul_zero,
    zero_add]
  rw [mul_add, Finset.mul_sum, sent_def, Finset.sum_mul]
  congr 1
  · exact Finset.sum_congr rfl fun place _ => by ring
  · exact Finset.sum_congr rfl fun place _ => by ring

omit [Fintype summand] [Fintype pair] in
/-- The change of the table to the second order: the correction is not in it. -/
lemma second_order_change {vector : width → ℝ} (length : ∑ place, vector place ^ 2 = 1)
    (step : summand → ℂ) (turn : pair → ℝ) (mix : summand → ℂ →ₗ[ℝ] ℝ) :
    (of fun column place => step column * vector place + mix column (readout column place -
        (∑ other, readout column other * vector other) * vector place) *
          ∑ other, readout column other * vector other) *
      (asComplex (of fun row place => turn row * vector place))ᴴ =
    of fun column row => step column * turn row := by
  ext column row
  set sent := ∑ other, readout column other * (vector other : ℂ) with sent_def
  have length' : ∑ place, (vector place : ℂ) * vector place = 1 := by
    have : ∑ place, vector place * vector place = 1 := by simpa only [sq] using length
    exact_mod_cast this
  have still : ∑ place, mix column (readout column place - sent * vector place) * vector place = 0 := by
    have value : ∑ place, vector place • (readout column place - sent * vector place) = 0 := by
      have split (place : width) : vector place • (readout column place - sent * vector place) =
          readout column place * vector place - sent * (vector place * vector place) := by
        rw [Complex.real_smul]
        ring
      simp only [split, Finset.sum_sub_distrib, ← Finset.mul_sum, length', mul_one, ← sent_def,
        sub_self]
    rw [← map_zero (mix column), ← value, map_sum]
    exact Finset.sum_congr rfl fun place _ => by rw [map_smul, smul_eq_mul, mul_comm]
  have still' : ∑ place, (mix column (readout column place - sent * vector place) : ℂ) *
      vector place = 0 := by exact_mod_cast still
  rw [Matrix.mul_apply]
  simp only [of_apply, conjTranspose_apply, asComplex_apply, Complex.star_def, Complex.conj_ofReal,
    ← sent_def]
  push_cast
  have split (place : width) : (step column * vector place +
      mix column (readout column place - sent * vector place) * sent) * (turn row * vector place) =
        step column * turn row * (vector place * vector place) +
          turn row * sent * (mix column (readout column place - sent * vector place) *
            vector place) := by ring
  simp only [split, Finset.sum_add_distrib, ← Finset.mul_sum, length', still', mul_one, mul_zero,
    add_zero]

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
