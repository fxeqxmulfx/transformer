module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Turn
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersPhases

/-!
# Two real directions in the place of one complex one

Source: `review/flat_spectrum.md`, items WD10 and WD20; the table `ψ(a / b) ψ(c)` of the task of
`experiments/capri_milli_v3/README.md`; `AnswersReading` for two complex factors. The statements are
not there.

The table of phases is `left c · right i` for a summand `c` and a pair `i`. A real factor cannot turn
the row of a pair by `right i`, but two real directions can do it together: the first moves the rows
of the pairs by the real parts of `right` and the second by the imaginary parts, while the step of
the readout is turned by a right angle. `two_turns_nonneg` adds the second-order form along both. The
loss gains `2 Re (conj (reading c) · step c)` from the summand `c`, half of what two turns of a
complex frame give. For the change of the first order there is a choice for each summand: to pay it,
or to cancel it up to the errors of the row by the correction of `Turn`, with `scale = -1`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence

variable {summand pair width : Type*} [Fintype summand] [Fintype pair] [Fintype width]
  {seen : Set (summand × pair)} {table : Matrix summand pair ℂ} {eps decay margin : ℝ}
  {readout : Matrix summand width ℂ} {code : Matrix pair width ℝ}

/-- **The second-order form along one direction**, by the summands and the pairs. -/
theorem form_nonneg (curved : RealCurved seen table eps decay margin readout code)
    {vector : width → ℝ} (kernel : code *ᵥ vector = 0) (length : ∑ place, vector place ^ 2 = 1)
    (step : summand → ℂ) (turn : pair → ℝ) (mix : summand → ℂ →ₗ[ℝ] ℝ) :
    0 ≤ ∑ column, (2 * (star (∑ row, mask seen (readout * (asComplex code)ᴴ - table) column row *
          turn row) * step column).re +
        ‖∑ other, readout column other * vector other‖ ^ 2 * ∑ row, ‖mask seen (of fun column row =>
          ((mix column ((readout * (asComplex code)ᴴ) column row) + turn row : ℝ) : ℂ))
            column row‖ ^ 2 +
        rowCost (firstWeight eps decay margin (mask seen (readout * (asComplex code)ᴴ - table))
          (asComplex code) column) (fun place => step column * vector place +
            mix column (readout column place - (∑ other, readout column other * vector other) *
              vector place) * ∑ other, readout column other * vector other)) +
      ∑ row, turn row ^ 2 * codeCost eps decay margin
        (mask seen (readout * (asComplex code)ᴴ - table)) readout vector row := by
  set gradient := mask seen (readout * (asComplex code)ᴴ - table) with gradient_def
  have form := penalizedCurvature_add_margin seen table eps decay margin readout
    (of fun column place => step column * vector place + mix column (readout column place -
        (∑ other, readout column other * vector other) * vector place) *
          ∑ other, readout column other * vector other) (asComplex code)
    (asComplex (of fun row place => turn row * vector place))
  rw [first_order_change kernel step turn mix, second_order_change length step turn mix,
    ← gradient_def] at form
  have paired : 2 * pairing gradient (of fun column row => step column * turn row) =
      ∑ column, 2 * (star (∑ row, gradient column row * turn row) * step column).re := by
    rw [pairing, trace_conjTranspose_mul, Complex.re_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun column _ => ?_
    rw [star_sum, Finset.sum_mul]
    congr 2
    refine Finset.sum_congr rfl fun row _ => ?_
    simp only [of_apply, star_mul', Complex.star_def, Complex.conj_ofReal]
    ring
  have changed : frobeniusSq (mask seen (of fun column row =>
      (∑ other, readout column other * (vector other : ℂ)) *
        (mix column ((readout * (asComplex code)ᴴ) column row) + turn row : ℝ))) =
      ∑ column, ‖∑ other, readout column other * (vector other : ℂ)‖ ^ 2 *
        ∑ row, ‖mask seen (of fun column row =>
          ((mix column ((readout * (asComplex code)ᴴ) column row) + turn row : ℝ) : ℂ))
            column row‖ ^ 2 := by
    rw [frobeniusSq]
    refine Finset.sum_congr rfl fun column _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun row _ => ?_
    simp only [mask, of_apply]
    split_ifs
    · rw [norm_mul, mul_pow]
    · simp
  have codes (row : pair) : rowCost (secondWeight eps decay margin gradient readout row)
      (asComplex (of fun row place => turn row * vector place) row) =
        turn row ^ 2 * codeCost eps decay margin gradient readout vector row := by
    rw [rowCost, codeCost, Finset.mul_sum]
    refine Finset.sum_congr rfl fun place _ => ?_
    simp only [Fintype.sum_bool, asComplex_apply, of_apply, reIm, Bool.cond_true, Bool.cond_false,
      Complex.ofReal_re, Complex.ofReal_im]
    ring
  rw [paired, changed, Finset.sum_congr rfl fun row _ => codes row, ← add_assoc,
    ← Finset.sum_add_distrib, ← Finset.sum_add_distrib] at form
  refine (?_ : (0 : ℝ) ≤ _).trans_eq form
  linarith [curved (of fun column place => step column * vector place + mix column
    (readout column place - (∑ other, readout column other * vector other) * vector place) *
      ∑ other, readout column other * vector other) (of fun row place => turn row * vector place)]

/-- The real part of `scale · conj left · value`. -/
noncomputable def realMix (left : ℂ) (scale : ℝ) : ℂ →ₗ[ℝ] ℝ :=
  scale • Complex.reLm ∘ₗ LinearMap.mulLeft ℝ (star left)

/-- The imaginary part of `scale · conj left · value`. -/
noncomputable def imaginaryMix (left : ℂ) (scale : ℝ) : ℂ →ₗ[ℝ] ℝ :=
  scale • Complex.imLm ∘ₗ LinearMap.mulLeft ℝ (star left)

lemma realMix_apply (left value : ℂ) (scale : ℝ) :
    realMix left scale value = scale * (star left * value).re := rfl

lemma imaginaryMix_apply (left value : ℂ) (scale : ℝ) :
    imaginaryMix left scale value = scale * (star left * value).im := rfl

/-- What the row of a summand pays along both directions. -/
noncomputable def twoTurnCost (weight : width → Bool → ℝ) (vector : width → ℝ) (row : width → ℂ)
    (left step : ℂ) (scale : ℝ) : ℝ :=
  rowCost weight (fun place => step * vector place + realMix left scale (row place -
      (∑ other, row other * vector other) * vector place) * ∑ other, row other * vector other) +
    rowCost weight (fun place => step * star Complex.I * vector place +
      imaginaryMix left (-scale) (row place - (∑ other, row other * vector other) * vector place) *
        ∑ other, row other * vector other)

/-- **The second-order form along both directions.** -/
theorem two_turns_nonneg (curved : RealCurved seen table eps decay margin readout code)
    {vector : width → ℝ} (kernel : code *ᵥ vector = 0) (length : ∑ place, vector place ^ 2 = 1)
    (left step : summand → ℂ) (scale : summand → ℝ) (right : pair → ℂ) :
    0 ≤ ∑ column, (2 * (star (reading (mask seen (readout * (asComplex code)ᴴ - table)) right
          column) * step column).re +
        ‖∑ other, readout column other * vector other‖ ^ 2 * ∑ row, ‖mask seen (of fun column row =>
          scale column * (star (left column) * (readout * (asComplex code)ᴴ) column row) + right row)
            column row‖ ^ 2 +
        twoTurnCost (firstWeight eps decay margin (mask seen (readout * (asComplex code)ᴴ - table))
          (asComplex code) column) vector (readout column) (left column) (step column)
            (scale column)) +
      ∑ row, ‖right row‖ ^ 2 * codeCost eps decay margin
        (mask seen (readout * (asComplex code)ᴴ - table)) readout vector row := by
  have both := add_nonneg
    (form_nonneg curved kernel length step (fun row => (right row).re)
      fun column => realMix (left column) (scale column))
    (form_nonneg curved kernel length (fun column => step column * star Complex.I)
      (fun row => -(right row).im) fun column => imaginaryMix (left column) (-scale column))
  refine both.trans_eq ?_
  rw [add_add_add_comm, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  congr 1
  · refine Finset.sum_congr rfl fun column _ => ?_
    set gradient := mask seen (readout * (asComplex code)ᴴ - table)
    set sent := ∑ other, readout column other * (vector other : ℂ)
    have gain : (star (∑ row, gradient column row * ((right row).re : ℂ)) * step column).re +
        (star (∑ row, gradient column row * ((-(right row).im : ℝ) : ℂ)) *
          (step column * star Complex.I)).re = (star (reading gradient right column) *
            step column).re := by
      rw [← Complex.add_re, reading]
      congr 1
      simp only [star_sum, Finset.sum_mul, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun row _ => ?_
      have parts := Complex.re_add_im (right row)
      simp only [star_mul', Complex.star_def, Complex.conj_conj, Complex.conj_ofReal, Complex.conj_I]
      push_cast
      linear_combination (starRingEnd ℂ) (gradient column row) * step column * parts
    have squares : ∑ row, ‖mask seen (of fun column row => ((realMix (left column) (scale column)
          ((readout * (asComplex code)ᴴ) column row) + (right row).re : ℝ) : ℂ)) column row‖ ^ 2 +
        ∑ row, ‖mask seen (of fun column row => ((imaginaryMix (left column) (-scale column)
          ((readout * (asComplex code)ᴴ) column row) + -(right row).im : ℝ) : ℂ)) column row‖ ^ 2 =
        ∑ row, ‖mask seen (of fun column row => scale column * (star (left column) *
          (readout * (asComplex code)ᴴ) column row) + right row) column row‖ ^ 2 := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun row _ => ?_
      simp only [mask, of_apply]
      split_ifs
      · rw [Complex.norm_real, Complex.norm_real, Real.norm_eq_abs, Real.norm_eq_abs, sq_abs, sq_abs,
          Complex.sq_norm, Complex.normSq_apply, realMix_apply, imaginaryMix_apply, Complex.add_re,
          Complex.add_im, Complex.re_ofReal_mul, Complex.im_ofReal_mul]
        ring
      · simp
    rw [← gain, ← squares, twoTurnCost]
    ring
  · refine Finset.sum_congr rfl fun row _ => ?_
    rw [Complex.sq_norm, Complex.normSq_apply]
    ring

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
