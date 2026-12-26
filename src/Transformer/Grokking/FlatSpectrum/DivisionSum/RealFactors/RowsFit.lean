module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Cost
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersRowBound

/-!
# One inequality between six numbers decides a row of the real readout

Source: `review/flat_spectrum.md`, items WD10 and WD20; openai/grok at 3d64b1d8,
`grok/training.py`, `CustomAdamW.step`, for the identity of a limit; `AnswersRowsFit` for two complex
factors. The statements are not there.

At a limit of AdamW the row of a summand enters the form of `Form` with six numbers: the size of its
reading, the squares of its errors, its energy `middle`, the largest single energy `peak`, the squares
`high` of its gradient and the squares `escape` of what it sends to the kernel of the codes.
`RealRowsFit` says that for all six numbers that the limit allows the row loses at least
`gain / (ε decay)` times the square of its reading, as it is or corrected. It differs from
`RowsFit` in the constants: two real directions gain half of what two turns of a complex vector do.
`exists_summand_bound` passes from it to the rows of a limit.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence

/-- **Every row of the readout that a limit allows loses** at least `gain` times the square of its
reading, as it is (the first case) or corrected (the second). -/
def RealRowsFit (pairs count ratio gain : ℝ) : Prop :=
  ∀ reading errors middle peak high escape : ℝ, 0 ≤ reading → 0 ≤ errors → 0 ≤ peak → 0 ≤ escape →
    ratio * middle + errors ≤ reading → reading ^ 2 ≤ pairs * errors → peak ≤ middle →
    middle + peak ^ 2 ≤ high → high ≤ middle ^ 2 + 2 * middle → escape ≤ middle →
    escape * high ≤ middle ^ 2 * peak / 4 → escape * high ≤ 4 / 27 * middle ^ 3 →
    ∃ share > 0, (pairs * ratio * escape + gain * reading ^ 2) * costLevel count share high ≤
        count ^ 2 * reading ^ 2 ∨
      (ratio * escape * (errors + 2 * ratio * ((2 + peak) ^ 2 - 99 / 100) * middle) +
        gain * reading ^ 2) * costLevel count share high ≤ count ^ 2 * reading ^ 2 / 2

variable {summand pair width index : Type*} [Fintype pair] [Fintype width]
  [Fintype index] {seen : Set (summand × pair)} {left : summand → ℂ} {right : pair → ℂ}
  {eps decay gain : ℝ} {readout : Matrix summand width ℂ} {code : Matrix pair width ℝ}

/-- **What the limit says of the row of one summand**: with some step, as it is or corrected, it
loses `gain · |reading|² / (ε decay)` in the form; what it sends to the kernel is bounded by its
reading; and so is what a frame of the kernel costs in it. -/
theorem exists_summand_bound {frame : index → width → ℂ}
    (isFrame : IsKernelFrame (asComplex code) frame) (count_pos : 0 < Fintype.card index)
    (eps_pos : 0 < eps) (decay_pos : 0 < decay) (left_unit : ∀ column, ‖left column‖ = 1)
    (right_unit : ∀ row, ‖right row‖ = 1) (column : summand)
    (limit : ∀ place : width × Bool, decay * reIm (readout column place.1) place.2 =
      -(reIm ((mask seen (readout * (asComplex code)ᴴ - vecMulVec left right) * asComplex code)
          column place.1) place.2 /
        (|reIm ((mask seen (readout * (asComplex code)ᴴ - vecMulVec left right) * asComplex code)
          column place.1) place.2| + eps)))
    (fits : RealRowsFit (Fintype.card pair) (Fintype.card index) (eps / decay) gain) :
    ((∃ turn : ℝ, -(2 * Fintype.card index * turn *
          ‖reading (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) right column‖ ^ 2) +
        turn ^ 2 *
          ‖reading (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) right column‖ ^ 2 *
            frameCost (firstWeight eps decay (eps * decay / 100)
              (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) (asComplex code) column)
                frame +
        Fintype.card pair * ∑ vector, ‖∑ place, readout column place * frame vector place‖ ^ 2 ≤
          -(gain * ‖reading (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) right
            column‖ ^ 2 / (eps * decay))) ∨
      ∃ turn most : ℝ, 0 ≤ most ∧ (∀ place part, firstWeight eps decay (eps * decay / 100)
          (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) (asComplex code) column
            place part ≤ most) ∧
        -(2 * Fintype.card index * turn *
          ‖reading (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) right column‖ ^ 2) +
        2 * (turn ^ 2 *
          ‖reading (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) right column‖ ^ 2 *
            frameCost (firstWeight eps decay (eps * decay / 100)
              (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) (asComplex code) column)
                frame) +
        (∑ vector, ‖∑ place, readout column place * frame vector place‖ ^ 2) *
          (∑ row, ‖mask seen (readout * (asComplex code)ᴴ - vecMulVec left right) column row‖ ^ 2 +
            2 * most * ∑ place, ‖readout column place‖ ^ 2) ≤
          -(gain * ‖reading (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) right
            column‖ ^ 2 / (eps * decay))) ∧
      ∑ vector, ‖∑ place, readout column place * frame vector place‖ ^ 2 ≤
        4 / 27 * ‖reading (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) right
          column‖ ^ 2 / eps ^ 2 ∧
      ∀ share bound : ℝ, 0 < share → Fintype.card pair / 4 ≤ eps / decay * bound →
        frameCost (firstWeight eps decay (eps * decay / 100)
          (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) (asComplex code) column)
            frame ≤ eps * decay * costLevel (Fintype.card index) share (bound ^ 2 + 2 * bound) := by
  set gradient := mask seen (readout * (asComplex code)ᴴ - vecMulVec left right) with gradient_def
  set energy := -∑ place : width × Bool, reIm ((gradient * asComplex code) column place.1) place.2 *
    reIm (readout column place.1) place.2 with energy_def
  set errors := ∑ row, ‖gradient column row‖ ^ 2
  set square := ‖reading gradient right column‖
  set sent := ∑ vector, ‖∑ place, readout column place * frame vector place‖ ^ 2
  set high := (∑ place, ‖(gradient * asComplex code) column place‖ ^ 2) / eps ^ 2
  have ratio_pos : 0 < eps / decay := div_pos eps_pos decay_pos
  have count_pos' : (0 : ℝ) < Fintype.card index := by exact_mod_cast count_pos
  have energy_le : energy + errors ≤ square := row_energy_add_le left_unit column
  have square_le : square ^ 2 ≤ Fintype.card pair * errors :=
    norm_reading_sq_le gradient right_unit column
  have errors_nonneg : 0 ≤ errors := by positivity
  have sent_nonneg : 0 ≤ sent := by positivity
  obtain ⟨middle, middle_eq⟩ : ∃ middle : ℝ, middle * eps = decay * energy :=
    ⟨decay * energy / eps, by field_simp⟩
  have energy_eq : eps / decay * middle = energy := by
    field_simp
    linarith
  obtain ⟨peak, peak_nonneg, single, -, peak_le, above, below, weights_le, quarter, cubic⟩ :=
    isFrame.exists_peak_escape_le eps_pos decay_pos limit
      (sum_mul_frame_eq_zero isFrame gradient column) middle_eq
  have middle_nonneg := peak_nonneg.trans peak_le
  have cost (share : ℝ) (share_pos : 0 < share) : frameCost (firstWeight eps decay
      (eps * decay / 100) gradient (asComplex code) column) frame ≤
        eps * decay * costLevel (Fintype.card index) share high :=
    frameCost_le_costLevel isFrame eps_pos decay_pos share_pos _
  have high_nonneg : 0 ≤ high := by positivity
  have escape_le : decay ^ 2 * sent ≤ middle :=
    (mul_le_mul_of_nonneg_left (isFrame.bessel (readout column)) (sq_nonneg decay)).trans weights_le
  refine ⟨?_, ?_, fun share bound share_pos bound_ge => ?_⟩
  · obtain ⟨share, share_pos, first | second⟩ := fits square errors middle peak high
      (decay ^ 2 * sent) (norm_nonneg _) errors_nonneg peak_nonneg (by positivity)
      (by rw [energy_eq]; exact energy_le) square_le peak_le above below escape_le quarter cubic
    · refine Or.inl ⟨2 * (Fintype.card index / 2) / (eps * decay * costLevel (Fintype.card index)
        share high), le_trans (le_of_eq ?_) (plain_row_le (sent := sent) (gain := gain)
          (columns := Fintype.card pair / 2) (count := Fintype.card index / 2) eps_pos
            decay_pos (costLevel_pos count_pos' share_pos high_nonneg) (sq_nonneg square)
              (cost share share_pos) rfl
          ((le_of_eq (by ring)).trans (first.trans (le_of_eq (by ring)))))⟩
      ring
    · refine Or.inr ⟨(Fintype.card index / 2) / (eps * decay * costLevel (Fintype.card index) share
        high), _, ?_, fun place part => coordinateWeight_le eps_pos decay_pos peak_nonneg
          (single (place, part)), le_trans (le_of_eq ?_) (rescaled_row_le (sent := sent / 2)
            (errors := errors) (count := Fintype.card index / 2) eps_pos
              decay_pos (costLevel_pos count_pos' share_pos high_nonneg)
                (?_ : 0 ≤ (2 + peak) ^ 2 - 99 / 100) (sq_nonneg square) (by positivity)
                (cost share share_pos) rfl weights_le
                  ((le_of_eq (by ring)).trans (second.trans (le_of_eq (by ring)))))⟩
      · exact mul_nonneg (mul_nonneg eps_pos.le decay_pos.le) (by nlinarith)
      · ring
      · nlinarith
  · have scaled : decay ^ 2 * sent ≤ 4 / 27 * middle ^ 2 := by
      rcases middle_nonneg.eq_or_lt with zero | positive
      · rw [← zero] at escape_le ⊢
        linarith
      · refine le_of_mul_le_mul_right ?_ positive
        have := mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg peak] : middle ≤ high)
          (by positivity : 0 ≤ decay ^ 2 * sent)
        linarith
    have read : (eps / decay * middle) ^ 2 ≤ square ^ 2 :=
      pow_le_pow_left₀ (by positivity) (by linarith) 2
    rw [le_div_iff₀ (by positivity)]
    have value : sent * eps ^ 2 = (eps / decay) ^ 2 * (decay ^ 2 * sent) := by field_simp
    rw [value]
    nlinarith [mul_le_mul_of_nonneg_left scaled (sq_nonneg (eps / decay))]
  · have quarter_le : energy ≤ Fintype.card pair / 4 := by
      rcases (Nat.cast_nonneg (α := ℝ) (Fintype.card pair)).eq_or_lt with zero | positive
      · rw [← zero] at square_le ⊢
        nlinarith [norm_nonneg (reading gradient right column)]
      · refine le_of_mul_le_mul_left ?_ positive
        nlinarith [sq_nonneg (square - Fintype.card pair / 2)]
    have middle_le : middle ≤ bound := by
      refine le_of_mul_le_mul_left ?_ ratio_pos
      linarith
    refine (cost share share_pos).trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
    unfold costLevel
    have : high ≤ bound ^ 2 + 2 * bound := by nlinarith
    gcongr

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
