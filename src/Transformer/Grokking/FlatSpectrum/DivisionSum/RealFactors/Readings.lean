module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Cost

/-!
# The form in the direction of the table

Source: `review/flat_spectrum.md`, items WD10 and WD20, for the directions `(a zᴴ, b zᴴ)`; the table
`ψ(a / b) ψ(c)` of the task of `experiments/capri_milli_v3/README.md`; `AnswersReading` for two
complex factors. The statements are not there.

The codes send a frame of real vectors to zero. All pairs move along it, by the phases of the table.
The summand `c` gains the square of its reading, and pays the number of the pairs for each square of
what its row sends to the frame, or with the correction only the squares of its errors
(`reading_form_nonneg`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence

variable {summand pair width index : Type*} [Fintype summand] [Fintype pair] [Fintype width]
  [Fintype index] {seen : Set (summand × pair)} {left : summand → ℂ} {right : pair → ℂ}
  {eps decay margin : ℝ} {readout : Matrix summand width ℂ} {code : Matrix pair width ℝ}
  {vectors : index → width → ℝ}

omit [Fintype summand] in
/-- A row that is corrected leaves its errors only. -/
lemma sum_norm_sq_corrected (left_unit : ∀ column, ‖left column‖ = 1) (product : Matrix summand pair ℂ)
    (scale : summand → ℝ) {column : summand} (chosen : scale column = -1) :
    ∑ row, ‖mask seen (of fun column row => scale column * (star (left column) * product column row) +
        right row) column row‖ ^ 2 =
      ∑ row, ‖mask seen (product - vecMulVec left right) column row‖ ^ 2 := by
  refine Finset.sum_congr rfl fun row _ => ?_
  simp only [mask, of_apply, Matrix.sub_apply, vecMulVec_apply, chosen]
  split_ifs
  · have length : star (left column) * left column = 1 := by
      rw [Complex.star_def, Complex.conj_mul', left_unit]
      norm_num
    have value : ((-1 : ℝ) : ℂ) * (star (left column) * product column row) + right row =
        -star (left column) * (product column row - left column * right row) := by
      push_cast
      linear_combination -(right row) * length
    rw [value, norm_mul, norm_neg, norm_star, left_unit, one_mul]
  · rfl

/-- The real part of `conj z · (-turn · z)`. -/
lemma re_star_mul_neg (value : ℂ) (turn : ℝ) :
    (star value * (-(turn : ℂ) * value)).re = -(turn * ‖value‖ ^ 2) := by
  have square := Complex.conj_mul' value
  have same : star value * (-(turn : ℂ) * value) = ((-(turn * ‖value‖ ^ 2) : ℝ) : ℂ) := by
    push_cast
    rw [← square, Complex.star_def]
    ring
  rw [same, Complex.ofReal_re]

/-- The square of a multiple. -/
lemma norm_neg_mul_sq (value : ℂ) (turn : ℝ) :
    ‖-(turn : ℂ) * value‖ ^ 2 = turn ^ 2 * ‖value‖ ^ 2 := by
  rw [norm_mul, mul_pow, norm_neg, Complex.norm_real, Real.norm_eq_abs, sq_abs]

omit [Fintype pair] in
/-- The vectors of a real frame as the lemmas of `Turn` and `Form` ask for them. -/
lemma real_frame_facts
    (isFrame : IsKernelFrame (asComplex code) fun index place => (vectors index place : ℂ))
    (vector : index) : code *ᵥ vectors vector = 0 ∧ ∑ place, vectors vector place ^ 2 = 1 := by
  constructor
  · funext row
    have entry := congrFun (isFrame.kernel vector) row
    simp only [mulVec, dotProduct, asComplex_apply, Pi.zero_apply] at entry ⊢
    exact_mod_cast entry
  · simpa using isFrame.unit vector

/-- **The form in the direction of the table.** Let every summand have a bound for what its row adds
to the form, as it is or corrected. Then these bounds and the costs of the codes are together
nonnegative. -/
theorem reading_form_nonneg
    (isFrame : IsKernelFrame (asComplex code) fun index place => (vectors index place : ℂ))
    (left_unit : ∀ column, ‖left column‖ = 1) (right_unit : ∀ row, ‖right row‖ = 1)
    (eps_pos : 0 < eps) (decay_pos : 0 < decay) (margin_nonneg : 0 ≤ margin)
    (curved : RealCurved seen (vecMulVec left right) eps decay margin readout code)
    {bound : summand → ℝ} (rows : ∀ column,
      (∃ turn : ℝ, -(2 * Fintype.card index * turn *
          ‖reading (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) right column‖ ^ 2) +
        turn ^ 2 *
          ‖reading (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) right column‖ ^ 2 *
            frameCost (firstWeight eps decay margin
              (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) (asComplex code) column)
                (fun index place => (vectors index place : ℂ)) +
        Fintype.card pair * ∑ vector, ‖∑ place, readout column place * vectors vector place‖ ^ 2 ≤
          bound column) ∨
      ∃ turn most : ℝ, 0 ≤ most ∧ (∀ place part, firstWeight eps decay margin
          (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) (asComplex code) column
            place part ≤ most) ∧
        -(2 * Fintype.card index * turn *
          ‖reading (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) right column‖ ^ 2) +
        2 * (turn ^ 2 *
          ‖reading (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) right column‖ ^ 2 *
            frameCost (firstWeight eps decay margin
              (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) (asComplex code) column)
                (fun index place => (vectors index place : ℂ))) +
        (∑ vector, ‖∑ place, readout column place * vectors vector place‖ ^ 2) *
          (∑ row, ‖mask seen (readout * (asComplex code)ᴴ - vecMulVec left right) column row‖ ^ 2 +
            2 * most * ∑ place, ‖readout column place‖ ^ 2) ≤ bound column) :
    0 ≤ ∑ column, bound column + ∑ vector, ∑ row, codeCost eps decay margin
      (mask seen (readout * (asComplex code)ᴴ - vecMulVec left right)) readout (vectors vector) row := by
  set gradient := mask seen (readout * (asComplex code)ᴴ - vecMulVec left right) with gradient_def
  have chosen (column : summand) : ∃ (step : ℂ) (scale : ℝ), ∀ scales : summand → ℝ,
      scales column = scale → ∑ vector, (2 * (star (reading gradient right column) * step).re +
        ‖∑ place, readout column place * (vectors vector place : ℂ)‖ ^ 2 * ∑ row, ‖mask seen
          (of fun column row => scales column * (star (left column) *
            (readout * (asComplex code)ᴴ) column row) + right row) column row‖ ^ 2 +
        twoTurnCost (firstWeight eps decay margin gradient (asComplex code) column) (vectors vector)
          (readout column) (left column) step scale) ≤ bound column := by
    have costs : ∑ vector, vectorCost (firstWeight eps decay margin gradient (asComplex code) column)
        (vectors vector) = frameCost (firstWeight eps decay margin gradient (asComplex code) column)
          fun index place => (vectors index place : ℂ) := rfl
    rcases rows column with ⟨turn, le⟩ | ⟨turn, most, most_nonneg, weight_le, le⟩
    · refine ⟨-(turn : ℂ) * reading gradient right column, 0, fun scales zero => ?_⟩
      have full : ∑ row, ‖mask seen (of fun column row => scales column * (star (left column) *
          (readout * (asComplex code)ᴴ) column row) + right row) column row‖ ^ 2 ≤
            Fintype.card pair := by
        refine (Finset.sum_le_sum fun row _ => (?_ : _ ≤ (1 : ℝ))).trans_eq (by simp)
        simp only [mask, of_apply, zero, Complex.ofReal_zero, zero_mul, zero_add]
        split_ifs
        · rw [right_unit, one_pow]
        · simp
      simp only [re_star_mul_neg, twoTurnCost_zero, norm_neg_mul_sq, Finset.sum_add_distrib,
        ← Finset.sum_mul, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, costs]
      have sent : 0 ≤ ∑ vector, ‖∑ place, readout column place * (vectors vector place : ℂ)‖ ^ 2 := by
        positivity
      nlinarith [mul_le_mul_of_nonneg_left full sent]
    · refine ⟨-(turn : ℂ) * reading gradient right column, -1, fun scales same => ?_⟩
      have paid (vector : index) := twoTurnCost_le (fun place part => coordinateWeight_nonneg eps_pos
        decay_pos margin_nonneg (reIm ((gradient * asComplex code) column place) part)) weight_le
          most_nonneg (real_frame_facts isFrame vector).2 (readout column) (left_unit column)
            (-(turn : ℂ) * reading gradient right column)
      have summed := Finset.sum_le_sum fun vector (_ : vector ∈ Finset.univ) => paid vector
      simp only [norm_neg_mul_sq, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum] at summed
      rw [sum_norm_sq_corrected left_unit _ scales same]
      simp only [re_star_mul_neg, Finset.sum_add_distrib, ← Finset.sum_mul, Finset.sum_const,
        Finset.card_univ, nsmul_eq_mul]
      have value : ∑ vector, vectorCost (fun place part => coordinateWeight eps decay margin
          (reIm ((gradient * asComplex code) column place) part)) (vectors vector) =
            frameCost (firstWeight eps decay margin gradient (asComplex code) column)
              fun index place => (vectors index place : ℂ) := rfl
      rw [value] at summed
      unfold firstWeight at summed ⊢ le
      linarith
  choose step scale fits using chosen
  have total := Finset.sum_nonneg fun vector (_ : vector ∈ Finset.univ) => two_turns_nonneg curved
    (real_frame_facts isFrame vector).1 (real_frame_facts isFrame vector).2 left step scale right
  rw [Finset.sum_add_distrib, Finset.sum_comm] at total
  simp only [right_unit, one_pow, one_mul] at total
  exact total.trans (add_le_add_left (Finset.sum_le_sum fun column _ => fits column scale rfl) _)

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
