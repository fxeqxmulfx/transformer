module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersRowBound

/-!
# The seen cells of a table of phases at a second-order limit of AdamW, beyond the width `n`

Source: `review/flat_spectrum.md`, items WD10 and WD20; openai/grok at 3d64b1d8,
`grok/training.py`, `CustomAdamW.step`, for the identity of a limit. The statements are not there.

`AnswersNarrow` has the width `n + 1` and asks for `80 ‖K‖_S1² decay ≤ slack² ε`; `AnswersWide` has
no such condition and asks for the width `m + n`. For a table of phases, `K i c = left i · right c`,
there is something in between. Let `V` have a frame of `count` vectors in its kernel, and let the
constants satisfy `RowsFit`, an inequality between real numbers. Then at a second-order limit

* the readings of all rows are small: `gain ∑ |reading i|² ≤ ε decay · (costs of the rows of V)`
  (`reading_nonneg`), so the energies of all rows of `U` are;
* rows of small energies send little to the kernel of `V` (`exists_row_bound`), so the form in the
  direction of a column of the table bounds the errors in this column (`column_nonneg`);
* the costs of the rows of `V` depend on the same errors, with a factor of the order `decay⁴`, and
  the two bounds close (`exists_errors_le`).

The frame is the only thing that is asked of the width. Every `V` has it when the width is at least
`n + count`; at a smaller width a `V` has it when its rank is at most the width minus `count`
(`exists_isKernelFrame_of_rank`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

variable {m n k index : Type*} [Fintype m] [Fintype n] [Fintype k] [Fintype index]
  {eps decay : ℝ} {Ω : Set (m × n)} {left : m → ℂ} {right : n → ℂ} {U : Matrix m k ℂ}
  {V : Matrix n k ℂ} {frame : index → k → ℂ}

/-- What a frame pays in a row of `V`, by the squares of the errors in its column of the table. -/
lemma second_frameCost_le (isFrame : IsKernelFrame V frame) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (left_unit : ∀ i, ‖left i‖ = 1) (right_unit : ∀ c, ‖right c‖ = 1)
    (limit : ∀ q, decay * pairCoords U V q =
      -(pairField (fun X => mask Ω (X - vecMulVec left right)) (pairCoords U V) q /
        (|pairField (fun X => mask Ω (X - vecMulVec left right)) (pairCoords U V) q| + eps)))
    (column : n) {errors : ℝ}
    (errors_le : ∑ i, ‖mask Ω (U * Vᴴ - vecMulVec left right) i column‖ ^ 2 ≤ errors) :
    frameCost (secondWeight eps decay (eps * decay / 100)
      (mask Ω (U * Vᴴ - vecMulVec left right)) U column) frame ≤
        eps * decay * (4 * Fintype.card m * (decay / eps) ^ 2 * errors +
          (2 + 201 / 50 * Fintype.card index)) := by
  set G := mask Ω (U * Vᴴ - vecMulVec left right) with G_def
  set energy := -∑ place : k × Bool, reIm ((Gᴴ * U) column place.1) place.2 *
    reIm (V column place.1) place.2 with energy_def
  have places (place : k × Bool) : decay * reIm (V column place.1) place.2 =
      -(reIm ((Gᴴ * U) column place.1) place.2 /
        (|reIm ((Gᴴ * U) column place.1) place.2| + eps)) := by
    have := limit (Sum.inr (column, place.1), place.2)
    rwa [pairField_pairCoords] at this
  have energy_nonneg : 0 ≤ energy := by
    rw [energy_def, ← Finset.sum_neg_distrib]
    refine Finset.sum_nonneg fun place _ => ?_
    refine nonneg_of_mul_nonneg_right (a := decay) ?_ decay_pos
    have split : decay * -(reIm ((Gᴴ * U) column place.1) place.2 * reIm (V column place.1) place.2) =
        -(reIm ((Gᴴ * U) column place.1) place.2) * (decay * reIm (V column place.1) place.2) := by
      ring
    rw [split, places, neg_mul_neg, ← mul_div_assoc]
    exact div_nonneg (mul_self_nonneg _) (by positivity)
  have energy_sq : energy ^ 2 ≤ Fintype.card m * errors :=
    (column_energy_sq_le left_unit right_unit column energy_nonneg energy_def).trans
      (mul_le_mul_of_nonneg_left errors_le (Nat.cast_nonneg _))
  have slopes := sum_slope_sq_le eps_pos decay_pos places energy_def.ge
  rw [sum_reIm_sq] at slopes
  have high : (∑ j, ‖(Gᴴ * U) column j‖ ^ 2) / eps ^ 2 ≤
      2 * Fintype.card m * (decay / eps) ^ 2 * errors + 1 := by
    rw [div_le_iff₀ (by positivity)]
    have value : (2 * Fintype.card m * (decay / eps) ^ 2 * errors + 1) * eps ^ 2 =
        2 * decay ^ 2 * (Fintype.card m * errors) + eps ^ 2 := by
      field_simp
    rw [value]
    nlinarith [mul_le_mul_of_nonneg_left energy_sq (by positivity : 0 ≤ 2 * decay ^ 2),
      sq_nonneg (decay * energy - eps)]
  refine (frameCost_le_costLevel isFrame eps_pos decay_pos one_pos _).trans
    (mul_le_mul_of_nonneg_left ?_ (by positivity))
  unfold costLevel
  linarith

/-- **At a second-order limit of AdamW for a table of phases the errors bound themselves.** `V`
sends `count` orthonormal vectors to zero, which every `V` does when the width is at least
`n + count`; the form is at least `-ε decay / 100 · |d|²`, and the constants satisfy `RowsFit`. Then
some number `largest` is at least the square of every seen error, and `4 count² · largest` is at
most `level` times `8 n decay / (27 gain ε) + 1` times
`4 m decay⁴ · largest + (2 + 4.02 count) (ε decay)²`. For constants for which the factor of
`largest` on the right is below `4 count²` this bounds every seen error.

Not promised: anything about a cell outside `Ω`, or that a run arrives at such factors. -/
theorem exists_errors_le {gain share bound level : ℝ} (isFrame : IsKernelFrame V frame)
    (count_pos : 0 < Fintype.card index) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (gain_pos : 0 < gain) (share_pos : 0 < share)
    (left_unit : ∀ i, ‖left i‖ = 1) (right_unit : ∀ c, ‖right c‖ = 1)
    (limit : ∀ q, decay * pairCoords U V q =
      -(pairField (fun X => mask Ω (X - vecMulVec left right)) (pairCoords U V) q /
        (|pairField (fun X => mask Ω (X - vecMulVec left right)) (pairCoords U V) q| + eps)))
    (curved : ∀ direction, -(eps * decay / 100) * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Ω (X - vecMulVec left right)) eps decay (pairCoords U V) direction)
    (fits : RowsFit (Fintype.card n) (Fintype.card index) (eps / decay) gain)
    (bound_ge : Fintype.card n / 4 ≤ eps / decay * bound) (level_pos : 0 < level)
    (level_ge : costLevel (Fintype.card index) share (bound ^ 2 + 2 * bound) ≤ level) :
    ∃ largest : ℝ, (∀ cell ∈ Ω,
        ‖(U * Vᴴ) cell.1 cell.2 - vecMulVec left right cell.1 cell.2‖ ^ 2 ≤ largest) ∧
      4 * (Fintype.card index : ℝ) ^ 2 * largest ≤
        level * (8 * Fintype.card n * decay / (27 * gain * eps) + 1) *
          (4 * Fintype.card m * decay ^ 4 * largest +
            (2 + 201 / 50 * Fintype.card index) * (eps * decay) ^ 2) := by
  classical
  have unit_pos : 0 < eps * decay := mul_pos eps_pos decay_pos
  rcases isEmpty_or_nonempty n with empty | inhabited
  · exact ⟨0, fun cell _ => (empty.false cell.2).elim, by
      rw [mul_zero]
      positivity⟩
  set G := mask Ω (U * Vᴴ - vecMulVec left right) with G_def
  obtain ⟨worst, -, highest⟩ := Finset.exists_max_image Finset.univ
    (fun c => ∑ i, ‖G i c‖ ^ 2) Finset.univ_nonempty
  set largest := ∑ i, ‖G i worst‖ ^ 2
  have largest_nonneg : 0 ≤ largest := by positivity
  refine ⟨largest, fun cell seen => ?_, ?_⟩
  · have entry : ‖(U * Vᴴ) cell.1 cell.2 - vecMulVec left right cell.1 cell.2‖ = ‖G cell.1 cell.2‖ := by
      simp [G_def, mask, seen]
    rw [entry]
    exact (Finset.single_le_sum (f := fun i => ‖G i cell.2‖ ^ 2) (fun i _ => sq_nonneg _)
      (Finset.mem_univ cell.1)).trans (highest cell.2 (Finset.mem_univ _))
  have rows := exists_row_bound isFrame count_pos eps_pos decay_pos left_unit right_unit limit fits
  rw [← G_def] at rows
  set paid := eps * decay * (4 * Fintype.card m * (decay / eps) ^ 2 * largest +
    (2 + 201 / 50 * Fintype.card index))
  have paid_nonneg : 0 ≤ paid := by positivity
  have second (c : n) := second_frameCost_le isFrame eps_pos decay_pos left_unit right_unit limit c
    (highest c (Finset.mem_univ c))
  rw [← G_def] at second
  have form := reading_nonneg isFrame left_unit right_unit eps_pos decay_pos (by positivity) curved
    fun i => (rows i).1
  rw [← G_def] at form
  have secondSum := Finset.sum_le_sum fun c (_ : c ∈ Finset.univ) => second c
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at secondSum
  change _ ≤ (Fintype.card n : ℝ) * paid at secondSum
  rw [Finset.sum_neg_distrib, ← Finset.sum_div, ← Finset.mul_sum] at form
  have read : ∑ i, ‖reading G right i‖ ^ 2 ≤ eps * decay * (Fintype.card n * paid) / gain := by
    have spent : gain * (∑ i, ‖reading G right i‖ ^ 2) / (eps * decay) ≤ Fintype.card n * paid := by
      linarith [form.trans (add_le_add_right secondSum _)]
    rw [div_le_iff₀ unit_pos] at spent
    rw [le_div_iff₀ gain_pos]
    linarith
  have sent : 2 * ∑ i, ∑ l, ‖∑ j, U i j * frame l j‖ ^ 2 ≤
      8 * Fintype.card n * decay / (27 * gain * eps) * paid := by
    have each := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => (rows i).2.1
    rw [← Finset.sum_div, ← Finset.mul_sum] at each
    have scaled := mul_le_mul_of_nonneg_left read (by positivity : 0 ≤ 8 / (27 * eps ^ 2))
    refine (?_ : _ ≤ 8 / (27 * eps ^ 2) * ∑ i, ‖reading G right i‖ ^ 2).trans (scaled.trans_eq ?_)
    · refine (mul_le_mul_of_nonneg_left each zero_le_two).trans_eq ?_
      field_simp
      ring
    · field_simp
  have column := column_nonneg isFrame curved (mul_pos unit_pos level_pos)
    (fun i => ((rows i).2.2 share bound share_pos bound_ge).trans
      (mul_le_mul_of_nonneg_left level_ge unit_pos.le)) worst
  have inner := add_le_add sent (second worst)
  refine column.trans ((mul_le_mul_of_nonneg_left inner (mul_pos unit_pos level_pos).le).trans_eq ?_)
  simp only [paid]
  field_simp

/-- The error of the factors `(1 / 2, 0)` and `(1 / 2, 0)` of the table `1`. -/
lemma mask_half_product : mask Set.univ (!![(1 / 2 : ℂ), 0] * !![(1 / 2 : ℂ), 0]ᴴ -
    vecMulVec (fun _ : Fin 1 => 1) (fun _ : Fin 1 => 1)) = !![((-3 / 4 : ℝ) : ℂ)] := by
  ext row column
  fin_cases row
  fin_cases column
  simp [mask, vecMulVec_apply, vecMul, dotProduct, map_ofNat]
  norm_num

/-- An explicit limit: these factors at `ε = 1` and decay `6 / 11`. The gradient is `-3 / 8` in the
first column, and `6 / 11 · 1 / 2 = (3 / 8) / (3 / 8 + 1)`. -/
example := second_frameCost_le (Ω := Set.univ) (left := fun _ : Fin 1 => 1)
  (right := fun _ : Fin 1 => 1) (U := !![(1 / 2 : ℂ), 0]) (V := !![(1 / 2 : ℂ), 0])
  (index := Fin 1) (frame := fun _ => ![0, 1]) (eps := 1) (decay := 6 / 11) (errors := 9 / 16)
  ⟨fun _ => by ext; simp [Matrix.mulVec, dotProduct], by simp, fun row => by simp⟩ one_pos
  (by norm_num) (by simp) (by simp) (fun q => by
    rw [pairField_pairCoords, mask_half_product]
    rcases q with ⟨⟨row, column⟩ | ⟨row, column⟩, part⟩ <;> fin_cases row <;> fin_cases column <;>
      cases part <;> norm_num [pairCoords, reIm, Matrix.mul_apply, vecMul, dotProduct, map_ofNat,
        abs_of_neg]) 0 (by
    rw [mask_half_product]
    norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
