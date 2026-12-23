module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.MaxMarginPlan
public import Transformer.Grokking.FlatSpectrum.PatternGraph
public import Transformer.Grokking.FlatSpectrum.WeightedMinimum

/-!
# On a connected pattern the rank-one table is the only one-sided fit of its norm

Source: `review/flat_spectrum.md`, *Exact recovery of a rank-one kernel*, Theorem G, item 2, with
its equations `X_ij = a_i b_j` on the seen cells relaxed to the inequalities
`ρ ≤ Re (X_ij / (a_i b_j))` (added). Let `Ω` carry a transport plan from `|a_i|²` to `|b_j|²`, all
nonzero, let its cells connect the rows with the columns, and let `‖X‖_S1 ≤ ρ ∑ |a_i|²`. Write
`X = U Vᴴ` with `½ (‖U‖² + ‖V‖²) = ‖X‖_S1`, and let `x_i = u_i / a_i` and `y_j = v_j / conj b_j`.

Every row and every column carries mass, so by `eq_of_plan_pos` every `x_i` and every `y_j` has
the square norm `ρ`. At any cell of `Ω`, with mass or without,
`‖x_i − y_j‖² = 2 ρ − 2 Re ⟨x_i, y_j⟩ ≤ 0`, so `x_i = y_j`. Since `Ω` is connected, all these
vectors are one vector of square norm `ρ`, and `X_ij = a_i b_j ⟨x_i, y_j⟩ = ρ a_i b_j`
(`eq_smul_vecMulVec_of_le_reading`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Finset

variable {rows columns : Type*} [Fintype rows] [Fintype columns] [DecidableEq columns]
  {left : rows → ℂ} {right : columns → ℂ} {seen : Set (rows × columns)}
  {plan : rows → columns → ℝ}

/-- **The rank-one table is the only fit from one side of its norm**: let `Ω` connect the rows
with the columns and carry a plan from `|a_i|²` to `|b_j|²`, all of them nonzero. If
`ρ ≤ Re (X_ij / (a_i b_j))` on `Ω` and `‖X‖_S1 ≤ ρ ∑ |a_i|²`, then `X = ρ a bᵀ`. -/
theorem eq_smul_vecMulVec_of_le_reading
    (left_ne : ∀ row, left row ≠ 0) (right_ne : ∀ column, right column ≠ 0)
    (transport : IsTransportPlan seen (fun row => ‖left row‖ ^ 2)
      (fun column => ‖right column‖ ^ 2) plan)
    (connected : (patternGraph seen).Connected) {X : Matrix rows columns ℂ} {level : ℝ}
    (reading : ∀ cell ∈ seen,
      level ≤ ((left cell.1)⁻¹ * X cell.1 cell.2 * (right cell.2)⁻¹).re)
    (cost : nuclearNorm X ≤ level * ∑ row, ‖left row‖ ^ 2) :
    X = level • vecMulVec left right := by
  obtain ⟨_, U, V, rfl, half⟩ := (nuclearNorm_isLeast X).1
  have pair {row : rows} {column : columns} (mass : 0 < plan row column) :=
    eq_of_plan_pos left_ne right_ne transport reading (by linarith) mass
  have row_norm (row : rows) : ∑ index, ‖(left row)⁻¹ * U row index‖ ^ 2 = level := by
    have total : 0 < ∑ column, plan row column := by
      rw [transport.2.2.1 row]
      exact pow_pos (norm_pos_iff.mpr (left_ne row)) 2
    obtain ⟨column, -, mass⟩ := exists_lt_of_sum_lt (s := univ) (f := fun _ => (0 : ℝ))
      (by simpa using total)
    exact (pair mass).2
  have column_norm (column : columns) :
      ∑ index, ‖(star (right column))⁻¹ * V column index‖ ^ 2 = level := by
    have total : 0 < ∑ row, plan row column := by
      rw [transport.2.2.2 column]
      exact pow_pos (norm_pos_iff.mpr (right_ne column)) 2
    obtain ⟨row, -, mass⟩ := exists_lt_of_sum_lt (s := univ) (f := fun _ => (0 : ℝ))
      (by simpa using total)
    rw [← (pair mass).2]
    exact sum_congr rfl fun index _ => by rw [congrFun (pair mass).1 index]
  have expand (row : rows) (column : columns) := sum_norm_sq_sub_eq
    (of fun row index => (left row)⁻¹ * U row index)
    (of fun column index => (star (right column))⁻¹ * V column index) row column
  simp only [of_apply, rowDiv_mul_apply, row_norm, column_norm] at expand
  have agree (row : rows) (column : columns) :=
    rigid_of_preconnected connected.preconnected
      (fun row index => (left row)⁻¹ * U row index)
      (fun column index => -((star (right column))⁻¹ * V column index)) (fun cell inside => by
        have zero : ∑ index, ‖(left cell.1)⁻¹ * U cell.1 index -
            (star (right cell.2))⁻¹ * V cell.2 index‖ ^ 2 = 0 :=
          le_antisymm (by linarith [expand cell.1 cell.2, reading cell inside])
            (sum_nonneg fun _ _ => sq_nonneg _)
        funext index
        have term := (sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp zero index
          (mem_univ index)
        exact (sub_eq_add_neg _ _).symm.trans
          (norm_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp term))) row column
  ext row column
  have entry := rowDiv_mul_apply left right U V row column
  have value : ((of fun row index => (left row)⁻¹ * U row index) *
      (of fun column index => (star (right column))⁻¹ * V column index)ᴴ) row column =
        (level : ℂ) := by
    rw [← row_norm row, Matrix.mul_apply, Complex.ofReal_sum]
    refine sum_congr rfl fun index _ => ?_
    have same := (add_neg_eq_zero (a := (left row)⁻¹ * U row index)).mp
      (congrFun (agree row column) index)
    rw [conjTranspose_apply, of_apply, of_apply, ← same, Complex.star_def, Complex.mul_conj',
      Complex.ofReal_pow]
  rw [value] at entry
  have left_nonzero := left_ne row
  have right_nonzero := right_ne column
  rw [Matrix.smul_apply, vecMulVec_apply, Complex.real_smul, entry]
  field_simp

/-- The table `(2, 1)(1, 2)ᵀ` on the three cells other than `(1, 0)`, with `ρ = 1`. -/
example := eq_smul_vecMulVec_of_le_reading (by simp [Fin.forall_fin_two])
  (by simp [Fin.forall_fin_two]) isTransportPlan_threeCells
  ((rigid_iff_connected _).mp rigid_ne_one_zero) (X := vecMulVec ![2, 1] ![1, 2]) (level := 1)
  (fun cell _ => by
    obtain ⟨row, column⟩ := cell
    fin_cases row <;> fin_cases column <;> simp [vecMulVec_apply])
  (by rw [one_mul, nuclearNorm_vecMulVec_of_transport isTransportPlan_threeCells])

end Transformer.Grokking.FlatSpectrum.DivisionSum
