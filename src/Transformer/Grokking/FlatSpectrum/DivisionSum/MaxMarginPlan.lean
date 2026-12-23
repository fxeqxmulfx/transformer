module

public import Transformer.Grokking.FlatSpectrum.WeightedRecovery

/-!
# A transport plan is a dual certificate for a rank-one table

Source: `review/flat_spectrum.md`, *Exact recovery of a rank-one kernel*, Theorem G, item 1,
without its equations on the seen cells (added). Let `a_i` and `b_j` be nonzero and let `T` be a
transport plan on `Ω` from `|a_i|²` to `|b_j|²`. The *reading* of a matrix `X` at a cell is
`Re (X_ij / (a_i b_j))`; the table `a bᵀ` has the reading `1` everywhere. Write `X = U Vᴴ` with
`½ (‖U‖² + ‖V‖²) = ‖X‖_S1`, and let `x_i = u_i / a_i` and `y_j = v_j / conj b_j`, so that the
reading at `(i, j)` is `Re ⟨x_i, y_j⟩`.

* `∑ T_ij ‖x_i − y_j‖² = ‖U‖² + ‖V‖² − 2 ∑ T_ij Re ⟨x_i, y_j⟩` for every `X`
  (`sum_plan_mul_norm_sq_sub`). The left side is not negative, so
  `∑ T_ij Re (X_ij / (a_i b_j)) ≤ ‖X‖_S1` (`sum_plan_mul_reading_le_nuclearNorm`).
* Let every reading on `Ω` be at least `ρ`, and let `½ (‖U‖² + ‖V‖²) ≤ ρ ∑ |a_i|²`, the norm of
  `ρ a bᵀ`. Then `∑ T_ij (‖x_i − y_j‖² + 2 (Re ⟨x_i, y_j⟩ − ρ)) ≤ 0` with no negative term, so
  `x_i = y_j` and `‖x_i‖² = Re ⟨x_i, y_j⟩ = ρ` wherever `T_ij > 0` (`eq_of_plan_pos`).

`MaxMarginRankOne` draws the conclusion `X = ρ a bᵀ` when `Ω` is connected. The witness is
`a = (2, 1)`, `b = (1, 2)` on the three cells of `Fin 2 × Fin 2` other than `(1, 0)`
(`isTransportPlan_threeCells`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Finset

variable {rows columns inner : Type*} [Fintype rows] [Fintype columns] [Fintype inner]
  {left : rows → ℂ} {right : columns → ℂ} {seen : Set (rows × columns)}
  {plan : rows → columns → ℝ}

/-- For a plan from `|a_i|²` to `|b_j|²` with nonzero `a_i`, `b_j`, and for all factors `U`, `V`:
`∑ T_ij ‖u_i / a_i − v_j / conj b_j‖² = ‖U‖² + ‖V‖² − 2 ∑ T_ij Re ((U Vᴴ)_ij / (a_i b_j))`. -/
lemma sum_plan_mul_norm_sq_sub (left_ne : ∀ row, left row ≠ 0)
    (right_ne : ∀ column, right column ≠ 0)
    (transport : IsTransportPlan seen (fun row => ‖left row‖ ^ 2)
      (fun column => ‖right column‖ ^ 2) plan)
    (U : Matrix rows inner ℂ) (V : Matrix columns inner ℂ) :
    ∑ row, ∑ column, plan row column *
        ∑ index, ‖(left row)⁻¹ * U row index - (star (right column))⁻¹ * V column index‖ ^ 2 =
      frobeniusSq U + frobeniusSq V - 2 * ∑ row, ∑ column, plan row column *
        ((left row)⁻¹ * (U * Vᴴ) row column * (right column)⁻¹).re := by
  have identity := sum_sum_mul_norm_sq_sub plan (of fun row index => (left row)⁻¹ * U row index)
    (of fun column index => (star (right column))⁻¹ * V column index)
  simp only [of_apply, rowDiv_mul_apply] at identity
  have row_mass (row : rows) : (∑ column, plan row column) *
      ∑ index, ‖(left row)⁻¹ * U row index‖ ^ 2 = ∑ index, ‖U row index‖ ^ 2 := by
    rw [transport.2.2.1 row, mul_sum]
    refine sum_congr rfl fun index _ => ?_
    rw [norm_mul, norm_inv, mul_pow, inv_pow,
      mul_inv_cancel_left₀ (pow_ne_zero 2 (norm_ne_zero_iff.mpr (left_ne row)))]
  have column_mass (column : columns) : (∑ row, plan row column) *
      ∑ index, ‖(star (right column))⁻¹ * V column index‖ ^ 2 =
        ∑ index, ‖V column index‖ ^ 2 := by
    rw [transport.2.2.2 column, mul_sum]
    refine sum_congr rfl fun index _ => ?_
    rw [norm_mul, norm_inv, norm_star, mul_pow, inv_pow,
      mul_inv_cancel_left₀ (pow_ne_zero 2 (norm_ne_zero_iff.mpr (right_ne column)))]
  simp only [row_mass, column_mass] at identity
  rw [identity, frobeniusSq, frobeniusSq]

/-- **The plan is a dual certificate of the nuclear norm**: for a plan from `|a_i|²` to `|b_j|²`
with nonzero `a_i`, `b_j`, every matrix has `∑ T_ij Re (X_ij / (a_i b_j)) ≤ ‖X‖_S1`. -/
theorem sum_plan_mul_reading_le_nuclearNorm [DecidableEq columns]
    (left_ne : ∀ row, left row ≠ 0) (right_ne : ∀ column, right column ≠ 0)
    (transport : IsTransportPlan seen (fun row => ‖left row‖ ^ 2)
      (fun column => ‖right column‖ ^ 2) plan) (X : Matrix rows columns ℂ) :
    ∑ row, ∑ column, plan row column *
      ((left row)⁻¹ * X row column * (right column)⁻¹).re ≤ nuclearNorm X := by
  obtain ⟨_, U, V, product, cost⟩ := (nuclearNorm_isLeast X).1
  have identity := sum_plan_mul_norm_sq_sub left_ne right_ne transport U V
  have nonneg : 0 ≤ ∑ row, ∑ column, plan row column *
      ∑ index, ‖(left row)⁻¹ * U row index - (star (right column))⁻¹ * V column index‖ ^ 2 :=
    sum_nonneg fun row _ => sum_nonneg fun column _ =>
      mul_nonneg (transport.1 row column) (sum_nonneg fun _ _ => sq_nonneg _)
  rw [← product] at identity
  linarith

/-- **Equality in the certificate**: let every reading on the seen cells be at least `ρ`, and let
`‖U‖² + ‖V‖² ≤ 2 ρ ∑ |a_i|²`. Then at a cell that carries mass the vectors `u_i / a_i` and
`v_j / conj b_j` agree, and their square norm is `ρ`. -/
lemma eq_of_plan_pos (left_ne : ∀ row, left row ≠ 0)
    (right_ne : ∀ column, right column ≠ 0)
    (transport : IsTransportPlan seen (fun row => ‖left row‖ ^ 2)
      (fun column => ‖right column‖ ^ 2) plan)
    {U : Matrix rows inner ℂ} {V : Matrix columns inner ℂ} {level : ℝ}
    (reading : ∀ cell ∈ seen,
      level ≤ ((left cell.1)⁻¹ * (U * Vᴴ) cell.1 cell.2 * (right cell.2)⁻¹).re)
    (cost : frobeniusSq U + frobeniusSq V ≤ 2 * (level * ∑ row, ‖left row‖ ^ 2))
    {row : rows} {column : columns} (mass : 0 < plan row column) :
    (fun index => (left row)⁻¹ * U row index) =
        (fun index => (star (right column))⁻¹ * V column index) ∧
      ∑ index, ‖(left row)⁻¹ * U row index‖ ^ 2 = level := by
  set difference : rows → columns → ℝ := fun row column =>
    ∑ index, ‖(left row)⁻¹ * U row index - (star (right column))⁻¹ * V column index‖ ^ 2
  set excess : rows → columns → ℝ := fun row column =>
    ((left row)⁻¹ * (U * Vᴴ) row column * (right column)⁻¹).re - level
  have difference_nonneg (row : rows) (column : columns) : 0 ≤ difference row column :=
    sum_nonneg fun _ _ => sq_nonneg _
  have term_nonneg (row : rows) (column : columns) :
      0 ≤ plan row column * (difference row column + 2 * excess row column) := by
    by_cases inside : (row, column) ∈ seen
    · have bound := reading _ inside
      exact mul_nonneg (transport.1 row column)
        (by linarith [difference_nonneg row column, sub_nonneg.mpr bound])
    · rw [transport.2.1 row column inside, zero_mul]
  have total : ∑ row, ∑ column,
      plan row column * (difference row column + 2 * excess row column) ≤ 0 := by
    have identity := sum_plan_mul_norm_sq_sub left_ne right_ne transport U V
    have masses : ∑ row, ∑ column, plan row column * level =
        level * ∑ row, ‖left row‖ ^ 2 := by
      rw [mul_sum]
      exact sum_congr rfl fun row _ => by rw [← sum_mul, transport.2.2.1 row, mul_comm]
    have split : ∑ row, ∑ column,
        plan row column * (difference row column + 2 * excess row column) =
          ∑ row, ∑ column, plan row column * difference row column +
            2 * ∑ row, ∑ column, plan row column *
              ((left row)⁻¹ * (U * Vᴴ) row column * (right column)⁻¹).re -
            2 * ∑ row, ∑ column, plan row column * level := by
      simp only [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
      exact sum_congr rfl fun row _ => sum_congr rfl fun column _ => by
        simp only [excess]
        ring
    rw [split, identity, masses]
    linarith
  have row_zero := (sum_eq_zero_iff_of_nonneg fun row _ =>
    sum_nonneg fun column _ => term_nonneg row column).mp
      (le_antisymm total (sum_nonneg fun row _ => sum_nonneg fun column _ =>
        term_nonneg row column)) row (mem_univ row)
  have cell_zero := (sum_eq_zero_iff_of_nonneg fun column _ => term_nonneg row column).mp
    row_zero column (mem_univ column)
  have inside : (row, column) ∈ seen := by
    by_contra outside
    exact mass.ne' (transport.2.1 row column outside)
  have excess_nonneg : 0 ≤ excess row column := sub_nonneg.mpr (reading _ inside)
  have parts := (mul_eq_zero.mp cell_zero).resolve_left mass.ne'
  have difference_zero : difference row column = 0 := by
    linarith [difference_nonneg row column]
  have agree : (fun index => (left row)⁻¹ * U row index) =
      fun index => (star (right column))⁻¹ * V column index := funext fun index => by
    have zero := (sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp difference_zero index
      (mem_univ index)
    exact sub_eq_zero.mp (norm_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp zero))
  have expand := sum_norm_sq_sub_eq (of fun row index => (left row)⁻¹ * U row index)
    (of fun column index => (star (right column))⁻¹ * V column index) row column
  simp only [of_apply, rowDiv_mul_apply] at expand
  have same_norm : ∑ index, ‖(star (right column))⁻¹ * V column index‖ ^ 2 =
      ∑ index, ‖(left row)⁻¹ * U row index‖ ^ 2 :=
    sum_congr rfl fun index _ => by rw [congrFun agree index]
  refine ⟨agree, ?_⟩
  simp only [difference, excess] at parts difference_zero
  linarith

/-! The witness: `|a_i|² = (4, 1)` and `|b_j|² = (1, 4)` on three cells. -/

/-- The plan `[[1, 3], [0, 1]]` goes from `(4, 1)` to `(1, 4)` on the cells other than `(1, 0)`. -/
lemma isTransportPlan_threeCells : IsTransportPlan {cell : Fin 2 × Fin 2 | cell ≠ (1, 0)}
    (fun row => ‖(![2, 1] : Fin 2 → ℂ) row‖ ^ 2) (fun column => ‖(![1, 2] : Fin 2 → ℂ) column‖ ^ 2)
    fun row column => ![![1, 3], ![0, 1]] row column :=
  ⟨by norm_num [Fin.forall_fin_two], by simp,
    by norm_num [Fin.forall_fin_two, Fin.sum_univ_two],
    by norm_num [Fin.forall_fin_two, Fin.sum_univ_two]⟩

example := sum_plan_mul_norm_sq_sub (by simp [Fin.forall_fin_two]) (by simp [Fin.forall_fin_two])
  isTransportPlan_threeCells (1 : Matrix (Fin 2) (Fin 2) ℂ) 1

example (X : Matrix (Fin 2) (Fin 2) ℂ) := sum_plan_mul_reading_le_nuclearNorm
  (by simp [Fin.forall_fin_two]) (by simp [Fin.forall_fin_two]) isTransportPlan_threeCells X

/-- The factors `a` and `conj b` of the table itself meet the bound with `ρ = 1`. -/
example := eq_of_plan_pos (by simp [Fin.forall_fin_two]) (by simp [Fin.forall_fin_two])
  isTransportPlan_threeCells (U := of fun row (_ : Fin 1) => ![2, 1] row)
  (V := of fun column (_ : Fin 1) => star (![1, 2] column)) (level := 1)
  (fun cell _ => by
    obtain ⟨row, column⟩ := cell
    fin_cases row <;> fin_cases column <;> simp [Matrix.mul_apply])
  (by norm_num [frobeniusSq, Fin.sum_univ_two]) (row := 0) (column := 1) (by simp)

end Transformer.Grokking.FlatSpectrum.DivisionSum
