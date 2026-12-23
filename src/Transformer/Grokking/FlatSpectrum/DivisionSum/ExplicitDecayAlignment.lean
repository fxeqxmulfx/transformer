module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecayVariation
public import Transformer.Grokking.FlatSpectrum.WeightedPhases
public import Transformer.Grokking.FlatSpectrum.WeightedRecovery

/-!
# Aligned factors of a decayed minimum

Source: `review/flat_spectrum.md`, *Exact recovery of a rank-one kernel*, Theorem G, item 1, and
*Training reaches the optimal fit*, items WD2 and WD7, for the task `a / b + c` of
`experiments/capri_milli_v3/README.md`.

Let `K = u vᵀ` be an `M × N` table with `|u_i| = |v_j| = 1` and `σ = √(M N) = ‖K‖_S1`. Every
matrix is `X_ij = K_ij ⟨x_i, y_j⟩` with `N ∑ ‖x_i‖² + M ∑ ‖y_j‖² = 2 σ ‖X‖_S1`
(`exists_alignedFactors`: Lemma 1, with the factors divided by the phases and rescaled by
`√(σ / N)`). For a transport plan `T` from the row masses `N` to the column masses `M` this reads

    2 σ ‖X‖_S1 = ∑ T_ij ‖x_i − y_j‖² + 2 ∑ T_ij Re ⟨x_i, y_j⟩

(`two_mul_nuclearNorm_eq_misalignment_add`). The plan is the dual certificate `K_ij T_ij / σ`, and
the first sum, the `misalignment`, is what the certificate leaves
over.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Finset Training

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k]

/-- `∑ T_ij ‖x_i − y_j‖²`: how far the rows and the columns of a factorization are from each
other along a transport plan `T`. -/
noncomputable def misalignment {width : Type*} [Fintype width] (plan : m → n → ℝ)
    (rowFactor : Matrix m width ℂ) (columnFactor : Matrix n width ℂ) : ℝ :=
  ∑ row, ∑ column, plan row column *
    ∑ index, ‖rowFactor row index - columnFactor column index‖ ^ 2

lemma misalignment_nonneg {width : Type*} [Fintype width] {plan : m → n → ℝ}
    (plan_nonneg : ∀ row column, 0 ≤ plan row column) (rowFactor : Matrix m width ℂ)
    (columnFactor : Matrix n width ℂ) : 0 ≤ misalignment plan rowFactor columnFactor :=
  sum_nonneg fun row _ => sum_nonneg fun column _ =>
    mul_nonneg (plan_nonneg row column) (sum_nonneg fun _ _ => sq_nonneg _)

example := misalignment_nonneg (m := Fin 1) (n := Fin 1) (plan := fun _ _ => 1)
  (fun _ _ => zero_le_one) (1 : Matrix (Fin 1) (Fin 1) ℂ) 1

/-- The norm `√(M N)` of an `M × N` table with entries of modulus `1`; its nuclear norm when the
table has rank one. -/
noncomputable def tableNorm (m n : Type*) [Fintype m] [Fintype n] : ℝ :=
  √(Fintype.card m * Fintype.card n)

lemma tableNorm_sq : tableNorm m n ^ 2 = Fintype.card m * Fintype.card n :=
  Real.sq_sqrt (by positivity)

lemma tableNorm_pos [Nonempty m] [Nonempty n] : 0 < tableNorm m n :=
  Real.sqrt_pos.mpr (by positivity)

variable {leftPhase : m → ℂ} {rightPhase : n → ℂ}

/-- `‖u vᵀ‖_S1 = √(M N)` for phases `u` and `v`. -/
lemma nuclearNorm_vecMulVec_phases [DecidableEq n] (left_unit : ∀ row, ‖leftPhase row‖ = 1)
    (right_unit : ∀ column, ‖rightPhase column‖ = 1) :
    nuclearNorm (vecMulVec leftPhase rightPhase) = tableNorm m n := by
  rw [nuclearNorm_vecMulVec, tableNorm, Real.sqrt_mul (by positivity)]
  simp [left_unit, right_unit]

/-- **Aligned factors** (`review/flat_spectrum.md`, Lemma 1 and Theorem G, item 1): for phases
`u`, `v` every `X` is `X_ij = u_i v_j ⟨x_i, y_j⟩` with
`N ∑ ‖x_i‖² + M ∑ ‖y_j‖² = 2 √(M N) ‖X‖_S1`. -/
lemma exists_alignedFactors [Nonempty m] [Nonempty n] [DecidableEq n]
    (left_unit : ∀ row, ‖leftPhase row‖ = 1) (right_unit : ∀ column, ‖rightPhase column‖ = 1)
    (X : Matrix m n ℂ) :
    ∃ (width : ℕ) (rowFactor : Matrix m (Fin width) ℂ) (columnFactor : Matrix n (Fin width) ℂ),
      (∀ row column, X row column =
        vecMulVec leftPhase rightPhase row column * (rowFactor * columnFactorᴴ) row column) ∧
      Fintype.card n * frobeniusSq rowFactor + Fintype.card m * frobeniusSq columnFactor =
        2 * tableNorm m n * nuclearNorm X := by
  obtain ⟨width, U, V, factored, cost⟩ := (nuclearNorm_isLeast X).1
  have norm_pos : 0 < tableNorm m n := tableNorm_pos
  have rows_pos : (0 : ℝ) < Fintype.card m := by exact_mod_cast Fintype.card_pos
  have columns_pos : (0 : ℝ) < Fintype.card n := by exact_mod_cast Fintype.card_pos
  set scale := √(tableNorm m n / Fintype.card n)
  have scale_pos : 0 < scale := Real.sqrt_pos.mpr (by positivity)
  have scale_sq : scale ^ 2 = tableNorm m n / Fintype.card n := Real.sq_sqrt (by positivity)
  have left_ne (row : m) : leftPhase row ≠ 0 := norm_ne_zero_iff.mp (by simp [left_unit])
  have right_ne (column : n) : rightPhase column ≠ 0 := norm_ne_zero_iff.mp (by simp [right_unit])
  refine ⟨width, scale • of fun row index => (leftPhase row)⁻¹ * U row index,
    scale⁻¹ • of fun column index => (star (rightPhase column))⁻¹ * V column index,
    fun row column => ?_, ?_⟩
  · rw [conjTranspose_smul, star_trivial, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
      mul_inv_cancel₀ scale_pos.ne', one_smul, rowDiv_mul_apply, ← factored, vecMulVec_apply]
    field_simp [left_ne row, right_ne column]
  · have rows : frobeniusSq (of fun row index => (leftPhase row)⁻¹ * U row index) =
        frobeniusSq U := by simp [frobeniusSq, left_unit]
    have columns : frobeniusSq (of fun column index =>
        (star (rightPhase column))⁻¹ * V column index) = frobeniusSq V := by
      simp [frobeniusSq, right_unit]
    rw [frobeniusSq_smul, frobeniusSq_smul, rows, columns, cost, inv_pow, scale_sq]
    have square := tableNorm_sq (m := m) (n := n)
    field_simp
    linear_combination (-frobeniusSq V) * square

/-- **The nuclear norm along a transport plan** (`review/flat_spectrum.md`, Theorem G, item 1):
`2 √(M N) ‖X‖_S1 = ∑ T_ij ‖x_i − y_j‖² + 2 ∑ T_ij Re ⟨x_i, y_j⟩` for aligned factors. -/
lemma two_mul_nuclearNorm_eq_misalignment_add {Ω : Set (m × n)} {plan : m → n → ℝ}
    (transport : IsTransportPlan Ω (fun _ => (Fintype.card n : ℝ)) (fun _ => (Fintype.card m : ℝ))
      plan) {width : Type*} [Fintype width] (rowFactor : Matrix m width ℂ)
    (columnFactor : Matrix n width ℂ) :
    Fintype.card n * frobeniusSq rowFactor + Fintype.card m * frobeniusSq columnFactor =
      misalignment plan rowFactor columnFactor +
        2 * ∑ row, ∑ column, plan row column * ((rowFactor * columnFactorᴴ) row column).re := by
  rw [misalignment, sum_sum_mul_norm_sq_sub]
  simp only [transport.2.2.1, transport.2.2.2, frobeniusSq, mul_sum]
  ring

end Transformer.Grokking.FlatSpectrum.DivisionSum
