module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecayAlignment

/-!
# A decayed minimum against a multiple of the table

Source: `review/flat_spectrum.md`, Theorem G, item 1, and items WD2 and WD7, for the task
`a / b + c` of `experiments/capri_milli_v3/README.md`; notation of `ExplicitDecayAlignment`.

Let `X = U Vᴴ` be a decayed minimum of the squared loss on `Ω` for `K = u vᵀ`, and `T` a transport
plan on `Ω` from the row masses `N` to the column masses `M`. The first-order inequality at the
competitor `t K`, with `X_ij = K_ij z_ij` and `z_ij = ⟨x_i, y_j⟩`, is

    ∑_Ω |z_ij − t|² + λ / (2 σ) ∑ T_ij ‖x_i − y_j‖² ≤ ∑_Ω ((1 − t) − λ T_ij / σ) Re (z_ij − t)

(`deviation_add_misalignment_le`): `⟨P_Ω (X − K), X − t K⟩ = ∑_Ω Re (conj (z_ij − 1) (z_ij − t))`,
and `λ ‖X‖_S1` is written along the plan by `two_mul_nuclearNorm_eq_misalignment_add`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Finset Training

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k]

/-- The pairing with a masked matrix is a sum over the seen cells. -/
lemma pairing_mask_eq_sum (Ω : Set (m × n)) (A B : Matrix m n ℂ) :
    pairing (mask Ω A) B = ∑ cell ∈ (Set.toFinite Ω).toFinset,
      (star (A cell.1 cell.2) * B cell.1 cell.2).re := by
  classical
  rw [pairing, trace_conjTranspose_mul, Complex.re_sum]
  simp only [Complex.re_sum]
  rw [← Fintype.sum_prod_type' fun row column =>
    (star (mask Ω A row column) * B row column).re]
  refine (sum_subset (subset_univ _) fun cell _ unseen => ?_).symm.trans
    (sum_congr rfl fun cell seen => ?_)
  · rw [Set.Finite.mem_toFinset] at unseen
    simp [mask, unseen]
  · rw [Set.Finite.mem_toFinset] at seen
    simp [mask, seen]

/-- A sum against a plan on `Ω` runs over the seen cells. -/
lemma sum_sum_plan_mul_eq {Ω : Set (m × n)} {rowMass : m → ℝ} {columnMass : n → ℝ}
    {plan : m → n → ℝ} (transport : IsTransportPlan Ω rowMass columnMass plan)
    (value : m → n → ℝ) :
    ∑ row, ∑ column, plan row column * value row column =
      ∑ cell ∈ (Set.toFinite Ω).toFinset, plan cell.1 cell.2 * value cell.1 cell.2 := by
  rw [← Fintype.sum_prod_type' fun row column => plan row column * value row column]
  refine (sum_subset (subset_univ _) fun cell _ unseen => ?_).symm
  rw [Set.Finite.mem_toFinset] at unseen
  rw [transport.2.1 cell.1 cell.2 unseen, zero_mul]

variable [Nonempty m] [Nonempty n] [DecidableEq n] {Ω : Set (m × n)} {leftPhase : m → ℂ}
  {rightPhase : n → ℂ} {plan : m → n → ℝ} {decay : ℝ} {U : Matrix m k ℂ} {V : Matrix n k ℂ}

/-- **A decayed minimum against a multiple of the table** (`review/flat_spectrum.md`, Theorem G,
item 1, with WD7): the product of a decayed minimum is `K_ij z_ij`, `z_ij = ⟨x_i, y_j⟩`, and for
every `t ≥ 0`
`∑_Ω |z_ij − t|² + λ / (2 σ) ∑ T_ij ‖x_i − y_j‖² ≤ ∑_Ω ((1 − t) − λ T_ij / σ) Re (z_ij − t)`. -/
theorem deviation_add_misalignment_le (left_unit : ∀ row, ‖leftPhase row‖ = 1)
    (right_unit : ∀ column, ‖rightPhase column‖ = 1)
    (transport : IsTransportPlan Ω (fun _ => (Fintype.card n : ℝ)) (fun _ => (Fintype.card m : ℝ))
      plan) (decay_nonneg : 0 ≤ decay)
    (minimal : IsDecayedMin (fitLoss Ω (vecMulVec leftPhase rightPhase)) decay U V) :
    ∃ (width : ℕ) (rowFactor : Matrix m (Fin width) ℂ) (columnFactor : Matrix n (Fin width) ℂ),
      (∀ row column, (U * Vᴴ) row column =
        vecMulVec leftPhase rightPhase row column * (rowFactor * columnFactorᴴ) row column) ∧
      ∀ target : ℝ, 0 ≤ target →
        ∑ cell ∈ (Set.toFinite Ω).toFinset,
            ‖(rowFactor * columnFactorᴴ) cell.1 cell.2 - target‖ ^ 2 +
          decay / (2 * tableNorm m n) * misalignment plan rowFactor columnFactor ≤
        ∑ cell ∈ (Set.toFinite Ω).toFinset,
          ((1 - target) - decay * plan cell.1 cell.2 / tableNorm m n) *
            ((rowFactor * columnFactorᴴ) cell.1 cell.2 - target).re := by
  obtain ⟨width, rowFactor, columnFactor, factored, cost⟩ :=
    exists_alignedFactors left_unit right_unit (U * Vᴴ)
  refine ⟨width, rowFactor, columnFactor, factored, fun target target_nonneg => ?_⟩
  have norm_pos : 0 < tableNorm m n := tableNorm_pos
  have variation := pairing_add_nuclearNorm_le_of_isDecayedMin decay_nonneg minimal
    (target • vecMulVec leftPhase rightPhase)
  rw [nuclearNorm_real_smul target_nonneg, nuclearNorm_vecMulVec_phases left_unit right_unit,
    pairing_mask_eq_sum] at variation
  have cellwise (cell : m × n) :
      (star ((U * Vᴴ - vecMulVec leftPhase rightPhase) cell.1 cell.2) *
        (U * Vᴴ - target • vecMulVec leftPhase rightPhase) cell.1 cell.2).re =
      ‖(rowFactor * columnFactorᴴ) cell.1 cell.2 - target‖ ^ 2 -
        (1 - target) * ((rowFactor * columnFactorᴴ) cell.1 cell.2 - target).re := by
    set entry := (rowFactor * columnFactorᴴ) cell.1 cell.2
    set phase := vecMulVec leftPhase rightPhase cell.1 cell.2 with phase_def
    have unit : star phase * phase = 1 := by
      rw [Complex.star_def, Complex.conj_mul', phase_def, vecMulVec_apply, norm_mul, left_unit,
        right_unit]
      norm_num
    have product : star ((U * Vᴴ - vecMulVec leftPhase rightPhase) cell.1 cell.2) *
        (U * Vᴴ - target • vecMulVec leftPhase rightPhase) cell.1 cell.2 =
        star (entry - 1) * (entry - target) := by
      rw [Matrix.sub_apply, Matrix.sub_apply, Matrix.smul_apply, factored, ← phase_def,
        Complex.real_smul, star_sub, star_sub, star_mul', star_one]
      linear_combination (star entry * entry - star entry * target - entry + target) * unit
    rw [product, ← Complex.normSq_eq_norm_sq, Complex.normSq_apply]
    simp only [Complex.star_def, map_sub, map_one, Complex.mul_re, Complex.sub_re,
      Complex.sub_im, Complex.conj_re, Complex.conj_im, Complex.one_re, Complex.one_im,
      Complex.ofReal_re, Complex.ofReal_im]
    ring
  simp only [cellwise, sum_sub_distrib] at variation
  have along := two_mul_nuclearNorm_eq_misalignment_add transport rowFactor columnFactor
  rw [cost, sum_sum_plan_mul_eq transport] at along
  have total : ∑ cell ∈ (Set.toFinite Ω).toFinset, plan cell.1 cell.2 = tableNorm m n ^ 2 := by
    have := sum_sum_plan_mul_eq transport fun _ _ => 1
    simp only [mul_one, transport.2.2.1, sum_const, card_univ, nsmul_eq_mul] at this
    rw [← this, tableNorm_sq]
  have weights : ∑ cell ∈ (Set.toFinite Ω).toFinset,
        ((1 - target) - decay * plan cell.1 cell.2 / tableNorm m n) *
          ((rowFactor * columnFactorᴴ) cell.1 cell.2 - target).re =
      ∑ cell ∈ (Set.toFinite Ω).toFinset,
          (1 - target) * ((rowFactor * columnFactorᴴ) cell.1 cell.2 - target).re -
        decay / tableNorm m n * (∑ cell ∈ (Set.toFinite Ω).toFinset,
          plan cell.1 cell.2 * ((rowFactor * columnFactorᴴ) cell.1 cell.2).re -
            target * tableNorm m n ^ 2) := by
    rw [← total, mul_sum, ← sum_sub_distrib, mul_sum, ← sum_sub_distrib]
    refine sum_congr rfl fun cell _ => ?_
    rw [Complex.sub_re, Complex.ofReal_re]
    ring
  rw [weights]
  have split : decay / (2 * tableNorm m n) * misalignment plan rowFactor columnFactor =
      decay * nuclearNorm (U * Vᴴ) - decay / tableNorm m n *
        ∑ cell ∈ (Set.toFinite Ω).toFinset,
          plan cell.1 cell.2 * ((rowFactor * columnFactorᴴ) cell.1 cell.2).re := by
    rw [eq_sub_of_add_eq along.symm]
    field_simp
  have scaled : decay / tableNorm m n * (target * tableNorm m n ^ 2) =
      decay * (target * tableNorm m n) := by field_simp
  rw [split, mul_sub, scaled]
  linarith

/-- The `1 × 1` table with the plan `1`. -/
example := deviation_add_misalignment_le (fun _ => norm_one) (fun _ => norm_one)
  isTransportPlan_one (by norm_num) isDecayedMin_unitTable

example := sum_sum_plan_mul_eq (isTransportPlan_one (m := Fin 1) (n := Fin 1)) fun _ _ => 1

end Transformer.Grokking.FlatSpectrum.DivisionSum
