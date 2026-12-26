module

public import Mathlib.Analysis.InnerProductSpace.Adjoint
public import Mathlib.Analysis.InnerProductSpace.Spectrum
public import Transformer.TwoBases.TwoRoads.HeightSums

/-!
# A sum of products beside a multiple of the identity

Source: `experiments/capri_milli_convergence/tracks/roads.md`: what each road costs. A tool of
`LeastLoss`.

* `sum_norm_sq_map_eq`: the square of all entries of a table is the same in every orthonormal basis.
* `exists_heights`: a table that some units write has heights, one for each dimension. Their powers
  below one add up to no more than those of the products of the units (`sum_height_rpow_le`), and
  together they are no farther from a number `gain` than the table is from `gain` times the
  identity.

The heights are the singular values of the table, taken from the eigenvectors of its square.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E] [FiniteDimensional ℂ E]

/-- The square of all entries of a table, by the rows in place of the columns. -/
lemma sum_norm_sq_map_eq_adjoint {first second : Type*} [Fintype first] [Fintype second]
    (table : E →ₗ[ℂ] E) (one : OrthonormalBasis first ℂ E) (two : OrthonormalBasis second ℂ E) :
    ∑ which, ‖table (one which)‖ ^ 2 = ∑ which, ‖LinearMap.adjoint table (two which)‖ ^ 2 := by
  simp only [← two.sum_sq_norm_inner_right (table _),
    ← one.sum_sq_norm_inner_left (LinearMap.adjoint table _), LinearMap.adjoint_inner_left]
  exact sum_comm

/-- **The square of all entries of a table is the same in every orthonormal basis.** -/
lemma sum_norm_sq_map_eq {first second : Type*} [Fintype first] [Fintype second]
    (table : E →ₗ[ℂ] E) (one : OrthonormalBasis first ℂ E) (two : OrthonormalBasis second ℂ E) :
    ∑ which, ‖table (one which)‖ ^ 2 = ∑ which, ‖table (two which)‖ ^ 2 := by
  rw [sum_norm_sq_map_eq_adjoint table one two, sum_norm_sq_map_eq_adjoint table two two]

variable {unit : Type*} [Fintype unit]

/-- The table that some units write, as a linear map. -/
noncomputable def unitTable (written read : unit → E) : E →ₗ[ℂ] E :=
  ∑ here, ((innerSL ℂ (read here)).toLinearMap).smulRight (written here)

omit [FiniteDimensional ℂ E] in
lemma unitTable_apply (written read : unit → E) (vector : E) :
    unitTable written read vector = ∑ here, ⟪read here, vector⟫_ℂ • written here := by
  simp [unitTable, LinearMap.sum_apply]

/-- **The heights of a table that some units write**: their powers below one add up to no more than
those of the units, and together they are no farther from `gain` than the table is from `gain` times
the identity. -/
theorem exists_heights (written read : unit → E) {gain : ℝ} (gain_nonneg : 0 ≤ gain)
    {index : Type*} [Fintype index] (basis : OrthonormalBasis index ℂ E) :
    ∃ height : Fin (Module.finrank ℂ E) → ℝ, (∀ which, 0 ≤ height which) ∧
      ∑ which, (height which - gain) ^ 2 ≤ ∑ which, ‖unitTable written read (basis which) -
        (gain : ℂ) • basis which‖ ^ 2 ∧
      ∀ power : ℝ, 0 < power → power < 1 →
        ∑ which, height which ^ power ≤ ∑ here, (‖written here‖ * ‖read here‖) ^ power := by
  classical
  set table := unitTable written read with table_eq
  have symmetric : (LinearMap.adjoint table ∘ₗ table).IsSymmetric := fun first second => by
    rw [LinearMap.comp_apply, LinearMap.comp_apply, LinearMap.adjoint_inner_left,
      LinearMap.adjoint_inner_right]
  set turned := symmetric.eigenvectorBasis rfl with turned_eq
  set height := fun which => ‖table (turned which)‖ with height_eq
  have apart (first second) (other : first ≠ second) :
      ⟪table (turned first), table (turned second)⟫_ℂ = 0 := by
    rw [← LinearMap.adjoint_inner_right, ← LinearMap.comp_apply, turned_eq,
      symmetric.apply_eigenvectorBasis, inner_smul_right, ← turned_eq,
      turned.orthonormal.2 other, mul_zero]
  refine ⟨height, fun _ => norm_nonneg _, ?_, fun power power_pos power_lt => ?_⟩
  · have same := sum_norm_sq_map_eq (table - (gain : ℂ) • LinearMap.id) turned basis
    simp only [LinearMap.sub_apply, LinearMap.smul_apply, LinearMap.id_apply] at same
    rw [← same]
    refine sum_le_sum fun which _ => ?_
    have far := abs_norm_sub_norm_le (table (turned which)) ((gain : ℂ) • turned which)
    rw [norm_smul, turned.orthonormal.1 which, mul_one, Complex.norm_real,
      Real.norm_of_nonneg gain_nonneg] at far
    rw [← sq_abs (height which - gain)]
    exact pow_le_pow_left₀ (abs_nonneg _) far 2
  · set target := fun which : {which // height which ≠ 0} =>
      ((height which)⁻¹ : ℂ) • table (turned which) with target_eq
    have target_family : Orthonormal ℂ target := by
      refine ⟨fun which => ?_, fun first second other => ?_⟩
      · rw [target_eq, norm_smul, norm_inv, Complex.norm_real,
          Real.norm_of_nonneg (norm_nonneg _)]
        exact inv_mul_cancel₀ which.2
      · change ⟪_ • table (turned first), _ • table (turned second)⟫_ℂ = 0
        rw [inner_smul_left, inner_smul_right, apart _ _ fun same => other (Subtype.ext same),
          mul_zero, mul_zero]
    have bound := sum_height_rpow_le (height := fun which : {which // height which ≠ 0} =>
      height which) target_family (turned.orthonormal.comp _ Subtype.val_injective)
      (written := written) (read := read) (fun _ => norm_nonneg _) (fun which => by
        rw [Function.comp_apply, ← unitTable_apply, target_eq, smul_smul,
          mul_inv_cancel₀ (Complex.ofReal_ne_zero.2 which.2), one_smul]) power_pos power_lt
    refine le_trans (le_of_eq ?_) bound
    have members (which) : which ∈ univ.filter (fun which => height which ≠ 0) ↔
        height which ≠ 0 := by
      rw [mem_filter, and_iff_right (mem_univ which)]
    rw [← sum_subtype _ members fun which => height which ^ power]
    refine (sum_filter_of_ne (p := fun which => height which ≠ 0)
      fun which _ other zero => other ?_).symm
    rw [zero, Real.zero_rpow power_pos.ne']

/-- One unit on two dimensions, beside the identity: a table of one height that is not `0`. -/
example := exists_heights (gain := 1) (fun _ : Fin 1 => EuclideanSpace.basisFun (Fin 2) ℂ 0)
  (fun _ : Fin 1 => EuclideanSpace.basisFun (Fin 2) ℂ 1) zero_le_one
    (EuclideanSpace.basisFun (Fin 2) ℂ)

end Transformer.TwoBases.TwoRoads
