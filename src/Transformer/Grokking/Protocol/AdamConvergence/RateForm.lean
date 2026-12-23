module

public import Mathlib.Analysis.InnerProductSpace.EuclideanDist
public import Mathlib.LinearAlgebra.Eigenspace.Minpoly
public import Mathlib.Analysis.SpecificLimits.Basic

/-!
# A quadratic form that grows along a linear map with an unstable mode

Source: the discrete Lyapunov equation, here in the place of the center-stable manifold theorem
of arXiv:1710.07406 (Lee et al.), §4. Let `A` be a linear map of a finite-dimensional real space
with a real eigenvalue of modulus above one. `A` need not be symmetric: the linear part of an
update of AdamW with its moments is not.

There are a bilinear form `B` and `growth > 1` with `B (A v) (A v) ≥ growth · B v v + ‖v‖²` for
every `v`, and `B e e > 0` for every eigenvector `e` of that eigenvalue (`exists_growing_form`).
Among the numbers between `1` and the squared eigenvalue only finitely many are eigenvalues of
`B ↦ B (A ·) (A ·)`; for any other `growth` the equation
`B (A v) (A w) - growth · B v w = ⟨v, w⟩` has a solution.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]

/-- An inner product that is at least the square of the given norm. -/
lemma exists_form_ge_norm_sq (E : Type*) [NormedAddCommGroup E] [NormedSpace ℝ E]
    [FiniteDimensional ℝ E] : ∃ square : E →L[ℝ] E →L[ℝ] ℝ, ∀ vector,
      ‖vector‖ ^ 2 ≤ square vector vector := by
  set back := (toEuclidean (E := E)).symm.toContinuousLinearMap
  refine ⟨‖back‖ ^ 2 • (innerSL ℝ (E := EuclideanSpace ℝ (Fin (Module.finrank ℝ E)))).bilinearComp
    (toEuclidean (E := E)).toContinuousLinearMap (toEuclidean (E := E)).toContinuousLinearMap,
    fun vector => ?_⟩
  have size := back.le_opNorm (toEuclidean vector)
  have same : back (toEuclidean vector) = vector := toEuclidean.symm_apply_apply vector
  rw [same] at size
  calc ‖vector‖ ^ 2 ≤ (‖back‖ * ‖toEuclidean vector‖) ^ 2 := by gcongr
    _ = ‖back‖ ^ 2 * ‖toEuclidean vector‖ ^ 2 := mul_pow _ _ _
    _ = _ := by simp

/-- An endomorphism of a finite-dimensional space minus a multiple of the identity is onto for some
multiple from every interval, since only finitely many are eigenvalues. -/
lemma exists_solvable_shift {V : Type*} [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]
    (map : V →ₗ[ℝ] V) {low high : ℝ} (order : low < high) :
    ∃ shift, low < shift ∧ shift < high ∧
      ∀ target, ∃ source, map source - shift • source = target := by
  obtain ⟨shift, ⟨above, below⟩, free⟩ :=
    ((Set.Ioo_infinite order).sdiff (Module.End.finite_hasEigenvalue map)).nonempty
  refine ⟨shift, above, below, fun target => ?_⟩
  have injective : Function.Injective (map - shift • (LinearMap.id : V →ₗ[ℝ] V)) := by
    refine (injective_iff_map_eq_zero _).2 fun vector vanishes => ?_
    by_contra vector_ne
    refine free (Module.End.hasEigenvalue_of_hasEigenvector (x := vector) ⟨?_, vector_ne⟩)
    exact Module.End.mem_eigenspace_iff.2 (sub_eq_zero.1 vanishes)
  exact LinearMap.injective_iff_surjective.1 injective target

/-- **A form that grows along `A`**: if `A` has a real eigenvalue of modulus above one, there are a
bilinear form `B` and `growth > 1` with `B (A v) (A v) ≥ growth · B v v + ‖v‖²` for all `v`, and
`B` is positive on the eigenvector. -/
theorem exists_growing_form {A : E →L[ℝ] E} {factor : ℝ} (unstable : 1 < |factor|) {mode : E}
    (nonzero : mode ≠ 0) (stretched : A mode = factor • mode) :
    ∃ (form : E →L[ℝ] E →L[ℝ] ℝ) (growth : ℝ), 1 < growth ∧
      (∀ vector, growth * form vector vector + ‖vector‖ ^ 2 ≤ form (A vector) (A vector)) ∧
      0 < form mode mode := by
  obtain ⟨square, square_ge⟩ := exists_form_ge_norm_sq E
  let transport : (E →L[ℝ] E →L[ℝ] ℝ) →ₗ[ℝ] E →L[ℝ] E →L[ℝ] ℝ :=
    { toFun := fun form => form.bilinearComp A A
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }
  have large : 1 < factor ^ 2 := by
    rw [← sq_abs]
    exact one_lt_pow₀ unstable two_ne_zero
  obtain ⟨growth, above, below, solvable⟩ :=
    exists_solvable_shift (V := E →L[ℝ] E →L[ℝ] ℝ) transport large
  obtain ⟨form, solves⟩ := solvable square
  have equation (vector : E) : form (A vector) (A vector) =
      growth * form vector vector + square vector vector := by
    have applied := congrArg (fun other : E →L[ℝ] E →L[ℝ] ℝ => other vector vector) solves
    change form (A vector) (A vector) - growth * form vector vector =
      square vector vector at applied
    linarith
  refine ⟨form, growth, above, fun vector => ?_, ?_⟩
  · rw [equation]
    linarith [square_ge vector]
  · have value := equation mode
    simp only [stretched, map_smul, FunLike.coe_smul, Pi.smul_apply, smul_eq_mul] at value
    have positive : 0 < square mode mode :=
      (pow_pos (norm_pos_iff.2 nonzero) 2).trans_le (square_ge mode)
    by_contra! nonpositive
    nlinarith [mul_nonneg (sub_nonneg.2 below.le) (neg_nonneg.2 nonpositive)]

/-! The witnesses: the map `x ↦ -2 x` of the line, whose mode `1` flips and doubles, and twice the
identity of the line, with the shifts between `0` and `1`. -/

example := exists_growing_form (E := ℝ) (A := (-2 : ℝ) • .id ℝ ℝ) (factor := -2) (mode := 1)
  (by norm_num) one_ne_zero (by simp)

example := exists_solvable_shift ((2 : ℝ) • (LinearMap.id : ℝ →ₗ[ℝ] ℝ)) zero_lt_one

end Transformer.Grokking.Protocol.AdamConvergence
