module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
public import Mathlib.Analysis.Normed.Module.Connected

/-!
# A continuous way through the rotations

Source: a tool for `WayToClock.lean`. A matrix with orthonormal columns can be reached from the
identity through matrices of that kind, up to the signs of its rows. Every isometry is a product of
reflections (`LinearIsometryEquiv.reflections_generate_dim`), and two of them together are reached by
moving the axis of one on the sphere to that of the other. One reflection too many changes the sign
of one row.

* `Reached`: an isometry at the end of a continuous way that starts at the identity.
* `exists_matrix_way`: the way for a matrix.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology
open scoped RealInnerProductSpace

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- The isometry is at the end of a continuous way of isometries from the identity. -/
def Reached (isometry : EuclideanSpace ℝ n ≃ₗᵢ[ℝ] EuclideanSpace ℝ n) : Prop :=
  ∃ way : ℝ → EuclideanSpace ℝ n ≃ₗᵢ[ℝ] EuclideanSpace ℝ n,
    (∀ vector, Continuous fun t => way t vector) ∧ way 0 = 1 ∧ way 1 = isometry

omit [DecidableEq n] in
lemma reached_one : Reached (1 : EuclideanSpace ℝ n ≃ₗᵢ[ℝ] EuclideanSpace ℝ n) :=
  ⟨fun _ => 1, fun _ => continuous_const, rfl, rfl⟩

/-- Two ways one after the other act as one. -/
lemma Reached.mul {first second : EuclideanSpace ℝ n ≃ₗᵢ[ℝ] EuclideanSpace ℝ n}
    (one : Reached first) (two : Reached second) : Reached (first * second) := by
  obtain ⟨way, continuous, start, finish⟩ := one
  obtain ⟨other, other_continuous, other_start, other_finish⟩ := two
  refine ⟨fun t => way t * other t, fun vector => ?_, by
    change way 0 * other 0 = 1
    rw [start, other_start, one_mul], by
    change way 1 * other 1 = _
    rw [finish, other_finish]⟩
  have expand : (fun t => (way t * other t) vector) = fun t =>
      ∑ j, (other t vector) j • way t (EuclideanSpace.single j 1) := by
    ext1 t
    change way t (other t vector) = _
    nth_rewrite 1 [← (EuclideanSpace.basisFun n ℝ).sum_repr (other t vector)]
    simp [map_sum, map_smul]
  rw [expand]
  refine continuous_finsetSum _ fun j _ => Continuous.fun_smul ?_ (continuous _)
  exact (EuclideanSpace.proj (𝕜 := ℝ) j).continuous.comp (other_continuous vector)

/-- The reflection that turns a vector round. -/
noncomputable def mirror (axis : EuclideanSpace ℝ n) :
    EuclideanSpace ℝ n ≃ₗᵢ[ℝ] EuclideanSpace ℝ n := (ℝ ∙ axis)ᗮ.reflection

omit [DecidableEq n] in
lemma mirror_apply (axis vector : EuclideanSpace ℝ n) :
    mirror axis vector = vector - (2 * (⟪axis, vector⟫ / ‖axis‖ ^ 2)) • axis := by
  rw [mirror, Submodule.reflection_orthogonal_apply, Submodule.reflection_singleton_apply]
  change -(2 • (⟪axis, vector⟫ / ‖axis‖ ^ 2) • axis - vector) = _
  module

omit [DecidableEq n] in
lemma mirror_mul_self (axis : EuclideanSpace ℝ n) : mirror axis * mirror axis = 1 :=
  Submodule.reflection_mul_reflection _

omit [DecidableEq n] in
/-- **Two reflections together are reached**, in two dimensions or more. -/
lemma reached_two_mirrors (wide : 1 < Fintype.card n) {first second : EuclideanSpace ℝ n}
    (first_unit : ‖first‖ = 1) (second_unit : ‖second‖ = 1) :
    Reached (mirror first * mirror second) := by
  have rank : 1 < Module.rank ℝ (EuclideanSpace ℝ n) := by
    rw [← Module.finrank_eq_rank, finrank_euclideanSpace]
    exact_mod_cast wide
  obtain ⟨path, on_sphere⟩ := (isPathConnected_sphere rank 0 zero_le_one).joinedIn second
    (by simpa using second_unit) first (by simpa using first_unit)
  have unit : ∀ t, ‖path.extend t‖ = 1 := fun t => by
    obtain ⟨place, same⟩ : path.extend t ∈ Set.range path := by
      rw [← path.extend_range]
      exact Set.mem_range_self t
    rw [← same]
    simpa using on_sphere place
  refine ⟨fun t => mirror (path.extend t) * mirror second, fun vector => ?_, ?_, ?_⟩
  · change Continuous fun t => mirror (path.extend t) (mirror second vector)
    simp only [mirror_apply, unit, one_pow, div_one]
    have moves := path.continuous_extend
    fun_prop
  · change mirror (path.extend 0) * mirror second = 1
    rw [path.extend_zero, mirror_mul_self]
  · change mirror (path.extend 1) * mirror second = _
    rw [path.extend_one]

/-- **Every isometry is reached, or its product with a given reflection is.** -/
lemma reached_or (wide : 1 < Fintype.card n) {axis : EuclideanSpace ℝ n} (unit : ‖axis‖ = 1)
    (isometry : EuclideanSpace ℝ n ≃ₗᵢ[ℝ] EuclideanSpace ℝ n) :
    Reached isometry ∨ Reached (mirror axis * isometry) := by
  obtain ⟨axes, -, rfl⟩ := isometry.reflections_generate_dim
  induction axes with
  | nil => exact .inl reached_one
  | cons next rest known =>
    rw [List.map_cons, List.prod_cons]
    set product := (rest.map fun v => (ℝ ∙ v)ᗮ.reflection).prod
    change Reached (mirror next * product) ∨ Reached (mirror axis * (mirror next * product))
    rcases eq_or_ne next 0 with zero | nonzero
    · have still : mirror next = 1 := by
        ext1 vector
        rw [mirror_apply, zero, smul_zero, sub_zero]
        rfl
      rwa [still, one_mul]
    have scaled : mirror next = mirror (‖next‖⁻¹ • next) := by
      ext1 vector
      have length : ‖next‖ ≠ 0 := norm_ne_zero_iff.mpr nonzero
      rw [mirror_apply, mirror_apply, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ length,
        inner_smul_left, smul_smul]
      congr 2
      simp only [conj_trivial]
      field_simp
    have next_unit : ‖‖next‖⁻¹ • next‖ = 1 := by
      rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (norm_ne_zero_iff.mpr nonzero)]
    rw [scaled]
    rcases known with reached | reached
    · right
      rw [← mul_assoc]
      exact (reached_two_mirrors wide unit next_unit).mul reached
    · left
      have h := (reached_two_mirrors wide next_unit unit).mul reached
      rwa [mul_assoc, ← mul_assoc (mirror axis), mirror_mul_self, one_mul] at h

/-- The isometry that takes the axes to the columns of a matrix with orthonormal columns. -/
lemma exists_isometry {matrix : Matrix n n ℝ} (orthonormal : matrix.transpose * matrix = 1) :
    ∃ isometry : EuclideanSpace ℝ n ≃ₗᵢ[ℝ] EuclideanSpace ℝ n,
      ∀ x j, isometry (EuclideanSpace.single x 1) j = matrix j x := by
  let columns : n → EuclideanSpace ℝ n := fun x => WithLp.toLp 2 fun j => matrix j x
  have unit : Orthonormal ℝ columns := by
    rw [orthonormal_iff_ite]
    intro x y
    have h := congrFun (congrFun orthonormal x) y
    rw [Matrix.mul_apply, Matrix.one_apply] at h
    rw [← h, PiLp.inner_apply]
    exact sum_congr rfl fun j _ => by simp [columns, mul_comm]
  let basis := OrthonormalBasis.mk unit
    (unit.linearIndependent.span_eq_top_of_card_eq_finrank' (by simp)).ge
  refine ⟨(EuclideanSpace.basisFun n ℝ).equiv basis (Equiv.refl n), fun x j => ?_⟩
  have h := (EuclideanSpace.basisFun n ℝ).equiv_apply_basis basis (Equiv.refl n) x
  rw [EuclideanSpace.basisFun_apply] at h
  rw [h]
  simp [basis, columns]

/-- **A matrix with orthonormal columns is reached from the identity, up to the signs of its rows**,
in two dimensions or more, by a continuous way through matrices with orthonormal columns. -/
theorem exists_matrix_way (wide : 1 < Fintype.card n) {matrix : Matrix n n ℝ}
    (orthonormal : matrix.transpose * matrix = 1) : ∃ way : ℝ → Matrix n n ℝ, Continuous way ∧
      (∀ t, (way t).transpose * way t = 1) ∧ way 0 = 1 ∧ ∃ sign : n → ℝ,
        (∀ j, sign j * sign j = 1) ∧ ∀ j x, way 1 j x = sign j * matrix j x := by
  obtain ⟨isometry, value⟩ := exists_isometry orthonormal
  obtain ⟨place⟩ : Nonempty n := Fintype.card_pos_iff.mp (by omega)
  have entries : ∀ target : EuclideanSpace ℝ n ≃ₗᵢ[ℝ] EuclideanSpace ℝ n, Reached target →
      ∃ way : ℝ → Matrix n n ℝ, Continuous way ∧ (∀ t, (way t).transpose * way t = 1) ∧
        way 0 = 1 ∧ ∀ j x, way 1 j x = target (EuclideanSpace.single x 1) j := by
    rintro target ⟨way, continuous, start, finish⟩
    refine ⟨fun t => Matrix.of fun j x => way t (EuclideanSpace.single x 1) j, ?_, fun t => ?_, ?_,
      fun j x => by simp only [finish, Matrix.of_apply]⟩
    · refine continuous_matrix fun j x => ?_
      exact (EuclideanSpace.proj (𝕜 := ℝ) j).continuous.comp (continuous _)
    · ext x y
      have h := (way t).inner_map_map (EuclideanSpace.single x (1 : ℝ)) (EuclideanSpace.single y 1)
      rw [PiLp.inner_apply] at h
      rw [Matrix.mul_apply, Matrix.one_apply]
      simp only [Matrix.transpose_apply, Matrix.of_apply]
      refine Eq.trans (sum_congr rfl fun j _ => ?_) (h.trans ?_)
      · simp [mul_comm]
      · simp [EuclideanSpace.inner_single_left]
    · ext j x
      simp [start, Matrix.one_apply]
  rcases reached_or wide (axis := EuclideanSpace.single place 1) (by simp) isometry with h | h
  · obtain ⟨way, continuous, unit, start, finish⟩ := entries _ h
    exact ⟨way, continuous, unit, start, fun _ => 1, fun _ => one_mul 1, fun j x => by
      rw [finish, value, one_mul]⟩
  · obtain ⟨way, continuous, unit, start, finish⟩ := entries _ h
    refine ⟨way, continuous, unit, start, fun j => if j = place then -1 else 1,
      fun j => by dsimp only; split_ifs <;> norm_num, fun j x => ?_⟩
    rw [finish]
    change mirror (EuclideanSpace.single place 1) (isometry (EuclideanSpace.single x 1)) j = _
    rw [mirror_apply]
    by_cases here : j = place
    · simp [here, EuclideanSpace.inner_single_left, value]
      ring
    · simp [here, value]

end Transformer.TwoBases.TableAtRest
