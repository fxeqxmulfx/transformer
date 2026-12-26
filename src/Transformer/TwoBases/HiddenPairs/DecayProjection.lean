module

public import Mathlib.Analysis.InnerProductSpace.Adjoint
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Transformer.TwoBases.SelfFound.SizePairing

/-!
# Taking a few functions out of all others

Source: the linear algebra of `DecayLevels`, for the ordinary weight decay on the layers of
`experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*.

`exists_test_functions`: let some functions on a finite set be `cut` out of a family. For every place
`z` there is a test function that all of the cut ones pair to `0` with. It has the value `1 - share z`
at `z` and a size of at most `1`, and the shares add up to no more than the number of the cut functions.
The other functions of the family do not get larger. The test function of `z` is the spike at `z` less
its projection to the span of the cut functions, and `share z` is the squared size of the projection.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset Module
open scoped ComplexConjugate InnerProductSpace
open Transformer.TwoBases.SelfFound

variable {G : Type*} [Fintype G] [DecidableEq G] {k : Type*}

/-- The squared sizes of the projections of all spikes add up to the dimension. -/
lemma sum_norm_sq_projection (space : Submodule ℂ (EuclideanSpace ℂ G)) :
    ∑ z, ‖space.starProjection (EuclideanSpace.single z 1)‖ ^ 2 = finrank ℂ space := by
  set basis := stdOrthonormalBasis ℂ space
  have entry (z : G) (i : Fin (finrank ℂ space)) :
      ‖⟪basis i, space.orthogonalProjectionOnto (EuclideanSpace.single z 1)⟫_ℂ‖ =
        ‖(basis i : EuclideanSpace ℂ G) z‖ := by
    rw [Submodule.coe_inner, ← Submodule.starProjection_apply,
      ← Submodule.inner_starProjection_left_eq_right,
      Submodule.starProjection_eq_self_iff.mpr (basis i).2, EuclideanSpace.inner_single_right,
      one_mul, RCLike.norm_conj]
  have one (z : G) : ‖space.starProjection (EuclideanSpace.single z 1)‖ ^ 2 =
      ∑ i, ‖(basis i : EuclideanSpace ℂ G) z‖ ^ 2 := by
    rw [Submodule.starProjection_apply, Submodule.norm_coe, ← basis.sum_sq_norm_inner_right]
    exact sum_congr rfl fun i _ => by rw [entry]
  simp only [one]
  rw [sum_comm]
  have unit (i : Fin (finrank ℂ space)) : ∑ z, ‖(basis i : EuclideanSpace ℂ G) z‖ ^ 2 = 1 := by
    rw [← EuclideanSpace.norm_sq_eq, Submodule.norm_coe, basis.norm_eq_one, one_pow]
  simp [unit]

/-- **Test functions that some of a family do not see.** -/
theorem exists_test_functions (out : k → G → ℂ) (cut : Finset k) :
    ∃ (share : G → ℝ) (test : G → G → ℂ), (∀ z, 0 ≤ share z) ∧ (∀ z, share z ≤ 1) ∧
      ∑ z, share z ≤ #cut ∧ (∀ z, test z z = (1 - share z : ℝ)) ∧
      (∀ z, ∑ w, ‖test z w‖ ^ 2 ≤ 1) ∧ (∀ j ∈ cut, ∀ z, ∑ w, out j w * test z w = 0) ∧
      ∀ j, ∑ z, ‖∑ w, out j w * test z w‖ ^ 2 ≤ size (out j) ^ 2 := by
  classical
  set turned : k → EuclideanSpace ℂ G := fun j => WithLp.toLp 2 fun w => conj (out j w) with turned_eq
  set space : Submodule ℂ (EuclideanSpace ℂ G) := Submodule.span ℂ ((cut.image turned : Finset _) :
    Set (EuclideanSpace ℂ G)) with space_eq
  set spike : G → EuclideanSpace ℂ G := fun z => EuclideanSpace.single z 1 with spike_eq
  have pairing (j : k) (function : EuclideanSpace ℂ G) :
      ∑ w, out j w * function w = ⟪turned j, function⟫_ℂ := by
    rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct]
    exact sum_congr rfl fun w _ => by simp [turned_eq, mul_comm]
  have moved (j : k) (z : G) : ⟪turned j, spike z - space.starProjection (spike z)⟫_ℂ =
      conj ((turned j - space.starProjection (turned j)) z) := by
    rw [inner_sub_right, ← Submodule.inner_starProjection_left_eq_right, ← inner_sub_left, spike_eq,
      EuclideanSpace.inner_single_right, one_mul]
  have small (z : G) : ‖space.starProjection (spike z)‖ ≤ 1 := by
    refine (Submodule.norm_starProjection_apply_le _ _).trans_eq ?_
    simp [spike_eq]
  refine ⟨fun z => ‖space.starProjection (spike z)‖ ^ 2,
    fun z w => (spike z - space.starProjection (spike z)) w, fun z => sq_nonneg _,
    fun z => pow_le_one₀ (norm_nonneg _) (small z), ?_, fun z => ?_, fun z => ?_,
    fun j mem z => ?_, fun j => ?_⟩
  · rw [sum_norm_sq_projection]
    exact_mod_cast (finrank_span_finset_le_card _).trans card_image_le
  · have value : space.starProjection (spike z) z =
        ((‖space.starProjection (spike z)‖ ^ 2 : ℝ) : ℂ) := by
      have at_place := EuclideanSpace.inner_single_left (𝕜 := ℂ) z 1 (space.starProjection (spike z))
      rw [map_one, one_mul] at at_place
      rw [← at_place, ← Submodule.starProjection_eq_self_iff.mpr
        (Submodule.starProjection_apply_mem space (spike z)),
        ← Submodule.inner_starProjection_left_eq_right]
      rw [Submodule.starProjection_eq_self_iff.mpr (Submodule.starProjection_apply_mem _ _)]
      exact_mod_cast inner_self_eq_norm_sq_to_K (𝕜 := ℂ) (space.starProjection (spike z))
    dsimp only
    rw [PiLp.sub_apply, value, spike_eq]
    simp
  · rw [← EuclideanSpace.norm_sq_eq]
    have less := Submodule.norm_sq_eq_add_norm_sq_starProjection (spike z) space
    rw [Submodule.starProjection_orthogonal_val] at less
    have one : ‖spike z‖ ^ 2 = 1 := by simp [spike_eq]
    linarith [sq_nonneg ‖space.starProjection (spike z)‖]
  · rw [pairing, moved, Submodule.starProjection_eq_self_iff.mpr (Submodule.subset_span
      (mem_coe.mpr (mem_image_of_mem _ mem))), sub_self]
    simp
  · simp only [pairing, moved, RCLike.norm_conj]
    rw [← EuclideanSpace.norm_sq_eq]
    have less := Submodule.norm_sq_eq_add_norm_sq_starProjection (turned j) space
    rw [Submodule.starProjection_orthogonal_val] at less
    have same : ‖turned j‖ ^ 2 = size (out j) ^ 2 := by
      rw [EuclideanSpace.norm_sq_eq, size_sq_eq_sum]
      simp [turned_eq]
    linarith [sq_nonneg ‖space.starProjection (turned j)‖]

/-- With nothing cut out the test functions are the spikes. -/
example := exists_test_functions (fun (j : Fin 2) (z : ZMod 3) => (j.val * z.val : ℂ)) {1}

end Transformer.TwoBases.HiddenPairs
