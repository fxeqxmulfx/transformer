module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional

/-!
# Few functions miss a fixed part of a table

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`. This file is general.

* `few_functions_miss`: let each case ask for the value `1` at one point and `0` at the others, and
  let each point be asked for equally often. Then combinations of `n` functions, chosen anew for
  each case, leave at least the share `1 - n / N` of what is asked, for `N` points.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset

local notation "⟪" x ", " y "⟫" => inner ℂ x y

variable {A : Type*} [Fintype A] [DecidableEq A]

/-- The axes have together as much of a space of functions as its dimension. -/
lemma sum_norm_sq_projection_single (space : Submodule ℂ (EuclideanSpace ℂ A)) :
    ∑ x, ‖space.orthogonalProjectionOnto (EuclideanSpace.single x (1 : ℂ))‖ ^ 2 =
      Module.finrank ℂ space := by
  set basis := stdOrthonormalBasis ℂ space with hbasis
  have share (x : A) : ‖space.orthogonalProjectionOnto (EuclideanSpace.single x (1 : ℂ))‖ ^ 2 =
      ∑ i, ‖⟪(basis i : EuclideanSpace ℂ A), EuclideanSpace.single x 1⟫‖ ^ 2 := by
    rw [← basis.sum_sq_norm_inner_right]
    exact sum_congr rfl fun i _ => by rw [Submodule.inner_orthogonalProjectionOnto_eq_of_mem_left]
  simp only [share]
  rw [sum_comm]
  have one (i) : ∑ x, ‖⟪(basis i : EuclideanSpace ℂ A), EuclideanSpace.single x 1⟫‖ ^ 2 = 1 := by
    have h := (EuclideanSpace.basisFun A ℂ).sum_sq_norm_inner_left (basis i : EuclideanSpace ℂ A)
    simp only [EuclideanSpace.basisFun_apply] at h
    rw [h, Submodule.norm_coe, basis.norm_eq_one, one_pow]
  simp [one]

/-- **Few functions miss a fixed part of what is asked.** Each case `b` asks for the value `1` at
one point and `0` elsewhere, and each point is asked for equally often. Then combinations of the
functions `function j`, chosen for each case apart, have at least this squared error. -/
theorem few_functions_miss {B J : Type*} [Fintype B] [Fintype J] {point : B → A} {hits : ℕ}
    (even : ∀ x, #{b | point b = x} = hits) (coefficient : B → J → ℂ) (function : J → A → ℂ) :
    (hits : ℝ) * (Fintype.card A - Fintype.card J) ≤
      ∑ b, ∑ x, ‖∑ j, coefficient b j * function j x - if x = point b then 1 else 0‖ ^ 2 := by
  let vector : J → EuclideanSpace ℂ A := fun j => WithLp.toLp 2 (function j)
  let space : Submodule ℂ (EuclideanSpace ℂ A) := Submodule.span ℂ (Set.range vector)
  have narrow : (Module.finrank ℂ space : ℝ) ≤ Fintype.card J :=
    Nat.cast_le.mpr (finrank_range_le_card vector)
  have each (b : B) : 1 - ‖space.orthogonalProjectionOnto (EuclideanSpace.single (point b) 1)‖ ^ 2 ≤
      ∑ x, ‖∑ j, coefficient b j * function j x - if x = point b then 1 else 0‖ ^ 2 := by
    set mixture : EuclideanSpace ℂ A := ∑ j, coefficient b j • vector j with hmixture
    set axis : EuclideanSpace ℂ A := EuclideanSpace.single (point b) 1 with haxis
    have inside : mixture ∈ space := Submodule.sum_mem _ fun j _ =>
      Submodule.smul_mem _ _ (Submodule.subset_span ⟨j, rfl⟩)
    have error : ∑ x, ‖∑ j, coefficient b j * function j x - if x = point b then 1 else 0‖ ^ 2 =
        ‖mixture - axis‖ ^ 2 := by
      rw [EuclideanSpace.norm_sq_eq]
      refine sum_congr rfl fun x _ => ?_
      simp [hmixture, haxis, vector]
    have outside : spaceᗮ.orthogonalProjectionOnto (mixture - axis) =
        -spaceᗮ.orthogonalProjectionOnto axis := by
      rw [map_sub, Submodule.orthogonalProjectionOnto_eq_zero_iff.mpr
        (by rwa [Submodule.orthogonal_orthogonal]), zero_sub]
    have own := space.norm_sq_eq_add_norm_sq_projection axis
    have all := space.norm_sq_eq_add_norm_sq_projection (mixture - axis)
    have unit : ‖axis‖ = 1 := by simp [haxis]
    rw [outside, norm_neg] at all
    rw [unit] at own
    rw [error]
    nlinarith [sq_nonneg ‖space.orthogonalProjectionOnto (mixture - axis)‖]
  refine le_trans ?_ (sum_le_sum fun b _ => each b)
  rw [← sum_fiberwise univ point]
  have fiber (x : A) : ∑ b with point b = x,
      (1 - ‖space.orthogonalProjectionOnto (EuclideanSpace.single (point b) (1 : ℂ))‖ ^ 2) =
        hits * (1 - ‖space.orthogonalProjectionOnto (EuclideanSpace.single x (1 : ℂ))‖ ^ 2) := by
    rw [← even x, ← nsmul_eq_mul, ← sum_const]
    exact sum_congr rfl fun b h => by rw [(mem_filter.mp h).2]
  simp only [fiber]
  rw [← mul_sum, sum_sub_distrib, sum_norm_sq_projection_single, sum_const, card_univ, nsmul_eq_mul,
    mul_one]
  exact mul_le_mul_of_nonneg_left (by linarith) (Nat.cast_nonneg _)

/-- One function for two points, each asked for once: at least half of the error `2` stays. -/
example := few_functions_miss (A := Fin 2) (B := Fin 2) (J := Fin 1) (point := id) (hits := 1)
  (by decide) (fun _ _ => 1 / 2) fun _ _ => 1

end Transformer.TwoBases.SelfFound
