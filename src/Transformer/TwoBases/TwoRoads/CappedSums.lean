module

public import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# A sum of products against the heights that it reaches

Source: `experiments/capri_milli_convergence/tracks/roads.md`: what each road costs. A tool of
`HeightSums` and `DecayPrice`.

Units write a sum of products `u` times `v`, a table. Let the table take each vector of an
orthonormal family to a multiple `height` of a vector of another one: these are its singular
vectors, and `height` its singular values. `sum_min_le`: with any cap, the capped heights add up to
no more than the capped products of the sizes of the units.

Without a cap this is known as the bound by the nuclear norm. With a cap it says that loud units do
not help either: a unit that is louder than the cap counts for one height only. The proof takes the
span of the loud units away. It has no more dimensions than there are loud units, so it can hold so
many heights at most, and what is left is written by the others.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E] [NormedAddCommGroup F]
  [InnerProductSpace ℂ F] {index unit : Type*} [Fintype index] [Fintype unit]

/-- An orthonormal family has no more of its square in a subspace than the subspace has
dimensions. -/
lemma sum_norm_sq_starProjection_le {vectors : index → E} (orthonormal : Orthonormal ℂ vectors)
    (space : Submodule ℂ E) [FiniteDimensional ℂ space] :
    ∑ which, ‖space.starProjection (vectors which)‖ ^ 2 ≤ Module.finrank ℂ space := by
  set basis := stdOrthonormalBasis ℂ space with basis_eq
  have single (which : index) : ‖space.starProjection (vectors which)‖ ^ 2 =
      ∑ place, ‖⟪vectors which, (basis place : E)⟫_ℂ‖ ^ 2 := by
    rw [Submodule.starProjection_apply, Submodule.norm_coe, ← basis.sum_sq_norm_inner_right]
    refine sum_congr rfl fun place _ => ?_
    rw [Submodule.coe_inner, ← Submodule.starProjection_apply,
      ← Submodule.inner_starProjection_left_eq_right,
      Submodule.starProjection_eq_self_iff.2 (basis place).2, norm_inner_symm]
  simp only [single]
  rw [sum_comm]
  refine (sum_le_sum fun place _ => orthonormal.sum_inner_products_le (basis place : E)).trans ?_
  have one (place) : ‖(basis place : E)‖ = 1 := by
    rw [Submodule.norm_coe, basis.orthonormal.1 place]
  simp [one]

/-- **The capped heights add up to no more than the capped products.** The units take each
`source which` to `height which` times `target which`, for two orthonormal families. -/
theorem sum_min_le {target : index → E} {source : index → F} (target_family : Orthonormal ℂ target)
    (source_family : Orthonormal ℂ source) {written : unit → E} {read : unit → F}
    {height : index → ℝ} (height_nonneg : ∀ which, 0 ≤ height which)
    (acts : ∀ which, ∑ here, ⟪read here, source which⟫_ℂ • written here =
      (height which : ℂ) • target which) {cap : ℝ} (cap_nonneg : 0 ≤ cap) :
    ∑ which, min (height which) cap ≤ ∑ here, min (‖written here‖ * ‖read here‖) cap := by
  classical
  set loud := univ.filter fun here => cap < ‖written here‖ * ‖read here‖ with loud_eq
  set space := Submodule.span ℂ (loud.image written : Set E) with space_eq
  have dimension : (Module.finrank ℂ space : ℝ) ≤ #loud := by
    exact_mod_cast (finrank_span_finset_le_card (loud.image written)).trans card_image_le
  set left := spaceᗮ.starProjection with left_eq
  set share := fun which => min (height which) cap / height which with share_eq
  have share_nonneg (which : index) : 0 ≤ share which :=
    div_nonneg (le_min (height_nonneg which) cap_nonneg) (height_nonneg which)
  have share_le (which : index) : share which ≤ 1 :=
    div_le_one_of_le₀ (min_le_left _ _) (height_nonneg which)
  have share_mul (which : index) : share which * height which = min (height which) cap := by
    by_cases zero : height which = 0
    · rw [zero, mul_zero, min_eq_left cap_nonneg]
    · exact div_mul_cancel₀ _ zero
  have one (which : index) : ‖left (target which)‖ ^ 2 =
      1 - ‖space.starProjection (target which)‖ ^ 2 := by
    have total := space.norm_sq_eq_add_norm_sq_starProjection (target which)
    rw [target_family.1 which] at total
    linarith
  have low : ∑ which, min (height which) cap - cap * #loud ≤
      ∑ which, share which * height which * ‖left (target which)‖ ^ 2 := by
    have inside := sum_norm_sq_starProjection_le target_family space
    have most : ∑ which, min (height which) cap * ‖space.starProjection (target which)‖ ^ 2 ≤
        cap * #loud := by
      refine le_trans (sum_le_sum fun which _ => mul_le_mul_of_nonneg_right (min_le_right _ _)
        (sq_nonneg _)) ?_
      rw [← mul_sum]
      exact mul_le_mul_of_nonneg_left (inside.trans dimension) cap_nonneg
    simp only [share_mul, one, mul_sub, mul_one, sum_sub_distrib]
    linarith
  have pulled (here : unit) : ‖∑ which, (share which : ℂ) * (⟪read here, source which⟫_ℂ *
      ⟪target which, left (written here)⟫_ℂ)‖ ≤ ‖left (written here)‖ * ‖read here‖ := by
    have first := source_family.sum_inner_products_le (x := read here) (s := univ)
    have second := target_family.sum_inner_products_le (x := left (written here)) (s := univ)
    have terms (which : index) : ‖(share which : ℂ) * (⟪read here, source which⟫_ℂ *
        ⟪target which, left (written here)⟫_ℂ)‖ ≤ ‖⟪target which, left (written here)⟫_ℂ‖ *
          ‖⟪source which, read here⟫_ℂ‖ := by
      rw [norm_mul, norm_mul, Complex.norm_real, Real.norm_of_nonneg (share_nonneg which),
        norm_inner_symm (read here), mul_comm ‖⟪source which, read here⟫_ℂ‖]
      exact mul_le_of_le_one_left (mul_nonneg (norm_nonneg _) (norm_nonneg _)) (share_le which)
    refine (norm_sum_le _ _).trans ((sum_le_sum fun which _ => terms which).trans ?_)
    refine (Real.sum_mul_le_sqrt_mul_sqrt _ _ _).trans (mul_le_mul ?_ ?_ (Real.sqrt_nonneg _)
      (norm_nonneg _))
    · exact Real.sqrt_le_iff.2 ⟨norm_nonneg _, second⟩
    · exact Real.sqrt_le_iff.2 ⟨norm_nonneg _, first⟩
  have whole : ((∑ which, share which * height which * ‖left (target which)‖ ^ 2 : ℝ) : ℂ) =
      ∑ here, ∑ which, (share which : ℂ) * (⟪read here, source which⟫_ℂ *
        ⟪target which, left (written here)⟫_ℂ) := by
    rw [sum_comm]
    push_cast
    refine sum_congr rfl fun which _ => ?_
    have moved : ⟪target which, left (target which)⟫_ℂ = ((‖left (target which)‖ ^ 2 : ℝ) : ℂ) := by
      have again : left (left (target which)) = left (target which) :=
        Submodule.starProjection_eq_self_iff.2 (Submodule.starProjection_apply_mem _ _)
      rw [← again, left_eq, ← Submodule.inner_starProjection_left_eq_right, ← left_eq, again,
        Complex.ofReal_pow]
      exact inner_self_eq_norm_sq_to_K _
    have applied := congrArg (fun vector => ⟪target which, left vector⟫_ℂ) (acts which)
    simp only [map_sum, map_smul, inner_sum, inner_smul_right, moved] at applied
    rw [← mul_sum, applied]
    push_cast
    ring
  have high : ∑ which, share which * height which * ‖left (target which)‖ ^ 2 ≤
      ∑ here, if here ∈ loud then 0 else ‖written here‖ * ‖read here‖ := by
    refine (le_abs_self _).trans ?_
    rw [← Real.norm_eq_abs, ← Complex.norm_real, whole]
    refine (norm_sum_le _ _).trans (sum_le_sum fun here _ => (pulled here).trans ?_)
    split_ifs with member
    · have inside : written here ∈ space :=
        Submodule.subset_span (mem_coe.2 (mem_image_of_mem written member))
      rw [left_eq, Submodule.starProjection_orthogonal_apply_eq_zero inside, norm_zero, zero_mul]
    · exact mul_le_mul_of_nonneg_right (Submodule.norm_starProjection_apply_le _ _) (norm_nonneg _)
  have split : ∑ here, min (‖written here‖ * ‖read here‖) cap =
      cap * #loud + ∑ here, if here ∈ loud then 0 else ‖written here‖ * ‖read here‖ := by
    have count : cap * #loud = ∑ here, if here ∈ loud then cap else 0 := by
      rw [sum_ite_mem, univ_inter, sum_const, nsmul_eq_mul, mul_comm]
    rw [count, ← sum_add_distrib]
    refine sum_congr rfl fun here _ => ?_
    by_cases member : here ∈ loud
    · rw [ite_eq_left member, ite_eq_left member, add_zero,
        min_eq_right (mem_filter.1 member).2.le]
    · rw [ite_eq_right member, ite_eq_right member, zero_add,
        min_eq_left (not_lt.1 fun above => member (mem_filter.2 ⟨mem_univ _, above⟩))]
  rw [split]
  linarith

/-- Two units that write three times the identity on two dimensions, with the cap `2`. -/
example : ∑ _ : Fin 2, min (3 : ℝ) 2 ≤ ∑ here : Fin 2,
    min (‖((3 : ℝ) : ℂ) • EuclideanSpace.basisFun (Fin 2) ℂ here‖ *
      ‖EuclideanSpace.basisFun (Fin 2) ℂ here‖) 2 := by
  have orthonormal := (EuclideanSpace.basisFun (Fin 2) ℂ).orthonormal
  refine sum_min_le orthonormal orthonormal (height := fun _ => 3) (fun _ => by norm_num)
    (fun which => ?_) (by norm_num)
  rw [sum_eq_single which (fun here _ other => by rw [orthonormal.2 other, zero_smul])
    fun absent => (absent (Finset.mem_univ _)).elim, inner_self_eq_norm_sq_to_K,
    orthonormal.1 which]
  simp

end Transformer.TwoBases.TwoRoads
