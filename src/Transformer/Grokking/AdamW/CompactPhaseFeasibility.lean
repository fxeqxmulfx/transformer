module

public import Transformer.Grokking.AdamW.PhaseMixtureFeasibility
public import Transformer.Interpolation.Section2_HullLevels
public import Mathlib.Analysis.Convex.Join

/-!
# Strict phase feasibility for compact slope families

Source: `review/flat_spectrum.md`, *Dual feasibility for the exact nuclear slope*.
A compact set of slope rows admits one positive phase mixture exactly
when its convex hull avoids the nonpositive orthant.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Finset Set

/-- A strict phase mixture for every row of a compact family exists
exactly when no convex combination of rows is nonpositive in every phase. -/
theorem exists_positive_phase_mixture_iff_disjoint_convexHull {J : Type*} [Fintype J]
    {rows : Set (J → ℝ)} (hc : IsCompact rows) :
    (∃ a : J → ℝ, (∀ j, 0 ≤ a j) ∧ ∀ x ∈ rows, 0 < ∑ j, a j * x j) ↔
      Disjoint (convexHull ℝ rows) {x | ∀ j, x j ≤ 0} := by
  classical
  let nonpos : Set (J → ℝ) := {x | ∀ j, x j ≤ 0}
  change (∃ a : J → ℝ, (∀ j, 0 ≤ a j) ∧ ∀ x ∈ rows, 0 < ∑ j, a j * x j) ↔
    Disjoint (convexHull ℝ rows) nonpos
  constructor
  · rintro ⟨a, ha, hpos⟩
    let L : (J → ℝ) →ₗ[ℝ] ℝ := ∑ j, a j • LinearMap.proj j
    have hL (x : J → ℝ) : L x = ∑ j, a j * x j := by
      dsimp only [L]
      rw [LinearMap.sum_apply]
      exact sum_congr rfl fun j _ => rfl
    have hH : convexHull ℝ rows ⊆ L ⁻¹' Ioi (0 : ℝ) :=
      convexHull_min (fun x hx => by change 0 < L x; rw [hL]; exact hpos x hx)
        ((convex_Ioi (0 : ℝ)).linear_preimage L)
    refine Set.disjoint_left.mpr fun x hx hn => ?_
    have hlt : 0 < L x := hH hx
    rw [hL] at hlt
    exact not_lt_of_ge (sum_nonpos fun j _ => mul_nonpos_of_nonneg_of_nonpos (ha j) (hn j)) hlt
  · intro hdis
    have hclosed : IsClosed nonpos := by
      have he : nonpos = ⋂ j : J, {x : J → ℝ | x j ≤ 0} := by ext x; simp [nonpos]
      rw [he]
      exact isClosed_iInter fun j => isClosed_le (continuous_apply j) continuous_const
    have hconv : Convex ℝ nonpos := by
      change Convex ℝ (Iic (0 : J → ℝ))
      exact convex_Iic _
    obtain ⟨f, u, v, hf, huv, hn⟩ := geometric_hahn_banach_compact_closed
      (convex_convexHull ℝ rows) (Interpolation.isCompact_convexHull_of_isCompact hc) hconv hclosed hdis
    have hv : v < 0 := by simpa only [map_zero] using hn 0 (fun _ => le_rfl)
    let a (j : J) := -f (Pi.single j (1 : ℝ))
    have ha (j : J) : 0 ≤ a j := by
      apply neg_nonneg.mpr
      by_contra! hj
      let x : J → ℝ := (v / f (Pi.single j (1 : ℝ))) • Pi.single j (1 : ℝ)
      have hx : x ∈ nonpos := by
        intro k
        have hscalar := div_nonpos_of_nonpos_of_nonneg hv.le hj.le
        by_cases hk : k = j
        · subst k
          simpa [x, Pi.single_apply] using hscalar
        · simp [x, hk]
      have hfx := hn x hx
      dsimp only [x] at hfx
      rw [map_smul, smul_eq_mul, div_mul_cancel₀ _ hj.ne'] at hfx
      exact lt_irrefl _ hfx
    refine ⟨a, ha, fun x hx => ?_⟩
    have hl : f x < u := hf x (subset_convexHull ℝ rows hx)
    have hfx : f x = -(∑ j, a j * x j) := by
      rw [continuousLinearMap_apply_as_sum f x, ← sum_neg_distrib]
      exact sum_congr rfl fun j _ => by dsimp only [a]; ring
    rw [hfx] at hl
    linarith only [hl, huv, hv]

/-- A convex obstruction has a finite support with at most one more
row than the number of phases. -/
theorem exists_small_phase_obstruction_support {J : Type*} [Fintype J] {rows : Set (J → ℝ)}
    {x : J → ℝ} (hx : x ∈ convexHull ℝ rows) :
    ∃ support : Finset (J → ℝ), (↑support : Set (J → ℝ)) ⊆ rows ∧
      support.card ≤ Fintype.card J + 1 ∧ x ∈ convexHull ℝ (↑support : Set (J → ℝ)) := by
  classical
  obtain ⟨I, _, z, a, hz, hInd, hnn, hsum, hx⟩ := eq_pos_convex_span_of_mem_convexHull hx
  let support := (univ : Finset I).image z
  refine ⟨support, ?_, ?_, ?_⟩
  · intro y hy
    obtain ⟨i, _, rfl⟩ := mem_image.mp hy
    exact hz ⟨i, rfl⟩
  · have hc := (AffineIndependent.card_le_finrank_succ hInd).trans
      (Nat.succ_le_succ (Submodule.finrank_le _))
    rw [Module.finrank_fintype_fun_eq_card] at hc
    exact (Finset.card_image_le.trans (by rw [card_univ])).trans hc
  · rw [← hx]
    exact (convex_convexHull ℝ _).sum_mem (fun i _ => (hnn i).le) hsum
      (fun i _ => subset_convexHull ℝ _ (mem_image_of_mem z (mem_univ i)))

/-- A convex part of the slope family contributes a single row to any
convex combination. All remaining mass is distributed over the finite
family. This includes an empty finite family. -/
theorem mem_convexHull_range_union_iff {I J : Type*} [Fintype I]
    (other : I → J → ℝ) {C : Set (J → ℝ)} (hC : Convex ℝ C) (hne : C.Nonempty) (x : J → ℝ) :
    x ∈ convexHull ℝ (Set.range other ∪ C) ↔
      ∃ (y : J → ℝ) (a : I → ℝ) (b : ℝ), y ∈ C ∧
        (∀ i, 0 ≤ a i) ∧ 0 ≤ b ∧ (∑ i, a i) + b = 1 ∧
        (∑ i, a i • other i) + b • y = x := by
  classical
  constructor
  · intro hx
    cases isEmpty_or_nonempty I with
    | inl hi =>
      have hr : Set.range other = ∅ := by
        apply Set.eq_empty_iff_forall_notMem.mpr
        rintro _ ⟨i, _⟩
        exact isEmptyElim i
      rw [hr, empty_union, convexHull_eq_self.mpr hC] at hx
      refine ⟨x, fun _ => 0, 1, hx, fun _ => le_rfl, zero_le_one, ?_, ?_⟩ <;> simp
    | inr hi =>
      rw [convexHull_union (Set.range_nonempty other) hne, convexHull_eq_self.mpr hC] at hx
      obtain ⟨v, hv, y, hy, a, b, ha, hb, hab, hx'⟩ := mem_convexJoin.mp hx
      rw [convexHull_range_eq_exists_affineCombination] at hv
      obtain ⟨s, c, hnn, hsum, hv⟩ := hv
      rw [Finset.affineCombination_eq_linear_combination s other c hsum] at hv
      let w (i : I) := if i ∈ s then a * c i else 0
      refine ⟨y, w, b, hy, fun i => ?_, hb, ?_, ?_⟩
      · by_cases h : i ∈ s
        · simpa only [w, ite_eq_left h] using mul_nonneg ha (hnn i h)
        · simp only [w, ite_eq_right h, le_rfl]
      · have hw : ∑ i, w i = a := by
          simp only [w, sum_ite_mem, Finset.univ_inter, ← mul_sum, hsum, mul_one]
        rwa [hw]
      · have hw : (∑ i, w i • other i) = a • v := by
          simp only [w, ite_smul, zero_smul, sum_ite_mem, Finset.univ_inter, mul_smul, ← smul_sum, hv]
        rwa [hw]
  · rintro ⟨y, a, b, hy, ha, hb, hsum, hEq⟩
    let z (i : Option I) : J → ℝ := i.elim y other
    let w (i : Option I) : ℝ := i.elim b a
    have hw (i : Option I) (_ : i ∈ (univ : Finset (Option I))) : 0 ≤ w i := by
      cases i
      · exact hb
      · exact ha _
    have hwsum : ∑ i, w i = 1 := by
      rw [Fintype.sum_option]
      exact (add_comm _ _).trans hsum
    have hmem (i : Option I) (_ : i ∈ (univ : Finset (Option I))) :
        z i ∈ convexHull ℝ (Set.range other ∪ C) := by
      apply subset_convexHull
      cases i
      · exact Or.inr hy
      · exact Or.inl (mem_range_self _)
    have hv := (convex_convexHull ℝ (Set.range other ∪ C)).sum_mem hw hwsum hmem
    rw [Fintype.sum_option] at hv
    change b • y + (∑ i, a i • other i) ∈ convexHull ℝ (Set.range other ∪ C) at hv
    rwa [add_comm, hEq] at hv

example (x : Fin 2 → ℝ) :=
  exists_positive_phase_mixture_iff_disjoint_convexHull (isCompact_singleton (x := x))

example (x : Fin 2 → ℝ) :=
  exists_small_phase_obstruction_support (rows := {x})
    (subset_convexHull ℝ {x} (Set.mem_singleton x))

example (other : Fin 2 → Fin 3 → ℝ) (x : Fin 3 → ℝ) :=
  mem_convexHull_range_union_iff other (convex_singleton (0 : Fin 3 → ℝ)) (singleton_nonempty _) x

end Transformer.Grokking.AdamW
