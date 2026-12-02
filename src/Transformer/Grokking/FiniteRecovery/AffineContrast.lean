module

public import Mathlib.Analysis.Convex.Topology
public import Mathlib.Analysis.LocallyConvex.Separation

/-!
# An exact finite hull test for affine contrast witnesses

Source: `review/flat_spectrum.md`, *The convex hull test for the two probes*.
The generators are answer-code vectors other than the correct one, along
with the midpoint of the correct vector and the designated competitor.
Strict separation gives an affine witness. Its value at the correct
answer normalizes the witness to the required contrast.
-/

@[expose] public section

namespace Transformer.Grokking.FiniteRecovery

open Set

variable {Q E : Type*} [AddCommGroup E] [Module ℝ E]

/-- The convex hull of the noncorrect codes and the correct-competitor midpoint. -/
noncomputable def comparisonHull (code : Q → E) (correct wrong : Q) : Set E :=
  convexHull ℝ (insert ((1 / 2 : ℝ) • (code correct + code wrong))
    (code '' {q | q ≠ correct}))

/-- Linear inequalities on the noncorrect codes and midpoint hold on the comparison hull. -/
theorem comparisonHull_subset_halfSpace (code : Q → E) (correct wrong : Q)
    (f : E →ₗ[ℝ] ℝ) {a : ℝ}
    (hother : ∀ q ≠ correct, f (code q) ≤ a)
    (hmid : f (code correct) + f (code wrong) ≤ 2 * a) :
    comparisonHull code correct wrong ⊆ {z | f z ≤ a} := by
  apply convexHull_min _ (convex_halfSpace_le f.isLinear _)
  intro z hz
  rcases mem_insert_iff.mp hz with rfl | ⟨q, hq, rfl⟩
  · change f ((1 / 2 : ℝ) • (code correct + code wrong)) ≤ a
    rw [map_smul, map_add, smul_eq_mul]
    linarith only [hmid]
  · exact hother q hq

example :
    comparisonHull (fun q : Bool => if q then (1 : ℝ) else 0) true false ⊆ {x | x ≤ 1 / 2} := by
  apply comparisonHull_subset_halfSpace _ _ _ (LinearMap.id (R := ℝ))
  · intro q hq
    cases q <;> simp_all
  · norm_num

/-- At a feasible mixture of codes, a strictly positive affine lower
support for a label contrast exists exactly when the mixture lies
outside its comparison hull. -/
theorem exists_affineContrast_iff [Finite Q] [DecidableEq Q]
    [TopologicalSpace E] [IsTopologicalAddGroup E] [ContinuousSMul ℝ E]
    [LocallyConvexSpace ℝ E] [T2Space E]
    (code : Q → E) (correct wrong : Q) (hne : wrong ≠ correct) {x : E}
    (hx : x ∈ convexHull ℝ (range code)) :
    (∃ (f : E →L[ℝ] ℝ) (b : ℝ),
      (∀ q, f (code q) + b ≤ if q = correct then 1 else if q = wrong then -1 else 0) ∧
      0 < f x + b) ↔ x ∉ comparisonHull code correct wrong := by
  let mid := (1 / 2 : ℝ) • (code correct + code wrong)
  let generators := insert mid (code '' {q | q ≠ correct})
  have hconv : Convex ℝ (comparisonHull code correct wrong) := convex_convexHull ℝ _
  have hgen : generators ⊆ comparisonHull code correct wrong := subset_convexHull ℝ _
  have hmid (f : E →L[ℝ] ℝ) :
      f mid = (f (code correct) + f (code wrong)) / 2 := by
    simp only [mid, map_smul, map_add, smul_eq_mul]
    ring
  constructor
  · rintro ⟨f, b, hcode, hpositive⟩ hxBad
    have hother (q : Q) (hq : q ≠ correct) : f (code q) ≤ -b := by
      have he := hcode q
      rw [ite_eq_right hq] at he
      split_ifs at he <;> linarith only [he]
    have hc : f (code correct) + b ≤ 1 := by simpa using hcode correct
    have hw : f (code wrong) + b ≤ -1 := by simpa [hne] using hcode wrong
    have hle : f x ≤ -b :=
      comparisonHull_subset_halfSpace code correct wrong f.toLinearMap hother
        (by
          change f (code correct) + f (code wrong) ≤ 2 * -b
          linarith only [hc, hw]) hxBad
    linarith only [hle, hpositive]
  · intro hout
    have hfinite : generators.Finite :=
      (finite_range code).subset (image_subset_range _ _) |>.insert mid
    have hcompact : IsCompact (comparisonHull code correct wrong) := hfinite.isCompact_convexHull (𝕜 := ℝ)
    obtain ⟨f, a, ha, hxlarge⟩ := geometric_hahn_banach_closed_point hconv hcompact.isClosed hout
    have hother (q : Q) (hq : q ≠ correct) : f (code q) < a :=
      ha _ (hgen (mem_insert_of_mem _ ⟨q, hq, rfl⟩))
    have hcorrect : a < f (code correct) := by
      by_contra! hle
      have hall : range code ⊆ {z | f z ≤ a} := by
        rintro z ⟨q, rfl⟩
        by_cases hq : q = correct
        · rwa [hq]
        · exact (hother q hq).le
      have hb : f x ≤ a := convexHull_min hall
        (convex_halfSpace_le f.toLinearMap.isLinear a) hx
      exact (not_lt_of_ge hb) hxlarge
    let d := f (code correct) - a
    have hd : 0 < d := sub_pos.mpr hcorrect
    have heval (z : E) : (d⁻¹ • f) z + -(a / d) = (f z - a) / d := by
      simp only [smul_apply, smul_eq_mul, div_eq_mul_inv]
      ring
    refine ⟨d⁻¹ • f, -(a / d), ?_, ?_⟩
    · intro q
      rw [heval, div_le_iff₀ hd]
      by_cases hq : q = correct
      · subst q
        simp [d]
      · rw [ite_eq_right hq]
        by_cases hw : q = wrong
        · subst q
          simp only [eq_self, ite_true, neg_mul, one_mul]
          have hm := ha mid (hgen (mem_insert _ _))
          rw [hmid] at hm
          dsimp only [d]
          linarith only [hm]
        · rw [ite_eq_right hw, zero_mul]
          linarith only [hother q hq]
    · rw [heval]
      exact div_pos (sub_pos.mpr hxlarge) hd

example : (1 : ℝ) ∉ comparisonHull (fun q : Bool => if q then (1 : ℝ) else 0) true false := by
  let code (q : Bool) : ℝ := if q then 1 else 0
  have hmem : (1 : ℝ) ∈ convexHull ℝ (range code) :=
    subset_convexHull ℝ _ ⟨true, rfl⟩
  apply (exists_affineContrast_iff code true false (by decide) hmem).mp
  refine ⟨(2 : ℝ) • ContinuousLinearMap.id ℝ ℝ, -1, ?_, ?_⟩
  · intro q
    cases q <;> norm_num [code, smul_eq_mul]
  · norm_num [smul_eq_mul]

end Transformer.Grokking.FiniteRecovery
