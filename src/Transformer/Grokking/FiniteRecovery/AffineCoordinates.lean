module

public import Transformer.Grokking.FiniteRecovery.AffineContrast

/-!
# Comparison hulls in affine coordinates

Source: `review/flat_spectrum.md`, *Scalar recovery tests for nonzero answers*.
A signed affine representation with one possibly negative coefficient
bounds every separating contrast for the chosen competitors.
-/

@[expose] public section

namespace Transformer.Grokking.FiniteRecovery

open Set Finset

section Signed

variable {Q E J : Type*} [Fintype J] [DecidableEq J] [Finite Q] [DecidableEq Q]
  [AddCommGroup E] [Module ℝ E] [TopologicalSpace E] [IsTopologicalAddGroup E]
  [ContinuousSMul ℝ E] [LocallyConvexSpace ℝ E] [T2Space E]

/-- Suppose a feasible probe has a signed affine representation using
the correct code and a collection of competitors with nonnegative weights.
Every strictly separating contrast forces the weight of the correct code
to exceed the weight of its competitor. -/
theorem weight_lt_apex_of_avoids_comparisonHull
    (code : Q → E) (correct : Q) (competitor : J → Q)
    (hne : ∀ k, competitor k ≠ correct) {x : E}
    (hx : x ∈ convexHull ℝ (range code)) (apex : ℝ) (face : J → ℝ)
    (hface : ∀ k, 0 ≤ face k) (hsum : apex + ∑ k, face k = 1)
    (hrep : x = apex • code correct + ∑ k, face k • code (competitor k))
    (j : J) (hout : x ∉ comparisonHull code correct (competitor j)) : face j < apex := by
  obtain ⟨f, b, hcodes, hpos⟩ := (exists_affineContrast_iff code correct _ (hne j) hx).2 hout
  let F (y : E) := f y + b
  have hwrong (q : Q) (hq : q ≠ correct) : F (code q) ≤ 0 := by
    have h := hcodes q
    rw [ite_eq_right hq] at h
    split_ifs at h <;> linarith only [h]
  have hcorrect : 0 < F (code correct) := by
    by_contra! h
    have hrange : range code ⊆ {y | f y ≤ -b} := by
      rintro _ ⟨q, rfl⟩
      change f (code q) ≤ -b
      by_cases hq : q = correct
      · rw [hq]
        linarith only [h]
      · linarith only [hwrong q hq]
    have hle := convexHull_min hrange (convex_halfSpace_le f.toLinearMap.isLinear _) hx
    exact (not_lt_of_ge (show f x ≤ -b from hle)) (by linarith only [hpos])
  have hcorrect₁ : F (code correct) ≤ 1 := by simpa only [ite_true] using hcodes correct
  have hcomp : F (code (competitor j)) ≤ -1 := by
    simpa only [ite_eq_right (hne j), ite_true] using hcodes (competitor j)
  have hEval : F x = apex * F (code correct) + ∑ k, face k * F (code (competitor k)) := by
    unfold F
    conv_lhs => rw [hrep]
    simp only [map_add, map_smul, smul_eq_mul, map_sum, mul_add, sum_add_distrib, ← sum_mul]
    linear_combination -b * hsum
  have hsum_le : (∑ k, face k * F (code (competitor k))) ≤ -face j := by
    calc
      _ ≤ ∑ k, if k = j then -face j else 0 := by
        apply sum_le_sum
        intro k _
        by_cases hk : k = j
        · subst k
          rw [ite_eq_left rfl, ← mul_neg_one (face j)]
          exact mul_le_mul_of_nonneg_left hcomp (hface j)
        · rw [ite_eq_right hk]
          exact mul_nonpos_of_nonneg_of_nonpos (hface k) (hwrong _ (hne k))
      _ = _ := by simp
  change 0 < F x at hpos
  have hA : 0 < apex := by
    by_contra! hA
    have hm := mul_nonpos_of_nonpos_of_nonneg hA hcorrect.le
    linarith only [hEval, hsum_le, hpos, hm, hface j]
  have hmul := mul_le_mul_of_nonneg_left hcorrect₁ hA.le
  rw [mul_one] at hmul
  linarith only [hEval, hsum_le, hpos, hmul]

end Signed

variable {Q E : Type*} [AddCommGroup E] [Module ℝ E] [TopologicalSpace E]
/-- If the coordinates take their expected values at the compared codes
and every other code has nonpositive apex-minus-face score, this score
separates the probe from the comparison hull whenever it is positive. -/
theorem avoids_comparisonHull_of_coordinate_gap
    (code : Q → E) (correct wrong : Q) (f g : E →L[ℝ] ℝ) (b : ℝ)
    (hc : f (code correct) = 1) (hg : g (code correct) + b = 0)
    (hw : f (code wrong) = 0) (hgw : g (code wrong) + b = 1)
    (hother : ∀ q ≠ correct, f (code q) ≤ 0 ∧ 0 ≤ g (code q) + b)
    {x : E} (hx : g x + b < f x) : x ∉ comparisonHull code correct wrong := by
  have h := comparisonHull_subset_halfSpace code correct wrong
    (f - g).toLinearMap (a := b)
    (fun q hq => by
      obtain ⟨h₁, h₂⟩ := hother q hq
      change f (code q) - g (code q) ≤ b
      linarith only [h₁, h₂])
    (by
      change f (code correct) - g (code correct) + (f (code wrong) - g (code wrong)) ≤ 2 * b
      linarith only [hc, hg, hw, hgw])
  intro hin
  have hle : f x - g x ≤ b := h hin
  linarith only [hx, hle]


example (x : ℝ) (hx : x ∈ convexHull ℝ (range fun q : Bool => if q then (1 : ℝ) else 0))
    (hupper : x ≤ 1)
    (h : x ∉ comparisonHull (fun q : Bool => if q then (1 : ℝ) else 0) true false) :
    1 - x < x := by
  let code (q : Bool) : ℝ := if q then 1 else 0
  exact weight_lt_apex_of_avoids_comparisonHull code true (fun _ : Unit => false)
    (fun _ => Bool.false_ne_true) hx x (fun _ => 1 - x) (fun _ => sub_nonneg.mpr hupper)
    (by simp) (by simp [code]) () h

example : (1 : ℝ) ∉ comparisonHull (fun q : Bool => if q then (1 : ℝ) else 0) true false := by
  let code (q : Bool) : ℝ := if q then 1 else 0
  let f := ContinuousLinearMap.id ℝ ℝ
  refine avoids_comparisonHull_of_coordinate_gap code true false f (-f) 1
    (by simp [code, f]) (by simp [code, f]) (by simp [code, f]) (by simp [code, f]) ?_ (by simp [f])
  intro q hq
  cases q <;> simp_all [code, f]

end Transformer.Grokking.FiniteRecovery
