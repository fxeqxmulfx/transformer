module

public import Transformer.AdamWImplicitBias.Section2_Preliminaries

/-!
# §2 Normalized steepest descent and the dual norm

Xie and Li, *Implicit Bias of AdamW: ℓ∞-Norm Constrained Optimization*, arXiv:2404.04454, §2,
in the setting of `Section2_Preliminaries`.

* Lemma 2.2: the maximizers of `⟨∇L(x), Δ⟩` over the unit ball are the subgradients of the dual
  norm at `∇L(x)`, a vector acting on the dual by evaluation
  (`isNormalizedStep_iff_isSubgradient`). In finite dimension every element of the bidual is
  such an evaluation, which is the source's identification of `ℝ^d` with its dual.
* After eq. (2): each steepest descent update is `‖∇L(x)‖_*` times a normalized one
  (`exists_isNormalizedStep_of_isSteepestStep`). The run of eq. (2), which the source does not
  use, is not defined.
* The dual norm of the sup norm on `ι → ℝ` is the `ℓ₁` norm of the coordinates
  (`opNorm_eq_sum_abs`), the duality §4 uses for `‖·‖∞`.
-/

@[expose] public section

noncomputable section

open scoped BigOperators

namespace Transformer.AdamWImplicitBias

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Lemma 2.2: `argmax_{‖Δ‖≤1} ⟨G, Δ⟩ = ∂‖y‖_*|_{y = G}`, a vector `Δ` acting on the dual by
evaluation. -/
theorem isNormalizedStep_iff_isSubgradient (G : StrongDual ℝ E) (Δ : E) :
    IsNormalizedStep G Δ ↔
      IsSubgradient (fun h : StrongDual ℝ E => ‖h‖) G (ContinuousLinearMap.apply ℝ ℝ Δ) := by
  constructor
  · intro h f
    have hGΔ := h.apply_eq
    have hf : f Δ ≤ ‖f‖ :=
      (le_abs_self _).trans ((f.le_opNorm Δ).trans (by nlinarith [h.1, norm_nonneg f]))
    simp only [ContinuousLinearMap.apply_apply, sub_apply]
    linarith
  · intro h
    have h0 := h 0
    have h2 := h (2 • G)
    simp only [ContinuousLinearMap.apply_apply, sub_apply,
      zero_apply, norm_zero, two_smul, add_sub_cancel_right] at h0 h2
    have hG : G Δ = ‖G‖ := by
      have : ‖G + G‖ ≤ 2 * ‖G‖ := by linarith [norm_add_le G G]
      linarith
    have hf (f : StrongDual ℝ E) : f Δ ≤ ‖f‖ := by
      have := h f
      simp only [ContinuousLinearMap.apply_apply, sub_apply] at this
      linarith
    refine ⟨NormedSpace.norm_le_dual_bound ℝ Δ zero_le_one fun f => ?_, fun Δ' hΔ' => ?_⟩
    · rw [Real.norm_eq_abs, one_mul, abs_le]
      have := hf (-f)
      rw [neg_apply, norm_neg] at this
      exact ⟨by linarith, hf f⟩
    · rw [hG]
      exact (le_abs_self _).trans ((G.le_opNorm Δ').trans (by nlinarith [norm_nonneg G]))

/-- Eq. (2): `Δ̃ ∈ argmax_Δ̃ (⟨G, Δ̃⟩ − ½‖Δ̃‖²)`, the update of steepest descent. -/
def IsSteepestStep (G : StrongDual ℝ E) (Δ : E) : Prop :=
  ∀ Δ', G Δ' - ‖Δ'‖ ^ 2 / 2 ≤ G Δ - ‖Δ‖ ^ 2 / 2

/-- §2, after eq. (2): every steepest descent update `Δ̃` is `‖G‖_* Δ` for a normalized update
`Δ`. -/
theorem exists_isNormalizedStep_of_isSteepestStep {G : StrongDual ℝ E} {Δ : E}
    (h : IsSteepestStep G Δ) : ∃ Δn, IsNormalizedStep G Δn ∧ Δ = ‖G‖ • Δn := by
  by_cases hG : G = 0
  · subst hG
    have h0 := h 0
    simp only [zero_apply, norm_zero] at h0
    have hΔ : Δ = 0 := norm_eq_zero.1 (by nlinarith [norm_nonneg Δ])
    exact ⟨0, ⟨by simp, fun _ _ => by simp⟩, by simp [hΔ]⟩
  set n := ‖G‖ with hn
  have hnpos : 0 < n := norm_pos_iff.2 hG
  have hval : n ^ 2 / 2 ≤ G Δ - ‖Δ‖ ^ 2 / 2 := by
    refine le_of_forall_pos_le_add fun ε hε => ?_
    have hεn : 0 < ε / n := div_pos hε hnpos
    obtain ⟨u, hu, hru⟩ := exists_lt_apply G (show n - ε / n < n by linarith)
    have hu' := h (n • u)
    rw [map_smul, smul_eq_mul, norm_smul, Real.norm_eq_abs, abs_of_pos hnpos] at hu'
    have h1 : n * (n - ε / n) ≤ n * G u := mul_le_mul_of_nonneg_left hru.le hnpos.le
    have h2 : n * (n - ε / n) = n ^ 2 - ε := by field_simp
    have h3 : (n * ‖u‖) ^ 2 ≤ n ^ 2 :=
      pow_le_pow_left₀ (by positivity) (mul_le_of_le_one_right hnpos.le hu.le) 2
    nlinarith
  have hle : G Δ ≤ n * ‖Δ‖ := (le_abs_self _).trans (G.le_opNorm Δ)
  have hsq : (‖Δ‖ - n) ^ 2 = 0 := le_antisymm (by nlinarith) (sq_nonneg _)
  have hnorm : ‖Δ‖ = n := by linarith [(pow_eq_zero_iff two_ne_zero).1 hsq]
  have hGΔ : G Δ = n ^ 2 := by rw [hnorm] at hle hval; nlinarith
  refine ⟨n⁻¹ • Δ, ⟨?_, fun Δ' hΔ' => ?_⟩, ?_⟩
  · rw [norm_smul, Real.norm_eq_abs, abs_inv, abs_of_pos hnpos, hnorm, inv_mul_cancel₀ hnpos.ne']
  · rw [map_smul, smul_eq_mul, hGΔ, show n⁻¹ * n ^ 2 = n by field_simp]
    exact (le_abs_self _).trans ((G.le_opNorm Δ').trans
      (mul_le_of_le_one_right (norm_nonneg G) hΔ'))
  · rw [smul_smul, mul_inv_cancel₀ hnpos.ne', one_smul]

/-- A functional on `ι → ℝ` in coordinates: `G x = ∑_j x_j ⟨G, e_j⟩`. -/
theorem apply_eq_sum_mul {ι : Type*} [Fintype ι] [DecidableEq ι] (G : StrongDual ℝ (ι → ℝ))
    (x : ι → ℝ) : G x = ∑ j, x j * G (Pi.single j 1) := by
  conv_lhs => rw [← Finset.univ_sum_single x]
  rw [map_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [show Pi.single j (x j) = x j • Pi.single j (1 : ℝ) by
    ext k; by_cases hk : k = j <;> simp [hk], map_smul, smul_eq_mul]

/-- The dual norm of the sup norm on `ι → ℝ` is the `ℓ₁` norm of the coordinates,
`‖G‖_* = ∑_j |⟨G, e_j⟩|` (§3.1 and §4 with `‖·‖∞`). -/
theorem opNorm_eq_sum_abs {ι : Type*} [Fintype ι] [DecidableEq ι] (G : StrongDual ℝ (ι → ℝ)) :
    ‖G‖ = ∑ j, |G (Pi.single j 1)| := by
  have hsum := apply_eq_sum_mul G
  apply le_antisymm
  · refine ContinuousLinearMap.opNorm_le_bound _
      (Finset.sum_nonneg fun j _ => abs_nonneg _) fun x => ?_
    rw [hsum, Real.norm_eq_abs, Finset.sum_mul]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
    rw [abs_mul, mul_comm]
    exact mul_le_mul_of_nonneg_left (by simpa using norm_le_pi_norm x j) (abs_nonneg _)
  · set s : ι → ℝ := fun j => if 0 ≤ G (Pi.single j 1) then 1 else -1
    have hs : ‖s‖ ≤ 1 := (pi_norm_le_iff_of_nonneg zero_le_one).2 fun j => by
      simp only [s]; split_ifs <;> simp
    have hGs : G s = ∑ j, |G (Pi.single j 1)| := by
      rw [hsum]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp only [s]
      split_ifs with hj
      · rw [one_mul, abs_of_nonneg hj]
      · rw [abs_of_neg (not_le.1 hj)]; ring
    calc ∑ j, |G (Pi.single j 1)| = G s := hGs.symm
      _ ≤ ‖G s‖ := le_abs_self _
      _ ≤ ‖G‖ * ‖s‖ := G.le_opNorm s
      _ ≤ ‖G‖ := mul_le_of_le_one_right (norm_nonneg _) hs

example : ∃ Δn, IsNormalizedStep (ContinuousLinearMap.id ℝ ℝ) Δn ∧
    (1 : ℝ) = ‖ContinuousLinearMap.id ℝ ℝ‖ • Δn :=
  exists_isNormalizedStep_of_isSteepestStep fun Δ' => by
    simp only [ContinuousLinearMap.coe_id', id_eq, Real.norm_eq_abs, sq_abs, abs_one]
    nlinarith [sq_nonneg (Δ' - 1)]

end Transformer.AdamWImplicitBias
