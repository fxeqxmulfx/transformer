module

public import Transformer.Grokking.AdamW.AveragedStepContraction
public import Mathlib.Analysis.Calculus.MeanValue

/-!
# A signed Jacobian bound for small averaged steps

Source: `review/flat_spectrum.md`, *Contraction of the native averaged step*.
The diagonal of an averaged step has positive contribution from the
identity. At small gain its sign is known, so the diagonal Jacobian
entry can be kept signed when bounding each row.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Finset

variable {I : Type*} [Fintype I] [DecidableEq I]

private theorem apply_eq_coordinate_sum (D : (I → ℝ) →L[ℝ] (I → ℝ)) (x : I → ℝ) (i : I) :
    D x i = ∑ j, D (Pi.single j 1) i * x j := by
  have hx : (∑ j, x j • Pi.single j (1 : ℝ)) = x := by
    ext k
    simp only [Finset.sum_apply, Pi.smul_apply, Pi.single_apply, smul_eq_mul, mul_ite, mul_one, mul_zero]
    simp only [Finset.sum_ite_eq, mem_univ, ↓reduceIte]
  conv_lhs => rw [← hx, map_sum]
  simp only [Finset.sum_apply, map_smul, Pi.smul_apply, smul_eq_mul, mul_comm]

private theorem norm_averaged_linear_le (D : (I → ℝ) →L[ℝ] (I → ℝ)) (x : I → ℝ)
    {K q a : ℝ} (hK : 0 ≤ K) (hq : 0 ≤ q)
    (hdiag : ∀ i, -K ≤ D (Pi.single i 1) i)
    (hrow : ∀ i, D (Pi.single i 1) i + ∑ j ∈ univ.erase i, |D (Pi.single j 1) i| ≤ q)
    (ha : a ∈ Set.Icc 0 (1 + K)⁻¹) :
    ‖(1 - a) • x + a • D x‖ ≤ (1 - a * (1 - q)) * ‖x‖ := by
  have hK' : 0 < 1 + K := by positivity
  have ham : a * (1 + K) ≤ 1 :=
    (le_div_iff₀ hK').mp (by simpa only [one_div] using ha.2)
  have ha1 : a ≤ 1 := by nlinarith only [ham, mul_nonneg ha.1 hK]
  have hf : 0 ≤ 1 - a * (1 - q) := by nlinarith only [ha1, mul_nonneg ha.1 hq]
  apply (pi_norm_le_iff_of_nonneg (mul_nonneg hf (norm_nonneg x))).mpr
  intro i
  let d (j : I) := D (Pi.single j 1) i
  have hcoef : 0 ≤ 1 - a + a * d i := by
    have h := mul_le_mul_of_nonneg_left (hdiag i) ha.1
    change a * (-K) ≤ a * d i at h
    nlinarith only [ham, h]
  have hsplit : D x i = (∑ j ∈ univ.erase i, d j * x j) + d i * x i :=
    (apply_eq_coordinate_sum D x i).trans (sum_erase_add univ (fun j => d j * x j) (mem_univ i)).symm
  have hcoord (j : I) : |x j| ≤ ‖x‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm x j
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Real.norm_eq_abs, hsplit]
  rw [show (1 - a) * x i + a * ((∑ j ∈ univ.erase i, d j * x j) + d i * x i) =
    (1 - a + a * d i) * x i + a * (∑ j ∈ univ.erase i, d j * x j) by ring]
  calc
    _ ≤ |(1 - a + a * d i) * x i| + |a * (∑ j ∈ univ.erase i, d j * x j)| := abs_add_le _ _
    _ ≤ (1 - a + a * d i) * ‖x‖ + a * (∑ j ∈ univ.erase i, |d j| * ‖x‖) := by
      rw [abs_mul, abs_of_nonneg hcoef, abs_mul a, abs_of_nonneg ha.1]
      refine add_le_add (mul_le_mul_of_nonneg_left (hcoord i) hcoef) (mul_le_mul_of_nonneg_left ?_ ha.1)
      refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (hcoord j) (abs_nonneg _)
    _ ≤ _ := by
      rw [← sum_mul]
      have h := mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left (hrow i) ha.1) (norm_nonneg x)
      change a * (d i + ∑ j ∈ univ.erase i, |d j|) * ‖x‖ ≤ a * q * ‖x‖ at h
      nlinarith only [h]

/-- Uniform signed row bounds on a convex region imply contraction
between any two weights there, for all admissible averaging gains. -/
theorem averagedStepPairwiseContracts_of_signed_rows_on_convex
    {F : (I → ℝ) → (I → ℝ)} {D : (I → ℝ) → ((I → ℝ) →L[ℝ] (I → ℝ))}
    {U : Set (I → ℝ)} (hU : Convex ℝ U) {K q : ℝ} (hK : 0 ≤ K) (hq : 0 ≤ q)
    (hD : ∀ w ∈ U, HasFDerivWithinAt F (D w) U w)
    (hdiag : ∀ w ∈ U, ∀ i, -K ≤ D w (Pi.single i 1) i)
    (hrow : ∀ w ∈ U, ∀ i, D w (Pi.single i 1) i + ∑ j ∈ univ.erase i, |D w (Pi.single j 1) i| ≤ q) :
    AveragedStepPairwiseContracts F U q (1 + K)⁻¹ := by
  intro x hx y hy a ha
  let A (w : I → ℝ) := (1 - a) • ContinuousLinearMap.id ℝ (I → ℝ) + a • D w
  have hA (w : I → ℝ) (hw : w ∈ U) :
      HasFDerivWithinAt (fun v => (1 - a) • v + a • F v) (A w) U w :=
    ((hasFDerivAt_id w).fun_const_smul (1 - a)).hasFDerivWithinAt.fun_add ((hD w hw).fun_const_smul a)
  have hK' : 0 < 1 + K := by positivity
  have ham : a * (1 + K) ≤ 1 :=
    (le_div_iff₀ hK').mp (by simpa only [one_div] using ha.2)
  have ha1 : a ≤ 1 := by nlinarith only [ham, mul_nonneg ha.1 hK]
  have hf : 0 ≤ 1 - a * (1 - q) := by nlinarith only [ha1, mul_nonneg ha.1 hq]
  have hbound (w : I → ℝ) (hw : w ∈ U) : ‖A w‖ ≤ 1 - a * (1 - q) := by
    apply ContinuousLinearMap.opNorm_le_bound _ hf
    intro v
    simpa only [A, add_apply, smul_apply, ContinuousLinearMap.id_apply] using
      norm_averaged_linear_le (D w) v hK hq (hdiag w hw) (hrow w hw) ha
  simpa only [dist_eq_norm] using
    Convex.norm_image_sub_le_of_norm_hasFDerivWithin_le hA hbound hU hy hx

/-- A signed diagonal-plus-off-diagonal row bound and a uniform
first-order remainder bound imply contraction at all sufficiently small gains. -/
theorem averagedStepContracts_of_signed_rows
    (D : (I → ℝ) →L[ℝ] (I → ℝ)) {F : (I → ℝ) → (I → ℝ)}
    {center : I → ℝ} {U : Set (I → ℝ)} {K q ε : ℝ} (hK : 0 ≤ K) (hq : 0 ≤ q)
    (hdiag : ∀ i, -K ≤ D (Pi.single i 1) i)
    (hrow : ∀ i, D (Pi.single i 1) i + ∑ j ∈ univ.erase i, |D (Pi.single j 1) i| ≤ q)
    (happrox : ∀ w ∈ U, ‖F w - center - D (w - center)‖ ≤ ε * ‖w - center‖) :
    AveragedStepContracts F center U (q + ε) (1 + K)⁻¹ := by
  intro w hw a ha
  have he : (1 - a) • (w - center) + a • (F w - center) =
      ((1 - a) • (w - center) + a • D (w - center)) +
        a • (F w - center - D (w - center)) := by
    rw [add_assoc, ← smul_add, add_sub_cancel]
  simp only [dist_eq_norm]
  rw [averaged_step_sub_center, he]
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg ha.1]
  have h := norm_averaged_linear_le D (w - center) hK hq hdiag hrow ha
  have h' := mul_le_mul_of_nonneg_left (happrox w hw) ha.1
  nlinarith only [h, h']

/-- At a fixed point, the signed row bound on the derivative yields a
closed ball with an averaged-step contraction factor strictly below one. -/
theorem exists_averagedStepContracts_of_hasFDerivAt
    {F : (I → ℝ) → (I → ℝ)} {center : I → ℝ} {D : (I → ℝ) →L[ℝ] (I → ℝ)}
    (hfixed : F center = center) (hD : HasFDerivAt F D center)
    {K q : ℝ} (hK : 0 ≤ K) (hq : 0 ≤ q) (hq' : q < 1)
    (hdiag : ∀ i, -K ≤ D (Pi.single i 1) i)
    (hrow : ∀ i, D (Pi.single i 1) i + ∑ j ∈ univ.erase i, |D (Pi.single j 1) i| ≤ q) :
    ∃ radius > 0, AveragedStepContracts F center (Metric.closedBall center radius) ((1 + q) / 2) (1 + K)⁻¹ := by
  let ε := (1 - q) / 2
  have hε : 0 < ε := div_pos (sub_pos.mpr hq') (by norm_num)
  have hnear := Asymptotics.isLittleO_iff.mp hD.isLittleO hε
  obtain ⟨δ, hδ, hδ'⟩ := Metric.eventually_nhds_iff.mp hnear
  refine ⟨δ / 2, by positivity, ?_⟩
  rw [show (1 + q) / 2 = q + ε by dsimp only [ε]; ring]
  apply averagedStepContracts_of_signed_rows D hK hq hdiag hrow
  intro w hw
  have h := hδ' ((Metric.mem_closedBall.mp hw).trans_lt (by linarith only [hδ]))
  simpa only [hfixed] using h

end Transformer.Grokking.AdamW
