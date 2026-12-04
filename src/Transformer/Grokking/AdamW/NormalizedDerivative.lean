module

public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Asymptotics.Lemmas

/-!
# Differential of an AdamW normalization

Source: `review/flat_spectrum.md`, *Differentiating the native cycle target*.
Even if the square root of the second moment is singular, a vanishing
first moment can make the normalized output differentiable.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open scoped Topology

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The derivative of `m / (√v + epsilon)` when the center variance is positive. -/
theorem hasFDerivAt_normalized_of_variance_pos {m v : E → ℝ} {M V : E →L[ℝ] ℝ}
    {x : E} {epsilon : ℝ} (he : 0 < epsilon) (hv₀ : 0 < v x)
    (hm : HasFDerivAt m M x) (hv : HasFDerivAt v V x) :
    HasFDerivAt (fun y => m y / (Real.sqrt (v y) + epsilon))
      ((Real.sqrt (v x) + epsilon)⁻¹ • M -
        (m x / (2 * Real.sqrt (v x) * (Real.sqrt (v x) + epsilon) ^ 2)) • V) x := by
  let d (y : E) := Real.sqrt (v y) + epsilon
  have hd : 0 < d x := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) he
  have hden := (hv.sqrt hv₀.ne').add_const epsilon
  have hinv := (hasDerivAt_inv (x := d x) hd.ne').comp_hasFDerivAt x hden
  rw [show (fun y => m y / (Real.sqrt (v y) + epsilon)) = fun y => m y * (d y)⁻¹ by
    funext y; exact div_eq_mul_inv _ _]
  convert hm.fun_mul hinv using 1
  · rfl
  · apply ContinuousLinearMap.ext
    intro u
    simp only [sub_apply, add_apply, smul_apply, smul_eq_mul,
      Function.comp_apply]
    have hs := (Real.sqrt_pos.mpr hv₀).ne'
    dsimp only [d] at hd ⊢
    field_simp; ring

/-- If both moments vanish at the center, the derivative is the first
moment derivative divided by epsilon. Only continuity of the second
moment is needed here. -/
theorem hasFDerivAt_normalized_of_moments_zero {m v : E → ℝ} {M : E →L[ℝ] ℝ}
    {x : E} {epsilon : ℝ} (he : 0 < epsilon) (hm₀ : m x = 0) (hv₀ : v x = 0)
    (hm : HasFDerivAt m M x) (hv : ContinuousAt v x) :
    HasFDerivAt (fun y => m y / (Real.sqrt (v y) + epsilon)) (epsilon⁻¹ • M) x := by
  let c (y : E) := (Real.sqrt (v y) + epsilon)⁻¹
  have hc₀ : c x = epsilon⁻¹ := by simp only [c, hv₀, Real.sqrt_zero, zero_add]
  have hc : ContinuousAt c x :=
    (Real.continuous_sqrt.continuousAt.comp hv).add_const epsilon |>.inv₀
      (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) he).ne'
  have hbase := (hm.const_smul epsilon⁻¹).isLittleO
  have herr := (hc.isLittleO (F := ℝ)).smul_isBigO hm.isBigO_sub
  have herr' := herr.congr (fun _ => rfl) (fun z => one_smul ℝ (z - x))
  apply hasFDerivAt_iff_isLittleO.mpr
  apply (hbase.add herr').congr _ (fun _ => rfl)
  intro y
  simp only [hm₀, hv₀, Real.sqrt_zero, zero_add, Pi.smul_apply, smul_apply, smul_eq_mul, mul_zero, sub_zero,
    hc₀, div_eq_mul_inv]
  dsimp only [c]
  ring

example : HasFDerivAt (fun y : ℝ => y / (Real.sqrt (y ^ 2) + 1))
    (ContinuousLinearMap.id ℝ ℝ) 0 := by
  simpa only [inv_one, one_smul, id_eq] using hasFDerivAt_normalized_of_moments_zero
    (v := fun y : ℝ => y ^ 2) (epsilon := 1) zero_lt_one rfl (by norm_num)
    (hasFDerivAt_id (𝕜 := ℝ) (0 : ℝ)) (by fun_prop)

end Transformer.Grokking.AdamW
