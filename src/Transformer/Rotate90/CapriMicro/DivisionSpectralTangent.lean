module

public import Transformer.Rotate90.CapriMicro.DivisionObservableTangent
public import Transformer.Rotate90.CapriMicro.DivisionCenteredContinuation

/-!
# Differentiable witnesses for the two spectral budgets

Sources: `review/flat_spectrum.md`, *Theorem G for moduli one* and
*Minibatch AdamW on the same split*. Project the observed matching
onto the fixed target phases to bound each completion's nuclear cost.
Use the squared residual from a fixed scaled phase table to control
the nuclear excess and the training code error. Both witnesses have
right derivatives in the entrywise phase direction.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Matrix Set Grokking.FlatSpectrum
open scoped Topology

/-- Real alignment of the observed matching with the target phases. -/
noncomputable def divisionMatchingAlignment (χ : MulChar (ZMod 97) ℂ) (r : Fin 96 ↪ Token)
    (X : Matrix Token (Fin 96) ℂ) : ℝ :=
  ∑ b, (star (divisionTargetFeature χ (r b) b) * X (r b) b).re

theorem divisionMatchingAlignment_le_completion (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (r : Fin 96 ↪ Token)
    (hrow : ∀ b, r b ≠ 0) (hseen : ∀ b, (r b, b) ∈ observed)
    (X Y : Matrix Token (Fin 96) ℂ) (hY : ∀ cell ∈ observed, Y cell.1 cell.2 = X cell.1 cell.2) :
    divisionMatchingAlignment χ r X ≤ nuclearNorm Y := by
  unfold divisionMatchingAlignment
  have he : (∑ b, (star (divisionTargetFeature χ (r b) b) * X (r b) b).re) =
      ∑ b, (star (divisionTargetFeature χ (r b) b) * Y (r b) b).re := by
    exact sum_congr rfl fun b _ => by rw [hY (r b, b) (hseen b)]
  rw [he]
  exact matched_phase_sum_le_nuclearNorm r _ (fun b => divisionTargetFeature_norm χ (hrow b) b) Y

/-- The derivative of the squared residual from the fixed reference table. -/
noncomputable def divisionResidualSqTangent (χ : MulChar (ZMod 97) ℂ) (ρ : ℝ)
    (X U : Matrix Token (Fin 96) ℂ) : ℝ :=
  ∑ a, ∑ b, 2 * (star ((X - ρ • divisionTargetFeature χ) a b) * U a b).re

private theorem hasDerivWithinAt_complex_re {z : ℝ → ℂ} {u : ℂ} {s : Set ℝ} {t : ℝ}
    (h : HasDerivWithinAt z u s t) : HasDerivWithinAt (fun x => (z x).re) u.re s t :=
  Complex.reCLM.hasFDerivAt.comp_hasDerivWithinAt t h

private theorem hasDerivWithinAt_sq_norm {z : ℝ → ℂ} {u : ℂ} {s : Set ℝ} {t : ℝ}
    (h : HasDerivWithinAt z u s t) :
    HasDerivWithinAt (fun x => ‖z x‖ ^ 2) (2 * (star (z t) * u).re) s t := by
  have hr := hasDerivWithinAt_complex_re h
  have hi : HasDerivWithinAt (fun x => (z x).im) u.im s t :=
    Complex.imCLM.hasFDerivAt.comp_hasDerivWithinAt t h
  have he : (fun x => ‖z x‖ ^ 2) = fun x => (z x).re * (z x).re + (z x).im * (z x).im := by
    funext x
    rw [Complex.sq_norm, Complex.normSq_apply]
  rw [he]
  refine ((hr.mul hr).fun_add (hi.mul hi)).congr_deriv ?_
  rw [Complex.mul_re, Complex.star_def, Complex.conj_re, Complex.conj_im]
  ring

theorem hasDerivWithinAt_divisionMatchingAlignment (χ : MulChar (ZMod 97) ℂ) (r : Fin 96 ↪ Token)
    {X : ℝ → Matrix Token (Fin 96) ℂ} {U : Matrix Token (Fin 96) ℂ} {s : Set ℝ} {t : ℝ}
    (h : ∀ a b, HasDerivWithinAt (fun x => X x a b) (U a b) s t) :
    HasDerivWithinAt (fun x => divisionMatchingAlignment χ r (X x))
      (divisionMatchingAlignment χ r U) s t := by
  exact HasDerivWithinAt.fun_sum fun b _ =>
    hasDerivWithinAt_complex_re ((h (r b) b).const_mul (star (divisionTargetFeature χ (r b) b)))

theorem hasDerivWithinAt_divisionResidualSq (χ : MulChar (ZMod 97) ℂ) (ρ : ℝ)
    {X : ℝ → Matrix Token (Fin 96) ℂ} {U : Matrix Token (Fin 96) ℂ} {s : Set ℝ} {t : ℝ}
    (h : ∀ a b, HasDerivWithinAt (fun x => X x a b) (U a b) s t) :
    HasDerivWithinAt (fun x => frobeniusSq (X x - ρ • divisionTargetFeature χ))
      (divisionResidualSqTangent χ ρ (X t) U) s t := by
  exact HasDerivWithinAt.fun_sum fun a _ => HasDerivWithinAt.fun_sum fun b _ =>
    hasDerivWithinAt_sq_norm ((h a b).sub_const ((ρ • divisionTargetFeature χ) a b))

private theorem abs_re_mul_sub_le (z u v : ℂ) :
    |(star z * u).re - (star z * v).re| ≤ ‖z‖ * ‖u - v‖ := by
  rw [← Complex.sub_re, ← mul_sub]
  simpa only [norm_mul, norm_star] using Complex.abs_re_le_norm (star z * (u - v))

/-- Matching alignment error is bounded by the phase errors on the
matched entries, weighted by their target magnitudes. -/
theorem abs_divisionMatchingAlignment_sub_le (χ : MulChar (ZMod 97) ℂ) (r : Fin 96 ↪ Token)
    (U V : Matrix Token (Fin 96) ℂ) (e : Token → Fin 96 → ℝ)
    (h : ∀ a b, ‖U a b - V a b‖ ≤ e a b) :
    |divisionMatchingAlignment χ r U - divisionMatchingAlignment χ r V| ≤
      ∑ b, ‖divisionTargetFeature χ (r b) b‖ * e (r b) b := by
  unfold divisionMatchingAlignment
  rw [← sum_sub_distrib]
  exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun b _ =>
    (abs_re_mul_sub_le _ _ _).trans (mul_le_mul_of_nonneg_left (h (r b) b) (norm_nonneg _)))

/-- The squared-residual slope weights phase errors by the current residual. -/
theorem abs_divisionResidualSqTangent_sub_le (χ : MulChar (ZMod 97) ℂ) (ρ : ℝ)
    (X U V : Matrix Token (Fin 96) ℂ) (e : Token → Fin 96 → ℝ)
    (h : ∀ a b, ‖U a b - V a b‖ ≤ e a b) :
    |divisionResidualSqTangent χ ρ X U - divisionResidualSqTangent χ ρ X V| ≤
      ∑ a, ∑ b, 2 * ‖(X - ρ • divisionTargetFeature χ) a b‖ * e a b := by
  unfold divisionResidualSqTangent
  simp only [← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun a _ =>
    (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun b _ => ?_))
  rw [← mul_sub, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2), mul_assoc]
  exact mul_le_mul_of_nonneg_left
    ((abs_re_mul_sub_le _ _ _).trans (mul_le_mul_of_nonneg_left (h a b) (norm_nonneg _))) (by norm_num)

/-- Inward slopes give both strict spectral budgets on the same right
neighborhood of a weight curve, independently of the margin test. -/
theorem eventually_division_strictSpectralBounds_of_inward (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (r : Fin 96 ↪ Token) (ρ : ℝ)
    (hseen : ∀ b, (r b, b) ∈ observed) (hrow : ∀ b, r b ≠ 0) (hcard : observed.card ≤ 4656)
    (hρ : |ρ - 1| ≤ 1 / 100)
    {weights : ℝ → Weights 8 16 4} {u : Weights 8 16 4}
    (hw : ∀ i, HasDerivWithinAt (fun t => weights t i) (u i) (Ioi 0) 0)
    (ha : 96 * ρ ≤ divisionMatchingAlignment χ r (divisionFeature χ (weights 0)))
    (hf : frobeniusSq (divisionFeature χ (weights 0) - ρ • divisionTargetFeature χ) ≤ 1 / 96)
    (hda : divisionMatchingAlignment χ r (divisionFeature χ (weights 0)) = 96 * ρ →
      0 < divisionMatchingAlignment χ r (divisionPhaseRightTangent χ (weights 0) u))
    (hdf : frobeniusSq (divisionFeature χ (weights 0) - ρ • divisionTargetFeature χ) = 1 / 96 →
      divisionResidualSqTangent χ ρ (divisionFeature χ (weights 0))
        (divisionPhaseRightTangent χ (weights 0) u) < 0) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ), weights t ∈ divisionStrictSpectralBounds observed χ := by
  let X (t : ℝ) := divisionFeature χ (weights t)
  let U := divisionPhaseRightTangent χ (weights 0) u
  have hx (a : Token) (b : Fin 96) :
      HasDerivWithinAt (fun t => X t a b) (U a b) (Ioi 0) 0 :=
    hasDerivWithinAt_divisionFeature_right χ hw a b
  have hA := eventually_pos_of_right_tangent ((hasDerivWithinAt_divisionMatchingAlignment χ r hx).sub_const _)
    (sub_nonneg.mpr ha) (fun h => hda (sub_eq_zero.mp h))
  have hF := eventually_pos_of_right_tangent ((hasDerivWithinAt_divisionResidualSq χ ρ hx).const_sub _)
    (sub_nonneg.mpr hf) (fun h => neg_pos.mpr (hdf (sub_eq_zero.mp h).symm))
  have hρ₀ : 0 ≤ ρ := by
    have h := (abs_le.mp hρ).1
    linarith only [h]
  filter_upwards [hA, hF] with t hAt hFt
  have hshape : frobeniusSq (X t - ρ • divisionTargetFeature χ) < 1 / 96 := sub_pos.mp hFt
  have hbudget := (Real.sqrt_lt' zero_lt_one).2 (by linarith only [hshape] :
    96 * frobeniusSq (X t - ρ • divisionTargetFeature χ) < 1 ^ 2)
  refine ⟨division_codeError_lt_one_of_scale χ observed _ hcard hρ hshape,
    ⟨_, hbudget, fun Y hY => ?_⟩⟩
  exact division_nuclearGap_le_of_scale χ (X t) Y hρ₀
    ((sub_pos.mp hAt).le.trans (divisionMatchingAlignment_le_completion χ observed r hrow hseen _ Y hY))

/-- Inward slopes at active boundaries give both strict spectral budgets
and the positive margin on the same right neighborhood. -/
theorem eventually_division_strictBounds_of_inward (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (r : Fin 96 ↪ Token) (ρ : ℝ)
    (hseen : ∀ b, (r b, b) ∈ observed) (hrow : ∀ b, r b ≠ 0) (hcard : observed.card ≤ 4656)
    (hρ : |ρ - 1| ≤ 1 / 100)
    {weights : ℝ → Weights 8 16 4} {u : Weights 8 16 4}
    (hw : ∀ i, HasDerivWithinAt (fun t => weights t i) (u i) (Ioi 0) 0)
    (hweak : HasDivisionHeldoutMarginOn observed (weights 0) 0)
    (hties : ∀ cell ∉ observed, ∀ q : Token, q ≠ division97Label cell.1 (divisionDenominator cell.2) →
      divisionCorrectLogitGap (weights 0) cell q = 0 →
      0 < divisionCorrectLogitGapTangent (weights 0) u cell q)
    (ha : 96 * ρ ≤ divisionMatchingAlignment χ r (divisionFeature χ (weights 0)))
    (hf : frobeniusSq (divisionFeature χ (weights 0) - ρ • divisionTargetFeature χ) ≤ 1 / 96)
    (hda : divisionMatchingAlignment χ r (divisionFeature χ (weights 0)) = 96 * ρ →
      0 < divisionMatchingAlignment χ r (divisionPhaseRightTangent χ (weights 0) u))
    (hdf : frobeniusSq (divisionFeature χ (weights 0) - ρ • divisionTargetFeature χ) = 1 / 96 →
      divisionResidualSqTangent χ ρ (divisionFeature χ (weights 0))
        (divisionPhaseRightTangent χ (weights 0) u) < 0) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ), weights t ∈ divisionStrictBounds observed χ := by
  have hs := eventually_division_strictSpectralBounds_of_inward χ observed r ρ
    hseen hrow hcard hρ hw ha hf hda hdf
  have hm := eventually_division_margin_of_right_tangents observed hw hweak hties
  filter_upwards [hs, hm] with t ht hmargin
  exact ⟨ht.1, ht.2, hmargin⟩

example (χ : MulChar (ZMod 97) ℂ) (X : Matrix Token (Fin 96) ℂ) :
    divisionMatchingAlignment χ ⟨Fin.succ, Fin.succ_injective _⟩ X ≤ nuclearNorm X := by
  let r : Fin 96 ↪ Token := ⟨Fin.succ, Fin.succ_injective _⟩
  let observed := Finset.univ.image (fun b : Fin 96 => (r b, b))
  apply divisionMatchingAlignment_le_completion χ observed r
  · exact fun b => Fin.succ_ne_zero b
  · exact fun b => mem_image_of_mem _ (mem_univ b)
  · exact fun _ _ => rfl

example (χ : MulChar (ZMod 97) ℂ) (r : Fin 96 ↪ Token) (X : Matrix Token (Fin 96) ℂ) :=
  hasDerivWithinAt_divisionMatchingAlignment χ r (X := fun _ => X) (U := 0)
    (s := Ioi 0) (t := 0) (fun a b => hasDerivWithinAt_const _ _ (X a b))

example (χ : MulChar (ZMod 97) ℂ) (X : Matrix Token (Fin 96) ℂ) :=
  hasDerivWithinAt_divisionResidualSq χ 1 (X := fun _ => X) (U := 0)
    (s := Ioi 0) (t := 0) (fun a b => hasDerivWithinAt_const _ _ (X a b))

example (χ : MulChar (ZMod 97) ℂ) (r : Fin 96 ↪ Token) (U : Matrix Token (Fin 96) ℂ) :=
  abs_divisionMatchingAlignment_sub_le χ r U U (fun _ _ => 0)
    (fun _ _ => by simp only [sub_self, norm_zero, le_rfl])

example (χ : MulChar (ZMod 97) ℂ) (X U : Matrix Token (Fin 96) ℂ) :=
  abs_divisionResidualSqTangent_sub_le χ 1 X U U (fun _ _ => 0)
    (fun _ _ => by simp only [sub_self, norm_zero, le_rfl])

end Transformer.Rotate90.CapriMicro
