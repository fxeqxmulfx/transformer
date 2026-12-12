module

public import Transformer.AdamWImplicitBias.Section2_Preliminaries
public import Mathlib.Analysis.Convex.Deriv
public import Mathlib.Analysis.Calculus.Deriv.MeanValue

/-!
# §3.1 The descent lemma

Xie and Li, arXiv:2404.04454, §3.1, Lemma 3.3, with the proof of Appendix A.1, and the two facts
about convex and smooth functions it rests on.

* A convex `L` lies above its tangent planes (`convexOn_first_order`).
* An `H`-lipschitz gradient, `‖∇L(y) − ∇L(z)‖_* ≤ H‖y − z‖`, gives
  `L(y) ≤ L(x) + ⟨∇L(x), y − x⟩ + (H/2)‖y − x‖²` (`le_of_lipschitz_fderiv`).
* Lemma 3.3 (`loss_sub_le_of_step`): the descent lemma. The source's `x*` is the constrained
  minimizer; its proof uses only `‖x*‖ ≤ 1/λ` (written `‖x*‖ ≤ 1` there), which is all that is
  assumed here. The weight decay `λ` is positive and the learning rate nonnegative, as the
  source assumes without stating.
-/

@[expose] public section

noncomputable section

namespace Transformer.AdamWImplicitBias

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- A convex `L` differentiable at `x` lies above its tangent plane there. Adapted from
`Transformer.AMSGrad.convex_first_order` (`Vec d`) to a normed space. -/
theorem convexOn_first_order {L : E → ℝ} (hconv : ConvexOn ℝ Set.univ L) {x : E}
    (hdiff : DifferentiableAt ℝ L x) (y : E) : L x + fderiv ℝ L x (y - x) ≤ L y := by
  set g : ℝ → ℝ := fun s => L (x + s • (y - x))
  have hline : HasDerivAt (fun s : ℝ => x + s • (y - x)) (y - x) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (y - x)).const_add x
  have hg : HasDerivAt g (fderiv ℝ L x (y - x)) 0 := by
    have := (by simpa using hdiff : DifferentiableAt ℝ L (x + (0 : ℝ) • (y - x))).hasFDerivAt
      |>.comp_hasDerivAt (0 : ℝ) hline
    rwa [zero_smul, add_zero] at this
  have hgc : ConvexOn ℝ Set.univ g := by
    refine ⟨convex_univ, fun a _ b _ p q hp hq hpq => ?_⟩
    have h := hconv.2 (Set.mem_univ (x + a • (y - x))) (Set.mem_univ (x + b • (y - x)))
      hp hq hpq
    simp only [g, smul_eq_mul]
    convert h using 2
    rw [smul_add, smul_add, add_add_add_comm, ← add_smul, hpq, one_smul, smul_smul, smul_smul,
      ← add_smul]
  have h := hgc.deriv_le_slope (Set.mem_univ 0) (Set.mem_univ 1) one_pos hg.differentiableAt
  rw [hg.deriv, slope_def_field] at h
  simp only [g, zero_smul, add_zero, one_smul, add_sub_cancel, sub_zero, div_one] at h
  linarith

example (y : ℝ) := convexOn_first_order (L := id) (x := (0 : ℝ)) (convexOn_id convex_univ)
  differentiableAt_id y

/-- A function with `H`-lipschitz gradient lies below the paraboloid
`L(x) + ⟨∇L(x), y − x⟩ + (H/2)‖y − x‖²`. -/
theorem le_of_lipschitz_fderiv {L : E → ℝ} {H : ℝ} (hdiff : Differentiable ℝ L)
    (hlip : ∀ y z, ‖fderiv ℝ L y - fderiv ℝ L z‖ ≤ H * ‖y - z‖) (x y : E) :
    L y ≤ L x + fderiv ℝ L x (y - x) + H / 2 * ‖y - x‖ ^ 2 := by
  set v := y - x
  set G := fderiv ℝ L x
  set φ : ℝ → ℝ := fun s => L (x + s • v) - L x - s * G v - H / 2 * s ^ 2 * ‖v‖ ^ 2
  have hφ (s : ℝ) :
      HasDerivAt φ (fderiv ℝ L (x + s • v) v - G v - H * s * ‖v‖ ^ 2) s := by
    have hline : HasDerivAt (fun s : ℝ => x + s • v) v s := by
      simpa using ((hasDerivAt_id s).smul_const v).const_add x
    have hLs := (hdiff (x + s • v)).hasFDerivAt.comp_hasDerivAt s hline
    have h1 : HasDerivAt (fun s : ℝ => s * G v) (G v) s := by
      simpa using (hasDerivAt_id s).mul_const (G v)
    have h2 : HasDerivAt (fun s : ℝ => H / 2 * s ^ 2 * ‖v‖ ^ 2) (H * s * ‖v‖ ^ 2) s := by
      convert ((hasDerivAt_pow 2 s).const_mul (H / 2)).mul_const (‖v‖ ^ 2) using 1
      push_cast
      ring
    exact ((hLs.sub_const (L x)).sub h1).sub h2
  have hanti : AntitoneOn φ (Set.Icc 0 1) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc 0 1)
      (fun s _ => (hφ s).continuousAt.continuousWithinAt)
      (fun s _ => (hφ s).differentiableAt.differentiableWithinAt) fun s hs => ?_
    rw [interior_Icc] at hs
    rw [(hφ s).deriv]
    have h1 : fderiv ℝ L (x + s • v) v - G v ≤ ‖fderiv ℝ L (x + s • v) - G‖ * ‖v‖ := by
      have := (fderiv ℝ L (x + s • v) - G).le_opNorm v
      rw [Real.norm_eq_abs] at this
      exact (le_abs_self _).trans this
    have h2 := hlip (x + s • v) x
    rw [add_sub_cancel_left, norm_smul, Real.norm_of_nonneg hs.1.le] at h2
    nlinarith [mul_le_mul_of_nonneg_right h2 (norm_nonneg v)]
  have h := hanti (Set.left_mem_Icc.2 zero_le_one) (Set.right_mem_Icc.2 zero_le_one) zero_le_one
  simp only [φ, zero_smul, add_zero, sub_self, zero_mul, one_smul, one_mul, one_pow,
    ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero] at h
  rw [show x + v = y by simp [v]] at h
  linarith

example (y : ℝ) := le_of_lipschitz_fderiv (L := fun z : ℝ => z) (H := 0)
  differentiable_id (fun _ _ => by simp) 0 y

/-- Lemma 3.3, the descent lemma: for a convex `L` with `H`-lipschitz gradient, a step of
eq. (1) has
`L(x_t) − L(x*) ≤ (1 − λη_t)(L(x_{t−1}) − L(x*)) + (H/2) η_t² (1 + λ‖x_{t−1}‖)²`. -/
theorem loss_sub_le_of_step {L : E → ℝ} {H decay η : ℝ} {x xstar Δ : E}
    (hconv : ConvexOn ℝ Set.univ L) (hdiff : Differentiable ℝ L) (hH : 0 < H)
    (hlip : ∀ y z, ‖fderiv ℝ L y - fderiv ℝ L z‖ ≤ H * ‖y - z‖) (hdecay : 0 < decay)
    (hη : 0 ≤ η) (hstar : ‖xstar‖ ≤ 1 / decay) (hΔ : IsNormalizedStep (fderiv ℝ L x) Δ) :
    L ((1 - decay * η) • x - η • Δ) - L xstar ≤
      (1 - decay * η) * (L x - L xstar) + H / 2 * η ^ 2 * (1 + decay * ‖x‖) ^ 2 := by
  set G := fderiv ℝ L x
  have hstep := le_of_lipschitz_fderiv hdiff hlip x ((1 - decay * η) • x - η • Δ)
  have hv : (1 - decay * η) • x - η • Δ - x = -(decay * η) • x - η • Δ := by
    simp only [sub_smul, one_smul, neg_smul]
    abel
  rw [hv] at hstep
  have hGv : G (-(decay * η) • x - η • Δ) = -(decay * η) * G x - η * ‖G‖ := by
    rw [map_sub, map_smul, map_smul, hΔ.apply_eq, smul_eq_mul, smul_eq_mul]
  have hnorm : ‖-(decay * η) • x - η • Δ‖ ≤ η * (1 + decay * ‖x‖) := by
    calc _ ≤ ‖-(decay * η) • x‖ + ‖η • Δ‖ := norm_sub_le _ _
      _ = decay * η * ‖x‖ + η * ‖Δ‖ := by
        rw [norm_smul, norm_smul, norm_neg, Real.norm_of_nonneg (by positivity),
          Real.norm_of_nonneg hη]
      _ ≤ η * (1 + decay * ‖x‖) := by nlinarith [hΔ.1]
  have hsq : ‖-(decay * η) • x - η • Δ‖ ^ 2 ≤ (η * (1 + decay * ‖x‖)) ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) hnorm 2
  have hconvx := convexOn_first_order hconv (hdiff x) xstar
  rw [map_sub] at hconvx
  have hGstar : -‖G‖ ≤ decay * G xstar := by
    have h1 : -(G xstar) ≤ ‖G‖ * ‖xstar‖ := by
      have := G.le_opNorm xstar
      rw [Real.norm_eq_abs] at this
      exact (neg_le_abs _).trans this
    have h2 : ‖G‖ * ‖xstar‖ ≤ ‖G‖ * (1 / decay) := mul_le_mul_of_nonneg_left hstar (norm_nonneg _)
    have h3 : decay * (‖G‖ * (1 / decay)) = ‖G‖ := by field_simp
    nlinarith
  have hle : G (-(decay * η) • x - η • Δ) ≤ decay * η * (L xstar - L x) := by
    rw [hGv]
    have h1 : -(η * ‖G‖) ≤ η * (decay * G xstar) := by
      nlinarith [mul_le_mul_of_nonneg_left hGstar hη]
    have h2 : decay * η * (G xstar - G x) ≤ decay * η * (L xstar - L x) :=
      mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    nlinarith
  nlinarith [mul_le_mul_of_nonneg_left hsq (by positivity : 0 ≤ H / 2)]

example :=
  loss_sub_le_of_step (H := 1) (decay := 1) (η := 0) (x := (0 : ℝ)) (xstar := 0) (Δ := 0)
    (convexOn_const 0 convex_univ) (differentiable_const 0) one_pos
    (fun _ _ => by simp) one_pos le_rfl (by simp) (by simpa using isNormalizedStep_zero)

end Transformer.AdamWImplicitBias
