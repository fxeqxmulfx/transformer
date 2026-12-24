module

public import Transformer.TwoBases.SelfFound.DynamicsModes

/-!
# The gradient of the loss of one unit

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

* `analyticOnNhd_modeLoss`: the loss is a polynomial in the real and imaginary parts of the weights,
  so Łojasiewicz's theorem applies to it.
* `gradient_modeLoss_apply`: its gradient at the weight `zᵢ(k)` is
  `(Sⱼ Sₗ + decay) zᵢ(k) - gain · conj (zⱼ(k) zₗ(k))`, with `j` and `l` the other two roles.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset InnerProductSpace
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

variable {mode : Type*} [Fintype mode] [DecidableEq mode]

omit [DecidableEq mode] in
/-- The loss is a polynomial in the real and imaginary parts of the weights. -/
theorem analyticOnNhd_modeLoss (gain decay : ℝ) :
    AnalyticOnNhd ℝ (modeLoss (mode := mode) gain decay) Set.univ := by
  have hproj : ∀ place : Fin 3 × mode, AnalyticOnNhd ℝ
      (fun weights : RoleWeights mode => weights place) Set.univ := fun place =>
    (PiLp.proj 2 (fun _ => ℂ) place : RoleWeights mode →L[ℝ] ℂ).analyticOnNhd _
  have hsquare : ∀ role, AnalyticOnNhd ℝ
      (fun weights : RoleWeights mode => roleSquare weights role) Set.univ := fun role => by
    unfold roleSquare
    refine Finset.analyticOnNhd_fun_sum _ fun place _ => ?_
    simp only [Complex.sq_norm, Complex.normSq_apply]
    have hre := (Complex.reCLM.analyticOnNhd Set.univ).comp (hproj (role, place))
      (Set.mapsTo_univ _ _)
    have him := (Complex.imCLM.analyticOnNhd Set.univ).comp (hproj (role, place))
      (Set.mapsTo_univ _ _)
    exact (hre.mul hre).add (him.mul him)
  have hsum : AnalyticOnNhd ℝ (fun weights : RoleWeights mode =>
      (∑ place, weights (0, place) * weights (1, place) * weights (2, place)).re) Set.univ :=
    (Complex.reCLM.analyticOnNhd Set.univ).comp (Finset.analyticOnNhd_fun_sum _ fun place _ =>
      ((hproj _).mul (hproj _)).mul (hproj _)) (Set.mapsTo_univ _ _)
  exact ((analyticOnNhd_const.mul (((hsquare 0).mul (hsquare 1)).mul (hsquare 2))).sub
    (analyticOnNhd_const.mul hsum)).add
      (analyticOnNhd_const.mul (((hsquare 0).add (hsquare 1)).add (hsquare 2)))

/-- **The gradient of the loss at one weight**: the weight shrinks at the rate of its role and is
pulled to the conjugate of the product of the other two weights at the same place. -/
theorem gradient_modeLoss_apply (gain decay : ℝ) (weights : RoleWeights mode) (role : Fin 3)
    (place : mode) :
    gradient (modeLoss gain decay) weights (role, place) =
      roleRate decay weights role * weights (role, place) -
        gain * conj (weights (role + 1, place) * weights (role + 2, place)) := by
  have hf : DifferentiableAt ℝ (modeLoss gain decay) weights :=
    ((analyticOnNhd_modeLoss gain decay).contDiff (n := 1)).differentiable one_ne_zero weights
  have key : ∀ value : ℂ, (conj (gradient (modeLoss gain decay) weights (role, place)) * value).re =
      ((roleRate decay weights role * conj (weights (role, place)) -
          gain * (weights (role + 1, place) * weights (role + 2, place))) * value).re :=
      fun value => by
    have hline : HasDerivAt (fun time : ℝ =>
        weights + time • EuclideanSpace.single (role, place) value)
        (EuclideanSpace.single (role, place) value) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const
        (EuclideanSpace.single (role, place) value)).const_add weights
    have h1 := (hasGradientAt_iff_hasFDerivAt.1 hf.hasGradientAt).comp_hasDerivAt_of_eq 0 hline
      (by simp)
    have h2 := (((hasDerivAt_id (0 : ℝ)).mul_const
      ((roleRate decay weights role * conj (weights (role, place)) -
          gain * (weights (role + 1, place) * weights (role + 2, place))) * value).re).const_add
        (modeLoss gain decay weights)).add (((hasDerivAt_id (0 : ℝ)).pow 2).mul_const
          (roleRate decay weights role / 2 * ‖value‖ ^ 2))
    have h3 := h1.unique (h2.congr_of_eventuallyEq (Filter.Eventually.of_forall fun time =>
      modeLoss_add_single gain decay weights role place value time))
    rw [toDual_apply_apply, inner_single] at h3
    simpa using h3
  have h1 := key 1
  have hI := key Complex.I
  refine Complex.ext ?_ ?_
  · simpa using h1
  · simp only [Complex.mul_re, Complex.mul_im, Complex.conj_re, Complex.conj_im, Complex.sub_re,
      Complex.sub_im, Complex.I_re, Complex.I_im, Complex.ofReal_re, Complex.ofReal_im] at hI ⊢
    linarith

end Transformer.TwoBases.SelfFound
