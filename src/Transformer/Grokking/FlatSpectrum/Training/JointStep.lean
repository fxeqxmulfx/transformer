module

public import Transformer.Grokking.FlatSpectrum.Training.JointGradient

/-!
# The joint run is gradient descent on the joint loss

Source: `review/flat_spectrum.md`, *Joint full-gradient training of an answer code*.
`jointCodeStep` subtracts `η` times the directions of `jointDirection`: `(G V + λ U, Gᴴ U + λ V)`
on the factors, with `G = |S|⁻¹ ceGrad` at `U Vᴴ`, and `answerCodeGradient + μ code` on the code.
Their list is the gradient of `jointLoss` (`hasGradientAt_jointLoss`), from its derivative
along every line of the joint space. So a gradient step on the joint space reads off as the
joint step (`jointParts_gradientStep`), and the joint run is the gradient-descent orbit of the
start (`jointCodeRun_eq_iterate`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix Filter Topology
open Transformer.Landscape.SaddleAvoidance (gradientStep)

variable {m n k C : Type*} [Fintype m] [Fintype n] [Fintype k] [Fintype C]
  [DecidableEq m] [DecidableEq n] [DecidableEq C]

/-- The directions that `jointCodeStep` subtracts, `η` times. -/
noncomputable def jointDirection (observed : Finset (m × n)) (label : m × n → C) (lam mu : ℝ)
    (s : (Matrix m k ℂ × Matrix n k ℂ) × (C → ℂ)) : (Matrix m k ℂ × Matrix n k ℂ) × (C → ℂ) :=
  let G := (observed.card : ℝ)⁻¹ • ceGrad (fun cell : observed => codedProbe s.2 cell.val)
    (fun cell => label cell.val) (s.1.1 * s.1.2ᴴ)
  ((G * s.1.2 + lam • s.1.1, Gᴴ * s.1.1 + lam • s.1.2),
    fun q => answerCodeGradient observed label s.2 (s.1.1 * s.1.2ᴴ) q + mu • s.2 q)

lemma jointCodeStep_eq (observed : Finset (m × n)) (label : m × n → C) (lam mu η : ℝ)
    (s : (Matrix m k ℂ × Matrix n k ℂ) × (C → ℂ)) :
    jointCodeStep observed label lam mu η s =
      ((s.1.1 - η • (jointDirection observed label lam mu s).1.1,
        s.1.2 - η • (jointDirection observed label lam mu s).1.2),
          s.2 - η • (jointDirection observed label lam mu s).2) := by
  obtain ⟨⟨U, V⟩, code⟩ := s
  rfl

/-- **The joint loss along a line** has derivative `⟨∇, h⟩` at the start, with `∇` the list of
`jointDirection`. -/
theorem hasDerivAt_jointLoss_line (observed : Finset (m × n)) (label : m × n → C)
    (lam mu : ℝ) (x h : JointSpace m n k C) :
    HasDerivAt (fun t : ℝ => jointLoss observed label lam mu (x + t • h))
      (inner ℝ (jointFlatten (jointDirection observed label lam mu (jointParts x))) h) 0 := by
  rw [real_inner_eq_jointParts, jointParts_flatten]
  have hfun : (fun t : ℝ => jointLoss observed label lam mu (x + t • h)) = fun t : ℝ =>
      codedCrossEntropy observed label ((jointParts x).2 + t • (jointParts h).2)
          (((jointParts x).1.1 + t • (jointParts h).1.1) *
            ((jointParts x).1.2 + t • (jointParts h).1.2)ᴴ) +
        lam * ((frobeniusSq ((jointParts x).1.1 + t • (jointParts h).1.1) +
          frobeniusSq ((jointParts x).1.2 + t • (jointParts h).1.2)) / 2) +
        mu * ((∑ q, ‖(jointParts x).2 q + t • (jointParts h).2 q‖ ^ 2) / 2) := by
    funext t
    simp only [jointLoss, decayedLoss, jointParts_add, jointParts_smul, Pi.add_apply,
      Pi.smul_apply]
  rw [hfun]
  generalize jointParts x = s
  generalize jointParts h = d
  obtain ⟨⟨U, V⟩, c⟩ := s
  obtain ⟨⟨A, B⟩, e⟩ := d
  dsimp only [jointDirection]
  have h2 : Continuous fun X : Matrix m k ℂ => (2 : ℝ) • X := continuous_id.fun_const_smul 2
  have h2' : Continuous fun X : Matrix n k ℂ => (2 : ℝ) • X := continuous_id.fun_const_smul 2
  have hU := hasDerivAt_comp_add_smul frobeniusSq_first_order h2 U (H := fun _ => A)
    continuous_const
  have hV := hasDerivAt_comp_add_smul frobeniusSq_first_order h2' V (H := fun _ => B)
    continuous_const
  have hq (q : C) (_ : q ∈ Finset.univ) : HasDerivAt (fun t : ℝ => ‖c q + t • e q‖ ^ 2)
      (2 * (star (c q) * e q).re) 0 := by
    have h0 : HasDerivAt (fun t : ℝ => c q + t • e q) (e q) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (e q)).const_add (c q)
    refine h0.norm_sq.congr_deriv ?_
    simp only [zero_smul, add_zero, Complex.inner, mul_comm (e q)]
    rfl
  convert ((hasDerivAt_codedCrossEntropy_line observed label c e U A V B).fun_add
    (((hU.fun_add hV).div_const 2).const_mul lam)).fun_add
    (((HasDerivAt.fun_sum hq).div_const 2).const_mul mu) using 1
  set G := (observed.card : ℝ)⁻¹ • ceGrad (fun cell : observed => codedProbe c cell.val)
    (fun cell => label cell.val) (U * Vᴴ)
  have e1 : pairing (G * V) A = pairing G (A * Vᴴ) := pairing_mul_right _ _ _
  have e2 : pairing (Gᴴ * U) B = pairing G (U * Bᴴ) := by
    rw [pairing_mul_left, conjTranspose_conjTranspose, pairing_comm G, pairing_mul_right,
      conjTranspose_conjTranspose]
  simp only [pairing_add_left, pairing_add_right, pairing_smul_left, e1, e2, star_add, star_smul,
    star_trivial, add_mul, smul_mul_assoc, Complex.add_re, Complex.smul_re, smul_eq_mul,
    Finset.sum_add_distrib, ← Finset.mul_sum]
  ring

/-- **The gradient of the joint loss** is the list of `jointDirection`. -/
theorem hasGradientAt_jointLoss (observed : Finset (m × n)) (label : m × n → C) (lam mu : ℝ)
    (x : JointSpace m n k C) :
    HasGradientAt (jointLoss observed label lam mu)
      (jointFlatten (jointDirection observed label lam mu (jointParts x))) x := by
  have hd := (analyticAt_jointLoss observed label lam mu x).differentiableAt
  rw [hasGradientAt_iff_hasFDerivAt]
  have key : fderiv ℝ (jointLoss observed label lam mu) x = InnerProductSpace.toDual ℝ _
      (jointFlatten (jointDirection observed label lam mu (jointParts x))) := by
    ext h
    have h0 : HasDerivAt (fun t : ℝ => x + t • h) h 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const h).const_add x
    have hline := hd.hasFDerivAt.comp_hasDerivAt_of_eq (0 : ℝ) h0 (by simp)
    rw [hline.unique (hasDerivAt_jointLoss_line observed label lam mu x h),
      InnerProductSpace.toDual_apply_apply]
  exact key ▸ hd.hasFDerivAt

/-- **A gradient step on the joint space is a joint step.** -/
theorem jointParts_gradientStep (observed : Finset (m × n)) (label : m × n → C)
    (lam mu η : ℝ) (x : JointSpace m n k C) :
    jointParts (gradientStep (jointLoss observed label lam mu) η x) =
      jointCodeStep observed label lam mu η (jointParts x) := by
  rw [gradientStep, (hasGradientAt_jointLoss observed label lam mu x).gradient, jointParts_sub,
    jointParts_smul, jointParts_flatten, jointCodeStep_eq]

/-- **The joint run is the gradient-descent orbit of its start.** -/
theorem jointCodeRun_eq_iterate (observed : Finset (m × n)) (label : m × n → C)
    (lam mu η : ℝ) (U₀ : Matrix m k ℂ) (V₀ : Matrix n k ℂ) (code₀ : C → ℂ) (t : ℕ) :
    jointCodeRun observed label lam mu η U₀ V₀ code₀ t =
      jointParts ((gradientStep (jointLoss observed label lam mu) η)^[t]
        (jointFlatten ((U₀, V₀), code₀))) := by
  induction t with
  | zero => simp [jointCodeRun, jointParts_flatten]
  | succ t ih =>
    simp only [jointCodeRun] at ih ⊢
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih, jointParts_gradientStep]

end Transformer.Grokking.FlatSpectrum.Training
