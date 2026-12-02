module

public import Transformer.Grokking.FlatSpectrum.Training.TiedSpace
public import Transformer.Grokking.FlatSpectrum.Training.JointStep

/-!
# The tied run is gradient descent on the tied loss

Source: `review/flat_spectrum.md`, *From the joint code to Capri Micro*, stage 1.
The tied loss is the joint loss of the tied model (`tiedLoss`). Written out, it is
`L_code(code vᴴ + U Vᴴ) + λ/2 (‖U‖² + ‖V‖² + ‖code‖² + ‖v‖²) + μ/2 ‖code‖²`
(`tiedLoss_eq`): the code pays the factor penalty as a column of `[code U]` and the code
penalty as the readout. It is real-analytic (`analyticAt_tiedLoss`) and its sublevel sets are
compact for `λ, μ > 0` (`isCompact_setOf_tiedLoss_le`), because the tied embedding does not
shrink norms.

Along a line, the tied loss is the joint loss along the embedded line. So its derivative is
the inner product of the joint gradient with the embedded direction. Splitting off the first
columns gives the gradient (`hasGradientAt_tiedLoss`): `(G V + λ U, Gᴴ U + λ V)` on the free
factors, `G v + g + (λ + μ) code` on the code and `Gᴴ code + λ v` on its partner, with
`G = |S|⁻¹ ceGrad` and `g` the answer-code gradient at `code vᴴ + U Vᴴ`. The code collects
both of its uses, as the source requires. These are the directions of `tiedCodeStep`, so
the tied run is a gradient-descent orbit (`tiedCodeRun_eq_iterate`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix Filter Topology
open Transformer.Landscape.SaddleAvoidance (gradientStep)

variable {C k : Type*} [Fintype C] [Fintype k] [DecidableEq C]

/-- The loss of the tied model: the joint loss of its embedding. -/
noncomputable def tiedLoss (observed : Finset (C × C)) (label : C × C → C) (lam mu : ℝ)
    (x : JointSpace C C k (C ⊕ C)) : ℝ :=
  jointLoss observed label lam mu (tiedEmbed x)

/-- The tied loss written out, as in the source. -/
theorem tiedLoss_eq (observed : Finset (C × C)) (label : C × C → C) (lam mu : ℝ)
    (x : JointSpace C C k (C ⊕ C)) :
    tiedLoss observed label lam mu x = codedCrossEntropy observed label (tiedState x).2.1
        (tiedCodeOffset (tiedState x).2.1 (tiedState x).2.2 +
          (tiedState x).1.1 * (tiedState x).1.2ᴴ) +
      lam * ((frobeniusSq (tiedState x).1.1 + frobeniusSq (tiedState x).1.2 +
        ∑ q, ‖(tiedState x).2.1 q‖ ^ 2 + ∑ q, ‖(tiedState x).2.2 q‖ ^ 2) / 2) +
      mu * ((∑ q, ‖(tiedState x).2.1 q‖ ^ 2) / 2) := by
  rw [tiedLoss, jointLoss, jointParts_tiedEmbed, decayedLoss, fromCols_mul_conjTranspose_fromCols,
    frobeniusSq_fromCols_replicateCol, frobeniusSq_fromCols_replicateCol]
  ring

theorem analyticAt_tiedLoss (observed : Finset (C × C)) (label : C × C → C) (lam mu : ℝ)
    (x : JointSpace C C k (C ⊕ C)) : AnalyticAt ℝ (tiedLoss observed label lam mu) x :=
  (analyticAt_jointLoss observed label lam mu (tiedEmbed x)).comp
    ((LinearMap.toContinuousLinearMap (tiedEmbed (C := C) (k := k))).analyticAt x)

lemma continuous_tiedLoss (observed : Finset (C × C)) (label : C × C → C) (lam mu : ℝ) :
    Continuous (tiedLoss (k := k) observed label lam mu) :=
  continuous_iff_continuousAt.2 fun x => (analyticAt_tiedLoss observed label lam mu x).continuousAt

/-- **The sublevel sets of the tied loss are compact** for `λ, μ > 0`. -/
theorem isCompact_setOf_tiedLoss_le (observed : Finset (C × C)) (label : C × C → C)
    {lam mu : ℝ} (hlam : 0 < lam) (hmu : 0 < mu) (c : ℝ) :
    IsCompact {x : JointSpace C C k (C ⊕ C) | tiedLoss observed label lam mu x ≤ c} := by
  obtain ⟨R, hR⟩ := (isCompact_setOf_jointLoss_le (k := Unit ⊕ k) observed label hlam hmu
    c).isBounded.subset_closedBall 0
  refine (isCompact_closedBall (0 : JointSpace C C k (C ⊕ C)) R).of_isClosed_subset
    (isClosed_le (continuous_tiedLoss observed label lam mu) continuous_const) fun x hx => ?_
  have h := hR hx
  rw [Metric.mem_closedBall, dist_zero_right] at h ⊢
  exact (norm_le_norm_tiedEmbed x).trans h

/-- The directions that `tiedCodeStep` subtracts, `η` times. -/
noncomputable def tiedDirection (observed : Finset (C × C)) (label : C × C → C) (lam mu : ℝ)
    (s : TiedCodeState C k) : TiedCodeState C k :=
  let product := tiedCodeOffset s.2.1 s.2.2 + s.1.1 * s.1.2ᴴ
  let G := (observed.card : ℝ)⁻¹ • ceGrad (fun cell : observed => codedProbe s.2.1 cell.val)
    (fun cell => label cell.val) product
  ((G * s.1.2 + lam • s.1.1, Gᴴ * s.1.1 + lam • s.1.2),
    G *ᵥ s.2.2 + answerCodeGradient observed label s.2.1 product + (lam + mu) • s.2.1,
    Gᴴ *ᵥ s.2.1 + lam • s.2.2)

omit [Fintype k] in
lemma tiedCodeStep_eq [Fintype k] (observed : Finset (C × C)) (label : C × C → C)
    (lam mu η : ℝ) (s : TiedCodeState C k) :
    tiedCodeStep observed label lam mu η s =
      ((s.1.1 - η • (tiedDirection observed label lam mu s).1.1,
        s.1.2 - η • (tiedDirection observed label lam mu s).1.2),
          s.2.1 - η • (tiedDirection observed label lam mu s).2.1,
            s.2.2 - η • (tiedDirection observed label lam mu s).2.2) := by
  obtain ⟨⟨U, V⟩, c, v⟩ := s
  rfl

omit [Fintype C] [DecidableEq C] in
lemma pairing_fromCols {k₁ k₂ : Type*} [Fintype C] [Fintype k₁] [Fintype k₂]
    (P P' : Matrix C k₁ ℂ) (Q Q' : Matrix C k₂ ℂ) :
    pairing (fromCols P Q) (fromCols P' Q') = pairing P P' + pairing Q Q' := by
  simp [pairing, Matrix.trace, Matrix.mul_apply, Fintype.sum_sum_type]

omit [Fintype C] [Fintype k] [DecidableEq C] in
lemma fromCols_add_smul_fromCols {k₁ k₂ : Type*} (a : ℝ) (P P' : Matrix C k₁ ℂ)
    (Q Q' : Matrix C k₂ ℂ) :
    fromCols P Q + a • fromCols P' Q' = fromCols (P + a • P') (Q + a • Q') := by
  ext i (j | j) <;> simp

omit [DecidableEq C] in
lemma re_dotProduct_star (w h : C → ℂ) :
    (star w ⬝ᵥ h).re = ∑ q, (star (w q) * h q).re := by
  simp only [dotProduct, Pi.star_apply, Complex.re_sum]

/-- **The tied loss along a line** has derivative `⟨∇, h⟩` at the start, with `∇` the list of
`tiedDirection`. -/
theorem hasDerivAt_tiedLoss_line (observed : Finset (C × C)) (label : C × C → C)
    (lam mu : ℝ) (x h : JointSpace C C k (C ⊕ C)) :
    HasDerivAt (fun t : ℝ => tiedLoss observed label lam mu (x + t • h))
      (inner ℝ (tiedFlatten (tiedDirection observed label lam mu (tiedState x))) h) 0 := by
  have hfun : (fun t : ℝ => tiedLoss observed label lam mu (x + t • h)) = fun t : ℝ =>
      jointLoss observed label lam mu (tiedEmbed x + t • tiedEmbed h) := by
    funext t
    rw [tiedLoss, map_add, map_smul]
  rw [hfun]
  refine (hasDerivAt_jointLoss_line observed label lam mu (tiedEmbed x) (tiedEmbed h)).congr_deriv
    ?_
  rw [real_inner_eq_jointParts, real_inner_eq_tiedState, jointParts_flatten, tiedState_flatten,
    jointParts_tiedEmbed, jointParts_tiedEmbed]
  generalize tiedState x = s
  generalize tiedState h = d
  obtain ⟨⟨U, V⟩, c, v⟩ := s
  obtain ⟨⟨A, B⟩, e, f⟩ := d
  dsimp only [jointDirection, tiedDirection]
  rw [fromCols_mul_conjTranspose_fromCols]
  set G := (observed.card : ℝ)⁻¹ • ceGrad (fun cell : observed => codedProbe c cell.val)
    (fun cell => label cell.val) (tiedCodeOffset c v + U * Vᴴ)
  rw [Matrix.mul_fromCols, Matrix.mul_fromCols, ← replicateCol_mulVec, ← replicateCol_mulVec,
    fromCols_add_smul_fromCols, fromCols_add_smul_fromCols, ← replicateCol_smul,
    ← replicateCol_smul, ← replicateCol_add, ← replicateCol_add, pairing_fromCols,
    pairing_fromCols, pairing_replicateCol, pairing_replicateCol, re_dotProduct_star,
    re_dotProduct_star]
  simp only [Pi.add_apply, Pi.smul_apply, star_add, star_smul, star_trivial, add_mul,
    smul_mul_assoc, Complex.add_re, Complex.smul_re, smul_eq_mul, add_smul,
    Finset.sum_add_distrib]
  ring

/-- **The gradient of the tied loss** is the list of `tiedDirection`. -/
theorem hasGradientAt_tiedLoss (observed : Finset (C × C)) (label : C × C → C) (lam mu : ℝ)
    (x : JointSpace C C k (C ⊕ C)) :
    HasGradientAt (tiedLoss observed label lam mu)
      (tiedFlatten (tiedDirection observed label lam mu (tiedState x))) x := by
  have hd := (analyticAt_tiedLoss observed label lam mu x).differentiableAt
  rw [hasGradientAt_iff_hasFDerivAt]
  have key : fderiv ℝ (tiedLoss observed label lam mu) x = InnerProductSpace.toDual ℝ _
      (tiedFlatten (tiedDirection observed label lam mu (tiedState x))) := by
    ext h
    have h0 : HasDerivAt (fun t : ℝ => x + t • h) h 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const h).const_add x
    have hline := hd.hasFDerivAt.comp_hasDerivAt_of_eq (0 : ℝ) h0 (by simp)
    rw [hline.unique (hasDerivAt_tiedLoss_line observed label lam mu x h),
      InnerProductSpace.toDual_apply_apply]
  exact key ▸ hd.hasFDerivAt

/-- **A gradient step on the tied space is a tied step.** -/
theorem tiedState_gradientStep (observed : Finset (C × C)) (label : C × C → C)
    (lam mu η : ℝ) (x : JointSpace C C k (C ⊕ C)) :
    tiedState (gradientStep (tiedLoss observed label lam mu) η x) =
      tiedCodeStep observed label lam mu η (tiedState x) := by
  rw [gradientStep, (hasGradientAt_tiedLoss observed label lam mu x).gradient, tiedState_sub,
    tiedState_smul, tiedState_flatten, tiedCodeStep_eq]

/-- **The tied run is the gradient-descent orbit of its start.** -/
theorem tiedCodeRun_eq_iterate (observed : Finset (C × C)) (label : C × C → C)
    (lam mu η : ℝ) (start : TiedCodeState C k) (t : ℕ) :
    tiedCodeRun observed label lam mu η start t =
      tiedState ((gradientStep (tiedLoss observed label lam mu) η)^[t] (tiedFlatten start)) := by
  induction t with
  | zero => simp [tiedCodeRun, tiedState_flatten]
  | succ t ih =>
    simp only [tiedCodeRun] at ih ⊢
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih, tiedState_gradientStep]

end Transformer.Grokking.FlatSpectrum.Training
