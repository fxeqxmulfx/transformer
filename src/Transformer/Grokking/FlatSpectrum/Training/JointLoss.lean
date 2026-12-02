module

public import Transformer.Grokking.FlatSpectrum.Training.JointSpace
public import Transformer.Grokking.FlatSpectrum.Training.OffsetCode

/-!
# The joint loss of the factors and the answer code

Source: `review/flat_spectrum.md`, *Joint full-gradient training of an answer code*.
The joint step of `jointCodeStep` descends one function of the factors and the code together:
the coded cross-entropy of `U Vᴴ` plus the penalties `λ/2 (‖U‖² + ‖V‖²)` and
`μ/2 Σ_q |code q|²` (`jointLoss`). On the joint space it is real-analytic
(`analyticAt_jointLoss`), and for `λ, μ > 0` its sublevel sets are compact
(`isCompact_setOf_jointLoss_le`), since the cross-entropy is nonnegative.

The coded cross-entropy is the offset loss of `OffsetCode` with offset zero
(`codedCrossEntropy_eq_offsetLoss`), and its field `|S|⁻¹ ceGrad` is `offsetGradient`
(`ceGrad_eq_offsetGradient`). So the first-order inequality, the joint continuity in the code
and the product, and the bound by the code modulus carry over.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix Set
open Landscape.Neural (crossEntropy crossEntropy_nonneg analyticAt_crossEntropy)
open Geometry (probability)

variable {m n k C : Type*} [Fintype m] [Fintype n] [Fintype k] [Fintype C]
  [DecidableEq m] [DecidableEq n] [DecidableEq C]

omit [Fintype C] [DecidableEq C] in
/-- With offset zero the offset scores are the coded reads of the product. -/
lemma offsetLogits_zero (code : C → ℂ) (X : Matrix m n ℂ) (cell : m × n) :
    offsetLogits code 0 X cell = fun q => pairing (codedProbe code cell q) X := by
  funext q
  rw [pairing_codedProbe, offsetLogits, Pi.zero_apply, Pi.zero_apply, zero_add]

omit [DecidableEq C] in
/-- The coded cross-entropy is the offset loss with offset zero. -/
lemma codedCrossEntropy_eq_offsetLoss (observed : Finset (m × n)) (label : m × n → C)
    (code : C → ℂ) (X : Matrix m n ℂ) :
    codedCrossEntropy observed label code X = offsetLoss observed label code 0 X := by
  rw [codedCrossEntropy, ceLoss, offsetLoss, ← Finset.sum_coe_sort observed]
  simp only [offsetLogits_zero]

/-- The field of the coded cross-entropy is `offsetGradient` with offset zero. -/
lemma ceGrad_eq_offsetGradient (observed : Finset (m × n)) (label : m × n → C)
    (code : C → ℂ) (X : Matrix m n ℂ) :
    (observed.card : ℝ)⁻¹ • ceGrad (fun cell : observed => codedProbe code cell.val)
      (fun cell => label cell.val) X = offsetGradient observed label code 0 X := by
  rw [ceGrad, offsetGradient, ← Finset.sum_coe_sort observed]
  simp only [offsetLogits_zero, sub_smul, Finset.sum_sub_distrib, ite_smul, one_smul,
    zero_smul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

omit [DecidableEq C] in
lemma codedCrossEntropy_nonneg (observed : Finset (m × n)) (label : m × n → C)
    (code : C → ℂ) (X : Matrix m n ℂ) : 0 ≤ codedCrossEntropy observed label code X := by
  rw [codedCrossEntropy_eq_offsetLoss, offsetLoss]
  exact div_nonneg (Finset.sum_nonneg fun _ _ => crossEntropy_nonneg _ _) (Nat.cast_nonneg _)

/-- The coded cross-entropy satisfies the first-order inequality in the product, with the
field `|S|⁻¹ ceGrad` of `jointCodeStep`. -/
theorem codedCrossEntropy_first_order (observed : Finset (m × n)) (label : m × n → C)
    (code : C → ℂ) (X Y : Matrix m n ℂ) :
    codedCrossEntropy observed label code X + pairing ((observed.card : ℝ)⁻¹ •
        ceGrad (fun cell : observed => codedProbe code cell.val) (fun cell => label cell.val) X)
        (Y - X) ≤ codedCrossEntropy observed label code Y := by
  simpa only [codedCrossEntropy_eq_offsetLoss, ceGrad_eq_offsetGradient] using
    offsetLoss_first_order observed label code 0 X Y

/-- The penalized loss of the factors and the answer code:
`L_code(U Vᴴ) + λ/2 (‖U‖² + ‖V‖²) + μ/2 Σ_q |code q|²`. -/
noncomputable def jointLoss (observed : Finset (m × n)) (label : m × n → C) (lam mu : ℝ)
    (x : JointSpace m n k C) : ℝ :=
  decayedLoss (codedCrossEntropy observed label (jointParts x).2) lam (jointParts x).1.1
    (jointParts x).1.2 + mu * ((∑ q, ‖(jointParts x).2 q‖ ^ 2) / 2)

omit [DecidableEq m] [DecidableEq n] [DecidableEq C] in
/-- The coded read `Re(conj(code q) (U Vᴴ)_{ab})` is real-analytic on the joint space. -/
lemma analyticAt_jointRead (cell : m × n) (q : C) (x₀ : JointSpace m n k C) :
    AnalyticAt ℝ (fun x : JointSpace m n k C => (star ((jointParts x).2 q) *
      ((jointParts x).1.1 * (jointParts x).1.2ᴴ) cell.1 cell.2).re) x₀ := by
  have hc (ij : ((m ⊕ n) × k) ⊕ C) : AnalyticAt ℝ (fun x : JointSpace m n k C => x ij) x₀ :=
    ((EuclideanSpace.proj ij).restrictScalars ℝ).analyticAt x₀
  have hs (ij : ((m ⊕ n) × k) ⊕ C) :
      AnalyticAt ℝ (fun x : JointSpace m n k C => star (x ij)) x₀ :=
    (Complex.conjCLE.toContinuousLinearMap.analyticAt _).comp (hc ij)
  simp only [jointParts, jointFactorVec, factors, Matrix.mul_apply, conjTranspose_apply, of_apply,
    PiLp.toLp_apply]
  exact (Complex.reCLM.analyticAt _).comp ((hs (Sum.inr q)).fun_mul
    (Finset.analyticAt_fun_sum _ fun l _ => (hc _).fun_mul (hs _)))

omit [DecidableEq C] in
/-- **The joint loss is real-analytic.** -/
theorem analyticAt_jointLoss (observed : Finset (m × n)) (label : m × n → C) (lam mu : ℝ)
    (x₀ : JointSpace m n k C) : AnalyticAt ℝ (jointLoss observed label lam mu) x₀ := by
  have hc (ij : ((m ⊕ n) × k) ⊕ C) : AnalyticAt ℝ (fun x : JointSpace m n k C => x ij) x₀ :=
    ((EuclideanSpace.proj ij).restrictScalars ℝ).analyticAt x₀
  have hce : AnalyticAt ℝ (fun x : JointSpace m n k C => codedCrossEntropy observed label
      (jointParts x).2 ((jointParts x).1.1 * (jointParts x).1.2ᴴ)) x₀ := by
    simp only [codedCrossEntropy_eq_offsetLoss, offsetLoss]
    refine AnalyticAt.div_const (Finset.analyticAt_fun_sum _ fun cell _ =>
      analyticAt_crossEntropy (fun q => ?_) _)
    simp only [offsetLogits, Pi.zero_apply, zero_add]
    exact analyticAt_jointRead cell q x₀
  unfold jointLoss decayedLoss frobeniusSq
  simp only [jointParts, jointFactorVec, factors, of_apply, PiLp.toLp_apply] at hce ⊢
  exact (hce.fun_add (analyticAt_const.fun_mul (AnalyticAt.div_const (AnalyticAt.fun_add
    (Finset.analyticAt_fun_sum _ fun i _ => Finset.analyticAt_fun_sum _ fun j _ =>
      analyticAt_norm_sq (hc (Sum.inl (Sum.inl i, j))))
    (Finset.analyticAt_fun_sum _ fun i _ => Finset.analyticAt_fun_sum _ fun j _ =>
      analyticAt_norm_sq (hc (Sum.inl (Sum.inr i, j)))))))).fun_add
    (analyticAt_const.fun_mul (AnalyticAt.div_const (Finset.analyticAt_fun_sum _ fun q _ =>
      analyticAt_norm_sq (hc (Sum.inr q)))))

omit [DecidableEq C] in
lemma continuous_jointLoss (observed : Finset (m × n)) (label : m × n → C) (lam mu : ℝ) :
    Continuous (jointLoss (k := k) observed label lam mu) :=
  continuous_iff_continuousAt.2 fun x => (analyticAt_jointLoss observed label lam mu x).continuousAt

omit [DecidableEq C] in
/-- **The sublevel sets of the joint loss are compact** for `λ, μ > 0`: the cross-entropy is
nonnegative, so `F x ≤ c` bounds `min(λ, μ) ‖x‖² / 2` by `c`. -/
theorem isCompact_setOf_jointLoss_le (observed : Finset (m × n)) (label : m × n → C)
    {lam mu : ℝ} (hlam : 0 < lam) (hmu : 0 < mu) (c : ℝ) :
    IsCompact {x : JointSpace m n k C | jointLoss observed label lam mu x ≤ c} := by
  set r := min lam mu
  have hr : 0 < r := lt_min hlam hmu
  refine (isCompact_closedBall (0 : JointSpace m n k C) √(2 * c / r)).of_isClosed_subset
    (isClosed_le (continuous_jointLoss observed label lam mu) continuous_const) fun x hx => ?_
  have hx' : jointLoss observed label lam mu x ≤ c := hx
  rw [Metric.mem_closedBall, dist_zero_right]
  refine Real.le_sqrt_of_sq_le ?_
  rw [le_div_iff₀ hr]
  have h0 := codedCrossEntropy_nonneg observed label (jointParts x).2
    ((jointParts x).1.1 * (jointParts x).1.2ᴴ)
  have hU := frobeniusSq_nonneg (jointParts x).1.1
  have hV := frobeniusSq_nonneg (jointParts x).1.2
  have hq : 0 ≤ ∑ q, ‖(jointParts x).2 q‖ ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have h1 : r ≤ lam := min_le_left _ _
  have h2 : r ≤ mu := min_le_right _ _
  rw [jointLoss, decayedLoss] at hx'
  rw [norm_sq_eq_jointParts]
  nlinarith

end Transformer.Grokking.FlatSpectrum.Training
