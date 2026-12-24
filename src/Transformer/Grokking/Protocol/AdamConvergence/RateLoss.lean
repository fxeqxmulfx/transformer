module

public import Transformer.Grokking.Protocol.AdamConvergence.Box
public import Transformer.Grokking.Protocol.AdamConvergence.RateRest

/-!
# The window for the second derivatives of a loss at a rest point of AdamW

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `finish_backward` and `adamw` (the trainer
that `experiments/capri_milli_v3` shares). The field of the update is the gradient of a loss, with
the gradient of some undecayed coordinates multiplied by a factor (`dampedField`). At a limit of the
run the gradient of the undecayed coordinates is zero, so near it the program's cap of the offsets'
gradient is inactive and the field is the gradient itself.

So for almost every state, at a limit of the run the second derivative of the loss along every
line `limit + t d` lies between `-∑ decay ε / (1 - decay |x|)² · d²` and
`∑ (2 - rate · decay) (1 + β₁) ε / (rate (1 - β₁) (1 - decay |x|)²) · d²` (`ae_loss_window`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology MeasureTheory

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}

/-- The derivative of the gradient in coordinates. -/
noncomputable def lossDerivative (loss : EuclideanSpace ℝ ι → ℝ) (point : ι → ℝ) :
    (ι → ℝ) →L[ℝ] ι → ℝ :=
  ((EuclideanSpace.equiv ι ℝ).toContinuousLinearMap.comp
    (fderiv ℝ (gradient loss) (WithLp.toLp 2 point))).comp
      (EuclideanSpace.equiv ι ℝ).symm.toContinuousLinearMap

lemma hasStrictFDerivAt_lossField (smooth : ContDiff ℝ 2 loss) (point : ι → ℝ) :
    HasStrictFDerivAt (lossField loss) (lossDerivative loss point) point := by
  have gradient_smooth := Landscape.SaddleAvoidance.contDiff_gradient smooth
  have inner : HasStrictFDerivAt (gradient loss)
      (fderiv ℝ (gradient loss) (WithLp.toLp 2 point)) ((EuclideanSpace.equiv ι ℝ).symm point) :=
    gradient_smooth.hasStrictFDerivAt one_ne_zero
  exact ((EuclideanSpace.equiv ι ℝ).toContinuousLinearMap.hasStrictFDerivAt.comp _ inner).comp
    point (EuclideanSpace.equiv ι ℝ).symm.toContinuousLinearMap.hasStrictFDerivAt

lemma lossDerivative_symmetric (smooth : ContDiff ℝ 2 loss) (point first second : ι → ℝ) :
    ∑ i, lossDerivative loss point first i * second i =
      ∑ i, first i * lossDerivative loss point second i := by
  have symmetric := Landscape.SaddleAvoidance.isSymmetric_fderiv_gradient smooth
    (WithLp.toLp 2 point) (WithLp.toLp 2 first) (WithLp.toLp 2 second)
  simp only [PiLp.inner_apply, RCLike.inner_apply, conj_trivial, ContinuousLinearMap.coe_coe]
    at symmetric
  simp only [mul_comm (lossDerivative loss point first _), mul_comm (first _)]
  exact symmetric

/-- The second derivative of the loss along a line is the form of the derivative of the
gradient. -/
lemma deriv_deriv_loss (smooth : ContDiff ℝ 2 loss) (point direction : ι → ℝ) :
    deriv (deriv fun time : ℝ => loss (WithLp.toLp 2 (point + time • direction))) 0 =
      ∑ i, lossDerivative loss point direction i * direction i := by
  have line (time : ℝ) : HasDerivAt (fun time : ℝ => WithLp.toLp 2 (point + time • direction))
      (WithLp.toLp 2 direction : EuclideanSpace ℝ ι) time := by
    have moved := ((hasDerivAt_id time).smul_const (WithLp.toLp 2 direction : EuclideanSpace ℝ ι)
      ).const_add (WithLp.toLp 2 point)
    rw [one_smul] at moved
    exact moved
  have first : (deriv fun time : ℝ => loss (WithLp.toLp 2 (point + time • direction))) =
      fun time =>
        ∑ i, gradient loss (WithLp.toLp 2 (point + time • direction)) i * direction i := by
    funext time
    have value := ((smooth.differentiable two_ne_zero _).hasGradientAt.hasFDerivAt.comp_hasDerivAt
      time (line time)).deriv
    refine value.trans ?_
    rw [InnerProductSpace.toDual_apply_apply, PiLp.inner_apply]
    simp [mul_comm]
  have gradient_smooth := Landscape.SaddleAvoidance.contDiff_gradient smooth
  have base : HasFDerivAt (gradient loss) (fderiv ℝ (gradient loss) (WithLp.toLp 2 point))
      (WithLp.toLp 2 (point + (0 : ℝ) • direction)) := by
    rw [zero_smul, add_zero]
    exact (gradient_smooth.differentiable one_ne_zero _).hasFDerivAt
  have moving := base.comp_hasDerivAt 0 (line 0)
  rw [first]
  refine (HasDerivAt.fun_sum fun i _ => HasDerivAt.mul_const ?_ (direction i)).deriv
  exact ((EuclideanSpace.proj i : EuclideanSpace ℝ ι →L[ℝ] ℝ).hasFDerivAt.comp_hasDerivAt 0 moving)

/-- **The window for a loss** (a necessary condition on the learning rate). Let the loss be `C²`,
and let the field of the update be its gradient with every coordinate multiplied by a positive
continuous factor, all of which are `1` near each point where the gradient of the undecayed
coordinates vanishes. For almost every state at any update, if the parameters of the continued run
converge to `limit`, the second derivative of the loss at `limit` along every direction `d` is at
least `-∑ penaltyCurvature · d²` and at most `∑ allowedCurvature · d²`. -/
theorem ae_loss_window {hyper : Hyper} (steady : SteadyHyper hyper) (smooth : ContDiff ℝ 2 loss)
    (decays : ι → Bool) {damping : EuclideanSpace ℝ ι → ι → ℝ}
    (damping_pos : ∀ point i, 0 < damping point i)
    (damping_continuous : ∀ i, Continuous fun point => damping point i)
    (settles : ∀ point, (∀ i, ¬ decays i → gradient loss point i = 0) →
      ∀ᶠ other in 𝓝 point, ∀ i, damping other i = 1) (start : ℕ) :
    ∀ᵐ triple : MomentSpace ι, (∀ i, 0 ≤ triple.2.2 i) → ∀ limit : ι → ℝ,
      Tendsto (fun count => (adamTail hyper decays (dampedField loss damping) start (stateOf triple)
        count).params) atTop (𝓝 limit) → ∀ direction : ι → ℝ,
      -∑ i, penaltyCurvature hyper.eps (coordinateDecay hyper.decay decays i) (limit i) *
          direction i ^ 2 ≤
        deriv (deriv fun time : ℝ => loss (WithLp.toLp 2 (limit + time • direction))) 0 ∧
      deriv (deriv fun time : ℝ => loss (WithLp.toLp 2 (limit + time • direction))) 0 ≤
        ∑ i, allowedCurvature hyper (coordinateDecay hyper.decay decays i) (limit i) *
          direction i ^ 2 := by
  have embed : Continuous fun point : ι → ℝ => (WithLp.toLp 2 point : EuclideanSpace ℝ ι) :=
    (EuclideanSpace.equiv ι ℝ).symm.continuous
  have continuous : Continuous (dampedField loss damping) := continuous_pi fun i =>
    ((damping_continuous i).comp embed).mul
      ((EuclideanSpace.proj i : EuclideanSpace ℝ ι →L[ℝ] ℝ).continuous.comp
        ((Landscape.SaddleAvoidance.contDiff_gradient smooth).continuous.comp embed))
  filter_upwards [ae_window_of_tendsto steady continuous decays start] with triple window nonneg
    limit tends direction
  have critical (i : ι) (free : ¬ decays i) : gradient loss (WithLp.toLp 2 limit) i = 0 := by
    have balance := decay_mul_eq_of_tendsto_tail steady continuous start nonneg tends i
    rw [coordinateDecay, ite_eq_right free, zero_mul, eq_comm, neg_eq_zero, div_eq_zero_iff]
      at balance
    exact (mul_eq_zero.1 (balance.resolve_right (steady.scale_pos _).ne')).resolve_left
      (damping_pos _ i).ne'
  have same : dampedField loss damping =ᶠ[𝓝 limit] lossField loss := by
    filter_upwards [(embed.tendsto limit).eventually (settles _ critical)] with point one
    funext i
    rw [dampedField, one i, one_mul]
    rfl
  rw [deriv_deriv_loss smooth]
  exact window nonneg limit _ ((hasStrictFDerivAt_lossField smooth limit).congr_of_eventuallyEq
    same.symm) (lossDerivative_symmetric smooth limit) tends direction

/-! The witnesses: the loss `0` on two coordinates of which one is decayed, without damping, and the
constants of the source. -/

example := hasStrictFDerivAt_lossField (loss := fun _ : EuclideanSpace ℝ (Fin 2) => (0 : ℝ))
  contDiff_const 0

example := lossDerivative_symmetric (loss := fun _ : EuclideanSpace ℝ (Fin 2) => (0 : ℝ))
  contDiff_const 0 1 0

example := deriv_deriv_loss (loss := fun _ : EuclideanSpace ℝ (Fin 2) => (0 : ℝ))
  contDiff_const 0 1

example := ae_loss_window (loss := fun _ : EuclideanSpace ℝ (Fin 2) => (0 : ℝ))
  (damping := fun _ _ => 1) steadyHyper_source contDiff_const (fun index => index = 0)
  (fun _ _ => one_pos) (fun _ => continuous_const)
  (fun _ _ => Eventually.of_forall fun _ _ => rfl) 3

end Transformer.Grokking.Protocol.AdamConvergence
