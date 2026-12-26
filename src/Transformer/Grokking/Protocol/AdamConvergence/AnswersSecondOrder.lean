module

public import Transformer.Landscape.SaddleAvoidance.GradientDescent
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersAvoid
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersConverge

/-!
# Full-batch AdamW converges to second-order points of its penalized loss

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`; `review/flat_spectrum.md`,
items WD13 and WD17; arXiv:1710.07406 (Lee et al.), §4, for gradient descent.

For an analytic loss, both moments, `ε > 0`, positive decoupled decay, any warmup and a box of
starts inside the open box `decay · |x i| < 1`, below one bound on the learning rate:

* every run converges, to a point with `decay · x i = -g i / (|g i| + ε)`
  (`adamW_converges_uniformly`), which is a critical point of `loss + ε Σ h`;
* for almost every start the second-order form of `loss + ε Σ h` at the limit is at least
  `-margin · |d|²` along every direction `d` (`exists_rateBound_ae_curvature`); at a limit this form
  is the second derivative (`AnswersSecondDerivative`).

`adamW_converges_to_second_order` joins the two. The margin is any positive number chosen before the
rate. Nothing here says that such a point is a minimum: that is a property of the loss.

What the hypotheses mean for the programs. The bound on the rate depends on the loss, the box, the
margin, `β₁`, `β₂`, `ε`, the decay and the warmup, is not computed, and so says nothing about a
recorded rate. The null set of the starts depends on the rate. "Almost every" is for the Lebesgue
measure on all coordinates: starts of which some coordinates are fixed, such as the gains `1` and
the biases `0` of LayerNorm, are a null set, and nothing is said about them. Every coordinate is
decayed, which is so in openai/grok (`configure_optimizers` has one group of all parameters) and not
in Capri-Milli. The loss is analytic, which that of a network with ReLU, the default of openai/grok,
is not. Every update sees one loss. In openai/grok that is so for `batchsize = -1`; its default `0`
draws `min(512, half)` questions, a value in `(0, 1)` that fraction of the set and a value above `1`
so many (`calculate_batchsize`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter MeasureTheory Metric Topology

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}

/-- The gradient of an analytic loss, as a field on the coordinates, is continuously
differentiable. -/
theorem contDiff_lossField (analytic : ∀ point, AnalyticAt ℝ loss point) :
    ContDiff ℝ 1 (lossField loss) := by
  have through := (PiLp.continuousLinearEquiv 2 ℝ fun _ : ι => ℝ).contDiff (n := 1) |>.comp
    ((contDiff_gradient_of_analytic analytic).comp
      (PiLp.continuousLinearEquiv 2 ℝ fun _ : ι => ℝ).symm.contDiff)
  exact through

/-- **The derivative of the gradient field is symmetric.** -/
theorem lossField_symmetric (analytic : ∀ point, AnalyticAt ℝ loss point)
    (center first second : ι → ℝ) :
    ∑ i, fderiv ℝ (lossField loss) center first i * second i =
      ∑ i, first i * fderiv ℝ (lossField loss) center second i := by
  have twice : ContDiff ℝ 2 loss := contDiff_iff_contDiffAt.2 fun point => (analytic point).contDiffAt
  have symmetric := Landscape.SaddleAvoidance.isSymmetric_fderiv_gradient twice
    (WithLp.toLp 2 center)
  have derivative (vector : ι → ℝ) (i : ι) : fderiv ℝ (lossField loss) center vector i =
      fderiv ℝ (gradient loss) (WithLp.toLp 2 center) (WithLp.toLp 2 vector) i := by
    have inner := ((contDiff_gradient_of_analytic analytic).differentiable one_ne_zero
      (WithLp.toLp 2 center)).hasFDerivAt
    have into := (PiLp.continuousLinearEquiv 2 ℝ fun _ : ι => ℝ).symm.toContinuousLinearMap.hasFDerivAt
      (x := center)
    have out := (PiLp.continuousLinearEquiv 2 ℝ fun _ : ι => ℝ).toContinuousLinearMap.hasFDerivAt
      (x := gradient loss (WithLp.toLp 2 center))
    have total := out.comp center (inner.comp center into)
    have equal : fderiv ℝ (lossField loss) center = _ := total.fderiv
    rw [equal]
    rfl
  have key := symmetric (WithLp.toLp 2 first) (WithLp.toLp 2 second)
  simp only [PiLp.inner_apply, RCLike.inner_apply, conj_trivial] at key
  simp only [derivative]
  calc _ = ∑ i, second i * fderiv ℝ (gradient loss) (WithLp.toLp 2 center) (WithLp.toLp 2 first) i :=
        Finset.sum_congr rfl fun i _ => mul_comm _ _
    _ = ∑ i, fderiv ℝ (gradient loss) (WithLp.toLp 2 center) (WithLp.toLp 2 second) i * first i := key
    _ = _ := Finset.sum_congr rfl fun i _ => mul_comm _ _

/-- **Full-batch AdamW converges to second-order points of its penalized loss** (openai/grok,
`CustomAdamW.step`; `review/flat_spectrum.md`, items WD13 and WD17; arXiv:1710.07406, §4). The loss
is analytic, `0 ≤ β₁, β₂ < 1`, `ε > 0`, the weight decay is positive, `decay · size < 1`, and
`margin > 0`. Below one bound on the learning rate, which depends on all of these and on the warmup,
almost every start with `|x i| ≤ size` has a run that converges to a point where
`decay · x i = -g i / (|g i| + ε)` and where the second-order form of `loss + ε Σ h` is at least
`-margin · |d|²`. `adamW_converges_to_second_derivative` has the second derivative itself. -/
theorem adamW_converges_to_second_order (analytic : ∀ point, AnalyticAt ℝ loss point)
    {beta1 beta2 eps decay size margin : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (size_lt : decay * size < 1) (margin_pos : 0 < margin) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ᵐ start : ι → ℝ,
      (∀ coordinate, |start coordinate| ≤ size) →
        ∃ limit : ι → ℝ, Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩
          (fun _ => lossField loss) start step).params) atTop (𝓝 limit) ∧
          (∀ i, decay * limit i =
            -(lossField loss limit i / (|lossField loss limit i| + eps))) ∧
          ∀ direction, -margin * ∑ index, direction index ^ 2 ≤
            penalizedCurvature (lossField loss) eps decay limit direction := by
  obtain ⟨radius, radius_nonneg, -, convergeRate, convergeRate_pos, converges⟩ :=
    adamW_converges_uniformly analytic warmup beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos
      decay_pos size_lt
  obtain ⟨avoidRate, avoidRate_pos, avoids⟩ := exists_rateBound_ae_curvature
    (contDiff_lossField analytic) (lossField_symmetric analytic) beta1_nonneg beta1_lt beta2_nonneg
    beta2_lt eps_pos decay_pos.le margin_pos radius
  refine ⟨min convergeRate avoidRate, lt_min convergeRate_pos avoidRate_pos,
    fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [avoids rate rate_pos (rate_lt.trans_le (min_le_right _ _)) warmup] with start avoid
    start_le
  obtain ⟨stays, limit, tends, balance⟩ := converges rate rate_pos
    (rate_lt.trans_le (min_le_left _ _)) start start_le
  refine ⟨limit, tends, balance, avoid (fun step => ?_) limit tends⟩
  exact mem_closedBall_zero_iff.2 ((pi_norm_le_iff_of_nonneg radius_nonneg).2 (stays step))

/-- The loss `(x₀ x₁ - 1)²` with a saddle at `0`, the source's moment decays, warmup and `ε`, weight
decay `1` and the starts with `|x i| ≤ 1/2`. -/
example := adamW_converges_to_second_order analyticAt_product_loss (beta1 := 9 / 10)
  (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1) (size := 1 / 2) (margin := 1 / 100) 10
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos (by norm_num)
  (by norm_num)

example := contDiff_lossField analyticAt_product_loss

example := lossField_symmetric analyticAt_product_loss 0

end Transformer.Grokking.Protocol.AdamConvergence
