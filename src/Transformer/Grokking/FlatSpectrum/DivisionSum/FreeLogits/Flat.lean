module

public import Transformer.CapriMilli.Wide.JointMomentBasin
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersCurvature
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSecondOrder

/-!
# Where the loss is flat to the second order, the zero weights keep the runs that start near them

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`; `review/flat_spectrum.md`,
items WD13 and WD17, for the second-order form. The statements are not there; the basin is that of
`exists_moment_basin`, for a network of another kind.

Let a loss be a number and `o(|θ|²)` near `θ = 0`. Then

* the zero weights satisfy the identity of a limit of AdamW, and the second-order form there is
  `ε decay |d|²`, positive in every direction (`second_order_of_flat`);
* for all `0 ≤ β₁ < 1`, `0 ≤ β₂ ≤ 1`, every warmup and all `ε, decay > 0` there is a ball of starts
  from which AdamW converges to `0`, at every rate up to `1 / decay` (`exists_ball_run_to_zero`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

open Asymptotics Filter Topology
open Transformer.CapriMilli.Wide
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ} {level : ℝ}

/-- **The zero weights are a strict second-order point** of the penalized loss, if the loss is flat
to the second order there. -/
theorem second_order_of_flat (analytic : ∀ point, AnalyticAt ℝ loss point)
    (flat : (fun point => loss point - level) =o[𝓝 0] fun point => ‖point‖ ^ 2) {eps decay : ℝ}
    (eps_pos : 0 < eps) :
    (∀ place, decay * (0 : ι → ℝ) place =
      -(lossField loss 0 place / (|lossField loss 0 place| + eps))) ∧
    ∀ direction, penalizedCurvature (lossField loss) eps decay 0 direction =
      eps * decay * ∑ place, direction place ^ 2 := by
  have smooth : ContDiff ℝ 2 loss := contDiff_iff_contDiffAt.2 fun point => (analytic point).contDiffAt
  obtain ⟨slope, bend⟩ := hessian_eq_zero_of_isLittleO (point := (0 : EuclideanSpace ℝ ι)) smooth
    (by simpa using flat)
  have field (place : ι) : lossField loss 0 place = 0 := by
    rw [lossField, WithLp.toLp_zero, slope]
    rfl
  have derivative (direction : ι → ℝ) (place : ι) :
      fderiv ℝ (lossField loss) 0 direction place = 0 := by
    have inner := ((contDiff_gradient_of_analytic analytic).differentiable one_ne_zero
      (WithLp.toLp 2 (0 : ι → ℝ))).hasFDerivAt
    have into := (PiLp.continuousLinearEquiv 2 ℝ fun _ : ι => ℝ).symm.toContinuousLinearMap.hasFDerivAt
      (x := (0 : ι → ℝ))
    have out := (PiLp.continuousLinearEquiv 2 ℝ fun _ : ι => ℝ).toContinuousLinearMap.hasFDerivAt
      (x := gradient loss (WithLp.toLp 2 (0 : ι → ℝ)))
    have total := out.comp (0 : ι → ℝ) (inner.comp (0 : ι → ℝ) into)
    have equal : fderiv ℝ (lossField loss) 0 = _ := total.fderiv
    rw [equal]
    change fderiv ℝ (gradient loss) (WithLp.toLp 2 (0 : ι → ℝ)) (WithLp.toLp 2 direction) place = 0
    rw [WithLp.toLp_zero, bend]
    rfl
  refine ⟨fun place => by simp [field], fun direction => ?_⟩
  simp only [penalizedCurvature, field, derivative, zero_mul, Finset.sum_const_zero, zero_add,
    abs_zero]
  rw [← Finset.mul_sum, ← mul_assoc]
  field_simp

omit [Fintype ι] in
/-- A run of openai/grok's AdamW in the form of `exists_moment_basin`. -/
lemma momentRun_adamRun (hyper : Hyper) (field : (ι → ℝ) → ι → ℝ) (start : ι → ℝ) :
    MomentRun (fun _ => true) hyper.beta1 hyper.beta2 hyper.eps hyper.decay field
      (fun step => hyper.rateAt (step + 1)) (adamRun hyper (fun _ => field) start) where
  first_zero := rfl
  first_succ _ _ := rfl
  params_succ step place := by
    simp only [momentQuotient, coordinateDecay, adamRun, adamStep, ite_true]
    ring

/-- **A ball of starts from which AdamW converges to the zero weights.** The ball depends on the loss,
on `ε`, the decay, `β₁` and the warmup, and not on the rate. -/
theorem exists_ball_run_to_zero (smooth : ContDiff ℝ 2 loss)
    (flat : (fun point => loss point - level) =o[𝓝 0] fun point => ‖point‖ ^ 2)
    {beta1 beta2 eps decay : ℝ} (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (warmup : ℕ) :
    ∃ radius > 0, ∀ rate, 0 < rate → rate * decay ≤ 1 → ∀ start : ι → ℝ,
      (WithLp.toLp 2 start : EuclideanSpace ℝ ι) ∈ Metric.ball 0 radius →
        Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩
          (fun _ => lossField loss) start step).params) atTop (𝓝 0) := by
  have zero (point : EuclideanSpace ℝ ι) (none : decayedPart (fun _ => true) point = 0) :
      point = 0 := by
    ext place
    exact (decayedPart_eq_zero_iff point).1 none place rfl
  obtain ⟨slope, bend⟩ := hessian_eq_zero_of_isLittleO (point := (0 : EuclideanSpace ℝ ι)) smooth
    (by simpa using flat)
  have same (point : EuclideanSpace ℝ ι) :
      (WithLp.toLp 2 (lossField loss (WithLp.ofLp point)) : EuclideanSpace ℝ ι) =
        gradient loss point := by
    ext place
    rfl
  obtain ⟨radius, radius_pos, basin⟩ := exists_moment_basin (beta2 := beta2) (room := 1)
    (decayed := fun _ : ι => true) smooth (fun point none => by rw [zero point none, slope])
      (center := 0) (map_zero _) bend beta1_nonneg beta1_lt eps_pos decay_pos (warmup + 1) one_pos
        (field := lossField loss) fun point =>
          (congrArg norm (same point)).le
  refine ⟨radius, radius_pos, fun rate rate_pos small start member => ?_⟩
  obtain ⟨hyper, hyper_eq⟩ : ∃ hyper : Hyper, hyper = ⟨rate, warmup, beta1, beta2, eps, decay⟩ :=
    ⟨_, rfl⟩
  have moments := momentRun_adamRun hyper (lossField loss) start
  have rate_eq : hyper.rate = rate := by rw [hyper_eq]
  have warmup_eq : hyper.warmup = warmup := by rw [hyper_eq]
  have nonneg (step : ℕ) := Hyper.rateAt_nonneg (rate_eq ▸ rate_pos.le) (step + 1)
  have most (step : ℕ) := Hyper.rateAt_le (rate_eq ▸ rate_pos.le) (step + 1)
  have settled (step : ℕ) (late : warmup + 1 ≤ step) : hyper.rateAt (step + 1) = rate := by
    rw [Hyper.rateAt_of_lt (by omega), rate_eq]
  rw [rate_eq] at most
  rw [hyper_eq] at moments nonneg most settled
  obtain ⟨-, limit, none, tends⟩ := basin rate rate_pos small _ nonneg most settled _ moments member
  rw [zero limit none] at tends
  exact ((PiLp.continuous_ofLp 2 _).tendsto 0).comp tends

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
