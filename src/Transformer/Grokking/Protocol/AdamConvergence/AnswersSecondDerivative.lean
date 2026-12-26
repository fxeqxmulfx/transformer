module

public import Mathlib.Analysis.Calculus.Deriv.Abs
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSecondOrder
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersWitness
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchDivergence
public import Transformer.Grokking.Protocol.AdamConvergence.RateLoss

/-!
# At a limit of AdamW the second-order form is a second derivative

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`; `review/flat_spectrum.md`,
items WD13 and WD17. `penalizedCurvature` (`AnswersCurvature`) is written with the gradient field
alone: the penalty enters as `decay (|g i| + ε)² / ε`, a number that contains no `h`. That this form
is the second derivative of `loss + ε Σ h` was said in words only. It is proved here:

* the penalty of item WD17 has the second derivative `h''(x) = decay / (1 - decay |x|)²` in the box,
  at `0` as well (`hasDerivAt_penaltySlope`);
* where `decay · x i = -g i / (|g i| + ε)`, the function `t ↦ (loss + ε Σ h)(x + t d)` has at `0`
  the second derivative `penalizedCurvature d` (`hasDerivAt_deriv_penalizedLoss`).

The identity of the limit is needed: at another point the two numbers differ in general, because
`(|g i| + ε)² / ε` and `ε / (1 - decay |x i|)²` do.

`adamW_converges_to_second_derivative` is `adamW_converges_to_second_order` with the second
derivative in the place of the form.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter MeasureTheory Topology
open Transformer.Grokking.FlatSpectrum.Training

/-- **The second derivative of the penalty** (`review/flat_spectrum.md`, item WD17): inside the box
`decay |x| < 1` the slope `decay x / (1 - decay |x|)` has the derivative `decay / (1 - decay |x|)²`,
at `x = 0` as well. -/
theorem hasDerivAt_penaltySlope {decay coordinate : ℝ} (inside : decay * |coordinate| < 1) :
    HasDerivAt (penaltySlope decay) (decay / (1 - decay * |coordinate|) ^ 2) coordinate := by
  have room : 1 - decay * |coordinate| ≠ 0 := by linarith
  rcases eq_or_ne coordinate 0 with rfl | nonzero
  · rw [hasDerivAt_iff_tendsto_slope_zero]
    have near : ContinuousAt (fun time : ℝ => decay / (1 - decay * |time|)) 0 :=
      continuousAt_const.div (by fun_prop) (by simp)
    have value : decay / (1 - decay * |(0 : ℝ)|) ^ 2 = decay / (1 - decay * |(0 : ℝ)|) := by simp
    rw [value]
    refine (near.tendsto.mono_left nhdsWithin_le_nhds).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with time away
    have away' : time ≠ 0 := away
    simp only [penaltySlope, zero_add, mul_zero, zero_div, sub_zero, smul_eq_mul]
    rw [mul_comm decay time, mul_div_assoc, inv_mul_cancel_left₀ away']
  · have quotient := ((hasDerivAt_id' coordinate).const_mul decay).fun_div
      (((hasDerivAt_abs nonzero).const_mul decay).const_sub 1) room
    refine quotient.congr_deriv ?_
    have size : coordinate * (SignType.sign coordinate : ℝ) = |coordinate| := self_mul_sign _
    congr 1
    linear_combination decay ^ 2 * size

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}

/-- **The second-order form is the second derivative of `loss + ε Σ h`** along every line through a
point with the identity `decay · x i = -g i / (|g i| + ε)` of a limit of AdamW
(`review/flat_spectrum.md`, items WD13 and WD17). The loss is `C²`, `ε > 0` and the decay is
positive. The statement is about the point and not about a run: it does not say that a run arrives
there. -/
theorem hasDerivAt_deriv_penalizedLoss (smooth : ContDiff ℝ 2 loss) {eps decay : ℝ}
    (eps_pos : 0 < eps) (decay_pos : 0 < decay) {limit : ι → ℝ}
    (balance : ∀ i, decay * limit i =
      -(lossField loss limit i / (|lossField loss limit i| + eps))) (direction : ι → ℝ) :
    HasDerivAt (deriv fun time : ℝ =>
        penalizedLoss loss eps decay (WithLp.toLp 2 (limit + time • direction)))
      (penalizedCurvature (lossField loss) eps decay limit direction) 0 := by
  have inside (i : ι) : decay * |limit i| < 1 := ((decay_mul_eq_iff decay_pos eps_pos).1 (balance i)).1
  have line (time : ℝ) : HasDerivAt (fun time : ℝ => limit + time • direction) direction time := by
    simpa using ((hasDerivAt_id time).smul_const direction).const_add limit
  have start : limit + (0 : ℝ) • direction = limit := by rw [zero_smul, add_zero]
  have near : ∀ᶠ time : ℝ in 𝓝 0, ∀ i, decay * |(limit + time • direction) i| < 1 := by
    refine eventually_all.2 fun i => ?_
    have continuous : Continuous fun time : ℝ => decay * |(limit + time • direction) i| := by
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      fun_prop
    exact continuous.tendsto 0 |>.eventually_lt_const (by rw [start]; exact inside i)
  have first : (deriv fun time : ℝ =>
      penalizedLoss loss eps decay (WithLp.toLp 2 (limit + time • direction))) =ᶠ[𝓝 0] fun time =>
        ∑ i, (lossField loss (limit + time • direction) i +
          eps * penaltySlope decay ((limit + time • direction) i)) * direction i := by
    filter_upwards [near] with time member
    have lifted : HasDerivAt (fun time : ℝ => WithLp.toLp 2 (limit + time • direction))
        (WithLp.toLp 2 direction : EuclideanSpace ℝ ι) time :=
      (PiLp.continuousLinearEquiv 2 ℝ fun _ : ι => ℝ).symm.toContinuousLinearMap.hasFDerivAt
        |>.comp_hasDerivAt time (line time)
    have slope := (hasGradientAt_penalizedLoss (eps := eps)
      (point := WithLp.toLp 2 (limit + time • direction)) decay_pos
      (smooth.differentiable two_ne_zero _) member).hasFDerivAt.comp_hasDerivAt time lifted
    refine slope.deriv.trans ?_
    rw [InnerProductSpace.toDual_apply_apply, PiLp.inner_apply]
    simp [penalizedGradient, lossField, mul_comm]
  refine HasDerivAt.congr_of_eventuallyEq ?_ first
  have derivative : HasFDerivAt (lossField loss) (fderiv ℝ (lossField loss) limit)
      (limit + (0 : ℝ) • direction) := by
    rw [start]
    exact (hasStrictFDerivAt_lossField smooth limit).hasFDerivAt.differentiableAt.hasFDerivAt
  have field := hasDerivAt_pi.1 (derivative.comp_hasDerivAt 0 (line 0))
  have penalty (i : ι) : HasDerivAt
      (fun time : ℝ => penaltySlope decay ((limit + time • direction) i))
      (decay / (1 - decay * |limit i|) ^ 2 * direction i) 0 :=
    HasDerivAt.comp_of_eq 0 (hasDerivAt_penaltySlope (inside i)) (hasDerivAt_pi.1 (line 0) i)
      (by rw [start])
  refine (HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) =>
    ((field i).fun_add ((penalty i).const_mul eps)).mul_const (direction i)).congr_deriv ?_
  rw [penalizedCurvature, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have weight := decay_mul_sq_div_eq eps_pos decay_pos (balance i)
  linear_combination -(direction i ^ 2) * weight

/-- **Full-batch AdamW converges to points where `loss + ε Σ h` bends down nowhere by more than a
margin** (openai/grok, `CustomAdamW.step`; `review/flat_spectrum.md`, items WD13 and WD17;
arXiv:1710.07406, §4, for gradient descent).

Promised: let the loss be analytic, `0 ≤ β₁, β₂ < 1`, `ε > 0`, let every number be decayed, with
`decay > 0` and `decay · size < 1`, and let `margin > 0`. There is a bound on the learning rate,
which depends on all of these and on the warmup, such that for every constant rate below it (after
the warmup) and almost every start with `|x i| ≤ size` the run converges, the limit satisfies
`decay · x i = -g i / (|g i| + ε)`, and the second derivative of `t ↦ (loss + ε Σ h)(limit + t d)`
at `0` is at least `-margin · |d|²` for every `d`.

Not promised: the size of the bound, so nothing about a recorded rate; anything about a particular
start, or about starts of which some coordinates are fixed, which are a null set; that the limit is
a minimum; minibatches; a loss with a kink, such as that of a network with ReLU. -/
theorem adamW_converges_to_second_derivative (analytic : ∀ point, AnalyticAt ℝ loss point)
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
          ∀ direction : ι → ℝ, -margin * ∑ index, direction index ^ 2 ≤
            deriv (deriv fun time : ℝ =>
              penalizedLoss loss eps decay (WithLp.toLp 2 (limit + time • direction))) 0 := by
  obtain ⟨rateBound, rateBound_pos, converges⟩ := adamW_converges_to_second_order analytic warmup
    beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos size_lt margin_pos
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [converges rate rate_pos rate_lt] with start ends start_le
  obtain ⟨limit, tends, balance, curved⟩ := ends start_le
  refine ⟨limit, tends, balance, fun direction => (curved direction).trans_eq ?_⟩
  exact (hasDerivAt_deriv_penalizedLoss
    (contDiff_iff_contDiffAt.2 fun point => (analytic point).contDiffAt) eps_pos decay_pos balance
    direction).deriv.symm

example := hasDerivAt_penaltySlope (decay := 1) (coordinate := 0) (by norm_num)

example := hasDerivAt_penaltySlope (decay := 1) (coordinate := 1 / 2) (by norm_num [abs_of_pos])

/-- The loss `(x - 1)² / 2` with `ε = 1/2` and decay `1` has the limit `1/2`: the gradient there is
`-1/2`, and `1/2 = (1/2) / (1/2 + 1/2)`. The second derivative of `loss + ε h` is `3`, of which the
loss has `1` and the penalty `2`. -/
example : HasDerivAt (deriv fun time : ℝ => penalizedLoss (shiftedSquare 1) (1 / 2) 1
    (WithLp.toLp 2 ((fun _ : Unit => (1 / 2 : ℝ)) + time • fun _ => 1))) 3 0 := by
  have field : lossField (shiftedSquare 1) = fun point _ => point () - 1 := by
    funext point coordinate
    exact lossField_shiftedSquare 1 point coordinate
  have derivative (point : Unit → ℝ) : HasFDerivAt (fun (point : Unit → ℝ) (_ : Unit) => point () - 1)
      (ContinuousLinearMap.pi fun _ => ContinuousLinearMap.proj (R := ℝ) ()) point :=
    hasFDerivAt_pi.2 fun _ => (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Unit => ℝ)
      ()).hasFDerivAt.sub_const 1
  refine (hasDerivAt_deriv_penalizedLoss (contDiff_iff_contDiffAt.2 fun point =>
    (analyticAt_shiftedSquare 1 point).contDiffAt) (by norm_num) one_pos (fun coordinate => by
      rw [lossField_shiftedSquare]
      norm_num [abs_of_neg]) _).congr_deriv ?_
  rw [penalizedCurvature, field, (derivative _).fderiv]
  norm_num [abs_of_neg]

/-- The loss `(x₀ x₁ - 1)²` with a saddle at `0`, the source's moment decays, warmup and `ε`, weight
decay `1` and the starts with `|x i| ≤ 1/2`. -/
example := adamW_converges_to_second_derivative analyticAt_product_loss (beta1 := 9 / 10)
  (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1) (size := 1 / 2) (margin := 1 / 100) 10
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos (by norm_num)
  (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
