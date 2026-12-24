module

public import Mathlib.Analysis.SpecificLimits.Basic
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Topology.MetricSpace.Sequences
public import Mathlib.Analysis.Normed.Group.Basic

/-!
# With small weight decay the minima come close to the cheapest fits

Source: the question whether weight decay makes product units find their bases by themselves.
Training minimizes `loss + rate · decay`. This file says what the minima do when `rate` is small,
for any continuous loss that is zero exactly at the fits and any continuous decay that is bounded
only on bounded sets of weights.

* `exists_minimum`: for each positive `rate` the objective has a global minimum.
* `minimum_le`: at any `rate` the loss of a global minimum is at most `rate` times the least decay
  of a fit, and its decay is at most that least decay.
* `near_cheapest_fit`: for every distance there is a bound on `rate` below which every global
  minimum of the objective is within that distance of a fit of least decay. The same holds for
  weights that miss the minimum by a small multiple of `rate`.

The convergence is that of the global minima as `rate` goes to zero, uniformly over all of them. It
is not the convergence of training in time: nothing here says that gradient descent reaches a
global minimum.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter Topology

variable {E : Type*} [PseudoMetricSpace E] [ProperSpace E] {loss decay : E → ℝ}

/-- **The objective with weight decay has a global minimum.** -/
theorem exists_minimum [Nonempty E] (loss_continuous : Continuous loss)
    (decay_continuous : Continuous decay)
    (loss_nonneg : ∀ weights, 0 ≤ loss weights)
    (decay_bounded : ∀ level, Bornology.IsBounded {weights | decay weights ≤ level})
    {rate : ℝ} (rate_pos : 0 < rate) :
    ∃ weights, ∀ other, loss weights + rate * decay weights ≤ loss other + rate * decay other := by
  obtain ⟨start⟩ := ‹Nonempty E›
  have hcontinuous : Continuous fun weights => loss weights + rate * decay weights := by fun_prop
  set level := loss start + rate * decay start
  have hcompact : IsCompact {weights | loss weights + rate * decay weights ≤ level} := by
    refine Metric.isCompact_of_isClosed_isBounded (isClosed_le hcontinuous continuous_const)
      ((decay_bounded (level / rate)).subset fun weights h => ?_)
    have h' : loss weights + rate * decay weights ≤ level := h
    rw [Set.mem_ofPred_eq, le_div_iff₀ rate_pos]
    linarith [loss_nonneg weights]
  obtain ⟨weights, hmem, hmin⟩ := hcompact.exists_isMinOn ⟨start, le_refl level⟩
    hcontinuous.continuousOn
  refine ⟨weights, fun other => ?_⟩
  by_cases h : loss other + rate * decay other ≤ level
  · exact hmin h
  · exact (le_trans (show _ ≤ level from hmem) (not_le.mp h).le)

example := exists_minimum (E := ℝ) (loss := fun x => (x - 1) ^ 2) (decay := fun x => x ^ 2)
  (by fun_prop) (by fun_prop) (fun x => sq_nonneg _) (fun level => by
    refine (Metric.isBounded_closedBall (x := (0 : ℝ)) (r := √level)).subset fun x hx => ?_
    rw [Metric.mem_closedBall, Real.dist_0_eq_abs]
    exact Real.abs_le_sqrt hx) one_pos

/-- **What a global minimum costs, at any rate**: its loss is at most `rate` times the least decay
of a fit, and its decay is at most that of the cheapest fit. -/
theorem minimum_le {E : Type*} {loss decay : E → ℝ} (loss_nonneg : ∀ weights, 0 ≤ loss weights)
    (decay_nonneg : ∀ weights, 0 ≤ decay weights) {rate : ℝ} (rate_pos : 0 < rate) {weights fit : E}
    (fits : loss fit = 0)
    (minimal : loss weights + rate * decay weights ≤ loss fit + rate * decay fit) :
    loss weights ≤ rate * decay fit ∧ decay weights ≤ decay fit := by
  rw [fits, zero_add] at minimal
  exact ⟨by linarith [mul_nonneg rate_pos.le (decay_nonneg weights)],
    le_of_mul_le_mul_left (by linarith [loss_nonneg weights]) rate_pos⟩

example := minimum_le (loss := fun x : ℝ => (x - 1) ^ 2) (decay := fun x => x ^ 2)
  (fun _ => sq_nonneg _) (fun _ => sq_nonneg _) (rate := 1) one_pos (weights := 1 / 2) (fit := 1)
  (by norm_num) (by norm_num)

/-- **With small weight decay the minima come close to the cheapest fits.** For every `distance`
there is a `small` such that weights whose objective, at a `rate` below `small`, is at most that of
a cheapest fit plus `rate · small` are within `distance` of a fit of least decay. A global minimum
of the objective is such a point. -/
theorem near_cheapest_fit (loss_continuous : Continuous loss) (decay_continuous : Continuous decay)
    (loss_nonneg : ∀ weights, 0 ≤ loss weights)
    (decay_bounded : ∀ level, Bornology.IsBounded {weights | decay weights ≤ level}) {least : ℝ}
    (is_least : ∀ weights, loss weights = 0 → least ≤ decay weights)
    (decay_nonneg : ∀ weights, 0 ≤ decay weights) {distance : ℝ} (distance_pos : 0 < distance) :
    ∃ small > 0, ∀ rate > 0, rate < small → ∀ weights,
      loss weights + rate * decay weights ≤ rate * (least + small) →
      ∃ fit, loss fit = 0 ∧ decay fit = least ∧ dist weights fit < distance := by
  by_contra! h
  choose rate rate_pos rate_small weights hweights hfar using fun step : ℕ =>
    h (1 / ((step : ℝ) + 1)) (by positivity)
  have hzero : Tendsto (fun step : ℕ => 1 / ((step : ℝ) + 1)) atTop (𝓝 0) :=
    tendsto_one_div_add_atTop_nhds_zero_nat
  have hrate : Tendsto rate atTop (𝓝 0) :=
    squeeze_zero (fun step => (rate_pos step).le) (fun step => (rate_small step).le) hzero
  have hdecay : ∀ step, decay (weights step) ≤ least + 1 / ((step : ℝ) + 1) := fun step =>
    le_of_mul_le_mul_left (by linarith [loss_nonneg (weights step), hweights step]) (rate_pos step)
  have hloss : Tendsto (fun step => loss (weights step)) atTop (𝓝 0) := by
    have hupper : Tendsto (fun step => rate step * (least + 1 / ((step : ℝ) + 1))) atTop (𝓝 0) := by
      simpa using hrate.mul (hzero.const_add least)
    refine squeeze_zero (fun step => loss_nonneg _) (fun step => ?_) hupper
    linarith [hweights step, mul_nonneg (rate_pos step).le (decay_nonneg (weights step))]
  have hmem : ∀ step, weights step ∈ {weights | decay weights ≤ least + 1} := fun step => by
    refine (hdecay step).trans ?_
    have : 1 / ((step : ℝ) + 1) ≤ 1 := by
      rw [div_le_one (by positivity)]
      linarith [Nat.cast_nonneg (α := ℝ) step]
    linarith
  obtain ⟨limit, -, subsequence, hmono, hlimit⟩ :=
    tendsto_subseq_of_bounded (decay_bounded (least + 1)) hmem
  have hfit : loss limit = 0 :=
    tendsto_nhds_unique ((loss_continuous.tendsto limit).comp hlimit)
      (hloss.comp hmono.tendsto_atTop)
  have hcheap : decay limit ≤ least := by
    refine le_of_tendsto_of_tendsto ((decay_continuous.tendsto limit).comp hlimit)
      ((hzero.const_add least).comp hmono.tendsto_atTop) (Eventually.of_forall fun step => ?_)
      |>.trans_eq (add_zero least)
    exact hdecay (subsequence step)
  have hclose := (tendsto_iff_dist_tendsto_zero.mp hlimit).eventually (gt_mem_nhds distance_pos)
  obtain ⟨step, hstep⟩ := hclose.exists
  exact absurd hstep (not_lt.mpr (hfar (subsequence step) limit hfit
    (le_antisymm hcheap (is_least limit hfit))))

/-- A single weight that should be `1`: with little decay the minimum is near `1`. -/
example := near_cheapest_fit (E := ℝ) (loss := fun x => (x - 1) ^ 2) (decay := fun x => x ^ 2)
  (by fun_prop) (by fun_prop) (fun x => sq_nonneg _) (fun level => by
    refine (Metric.isBounded_closedBall (x := (0 : ℝ)) (r := √level)).subset fun x hx => ?_
    rw [Metric.mem_closedBall, Real.dist_0_eq_abs]
    exact Real.abs_le_sqrt hx) (least := 1) (fun x hx => by
    have : x = 1 := by simpa [sub_eq_zero] using hx
    simp [this]) (fun x => sq_nonneg x) one_pos

end Transformer.TwoBases.SelfFound
