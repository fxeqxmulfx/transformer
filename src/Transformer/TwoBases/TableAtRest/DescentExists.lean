module

public import Transformer.Landscape.GlobalFlow.Existence
public import Transformer.Landscape.GlobalFlow.TimeDependent
public import Transformer.Landscape.SaddleAvoidance.Analytic
public import Transformer.TwoBases.TableAtRest.FlatWeights
public import Transformer.TwoBases.TableAtRest.SmallUnits

/-!
# From every start there is one descent, and it comes to rest

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3. The theorems of
`SmallUnits.lean` speak of a descent of a layer. With a loss that is never negative and a positive
decay the weights cannot run away, so there is one from every start.

* `exists_gradient_flow`, `gradient_flow_unique`: for a function with two continuous derivatives on a
  Euclidean space whose values below that of the start keep the place bounded.
* `exists_descent`, `IsDescent.eq_of_start`: for a layer.
* `IsDescent.exists_limit`: if the loss is analytic, as the cross-entropy is, the weights converge,
  and the limit is at rest. The proof is by Łojasiewicz' inequality
  (`exists_tendsto_gradientFlow_of_isBounded_of_analyticOnNhd`).
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Set Filter Topology
open Transformer.Landscape
open Transformer.Landscape.SaddleAvoidance (contDiff_gradient)
open scoped RealInnerProductSpace

section Space

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  {function : E → ℝ}

omit [FiniteDimensional ℝ E] in
/-- How a function moves along a way. -/
lemma hasDerivAt_along [CompleteSpace E] (smooth : ContDiff ℝ 2 function) {way : ℝ → E}
    {velocity : E} {t : ℝ} (moves : HasDerivAt way velocity t) :
    HasDerivAt (fun t => function (way t)) ⟪gradient function (way t), velocity⟫ t := by
  have h := (smooth.differentiable (by norm_num) (way t)).hasFDerivAt.comp_hasDerivAt t moves
  refine (by simpa [Function.comp_def] using h : HasDerivAt _ _ t).congr_deriv ?_
  simp [gradient]

/-- **A gradient flow for all later times**, if the places with a value not above that of the start
are bounded. -/
theorem exists_gradient_flow (smooth : ContDiff ℝ 2 function) {start : E} {radius : ℝ}
    (inside : ∀ place, function place ≤ function start → ‖place‖ ≤ radius) :
    ∃ flow : ℝ → E, flow 0 = start ∧ ∀ t, 0 ≤ t →
      HasDerivAt flow (-gradient function (flow t)) t ∧ ‖flow t‖ ≤ radius := by
  have nonneg : 0 ≤ radius := (norm_nonneg start).trans (inside start le_rfl)
  let bump : ContDiffBump (0 : E) := ⟨radius + 1, radius + 2, by linarith, by linarith⟩
  set field : E → E := fun place => bump place • -gradient function place with field_def
  have field_smooth : ContDiff ℝ 1 field := bump.contDiff.smul (contDiff_gradient smooth).neg
  have support : HasCompactSupport field := bump.hasCompactSupport.smul_right
  obtain ⟨constant, lipschitz⟩ := field_smooth.lipschitzWith_of_hasCompactSupport support one_ne_zero
  obtain ⟨most, bound⟩ := support.exists_bound_of_continuous field_smooth.continuous
  obtain ⟨flow, first, moves⟩ := GlobalFlow.exists_timeDependent_global (fun _ => field) constant
    (max most 0) (le_max_right _ _) (fun _ => lipschitz) (fun _ => continuous_const)
    (fun _ place => (bound place).trans (le_max_left _ _)) start
  have falls : Antitone fun t => function (flow t) := by
    have step : ∀ t, HasDerivAt (fun t => function (flow t))
        (-(bump (flow t) * ‖gradient function (flow t)‖ ^ 2)) t := fun t => by
      refine (hasDerivAt_along smooth (moves t)).congr_deriv ?_
      simp only [field_def, inner_smul_right, inner_neg_right, real_inner_self_eq_norm_sq]
      ring
    refine antitone_of_deriv_nonpos (fun t => (step t).differentiableAt) fun t => ?_
    rw [(step t).deriv]
    exact neg_nonpos.mpr (mul_nonneg bump.nonneg (sq_nonneg _))
  refine ⟨flow, first, fun t after => ?_⟩
  have near : ‖flow t‖ ≤ radius := inside _ (by simpa [first] using falls after)
  refine ⟨(moves t).congr_deriv ?_, near⟩
  simp only [field_def]
  rw [bump.one_of_mem_closedBall (by
    rw [mem_closedBall_zero_iff]
    exact near.trans (by change radius ≤ radius + 1; linarith)), one_smul]

/-- **Two gradient flows with one start are one.** -/
theorem gradient_flow_unique (smooth : ContDiff ℝ 2 function) {first second : ℝ → E}
    (one : ∀ t, 0 ≤ t → HasDerivAt first (-gradient function (first t)) t)
    (two : ∀ t, 0 ≤ t → HasDerivAt second (-gradient function (second t)) t)
    (start : first 0 = second 0) {t : ℝ} (after : 0 ≤ t) : first t = second t := by
  have one_continuous : ContinuousOn first (Icc 0 t) := fun s hs =>
    (one s hs.1).continuousAt.continuousWithinAt
  have two_continuous : ContinuousOn second (Icc 0 t) := fun s hs =>
    (two s hs.1).continuousAt.continuousWithinAt
  obtain ⟨one_bound, one_le⟩ := isCompact_Icc.exists_bound_of_continuousOn one_continuous
  obtain ⟨two_bound, two_le⟩ := isCompact_Icc.exists_bound_of_continuousOn two_continuous
  obtain ⟨constant, lipschitz⟩ := GlobalFlow.exists_lipschitzOnWith_closedBall
    (contDiff_gradient smooth).neg.locallyLipschitz (max one_bound two_bound)
  exact ODE_solution_unique_of_mem_Icc_right
    (v := fun _ place => -gradient function place) (s := fun _ => Metric.closedBall 0 _)
    (fun _ _ => lipschitz) one_continuous (fun s hs => (one s hs.1).hasDerivWithinAt)
    (fun s hs => mem_closedBall_zero_iff.mpr ((one_le s ⟨hs.1, hs.2.le⟩).trans (le_max_left _ _)))
    two_continuous (fun s hs => (two s hs.1).hasDerivWithinAt)
    (fun s hs => mem_closedBall_zero_iff.mpr ((two_le s ⟨hs.1, hs.2.le⟩).trans (le_max_right _ _)))
    start ⟨after, le_rfl⟩

end Space

variable {k G : Type*} [Fintype k] [Fintype G] {loss : Scores G → ℝ} {decay : ℝ}

/-- With a loss that is never negative the decay keeps the weights bounded. -/
lemma norm_le_of_flatObjective_le (nonneg : ∀ scores, 0 ≤ loss scores) (decays : 0 < decay)
    {vector : FlatWeights k G} {level : ℝ} (low : flatObjective loss decay vector ≤ level) :
    ‖vector‖ ≤ √(2 * level / decay) := by
  refine Real.le_sqrt_of_sq_le ?_
  rw [norm_sq_eq_squares, le_div_iff₀ decays]
  rw [flatObjective, objective] at low
  linarith [nonneg (layerScores (asWeights vector))]

/-- **From every start there is a descent**, for a loss that is never negative and has two continuous
derivatives, and any positive decay. -/
theorem exists_descent (smooth : ContDiff ℝ 2 loss) (nonneg : ∀ scores, 0 ≤ loss scores)
    (decays : 0 < decay) (start : Weights k G) :
    ∃ flow, IsDescent loss decay flow ∧ flow 0 = start := by
  obtain ⟨flow, first, moves⟩ := exists_gradient_flow (contDiff_flatObjective (k := k) smooth decay)
    (start := asWeights.symm start) fun _ low => norm_le_of_flatObjective_le nonneg decays low
  refine ⟨fun t => asWeights (flow t), (isDescent_iff smooth flow).mpr fun t after =>
    (moves t after).1, ?_⟩
  simp [first]

/-- A descent as a gradient flow of the vector of weights. -/
lemma IsDescent.solves (smooth : ContDiff ℝ 2 loss) {flow : ℝ → Weights k G}
    (descent : IsDescent loss decay flow) {t : ℝ} (after : 0 ≤ t) :
    HasDerivAt (fun t => (asWeights.symm (flow t) : FlatWeights k G))
      (-gradient (flatObjective loss decay) (asWeights.symm (flow t))) t :=
  (isDescent_iff smooth fun t => asWeights.symm (flow t)).mp (by simpa using descent) t after

/-- **There is only one descent from a start.** -/
theorem IsDescent.eq_of_start (smooth : ContDiff ℝ 2 loss) {first second : ℝ → Weights k G}
    (one : IsDescent loss decay first) (two : IsDescent loss decay second)
    (start : first 0 = second 0) {t : ℝ} (after : 0 ≤ t) : first t = second t :=
  asWeights.symm.injective (gradient_flow_unique (contDiff_flatObjective smooth decay)
    (fun _ hs => one.solves smooth hs) (fun _ hs => two.solves smooth hs) (by rw [start]) after)

/-- Along a descent loss plus decay never rises. -/
lemma IsDescent.objective_le (smooth : ContDiff ℝ 2 loss) {flow : ℝ → Weights k G}
    (descent : IsDescent loss decay flow) {t : ℝ} (after : 0 ≤ t) :
    objective loss decay (flow t) ≤ objective loss decay (flow 0) := by
  have step : ∀ s, 0 ≤ s → HasDerivAt (fun s => objective loss decay (flow s))
      (-‖gradient (flatObjective loss decay) (asWeights.symm (flow s))‖ ^ 2) s := fun s hs => by
    have h := hasDerivAt_along (contDiff_flatObjective smooth decay) (descent.solves smooth hs)
    rw [inner_neg_right, real_inner_self_eq_norm_sq] at h
    simpa [flatObjective] using h
  refine antitoneOn_of_deriv_nonpos (convex_Ici 0)
    (fun s hs => (step s hs).continuousAt.continuousWithinAt)
    (fun s hs => (step s (interior_subset hs)).differentiableAt.differentiableWithinAt)
    (fun s hs => ?_) self_mem_Ici after after
  rw [(step s (interior_subset hs)).deriv]
  exact neg_nonpos.mpr (sq_nonneg _)

/-- **Every descent comes to rest**: the weights converge, and the limit is at rest. The loss is
analytic and never negative, and the decay is positive. How long it takes is not said. -/
theorem IsDescent.exists_limit (analytic : AnalyticOnNhd ℝ loss univ)
    (nonneg : ∀ scores, 0 ≤ loss scores) (decays : 0 < decay) {flow : ℝ → Weights k G}
    (descent : IsDescent loss decay flow) :
    ∃ limit, Tendsto flow atTop (𝓝 limit) ∧ IsRestPoint loss decay limit ∧
      objective loss decay limit ≤ objective loss decay (flow 0) := by
  have smooth : ContDiff ℝ 2 loss := analytic.contDiff
  obtain ⟨limit, rest, tends⟩ :=
    SaddleAvoidance.exists_tendsto_gradientFlow_of_isBounded_of_analyticOnNhd
      (analyticOnNhd_flatObjective (k := k) analytic decay)
      (fun t after => descent.solves smooth after)
      ((Metric.isBounded_closedBall (x := (0 : FlatWeights k G))
        (r := √(2 * objective loss decay (flow 0) / decay))).subset (by
          rintro _ ⟨t, after, rfl⟩
          refine mem_closedBall_zero_iff.mpr (norm_le_of_flatObjective_le nonneg decays ?_)
          simpa [flatObjective] using descent.objective_le smooth after))
  have back : Tendsto flow atTop (𝓝 (asWeights limit)) := by
    simpa [Function.comp_def] using (asWeights.continuous.tendsto limit).comp tends
  refine ⟨asWeights limit, back, (isRestPoint_iff smooth limit).mpr rest, ?_⟩
  have continuous : Continuous (objective (k := k) loss decay) :=
    (smooth.continuous.comp continuous_layerScores).add
      (continuous_const.mul continuous_layerSquares)
  refine le_of_tendsto ((continuous.tendsto _).comp back) ?_
  filter_upwards [eventually_ge_atTop 0] with t after using descent.objective_le smooth after

/-- **A small unit beside a table dies along a descent of both**: modulo 5 with every pair seen, at the
decay `1 / 10`, beside the plain table. The unit reads the pair `(0, 0)` and writes its answer, all at
`3 / 10`, so the loss pulls it up. -/
example : ∃ flow : ℝ → Weights ((Finset.univ : Finset (ZMod 5 × ZMod 5)) ⊕ Unit) (ZMod 5),
    IsDescent (seenLoss Finset.univ) (1 / 10) flow ∧
      flow 0 = beside (pairTable Finset.univ (peak 1 0) (peak 1 0) (peak 1 0))
        (fun _ => peak (3 / 10) 0 0, fun _ => peak (3 / 10) 0 0, fun _ => peak (3 / 10) 0 0) ∧
      Tendsto (fun t => squaresOf (flow t) (.inr ())) atTop (𝓝 0) := by
  refine (exists_descent (analyticOnNhd_seenLoss _).contDiff (seenLoss_nonneg _) (by norm_num) _).imp
    fun flow both => ⟨both.1, both.2, both.1.small_unit_dies Finset.univ_nonempty (by norm_num) ?_⟩
  rw [both.2]
  simp [squaresOf, unitSquares, beside, peak, Finset.sum_add_distrib, ZMod.card]
  norm_num

end Transformer.TwoBases.TableAtRest
