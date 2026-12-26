module

public import Transformer.Landscape.SaddleAvoidance.OpenAvoidance
public import Transformer.Landscape.SaddleAvoidance.SecondOrderCritical
public import Transformer.TwoBases.TableAtRest.DescentExists
public import Transformer.TwoBases.TableAtRest.SquaredTable

/-!
# From almost no start a descent ends at a layer with a box of four units

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3. `Saddle.lean` has a
way down from a layer at rest with a box of four units. So the second derivative of loss plus decay
is negative there in some direction, and gradient flow avoids such places
(`ae_not_tendsto_metricGradient_of_isOpen`, the stable set of a strict saddle has no volume).

* `HasBox`: the layer has a box of four units.
* `isStrictSaddle_of_way`: a way on which a function falls with the square of the parameter makes
  a critical point a strict saddle.
* `ae_not_tendsto_box`: from almost every start no descent ends at a layer with a box.
* `ae_not_tendsto_plainTable`: under the squared error that holds of the plain table.

*Almost every* is by volume in the space of all weights. How long a descent stays near is not said.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Set Filter Topology MeasureTheory
open Transformer.Landscape.SaddleAvoidance
open scoped RealInnerProductSpace

section Space

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  {function : E → ℝ} {point : E}

/-- Where the second derivative is nowhere negative, a function falls from a critical point by less
than any multiple of the square of the step. -/
lemma falls_little (smooth : ContDiff ℝ 2 function) (critical : gradient function point = 0)
    (convex : ∀ step, 0 ≤ ⟪fderiv ℝ (gradient function) point step, step⟫) {part : ℝ}
    (positive : 0 < part) :
    ∀ᶠ step in 𝓝 (0 : E), function point - part * ‖step‖ ^ 2 ≤ function (point + step) := by
  have slope := (((contDiff_gradient smooth).differentiable one_ne_zero point).hasFDerivAt).isLittleO
  have moved : Continuous fun step : E => point + step := by fun_prop
  have shifted : Tendsto (fun step : E => point + step) (𝓝 0) (𝓝 point) := by
    simpa using moved.tendsto 0
  obtain ⟨radius, radius_pos, near⟩ := Metric.eventually_nhds_iff_ball.mp
    (shifted.eventually (slope.def positive))
  filter_upwards [Metric.ball_mem_nhds (0 : E) radius_pos] with step small
  have moves : ∀ t : ℝ, HasDerivAt (fun t : ℝ => function (point + t • step) + part * ‖step‖ ^ 2 * t)
      (⟪gradient function (point + t • step), step⟫ + part * ‖step‖ ^ 2) t := fun t => by
    have line : HasDerivAt (fun t : ℝ => point + t • step) step t := by
      simpa using ((hasDerivAt_id t).smul_const step).const_add point
    refine ((hasDerivAt_along smooth line).fun_add
      ((hasDerivAt_id t).const_mul (part * ‖step‖ ^ 2))).congr_deriv ?_
    rw [mul_one]
  have rises : MonotoneOn (fun t : ℝ => function (point + t • step) + part * ‖step‖ ^ 2 * t)
      (Icc 0 1) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 1)
      (fun t _ => (moves t).continuousAt.continuousWithinAt)
      (fun t _ => (moves t).differentiableAt.differentiableWithinAt) fun t inside => ?_
    rw [interior_Icc] at inside
    have length : ‖t • step‖ ≤ ‖step‖ := by
      rw [norm_smul, Real.norm_of_nonneg inside.1.le]
      exact mul_le_of_le_one_left (norm_nonneg _) inside.2.le
    have h := near (t • step) (by
      rw [mem_ball_zero_iff] at small ⊢
      exact length.trans_lt small)
    rw [critical, sub_zero, add_sub_cancel_left] at h
    have paired := (abs_le.mp ((abs_real_inner_le_norm (gradient function (point + t • step) -
      fderiv ℝ (gradient function) point (t • step)) step).trans
        (mul_le_mul_of_nonneg_right (h.trans (mul_le_mul_of_nonneg_left length positive.le))
          (norm_nonneg _)))).1
    rw [inner_sub_left, map_smul, real_inner_smul_left] at paired
    rw [(moves t).deriv]
    nlinarith [mul_nonneg inside.1.le (convex step)]
  have h := rises (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_le_one
  simp only [zero_smul, add_zero, mul_zero, one_smul, mul_one] at h
  linarith

/-- **A way that falls with the square of its parameter makes a critical point a strict saddle.** -/
lemma isStrictSaddle_of_way (smooth : ContDiff ℝ 2 function) (critical : gradient function point = 0)
    {way : ℝ → E} (moves : DifferentiableAt ℝ way 0) (start : way 0 = point) {fall : ℝ}
    (positive : 0 < fall)
    (falls : ∀ᶠ place in 𝓝 (0 : ℝ), function (way place) ≤ function point - fall * place ^ 2) :
    IsStrictSaddle function point := by
  rw [isStrictSaddle_iff_exists_inner_neg smooth critical]
  by_contra! convex
  obtain ⟨speed, speed_pos, bound⟩ := moves.isBigO_sub.exists_pos
  have part : 0 < fall / (2 * speed ^ 2) := by positivity
  have tends : Tendsto (fun place => way place - point) (𝓝 0) (𝓝 0) := by
    have h : ContinuousAt (fun place => way place - point) 0 :=
      moves.continuousAt.sub continuousAt_const
    simpa [ContinuousAt, start] using h
  have all := (tends.eventually (falls_little smooth critical convex part)).and
    (falls.and bound.bound)
  obtain ⟨place, ⟨little, much, short⟩, other⟩ := ((all.filter_mono nhdsWithin_le_nhds).and
    (self_mem_nhdsWithin : {(0 : ℝ)}ᶜ ∈ 𝓝[≠] (0 : ℝ))).exists
  rw [add_sub_cancel] at little
  rw [start, sub_zero, Real.norm_eq_abs] at short
  have square := pow_le_pow_left₀ (norm_nonneg _) short 2
  rw [mul_pow, sq_abs] at square
  have small := mul_le_mul_of_nonneg_left square part.le
  have half : fall / (2 * speed ^ 2) * (speed ^ 2 * place ^ 2) = fall / 2 * place ^ 2 := by
    field_simp
  linarith [mul_pos positive (sq_pos_of_ne_zero other)]

end Space

variable {k G : Type*} [Fintype k] [Fintype G]

/-- **A box of four units.** Two units write the same. A third reads of `x` what the first reads and
of `c` what the second reads, a fourth the other way round, and what these two write does not add up
to zero. -/
def HasBox (weights : Weights k G) : Prop :=
  ∃ first second third fourth, first ≠ second ∧ weights.2.2 first = weights.2.2 second ∧
    weights.1 third = weights.1 first ∧ weights.2.1 third = weights.2.1 second ∧
    weights.1 fourth = weights.1 second ∧ weights.2.1 fourth = weights.2.1 first ∧
    ∃ q, weights.2.2 third q + weights.2.2 fourth q ≠ 0

variable {loss : Scores G → ℝ} {decay : ℝ}

/-- A layer at rest with a box is a strict saddle in the space of all weights. -/
theorem HasBox.isStrictSaddle (smooth : ContDiff ℝ 2 loss) (decays : 0 < decay)
    {vector : FlatWeights k G} (box : HasBox (asWeights vector))
    (rest : IsRestPoint loss decay (asWeights vector)) :
    IsStrictSaddle (flatObjective loss decay) vector := by
  classical
  obtain ⟨_, _, _, _, apart, same, one, two, three, four, uneven⟩ := box
  obtain ⟨way, moves, start, fall, positive, falls⟩ := falls_from_box smooth.contDiffAt decays rest
    apart same one two three four uneven
  refine isStrictSaddle_of_way (contDiff_flatObjective smooth decay)
    ((isRestPoint_iff smooth vector).mp rest) (way := fun place => asWeights.symm (way place))
    (by fun_prop) (by simp [start]) positive ?_
  simpa [flatObjective] using falls

/-- **From almost every start no descent ends at a layer with a box of four units.** The loss has
two continuous derivatives and the decay is positive. *Almost every* is by volume in the space of all
weights of the layer.

It is gradient flow with the decay as a term of the loss. Where the descent ends in place of such a
layer is not said, nor how long it stays near one. -/
theorem ae_not_tendsto_box (smooth : ContDiff ℝ 2 loss) (decays : 0 < decay) :
    ∀ᵐ start : FlatWeights k G, ∀ flow, IsDescent loss decay flow → flow 0 = asWeights start →
      ∀ limit, HasBox limit → ¬Tendsto flow atTop (𝓝 limit) := by
  have whole := contDiff_flatObjective (k := k) smooth decay
  filter_upwards [ae_not_tendsto_metricGradient_of_isOpen (volume : Measure (FlatWeights k G))
    Measure.AbsolutelyContinuous.rfl isOpen_univ (fun _ _ => whole.contDiffAt)
    (G := fun _ => ContinuousLinearMap.id ℝ _) (fun _ _ => contDiffAt_const)
    fun _ _ => ⟨LinearMap.IsSymmetric.id, fun _ other => by
      simpa using real_inner_self_pos.mpr other⟩] with start avoids
  intro flow descent first limit box tends
  have back : Tendsto (fun t => (asWeights.symm (flow t) : FlatWeights k G)) atTop
      (𝓝 (asWeights.symm limit)) := (asWeights.symm.continuous.tendsto limit).comp tends
  have critical := gradient_eq_zero_of_tendsto_gradientFlow
    (fun t after => descent.solves smooth after)
    (contDiff_gradient whole).continuous.continuousAt back
  refine avoids (fun t => asWeights.symm (flow t)) (by simp [first]) (fun _ _ => mem_univ _)
    (fun t after => (descent.solves smooth after).hasDerivWithinAt) _ (mem_univ _) ?_ back
  exact HasBox.isStrictSaddle smooth decays (by simpa using box)
    ((isRestPoint_iff smooth _).mpr critical)

variable [AddCommGroup G] [DecidableEq G] [Nontrivial G]

omit [Fintype k] in
/-- The plain table has a box of four units, if fewer than a quarter of the pairs are hidden. -/
lemma hasBox_plainTable (odd : Odd (Fintype.card G)) {seen : Finset (G × G)}
    (few : 4 * Finset.card seenᶜ < Fintype.card (G × G)) {height : ℝ} (some : height ≠ 0) :
    HasBox (plainTable seen height) := by
  obtain ⟨step, moves⟩ := exists_ne (0 : G)
  obtain ⟨x, c, one, two, three, four⟩ := exists_box few step
  refine ⟨⟨_, one⟩, ⟨_, two⟩, ⟨_, three⟩, ⟨_, four⟩,
    fun same => moves (by simpa using congrArg (fun pair : seen => pair.1.1) same),
    by simp only [plainTable, pairTable]; rw [show x + step + (c - step) = x + c by abel],
    rfl, rfl, rfl, rfl, x + (c - step), ?_⟩
  simp only [plainTable, pairTable, peak, ite_true]
  rw [ite_eq_right (box_answers_ne odd moves x c), add_zero]
  exact some

/-- **Under the squared error almost no descent ends at the plain table**, at any height but zero and
any positive decay. The group has odd order and fewer than a quarter of the pairs are hidden. At the
right heights the table is at rest (`plainTable_isRestPoint`), and a descent that starts there stays. -/
theorem ae_not_tendsto_plainTable (odd : Odd (Fintype.card G)) {seen : Finset (G × G)}
    (few : 4 * Finset.card seenᶜ < Fintype.card (G × G)) {decay : ℝ} (decays : 0 < decay) :
    ∀ᵐ start : FlatWeights seen G, ∀ flow, IsDescent (seenSquares seen) decay flow →
      flow 0 = asWeights start → ∀ height, height ≠ 0 →
        ¬Tendsto flow atTop (𝓝 (plainTable seen height)) := by
  filter_upwards [ae_not_tendsto_box (contDiff_seenSquares seen) decays] with start avoids
  exact fun flow descent first height some =>
    avoids flow descent first _ (hasBox_plainTable odd few some)

/-- On the split of seed 4. -/
example := by
  have : Fact (1 < 97) := ⟨by norm_num⟩
  exact ae_not_tendsto_plainTable TablePrice.odd_card (seen := TablePrice.recordedSeen 4)
    (by rw [(TablePrice.recorded_spread 4).1, Fintype.card_prod, ZMod.card]; norm_num)
    (decay := 1 / 5) (by norm_num)

end Transformer.TwoBases.TableAtRest
