module

public import Transformer.CapriMilli.Wide.JointDecayed
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecificLimits.Basic

/-!
# A much wider Capri-Milli, all weights trained together: a basin of the weight decay

Some weights are decayed and the others are not. Let the loss without decay have the gradient `0` at
every point whose decayed weights are all `0`, and at one such point also the Hessian `0`. Then for
any decay gradient descent with weight decay, started in a ball around that point, converges to a
point whose decayed weights are all `0` (`exists_basin`). The radius depends on the loss and on the
decay and not on the rate, which only has to be at most `1 / decay`.

In the ball the gradient of the loss is at most `decay / 2` times the decayed part. So each update
shrinks the decayed part by the factor `1 - rate decay / 2` or more, and moves all the weights by at
most three times what the decayed part loses (`decayed_step_le`). The run stays in a ball four times
as large, and its steps have a finite sum.

Source: a direct estimate, made here; it uses no result on saddles.
-/

@[expose] public section

open Filter Topology
open Transformer.Landscape.SaddleAvoidance

namespace Transformer.CapriMilli.Wide

variable {index : Type*} [Fintype index] {decayed : index → Bool}

/-- One step of gradient descent with weight decay near the point. -/
theorem decayed_step_le {rate decay : ℝ} (rate_nonneg : 0 ≤ rate) (small : rate * decay ≤ 1)
    {point slope : EuclideanSpace ℝ index}
    (slope_le : ‖slope‖ ≤ decay / 2 * ‖decayedPart decayed point‖) :
    let next := point - rate • (slope + decay • decayedPart decayed point)
    ‖decayedPart decayed next‖ ≤ (1 - rate * decay / 2) * ‖decayedPart decayed point‖ ∧
      ‖next - point‖ ≤ 3 * (‖decayedPart decayed point‖ - ‖decayedPart decayed next‖) := by
  intro next
  have part : decayedPart decayed next = (1 - rate * decay) • decayedPart decayed point -
      rate • decayedPart decayed slope := by
    simp only [next, map_sub, map_smul, map_add, decayedPart_decayedPart]
    module
  have shrinks : ‖decayedPart decayed next‖ ≤
      (1 - rate * decay / 2) * ‖decayedPart decayed point‖ := by
    rw [part]
    refine (norm_sub_le _ _).trans ?_
    rw [norm_smul, norm_smul, Real.norm_of_nonneg (by linarith), Real.norm_of_nonneg rate_nonneg]
    nlinarith [mul_le_mul_of_nonneg_left ((norm_decayedPart_le (decayed := decayed) slope).trans
      slope_le) rate_nonneg]
  refine ⟨shrinks, ?_⟩
  have decay_part : 0 ≤ decay * ‖decayedPart decayed point‖ := by
    linarith [norm_nonneg slope]
  have length : ‖next - point‖ ≤ rate * (3 / 2 * (decay * ‖decayedPart decayed point‖)) := by
    have shift : next - point = -(rate • (slope + decay • decayedPart decayed point)) := by
      simp only [next]
      abel
    rw [shift, norm_neg, norm_smul, Real.norm_of_nonneg rate_nonneg]
    refine mul_le_mul_of_nonneg_left ((norm_add_le _ _).trans ?_) rate_nonneg
    rw [norm_smul, Real.norm_eq_abs]
    rcases le_total 0 decay with positive | negative
    · rw [abs_of_nonneg positive]
      linarith
    · have zero : decay * ‖decayedPart decayed point‖ = 0 :=
        le_antisymm (mul_nonpos_of_nonpos_of_nonneg negative (norm_nonneg _)) decay_part
      rw [abs_of_nonpos negative]
      linarith
  linarith

/-- **Near a flat point the gradient is small against the decayed weights**, by any chosen
factor. -/
theorem exists_slope_le {plain : EuclideanSpace ℝ index → ℝ} (smooth : ContDiff ℝ 2 plain)
    (critical : ∀ point, decayedPart decayed point = 0 → gradient plain point = 0)
    {center : EuclideanSpace ℝ index} (center_zero : decayedPart decayed center = 0)
    (hessian : fderiv ℝ (gradient plain) center = 0) {leak : ℝ} (leak_pos : 0 < leak) :
    ∃ wide > 0, ∀ {point : EuclideanSpace ℝ index}, point ∈ Metric.ball center wide →
      ‖gradient plain point‖ ≤ leak * ‖decayedPart decayed point‖ := by
  have slope_smooth := contDiff_gradient smooth
  obtain ⟨wide, wide_pos, near⟩ := Metric.eventually_nhds_iff_ball.1
    ((slope_smooth.continuous_fderiv one_ne_zero).norm.continuousAt.eventually_lt_const
      (show ‖fderiv ℝ (gradient plain) center‖ < leak by rwa [hessian, norm_zero]))
  refine ⟨wide, wide_pos, fun {point} member => ?_⟩
  have base : point - decayedPart decayed point ∈ Metric.ball center wide := by
    rw [mem_ball_iff_norm] at member ⊢
    have shift : point - decayedPart decayed point - center =
        (point - center) - decayedPart decayed (point - center) := by
      rw [map_sub, center_zero, sub_zero]
      abel
    rw [shift]
    exact (norm_sub_decayedPart_le _).trans_lt member
  have bound := (convex_ball center wide).norm_image_sub_le_of_norm_fderiv_le
    (fun other _ => slope_smooth.differentiable one_ne_zero other)
      (fun other inside => (near other inside).le) base member
  have still : decayedPart decayed (point - decayedPart decayed point) = 0 := by
    rw [map_sub, decayedPart_decayedPart, sub_self]
  rwa [critical _ still, sub_zero, sub_sub_cancel] at bound

/-- **A basin of the weight decay.** The loss `plain` has the gradient `0` wherever all decayed
weights are `0`, and the Hessian `0` at one such point. For every decay, gradient descent on the
loss with decay converges from a ball around that point to a point with all decayed weights `0`. -/
theorem exists_basin {plain total : EuclideanSpace ℝ index → ℝ} (smooth : ContDiff ℝ 2 plain)
    {decay : ℝ} (decay_pos : 0 < decay)
    (decomposed : ∀ point, gradient total point =
      gradient plain point + decay • decayedPart decayed point)
    (critical : ∀ point, decayedPart decayed point = 0 → gradient plain point = 0)
    {center : EuclideanSpace ℝ index} (center_zero : decayedPart decayed center = 0)
    (hessian : fderiv ℝ (gradient plain) center = 0) {room : ℝ} (room_pos : 0 < room) :
    ∃ radius > 0, ∀ rate, 0 < rate → rate * decay ≤ 1 → ∀ start ∈ Metric.ball center radius,
      (∀ step, (gradientStep total rate)^[step] start ∈ Metric.ball center room) ∧
        ∃ limit, decayedPart decayed limit = 0 ∧
          Tendsto (fun step => (gradientStep total rate)^[step] start) atTop (𝓝 limit) := by
  obtain ⟨wide, wide_pos, slope_le⟩ := exists_slope_le smooth critical center_zero hessian
    (half_pos decay_pos)
  refine ⟨min wide room / 4, by positivity, fun rate rate_pos small start member => ?_⟩
  set run : ℕ → EuclideanSpace ℝ index := fun step => (gradientStep total rate)^[step] start
  set reach := min wide room with reach_eq
  set size := ‖decayedPart decayed start‖ with size_eq
  have factor_nonneg : 0 ≤ 1 - rate * decay / 2 := by linarith
  have factor_lt : 1 - rate * decay / 2 < 1 := by linarith [mul_pos rate_pos decay_pos]
  rw [mem_ball_iff_norm] at member
  have size_le : size ≤ ‖start - center‖ := by
    have shift : decayedPart decayed start = decayedPart decayed (start - center) := by
      rw [map_sub, center_zero, sub_zero]
    rw [size_eq, shift]
    exact norm_decayedPart_le _
  have update (step : ℕ) : run (step + 1) = run step -
      rate • (gradient plain (run step) + decay • decayedPart decayed (run step)) := by
    simp only [run, Function.iterate_succ_apply', gradientStep, decomposed]
  have stays (step : ℕ) : ‖run step - start‖ ≤ 3 * (size - ‖decayedPart decayed (run step)‖) ∧
      ‖decayedPart decayed (run step)‖ ≤ (1 - rate * decay / 2) ^ step * size ∧
        run step ∈ Metric.ball center reach := by
    induction step with
    | zero =>
      refine ⟨by simp [run, size_eq], by simp [run, size_eq], ?_⟩
      rw [mem_ball_iff_norm]
      change ‖start - center‖ < reach
      linarith [norm_nonneg (start - center)]
    | succ step induct =>
      obtain ⟨moved, shrunk, inside⟩ := induct
      have both := decayed_step_le rate_pos.le small (slope_le (Metric.ball_subset_ball
        (min_le_left wide room) inside))
      rw [← update] at both
      have far : ‖run (step + 1) - start‖ ≤
          3 * (size - ‖decayedPart decayed (run (step + 1))‖) := by
        have triangle := norm_add_le (run (step + 1) - run step) (run step - start)
        rw [sub_add_sub_cancel] at triangle
        linarith [both.2]
      refine ⟨far, both.1.trans ?_, ?_⟩
      · rw [pow_succ', mul_assoc]
        exact mul_le_mul_of_nonneg_left shrunk factor_nonneg
      · rw [mem_ball_iff_norm]
        have triangle := norm_add_le (run (step + 1) - start) (start - center)
        rw [sub_add_sub_cancel] at triangle
        linarith [norm_nonneg (decayedPart decayed (run (step + 1)))]
  refine ⟨fun step => Metric.ball_subset_ball (min_le_right wide room) (stays step).2.2, ?_⟩
  have cauchy : CauchySeq run := by
    refine cauchySeq_of_le_geometric _ (3 * size) factor_lt fun step => ?_
    have both := (decayed_step_le rate_pos.le small (slope_le (Metric.ball_subset_ball
      (min_le_left wide room) (stays step).2.2))).2
    rw [← update] at both
    rw [dist_comm, dist_eq_norm]
    nlinarith [(stays step).2.1, norm_nonneg (decayedPart decayed (run (step + 1)))]
  obtain ⟨limit, converges⟩ := cauchySeq_tendsto_of_complete cauchy
  refine ⟨limit, ?_, converges⟩
  have vanishes : Tendsto (fun step => decayedPart decayed (run step)) atTop (𝓝 0) := by
    refine squeeze_zero_norm (fun step => (stays step).2.1) ?_
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one factor_nonneg factor_lt).mul_const size
  exact tendsto_nhds_unique (((decayedPart decayed).continuous.tendsto limit).comp converges)
    vanishes

/-! The witness: the loss `0` and two weights of which the first is decayed. -/

example := exists_basin (decayed := fun entry : Fin 2 => entry = 0) (plain := fun _ => 0)
  (total := fun other => 0 + 1 / 2 * ∑ entry : Fin 2, if entry = 0 then other entry ^ 2 else 0)
  contDiff_const one_pos (fun point => by
    simpa using (hasGradientAt_decay (decayed := fun entry : Fin 2 => entry = 0) 1 point).gradient)
  (fun point _ => gradient_const point 0) (center := 0) (map_zero _)
  (by simp [show gradient (fun _ : EuclideanSpace ℝ (Fin 2) => (0 : ℝ)) = fun _ => 0 from
    funext fun point => gradient_const point 0]) one_pos

example := decayed_step_le (decayed := fun entry : Fin 2 => entry = 0) (rate := 1) (decay := 1)
  zero_le_one (by norm_num) (point := 0) (slope := 0) (by simp)

example := exists_slope_le (decayed := fun entry : Fin 2 => entry = 0) (plain := fun _ => 0)
  contDiff_const (fun point _ => gradient_const point 0) (center := 0) (map_zero _)
  (by simp [show gradient (fun _ : EuclideanSpace ℝ (Fin 2) => (0 : ℝ)) = fun _ => 0 from
    funext fun point => gradient_const point 0]) one_pos

end Transformer.CapriMilli.Wide
