module

public import Mathlib.Analysis.Calculus.ContDiff.RCLike
public import Mathlib.Analysis.Calculus.MeanValue
public import Transformer.TwoBases.TableAtRest.Descent

/-!
# A layer at rest with a box of four units is at a strict saddle

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3. `TurnTable.lean`
shows that a box of four units, two of which write the same, is at no local minimum unless the other
two write opposite functions. If the layer is at rest, the fall from there is of the second order.

* `exists_quadratic_bound`: a function with two continuous derivatives is below its tangent plus a
  multiple of the square of the step.
* `falls_from_box`: from a layer at rest with such a box loss plus decay falls, along a way through
  the layers, at least as a positive multiple of the square of the way's parameter.

That from almost every start gradient flow does not end at such a layer is `AlmostNever.lean`. How long
it stays near one is not said.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology

/-- **A smooth function is near its tangent up to the square of the step.** -/
lemma exists_quadratic_bound {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {function : E → ℝ}
    {point : E} (smooth : ContDiffAt ℝ 2 function point) : ∃ bend : ℝ, 0 ≤ bend ∧
      ∀ᶠ step in 𝓝 (0 : E), function (point + step) ≤
        function point + fderiv ℝ function point step + bend * ‖step‖ ^ 2 := by
  obtain ⟨bend, near, member, lipschitz⟩ := (smooth.fderiv_right (m := 1) (by norm_num)).exists_lipschitzOnWith
  obtain ⟨radius, positive, inside⟩ := Metric.mem_nhds_iff.mp (inter_mem member
    ((smooth.eventually (by simp)).mono fun place h => h.differentiableAt (by norm_num)))
  refine ⟨bend, bend.2, ?_⟩
  filter_upwards [Metric.ball_mem_nhds (0 : E) positive] with step small
  have length : ‖step‖ < radius := by simpa using small
  have within : ∀ place ∈ Metric.closedBall point ‖step‖, place ∈ Metric.ball point radius :=
    fun place h => (Metric.mem_closedBall.mp h).trans_lt length
  have h := (convex_closedBall point ‖step‖).norm_image_sub_le_of_norm_fderiv_le'
    (f := function) (φ := fderiv ℝ function point) (C := bend * ‖step‖) (x := point)
    (y := point + step) (fun place h => (inside (within place h)).2) (fun place h => by
      refine (lipschitz.norm_sub_le (inside (within place h)).1
        (inside (Metric.mem_ball_self positive)).1).trans ?_
      exact mul_le_mul_of_nonneg_left (mem_closedBall_iff_norm.mp h) bend.2)
    (Metric.mem_closedBall_self (norm_nonneg _)) (by simp)
  rw [add_sub_cancel_left] at h
  have upper := (abs_le.mp h).2
  linarith

variable {k G : Type*} [DecidableEq k]

/-- The way on which the two units turn at one speed and part at another. -/
lemma differentiable_turned [Fintype k] [Fintype G] (weights : Weights k G) (first second : k)
    (direction : G → ℝ) (rate : ℝ) :
    Differentiable ℝ fun place : ℝ => turned weights first second direction (place, rate * place) := by
  unfold turned
  refine (differentiable_pi.mpr fun j => differentiable_pi.mpr fun x => ?_).prodMk
    ((differentiable_pi.mpr fun j => differentiable_pi.mpr fun x => ?_).prodMk
      (differentiable_pi.mpr fun j => differentiable_pi.mpr fun x => ?_)) <;>
    split_ifs <;> fun_prop

variable [Fintype k] [Fintype G] {loss : Scores G → ℝ} {decay : ℝ}
  {weights : Weights k G}

/-- At rest the slope of the loss along what a unit writes is held by the decay. -/
lemma IsRestPoint.slope_out (rest : IsRestPoint loss decay weights) (unit : k) (direction : G → ℝ) :
    fderiv ℝ loss (layerScores weights)
        (unitProduct (weights.1 unit) (weights.2.1 unit) direction) =
      -(decay * ∑ q, weights.2.2 unit q * direction q) := by
  have h := rest (0, 0, fun j => if j = unit then direction else 0)
  have scores : movedScores weights (0, 0, fun j => if j = unit then direction else 0) =
      unitProduct (weights.1 unit) (weights.2.1 unit) direction := by
    ext x c q
    simp only [movedScores, unitProduct]
    rw [Fintype.sum_eq_single unit fun j other => by simp [other]]
    simp
  have squares : weightsPairing weights (0, 0, fun j => if j = unit then direction else 0) =
      ∑ q, weights.2.2 unit q * direction q := by
    simp only [weightsPairing]
    rw [Fintype.sum_eq_single unit fun j other => by simp [other]]
    simp
  rw [scores, squares] at h
  linarith

/-- **From a layer at rest with a box of four units loss plus decay falls in the second order.** The
units `first` and `second` write the same, `third` reads as `first` of `x` and as `second` of `c`,
`fourth` the other way round, and what these two write does not add up to zero. The loss has two
continuous derivatives at the scores. Then there is a way through the layers that starts at this one
with a velocity, and on which loss plus decay is lower by at least `fall` times the square of the
parameter, for all small values of it, with a positive `fall`.

So the second derivative of loss plus decay is negative in some direction: the layer is at a strict
saddle (`HasBox.isStrictSaddle`). How fast a descent leaves it is not said. -/
theorem falls_from_box (smooth : ContDiffAt ℝ 2 loss (layerScores weights)) (decays : 0 < decay)
    (rest : IsRestPoint loss decay weights) {first second third fourth : k} (apart : first ≠ second)
    (same : weights.2.2 first = weights.2.2 second) (third_left : weights.1 third = weights.1 first)
    (third_right : weights.2.1 third = weights.2.1 second)
    (fourth_left : weights.1 fourth = weights.1 second)
    (fourth_right : weights.2.1 fourth = weights.2.1 first)
    (uneven : ∃ q, weights.2.2 third q + weights.2.2 fourth q ≠ 0) :
    ∃ way : ℝ → Weights k G, Differentiable ℝ way ∧ way 0 = weights ∧ ∃ fall > 0,
      ∀ᶠ place in 𝓝 (0 : ℝ),
        objective loss decay (way place) ≤ objective loss decay weights - fall * place ^ 2 := by
  set together : G → ℝ := fun q => weights.2.2 third q + weights.2.2 fourth q with together_def
  set slope := fderiv ℝ loss (layerScores weights) with slope_def
  set squares := ∑ q, together q ^ 2 with squares_def
  have squares_pos : 0 < squares := by
    obtain ⟨q, other⟩ := uneven
    exact sum_pos' (fun _ _ => sq_nonneg _) ⟨q, mem_univ q, by positivity⟩
  set own := unitProduct (weights.1 first) (weights.2.1 first) together -
    unitProduct (weights.1 second) (weights.2.1 second) together with own_def
  set crossed := unitProduct (weights.1 first) (weights.2.1 second) together +
    unitProduct (weights.1 second) (weights.2.1 first) together with crossed_def
  have own_slope : slope own = 0 := by
    rw [own_def, map_sub, rest.slope_out, rest.slope_out, same, sub_self]
  have crossed_slope : slope crossed = -(decay * squares) := by
    have one := rest.slope_out third together
    have two := rest.slope_out fourth together
    rw [third_left, third_right] at one
    rw [fourth_left, fourth_right] at two
    have split : squares = ∑ q, weights.2.2 third q * together q +
        ∑ q, weights.2.2 fourth q * together q := by
      rw [squares_def, ← sum_add_distrib]
      exact sum_congr rfl fun q _ => by rw [together_def]; ring
    rw [crossed_def, map_add, one, two, split]
    ring
  obtain ⟨bend, bend_nonneg, near⟩ := exists_quadratic_bound smooth
  set most := bend * (‖own‖ + ‖crossed‖) ^ 2 + decay * squares with most_def
  have most_pos : 0 < most := by positivity
  set rate := decay * squares / (2 * most) with rate_def
  have rate_pos : 0 < rate := by positivity
  refine ⟨fun place => turned weights first second together (place, rate * place),
    differentiable_turned weights first second together rate,
    by simpa using turned_zero weights first second together, rate * (decay * squares) / 2,
    by positivity, ?_⟩
  have moved : Tendsto (fun place : ℝ => (rate * place) •
      turnedSlope weights first second together place) (𝓝 0) (𝓝 0) := by
    have h : Continuous fun place : ℝ => (rate * place) •
        turnedSlope weights first second together place := by
      unfold turnedSlope
      fun_prop
    simpa using h.tendsto 0
  have sine : ∀ᶠ place in 𝓝 (0 : ℝ), place ^ 2 ≤ place * Real.sin (2 * place) := by
    have inner : HasDerivAt (fun place : ℝ => Real.sin (2 * place)) 2 0 := by
      have h := (((hasDerivAt_id (0 : ℝ)).const_mul 2).sin)
      simpa using h
    filter_upwards [inner.isLittleO.def one_pos] with place h
    simp only [mul_zero, Real.sin_zero, sub_zero, smul_eq_mul, Real.norm_eq_abs, one_mul] at h
    have product := (abs_mul place (Real.sin (2 * place) - place * 2)).le.trans
      (mul_le_mul_of_nonneg_left h (abs_nonneg place))
    rw [abs_mul_abs_self] at product
    linarith [(abs_le.mp product).1]
  filter_upwards [moved.eventually near, sine] with place tangent wave
  have length : ‖turnedSlope weights first second together place‖ ≤ ‖own‖ + ‖crossed‖ := by
    refine (norm_add_le _ _).trans (add_le_add ?_ ?_) <;> rw [norm_smul, Real.norm_eq_abs]
    · exact mul_le_of_le_one_left (norm_nonneg _) (Real.abs_cos_le_one _)
    · exact mul_le_of_le_one_left (norm_nonneg _) (Real.abs_sin_le_one _)
  have steep : slope (turnedSlope weights first second together place) =
      -(Real.sin (2 * place) * (decay * squares)) := by
    change slope (Real.cos (2 * place) • own + Real.sin (2 * place) • crossed) = _
    rw [map_add, map_smul, map_smul, own_slope, crossed_slope, smul_eq_mul, smul_eq_mul]
    ring
  rw [map_smul, steep, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, smul_eq_mul] at tangent
  have curved := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) length 2)
    (mul_nonneg bend_nonneg (sq_nonneg (rate * place)))
  have falls := mul_le_mul_of_nonneg_left wave (by positivity : 0 ≤ rate * (decay * squares))
  have half : rate * most = decay * squares / 2 := by
    rw [rate_def]
    field_simp
  have bends : (rate * place) ^ 2 * most = rate * (decay * squares) / 2 * place ^ 2 := by
    linear_combination rate * place ^ 2 * half
  rw [objective, objective, scores_turned apart same, squares_turned apart same]
  rw [most_def] at bends
  linarith

end Transformer.TwoBases.TableAtRest
