module

public import Mathlib.Analysis.Calculus.Deriv.Slope
public import Mathlib.Analysis.Calculus.LocalExtr.Basic
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.Deriv.Mul

/-!
# A much wider Capri-Milli, all weights trained together: points where a loss rests

Gradient descent from almost every start converges only to critical points that are not strict
saddles (`Landscape.SaddleAvoidance`). `RestsAt loss point` says the same without derivatives: near
the point the loss is below its value there by less than any multiple of the squared distance. For a
`C²` loss the two are equivalent (`JointCritical.lean`). The second form passes to any part of the weights
with the others held fixed (`RestsAt.of_embed`), and along a line it gives the two tests that the
stage of the last block needs:

* the derivative along the line is `0` (`RestsAt.deriv_eq_zero`);
* if the loss along the line is a function of the squared step, the derivative of that function at
  `0` is not negative (`RestsAt.deriv_square_nonneg`).

The definition is chosen here; "second-order critical point" is the usual name in the literature on
strict saddles, `def:strict_saddle` of arXiv:1710.07406.
-/

@[expose] public section

open Filter Topology

namespace Transformer.CapriMilli.Wide

/-- The loss falls below its value at the point by less than any multiple of the squared distance. -/
def RestsAt {weights : Type*} [NormedAddCommGroup weights] (loss : weights → ℝ) (point : weights) :
    Prop :=
  ∀ slack > 0, ∀ᶠ other in 𝓝 point, loss point ≤ loss other + slack * ‖other - point‖ ^ 2

section Lines

variable {weights : Type*} [NormedAddCommGroup weights] {loss : weights → ℝ} {point : weights}

/-- A loss that rests at a point rests there on any part of the weights that keeps distances from
the point, the others held fixed. -/
theorem RestsAt.of_embed {part : Type*} [NormedAddCommGroup part] (rests : RestsAt loss point)
    (embed : part → weights) {start : part} (at_start : embed start = point)
    (distance : ∀ other, ‖embed other - point‖ = ‖other - start‖) :
    RestsAt (fun other => loss (embed other)) start := by
  intro slack slack_pos
  have continuous : Tendsto embed (𝓝 start) (𝓝 point) := by
    rw [tendsto_iff_norm_sub_tendsto_zero]
    simp only [distance]
    exact (tendsto_iff_norm_sub_tendsto_zero (f := fun other : part => other)).1 tendsto_id
  filter_upwards [continuous.eventually (rests slack slack_pos)] with other near
  rw [at_start, ← distance]
  exact near

/-- Adding a constant changes nothing. -/
theorem RestsAt.of_add_const {other : weights → ℝ} (rests : RestsAt loss point) (constant : ℝ)
    (same : ∀ weight, loss weight = other weight + constant) : RestsAt other point := by
  intro slack slack_pos
  filter_upwards [rests slack slack_pos] with weight near
  rw [same, same] at near
  linarith

variable [NormedSpace ℝ weights] {direction : weights} {derivative : ℝ}

theorem RestsAt.along_line (rests : RestsAt loss point) (direction : weights) {slack : ℝ}
    (slack_pos : 0 < slack) : ∀ᶠ time : ℝ in 𝓝 0,
      loss point ≤ loss (point + time • direction) + slack * (time ^ 2 * ‖direction‖ ^ 2) := by
  have continuous : Tendsto (fun time : ℝ => point + time • direction) (𝓝 0) (𝓝 point) := by
    have line : Continuous fun time : ℝ => point + time • direction := by fun_prop
    simpa using line.tendsto 0
  filter_upwards [continuous.eventually (rests slack slack_pos)] with time near
  rwa [add_sub_cancel_left, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs] at near

/-- **First-order test.** -/
theorem RestsAt.deriv_eq_zero (rests : RestsAt loss point)
    (derived : HasDerivAt (fun time : ℝ => loss (point + time • direction)) derivative 0) :
    derivative = 0 := by
  have square : HasDerivAt (fun time : ℝ => 1 * (time ^ 2 * ‖direction‖ ^ 2)) 0 0 := by
    simpa using (((hasDerivAt_id (0 : ℝ)).fun_pow 2).mul_const (‖direction‖ ^ 2)).const_mul 1
  have least : IsLocalMin (fun time : ℝ => loss (point + time • direction) +
      1 * (time ^ 2 * ‖direction‖ ^ 2)) 0 := by
    filter_upwards [rests.along_line direction one_pos] with time near
    simpa using near
  simpa using least.hasDerivAt_eq_zero (derived.add square)

/-- **Second-order test**, for a line along which the loss is a function of the squared step. -/
theorem RestsAt.deriv_square_nonneg {profile : ℝ → ℝ} (rests : RestsAt loss point)
    (square : ∀ time : ℝ, loss (point + time • direction) = profile (time ^ 2))
    (derived : HasDerivAt profile derivative 0) : 0 ≤ derivative := by
  refine le_of_forall_pos_le_add fun slack slack_pos => ?_
  have scaled : 0 < slack / (‖direction‖ ^ 2 + 1) := by positivity
  have quotient := (hasDerivAt_iff_tendsto_slope.1
    (derived.add ((hasDerivAt_id (0 : ℝ)).mul_const slack))).mono_left
      (nhdsGT_le_nhdsNE (0 : ℝ))
  rw [one_mul] at quotient
  refine ge_of_tendsto quotient ?_
  have root : Tendsto (fun time : ℝ => √time) (𝓝[>] 0) (𝓝 0) :=
    ((Real.continuous_sqrt.tendsto 0).mono_left nhdsWithin_le_nhds).trans_eq (by simp)
  filter_upwards [root.eventually (rests.along_line direction scaled), self_mem_nhdsWithin]
    with time near positive
  have at_zero := square 0
  rw [zero_smul, add_zero, zero_pow two_ne_zero] at at_zero
  rw [square, Real.sq_sqrt (Set.mem_Ioi.1 positive).le, at_zero] at near
  have small : slack / (‖direction‖ ^ 2 + 1) * (time * ‖direction‖ ^ 2) ≤ slack * time := by
    rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
    nlinarith [mul_pos slack_pos (Set.mem_Ioi.1 positive), sq_nonneg ‖direction‖]
  rw [slope_def_field, sub_zero]
  refine div_nonneg ?_ (Set.mem_Ioi.1 positive).le
  simp only [Pi.add_apply, id, zero_mul, add_zero]
  linarith

end Lines

/-! The witnesses: `x²` on the line at its minimum, along the direction `1`, where it is the squared
step itself. -/

theorem restsAt_square : RestsAt (fun number : ℝ => number ^ 2) 0 := fun slack slack_pos =>
  Eventually.of_forall fun other => by
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow]
    positivity

example := restsAt_square.of_embed (fun other : ℝ => -other) (start := 0) neg_zero fun other => by
  simp

example := restsAt_square.of_add_const (other := fun number : ℝ => number ^ 2 - 1) 1 fun number =>
  by ring

example := restsAt_square.along_line 1 one_pos

example := restsAt_square.deriv_eq_zero (direction := 1) (derivative := 0) (by
  simpa using (hasDerivAt_id (0 : ℝ)).fun_pow 2)

example := restsAt_square.deriv_square_nonneg (direction := 1) (profile := id) (derivative := 1)
  (fun time => by simp) (hasDerivAt_id 0)

end Transformer.CapriMilli.Wide
