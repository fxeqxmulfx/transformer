module

public import Transformer.Landscape.SaddleAvoidance.GradientDescent
public import Transformer.Landscape.SaddleAvoidance.LevelParabola
public import Mathlib.Analysis.Calculus.ContDiff.Deriv
public import Mathlib.Analysis.Calculus.Deriv.Shift

/-!
# Saddle avoidance — how large a step may be, when the loss bends little on a sublevel set

The steps of `mapsTo_gradientStep_sublevel` need a bound of the second derivative in a neighbourhood
of a sublevel set and a bound of the gradient. Here the sublevel set alone is enough. Go from a
point in a direction in which the loss falls. As long as it stays below the level, its second
derivative along the ray is at most `bend` times the squared speed. So it stays below a parabola
(`le_parabola_of_level`), and until the parabola is back at its start the ray cannot leave the
sublevel set.

* `BendsAtMost`: the second derivative along every line through the sublevel set is at most `bend`.
* `step_le_of_ray`: one step in any direction in which the loss falls, when the bend is bounded only
  between its ends.
* `gradientStep_le_of_ray`: the same for a step against the gradient, with `rate * bend ≤ 2`.
* `gradientStep_le_of_level`: a gradient step with `rate * bend ≤ 2` from a point of the sublevel
  set lowers the loss by at least `rate * (1 - rate * bend / 2) * ‖gradient‖²`.

`LevelRun` puts such steps one after another.
-/

@[expose] public section

open Set

namespace Transformer.Landscape.SaddleAvoidance

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {loss : E → ℝ}
  {level bend rate : ℝ} {point direction : E}

/-- **At every point of the sublevel set the loss bends at most by `bend`** in every direction: the
second derivative along a line is at most `bend` times the squared speed. -/
def BendsAtMost (loss : E → ℝ) (level bend : ℝ) : Prop :=
  ∀ point, loss point ≤ level → ∀ direction,
    deriv (deriv fun time : ℝ => loss (point + time • direction)) 0 ≤ bend * ‖direction‖ ^ 2

lemma BendsAtMost.mono (bends : BendsAtMost loss level bend) {lower : ℝ} (le : lower ≤ level) :
    BendsAtMost loss lower bend := fun point low => bends point (low.trans le)

variable [CompleteSpace E]

/-- **One step in a direction in which the loss falls**, along a ray on which it bends little. Only
the points between the two ends count, and only those with a loss of at most `level`. The step may
be so long that the bound on the right is the loss at the start again. -/
theorem step_le_of_ray (smooth : ContDiff ℝ 2 loss) (rate_nonneg : 0 ≤ rate)
    (down : inner ℝ (gradient loss point) direction < 0)
    (short : rate * (bend * ‖direction‖ ^ 2) ≤ -2 * inner ℝ (gradient loss point) direction)
    (low : loss point ≤ level)
    (bends : ∀ time ∈ Icc 0 rate, loss (point + time • direction) ≤ level →
      deriv (deriv fun later : ℝ => loss (point + time • direction + later • direction)) 0 ≤
        bend * ‖direction‖ ^ 2) :
    loss (point + rate • direction) ≤ loss point + rate * inner ℝ (gradient loss point) direction +
      rate ^ 2 * bend / 2 * ‖direction‖ ^ 2 := by
  have line : ContDiff ℝ 2 fun time : ℝ => loss (point + time • direction) :=
    smooth.comp (contDiff_const.add (contDiff_id.smul contDiff_const))
  have slopes : ContDiff ℝ 1 (deriv fun time : ℝ => loss (point + time • direction)) :=
    line.deriv' (n := 1)
  have move : HasDerivAt (fun time : ℝ => point + time • direction) direction 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add point
  set pull := -inner ℝ (gradient loss point) direction with pull_eq
  have pull_pos : 0 < pull := neg_pos.mpr down
  have falls : deriv (fun time : ℝ => loss (point + time • direction)) 0 = -pull := by
    refine (((smooth.differentiable two_ne_zero point).hasGradientAt.hasFDerivAt
      |>.comp_hasDerivAt_of_eq (0 : ℝ) move (by simp)).deriv).trans ?_
    rw [InnerProductSpace.toDual_apply_apply, pull_eq, neg_neg]
  have same : bend * ‖direction‖ ^ 2 / pull * pull = bend * ‖direction‖ ^ 2 :=
    div_mul_cancel₀ _ pull_pos.ne'
  have h := le_parabola_of_level (level := level) (bend := bend * ‖direction‖ ^ 2 / pull)
    (last := rate) (fun time => (line.differentiable two_ne_zero time).hasDerivAt)
    (fun time => (slopes.differentiable one_ne_zero time).hasDerivAt) (by simpa using low) falls
    pull_pos (fun time inside under => by
      have here := bends time inside under
      have shift : (fun later : ℝ => loss (point + time • direction + later • direction)) =
          fun later => loss (point + (time + later) • direction) :=
        funext fun later => by rw [add_smul, add_assoc]
      have once : deriv (fun later : ℝ => loss (point + (time + later) • direction)) =
          fun later => deriv (fun moment : ℝ => loss (point + moment • direction)) (time + later) :=
        funext fun later =>
          deriv_comp_const_add (fun moment : ℝ => loss (point + moment • direction)) time later
      rw [shift, once, deriv_comp_const_add, add_zero] at here
      rwa [same]) rate_nonneg (by
        rw [mul_div_assoc', div_le_iff₀ pull_pos]
        linarith)
  simp only [zero_smul, add_zero] at h
  have whole : pull * rate * (1 - rate * (bend * ‖direction‖ ^ 2 / pull) / 2) =
      pull * rate - rate ^ 2 * (bend * ‖direction‖ ^ 2 / pull * pull) / 2 := by ring
  rw [whole, same] at h
  linarith

/-- **One step against the gradient, along a ray on which the loss bends little.** -/
theorem gradientStep_le_of_ray (smooth : ContDiff ℝ 2 loss) (rate_nonneg : 0 ≤ rate)
    (rate_le : rate * bend ≤ 2) (low : loss point ≤ level)
    (bends : ∀ time ∈ Icc 0 rate, loss (gradientStep loss time point) ≤ level →
      deriv (deriv fun later : ℝ => loss (gradientStep loss time point +
        later • -gradient loss point)) 0 ≤ bend * ‖gradient loss point‖ ^ 2) :
    loss (gradientStep loss rate point) ≤
      loss point - rate * (1 - rate * bend / 2) * ‖gradient loss point‖ ^ 2 := by
  by_cases still : gradient loss point = 0
  · simp [gradientStep, still]
  have stepped (time : ℝ) : gradientStep loss time point = point + time • -gradient loss point := by
    rw [gradientStep, sub_eq_add_neg, ← smul_neg]
  have slope : inner ℝ (gradient loss point) (-gradient loss point) =
      -‖gradient loss point‖ ^ 2 := by
    rw [inner_neg_right, real_inner_self_eq_norm_sq]
  have pull_pos : 0 < ‖gradient loss point‖ ^ 2 := by positivity
  simp only [stepped] at bends ⊢
  have h := step_le_of_ray (bend := bend) smooth rate_nonneg (by rw [slope]; linarith) (by
    rw [slope, norm_neg]
    nlinarith) low (by simpa only [norm_neg] using bends)
  rw [slope, norm_neg] at h
  linarith

/-- **One step from the sublevel set.** The step may be as long as `2 / bend`. -/
theorem gradientStep_le_of_level (smooth : ContDiff ℝ 2 loss)
    (bends : BendsAtMost loss level bend) (rate_nonneg : 0 ≤ rate) (rate_le : rate * bend ≤ 2)
    (low : loss point ≤ level) :
    loss (gradientStep loss rate point) ≤
      loss point - rate * (1 - rate * bend / 2) * ‖gradient loss point‖ ^ 2 :=
  gradientStep_le_of_ray smooth rate_nonneg rate_le low fun time _ under => by
    simpa only [norm_neg] using bends _ under (-gradient loss point)

/-- The loss `‖point‖² / 2` on the line bends by `1` everywhere. -/
lemma bendsAtMost_half_mul_norm_sq (level : ℝ) :
    BendsAtMost (fun point : ℝ => (1 / 2 : ℝ) * ‖point‖ ^ 2) level 1 := by
  intro point _ direction
  have once : deriv (fun time : ℝ => (1 / 2 : ℝ) * ‖point + time • direction‖ ^ 2) =
      fun time => (point + time * direction) * direction := funext fun time => by
    simp only [Real.norm_eq_abs, sq_abs, smul_eq_mul]
    refine HasDerivAt.deriv ?_
    convert ((((hasDerivAt_id' time).mul_const direction).const_add point).fun_pow 2).const_mul
      (1 / 2 : ℝ) using 1
    simp
    ring
  rw [once, (((hasDerivAt_id' (0 : ℝ)).mul_const direction).const_add point |>.mul_const
    direction).deriv, Real.norm_eq_abs, sq_abs]
  linarith [sq direction]

/-- One step on the line with the rate `3 / 2`, from `1` to `-1 / 2`. -/
example := gradientStep_le_of_level (loss := fun point : ℝ => (1 / 2 : ℝ) * ‖point‖ ^ 2)
  (point := 1) (rate := 3 / 2) (by simp only [Real.norm_eq_abs, sq_abs]; fun_prop)
  (bendsAtMost_half_mul_norm_sq (1 / 2)) (by norm_num) (by norm_num) (by norm_num)

end Transformer.Landscape.SaddleAvoidance
