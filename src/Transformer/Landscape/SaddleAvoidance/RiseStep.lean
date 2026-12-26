module

public import Transformer.Landscape.SaddleAvoidance.LevelStep

/-!
# Saddle avoidance — how far a step can raise the loss

`LevelStep` is about steps in a direction in which the loss falls. A step of an optimizer with
batches or with momentum may go the other way. Then the loss still stays below a parabola, as long
as the end of the parabola is below the level up to which the bend is bounded.

* `add_le_of_ray`: one step in any direction, when the bend is bounded only between its ends and
  only where the loss is at most `level`.
* `add_le_of_level`: the same with `BendsAtMost`.
-/

@[expose] public section

open Set

namespace Transformer.Landscape.SaddleAvoidance

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  {loss : E → ℝ} {level bend : ℝ} {point change : E}

/-- **One step in any direction, up or down**, along a ray on which the loss bends little. Only the
points between the two ends count, and only those with a loss of at most `level`. The bound on the
right has to be at most `level` too. -/
theorem add_le_of_ray (smooth : ContDiff ℝ 2 loss) (bend_pos : 0 < bend)
    (low : loss point ≤ level)
    (room : loss point + inner ℝ (gradient loss point) change + bend / 2 * ‖change‖ ^ 2 ≤ level)
    (bends : ∀ time ∈ Icc (0 : ℝ) 1, loss (point + time • change) ≤ level →
      deriv (deriv fun later : ℝ => loss (point + time • change + later • change)) 0 ≤
        bend * ‖change‖ ^ 2) :
    loss (point + change) ≤ loss point + inner ℝ (gradient loss point) change +
      bend / 2 * ‖change‖ ^ 2 := by
  rcases eq_or_ne change 0 with rfl | moves
  · simp
  have line : ContDiff ℝ 2 fun time : ℝ => loss (point + time • change) :=
    smooth.comp (contDiff_const.add (contDiff_id.smul contDiff_const))
  have slopes : ContDiff ℝ 1 (deriv fun time : ℝ => loss (point + time • change)) :=
    line.deriv' (n := 1)
  have move : HasDerivAt (fun time : ℝ => point + time • change) change 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const change).const_add point
  have start : deriv (fun time : ℝ => loss (point + time • change)) 0 =
      inner ℝ (gradient loss point) change :=
    ((smooth.differentiable two_ne_zero point).hasGradientAt.hasFDerivAt
      |>.comp_hasDerivAt_of_eq (0 : ℝ) move (by simp)).deriv
  -- The loss less a line that climbs to the level falls at the start.
  set climb := level - loss point with climb_eq
  set pull := climb - inner ℝ (gradient loss point) change with pull_eq
  have size_pos : 0 < bend * ‖change‖ ^ 2 := by positivity
  have pull_pos : 0 < pull := by linarith
  have same : bend * ‖change‖ ^ 2 / pull * pull = bend * ‖change‖ ^ 2 :=
    div_mul_cancel₀ _ pull_pos.ne'
  have h := le_parabola_of_level (level := loss point) (bend := bend * ‖change‖ ^ 2 / pull)
    (pull := pull) (last := 1) (height := fun time => loss (point + time • change) - climb * time)
    (slope := fun time => deriv (fun time : ℝ => loss (point + time • change)) time - climb)
    (curve := fun time => deriv (deriv fun time : ℝ => loss (point + time • change)) time)
    (fun time => (line.differentiable two_ne_zero time).hasDerivAt.sub
      (by simpa using (hasDerivAt_id time).const_mul climb))
    (fun time => (slopes.differentiable one_ne_zero time).hasDerivAt.sub_const climb)
    (by simp) (by rw [start]; ring) pull_pos (fun time inside under => by
      have below : loss (point + time • change) ≤ level := by
        have := mul_le_of_le_one_right (sub_nonneg.mpr low) inside.2
        linarith
      have here := bends time inside below
      have shift : (fun later : ℝ => loss (point + time • change + later • change)) =
          fun later => loss (point + (time + later) • change) :=
        funext fun later => by rw [add_smul, add_assoc]
      have once : deriv (fun later : ℝ => loss (point + (time + later) • change)) =
          fun later => deriv (fun moment : ℝ => loss (point + moment • change)) (time + later) :=
        funext fun later =>
          deriv_comp_const_add (fun moment : ℝ => loss (point + moment • change)) time later
      rw [shift, once, deriv_comp_const_add, add_zero] at here
      rwa [same]) zero_le_one (by
        rw [one_mul, div_le_iff₀ pull_pos]
        linarith)
  simp only [one_smul, zero_smul, add_zero, mul_zero, sub_zero, mul_one, one_mul] at h
  have whole : pull * (1 - bend * ‖change‖ ^ 2 / pull / 2) =
      pull - bend * ‖change‖ ^ 2 / pull * pull / 2 := by ring
  rw [whole, same] at h
  linarith

/-- **One step in any direction from the sublevel set**, if the parabola ends in it. -/
theorem add_le_of_level (smooth : ContDiff ℝ 2 loss) (bends : BendsAtMost loss level bend)
    (bend_pos : 0 < bend) (low : loss point ≤ level)
    (room : loss point + inner ℝ (gradient loss point) change + bend / 2 * ‖change‖ ^ 2 ≤ level) :
    loss (point + change) ≤ loss point + inner ℝ (gradient loss point) change +
      bend / 2 * ‖change‖ ^ 2 :=
  add_le_of_ray smooth bend_pos low room fun _ _ under => bends _ under change

/-- A step on the line from `1 / 2` up to `1`, with the loss `‖point‖² / 2` and the level
`1 / 2`. -/
example := add_le_of_level (loss := fun point : ℝ => (1 / 2 : ℝ) * ‖point‖ ^ 2) (level := 1 / 2)
  (point := 1 / 2) (change := 1 / 2) (by simp only [Real.norm_eq_abs, sq_abs]; fun_prop)
  (bendsAtMost_half_mul_norm_sq _) one_pos (by norm_num) (by
    have slope : gradient (fun point : ℝ => (1 / 2 : ℝ) * ‖point‖ ^ 2) (1 / 2) = 1 / 2 := by
      have h : HasDerivAt (fun point : ℝ => (1 / 2 : ℝ) * ‖point‖ ^ 2) (1 / 2) (1 / 2) := by
        simp only [Real.norm_eq_abs, sq_abs]
        convert (hasDerivAt_pow 2 (1 / 2 : ℝ)).const_mul (1 / 2 : ℝ) using 1
        norm_num
      exact h.hasGradientAt'.gradient
    rw [slope]
    norm_num [Real.norm_eq_abs])

end Transformer.Landscape.SaddleAvoidance
