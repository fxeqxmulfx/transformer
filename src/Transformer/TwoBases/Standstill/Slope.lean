module

public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Transformer.TwoBases.Standstill.Near

/-!
# A change that does not use the three numbers together feels only the guess

Source: `experiments/capri_milli_convergence/task.md`, hypothesis A: "The standstill is a saddle.
The answer hangs on `a`, `b` and `c` together, so near the start no single one of the network's
parts has a slope to follow."

* `hasDerivAt_taskLoss_sub_guessLoss`: along any path of scores the loss moves as the loss against
  the guess does, less the signal in the velocity of the scores.
* `hasDerivAt_taskLoss_iff_of_lacksJointUse`: when that velocity does not use `a`, `b` and `c`
  together, the two losses have the same derivative. To first order such a change is worth to the
  network what it would be worth with labels drawn from the guess. That may be much: nothing here
  says that the derivative is `0`.
* `hasFDerivAt_signal_of_lacksJointUse`: the same for scores that depend on many weights.

`OnePart` has a network with such changes.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer fact97)

attribute [local instance] fact97

/-- The signal is a sum over the scores, so its derivative is the signal of the velocity. -/
lemma hasDerivAt_signal {path : ℝ → Question → ZMod 97 → ℝ} {velocity : Question → ZMod 97 → ℝ}
    {time : ℝ} (moves : ∀ question candidate,
      HasDerivAt (fun moment => path moment question candidate)
        (velocity question candidate) time) :
    HasDerivAt (fun moment => signal (path moment)) (signal velocity) time :=
  HasDerivAt.fun_sum fun question _ => HasDerivAt.fun_sum fun candidate _ =>
    (moves question candidate).const_mul _

/-- **The loss moves as the loss against the guess, less the signal in the velocity.** -/
theorem hasDerivAt_taskLoss_sub_guessLoss {path : ℝ → Question → ZMod 97 → ℝ}
    {velocity : Question → ZMod 97 → ℝ} {time : ℝ} (moves : ∀ question candidate,
      HasDerivAt (fun moment => path moment question candidate)
        (velocity question candidate) time) :
    HasDerivAt (fun moment => taskLoss (path moment) - guessLoss (path moment))
      (-(signal velocity / 903264)) time := by
  have difference : (fun moment => taskLoss (path moment) - guessLoss (path moment)) =
      fun moment => -(signal (path moment) / 903264) := by
    funext moment
    rw [taskLoss_eq]
    ring
  rw [difference]
  exact ((hasDerivAt_signal moves).div_const _).neg

/-- A weighted sum does not move when the weighted sum of the changes is `0` in every direction. -/
lemma hasFDerivAt_sum_of_forall_eq_zero {E index other : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] [Fintype index] [Fintype other] {factor : index → other → ℝ}
    {scores : E → index → other → ℝ} {point : E}
    (smooth : ∀ place next, DifferentiableAt ℝ (fun near => scores near place next) point)
    (nothing : ∀ direction, ∑ place, ∑ next, factor place next *
      fderiv ℝ (fun near => scores near place next) point direction = 0) :
    HasFDerivAt (fun near => ∑ place, ∑ next, factor place next * scores near place next)
      (0 : E →L[ℝ] ℝ) point := by
  have total := HasFDerivAt.fun_sum fun place (_ : place ∈ univ) =>
    HasFDerivAt.fun_sum fun next (_ : next ∈ univ) =>
      (smooth place next).hasFDerivAt.const_mul (factor place next)
  refine total.congr_fderiv (ContinuousLinearMap.ext fun direction => ?_)
  simpa using nothing direction

/-- **The signal does not move when no change of the scores uses `a`, `b` and `c` together**, for
scores that depend on any number of weights. -/
theorem hasFDerivAt_signal_of_lacksJointUse {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {scores : E → Question → ZMod 97 → ℝ} {point : E} (smooth : ∀ question candidate,
      DifferentiableAt ℝ (fun other => scores other question candidate) point)
    (lacks : ∀ direction, LacksJointUse fun question candidate =>
      fderiv ℝ (fun other => scores other question candidate) point direction) :
    HasFDerivAt (fun other => signal (scores other)) (0 : E →L[ℝ] ℝ) point :=
  hasFDerivAt_sum_of_forall_eq_zero smooth fun direction => signal_eq_zero (lacks direction)

/-- **A change that does not use `a`, `b` and `c` together feels only the guess**: if the scores
move with such a velocity, the loss has the derivative that it would have with labels drawn from the
guess of the standstill, and has one when that has. The scores themselves may be any. -/
theorem hasDerivAt_taskLoss_iff_of_lacksJointUse {path : ℝ → Question → ZMod 97 → ℝ}
    {velocity : Question → ZMod 97 → ℝ} {time slope : ℝ} (moves : ∀ question candidate,
      HasDerivAt (fun moment => path moment question candidate) (velocity question candidate) time)
    (lacks : LacksJointUse velocity) :
    HasDerivAt (fun moment => taskLoss (path moment)) slope time ↔
      HasDerivAt (fun moment => guessLoss (path moment)) slope time := by
  have difference := hasDerivAt_taskLoss_sub_guessLoss moves
  rw [signal_eq_zero lacks, zero_div, neg_zero] at difference
  refine ⟨fun task => ?_, fun guessed => ?_⟩
  · simpa using task.fun_sub difference
  · simpa using difference.fun_add guessed

/-! The witnesses: scores that grow in proportion to the labels, or to those of the
standstill. -/

example := hasDerivAt_taskLoss_sub_guessLoss (time := 1) (path := fun level question candidate =>
    level * label question candidate) (fun question candidate => by
      simpa using (hasDerivAt_id (1 : ℝ)).mul_const (label question candidate))

example := hasFDerivAt_signal_of_lacksJointUse (point := (1 : ℝ))
  (scores := fun level => levelScores level)
  (fun question candidate => by unfold levelScores; split_ifs <;> fun_prop)
  fun direction => ⟨0, fun numerator summand candidate => fderiv ℝ (fun level =>
    levelScores level ((numerator, 1), summand) candidate) 1 direction, 0,
      fun question candidate => by simp [levelScores]⟩

example (slope : ℝ) :=
  hasDerivAt_taskLoss_iff_of_lacksJointUse (slope := slope) (path := fun level question candidate =>
    level * levelScores 1 question candidate) (fun question candidate => by
      simpa using (hasDerivAt_id (1 : ℝ)).mul_const (levelScores 1 question candidate))
    (lacksJointUse_levelScores 1)

end Transformer.TwoBases.Standstill
