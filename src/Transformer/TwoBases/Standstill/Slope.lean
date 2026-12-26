module

public import Transformer.TwoBases.Standstill.Floor
public import Transformer.TwoBases.SelfFound.ForcedNetwork

/-!
# One part alone has no slope to follow

Source: `experiments/capri_milli_convergence/task.md`, hypothesis A: "The standstill is a saddle.
The answer hangs on `a`, `b` and `c` together, so near the start no single one of the network's
parts has a slope to follow."

* `hasDerivAt_taskLoss_sub_guessLoss`: along any path of scores the loss moves as the loss against
  the guess does, less the signal in the velocity of the scores.
* `hasDerivAt_taskLoss_iff_of_lacksQuotient`: when that velocity does not use `a`, `b` and `c`
  together, the two losses have the same derivative. To first order such a change is worth to the
  network what it would be worth with labels drawn from the guess.
* `lacksQuotient_of_numerators`, `lacksQuotient_of_denominators`: in the two layers of product units
  of `SelfFound.Defs`, suppose that the first layer does not tell the nonzero `a` apart, or does not
  read `b`. Then the scores lack the quotient, whatever all the other parts are.
* `single_part_floor`: so if it does neither, a change of any one of the six parts leaves the loss
  above `96 / 97 · log 96`, and not only to first order.
* `exists_both_parts_fit`: and the two readings together can give every answer, with the other four
  parts as they are.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Transformer.Landscape.Neural (crossEntropy)
open Transformer.TwoBases.SelfFound (twoLayerScores)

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

/-- **The signal does not move when every change of the scores lacks the quotient**, for scores that
depend on any number of weights. -/
theorem hasFDerivAt_signal_of_lacksQuotient {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {scores : E → Question → ZMod 97 → ℝ} {point : E} (smooth : ∀ question candidate,
      DifferentiableAt ℝ (fun other => scores other question candidate) point)
    (lacks : ∀ direction, LacksQuotient fun question candidate =>
      fderiv ℝ (fun other => scores other question candidate) point direction) :
    HasFDerivAt (fun other => signal (scores other)) (0 : E →L[ℝ] ℝ) point :=
  hasFDerivAt_sum_of_forall_eq_zero smooth fun direction => signal_eq_zero (lacks direction)

/-- **A change that does not use `a`, `b` and `c` together feels only the guess**: if the scores
move with such a velocity, the loss has the derivative that it would have with labels drawn from the
guess of the standstill, and has one when that has. The scores themselves may be any. -/
theorem hasDerivAt_taskLoss_iff_of_lacksQuotient {path : ℝ → Question → ZMod 97 → ℝ}
    {velocity : Question → ZMod 97 → ℝ} {time slope : ℝ} (moves : ∀ question candidate,
      HasDerivAt (fun moment => path moment question candidate) (velocity question candidate) time)
    (lacks : LacksQuotient velocity) :
    HasDerivAt (fun moment => taskLoss (path moment)) slope time ↔
      HasDerivAt (fun moment => guessLoss (path moment)) slope time := by
  have difference := hasDerivAt_taskLoss_sub_guessLoss moves
  rw [signal_eq_zero lacks, zero_div, neg_zero] at difference
  refine ⟨fun task => ?_, fun guessed => ?_⟩
  · simpa using task.fun_sub difference
  · simpa using difference.fun_add guessed

section ProductUnits

variable {k l channel : Type*} [Fintype k] [Fintype l] [Fintype channel]

/-- **A first layer that does not tell the nonzero `a` apart gives no quotient**, whatever it reads
of `b` and whatever the second layer is. -/
theorem lacksQuotient_of_numerators {numerator : k → ZMod 97 → ℂ}
    (alike : ∀ unit first second, first ≠ 0 → second ≠ 0 →
      numerator unit first = numerator unit second) (denominator : k → (ZMod 97)ˣ → ℂ)
    (write : k → channel → ℂ) (read : l → channel → ℂ) (summand out : l → ZMod 97 → ℂ) :
    LacksQuotient fun question candidate =>
      (twoLayerScores numerator denominator write read summand out question candidate).re := by
  refine ⟨0, 0, fun zero divisor other candidate => (twoLayerScores numerator denominator write read
    summand out ((if zero then 0 else 1, divisor), other) candidate).re,
      fun question candidate => ?_⟩
  have same (unit : k) : numerator unit question.1.1 =
      numerator unit (if decide (question.1.1 = 0) then 0 else 1) := by
    by_cases zero : question.1.1 = 0
    · simp [zero]
    · simpa [zero] using alike unit _ _ zero one_ne_zero
  simp [twoLayerScores, same]

/-- **A first layer that does not read `b` gives no quotient**, whatever else it does. -/
theorem lacksQuotient_of_denominators (numerator : k → ZMod 97 → ℂ)
    {denominator : k → (ZMod 97)ˣ → ℂ}
    (alike : ∀ unit first second, denominator unit first = denominator unit second)
    (write : k → channel → ℂ) (read : l → channel → ℂ) (summand out : l → ZMod 97 → ℂ) :
    LacksQuotient fun question candidate =>
      (twoLayerScores numerator denominator write read summand out question candidate).re := by
  refine ⟨0, fun dividend other candidate => (twoLayerScores numerator denominator
    write read summand out ((dividend, 1), other) candidate).re, 0, fun question candidate => ?_⟩
  simp [twoLayerScores, fun unit => alike unit question.1.2 1]

/-- **No one part of the network leads out of the standstill.** Let the first layer tell the nonzero
`a` not apart and not read `b`. Change its reading of `a` in any way, or its reading of `b` in any
way, and with either change the other four parts as well: the loss stays above `96 / 97 · log 96`.
-/
theorem single_part_floor {numerator : k → ZMod 97 → ℂ} {denominator : k → (ZMod 97)ˣ → ℂ}
    (numerators_alike : ∀ unit first second, first ≠ 0 → second ≠ 0 →
      numerator unit first = numerator unit second)
    (denominators_alike : ∀ unit first second, denominator unit first = denominator unit second)
    (write : k → channel → ℂ) (read : l → channel → ℂ) (summand out : l → ZMod 97 → ℂ) :
    (∀ changed : k → ZMod 97 → ℂ, 96 / 97 * Real.log 96 < taskLoss fun question candidate =>
      (twoLayerScores changed denominator write read summand out question candidate).re) ∧
    ∀ changed : k → (ZMod 97)ˣ → ℂ, 96 / 97 * Real.log 96 < taskLoss fun question candidate =>
      (twoLayerScores numerator changed write read summand out question candidate).re :=
  ⟨fun changed => floor_lt_taskLoss
      (lacksQuotient_of_denominators changed denominators_alike write read summand out),
    fun changed => floor_lt_taskLoss
      (lacksQuotient_of_numerators numerators_alike changed write read summand out)⟩

/-- **Either reading alone is worth nothing, and both together give every answer.** There are parts
`write`, `read`, `summand` and `out`, for two layers of 97 units, with which the network that reads
neither `a` nor `b` stays above the loss of the standstill when one of the two readings is changed,
in any way; and with which some two readings together give exactly the labels. -/
theorem exists_both_parts_fit :
    ∃ (write read : Fin 97 → ZMod 97 → ℂ) (summand out : Fin 97 → ZMod 97 → ℂ),
      (∀ changed : Fin 97 → ZMod 97 → ℂ, 96 / 97 * Real.log 96 < taskLoss fun question candidate =>
        (twoLayerScores changed 1 write read summand out question candidate).re) ∧
      (∀ changed : Fin 97 → (ZMod 97)ˣ → ℂ, 96 / 97 * Real.log 96 <
        taskLoss fun question candidate =>
        (twoLayerScores 1 changed write read summand out question candidate).re) ∧
      ∃ numerator denominator, ∀ question candidate,
        (twoLayerScores numerator denominator write read summand out question candidate).re =
          label question candidate := by
  obtain ⟨numerator, denominator, write, read, summand, out, fits⟩ :=
    SelfFound.forall_exists_network (Fintype.card_fin 97) (Fintype.card_fin 97)
  obtain ⟨numerators, denominators⟩ := single_part_floor (numerator := (1 : Fin 97 → ZMod 97 → ℂ))
    (denominator := (1 : Fin 97 → (ZMod 97)ˣ → ℂ)) (fun _ _ _ _ _ => rfl)
    (fun _ _ _ => rfl) write read
    summand out
  refine ⟨write, read, summand, out, numerators, denominators, numerator, denominator,
    fun question candidate => ?_⟩
  rw [fits, label]
  split_ifs <;> simp

end ProductUnits

/-! The witnesses: scores that grow in proportion to those of the standstill, and a network whose
first layer sees only whether `a = 0`. -/

example (slope : ℝ) :=
  hasDerivAt_taskLoss_iff_of_lacksQuotient (slope := slope) (path := fun level question candidate =>
    level * levelScores 1 question candidate) (fun question candidate => by
      simpa using (hasDerivAt_id (1 : ℝ)).mul_const (levelScores 1 question candidate))
    (lacksQuotient_levelScores 1)

example (write : Fin 2 → Fin 3 → ℂ) (read : Fin 4 → Fin 3 → ℂ)
  (summand out : Fin 4 → ZMod 97 → ℂ) :=
  single_part_floor (numerator := fun _ number => if number = 0 then 1 else 0)
    (denominator := fun _ _ => 1) (fun _ _ _ first second => by simp [first, second])
    (fun _ _ _ => rfl) write read summand out

end Transformer.TwoBases.Standstill
