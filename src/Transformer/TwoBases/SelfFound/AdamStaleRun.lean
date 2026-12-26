module

public import Transformer.TwoBases.SelfFound.AdamLoneSlope
public import Transformer.TwoBases.SelfFound.AdamRises
public import Transformer.TwoBases.SelfFound.AdamStaleSecond

/-!
# Two updates of AdamW from a network with six weights

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`; `adamw` of
`experiments/capri_milli_v2/capri_milli_v2.cu` for the update.

* `staleStart`, `staleRun`: the start `lone 0 height` and the run of AdamW from it on all questions.
* `first_update`, `second_update`: the weights after one and after two updates, again lone networks
  with the numbers of `AdamStaleNumbers`.
* `second_direction`: where the second update goes.

`AdamStale` draws the conclusion.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Grokking.AdamW
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [DecidableEq k] [DecidableEq l] (first : k) (second : l)

/-- Every real number of a lone network is `top`, or one of those that are `height`, or `0`. -/
lemma lone_cases (part : Part k l) :
    (∀ top height, toParts (lone first second top height) part = top) ∨
      (∀ top height, toParts (lone first second top height) part = height) ∨
        ∀ top height, toParts (lone first second top height) part = 0 := by
  obtain ⟨place, part⟩ := part
  fin_cases part
  · rcases place with ⟨j, a | b | i⟩ | ⟨u, i | c | q⟩ <;>
      simp only [toParts, lone, Sum.elim_inl, Sum.elim_inr] <;> split_ifs <;> simp
  · refine .inr (.inr fun top height => ?_)
    rcases place with ⟨j, a | b | i⟩ | ⟨u, i | c | q⟩ <;>
      simp only [toParts, lone, Sum.elim_inl, Sum.elim_inr] <;> split_ifs <;> simp

/-- The start: one weight is `0` and the five others that the answer needs are `height`. -/
noncomputable def staleStart (height : ℝ) : Part k l → ℝ := toParts (lone first second 0 height)

/-- **The run**: AdamW on all questions with the moments, `eps` and the weight decay of the recorded
runs, and any rates. -/
noncomputable def staleRun [Fintype k] [Fintype l] (height : ℝ) (rates : ℕ → ℝ) (step : ℕ) :
    Part k l → ℝ :=
  (scheduledAdamRun rates (fun _ => 1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8)
    (fun _ => wholeSlope (1 / 100)) (staleStart first second height) step).params

variable [Fintype k] [Fintype l] {height rate : ℝ} {rates : ℕ → ℝ}

lemma wholeSlope_lone (top height : ℝ) :
    wholeSlope (1 / 100) (toParts (lone first second top height)) =
      toParts (lone first second ((top * height ^ 5 - 1) * height ^ 5 + 1 / 100 * top)
        ((top * height ^ 5 - 1) * (top * height ^ 4) + 1 / 100 * height)) := by
  rw [wholeSlope, fromParts_toParts, gradient_lone]

/-- An update of the run in one number. -/
lemma staleRun_succ (step : ℕ) (part : Part k l) :
    staleRun first second height rates (step + 1) part =
      staleRun first second height rates step part - rates (step + 1) *
        adamDirection (1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8) (fun _ => wholeSlope (1 / 100))
          (staleRun first second height rates) step part :=
  isMinibatchPath_scheduledAdamRun rates (fun _ => 1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8)
    (fun _ => wholeSlope (1 / 100)) (staleStart first second height) step part

/-- The slopes of the start. -/
lemma wholeSlope_start : wholeSlope (1 / 100) (staleRun first second height rates 0) =
    toParts (lone first second (-height ^ 5) (1 / 100 * height)) := by
  refine (wholeSlope_lone first second 0 height).trans ?_
  congr 2 <;> ring

/-- **The first update.** -/
lemma first_update (height_nonneg : 0 ≤ height) : staleRun first second height rates 1 =
    toParts (lone first second (movedTop (rates 1) height) (movedHeight (rates 1) height)) := by
  funext part
  have start : staleRun first second height rates 0 = toParts (lone first second 0 height) := rfl
  rw [staleRun_succ first second 0 part, zero_add, adamDirection_zero (by norm_num) (by norm_num),
    wholeSlope_start, start]
  rcases lone_cases first second part with top | high | none
  · simp only [top, movedTop, abs_neg, abs_of_nonneg (pow_nonneg height_nonneg 5)]
    ring
  · simp only [high, movedHeight, abs_of_nonneg (mul_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 100)
      height_nonneg)]
  · simp [none]

/-- **Where the second update goes**: again only the six weights of the one answer move. -/
lemma second_direction (height_nonneg : 0 ≤ height) :
    adamDirection (1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8) (fun _ => wholeSlope (1 / 100))
      (staleRun first second height rates) 1 = toParts (lone first second
        (secondDirection (movedTop (rates 1) height) (-height ^ 5) (movedSlopeTop (rates 1) height))
          (secondDirection (movedHeight (rates 1) height) (1 / 100 * height)
            (movedSlopeHeight (rates 1) height))) := by
  funext part
  have terms : adamDirection (1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8)
      (fun _ => wholeSlope (1 / 100)) (staleRun first second height rates) 1 part =
        secondDirection (staleRun first second height rates 1 part)
          (wholeSlope (1 / 100) (staleRun first second height rates 0) part)
            (wholeSlope (1 / 100) (staleRun first second height rates 1) part) := by
    simp only [adamDirection, historyDirection, firstMomentAt, secondMomentAt, momentAt,
      seenGradient, secondDirection]
    norm_num
  rw [terms, wholeSlope_start, first_update first second height_nonneg, wholeSlope_lone]
  rcases lone_cases first second part with top | high | none
  · simp only [top]
    rfl
  · simp only [high]
    rfl
  · simp [none, secondDirection]

/-- **The second update.** -/
lemma second_update (height_nonneg : 0 ≤ height) : staleRun first second height rates 2 =
    toParts (lone first second (movedTop (rates 1) height - rates 2 * secondDirection
        (movedTop (rates 1) height) (-height ^ 5) (movedSlopeTop (rates 1) height))
      (movedHeight (rates 1) height - rates 2 * secondDirection (movedHeight (rates 1) height)
        (1 / 100 * height) (movedSlopeHeight (rates 1) height))) := by
  funext part
  rw [staleRun_succ first second 1 part, second_direction first second height_nonneg,
    first_update first second height_nonneg]
  rcases lone_cases first second part with top | high | none
  · simp only [top, one_add_one_eq_two]
  · simp only [high, one_add_one_eq_two]
  · simp [none]

end Transformer.TwoBases.SelfFound
