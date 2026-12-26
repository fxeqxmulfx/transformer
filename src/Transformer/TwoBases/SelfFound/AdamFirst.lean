module

public import Transformer.TwoBases.SelfFound.AdamLongRun
public import Transformer.TwoBases.SelfFound.AdamStale

/-!
# The same start with smaller rates

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`; `adamw` of
`experiments/capri_milli_v2/capri_milli_v2.cu` for the update.

`second_update_raises` has runs of AdamW whose second update raises the loss. For the first rate
`1 / 100` their start is close to the one here, `staleStart` with `height = 13 / 5`. Old moments
alone are not enough for such a rise. The first update also has to be long.

* `first_speed`: the loss falls to first order where the first update goes.
* `stale_run_falls`: for every number of updates there is a rate below which no update of the run
  from this start raises the loss, with the moments, `eps` and the weight decay of the recorded
  runs.

**What this does not say**: how small these rates are.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Grokking.AdamW
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [DecidableEq k] [DecidableEq l] [Fintype k] [Fintype l] (first : k)
  (second : l) {rates : ℕ → ℝ}

lemma sum_toParts_lone (top height : ℝ) :
    ∑ part, toParts (lone first second top height) part = top + 5 * height := by
  have h := inner_fromParts (toParts (lone first second top height)) fun _ => 1
  rw [fromParts_toParts, inner_lone] at h
  simp only [mul_one, fromParts] at h
  linarith

/-- The weight decay of the recorded runs is little beside the slope of this start. -/
lemma stale_little : (1 / 100 : ℝ) ^ 2 * ∑ part, staleStart first second (13 / 5) part ^ 2 *
      (|wholeSlope (1 / 100) (staleStart first second (13 / 5)) part| + 1 / 10 ^ 8) <
    ∑ part, wholeSlope (1 / 100) (staleStart first second (13 / 5)) part ^ 2 /
      (|wholeSlope (1 / 100) (staleStart first second (13 / 5)) part| + 1 / 10 ^ 8) := by
  rw [staleStart, wholeSlope_lone]
  have pull (part : Part k l) : toParts (lone first second 0 (13 / 5)) part ^ 2 *
      (|toParts (lone first second ((0 * (13 / 5) ^ 5 - 1) * (13 / 5) ^ 5 + 1 / 100 * 0)
        ((0 * (13 / 5) ^ 5 - 1) * (0 * (13 / 5) ^ 4) + 1 / 100 * (13 / 5))) part| + 1 / 10 ^ 8) =
      toParts (lone first second 0 ((13 / 5) ^ 2 * (13 / 500 + 1 / 10 ^ 8))) part := by
    rcases lone_cases first second part with top | height | none
    · simp [top]
    · simp only [height]
      norm_num
    · simp [none]
  have slope (part : Part k l) :
      toParts (lone first second ((0 * (13 / 5) ^ 5 - 1) * (13 / 5) ^ 5 + 1 / 100 * 0)
        ((0 * (13 / 5) ^ 5 - 1) * (0 * (13 / 5) ^ 4) + 1 / 100 * (13 / 5))) part ^ 2 /
      (|toParts (lone first second ((0 * (13 / 5) ^ 5 - 1) * (13 / 5) ^ 5 + 1 / 100 * 0)
        ((0 * (13 / 5) ^ 5 - 1) * (0 * (13 / 5) ^ 4) + 1 / 100 * (13 / 5))) part| + 1 / 10 ^ 8) =
      toParts (lone first second (((13 / 5) ^ 5) ^ 2 / ((13 / 5) ^ 5 + 1 / 10 ^ 8))
        ((13 / 500) ^ 2 / (13 / 500 + 1 / 10 ^ 8))) part := by
    rcases lone_cases first second part with top | height | none
    · simp only [top]
      norm_num [abs_of_neg]
    · simp only [height]
      norm_num
    · simp [none]
  simp only [pull, slope, sum_toParts_lone]
  norm_num

/-- The loss falls to first order where the first update goes. -/
lemma first_speed : 0 < ∑ part, wholeSlope (1 / 100) (staleRun first second (13 / 5) rates 0) part *
    adamDirection (1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8) (fun _ => wholeSlope (1 / 100))
      (staleRun first second (13 / 5) rates) 0 part := by
  have start : staleRun first second (13 / 5) rates 0 =
    toParts (lone first second 0 (13 / 5)) := rfl
  have each (part : Part k l) : wholeSlope (1 / 100) (staleRun first second (13 / 5) rates 0) part *
      adamDirection (1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8) (fun _ => wholeSlope (1 / 100))
        (staleRun first second (13 / 5) rates) 0 part =
      toParts (lone first second (((13 / 5) ^ 5) ^ 2 / ((13 / 5) ^ 5 + 1 / 10 ^ 8))
        (13 / 500 * (13 / 500 + 13 / 500 / (13 / 500 + 1 / 10 ^ 8)))) part := by
    rw [adamDirection_zero (by norm_num) (by norm_num), start, wholeSlope_lone]
    rcases lone_cases first second part with top | height | none
    · simp only [top]
      norm_num [abs_of_neg]
    · simp only [height]
      norm_num
    · simp [none]
  simp only [each, sum_toParts_lone]
  positivity

/-- So the first update is safe at every small enough rate. -/
example := adam_step_falls (by norm_num) (first_speed (0 : Fin 97) (0 : Fin 97)
  (rates := fun _ => 1 / 100))

/-- **At small enough rates the run of AdamW from this start does not raise the loss**, for as many
updates as one likes.

**What it does not say**: how small the rate has to be. It depends on the number of updates. -/
theorem stale_run_falls (last : ℕ) : ∃ largest > (0 : ℝ), ∀ rate, 0 < rate → rate ≤ largest →
    ∀ step ≤ last,
      jointLoss (1 / 100) (fromParts (staleRun first second (13 / 5) (fun _ => rate) step)) ≤
        jointLoss (1 / 100) (fromParts (staleRun first second (13 / 5) (fun _ => rate) 0)) := by
  obtain ⟨largest, largest_pos, falls⟩ := adam_run_falls (decay := 1 / 100) (wear := 1 / 100)
    (beta1 := 9 / 10) (beta2 := 49 / 50) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (stale_little first second) last
  exact ⟨largest, largest_pos, fun rate rate_pos rate_le step early =>
    (falls rate rate_pos rate_le step early).1⟩

/-- Two units in the two layers of width `97`, and a thousand updates. -/
example := stale_run_falls (0 : Fin 97) (0 : Fin 97) 1000

end Transformer.TwoBases.SelfFound
