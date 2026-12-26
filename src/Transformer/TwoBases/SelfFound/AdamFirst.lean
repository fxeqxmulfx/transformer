module

public import Transformer.TwoBases.SelfFound.AdamStale

/-!
# The same run of AdamW with a small first rate

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, for the update and its constants.

`first_update_safe`: from the start of `AdamStale` the first update has fresh moments. So it meets
all hypotheses of `adam_run_stays_right` when its rate is small, and it does not raise the loss. The
proof takes a rate that is `10 ^ (-8)` over a bound of the bend, or less: all it uses of
the roots of the second moment is that `eps` is added to them. The rate `1 / 100` lowers the loss
too (`second_update_raises`), but not by this theorem.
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

/-- The first update of the run of `AdamStale` has fresh moments. -/
lemma stale_first_fresh : HasFreshMoments (1 / 100) (1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8)
    (fun _ => wholeSlope (1 / 100)) (staleRun first second rates) 0 := by
  have start : staleRun first second rates 0 = toParts (lone first second 0 (13 / 5)) := rfl
  refine hasFreshMoments_first (by norm_num) (by norm_num) (by norm_num) rfl ?_
  rw [start, wholeSlope_lone]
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
lemma first_speed : 0 < ∑ part, wholeSlope (1 / 100) (staleRun first second rates 0) part *
    adamDirection (1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8) (fun _ => wholeSlope (1 / 100))
      (staleRun first second rates) 0 part := by
  have start : staleRun first second rates 0 = toParts (lone first second 0 (13 / 5)) := rfl
  have each (part : Part k l) : wholeSlope (1 / 100) (staleRun first second rates 0) part *
      adamDirection (1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8) (fun _ => wholeSlope (1 / 100))
        (staleRun first second rates) 0 part =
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

/-- **All hypotheses of `adam_run_stays_right` hold for the first update of this run** when its rate
is small enough, and so its loss does not rise. -/
theorem first_update_safe : ∃ rate > (0 : ℝ),
    jointLoss (1 / 100) (fromParts (staleRun first second (fun _ => rate) 1)) ≤
      jointLoss (1 / 100) (fromParts (staleRun first second (fun _ => rate) 0)) := by
  let aim (rate : ℝ) := adamDirection (1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8)
    (fun _ => wholeSlope (1 / 100)) (staleRun first second fun _ => rate) 0
  have same (rate : ℝ) : aim rate = aim 0 := by
    funext part
    simp only [aim]
    rw [adamDirection_zero (by norm_num) (by norm_num), adamDirection_zero (by norm_num)
      (by norm_num)]
    rfl
  set bend := bendOf ((seenSize (fromParts (staleStart first second)) + 1) ^ 2 / 6)
    (jointLoss (1 / 100) (fromParts (staleStart first second))) (1 / 100)
  have bend_pos : 0 < bend := by
    simp only [bend, bendOf]
    positivity
  obtain ⟨size, sizes⟩ : ∃ size, ∀ rate, ‖fromParts (aim rate)‖ = size :=
    ⟨‖fromParts (aim 0)‖, fun rate => by rw [same rate]⟩
  have size_nonneg : 0 ≤ size := sizes 0 ▸ norm_nonneg _
  obtain ⟨rate, rate_pos, short, slow⟩ : ∃ rate > (0 : ℝ), rate * size ≤ 1 ∧
      rate * bend ≤ 1 / 10 ^ 8 := by
    refine ⟨min (1 / (size + 1)) (1 / 10 ^ 8 / bend), by positivity, ?_, ?_⟩
    · calc _ ≤ 1 / (size + 1) * size := by
            gcongr
            exact min_le_left _ _
        _ ≤ 1 := by
            rw [one_div_mul_eq_div, div_le_one (by positivity)]
            linarith
    · calc _ ≤ 1 / 10 ^ 8 / bend * bend := by
            gcongr
            exact min_le_right _ _
        _ = 1 / 10 ^ 8 := div_mul_cancel₀ _ bend_pos.ne'
  refine ⟨rate, rate_pos, (adam_run_stays_right (by norm_num) (by norm_num)
    (isMinibatchPath_scheduledAdamRun (fun _ => rate) (fun _ => 1 / 100) (9 / 10) (49 / 50)
      (1 / 10 ^ 8) (fun _ => wholeSlope (1 / 100)) (staleStart first second))
        (fun _ => rate_pos.le) (moment := 0) (last := 1) (fun _ => 1) ?_ ?_ ?_ zero_le_one
          le_rfl).1⟩
  · intro step _ early
    obtain rfl := Nat.lt_one_iff.mp early
    exact stale_first_fresh first second
  · intro step _ early
    obtain rfl := Nat.lt_one_iff.mp early
    exact (congrArg (rate * ·) (sizes rate)).trans_le short
  · intro step _ early part _
    obtain rfl := Nat.lt_one_iff.mp early
    refine le_trans (b := 1 / 10 ^ 8) slow ?_
    unfold adamSpread
    exact le_add_of_nonneg_left (Real.sqrt_nonneg _)

/-- Two units in the two layers of width `97`. -/
example := first_update_safe (0 : Fin 97) (0 : Fin 97)

end Transformer.TwoBases.SelfFound
