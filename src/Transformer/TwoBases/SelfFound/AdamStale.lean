module

public import Transformer.TwoBases.SelfFound.AdamLoneSlope
public import Transformer.TwoBases.SelfFound.AdamRises
public import Transformer.TwoBases.SelfFound.AdamStaleNumbers

/-!
# A run of AdamW whose second update raises the loss at every small rate

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, for the update and its constants: the
moments forget with `9 / 10` and `49 / 50`, `eps = 10 ^ (-8)`, the weight decay and the largest rate
are `1 / 100`.

No batches are drawn here. Both updates see the gradient on all `903264` questions.

* `staleStart`: the network `lone 0 (13 / 5)`. The weight that is `0` makes its one score `0`.
* `first_update`: the first update moves this weight by nearly `1 / 100`, whatever its slope is. The
  score becomes `1.165`: the update went too far, and the slope has the other sign now.
* `second_direction`: the slope of the start was `6` times as large, so it still rules the first
  moment.
* `second_update_raises`: so the second update raises the loss at every small enough rate, and it is
  safe at none (`second_update_never_safe`). The first one lowered it.

**What this does not say**: that this happens in a usual run, or that it lasts. The moments turn
round after some updates, and the runs that were measured fall in most steps
(`experiments/capri_milli_convergence/tracks/optimizer-steps.md`).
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

/-- The start: one weight is `0` and the five others that the answer needs are `13 / 5`. -/
noncomputable def staleStart : Part k l → ℝ := toParts (lone first second 0 (13 / 5))

/-- **The run**: AdamW with the constants of the recorded runs on all questions, and any rates. -/
noncomputable def staleRun [Fintype k] [Fintype l] (rates : ℕ → ℝ) (step : ℕ) : Part k l → ℝ :=
  (scheduledAdamRun rates (fun _ => 1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8)
    (fun _ => wholeSlope (1 / 100)) (staleStart first second) step).params

variable [Fintype k] [Fintype l] {rates : ℕ → ℝ}

lemma wholeSlope_lone (top height : ℝ) :
    wholeSlope (1 / 100) (toParts (lone first second top height)) =
      toParts (lone first second ((top * height ^ 5 - 1) * height ^ 5 + 1 / 100 * top)
        ((top * height ^ 5 - 1) * (top * height ^ 4) + 1 / 100 * height)) := by
  rw [wholeSlope, fromParts_toParts, gradient_lone]

/-- An update of the run in one number. -/
lemma staleRun_succ (step : ℕ) (part : Part k l) : staleRun first second rates (step + 1) part =
    staleRun first second rates step part - rates (step + 1) *
      adamDirection (1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8) (fun _ => wholeSlope (1 / 100))
        (staleRun first second rates) step part :=
  isMinibatchPath_scheduledAdamRun rates (fun _ => 1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8)
    (fun _ => wholeSlope (1 / 100)) (staleStart first second) step part

/-- **The first update** with the rate `1 / 100`. -/
lemma first_update (peak : rates 1 = 1 / 100) :
    staleRun first second rates 1 = toParts (lone first second movedTop movedHeight) := by
  funext part
  have start : staleRun first second rates 0 = toParts (lone first second 0 (13 / 5)) := rfl
  rw [staleRun_succ first second 0 part, zero_add, peak, adamDirection_zero (by norm_num)
    (by norm_num), start, wholeSlope_lone]
  rcases lone_cases first second part with top | height | none
  · simp only [top, movedTop]
    norm_num [abs_of_neg]
  · simp only [height, movedHeight]
    norm_num
  · simp [none]

/-- **Where the second update goes**: again only the six weights of the one answer move. -/
lemma second_direction (peak : rates 1 = 1 / 100) :
    adamDirection (1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8) (fun _ => wholeSlope (1 / 100))
      (staleRun first second rates) 1 = toParts (lone first second
        (secondDirection movedTop (-(13 / 5) ^ 5) movedSlopeTop)
          (secondDirection movedHeight (13 / 500) movedSlopeHeight)) := by
  funext part
  have start : staleRun first second rates 0 = toParts (lone first second 0 (13 / 5)) := rfl
  have before := congrFun (wholeSlope_lone first second 0 (13 / 5)) part
  have now := congrFun (wholeSlope_lone first second movedTop movedHeight) part
  have terms : adamDirection (1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8)
      (fun _ => wholeSlope (1 / 100)) (staleRun first second rates) 1 part =
        secondDirection (staleRun first second rates 1 part)
          (wholeSlope (1 / 100) (staleRun first second rates 0) part)
            (wholeSlope (1 / 100) (staleRun first second rates 1) part) := by
    simp only [adamDirection, historyDirection, firstMomentAt, secondMomentAt, momentAt,
      seenGradient, secondDirection]
    norm_num
  rw [terms, start, first_update first second peak, before, now]
  rcases lone_cases first second part with top | height | none
  · simp only [top]
    congr 1
    norm_num
  · simp only [height]
    congr 1
    norm_num
  · simp [none, secondDirection]

/-- The loss rises to first order where the second update goes. -/
lemma second_speed (peak : rates 1 = 1 / 100) :
    ∑ part, wholeSlope (1 / 100) (staleRun first second rates 1) part *
      adamDirection (1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8) (fun _ => wholeSlope (1 / 100))
        (staleRun first second rates) 1 part < 0 := by
  rw [← inner_wholeSlope, second_direction first second peak, first_update first second peak,
    fromParts_toParts, fromParts_toParts, gradient_lone, inner_lone]
  simp only [lone, Sum.elim_inl, Sum.elim_inr, ite_true, Complex.ofReal_re]
  have := second_speed_neg
  unfold movedSlopeTop movedSlopeHeight movedMiss at this ⊢
  linarith

/-- **No rate makes the second update safe** in the sense of `IsSafeStep`. -/
theorem second_update_never_safe (peak : rates 1 = 1 / 100) {rate : ℝ} (rate_pos : 0 < rate) :
    ¬ IsSafeStep (1 / 100) (fromParts (staleRun first second rates 1))
      (-(rate • fromParts (adamDirection (1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8)
        (fun _ => wholeSlope (1 / 100)) (staleRun first second rates) 1))) :=
  (adam_step_rises (by norm_num) (second_speed first second peak)).2 rate rate_pos

/-- **The second update of this run of AdamW raises the loss, however small its rate is.** The first
one, with the largest rate `1 / 100` of the recorded runs, lowered it. All constants are those of
the recorded runs, and both updates see the gradient on all questions. What is old is the first
moment: the slope of the start is `6` times as large as the one of now, with the other sign, and it
counts `9 / 10` as much.

**What it does not say**: that a run from a random start does this, or how long the loss rises. -/
theorem second_update_raises : ∃ largest > (0 : ℝ), ∀ rates : ℕ → ℝ, rates 1 = 1 / 100 →
    0 < rates 2 → rates 2 ≤ largest →
      jointLoss (1 / 100) (fromParts (staleRun first second rates 1)) <
          jointLoss (1 / 100) (fromParts (staleRun first second rates 0)) ∧
        jointLoss (1 / 100) (fromParts (staleRun first second rates 1)) <
          jointLoss (1 / 100) (fromParts (staleRun first second rates 2)) := by
  set aim := lone first second (secondDirection movedTop (-(13 / 5) ^ 5) movedSlopeTop)
    (secondDirection movedHeight (13 / 500) movedSlopeHeight) with aim_eq
  obtain ⟨largest, largest_pos, rises⟩ := exists_rises (1 / 100)
    (weights := lone first second movedTop movedHeight) (direction := -aim) (by
      rw [inner_neg_right, gradient_lone, inner_lone, aim_eq]
      simp only [lone, Sum.elim_inl, Sum.elim_inr, ite_true, Complex.ofReal_re]
      have := second_speed_neg
      unfold movedSlopeTop movedSlopeHeight movedMiss at this ⊢
      linarith)
  refine ⟨largest, largest_pos, fun rates peak rate_pos rate_le => ⟨?_, ?_⟩⟩
  · rw [first_update first second peak]
    change _ < jointLoss _ (lone first second 0 (13 / 5))
    rw [fromParts_toParts, jointLoss_lone, jointLoss_lone]
    obtain ⟨top_ge, top_le⟩ := movedTop_mem
    obtain ⟨height_ge, height_le⟩ := movedHeight_mem
    obtain ⟨miss_ge, miss_le⟩ := movedMiss_mem
    have one : (movedTop * movedHeight ^ 5 - 1) ^ 2 ≤ (17 / 100) ^ 2 :=
      pow_le_pow_left₀ (le_trans (by norm_num) miss_ge) miss_le 2
    have two : movedTop ^ 2 ≤ (1 / 100) ^ 2 :=
      pow_le_pow_left₀ (le_trans (by norm_num) top_ge) top_le 2
    have three : movedHeight ^ 2 ≤ (258975 / 10 ^ 5) ^ 2 :=
      pow_le_pow_left₀ (le_trans (by norm_num) height_ge) height_le 2
    linarith
  · have next : fromParts (staleRun first second rates 2) =
        lone first second movedTop movedHeight + rates 2 • -aim := by
      have update := funext fun part => staleRun_succ first second (rates := rates) 1 part
      rw [update, fromParts_sub, fromParts_smul, second_direction first second peak,
        first_update first second peak, fromParts_toParts, fromParts_toParts, smul_neg,
          ← sub_eq_add_neg]
    rw [next, first_update first second peak, fromParts_toParts]
    exact rises _ rate_pos rate_le

/-- Two units in the two layers of width `97`. -/
example := second_update_raises (0 : Fin 97) (0 : Fin 97)

example := second_update_never_safe (0 : Fin 97) (0 : Fin 97) (rates := fun _ => 1 / 100) rfl
  one_pos

end Transformer.TwoBases.SelfFound
