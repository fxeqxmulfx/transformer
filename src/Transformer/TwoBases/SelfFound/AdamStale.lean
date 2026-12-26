module

public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Transformer.TwoBases.SelfFound.AdamStaleRun

/-!
# A run of AdamW whose second update raises the loss at every small rate

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`; `adamw` of
`experiments/capri_milli_v2/capri_milli_v2.cu` for the update, whose moments forget with `9 / 10`
and `49 / 50` and whose `eps` is `10 ^ (-8)`. The weight decay `1 / 100` is that of the recorded
runs of `experiments/capri_milli_mixed`. Their rate climbs in equal steps over the first hundredth
of the updates, so the second rate is twice the first one, and both may be far below the largest
one, `1 / 100`.

No batches are drawn here. Both updates see the gradient on all `903264` questions.

* `staleStart`: the network `lone 0 height`. The weight that is `0` makes its one score `0`. The
  first rate times `height ^ 5` is `6 / 5` below, so a small first rate asks for a large `height`.
* `first_update`: the first update moves the weight that is `0` by nearly the rate, whatever its
  slope is. The score becomes about `6 / 5`: the update went too far, and the slope has the other
  sign now.
* `second_direction`: the slope of the start was `5` to `6` times as large, so it still rules the
  first moment.
* `second_update_raises`: so the second update raises the loss at every rate of at most twice the
  first one, and it is safe at no rate at all (`second_update_never_safe`). The first one lowered
  it. For every first rate of at most `1 / 100` there is such a start.

**What this does not say**: that this happens in a usual run, or that it lasts. The start is chosen
for its first rate and is no random one. In the runs of
`experiments/capri_milli_convergence/tracks/optimizer-steps.md` nearly all steps go down to first
order.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Grokking.AdamW
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [DecidableEq k] [DecidableEq l] [Fintype k] [Fintype l] (first : k)
  (second : l) {height rate : ℝ} {rates : ℕ → ℝ}

/-- **No rate makes the second update safe** in the sense of `IsSafeStep`. -/
theorem second_update_never_safe (fits : rates 1 * height ^ 5 = 6 / 5) (tall : 13 / 5 ≤ height)
    {later : ℝ} (later_pos : 0 < later) :
    ¬ IsSafeStep (1 / 100) (fromParts (staleRun first second height rates 1))
      (-(later • fromParts (adamDirection (1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8)
        (fun _ => wholeSlope (1 / 100)) (staleRun first second height rates) 1))) := by
  have height_nonneg : 0 ≤ height := by linarith
  refine (adam_step_rises (by norm_num) ?_).2 later later_pos
  rw [← inner_wholeSlope, second_direction first second height_nonneg,
    first_update first second height_nonneg, fromParts_toParts, fromParts_toParts, gradient_lone,
    inner_lone]
  simp only [lone, Sum.elim_inl, Sum.elim_inr, ite_true, Complex.ofReal_re]
  have := second_speed_neg fits tall
  unfold movedSlopeTop movedSlopeHeight movedMiss at this ⊢
  linarith

/-- **The second update of a run of AdamW can raise the loss, however small its rate is**, after a
first one that lowered it. For every first rate of at most `1 / 100` there is a `height`, such that
from the start `lone 0 height` every second rate of at most twice the first one does this. So it
holds for the first two rates of a warmup too. The update, its moments, `eps` and the weight decay
are those of the recorded runs, but both updates see the gradient on all questions. What is old is
the first moment: the slope of the start is `5` to `6` times as large as the one of now, with the
other sign, and it counts `9 / 10` as much.

**What it does not say**: that a run from a random start does this, or how long the loss rises. The
start depends on the first rate. -/
theorem second_update_raises (rate_pos : 0 < rate) (rate_le : rate ≤ 1 / 100) :
    ∃ height : ℝ, 13 / 5 ≤ height ∧ ∀ rates : ℕ → ℝ, rates 1 = rate → 0 < rates 2 →
      rates 2 ≤ 2 * rate →
        jointLoss (1 / 100) (fromParts (staleRun first second height rates 1)) <
            jointLoss (1 / 100) (fromParts (staleRun first second height rates 0)) ∧
          jointLoss (1 / 100) (fromParts (staleRun first second height rates 1)) <
            jointLoss (1 / 100) (fromParts (staleRun first second height rates 2)) := by
  set height := (6 / 5 / rate) ^ (((5 : ℕ) : ℝ)⁻¹) with height_eq
  have fifth : height ^ 5 = 6 / 5 / rate :=
    Real.rpow_inv_natCast_pow (by positivity) (by norm_num)
  have fits : rate * height ^ 5 = 6 / 5 := by
    rw [fifth]
    field_simp
  have tall : 13 / 5 ≤ height := by
    by_contra! low
    have small : height ^ 5 ≤ (13 / 5) ^ 5 := pow_le_pow_left₀ (by positivity) low.le 5
    have : rate * height ^ 5 ≤ 1 / 100 * (13 / 5) ^ 5 := by gcongr
    linarith
  have height_nonneg : 0 ≤ height := by linarith
  refine ⟨height, tall, fun rates start later_pos later_le => ?_⟩
  subst start
  rw [second_update first second height_nonneg, first_update first second height_nonneg]
  change _ < jointLoss _ (lone first second 0 height) ∧ _
  simp only [fromParts_toParts, jointLoss_lone]
  constructor
  · obtain ⟨top_ge, top_le⟩ := movedTop_mem fits tall
    obtain ⟨height_ge, height_le⟩ := movedHeight_mem fits tall
    obtain ⟨miss_ge, miss_le⟩ := movedMiss_mem fits tall
    have one : (movedTop (rates 1) height * movedHeight (rates 1) height ^ 5 - 1) ^ 2 ≤
        (1 / 5) ^ 2 := pow_le_pow_left₀ (le_trans (by norm_num) miss_ge) miss_le 2
    have two : movedTop (rates 1) height ^ 2 ≤ (1 / 100) ^ 2 :=
      pow_le_pow_left₀ (le_trans (by linarith) top_ge) (top_le.trans rate_le) 2
    have three : movedHeight (rates 1) height ^ 2 ≤ height ^ 2 :=
      pow_le_pow_left₀ (le_trans (by positivity) height_ge) height_le 2
    linarith
  · linarith [second_loss_lt fits tall later_pos later_le]

/-- The largest rate `1 / 100` of the recorded runs, for two units in the two layers of width
`97`. -/
example := second_update_raises (0 : Fin 97) (0 : Fin 97) (rate := 1 / 100) (by norm_num) le_rfl

/-- The first rate of a recorded run of `441047` updates, whose rate climbs over the first `4410`:
the second one is twice as large. -/
example : ∃ height : ℝ, 13 / 5 ≤ height ∧
    jointLoss (1 / 100) (fromParts (staleRun (0 : Fin 97) (0 : Fin 97) height
        (fun step => step / 441000) 1)) <
      jointLoss (1 / 100) (fromParts (staleRun (0 : Fin 97) (0 : Fin 97) height
        (fun step => step / 441000) 2)) := by
  obtain ⟨height, tall, raises⟩ := second_update_raises (0 : Fin 97) (0 : Fin 97)
    (rate := 1 / 441000) (by norm_num) (by norm_num)
  exact ⟨height, tall, (raises (fun step => step / 441000) (by norm_num) (by norm_num)
    (by norm_num)).2⟩

/-- No rate makes the second update safe when the first rate is `1 / 1000`. -/
example : ∃ height : ℝ, ∀ later > (0 : ℝ), ¬ IsSafeStep (1 / 100)
    (fromParts (staleRun (0 : Fin 97) (0 : Fin 97) height (fun _ => 1 / 1000) 1))
      (-(later • fromParts (adamDirection (1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8)
        (fun _ => wholeSlope (1 / 100))
          (staleRun (0 : Fin 97) (0 : Fin 97) height fun _ => 1 / 1000) 1))) := by
  have fifth : ((1200 : ℝ) ^ (((5 : ℕ) : ℝ)⁻¹)) ^ 5 = 1200 :=
    Real.rpow_inv_natCast_pow (by norm_num) (by norm_num)
  refine ⟨1200 ^ (((5 : ℕ) : ℝ)⁻¹), fun later later_pos =>
    second_update_never_safe _ _ (by rw [fifth]; norm_num) ?_ later_pos⟩
  exact le_of_pow_le_pow_left₀ (by norm_num : 5 ≠ 0) (by positivity)
    (by rw [fifth]; norm_num)

end Transformer.TwoBases.SelfFound
