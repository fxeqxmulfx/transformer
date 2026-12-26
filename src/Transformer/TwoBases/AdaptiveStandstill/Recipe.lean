module

public import Transformer.TwoBases.AdaptiveStandstill.Batch
public import Transformer.TwoBases.AdaptiveStandstill.Coins
public import Transformer.TwoBases.AdaptiveStandstill.Plain

/-!
# The numbers of the recipe

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *What it foretells*. A
closed case of the model: batches of 2,048 windows, each with a fair coin as its noise, and one mode
in the 16,384 weights of a matrix.

* `coinAlong`, `isModeRun_coin`: such a run, for any schedule, any decay and any continuous signal.
* `recipeShare`, `isModeRun_recipe`: the rate `0.01`, weights whose size is at rest, a start of the
  share at `1` or `-1`, the size of any direction, and the clearness `0.02136` at every share, which
  was fitted to the ten recorded seeds.

`RecipeWait` and `RecipeLeave` say how long it waits. That the clearness of a network is this one, or
stays the same, is not shown.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

/-- The weights along the mode with a coin for each window, from a share of `1` or `-1`. The spread
of a window is `√2048`, so the signal of the share is its clearness. -/
noncomputable def coinAlong (rate : ℕ → ℝ) (decay : ℝ) (signal : ℝ → ℝ) (size : ℝ) :
    ℕ → (ℕ → Bool) → ℝ :=
  plainAlong rate decay signal √(2048 : ℕ) 2048 16384 (plainSize rate decay size)
    (batchNoise coinDraw 2048) fun faces => coinSide 0 faces * size

/-- The share of the mode in that run. -/
noncomputable def coinShare (rate : ℕ → ℝ) (decay : ℝ) (signal : ℝ → ℝ) (size : ℝ) :
    ℕ → (ℕ → Bool) → ℝ :=
  share (plainSize rate decay size) (coinAlong rate decay signal size)

/-- The root by which AdamW divides in that run. -/
noncomputable def coinRoot (rate : ℕ → ℝ) (decay : ℝ) (signal : ℝ → ℝ) (size : ℝ) (time : ℕ)
    (faces : ℕ → Bool) : ℝ :=
  exactRoot (signal (coinShare rate decay signal size time faces)) √(2048 : ℕ) 2048 16384
    (coinShare rate decay signal size time faces)

/-- **It is a run of the model**, for every schedule, decay and continuous signal. -/
theorem isModeRun_coin (rate : ℕ → ℝ) (decay : ℝ) {signal : ℝ → ℝ} (smooth : Continuous signal)
    (size : ℝ) : IsModeRun allCoins (everyBatch coinsSeen 2048) (√(2048 : ℕ) * 1)
      (batchNoise coinDraw 2048) rate decay √(2048 : ℕ) 2048
      (fun time faces => signal (coinShare rate decay signal size time faces))
      (coinRoot rate decay signal size) (plainSize rate decay size)
      (coinAlong rate decay signal size) := by
  have start : StronglyMeasurable[(everyBatch coinsSeen 2048) 0]
      fun faces => coinSide 0 faces * size :=
    ((Filtration.stronglyAdapted_natural stronglyMeasurable_coinSide 0).mono
      (coinsSeen.mono (Nat.zero_le _))).mul_const _
  exact isModeRun_plain (isFreshNoise_batchNoise isFreshNoise_coinDraw (by norm_num)) start smooth _
    _ _ _ _ _

lemma abs_coinShare_zero (rate : ℕ → ℝ) (decay : ℝ) (signal : ℝ → ℝ) {size : ℝ}
    (size_pos : 0 < size) (faces : ℕ → Bool) : |coinShare rate decay signal size 0 faces| = 1 := by
  have start : coinShare rate decay signal size 0 faces = coinSide 0 faces :=
    mul_div_cancel_right₀ _ size_pos.ne'
  rw [start, coinSide]
  cases faces 0 <;> norm_num [side]

lemma coinShare_zero_sq (rate : ℕ → ℝ) (decay : ℝ) (signal : ℝ → ℝ) {size : ℝ} (size_pos : 0 < size)
    (faces : ℕ → Bool) : coinShare rate decay signal size 0 faces ^ 2 = 1 := by
  rw [← sq_abs, abs_coinShare_zero rate decay signal size_pos, one_pow]

lemma le_coinRoot (rate : ℕ → ℝ) (decay : ℝ) (signal : ℝ → ℝ) (size : ℝ) (time : ℕ)
    (faces : ℕ → Bool) : √(2048 : ℕ) / √(2048 : ℕ) ≤ coinRoot rate decay signal size time faces :=
  le_exactRoot _ _ _ (Real.sqrt_nonneg _) (by norm_num)

lemma clearness_coin (signal : ℝ) : clearness signal √(2048 : ℕ) 2048 = signal := by
  have root_pos : 0 < √((2048 : ℕ) : ℝ) := Real.sqrt_pos.2 (by norm_num)
  rw [clearness, mul_div_cancel_right₀ _ root_pos.ne']

/-- The clearness that was fitted: `0.02136`. -/
noncomputable def recipeSignal : ℝ := 267 / 12500

/-- The share of the mode in the recipe, with the decay `decay` in place of `0.01`. -/
noncomputable def recipeShare (decay : ℝ) : ℕ → (ℕ → Bool) → ℝ :=
  coinShare (fun _ => 1 / 100) decay (fun _ => recipeSignal) (restSize (1 / 100) decay)

/-- The recipe is a run of the model. -/
theorem isModeRun_recipe (decay : ℝ) : IsModeRun allCoins (everyBatch coinsSeen 2048)
    (√(2048 : ℕ) * 1) (batchNoise coinDraw 2048) (fun _ => 1 / 100) decay √(2048 : ℕ) 2048
    (fun _ _ => recipeSignal)
    (coinRoot (fun _ => 1 / 100) decay (fun _ => recipeSignal) (restSize (1 / 100) decay))
    (plainSize (fun _ => 1 / 100) decay (restSize (1 / 100) decay))
    (coinAlong (fun _ => 1 / 100) decay (fun _ => recipeSignal) (restSize (1 / 100) decay)) :=
  isModeRun_coin _ _ continuous_const _

lemma restSize_recipe_pos {decay : ℝ} (decay_pos : 0 < decay) (decay_lt : decay < 100) :
    0 < restSize (1 / 100) decay :=
  div_pos (by norm_num) (restTurn_pos (by linarith) (by linarith))

end Transformer.TwoBases.AdaptiveStandstill
