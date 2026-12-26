module

public import Transformer.TwoBases.AdaptiveStandstill.Batch
public import Transformer.TwoBases.AdaptiveStandstill.Plain
public import Transformer.TwoBases.AdaptiveStandstill.Slope

/-!
# The numbers of the recipe

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *What it foretells*. Two
things for `RecipeWait`, `RecipeLeave` and `Warmup`.

**The clearness**: `recipeClearness` is `0.02136`, fitted to the ten recorded seeds under the choice
that the mode lies in the 16,384 weights of one matrix. `scaled_of_clearness_le` and
`clearness_scaled` turn a bound for the clearness into one for the signal.

**A closed run of the model**, for batches of 2,048 windows:

* `coinShare`, `isModeRun_coin`: each window has a fair coin as its noise, the mode lies in 16,384
  weights, and the start of the share is `1` or `-1`, the size of any direction. The root is
  `exactRoot` times `1 + depth` or `1 - depth`, by the last coin before the batch.
* `recipeShare`: with the rate `0.01`, weights whose size is at rest, a root that
  swings by `0.02`, and the signal of `modeLoss` whose clearness at small shares is `0.02136`.

That the clearness of a network is this one, or stays the same, is not shown.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

/-- The clearness that was fitted: `0.02136`. -/
noncomputable def recipeClearness : ℝ := 267 / 12500

/-- A signal of `level` times the noise of the batch has the clearness `level`. -/
lemma clearness_scaled (level : ℝ) {spread : ℝ} {batch : ℕ} (spread_pos : 0 < spread)
    (batch_pos : 0 < batch) : clearness (level * (spread / √batch)) spread batch = level := by
  have root_pos : 0 < √(batch : ℝ) := Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos)
  rw [clearness]
  field_simp

lemma clearness_le_iff {signal level spread : ℝ} {batch : ℕ} (spread_pos : 0 < spread)
    (batch_pos : 0 < batch) :
    clearness signal spread batch ≤ level ↔ signal ≤ level * (spread / √batch) := by
  have root_pos : 0 < √(batch : ℝ) := Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos)
  rw [clearness, div_le_iff₀ spread_pos, ← mul_div_assoc, le_div_iff₀ root_pos]

lemma le_clearness_iff {signal level spread : ℝ} {batch : ℕ} (spread_pos : 0 < spread)
    (batch_pos : 0 < batch) :
    level ≤ clearness signal spread batch ↔ level * (spread / √batch) ≤ signal := by
  have root_pos : 0 < √(batch : ℝ) := Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos)
  rw [clearness, le_div_iff₀ spread_pos, ← mul_div_assoc, div_le_iff₀ root_pos]

/-! ### A run with a coin for each window -/

/-- How far the root swings around `exactRoot`: by `depth`, up or down with the last coin. -/
noncomputable def coinSwing (depth : ℝ) (time : ℕ) (faces : ℕ → Bool) : ℝ :=
  1 + depth * coinSide (time * 2048) faces

lemma coinSwing_mem {depth : ℝ} (depth_nonneg : 0 ≤ depth) (time : ℕ) (faces : ℕ → Bool) :
    1 - depth ≤ coinSwing depth time faces ∧ coinSwing depth time faces ≤ 1 + depth := by
  rw [coinSwing, coinSide]
  cases faces (time * 2048) <;> constructor <;> norm_num [side] <;> linarith

/-- The weights along the mode with a coin for each window, from a share of `1` or `-1`. The spread
of a window is `√2048`, so the signal of the share is its clearness. -/
noncomputable def coinAlong (rate : ℕ → ℝ) (decay wear depth : ℝ) (signal : ℝ → ℝ) (size : ℝ) :
    ℕ → (ℕ → Bool) → ℝ :=
  plainAlong rate decay (fun _ => wear) signal (coinSwing depth) √(2048 : ℕ) 2048 16384
    (plainSize rate decay size) (batchNoise coinDraw 2048) fun faces => coinSide 0 faces * size

/-- The share of the mode in that run. -/
noncomputable def coinShare (rate : ℕ → ℝ) (decay wear depth : ℝ) (signal : ℝ → ℝ) (size : ℝ) :
    ℕ → (ℕ → Bool) → ℝ :=
  share (plainSize rate decay size) (coinAlong rate decay wear depth signal size)

/-- The root by which AdamW divides in that run. -/
noncomputable def coinRoot (rate : ℕ → ℝ) (decay wear depth : ℝ) (signal : ℝ → ℝ) (size : ℝ)
    (time : ℕ) (faces : ℕ → Bool) : ℝ :=
  coinSwing depth time faces *
    exactRoot (signal (coinShare rate decay wear depth signal size time faces)) √(2048 : ℕ) 2048 16384
      (coinShare rate decay wear depth signal size time faces)

/-- **It is a run of the model**, for every schedule, decay, wear, swing and continuous signal. -/
theorem isModeRun_coin (rate : ℕ → ℝ) (decay wear depth : ℝ) {signal : ℝ → ℝ}
    (smooth : Continuous signal) (size : ℝ) :
    IsModeRun allCoins (everyBatch coinsSeen 2048) (√(2048 : ℕ) * 1) (batchNoise coinDraw 2048) rate
      decay (fun _ => wear) √(2048 : ℕ) 2048
      (fun time faces => signal (coinShare rate decay wear depth signal size time faces))
      (coinRoot rate decay wear depth signal size) (plainSize rate decay size)
      (coinAlong rate decay wear depth signal size) := by
  have seen : ∀ time, StronglyMeasurable[(everyBatch coinsSeen 2048) time] (coinSide (time * 2048)) :=
    fun time => Filtration.stronglyAdapted_natural stronglyMeasurable_coinSide (time * 2048)
  have start : StronglyMeasurable[(everyBatch coinsSeen 2048) 0]
      fun faces => coinSide 0 faces * size := (seen 0).mul_const _
  exact isModeRun_plain (isFreshNoise_batchNoise isFreshNoise_coinDraw (by norm_num)) start smooth
    (fun time => ((seen time).const_mul depth).const_add 1) _ _ _ _ _ _ _

lemma coinShare_zero_sq (rate : ℕ → ℝ) (decay wear depth : ℝ) (signal : ℝ → ℝ) {size : ℝ}
    (size_pos : 0 < size) (faces : ℕ → Bool) :
    coinShare rate decay wear depth signal size 0 faces ^ 2 = 1 := by
  have start : coinShare rate decay wear depth signal size 0 faces = coinSide 0 faces :=
    mul_div_cancel_right₀ _ size_pos.ne'
  rw [start, coinSide]
  cases faces 0 <;> norm_num [side]

lemma abs_coinShare_zero (rate : ℕ → ℝ) (decay wear depth : ℝ) (signal : ℝ → ℝ) {size : ℝ}
    (size_pos : 0 < size) (faces : ℕ → Bool) :
    |coinShare rate decay wear depth signal size 0 faces| = 1 := by
  rw [← Real.sqrt_sq_eq_abs, coinShare_zero_sq rate decay wear depth signal size_pos, Real.sqrt_one]

/-- The root is at least `1 - depth` times the noise of the batch. -/
lemma le_coinRoot (rate : ℕ → ℝ) (decay wear : ℝ) {depth : ℝ} (depth_mem : depth ∈ Set.Icc 0 1)
    (signal : ℝ → ℝ) (size : ℝ) (time : ℕ) (faces : ℕ → Bool) :
    (1 - depth) * (√(2048 : ℕ) / √(2048 : ℕ)) ≤
      coinRoot rate decay wear depth signal size time faces :=
  mul_le_mul (coinSwing_mem depth_mem.1 time faces).1
    (le_exactRoot _ _ _ (Real.sqrt_nonneg _) (by norm_num)) (by positivity)
    ((sub_nonneg.2 depth_mem.2).trans (coinSwing_mem depth_mem.1 time faces).1)

lemma sqrt_windows_pos : 0 < √((2048 : ℕ) : ℝ) := Real.sqrt_pos.2 (by norm_num)

lemma sqrt_windows_mem : (45 : ℝ) ≤ √(2048 : ℕ) ∧ √((2048 : ℕ) : ℝ) ≤ 4526 / 100 :=
  ⟨Real.le_sqrt_of_sq_le (by norm_num), Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩⟩

lemma clearness_coin (signal : ℝ) : clearness signal √(2048 : ℕ) 2048 = signal := by
  rw [clearness, mul_div_cancel_right₀ _ sqrt_windows_pos.ne']

/-- The signal of the recipe: that of `modeLoss`, with the clearness `0.02136` at small shares. -/
noncomputable def recipeSignal : ℝ → ℝ := bendSignal (16384 * recipeClearness) 16384

lemma continuous_recipeSignal : Continuous recipeSignal := continuous_bendSignal _ _

/-- Up to half of its largest share the clearness is between three quarters of `0.02136` and all. -/
lemma recipeSignal_mem {share : ℝ} (small : |share| < 64) :
    3 / 4 * recipeClearness ≤ recipeSignal share ∧ |recipeSignal share| ≤ recipeClearness := by
  have square : share ^ 2 ≤ 16384 / 4 := by
    rw [← sq_abs]
    exact (pow_le_pow_left₀ (abs_nonneg _) small.le 2).trans (by norm_num)
  have bounds := bendSignal_mem (curvature := 16384 * recipeClearness)
    (by norm_num [recipeClearness]) (by norm_num) square
  rw [mul_div_cancel_left₀ _ (by norm_num)] at bounds
  have positive : 0 < recipeClearness := by norm_num [recipeClearness]
  exact ⟨bounds.1, (abs_of_nonneg (le_trans (by positivity) bounds.1)).trans_le bounds.2⟩

/-- The share of the mode in the recipe, with the decay `decay` in place of `0.01`. -/
noncomputable def recipeShare (decay : ℝ) : ℕ → (ℕ → Bool) → ℝ :=
  coinShare (fun _ => 1 / 100) decay 0 (1 / 50) recipeSignal (restSize (1 / 100) decay)

lemma restSize_recipe_pos {decay : ℝ} (decay_pos : 0 < decay) (decay_lt : decay < 100) :
    0 < restSize (1 / 100) decay :=
  div_pos (by norm_num) (restTurn_pos (by linarith) (by linarith))

end Transformer.TwoBases.AdaptiveStandstill
