module

public import Transformer.TwoBases.Cooldown.Recipe

/-!
# The rest of a rate, exactly

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *With the numbers of the recipe*. At a
constant rate the mean square of the distance from the minimum stays at
`kick ^ 2 * rate / (pull * (2 - rate * pull))` (`meanSquare_const`). `Spread` compares with the slightly
smaller `kick ^ 2 * rate / (2 * pull)`. Here is the comparison with the number itself.

* `meanSquare_le_rest_of_rate_le`: rates below a constant one never bring the mean square above its rest.
* `exact_rest_le_meanSquare`: under rates that never rise it stays at or above the rest of the last one.
* `recipe_file_mem`: so 3,058 updates into the cooldown of the recipe, which begins at the rest of the rate
  `0.01`, it is still at least 97% of that, and at most that.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open Real

variable {rate : ℕ → ℝ} {pull kick start steady : ℝ}

/-- Rates of at most `steady` never bring the mean square above the rest of `steady`. -/
lemma meanSquare_le_rest_of_rate_le (pull_pos : 0 < pull) (room : steady * pull < 2)
    (rate_nonneg : ∀ time, 0 ≤ rate time) (rate_le : ∀ time, rate time ≤ steady)
    (start_le : start ≤ kick ^ 2 * steady / (pull * (2 - steady * pull))) (time : ℕ) :
    meanSquare rate pull kick start time ≤ kick ^ 2 * steady / (pull * (2 - steady * pull)) := by
  have spare : 0 < 2 - steady * pull := by linarith
  induction time with
  | zero => exact start_le
  | succ time before =>
    rw [meanSquare]
    set rest := kick ^ 2 * steady / (pull * (2 - steady * pull)) with rest_def
    have rest_nonneg : 0 ≤ rest :=
      div_nonneg (mul_nonneg (sq_nonneg _) ((rate_nonneg 0).trans (rate_le 0))) (by positivity)
    have form : rest * (pull * (2 - steady * pull)) = kick ^ 2 * steady := by
      rw [rest_def, div_mul_cancel₀ _ (by positivity)]
    have slower := mul_le_mul_of_nonneg_left (rate_le time) (by positivity : 0 ≤ rest * pull ^ 2)
    have pushed := mul_le_mul_of_nonneg_left (rate_le time) (sq_nonneg kick)
    have next := mul_nonneg (rate_nonneg time) (by linarith :
      0 ≤ rest * (pull * (2 - rate time * pull)) - kick ^ 2 * rate time)
    linarith [mul_le_mul_of_nonneg_left before (sq_nonneg (1 - rate time * pull))]

/-- The rest of a rate rises with the rate. -/
lemma rest_mono {lower higher : ℝ} (pull_pos : 0 < pull) (lower_nonneg : 0 ≤ lower)
    (order : lower ≤ higher) (room : higher * pull < 2) :
    kick ^ 2 * lower / (pull * (2 - lower * pull)) ≤ kick ^ 2 * higher / (pull * (2 - higher * pull)) := by
  have pulled := mul_le_mul_of_nonneg_right order pull_pos.le
  exact div_le_div₀ (mul_nonneg (sq_nonneg _) (lower_nonneg.trans order))
    (mul_le_mul_of_nonneg_left order (sq_nonneg _)) (mul_pos pull_pos (by linarith))
    (mul_le_mul_of_nonneg_left (by linarith) pull_pos.le)

/-- `rest_le_meanSquare` with the exact rest: under rates that never rise the mean square stays at or above
the rest of the rate of the last update. -/
lemma exact_rest_le_meanSquare (pull_pos : 0 < pull) (rate_nonneg : ∀ time, 0 ≤ rate time)
    (falls : Antitone rate) (room : rate 0 * pull < 2)
    (start_ge : kick ^ 2 * rate 0 / (pull * (2 - rate 0 * pull)) ≤ start) (time : ℕ) :
    kick ^ 2 * rate time / (pull * (2 - rate time * pull)) ≤
      meanSquare rate pull kick start (time + 1) := by
  have small : ∀ time, rate time * pull < 2 := fun time =>
    (mul_le_mul_of_nonneg_right (falls time.zero_le) pull_pos.le).trans_lt room
  have step : ∀ time, kick ^ 2 * rate time / (pull * (2 - rate time * pull)) ≤
      meanSquare rate pull kick start time → kick ^ 2 * rate time / (pull * (2 - rate time * pull)) ≤
        meanSquare rate pull kick start (time + 1) := fun time above => by
    have still := meanSquare_const (kick := kick) (steady := rate time) pull_pos.ne' (small time).ne 1
    rw [meanSquare, meanSquare] at still
    rw [meanSquare]
    exact still.symm.le.trans (by gcongr)
  refine step time ?_
  induction time with
  | zero => exact start_ge
  | succ time before =>
    exact (rest_mono pull_pos (rate_nonneg _) (falls time.le_succ) (small time)).trans (step time before)

/-- A start at the rest of the rate `0.01` is one of those that `recipe_fall` asks for. -/
lemma recipe_start_mem (pull_ge : 3 / 4 ≤ pull) (pull_le : pull ≤ 30)
    (at_rest : start = kick ^ 2 * (1 / 100) / (pull * (2 - 1 / 100 * pull))) :
    kick ^ 2 * cooling (1 / 100) 44105 0 / (2 * pull) ≤ start ∧
      start ≤ kick ^ 2 * cooling (1 / 100) 44105 0 / (pull * (1 - pull * (1 / 100))) := by
  have pull_pos : 0 < pull := by linarith
  have rate_le := cooling_le_peak (by norm_num : (0 : ℝ) ≤ 1 / 100) 44105 0
  have rate_ge := le_cooling_file.trans (cooling_antitone (by norm_num) 44105 (Nat.zero_le 3057))
  rw [at_rest]
  constructor
  · refine div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left rate_le (sq_nonneg _))
      (mul_pos pull_pos (by linarith)) ?_
    nlinarith
  · rw [div_le_div_iff₀ (mul_pos pull_pos (by linarith)) (mul_pos pull_pos (by linarith))]
    have spare : 0 ≤ kick ^ 2 * pull := by positivity
    have scaled := mul_le_mul_of_nonneg_left rate_ge
      (mul_nonneg spare (by linarith : 0 ≤ 2 - 1 / 100 * pull))
    nlinarith

/-- **3,058 updates into the cooldown the spread is still nearly that of the constant rate.** -/
theorem recipe_file_mem (pull_ge : 3 / 4 ≤ pull) (pull_le : pull ≤ 30)
    (at_rest : start = kick ^ 2 * (1 / 100) / (pull * (2 - 1 / 100 * pull))) :
    97 / 100 * start ≤ meanSquare (cooling (1 / 100) 44105) pull kick start 3058 ∧
      meanSquare (cooling (1 / 100) 44105) pull kick start 3058 ≤ start := by
  have pull_pos : 0 < pull := by linarith
  have rate_le := cooling_le_peak (by norm_num : (0 : ℝ) ≤ 1 / 100) 44105
  have rate_nonneg := cooling_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 100) 44105
  constructor
  · have above := exact_rest_le_meanSquare (kick := kick) (start := start) pull_pos rate_nonneg
      (cooling_antitone (by norm_num) 44105)
      ((mul_le_mul_of_nonneg_right (rate_le 0) pull_pos.le).trans_lt (by linarith))
      ((rest_mono pull_pos (rate_nonneg 0) (rate_le 0) (by linarith)).trans at_rest.ge) 3057
    refine le_trans ?_ ((rest_mono (kick := kick) pull_pos (by norm_num) le_cooling_file
      ((mul_le_mul_of_nonneg_right (rate_le _) pull_pos.le).trans_lt (by linarith))).trans above)
    rw [at_rest, ← mul_div_assoc, div_le_div_iff₀ (mul_pos pull_pos (by linarith))
      (mul_pos pull_pos (by linarith))]
    have scale : 0 ≤ kick ^ 2 * pull := by positivity
    nlinarith [mul_le_mul_of_nonneg_left pull_le scale]
  · exact (meanSquare_le_rest_of_rate_le pull_pos (by linarith) rate_nonneg rate_le at_rest.le
      3058).trans at_rest.ge

end Transformer.TwoBases.Cooldown
