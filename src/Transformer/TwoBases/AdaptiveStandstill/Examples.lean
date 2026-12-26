module

public import Transformer.TwoBases.AdaptiveStandstill.Order
public import Transformer.TwoBases.AdaptiveStandstill.RecipeLeave
public import Transformer.TwoBases.AdaptiveStandstill.Warmup

/-!
# Closed cases of the general theorems

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`. `RecipeWait`,
`RecipeLeave`, `Warmup` and `Order` have closed cases of the theorems about a run of the model. Here
are the others: a walk with one growth and one kick, `coinWalk`, for the theorems about an
`IsNoisyGrowth`, and numbers for the threshold, with and without added wear, and for the heat.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

/-! ### A walk with one growth and one kick -/

/-- A place that grows by one factor and is kicked by the coins. It starts at `1` or `-1`. -/
noncomputable def coinWalk (growth kick : ℝ) : ℕ → (ℕ → Bool) → ℝ
  | 0 => coinSide 0
  | time + 1 => fun faces => growth * coinWalk growth kick time faces + kick * coinDraw time faces

theorem isNoisyGrowth_coinWalk (growth kick : ℝ) : IsNoisyGrowth allCoins coinsSeen 1 coinDraw
    (fun _ _ => growth) (fun _ _ => kick) (coinWalk growth kick) where
  fresh := isFreshNoise_coinDraw
  start_known := Filtration.stronglyAdapted_natural stronglyMeasurable_coinSide 0
  growth_known _ := stronglyMeasurable_const
  kick_known _ := stronglyMeasurable_const
  step _ _ := rfl

lemma abs_coinWalk_zero (growth kick : ℝ) (faces : ℕ → Bool) : |coinWalk growth kick 0 faces| = 1 := by
  change |coinSide 0 faces| = 1
  rw [coinSide]
  cases faces 0 <;> norm_num [side]

lemma integral_coinWalk_zero (growth kick : ℝ) :
    Integrable (fun faces => coinWalk growth kick 0 faces ^ 2) allCoins ∧
      ∫ faces, coinWalk growth kick 0 faces ^ 2 ∂allCoins = 1 := by
  have square : (fun faces => coinWalk growth kick 0 faces ^ 2) = fun _ => 1 := funext fun faces => by
    rw [← sq_abs, abs_coinWalk_zero, one_pow]
  rw [square]
  exact ⟨integrable_const 1, by simp⟩

/-- With the growth `1.01` and the kick `0.1`, the walk has not left `10` by update 100 with
probability at least `1 / 2`. -/
example : allCoins.real (stays (coinWalk (101 / 100) (1 / 10)) 10 100)ᶜ ≤ 1 / 2 := by
  obtain ⟨start_square, mean⟩ := integral_coinWalk_zero (101 / 100) (1 / 10)
  refine (isNoisyGrowth_coinWalk (101 / 100) (1 / 10)).left_le_of_early (gain := (101 / 100) ^ 2)
    (seed := 1) (by norm_num) (by norm_num) one_pos (by norm_num) start_square
    (fun _ _ _ => le_rfl) (fun _ _ _ => by norm_num) ?_
  rw [mean, le_div_iff₀ (Real.log_pos (by norm_num)), ← Real.log_pow]
  exact Real.log_le_log (by norm_num) (by norm_num)

/-- With the growth `1.001` and the kick `0.1`, the mean time to leave `10` is bounded. -/
example (count : ℕ) :
    ∑ time ∈ Finset.range count, allCoins.real (stays (coinWalk (1001 / 1000) (1 / 10)) 10 time) ≤
      8 / 7 * (Real.log ((5 * (1 / 10) ^ 2 / (2 / 1000) + (102 / 10) ^ 2) /
        (5 * (1 / 10) ^ 2 / (2 / 1000) + 1 ^ 2)) + 9) / (2 / 1000) :=
  (isNoisyGrowth_coinWalk (1001 / 1000) (1 / 10)).sum_stays_le (by norm_num) (by norm_num)
    isFreshNoise_coinDraw.hasFlatness (by norm_num) (by norm_num) zero_le_one
    (fun faces => (abs_coinWalk_zero _ _ faces).ge)
    (fun faces => (abs_coinWalk_zero _ _ faces).trans_lt (by norm_num)) (by norm_num)
    (fun _ _ _ => by norm_num) (fun _ _ _ => by norm_num) (fun _ _ _ => le_rfl)
    (fun _ _ _ => by norm_num) count

/-- With the growth `0.9` and the kick `0.1`, the noise alone keeps up the mean square `1 / 19`. -/
example : Filter.Tendsto (fun time => ∫ faces, coinWalk (9 / 10) (1 / 10) time faces ^ 2 ∂allCoins)
    Filter.atTop (nhds (1 / 19)) := by
  have limit := (isNoisyGrowth_coinWalk (9 / 10) (1 / 10)).tendsto_mean_sq
    (fun faces => (abs_coinWalk_zero _ _ faces).le) (by rw [abs_of_pos (by norm_num)]; norm_num)
  norm_num at limit ⊢
  exact limit

/-- And it leaves `3` within 1,000 updates with probability at most `2000 * exp (- 38)`. -/
example : allCoins.real (stays (coinWalk (9 / 10) (1 / 10)) 3 1000)ᶜ ≤ 2000 * Real.exp (-38) := by
  have rest : restSquare (9 / 10) (1 / 10) 1 = 1 / 19 := by norm_num [restSquare]
  have bound := (isNoisyGrowth_coinWalk (9 / 10) (1 / 10)).left_le_of_shrinks (start := 1)
    (finish := 3) (shrink := 9 / 10) (largest := 1 / 10) (isFreshNoise_coinDraw.hasTail 4)
    (by norm_num) (by norm_num) (by norm_num) (fun faces => (abs_coinWalk_zero _ _ faces).le)
    (by norm_num) (fun _ _ _ => (abs_of_pos (by norm_num)).le)
    (fun _ _ _ => (abs_of_pos (by norm_num)).le) (by norm_num) (by rw [rest]; norm_num) 1000
  rw [rest] at bound
  refine bound.trans_eq ?_
  norm_num
  ring

/-! ### The threshold -/

/-- The recipe is above the threshold. -/
example : 1 < restGrowth 0 (1 / 100 * (1 / 100)) (clearness recipeClearness √(2048 : ℕ) 2048) := by
  rw [one_lt_restGrowth_iff (by norm_num) (by norm_num) (by norm_num [recipeClearness])
    sqrt_windows_pos le_rfl zero_lt_one, threshold_of_no_wear (by norm_num) (by norm_num),
    ← clearness_sq, clearness_coin]
  norm_num [recipeClearness]

/-- At ten times the decay it is below. -/
example : restGrowth 0 (1 / 100 * (1 / 10)) (clearness recipeClearness √(2048 : ℕ) 2048) < 1 := by
  rw [restGrowth_lt_one_iff (by norm_num) (by norm_num) (by norm_num [recipeClearness])
    sqrt_windows_pos le_rfl zero_lt_one, threshold_of_no_wear (by norm_num) (by norm_num),
    ← clearness_sq, clearness_coin]
  norm_num [recipeClearness]

/-- And so it is at the decay `0.01` if an update takes another `0.0003` from the mode. -/
example : restGrowth (3 / 10000) (1 / 100 * (1 / 100))
    (clearness recipeClearness √(2048 : ℕ) 2048) < 1 := by
  rw [restGrowth_lt_one_iff (by norm_num) (by norm_num) (by norm_num [recipeClearness])
    sqrt_windows_pos (by norm_num) (by norm_num), ← clearness_sq, clearness_coin]
  norm_num [recipeClearness]

/-- Four times the batch with four times the decay is at one heat with the recipe. -/
example : restGrowth 0 (1 / 100 * (4 / 100)) (clearness recipeClearness √(2048 : ℕ) 8192) =
    1 + 1 / 100 * (4 / 100) * (recipeClearness / √(2048 : ℕ) *
      √((2 - 1 / 100 * (4 / 100)) / (1 / 100 * (4 / 100) / (8192 : ℕ))) - 1) :=
  restGrowth_eq_heat (by norm_num) (by norm_num) (by norm_num [recipeClearness]) sqrt_windows_pos
    (by norm_num)

/-- In the terms of any step: the step `0.01` beside the weights lets the pull `0.02` grow. -/
example : 1 < shareGrowth (9999 / 10000) (1 / 100) (2 / 100) :=
  (one_lt_shareGrowth_iff (by norm_num) (by norm_num) (by norm_num)).2 (by norm_num)

example : shareGrowth (9999 / 10000) (1 / 100) (2 / 100) ^ 2 ≤ 1 + (2 / 100) ^ 2 :=
  shareGrowth_sq_le (by norm_num) _ _

end Transformer.TwoBases.AdaptiveStandstill
