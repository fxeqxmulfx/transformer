module

public import Transformer.TwoBases.AdaptiveStandstill.Order
public import Transformer.TwoBases.AdaptiveStandstill.RecipeWait
public import Transformer.TwoBases.AdaptiveStandstill.Schedule

/-!
# Closed cases of the general theorems

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`. `RecipeWait` and
`RecipeLeave` are closed cases of the three theorems of `Main`. Here are the others: a walk with one
growth and one kick, `coinWalk`, for the theorems about an `IsNoisyGrowth`, the recipe for the
threshold, the recipe with its warmup for every schedule, and a saddle of the fourth order.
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

/-- With the growth `0.9` and the kick `0.1`, the time to leave `10` is at least exponential. -/
example (time : ℕ) : allCoins.real (stays (coinWalk (9 / 10) (1 / 10)) 10 time)ᶜ ≤
    time * (Real.exp (max 1 (restRate (9 / 10) (1 / 10) 1 * 1 ^ 2)) *
      Real.exp (-(restRate (9 / 10) (1 / 10) 1 * 10 ^ 2))) :=
  (isNoisyGrowth_coinWalk (9 / 10) (1 / 10)).left_le_of_shrinks isFreshNoise_coinDraw.hasTail one_pos
    (by norm_num) (by norm_num) (by norm_num) (fun faces => (abs_coinWalk_zero _ _ faces).le)
    (by norm_num) (fun _ _ _ => (abs_of_pos (by norm_num)).le)
    (fun _ _ _ => (abs_of_pos (by norm_num)).le) time

/-! ### The threshold -/

/-- The recipe is above the threshold. -/
example : 1 < restGrowth (1 / 100 * (1 / 100)) (clearness recipeSignal √(2048 : ℕ) 2048) := by
  rw [one_lt_restGrowth_iff (by norm_num) (by norm_num) (by norm_num [recipeSignal])
    (Real.sqrt_pos.2 (by norm_num)), ← clearness_sq, clearness_coin]
  norm_num [recipeSignal]

/-- At ten times the decay it is below. -/
example : restGrowth (1 / 100 * (1 / 10)) (clearness recipeSignal √(2048 : ℕ) 2048) < 1 := by
  rw [restGrowth_lt_one_iff (by norm_num) (by norm_num) (by norm_num [recipeSignal])
    (Real.sqrt_pos.2 (by norm_num)), ← clearness_sq, clearness_coin]
  norm_num [recipeSignal]

/-- In the terms of any step: the step `0.01` beside the weights lets the clearness `0.02` grow. -/
example : 1 < shareGrowth (9999 / 10000) (1 / 100) (2 / 100) :=
  (one_lt_shareGrowth_iff (by norm_num) (by norm_num) (by norm_num)).2 (by norm_num)

example : shareGrowth (9999 / 10000) (1 / 100) (2 / 100) ^ 2 ≤ 1 + (2 / 100) ^ 2 :=
  shareGrowth_sq_le (by norm_num) _ _

/-! ### A schedule -/

/-- The warmup of the recipe: the rate rises on a line to `0.01` in 4,410 updates. -/
noncomputable def warmupRate (time : ℕ) : ℝ := min ((time + 1) / 441000) (1 / 100)

lemma warmupRate_pos (time : ℕ) : 0 < warmupRate time := lt_min (by positivity) (by norm_num)

lemma warmupRate_le (time : ℕ) : warmupRate time ≤ 1 / 100 := min_le_right _ _

/-- With this warmup and with weights that start at the size `0.1`, the share has not reached `64` by
update 700 with probability at least `1 / 2`. It is no more than 700 because the largest step is taken
to be as long as the weights after it, which holds for every schedule. -/
example : allCoins.real (stays
    (coinShare warmupRate (1 / 100) (fun _ => recipeSignal) (1 / 10)) 64 700)ᶜ ≤ 1 / 2 := by
  have square := coinShare_zero_sq warmupRate (1 / 100) (fun _ => recipeSignal)
    (size := 1 / 10) (by norm_num)
  have run := isModeRun_coin warmupRate (1 / 100) (signal := fun _ => recipeSignal)
    continuous_const (1 / 10)
  refine run.windows_needed (finish := 64) (most := recipeSignal) (largest := 1)
    (by norm_num [plainSize])
    (fun time => (warmupRate_pos time).le)
    (fun time => by linarith [warmupRate_le time]) (by norm_num)
    (Real.sqrt_pos.2 (by norm_num)) (by norm_num [recipeSignal]) (by norm_num)
    (fun _ _ _ => (abs_of_pos (by norm_num [recipeSignal])).le)
    (fun time faces _ => le_coinRoot _ _ _ _ time faces)
    (fun time => (run.rate_le time).trans_eq (one_mul _).symm)
    ((integrable_const (1 : ℝ)).congr (.of_forall fun faces => (square faces).symm)) (by norm_num)
    one_pos ?_
  have seen : ((700 * 2048 : ℕ) : ℝ) * (recipeSignal / √(2048 : ℕ)) ^ 2 ≤ 32 / 100 := by
    rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg _), recipeSignal]
    norm_num
  have mean : ∫ faces, share (plainSize warmupRate (1 / 100) (1 / 10))
      (coinAlong warmupRate (1 / 100) (fun _ => recipeSignal) (1 / 10)) 0 faces ^ 2 ∂allCoins = 1 := by
    change ∫ faces, coinShare warmupRate (1 / 100) (fun _ => recipeSignal) (1 / 10) 0 faces ^ 2
      ∂allCoins = 1
    simp only [square, integral_const, probReal_univ, smul_eq_mul, mul_one]
  rw [mean, clearness_coin]
  refine seen.trans ((Real.le_log_iff_exp_le (by positivity)).2 ?_)
  have half : Real.exp (16 / 100) ≤ 100 / 84 := by
    have below := Real.one_sub_le_exp_neg (16 / 100)
    rw [Real.exp_neg, le_inv_comm₀ (by norm_num) (Real.exp_pos _)] at below
    exact below.trans (by norm_num)
  calc Real.exp (32 / 100) = Real.exp (16 / 100) ^ 2 := by
        rw [← Real.exp_natCast_mul]
        norm_num
    _ ≤ (100 / 84) ^ 2 := pow_le_pow_left₀ (Real.exp_pos _).le half 2
    _ ≤ _ := by norm_num [recipeSignal]

/-! ### A saddle of the fourth order -/

/-- At the decay `0.1` the signal `0.881 * (share / 128) ^ 2` is below the threshold up to the share
`15`, and the time to pass it is at least exponential. -/
example (time : ℕ) :
    let growth := restGrowth (1 / 100 * (1 / 10))
      (clearness (orderSignal (881 / 1000) 16384 2 15) √(2048 : ℕ) 2048)
    let exponent := restRate growth (restTurn (1 / 100 * (1 / 10))) 1
    allCoins.real (stays (coinShare (fun _ => 1 / 100) (1 / 10) (orderSignal (881 / 1000) 16384 2)
      (restSize (1 / 100) (1 / 10))) 15 time)ᶜ ≤
        time * (Real.exp (max 1 (exponent * 1 ^ 2)) * Real.exp (-(exponent * 15 ^ 2))) := by
  have length : √(16384 : ℝ) = 128 := by
    rw [show (16384 : ℝ) = 128 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have smooth : Continuous (orderSignal (881 / 1000) 16384 2) := by
    unfold orderSignal
    fun_prop
  obtain ⟨-, turn_le⟩ : (0 : ℝ) ≤ restTurn (1 / 100 * (1 / 10)) ∧
      restTurn (1 / 100 * (1 / 10)) ≤ 447102 / 10 ^ 7 :=
    restTurn_mem (by norm_num) (by norm_num) (by norm_num)
  exact (isModeRun_coin (fun _ => 1 / 100) (1 / 10) smooth _).high_order_stays (by norm_num)
    (by norm_num) (by norm_num) rfl (by norm_num) (Real.sqrt_pos.2 (by norm_num)) (by norm_num)
    (fun time faces _ => le_coinRoot _ _ _ _ time faces)
    (hasTail_batchNoise isFreshNoise_coinDraw (by norm_num)) one_pos
    (by
      rw [clearness_coin, restGrowth, orderSignal, length, abs_of_pos (by norm_num)]
      linarith)
    (fun faces => (abs_coinShare_zero _ _ _ (restSize_recipe_pos (by norm_num) (by norm_num))
      faces).le) (by norm_num) time

example : ∃ finish > 0, orderSignal 1 16384 1 finish < 1 / 1000 :=
  lt_threshold_of_small 1 16384 one_ne_zero (by norm_num)

end Transformer.TwoBases.AdaptiveStandstill
