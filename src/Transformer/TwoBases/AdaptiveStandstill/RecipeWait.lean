module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Transformer.TwoBases.AdaptiveStandstill.Main
public import Transformer.TwoBases.AdaptiveStandstill.Recipe

/-!
# How long a run with the numbers of the recipe waits at least

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *What it foretells*. For
every run of the model with the numbers in `IsRecipeRun`: the rate `0.01`, 2,048 windows an update,
draws of the windows of at most 20 standard deviations, a clearness between three quarters of
`0.02136` and all of it, a root between `0.98` and `1.021` times the noise of the batch, a start at a
share of at most `1`, and an end at the share `64`, half of the length of 16,384 weights.

* `IsRecipeRun.lasts`: at the decay `0.01` the mode has not been left by update 17,000 with
  probability at least `1 / 2`.
* `isRecipeRun_coin`, `recipe_lasts`: the closed case of `Recipe`.

`RecipeLeave` has the most time, and what holds at the decay `0.1`. The rate is constant here, without
the warmup and the cooldown of the recorded runs. `Warmup` has the warmup. The numbers are those of
the model, with a clearness that was fitted.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω}

/-- A run of the model with the numbers of the recipe and any decay. All but `size 0` and the start is
asked for only while the run stays below the share `64`. -/
structure IsRecipeRun (μ : Measure Ω) (seen : Filtration ℕ space) (bound : ℝ) (draw : ℕ → Ω → ℝ)
    (decay spread : ℝ) (signal root : ℕ → Ω → ℝ) (size : ℕ → ℝ) (along : ℕ → Ω → ℝ) : Prop where
  fresh : IsFreshNoise μ seen bound draw
  bound_le : bound ≤ 20
  run : IsModeRun μ (everyBatch seen 2048) (√(2048 : ℕ) * bound) (batchNoise draw 2048)
    (fun _ => 1 / 100) decay (fun _ => 0) spread 2048 signal root size along
  spread_pos : 0 < spread
  rest : size 0 = restSize (1 / 100) decay
  start_le : ∀ ω, |share size along 0 ω| ≤ 1
  clear_le : ∀ time, ∀ ω ∈ stays (share size along) 64 time,
    clearness |signal time ω| spread 2048 ≤ recipeClearness
  clear_ge : ∀ time, ∀ ω ∈ stays (share size along) 64 time,
    3 / 4 * recipeClearness ≤ clearness (signal time ω) spread 2048
  root_ge : ∀ time, ∀ ω ∈ stays (share size along) 64 time,
    49 / 50 * (spread / √(2048 : ℕ)) ≤ root time ω
  root_le : ∀ time, ∀ ω ∈ stays (share size along) 64 time,
    root time ω ≤ 1021 / 1000 * (spread / √(2048 : ℕ))

/-- The coin run of `Recipe` has these numbers. -/
theorem isRecipeRun_coin {decay : ℝ} (decay_pos : 0 < decay) (decay_lt : decay < 100) :
    IsRecipeRun allCoins coinsSeen 1 coinDraw decay √(2048 : ℕ)
      (fun time faces => recipeSignal (recipeShare decay time faces))
      (coinRoot (fun _ => 1 / 100) decay 0 (1 / 50) recipeSignal (restSize (1 / 100) decay))
      (plainSize (fun _ => 1 / 100) decay (restSize (1 / 100) decay))
      (coinAlong (fun _ => 1 / 100) decay 0 (1 / 50) recipeSignal (restSize (1 / 100) decay)) where
  fresh := isFreshNoise_coinDraw
  bound_le := by norm_num
  run := isModeRun_coin _ _ _ _ continuous_recipeSignal _
  spread_pos := sqrt_windows_pos
  rest := rfl
  start_le faces := (abs_coinShare_zero _ _ _ _ _ (restSize_recipe_pos decay_pos decay_lt) faces).le
  clear_le time faces member := by
    rw [clearness_coin]
    exact (recipeSignal_mem (abs_lt_of_mem_stays member)).2
  clear_ge time faces member := by
    rw [clearness_coin]
    exact (recipeSignal_mem (abs_lt_of_mem_stays member)).1
  root_ge time faces _ := by
    refine le_trans (le_of_eq ?_) (le_coinRoot _ _ _ (by norm_num) _ _ time faces)
    norm_num
  root_le time faces member := by
    have small : |recipeShare decay time faces| < 64 := abs_lt_of_mem_stays member
    have clear := (recipeSignal_mem small).2
    have swing := (coinSwing_mem (depth := 1 / 50) (by norm_num) time faces).2
    have noise_pos : 0 < √((2048 : ℕ) : ℝ) / √((2048 : ℕ) : ℝ) :=
      div_pos sqrt_windows_pos sqrt_windows_pos
    have exact_le := exactRoot_le (signal := recipeSignal (recipeShare decay time faces))
      sqrt_windows_pos (batch := 2048) (by norm_num) (weights := 16384)
      (share := recipeShare decay time faces) (by norm_num) (by
        rw [← sq_abs]
        exact (pow_le_pow_left₀ (abs_nonneg _) small.le 2).trans (by norm_num))
    rw [clearness_coin] at exact_le
    have root : √(1 + recipeSignal (recipeShare decay time faces) ^ 2) ≤ 10003 / 10000 := by
      rw [Real.sqrt_le_left (by norm_num), ← sq_abs]
      have squares := pow_le_pow_left₀ (abs_nonneg _) clear 2
      norm_num [recipeClearness] at squares ⊢
      linarith
    calc _ ≤ (1 + 1 / 50) * (10003 / 10000 * (√((2048 : ℕ) : ℝ) / √((2048 : ℕ) : ℝ))) :=
          mul_le_mul swing (exact_le.trans (mul_le_mul_of_nonneg_right root noise_pos.le))
            (Real.sqrt_nonneg _) (by norm_num)
      _ ≤ _ := by linarith

/-- Two bounds of the step beside the weights at rest, from their squares. -/
lemma restTurn_mem {product low high : ℝ} (high_nonneg : 0 ≤ high)
    (above : low ^ 2 ≤ product * (2 - product)) (below : product * (2 - product) ≤ high ^ 2) :
    low ≤ restTurn product ∧ restTurn product ≤ high := by
  have form : 1 - (1 - product) ^ 2 = product * (2 - product) := by ring
  rw [restTurn, form]
  exact ⟨Real.le_sqrt_of_sq_le above, Real.sqrt_le_iff.2 ⟨high_nonneg, below⟩⟩

lemma recipe_turn : (141417 : ℝ) / 10 ^ 7 ≤ restTurn (1 / 100 * (1 / 100)) ∧
    restTurn (1 / 100 * (1 / 100)) ≤ 141418 / 10 ^ 7 :=
  restTurn_mem (by norm_num) (by norm_num) (by norm_num)

/-- The factor of the recipe under the smallest root is `1.000208`. -/
lemma recipe_growth :
    (1 : ℝ) + 20823 / 10 ^ 8 ≤ restGrowth 0 (1 / 100 * (1 / 100)) (recipeClearness / (49 / 50)) ∧
      restGrowth 0 (1 / 100 * (1 / 100)) (recipeClearness / (49 / 50)) ≤ 1 + 208235 / 10 ^ 9 := by
  obtain ⟨low, high⟩ := recipe_turn
  rw [restGrowth, recipeClearness]
  constructor <;> linarith

namespace IsRecipeRun

variable {μ : Measure Ω} [IsProbabilityMeasure μ] {seen : Filtration ℕ space} {bound decay spread : ℝ}
  {draw signal root along : ℕ → Ω → ℝ} {size : ℕ → ℝ}

omit [IsProbabilityMeasure μ] in
lemma signal_le (numbers : IsRecipeRun μ seen bound draw decay spread signal root size along)
    (time : ℕ) (ω : Ω) (member : ω ∈ stays (share size along) 64 time) :
    |signal time ω| ≤ recipeClearness * (spread / √(2048 : ℕ)) :=
  (clearness_le_iff numbers.spread_pos (by norm_num)).1 (numbers.clear_le time ω member)

/-- **With probability at least `1 / 2` the mode has not been left by update 17,000.** -/
theorem lasts (numbers : IsRecipeRun μ seen bound draw (1 / 100) spread signal root size along) :
    μ.real (stays (share size along) 64 17000)ᶜ ≤ 1 / 2 := by
  obtain ⟨turn_ge, turn_le⟩ := recipe_turn
  obtain ⟨growth_ge, growth_le⟩ := recipe_growth
  have square_le : ∀ ω, share size along 0 ω ^ 2 ≤ 1 := fun ω => by
    rw [← sq_abs]
    exact pow_le_one₀ (abs_nonneg _) (numbers.start_le ω)
  have start_square : Integrable (fun ω => share size along 0 ω ^ 2) μ := by
    refine Integrable.of_bound (((numbers.run.start_known.mono (Filtration.le _ 0)).mul_const
      (size 0)⁻¹).pow 2).aestronglyMeasurable 1 (.of_forall fun ω => ?_)
    rw [Real.norm_of_nonneg (sq_nonneg _)]
    exact square_le ω
  have mean_le : ∫ ω, share size along 0 ω ^ 2 ∂μ ≤ 1 :=
    (integral_mono start_square (integrable_const 1) square_le).trans_eq (by simp)
  have bound := numbers.run.standstill_lasts (finish := 64) (by norm_num) (by norm_num) (by norm_num)
    zero_lt_one numbers.rest (by norm_num) numbers.spread_pos (low := 49 / 50) (by norm_num)
    numbers.signal_le numbers.root_ge (by norm_num)
    (by rw [clearness_scaled _ numbers.spread_pos (by norm_num)]; linarith) start_square 17000
  rw [clearness_scaled _ numbers.spread_pos (by norm_num)] at bound
  refine bound.trans ?_
  rw [restKick, sub_zero, one_mul]
  set growth := restGrowth 0 (1 / 100 * (1 / 100)) (recipeClearness / (49 / 50))
  set turn := restTurn (1 / 100 * (1 / 100))
  have growth_pos : 0 < growth := by linarith
  -- The factor of the square over 17,000 updates is at most `1193`.
  have power : (growth ^ 2) ^ 17000 ≤ 1193 := by
    have exponential : growth ≤ Real.exp (208235 / 10 ^ 9) := by
      linarith [Real.add_one_le_exp ((208235 : ℝ) / 10 ^ 9)]
    have rest_le : Real.exp (8 / 100) ≤ 100 / 92 := by
      have below := Real.one_sub_le_exp_neg (8 / 100)
      rw [Real.exp_neg, le_inv_comm₀ (by norm_num) (Real.exp_pos _)] at below
      exact below.trans (by norm_num)
    calc (growth ^ 2) ^ 17000 = growth ^ 34000 := by rw [← pow_mul]
      _ ≤ Real.exp (208235 / 10 ^ 9) ^ 34000 := pow_le_pow_left₀ growth_pos.le exponential _
      _ = Real.exp ((34000 : ℕ) * (208235 / 10 ^ 9)) := (Real.exp_natCast_mul _ _).symm
      _ ≤ Real.exp ((7 : ℕ) * 1 + 8 / 100) := Real.exp_le_exp.2 (by norm_num)
      _ = Real.exp 1 ^ 7 * Real.exp (8 / 100) := by rw [Real.exp_add, Real.exp_natCast_mul]
      _ ≤ (27182818286 / 10 ^ 10) ^ 7 * (100 / 92) := by
          gcongr
          exact Real.exp_one_lt_d9.le.trans (by norm_num)
      _ ≤ 1193 := by norm_num
  have excess : (41646 : ℝ) / 10 ^ 8 ≤ growth ^ 2 - 1 := by nlinarith
  have seed_le : (turn / (49 / 50)) ^ 2 / (growth ^ 2 - 1) ≤ 501 / 1000 := by
    rw [div_le_iff₀ (by linarith), div_pow, div_le_iff₀ (by norm_num)]
    nlinarith
  have seed_nonneg : 0 ≤ (turn / (49 / 50)) ^ 2 / (growth ^ 2 - 1) :=
    div_nonneg (sq_nonneg _) (by linarith)
  have ratio : (∫ ω, share size along 0 ω ^ 2 ∂μ + (turn / (49 / 50)) ^ 2 / (growth ^ 2 - 1)) /
      (64 ^ 2 + (turn / (49 / 50)) ^ 2 / (growth ^ 2 - 1)) ≤ 367 / 10 ^ 6 := by
    rw [div_le_iff₀ (by positivity)]
    linarith
  calc (growth ^ 2) ^ 17000 * _ ≤ 1193 * (367 / 10 ^ 6) := by gcongr
    _ ≤ 1 / 2 := by norm_num

end IsRecipeRun

/-- The closed case: at least half of the coin runs have not left by update 17,000. -/
theorem recipe_lasts : allCoins.real (stays (recipeShare (1 / 100)) 64 17000)ᶜ ≤ 1 / 2 :=
  (isRecipeRun_coin (by norm_num) (by norm_num)).lasts

end Transformer.TwoBases.AdaptiveStandstill
