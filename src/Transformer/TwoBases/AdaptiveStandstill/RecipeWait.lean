module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Transformer.TwoBases.AdaptiveStandstill.Main
public import Transformer.TwoBases.AdaptiveStandstill.Recipe

/-!
# How long the recipe waits at least

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *What it foretells*. For
the run of `Recipe`: the rate `0.01`, 2,048 windows an update, the clearness `0.02136`, a start at the
share `1` or `-1`, and an end at the share `64`, half of the length of all the weights.

* `recipe_lasts`: with probability at least `1 / 2` the mode has not been left by update 17,800.
* `recipe_stays`: at the decay `0.1` the probability to have left by update 441,047, the length of the
  recorded runs, is at most `1 / 10 ^ 13`.

The rate is constant here, without a warmup and a cooldown. The numbers are those of the model.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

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

/-- The factor of the recipe at an update is `1.000202`. -/
lemma recipe_growth : (1 : ℝ) + 202066 / 10 ^ 9 ≤ restGrowth (1 / 100 * (1 / 100)) recipeSignal ∧
    restGrowth (1 / 100 * (1 / 100)) recipeSignal ≤ 1 + 202069 / 10 ^ 9 := by
  obtain ⟨low, high⟩ := recipe_turn
  rw [restGrowth, recipeSignal]
  constructor <;> linarith

/-- **With probability at least `1 / 2` the mode has not been left by update 17,800.** -/
theorem recipe_lasts : allCoins.real (stays (recipeShare (1 / 100)) 64 17800)ᶜ ≤ 1 / 2 := by
  obtain ⟨turn_ge, turn_le⟩ := recipe_turn
  obtain ⟨growth_ge, growth_le⟩ := recipe_growth
  have square := coinShare_zero_sq (fun _ => 1 / 100) (1 / 100) (fun _ => recipeSignal)
    (restSize_recipe_pos (decay := 1 / 100) (by norm_num) (by norm_num))
  have bound := (isModeRun_recipe (1 / 100)).standstill_lasts (finish := 64) (by norm_num)
    (by norm_num) (by norm_num) rfl (by norm_num) (Real.sqrt_pos.2 (by norm_num))
    (most := recipeSignal) (fun _ _ _ => (abs_of_pos (by norm_num [recipeSignal])).le)
    (fun time faces _ => le_coinRoot _ _ _ _ time faces) (by norm_num)
    (by rw [clearness_coin]; linarith)
    ((integrable_const (1 : ℝ)).congr (.of_forall fun faces => (square faces).symm)) 17800
  change _ ≤ _ * ((∫ faces, coinShare _ _ _ _ 0 faces ^ 2 ∂allCoins + _) / _) at bound
  simp only [square, clearness_coin, integral_const, probReal_univ, smul_eq_mul, mul_one] at bound
  refine bound.trans ?_
  set growth := restGrowth (1 / 100 * (1 / 100)) recipeSignal
  set turn := restTurn (1 / 100 * (1 / 100))
  have growth_pos : 0 < growth := by linarith
  -- The factor of the square over 17,800 updates is at most `1361`.
  have power : (growth ^ 2) ^ 17800 ≤ 1361 := by
    have exponential : growth ≤ Real.exp (202069 / 10 ^ 9) := by
      linarith [Real.add_one_le_exp ((202069 : ℝ) / 10 ^ 9)]
    have rest_le : Real.exp (194 / 1000) ≤ 1241 / 1000 := by
      have below := Real.one_sub_le_exp_neg (194 / 1000)
      rw [Real.exp_neg, le_inv_comm₀ (by norm_num) (Real.exp_pos _)] at below
      exact below.trans (by norm_num)
    calc (growth ^ 2) ^ 17800 = growth ^ 35600 := by rw [← pow_mul]
      _ ≤ Real.exp (202069 / 10 ^ 9) ^ 35600 := pow_le_pow_left₀ growth_pos.le exponential _
      _ = Real.exp ((35600 : ℕ) * (202069 / 10 ^ 9)) := (Real.exp_natCast_mul _ _).symm
      _ ≤ Real.exp ((7 : ℕ) * 1 + 194 / 1000) := Real.exp_le_exp.2 (by norm_num)
      _ = Real.exp 1 ^ 7 * Real.exp (194 / 1000) := by rw [Real.exp_add, Real.exp_natCast_mul]
      _ ≤ (27182818286 / 10 ^ 10) ^ 7 * (1241 / 1000) := by
          gcongr
          exact Real.exp_one_lt_d9.le.trans (by norm_num)
      _ ≤ 1361 := by norm_num
  have excess : (404172 : ℝ) / 10 ^ 9 ≤ growth ^ 2 - 1 := by nlinarith
  have seed_le : turn ^ 2 / (growth ^ 2 - 1) ≤ 495 / 1000 := by
    rw [div_le_iff₀ (by linarith)]
    nlinarith
  have seed_nonneg : 0 ≤ turn ^ 2 / (growth ^ 2 - 1) := div_nonneg (sq_nonneg _) (by linarith)
  have ratio : (1 + turn ^ 2 / (growth ^ 2 - 1)) / (64 ^ 2 + turn ^ 2 / (growth ^ 2 - 1)) ≤
      365 / 10 ^ 6 := by
    rw [div_le_iff₀ (by positivity)]
    linarith
  calc (growth ^ 2) ^ 17800 * _ ≤ 1361 * (365 / 10 ^ 6) := by gcongr
    _ ≤ 1 / 2 := by norm_num

/-- **At the decay `0.1` the mode is hardly ever left**: the probability to have left by update
441,047 is at most `1 / 10 ^ 13`. -/
theorem recipe_stays : allCoins.real (stays (recipeShare (1 / 10)) 64 441047)ᶜ ≤ 1 / 10 ^ 13 := by
  obtain ⟨turn_ge, turn_le⟩ : (447101 : ℝ) / 10 ^ 7 ≤ restTurn (1 / 100 * (1 / 10)) ∧
      restTurn (1 / 100 * (1 / 10)) ≤ 447102 / 10 ^ 7 :=
    restTurn_mem (by norm_num) (by norm_num) (by norm_num)
  have start := abs_coinShare_zero (fun _ => 1 / 100) (1 / 10) (fun _ => recipeSignal)
    (restSize_recipe_pos (decay := 1 / 10) (by norm_num) (by norm_num))
  have bound := (isModeRun_recipe (1 / 10)).standstill_stays (finish := 64) (start := 1)
    (most := recipeSignal) (tail := 1) (by norm_num) (by norm_num) (by norm_num) rfl (by norm_num)
    (Real.sqrt_pos.2 (by norm_num)) (fun _ _ _ => (abs_of_pos (by norm_num [recipeSignal])).le)
    (fun time faces _ => le_coinRoot _ _ _ _ time faces)
    (hasTail_batchNoise isFreshNoise_coinDraw (by norm_num)) one_pos (by norm_num [recipeSignal])
    (by rw [clearness_coin, restGrowth, recipeSignal]; linarith) (fun faces => (start faces).le)
    (by norm_num) 441047
  rw [clearness_coin] at bound
  set growth := restGrowth (1 / 100 * (1 / 10)) recipeSignal with growth_def
  have growth_le : growth ≤ 1 - 449 / 10 ^ 7 := by
    rw [growth_def, restGrowth, recipeSignal]
    linarith
  have growth_ge : 999 / 1000 ≤ growth := by
    rw [growth_def, restGrowth, recipeSignal]
    linarith
  set turn := restTurn (1 / 100 * (1 / 10))
  have turn_sq : 4 * (turn * 1) ^ 2 ≤ 7997 / 10 ^ 6 := by nlinarith
  have left : 8979 / 10 ^ 8 ≤ 1 - growth ^ 2 := by nlinarith
  have exponent_ge : 11227 / 10 ^ 6 ≤ restRate growth turn 1 := by
    rw [restRate, le_div_iff₀ (by positivity)]
    nlinarith
  have exponent_le : restRate growth turn 1 ≤ 1 := by
    rw [restRate, div_le_one (by positivity)]
    nlinarith
  refine bound.trans ?_
  have start_le : max 1 (restRate growth turn 1 * 1 ^ 2) ≤ 1 := max_le le_rfl (by linarith)
  have finish_ge : (45 : ℕ) * 1 ≤ restRate growth turn 1 * 64 ^ 2 := by
    push_cast
    linarith
  calc ((441047 : ℕ) : ℝ) * (Real.exp (max 1 (restRate growth turn 1 * 1 ^ 2)) *
          Real.exp (-(restRate growth turn 1 * 64 ^ 2)))
      ≤ 441047 * (Real.exp 1 * Real.exp (-((45 : ℕ) * 1))) := by
        push_cast at finish_ge ⊢
        gcongr
    _ = 441047 / Real.exp 1 ^ 44 := by
        rw [Real.exp_neg, Real.exp_natCast_mul]
        field_simp
    _ ≤ 441047 / (27182818283 / 10 ^ 10) ^ 44 := by
        gcongr
        exact le_trans (by norm_num) Real.exp_one_gt_d9.le
    _ ≤ 1 / 10 ^ 13 := by norm_num

end Transformer.TwoBases.AdaptiveStandstill
