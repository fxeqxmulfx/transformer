module

public import Transformer.TwoBases.AdaptiveStandstill.RecipeWait

/-!
# How long the recipe waits at most

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *What it foretells*.

* `recipe_ends`: for the run of `Recipe`, with the decay `0.01`, the mean time to leave is at most
  46,000 updates. The simulation of the source, with normal draws and the warmup, has a median of
  19,700. By `recipe_lasts` the median here is at least 17,800.
* `recipe_leaves`: almost every run leaves.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

/-- **The mean time to leave is at most 46,000 updates**: the probabilities to have stayed up to an
update add up to no more. -/
theorem recipe_ends (count : ℕ) : ∑ time ∈ Finset.range count,
    allCoins.real (stays (recipeShare (1 / 100)) 64 time) ≤ 46000 := by
  obtain ⟨turn_ge, turn_le⟩ := recipe_turn
  obtain ⟨growth_ge, growth_le⟩ := recipe_growth
  have start := abs_coinShare_zero (fun _ => 1 / 100) (1 / 100) (fun _ => recipeSignal)
    (restSize_recipe_pos (decay := 1 / 100) (by norm_num) (by norm_num))
  have full_pos : (0 : ℝ) < 10003 / 10000 := by norm_num
  have least_ge : (1 : ℝ) + 201959 / 10 ^ 9 ≤
      restGrowth (1 / 100 * (1 / 100)) (recipeSignal / (10003 / 10000)) := by
    rw [restGrowth, recipeSignal]
    linarith
  have least_le : restGrowth (1 / 100 * (1 / 100)) (recipeSignal / (10003 / 10000)) ≤
      1 + 202069 / 10 ^ 9 := by
    refine le_trans ?_ growth_le
    rw [restGrowth, restGrowth]
    gcongr
    exact div_le_self (by norm_num [recipeSignal]) (by norm_num)
  have bound := (isModeRun_recipe (1 / 100)).standstill_ends (finish := 64) (near := 1)
    (least := recipeSignal) (most := recipeSignal) (full := 10003 / 10000) (by norm_num)
    (by norm_num) (by norm_num) rfl (by norm_num) (Real.sqrt_pos.2 (by norm_num))
    (fun _ _ _ => (abs_of_pos (by norm_num [recipeSignal])).le)
    (fun time faces _ => le_coinRoot _ _ _ _ time faces)
    (hasFlatness_batchNoise isFreshNoise_coinDraw (by norm_num)) (by positivity)
    (by norm_num [recipeSignal]) full_pos (by norm_num) (fun _ _ _ => le_rfl)
    (fun time faces member => ?_) (by rw [clearness_coin]; linarith)
    (by rw [clearness_coin]; nlinarith) (by rw [clearness_coin]; norm_num; nlinarith) zero_le_one
    (fun faces => (start faces).ge) (fun faces => (start faces).trans_lt (by norm_num)) count
  · -- The numbers.
    refine bound.trans ?_
    rw [clearness_coin]
    set growth := restGrowth (1 / 100 * (1 / 100)) (recipeSignal / (10003 / 10000))
    set turn := restTurn (1 / 100 * (1 / 100))
    have excess : (403958 : ℝ) / 10 ^ 9 ≤ growth ^ 2 - 1 := by nlinarith
    have excess_pos : 0 < growth ^ 2 - 1 := by linarith
    have seed_nonneg : 0 ≤ 5 * turn ^ 2 / (growth ^ 2 - 1) := by positivity
    have seed_ge : 2470 / 1000 ≤ 5 * turn ^ 2 / (growth ^ 2 - 1) := by
      rw [le_div_iff₀ excess_pos]
      nlinarith
    have root_le : √((2048 : ℕ) : ℝ) * 1 ≤ 46 := by
      rw [mul_one, Real.sqrt_le_left (by norm_num)]
      norm_num
    have reach_nonneg : 0 ≤ 201 / 200 * 64 + turn * (√((2048 : ℕ) : ℝ) * 1) := by positivity
    have reach_le : 201 / 200 * 64 + turn * (√((2048 : ℕ) : ℝ) * 1) ≤ 65 := by
      have product := mul_le_mul turn_le root_le (by positivity) (by norm_num)
      norm_num at product ⊢
      linarith
    have reach_sq := pow_le_pow_left₀ reach_nonneg reach_le 2
    have log_le : Real.log ((5 * turn ^ 2 / (growth ^ 2 - 1) +
        (201 / 200 * 64 + turn * (√((2048 : ℕ) : ℝ) * 1)) ^ 2) /
          (5 * turn ^ 2 / (growth ^ 2 - 1) + 1 ^ 2)) ≤ 7 + 12 / 100 := by
      rw [Real.log_le_iff_le_exp (by positivity)]
      calc _ ≤ (1220 : ℝ) := by
            rw [div_le_iff₀ (by positivity)]
            linarith
        _ ≤ (27182818283 / 10 ^ 10) ^ 7 * (1 + 12 / 100) := by norm_num
        _ ≤ Real.exp 1 ^ 7 * Real.exp (12 / 100) := by
            gcongr
            · exact le_trans (by norm_num) Real.exp_one_gt_d9.le
            · linarith [Real.add_one_le_exp ((12 : ℝ) / 100)]
        _ = Real.exp ((7 : ℕ) * 1 + 12 / 100) := by rw [Real.exp_add, Real.exp_natCast_mul]
        _ = Real.exp (7 + 12 / 100) := by norm_num
    rw [div_le_iff₀ excess_pos]
    linarith
  · -- The root holds hardly more than the noise: the share is at most half of its largest.
    have member_le := abs_lt_of_mem_stays member
    refine (exactRoot_le (Real.sqrt_pos.2 (by norm_num)) (by norm_num) (by norm_num) ?_).trans ?_
    · rw [← sq_abs]
      exact (pow_le_pow_left₀ (abs_nonneg _) member_le.le 2).trans (by norm_num)
    · gcongr
      rw [clearness_coin, Real.sqrt_le_left (by norm_num)]
      norm_num [recipeSignal]
/-- **Almost every run of the recipe leaves**, at one time or another. -/
theorem recipe_leaves : ∀ᵐ faces ∂allCoins, ∃ time, 64 ≤ |recipeShare (1 / 100) time faces| :=
  ae_leaves recipe_ends

/-- All but one in twenty have left by update 920,000. -/
example : allCoins.real (stays (recipeShare (1 / 100)) 64 920000) ≤ 1 / 20 :=
  (stays_le_of_sum recipe_ends 920000).trans (by norm_num)

end Transformer.TwoBases.AdaptiveStandstill
