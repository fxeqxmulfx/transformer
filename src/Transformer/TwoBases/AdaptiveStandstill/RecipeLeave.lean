module

public import Transformer.TwoBases.AdaptiveStandstill.RecipeWait

/-!
# How long a run with the numbers of the recipe waits at most, and the decay that holds it

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *What it foretells*. For
every run of the model with the numbers in `IsRecipeRun`:

* `IsRecipeRun.ends`: at the decay `0.01` the mean time to leave is at most 77,000 updates. The
  simulation of the source puts it at 22,900 for the signal of `modeLoss` and a root without a swing,
  so the constant of the theorem is far from sharp. `IsRecipeRun.leaves`: almost every run leaves.
* `IsRecipeRun.seldom_leaves`: at the decay `0.1` the probability to have left by update 441,047, the
  length of the recorded runs, is at most `1 / 10 ^ 13`.
* `recipe_ends`, `recipe_leaves`, `recipe_stays`: the closed case of `Recipe`.

The rate is constant. In a cooldown the steps get smaller, and a run that stood at the decay `0.1` may
leave: three of five recorded ones did.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {seen : Filtration ℕ space} {bound spread : ℝ} {draw signal root along : ℕ → Ω → ℝ} {size : ℕ → ℝ}

namespace IsRecipeRun

/-- **The mean time to leave is at most 77,000 updates**: the probabilities to have stayed up to an
update add up to no more. -/
theorem ends (numbers : IsRecipeRun μ seen bound draw (1 / 100) spread signal root size along)
    (count : ℕ) :
    ∑ time ∈ Finset.range count, μ.real (stays (share size along) 64 time) ≤ 77000 := by
  obtain ⟨turn_ge, turn_le⟩ := recipe_turn
  obtain ⟨-, most_le⟩ := recipe_growth
  obtain ⟨-, root_le⟩ := sqrt_windows_mem
  have scaled := fun level => clearness_scaled level (batch := 2048) numbers.spread_pos (by norm_num)
  have bound_ge := numbers.fresh.one_le_bound
  have bound_le := numbers.bound_le
  have least_mem : (1 : ℝ) + 12188 / 10 ^ 8 ≤
        restGrowth 0 (1 / 100 * (1 / 100)) (3 / 4 * recipeClearness / (1021 / 1000)) ∧
      restGrowth 0 (1 / 100 * (1 / 100)) (3 / 4 * recipeClearness / (1021 / 1000)) ≤
        1 + 1219 / 10 ^ 7 := by
    rw [restGrowth, recipeClearness]
    constructor <;> linarith
  obtain ⟨least_ge, least_le⟩ := least_mem
  have result := numbers.run.standstill_ends (finish := 64) (near := 0)
    (least := 3 / 4 * recipeClearness * (spread / √(2048 : ℕ)))
    (most := recipeClearness * (spread / √(2048 : ℕ))) (full := 1021 / 1000) (low := 49 / 50)
    (by norm_num) (by norm_num) (by norm_num) zero_lt_one numbers.rest (by norm_num)
    numbers.spread_pos (by norm_num) numbers.signal_le numbers.root_ge
    (hasFlatness_batchNoise numbers.fresh (by norm_num)) (by positivity)
    (mul_nonneg (by norm_num [recipeClearness])
      (div_pos numbers.spread_pos sqrt_windows_pos).le) (by norm_num)
    (fun time ω member => (le_clearness_iff numbers.spread_pos (by norm_num)).1
      (numbers.clear_ge time ω member)) numbers.root_le (by rw [scaled]; linarith)
    (by rw [scaled]; nlinarith [recipe_growth.1])
    (by
      rw [scaled]
      have flat : 4 + 3 * bound ^ 2 / ((2048 : ℕ) : ℝ) ≤ 5 := by
        norm_num
        nlinarith
      exact (mul_le_mul_of_nonneg_left flat (by nlinarith)).trans (by nlinarith)) le_rfl
    (fun ω => abs_nonneg _)
    (fun ω => (numbers.start_le ω).trans_lt (by norm_num)) count
  refine result.trans ?_
  rw [scaled, restKick, sub_zero, one_mul]
  set growth := restGrowth 0 (1 / 100 * (1 / 100)) (3 / 4 * recipeClearness / (1021 / 1000))
  set turn := restTurn (1 / 100 * (1 / 100))
  have excess_ge : (24376 : ℝ) / 10 ^ 8 ≤ growth ^ 2 - 1 := by nlinarith
  have excess_le : growth ^ 2 - 1 ≤ 24382 / 10 ^ 8 := by nlinarith
  have excess_pos : 0 < growth ^ 2 - 1 := by linarith
  have seed_ge : 427 / 100 ≤ 5 * (turn / (49 / 50)) ^ 2 / (growth ^ 2 - 1) := by
    rw [le_div_iff₀ excess_pos, div_pow]
    norm_num
    nlinarith
  have reach_le : 201 / 200 * 64 + turn / (49 / 50) * (√((2048 : ℕ) : ℝ) * bound) ≤ 774 / 10 := by
    have product : √((2048 : ℕ) : ℝ) * bound ≤ 4526 / 100 * 20 :=
      mul_le_mul root_le bound_le (by linarith) (by norm_num)
    have kick : turn / (49 / 50) ≤ 14431 / 10 ^ 6 := by
      rw [div_le_iff₀ (by norm_num)]
      linarith
    have moved := mul_le_mul kick product (by positivity) (by norm_num)
    norm_num at moved ⊢
    linarith
  have reach_sq := pow_le_pow_left₀ (by positivity) reach_le 2
  have log_le : Real.log ((5 * (turn / (49 / 50)) ^ 2 / (growth ^ 2 - 1) +
      (201 / 200 * 64 + turn / (49 / 50) * (√((2048 : ℕ) : ℝ) * bound)) ^ 2) /
        (5 * (turn / (49 / 50)) ^ 2 / (growth ^ 2 - 1) + 0 ^ 2)) ≤ 7 + 3 / 10 := by
    rw [Real.log_le_iff_le_exp (by positivity)]
    calc _ ≤ (1405 : ℝ) := by
          rw [div_le_iff₀ (by positivity)]
          linarith
      _ ≤ (27182818283 / 10 ^ 10) ^ 7 * (1 + 3 / 10) := by norm_num
      _ ≤ Real.exp 1 ^ 7 * Real.exp (3 / 10) := by
          gcongr
          · exact le_trans (by norm_num) Real.exp_one_gt_d9.le
          · linarith [Real.add_one_le_exp ((3 : ℝ) / 10)]
      _ = Real.exp (7 + 3 / 10) := by rw [← Real.exp_natCast_mul, ← Real.exp_add]; norm_num
  rw [div_le_iff₀ excess_pos]
  linarith

/-- **Almost every run leaves**, at one time or another. -/
theorem leaves (numbers : IsRecipeRun μ seen bound draw (1 / 100) spread signal root size along) :
    ∀ᵐ ω ∂μ, ∃ time, 64 ≤ |share size along time ω| :=
  ae_leaves numbers.ends

/-- **At the decay `0.1` the mode is hardly ever left** at a constant rate: the probability to have
left by update 441,047 is at most `1 / 10 ^ 13`. -/
theorem seldom_leaves
    (numbers : IsRecipeRun μ seen bound draw (1 / 10) spread signal root size along) :
    μ.real (stays (share size along) 64 441047)ᶜ ≤ 1 / 10 ^ 13 := by
  obtain ⟨turn_ge, turn_le⟩ : (447101 : ℝ) / 10 ^ 7 ≤ restTurn (1 / 100 * (1 / 10)) ∧
      restTurn (1 / 100 * (1 / 10)) ≤ 447102 / 10 ^ 7 :=
    restTurn_mem (by norm_num) (by norm_num) (by norm_num)
  obtain ⟨root_ge, -⟩ := sqrt_windows_mem
  have scaled := fun level => clearness_scaled level (batch := 2048) numbers.spread_pos (by norm_num)
  have bound_ge := numbers.fresh.one_le_bound
  have bound_le := numbers.bound_le
  have growth_mem : (1 : ℝ) - 2552 / 10 ^ 8 ≤
        restGrowth 0 (1 / 100 * (1 / 10)) (recipeClearness / (49 / 50)) ∧
      restGrowth 0 (1 / 100 * (1 / 10)) (recipeClearness / (49 / 50)) ≤ 1 - 2549 / 10 ^ 8 := by
    rw [restGrowth, recipeClearness]
    constructor <;> linarith
  -- The noise of a batch has nearly the tail of a normal draw for slopes of at most `1 / 10`.
  have tails := hasTail_batchNoise numbers.fresh (batch := 2048) (by norm_num) (limit := 1 / 10)
    (by norm_num) ((by linarith : 1 / 10 * bound ≤ 45).trans root_ge)
  set tail := √(1 + 1 / 10 * bound / (2 * √((2048 : ℕ) : ℝ))) with tail_eq
  have part_nonneg : 0 ≤ 1 / 10 * bound / (2 * √((2048 : ℕ) : ℝ)) :=
    div_nonneg (by linarith) (by positivity)
  have tail_sq : tail ^ 2 = 1 + 1 / 10 * bound / (2 * √((2048 : ℕ) : ℝ)) :=
    Real.sq_sqrt (by linarith)
  have tail_sq_le : tail ^ 2 ≤ 1023 / 1000 := by
    rw [tail_sq, ← le_sub_iff_add_le', div_le_iff₀ (by positivity)]
    exact (by linarith : _ ≤ (1023 / 1000 - 1) * (2 * (45 : ℝ))).trans
      (mul_le_mul_of_nonneg_left (by gcongr) (by norm_num))
  have tail_sq_ge : 1 ≤ tail ^ 2 := by linarith
  have tail_pos : 0 < tail := Real.sqrt_pos.2 (by linarith)
  obtain ⟨growth_ge, growth_le⟩ := growth_mem
  set growth := restGrowth 0 (1 / 100 * (1 / 10)) (recipeClearness / (49 / 50)) with growth_eq
  set kick := restKick 0 (1 / 100 * (1 / 10)) / (49 / 50) with kick_eq
  have kick_ge : 45622 / 10 ^ 6 ≤ kick := by
    rw [kick_eq, restKick, le_div_iff₀ (by norm_num)]; linarith
  have kick_le : kick ≤ 45623 / 10 ^ 6 := by
    rw [kick_eq, restKick, div_le_iff₀ (by norm_num)]; linarith
  have gap_ge : 5097 / 10 ^ 8 ≤ 1 - growth ^ 2 := by nlinarith
  have gap_le : 1 - growth ^ 2 ≤ 5104 / 10 ^ 8 := by nlinarith
  have gap_pos : 0 < 1 - growth ^ 2 := by linarith
  have rest_le : restSquare growth kick tail ≤ 42 := by
    rw [restSquare, div_le_iff₀ gap_pos, mul_pow]
    nlinarith [mul_le_mul (pow_le_pow_left₀ (by linarith) kick_le 2) tail_sq_le (sq_nonneg _)
      (by norm_num)]
  have rest_ge : 40 ≤ restSquare growth kick tail := by
    rw [restSquare, le_div_iff₀ gap_pos, mul_pow]
    nlinarith [mul_le_mul (pow_le_pow_left₀ (by norm_num) kick_ge 2) tail_sq_ge zero_le_one
      (sq_nonneg _)]
  have result := numbers.run.standstill_stays (finish := 64) (start := 1) (low := 49 / 50)
    (by norm_num) (by norm_num) (by norm_num) zero_lt_one numbers.rest (by norm_num)
    numbers.spread_pos (by norm_num) numbers.signal_le numbers.root_ge tails tail_pos
    (mul_nonneg (by norm_num [recipeClearness]) (div_pos numbers.spread_pos sqrt_windows_pos).le)
    (by rw [scaled]; linarith) numbers.start_le (by norm_num)
    (by
      rw [scaled, ← growth_eq, ← kick_eq, div_mul_eq_mul_div, div_le_iff₀ (by linarith)]
      linarith) 441047
  rw [scaled, ← growth_eq, ← kick_eq] at result
  have far : ((47 : ℕ) : ℝ) * 1 ≤ (64 - 1) ^ 2 / (2 * restSquare growth kick tail) := by
    rw [le_div_iff₀ (by linarith)]
    norm_num
    linarith
  refine result.trans ?_
  calc ((441047 : ℕ) : ℝ) * (2 * Real.exp (-((64 - 1) ^ 2 / (2 * restSquare growth kick tail))))
      ≤ (441047 : ℕ) * (2 * Real.exp (-((47 : ℕ) * 1))) := by gcongr
    _ = 882094 / Real.exp 1 ^ 47 := by
        rw [Real.exp_neg, Real.exp_natCast_mul]
        push_cast
        ring
    _ ≤ 882094 / (27182818283 / 10 ^ 10) ^ 47 := by
        gcongr
        exact le_trans (by norm_num) Real.exp_one_gt_d9.le
    _ ≤ 1 / 10 ^ 13 := by norm_num

end IsRecipeRun

/-! ### The closed case -/

theorem recipe_ends (count : ℕ) : ∑ time ∈ Finset.range count,
    allCoins.real (stays (recipeShare (1 / 100)) 64 time) ≤ 77000 :=
  (isRecipeRun_coin (by norm_num) (by norm_num)).ends count

theorem recipe_leaves : ∀ᵐ faces ∂allCoins, ∃ time, 64 ≤ |recipeShare (1 / 100) time faces| :=
  (isRecipeRun_coin (by norm_num) (by norm_num)).leaves

theorem recipe_stays : allCoins.real (stays (recipeShare (1 / 10)) 64 441047)ᶜ ≤ 1 / 10 ^ 13 :=
  (isRecipeRun_coin (by norm_num) (by norm_num)).seldom_leaves

end Transformer.TwoBases.AdaptiveStandstill
