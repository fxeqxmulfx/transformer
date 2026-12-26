module

public import Transformer.TwoBases.AdaptiveStandstill.RecipeWait

/-!
# A mode of higher order is below the threshold at small shares

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *What it foretells*. A
product of several small layers bends the loss down only at a higher order: its signal is
`steep * |share / √weights| ^ power`, and `power` is the order of the saddle less 2.

* `lt_threshold_of_small`: for `power ≠ 0` every threshold is above the signal of all shares that are
  small enough.
* `IsModeRun.high_order_stays`: up to a share `finish` at which the clearness is still below the
  threshold, the bound of `standstill_stays` holds for the time to pass it.

**This is a barrier only if `finish` is several times the size at which the noise holds the share.**
That size is about `1` or more, so a threshold that is reached at a share of about `1` holds nothing:

* `fourth_order_lasts`: at the rate and the decay `0.01` the signal `0.881 * (share / 128) ^ 2` is
  below the threshold up to the share `11`, and at least three quarters of the runs have not passed
  the share `9` by update 20,000.
* The last example: with `0.881 * share / 128`, of the third order, the factor of the share is above
  `1` from the share `1.04` on. In the simulation of the source all runs leave.

That the saddle of the networks has such an order is not shown.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

/-- The signal of a mode of the order `power + 2`. -/
noncomputable def orderSignal (steep weights : ℝ) (power : ℕ) (share : ℝ) : ℝ :=
  steep * (|share| / √weights) ^ power

lemma continuous_orderSignal (steep weights : ℝ) (power : ℕ) :
    Continuous (orderSignal steep weights power) := by
  unfold orderSignal
  fun_prop

lemma abs_orderSignal_le {steep weights share finish : ℝ} (steep_nonneg : 0 ≤ steep) (power : ℕ)
    (small : |share| ≤ finish) :
    |orderSignal steep weights power share| ≤ orderSignal steep weights power finish := by
  rw [orderSignal, orderSignal, abs_of_nonneg (by positivity)]
  gcongr steep * (?_ / √weights) ^ power
  exact small.trans (le_abs_self finish)

/-- **At small enough shares the signal of a higher order is below any threshold.** -/
theorem lt_threshold_of_small (steep weights : ℝ) {power : ℕ} (power_ne : power ≠ 0)
    {threshold : ℝ} (threshold_pos : 0 < threshold) :
    ∃ finish > 0, orderSignal steep weights power finish < threshold := by
  have near : ∀ᶠ share in nhds (0 : ℝ), orderSignal steep weights power share < threshold :=
    (continuous_orderSignal steep weights power).continuousAt.eventually (gt_mem_nhds (by
      rw [orderSignal, abs_zero, zero_div, zero_pow power_ne, mul_zero]
      exact threshold_pos))
  obtain ⟨finish, below, positive⟩ :=
    ((near.filter_mono nhdsWithin_le_nhds).and self_mem_nhdsWithin :
      ∀ᶠ share in nhdsWithin (0 : ℝ) (Set.Ioi 0), _ ∧ _).exists
  exact ⟨finish, positive, below⟩

example : ∃ finish > 0, orderSignal 1 16384 1 finish < 1 / 1000 :=
  lt_threshold_of_small 1 16384 one_ne_zero (by norm_num)

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound limit tail rate decay wear spread low steep weights finish
    start : ℝ} {batch power : ℕ} {size : ℕ → ℝ} {noise root along : ℕ → Ω → ℝ}

/-- **Up to a share that is still below the threshold**, the bound of `standstill_stays` holds for the
signal of a higher order: the probability to have passed `finish` by an update is at most the number
of updates times `2 * exp (- (finish - start) ^ 2 / (2 * rest))`. It says something only if `finish` is
several times `√rest`, the size at which the noise holds the share. -/
theorem IsModeRun.high_order_stays
    (run : IsModeRun μ past bound noise (fun _ => rate) decay (fun _ => wear) spread batch
      (fun time ω => orderSignal steep weights power (share size along time ω)) root size along)
    (rate_pos : 0 < rate) (decay_pos : 0 < decay) (product_lt : rate * decay < 1) (wear_lt : wear < 1)
    (at_rest : size 0 = restSize rate decay) (batch_pos : 0 < batch) (spread_pos : 0 < spread)
    (low_pos : 0 < low) (steep_nonneg : 0 ≤ steep)
    (root_ge : ∀ time, ∀ ω ∈ stays (share size along) finish time,
      low * (spread / √batch) ≤ root time ω)
    (tails : HasTail μ past limit tail noise) (tail_pos : 0 < tail)
    (shrinks : restGrowth wear (rate * decay)
      (clearness (orderSignal steep weights power finish) spread batch / low) < 1)
    (start_le : ∀ ω, |share size along 0 ω| ≤ start) (start_lt : start < finish)
    (limit_ge : (finish - start) / restSquare (restGrowth wear (rate * decay)
      (clearness (orderSignal steep weights power finish) spread batch / low))
        (restKick wear (rate * decay) / low) tail * (restKick wear (rate * decay) / low) ≤ limit)
    (time : ℕ) :
    let rest := restSquare (restGrowth wear (rate * decay)
      (clearness (orderSignal steep weights power finish) spread batch / low))
        (restKick wear (rate * decay) / low) tail
    μ.real (stays (share size along) finish time)ᶜ ≤
      time * (2 * Real.exp (-((finish - start) ^ 2 / (2 * rest)))) :=
  run.standstill_stays rate_pos decay_pos product_lt wear_lt at_rest batch_pos spread_pos low_pos
    (fun _ _ member => abs_orderSignal_le steep_nonneg power (abs_lt_of_mem_stays member).le) root_ge
      tails tail_pos (by rw [orderSignal]; positivity) shrinks start_le start_lt limit_ge time

/-! ### Closed cases at the rate and the decay of the recipe -/

lemma sqrt_weights : √(16384 : ℝ) = 128 := by
  rw [show (16384 : ℝ) = 128 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]

/-- **A mode of the fourth order that waits**: with the clearness `0.881 * (share / 128) ^ 2` at least
three quarters of the coin runs have not passed the share `9` by update 20,000. -/
theorem fourth_order_lasts : allCoins.real (stays (coinShare (fun _ => 1 / 100) (1 / 100) 0 0
    (orderSignal (881 / 1000) 16384 2) (restSize (1 / 100) (1 / 100))) 9 20000)ᶜ ≤ 1 / 4 := by
  obtain ⟨turn_ge, turn_le⟩ := recipe_turn
  obtain ⟨windows_ge, -⟩ := sqrt_windows_mem
  have growth_mem : (1 : ℝ) - 3841 / 10 ^ 8 ≤ restGrowth 0 (1 / 100 * (1 / 100))
        (clearness (orderSignal (881 / 1000) 16384 2 9) √(2048 : ℕ) 2048 / (1 - 0)) ∧
      restGrowth 0 (1 / 100 * (1 / 100))
        (clearness (orderSignal (881 / 1000) 16384 2 9) √(2048 : ℕ) 2048 / (1 - 0)) ≤
          1 - 384 / 10 ^ 7 := by
    rw [clearness_coin, restGrowth, orderSignal, sqrt_weights, abs_of_pos (by norm_num)]
    constructor <;> linarith
  have tails := hasTail_batchNoise isFreshNoise_coinDraw (batch := 2048) (by norm_num)
    (limit := 1 / 20) (by norm_num) (le_trans (by norm_num) windows_ge)
  set tail := √(1 + 1 / 20 * 1 / (2 * √((2048 : ℕ) : ℝ)))
  have part_nonneg : 0 ≤ 1 / 20 * 1 / (2 * √((2048 : ℕ) : ℝ)) := by positivity
  have tail_sq : tail ^ 2 = 1 + 1 / 20 * 1 / (2 * √((2048 : ℕ) : ℝ)) := Real.sq_sqrt (by linarith)
  have tail_sq_le : tail ^ 2 ≤ 1001 / 1000 := by
    rw [tail_sq, ← le_sub_iff_add_le', div_le_iff₀ (by positivity)]
    exact (by norm_num : _ ≤ (1001 / 1000 - 1) * (2 * (45 : ℝ))).trans
      (mul_le_mul_of_nonneg_left (by gcongr) (by norm_num))
  have result := (isModeRun_coin (fun _ => 1 / 100) (1 / 100) 0 0
    (continuous_orderSignal (881 / 1000) 16384 2) _).high_order_stays (finish := 9) (start := 1)
    (low := 1 - 0) (by norm_num) (by norm_num) (by norm_num) zero_lt_one rfl (by norm_num)
    sqrt_windows_pos (by norm_num) (by norm_num)
    (fun time faces _ => le_coinRoot _ _ _ (by norm_num) _ _ time faces) tails
    (Real.sqrt_pos.2 (by linarith)) (by linarith [growth_mem.2])
    (fun faces => (abs_coinShare_zero _ _ _ _ _ (restSize_recipe_pos (by norm_num) (by norm_num))
      faces).le) (by norm_num)
  obtain ⟨growth_ge, growth_le⟩ := growth_mem
  set growth := restGrowth 0 (1 / 100 * (1 / 100))
    (clearness (orderSignal (881 / 1000) 16384 2 9) √(2048 : ℕ) 2048 / (1 - 0))
  have kick_eq : restKick 0 (1 / 100 * (1 / 100)) / (1 - 0) = restTurn (1 / 100 * (1 / 100)) := by
    rw [restKick, sub_zero, one_mul, div_one]
  rw [kick_eq] at result
  set turn := restTurn (1 / 100 * (1 / 100))
  have gap_ge : 7679 / 10 ^ 8 ≤ 1 - growth ^ 2 := by nlinarith
  have gap_le : 1 - growth ^ 2 ≤ 7682 / 10 ^ 8 := by nlinarith
  have gap_pos : 0 < 1 - growth ^ 2 := by linarith
  have rest_le : restSquare growth turn tail ≤ 261 / 100 := by
    rw [restSquare, div_le_iff₀ gap_pos, mul_pow]
    nlinarith [mul_le_mul (pow_le_pow_left₀ (by linarith) turn_le 2) tail_sq_le (sq_nonneg _)
      (by norm_num)]
  have rest_ge : 26 / 10 ≤ restSquare growth turn tail := by
    rw [restSquare, le_div_iff₀ gap_pos, mul_pow]
    nlinarith [mul_le_mul (pow_le_pow_left₀ (by norm_num) turn_ge 2)
      (by linarith : 1 ≤ tail ^ 2) zero_le_one (sq_nonneg _)]
  have far : ((12 : ℕ) : ℝ) * 1 ≤ (9 - 1) ^ 2 / (2 * restSquare growth turn tail) := by
    rw [le_div_iff₀ (by linarith)]
    norm_num
    linarith
  refine (result (by
    rw [div_mul_eq_mul_div, div_le_iff₀ (by linarith)]
    linarith) 20000).trans ?_
  calc ((20000 : ℕ) : ℝ) * (2 * Real.exp (-((9 - 1) ^ 2 / (2 * restSquare growth turn tail))))
      ≤ (20000 : ℕ) * (2 * Real.exp (-((12 : ℕ) * 1))) := by gcongr
    _ = 40000 / Real.exp 1 ^ 12 := by
        rw [Real.exp_neg, Real.exp_natCast_mul]
        push_cast
        ring
    _ ≤ 40000 / (27182818283 / 10 ^ 10) ^ 12 := by
        gcongr
        exact le_trans (by norm_num) Real.exp_one_gt_d9.le
    _ ≤ 1 / 4 := by norm_num

/-- **A mode of the third order that does not**: its factor is above `1` at the share `1.04`, about the
size of any direction. -/
example : 1 < restGrowth 0 (1 / 100 * (1 / 100))
    (clearness (orderSignal (881 / 1000) 16384 1 (104 / 100)) √(2048 : ℕ) 2048) := by
  rw [clearness_coin, restGrowth, orderSignal, sqrt_weights, abs_of_pos (by norm_num)]
  linarith [recipe_turn.1]

end Transformer.TwoBases.AdaptiveStandstill
