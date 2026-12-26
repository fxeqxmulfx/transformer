module

public import Transformer.TwoBases.Cooldown.BowlExample

/-!
# Closed cases of the theorems on a noisy place

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *The model*. `mean_sq_mem_of_growth`
(`Bowl`) and `mean_cosh_le_of_growth` (`Seldom`) speak of any place that an update multiplies by a factor
and kicks. Here they are for the run with coins of `BowlExample`: its factor is `1 - rate * pull` with a
pull between `10` and `80` that swings with the place, and its kick is `rate` times a number between
`10 / 11` and `1`.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open MeasureTheory AdaptiveStandstill

/-- The rate of an update of this run is at most `1 / 100`. -/
lemma coin_rate_mem (time : ℕ) :
    0 ≤ cooling (1 / 100) 10000 time ∧ cooling (1 / 100) 10000 time ≤ 1 / 100 :=
  ⟨cooling_nonneg (by norm_num) _ _, cooling_le_peak (by norm_num) _ _⟩

/-- The factor of an update. -/
lemma coin_growth_mem (time : ℕ) (faces : ℕ → Bool) :
    1 - cooling (1 / 100) 10000 time * 80 ≤ 1 - cooling (1 / 100) 10000 time *
        (1 / 100 + coinBend (coinPlace time faces) / coinRoot (coinPlace time faces)) ∧
      1 - cooling (1 / 100) 10000 time *
        (1 / 100 + coinBend (coinPlace time faces) / coinRoot (coinPlace time faces)) ≤
          1 - cooling (1 / 100) 10000 time * 10 := by
  obtain ⟨low, high⟩ := coin_pull_mem time faces
  have rate_nonneg := (coin_rate_mem time).1
  constructor <;> gcongr

/-- The size of its kick. -/
lemma abs_coin_kick (time : ℕ) (faces : ℕ → Bool) :
    |-(cooling (1 / 100) 10000 time * (1 / √(2048 : ℕ) / coinRoot (coinPlace time faces)))| =
      cooling (1 / 100) 10000 time * (1 / √(2048 : ℕ) / coinRoot (coinPlace time faces)) := by
  rw [abs_neg, abs_of_nonneg (mul_nonneg (coin_rate_mem time).1 _)]
  linarith [(coin_kick_mem time faces).1]

example := mean_sq_mem_of_growth isBowlRun_coins.isNoisyGrowth abs_coinPlace_zero
  (fun time => (coin_rate_mem time).1) (highPull := 80) (lowPull := 10) (lowKick := 10 / 11)
  (highKick := 1) (fun time => by linarith [(coin_rate_mem time).2]) (by norm_num) coin_growth_mem
  fun time faces => by
    rw [abs_coin_kick]
    exact ⟨mul_le_mul_of_nonneg_left (coin_kick_mem time faces).1 (coin_rate_mem time).1,
      mul_le_mul_of_nonneg_left (coin_kick_mem time faces).2 (coin_rate_mem time).1⟩

/-- For the slope `100`, which a kick of at most `1 / 100` brings to the limit `1` of the tail. -/
example := mean_cosh_le_of_growth isBowlRun_coins.isNoisyGrowth (isFreshNoise_coinDraw.hasTail 1)
  abs_coinPlace_zero (fun time => (coin_rate_mem time).1) (lowPull := 10) (highKick := 1) (by norm_num)
  zero_le_one (fun time faces => by
    rw [abs_of_nonneg (by linarith [(coin_growth_mem time faces).1, (coin_rate_mem time).2])]
    exact (coin_growth_mem time faces).2)
  (fun time faces => by
    rw [abs_coin_kick]
    exact mul_le_mul_of_nonneg_left (coin_kick_mem time faces).2 (coin_rate_mem time).1)
  10000 (slope := 100) (by norm_num) fun time => by linarith [(coin_rate_mem time).2]

end Transformer.TwoBases.Cooldown
