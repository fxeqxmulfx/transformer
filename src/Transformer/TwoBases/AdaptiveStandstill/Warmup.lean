module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Transformer.TwoBases.AdaptiveStandstill.Recipe
public import Transformer.TwoBases.AdaptiveStandstill.Schedule

/-!
# The least time with the warmup of the recipe

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *What it foretells*. A
closed case of `Schedule`. The rate rises on a line to `0.01` in 4,410 updates and stays there. The
weights start at the root mean square `√(1 / 128)`, as those of the network do, and grow.

* `warmupRate_le_size`: no step is longer than `0.036` of the weights after it. During the warmup the
  square of the size is at least a cubic in the time, and after it at least `1 / 10`.
* `warmup_lasts`: so the coin run of `Recipe` with this schedule in place of a constant rate has not
  been left by update 13,000 with probability at least `1 / 2`. `RecipeWait` has 17,000 for a constant
  rate and weights at rest.

The cooldown is left out: in the recorded runs it begins at update 396,942.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

/-- The warmup of the recipe: the rate rises on a line to `0.01` in 4,410 updates. -/
noncomputable def warmupRate (time : ℕ) : ℝ := min ((time + 1) / 441000) (1 / 100)

lemma warmupRate_pos (time : ℕ) : 0 < warmupRate time := lt_min (by positivity) (by norm_num)

lemma warmupRate_le (time : ℕ) : warmupRate time ≤ 1 / 100 := min_le_right _ _

lemma warmupRate_of_lt {time : ℕ} (early : time < 4410) : warmupRate time = (time + 1) / 441000 := by
  have limited : ((time + 1 : ℕ) : ℝ) ≤ (4410 : ℕ) := Nat.cast_le.2 early
  push_cast at limited
  exact min_eq_left (by rw [div_le_iff₀ (by norm_num)]; linarith)

/-- The size of the weights under this schedule, with the decay `0.01`. -/
noncomputable def warmupSize : ℕ → ℝ := plainSize warmupRate (1 / 100) √(1 / 128)

/-- An update loses at most twice `rate * decay` of the square of the size and adds that of the step. -/
lemma le_warmupSize_succ (time : ℕ) :
    (1 - 2 * (warmupRate time * (1 / 100))) * warmupSize time ^ 2 + warmupRate time ^ 2 ≤
      warmupSize (time + 1) ^ 2 := by
  change _ ≤ √(((1 - warmupRate time * (1 / 100)) * warmupSize time) ^ 2 + warmupRate time ^ 2) ^ 2
  rw [Real.sq_sqrt (by positivity), mul_pow]
  nlinarith [mul_nonneg (sq_nonneg (warmupRate time * (1 / 100))) (sq_nonneg (warmupSize time))]

/-- What the square of the size is at least during the warmup. -/
noncomputable def warmupFloor (time : ℝ) : ℝ :=
  1 / 128 * (1 - time ^ 2 / 22050000) + time ^ 3 / (4 * 441000 ^ 2)

lemma warmupFloor_le {time : ℕ} (early : time ≤ 4410) : warmupFloor time ≤ warmupSize time ^ 2 := by
  induction time with
  | zero =>
    change _ ≤ √(1 / 128) ^ 2
    rw [Real.sq_sqrt (by norm_num), warmupFloor]
    norm_num
  | succ time previous =>
    have before := previous (by omega)
    refine le_trans ?_ (le_warmupSize_succ time)
    rw [warmupRate_of_lt (by omega)]
    have limited : (time : ℝ) + 1 ≤ 4410 := by exact_mod_cast early
    have nonneg : (0 : ℝ) ≤ time := Nat.cast_nonneg time
    set last : ℝ := (time : ℝ)
    have kept : 0 ≤ 1 - 2 * ((last + 1) / 441000 * (1 / 100)) := by linarith
    refine le_trans ?_ (add_le_add_left (mul_le_mul_of_nonneg_left before kept) _)
    push_cast
    rw [warmupFloor, warmupFloor]
    -- What the decay takes from the cubic is less than what the step adds beyond it.
    have cubic : (last + 1) * last ^ 3 ≤ (last + 1) ^ 2 * 4410 ^ 2 := by
      have inner : last ^ 3 ≤ (last + 1) * 4410 ^ 2 := by
        calc last ^ 3 = last * last ^ 2 := by ring
          _ ≤ (last + 1) * 4410 ^ 2 := by gcongr <;> linarith
      calc (last + 1) * last ^ 3 ≤ (last + 1) * ((last + 1) * 4410 ^ 2) := by gcongr
        _ = _ := by ring
    have quartic : 0 ≤ (last + 1) * last ^ 2 := by positivity
    norm_num
    nlinarith

/-- After the warmup the square of the size stays at least `1 / 10`. -/
lemma tenth_le_warmupSize (later : ℕ) : 1 / 10 ≤ warmupSize (4410 + later) ^ 2 := by
  induction later with
  | zero =>
    refine le_trans ?_ (warmupFloor_le le_rfl)
    norm_num [warmupFloor]
  | succ later previous =>
    refine le_trans ?_ (le_warmupSize_succ (4410 + later))
    have peak : warmupRate (4410 + later) = 1 / 100 := by
      refine min_eq_right ?_
      have nonneg : (0 : ℝ) ≤ later := Nat.cast_nonneg later
      rw [div_le_div_iff₀ (by norm_num) (by norm_num)]
      push_cast
      linarith
    rw [peak]
    linarith

/-- **No step is longer than `0.036` of the weights after it.** -/
theorem warmupRate_le_size (time : ℕ) : warmupRate time ≤ 36 / 1000 * warmupSize (time + 1) := by
  have size_nonneg : 0 ≤ warmupSize (time + 1) := Real.sqrt_nonneg _
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [mul_pow]
  rcases lt_or_ge time 4410 with early | late
  · refine le_trans ?_ (mul_le_mul_of_nonneg_left (warmupFloor_le early) (by norm_num))
    rw [warmupRate_of_lt early, warmupFloor]
    push_cast
    have next_nonneg : (0 : ℝ) ≤ (time : ℝ) + 1 := by positivity
    set next : ℝ := (time : ℝ) + 1
    norm_num
    nlinarith [mul_nonneg (sq_nonneg (next - 2242)) (by linarith : 0 ≤ next + 1121)]
  · obtain ⟨later, rfl⟩ := Nat.exists_eq_add_of_le late
    have size := tenth_le_warmupSize (later + 1)
    rw [← add_assoc] at size
    have small := pow_le_pow_left₀ (warmupRate_pos (4410 + later)).le (warmupRate_le _) 2
    linarith

/-- **With the warmup of the recipe at least half of the runs have not left by update 13,000.** -/
theorem warmup_lasts : allCoins.real (stays
    (coinShare warmupRate (1 / 100) 0 (1 / 50) recipeSignal √(1 / 128)) 64 13000)ᶜ ≤ 1 / 2 := by
  have size_pos : (0 : ℝ) < √(1 / 128) := Real.sqrt_pos.2 (by norm_num)
  have square := coinShare_zero_sq warmupRate (1 / 100) 0 (1 / 50) recipeSignal size_pos
  have run := isModeRun_coin warmupRate (1 / 100) 0 (1 / 50) continuous_recipeSignal √(1 / 128)
  have clear_pos : 0 < recipeClearness := by norm_num [recipeClearness]
  refine run.windows_needed (finish := 64) (most := recipeClearness) (largest := 36 / 1000)
    (low := 1 - 1 / 50) size_pos (fun time => (warmupRate_pos time).le)
    (fun time => by linarith [warmupRate_le time]) (fun _ => ⟨le_rfl, zero_le_one⟩) (by norm_num)
    sqrt_windows_pos clear_pos (by norm_num) (by norm_num)
    (fun time faces member => (recipeSignal_mem (abs_lt_of_mem_stays member)).2)
    (fun time faces _ => le_coinRoot _ _ _ (by norm_num) _ _ time faces) warmupRate_le_size
    ((integrable_const (1 : ℝ)).congr (.of_forall fun faces => (square faces).symm)) (by norm_num)
    (by norm_num) ?_
  have seen : ((13000 * 2048 : ℕ) : ℝ) * (recipeClearness / √(2048 : ℕ)) ^ 2 ≤
      (1 - 1 / 50) ^ 2 * (6 + 18 / 100) := by
    rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg _), recipeClearness]
    norm_num
  have mean : ∫ faces, share (plainSize warmupRate (1 / 100) √(1 / 128))
      (coinAlong warmupRate (1 / 100) 0 (1 / 50) recipeSignal √(1 / 128)) 0 faces ^ 2 ∂allCoins =
        1 := by
    change ∫ faces, coinShare warmupRate (1 / 100) 0 (1 / 50) recipeSignal √(1 / 128) 0 faces ^ 2
      ∂allCoins = 1
    simp only [square, integral_const, probReal_univ, smul_eq_mul, mul_one]
  rw [mean, clearness_coin]
  refine seen.trans (mul_le_mul_of_nonneg_left ((Real.le_log_iff_exp_le (by positivity)).2 ?_)
    (by norm_num))
  have rest_le : Real.exp (18 / 100) ≤ 100 / 82 := by
    have below := Real.one_sub_le_exp_neg (18 / 100)
    rw [Real.exp_neg, le_inv_comm₀ (by norm_num) (Real.exp_pos _)] at below
    exact below.trans (by norm_num)
  calc Real.exp (6 + 18 / 100) = Real.exp 1 ^ 6 * Real.exp (18 / 100) := by
        rw [← Real.exp_natCast_mul, ← Real.exp_add]
        norm_num
    _ ≤ (27182818286 / 10 ^ 10) ^ 6 * (100 / 82) := by
        gcongr
        exact Real.exp_one_lt_d9.le.trans (by norm_num)
    _ ≤ _ := by norm_num [recipeClearness]

end Transformer.TwoBases.AdaptiveStandstill
