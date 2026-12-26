module

public import Transformer.TwoBases.Cooldown.CountAlone
public import Transformer.TwoBases.Cooldown.Rest
public import Transformer.TwoBases.Cooldown.Start

/-!
# Closed cases of the other theorems

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`. `BowlExample` has the case of AdamW with
coins for the batches, and `RecipeExample` the model of the 451,632 triples. Here are the numbers alone and
the runs with normal draws.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open Finset MeasureTheory

/-! ### The mean square -/

lemma cooling_mul_le {pull : ℝ} (pull_nonneg : 0 ≤ pull) (length time : ℕ) :
    cooling (1 / 100) length time * pull ≤ pull / 100 :=
  (mul_le_mul_of_nonneg_right (cooling_le_peak (by norm_num) length time) pull_nonneg).trans_eq
    (by ring)

/-- A pull of `1` and a pull of `2`, a kick of `1 / 2` and one of `1`. -/
example (time : ℕ) : meanSquare (cooling (1 / 100) 44105) 2 (1 / 2) 0 time ≤
    meanSquare (cooling (1 / 100) 44105) 1 1 (1 / 200) time :=
  meanSquare_mono (cooling_nonneg (by norm_num) _) (by norm_num)
    (fun time => (cooling_mul_le (by norm_num) _ time).trans (by norm_num)) (by norm_num) (by norm_num)
    le_rfl (by norm_num) time

example (time : ℕ) : meanSquare (fun _ => 1 / 100) 1 1 (1 ^ 2 * (1 / 100) / (1 * (2 - 1 / 100 * 1))) time =
    1 ^ 2 * (1 / 100) / (1 * (2 - 1 / 100 * 1)) :=
  meanSquare_const (by norm_num) (by norm_num) time

/-- From the mean square `1 / 200`, half of the peak, the recipe's cooldown keeps the pull `1` at or above
the rest of the rate. -/
example (time : ℕ) : 1 ^ 2 * cooling (1 / 100) 44105 time / (2 * 1) ≤
    meanSquare (cooling (1 / 100) 44105) 1 1 (1 / 200) (time + 1) :=
  rest_le_meanSquare one_pos (cooling_nonneg (by norm_num) _) (cooling_antitone (by norm_num) _)
    (by linarith [cooling_le_peak (by norm_num : (0 : ℝ) ≤ 1 / 100) 44105 0]) time

/-- And the pull `1` follows the rate until 5,795 updates before the end. -/
example {time : ℕ} (before : time ≤ 44105 - 5795) :
    meanSquare (cooling (1 / 100) 44105) 1 1 0 time ≤
      1 ^ 2 * cooling (1 / 100) 44105 time / (1 * (2 - 1 - 1 / 100)) :=
  meanSquare_le_of_slow one_pos (fun time => cooling_mul_le zero_le_one _ time) (by norm_num)
    (fun time before => cooling_slow (left := 5795) (by norm_num) one_pos one_pos (by norm_num)
      (by norm_num) (by norm_num) (by lia))
    (by
      have := cooling_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 100) 44105 0
      norm_num
      linarith) before

/-- Two updates of the rate `1 / 100` take at most the share `4 / 100` of the mean square `1` away, and add
at most `2 / 100 ^ 2`. -/
example : 96 / 100 ≤ meanSquare (fun _ => 1 / 100) 1 1 1 2 ∧
    meanSquare (fun _ => 1 / 100) 1 1 1 2 ≤ 1 + 2 / 100 ^ 2 := by
  have low := le_meanSquare_of_sum (rate := fun _ => 1 / 100) (pull := 1) (kick := 1) (start := 1)
    zero_le_one (fun _ => by norm_num) zero_le_one 2
  have high := meanSquare_le_add_sum (rate := fun _ => 1 / 100) (pull := 1) (kick := 1) (start := 1)
    zero_le_one (fun _ => by norm_num) (fun _ => by norm_num) zero_le_one 2
  norm_num [sum_range_succ] at low high ⊢
  exact ⟨low, high⟩

/-! ### The end of the cooldown -/

example := meanSquare_end_le (peak := 1 / 100) (pull := 1) (kick := 1) (start := 0) (length := 44105)
  (left := 5795) (by norm_num) one_pos (by norm_num) (by norm_num) le_rfl (by norm_num) (by norm_num)
  (by
    have := cooling_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 100) 44105 0
    norm_num
    linarith)

example := le_meanSquare_end (peak := 1 / 100) (pull := 1) (kick := 1) (start := 1 / 200)
  (length := 44105) (left := 3600) (by norm_num) one_pos (by norm_num) (by norm_num) (by norm_num)
  (by
    norm_num
    nlinarith [Real.pi_lt_d4, Real.pi_pos])
  (by linarith [cooling_le_peak (by norm_num : (0 : ℝ) ≤ 1 / 100) 44105 0])

/-- A cooldown of 10,000 updates with the pull `10` stops to follow 1,000 updates before its end. -/
example := le_meanSquare_end_of_stall (peak := 1 / 100) (pull := 10) (kick := 1) (start := 1 / 2000)
  (stall := 1000) (length := 10000) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by linarith [cooling_le_peak (by norm_num : (0 : ℝ) ≤ 1 / 100) 10000 0])

example := meanSquare_end_le_of_stall (peak := 1 / 100) (pull := 10) (kick := 1) (start := 0)
  (stall := 1000) (length := 10000) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) le_rfl
  (div_nonneg (mul_nonneg (by norm_num) (cooling_nonneg (by norm_num) _ _)) (by norm_num))

/-- The pull `1 / 2000` with the recipe's cooldown: at least half of the mean square stays. -/
example := half_le_meanSquare_end (peak := 1 / 100) (pull := 1 / 2000) (kick := 1) (start := 1)
  (length := 44105) (by norm_num) (by norm_num) (by norm_num) zero_le_one (by norm_num)

/-- A start at the minimum itself, and one a hundred times above the rest of the peak. -/
example := le_meanSquare_end_of_nonneg (peak := 1 / 100) (pull := 10) (kick := 1) (start := 0)
  (stall := 1000) (length := 10000) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) le_rfl

example := meanSquare_end_le_add_start (peak := 1 / 100) (pull := 10) (kick := 1) (start := 1 / 20)
  (stall := 1000) (length := 10000) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num)

/-- The rate `0.0099` of the update 400,000, as the program has it. -/
example := recipe_rate_eq (time := 3057) (by norm_num)

example := recipe_fall (pull := 1) (kick := 1) (start := 1 ^ 2 * cooling (1 / 100) 44105 0 / (2 * 1))
  (by norm_num) (by norm_num) le_rfl (by
    have := cooling_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 100) 44105 0
    norm_num
    linarith)

/-- The pull `3` and the kick `2`, from the rest of the rate `0.01`. -/
example := recipe_file_mem (pull := 3) (kick := 2)
  (start := 2 ^ 2 * (1 / 100) / (3 * (2 - 1 / 100 * 3))) (by norm_num) (by norm_num) rfl

/-! ### Normal draws -/

example := (isNormalRun_normalPlace (cooling (1 / 100) 44105) 1 1 1).law 44105

example (margin : ℝ) := (isNormalRun_normalPlace (cooling (1 / 100) 44105) 1 1 1).wrong_eq (time := 44105)
  (meanSquare_pos (by norm_num) (fun time => by
    have := cooling_mul_le zero_le_one 44105 time
    linarith) _) margin

/-- Half of the spread at the height `1`: the fourth power of the chance, doubled, is a lower bound. -/
example : (2 * tail 1) ^ ((2 : ℝ) ^ 2) ≤ 2 * tail (2 * 1) := tail_rpow_le zero_le_one one_le_two

example : tail (7 / 2) ≤ density (7 / 2) / (7 / 2) := tail_le_density_div (by norm_num)

example := sum_tail_mem (height := fun triple : Fin 3 => (triple : ℝ)) (fun _ => by positivity)
  (one_le_two : (1 : ℝ) ≤ 2)

/-- Half of four triples: all margins are `0`, and two answers stay wrong on the mean. -/
example : ∑ _triple : Fin 4, tail (3 * 0) = (Fintype.card (Fin 4) : ℝ) / 2 :=
  sum_tail_eq_of_half (height := fun _ => 0) (fun _ => le_rfl) (by norm_num [tail_zero]) (by norm_num)

/-- The 111 wrong triples of the seed `0` after 400,000 updates. -/
example := count_alone_does_not_tell (count := 451632) (wrong := 111) (by norm_num) (by norm_num)

end Transformer.TwoBases.Cooldown
