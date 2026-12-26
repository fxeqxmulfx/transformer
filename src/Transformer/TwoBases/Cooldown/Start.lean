module

public import Transformer.TwoBases.Cooldown.Stall

/-!
# The end of the cooldown, whatever the start

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *The end of the cooldown*. The bounds of
`Stall` ask that the mean square begins near the rest of the first rate. A mean square that begins far
above it breaks the upper one, as long as the cooldown has not taken the start away. Here is how much of
the start is left: at most the share `exp (-(pull * peak * (length - 1)))`.

* `sum_cooling`: the rates of a cooldown add up to `peak * (length - 1) / 2`.
* `meanSquare_end_le_add_start`: the last mean square is at most five times the number of `Stall` and this
  share of the start, for every start.
* `le_meanSquare_end_of_nonneg`: it is at least a fifth of that number, for every start, `0` too.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open Finset Real

variable {rate : ℕ → ℝ} {peak pull kick start stall : ℝ} {length : ℕ}

/-- The start enters the mean square only through the shares that the updates leave of it. -/
lemma meanSquare_eq_add_start (time : ℕ) : meanSquare rate pull kick start time =
    meanSquare rate pull kick 0 time + (∏ past ∈ range time, (1 - rate past * pull) ^ 2) * start := by
  induction time with
  | zero => simp [meanSquare]
  | succ time before =>
    rw [meanSquare, before, meanSquare, prod_range_succ]
    ring

/-- What all updates together leave of the start. -/
lemma prod_le_exp (small : ∀ time, rate time * pull ≤ 1) (time : ℕ) :
    ∏ past ∈ range time, (1 - rate past * pull) ^ 2 ≤
      exp (-(2 * pull * ∑ past ∈ range time, rate past)) := by
  rw [mul_sum, ← sum_neg_distrib, exp_sum]
  refine prod_le_prod₀ (fun _ _ => sq_nonneg _) fun past _ => ?_
  refine (pow_le_pow_left₀ (by linarith [small past])
    (one_sub_le_exp_neg (rate past * pull)) 2).trans_eq ?_
  rw [← exp_natCast_mul]
  congr 1
  push_cast
  ring

/-- **The rates of a cooldown add up to half of the peak for each update but one.** -/
lemma sum_cooling (peak : ℝ) (length_pos : 0 < length) :
    ∑ time ∈ range length, cooling peak length time = peak * (length - 1) / 2 := by
  have turned := sum_cooling_last (peak := peak) (fun rate => rate) (le_refl length)
  simp only [Nat.sub_self, zero_add] at turned
  rw [turned]
  obtain ⟨before, rfl⟩ := Nat.exists_eq_add_one.2 length_pos
  rw [sum_range_succ']
  have mirrored := sum_range_reflect (fun left => cosineRate peak (before + 1) (left + 1)) before
  have pairs : ∑ left ∈ range before, (cosineRate peak (before + 1) (before - 1 - left + 1) +
      cosineRate peak (before + 1) (left + 1)) = ∑ _left ∈ range before, peak :=
    sum_congr rfl fun left member => by
      have within : left < before := mem_range.1 member
      have angle : π * ((before - 1 - left + 1 : ℕ) : ℝ) / (2 * ((before + 1 : ℕ) : ℝ)) =
          π / 2 - π * ((left + 1 : ℕ) : ℝ) / (2 * ((before + 1 : ℕ) : ℝ)) := by
        rw [show before - 1 - left + 1 = before - left by lia, Nat.cast_sub within.le]
        push_cast
        field_simp
        ring
      rw [cosineRate, cosineRate, angle, sin_pi_div_two_sub, ← mul_add, cos_sq_add_sin_sq, mul_one]
  rw [sum_add_distrib, mirrored, sum_const, card_range, nsmul_eq_mul] at pairs
  have last : cosineRate peak (before + 1) 0 = 0 := by simp [cosineRate]
  rw [last]
  push_cast
  linarith

/-- What a cooldown leaves of the start. -/
lemma prod_cooling_le (peak_nonneg : 0 ≤ peak) (pull_nonneg : 0 ≤ pull) (small : pull * peak ≤ 1)
    (length_pos : 0 < length) :
    ∏ past ∈ range length, (1 - cooling peak length past * pull) ^ 2 ≤
      exp (-(pull * peak * (length - 1))) := by
  refine (prod_le_exp (fun time => ?_) length).trans_eq ?_
  · rw [mul_comm] at small
    exact (mul_le_mul_of_nonneg_right (cooling_le_peak peak_nonneg _ _) pull_nonneg).trans small
  · rw [sum_cooling peak length_pos]
    congr 1
    ring

/-- **The end of the cooldown from above, for every start.** The second term is what is left of the start:
for the pull `1` and the recipe's cooldown its share is `exp (-441)`. -/
theorem meanSquare_end_le_add_start (peak_pos : 0 < peak) (pull_pos : 0 < pull)
    (small : pull * peak ≤ 3 / 10) (stall_ge : 100 ≤ stall) (stall_le : 5 * stall ≤ length)
    (cube : stall ^ 3 * (pull * peak) = length ^ 2) (start_nonneg : 0 ≤ start) :
    meanSquare (cooling peak length) pull kick start length ≤
      5 * (kick ^ 2 * peak * (stall / length) ^ 2 / pull) +
        exp (-(pull * peak * (length - 1))) * start := by
  have length_pos : 0 < length := by
    have : (0 : ℝ) < length := by linarith
    exact_mod_cast this
  have room : 0 < 1 - pull * peak := by linarith
  rw [meanSquare_eq_add_start]
  refine add_le_add (meanSquare_end_le_of_stall peak_pos pull_pos small stall_ge stall_le cube le_rfl
    (div_nonneg (mul_nonneg (sq_nonneg _) (cooling_nonneg peak_pos.le _ _)) (by positivity))) ?_
  exact mul_le_mul_of_nonneg_right (prod_cooling_le peak_pos.le pull_pos.le (by linarith) length_pos)
    start_nonneg

/-- **And from below, for every start**: at least a fifth of the number of `Stall`. So a place that begins
at the minimum itself ends with this spread too. -/
theorem le_meanSquare_end_of_nonneg (peak_pos : 0 < peak) (pull_pos : 0 < pull)
    (small : pull * peak ≤ 1) (stall_ge : 100 ≤ stall) (stall_le : 5 * stall ≤ length)
    (cube : stall ^ 3 * (pull * peak) = length ^ 2) (start_nonneg : 0 ≤ start) :
    1 / 5 * (kick ^ 2 * peak * (stall / length) ^ 2 / pull) ≤
      meanSquare (cooling peak length) pull kick start length := by
  have stall_pos : 0 < stall := by linarith
  have cast_pos : (0 : ℝ) < length := by linarith
  have length_pos : 0 < length := by exact_mod_cast cast_pos
  have strength : 0 < pull * peak := mul_pos pull_pos peak_pos
  have first_nonneg : 0 ≤ kick ^ 2 * cooling peak length 0 / (2 * pull) :=
    div_nonneg (mul_nonneg (sq_nonneg _) (cooling_nonneg peak_pos.le _ _)) (by positivity)
  have shares_nonneg : 0 ≤ ∏ past ∈ range length, (1 - cooling peak length past * pull) ^ 2 :=
    prod_nonneg fun _ _ => sq_nonneg _
  have rested := le_meanSquare_end_of_stall (kick := kick) peak_pos pull_pos stall_ge stall_le cube le_rfl
  rw [meanSquare_eq_add_start] at rested ⊢
  have started := mul_nonneg shares_nonneg start_nonneg
  -- The share of the start is far below `(stall / length) ^ 2`.
  set part := stall / length with part_def
  have part_pos : 0 < part := by positivity
  have part_le : part ≤ 1 / 5 := by
    rw [part_def, div_le_div_iff₀ cast_pos (by norm_num)]
    linarith
  set times := pull * peak * length with times_def
  have times_pos : 0 < times := by positivity
  have inverse : times * part ^ 3 = 1 := by
    rw [times_def, part_def, div_pow]
    field_simp
    linarith
  have many : 5 ≤ times * part ^ 2 := by nlinarith [mul_pos times_pos (pow_pos part_pos 2)]
  have times_ge : 125 ≤ times := by nlinarith [pow_le_pow_left₀ part_pos.le part_le 2]
  have grown : 10 ≤ part ^ 2 * exp (pull * peak * (length - 1)) := by
    have half := add_one_le_exp (pull * peak * (length - 1) / 2)
    have square := pow_le_pow_left₀ (by nlinarith) half 2
    rw [← exp_natCast_mul] at square
    have same : ((2 : ℕ) : ℝ) * (pull * peak * (length - 1) / 2) = pull * peak * (length - 1) := by
      push_cast
      ring
    rw [same] at square
    have low : 2 * times ≤ (pull * peak * (length - 1) / 2 + 1) ^ 2 := by
      have : (times + 1) / 2 ≤ pull * peak * (length - 1) / 2 + 1 := by linarith
      nlinarith
    nlinarith [mul_le_mul_of_nonneg_left (low.trans square) (sq_nonneg part)]
  have rare : exp (-(pull * peak * (length - 1))) ≤ part ^ 2 / 10 := by
    rw [exp_neg, inv_le_iff_one_le_mul₀ (exp_pos _)]
    linarith
  have taken : (∏ past ∈ range length, (1 - cooling peak length past * pull) ^ 2) *
      (kick ^ 2 * cooling peak length 0 / (2 * pull)) ≤ part ^ 2 / 10 * (kick ^ 2 * peak / (2 * pull)) := by
    refine mul_le_mul ((prod_cooling_le peak_pos.le pull_pos.le small length_pos).trans rare) ?_
      first_nonneg (by positivity)
    have := cooling_le_peak peak_pos.le length 0
    gcongr
  have form : part ^ 2 / 10 * (kick ^ 2 * peak / (2 * pull)) =
      1 / 20 * (kick ^ 2 * peak * part ^ 2 / pull) := by ring
  rw [form] at taken
  linarith

end Transformer.TwoBases.Cooldown
