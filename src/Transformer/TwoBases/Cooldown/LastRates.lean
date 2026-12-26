module

public import Transformer.TwoBases.Cooldown.Slow

/-!
# What the last updates of a cooldown leave

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *The end of the cooldown*. The rate
of the last update is `0`, and the spread is not. Near the end the rate falls faster than a place can
follow. Here `left` is any number of last updates.

* `meanSquare_end_le`: the mean square after the last update is at most the rest of the rate `left`
  updates before the end and what these updates add, if a place can follow the rate until then.
* `le_meanSquare_end`: it is at least the rest of that rate times the share that these updates leave.

The first asks that the mean square begins at most at about twice the rest of the first rate, the second that
it begins at that rest or above.

`Stall` chooses `left`.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open Finset Real

variable {peak pull kick start : ℝ} {length left : ℕ}

lemma cooling_nonneg (peak_nonneg : 0 ≤ peak) (length time : ℕ) : 0 ≤ cooling peak length time :=
  cosineRate_nonneg peak_nonneg _ _

lemma cooling_le_peak (peak_nonneg : 0 ≤ peak) (length time : ℕ) : cooling peak length time ≤ peak :=
  cosineRate_le_peak peak_nonneg _ _

/-- The rates of the last `left` updates, read from the end. -/
lemma sum_cooling_last (function : ℝ → ℝ) (within : left ≤ length) :
    ∑ later ∈ range left, function (cooling peak length (length - left + later)) =
      ∑ later ∈ range left, function (cosineRate peak length later) := by
  rw [← sum_range_reflect]
  refine sum_congr rfl fun later member => ?_
  have : later < left := mem_range.1 member
  rw [cooling]
  congr 2
  lia

lemma sum_sq_le (count : ℕ) : ∑ number ∈ range count, (number : ℝ) ^ 2 ≤ count ^ 3 / 3 := by
  induction count with
  | zero => simp
  | succ count before =>
    rw [sum_range_succ]
    push_cast
    nlinarith [(Nat.cast_nonneg count : (0 : ℝ) ≤ count)]

lemma sum_fourth_le (count : ℕ) : ∑ number ∈ range count, (number : ℝ) ^ 4 ≤ count ^ 5 / 5 := by
  induction count with
  | zero => simp
  | succ count before =>
    rw [sum_range_succ]
    push_cast
    have nonneg : (0 : ℝ) ≤ count := Nat.cast_nonneg count
    nlinarith [pow_nonneg nonneg 3, pow_nonneg nonneg 2]

/-- The last `left` rates add up to at most the third part of a cube. -/
lemma sum_cosineRate_le (peak_nonneg : 0 ≤ peak) (length left : ℕ) :
    ∑ later ∈ range left, cosineRate peak length later ≤
      peak * (π / 2) ^ 2 / length ^ 2 * (left ^ 3 / 3) := by
  calc _ ≤ ∑ later ∈ range left, peak * (π / 2) ^ 2 / length ^ 2 * (later : ℝ) ^ 2 :=
        sum_le_sum fun later _ => (cosineRate_le peak_nonneg length later).trans_eq (by ring)
    _ ≤ _ := by
        rw [← mul_sum]
        exact mul_le_mul_of_nonneg_left (sum_sq_le left) (by positivity)

/-- And their squares to at most the fifth part of a fifth power. -/
lemma sum_cosineRate_sq_le (peak_nonneg : 0 ≤ peak) (length left : ℕ) :
    ∑ later ∈ range left, cosineRate peak length later ^ 2 ≤
      (peak * (π / 2) ^ 2 / length ^ 2) ^ 2 * (left ^ 5 / 5) := by
  calc _ ≤ ∑ later ∈ range left, (peak * (π / 2) ^ 2 / length ^ 2) ^ 2 * (later : ℝ) ^ 4 :=
        sum_le_sum fun later _ => (pow_le_pow_left₀ (cosineRate_nonneg peak_nonneg _ _)
          (cosineRate_le peak_nonneg length later) 2).trans_eq (by ring)
    _ ≤ _ := by
        rw [← mul_sum]
        exact mul_le_mul_of_nonneg_left (sum_fourth_le left) (by positivity)

/-- **What is left at the end, from above.** `left` is any number of last updates in the last quarter
that is large enough for the place to follow the rate until then. The first term is the rest of the
rate then, the second what the last updates add. -/
theorem meanSquare_end_le (peak_pos : 0 < peak) (pull_pos : 0 < pull) (small : pull * peak < 1)
    (length_pos : 0 < length) (start_nonneg : 0 ≤ start) (late : 4 * left ≤ length)
    (enough : (length : ℝ) ^ 2 ≤ pull * peak * left ^ 3)
    (start_le : start ≤ kick ^ 2 * cooling peak length 0 / (pull * (1 - pull * peak))) :
    meanSquare (cooling peak length) pull kick start length ≤
      kick ^ 2 * (peak * (π / 2) ^ 2 * (left / length) ^ 2) / pull *
        (1 / (1 - pull * peak) + (π / 2) ^ 2 * (pull * peak * left ^ 3 / length ^ 2) / 5) := by
  have within : left ≤ length := by lia
  have small_each : ∀ time, cooling peak length time * pull ≤ pull * peak := fun time => by
    rw [mul_comm pull]
    exact mul_le_mul_of_nonneg_right (cooling_le_peak peak_pos.le _ _) pull_pos.le
  have follows := meanSquare_le_of_slow (rate := cooling peak length) (kick := kick) (slack := 1)
    (last := length - left) pull_pos small_each (by linarith)
    (fun time before => by
      simpa using cooling_slow (slack := 1) peak_pos one_pos pull_pos length_pos late
        (by simpa using enough) (by lia))
    (start_le.trans_eq (by ring)) le_rfl
  have rest : cooling peak length (length - left) ≤ peak * (π / 2) ^ 2 * (left / length) ^ 2 :=
    (cosineRate_mono peak_pos.le (by lia) within).trans (cosineRate_le peak_pos.le length left)
  have split := meanSquare_add (rate := cooling peak length) (pull := pull) (kick := kick)
    (start := start) (length - left) left
  rw [Nat.sub_add_cancel within] at split
  rw [split]
  refine (meanSquare_le_add_sum pull_pos.le (fun _ => cooling_nonneg peak_pos.le _ _)
    (fun time => (small_each _).trans (by linarith)) (meanSquare_nonneg start_nonneg _) left).trans ?_
  rw [sum_cooling_last (fun rate => rate ^ 2) within]
  have added := mul_le_mul_of_nonneg_left (sum_cosineRate_sq_le peak_pos.le length left)
    (sq_nonneg kick)
  have cast_pos : (0 : ℝ) < length := by exact_mod_cast length_pos
  have room : 0 < 1 - pull * peak := by linarith
  calc _ ≤ kick ^ 2 * (peak * (π / 2) ^ 2 * (left / length) ^ 2) / (pull * (1 - pull * peak)) +
        kick ^ 2 * ((peak * (π / 2) ^ 2 / length ^ 2) ^ 2 * (left ^ 5 / 5)) := by
        refine add_le_add (follows.trans ?_) added
        rw [show pull * (2 - 1 - pull * peak) = pull * (1 - pull * peak) by ring]
        gcongr
    _ = _ := by
        field_simp

/-- **What is left at the end, from below.** `left` is any number of last updates in the last quarter.
The first factor is the share that they leave of the spread that they find, the second the rest of the
rate before them. -/
theorem le_meanSquare_end (peak_pos : 0 < peak) (pull_pos : 0 < pull) (length_pos : 0 < length)
    (start_nonneg : 0 ≤ start) (late : 4 * left ≤ length)
    (few : (π / 2) ^ 2 * (pull * peak * left ^ 3 / length ^ 2) * 2 / 3 ≤ 1)
    (start_ge : kick ^ 2 * cooling peak length 0 / (2 * pull) ≤ start) :
    (1 - (π / 2) ^ 2 * (pull * peak * left ^ 3 / length ^ 2) * 2 / 3) *
        (kick ^ 2 * (94 / 100 * (peak * (π / 2) ^ 2 * (left / length) ^ 2)) / (2 * pull)) ≤
      meanSquare (cooling peak length) pull kick start length := by
  have within : left ≤ length := by lia
  have found := rest_le_meanSquare (rate := cooling peak length) pull_pos
    (fun _ => cooling_nonneg peak_pos.le _ _) (cooling_antitone peak_pos.le length) start_ge
    (length - left - 1)
  rw [show length - left - 1 + 1 = length - left by lia, cooling,
    show length - (length - left - 1 + 1) = left by lia] at found
  have split := meanSquare_add (rate := cooling peak length) (pull := pull) (kick := kick)
    (start := start) (length - left) left
  rw [Nat.sub_add_cancel within] at split
  rw [split]
  refine le_trans ?_ (le_meanSquare_of_sum pull_pos.le (fun _ => cooling_nonneg peak_pos.le _ _)
    (meanSquare_nonneg start_nonneg _) left)
  rw [sum_cooling_last (fun rate => rate) within]
  have sums := mul_le_mul_of_nonneg_left (sum_cosineRate_le peak_pos.le length left)
    (by positivity : 0 ≤ 2 * pull)
  have form : 2 * pull * (peak * (π / 2) ^ 2 / length ^ 2 * (left ^ 3 / 3)) =
      (π / 2) ^ 2 * (pull * peak * left ^ 3 / length ^ 2) * 2 / 3 := by ring
  rw [form] at sums
  refine mul_le_mul (by linarith) (le_trans ?_ found) (by positivity) (by linarith)
  have low := le_cosineRate peak_pos.le length_pos late
  gcongr

end Transformer.TwoBases.Cooldown
