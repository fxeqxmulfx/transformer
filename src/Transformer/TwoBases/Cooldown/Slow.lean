module

public import Transformer.TwoBases.Cooldown.Cosine

/-!
# Until when the rate of the cooldown falls slowly

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *How long the weights can follow*. A
place follows a falling rate while an update lowers the rate by at most the share `slack * pull * rate`
(`meanSquare_le_of_slow`). At the end of a cosine the rate goes as the square of the updates left, and
its fall as their number.

* `cooling_slow`: the rate falls slowly in this sense as long as
  `length ^ 2 ≤ slack * pull * peak * left ^ 3`. So the last update at which a place still follows the
  rate is about `(length ^ 2 / (pull * peak)) ^ (1 / 3)` before the end.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open Real

variable {peak : ℝ} {length left : ℕ}

/-- How much an update lowers the rate: at most `π / length` times the sine of the angle. -/
lemma cosineRate_sub_le (peak_nonneg : 0 ≤ peak) (within : left + 1 ≤ length) :
    cosineRate peak length (left + 1) - cosineRate peak length left ≤
      peak * (π / length * sin (π * (left + 1 : ℕ) / (2 * length))) := by
  have length_pos : 0 < length := by lia
  have angle := angle_mem within
  have before := angle_mem (left.le_succ.trans within)
  set now := π * (left + 1 : ℕ) / (2 * length) with now_def
  have older : π * left / (2 * length) = now - π / (2 * length) := by
    rw [now_def]
    push_cast
    field_simp
    ring
  have mono : sin (π * left / (2 * length)) ≤ sin now := sin_angle_mono left.le_succ within
  have now_nonneg : 0 ≤ sin now := sin_nonneg_of_nonneg_of_le_pi angle.1 (by linarith [pi_pos])
  have before_nonneg : 0 ≤ sin (π * left / (2 * length)) :=
    sin_nonneg_of_nonneg_of_le_pi before.1 (by linarith [pi_pos])
  have gap : sin now - sin (π * left / (2 * length)) ≤ π / (2 * length) := by
    have close := abs_sin_sub_sin_le now (π * left / (2 * length))
    rw [older, sub_sub_cancel, abs_of_nonneg (by positivity : 0 ≤ π / (2 * (length : ℝ)))] at close
    rw [older]
    exact (le_abs_self _).trans close
  unfold cosineRate
  rw [← mul_sub]
  refine mul_le_mul_of_nonneg_left ?_ peak_nonneg
  have split : π / length = 2 * (π / (2 * length)) := by field_simp
  rw [split]
  nlinarith

/-- **The rate falls slowly until the updates left are few**: as long as
`length ^ 2 ≤ slack * pull * peak * left ^ 3` for some `left` in the last quarter, no update before it
lowers the rate by more than `slack * pull * rate ^ 2`. -/
theorem cooling_slow {slack pull : ℝ} (peak_pos : 0 < peak) (slack_pos : 0 < slack)
    (pull_pos : 0 < pull) (length_pos : 0 < length) (late : 4 * left ≤ length)
    (enough : (length : ℝ) ^ 2 ≤ slack * pull * peak * left ^ 3) {time : ℕ}
    (before : time + left < length) :
    cooling peak length time - cooling peak length (time + 1) ≤
      slack * pull * cooling peak length time ^ 2 := by
  obtain ⟨more, form⟩ : ∃ more, length - (time + 1) = more + 1 ∨ left = 0 := by
    rcases Nat.eq_zero_or_pos left with zero | positive
    · exact ⟨0, .inr zero⟩
    · exact ⟨length - (time + 1) - 1, .inl (by lia)⟩
  have left_pos : 0 < left := by
    rcases Nat.eq_zero_or_pos left with rfl | positive
    · have : (0 : ℝ) < length := by exact_mod_cast length_pos
      norm_num at enough
      nlinarith
    · exact positive
  replace form := form.resolve_right left_pos.ne'
  have within : more + 1 ≤ length := by lia
  have next : length - (time + 1 + 1) = more := by lia
  rw [cooling, cooling, form, next]
  refine (cosineRate_sub_le peak_pos.le within).trans ?_
  have least : 97 / 100 * (π / 2) * (left / length) ≤ sin (π * (more + 1 : ℕ) / (2 * length)) :=
    (le_sin_angle length_pos late).trans (sin_angle_mono (by lia) within)
  have cast_pos : (0 : ℝ) < length := by exact_mod_cast length_pos
  have least_pos : 0 < 97 / 100 * (π / 2) * ((left : ℝ) / length) := by positivity
  unfold cosineRate
  set sine := sin (π * (more + 1 : ℕ) / (2 * length))
  have sine_pos : 0 < sine := least_pos.trans_le least
  have cube := pow_le_pow_left₀ least_pos.le least 3
  have share : 1 ≤ slack * pull * peak * length * (left / length) ^ 3 := by
    rw [div_pow, ← mul_div_assoc, le_div_iff₀ (by positivity)]
    nlinarith
  have square : π * 1 ≤ (97 / 100 * (π / 2)) ^ 3 := by
    have := pi_gt_d4
    nlinarith [mul_pos pi_pos pi_pos]
  have key : π / length ≤ slack * pull * peak * sine ^ 3 := by
    rw [div_le_iff₀ cast_pos]
    calc π ≤ (97 / 100 * (π / 2)) ^ 3 * (slack * pull * peak * length * (left / length) ^ 3) := by
          nlinarith [pow_pos pi_pos 3]
      _ = slack * pull * peak * length * (97 / 100 * (π / 2) * (left / length)) ^ 3 := by ring
      _ ≤ slack * pull * peak * length * sine ^ 3 := by gcongr
      _ = _ := by ring
  calc peak * (π / length * sine) ≤ peak * (slack * pull * peak * sine ^ 3 * sine) := by gcongr
    _ = _ := by ring

end Transformer.TwoBases.Cooldown
