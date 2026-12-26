module

public import Mathlib.Algebra.Order.Ring.Pow
public import Transformer.TwoBases.SelfFound.AdamStaleNumbers

/-!
# The numbers of the second of two updates of AdamW

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself; `adamw` of `experiments/capri_milli_v2/capri_milli_v2.cu` for the update.

The numbers of the run of `AdamStale`, after those of `AdamStaleNumbers`.

* `secondDirection_top_le`: the second update still pushes the first weight up, by half its rate at
  least, where the slope pulls it down now.
* `second_speed_neg`: the slopes times the directions of the second update add up to less than `0`.
* `second_loss_lt`: a second rate of at most twice the first one raises the loss.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

variable {rate height : ℝ} (fits : rate * height ^ 5 = 6 / 5) (tall : 13 / 5 ≤ height)

include fits tall in
/-- The second update still pushes the first weight up, where the slope is positive now. -/
lemma secondDirection_top_le : secondDirection (movedTop rate height) (-height ^ 5)
    (movedSlopeTop rate height) ≤ -1 / 2 := by
  obtain ⟨slope_ge, slope_le⟩ := movedSlopeTop_mem fits tall
  have fifth := stale_fifth_ge tall
  have rate_le := (stale_rate_mem fits tall).2
  have top_le := (movedTop_mem fits tall).2
  set large := height ^ 5
  set now := movedSlopeTop rate height
  have square : now ^ 2 ≤ (21 / 100 * large) ^ 2 := by
    have : 0 ≤ now := le_trans (by positivity) slope_ge
    gcongr
  have root : √((49 / 50 * (1 / 50 * (-large) ^ 2) + 1 / 50 * now ^ 2) / (99 / 2500)) +
      1 / 10 ^ 8 ≤ 72 / 100 * large := by
    have : √((49 / 50 * (1 / 50 * (-large) ^ 2) + 1 / 50 * now ^ 2) / (99 / 2500)) ≤
        7195 / 10000 * large := Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith⟩
    linarith
  have quotient : (9 / 10 * (1 / 10 * -large) + 1 / 10 * now) / (19 / 100) /
      (√((49 / 50 * (1 / 50 * (-large) ^ 2) + 1 / 50 * now ^ 2) / (99 / 2500)) + 1 / 10 ^ 8) ≤
        -504 / 1000 := by
    rw [div_le_iff₀ (by positivity)]
    linarith
  unfold secondDirection
  linarith

include fits tall in
/-- **The loss rises to first order where the second update goes.** -/
lemma second_speed_neg : movedSlopeTop rate height *
      secondDirection (movedTop rate height) (-height ^ 5) (movedSlopeTop rate height) +
    5 * movedSlopeHeight rate height * secondDirection (movedHeight rate height)
      (1 / 100 * height) (movedSlopeHeight rate height) < 0 := by
  obtain ⟨slope_ge, slope_le⟩ := movedSlopeTop_mem fits tall
  obtain ⟨height_ge, height_le⟩ := movedHeight_mem fits tall
  obtain ⟨miss_ge, miss_le⟩ := movedMiss_mem fits tall
  obtain ⟨top_ge, top_le⟩ := movedTop_mem fits tall
  obtain ⟨rate_pos, rate_le⟩ := stale_rate_mem fits tall
  have fifth := stale_fifth_ge tall
  have height_pos : 0 < height := by linarith
  have moved_nonneg : 0 ≤ movedHeight rate height := le_trans (by positivity) height_ge
  have top_nonneg : 0 ≤ movedTop rate height := le_trans (by positivity) top_ge
  have product : movedTop rate height * movedHeight rate height ^ 4 ≤ 47 / 100 := by
    calc _ ≤ rate * height ^ 4 := by gcongr
      _ = 6 / 5 / height := by
          rw [← fits]
          field_simp
      _ ≤ 6 / 5 / (13 / 5) := by gcongr
      _ ≤ _ := by norm_num
  have slope_nonneg : 0 ≤ movedSlopeHeight rate height := by
    unfold movedSlopeHeight
    positivity
  have slope_small : movedSlopeHeight rate height ≤ 1 / 10 + 1 / 100 * height := by
    have : movedMiss rate height * (movedTop rate height * movedHeight rate height ^ 4) ≤
        1 / 5 * (47 / 100) := by gcongr
    unfold movedSlopeHeight
    linarith
  have one := mul_le_mul_of_nonneg_left (secondDirection_top_le fits tall)
    (show 0 ≤ movedSlopeTop rate height by linarith)
  have two : 5 * movedSlopeHeight rate height * secondDirection (movedHeight rate height)
      (1 / 100 * height) (movedSlopeHeight rate height) ≤
        5 * (1 / 10 + 1 / 100 * height) * (1 / 100 * height + 11 / 10) := by
    calc _ ≤ 5 * movedSlopeHeight rate height * (1 / 100 * height + 11 / 10) :=
          mul_le_mul_of_nonneg_left ((secondDirection_le _ _ _).trans (by linarith)) (by linarith)
      _ ≤ _ := by gcongr
  have grows : 17 * height ^ 2 ≤ height ^ 5 := by
    have cube : (13 / 5 : ℝ) ^ 3 ≤ height ^ 3 := pow_le_pow_left₀ (by norm_num) tall 3
    calc _ ≤ height ^ 3 * height ^ 2 := by
          gcongr
          exact le_trans (by norm_num) cube
      _ = _ := by ring
  nlinarith

include fits tall in
/-- **A second rate of at most twice the first one raises the loss**, in the numbers of
`jointLoss_lone`. The score of the one answer was too large and grows. -/
lemma second_loss_lt {later : ℝ} (later_pos : 0 < later) (later_le : later ≤ 2 * rate) :
    let top := movedTop rate height - later *
      secondDirection (movedTop rate height) (-height ^ 5) (movedSlopeTop rate height)
    let high := movedHeight rate height - later *
      secondDirection (movedHeight rate height) (1 / 100 * height) (movedSlopeHeight rate height)
    ((movedTop rate height * movedHeight rate height ^ 5 - 1) ^ 2 - 1) / 2 +
        1 / 100 / 2 * (movedTop rate height ^ 2 + 5 * movedHeight rate height ^ 2) <
      ((top * high ^ 5 - 1) ^ 2 - 1) / 2 + 1 / 100 / 2 * (top ^ 2 + 5 * high ^ 2) := by
  intro top high
  obtain ⟨height_ge, height_le⟩ := movedHeight_mem fits tall
  obtain ⟨miss_ge, miss_le⟩ := movedMiss_mem fits tall
  obtain ⟨top_ge, top_le⟩ := movedTop_mem fits tall
  obtain ⟨rate_pos, rate_le⟩ := stale_rate_mem fits tall
  have height_pos : 0 < height := by linarith
  have moved_pos : 0 < movedHeight rate height := lt_of_lt_of_le (by positivity) height_ge
  have top_pos : 0 < movedTop rate height := lt_of_lt_of_le (by linarith) top_ge
  obtain ⟨share, share_eq⟩ : ∃ share, later = share * rate :=
    ⟨later / rate, (div_mul_cancel₀ _ rate_pos.ne').symm⟩
  have share_pos : 0 < share := pos_of_mul_pos_left (share_eq ▸ later_pos) rate_pos.le
  have share_le : share ≤ 2 := le_of_mul_le_mul_right (share_eq ▸ later_le) rate_pos
  have down : later * secondDirection (movedHeight rate height) (1 / 100 * height)
      (movedSlopeHeight rate height) ≤ later * (1 / 100 * height + 11 / 10) :=
    mul_le_mul_of_nonneg_left ((secondDirection_le _ _ _).trans (by linarith)) later_pos.le
  have up : (1 + share / 2) * movedTop rate height ≤ top := by
    have := mul_le_mul_of_nonneg_left (secondDirection_top_le fits tall) later_pos.le
    have : share * movedTop rate height ≤ share * rate := by gcongr
    linarith
  have wide : (1 + -(share / 200)) * movedHeight rate height ≤ high := by
    have : rate * (1 / 100 * height + 11 / 10) ≤ 1 / 200 * movedHeight rate height := by
      have : rate * (1 / 100 * height + 11 / 10) ≤
          101 / 10000 * (1 / 100 * height + 11 / 10) := by gcongr
      linarith
    have := mul_le_mul_of_nonneg_left this share_pos.le
    have : later * (1 / 100 * height + 11 / 10) =
        share * (rate * (1 / 100 * height + 11 / 10)) := by rw [share_eq, mul_assoc]
    linarith
  have more : 1 + 9 / 20 * share ≤ (1 + share / 2) * (1 + (5 : ℕ) * -(share / 200)) := by
    push_cast
    nlinarith
  have score : (1 + 9 / 20 * share) * (movedTop rate height * movedHeight rate height ^ 5) ≤
      top * high ^ 5 := by
    calc _ ≤ (1 + share / 2) * (1 + -(share / 200)) ^ 5 *
          (movedTop rate height * movedHeight rate height ^ 5) := by
          gcongr
          exact more.trans (mul_le_mul_of_nonneg_left
            (one_add_mul_le_pow (by linarith) 5) (by positivity))
      _ = (1 + share / 2) * movedTop rate height *
          ((1 + -(share / 200)) * movedHeight rate height) ^ 5 := by ring
      _ ≤ _ := by
          have : 0 ≤ (1 + -(share / 200)) * movedHeight rate height :=
            mul_nonneg (by linarith) moved_pos.le
          have : 0 ≤ top := le_trans (by positivity) up
          gcongr
  have miss : movedMiss rate height + share / 2 ≤ top * high ^ 5 - 1 := by
    unfold movedMiss at miss_ge ⊢
    nlinarith
  have squares : movedMiss rate height ^ 2 + 17 / 100 * share ≤ (top * high ^ 5 - 1) ^ 2 := by
    have := pow_le_pow_left₀ (by linarith) miss 2
    nlinarith
  have narrow : movedHeight rate height ^ 2 - 8 / 100 * share ≤ high ^ 2 := by
    have fourth : rate * height ≤ 27 / 1000 := by
      have : (13 / 5 : ℝ) ^ 4 ≤ height ^ 4 := pow_le_pow_left₀ (by norm_num) tall 4
      have : rate * height * (13 / 5) ^ 4 ≤ rate * height * height ^ 4 := by gcongr
      linarith
    have cube : rate * height ^ 2 ≤ 7 / 100 := by
      have : (13 / 5 : ℝ) ^ 3 ≤ height ^ 3 := pow_le_pow_left₀ (by norm_num) tall 3
      have : rate * height ^ 2 * (13 / 5) ^ 3 ≤ rate * height ^ 2 * height ^ 3 := by gcongr
      linarith
    have cost : movedHeight rate height * (later * (1 / 100 * height + 11 / 10)) ≤
        4 / 100 * share := by
      calc _ ≤ height * (later * (1 / 100 * height + 11 / 10)) := by gcongr
        _ = share * (1 / 100 * (rate * height ^ 2) + 11 / 10 * (rate * height)) := by
            rw [share_eq]
            ring
        _ ≤ share * (4 / 100) := by
            gcongr
            linarith
        _ = _ := mul_comm _ _
    have := mul_le_mul_of_nonneg_left down moved_pos.le
    simp only [high]
    nlinarith [sq_nonneg (later * secondDirection (movedHeight rate height) (1 / 100 * height)
      (movedSlopeHeight rate height))]
  have tops : movedTop rate height ^ 2 ≤ top ^ 2 := by
    refine pow_le_pow_left₀ top_pos.le (le_trans ?_ up) 2
    nlinarith
  have same : movedTop rate height * movedHeight rate height ^ 5 - 1 = movedMiss rate height := rfl
  rw [same]
  linarith

end Transformer.TwoBases.SelfFound
