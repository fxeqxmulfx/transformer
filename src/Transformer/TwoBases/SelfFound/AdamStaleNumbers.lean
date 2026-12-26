module

public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Tactic.NormNum.BigOperators
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.FieldSimp

/-!
# The numbers of two updates of AdamW

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself; `adamw` of `experiments/capri_milli_v2/capri_milli_v2.cu` for the update, whose moments
forget with `9 / 10` and `49 / 50` and whose `eps` is `10 ^ (-8)`. The weight decay `1 / 100` is
that of the recorded runs of `experiments/capri_milli_mixed`.

These are the numbers of the run of `AdamStale`: one weight starts at `0` and five at `height`, and
the first rate is `rate`, with `rate * height ^ 5 = 6 / 5` and `13 / 5 ≤ height`.

* `movedTop`, `movedHeight`: the weights after the first update. `movedMiss`: what the score of the
  one answer has too much then. `movedSlopeTop`, `movedSlopeHeight`: the slopes there.
* `secondDirection`: where the second update goes in one number, from the weight and the two slopes
  that it has seen.

`AdamStaleSecond` goes on with the second update.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

/-- The direction of an update of AdamW in one number, from the weight and the two slopes that were
seen, with the moments, `eps` and the weight decay of the recorded runs. -/
noncomputable def secondDirection (weight before now : ℝ) : ℝ :=
  1 / 100 * weight + ((9 / 10 * (1 / 10 * before) + 1 / 10 * now) / (19 / 100)) /
    (√((49 / 50 * (1 / 50 * before ^ 2) + 1 / 50 * now ^ 2) / (99 / 2500)) + 1 / 10 ^ 8)

/-- What the first update makes of the weight that was `0`. -/
noncomputable def movedTop (rate height : ℝ) : ℝ :=
  rate * (height ^ 5 / (height ^ 5 + 1 / 10 ^ 8))

/-- What the first update makes of the five other weights. -/
noncomputable def movedHeight (rate height : ℝ) : ℝ :=
  height - rate * (1 / 100 * height + 1 / 100 * height / (1 / 100 * height + 1 / 10 ^ 8))

/-- What the one answer has too much after the first update. -/
noncomputable def movedMiss (rate height : ℝ) : ℝ :=
  movedTop rate height * movedHeight rate height ^ 5 - 1

/-- The slope at the first weight after the first update. -/
noncomputable def movedSlopeTop (rate height : ℝ) : ℝ :=
  movedMiss rate height * movedHeight rate height ^ 5 + 1 / 100 * movedTop rate height

/-- The slope at the five other weights. -/
noncomputable def movedSlopeHeight (rate height : ℝ) : ℝ :=
  movedMiss rate height * (movedTop rate height * movedHeight rate height ^ 4) +
    1 / 100 * movedHeight rate height

/-- A mean of two slopes is not much larger than the root of a mean of their squares. -/
lemma secondDirection_le (weight before now : ℝ) :
    secondDirection weight before now ≤ 1 / 100 * weight + 11 / 10 := by
  have root : (9 / 10 * (1 / 10 * before) + 1 / 10 * now) / (19 / 100) / (11 / 10) ≤
      √((49 / 50 * (1 / 50 * before ^ 2) + 1 / 50 * now ^ 2) / (99 / 2500)) := by
    refine Real.le_sqrt_of_sq_le ?_
    nlinarith [sq_nonneg (before - now), sq_nonneg before, sq_nonneg now]
  have quotient : (9 / 10 * (1 / 10 * before) + 1 / 10 * now) / (19 / 100) /
      (√((49 / 50 * (1 / 50 * before ^ 2) + 1 / 50 * now ^ 2) / (99 / 2500)) + 1 / 10 ^ 8) ≤
        11 / 10 := by
    rw [div_le_iff₀ (by positivity)]
    linarith
  unfold secondDirection
  linarith

section Moved

variable {rate height : ℝ} (fits : rate * height ^ 5 = 6 / 5) (tall : 13 / 5 ≤ height)

include tall in
lemma stale_fifth_ge : 118 ≤ height ^ 5 :=
  le_trans (by norm_num) (pow_le_pow_left₀ (by norm_num) tall 5)

include fits tall in
lemma stale_rate_mem : 0 < rate ∧ rate ≤ 101 / 10000 := by
  have fifth : (13 / 5 : ℝ) ^ 5 ≤ height ^ 5 := pow_le_pow_left₀ (by norm_num) tall 5
  have positive : 0 < height ^ 5 := by linarith [stale_fifth_ge tall]
  have rate_pos : 0 < rate := pos_of_mul_pos_left (by rw [fits]; norm_num) positive.le
  refine ⟨rate_pos, ?_⟩
  by_contra! large
  nlinarith [mul_le_mul large.le fifth (by norm_num) rate_pos.le]

include fits tall in
lemma movedTop_mem : (1 - 1 / 10 ^ 9) * rate ≤ movedTop rate height ∧
    movedTop rate height ≤ rate := by
  have fifth := stale_fifth_ge tall
  have rate_pos := (stale_rate_mem fits tall).1
  unfold movedTop
  constructor
  · rw [mul_comm]
    refine mul_le_mul_of_nonneg_left ?_ rate_pos.le
    rw [le_div_iff₀ (by positivity)]
    linarith
  · refine mul_le_of_le_one_right rate_pos.le ?_
    rw [div_le_one (by positivity)]
    linarith

include fits tall in
lemma movedHeight_mem : 249 / 250 * height ≤ movedHeight rate height ∧
    movedHeight rate height ≤ height := by
  obtain ⟨rate_pos, rate_le⟩ := stale_rate_mem fits tall
  have height_pos : 0 < height := by linarith
  have quotient : 1 / 100 * height / (1 / 100 * height + 1 / 10 ^ 8) ≤ 1 := by
    rw [div_le_one (by positivity)]
    linarith
  have quotient_nonneg : 0 ≤ 1 / 100 * height / (1 / 100 * height + 1 / 10 ^ 8) := by positivity
  unfold movedHeight
  constructor
  · have : rate * (1 / 100 * height + 1 / 100 * height / (1 / 100 * height + 1 / 10 ^ 8)) ≤
        101 / 10000 * (1 / 100 * height + 1) := by gcongr
    linarith
  · have : 0 ≤ rate * (1 / 100 * height + 1 / 100 * height / (1 / 100 * height + 1 / 10 ^ 8)) := by
      positivity
    linarith

include fits tall in
lemma movedFifth_mem : 98 / 100 * height ^ 5 ≤ movedHeight rate height ^ 5 ∧
    movedHeight rate height ^ 5 ≤ height ^ 5 := by
  obtain ⟨height_ge, height_le⟩ := movedHeight_mem fits tall
  have height_pos : 0 < height := by linarith
  have fifth_pos : 0 < height ^ 5 := by positivity
  constructor
  · calc _ ≤ (249 / 250 * height) ^ 5 := by
          rw [mul_pow]
          gcongr
          norm_num
      _ ≤ _ := by gcongr
  · have : 0 ≤ movedHeight rate height := le_trans (by positivity) height_ge
    gcongr

include fits tall in
/-- After the first update the score of the one answer is too large. -/
lemma movedMiss_mem : 17 / 100 ≤ movedMiss rate height ∧ movedMiss rate height ≤ 1 / 5 := by
  obtain ⟨top_ge, top_le⟩ := movedTop_mem fits tall
  obtain ⟨fifth_low, fifth_high⟩ := movedFifth_mem fits tall
  have rate_pos := (stale_rate_mem fits tall).1
  have fifth := stale_fifth_ge tall
  unfold movedMiss
  constructor
  · have : (1 - 1 / 10 ^ 9) * rate * (98 / 100 * height ^ 5) ≤
        movedTop rate height * movedHeight rate height ^ 5 := by
      have : 0 ≤ movedTop rate height := le_trans (by linarith) top_ge
      gcongr
    linarith
  · have : movedTop rate height * movedHeight rate height ^ 5 ≤ rate * height ^ 5 := by
      have : 0 ≤ movedHeight rate height ^ 5 := le_trans (by positivity) fifth_low
      gcongr
    linarith

include fits tall in
lemma movedSlopeTop_mem : 16 / 100 * height ^ 5 ≤ movedSlopeTop rate height ∧
    movedSlopeTop rate height ≤ 21 / 100 * height ^ 5 := by
  obtain ⟨top_ge, top_le⟩ := movedTop_mem fits tall
  obtain ⟨fifth_low, fifth_high⟩ := movedFifth_mem fits tall
  obtain ⟨miss_ge, miss_le⟩ := movedMiss_mem fits tall
  obtain ⟨rate_pos, rate_le⟩ := stale_rate_mem fits tall
  have fifth := stale_fifth_ge tall
  unfold movedSlopeTop
  constructor
  · have : 17 / 100 * (98 / 100 * height ^ 5) ≤
        movedMiss rate height * movedHeight rate height ^ 5 := by gcongr
    linarith
  · have : movedMiss rate height * movedHeight rate height ^ 5 ≤ 1 / 5 * height ^ 5 := by
      have : 0 ≤ movedHeight rate height ^ 5 := le_trans (by positivity) fifth_low
      gcongr
    linarith

end Moved

end Transformer.TwoBases.SelfFound
