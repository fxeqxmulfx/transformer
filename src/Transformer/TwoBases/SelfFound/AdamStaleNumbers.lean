module

public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Tactic.NormNum.BigOperators
public import Mathlib.Tactic.Linarith

/-!
# The numbers of two updates of AdamW

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself; `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, for the update and its constants:
the moments forget with `9 / 10` and `49 / 50`, `eps = 10 ^ (-8)`, the weight decay and the largest
rate are `1 / 100`.

These are the numbers of the run of `AdamStale`: one weight starts at `0` and five at `13 / 5`.

* `movedTop`, `movedHeight`: the weights after the first update. `movedMiss`: what the score of the
  one answer has too much then. `movedSlopeTop`, `movedSlopeHeight`: the slopes there.
* `secondDirection`: where the second update goes in one number, from the weight and the two slopes
  that it has seen.
* `second_speed_neg`: these slopes times these directions add up to less than `0`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

/-- The direction of an update of AdamW in one number, from the weight and the two slopes that were
seen, with the constants of the recorded runs. -/
noncomputable def secondDirection (weight before now : ℝ) : ℝ :=
  1 / 100 * weight + ((9 / 10 * (1 / 10 * before) + 1 / 10 * now) / (19 / 100)) /
    (√((49 / 50 * (1 / 50 * before ^ 2) + 1 / 50 * now ^ 2) / (99 / 2500)) + 1 / 10 ^ 8)

/-- What the first update makes of the weight that was `0`. -/
noncomputable def movedTop : ℝ := 1 / 100 * ((13 / 5) ^ 5 / ((13 / 5) ^ 5 + 1 / 10 ^ 8))

/-- What the first update makes of the five other weights. -/
noncomputable def movedHeight : ℝ :=
  13 / 5 - 1 / 100 * (13 / 500 + 13 / 500 / (13 / 500 + 1 / 10 ^ 8))

/-- What the one answer has too much after the first update. -/
noncomputable def movedMiss : ℝ := movedTop * movedHeight ^ 5 - 1

lemma movedTop_mem : 999999 / 10 ^ 8 ≤ movedTop ∧ movedTop ≤ 1 / 100 := by
  unfold movedTop
  constructor <;> norm_num

lemma movedHeight_mem : 258974 / 10 ^ 5 ≤ movedHeight ∧ movedHeight ≤ 258975 / 10 ^ 5 := by
  unfold movedHeight
  constructor <;> norm_num

lemma movedMiss_mem : 16 / 100 ≤ movedMiss ∧ movedMiss ≤ 17 / 100 := by
  obtain ⟨top_ge, top_le⟩ := movedTop_mem
  obtain ⟨height_ge, height_le⟩ := movedHeight_mem
  have nonneg : 0 ≤ movedHeight := le_trans (by norm_num) height_ge
  unfold movedMiss
  constructor
  · have : (999999 / 10 ^ 8 : ℝ) * (258974 / 10 ^ 5) ^ 5 ≤ movedTop * movedHeight ^ 5 := by
      gcongr
    linarith
  · have : movedTop * movedHeight ^ 5 ≤ 1 / 100 * (258975 / 10 ^ 5) ^ 5 := by gcongr
    linarith

/-- The two slopes after the first update. -/
noncomputable def movedSlopeTop : ℝ := movedMiss * movedHeight ^ 5 + 1 / 100 * movedTop

/-- The slope at the five other weights. -/
noncomputable def movedSlopeHeight : ℝ :=
  movedMiss * (movedTop * movedHeight ^ 4) + 1 / 100 * movedHeight

lemma movedSlopeTop_mem : 18 ≤ movedSlopeTop ∧ movedSlopeTop ≤ 20 := by
  obtain ⟨top_ge, top_le⟩ := movedTop_mem
  obtain ⟨height_ge, height_le⟩ := movedHeight_mem
  obtain ⟨miss_ge, miss_le⟩ := movedMiss_mem
  have nonneg : 0 ≤ movedHeight := le_trans (by norm_num) height_ge
  unfold movedSlopeTop
  constructor
  · have : (16 / 100 : ℝ) * (258974 / 10 ^ 5) ^ 5 ≤ movedMiss * movedHeight ^ 5 := by gcongr
    linarith
  · have : movedMiss * movedHeight ^ 5 ≤ 17 / 100 * (258975 / 10 ^ 5) ^ 5 := by gcongr
    linarith

lemma movedSlopeHeight_mem : 9 / 100 ≤ movedSlopeHeight ∧ movedSlopeHeight ≤ 11 / 100 := by
  obtain ⟨top_ge, top_le⟩ := movedTop_mem
  obtain ⟨height_ge, height_le⟩ := movedHeight_mem
  obtain ⟨miss_ge, miss_le⟩ := movedMiss_mem
  have nonneg : 0 ≤ movedHeight := le_trans (by norm_num) height_ge
  have top_nonneg : 0 ≤ movedTop := le_trans (by norm_num) top_ge
  unfold movedSlopeHeight
  constructor
  · have : (16 / 100 : ℝ) * (999999 / 10 ^ 8 * (258974 / 10 ^ 5) ^ 4) ≤
        movedMiss * (movedTop * movedHeight ^ 4) := by gcongr
    linarith
  · have : movedMiss * (movedTop * movedHeight ^ 4) ≤
        17 / 100 * (1 / 100 * (258975 / 10 ^ 5) ^ 4) := by gcongr
    linarith

/-- The second update still pushes the first weight up, where the slope is positive now. -/
lemma secondDirection_top_le :
    secondDirection movedTop (-(13 / 5) ^ 5) movedSlopeTop ≤ -1 / 2 := by
  obtain ⟨slope_ge, slope_le⟩ := movedSlopeTop_mem
  have square : movedSlopeTop ^ 2 ≤ 20 ^ 2 := by gcongr
  have root : √((49 / 50 * (1 / 50 * (-(13 / 5) ^ 5) ^ 2) + 1 / 50 * movedSlopeTop ^ 2) /
      (99 / 2500)) + 1 / 10 ^ 8 ≤ 86 := by
    have : √((49 / 50 * (1 / 50 * (-(13 / 5) ^ 5) ^ 2) + 1 / 50 * movedSlopeTop ^ 2) /
        (99 / 2500)) ≤ 85 := Real.sqrt_le_iff.mpr ⟨by norm_num, by linarith⟩
    linarith
  have moment : (9 / 10 * (1 / 10 * -(13 / 5) ^ 5) + 1 / 10 * movedSlopeTop) / (19 / 100) ≤
      -45 := by
    linarith
  have quotient : (9 / 10 * (1 / 10 * -(13 / 5) ^ 5) + 1 / 10 * movedSlopeTop) / (19 / 100) /
      (√((49 / 50 * (1 / 50 * (-(13 / 5) ^ 5) ^ 2) + 1 / 50 * movedSlopeTop ^ 2) / (99 / 2500)) +
        1 / 10 ^ 8) ≤ -45 / 86 := by
    rw [div_le_iff₀ (by positivity)]
    linarith
  unfold secondDirection
  linarith [movedTop_mem.2]

lemma secondDirection_height_le :
    secondDirection movedHeight (13 / 500) movedSlopeHeight ≤ 2 := by
  obtain ⟨slope_ge, slope_le⟩ := movedSlopeHeight_mem
  have square : (9 / 100 : ℝ) ^ 2 ≤ movedSlopeHeight ^ 2 := by gcongr
  have root : 6 / 100 ≤ √((49 / 50 * (1 / 50 * (13 / 500 : ℝ) ^ 2) +
      1 / 50 * movedSlopeHeight ^ 2) / (99 / 2500)) + 1 / 10 ^ 8 := by
    have : 6 / 100 ≤ √((49 / 50 * (1 / 50 * (13 / 500 : ℝ) ^ 2) +
        1 / 50 * movedSlopeHeight ^ 2) / (99 / 2500)) := Real.le_sqrt_of_sq_le (by linarith)
    linarith
  have quotient : (9 / 10 * (1 / 10 * (13 / 500)) + 1 / 10 * movedSlopeHeight) / (19 / 100) /
      (√((49 / 50 * (1 / 50 * (13 / 500 : ℝ) ^ 2) + 1 / 50 * movedSlopeHeight ^ 2) /
        (99 / 2500)) + 1 / 10 ^ 8) ≤ 19 / 10 := by
    rw [div_le_iff₀ (by positivity)]
    linarith
  unfold secondDirection
  linarith [movedHeight_mem.2]

/-- **The loss rises to first order where the second update goes.** -/
lemma second_speed_neg : movedSlopeTop * secondDirection movedTop (-(13 / 5) ^ 5) movedSlopeTop +
    5 * movedSlopeHeight * secondDirection movedHeight (13 / 500) movedSlopeHeight < 0 := by
  have one := mul_le_mul_of_nonneg_left secondDirection_top_le
    (show 0 ≤ movedSlopeTop by linarith [movedSlopeTop_mem.1])
  have two := mul_le_mul_of_nonneg_left secondDirection_height_le
    (show 0 ≤ 5 * movedSlopeHeight by linarith [movedSlopeHeight_mem.1])
  linarith [movedSlopeTop_mem.1, movedSlopeHeight_mem.2]

end Transformer.TwoBases.SelfFound
