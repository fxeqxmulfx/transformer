module

public import Transformer.CapriMilli.Wide.JointRateRows

/-!
# A much wider Capri-Milli at one learning rate: where one question rests

A question is trained through its normalized write alone. Where the write rests, it points along the
slope of the loss or against it. If the rows of the classes are nearly orthogonal and of nearly the
same length (`EvenRows`), then in the first case the right class is ahead of all others by a margin,
and in the second case it is behind all others by the same margin (`EvenRows.ahead_or_behind`).
`JointRateMargin.lean` turns this into a very small or a very large loss.

The second case is where gradient descent could stop at a wrong answer. `JointRateRun.lean` excludes
it by the size of the loss: it never exceeds that of the start.

The rows, the write and the vector are free here. The bounds hold for any numbers of channels and
classes.
-/

@[expose] public section

open Transformer.Landscape.Neural (rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {channel category : Type*} [Fintype channel] [Fintype category] [Nonempty channel]
  {size scale eps : ℝ} {rows : category → channel → ℝ} {base vector : channel → ℝ}
  {target : category}

/-- **A question that nearly rests is ahead of all wrong classes or behind them all.** -/
theorem EvenRows.ahead_or_behind (even : EvenRows size rows) (size_pos : 0 < size)
    (eps_pos : 0 < eps) (scale_pos : 0 < scale) {error : ℝ}
    (wrong_pos : 0 < wrongPart scale rows base target (rmsNorm eps vector))
    (error_le : rootSize eps vector * error ≤
      scale * wrongPart scale rows base target (rmsNorm eps vector) * √size / 10)
    (small : ∀ direction : channel → ℝ, |costSlope scale rows base target (rmsNorm eps vector) ⬝ᵥ
      normalizedChange eps vector direction| ≤ error * √(direction ⬝ᵥ direction)) :
    (∀ other ≠ target, √size * √(Fintype.card channel) / 10 ≤
      rmsNorm eps vector ⬝ᵥ (rows target - rows other)) ∨
    ∀ other ≠ target, rmsNorm eps vector ⬝ᵥ (rows target - rows other) ≤
      -(√size * √(Fintype.card channel) / 10) := by
  have channels : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  have root_pos := rootSize_pos vector eps_pos
  set write := rmsNorm eps vector with write_eq
  set slope := costSlope scale rows base target write with slope_eq
  set part := scale * wrongPart scale rows base target write with part_eq
  have part_pos : 0 < part := mul_pos scale_pos wrong_pos
  have side_pos : 0 < √size := Real.sqrt_pos.2 size_pos
  have square : √size * √size = size := Real.mul_self_sqrt size_pos.le
  have count_pos : 0 < √(Fintype.card channel : ℝ) := Real.sqrt_pos.2 channels
  have count_square := Real.mul_self_sqrt channels.le
  have write_le : √(write ⬝ᵥ write) ≤ √(Fintype.card channel : ℝ) := by
    refine Real.sqrt_le_sqrt ?_
    rw [write_eq, dotProduct_rmsNorm_self vector eps_pos]
    have : 0 ≤ eps / rootSize eps vector ^ 2 := by positivity
    nlinarith
  have along : |slope ⬝ᵥ write| ≤ part * (5 / 2 * √size * √(Fintype.card channel : ℝ)) :=
    (even.abs_costSlope_dotProduct_le base target write size_pos scale_pos.le write).trans
      (by gcongr)
  have product (other : category) (different : other ≠ target) :
      slope ⬝ᵥ write * (write ⬝ᵥ (rows target - rows other)) ≤
        -(part * size / 4 * Fintype.card channel) := by
    have split := dotProduct_eq_normalizedChange vector (rows target - rows other) slope eps_pos
    have down := even.costSlope_difference_le base target write size_pos scale_pos.le different
    have near := (abs_le.1 (small (rows target - rows other))).1
    have length := even.difference_le size_pos different
    have scaled : rootSize eps vector * (error * √((rows target - rows other) ⬝ᵥ
        (rows target - rows other))) ≤ part * size / 4 := by
      rw [← mul_assoc]
      calc _ ≤ part * √size / 10 * (5 / 2 * √size) :=
            mul_le_mul error_le length (Real.sqrt_nonneg _) (by positivity)
        _ = part * size / 4 := by linear_combination part / 4 * square
    have lower := mul_le_mul_of_nonneg_left near root_pos.le
    rw [← neg_mul, ← div_le_iff₀ channels]
    have : -(part * size / 4) = -(part * size / 2) + part * size / 4 := by ring
    linarith
  have far {number : ℝ} (large : part * size / 4 * Fintype.card channel ≤
      |slope ⬝ᵥ write| * number) (nonneg : 0 ≤ number) :
      √size * √(Fintype.card channel) / 10 ≤ number := by
    have whole := large.trans (mul_le_mul_of_nonneg_right along nonneg)
    have factor : 0 < part * (5 / 2 * √size * √(Fintype.card channel : ℝ)) := by positivity
    refine le_of_mul_le_mul_left (le_trans (le_of_eq ?_) whole) factor
    linear_combination
      part / 4 * √(Fintype.card channel : ℝ) * √(Fintype.card channel : ℝ) * square +
      part / 4 * size * count_square
  rcases lt_or_ge (slope ⬝ᵥ write) 0 with down | up
  · refine .inl fun other different => ?_
    have value := product other different
    have positive : 0 < part * size / 4 * Fintype.card channel := by positivity
    have ahead : 0 ≤ write ⬝ᵥ (rows target - rows other) := by
      by_contra behind
      have := mul_pos_of_neg_of_neg down (not_le.1 behind)
      linarith
    refine far ?_ ahead
    rw [abs_of_neg down]
    linarith
  · refine .inr fun other different => ?_
    have value := product other different
    have positive : 0 < part * size / 4 * Fintype.card channel := by positivity
    have behind : 0 ≤ -(write ⬝ᵥ (rows target - rows other)) := by
      by_contra ahead
      have := mul_nonneg up (neg_neg_iff_pos.1 (not_le.1 ahead)).le
      linarith
    refine le_neg.1 (far ?_ behind)
    rw [abs_of_nonneg up]
    linarith
/-! The witness is in `JointRateMargin.lean`: two unit rows and a write nearly along the slope. -/

end Transformer.CapriMilli.Wide
