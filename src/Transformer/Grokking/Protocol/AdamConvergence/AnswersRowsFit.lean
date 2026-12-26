module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersReading

/-!
# One inequality between six numbers decides a row

Source: `review/flat_spectrum.md`, items WD10 and WD20; openai/grok at 3d64b1d8,
`grok/training.py`, `CustomAdamW.step`, for the identity of a limit. The statements are not there.

For a table of phases `reading_nonneg` asks every row of `U` for a bound of what it adds to the
second-order form. At a limit of AdamW the row enters with six numbers: the size of its reading, the
squares of its errors, its energy `middle`, the largest single energy `peak`, the squares `high` of
its gradient and the squares `escape` of what it sends to the kernel of `V`, in the units of
`AnswersEscape`. `RowsFit` says that for all six numbers that the limit allows the row adds at most
`-gain / (ε decay)` times the square of its reading, as it is or rescaled. It is a statement about
real numbers and four constants: the number of the columns of the table, the number `count` of the
vectors in the frame, `ratio = ε / decay` and `gain`. `exists_row_bound` passes from it to the rows
of a limit. For which constants it holds is not said here.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

/-- The bound on the cost of a frame of `count` vectors in the units `ε decay`, for a row with the
squared gradient `high` and the margin `ε decay / 100`. -/
noncomputable def costLevel (count share high : ℝ) : ℝ :=
  (1 + share) * high + 2 * count * (101 / 100 + 1 / share)

/-- **Every row that a limit allows loses** at least `gain` times the square of its reading, as it
is (the first case) or rescaled (the second). -/
def RowsFit (columns count ratio gain : ℝ) : Prop :=
  ∀ reading errors middle peak high escape : ℝ, 0 ≤ reading → 0 ≤ errors → 0 ≤ peak → 0 ≤ escape →
    ratio * middle + errors ≤ reading → reading ^ 2 ≤ columns * errors → peak ≤ middle →
    middle + peak ^ 2 ≤ high → high ≤ middle ^ 2 + 2 * middle → escape ≤ middle →
    escape * high ≤ middle ^ 2 * peak / 4 → escape * high ≤ 4 / 27 * middle ^ 3 →
    ∃ share > 0, (2 * columns * ratio * escape + gain * reading ^ 2) * costLevel count share high ≤
        4 * count ^ 2 * reading ^ 2 ∨
      (2 * ratio * escape * (errors + 2 * ratio * ((2 + peak) ^ 2 - 99 / 100) * middle) +
        gain * reading ^ 2) * costLevel count share high ≤ 2 * count ^ 2 * reading ^ 2

lemma costLevel_pos {count share high : ℝ} (count_pos : 0 < count) (share_pos : 0 < share)
    (high_nonneg : 0 ≤ high) : 0 < costLevel count share high := by
  unfold costLevel
  positivity

variable {m n k index : Type*} [Fintype k] [Fintype index] {eps decay : ℝ}

/-- `frameCost_le` in the units of the penalty, for the margin `ε decay / 100`. -/
lemma frameCost_le_costLevel {V : Matrix n k ℂ} {frame : index → k → ℂ}
    (isFrame : IsKernelFrame V frame) (eps_pos : 0 < eps) (decay_pos : 0 < decay) {share : ℝ}
    (share_pos : 0 < share) (slope : k → ℂ) :
    frameCost (fun j part => coordinateWeight eps decay (eps * decay / 100) (reIm (slope j) part))
      frame ≤ eps * decay * costLevel (Fintype.card index) share
        ((∑ j, ‖slope j‖ ^ 2) / eps ^ 2) := by
  refine (frameCost_le isFrame eps_pos decay_pos share_pos _ slope).trans_eq ?_
  unfold costLevel
  field_simp
  ring

/-- A coordinate with `g² ≤ peak · ε (ε + |g|)` has a weight of at most `ε decay ((2 + peak)² - 1)`
and the margin. -/
lemma coordinateWeight_le (eps_pos : 0 < eps) (decay_pos : 0 < decay) {peak slope : ℝ}
    (peak_nonneg : 0 ≤ peak) (small : slope ^ 2 ≤ peak * (eps * (eps + |slope|))) :
    coordinateWeight eps decay (eps * decay / 100) slope ≤
      eps * decay * ((2 + peak) ^ 2 - 99 / 100) := by
  have size : |slope| + eps ≤ (2 + peak) * eps := by
    by_contra! large
    nlinarith [sq_abs slope, abs_nonneg slope, mul_pos eps_pos eps_pos,
      mul_nonneg peak_nonneg eps_pos.le]
  have square : (|slope| + eps) ^ 2 ≤ ((2 + peak) ^ 2 - 1) * eps ^ 2 := by
    nlinarith [sq_abs slope, mul_le_mul_of_nonneg_left size
      (by positivity : 0 ≤ (2 + peak) * eps)]
  have divided : (|slope| + eps) ^ 2 / eps ≤ ((2 + peak) ^ 2 - 1) * eps := by
    rw [div_le_iff₀ eps_pos]
    linarith
  have := mul_le_mul_of_nonneg_left divided decay_pos.le
  unfold coordinateWeight
  linarith

/-- The first case of `RowsFit` for a row as it is. -/
lemma plain_row_le {columns count square escape sent cost level gain : ℝ} (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (level_pos : 0 < level) (square_nonneg : 0 ≤ square)
    (cost_le : cost ≤ eps * decay * level) (sent_eq : decay ^ 2 * sent = escape)
    (fits : (2 * columns * (eps / decay) * escape + gain * square) * level ≤
      4 * count ^ 2 * square) :
    -(4 * count * (2 * count / (eps * decay * level)) * square) +
        (2 * count / (eps * decay * level)) ^ 2 * square * cost + 2 * columns * sent ≤
      -(gain * square / (eps * decay)) := by
  have unit_pos : 0 < eps * decay := mul_pos eps_pos decay_pos
  have paid := mul_le_mul_of_nonneg_left cost_le
    (by positivity : 0 ≤ (2 * count / (eps * decay * level)) ^ 2 * square)
  have sent_value : sent = escape / decay ^ 2 := by
    rw [← sent_eq]
    field_simp
  refine (add_le_add_left (add_le_add_right paid _) _).trans ?_
  have value : -(4 * count * (2 * count / (eps * decay * level)) * square) +
      (2 * count / (eps * decay * level)) ^ 2 * square * (eps * decay * level) +
        2 * columns * sent - -(gain * square / (eps * decay)) =
      ((2 * columns * (eps / decay) * escape + gain * square) * level - 4 * count ^ 2 * square) /
        (eps * decay * level) := by
    rw [sent_value]
    field_simp
    ring
  have : ((2 * columns * (eps / decay) * escape + gain * square) * level -
      4 * count ^ 2 * square) / (eps * decay * level) ≤ 0 :=
    div_nonpos_of_nonpos_of_nonneg (by linarith) (by positivity)
  linarith

/-- The second case of `RowsFit` for a row that is rescaled. -/
lemma rescaled_row_le {count square escape sent cost level gain errors most weights middle : ℝ}
    (eps_pos : 0 < eps) (decay_pos : 0 < decay) (level_pos : 0 < level) (most_nonneg : 0 ≤ most)
    (square_nonneg : 0 ≤ square) (sent_nonneg : 0 ≤ sent) (cost_le : cost ≤ eps * decay * level)
    (sent_eq : decay ^ 2 * sent = escape) (weights_le : decay ^ 2 * weights ≤ middle)
    (fits : (2 * (eps / decay) * escape * (errors + 2 * (eps / decay) * most * middle) +
      gain * square) * level ≤ 2 * count ^ 2 * square) :
    -(4 * count * (count / (eps * decay * level)) * square) +
        2 * ((count / (eps * decay * level)) ^ 2 * square * cost) +
        2 * sent * (errors + 2 * (eps * decay * most) * weights) ≤
      -(gain * square / (eps * decay)) := by
  have unit_pos : 0 < eps * decay := mul_pos eps_pos decay_pos
  have paid := mul_le_mul_of_nonneg_left cost_le
    (by positivity : 0 ≤ 2 * ((count / (eps * decay * level)) ^ 2 * square))
  have moved := mul_le_mul_of_nonneg_left weights_le
    (by positivity : 0 ≤ 4 * sent * (eps / decay * most))
  have moved_eq : 4 * sent * (eps / decay * most) * (decay ^ 2 * weights) =
      4 * sent * (eps * decay * most) * weights := by
    field_simp
  have sent_value : sent = escape / decay ^ 2 := by
    rw [← sent_eq]
    field_simp
  have value : -(4 * count * (count / (eps * decay * level)) * square) +
      2 * ((count / (eps * decay * level)) ^ 2 * square) * (eps * decay * level) +
        2 * sent * errors + 4 * sent * (eps / decay * most) * middle -
          -(gain * square / (eps * decay)) =
      ((2 * (eps / decay) * escape * (errors + 2 * (eps / decay) * most * middle) +
        gain * square) * level - 2 * count ^ 2 * square) / (eps * decay * level) := by
    rw [sent_value]
    field_simp
    ring
  have : ((2 * (eps / decay) * escape * (errors + 2 * (eps / decay) * most * middle) +
      gain * square) * level - 2 * count ^ 2 * square) / (eps * decay * level) ≤ 0 :=
    div_nonpos_of_nonpos_of_nonneg (by linarith) (by positivity)
  linarith

example := costLevel_pos (count := 1) (share := 2) (high := 3) one_pos two_pos (by norm_num)

/-- The kernel of `(1, 0)` and the slope `(-1, 0)`. -/
example := frameCost_le_costLevel (V := !![(1 : ℂ), 0]) (index := Fin 1) (frame := fun _ => ![0, 1])
  ⟨fun _ => by ext; simp [Matrix.mulVec, dotProduct], by simp, fun row => by simp⟩ (eps := 1)
  (decay := 1 / 2) (share := 1) one_pos (by norm_num) one_pos ![-1, 0]

example := coordinateWeight_le (peak := 1 / 2) (slope := 1) one_pos one_pos (by norm_num)
  (by norm_num)

example := plain_row_le (columns := 1) (count := 1) (square := 1) (escape := 1 / 10)
  (sent := 1 / 10) (cost := 1) (level := 1) (gain := 1) one_pos one_pos one_pos zero_le_one
  (by norm_num) (by norm_num) (by norm_num)

example := rescaled_row_le (count := 1) (square := 1) (escape := 1 / 10) (sent := 1 / 10) (cost := 1)
  (level := 1) (gain := 1) (errors := 1) (most := 1) (weights := 1) (middle := 1) one_pos one_pos
  one_pos zero_le_one zero_le_one (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
