module

public import Transformer.CapriMilli.Wide.GrowthLoss

/-!
# A much wider Capri-Milli: enough stages answer a question right

A stage adds to the stream of a question one write of root mean square at most `1`, scaled by
`γ = 1 / √(2 blocks)`: `writeScale` of `experiments/capri_milli_v3/capri_milli_v3.cu` for one pass.
Suppose that some `direction` of root mean square at most `1` separates the row of the right class
from the rows of the others by `gap`, and that the write of every stage is within `tolerance` of the
best write of that size. The exponential `E` of the loss then satisfies after `m` stages

  `E m ≤ exp (m * tolerance) * (1 + exp (-m * γ * gap) * (E 0 - 1))`

(`exp_crossEntropy_stages_le`). Over all blocks the exponent is `blocks * γ * gap`, which is
`√(blocks / 2) * gap`, so it grows without a bound with the number of blocks. If it is at least
`log (2 classes)` more than the largest lead `deficit` that a wrong class has at the start, the loss
ends below `log 2` (`stages_loss_lt`), and a loss below `log 2` answers right
(`score_lt_of_crossEntropy_lt_log_two`).

The proof compares every stage with the same fixed write, which lowers the part of the wrong classes
by a constant factor. It does not use that the cross-entropy is convex. By hand: comparing with a
far point through convexity needs a number of blocks larger by a factor of the order of `gap ^ 2`.

There is one stage for each block, and a stage adds one write. A block of the network adds two, of
attention and of the feed-forward layer (`V3.visit`). So the stream here is that of the network only
if the matrix `Out` of the attention is zero in every block after the first. This and the training
stage by stage are chosen by hand for target T9 (`Defs.lean`) and are not those of the recorded
runs. `GrowthStart.lean` has the numbers for the table of the program: with `128` channels `27` such
blocks are enough if every stage ends within `1 / (4 blocks)` of the best write, outside a set of
starts of probability at most `1 / 900`.
-/

@[expose] public section

open Transformer.Landscape.Neural (crossEntropy meanSquare)

namespace Transformer.CapriMilli.Wide

variable {channel category : Type*} [Fintype channel] [Fintype category]

/-- **The loss along the stages.** After `stage` stages, each within `tolerance` of the write
`direction`, the part of the exponential of the loss that the wrong classes hold has fallen by the
factor `exp (-stage * scale * gap)`, up to the factor `exp (stage * tolerance)` for the misses. -/
theorem exp_crossEntropy_stages_le {blocks : ℕ} {scale gap tolerance : ℝ}
    (scale_nonneg : 0 ≤ scale) (gap_nonneg : 0 ≤ gap) (tolerance_nonneg : 0 ≤ tolerance)
    {rows : category → channel → ℝ} {target : category} {direction : channel → ℝ}
    (separates : ∀ answer ≠ target,
      gap ≤ ∑ index, direction index * (rows target index - rows answer index))
    {base writes : ℕ → channel → ℝ}
    (adds : ∀ stage index, base (stage + 1) index = base stage index + scale * writes stage index)
    (near : ∀ stage < blocks,
      crossEntropy (scoresAfter scale rows (base stage) (writes stage)) target ≤
        crossEntropy (scoresAfter scale rows (base stage) direction) target + tolerance)
    {stage : ℕ} (before : stage ≤ blocks) :
    Real.exp (crossEntropy (fun answer => ∑ index, base stage index * rows answer index) target) ≤
      Real.exp (stage * tolerance) * (1 + Real.exp (-(stage * (scale * gap))) *
        (Real.exp (crossEntropy (fun answer => ∑ index, base 0 index * rows answer index) target) -
          1)) := by
  induction stage with
  | zero => simp
  | succ stage hypothesis =>
    have earlier := hypothesis (by omega)
    have next := exp_crossEntropy_after_le scale_nonneg separates (near stage (by omega))
    have same : scoresAfter scale rows (base stage) (writes stage) =
        fun answer => ∑ index, base (stage + 1) index * rows answer index :=
      funext fun answer => Finset.sum_congr rfl fun index _ => by rw [adds]
    rw [same] at next
    refine next.trans ?_
    have factor_le : Real.exp (-(scale * gap)) ≤ 1 :=
      Real.exp_le_one_iff.2 (neg_nonpos.2 (mul_nonneg scale_nonneg gap_nonneg))
    have grown : 1 ≤ Real.exp (stage * tolerance) := Real.one_le_exp (by positivity)
    have split : Real.exp (-(((stage + 1 : ℕ) : ℝ) * (scale * gap))) =
        Real.exp (-(scale * gap)) * Real.exp (-(stage * (scale * gap))) := by
      rw [← Real.exp_add]
      push_cast
      ring_nf
    have misses : Real.exp (((stage + 1 : ℕ) : ℝ) * tolerance) =
        Real.exp tolerance * Real.exp (stage * tolerance) := by
      rw [← Real.exp_add]
      push_cast
      ring_nf
    rw [split, misses, mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ (Real.exp_pos _).le
    have scaled := mul_le_mul_of_nonneg_left earlier (Real.exp_pos (-(scale * gap))).le
    nlinarith [mul_nonneg (sub_nonneg.2 factor_le) (sub_nonneg.2 grown)]

/-- `blocks` steps of the scale `1 / √(2 blocks)` add up to `√(blocks / 2)`. -/
theorem blocks_mul_scale (blocks : ℕ) :
    (blocks : ℝ) * (1 / √(2 * blocks)) = √(blocks / 2) := by
  rcases blocks.eq_zero_or_pos with rfl | positive
  · simp
  have cast_pos : (0 : ℝ) < blocks := by exact_mod_cast positive
  rw [mul_one_div, div_eq_iff (by positivity), ← Real.sqrt_mul (by positivity),
    show (blocks : ℝ) / 2 * (2 * blocks) = blocks ^ 2 by ring, Real.sqrt_sq cast_pos.le]

/-- **The loss after all stages is below `log 2`** if `√(blocks / 2) * gap` is at least the largest
lead of a wrong class at the start plus `log (2 classes)`, and every stage is within
`1 / (4 blocks)` of the write `direction`. -/
theorem stages_loss_lt {blocks : ℕ} {gap deficit tolerance : ℝ} (gap_nonneg : 0 ≤ gap)
    (tolerance_nonneg : 0 ≤ tolerance) (tolerance_le : blocks * tolerance ≤ 1 / 4)
    {rows : category → channel → ℝ} {target : category} {direction : channel → ℝ}
    (separates : ∀ answer ≠ target,
      gap ≤ ∑ index, direction index * (rows target index - rows answer index))
    {base writes : ℕ → channel → ℝ}
    (behind : ∀ answer,
      ∑ index, base 0 index * rows answer index - ∑ index, base 0 index * rows target index ≤
        deficit)
    (enough : deficit + Real.log (2 * Fintype.card category) ≤ √(blocks / 2) * gap)
    (adds : ∀ stage index, base (stage + 1) index =
      base stage index + 1 / √(2 * blocks) * writes stage index)
    (near : ∀ stage < blocks,
      crossEntropy (scoresAfter (1 / √(2 * blocks)) rows (base stage) (writes stage)) target ≤
        crossEntropy (scoresAfter (1 / √(2 * blocks)) rows (base stage) direction) target +
          tolerance) :
    crossEntropy (fun answer => ∑ index, base blocks index * rows answer index) target <
      Real.log 2 := by
  have classes_pos : (0 : ℝ) < Fintype.card category := by
    exact_mod_cast Fintype.card_pos_iff.2 ⟨target⟩
  have final := exp_crossEntropy_stages_le (by positivity) gap_nonneg tolerance_nonneg separates
    adds near le_rfl
  have start := exp_crossEntropy_le (scores := fun answer =>
    ∑ index, base 0 index * rows answer index) behind
  rw [← mul_assoc, blocks_mul_scale] at final
  have fallen : Real.exp (-(√(blocks / 2) * gap)) *
      (Fintype.card category * Real.exp deficit) ≤ 1 / 2 := by
    have small : Real.exp (-(√(blocks / 2) * gap)) ≤
        Real.exp (-(deficit + Real.log (2 * Fintype.card category))) :=
      Real.exp_le_exp.2 (neg_le_neg enough)
    refine (mul_le_mul_of_nonneg_right small (by positivity)).trans_eq ?_
    rw [neg_add, Real.exp_add, Real.exp_neg, Real.exp_neg, Real.exp_log (by positivity)]
    field_simp
  have misses : Real.exp (blocks * tolerance) < 4 / 3 :=
    (Real.exp_le_exp.2 tolerance_le).trans_lt
      ((Real.exp_bound_div_one_sub_of_interval' (by norm_num) (by norm_num)).trans_eq (by norm_num))
  rw [← Real.exp_lt_exp, Real.exp_log two_pos]
  have rest : 1 + Real.exp (-(√(blocks / 2) * gap)) *
      (Real.exp (crossEntropy (fun answer => ∑ index, base 0 index * rows answer index) target) -
        1) ≤ 3 / 2 := by
    have := mul_le_mul_of_nonneg_left start (Real.exp_pos (-(√(blocks / 2) * gap))).le
    have := Real.exp_pos (-(√(blocks / 2) * gap))
    linarith
  have := mul_le_mul_of_nonneg_left rest (Real.exp_pos (blocks * tolerance)).le
  linarith

/-! The witnesses: the two classes of `twoRows`, a stream that starts at zero, and stages that all
write the row `1` of the right class. -/

/-- The stream after some stages that each write `1`. -/
noncomputable def risingStream (scale : ℝ) (stage : ℕ) : Fin 1 → ℝ := fun _ => stage * scale

theorem risingStream_succ (scale : ℝ) (stage : ℕ) (index : Fin 1) :
    risingStream scale (stage + 1) index = risingStream scale stage index + scale * 1 := by
  simp only [risingStream]
  push_cast
  ring

example := exp_crossEntropy_stages_le (blocks := 5) (scale := 1) (tolerance := 0) zero_le_one
  zero_le_two le_rfl twoRows_separate (base := risingStream 1) (writes := fun _ _ => 1)
  (risingStream_succ 1) (fun _ _ => (add_zero _).ge) le_rfl

example := stages_loss_lt (blocks := 2) (deficit := 0) (tolerance := 0) zero_le_two le_rfl
  (by norm_num) twoRows_separate (base := risingStream (1 / √(2 * (2 : ℕ))))
  (writes := fun _ _ => 1) (fun answer => by simp [risingStream])
  (by
    have := Real.log_le_sub_one_of_pos (two_pos (α := ℝ))
    rw [Fintype.card_fin, show (2 : ℝ) * (2 : ℕ) = 2 ^ 2 by norm_num, Real.log_pow]
    norm_num
    linarith)
  (risingStream_succ _) fun _ _ => (add_zero _).ge

end Transformer.CapriMilli.Wide
