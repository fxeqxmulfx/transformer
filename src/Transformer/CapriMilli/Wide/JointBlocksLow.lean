module

public import Transformer.CapriMilli.Wide.TrainingAnswers

/-!
# A much wider Capri-Milli, all weights trained together: a loss as low as one likes

`stages_loss_lt` (`GrowthStages.lean`) brings the loss of a question below `log 2`, which is enough
for the right answer. To train on with all weights and keep all right answers one needs more: a loss
of one question may rise while the mean falls, so the mean over all questions has to be so small
that no question can get a loss of `log 2`. More blocks do it. `stages_loss_lt_threshold`: the loss
ends below any `threshold > 0` if the blocks add up to `log (2 classes / threshold)` more than the
largest lead of a wrong class at the start, and every write is within `threshold / (4 blocks)` of
the best.

`LowAfterStages threshold weights` says that this is so for the table and the first attention of a
network and all questions. `JointBlocksLowWidths.lean` finds the number of blocks from which on it
holds for all starts but a part as small as one likes.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu` for the network with one pass. `Out` is zero
in every block after the first, and each block is trained in its own stage; both are chosen by
hand.
-/

@[expose] public section

open Transformer.Capri (Row)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Landscape.Neural (crossEntropy meanSquare tiedReadout)

namespace Transformer.CapriMilli.Wide

variable {channel category : Type*} [Fintype channel] [Fintype category] {shape : Shape}

/-- **The loss after all stages is below `threshold`** if `√(blocks / 2) * gap` is at least the
largest lead of a wrong class at the start plus `log (2 classes / threshold)`, and all stages
together miss at most `threshold / 4`. -/
theorem stages_loss_lt_threshold {blocks : ℕ} {gap deficit tolerance threshold : ℝ}
    (gap_nonneg : 0 ≤ gap) (tolerance_nonneg : 0 ≤ tolerance) (threshold_pos : 0 < threshold)
    (tolerance_le : blocks * tolerance ≤ threshold / 4)
    {rows : category → channel → ℝ} {target : category} {direction : channel → ℝ}
    (separates : ∀ answer ≠ target,
      gap ≤ ∑ index, direction index * (rows target index - rows answer index))
    {base writes : ℕ → channel → ℝ}
    (behind : ∀ answer,
      ∑ index, base 0 index * rows answer index - ∑ index, base 0 index * rows target index ≤
        deficit)
    (enough : deficit + Real.log (2 * Fintype.card category / threshold) ≤ √(blocks / 2) * gap)
    (adds : ∀ stage index, base (stage + 1) index =
      base stage index + 1 / √(2 * blocks) * writes stage index)
    (near : ∀ stage < blocks,
      crossEntropy (scoresAfter (1 / √(2 * blocks)) rows (base stage) (writes stage)) target ≤
        crossEntropy (scoresAfter (1 / √(2 * blocks)) rows (base stage) direction) target +
          tolerance) :
    crossEntropy (fun answer => ∑ index, base blocks index * rows answer index) target <
      threshold := by
  have classes_pos : (0 : ℝ) < Fintype.card category := by
    exact_mod_cast Fintype.card_pos_iff.2 ⟨target⟩
  have final := exp_crossEntropy_stages_le (by positivity) gap_nonneg tolerance_nonneg separates
    adds near le_rfl
  have start := exp_crossEntropy_le (scores := fun answer =>
    ∑ index, base 0 index * rows answer index) behind
  rw [← mul_assoc, blocks_mul_scale] at final
  have fallen : Real.exp (-(√(blocks / 2) * gap)) *
      (Fintype.card category * Real.exp deficit) ≤ threshold / 2 := by
    have small : Real.exp (-(√(blocks / 2) * gap)) ≤
        Real.exp (-(deficit + Real.log (2 * Fintype.card category / threshold))) :=
      Real.exp_le_exp.2 (neg_le_neg enough)
    refine (mul_le_mul_of_nonneg_right small (by positivity)).trans_eq ?_
    rw [neg_add, Real.exp_add, Real.exp_neg, Real.exp_neg, Real.exp_log (by positivity)]
    field_simp
  rw [← Real.exp_lt_exp]
  have rest : 1 + Real.exp (-(√(blocks / 2) * gap)) *
      (Real.exp (crossEntropy (fun answer => ∑ index, base 0 index * rows answer index) target) -
        1) ≤ Real.exp (threshold / 2) := by
    have := mul_le_mul_of_nonneg_left start (Real.exp_pos (-(√(blocks / 2) * gap))).le
    have := Real.exp_pos (-(√(blocks / 2) * gap))
    linarith [Real.add_one_le_exp (threshold / 2)]
  calc _ ≤ _ := final
    _ ≤ Real.exp (threshold / 4) * Real.exp (threshold / 2) :=
        (mul_le_mul_of_nonneg_left rest (Real.exp_pos _).le).trans
          (mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 tolerance_le) (Real.exp_pos _).le)
    _ = Real.exp (3 / 4 * threshold) := by
        rw [← Real.exp_add]
        ring_nf
    _ < Real.exp threshold := Real.exp_lt_exp.2 (by linarith)

/-- **Nearly best writes bring the loss of every question below `threshold`**, for this table and
this first attention: if each block adds a write to the row of a question whose loss is within
`threshold / (4 blocks)` of the best write of mean square at most `1`. -/
def LowAfterStages (threshold : ℝ) (weights : Weights (divisionShape shape)) : Prop :=
  ∀ question, ∀ base writes : ℕ → Row (divisionShape shape).toShape ℝ,
    base 0 = attendedRow weights ⟨0, shape.layers.pos⟩ question →
    (∀ stage, base (stage + 1) = addScaled (divisionShape shape) (base stage) (writes stage)) →
    (∀ stage < (shape.layers : ℕ), ∀ write : Row (divisionShape shape).toShape ℝ,
      meanSquare write ≤ 1 →
      crossEntropy (scoresAfter (writeScale (divisionShape shape)) (tableRow weights) (base stage)
          (writes stage)) (residueToken (answer question)) ≤
        crossEntropy (scoresAfter (writeScale (divisionShape shape)) (tableRow weights) (base stage)
          write) (residueToken (answer question)) + threshold / (4 * (shape.layers : ℕ))) →
    crossEntropy (tiedReadout (tableRow weights) (base shape.layers))
      (residueToken (answer question)) < threshold

/-- It is so if the table is separated and the blocks add up to enough. -/
theorem lowAfterStages_of_separated (one_pass : shape.passes = 1) {threshold : ℝ}
    (threshold_pos : 0 < threshold) {weights : Weights (divisionShape shape)} {gap deficit : ℝ}
    (gap_nonneg : 0 ≤ gap) (separated : Separated gap (tableRow weights))
    (behind : ∀ question token, tiedReadout (tableRow weights)
        (attendedRow weights ⟨0, shape.layers.pos⟩ question) token -
      tiedReadout (tableRow weights) (attendedRow weights ⟨0, shape.layers.pos⟩ question)
        (residueToken (answer question)) ≤ deficit)
    (enough : deficit + Real.log (2 * (97 : ℕ) / threshold) ≤ √((shape.layers : ℕ) / 2) * gap) :
    LowAfterStages threshold weights := by
  have scale : writeScale (divisionShape shape) = 1 / √(2 * (shape.layers : ℕ)) :=
    writeScale_eq_of_passes one_pass
  have layers_pos : (0 : ℝ) < (shape.layers : ℕ) := by exact_mod_cast shape.layers.pos
  intro question base writes start adds near
  obtain ⟨direction, direction_le, separates⟩ := separated (residueToken (answer question))
  refine stages_loss_lt_threshold (base := base) (writes := writes) (blocks := shape.layers)
    (tolerance := threshold / (4 * (shape.layers : ℕ))) gap_nonneg (by positivity) threshold_pos
    (Eq.le (by field_simp)) separates (deficit := deficit) ?_ (by rwa [Fintype.card_fin])
    (fun stage channel => by rw [adds, ← scale]; rfl) fun stage before => ?_
  · rw [start]
    exact behind question
  · rw [← scale]
    exact near stage before direction direction_le

/-! The witnesses: the two classes of `twoRows` and stages that all write the row `1` of the right
class. For the network the zero weights, whose scores are all `0`, with the threshold `194`, twice
the number of classes; `JointBlocksLowWidths.lean` has small thresholds. -/

example := stages_loss_lt_threshold (blocks := 8) (deficit := 0) (tolerance := 0) (threshold := 1)
  zero_le_two le_rfl one_pos (by norm_num) twoRows_separate
  (base := risingStream (1 / √(2 * (8 : ℕ)))) (writes := fun _ _ => 1)
  (fun answer => by simp [risingStream])
  (by
    have := Real.log_le_sub_one_of_pos (two_pos (α := ℝ))
    rw [Fintype.card_fin, div_one, show (2 : ℝ) * (2 : ℕ) = 2 ^ 2 by norm_num, Real.log_pow,
      show ((8 : ℕ) : ℝ) / 2 = 2 ^ 2 by norm_num, Real.sqrt_sq zero_le_two]
    norm_num
    linarith)
  (risingStream_succ _) fun _ _ => (add_zero _).ge

example : LowAfterStages 194 (0 : Weights (divisionShape trainedShape)) :=
  lowAfterStages_of_separated (shape := trainedShape) rfl (gap := 0) (deficit := 0) (by norm_num)
    le_rfl (fun _ => ⟨0, by simp [meanSquare], fun _ _ => by simp⟩)
    (fun _ _ => by simp [tiedReadout, tableRow, Landscape.Neural.rmsNorm]) (by norm_num)

end Transformer.CapriMilli.Wide
