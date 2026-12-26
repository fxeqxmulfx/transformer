module

public import Transformer.CapriMilli.Renaming.FullTable
public import Transformer.CapriMilli.Renaming.GlancePoint
public import Transformer.CapriMilli.Renaming.GlanceTasks

/-!
# Capri-Milli v3: the gradient of `a / b + c` does not move with the names

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, for the network and the
loss, at any shape. The theorems are not in the source.

If the network with its rows multiplied by `m` had always the renamed gradient, the training on the
full table would commute with these names. It has not. The renamed gradient is that of
`m (a / b) + c` (`FullTable`), and the two tasks have different gradients at the checkpoint
`glancePoint`, which is written by hand (`Glance`): the slope of the loss in a gain of the first
head is larger for `a / b + c` than for `m (a / b) + c` (`gradient_fullTable_gain_lt`). `Down` is
zero there, so the activation has no effect, and the theorems hold for every analytic one, the SiLU
of the ten seeds included.

The offsets of this checkpoint are `0` and its gains `1` (`glancePoint_agrees`), so the program can
start near it, and `FirstUpdate` uses that. Nothing is said of how much the two gradients differ at
the checkpoints of a run.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Channel Layer rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Grokking.Protocol.AdamConvergence (dampedField undecayedStart)
open Landscape.Neural (analyticAt_silu silu)

variable {shape : Shape} {activation : ℝ → ℝ}

/-- **For `m ≠ 1` the losses of `a / b + c` and `m (a / b) + c` on the full table move apart** when
one gain of this checkpoint grows, whatever the activation is. -/
theorem exists_hasDerivAt_lossGap (activation : ℝ → ℝ) {multiplier : (ZMod 97)ˣ}
    (moved : multiplier ≠ 1) (block : Layer (divisionShape shape).toShape) :
    ∃ slope > 0, HasDerivAt (fun gain =>
      batchLoss activation (fullTable answer) (WithLp.toLp 2 (glanceWeights shape
        (Function.update 1 block gain))) -
      batchLoss activation (fullTable (multipliedAnswer multiplier)) (WithLp.toLp 2
        (glanceWeights shape (Function.update 1 block gain)))) slope 1 := by
  choose factor factor_pos sums using hasDerivAt_glanceSum (shape := divisionShape shape) block
  have size_pos := glanceSize_pos (divisionShape shape)
  have each (question : Question) : ∃ slope ≥ 0, HasDerivAt (fun gain =>
      lessonLogits activation (glanceWeights shape (Function.update 1 block gain))
        (questionLesson answer question) (residueToken (multipliedAnswer multiplier question)) -
      lessonLogits activation (glanceWeights shape (Function.update 1 block gain))
        (questionLesson answer question) (residueToken (answer question))) slope 1 ∧
          (question = ((1, multiplier), 1) → 0 < slope) := by
    simp only [lessonLogits_glance]
    have right : HasDerivAt (fun gain => if answer question = 2 then
        glanceSum (divisionShape shape) (Function.update 1 block gain)
          (questionMarks (divisionShape shape) question) * glanceSize (divisionShape shape) else 0)
            0 1 := by
      split_ifs with two
      · have still := sums (questionMarks (divisionShape shape) question) 0 (by
          rw [funext (glance_of_answer (shape := divisionShape shape) two)]
          exact hasDerivAt_const _ _)
        simpa using still.mul_const (glanceSize (divisionShape shape))
      · exact hasDerivAt_const _ _
    by_cases two : multipliedAnswer multiplier question = 2
    · obtain ⟨slope, slope_nonneg, derivative, strict⟩ :=
        exists_slope_of_multipliedAnswer (shape := divisionShape shape) moved two
      have rate_pos := factor_pos (questionMarks (divisionShape shape) question)
      refine ⟨factor (questionMarks (divisionShape shape) question) * slope *
        glanceSize (divisionShape shape), by positivity, ?_, fun same =>
          mul_pos (mul_pos rate_pos (strict same)) size_pos⟩
      simp only [two, ite_true]
      exact ((((sums _ slope derivative).mul_const _).const_add _).fun_sub
        (right.const_add _)).congr_deriv (sub_zero _)
    · refine ⟨0, le_rfl, ?_, fun same => absurd ?_ two⟩
      · simp only [two, ite_false]
        exact ((hasDerivAt_const (1 : ℝ) _).fun_sub (right.const_add _)).congr_deriv (sub_zero _)
      · let := fact97
        subst same
        change (multiplier : ZMod 97) * (1 / (multiplier : ZMod 97)) + 1 = 2
        rw [mul_one_div_cancel multiplier.ne_zero, one_add_one_eq_two]
  choose slopes nonneg derivatives strict using each
  have count : (0 : ℝ) < Fintype.card Question := by
    exact_mod_cast (Fintype.card_pos (α := Question))
  have total := sum_pos_of_pos nonneg (strict ((1, multiplier), 1) rfl)
  refine ⟨(∑ question, slopes question) / Fintype.card Question, div_pos total count, ?_⟩
  simp only [batchLoss_sub_batchLoss]
  exact (HasDerivAt.fun_sum fun question _ => derivatives question).div_const _

/-- **At this checkpoint the gradients of the two tasks differ in every gain of the first head**,
for every analytic activation. -/
theorem gradient_fullTable_gain_lt (smooth : ∀ value, AnalyticAt ℝ activation value)
    {multiplier : (ZMod 97)ˣ} (moved : multiplier ≠ 1)
    (block : Layer (divisionShape shape).toShape) :
    gradient (batchLoss activation (fullTable (multipliedAnswer multiplier)))
        (WithLp.toLp 2 (glancePoint shape)) (.gain block (firstHead _)) <
      gradient (batchLoss activation (fullTable answer)) (WithLp.toLp 2 (glancePoint shape))
        (.gain block (firstHead _)) := by
  obtain ⟨slope, slope_pos, gap⟩ := exists_hasDerivAt_lossGap (shape := shape) activation moved
    block
  have start : glancePoint shape (.gain block (firstHead _)) = 1 := ite_eq_left rfl
  have each (target : Question → ZMod 97) := hasDerivAt_one_number (point := glancePoint shape)
    (analyticAt_batchLoss smooth (fullTable (shape := shape) target) _).differentiableAt
      (.gain block (firstHead _))
  have both := (each answer).fun_sub (each (multipliedAnswer multiplier))
  simp only [update_glancePoint, start] at both
  exact sub_pos.1 (slope_pos.trans_eq (gap.unique both))

/-- **The gradient of the program on the full table does not commute with the names.** For every
analytic activation, SiLU and the bounded one included, and every multiplier `m ≠ 1`: at the
checkpoint `glancePoint`, with its rows moved back by `m`, the capped gradient of the loss over all
triples of `a / b + c` does not move along when the rows are moved by `m`. The theorem is about this
one checkpoint, written by hand, and not about the weights of a run. It does not say how large the
difference is. -/
theorem batchField_not_renamed (smooth : ∀ value, AnalyticAt ℝ activation value)
    {multiplier : (ZMod 97)ˣ} (moved : multiplier ≠ 1) :
    let weights := renamed (scaledNames multiplier).symm (glancePoint shape)
    batchField activation (fullTable answer) (renamed (scaledNames multiplier) weights) ≠
      renamed (scaledNames multiplier) (batchField activation (fullTable answer) weights) := by
  intro weights same
  have back : renamed (scaledNames multiplier) weights = glancePoint shape := by
    rw [renamed_renamed, Equiv.symm_trans_self, renamed_refl]
  rw [← batchField_fullTable_scaled, back] at same
  have block : Layer (divisionShape shape).toShape := ⟨0, shape.layers.pos⟩
  have one := congrFun same (.gain block (firstHead _))
  simp only [batchField, dampedField, offsetDamping, one_mul] at one
  exact (gradient_fullTable_gain_lt smooth moved block).ne' one

/-! The witnesses: SiLU, the bounded SiLU and the multiplier `-1`, at the recorded shape. -/

example (block : Layer trainedShape.toShape) := exists_hasDerivAt_lossGap (shape := trainedShape)
  silu (multiplier := -1) (by decide) block

example (block : Layer trainedShape.toShape) := gradient_fullTable_gain_lt (shape := trainedShape)
  analyticAt_silu (multiplier := -1) (by decide) block

example := batchField_not_renamed (shape := trainedShape) analyticAt_silu (multiplier := -1)
  (by decide)

example := batchField_not_renamed (shape := trainedShape)
  (fun _ => analyticAt_boundedSilu 6 analyticAt_id) (multiplier := -1) (by decide)

end Transformer.CapriMilli.Renaming
