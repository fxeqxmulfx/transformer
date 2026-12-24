module

public import Transformer.CapriMilli.V3.Exists

/-!
# Weights that answer: the statements of the construction at the trained shape

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `trainedShape`. The theorems about a `Plan`
in `ExistsWeights.lean` to `ExistsPass.lean` ask that the plan fits. `trainedPlan` is a plan for 4
blocks, 128 channels, 4 heads, 128 units and one pass that does (`trainedPlan_fits`). Each example
applies one of these theorems to it and discharges all hypotheses.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Capri (Row)
open Grokking.FlatSpectrum.DivisionSum (Question fact97)

theorem exists_trainedPlan : ∃ plan : Plan trainedShape, plan.Fits ∧ plan.letter = 1 ∧
    plan.push = 1 ∧ plan.small < 1 :=
  exists_plan (shape := trainedShape) (by decide) (by decide) (by decide)
    (by rw [width_trainedShape]; norm_num)
    (by
      rw [width_trainedShape, show ((trainedShape.layers : ℕ+) : ℕ) = 4 from rfl,
        show ((trainedShape.passes : ℕ+) : ℕ) = 1 from rfl]
      norm_num)
    (by
      rw [width_trainedShape, show ((trainedShape.layers : ℕ+) : ℕ) = 4 from rfl,
        show ((trainedShape.passes : ℕ+) : ℕ) = 1 from rfl]
      norm_num) one_pos

/-- A plan at the trained shape. -/
noncomputable def trainedPlan : Plan trainedShape := exists_trainedPlan.choose

theorem trainedPlan_fits : trainedPlan.Fits := exists_trainedPlan.choose_spec.1

/-- A row that holds `1` in the channel of the constant. -/
private noncomputable def plainRow : Row (divisionShape trainedShape).toShape ℝ :=
  spread trainedPlan.channels (trainedPlan.rowValues 0)

private theorem plainRow_constant : plainRow (trainedPlan.channels (.inr .constant)) = 1 :=
  spread_apply _ _ _

example := Plan.stage_slot trainedPlan (slot := .constant) (by decide) 0 5

example (scale : ℝ) := trainedPlan.tableRow_weights 6 scale 3 (trainedPlan_fits.rowValues_below 3)

example (scale : ℝ) := trainedPlan.attentionWeight_weights 6 scale (block := 0) (head := 1)
  (visible := fun _ => plainRow) (fun _ => plainRow_constant) 2

example (scale : ℝ) := trainedPlan.attentionWrite_difference 6 scale (block := 0) (by decide)
  trainedPlan_fits.difference_mixes (visible := fun _ => plainRow) (fun _ => plainRow_constant) rfl

example (scale : ℝ) := trainedPlan.attentionWrite_letters 6 scale (block := 1) (by decide)
  trainedPlan_fits.last_mixes (visible := fun _ => plainRow) (fun _ => plainRow_constant)
  (by decide) (by decide)

example (scale : ℝ) := trainedPlan.attentionWrite_eq_zero 6 scale (block := 3) (position := 2)
  (fun _ => plainRow) (by decide)

variable (question : Question)

example := Plan.attended_slot (plan := trainedPlan) question (slot := .constant) (by decide) 0

example := Plan.limitRow_slot (plan := trainedPlan) question (slot := .constant) (by decide)
  (by decide) 4

example := Plan.level_strictMono trainedPlan_fits.small_pos 0

example := Plan.reading_pos_iff question trainedPlan_fits.small_pos 0 5

example := Plan.reading_ne_zero question trainedPlan_fits.small_pos 0 5

example := trainedPlan_fits.stage_below 0 5

example := Plan.eraser_eq (plan := trainedPlan) question 1 0 (Or.inl rfl)

/-- The limit of the third row, held at every position and scale. -/
private noncomputable def heldRow (block : ℕ) : Row (divisionShape trainedShape).toShape ℝ :=
  spread trainedPlan.channels (trainedPlan.limitRow question block)

private theorem heldRow_constant (block : ℕ) :
    heldRow question block (trainedPlan.channels (.inr .constant)) = 1 :=
  (spread_apply _ _ _).trans (Plan.limitRow_slot question (by decide) (by decide) block)

example := Plan.tendsto_attentionWrite_letters (activationBound := 6) question trainedPlan_fits
  (block := 1) (Or.inl rfl) (rows := fun _ _ => heldRow question 1) tendsto_const_nhds
  fun _ _ => heldRow_constant question 1

example := Plan.tendsto_afterAttention (activationBound := 6) question trainedPlan_fits
  (block := 1) (rows := fun _ _ => heldRow question 1) tendsto_const_nhds
  (fun _ _ => heldRow_constant question 1) fun first => absurd first (by decide)

example := Plan.stage_eq_zero (plan := trainedPlan) (block := 1) (place := 5) (by decide)

attribute [local instance] fact97 in
example := Plan.stage_settled (plan := trainedPlan) ((96, 1), 96) trainedPlan_fits 2 (by
  rw [show Plan.read trainedPlan ((96, 1), 96) 2 = 192 by
    simp only [Plan.read, Plan.quotientOf, Units.val_one, div_one]
    decide]
  decide)

example := Plan.tendsto_visit question trainedPlan_fits (activationBound := 6) (by norm_num)
  (block := 1) (rows := fun _ _ => heldRow question 1) tendsto_const_nhds
  (fun _ _ => heldRow_constant question 1) fun first => absurd first (by decide)

example := foldl_finRange_induction 3 (fun (total : ℕ) _ => total + 1)
  (fun block total => total = block) (initial := 0) rfl fun _ _ same => congrArg (· + 1) same

example := Plan.tendsto_hidden question rfl trainedPlan_fits (activationBound := 6) (by norm_num)

example := Plan.tendsto_questionLogits question rfl (by decide) trainedPlan_fits
  (activationBound := 6) (by norm_num) 3

example := exists_weights_logits_code (shape := trainedShape) rfl (by decide) (by decide)
  (by decide) (by decide) (activationBound := 6) (by norm_num) (letter := 1) (push := 1)
  (by rw [width_trainedShape]; norm_num)
  (by
    rw [width_trainedShape, show ((trainedShape.layers : ℕ+) : ℕ) = 4 from rfl]
    norm_num)
  (by
    rw [width_trainedShape, show ((trainedShape.layers : ℕ+) : ℕ) = 4 from rfl]
    norm_num) (tolerance := 1) one_pos

example := exists_weights_logits_near (shape := trainedShape) rfl (by decide) (by decide)
  (by decide) (by decide) (activationBound := 6) (by norm_num) (letter := 1) (push := 1) one_pos
  one_pos (by rw [width_trainedShape]; norm_num)
  (by
    rw [width_trainedShape, show ((trainedShape.layers : ℕ+) : ℕ) = 4 from rfl]
    norm_num)
  (by
    rw [width_trainedShape, show ((trainedShape.layers : ℕ+) : ℕ) = 4 from rfl]
    norm_num) (tolerance := 1) one_pos

end Transformer.CapriMilli.V3
