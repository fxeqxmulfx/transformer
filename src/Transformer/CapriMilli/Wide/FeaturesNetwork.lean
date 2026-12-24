module

public import Transformer.CapriMilli.Wide.FeaturesRows
public import Transformer.CapriMilli.Wide.FeaturesStage

/-!
# The network in a training block by block

Part of target T9a, for the blocks after the first. Source:
`experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, one pass, in the real arithmetic
of `V3.Defs`, with the forward pass unchanged. The training in stages is chosen here: the matrices
`Out` of all blocks after the first are zero, and the matrix `Down` of a block is zero until its
stage.

A block whose `Out` is zero does not change the row that its units read
(`afterAttention_of_silent`). So the row at the position of `c` before the units of block `l` is
given by a recursion over the stages before `l` (`stageRow`): it starts with the row after the first
attention, and each stage adds its normalized write (`rowAfterStage`). After all blocks this row is
the stream of the network (`hidden_eq_stageRow`), so the logits are its products with the rows of
the table (`questionLogits_eq`). The row before a stage does not depend on `Down` of that block or
of a later one (`stageRow_withDown`), and blocks with zero `Down` change nothing
(`stageRow_of_still`).
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

open Transformer.Capri (Channel Inner Layer Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Landscape.Neural (dense rmsNorm tiedReadout)

variable {shape : Shape} {question : Type*}

/-- The units of a block on given rows. -/
noncomputable def unitsOn (activationBound : ℝ) (weights : Weights shape)
    (block : Layer shape.toShape) (rows : question → Row shape.toShape ℝ) (item : question) :
    Inner shape.toShape → ℝ := fun unit =>
  boundedSilu activationBound (dense (fun input output => weights (.up block input output))
    (rows item) unit)

/-- The matrix `Down` of a block, as a point of a Euclidean space. -/
noncomputable def downOf (weights : Weights shape) (block : Layer shape.toShape) :
    EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape) :=
  WithLp.toLp 2 fun entry => weights (.down block entry.1 entry.2)

/-- The weights with the matrix `Down` of one block replaced. -/
def withDown (weights : Weights shape) (block : Layer shape.toShape)
    (down : EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape)) : Weights shape
  | .down other input output =>
    if other = block then down (input, output) else weights (.down other input output)
  | other => weights other

/-- **A block adds the write of a stage** to the row after its attention. -/
theorem visit_eq_rowAfterStage {length : ℕ} (activationBound : ℝ) (weights : Weights shape)
    (block : Layer shape.toShape) (rows : question → Fin length → Row shape.toShape ℝ)
    (position : Fin length) (item : question) :
    visit activationBound weights block (rows item) position =
      rowAfterStage rowEps (writeScale shape)
        (unitsOn activationBound weights block fun item =>
          afterAttention weights block (rows item) position)
        (fun item => afterAttention weights block (rows item) position)
        (downOf weights block) item := rfl

/-- The attention of a block with `Out` zero writes nothing. -/
theorem afterAttention_of_silent {length : ℕ} {weights : Weights shape}
    {block : Layer shape.toShape} (silent : ∀ input output, weights (.out block input output) = 0)
    (rows : Fin length → Row shape.toShape ℝ) : afterAttention weights block rows = rows := by
  funext position channel
  simp [afterAttention, addScaled, attentionWrite, silent, dense, rmsNorm]

/-- The row at the position of `c` that the units of block `stage` read, when only the first block
has attention. -/
noncomputable def stageRow (activationBound : ℝ) (weights : Weights (divisionShape shape)) :
    ℕ → Question → Row (divisionShape shape).toShape ℝ
  | 0 => attendedRow weights ⟨0, shape.layers.pos⟩
  | stage + 1 => if inside : stage < shape.layers then
      rowAfterStage rowEps (writeScale (divisionShape shape))
        (unitsOn activationBound weights ⟨stage, inside⟩ (stageRow activationBound weights stage))
        (stageRow activationBound weights stage) (downOf weights ⟨stage, inside⟩)
    else stageRow activationBound weights stage

variable {activationBound : ℝ} {weights : Weights (divisionShape shape)}

theorem stageRow_succ {stage : ℕ} (inside : stage < shape.layers) :
    stageRow activationBound weights (stage + 1) =
      rowAfterStage rowEps (writeScale (divisionShape shape))
        (unitsOn activationBound weights ⟨stage, inside⟩ (stageRow activationBound weights stage))
        (stageRow activationBound weights stage) (downOf weights ⟨stage, inside⟩) := by
  rw [stageRow, dite_eq_left inside]

/-- **The row before a stage does not depend on `Down` of that block or of a later one.** -/
theorem stageRow_withDown {block : Layer (divisionShape shape).toShape}
    (down : EuclideanSpace ℝ (Inner (divisionShape shape).toShape ×
      Channel (divisionShape shape).toShape)) {stage : ℕ} (early : stage ≤ block.val) :
    stageRow activationBound (withDown weights block down) stage =
      stageRow activationBound weights stage := by
  induction stage with
  | zero => rfl
  | succ stage inductive_step =>
    have inside : stage < shape.layers := (Nat.lt_of_succ_le early).trans block.isLt
    have other : (⟨stage, inside⟩ : Layer (divisionShape shape).toShape) ≠ block :=
      fun same => (Nat.lt_of_succ_le early).ne (congrArg Fin.val same)
    have unchanged : downOf (withDown weights block down) ⟨stage, inside⟩ =
        downOf weights ⟨stage, inside⟩ := by
      simp only [downOf, withDown, ite_eq_right other]
    rw [stageRow_succ inside, stageRow_succ inside,
      inductive_step (Nat.le_of_succ_le early), unchanged]
    rfl

/-- **Blocks with zero `Down` change nothing.** -/
theorem stageRow_of_still {stage later : ℕ} (order : stage ≤ later)
    (still : ∀ block : Layer (divisionShape shape).toShape, stage ≤ block.val →
      ∀ input output, weights (.down block input output) = 0) :
    stageRow activationBound weights later = stageRow activationBound weights stage := by
  induction later, order using Nat.le_induction with
  | base => rfl
  | succ later order inductive_step =>
    by_cases inside : later < shape.layers
    · have zero : downOf weights ⟨later, inside⟩ = 0 := by
        ext entry
        exact still ⟨later, inside⟩ order _ _
      rw [stageRow_succ inside, zero, inductive_step]
      exact funext fun question => rowAfterStage_zero_down _ _
    · rw [stageRow, dite_eq_right inside, inductive_step]

/-- **The stream of the network is the last row of the recursion**, for one pass and no attention
after the first block. -/
theorem hidden_eq_stageRow (one_pass : shape.passes = 1)
    (silent : ∀ block : Layer (divisionShape shape).toShape, 0 < block.val →
      ∀ input output, weights (.out block input output) = 0) (question : Question) :
    V3.hidden activationBound weights (questionTokens question) 2 =
      stageRow activationBound weights shape.layers question := by
  set streams : ℕ → Question → Fin 3 → Row (divisionShape shape).toShape ℝ := fun count question =>
    ((List.finRange (shape.layers : ℕ)).take count).foldl
      (fun current block => visit activationBound weights block current)
      fun position => tableRow weights (questionTokens question position)
  have next {count : ℕ} (few : count < shape.layers) (question : Question) :
      streams (count + 1) question =
        visit activationBound weights ⟨count, few⟩ (streams count question) := by
    simp only [streams]
    rw [List.take_add_one, List.foldl_append, List.getElem?_eq_getElem (by simp [few])]
    simp only [Option.toList_some, List.foldl_cons, List.foldl_nil, List.getElem_finRange]
    rfl
  have rows_eq (count : ℕ) (few : count < shape.layers) :
      (fun question => streams (count + 1) question 2) =
        stageRow activationBound weights (count + 1) := by
    induction count with
    | zero =>
      rw [stageRow_succ few]
      simp only [next few]
      rfl
    | succ count inductive_step =>
      have before := inductive_step (Nat.lt_of_succ_lt few)
      rw [stageRow_succ few, ← before]
      funext question
      rw [next few, visit_eq_rowAfterStage (rows := streams (count + 1))]
      simp only [afterAttention_of_silent (silent ⟨count + 1, few⟩ (Nat.succ_pos count))]
  obtain ⟨count, layers_eq⟩ := Nat.exists_eq_add_of_lt shape.layers.pos
  rw [zero_add] at layers_eq
  have total := congrFun (rows_eq count (by omega)) question
  rw [V3.hidden, show ((divisionShape shape).passes : ℕ) = 1 by rw [one_pass]; rfl,
    Function.iterate_one, layers_eq, ← total]
  simp only [streams]
  rw [List.take_of_length_le (by simp [layers_eq])]
  rfl

/-- **The logits of the network are the products of the last row with the rows of the table.** -/
theorem questionLogits_eq (one_pass : shape.passes = 1)
    (silent : ∀ block : Layer (divisionShape shape).toShape, 0 < block.val →
      ∀ input output, weights (.out block input output) = 0) (question : Question) :
    questionLogits activationBound weights question =
      tiedReadout (tableRow weights) (stageRow activationBound weights shape.layers question) := by
  funext answer
  rw [questionLogits, logits, hidden_eq_stageRow one_pass silent]

/-! The witnesses, at the recorded shape with zero weights. -/

example (rows : Question → Fin 3 → Row trainedShape.toShape ℝ) (item : Question) :=
  afterAttention_of_silent (weights := (0 : Weights trainedShape)) (block := 1) (fun _ _ => rfl)
    (rows item)

example := stageRow_succ (shape := trainedShape) (activationBound := 6) (weights := 0) (stage := 2)
  (by decide)

example := stageRow_withDown (shape := trainedShape) (activationBound := 6) (weights := 0)
  (block := 2) 0 (stage := 1) (by decide)

example := stageRow_of_still (shape := trainedShape) (activationBound := 6) (weights := 0)
  (stage := 1) (later := 4) (by norm_num) fun _ _ _ _ => rfl

example (question : Question) := hidden_eq_stageRow (shape := trainedShape) (activationBound := 6)
  (weights := 0) rfl (fun _ _ _ _ => rfl) question

example (question : Question) := questionLogits_eq (shape := trainedShape) (activationBound := 6)
  (weights := 0) rfl (fun _ _ _ _ => rfl) question

end Transformer.CapriMilli.Wide
