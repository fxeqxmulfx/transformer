module

public import Transformer.CapriMilli.Wide.JointBlocksPart
public import Transformer.CapriMilli.Wide.JointLoss
public import Transformer.CapriMilli.Wide.Training
public import Mathlib.Analysis.InnerProductSpace.Calculus

/-!
# A much wider Capri-Milli, all weights trained together: the stage of a block

The training block by block of target T9 (`Training.lean`) moves the matrix `Down` of one block at a
time and freezes everything else. As a run of all weights on the loss of all weights (`jointLoss`)
it is the run in which `Down` of this block has the pace `1` and every other weight the pace `0`
(`pacedRun_stagePace`).

So the training block by block is one point in a family of trainings, one for each choice of the
paces. In `JointBlocksAnswers.lean` the paces of the other weights lie between `0` and a small
bound, so all of them may be positive, and then nothing is frozen (`slowOthers_even`).

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`; the paces are chosen here.
-/

@[expose] public section

open Transformer.Capri (Channel Inner Layer)
open Transformer.CapriMilli.V3
open Transformer.Landscape.SaddleAvoidance (gradientStep)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- The place of a number of the matrix `Down` of a block among all weights. -/
def downPlace (block : Layer shape.toShape) (entry : Inner shape.toShape × Channel shape.toShape) :
    Coordinate shape := .down block entry.1 entry.2

theorem downPlace_injective (block : Layer shape.toShape) :
    Function.Injective (downPlace block) := by
  rintro ⟨input, output⟩ ⟨other_input, other_output⟩ same
  simpa [downPlace] using same

/-- The pace `1` for the matrix `Down` of the block with the number `stage` and `0` for every other
weight. -/
def stagePace (stage : ℕ) : Coordinate shape → ℝ
  | .down block _ _ => if block.val = stage then 1 else 0
  | _ => 0

theorem notMem_range_downPlace {block : Layer shape.toShape} {coordinate : Coordinate shape}
    (other : ∀ input output, coordinate ≠ .down block input output) :
    coordinate ∉ Set.range (downPlace block) := fun ⟨_, same⟩ => other _ _ same.symm

/-- Outside of the matrix of the block the pace is `0`. -/
theorem stagePace_eq_partPace (block : Layer shape.toShape) :
    stagePace block.val = partPace (downPlace block) := by
  funext coordinate
  by_cases inside : coordinate ∈ Set.range (downPlace block)
  · obtain ⟨entry, rfl⟩ := inside
    rw [partPace_entry (downPlace_injective block)]
    exact ite_eq_left rfl
  · rw [partPace_of_notMem inside]
    cases coordinate with
    | down other input output =>
      exact ite_eq_right fun same => inside ⟨(input, output), by rw [Fin.ext same]; rfl⟩
    | _ => rfl

/-- Another matrix `Down` of a block is another part of the weights. -/
theorem embedPart_downPlace (weights : Weights shape) (block : Layer shape.toShape)
    (down : EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape)) :
    embedPart (downPlace block) (WithLp.toLp 2 weights) down =
      WithLp.toLp 2 (withDown weights block down) := by
  ext coordinate
  by_cases inside : coordinate ∈ Set.range (downPlace block)
  · obtain ⟨entry, rfl⟩ := inside
    rw [embedPart_entry (downPlace_injective block)]
    exact (ite_eq_left rfl).symm
  · rw [embedPart_of_notMem _ _ inside]
    cases coordinate with
    | down other input output =>
      exact (ite_eq_right fun same => inside ⟨(input, output), by rw [same]; rfl⟩).symm
    | _ => rfl

theorem differentiable_embedPart {index place : Type*} [Fintype index] [Fintype place]
    {entry : place → index} (different : Function.Injective entry)
    (parameters : EuclideanSpace ℝ index) :
    Differentiable ℝ (embedPart entry parameters) := by
  refine differentiable_euclidean.2 fun coordinate => ?_
  by_cases inside : coordinate ∈ Set.range entry
  · obtain ⟨position, rfl⟩ := inside
    simp only [embedPart_entry different]
    exact (PiLp.proj (𝕜 := ℝ) 2 (fun _ : place => ℝ) position).differentiable
  · simp only [embedPart_of_notMem _ _ inside]
    fun_prop

/-- **In the matrix `Down` of one block the loss of all weights is the loss of its stage** and a
constant, the weight decay of the other weights. -/
theorem jointLoss_withDown (activationBound decay : ℝ) (weights : Weights (divisionShape shape))
    (block : Layer (divisionShape shape).toShape) (down : DownMatrix shape) :
    jointLoss (shape := shape) activationBound decay (WithLp.toLp 2 (withDown weights block down)) =
      networkStageLoss activationBound decay weights block down +
        decay / 2 * ∑ coordinate, (if decays coordinate then
          withDown weights block 0 coordinate ^ 2 else 0) := by
  have square : ∑ coordinate, (if decays coordinate then
      withDown weights block down coordinate ^ 2 else 0) =
      ‖down‖ ^ 2 + ∑ coordinate, (if decays coordinate then
        withDown weights block 0 coordinate ^ 2 else 0) := by
    rw [EuclideanSpace.real_norm_sq_eq, ← sub_eq_iff_eq_add, ← Finset.sum_sub_distrib]
    refine (Fintype.sum_of_injective (downPlace block) (downPlace_injective block) _ _
      (fun coordinate outside => ?_) fun entry => ?_).symm
    · have same (matrix : DownMatrix shape) : withDown weights block matrix coordinate =
          weights coordinate := by
        have := embedPart_of_notMem (WithLp.toLp 2 weights) matrix outside
        rwa [embedPart_downPlace] at this
      rw [same, same, sub_self]
    · simp [downPlace, withDown, decays]
  rw [jointLoss, networkStageLoss]
  change _ + decay / 2 * ∑ coordinate, (if decays coordinate then
    withDown weights block down coordinate ^ 2 else 0) = _
  rw [square]
  ring

/-- The loss of a stage is smooth in the matrix of its block. -/
theorem differentiable_networkStageLoss (activationBound decay : ℝ)
    (weights : Weights (divisionShape shape)) (block : Layer (divisionShape shape).toShape) :
    Differentiable ℝ (networkStageLoss activationBound decay weights block) := by
  have whole := ((contDiff_jointLoss (shape := shape) activationBound decay
    (order := 1)).differentiable one_ne_zero).comp
      (differentiable_embedPart (downPlace_injective block) (WithLp.toLp 2 weights))
  have same : networkStageLoss activationBound decay weights block = fun down =>
      (jointLoss (shape := shape) activationBound decay ∘ embedPart (downPlace block)
        (WithLp.toLp 2 weights)) down - decay / 2 * ∑ coordinate, (if decays coordinate then
          withDown weights block 0 coordinate ^ 2 else 0) := by
    funext down
    rw [Function.comp_apply, embedPart_downPlace, jointLoss_withDown, add_sub_cancel_right]
  rw [same]
  exact whole.sub_const _

/-- **With the pace of one matrix `Down` alone the run of all weights is the stage of its
block.** -/
theorem pacedRun_stagePace (activationBound decay rate : ℝ)
    (weights : Weights (divisionShape shape)) (block : Layer (divisionShape shape).toShape)
    (start : DownMatrix shape) (step : ℕ) :
    pacedRun (jointLoss (shape := shape) activationBound decay) rate
        (fun _ => stagePace block.val) (WithLp.toLp 2 (withDown weights block start)) step =
      WithLp.toLp 2 (withDown weights block
        (trainedDown activationBound decay rate weights block start step)) := by
  rw [stagePace_eq_partPace, ← embedPart_downPlace, ← embedPart_downPlace]
  exact pacedRun_part (downPlace_injective block)
    ((contDiff_jointLoss activationBound decay (order := 1)).differentiable one_ne_zero)
    (differentiable_networkStageLoss activationBound decay weights block)
    (fun down => by rw [embedPart_downPlace, jointLoss_withDown]) rate start step

/-! The witnesses, at the recorded shape. -/

example := notMem_range_downPlace (shape := trainedShape) (block := 1)
  (coordinate := .table 0 (0, 0, 0)) fun _ _ same => by cases same

example := differentiable_embedPart (downPlace_injective (shape := trainedShape) 1) 0

example := pacedRun_stagePace (shape := trainedShape) 6 (1 / 100) (1 / 1000) 0 1 0 5

end Transformer.CapriMilli.Wide
