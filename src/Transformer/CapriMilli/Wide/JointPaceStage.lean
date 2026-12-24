module

public import Transformer.CapriMilli.Wide.JointLoss
public import Transformer.CapriMilli.Wide.JointPace
public import Transformer.CapriMilli.Wide.StageLoss
public import Mathlib.Analysis.Calculus.LineDeriv.Basic

/-!
# A much wider Capri-Milli, all weights trained together: only the last matrix moves

The run of all weights at their own paces (`JointPace.lean`) on the loss of all weights
(`JointLoss.lean`). If the last matrix `Down` has the pace `1` and all other weights the pace `0`
(`lastPace`), the run is gradient descent on the last matrix alone, on the loss of its stage
(`iterate_pacedStep_lastPace`), for which the theorems of `StageRate.lean` hold.

This limit is a tool of the proof. In the training of `JointAnswers.lean` all weights move.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`; the paces are chosen here.
-/

@[expose] public section

open Transformer.Capri (Channel Inner rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (answer)
open Transformer.Landscape.SaddleAvoidance (gradientStep)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- The pace `1` for the last matrix `Down` and `0` for every other weight. -/
def lastPace (shape : Shape) : Coordinate shape → ℝ
  | .down block _ _ => if block = lastBlock shape then 1 else 0
  | _ => 0

theorem lastPace_lastEntry (entry : Inner shape.toShape × Channel shape.toShape) :
    lastPace shape (lastEntry shape entry) = 1 := ite_eq_left rfl

theorem lastPace_of_notMem {coordinate : Coordinate shape}
    (outside : coordinate ∉ Set.range (lastEntry shape)) : lastPace shape coordinate = 0 := by
  cases coordinate with
  | down block input output =>
    refine ite_eq_right fun last => outside ⟨(input, output), ?_⟩
    rw [lastEntry, last]
  | _ => rfl

/-- The loss of the stage of the last matrix, with the features, the stream and the table that the
other weights make. -/
noncomputable def lastStageLoss (activationBound decay : ℝ)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    EuclideanSpace ℝ (Inner (divisionShape shape).toShape × Channel (divisionShape shape).toShape) →
      ℝ :=
  stageLoss rowEps (writeScale (divisionShape shape)) decay
    (lastFeatures activationBound (WithLp.ofLp parameters))
    (lastStream activationBound (WithLp.ofLp parameters)) (tableRow (WithLp.ofLp parameters))
    fun question => residueToken (answer question)

/-- Another last matrix in place of another one. -/
theorem embedLast_embedLast (parameters : EuclideanSpace ℝ (Coordinate shape))
    (first second : EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape)) :
    embedLast (embedLast parameters first) second = embedLast parameters second := by
  ext coordinate
  by_cases inside : coordinate ∈ Set.range (lastEntry shape)
  · obtain ⟨entry, rfl⟩ := inside
    rw [embedLast_lastEntry, embedLast_lastEntry]
  · rw [embedLast_apply_of_notMem _ _ inside, embedLast_apply_of_notMem _ _ inside,
      embedLast_apply_of_notMem _ _ inside]

/-- A step of the last matrix as a step of all weights. -/
theorem embedLast_add (parameters : EuclideanSpace ℝ (Coordinate shape))
    (down direction : EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape)) :
    embedLast parameters (down + direction) =
      embedLast parameters down + embedLast 0 direction := by
  ext coordinate
  rw [PiLp.add_apply]
  by_cases inside : coordinate ∈ Set.range (lastEntry shape)
  · obtain ⟨entry, rfl⟩ := inside
    rw [embedLast_lastEntry, embedLast_lastEntry, embedLast_lastEntry, PiLp.add_apply]
  · rw [embedLast_apply_of_notMem _ _ inside, embedLast_apply_of_notMem _ _ inside,
      embedLast_apply_of_notMem _ _ inside, PiLp.zero_apply, add_zero]

/-- A number of the gradient is the slope along its coordinate. -/
theorem hasLineDerivAt_gradient_apply {index : Type*} [Fintype index] [DecidableEq index]
    {loss : EuclideanSpace ℝ index → ℝ} {point : EuclideanSpace ℝ index}
    (differentiable : DifferentiableAt ℝ loss point) (coordinate : index) :
    HasLineDerivAt ℝ loss (gradient loss point coordinate) point
      (EuclideanSpace.single coordinate 1) := by
  have derivative := (hasGradientAt_iff_hasFDerivAt.1 differentiable.hasGradientAt).hasLineDerivAt
    (EuclideanSpace.single coordinate 1)
  rw [InnerProductSpace.toDual_apply_apply, EuclideanSpace.inner_single_right] at derivative
  simpa only [conj_trivial, one_mul] using derivative

/-- **In the last matrix the gradient of the loss of all weights is that of the stage.** -/
theorem gradient_jointLoss_lastEntry (one_pass : shape.passes = 1) (activationBound decay : ℝ)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape)))
    (down : EuclideanSpace ℝ
      (Inner (divisionShape shape).toShape × Channel (divisionShape shape).toShape))
    (entry : Inner (divisionShape shape).toShape × Channel (divisionShape shape).toShape) :
    gradient (jointLoss (shape := shape) activationBound decay) (embedLast parameters down)
        (lastEntry _ entry) =
      gradient (lastStageLoss (shape := shape) activationBound decay parameters) down entry := by
  classical
  set direction : EuclideanSpace ℝ (Inner (divisionShape shape).toShape ×
    Channel (divisionShape shape).toShape) := EuclideanSpace.single entry 1 with direction_eq
  have moved (time : ℝ) : embedLast parameters (down + time • direction) =
      embedLast parameters down + time •
        (EuclideanSpace.single (lastEntry _ entry) 1 : EuclideanSpace ℝ _) := by
    rw [embedLast_add]
    congr 1
    ext coordinate
    by_cases inside : coordinate ∈ Set.range (lastEntry (divisionShape shape))
    · obtain ⟨other, rfl⟩ := inside
      rw [embedLast_lastEntry]
      simp [direction_eq, PiLp.single_apply, (lastEntry_injective _).eq_iff]
    · rw [embedLast_apply_of_notMem _ _ inside]
      have different : coordinate ≠ lastEntry _ entry := fun same => inside ⟨entry, same.symm⟩
      simp [different]
  have smooth := contDiff_jointLoss (shape := shape) activationBound decay (order := 1)
  have whole := hasLineDerivAt_gradient_apply
    (smooth.differentiable one_ne_zero (embedLast parameters down)) (lastEntry _ entry)
  have part := hasLineDerivAt_gradient_apply
    (loss := lastStageLoss (shape := shape) activationBound decay parameters) (point := down)
    (analyticOnNhd_stageLoss _ _ _ _ _ _ rowEps_pos down (Set.mem_univ _)).differentiableAt entry
  refine HasDerivAt.unique (f := fun time : ℝ => jointLoss (shape := shape) activationBound decay
    (embedLast parameters down + time • EuclideanSpace.single (lastEntry _ entry) 1)) whole ?_
  simp only [← moved, jointLoss_embedLast one_pass]
  exact part.add_const _

/-- One step with the pace of the last matrix alone. -/
theorem pacedStep_lastPace (one_pass : shape.passes = 1) (activationBound decay rate : ℝ)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape)))
    (down : EuclideanSpace ℝ
      (Inner (divisionShape shape).toShape × Channel (divisionShape shape).toShape)) :
    pacedStep (jointLoss (shape := shape) activationBound decay) rate (lastPace _)
        (embedLast parameters down) =
      embedLast parameters (gradientStep
        (lastStageLoss (shape := shape) activationBound decay parameters) rate down) := by
  ext coordinate
  by_cases inside : coordinate ∈ Set.range (lastEntry (divisionShape shape))
  · obtain ⟨entry, rfl⟩ := inside
    rw [embedLast_lastEntry]
    simp only [pacedStep, gradientStep, lastPace_lastEntry, embedLast_lastEntry, mul_one,
      gradient_jointLoss_lastEntry one_pass, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul]
  · rw [embedLast_apply_of_notMem _ _ inside]
    simp only [pacedStep, lastPace_of_notMem inside, mul_zero, zero_mul, sub_zero,
      embedLast_apply_of_notMem _ _ inside]

/-- **With the pace of the last matrix alone the run is that of its stage.** -/
theorem iterate_pacedStep_lastPace (one_pass : shape.passes = 1) (activationBound decay rate : ℝ)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape)))
    (down : EuclideanSpace ℝ
      (Inner (divisionShape shape).toShape × Channel (divisionShape shape).toShape)) (step : ℕ) :
    (pacedStep (jointLoss (shape := shape) activationBound decay) rate (lastPace _))^[step]
        (embedLast parameters down) =
      embedLast parameters ((gradientStep
        (lastStageLoss (shape := shape) activationBound decay parameters) rate)^[step] down) := by
  induction step with
  | zero => rfl
  | succ step previous =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', previous,
      pacedStep_lastPace one_pass]

/-! The witnesses, at the trained shape. -/

example := lastPace_of_notMem (shape := trainedShape) (coordinate := .offset 0)
  (by rintro ⟨entry, same⟩; cases same)

example := iterate_pacedStep_lastPace (shape := trainedShape) rfl 6 (1 / 100) (1 / 1000) 0 0 5

end Transformer.CapriMilli.Wide
