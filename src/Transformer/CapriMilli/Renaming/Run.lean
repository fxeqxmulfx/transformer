module

public import Transformer.CapriMilli.Renaming.Defs
public import Transformer.Landscape.Lojasiewicz.LojasiewiczInnerProduct

/-!
# Capri-Milli v3: training does not see the names of the tokens

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `finish_backward` and `adamw`, which
`experiments/capri_milli_v3` reuses and `experiments/capri_milli_mixed/src/engine.rs` repeats. The
theorems are not in the source.

One update of the program takes the gradient of the batch's loss, caps the part of the offsets,
moves both moments, decays the table and the matrices, and divides by the root of the second moment
plus `ε`. After the gradient everything is done number by number, but for the cap, which reads the
offsets alone. So an update commutes with a permutation of the numbers that keeps the decayed ones
decayed and the offsets in place, if the gradient does (`scheduledAdamRun_moved`). A renaming of the
tokens is one, as it moves whole rows of the table (`batchField_renamed`). The run from the renamed
checkpoint on the renamed batches is the renamed run, after every update, for any rates, constants
and batches (`lessonRun_renamed`).

A rotation of the numbers that is no such permutation does not commute with AdamW in general:
`Rotation` has a turn by 45° that does not.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Token)
open Grokking.Protocol (AdamState Hyper)
open Grokking.Protocol.AdamConvergence (coordinateDecay dampedField scheduledAdamRun)

variable {shape : Shape} {length : ℕ} {position coordinate : Type*} [Fintype position]

/-- The state of a run with its numbers in other places. -/
def movedState (order : Equiv.Perm coordinate) (state : AdamState coordinate) :
    AdamState coordinate :=
  ⟨state.params ∘ order.symm, state.first ∘ order.symm, state.second ∘ order.symm⟩

/-- **AdamW commutes with every permutation of the numbers that keeps their decay**, if the
gradients move along. -/
theorem scheduledAdamRun_moved (order : Equiv.Perm coordinate) (rates : ℕ → ℝ)
    {decay : coordinate → ℝ} (same : ∀ place, decay (order place) = decay place)
    (beta1 beta2 eps : ℝ) {first second : ℕ → (coordinate → ℝ) → coordinate → ℝ}
    (moved : ∀ step weights,
      second step (weights ∘ order.symm) = first step weights ∘ order.symm)
    (start : coordinate → ℝ) (step : ℕ) :
    scheduledAdamRun rates decay beta1 beta2 eps second (start ∘ order.symm) step =
      movedState order (scheduledAdamRun rates decay beta1 beta2 eps first start step) := by
  have kept (place : coordinate) : decay (order.symm place) = decay place := by
    rw [← same, order.apply_symm_apply]
  induction step with
  | zero => rfl
  | succ step previous =>
    simp only [scheduledAdamRun, previous]
    simp only [movedState, moved]
    simp only [Function.comp_def, kept]

/-- The gradient of a batch's loss with the cap of the offsets: what one update of the program
sees. -/
noncomputable def batchField (activation : ℝ → ℝ) (batch : position → Lesson shape length) :
    Weights shape → Weights shape :=
  dampedField (batchLoss activation batch) fun point =>
    offsetDamping (WithLp.ofLp (gradient (batchLoss activation batch) point))

/-- **The training of the program** on a sequence of batches, the batch `t` at the update `t`:
AdamW with the rates `rates`, the decay on the table and the matrices only, and the cap. -/
noncomputable def lessonRun (activation : ℝ → ℝ) (rates : ℕ → ℝ) (hyper : Hyper)
    (batches : ℕ → position → Lesson shape length) (start : Weights shape) :
    ℕ → AdamState (Coordinate shape) :=
  scheduledAdamRun rates (coordinateDecay hyper.decay decays) hyper.beta1 hyper.beta2 hyper.eps
    (fun step => batchField activation (batches step)) start

variable (names : Equiv.Perm (Token shape.toShape))

theorem decays_placeOrder (place : Coordinate shape) :
    decays (placeOrder names place) = decays place := by
  cases place <;> rfl

/-- The cap reads the offsets and scales the offsets, and a renaming leaves both alone. -/
theorem offsetDamping_renamed (slope : Weights shape) :
    offsetDamping (renamed names slope) = offsetDamping slope ∘ (placeOrder names).symm := by
  funext place
  cases place <;> rfl

/-- **The gradient of the renamed batch at the renamed checkpoint is the renamed gradient.** -/
theorem gradient_batchLoss_renamed (activation : ℝ → ℝ) (batch : position → Lesson shape length)
    (weights : Weights shape) :
    WithLp.ofLp (gradient (batchLoss activation fun place => (batch place).renamed names)
        (WithLp.toLp 2 (renamed names weights))) =
      renamed names (WithLp.ofLp (gradient (batchLoss activation batch)
        (WithLp.toLp 2 weights))) := by
  let move := LinearIsometryEquiv.piLpCongrLeft 2 ℝ ℝ (placeOrder names)
  have moves (point : EuclideanSpace ℝ (Coordinate shape)) :
      move point = WithLp.toLp 2 (renamed names (WithLp.ofLp point)) := rfl
  have losses : batchLoss activation (fun place => (batch place).renamed names) =
      batchLoss activation batch ∘ move.symm := by
    funext point
    obtain ⟨other, rfl⟩ := move.surjective point
    rw [Function.comp_apply, move.symm_apply_apply, moves]
    exact batchLoss_renamed names (WithLp.ofLp other) activation batch
  rw [losses, ← moves (WithLp.toLp 2 weights),
    Landscape.Lojasiewicz.gradient_comp_linearIsometryEquiv_symm, move.symm_apply_apply]
  rfl

/-- **The program's gradient commutes with the renaming**, the cap included. -/
theorem batchField_renamed (activation : ℝ → ℝ) (batch : position → Lesson shape length)
    (weights : Weights shape) :
    batchField activation (fun place => (batch place).renamed names) (renamed names weights) =
      renamed names (batchField activation batch weights) := by
  have slopes := gradient_batchLoss_renamed names activation batch weights
  funext place
  simp only [batchField, dampedField, slopes, offsetDamping_renamed]
  rfl

/-- **Training does not see the names.** After every update, the weights and both moments of the
run from the renamed start on the renamed batches are those of the run from the old start on the old
batches, with the rows of the table renamed. It holds for every permutation of the tokens, all
rates, all constants and all batches. It compares two runs. It does not say that one run has a
symmetry: for that the renamed batches would have to be batches of the same task. -/
theorem lessonRun_renamed (activation : ℝ → ℝ) (rates : ℕ → ℝ) (hyper : Hyper)
    (batches : ℕ → position → Lesson shape length) (start : Weights shape) (step : ℕ) :
    lessonRun activation rates hyper (fun step place => (batches step place).renamed names)
        (renamed names start) step =
      movedState (placeOrder names) (lessonRun activation rates hyper batches start step) :=
  scheduledAdamRun_moved (placeOrder names) rates
    (fun place => by simp only [coordinateDecay, decays_placeOrder]) _ _ _
    (fun step => batchField_renamed names activation (batches step)) start step

theorem params_lessonRun_renamed (activation : ℝ → ℝ) (rates : ℕ → ℝ) (hyper : Hyper)
    (batches : ℕ → position → Lesson shape length) (start : Weights shape) (step : ℕ) :
    (lessonRun activation rates hyper (fun step place => (batches step place).renamed names)
        (renamed names start) step).params =
      renamed names (lessonRun activation rates hyper batches start step).params :=
  congrArg AdamState.params (lessonRun_renamed names activation rates hyper batches start step)

/-- On the batch with each triple of a set once, an update sees the field `programFieldWith` of
`V3.ActivationTraining`. -/
theorem batchField_questions (activation : ℝ → ℝ)
    (seen : Finset Grokking.FlatSpectrum.DivisionSum.Question) :
    batchField (shape := divisionShape shape) activation (fun question : seen =>
        questionLesson Grokking.FlatSpectrum.DivisionSum.answer question) =
      programFieldWith activation seen := by
  have losses := funext (batchLoss_questions (shape := shape) activation seen)
  unfold batchField programFieldWith
  rw [losses]

/-! The witness for the first theorem: two numbers exchanged that have one decay, and a slope that
is the point. The others hold for any batches. -/

example (start : Fin 2 → ℝ) (step : ℕ) := scheduledAdamRun_moved (Equiv.swap 0 1) (fun _ => 1 / 100)
  (decay := fun _ => 1 / 100) (fun _ => rfl) (9 / 10) (49 / 50) (1 / 10 ^ 8)
  (first := fun _ slope => slope) (second := fun _ slope => slope) (fun _ _ => rfl) start step

end Transformer.CapriMilli.Renaming
