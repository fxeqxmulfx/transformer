module

public import Transformer.CapriMilli.Wide.FeaturesRate
public import Transformer.Modes.Section2_GaussianCriticalImages

/-!
# What a trained stage leaves to the later blocks

Part of target T9a, for the blocks after the first. In its stage the matrix `Down` of a block starts
at random and takes some steps of gradient descent on the loss of the stage, at any rate with
`rate · decay ≠ 1`, for example at any rate below `1 / decay`. Then for almost every start, after
every number of steps at once:

* if the units of the stage are independent over the questions, the rows of all questions are
  different and not zero (`ae_run_rowAfterStage`), so almost every matrix `Up` of a later block has
  independent units on them (`ae_run_ae_linearIndependent_units`);
* matrices `Up` that were drawn before the training and have independent units on the rows before
  the stage have independent units on the rows after it (`ae_run_independent`).

The last statement carries one property through a training in stages: it holds before the first
stage by `ae_linearIndependent_units_reader` (`Features.lean`), and each stage keeps it for almost
every start, whatever rate, decay and number of steps were chosen after the stages before it.

"Almost every" is with respect to Lebesgue measure on the matrices. A start from independent
Gaussians is absolutely continuous (`gaussianStart_absolutelyContinuous`), so the statements hold
with probability one for it.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

open MeasureTheory ProbabilityTheory
open Transformer.CapriMilli.V3 (boundedSilu)
open Transformer.Landscape.Neural (dense)

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category] {eps scale rate decay : ℝ}
  {features : question → unit → ℝ}

/-- Gradient descent on the loss of a stage, from the matrix `start`. -/
noncomputable def stageRun (eps scale decay rate : ℝ) (features : question → unit → ℝ)
    (base : question → channel → ℝ) (rows : category → channel → ℝ) (target : question → category)
    (start : EuclideanSpace ℝ (unit × channel)) (step : ℕ) : EuclideanSpace ℝ (unit × channel) :=
  (fun down => down -
    rate • gradient (stageLoss eps scale decay features base rows target) down)^[step] start

/-- What holds for almost every matrix holds along the training of almost every start. -/
theorem ae_stageRun [Nonempty channel] (eps_pos : 0 < eps) (base : question → channel → ℝ)
    (rows : category → channel → ℝ) (target : question → category) (regular : rate * decay ≠ 1)
    {property : EuclideanSpace ℝ (unit × channel) → Prop}
    (generic : ∀ᵐ down, property down) : ∀ᵐ start, ∀ step,
      property (stageRun eps scale decay rate features base rows target start step) :=
  ae_all_steps (quasiMeasurePreserving_stageStep eps_pos scale features base rows target regular)
    generic

/-- **After any number of steps the rows of all questions are different and not zero**, for almost
every start, if the units of the stage are independent over the questions. -/
theorem ae_run_rowAfterStage [Nonempty channel] (eps_pos : 0 < eps) (scale_ne : scale ≠ 0)
    (independent : LinearIndependent ℝ features) (base : question → channel → ℝ)
    (rows : category → channel → ℝ) (target : question → category) (regular : rate * decay ≠ 1) :
    ∀ᵐ start : EuclideanSpace ℝ (unit × channel), ∀ step,
      let trained := stageRun eps scale decay rate features base rows target start step
      Function.Injective (rowAfterStage eps scale features base trained) ∧
        ∀ item, rowAfterStage eps scale features base trained item ≠ 0 :=
  ae_stageRun eps_pos base rows target regular
    (ae_rowAfterStage eps_pos scale_ne independent base)

/-- **Units drawn after the training tell the questions apart**: for almost every start and almost
every matrix `Up` with a unit for each question, after any number of steps. -/
theorem ae_run_ae_linearIndependent_units [Nonempty channel] {output : Type*} [Fintype output]
    (units : Fintype.card question ≤ Fintype.card output) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) (eps_pos : 0 < eps) (scale_ne : scale ≠ 0)
    (independent : LinearIndependent ℝ features) (base : question → channel → ℝ)
    (rows : category → channel → ℝ) (target : question → category) (regular : rate * decay ≠ 1) :
    ∀ᵐ start : EuclideanSpace ℝ (unit × channel), ∀ᵐ up : channel × output → ℝ, ∀ step,
      LinearIndependent ℝ fun item place => boundedSilu activationBound
        (dense (fun input place => up (input, place)) (rowAfterStage eps scale features base
          (stageRun eps scale decay rate features base rows target start step) item) place) :=
  (ae_run_rowAfterStage eps_pos scale_ne independent base rows target regular).mono
    fun _ good => ae_all_iff.2 fun step =>
      ae_linearIndependent_units units bound_pos (good step).1 (good step).2

/-- **The training of a stage keeps the units of the other blocks independent.** The matrices
`up reader` are fixed before the training, and their units are independent over the questions on the
rows before the stage. Then for almost every start they are independent on the rows after the stage,
for all readers and after any number of steps. -/
theorem ae_run_independent [Nonempty channel] {reader output : Type*} [Countable reader]
    (eps_pos : 0 < eps) (activationBound : ℝ) {up : reader → channel → output → ℝ}
    {base : question → channel → ℝ} (independent : ∀ block, LinearIndependent ℝ
      fun item place => boundedSilu activationBound (dense (up block) (base item) place))
    (rows : category → channel → ℝ) (target : question → category) (regular : rate * decay ≠ 1) :
    ∀ᵐ start : EuclideanSpace ℝ (unit × channel), ∀ step block, LinearIndependent ℝ
      fun item place => boundedSilu activationBound
        (dense (up block) (rowAfterStage eps scale features base
          (stageRun eps scale decay rate features base rows target start step) item) place) :=
  ae_stageRun eps_pos base rows target regular
    (ae_independent_afterStage eps_pos activationBound independent)

/-- **A start from independent Gaussians is absolutely continuous**, for every positive variance of
each entry and any means. -/
theorem gaussianStart_absolutelyContinuous {coordinate : Type*} [Fintype coordinate]
    (mean : coordinate → ℝ) {variance : coordinate → NNReal}
    (variance_pos : ∀ index, 0 < variance index) :
    (Measure.pi fun index => gaussianReal (mean index) (variance index)).map (WithLp.toLp 2) ≪
      (volume : Measure (EuclideanSpace ℝ coordinate)) := by
  set order := (Fintype.equivFin coordinate).symm
  have ordered := Transformer.Modes.absolutelyContinuous_pi_real (Fintype.card coordinate)
    (fun index => gaussianReal (mean (order index)) (variance (order index))) (fun _ => volume)
    fun index => gaussianReal_absolutelyContinuous _ (variance_pos _).ne'
  have moved := ordered.map
    (MeasurableEquiv.piCongrLeft (fun _ : coordinate => ℝ) order).measurable
  rw [(measurePreserving_piCongrLeft (fun index : coordinate =>
      gaussianReal (mean index) (variance index)) order).map_eq,
    (measurePreserving_piCongrLeft (fun _ : coordinate => (volume : Measure ℝ)) order).map_eq]
    at moved
  have lifted := moved.map (MeasurableEquiv.toLp 2 (coordinate → ℝ)).measurable
  rw [← volume_pi] at lifted
  exact lifted.trans (MeasurePreserving.symm _
    (EuclideanSpace.volume_preserving_symm_measurableEquiv_toLp
      coordinate)).map_eq.le.absolutelyContinuous

/-! The witnesses: two questions with the unit vectors as features and the same old row, two
channels and two units, the rate `0.001` and the decay `0.01`. -/

private theorem unit_features_independent :
    LinearIndependent ℝ fun first : Fin 2 => (Pi.single first 1 : Fin 2 → ℝ) :=
  Pi.linearIndependent_single_one (Fin 2) ℝ

private theorem small_rate : (1 / 1000 : ℝ) * (1 / 100) ≠ 1 := by norm_num

example := ae_stageRun (channel := Fin 2) (features := fun first : Fin 2 => (Pi.single first 1 :
    Fin 2 → ℝ)) (eps := 1) (scale := 1) one_pos (fun _ _ => 5) (fun (_ : Fin 1) _ => 1)
  (fun _ => 0) small_rate (Measure.ae_ne volume 0)

example := ae_run_rowAfterStage (channel := Fin 2) (eps := 1) (scale := 1) one_pos one_ne_zero
  unit_features_independent (fun _ _ => 5) (fun (_ : Fin 1) _ => 1) (fun _ => 0) small_rate

example := ae_run_ae_linearIndependent_units (channel := Fin 2) (output := Fin 2) (eps := 1)
  (scale := 1) le_rfl (activationBound := 6) (by norm_num) one_pos one_ne_zero
  unit_features_independent (fun _ _ => 5) (fun (_ : Fin 1) _ => 1) (fun _ => 0) small_rate

private theorem witness_units : ∃ up : Fin 2 → Fin 2 → ℝ, LinearIndependent ℝ
    fun first output => boundedSilu 6 (dense up (Pi.single first 1 : Fin 2 → ℝ) output) :=
  exists_units le_rfl (by norm_num) unit_features_independent.injective fun first => by simp

example := ae_run_independent (reader := Unit) (scale := 1) (eps := 1)
  (features := fun first : Fin 2 => (Pi.single first 1 : Fin 2 → ℝ)) one_pos 6
  (up := fun _ => witness_units.choose) (fun _ => witness_units.choose_spec)
  (fun (_ : Fin 1) _ => 1) (fun _ => 0) small_rate

example := gaussianStart_absolutelyContinuous (0 : Fin 2 → ℝ) (variance := 1) fun _ => one_pos

end Transformer.CapriMilli.Wide
