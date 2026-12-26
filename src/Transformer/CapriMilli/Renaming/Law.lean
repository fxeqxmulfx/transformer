module

public import Transformer.CapriMilli.Renaming.Run
public import Transformer.CapriMilli.Wide.TrainingLaw

/-!
# Capri-Milli v3: the law of a training run under new names

Source: `initial` of `experiments/capri_milli_v2/capri_milli_v2.cu`, which
`experiments/capri_milli_v3` shares, and `initial` of `experiments/capri_milli_mixed/src/data.rs`:
all numbers of the table are independent centered Gaussians of one variance. The theorems are not in
the source.

So the start has the same law as the start with its rows renamed (`measurePreserving_renamed`).
With `lessonRun_renamed` this gives the law of the whole training. Let the batches depend on a draw
from a finite set, the shuffle of the triples for example, that is even and independent of the
start (`evenChance`). If every draw of a first training is matched, one to one, with a draw of a
second whose batches are the first's under new names, then the weights of the second run after all
updates have the law of the weights of the first with their rows renamed
(`chance_weightPath_renamed`).

The weights after an update depend continuously on the start for `ε > 0` and an analytic activation
(`continuous_weightPath`), so an event that is measurable in the weights is measurable in the start.
For an event that is not, the chance below is the outer measure, and the theorems still hold.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory
open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Token)
open Grokking.FlatSpectrum.DivisionSum (answer)
open Grokking.Protocol (Hyper)
open Grokking.Protocol.AdamConvergence (contDiff_gradient_of_analytic coordinateDecay initialLaw
  isProbabilityMeasure_initialLaw scheduledAdamRun undecayedStart)
open Landscape.Neural (analyticAt_meanCrossEntropy analyticAt_parameter analyticAt_silu silu)
open Wide (programVariance)

variable {shape : Shape} {length : ℕ} {position : Type*} [Fintype position]

/-- **The law of the program's start**: independent centered Gaussians for the table and the
matrices, gains `1`, offsets `0`. -/
noncomputable def programStart (shape : Shape) : Measure (Weights shape) :=
  initialLaw decays (programVariance shape) (undecayedStart shape)

instance (shape : Shape) : IsProbabilityMeasure (programStart shape) :=
  isProbabilityMeasure_initialLaw decays (programVariance shape) (undecayedStart shape)

/-- The renaming of a checkpoint as a measurable bijection. -/
def renamedEquiv (names : Equiv.Perm (Token shape.toShape)) : Weights shape ≃ᵐ Weights shape :=
  MeasurableEquiv.piCongrLeft (fun _ => ℝ) (placeOrder names)

theorem renamedEquiv_apply (names : Equiv.Perm (Token shape.toShape)) (weights : Weights shape) :
    renamedEquiv names weights = renamed names weights := by
  funext place
  obtain ⟨other, rfl⟩ := (placeOrder names).surjective place
  rw [renamed, Function.comp_apply, Equiv.symm_apply_apply]
  exact MeasurableEquiv.piCongrLeft_apply_apply (β := fun _ => ℝ) (placeOrder names) weights other

/-- **The start and the start with its rows renamed have one law**, for every permutation of the
tokens. The rows are independent and all have the same law. -/
theorem measurePreserving_renamed (names : Equiv.Perm (Token shape.toShape)) :
    MeasurePreserving (renamedEquiv names) (programStart shape) (programStart shape) := by
  have each (place : Coordinate shape) : SigmaFinite (if decays place then
      gaussianReal 0 (programVariance shape place) else
        Measure.dirac (undecayedStart shape place)) := by
    split_ifs <;> infer_instance
  have same : (fun place => if decays (placeOrder names place) then
      gaussianReal 0 (programVariance shape (placeOrder names place)) else
        Measure.dirac (undecayedStart shape (placeOrder names place))) = fun place =>
      if decays place then gaussianReal 0 (programVariance shape place) else
        Measure.dirac (undecayedStart shape place) := by
    funext place
    cases place <;> rfl
  have moved := measurePreserving_piCongrLeft (fun place : Coordinate shape => if decays place then
    gaussianReal 0 (programVariance shape place) else
      Measure.dirac (undecayedStart shape place)) (placeOrder names)
  rwa [same] at moved

/-- The chance of an event about a start and a draw: the start has the law `law`, and the draw is
one of finitely many, each as likely, whatever the start. -/
noncomputable def evenChance {start draws : Type*} [MeasurableSpace start] [Fintype draws]
    (law : Measure start) (event : draws → start → Prop) : ENNReal :=
  (∑ draw, law {point | event draw point}) / Fintype.card draws

theorem evenChance_congr {start draws : Type*} [MeasurableSpace start] [Fintype draws]
    (law : Measure start) {first second : draws → start → Prop}
    (same : ∀ draw point, first draw point ↔ second draw point) :
    evenChance law first = evenChance law second :=
  congrArg (evenChance law) (funext fun draw => funext fun point => propext (same draw point))

/-- A chance does not change when the draws are matched one to one and the start is moved by a map
that keeps its law. -/
theorem evenChance_moved {start draws others : Type*} [MeasurableSpace start] [Fintype draws]
    [Fintype others] {law : Measure start} {move : start ≃ᵐ start}
    (keeps : MeasurePreserving move law law) (turn : draws ≃ others)
    (event : others → start → Prop) :
    evenChance law event = evenChance law fun draw point => event (turn draw) (move point) := by
  unfold evenChance
  rw [← Equiv.sum_comp turn, Fintype.card_congr turn]
  exact congrArg (· / _) (Finset.sum_congr rfl fun draw _ =>
    (keeps.measure_preimage_equiv {point | event (turn draw) point}).symm)

/-- The weights after each update of a training. -/
noncomputable def weightPath (activation : ℝ → ℝ) (rates : ℕ → ℝ) (hyper : Hyper)
    (batches : ℕ → position → Lesson shape length) (start : Weights shape) (step : ℕ) :
    Weights shape :=
  (lessonRun activation rates hyper batches start step).params

/-- **The law of training under new names.** Take two trainings from the program's start, with the
same activation, rates and constants, whose batches come from an even draw. If the draws can be
matched one to one so that the batches of the second are those of the first with every token under
its new name, then the weights of the second training have the law of the renamed weights of the
first: every event about the draw and the weights after all updates has the same chance. -/
theorem chance_weightPath_renamed {draws others : Type*} [Fintype draws] [Fintype others]
    (names : Equiv.Perm (Token shape.toShape)) (turn : draws ≃ others)
    {first : draws → ℕ → position → Lesson shape length}
    {second : others → ℕ → position → Lesson shape length}
    (moved : ∀ draw step place, second (turn draw) step place =
      (first draw step place).renamed names)
    (activation : ℝ → ℝ) (rates : ℕ → ℝ) (hyper : Hyper)
    (event : others → (ℕ → Weights shape) → Prop) :
    evenChance (programStart shape) (fun draw start =>
        event draw (weightPath activation rates hyper (second draw) start)) =
      evenChance (programStart shape) fun draw start => event (turn draw) fun step =>
        renamed names (weightPath activation rates hyper (first draw) start step) := by
  rw [evenChance_moved (measurePreserving_renamed names) turn]
  refine evenChance_congr _ fun draw start => ?_
  have same : second (turn draw) = fun step place => (first draw step place).renamed names :=
    funext fun step => funext fun place => moved draw step place
  rw [renamedEquiv_apply, same]
  exact iff_of_eq (congrArg (event (turn draw)) (funext fun step =>
    params_lessonRun_renamed names activation rates hyper (first draw) start step))

/-- The gradient that an update sees is continuous in the weights, for an analytic activation. -/
theorem continuous_batchField {activation : ℝ → ℝ}
    (smooth : ∀ value, AnalyticAt ℝ activation value) (batch : position → Lesson shape length) :
    Continuous (batchField activation batch) := by
  have analytic (point : EuclideanSpace ℝ (Coordinate shape)) :
      AnalyticAt ℝ (batchLoss activation batch) point :=
    analyticAt_meanCrossEntropy Finset.univ (fun place _ => analyticAt_logitsWith smooth
      (analyticAt_parameter · point) (batch place).tokens (Fin.last length)) _
  have slopes : Continuous fun weights : Weights shape =>
      gradient (batchLoss activation batch) (WithLp.toLp 2 weights) :=
    (contDiff_gradient_of_analytic analytic).continuous.comp (PiLp.continuous_toLp 2 _)
  exact continuous_pi fun place => (((locallyLipschitz_offsetDamping analytic place).continuous.comp
    (PiLp.continuous_toLp 2 _)).mul ((PiLp.continuous_apply 2 (fun _ => ℝ) place).comp slopes))

/-- **The weights after each update are a continuous function of the start.** -/
theorem continuous_weightPath {activation : ℝ → ℝ}
    (smooth : ∀ value, AnalyticAt ℝ activation value) (rates : ℕ → ℝ) {hyper : Hyper}
    (eps_pos : 0 < hyper.eps) (batches : ℕ → position → Lesson shape length) (step : ℕ) :
    Continuous fun start => weightPath activation rates hyper batches start step := by
  suffices all : (Continuous fun start =>
      (lessonRun activation rates hyper batches start step).params) ∧
      (Continuous fun start => (lessonRun activation rates hyper batches start step).first) ∧
      Continuous fun start => (lessonRun activation rates hyper batches start step).second from
    all.1
  induction step with
  | zero => exact ⟨continuous_id, continuous_const, continuous_const⟩
  | succ step previous =>
    obtain ⟨params, first, second⟩ := previous
    have slope := (continuous_batchField smooth (batches (step + 1))).comp params
    have next (place : Coordinate shape) := ((continuous_apply place).comp first).const_mul
      hyper.beta1 |>.add (((continuous_apply place).comp slope).const_mul (1 - hyper.beta1))
    have square (place : Coordinate shape) := ((continuous_apply place).comp second).const_mul
      hyper.beta2 |>.add ((((continuous_apply place).comp slope).pow 2).const_mul (1 - hyper.beta2))
    exact ⟨continuous_pi fun place => ((continuous_apply place).comp params).sub
      ((((((continuous_apply place).comp params).const_mul _).add
        (((next place).div_const _).div ((Real.continuous_sqrt.comp
          ((square place).div_const _)).add_const _) fun start =>
            (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) eps_pos).ne'))).const_mul _),
      continuous_pi next, continuous_pi square⟩

/-! The witnesses: the trained shape with SiLU, trained on the one triple `(0, 1, 5)`, and the same
with the names `0` and `1` exchanged. -/

example := continuous_batchField (shape := trainedShape) analyticAt_silu fun _ : Fin 1 =>
  questionLesson (shape := trainedShape) answer ((0, 1), 5)

example (step : ℕ) := continuous_weightPath (shape := trainedShape) analyticAt_silu
  (fun _ => 1 / 100) (hyper := trainedHyper (1 / 100)) (by norm_num [trainedHyper])
  (fun _ (_ : Fin 1) => questionLesson (shape := trainedShape) answer ((0, 1), 5)) step

example (event : Unit → (ℕ → Weights trainedShape) → Prop) :=
  let names := Equiv.swap (0 : Token trainedShape.toShape) 1
  let lesson := questionLesson (shape := trainedShape) answer ((0, 1), 5)
  chance_weightPath_renamed names (Equiv.refl Unit) (first := fun _ _ (_ : Fin 1) => lesson)
    (second := fun _ _ _ => lesson.renamed names) (fun _ _ _ => rfl) silu (fun _ => 1 / 100)
    (trainedHyper (1 / 100)) event

example (event : Bool → Weights trainedShape → Prop) := evenChance_moved
  (measurePreserving_renamed (shape := trainedShape) (Equiv.swap 0 1)) (Equiv.swap true false) event

end Transformer.CapriMilli.Renaming
