module

public import Transformer.CapriMilli.Wide.FeaturesRows
public import Transformer.CapriMilli.Wide.FeaturesUnits

/-!
# Almost every start of a wide network tells all questions apart

Target T9a. Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and
`train_division`; `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, for the law of the
start: independent centered Gaussians for the table and the matrices, offsets `0`, gains `1`.

If the feed-forward layer has at least one unit for each of the `903264` questions `(a, b, c)`, then
for almost every start the units of a block that reads the rows of the table, at the position of
`c`, are linearly independent over the questions (`ae_linearIndependent_features`). So a matrix
`Down` can give every question any vector before the normalization of the write. The units of every
other block are independent on the same rows (`ae_linearIndependent_units_reader`), which is the
state before the first stage of a training block by block. The recorded network has `128` units and
is far from this width.

The rows that the units read are different and not zero (`ae_attendedRow`), so some matrix `Up`
makes the units independent (`exists_units`). It is put into weights that have such rows, which do
not depend on `Up`, and a minor of the features is an analytic function of all weights
(`exists_analytic_minor`), so it is not zero for almost every start.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

open Filter MeasureTheory
open Transformer.Capri (Inner Layer)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)
open Transformer.Landscape.Neural (analyticAt_dense dense)

variable {shape : Shape}

/-- The weights with the matrix `Up` of every block replaced by one matrix. -/
def withUp (weights : Weights shape)
    (up : Capri.Channel shape.toShape → Inner shape.toShape → ℝ) : Weights shape
  | .up _ input output => up input output
  | other => weights other

/-- The rows after the attention do not depend on `Up`. -/
theorem attendedRow_withUp (weights : Weights (divisionShape shape))
    (up : Capri.Channel (divisionShape shape).toShape → Inner (divisionShape shape).toShape → ℝ)
    (block : Layer (divisionShape shape).toShape) :
    attendedRow (withUp weights up) block = attendedRow weights block := rfl

/-- For almost every start the undecayed coordinates have their fixed values. -/
theorem ae_agrees {coordinate : Type*} [Fintype coordinate] (decays : coordinate → Bool)
    (variance : coordinate → NNReal) (fixed : coordinate → ℝ) :
    ∀ᵐ start ∂initialLaw decays variance fixed, ∀ index, ¬ decays index →
      start index = fixed index := by
  have finite (index : coordinate) : IsProbabilityMeasure (if decays index then
      ProbabilityTheory.gaussianReal 0 (variance index) else Measure.dirac (fixed index)) := by
    split_ifs <;> infer_instance
  refine ae_all_iff.2 fun index => ?_
  by_cases decayed : decays index
  · exact .of_forall fun _ undecayed => absurd decayed undecayed
  · have single := (measurePreserving_eval (fun index => if decays index then
      ProbabilityTheory.gaussianReal 0 (variance index) else Measure.dirac (fixed index))
        index).quasiMeasurePreserving.ae (p := fun number => number = fixed index) (by
          simp [decayed, ae_dirac_eq])
    exact single.mono fun _ same _ => same

/-- **Almost every start tells all questions apart, for the units of every block.** With a
feed-forward unit for each question, for almost every start of the program's initialization the
units of every block `reader`, on the rows that the attention of any block makes of the table, are
linearly independent over the questions. In a training block by block this is the state before the
first stage: the units of all later blocks are independent on the rows after the first attention,
and `ae_run_independent` keeps it from stage to stage. -/
theorem ae_linearIndependent_units_reader
    (units : Fintype.card Question ≤ shape.projectedWidth)
    {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) :
    ∀ᵐ weights ∂initialLaw decays variance (undecayedStart (divisionShape shape)),
      ∀ block reader, LinearIndependent ℝ fun (question : Question)
          (unit : Inner (divisionShape shape).toShape) =>
        boundedSilu activationBound (dense (fun input output => weights (.up reader input output))
          (attendedRow weights block question) unit) := by
  have wide : Fintype.card Question ≤
      Fintype.card (Inner (divisionShape shape).toShape) := by
    rw [Fintype.card_fin]
    exact units
  have probability := isProbabilityMeasure_initialLaw decays variance
    (undecayedStart (divisionShape shape))
  obtain ⟨start, rows, agrees⟩ := ((ae_attendedRow variance_pos).and (ae_agrees _ _ _)).exists
  refine ae_all_iff.2 fun block => ae_all_iff.2 fun reader => ?_
  obtain ⟨up, independent⟩ := exists_units wide bound_pos (rows block).1 (rows block).2
  obtain ⟨value, analytic, nonzero, implies⟩ := exists_analytic_minor
    (parameter := Weights (divisionShape shape)) (witness := withUp start up)
    (features := fun weights question unit => boundedSilu activationBound
      (dense (fun input output => weights (.up reader input output))
        (attendedRow weights block question) unit))
    (fun question unit point => analyticAt_boundedSilu activationBound (analyticAt_dense
      (A := fun (weights : Weights (divisionShape shape)) input output =>
        weights (.up reader input output))
      (fun input output => (ContinuousLinearMap.proj (R := ℝ)
        (φ := fun _ : Coordinate (divisionShape shape) => ℝ) (.up reader input output)).analyticAt
          point) (fun channel => analyticAt_attendedRow block question channel point) unit))
    independent
  refine (initialLaw_ae_ne_zero variance_pos (witness := withUp start up)
    (fun coordinate undecayed => ?_) analytic nonzero).mono implies
  cases coordinate <;> first
    | exact agrees _ undecayed
    | exact absurd rfl undecayed

/-- **T9a, almost every start tells all questions apart.** With a feed-forward unit for each
question, for almost every start of the program's initialization the units of a block that reads
the rows of the table, at the position of `c`, are linearly independent over the questions. -/
theorem ae_linearIndependent_features
    (units : Fintype.card Question ≤ shape.projectedWidth)
    {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) :
    ∀ᵐ weights ∂initialLaw decays variance (undecayedStart (divisionShape shape)),
      ∀ block, LinearIndependent ℝ fun (question : Question)
          (unit : Transformer.Capri.Inner (divisionShape shape).toShape) =>
        boundedSilu activationBound (dense (fun input output => weights (.up block input output))
          (afterAttention weights block
            (fun position => tableRow weights (questionTokens question position)) 2) unit) :=
  (ae_linearIndependent_units_reader units bound_pos variance_pos).mono
    fun _ independent block => independent block block

/-! The witness: the recorded shape with one unit for each question in place of `128`. -/

example := ae_linearIndependent_features (shape := ⟨⟨97, 4, 16, 4, 3, some 903264⟩, 1⟩)
  Transformer.Grokking.FlatSpectrum.DivisionSum.card_question.le (activationBound := 6)
  (by norm_num) (variance := 1) fun _ _ => one_pos

example := ae_linearIndependent_units_reader (shape := ⟨⟨97, 4, 16, 4, 3, some 903264⟩, 1⟩)
  Transformer.Grokking.FlatSpectrum.DivisionSum.card_question.le (activationBound := 6)
  (by norm_num) (variance := 1) fun _ _ => one_pos

example := ae_agrees ![true, false] 1 ![0, 3]

end Transformer.CapriMilli.Wide
