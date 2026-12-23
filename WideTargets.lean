import Mathlib.Analysis.Calculus.Gradient.Basic
import Transformer.CapriMilli.V3.ExistsStarts

open Filter Topology MeasureTheory
open Transformer.CapriMilli.V3
open Transformer.Landscape.Neural (crossEntropy dense meanCrossEntropy meanSquare rmsNorm)
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw undecayedStart)

namespace WideTargets

/-- **T9a.** With a feed-forward unit for each question, almost every start of the program's
initialization tells all questions apart: the units of the first block, at the position of `c`,
are linearly independent over the questions. -/
theorem target_features {shape : Shape} (units : Fintype.card Question ≤ shape.projectedWidth)
    {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) :
    ∀ᵐ weights ∂initialLaw decays variance (undecayedStart (divisionShape shape)),
      ∀ block, LinearIndependent ℝ fun (question : Question)
          (unit : Transformer.Capri.Inner (divisionShape shape).toShape) =>
        boundedSilu activationBound (dense (fun input output => weights (.up block input output))
          (afterAttention weights block
            (fun position => tableRow weights (questionTokens question position)) 2) unit) := by
  sorry

section LastWrite

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category]

/-- The normalized write of one matrix `down` on fixed features. -/
noncomputable def written (eps : ℝ) (features : question → unit → ℝ)
    (down : EuclideanSpace ℝ (unit × channel)) (item : question) : channel → ℝ :=
  rmsNorm eps (dense (fun input output => down (input, output)) (features item))

/-- The scores of the classes once `write` is added to the row of a question. -/
def scoresAfter (scale : ℝ) (rows : category → channel → ℝ) (base write : channel → ℝ)
    (answer : category) : ℝ :=
  ∑ index, (base index + scale * write index) * rows answer index

/-- The mean cross-entropy of a stage with weight decay on the matrix that is trained. -/
noncomputable def stageLoss (eps scale decay : ℝ) (features : question → unit → ℝ)
    (base : question → channel → ℝ) (rows : category → channel → ℝ) (target : question → category)
    (down : EuclideanSpace ℝ (unit × channel)) : ℝ :=
  meanCrossEntropy Finset.univ
    (fun item => scoresAfter scale rows (base item) (written eps features down item)) target +
    decay / 2 * ‖down‖ ^ 2

/-- **T9b, one stage has no bad place to rest.** Fixed features that are independent over the
questions, a normalized write, and more channels than classes. For small weight decay and rate,
gradient descent on the matrix of the write converges from almost every start, and from some step on
every question has nearly the least loss that any write of mean square at most `1` can give it. -/
theorem target_stage {features : question → unit → ℝ} (independent : LinearIndependent ℝ features)
    (room : Fintype.card category < Fintype.card channel) (base : question → channel → ℝ)
    (rows : category → channel → ℝ) (target : question → category) {eps scale : ℝ}
    (eps_pos : 0 < eps) (scale_pos : 0 < scale) {tolerance : ℝ} (tolerance_pos : 0 < tolerance) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ level : ℝ,
      ∃ rateBound > (0 : ℝ), ∀ rate : ℝ, 0 < rate → rate < rateBound →
        ∀ᵐ start : EuclideanSpace ℝ (unit × channel),
          stageLoss eps scale decay features base rows target start ≤ level →
          let run : ℕ → EuclideanSpace ℝ (unit × channel) := fun step =>
            (fun down => down -
              rate • gradient (stageLoss eps scale decay features base rows target) down)^[step] start
          (∃ limit, Tendsto run atTop (𝓝 limit)) ∧
          ∀ᶠ step in atTop, ∀ item, ∀ write : channel → ℝ, meanSquare write ≤ 1 →
            crossEntropy (scoresAfter scale rows (base item) (written eps features (run step) item))
                (target item) ≤
              crossEntropy (scoresAfter scale rows (base item) write) (target item) + tolerance := by
  sorry

/-- **T9c, enough stages give the right answer.** If the row of the right class stands out from the
others by `gap`, then for every large number of blocks, writes of scale `1 / √(2 blocks)` that are
each nearly the best at their stage end with a loss below `log 2`, so with the right answer. -/
theorem target_stages_suffice (channels : 0 < Fintype.card channel) {gap : ℝ} (gap_pos : 0 < gap) :
    ∃ blockBound : ℕ, ∀ blocks ≥ blockBound, ∃ tolerance > 0,
      ∀ (rows : category → channel → ℝ) (target : category) (base : ℕ → channel → ℝ)
        (writes : ℕ → channel → ℝ),
      (∀ answer, meanSquare (rows answer) ≤ 1) →
      (∀ answer ≠ target, gap ≤ ∑ index, rows target index * (rows target index - rows answer index)) →
      meanSquare (base 0) ≤ 4 → (∀ stage, meanSquare (writes stage) ≤ 1) →
      (∀ stage index, base (stage + 1) index =
        base stage index + 1 / √(2 * blocks) * writes stage index) →
      (∀ stage < blocks, ∀ write : channel → ℝ, meanSquare write ≤ 1 →
        crossEntropy (scoresAfter (1 / √(2 * blocks)) rows (base stage) (writes stage)) target ≤
          crossEntropy (scoresAfter (1 / √(2 * blocks)) rows (base stage) write) target + tolerance) →
      crossEntropy (fun answer => ∑ index, base blocks index * rows answer index) target <
        Real.log 2 := by
  sorry

end LastWrite

end WideTargets
