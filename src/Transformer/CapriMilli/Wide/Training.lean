module

public import Transformer.CapriMilli.V3.StaysRight
public import Transformer.CapriMilli.Wide.FeaturesNetwork

/-!
# A much wider Capri-Milli: the training block by block

Target T9, the training itself, in the network of `experiments/capri_milli_v3/capri_milli_v3.cu`,
`struct Reference`, as `V3.Defs` states it, on all questions `q = (a / b + c) mod 97`. The blocks
are trained one after another. In the stage of a block

* only its matrix `Down` changes (`withDown`). It gets a fresh random start;
* the loss is that of the whole network: the mean cross-entropy of its logits over all `903264`
  questions, plus `decay / 2` times the square of the norm of this `Down` (`networkStageLoss`);
* a step is plain gradient descent on this loss (`trainedDown`). The training stops at some step and
  this `Down` is frozen.

`StagesAnswer` says that this training ends with a network that answers every question right. It is
a recursion over the blocks, and the order of its quantifiers is the order of the choices:

1. `rateBound` is fixed for all stages, before anything is drawn;
2. at each stage a bound of the weight decay is known, which may depend on all numbers that the
   network has now. Then come any smaller weight decay and any rate below `rateBound`, which
   may differ from stage to stage;
3. then the start of `Down` is drawn. "Almost every" is about this one draw, with everything before
   it fixed;
4. then any late enough step is chosen for the stop, and the next stage begins.

The statement is nested. It is not a statement about the product law of the starts of all stages,
because nothing here says that the choices of 2 and 4 can be made measurably; `MainOneDraw.lean`
makes them before the draw and has one probability for all starts. It is not empty: from
laws that are not zero it gives a network that differs from the first one only in the matrices
`Down` and answers every question right (`StagesAnswer.exists_weights`).

Before its stage a block after the first changes nothing, since its `Out` and `Down` are zero
(`visit_of_still`). The first block keeps its random `Out` and adds its attention write.

This training is chosen by hand and is not that of the program, which trains all numbers at once by
AdamW on random minibatches of a part of the questions; the full list is in `Defs.lean`.
-/

@[expose] public section

open Filter MeasureTheory Topology
open Transformer.Capri (Channel Inner Layer Row)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Landscape.Neural (dense rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- **A block with `Out` and `Down` zero is the identity**, on any rows of any window. -/
theorem visit_of_still {length : ℕ} (activationBound : ℝ) {weights : Weights shape}
    {block : Layer shape.toShape} (silent : ∀ input output, weights (.out block input output) = 0)
    (still : ∀ input output, weights (.down block input output) = 0)
    (rows : Fin length → Row shape.toShape ℝ) :
    visit activationBound weights block rows = rows := by
  funext position channel
  simp [visit, afterAttention_of_silent silent, addScaled, feedForwardWrite, still, dense, rmsNorm]

/-- The matrices `Down` of one block of the network. -/
abbrev DownMatrix (shape : Shape) : Type :=
  EuclideanSpace ℝ (Inner (divisionShape shape).toShape × Channel (divisionShape shape).toShape)

/-- **The loss of a stage**, as a function of `Down` of its block: the mean cross-entropy of the
whole network over all questions, plus the weight decay on this matrix. -/
noncomputable def networkStageLoss (activationBound decay : ℝ)
    (weights : Weights (divisionShape shape)) (block : Layer (divisionShape shape).toShape)
    (down : DownMatrix shape) : ℝ :=
  meanLoss activationBound Finset.univ (WithLp.toLp 2 (withDown weights block down)) +
    decay / 2 * ‖down‖ ^ 2

/-- The matrix `Down` of a block after `step` steps of gradient descent from `start`. -/
noncomputable def trainedDown (activationBound decay rate : ℝ)
    (weights : Weights (divisionShape shape)) (block : Layer (divisionShape shape).toShape)
    (start : DownMatrix shape) (step : ℕ) : DownMatrix shape :=
  (fun down => down -
    rate • gradient (networkStageLoss activationBound decay weights block) down)^[step] start

/-- **The training of the listed blocks, one after another, ends with a network that answers every
question right.** For the first block of the list: for some bound of the weight decay, for all
smaller weight decays and all rates below `rateBound`, for almost every start of its `Down` under
the law `downLaw block`, gradient descent converges, and at every late enough stop the network with
the trained `Down` has the same property for the rest of the list. For the empty list the network
as it is answers all questions right. -/
def StagesAnswer (activationBound rateBound : ℝ)
    (downLaw : Layer (divisionShape shape).toShape → Measure (DownMatrix shape)) :
    List (Layer (divisionShape shape).toShape) → Weights (divisionShape shape) → Prop
  | [], weights => ∀ question, LargestLogit activationBound weights question
  | block :: later, weights =>
    ∃ decayBound > (0 : ℝ), ∀ decay, 0 < decay → decay < decayBound →
      ∀ rate, 0 < rate → rate < rateBound → ∀ᵐ start ∂downLaw block,
        (∃ limit, Tendsto (trainedDown activationBound decay rate weights block start) atTop
          (𝓝 limit)) ∧
        ∀ᶠ stop in atTop, StagesAnswer activationBound rateBound downLaw later
          (withDown weights block (trainedDown activationBound decay rate weights block start stop))

/-- **The statement about the stages is not empty.** If no start of a `Down` has the law zero, some
weights that differ from the given ones only in the matrices `Down` of the listed blocks answer
every question right. -/
theorem StagesAnswer.exists_weights {activationBound rateBound : ℝ} (rateBound_pos : 0 < rateBound)
    {downLaw : Layer (divisionShape shape).toShape → Measure (DownMatrix shape)}
    (drawn : ∀ block, downLaw block ≠ 0) {blocks : List (Layer (divisionShape shape).toShape)}
    {weights : Weights (divisionShape shape)}
    (answers : StagesAnswer activationBound rateBound downLaw blocks weights) :
    ∃ trained : Weights (divisionShape shape),
      (∀ coordinate, (∀ block ∈ blocks, ∀ input output, coordinate ≠ .down block input output) →
        trained coordinate = weights coordinate) ∧
      ∀ question, LargestLogit activationBound trained question := by
  induction blocks generalizing weights with
  | nil => exact ⟨weights, fun _ _ => rfl, answers⟩
  | cons block later inductive_step =>
    obtain ⟨decayBound, decayBound_pos, stage⟩ := answers
    have : NeZero (downLaw block) := ⟨drawn block⟩
    obtain ⟨start, -, stops⟩ := (stage _ (half_pos decayBound_pos) (half_lt_self decayBound_pos) _
      (half_pos rateBound_pos) (half_lt_self rateBound_pos)).exists
    obtain ⟨stop, rest⟩ := stops.exists
    obtain ⟨trained, same, right⟩ := inductive_step rest
    refine ⟨trained, fun coordinate other => (same coordinate fun place member =>
      other place (List.mem_cons_of_mem _ member)).trans ?_, right⟩
    cases coordinate with
    | down place input output =>
      have different : place ≠ block := fun equal =>
        other block List.mem_cons_self input output (by rw [equal])
      simp only [withDown, ite_eq_right different]
    | _ => rfl

/-! The witnesses: the zero weights of the recorded shape. The second statement has an example with
all hypotheses at the end of `Main.lean`. -/

example (rows : Fin 3 → Row trainedShape.toShape ℝ) := visit_of_still 6
  (weights := (0 : Weights trainedShape)) (block := 1) (fun _ _ => rfl) (fun _ _ => rfl) rows

end Transformer.CapriMilli.Wide
