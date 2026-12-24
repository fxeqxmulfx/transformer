module

public import Transformer.CapriMilli.V3.Division
public import Transformer.CapriMilli.Wide.StageRate

/-!
# A stage of the much wider Capri-Milli inside the network of Capri-Milli v3

Target T9b, the link to the forward pass of `CapriMilli.V3.Defs`, which stays as it is. The write of
the feed-forward network of a block is `written` on the units of the block, with the matrix `Down`
of the block (`feedForwardWrite_eq_written`). The scores of the classes after this write are
`scoresAfter` with the scale of the program and the normalized rows of the table
(`tiedReadout_addScaled`). Both hold by definition. The second is about the last block that writes:
the blocks after it have to leave the stream alone, which they do while their `Out` and `Down` are
`0` (`visit_of_still` in `Training.lean`). With more than one pass the same `Down` writes again in
every pass, so the rows before the block depend on it, and the loss of the stage with fixed rows is
not that of the network. The link to the network (`stageLoss_eq_meanLoss` in `FeaturesReady.lean`)
is for one pass, as in the recorded runs on this task.

The two bounds that `StageRate` asks for hold for all weights. A unit is below the bound of the
activation, `V3.abs_boundedSilu_lt`, and a number of a class row is below the root of the width
(`abs_tableRow_le`). So one rate, chosen before any weight is drawn, makes the stage of every block
converge, whatever the rows that enter the block are (`exists_rate_tendsto_network`).
-/

@[expose] public section

open Filter MeasureTheory Topology
open Transformer.Capri (Channel Inner Layer Row Token rowEps)
open Transformer.CapriMilli.V3 (Shape Weights abs_boundedSilu_lt addScaled boundedSilu
  feedForwardWrite meanSquare_rmsNorm_lt tableRow writeScale)
open Transformer.Landscape.Neural (dense meanSquare tiedReadout)
open Transformer.Landscape.SaddleAvoidance (IsStrictSaddle gradientStep)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape} {question : Type*}

/-- The units of the feed-forward network of a block, for the row of each question before it. -/
noncomputable def blockUnits (activationBound : ℝ) (weights : Weights shape)
    (block : Layer shape.toShape) (before : question → Row shape.toShape ℝ) (item : question) :
    Inner shape.toShape → ℝ := fun unit =>
  boundedSilu activationBound
    (dense (fun input output => weights (.up block input output)) (before item) unit)

/-- The matrix `Down` of a block as a point of the space where its stage trains it. -/
noncomputable def blockDown (weights : Weights shape) (block : Layer shape.toShape) :
    EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape) :=
  WithLp.toLp 2 fun entry => weights (.down block entry.1 entry.2)

/-- **The write of the feed-forward network is the write of the stage.** -/
theorem feedForwardWrite_eq_written (activationBound : ℝ) (weights : Weights shape)
    (block : Layer shape.toShape) (before : question → Row shape.toShape ℝ) (item : question) :
    feedForwardWrite activationBound weights block (before item) =
      written rowEps (blockUnits activationBound weights block before) (blockDown weights block)
        item := rfl

/-- **The readout after a write gives the scores of the stage.** -/
theorem tiedReadout_addScaled (weights : Weights shape) (row write : Row shape.toShape ℝ) :
    tiedReadout (tableRow weights) (addScaled shape row write) =
      scoresAfter (writeScale shape) (tableRow weights) row write := rfl

/-- Each number of a normalized row of the table is at most the root of the width. -/
theorem abs_tableRow_le (weights : Weights shape) (token : Token shape.toShape)
    (index : Channel shape.toShape) :
    |tableRow weights token index| ≤ √(Fintype.card (Channel shape.toShape)) := by
  have : Nonempty (Channel shape.toShape) := ⟨index⟩
  have channels : (0 : ℝ) < Fintype.card (Channel shape.toShape) := by
    exact_mod_cast Fintype.card_pos
  have below : meanSquare (tableRow weights token) < 1 :=
    meanSquare_rmsNorm_lt (by norm_num [rowEps]) _
  rw [meanSquare, div_lt_one channels] at below
  exact Real.abs_le_sqrt ((Finset.single_le_sum
    (f := fun other => tableRow weights token other ^ 2) (fun _ _ => sq_nonneg _)
      (Finset.mem_univ index)).trans below.le)

/-- **One rate for the stages of all blocks and all weights.** Below a rate that depends on the
shape, the number of questions, the bound of the activation and the bound of the weight decay,
gradient descent on `Down` from almost every start converges to a critical point of the loss of the
stage that is no strict saddle. The weights, the rows before the block, the rows to which the write
is added and the targets are free. -/
theorem exists_rate_tendsto_network [Fintype question] (shape : Shape) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) (decayLimit : ℝ) :
    ∃ rateBound > (0 : ℝ), ∀ (weights : Weights shape) (block : Layer shape.toShape)
      (before base : question → Row shape.toShape ℝ) (target : question → Token shape.toShape)
      (decay : ℝ), 0 < decay → decay ≤ decayLimit → ∀ rate, 0 < rate → rate < rateBound →
      let loss := stageLoss rowEps (writeScale shape) decay
        (blockUnits activationBound weights block before) base (tableRow weights) target
      ∀ᵐ start, ∃ limit, gradient loss limit = 0 ∧ ¬IsStrictSaddle loss limit ∧
        Tendsto (fun step => (gradientStep loss rate)^[step] start) atTop (𝓝 limit) := by
  obtain ⟨rateBound, rateBound_pos, converges⟩ := exists_rate_tendsto (question := question)
    (unit := Inner shape.toShape) (channel := Channel shape.toShape)
    (category := Token shape.toShape) (eps := rowEps) (by norm_num [rowEps]) (writeScale shape)
    activationBound √(Fintype.card (Channel shape.toShape)) decayLimit
  exact ⟨rateBound, rateBound_pos, fun weights block before base => converges _ _
    (fun item unit => (abs_boundedSilu_lt bound_pos _).le) (abs_tableRow_le weights) base⟩

/-! The witness: two questions, the shape of the recorded runs, the bound `6` of the activation and
weight decays up to `0.01`, the recorded one. -/

example := exists_rate_tendsto_network (question := Fin 2) CapriMilli.V3.trainedShape
  (activationBound := 6) (by norm_num) 0.01

end Transformer.CapriMilli.Wide
