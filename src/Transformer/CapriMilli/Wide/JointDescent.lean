module

public import Transformer.CapriMilli.Wide.JointEscape
public import Transformer.CapriMilli.Wide.JointPoint
public import Transformer.CapriMilli.V3.ExistsStarts
public import Transformer.CapriMilli.V3.StaysRight
public import Transformer.Rotate90.Learning.Basic

/-!
# A much wider Capri-Milli, all weights trained together: where gradient descent ends

Gradient descent on all weights of Capri-Milli v3 at once, on the full table and with weight decay
on the table and the matrices (`jointLoss`), at one pass and with more channels than classes. For
every small decay, every level of the loss at the start, every bound and every small rate, a run
from almost every start does one of three things (`joint_training`):

* an offset or a gain passes `bound` at some step;
* the run converges and at the limit every question has nearly the best last write;
* the run converges and at the limit the features of some question are within `gap` of a combination
  of the features of the others.

**This does not prove that joint training succeeds**; `JointRateOne.lean` does, for one law of the
start and a much wider network, by another way. The third case is not excluded, and it does
happen from an open set of starts (`JointTrap.lean`). In the second case nothing is said of
the answers (`JointEnough.lean`). `joint_right_of_reach` says what is enough: for each question a
write of mean square at most `1` after which its loss would be below `log 2` by `tolerance` or more.

"Almost every" is in the sense of volume on all weights, the offsets and gains included; the program
starts these at fixed numbers. The rate bound is not computed and depends on the decay, the level
and the bound.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, in the real arithmetic of
`CapriMilli.V3`. The program uses AdamW and drawn batches; plain gradient descent with decay on the
full table is chosen here.
-/

@[expose] public section

open Filter Topology MeasureTheory
open Transformer.Capri (Row)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Landscape.Neural (crossEntropy meanCrossEntropy_nonneg meanSquare)
open Transformer.Landscape.SaddleAvoidance (gradientStep)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- Every question has the best last write up to `tolerance`: no write of mean square at most `1` in
the place of the last one lowers its loss by `tolerance` or more. -/
def LastNearlyBest (activationBound tolerance : ℝ) (weights : Weights (divisionShape shape)) :
    Prop :=
  ∀ question, ∀ write : Row (divisionShape shape).toShape ℝ, meanSquare write ≤ 1 →
    questionLoss activationBound weights question <
      crossEntropy (scoresAfter (writeScale (divisionShape shape)) (tableRow weights)
        (lastStream activationBound weights question) write) (residueToken (answer question)) +
          tolerance

theorem jointLoss_nonneg (activationBound : ℝ) {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    0 ≤ jointLoss (shape := shape) activationBound decay parameters := by
  refine add_nonneg (meanCrossEntropy_nonneg _ _ _) (mul_nonneg (by positivity)
    (Finset.sum_nonneg fun coordinate _ => ?_))
  split_ifs
  exacts [sq_nonneg _, le_rfl]

/-- The loss of all weights bounds the square of every decayed weight. -/
theorem decay_mul_sq_le_jointLoss (activationBound : ℝ) {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape)))
    (coordinate : Coordinate (divisionShape shape)) (decayed : decays coordinate) :
    decay / 2 * parameters coordinate ^ 2 ≤
      jointLoss (shape := shape) activationBound decay parameters := by
  have term (other : Coordinate (divisionShape shape)) :
      0 ≤ if decays other then parameters other ^ 2 else 0 := by
    split_ifs
    exacts [sq_nonneg _, le_rfl]
  have single := Finset.single_le_sum (fun other _ => term other) (Finset.mem_univ coordinate)
  rw [ite_eq_left decayed] at single
  exact (mul_le_mul_of_nonneg_left single (by positivity)).trans
    (le_add_of_nonneg_left (meanCrossEntropy_nonneg _ _ _))

/-- **Where gradient descent on all weights ends**, from almost every start: an offset or a gain
passes the bound, or the run converges to weights with nearly the best last write for every
question, or to weights at which the features of the last block have no gap. -/
theorem joint_training (one_pass : shape.passes = 1) (room : 97 < (divisionShape shape).width)
    {activationBound gap tolerance : ℝ} (bound_pos : 0 < activationBound) (gap_pos : 0 < gap)
    (tolerance_pos : 0 < tolerance) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ level bound : ℝ,
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
        ∀ᵐ start : EuclideanSpace ℝ (Coordinate (divisionShape shape)),
          jointLoss (shape := shape) activationBound decay start ≤ level →
          let run : ℕ → EuclideanSpace ℝ (Coordinate (divisionShape shape)) := fun step =>
            (gradientStep (jointLoss (shape := shape) activationBound decay) rate)^[step] start
          (∃ step coordinate, ¬ decays coordinate ∧ bound < |run step coordinate|) ∨
          ∃ limit, Tendsto run atTop (𝓝 limit) ∧
            (LastNearlyBest activationBound tolerance (WithLp.ofLp limit) ∨
              ¬ HasGap gap (lastFeatures activationBound (WithLp.ofLp limit))) := by
  obtain ⟨decayBound, decayBound_pos, ends⟩ :=
    joint_nearly_best_or_dependent one_pass room bound_pos gap_pos tolerance_pos
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos below level bound => ?_⟩
  obtain ⟨rateBound, rateBound_pos, runs⟩ := ae_tendsto_or_escapes (decayed := decays)
    (analyticAt_jointLoss (shape := shape) activationBound decay)
    (jointLoss_nonneg activationBound decay_pos.le) (half_pos decay_pos)
    (decay_mul_sq_le_jointLoss activationBound decay_pos.le) level bound
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [runs rate rate_pos rate_lt] with start result low
  exact (result low).imp_right fun ⟨limit, converges, critical, regular⟩ =>
    ⟨limit, converges, ends decay decay_pos below limit critical regular⟩

/-- **What more is needed for right answers.** Weights with nearly the best last write answer a
question if some write of mean square at most `1` would give it a loss at least `tolerance` below
`log 2`. -/
theorem joint_right_of_reach {activationBound tolerance : ℝ}
    {weights : Weights (divisionShape shape)}
    (nearly : LastNearlyBest activationBound tolerance weights) {question : Question}
    {write : Row (divisionShape shape).toShape ℝ} (write_le : meanSquare write ≤ 1)
    (reach : crossEntropy (scoresAfter (writeScale (divisionShape shape)) (tableRow weights)
      (lastStream activationBound weights question) write) (residueToken (answer question)) +
        tolerance ≤ Real.log 2) :
    LargestLogit activationBound weights question := by
  intro token wrong
  by_contra tied
  exact absurd ((nearly question write write_le).trans_le reach) (not_lt.2
    (Rotate90.Learning.log_two_le_crossEntropy _ _ _ wrong.symm (not_lt.1 tied)))

/-! The witnesses, at the trained shape. -/

example := decay_mul_sq_le_jointLoss (shape := trainedShape) 6 (decay := 1) zero_le_one 0
  (.table 0 (0, 0, 0)) rfl

example := joint_training (shape := trainedShape) rfl
  (by rw [divisionShape_trainedShape, width_trainedShape]; norm_num) (activationBound := 6)
  (by norm_num) (gap := 1) one_pos (tolerance := 1) one_pos

/-- The weights of `ExistsTrained.lean`, whose losses are below `1 / 10`, meet the hypotheses of
`joint_right_of_reach` with the write that they make themselves. -/
example (question : Question) : ∃ weights : Weights trainedShape,
    LargestLogit (shape := trainedShape) 6 weights question := by
  have low : 96 * Real.exp (-32) < 1 / 10 := trained_loss_lt.trans (by
    have := Real.log_two_lt_d9
    norm_num at this ⊢
    linarith)
  obtain ⟨weights, -, -, small⟩ := exists_trained_weights_loss (activationBound := 6)
    (by norm_num) low
  refine ⟨weights, joint_right_of_reach (shape := trainedShape) (tolerance := 1 / 2)
    (fun other write _ => (small other).trans_le ?_)
    (write := written Capri.rowEps (lastFeatures (shape := trainedShape) 6 weights)
      (lastDown weights) question) (meanSquare_rmsNorm_lt rowEps_pos _).le ?_⟩
  · have := Landscape.Neural.crossEntropy_nonneg (scoresAfter (writeScale trainedShape)
      (tableRow weights) (lastStream (shape := trainedShape) 6 weights other) write)
        (residueToken (shape := trainedShape) (answer other))
    exact le_trans (by norm_num) (add_le_add_left this (1 / 2))
  · have own := small question
    rw [questionLoss, questionLogits_eq_scoresAfter (shape := trainedShape) rfl] at own
    have := Real.log_two_gt_d9
    refine (add_le_add_left own.le (1 / 2)).trans ?_
    norm_num at this ⊢
    linarith

end Transformer.CapriMilli.Wide
