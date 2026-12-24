module

public import Transformer.CapriMilli.Wide.JointPaceStage
public import Transformer.CapriMilli.Wide.JointPoint
public import Transformer.CapriMilli.Wide.JointRateNear
public import Transformer.CapriMilli.Wide.JointRateSlope
public import Transformer.CapriMilli.V3.ExistsNearby
public import Transformer.CapriMilli.V3.SpreadLoss

/-!
# A much wider Capri-Milli at one learning rate: the slope of the loss of all weights

Capri-Milli v3 with one pass. If the rows of the table are nearly orthogonal, the stream before the
last write pairs little with them (`EvenNetwork`) and the features have a gap, then the gradient of
the loss of all weights is not small, as long as the mean loss is neither very small nor very large
(`norm_gradient_lastStageLoss_ge`). The last matrix alone gives this slope, whatever the paces of
the other weights are (`sq_norm_gradient_lastStageLoss_le`).

The bound is the gap over the root of `eps + c² m ‖Down‖² / C`, for `m` units and `C` channels, up
to a factor without `m`. With a gap of the order `√m` and a matrix of the size `1 / √m` it grows
like `√m`: the wider the layer, the faster the last matrix trains, at the same rate.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`; plain gradient descent on the full table is chosen here.
-/

@[expose] public section

open Transformer.Capri (Channel Inner Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer card_question)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- The rows of the table are nearly orthogonal, and the stream before the last write pairs with
each of them to at most `3 size`. -/
structure EvenNetwork (size activationBound : ℝ) (weights : Weights (divisionShape shape)) :
    Prop where
  rows : EvenRows size (tableRow weights)
  lead : ∀ question row,
    |lastStream activationBound weights question ⬝ᵥ tableRow weights row| ≤ 3 * size

/-- The numbers of the last matrix are no farther apart than those of all weights. -/
theorem norm_lastDown_sub_le (first second : EuclideanSpace ℝ (Coordinate shape)) :
    ‖lastDown (WithLp.ofLp first) - lastDown (WithLp.ofLp second)‖ ≤ ‖first - second‖ := by
  classical
  refine le_of_sq_le_sq ?_ (norm_nonneg _)
  rw [EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq]
  calc _ = ∑ place ∈ Finset.univ.image (lastEntry shape), (first - second) place ^ 2 :=
        (Finset.sum_image fun _ _ _ _ same => lastEntry_injective shape same).symm
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun _ _ _ => sq_nonneg _

/-- The paced squares of the gradient of all weights are at least those of the last matrix in its
stage, if this matrix has the pace `1`. -/
theorem sq_norm_gradient_lastStageLoss_le (one_pass : shape.passes = 1)
    (activationBound decay : ℝ) {pace : Coordinate (divisionShape shape) → ℝ}
    (own : ∀ entry, pace (lastEntry _ entry) = 1) (pace_nonneg : ∀ coordinate, 0 ≤ pace coordinate)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    ‖gradient (lastStageLoss (shape := shape) activationBound decay parameters)
        (lastDown (WithLp.ofLp parameters))‖ ^ 2 ≤
      pacedSquares pace
        (gradient (jointLoss (shape := shape) activationBound decay) parameters) := by
  classical
  rw [EuclideanSpace.real_norm_sq_eq]
  have entries := gradient_jointLoss_lastEntry one_pass activationBound decay parameters
    (lastDown (WithLp.ofLp parameters))
  rw [embedLast_lastDown] at entries
  simp only [← entries]
  calc _ = ∑ entry, pace (lastEntry _ entry) * gradient (jointLoss (shape := shape) activationBound
          decay) parameters (lastEntry _ entry) ^ 2 := by simp only [own, one_mul]
    _ = ∑ place ∈ Finset.univ.image (lastEntry (divisionShape shape)), pace place *
          gradient (jointLoss (shape := shape) activationBound decay) parameters place ^ 2 :=
        (Finset.sum_image (f := fun place => pace place * gradient (jointLoss (shape := shape)
          activationBound decay) parameters place ^ 2)
            fun _ _ _ _ same => lastEntry_injective _ same).symm
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun place _ _ =>
        mul_nonneg (pace_nonneg place) (sq_nonneg _)

/-- The divisor of the last write, bounded by the size of the matrix. -/
theorem rootSize_last_le {activationBound : ℝ} (bound_pos : 0 < activationBound)
    (weights : Weights (divisionShape shape)) (question : Question) :
    rootSize rowEps (product (lastFeatures activationBound weights) (lastDown weights) question) ≤
      √(rowEps + activationBound ^ 2 * ((divisionShape shape).projectedWidth *
        ‖lastDown weights‖ ^ 2) / (divisionShape shape).width) := by
  refine Real.sqrt_le_sqrt (add_le_add_right ?_ _)
  rw [meanSquare_eq_dotProduct, card_channel]
  refine div_le_div_of_nonneg_right ((product_square_le _ _ question).trans
    ((mul_le_mul_of_nonneg_right (lastFeatures_dotProduct_self_le bound_pos weights question)
      (sq_nonneg _)).trans_eq ?_)) (Nat.cast_nonneg _)
  rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  ring

/-- **The slope of the loss of all weights in the last matrix**, for a mean loss of middle size. -/
theorem norm_gradient_lastStageLoss_ge (one_pass : shape.passes = 1) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    {parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))} {size : ℝ}
    (size_pos : 0 < size) (even : EvenNetwork size activationBound (WithLp.ofLp parameters))
    {gap : ℝ} (gap_pos : 0 < gap)
    (has : HasGap gap (lastFeatures activationBound (WithLp.ofLp parameters))) {loss : ℝ}
    (loss_pos : 0 < loss) (large : loss ≤ meanLoss activationBound Finset.univ parameters)
    (above : 96 * Real.exp (-restMargin (writeScale (divisionShape shape)) size
      (divisionShape shape).width) < loss)
    (below : 903264 * meanLoss activationBound Finset.univ parameters <
      restMargin (writeScale (divisionShape shape)) size (divisionShape shape).width) :
    gap * pullOf (writeScale (divisionShape shape)) size loss / (903264 *
        √(rowEps + activationBound ^ 2 * ((divisionShape shape).projectedWidth *
          ‖lastDown (WithLp.ofLp parameters)‖ ^ 2) / (divisionShape shape).width)) ≤
      ‖gradient (lastStageLoss (shape := shape) activationBound decay parameters)
          (lastDown (WithLp.ofLp parameters))‖ + decay * ‖lastDown (WithLp.ofLp parameters)‖ := by
  have channels : Nonempty (Channel (divisionShape shape).toShape) :=
    Fintype.card_pos_iff.1 (by
      rw [card_channel]
      exact Nat.mul_pos shape.heads.pos (Nat.mul_pos two_pos shape.bands.pos))
  have classes : Nontrivial (Token (divisionShape shape).toShape) :=
    Fin.nontrivial_iff_two_le.2 (by decide : 2 ≤ 97)
  obtain ⟨question, hard⟩ : ∃ question,
      loss ≤ questionLoss activationBound (WithLp.ofLp parameters) question := by
    by_contra easy
    push Not at easy
    exact (meanLoss_lt_of_questionLoss_lt easy ⟨((0, 1), 0), by simp⟩).not_ge large
  have count : ((Finset.univ : Finset Question).card : ℝ) = 903264 := by
    rw [Finset.card_univ, card_question]
    norm_num
  have single := questionLoss_le_card_mul_meanLoss (activationBound := activationBound)
    (parameters := parameters) (seen := Finset.univ) (question := question) (by simp)
  rw [count] at single
  have middle := single.trans_lt below
  rw [questionLoss, questionLogits_eq_scoresAfter one_pass] at hard middle
  have slope := norm_gradient_stageLoss_ge (decay := decay) (target := fun question =>
    residueToken (shape := shape) (answer question)) even.rows size_pos rowEps_pos
    (writeScale_pos _) decay_nonneg has gap_pos (item := question) (even.lead question) loss_pos
    hard (by
      rw [card_channel, Fintype.card_fin]
      refine lt_of_eq_of_lt ?_ above
      norm_num) (by rw [card_channel]; exact middle)
  rw [card_question] at slope
  have pull_pos := pullOf_pos (writeScale_pos (divisionShape shape)) size_pos loss_pos
  have root_pos := rootSize_pos (product (lastFeatures activationBound (WithLp.ofLp parameters))
    (lastDown (WithLp.ofLp parameters)) question) rowEps_pos
  refine le_trans ?_ slope
  push_cast
  have := rootSize_last_le bound_pos (WithLp.ofLp parameters) question
  gcongr

/-! The witnesses: the recorded shape and the weights `0`. `JointRateWitness.lean` applies
`norm_gradient_lastStageLoss_ge` to a random start. -/

example := sq_norm_gradient_lastStageLoss_le (shape := trainedShape) rfl 6 1 (pace := fun _ => 1)
  (fun _ => rfl) (fun _ => zero_le_one) 0

example := rootSize_last_le (shape := trainedShape) (activationBound := 6) (by norm_num) 0

end Transformer.CapriMilli.Wide
