module

public import Transformer.CapriMilli.Wide.JointPaceStage
public import Transformer.CapriMilli.Wide.JointPoint

/-!
# A much wider Capri-Milli, all weights trained together: the loss where the last matrix rests

Let the other weights be fixed, with a gap in the features of the last block and with squares that
add up to at most `size`, and let every question have some write of mean square at most `1` with a
loss at most `reachable`. Where the last matrix rests for the loss of its stage, the loss of all
weights is at most `reachable + jointRestCost` (`jointLoss_embedLast_le_of_rest`). The cost has
three parts: what the last write may miss the best one by (`jointExcess`), and the weight decay on
the last matrix and on the other weights. All three tend to `0` with the decay
(`exists_decay_jointRestCost_lt`), at a pace that the gap and `size` determine.

The loss of all weights contains the weight decay. That it is small at a point is what keeps the
answers right afterwards, when all weights go on training (`JointPace.lean`).

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`.
-/

@[expose] public section

open Filter Topology
open Transformer.Capri (Channel Inner Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer card_question)
open Transformer.Landscape.Neural (crossEntropy meanCrossEntropy meanSquare)
open Transformer.Landscape.SaddleAvoidance (IsStrictSaddle)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- What the loss of all weights may exceed the reachable loss by where the last matrix rests. -/
noncomputable def jointRestCost (shape : Shape) (activationBound gap size decay : ℝ) : ℝ :=
  jointExcess shape activationBound gap decay +
    (903264 * shape.width * (1 / gap) * √(2 * writeScale shape * rowEps * decay) + decay * size) / 2

/-- **The cost is below any tolerance for every small decay.** -/
theorem exists_decay_jointRestCost_lt (shape : Shape) (activationBound gap size : ℝ)
    {tolerance : ℝ} (tolerance_pos : 0 < tolerance) : ∃ decayBound > 0, ∀ decay, 0 < decay →
      decay < decayBound → jointRestCost shape activationBound gap size decay < tolerance := by
  have continuous : Continuous (jointRestCost shape activationBound gap size) := by
    unfold jointRestCost jointExcess restExcess
    fun_prop
  have zero : jointRestCost shape activationBound gap size 0 = 0 := by
    simp [jointRestCost, jointExcess, restExcess]
  obtain ⟨decayBound, bound_pos, near⟩ := Metric.eventually_nhds_iff.1
    (continuous.continuousAt.eventually_lt_const (zero.trans_lt tolerance_pos))
  exact ⟨decayBound, bound_pos, fun decay positive small => near (by
    rwa [Real.dist_eq, sub_zero, abs_of_pos positive])⟩

/-- **The loss of all weights where the last matrix rests.** -/
theorem jointLoss_embedLast_le_of_rest (one_pass : shape.passes = 1)
    (room : 97 < (divisionShape shape).width) {activationBound decay : ℝ}
    (bound_pos : 0 < activationBound) (decay_pos : 0 < decay)
    {parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))} {gap : ℝ} (gap_pos : 0 < gap)
    (has : HasGap gap (lastFeatures activationBound (WithLp.ofLp parameters))) {reachable size : ℝ}
    (reach : ∀ question, ∃ write : Row (divisionShape shape).toShape ℝ, meanSquare write ≤ 1 ∧
      crossEntropy (scoresAfter (writeScale (divisionShape shape))
        (tableRow (WithLp.ofLp parameters))
          (lastStream activationBound (WithLp.ofLp parameters) question) write)
          (residueToken (answer question)) ≤ reachable)
    (others : ∑ coordinate, (if decays coordinate then embedLast parameters 0 coordinate ^ 2
      else 0) ≤ size)
    {down : EuclideanSpace ℝ
      (Inner (divisionShape shape).toShape × Channel (divisionShape shape).toShape)}
    (critical : gradient (lastStageLoss (shape := shape) activationBound decay parameters) down = 0)
    (regular : ¬ IsStrictSaddle (lastStageLoss (shape := shape) activationBound decay parameters)
      down) :
    jointLoss (shape := shape) activationBound decay (embedLast parameters down) ≤
      reachable + jointRestCost (divisionShape shape) activationBound gap size decay := by
  have classes : Fintype.card (Token (divisionShape shape).toShape) = 97 := Fintype.card_fin 97
  have rests : RestsAt (lastStageLoss (shape := shape) activationBound decay parameters) down :=
    restsAt_of_not_isStrictSaddle
      (analyticOnNhd_stageLoss _ _ _ _ _ _ rowEps_pos).contDiff critical regular
  have rows_le := tableRow_dotProduct_self_le (WithLp.ofLp parameters)
  have each (question : Question) := (reach question).imp fun write ⟨write_le, low⟩ =>
    (rest_excess_le_of_hasGap rowEps_pos decay_pos (writeScale_pos _).le
      (by rw [classes, card_channel]; exact room) rows_le
        (lastFeatures_dotProduct_self_le bound_pos _) gap_pos has rests question
          (dotProduct_self_le_card write_le)).trans (add_le_add_left low _)
  choose duals reads duals_le using fun question => has.exists_readsOff gap_pos question
  have : Nonempty (Channel (divisionShape shape).toShape) :=
    Fintype.card_pos_iff.1 (by rw [card_channel]; omega)
  have growth := rest_decay_le rowEps_pos decay_pos (writeScale_pos _).le
    (one_div_nonneg.2 gap_pos.le) rows_le rests reads duals_le
  have questions : (0 : ℝ) < Fintype.card Question := by
    rw [card_question]
    norm_num
  have mean : meanCrossEntropy Finset.univ (fun question => scoresAfter
      (writeScale (divisionShape shape)) (tableRow (WithLp.ofLp parameters))
        (lastStream activationBound (WithLp.ofLp parameters) question)
          (written rowEps (lastFeatures activationBound (WithLp.ofLp parameters)) down question))
          (fun question => residueToken (answer question)) ≤
      reachable + jointExcess (divisionShape shape) activationBound gap decay := by
    rw [meanCrossEntropy, Finset.card_univ, div_le_iff₀ questions]
    refine (Finset.sum_le_card_nsmul _ _ _
      fun question _ => (each question).choose_spec).trans_eq ?_
    rw [Finset.card_univ, nsmul_eq_mul, card_channel, jointExcess, card_question, mul_comm]
    push_cast
    rfl
  have cost := mul_le_mul_of_nonneg_left others (half_pos decay_pos).le
  rw [card_channel, card_question] at growth
  push_cast at growth
  rw [jointLoss_embedLast one_pass, stageLoss, jointRestCost]
  change _ + decay / 2 * ‖down‖ ^ 2 + _ ≤ _
  linarith

/-! The witness for the cost, at the trained shape. The bound itself is applied in
`JointPaceRun.lean`. -/

example := exists_decay_jointRestCost_lt trainedShape 6 1 1 one_pos

end Transformer.CapriMilli.Wide
