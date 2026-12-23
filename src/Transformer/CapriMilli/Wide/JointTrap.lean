module

public import Transformer.CapriMilli.Wide.JointBasin
public import Transformer.CapriMilli.Wide.JointDescent
public import Transformer.CapriMilli.Wide.JointLevel

/-!
# A much wider Capri-Milli, all weights trained together: a trap

**Joint training can fail, whatever the width.** For every shape of Capri-Milli v3, so for every
number of units, channels, heads, blocks and passes, for every positive decay and every rate up to
`1 / decay`: from every start close enough to weights whose table and matrices are `0`, gradient
descent on all weights with weight decay converges to weights whose table and matrices are `0`
(`joint_trap`). There every logit is `0`, no question is answered, and every loss is `log 97`
(`Silent.not_largestLogit`). The mean loss stays as close to `log 97` as one likes during the whole
run.

These points are critical points of the loss of all weights and no strict saddles
(`Silent.critical_and_regular`), and the features of the last block have no gap there
(`Silent.not_hasGap`): this is the second kind of `joint_nearly_best_or_dependent`, and it is
reached from an open set of starts. So for this training no theorem that says "from almost
every start" and "right answers" can hold, for any width.

The proof uses the decay and the full table. RMSNorm makes a small table as good as a large one only
far above the root of its `ε`. Below that the logits are products of two rows of the table up to
terms of higher order, these products cancel in the mean loss over the full table, and the decay
wins. For a part of the table in which they do not cancel no trap is claimed. How large the trap is,
is not computed.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`, in
the real arithmetic of `CapriMilli.V3`; plain gradient descent with decay on the full table is
chosen here.
-/

@[expose] public section

open Filter Topology
open Transformer.Capri (Token)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Transformer.Landscape.SaddleAvoidance (IsStrictSaddle gradientStep)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape} {point : EuclideanSpace ℝ (Coordinate (divisionShape shape))}

/-- The gradient of the loss of all weights: that of the mean loss and the decay. -/
theorem gradient_jointLoss (activationBound decay : ℝ)
    (point : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    gradient (jointLoss (shape := shape) activationBound decay) point =
      gradient (meanLoss (shape := shape) activationBound Finset.univ) point +
        decay • decayedPart decays point := by
  have sum := (hasGradientAt_iff_hasFDerivAt.1 (analyticAt_meanLoss (shape := shape) activationBound
    Finset.univ point).differentiableAt.hasGradientAt).fun_add
      (hasGradientAt_iff_hasFDerivAt.1 (hasGradientAt_decay (decayed := decays) decay point))
  rw [← map_add] at sum
  exact (hasGradientAt_iff_hasFDerivAt.2 sum).gradient

theorem contDiff_meanLoss (activationBound : ℝ) :
    ContDiff ℝ 2 (meanLoss (shape := shape) activationBound Finset.univ) :=
  AnalyticOnNhd.contDiff fun point _ => analyticAt_meanLoss activationBound Finset.univ point

/-- At silent weights every logit is `0`. -/
theorem Silent.questionLogits_eq (silent : Silent point) (activationBound : ℝ)
    (question : Question) : questionLogits activationBound (WithLp.ofLp point) question = 0 :=
  logits_of_table_eq_zero activationBound (fun token channel => silent (.table token channel) rfl)
    _ _

/-- **Silent weights answer no question.** All classes are tied. -/
theorem Silent.not_largestLogit (silent : Silent point) (activationBound : ℝ)
    (question : Question) : ¬ LargestLogit activationBound (WithLp.ofLp point) question := by
  intro right
  obtain ⟨token, wrong⟩ : ∃ token : Token (divisionShape shape).toShape,
      token ≠ residueToken (answer question) :=
    ⟨residueToken (answer question + 1), fun same =>
      absurd (residueToken_injective same) (by simp [show (1 : ZMod 97) ≠ 0 by decide])⟩
  have less := right token wrong
  rw [silent.questionLogits_eq] at less
  exact lt_irrefl _ less

/-- **Silent weights are critical and no strict saddle** of the loss of all weights. -/
theorem Silent.critical_and_regular (silent : Silent point) (activationBound : ℝ) {decay : ℝ}
    (decay_nonneg : 0 ≤ decay) :
    gradient (jointLoss (shape := shape) activationBound decay) point = 0 ∧
      ¬ IsStrictSaddle (jointLoss (shape := shape) activationBound decay) point := by
  refine (restsAt_iff (contDiff_jointLoss activationBound decay)).1 fun slack slack_pos => ?_
  filter_upwards [restsAt_of_isLittleO (silent.meanLoss_isLittleO activationBound) slack slack_pos]
    with other near
  have zero : (∑ coordinate, if decays coordinate then point coordinate ^ 2 else 0) = 0 :=
    Finset.sum_eq_zero fun coordinate _ => by
      split_ifs with decayed
      · rw [silent coordinate decayed, zero_pow two_ne_zero]
      · rfl
  have positive : 0 ≤ decay / 2 * ∑ coordinate, if decays coordinate then
      other coordinate ^ 2 else 0 := by
    refine mul_nonneg (by positivity) (Finset.sum_nonneg fun coordinate _ => ?_)
    split_ifs
    exacts [sq_nonneg _, le_rfl]
  rw [jointLoss, jointLoss, zero, mul_zero]
  linarith

/-- The features of silent weights are all `0`, so they have no gap. -/
theorem Silent.not_hasGap (silent : Silent point) (activationBound : ℝ) {gap : ℝ}
    (gap_pos : 0 < gap) :
    ¬ HasGap gap (lastFeatures activationBound (WithLp.ofLp point)) := by
  have zero (question : Question) :
      lastFeatures activationBound (WithLp.ofLp point) question = 0 := by
    funext unit
    simp [lastFeatures, Landscape.Neural.dense, silent (.up _ _ unit) rfl, boundedSilu]
  exact not_hasGap_of_eq gap_pos (item := ((0, 1), 0)) (other := ((0, 1), 1)) (by decide)
    ((zero _).trans (zero _).symm)

/-- **The trap.** From every start in a ball around silent weights gradient descent on all weights,
with any positive decay and any rate up to `1 / decay`, converges to silent weights, and the mean
loss stays within `tolerance` of `log 97` all the time. -/
theorem joint_trap (silent : Silent point) (activationBound : ℝ) {decay tolerance : ℝ}
    (decay_pos : 0 < decay) (tolerance_pos : 0 < tolerance) :
    ∃ radius > 0, ∀ rate, 0 < rate → rate * decay ≤ 1 → ∀ start ∈ Metric.ball point radius,
      let run : ℕ → EuclideanSpace ℝ (Coordinate (divisionShape shape)) := fun step =>
        (gradientStep (jointLoss (shape := shape) activationBound decay) rate)^[step] start
      (∀ step, |meanLoss activationBound Finset.univ (run step) - Real.log 97| < tolerance) ∧
        ∃ limit, Silent limit ∧ Tendsto run atTop (𝓝 limit) := by
  have flat (other : EuclideanSpace ℝ (Coordinate (divisionShape shape)))
      (zero : decayedPart decays other = 0) :=
    hessian_eq_zero_of_isLittleO (contDiff_meanLoss activationBound)
      (Silent.meanLoss_isLittleO ((decayedPart_eq_zero_iff other).1 zero) activationBound)
  have center_zero : decayedPart decays point = 0 := (decayedPart_eq_zero_iff point).2 silent
  have level : meanLoss activationBound Finset.univ point = Real.log 97 := by
    have here := ((silent.meanLoss_isLittleO activationBound).def one_pos).self_of_nhds
    simpa [sub_eq_zero] using here
  obtain ⟨room, room_pos, near⟩ := Metric.eventually_nhds_iff_ball.1
    ((((contDiff_meanLoss (shape := shape) activationBound).continuous.sub
      (continuous_const (y := Real.log 97))).abs.continuousAt (x := point)).eventually_lt_const
        (by simpa [level] using tolerance_pos))
  obtain ⟨radius, radius_pos, basin⟩ := exists_basin (contDiff_meanLoss activationBound) decay_pos
    (gradient_jointLoss activationBound decay) (fun other zero => (flat other zero).1) center_zero
      (flat point center_zero).2 room_pos
  refine ⟨radius, radius_pos, fun rate rate_pos small start member => ?_⟩
  obtain ⟨stays, limit, zero, converges⟩ := basin rate rate_pos small start member
  exact ⟨fun step => near _ (stays step), limit, (decayedPart_eq_zero_iff limit).1 zero, converges⟩

/-! The witnesses: the zero weights of the trained shape, the trap for the decay `1` and the first
statement of `JointPoint.lean`. -/

example (question : Question) :=
  (silent_zero (divisionShape trainedShape)).not_largestLogit (shape := trainedShape) 6 question

example := (silent_zero (divisionShape trainedShape)).not_hasGap (shape := trainedShape) 6 one_pos

example := joint_trap (shape := trainedShape) (silent_zero _) 6 (decay := 1) (tolerance := 1)
  one_pos one_pos

example := joint_excess_le (shape := trainedShape) rfl
  (by rw [divisionShape_trainedShape, width_trainedShape]; norm_num) (activationBound := 6)
  (by norm_num) (decay := 1) one_pos
  ((silent_zero _).critical_and_regular (shape := trainedShape) 6 zero_le_one).1
  ((silent_zero _).critical_and_regular (shape := trainedShape) 6 zero_le_one).2 (gap := 1) one_pos

example (question : Question) :=
  (silent_zero (divisionShape trainedShape)).questionLogits_eq (shape := trainedShape) 6 question

example := jointLoss_embedLast (shape := trainedShape) rfl 6 1 0 0

example := restsAt_stageLoss (shape := trainedShape) rfl (activationBound := 6) (decay := 1)
  (parameters := 0) ((restsAt_iff (contDiff_jointLoss (shape := trainedShape) 6 1)).2
    ((silent_zero _).critical_and_regular (shape := trainedShape) 6 zero_le_one))

end Transformer.CapriMilli.Wide
