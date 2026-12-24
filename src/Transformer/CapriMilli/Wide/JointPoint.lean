module

public import Transformer.CapriMilli.Wide.JointCritical
public import Transformer.CapriMilli.Wide.JointLoss
public import Transformer.CapriMilli.Wide.JointNearly
public import Transformer.CapriMilli.V3.Layout

/-!
# A much wider Capri-Milli, all weights trained together: where the joint loss can rest

Capri-Milli v3 with one pass, any numbers of blocks and heads and more channels than the `97`
classes, on the full table of `903264` questions. All weights are free: the table, the attention,
the feed-forward layers, the offsets and the gains.

**`joint_excess_le`.** Take a critical point of the loss of all weights with decay that is not a
strict saddle. If every combination of the features of the last block with the coefficient `1` at
some question is at least `gap` long, then every question has nearly the best last write: no write
of mean square at most `1`, added to the stream of the question in place of the last one, lowers its
loss by more than `jointExcess`. That number is explicit and tends to `0` with the decay
(`exists_decay_jointExcess_lt`). It depends on the shape, the bound of the activation, the gap and
the decay, and not on the point.

So for a small decay there are two kinds of points of rest (`joint_nearly_best_or_dependent`): the
last write of every question is nearly the best one, or some question's features are within `gap` of
the span of the features of the others. If the features are independent, a gap exists
(`linearIndependent_iff_exists_hasGap`).

What this does not give. Whether any point of the first kind exists is not decided here: the decay
of `Up` also acts on the units and may cost the features their rank. It is not said that joint
training reaches a point of the first kind (`JointRateOne.lean` has right answers without the limit
of the run): at a point of rest the features are those that the training has made, and
`JointTrap.lean` has an open set of starts from which it ends at one of the second kind. And a
nearly best last write need not answer: `JointEnough.lean`.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`, in
the real arithmetic of `CapriMilli.V3`; plain gradient descent on the full table is chosen here.
-/

@[expose] public section

open Transformer.Capri (Channel Inner Layer Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer card_question)
open Transformer.Landscape.Neural (crossEntropy meanSquare rmsNorm)
open Transformer.Landscape.SaddleAvoidance (IsStrictSaddle)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- By how much the last write of a question may miss the best one at a point of rest of the loss of
all weights: `restExcess` for `903264` questions, the channels of the stream, rows that read off the
features of length `1 / gap`, and features of length at most `activationBound √units`. -/
noncomputable def jointExcess (shape : Shape) (activationBound gap decay : ℝ) : ℝ :=
  restExcess 903264 shape.width (1 / gap) (activationBound * √shape.projectedWidth)
    (writeScale shape) rowEps decay

/-- The excess is below any tolerance for every small decay. -/
theorem exists_decay_jointExcess_lt (shape : Shape) (activationBound gap : ℝ) {tolerance : ℝ}
    (tolerance_pos : 0 < tolerance) : ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      jointExcess shape activationBound gap decay < tolerance :=
  exists_decay_restExcess_lt _ _ _ _ _ _ tolerance_pos

theorem dotProduct_self_le_card {index : Type*} [Fintype index] {vector : index → ℝ}
    (small : meanSquare vector ≤ 1) : vector ⬝ᵥ vector ≤ Fintype.card index := by
  rcases isEmpty_or_nonempty index with empty | nonempty
  · simp [dotProduct]
  · have count : (0 : ℝ) < Fintype.card index := by exact_mod_cast Fintype.card_pos
    rw [meanSquare, div_le_one count] at small
    simpa only [dotProduct, ← sq] using small

/-- The rows of the table have mean square at most `1`. -/
theorem tableRow_dotProduct_self_le (weights : Weights shape) (token : Token shape.toShape) :
    tableRow weights token ⬝ᵥ tableRow weights token ≤ Fintype.card (Channel shape.toShape) :=
  dotProduct_self_le_card (meanSquare_rmsNorm_lt rowEps_pos _).le

/-- The features of the last block have squared length at most `activationBound² units`. -/
theorem lastFeatures_dotProduct_self_le {activationBound : ℝ} (bound_pos : 0 < activationBound)
    (weights : Weights (divisionShape shape)) (question : Question) :
    lastFeatures activationBound weights question ⬝ᵥ
        lastFeatures activationBound weights question ≤
      (activationBound * √(divisionShape shape).projectedWidth) ^ 2 := by
  rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg _), dotProduct]
  refine (Finset.sum_le_card_nsmul _ _ (activationBound ^ 2) fun unit _ => ?_).trans_eq ?_
  · rw [← sq, ← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (abs_boundedSilu_lt bound_pos _).le 2
  · rw [Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]

/-- **At a critical point of the loss of all weights that is no strict saddle, and at which the
features of the last block have a gap, every question has nearly the best last write.** -/
theorem joint_excess_le (one_pass : shape.passes = 1) (room : 97 < (divisionShape shape).width)
    {activationBound decay : ℝ} (bound_pos : 0 < activationBound) (decay_pos : 0 < decay)
    {parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (critical : gradient (jointLoss (shape := shape) activationBound decay) parameters = 0)
    (regular : ¬ IsStrictSaddle (jointLoss (shape := shape) activationBound decay) parameters)
    {gap : ℝ} (gap_pos : 0 < gap) :
    HasGap gap (lastFeatures activationBound (WithLp.ofLp parameters)) → ∀ question,
      ∀ write : Row (divisionShape shape).toShape ℝ, meanSquare write ≤ 1 →
    questionLoss activationBound (WithLp.ofLp parameters) question ≤
      crossEntropy (scoresAfter (writeScale (divisionShape shape))
          (tableRow (WithLp.ofLp parameters))
            (lastStream activationBound (WithLp.ofLp parameters) question) write)
          (residueToken (answer question)) +
        jointExcess (divisionShape shape) activationBound gap decay := by
  intro has question write write_le
  have classes : Fintype.card (Token (divisionShape shape).toShape) = 97 := Fintype.card_fin 97
  have rests := restsAt_stageLoss one_pass
    (restsAt_of_not_isStrictSaddle (contDiff_jointLoss activationBound decay) critical regular)
  have bound := rest_excess_le_of_hasGap rowEps_pos decay_pos (writeScale_pos _).le
    (by rw [classes, card_channel]; exact room) (tableRow_dotProduct_self_le _)
      (lastFeatures_dotProduct_self_le bound_pos _) gap_pos has rests question
        (dotProduct_self_le_card write_le)
  rw [card_channel, card_question] at bound
  rw [questionLoss, questionLogits_eq_scoresAfter one_pass]
  exact_mod_cast bound

/-- **Two kinds of points of rest.** For every small decay, at a critical point of the loss of all
weights that is no strict saddle, every question has the best last write up to `tolerance`, or the
features of some question are within `gap` of a combination of those of the others
(`not_hasGap_iff`). -/
theorem joint_nearly_best_or_dependent (one_pass : shape.passes = 1)
    (room : 97 < (divisionShape shape).width) {activationBound gap tolerance : ℝ}
    (bound_pos : 0 < activationBound) (gap_pos : 0 < gap) (tolerance_pos : 0 < tolerance) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      ∀ parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape)),
      gradient (jointLoss (shape := shape) activationBound decay) parameters = 0 →
      ¬ IsStrictSaddle (jointLoss (shape := shape) activationBound decay) parameters →
      (∀ question, ∀ write : Row (divisionShape shape).toShape ℝ, meanSquare write ≤ 1 →
        questionLoss activationBound (WithLp.ofLp parameters) question <
          crossEntropy (scoresAfter (writeScale (divisionShape shape))
            (tableRow (WithLp.ofLp parameters))
              (lastStream activationBound (WithLp.ofLp parameters) question) write)
            (residueToken (answer question)) + tolerance) ∨
      ¬ HasGap gap (lastFeatures activationBound (WithLp.ofLp parameters)) := by
  obtain ⟨decayBound, decayBound_pos, small⟩ :=
    exists_decay_jointExcess_lt (divisionShape shape) activationBound gap tolerance_pos
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos below parameters critical regular => ?_⟩
  refine or_iff_not_imp_right.2 fun separate question write write_le => ?_
  have bound := joint_excess_le (shape := shape) one_pass room bound_pos decay_pos critical regular
    gap_pos (not_not.1 separate) question write write_le
  have := small decay decay_pos below
  linarith

/-! The witnesses, at the trained shape, which has `128` channels. A point of rest is in
`JointTrap.lean`. -/

example := exists_decay_jointExcess_lt trainedShape 6 1 one_pos

example := lastFeatures_dotProduct_self_le (shape := trainedShape) (activationBound := 6)
  (by norm_num) 0 ((0, 1), 0)

example := joint_nearly_best_or_dependent (shape := trainedShape) rfl
  (by rw [divisionShape_trainedShape, width_trainedShape]; norm_num) (activationBound := 6)
  (by norm_num) (gap := 1) one_pos (tolerance := 1) one_pos

example := dotProduct_self_le_card (vector := ![(1 : ℝ), 1]) (by simp [meanSquare])

end Transformer.CapriMilli.Wide
