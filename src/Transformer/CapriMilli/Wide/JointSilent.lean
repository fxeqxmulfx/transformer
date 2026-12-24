module

public import Transformer.CapriMilli.Wide.JointDescent
public import Transformer.CapriMilli.Wide.JointTrap

/-!
# A much wider Capri-Milli, all weights trained together: the best last write and no answer

**`exists_rest_best_and_wrong`.** For every shape and every decay there is a point where the loss of
all weights has the gradient `0` and is no strict saddle, where every question has the best last
write there is, and where no question is answered. So "a point of rest with nearly the best last
writes" does not give right answers, for any width.

The point is that of the weights `0`: the table is `0`, so all logits are `0` whatever the last
block writes. Its features are all `0` and have no gap (`Silent.not_hasGap`). Whether a point like
this exists whose features do have a gap is not decided here.
-/

@[expose] public section

open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Landscape.SaddleAvoidance (IsStrictSaddle)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape} {point : EuclideanSpace ℝ (Coordinate (divisionShape shape))}

/-- **At silent weights every question has the best last write**: no write changes its loss. -/
theorem Silent.lastNearlyBest (silent : Silent point) (activationBound : ℝ) {tolerance : ℝ}
    (tolerance_pos : 0 < tolerance) :
    LastNearlyBest activationBound tolerance (WithLp.ofLp point) := by
  intro question write _
  have flat : scoresAfter (writeScale (divisionShape shape)) (tableRow (WithLp.ofLp point))
      (lastStream activationBound (WithLp.ofLp point) question) write = 0 := by
    funext token
    simp [scoresAfter, silent.tableRow_eq]
  rw [questionLoss, silent.questionLogits_eq, flat]
  exact lt_add_of_pos_right _ tolerance_pos

/-- **A point of rest with the best last writes can answer nothing**, for every shape and decay. -/
theorem exists_rest_best_and_wrong (shape : Shape) (activationBound : ℝ) {decay : ℝ}
    (decay_nonneg : 0 ≤ decay) :
    ∃ point : EuclideanSpace ℝ (Coordinate (divisionShape shape)),
      gradient (jointLoss (shape := shape) activationBound decay) point = 0 ∧
      ¬ IsStrictSaddle (jointLoss (shape := shape) activationBound decay) point ∧
      (∀ tolerance > 0, LastNearlyBest activationBound tolerance (WithLp.ofLp point)) ∧
      ∀ question, ¬ LargestLogit activationBound (WithLp.ofLp point) question := by
  have silent : Silent (0 : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :=
    fun _ _ => rfl
  have rests := silent.critical_and_regular activationBound decay_nonneg
  exact ⟨0, rests.1, rests.2, fun tolerance positive => silent.lastNearlyBest activationBound
    positive, silent.not_largestLogit activationBound⟩

/-! The witness: the recorded shape, the bound `6` and the decay `1`. -/

example := exists_rest_best_and_wrong trainedShape 6 (decay := 1) zero_le_one

example := Silent.lastNearlyBest (shape := trainedShape) (point := 0) (fun _ _ => rfl) 6
  (tolerance := 1) one_pos

end Transformer.CapriMilli.Wide
