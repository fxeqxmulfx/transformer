module

public import Transformer.TwoBases.Standstill.Defs
public import Transformer.TwoBases.Standstill.Flow

/-!
# The smallest network in which both roads to `a / b + c` exist

Source: `experiments/capri_milli_convergence/tracks/roads.md`. A run learns one half of
`(a / b) + c` by a rule and the other by rote. 30 of 32 seeds divide by characters and add by a
table of the pairs `(x, c)`; 2 of 32 add by a clock and divide by a table of the pairs `(a, b)`.

Here a road is a sum of units, and a unit is a product of three parts: two rows, which can hold a
rule, and one table, which has a weight of its own for each entry.

* `commonScores`: a row of `a`, a row of `b` and a table of the pairs of `c` and the candidate. A
  pair `(c, q)` is the pair `(x, c)` with `x = q - c`, so this is the table of the 9,409 sums. The
  rows divide, by a character if they find one.
* `otherScores`: a table of the 9,312 pairs `(a, b)`, a row of `c` and a row of the candidate. The
  rows add, by a wave if they find one.
* `networkLoss`: half the squared error of the guess of the standstill plus both roads against the
  plain labels of all questions, plus half the weight decay times the square of all weights.

All weights are real, as in the trained networks. `RoadWeights` and `roadScores` are the same for
both roads: a road is told by the way in which it cuts a question and a candidate into three.

**What is chosen by hand:** the form of the units and that the tables are free weights. In the
trained network a table has to be built from rows as well. Squared error stands in place of
cross-entropy, all questions in place of a half, and the guess of the standstill is given.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question fact97)
open Transformer.TwoBases.Standstill (guess label missed)

attribute [local instance] fact97

/-- A question with a candidate for its answer. -/
abbrev Place := Question × ZMod 97

/-- A real score for each question and candidate. -/
abbrev Scores := EuclideanSpace ℝ Place

/-- The weights of a road: each unit has three parts, on `first`, `second` and `third`. -/
abbrev RoadWeights (unit first second third : Type*) :=
  EuclideanSpace ℝ (unit × (first ⊕ second ⊕ third))

section Road

variable {unit place first second third : Type*} [Fintype unit]

/-- The first part of a unit. -/
def firstPart (weights : RoadWeights unit first second third) (which : unit) (spot : first) : ℝ :=
  weights (which, .inl spot)

/-- The second part of a unit. -/
def secondPart (weights : RoadWeights unit first second third) (which : unit) (spot : second) : ℝ :=
  weights (which, .inr (.inl spot))

/-- The third part of a unit. -/
def thirdPart (weights : RoadWeights unit first second third) (which : unit) (spot : third) : ℝ :=
  weights (which, .inr (.inr spot))

/-- **The scores of a road**: the sum over its units of the products of the three parts, each read
at its share of the place. -/
def roadScores (cut : place ≃ first × second × third)
    (weights : RoadWeights unit first second third) : EuclideanSpace ℝ place :=
  WithLp.toLp 2 fun spot => ∑ which, firstPart weights which (cut spot).1 *
    secondPart weights which (cut spot).2.1 * thirdPart weights which (cut spot).2.2

end Road

/-- The common road cuts a place into `a`, `b` and the pair of `c` and the candidate. -/
def commonCut : Place ≃ ZMod 97 × (ZMod 97)ˣ × (ZMod 97 × ZMod 97) where
  toFun place := (place.1.1.1, place.1.1.2, (place.1.2, place.2))
  invFun parts := (((parts.1, parts.2.1), parts.2.2.1), parts.2.2.2)

/-- The other road cuts it into the pair of `a` and `b`, `c` and the candidate. -/
def otherCut : Place ≃ Pair × ZMod 97 × ZMod 97 where
  toFun place := (place.1.1, place.1.2, place.2)
  invFun parts := ((parts.1, parts.2.1), parts.2.2)

/-- The weights of the common road: rows of `a` and of `b`, and a table of the 9,409 sums. -/
abbrev CommonWeights (unit : Type*) :=
  RoadWeights unit (ZMod 97) (ZMod 97)ˣ (ZMod 97 × ZMod 97)

/-- The weights of the other road: a table of the 9,312 divisions, and rows of `c` and of the
candidate. -/
abbrev OtherWeights (unit : Type*) := RoadWeights unit Pair (ZMod 97) (ZMod 97)

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **The common road**: it divides by two rows and adds by a table. -/
def commonScores (weights : CommonWeights k) : Scores := roadScores commonCut weights

/-- **The other road**: it divides by a table and adds by two rows. -/
def otherScores (weights : OtherWeights l) : Scores := roadScores otherCut weights

lemma commonScores_apply (weights : CommonWeights k) (question : Question)
    (candidate : ZMod 97) : commonScores weights (question, candidate) =
      ∑ which, firstPart weights which question.1.1 * secondPart weights which question.1.2 *
        thirdPart weights which (question.2, candidate) := rfl

lemma otherScores_apply (weights : OtherWeights l) (question : Question) (candidate : ZMod 97) :
    otherScores weights (question, candidate) =
      ∑ which, firstPart weights which question.1 * secondPart weights which question.2 *
        thirdPart weights which candidate := rfl

/-- What the guess of the standstill misses of the labels, as real scores. -/
noncomputable def missedScores : Scores :=
  WithLp.toLp 2 fun place => missed place.1 place.2

/-- **The loss of the network with both roads**: half the squared error of the guess of the
standstill plus the two roads against the plain labels of all questions, plus the weight decay. -/
noncomputable def networkLoss (decay : ℝ) (common : CommonWeights k) (other : OtherWeights l) : ℝ :=
  1 / 2 * ∑ question, ∑ candidate, (guess question candidate +
    commonScores common (question, candidate) + otherScores other (question, candidate) -
      label question candidate) ^ 2 + decay / 2 * (‖common‖ ^ 2 + ‖other‖ ^ 2)

/-- Half the squared distance of two sums of products from what is left to learn, and the weight
decay: the loss of a network of two roads, for any space of scores. -/
noncomputable def roadsLoss {First Second Score : Type*} [NormedAddCommGroup First]
    [NormedAddCommGroup Second] [NormedAddCommGroup Score] (one : First → Score)
    (two : Second → Score) (rest : Score) (decay : ℝ) (first : First) (second : Second) : ℝ :=
  1 / 2 * ‖one first + two second - rest‖ ^ 2 + decay / 2 * (‖first‖ ^ 2 + ‖second‖ ^ 2)

/-- What is left at one question and one candidate. -/
lemma score_difference (common : CommonWeights k) (other : OtherWeights l) (question : Question)
    (candidate : ZMod 97) :
    (commonScores common + otherScores other - missedScores) (question, candidate) =
      guess question candidate + commonScores common (question, candidate) +
        otherScores other (question, candidate) - label question candidate := by
  change commonScores common (question, candidate) + otherScores other (question, candidate) -
    (label question candidate - guess question candidate) = _
  ring

/-- The network stands before what the guess of the standstill misses. -/
theorem networkLoss_eq (decay : ℝ) : (networkLoss decay : CommonWeights k → OtherWeights l → ℝ) =
    roadsLoss (commonScores (k := k)) (otherScores (l := l)) missedScores decay := by
  funext common other
  have square : ‖commonScores common + otherScores other - missedScores‖ ^ 2 =
      ∑ question, ∑ candidate, (guess question candidate +
        commonScores common (question, candidate) + otherScores other (question, candidate) -
          label question candidate) ^ 2 := by
    refine (EuclideanSpace.norm_sq_eq _).trans ((Fintype.sum_prod_type _).trans ?_)
    refine sum_congr rfl fun question _ => sum_congr rfl fun candidate _ => ?_
    rw [score_difference, Real.norm_eq_abs, sq_abs]
  rw [networkLoss, roadsLoss, square]

end Transformer.TwoBases.TwoRoads
