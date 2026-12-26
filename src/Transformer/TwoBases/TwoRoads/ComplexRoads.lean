module

public import Transformer.TwoBases.Standstill.Size
public import Transformer.TwoBases.TwoRoads.Defs

/-!
# The network of two roads with complex weights and the plain labels to give

Source: `experiments/capri_milli_convergence/tracks/roads.md`: what each road costs. A definition
for `LeastLoss` and `LeastRoads`.

The roads are those of `Defs`, a road being a way to cut a question and a candidate into three, but
the weights are complex. Then a wave and a character each fit into one unit.

`answerLoss`: half the squared error of the two roads together against the plain labels of all
questions, plus half the weight decay times the square of all weights.

**What is chosen by hand.** `networkLoss` of `Defs` has real weights, and there the guess of the
standstill is given and the roads learn what it misses. Here nothing is given: the roads have to
write the labels themselves. All questions are seen in both.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question fact97)
open Transformer.TwoBases.Standstill (label mul_three_le partSize partSize_nonneg sq_partSize)

attribute [local instance] fact97

/-- Three times the power `2 / 3` of a product of three sizes is at most the sum of their
squares. -/
lemma three_mul_rpow_le {one two three : ℝ} (one_nonneg : 0 ≤ one) (two_nonneg : 0 ≤ two)
    (three_nonneg : 0 ≤ three) :
    3 * (one * two * three) ^ (2 / 3 : ℝ) ≤ one ^ 2 + two ^ 2 + three ^ 2 := by
  set square := (one ^ 2 + two ^ 2 + three ^ 2) / 3 with square_eq
  have nonneg : 0 ≤ square := by positivity
  have power := Real.rpow_le_rpow (mul_nonneg (mul_nonneg one_nonneg two_nonneg) three_nonneg)
    (mul_three_le one_nonneg two_nonneg three_nonneg) (show (0 : ℝ) ≤ 2 / 3 by norm_num)
  have same : (√square ^ 3) ^ (2 / 3 : ℝ) = square := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (Real.sqrt_nonneg _),
      show ((3 : ℕ) : ℝ) * (2 / 3) = (2 : ℕ) by norm_num, Real.rpow_natCast, Real.sq_sqrt nonneg]
  rw [← square_eq, same] at power
  linarith

/-- The complex weights of a road: each unit has three parts, on `first`, `second` and `third`. -/
abbrev ComplexWeights (unit first second third : Type*) :=
  EuclideanSpace ℂ (unit × (first ⊕ second ⊕ third))

section Road

variable {unit place first second third : Type*} [Fintype unit]

/-- The first part of a unit. -/
def complexFirst (weights : ComplexWeights unit first second third) (which : unit)
    (spot : first) : ℂ := weights (which, .inl spot)

/-- The second part of a unit. -/
def complexSecond (weights : ComplexWeights unit first second third) (which : unit)
    (spot : second) : ℂ := weights (which, .inr (.inl spot))

/-- The third part of a unit. -/
def complexThird (weights : ComplexWeights unit first second third) (which : unit)
    (spot : third) : ℂ := weights (which, .inr (.inr spot))

/-- The scores of a road with complex weights. -/
def complexRoadScores (cut : place ≃ first × second × third)
    (weights : ComplexWeights unit first second third) : EuclideanSpace ℂ place :=
  WithLp.toLp 2 fun spot => ∑ which, complexFirst weights which (cut spot).1 *
    complexSecond weights which (cut spot).2.1 * complexThird weights which (cut spot).2.2

/-- The product of the sizes of the three parts of a unit. -/
noncomputable def complexPrice [Fintype first] [Fintype second] [Fintype third]
    (weights : ComplexWeights unit first second third) (which : unit) : ℝ :=
  partSize (complexFirst weights which) * partSize (complexSecond weights which) *
    partSize (complexThird weights which)

/-- The weights with some given parts. -/
def ofParts (one : unit → first → ℂ) (two : unit → second → ℂ) (three : unit → third → ℂ) :
    ComplexWeights unit first second third :=
  WithLp.toLp 2 fun
    | (which, .inl spot) => one which spot
    | (which, .inr (.inl spot)) => two which spot
    | (which, .inr (.inr spot)) => three which spot

variable [Fintype first] [Fintype second] [Fintype third]

/-- The square of all weights, by the parts. -/
lemma norm_sq_complexWeights (weights : ComplexWeights unit first second third) :
    ‖weights‖ ^ 2 = ∑ which, (partSize (complexFirst weights which) ^ 2 +
      partSize (complexSecond weights which) ^ 2 + partSize (complexThird weights which) ^ 2) := by
  rw [EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type]
  refine sum_congr rfl fun which _ => ?_
  rw [Fintype.sum_sum_type, Fintype.sum_sum_type, sq_partSize, sq_partSize, sq_partSize,
    ← add_assoc]
  rfl

lemma norm_sq_ofParts (one : unit → first → ℂ) (two : unit → second → ℂ)
    (three : unit → third → ℂ) : ‖ofParts one two three‖ ^ 2 = ∑ which,
      (partSize (one which) ^ 2 + partSize (two which) ^ 2 + partSize (three which) ^ 2) :=
  norm_sq_complexWeights _

/-- **The weight decay goes with the power `2 / 3` of the products**: the square of all weights is
at least three times their sum. -/
theorem three_mul_price_rpow_le (weights : ComplexWeights unit first second third) :
    3 * ∑ which, complexPrice weights which ^ (2 / 3 : ℝ) ≤ ‖weights‖ ^ 2 := by
  rw [norm_sq_complexWeights, mul_sum]
  exact sum_le_sum fun which _ => three_mul_rpow_le (partSize_nonneg _) (partSize_nonneg _)
    (partSize_nonneg _)

end Road

/-- The complex weights of the common road. -/
abbrev ComplexCommon (unit : Type*) :=
  ComplexWeights unit (ZMod 97) (ZMod 97)ˣ (ZMod 97 × ZMod 97)

/-- The complex weights of the other road. -/
abbrev ComplexOther (unit : Type*) := ComplexWeights unit Pair (ZMod 97) (ZMod 97)

/-- The plain labels of all questions, as complex scores. -/
noncomputable def labelScores : EuclideanSpace ℂ Place :=
  WithLp.toLp 2 fun place => (label place.1 place.2 : ℂ)

lemma labelScores_apply (question : Question) (candidate : ZMod 97) :
    labelScores (question, candidate) = (label question candidate : ℂ) := rfl

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **The loss of the network with both roads, complex weights and nothing given**: half the squared
error against the plain labels of all questions, plus the weight decay. -/
noncomputable def answerLoss (decay : ℝ) : ComplexCommon k → ComplexOther l → ℝ :=
  roadsLoss (complexRoadScores commonCut) (complexRoadScores otherCut) labelScores decay

end Transformer.TwoBases.TwoRoads
