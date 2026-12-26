module

public import Transformer.TwoBases.SelfFound.JointPairing
public import Transformer.TwoBases.SelfFound.TrainingJointEmpty

/-!
# Units without weights stay without a say

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

Choose one unit of the second layer and some units of the first, one for each `b` in `living`. The
other units enter the scores by products of three of their own weights. So near a network in which
they have no weights they change the error by less than the weight decay takes for them.

* `norm_sq_weights`: the weight decay, unit by unit.
* `livingRead`, `livingLoss`: what the chosen units compute, and the loss that they
  alone would have.
* `restSquares`: the squares of all weights of the other units.

`norm_jointScores_sub_le` of `JointRest` has the scores without the other units, and
`eventually_livingLoss_le` of `JointQuiet` the loss: near such a network it is at least that of the
chosen units plus a quarter of the weight decay of the others.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- What a unit of the first layer makes of the numerator. -/
def numerators (weights : AllWeights k l) (unit : k) (a : ZMod 97) : ℂ :=
  weights (.inl (unit, .inl a))

/-- What a unit of the first layer makes of the denominator. -/
def denominators (weights : AllWeights k l) (unit : k) (b : (ZMod 97)ˣ) : ℂ :=
  weights (.inl (unit, .inr (.inl b)))

/-- What a unit of the first layer writes into the channels. -/
def writes (weights : AllWeights k l) (unit : k) (channel : ZMod 97) : ℂ :=
  weights (.inl (unit, .inr (.inr channel)))

/-- What a unit of the second layer reads from the channels. -/
def reads (weights : AllWeights k l) (unit : l) (channel : ZMod 97) : ℂ :=
  weights (.inr (unit, .inl channel))

/-- What a unit of the second layer makes of the summand. -/
def summands (weights : AllWeights k l) (unit : l) (c : ZMod 97) : ℂ :=
  weights (.inr (unit, .inr (.inl c)))

/-- What a unit of the second layer gives to each candidate. -/
def outs (weights : AllWeights k l) (unit : l) (candidate : ZMod 97) : ℂ :=
  weights (.inr (unit, .inr (.inr candidate)))

/-- The squares of all weights of a unit of the first layer. -/
noncomputable def firstSquares (weights : AllWeights k l) (unit : k) : ℝ :=
  size (numerators weights unit) ^ 2 + size (denominators weights unit) ^ 2 +
    size (writes weights unit) ^ 2

/-- The squares of all weights of a unit of the second layer. -/
noncomputable def secondSquares (weights : AllWeights k l) (unit : l) : ℝ :=
  size (reads weights unit) ^ 2 + size (summands weights unit) ^ 2 + size (outs weights unit) ^ 2

omit [Fintype k] [Fintype l] in
lemma firstSquares_nonneg (weights : AllWeights k l) (unit : k) :
    0 ≤ firstSquares weights unit := by
  unfold firstSquares; positivity

omit [Fintype k] [Fintype l] in
lemma secondSquares_nonneg (weights : AllWeights k l) (unit : l) :
    0 ≤ secondSquares weights unit := by
  unfold secondSquares; positivity

/-- The weight decay, unit by unit. -/
lemma norm_sq_weights (weights : AllWeights k l) :
    ‖weights‖ ^ 2 = ∑ unit, firstSquares weights unit + ∑ unit, secondSquares weights unit := by
  rw [EuclideanSpace.norm_sq_eq, Fintype.sum_sum_type, Fintype.sum_prod_type,
    Fintype.sum_prod_type]
  simp only [Fintype.sum_sum_type, firstSquares, secondSquares, size_sq_eq_sum, numerators,
    denominators, writes, reads, summands, outs, add_assoc]

section Chosen

variable {living : Finset (ZMod 97)ˣ} (place : living ↪ k) (unit : l)

/-- How strongly the chosen unit of the second layer reads a unit of the first. -/
def bond (weights : AllWeights k l) (b : living) : ℂ :=
  ∑ channel, reads weights unit channel * writes weights (place b) channel

/-- What the chosen unit of the second layer reads of `a` and `b` from the chosen units of the
first. -/
def livingRead (weights : AllWeights k l) (pair : Pair) : ℂ :=
  ∑ b, bond place unit weights b * numerators weights (place b) pair.1 *
    denominators weights (place b) pair.2

open scoped Classical in
/-- The squares of all weights of the units that are not chosen. -/
noncomputable def restSquares (weights : AllWeights k l) : ℝ :=
  ∑ j with j ∉ Set.range place, firstSquares weights j +
    ∑ u with u ≠ unit, secondSquares weights u

/-- The loss of the chosen units alone. -/
noncomputable def livingLoss (decay : ℝ) (weights : AllWeights k l) : ℝ :=
  1 / 2 * ∑ question : Question, ∑ candidate : ZMod 97,
      ‖livingRead place unit weights question.1 * summands weights unit question.2 *
        outs weights unit candidate - if candidate = answer question then 1 else 0‖ ^ 2 +
    decay / 2 * (∑ b, firstSquares weights (place b) + secondSquares weights unit)

lemma restSquares_nonneg (weights : AllWeights k l) : 0 ≤ restSquares place unit weights :=
  add_nonneg (sum_nonneg fun _ _ => firstSquares_nonneg _ _)
    (sum_nonneg fun _ _ => secondSquares_nonneg _ _)

/-- The weight decay of the chosen units and of the others. -/
lemma norm_sq_eq_living_add_rest (weights : AllWeights k l) :
    ‖weights‖ ^ 2 = ∑ b, firstSquares weights (place b) + secondSquares weights unit +
      restSquares place unit weights := by
  classical
  have first : ∑ j, firstSquares weights j = ∑ b, firstSquares weights (place b) +
      ∑ j with j ∉ Set.range place, firstSquares weights j := by
    rw [← sum_filter_add_sum_filter_not univ (· ∈ Set.range place)]
    congr 1
    rw [← sum_map univ place]
    refine sum_congr ?_ fun _ _ => rfl
    ext j
    simp
  have second : ∑ u, secondSquares weights u = secondSquares weights unit +
      ∑ u with u ≠ unit, secondSquares weights u := by
    rw [← sum_filter_add_sum_filter_not univ (· = unit), sum_filter, sum_ite_eq',
      ite_eq_left (mem_univ _)]
  rw [norm_sq_weights, first, second, restSquares]
  ring
end Chosen

end Transformer.TwoBases.SelfFound
