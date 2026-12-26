module

public import Transformer.TwoBases.SelfFound.JointLevel
public import Transformer.TwoBases.SelfFound.SizeSmallNetwork

/-!
# The loss of both layers and the least weight decay

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `jointLoss_eq_network`: the loss of `TrainingJoint` is half the objective of `SizeSmallNetwork`,
  so what is known of the least weight decay holds for it.
* `IsNearTwoBases`: weights near a network with one Dirichlet character in each unit of the first
  layer and one additive wave in each unit of the second.
* `exists_cheapest_weights`: from `97` units in each layer on there are weights with a loss of less
  than `1455` times the weight decay.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- The six functions of the units as they stand in `SizeSmallNetwork`, as one vector of weights. -/
def weightsOf (network : Network k l (ZMod 97)) : AllWeights k l := WithLp.toLp 2 fun
  | .inl (j, .inl a) => network.1.1 j a
  | .inl (j, .inr (.inl b)) => network.1.2.1 j b
  | .inl (j, .inr (.inr channel)) => network.1.2.2 j channel
  | .inr (u, .inl channel) => network.2.1 u channel
  | .inr (u, .inr (.inl c)) => network.2.2.1 u c
  | .inr (u, .inr (.inr candidate)) => network.2.2.2 u candidate

/-- The six functions of the units of a network. -/
def functionsOf (weights : AllWeights k l) : Network k l (ZMod 97) :=
  ((numerators weights, denominators weights, writes weights),
    (reads weights, summands weights, outs weights))

omit [Fintype k] [Fintype l] in
lemma functionsOf_weightsOf (network : Network k l (ZMod 97)) :
    functionsOf (weightsOf network) = network := rfl

/-- The loss is half the objective of `SizeSmallNetwork`. -/
lemma jointLoss_eq_network (decay : ℝ) (weights : AllWeights k l) : jointLoss decay weights =
    1 / 2 * (networkLoss (functionsOf weights) + decay * networkDecay (functionsOf weights)) := by
  have error : jointError weights = 1 / 2 * networkLoss (functionsOf weights) := rfl
  have squares : ∑ unit, firstSquares weights unit + ∑ unit, secondSquares weights unit =
      networkDecay (functionsOf weights) := rfl
  rw [jointLoss, norm_sq_weights, error, squares]
  ring

/-- **Weights near the two bases.** Every weight is within `distance` of that of a network `near`
which reproduces the labels of all questions, in which every unit of the first layer has one
Dirichlet character or no weights, every unit of the second one additive wave or no weights, and in
which every character and every wave occurs. -/
def IsNearTwoBases (distance : ℝ) (weights : AllWeights k l) : Prop :=
  ∃ (near : Network k l (ZMod 97)) (first : Option (MulChar (ZMod 97) ℂ) ↪ k)
    (second : AddChar (ZMod 97) ℂ ↪ l), networkLoss near = 0 ∧
    (∀ character, IsDirichletUnit near.1.1 near.1.2.1 (first (some character)) character) ∧
    IsDirichletUnit near.1.1 near.1.2.1 (first none) 1 ∧
    (∀ wave, IsWaveUnit near.2.2.1 near.2.2.2 (second wave) wave) ∧
    (∀ j ∉ Set.range first, near.1.1 j = 0 ∧ near.1.2.1 j = 0 ∧ near.1.2.2 j = 0) ∧
    (∀ u ∉ Set.range second, near.2.1 u = 0 ∧ near.2.2.1 u = 0 ∧ near.2.2.2 u = 0) ∧
    ∀ index, ‖weights index - weightsOf near index‖ < distance

/-- The least weight decay of a network that reproduces the labels is below `2910`. -/
lemma least_decay_lt : 6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ) < 2910 := by
  have root : (97 * 96 : ℝ) ^ (1 / 6 : ℝ) < 5 := by
    calc _ < ((5 : ℝ) ^ (6 : ℕ)) ^ (1 / 6 : ℝ) :=
          Real.rpow_lt_rpow (by norm_num) (by norm_num) (by norm_num)
      _ = 5 := by
          rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num)]
          norm_num
  linarith

/-- From `97` units in each layer on there are weights at the least loss with which the labels are
reproduced. -/
lemma exists_cheapest_weights (firstWidth : 97 ≤ Fintype.card k) (secondWidth : 97 ≤ Fintype.card l)
    (decay : ℝ) : ∃ weights : AllWeights k l,
      jointLoss decay weights = decay / 2 * (6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ)) := by
  obtain ⟨network, fits, least⟩ := exists_cheapest_network (k := k) (l := l) (channel := ZMod 97)
    firstWidth secondWidth (by rw [ZMod.card])
  refine ⟨weightsOf network, ?_⟩
  rw [jointLoss_eq_network, functionsOf_weightsOf, fits, least]
  ring

/-- With weight decay `1` there are starts with a loss below `4656`, and every run from them ends
with weights in all `97` units of both layers. -/
example : ∃ start : AllWeights (Fin 97) (Fin 97), jointLoss 1 start < 4656 ∧
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∃ limit,
      Tendsto (fun step => (gradientStep (jointLoss 1) rate)^[step] start) atTop (𝓝 limit) ∧
      (∀ j, ∃ index, limit (.inl (j, index)) ≠ 0) ∧ ∀ u, ∃ index, limit (.inr (u, index)) ≠ 0 := by
  classical
  obtain ⟨start, value⟩ := exists_cheapest_weights (k := Fin 97) (l := Fin 97) (by simp) (by simp) 1
  have low : jointLoss 1 start < 4656 := by linarith [least_decay_lt]
  obtain ⟨largest, largest_pos, runs⟩ :=
    joint_descent_keeps_many_units (k := Fin 97) (l := Fin 97) one_pos 4656
  refine ⟨start, low, largest, largest_pos, fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨limit, -, -, tends, many⟩ := runs rate rate_pos rate_lt start low.le
  obtain ⟨first, second⟩ := many 96 (by norm_num; linarith)
  have every {property : Fin 97 → Prop} (all : 96 < #{j | property j}) (j) : property j := by
    have whole : #{j | property j} = Fintype.card (Fin 97) :=
      le_antisymm (card_le_univ _) (by rw [Fintype.card_fin]; exact all)
    exact (mem_filter.mp ((card_eq_iff_eq_univ _).mp whole ▸ mem_univ j)).2
  exact ⟨limit, tends, every (by convert first), every (by convert second)⟩

end Transformer.TwoBases.SelfFound
