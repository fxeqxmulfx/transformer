module

public import Transformer.TwoBases.TableAtRest.AnswerGain
public import Transformer.TwoBases.TableAtRest.Beside
public import Transformer.TwoBases.TablePrice.SunkAnswers
public import Transformer.TwoBases.TablePrice.HiddenLift

/-!
# At the recorded coefficient no layer of real product units is better than no weights

Source: `experiments/capri_milli_convergence/task.md`, *What is known*: modulo 97 with 500 hidden
pairs, the cross-entropy and the decay `0.01`. Here the decay is a term of the loss, `0.005` times the
squares of all weights, and the loss is the mean over the seen pairs.

* `toLayer`: a layer with real weights as one of `TablePrice`.
* `sum_lift_seen_le`: on a recorded split the lifts of the seen answers sum to at most `9.2005` times
  the price of the layer, the product of the three sizes of each unit summed.
* `recorded_none_best`: so for every decay from `0.01` on a layer that has any weights is worse than
  no weights at all, of whatever units, table or clock.

It says that no layer is lower than no weights, and not that none is at rest above it.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

variable {k G : Type*} [Fintype k]

/-- A layer with real weights in the notation of `TablePrice`. -/
noncomputable def toLayer (weights : Weights k G) : Layer G :=
  .ofUnits (fun j x => (weights.1 j x : ℂ)) (fun j x => (weights.2.1 j x : ℂ))
    fun j x => (weights.2.2 j x : ℂ)

lemma scores_toLayer (weights : Weights k G) (x c q : G) :
    (toLayer weights).scores x c q = (layerScores weights x c q : ℂ) := by
  rw [toLayer, Layer.scores_ofUnits]
  simp [layerScores, unitProduct]

lemma isReal_toLayer (weights : Weights k G) : (toLayer weights).IsReal := fun _ _ =>
  ⟨Complex.ofReal_im _, Complex.ofReal_im _, Complex.ofReal_im _⟩

variable [Fintype G]

lemma decay_toLayer (weights : Weights k G) : (toLayer weights).decay = layerSquares weights := by
  rw [toLayer, Layer.decay_ofUnits, weightDecay]
  have square : ∀ function : G → ℝ, size (fun x => (function x : ℂ)) ^ 2 = ∑ x, function x ^ 2 :=
    fun function => by
      rw [size, Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)]
      simp
  simp only [square, layerSquares, unitSquares, sum_add_distrib]

/-- **The price of a layer against the squares of its weights.** -/
lemma price_toLayer_le (weights : Weights k G) :
    (toLayer weights).price ≤ √(layerSquares weights / 3) ^ 3 := by
  have nonneg := (toLayer weights).price_nonneg
  have squares : 0 ≤ layerSquares weights / 3 := div_nonneg (layerSquares_nonneg weights) three_pos.le
  have root := (toLayer weights).price_rpow_le_rootSum
  have price := (toLayer weights).rootSum_le_decay
  rw [decay_toLayer] at price
  have third : (toLayer weights).price ^ (2 / 3 : ℝ) ≤ √(layerSquares weights / 3) ^ 2 := by
    rw [Real.sq_sqrt squares]
    linarith
  have cube := pow_le_pow_left₀ (Real.rpow_nonneg nonneg _) third 3
  rw [rpow_two_thirds_cube nonneg, ← pow_mul, show 2 * 3 = 3 * 2 by norm_num, pow_mul] at cube
  exact le_of_pow_le_pow_left₀ two_ne_zero (by positivity) cube

/-- The lift of an answer in both notations. -/
lemma lift_toLayer [AddCommGroup G] (weights : Weights k G) (pair : G × G) :
    (toLayer weights).lift pair = layerScores weights pair.1 pair.2 (pair.1 + pair.2) -
      (∑ q, layerScores weights pair.1 pair.2 q) / Fintype.card G := by
  rw [Layer.lift, centered, sum_congr rfl fun q _ => scores_toLayer weights pair.1 pair.2 q,
    scores_toLayer, ← Complex.ofReal_sum, ← Complex.ofReal_natCast, ← Complex.ofReal_div,
    ← Complex.ofReal_sub, Complex.ofReal_re]

/-- **What a layer lifts the seen answers of a recorded split by at most**, for its price. -/
lemma sum_lift_seen_le (seed : Fin 10) {layer : Layer (ZMod 97)} (real : layer.IsReal) :
    ∑ pair ∈ recordedSeen seed, layer.lift pair ≤ 92005 / 10000 * layer.price := by
  have few := (abs_le.mp (recorded_sunk_le seed layer)).1
  have all := real.sum_lift_le odd_card
  rw [← sum_add_sum_compl (recordedSeen seed), cast_card_97] at all
  have half : √(97 / 2 : ℝ) < 69643 / 10000 := (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)
  have five : √(5 : ℝ) < 22361 / 10000 := (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)
  have first := mul_le_mul_of_nonneg_right half.le layer.price_nonneg
  have second := mul_le_mul_of_nonneg_right five.le layer.price_nonneg
  linarith [layer.price_nonneg]

/-- The step from the lifts to loss plus decay. -/
lemma none_best_of_lifts {seen : Finset (ZMod 97 × ZMod 97)} (count : #seen = 8909)
    (lifts : ∀ layer : Layer (ZMod 97), layer.IsReal →
      ∑ pair ∈ seen, layer.lift pair ≤ 92005 / 10000 * layer.price) {decay : ℝ}
    (much : 1 / 100 ≤ decay) {weights : Weights k (ZMod 97)} (some : weights ≠ 0) :
    objective (seenLoss seen) decay (0 : Weights k (ZMod 97)) <
      objective (seenLoss seen) decay weights := by
  have nonempty : seen.Nonempty := card_pos.mp (by rw [count]; norm_num)
  have bounds := seenLoss_ge_97 (ZMod.card 97) nonempty (layerScores weights)
  have positive := layerSquares_pos some
  set side := √(layerSquares weights / 3) with side_def
  have side_pos : 0 < side := Real.sqrt_pos.mpr (by positivity)
  have square : layerSquares weights = 3 * side ^ 2 := by
    rw [side_def, Real.sq_sqrt (by positivity)]
    ring
  have lifted : meanLift seen (layerScores weights) ≤ 92005 / 89090000 * side ^ 3 := by
    have h := lifts (toLayer weights) (isReal_toLayer weights)
    rw [sum_congr rfl fun pair _ => lift_toLayer weights pair] at h
    have price := price_toLayer_le weights
    rw [meanLift, count, div_le_iff₀ (by norm_num)]
    push_cast
    linarith
  have start : objective (seenLoss seen) decay (0 : Weights k (ZMod 97)) =
      Real.log 97 := by
    have squares : layerSquares (0 : Weights k (ZMod 97)) = 0 := by simp [layerSquares, unitSquares]
    rw [objective, squares, mul_zero, add_zero, layerScores_zero, seenLoss]
    simp only [DirichletClocks.crossEntropy, Pi.zero_apply, Real.exp_zero, sum_const, card_univ,
      nsmul_eq_mul, mul_one, sub_zero, ZMod.card]
    rw [mul_div_cancel_left₀ _ (by exact_mod_cast nonempty.card_pos.ne')]
    norm_num
  have price : 15 / 1000 * side ^ 2 ≤ decay / 2 * layerSquares weights := by
    rw [square]
    nlinarith [sq_nonneg side]
  have few := log_97_le
  rw [start, objective]
  obtain ⟨first, second, third⟩ := bounds
  rcases le_total side (145 / 10) with small | large
  · nlinarith [mul_pos side_pos side_pos, mul_nonneg (sq_nonneg side) (sub_nonneg.mpr small)]
  rcases le_total side 18 with middle | far
  · nlinarith [mul_nonneg (sub_nonneg.mpr large) (sub_nonneg.mpr middle),
      mul_nonneg (mul_nonneg (sub_nonneg.mpr large) (sub_nonneg.mpr middle)) side_pos.le]
  · nlinarith

/-- **At the decay `0.01` no weights at all is the best layer**, on every recorded split. The loss is
the mean cross-entropy on the 8,909 seen pairs, and `decay / 2` times the squares of all weights is
added to it, with `decay` at least `0.01`. Then every layer of product units that has some weight is
worse than one that has none. The units may be of any number and kind, so it holds for tables, for
clocks and for what is made of both.

So the recorded coefficient cannot be read as the decay of this model: there would be nothing to learn.
In the networks it is AdamW's, which is no term of the loss, and their loss is not that of one layer
of product units. That no layer is at rest at a higher loss plus decay is not said. -/
theorem recorded_none_best (seed : Fin 10) {decay : ℝ} (much : 1 / 100 ≤ decay)
    {weights : Weights k (ZMod 97)} (some : weights ≠ 0) :
    objective (seenLoss (recordedSeen seed)) decay (0 : Weights k (ZMod 97)) <
      objective (seenLoss (recordedSeen seed)) decay weights :=
  none_best_of_lifts (recorded_card seed) (fun _ real => sum_lift_seen_le seed real) much some

/-- One unit that reads the pair `(3, 4)` and writes its answer, on the split of seed 4. -/
example : objective (seenLoss (recordedSeen 4)) (1 / 100) (0 : Weights (Fin 1) (ZMod 97)) <
    objective (seenLoss (recordedSeen 4)) (1 / 100)
      ((fun _ => peak 2 0 3, fun _ => peak 2 0 4, fun _ => peak 2 0 7) : Weights (Fin 1) (ZMod 97)) :=
  recorded_none_best 4 le_rfl fun none => by
    simpa [peak] using congrFun (congrFun (congrArg Prod.fst none) 0) 3

end Transformer.TwoBases.TableAtRest
