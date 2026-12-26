module

public import Transformer.TwoBases.SelfFound.JointCostChain
public import Transformer.TwoBases.SelfFound.JointRateBend
public import Transformer.TwoBases.SelfFound.SizeTwoLeast

/-!
# How much volume the six tables of a network add, when they stretch

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

`mul_volume_scores_le`: the volume of the `97` functions of `shiftFrame` after the scores of a
network is at most `keep ^ (-12) * 97 ^ 97 * (total / 582) ^ 582`, where `total` is the sum of the
squares of all weights less `1 - keep²` times the sum of the six squared stretches. For `keep = 1`
this is the bound behind `least_decay_two_layers`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Matrix
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l]

/-- The scores after the frame, as a product of six matrices. -/
lemma mixedScores_mul_shiftFrame (weights : AllWeights k l) :
    mixedScores (fun _ => weights) * shiftFrame =
      steered (numerators weights) (denominators weights) * (unitSizes (numerators weights) *
        (Matrix.of (writes weights) * ((Matrix.of (reads weights))ᵀ *
          (unitSizes (summands weights) *
            ((steered (summands weights) (outs weights))ᵀ * shiftFrame))))) := by
  rw [mixedScores, pairProducts_eq_mul, pairProducts_eq_mul (summands weights), transpose_mul,
    unitSizes, unitSizes, diagonal_transpose]
  simp only [Matrix.mul_assoc]

/-- The loads of the six matrices add up to the squares of all weights, less the part that is left
out of the squares of the stretches. -/
lemma sum_loads (keep : ℝ) (weights : AllWeights k l) :
    load keep (steered (numerators weights) (denominators weights)) +
        load keep (unitSizes (numerators weights)) + load keep (Matrix.of (writes weights)) +
      (load keep (Matrix.of (reads weights))ᵀ + load keep (unitSizes (summands weights)) +
        load keep (steered (summands weights) (outs weights))ᵀ) =
      ‖weights‖ ^ 2 - (1 - keep ^ 2) * (6 * meanStretch weights) := by
  rw [← sum_tableSizes_sq, meanStretch, mul_div_cancel₀ _ (by norm_num : (6 : ℝ) ≠ 0)]
  simp only [load, frobeniusSq_transpose, stretch_transpose, frobeniusSq_steered,
    frobeniusSq_unitSizes, frobeniusSq_of, Fin.sum_univ_six, tableSizes, stretches,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
  ring

/-- **The volume that the scores of a network can make of the `97` functions of `shiftFrame`.** -/
theorem mul_volume_scores_le {keep : ℝ} (keep_nonneg : 0 ≤ keep) (keep_le : keep ≤ 1)
    (weights : AllWeights k l) (independent : Function.Injective
      (mixedScores (fun _ => weights) * shiftFrame).mulVec) :
    keep ^ 12 * volume (mixedScores (fun _ => weights) * shiftFrame) ≤ 97 ^ 97 *
      (((‖weights‖ ^ 2 - (1 - keep ^ 2) * (6 * meanStretch weights)) / 582) ^ 6) ^ 97 := by
  rw [mixedScores_mul_shiftFrame] at independent ⊢
  have after := independent_of_mul (Matrix.of (writes weights))
    (independent_of_mul (unitSizes (numerators weights))
      (independent_of_mul (steered (numerators weights) (denominators weights)) independent))
  have first := mul_volume_three_le keep_nonneg keep_le
    (steered (numerators weights) (denominators weights)) (unitSizes (numerators weights))
    (Matrix.of (writes weights)) independent
  have second := mul_volume_three_le keep_nonneg keep_le (Matrix.of (reads weights))ᵀ
    (unitSizes (summands weights)) (steered (summands weights) (outs weights))ᵀ after
  have start : volume shiftFrame = 97 ^ 97 := by
    simpa only [ZMod.card] using volume_of_gram gram_shiftFrame
  rw [start] at second
  have total := sum_loads keep weights
  have one_nonneg := add_nonneg (add_nonneg
    (load_nonneg keep (steered (numerators weights) (denominators weights)))
    (load_nonneg keep (unitSizes (numerators weights))))
    (load_nonneg keep (Matrix.of (writes weights)))
  have two_nonneg := add_nonneg (add_nonneg (load_nonneg keep (Matrix.of (reads weights))ᵀ)
    (load_nonneg keep (unitSizes (summands weights))))
    (load_nonneg keep (steered (summands weights) (outs weights))ᵀ)
  have count : (3 : ℝ) * (Fintype.card (ZMod 97) : ℝ) = 291 := by rw [ZMod.card]; norm_num
  rw [count, ZMod.card] at first second
  rw [← total]
  generalize load keep (steered (numerators weights) (denominators weights)) +
    load keep (unitSizes (numerators weights)) + load keep (Matrix.of (writes weights)) = one at *
  generalize load keep (Matrix.of (reads weights))ᵀ + load keep (unitSizes (summands weights)) +
    load keep (steered (summands weights) (outs weights))ᵀ = two at *
  calc _ = keep ^ 6 * (keep ^ 6 * volume (steered (numerators weights) (denominators weights) *
        (unitSizes (numerators weights) * (Matrix.of (writes weights) *
          ((Matrix.of (reads weights))ᵀ * (unitSizes (summands weights) *
            ((steered (summands weights) (outs weights))ᵀ * shiftFrame))))))) := by ring
    _ ≤ keep ^ 6 * (volume ((Matrix.of (reads weights))ᵀ * (unitSizes (summands weights) *
        ((steered (summands weights) (outs weights))ᵀ * shiftFrame))) *
          ((one / 291) ^ 3) ^ 97) := mul_le_mul_of_nonneg_left first (by positivity)
    _ = keep ^ 6 * volume ((Matrix.of (reads weights))ᵀ * (unitSizes (summands weights) *
        ((steered (summands weights) (outs weights))ᵀ * shiftFrame))) *
          ((one / 291) ^ 3) ^ 97 := by ring
    _ ≤ 97 ^ 97 * ((two / 291) ^ 3) ^ 97 * ((one / 291) ^ 3) ^ 97 :=
        mul_le_mul_of_nonneg_right second (by positivity)
    _ = 97 ^ 97 * ((one / 291 * (two / 291)) ^ 3) ^ 97 := by
        rw [mul_pow (one / 291), mul_pow ((one / 291) ^ 3)]
        ring
    _ ≤ _ := by
        gcongr
        exact cube_mul_le one two one_nonneg two_nonneg

end Transformer.TwoBases.SelfFound
