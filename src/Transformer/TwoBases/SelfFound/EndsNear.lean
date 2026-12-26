module

public import Transformer.TwoBases.SelfFound.EndsBowl
public import Transformer.TwoBases.SelfFound.EndsWaves
public import Mathlib.Topology.Instances.Matrix

/-!
# Near a network whose first layer serves several waves

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `tableAt`, `strengthAt`, `levelAt`: the tables of the waves, the strengths of their readers, and
  the one number on which the bound depends.
* `le_jointLoss_of_near`: where the hypotheses of `Balanced.le_cost` and of
  `le_jointLoss_of_waves` hold, the loss is at least a function of this number, the `well` of
  `JointWell`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] {waves : Finset (ZMod 97)ˣ} (reader : waves ↪ l)

/-- The table of a wave: what its reader has of it, at each two denominators. -/
noncomputable def tableAt (weights : AllWeights k l) (r : waves) :
    Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ :=
  waveTable r (taken reader weights r)

/-- The strength of a reader: a third of the least weight decay with which it can have its height
and read as much. -/
noncomputable def strengthAt (weights : AllWeights k l) (r : waves) : ℝ :=
  (‖heightAt reader weights r‖ * size (reads weights (reader r))) ^ (2 / 3 : ℝ)

/-- The third root of the mean diagonal of the mean table. -/
noncomputable def levelAt (weights : AllWeights k l) : ℝ :=
  meanDiagonal (meanTable (tableAt reader weights) (strengthAt reader weights)) ^ (1 / 3 : ℝ)

omit [Fintype k] in
lemma strengthAt_cube (weights : AllWeights k l) (r : waves) : strengthAt reader weights r ^ 3 =
    (‖heightAt reader weights r‖ * size (reads weights (reader r))) ^ 2 := by
  have nonneg : 0 ≤ ‖heightAt reader weights r‖ * size (reads weights (reader r)) :=
    mul_nonneg (norm_nonneg _) (zero_le_size _)
  rw [strengthAt, ← Real.rpow_natCast, ← Real.rpow_mul nonneg, ← Real.rpow_natCast]
  norm_num

omit [Fintype k] in
/-- A reader costs at least three times its strength. -/
lemma three_strengthAt_le (weights : AllWeights k l) (r : waves) :
    3 * strengthAt reader weights r ≤
      size (reads weights (reader r)) ^ 2 + 2 * ‖heightAt reader weights r‖ := by
  have mean := mul_le_mean_cube (sq_nonneg (size (reads weights (reader r))))
    (norm_nonneg (heightAt reader weights r)) (norm_nonneg (heightAt reader weights r))
  have cube := strengthAt_cube reader weights r
  have third : strengthAt reader weights r ≤ (size (reads weights (reader r)) ^ 2 +
      ‖heightAt reader weights r‖ + ‖heightAt reader weights r‖) / 3 := by
    refine le_of_pow_le_pow_left₀ three_ne_zero (by positivity) (le_of_eq_of_le ?_ mean)
    rw [cube]
    ring
  linarith

/-- The volume of the tables of the waves, against the weight decay of the first layer. -/
lemma volume_tableAt_le (weights : AllWeights k l)
    (strength_pos : ∀ r, 0 < strengthAt reader weights r) :
    97 ^ (2 * 96) * volume (∑ r, (((strengthAt reader weights r ^ 3)⁻¹ : ℝ) : ℂ) •
        tableAt reader weights r) ≤
      (97 * thinness (strengthAt reader weights) *
        ((∑ j, firstSquares weights j) / 288) ^ 3) ^ 96 := by
  have h := volume_waveTable_le (waves := waves) (numerators weights) (denominators weights)
    (writes weights) (fun r => reads weights (reader r)) (heightAt reader weights)
    fun r => (strengthAt reader weights r ^ 3)⁻¹
  refine h.trans_eq ?_
  have cost : weightDecay (numerators weights) (writes weights) (denominators weights) =
      ∑ j, firstSquares weights j := sum_congr rfl fun j _ => by rw [firstSquares]; ring
  have thin : ∑ r, (strengthAt reader weights r ^ 3)⁻¹ ^ 2 * (‖heightAt reader weights r‖ ^ 2 *
      size (reads weights (reader r)) ^ 2) = thinness (strengthAt reader weights) :=
    sum_congr rfl fun r _ => by
      rw [← mul_pow, ← strengthAt_cube, sq, mul_assoc,
        inv_mul_cancel₀ (pow_pos (strength_pos r) 3).ne', mul_one]
  rw [cost, thin]

variable [Fintype l]

/-- **The loss near a network whose tables are nearly even, from below**, by one number. All
hypotheses are about the weights themselves. `EndsRest` shows that they hold near a network with
even tables, and `EndsShared` has an example. -/
theorem le_jointLoss_of_near [Nonempty waves] {depth root decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (root_eq : root ^ 6 = 97 * waves.card)
    (rests : decay * (√(864 * waves.card) * root) =
      9312 * waves.card * (3 * (depth ^ 2 * (1 - depth ^ 3))))
    {weights : AllWeights k l}
    (idle : ∀ u ∉ Set.range reader, ∀ index, weights (.inr (u, index)) = 0)
    (aside : ∀ (r : waves) (wave : AddChar (ZMod 97) ℂ), waveAt r ≠ wave →
      ‖∑ pair : Pair, conj (missed reader weights wave pair) *
        layerRead weights (reader r) pair‖ ≤ decay)
    (strength_pos : ∀ r, 0 < strengthAt reader weights r)
    (share_le : ∀ r, evenShare (strengthAt reader weights) r ≤ 2)
    (diagonal_pos : 0 < meanDiagonal
      (meanTable (tableAt reader weights) (strengthAt reader weights)))
    (even : frobeniusSq (unevenness
      (meanTable (tableAt reader weights) (strengthAt reader weights))) ≤ 1 / 16)
    (near : 97 * frobeniusSq (1 - meanTable (tableAt reader weights) (strengthAt reader weights)) ≤
      decay * meanStrength (strengthAt reader weights) / 3)
    (steep : decay * (√(864 * waves.card) * root * levelAt reader weights) * (5 / 576) ≤
      97 * waves.card / 2 * (levelAt reader weights ^ 3) ^ 2) :
    451632 + 9312 * waves.card * well 1 depth (levelAt reader weights) ≤
      jointLoss decay weights := by
  have cost_nonneg : 0 ≤ (∑ j, firstSquares weights j) / 288 :=
    div_nonneg (sum_nonneg fun _ _ => firstSquares_nonneg _ _) (by norm_num)
  have level_pos : 0 < levelAt reader weights := Real.rpow_pos_of_pos diagonal_pos _
  have balanced : Balanced (tableAt reader weights) (strengthAt reader weights)
      ((∑ j, firstSquares weights j) / 288) (levelAt reader weights) root decay :=
    { strength_pos := strength_pos
      share_le := share_le
      level_pos := level_pos
      level_cube := by
        rw [levelAt, ← Real.rpow_natCast, ← Real.rpow_mul diagonal_pos.le]
        norm_num
      even := even
      near := near
      steep := steep
      volume_le := volume_tableAt_le reader weights strength_pos }
  have bowl := balanced.le_cost cost_nonneg decay_nonneg root_eq
  have waveBound := le_jointLoss_of_waves reader decay_nonneg idle aside
  have readers := sum_le_sum fun r (_ : r ∈ univ) => three_strengthAt_le reader weights r
  have readerBound := mul_le_mul_of_nonneg_left readers (by linarith : 0 ≤ decay / 2)
  have first : 288 * ((∑ j, firstSquares weights j) / 288) = ∑ j, firstSquares weights j := by
    ring
  rw [first] at bowl
  simp only [tableAt] at bowl
  have line : 451632 + 9312 * waves.card * well 1 depth (levelAt reader weights) =
      4656 * (97 - waves.card : ℝ) + (9312 * waves.card / 2 * (1 - levelAt reader weights ^ 3) ^ 2 +
        decay * (√(864 * waves.card) * root * levelAt reader weights)) := by
    rw [well]
    linear_combination -(levelAt reader weights) * rests
  rw [line]
  linarith

end Transformer.TwoBases.SelfFound
