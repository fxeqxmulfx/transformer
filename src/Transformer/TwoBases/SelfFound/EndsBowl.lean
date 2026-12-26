module

public import Transformer.TwoBases.SelfFound.EndsMean
public import Transformer.TwoBases.SelfFound.EndsScalar

/-!
# The bowl around a network whose first layer serves several waves

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`).

* `Balanced`: what is asked of the tables, of the strengths and of the first layer. All of it is
  true at weights with even tables and stays true near them (`EndsRest`).
* `Balanced.le_cost`: then the error at the waves and the weight decay are together at least a
  function of one number, the level of the mean table.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {waves : Finset (ZMod 97)ˣ} {table : waves → Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ}
  {strength : waves → ℝ}

/-- **What is asked near weights with even tables.** `cost` is a 288th part of the weight decay of
the first layer and `level` the third root of the mean diagonal of the mean table. -/
structure Balanced (table : waves → Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ) (strength : waves → ℝ)
    (cost level root decay : ℝ) : Prop where
  strength_pos : ∀ r, 0 < strength r
  /-- No reader has more than two equal shares. -/
  share_le : ∀ r, evenShare strength r ≤ 2
  level_pos : 0 < level
  level_cube : level ^ 3 = meanDiagonal (meanTable table strength)
  /-- The mean table is nearly a multiple of the identity. -/
  even : frobeniusSq (unevenness (meanTable table strength)) ≤ 1 / 16
  /-- The mean table is near the identity itself. -/
  near : 97 * frobeniusSq (1 - meanTable table strength) ≤ decay * meanStrength strength / 3
  /-- What uneven tables win in weight decay is less than their error. -/
  steep : decay * (√(864 * waves.card) * root * level) * (5 / 576) ≤
    97 * waves.card / 2 * (level ^ 3) ^ 2
  /-- What the volume of the tables costs the first layer. -/
  volume_le : 97 ^ (2 * 96) * volume (∑ r, (((strength r ^ 3)⁻¹ : ℝ) : ℂ) • table r) ≤
    (97 * thinness strength * cost ^ 3) ^ 96

/-- **The bowl.** The error at the waves and the weight decay of both layers, from below. -/
theorem Balanced.le_cost [Nonempty waves] {cost level root decay : ℝ} (cost_nonneg : 0 ≤ cost)
    (decay_nonneg : 0 ≤ decay) (root_eq : root ^ 6 = 97 * waves.card)
    (balanced : Balanced table strength cost level root decay) :
    9312 * waves.card / 2 * (1 - level ^ 3) ^ 2 + decay * (√(864 * waves.card) * root * level) ≤
      97 / 2 * ∑ r, frobeniusSq (1 - table r) +
        decay / 2 * (288 * cost + ∑ r, 3 * strength r) := by
  have thin := thinness_pos balanced.strength_pos
  have card_pos := card_waves_pos (waves := waves)
  have mean_pos := meanStrength_pos balanced.strength_pos
  have mean_cube := meanStrength_cube balanced.strength_pos
  have card : Fintype.card (ZMod 97)ˣ = 96 := card_nonzero
  have diagonal_pos : 0 < meanDiagonal (meanTable table strength) := by
    rw [← balanced.level_cube]; exact pow_pos balanced.level_pos 3
  have close := balanced.near
  have slope := balanced.steep
  set mean := meanStrength strength with hmean
  set rest := frobeniusSq (unevenness (meanTable table strength)) with hrest
  have rest_nonneg : 0 ≤ rest := frobeniusSq_nonneg _
  set uneven := ∑ r, (evenShare strength r - 1) ^ 2 with huneven
  have uneven_nonneg : 0 ≤ uneven := sum_nonneg fun _ _ => sq_nonneg _
  -- the first layer
  have low := le_volume_of_near diagonal_pos balanced.even
  rw [card, ← balanced.level_cube] at low
  have scaled : volume (∑ r, (((strength r ^ 3)⁻¹ : ℝ) : ℂ) • table r) =
      (thinness strength ^ 2) ^ 96 * volume (meanTable table strength) := by
    have back : ∑ r, (((strength r ^ 3)⁻¹ : ℝ) : ℂ) • table r =
        ((thinness strength : ℝ) : ℂ) • meanTable table strength := by
      rw [meanTable, smul_smul, mul_inv_cancel₀ (Complex.ofReal_ne_zero.mpr thin.ne'), one_smul]
    rw [back, volume_square, volume_square, det_smul, card, norm_mul, norm_pow, Complex.norm_real,
      Real.norm_of_nonneg thin.le]
    ring
  have product : 97 * thinness strength * ((level ^ 3) ^ 2 / (1 + 5 / 96 * rest)) ≤ cost ^ 3 := by
    have h := balanced.volume_le
    rw [scaled] at h
    have power : (97 ^ 2 * thinness strength ^ 2 * ((level ^ 3) ^ 2 / (1 + 5 / 96 * rest))) ^ 96 ≤
        (97 * thinness strength * cost ^ 3) ^ 96 := by
      refine le_trans (le_of_eq_of_le ?_ (mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left low (by positivity)) (by positivity))) h
      push_cast
      rw [mul_pow, mul_pow, ← pow_mul, mul_assoc]
    have h := le_of_pow_le_pow_left₀ (by norm_num) (by positivity) power
    have scale_pos : 0 < 97 * thinness strength := by positivity
    refine le_of_mul_le_mul_left (le_of_eq_of_le ?_ h) scale_pos
    ring
  have cube : root ^ 6 * level ^ 6 / (1 + 6 * (5 / 576 * rest)) ≤ (cost * mean) ^ 3 := by
    rw [mul_pow, mean_cube, root_eq]
    calc _ = 97 * thinness strength * ((level ^ 3) ^ 2 / (1 + 5 / 96 * rest)) *
          (waves.card / thinness strength) := by field_simp; ring
      _ ≤ _ := mul_le_mul_of_nonneg_right product (by positivity)
  have reach := level_le_mul (by positivity) (by linarith [balanced.even]) (by positivity) cube
  have means := mean_le cost_nonneg mean_pos.le card_pos.le reach
  -- the second layer
  have strengths := sum_strength_le (strength := strength) (share := evenShare strength) mean_pos
    balanced.strength_pos (fun r => by
      rw [evenShare, ← mean_cube, mul_assoc,
        inv_mul_cancel₀ (pow_pos (balanced.strength_pos r) 3).ne', mul_one])
    balanced.share_le (by rw [sum_evenShare balanced.strength_pos, Fintype.card_coe])
  rw [Fintype.card_coe] at strengths
  -- the error
  have error := frobeniusSq_one_sub_meanTable_le (table := table) balanced.strength_pos
  have split := frobeniusSq_one_sub diagonal_pos.ne'
  rw [card, ← balanced.level_cube] at split
  have spare := mul_nonneg uneven_nonneg (sub_nonneg.mpr close)
  have steep := mul_nonneg rest_nonneg (sub_nonneg.mpr slope)
  have firstCost := mul_le_mul_of_nonneg_left means (by linarith : 0 ≤ decay / 2)
  have secondCost := mul_le_mul_of_nonneg_left strengths (by linarith : 0 ≤ 3 * decay / 2)
  rw [← mul_sum]
  push_cast at split
  rw [split] at error spare
  linarith

/-- One wave with the identity as its table, strength `1` and weight decay `1`. The cost of the
first layer is the least that the volume allows. -/
example := Balanced.le_cost (waves := {1}) (table := fun _ => 1) (strength := fun _ => 1)
  (cost := 97 ^ (1 / 3 : ℝ)) (level := 1) (root := 97 ^ (1 / 6 : ℝ)) (decay := 1)
  (by positivity) zero_le_one
  (by rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num)]; norm_num)
  (by
    have card : Fintype.card (ZMod 97)ˣ = 96 := card_nonzero
    have thin : thinness (fun _ : ({1} : Finset (ZMod 97)ˣ) => (1 : ℝ)) = 1 := by simp [thinness]
    have mean : meanTable (fun _ : ({1} : Finset (ZMod 97)ˣ) => (1 : Matrix (ZMod 97)ˣ _ ℂ))
        (fun _ => 1) = 1 := by simp [meanTable, thin]
    have diagonal : meanDiagonal (1 : Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ) = 1 := by
      simp [meanDiagonal, card]
    have strength : meanStrength (fun _ : ({1} : Finset (ZMod 97)ˣ) => (1 : ℝ)) = 1 := by
      simp [meanStrength, thin]
    exact
      { strength_pos := fun _ => one_pos
        share_le := fun _ => by simp [evenShare, thin]
        level_pos := one_pos
        level_cube := by rw [mean, diagonal, one_pow]
        even := by rw [mean, unevenness, diagonal]; simp [frobeniusSq]
        near := by rw [mean, strength]; simp [frobeniusSq]
        steep := by
          have root : (97 : ℝ) ^ (1 / 6 : ℝ) ≤ 97 :=
            (Real.rpow_le_rpow_of_exponent_le (by norm_num) (by norm_num)).trans_eq
              (Real.rpow_one 97)
          have wide : √(864 * (({1} : Finset (ZMod 97)ˣ).card : ℝ)) ≤ 30 := by
            rw [Real.sqrt_le_left (by norm_num)]; norm_num
          have := mul_le_mul wide root (by positivity) (by norm_num)
          rw [card_singleton] at this ⊢
          norm_num at this ⊢
          linarith
        volume_le := by
          have cube : ((97 : ℝ) ^ (1 / 3 : ℝ)) ^ 3 = 97 := by
            rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num)]; norm_num
          have total : ∑ _r : ({1} : Finset (ZMod 97)ˣ), ((((1 : ℝ) ^ 3)⁻¹ : ℝ) : ℂ) •
              (1 : Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ) = 1 := by simp
          rw [total, thin, cube, volume_square, det_one, norm_one, one_pow, mul_one, mul_one,
            pow_mul]
          norm_num })

end Transformer.TwoBases.SelfFound
