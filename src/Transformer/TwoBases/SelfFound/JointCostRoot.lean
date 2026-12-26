module

public import Transformer.TwoBases.SelfFound.JointRateLine
public import Transformer.TwoBases.SelfFound.SizeTwoLeast

/-!
# The size of each function in the cheapest network, and a root

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `cheapestSquare`: the number `(97 * 96) ^ (1 / 6)`. The squares of all weights of a network that
  reproduces the labels add up to at least `582` times it (`least_decay_two_layers`).
* `labelTable_mul_shiftFrame`: the labels take the functions of `shiftFrame` to orthogonal ones.
* `root_le_of_pow`: a bound of a volume, turned into one of the sum of the squares. `JointCost` uses
  it.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

/-- The squared size that each function of each of the `97 + 97` units has in the cheapest network
that reproduces the labels (`even_of_least_decay`). -/
noncomputable def cheapestSquare : ℝ := (97 * 96 : ℝ) ^ (1 / 6 : ℝ)

lemma cheapestSquare_pow : cheapestSquare ^ 6 = 9312 := root_six

lemma cheapestSquare_pos : 0 < cheapestSquare := by
  unfold cheapestSquare
  positivity

lemma cheapestSquare_mem : 4586 / 1000 < cheapestSquare ∧ cheapestSquare < 4587 / 1000 := by
  constructor
  · refine lt_of_pow_lt_pow_left₀ 6 cheapestSquare_pos.le ?_
    rw [cheapestSquare_pow]
    norm_num
  · refine lt_of_pow_lt_pow_left₀ 6 (by norm_num) ?_
    rw [cheapestSquare_pow]
    norm_num

/-- The labels take the functions of `shiftFrame` to those of the quotients. -/
lemma labelTable_mul_shiftFrame : labelTable * shiftFrame =
    Matrix.of fun (pair : Pair) quotient =>
      if pair.1 / (pair.2 : ZMod 97) = quotient then (97 : ℂ) else 0 := by
  ext pair quotient
  have entry (c q : ZMod 97) : labelTable pair (c, q) =
      if q = pair.1 / (pair.2 : ZMod 97) + c then 1 else 0 := rfl
  rw [Matrix.mul_apply, Fintype.sum_prod_type]
  simp only [entry, shiftFrame, of_apply]
  have inner (c : ZMod 97) : ∑ q, (if q = pair.1 / (pair.2 : ZMod 97) + c then (1 : ℂ) else 0) *
      (if q = quotient + c then 1 else 0) =
        if pair.1 / (pair.2 : ZMod 97) = quotient then 1 else 0 := by
    rw [sum_eq_single (pair.1 / (pair.2 : ZMod 97) + c) (fun q _ differs => by simp [differs])
      (by simp)]
    simp
  simp only [inner, sum_const, card_univ, ZMod.card, nsmul_eq_mul]
  norm_num

/-- The numbers behind `squares_ge`: what the bound of a volume says of the root. -/
lemma root_le_of_pow {count : ℕ} (count_ne : count ≠ 0) {root total share off : ℝ}
    (root_nonneg : 0 ≤ root) (total_nonneg : 0 ≤ total) (share_pos : 0 < share)
    (share_le : share ≤ 1) (off_nonneg : 0 ≤ off)
    (bound : share ^ 6 * (root ^ 6) ^ count ≤
      ((total / (6 * count)) ^ 6) ^ count * ((1 + off) ^ 2) ^ count) :
    6 * count * root * (1 - off / 3) - 6 * root * (1 / share - 1) ≤ total := by
  have count_pos : (0 : ℝ) < count := by exact_mod_cast Nat.pos_of_ne_zero count_ne
  set mean := total / (6 * count) with mean_eq
  have mean_nonneg : 0 ≤ mean := by positivity
  set extra := (1 / share - 1) / count with extra_eq
  have extra_nonneg : 0 ≤ extra :=
    div_nonneg (sub_nonneg.mpr ((one_le_div share_pos).mpr share_le)) count_pos.le
  have cube : (1 + off) ^ 2 ≤ (1 + off / 3) ^ 6 := by
    have : 1 + off ≤ (1 + off / 3) ^ 3 := by nlinarith [pow_nonneg off_nonneg 3, sq_nonneg off]
    calc (1 + off) ^ 2 ≤ ((1 + off / 3) ^ 3) ^ 2 := by gcongr
      _ = _ := by ring
  have shares : 1 ≤ share ^ 6 * ((1 + extra) ^ 6) ^ count := by
    have h := one_add_mul_le_pow (show (-2 : ℝ) ≤ extra by linarith) count
    have whole : 1 + count * extra = 1 / share := by rw [extra_eq]; field_simp; ring
    rw [whole, div_le_iff₀ share_pos] at h
    calc (1 : ℝ) = 1 ^ 6 := (one_pow 6).symm
      _ ≤ ((1 + extra) ^ count * share) ^ 6 := by gcongr
      _ = _ := by rw [mul_pow, ← pow_mul, ← pow_mul, mul_comm count 6, mul_comm]
  have power : (root ^ 6) ^ count ≤ (((1 + extra) * (1 + off / 3) * mean) ^ 6) ^ count := by
    calc (root ^ 6) ^ count = 1 * (root ^ 6) ^ count := (one_mul _).symm
      _ ≤ share ^ 6 * ((1 + extra) ^ 6) ^ count * (root ^ 6) ^ count := by gcongr
      _ = ((1 + extra) ^ 6) ^ count * (share ^ 6 * (root ^ 6) ^ count) := by ring
      _ ≤ ((1 + extra) ^ 6) ^ count * ((mean ^ 6) ^ count * ((1 + off) ^ 2) ^ count) := by gcongr
      _ ≤ ((1 + extra) ^ 6) ^ count * ((mean ^ 6) ^ count * ((1 + off / 3) ^ 6) ^ count) := by
          gcongr
      _ = _ := by rw [← mul_pow, ← mul_pow, ← mul_pow, ← mul_pow]; ring_nf
  have less := le_of_pow_le_pow_left₀ (by norm_num : (6 : ℕ) ≠ 0) (by positivity)
    (le_of_pow_le_pow_left₀ count_ne (by positivity) power)
  have total_eq : total = 6 * count * mean := by rw [mean_eq]; field_simp
  have left_eq : 6 * count * root * (1 - off / 3) - 6 * root * (1 / share - 1) =
      6 * count * (root * (1 - off / 3 - extra)) := by rw [extra_eq]; field_simp
  rw [left_eq, total_eq]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  rcases le_or_gt (1 - off / 3 - extra) 0 with low | high
  · exact (mul_nonpos_of_nonneg_of_nonpos root_nonneg low).trans mean_nonneg
  · calc root * (1 - off / 3 - extra) ≤ (1 + extra) * (1 + off / 3) * mean *
          (1 - off / 3 - extra) := mul_le_mul_of_nonneg_right less high.le
      _ = (1 + extra) * (1 + off / 3) * (1 - off / 3 - extra) * mean := by ring
      _ ≤ 1 * mean := by
          refine mul_le_mul_of_nonneg_right ?_ mean_nonneg
          have := div_nonneg off_nonneg zero_le_three
          nlinarith [mul_nonneg this extra_nonneg, sq_nonneg (off / 3), sq_nonneg extra,
            mul_nonneg (mul_nonneg this extra_nonneg) (add_nonneg this extra_nonneg)]
      _ = mean := one_mul _

end Transformer.TwoBases.SelfFound
