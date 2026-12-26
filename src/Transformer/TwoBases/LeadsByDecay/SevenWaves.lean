module

public import Transformer.TwoBases.LeadsByDecay.SevenNumbers
public import Transformer.TwoBases.LeadsByDecay.RealPrice
public import Mathlib.Analysis.SpecialFunctions.Complex.CircleAddChar

/-!
# The waves modulo 7

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. What `Seven` needs of
the characters modulo 7: their real parts to four digits (`isSevenWeights`), and what it means for the volumes
of the waves of a layer that it leads at every pair.

* `one_le_sum_volumes`, for any finite group: `1 ≤ ∑ Re volume · (1 - Re character distance)` at every distance
  that is not zero.
* `three_le_sum_pairs`: modulo 7 the three pairs of opposite waves have together, in the `2/3`-powers, at least
  the volume `2/7` each.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

/-- **What leads ask of the volumes of the waves**, by the mean over a distance and its opposite. -/
lemma one_le_sum_volumes {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {layer : Layer G}
    (leads : layer.Leads univ) {distance : G} (other : distance ≠ 0) :
    1 ≤ ∑ character : AddChar G ℂ, (volumeOf layer character).re * (1 - (character distance).re) := by
  have at_distance (distance : G) (other : distance ≠ 0) :
      (∑ character : AddChar G ℂ, volumeOf layer character * character distance).re + 1 ≤
        (∑ character : AddChar G ℂ, volumeOf layer character).re := by
    have h := leads_iff_scoresByDistance.mp (leads_byWaves leads) (0, 0) (mem_univ _) distance other
    simpa only [scoresByDistance, scores_byWaves_eq_volumes, add_zero, sub_zero, AddChar.map_zero_eq_one,
      mul_one] using h
  have here := at_distance distance other
  have opposite := at_distance (-distance) (neg_ne_zero.mpr other)
  simp only [AddChar.map_neg_eq_conj, Complex.re_sum, Complex.mul_re, Complex.conj_re, Complex.conj_im,
    sum_sub_distrib, mul_neg, sum_neg_distrib] at here opposite
  simp only [mul_sub, mul_one, sum_sub_distrib]
  linarith

/-- The real part of the first wave modulo 7. -/
noncomputable def turn (step : ZMod 7) : ℝ := (ZMod.stdAddChar step : ℂ).re

/-- The character modulo 7 of a frequency. -/
noncomputable def sevenWave (frequency : ZMod 7) : AddChar (ZMod 7) ℂ := ZMod.stdAddChar.mulShift frequency

lemma re_sevenWave (frequency step : ZMod 7) : (sevenWave frequency step).re = turn (frequency * step) := by
  rw [sevenWave, AddChar.mulShift_apply, turn]

lemma sevenWave_injective : Function.Injective sevenWave :=
  AddChar.to_mulShift_inj_of_isPrimitive (ZMod.isPrimitive_stdAddChar 7)

lemma sevenWave_zero : sevenWave 0 = 0 := AddChar.mulShift_zero _

lemma sevenWave_neg (frequency : ZMod 7) : sevenWave (-frequency) = -sevenWave frequency := by
  ext step
  rw [AddChar.neg_apply, sevenWave, sevenWave, AddChar.mulShift_apply, AddChar.mulShift_apply, neg_mul,
    mul_neg]

/-- The seven steps, one after the other. -/
lemma sum_seven {E : Type*} [AddCommMonoid E] (value : ZMod 7 → E) : ∑ step, value step =
    value 0 + value 1 + value 2 + value 3 + value 4 + value 5 + value 6 := Fin.sum_univ_seven value

/-- These are all characters modulo 7. -/
lemma sum_sevenWave (value : AddChar (ZMod 7) ℂ → ℝ) : ∑ character, value character =
    value 0 + ((value (sevenWave 1) + value (-sevenWave 1)) + (value (sevenWave 2) + value (-sevenWave 2)) +
      (value (sevenWave 3) + value (-sevenWave 3))) := by
  have bijective : Function.Bijective sevenWave := (Fintype.bijective_iff_injective_and_card _).mpr
    ⟨sevenWave_injective, (AddChar.card_eq (α := ZMod 7)).symm⟩
  rw [← bijective.sum_comp, ← sevenWave_neg, ← sevenWave_neg, ← sevenWave_neg, ← sevenWave_zero]
  rw [sum_seven, show (-1 : ZMod 7) = 6 by decide, show (-2 : ZMod 7) = 5 by decide,
    show (-3 : ZMod 7) = 4 by decide]
  ring

lemma turn_zero : turn 0 = 1 := by simp [turn]

lemma turn_neg (step : ZMod 7) : turn (-step) = turn step := by
  rw [turn, AddChar.map_neg_eq_conj, Complex.conj_re, turn]

/-- The cosine of the double angle. -/
lemma turn_add_self (step : ZMod 7) : turn (step + step) = 2 * turn step ^ 2 - 1 := by
  have one := Complex.normSq_eq_norm_sq (ZMod.stdAddChar step)
  rw [AddChar.norm_apply, one_pow, Complex.normSq_apply] at one
  rw [turn, AddChar.map_add_eq_mul, Complex.mul_re, turn]
  linarith

/-- The first of them is positive. -/
lemma turn_one_pos : 0 < turn 1 := by
  have value : turn 1 = Real.cos (2 * Real.pi / 7) := by
    have h := ZMod.stdAddChar_coe (N := 7) 1
    rw [Int.cast_one] at h
    rw [turn, h, ← Complex.exp_ofReal_mul_I_re]
    congr 2
    push_cast
    ring
  rw [value]
  exact Real.cos_pos_of_mem_Ioo ⟨by linarith [Real.pi_pos], by linarith [Real.pi_pos]⟩

/-- **The weights of the three sums**, `(2/7) (1 - cos (2 π k / 7))`. -/
lemma isSevenWeights : IsSevenWeights (2 / 7 * (1 - turn 1)) (2 / 7 * (1 - turn 2)) (2 / 7 * (1 - turn 3)) := by
  have two : turn 2 = 2 * turn 1 ^ 2 - 1 := turn_add_self 1
  have three : turn 3 = 4 * turn 1 ^ 3 - 3 * turn 1 := by
    have one := Complex.normSq_eq_norm_sq (ZMod.stdAddChar (1 : ZMod 7))
    rw [AddChar.norm_apply, one_pow, Complex.normSq_apply] at one
    rw [show (3 : ZMod 7) = 1 + 1 + 1 by decide, turn, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul,
      Complex.mul_re, Complex.mul_re, Complex.mul_im, turn]
    linear_combination (-3 * (ZMod.stdAddChar (1 : ZMod 7) : ℂ).re) * one
  have total : 1 + 2 * (turn 1 + turn 2 + turn 3) = 0 := by
    have h := AddChar.sum_eq_zero_iff_ne_zero.mpr (fun same : (ZMod.stdAddChar : AddChar (ZMod 7) ℂ) = 0 =>
      absurd (ZMod.injective_stdAddChar ((DFunLike.congr_fun same 1).trans
        (AddChar.map_zero_eq_one _).symm)) (by decide))
    have real := congrArg Complex.re h
    rw [Complex.re_sum, sum_seven, Complex.zero_re] at real
    change turn 0 + turn 1 + turn 2 + turn 3 + turn 4 + turn 5 + turn 6 = 0 at real
    rw [turn_zero, ← turn_neg 4, ← turn_neg 5, ← turn_neg 6, show (-4 : ZMod 7) = 3 by decide,
      show (-5 : ZMod 7) = 2 by decide, show (-6 : ZMod 7) = 1 by decide] at real
    linarith
  have positive := turn_one_pos
  have quartic : 8 * turn 1 ^ 3 + 4 * turn 1 ^ 2 - 4 * turn 1 - 1 = 0 := by
    linarith
  have low : 0.62348 ≤ turn 1 := by
    by_contra! less
    nlinarith [mul_pos positive positive, mul_nonneg positive.le (sub_nonneg.mpr less.le),
      mul_nonneg (mul_pos positive positive).le (sub_nonneg.mpr less.le)]
  have high : turn 1 ≤ 0.6235 := by
    by_contra! more
    nlinarith [mul_pos positive positive, mul_nonneg positive.le (sub_nonneg.mpr more.le),
      mul_nonneg (mul_pos positive positive).le (sub_nonneg.mpr more.le)]
  have second_low : -0.22255 ≤ turn 2 := by rw [two]; nlinarith
  have second_high : turn 2 ≤ -0.22249 := by rw [two]; nlinarith
  exact ⟨by linarith, by linarith, by linarith, by linarith, by linarith, by linarith, by linarith⟩

/-- **The volumes of a layer modulo 7 that leads by `1` at every pair.** -/
theorem three_le_sum_pairs {layer : Layer (ZMod 7)} (leads : layer.Leads univ) :
    3 ≤ |7 / 2 * ((volumeOf layer (sevenWave 1)).re + (volumeOf layer (-sevenWave 1)).re)| ^ (2 / 3 : ℝ) +
      |7 / 2 * ((volumeOf layer (sevenWave 2)).re + (volumeOf layer (-sevenWave 2)).re)| ^ (2 / 3 : ℝ) +
      |7 / 2 * ((volumeOf layer (sevenWave 3)).re + (volumeOf layer (-sevenWave 3)).re)| ^ (2 / 3 : ℝ) := by
  have row {step : ZMod 7} (other : step ≠ 0) := one_le_sum_volumes leads other
  simp only [sum_sevenWave, AddChar.zero_apply, Complex.one_re, sub_self, mul_zero, zero_add,
    AddChar.neg_apply, AddChar.map_neg_eq_conj, Complex.conj_re, re_sevenWave] at row
  have first := row (step := 1) (by decide)
  have second := row (step := 2) (by decide)
  have third := row (step := 3) (by decide)
  rw [show (1 : ZMod 7) * 2 = 2 by decide, show (2 : ZMod 7) * 2 = -3 by decide,
    show (3 : ZMod 7) * 2 = -1 by decide, turn_neg, turn_neg] at second
  rw [show (1 : ZMod 7) * 3 = 3 by decide, show (2 : ZMod 7) * 3 = -1 by decide,
    show (3 : ZMod 7) * 3 = 2 by decide, turn_neg] at third
  rw [mul_one, mul_one, mul_one] at first
  exact three_le_sum_rpow isSevenWeights (by linarith) (by linarith) (by linarith)

end Transformer.TwoBases.LeadsByDecay
