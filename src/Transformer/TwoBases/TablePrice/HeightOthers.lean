module

public import Transformer.TwoBases.TablePrice.HeightAbove

/-!
# With real weights the cheapest layer of a height need not be a clock

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E: "The clock wins because it is
cheaper". From the height of the clock on, the least price of a layer that leads by `1` at the seen
pairs is that of a clock with larger scores (`HeightAbove.lean`). With complex weights no other
layer is as cheap (`isClock_of_price_of_height`). With real weights others are.

* `waveUnit`: one unit that multiplies the cosines of one character at `x`, at `c` and at the
  candidate. For its price it lifts the answers, all pairs together, by as much as a clock does
  (`sum_lift_waveUnit`, `price_waveUnit`). Its scores are no clock: a clock with real weights has
  four such units for each character, and what is no clock in them cancels only in their sum.
* `exists_least_price_not_isClock`: so at each height above that of the clock some layer with real
  weights has the least price, leads by `1` at every pair and is no clock.

So with real weights the least price of a height does not tell a clock from other scores, once the
height is above that of the clock for the lead at the seen pairs. Those here are right at every
pair, and at the height of the clock itself nothing is said.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- One unit of three cosines of one character. -/
noncomputable def waveUnit (character : AddChar G ℂ) : Layer G :=
  .ofUnits (k := Unit) (fun _ x => ((character x).re : ℂ)) (fun _ c => ((character c).re : ℂ))
    fun _ q => ((character q).re : ℂ)

omit [Fintype G] in
lemma scores_waveUnit (character : AddChar G ℂ) (x c q : G) : (waveUnit character).scores x c q =
    ((character x).re * (character c).re * (character q).re : ℝ) := by
  simp [waveUnit, Layer.scores_ofUnits]

omit [Fintype G] in
lemma isReal_waveUnit (character : AddChar G ℂ) : (waveUnit character).IsReal := fun j x => by
  simp [waveUnit, Layer.ofUnits]

variable {character : AddChar G ℂ}

lemma sum_re_sq (odd : Odd (Fintype.card G)) (nontrivial : character ≠ 0) :
    ∑ x, (character x).re ^ 2 = (Fintype.card G : ℝ) / 2 := by
  simpa [partOf] using sum_partOf_sq odd nontrivial false

/-- The cosines and the sines of a character do not meet. -/
lemma sum_re_mul_im (odd : Odd (Fintype.card G)) (nontrivial : character ≠ 0) :
    ∑ x, (character x).re * (character x).im = 0 := by
  have double_ne : character + character ≠ 0 := fun zero =>
    neg_ne_of_odd odd nontrivial (neg_eq_of_add_eq_zero_left zero)
  have h := congrArg Complex.im (AddChar.sum_eq_zero_iff_ne_zero.mpr double_ne)
  rw [Complex.im_sum, Complex.zero_im] at h
  have twice : ∑ x, 2 * ((character x).re * (character x).im) = 0 := by
    rw [← h]
    refine sum_congr rfl fun x _ => ?_
    rw [AddChar.add_apply, Complex.mul_im]
    ring
  rw [← mul_sum] at twice
  linarith

/-- **What the unit lifts all answers by**: a quarter of the pairs. -/
lemma sum_lift_waveUnit (odd : Odd (Fintype.card G)) (nontrivial : character ≠ 0) :
    ∑ pair, (waveUnit character).lift pair = (Fintype.card G : ℝ) ^ 2 / 4 := by
  have none : ∑ q, ((character q).re : ℂ) = 0 := by
    have h := congrArg Complex.re (AddChar.sum_eq_zero_iff_ne_zero.mpr nontrivial)
    rw [Complex.re_sum, Complex.zero_re] at h
    rw [← Complex.ofReal_sum, h, Complex.ofReal_zero]
  have mean : ∀ x c, ∑ q, (waveUnit character).scores x c q = 0 := fun x c => by
    simp only [scores_waveUnit, Complex.ofReal_mul, ← mul_sum, none, mul_zero]
  have lift : ∀ x c, (waveUnit character).lift (x, c) =
      (character x).re ^ 2 * (character c).re ^ 2 -
        (character x).re * (character x).im * ((character c).re * (character c).im) := fun x c => by
    rw [Layer.lift, centered, mean, zero_div, sub_zero, scores_waveUnit, Complex.ofReal_re,
      AddChar.map_add_eq_mul, Complex.mul_re]
    ring
  simp only [Fintype.sum_prod_type, lift, sum_sub_distrib, ← mul_sum, ← sum_mul,
    sum_re_sq odd nontrivial, sum_re_mul_im odd nontrivial]
  ring

lemma price_waveUnit (odd : Odd (Fintype.card G)) (nontrivial : character ≠ 0) :
    (waveUnit character).price = Fintype.card G / 2 * √(Fintype.card G / 2 : ℝ) := by
  have half : size (fun x => ((character x).re : ℂ)) = √(Fintype.card G / 2 : ℝ) := by
    simp only [size, Complex.norm_real, Real.norm_eq_abs, sq_abs, sum_re_sq odd nontrivial]
  rw [waveUnit, Layer.price_ofUnits]
  simp only [half, univ_unique, sum_singleton]
  rw [Real.mul_self_sqrt (by positivity)]

/-- Somewhere the cosine of a character is neither `1` nor `-1`. -/
lemma exists_re_sq_ne_one (odd : Odd (Fintype.card G)) (nontrivial : character ≠ 0) :
    ∃ x, (character x).re ^ 2 ≠ 1 := by
  by_contra! one
  have h := sum_re_sq odd nontrivial
  simp only [one, sum_const, card_univ, nsmul_eq_mul, mul_one] at h
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  linarith

variable [DecidableEq G]

/-- **With real weights a layer of the least price at its height need not be a clock.** At every
height above `1 - 1 / |G|`, that of the clock that leads by `1`, some layer with real weights leads
by `1` at every pair, costs what `isLeast_real_price_of_height` has as the least, and its scores are
no function of `q - x - c`. The group has odd order.

It is a clock beside one wave unit, and it is right at every pair. That a layer of this price can be
wrong at a hidden pair is not said, and nothing is said of the height `1 - 1 / |G|` itself. -/
theorem exists_least_price_not_isClock [Nontrivial G] (odd : Odd (Fintype.card G)) {height : ℝ}
    (higher : 1 - 1 / (Fintype.card G : ℝ) < height) :
    ∃ layer : Layer G, layer.IsReal ∧ layer.Leads univ ∧ ¬ layer.IsClock ∧
      ∑ pair, layer.lift pair = (Fintype.card G : ℝ) ^ 2 * height ∧
      layer.price = Fintype.card G * √(2 * Fintype.card G : ℝ) * height := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have : Nontrivial (AddChar G ℂ) := by
    rw [← Fintype.one_lt_card_iff_nontrivial, AddChar.card_eq]
    exact Fintype.one_lt_card
  obtain ⟨character, nontrivial⟩ := exists_ne (0 : AddChar G ℂ)
  obtain ⟨positive, -⟩ := one_le_factor higher.le
  have height_pos := positive.trans higher
  set gain := height / (1 - 1 / (Fintype.card G : ℝ)) with gain_def
  have gain_gt : 1 < gain := (one_lt_div positive).mpr higher
  set part := (gain - 1) / (gain + 8 * height) with part_def
  have part_pos : 0 < part := div_pos (by linarith) (by linarith)
  have part_le : part ≤ 1 := (div_le_one (by linarith)).mpr (by linarith)
  have part_eq : part * (gain + 8 * height) = gain - 1 := div_mul_cancel₀ _ (by linarith)
  have double : √(2 * Fintype.card G : ℝ) = 2 * √(Fintype.card G / 2 : ℝ) := by
    rw [show (2 * Fintype.card G : ℝ) = 2 ^ 2 * (Fintype.card G / 2) by ring,
      Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]
  refine ⟨((realClockLayer G).times gain).mix ((waveUnit character).times (4 * height)) part,
    (isReal_realClockLayer.times _).mix ((isReal_waveUnit _).times _) _, ?_, ?_, ?_, ?_⟩
  · intro pair _ answer wrong
    have small : ∀ x, |(character x).re| ≤ 1 := fun x =>
      (Complex.abs_re_le_norm _).trans_eq (AddChar.norm_apply _ _)
    have unit : ∀ q, |(character pair.1).re * (character pair.2).re * (character q).re| ≤ 1 :=
      fun q => by
        rw [abs_mul, abs_mul]
        simpa using mul_le_mul (mul_le_mul (small pair.1) (small pair.2) (abs_nonneg _) zero_le_one)
          (small q) (abs_nonneg _) (by norm_num)
    simp only [Layer.scores_mix, Layer.scores_times, scores_realClockLayer, scores_waveUnit,
      Complex.add_re, Complex.re_ofReal_mul, Complex.ofReal_re, re_centered_single, ite_true,
      ite_eq_right wrong]
    have low := (abs_le.mp (unit (pair.1 + pair.2))).1
    have high := (abs_le.mp (unit answer)).2
    have scaled := mul_le_mul_of_nonneg_left (sub_le_sub high low)
      (mul_nonneg part_pos.le (by linarith : (0 : ℝ) ≤ 4 * height))
    linarith
  · rintro ⟨clock, value⟩
    obtain ⟨x, other⟩ := exists_re_sq_ne_one odd nontrivial
    have same := (value 0 0 0).trans ((congrArg clock (by abel)).trans (value x (-x) 0).symm)
    have h := congrArg Complex.re same
    simp only [Layer.scores_mix, Layer.scores_times, scores_realClockLayer, scores_waveUnit,
      Complex.add_re, Complex.re_ofReal_mul, Complex.ofReal_re, add_neg_cancel, add_zero,
      AddChar.map_zero_eq_one, Complex.one_re, AddChar.map_neg_eq_conj, Complex.conj_re] at h
    refine other (mul_left_cancel₀ (mul_pos part_pos (mul_pos four_pos height_pos)).ne' ?_)
    linarith
  · rw [Layer.sum_lift_mix, Layer.sum_lift_of_scores (gain := gain) fun x c q => by
      rw [Layer.scores_times, scores_realClockLayer], gain_def, div_mul_cancel₀ _ positive.ne']
    rw [Layer.sum_lift_times, sum_lift_waveUnit odd nontrivial]
    ring
  · rw [Layer.price_mix _ _ part_pos.le part_le, Layer.price_times _ (by linarith),
      Layer.price_times _ (by linarith), price_realClockLayer odd, price_waveUnit odd nontrivial,
      double, show (Fintype.card G : ℝ) - 1 = Fintype.card G * (1 - 1 / (Fintype.card G : ℝ)) by
        field_simp]
    linear_combination (1 - part) * Fintype.card G * (2 * √(Fintype.card G / 2 : ℝ)) *
      (div_mul_cancel₀ height positive.ne')

/-- The witness: modulo 5, at twice the height of the clock. -/
example : ∃ layer : Layer (ZMod 5), layer.IsReal ∧ layer.Leads univ ∧ ¬ layer.IsClock ∧
    layer.price = 5 * √(2 * 5) * (8 / 5) := by
  have : Nontrivial (ZMod 5) := ⟨0, 1, by decide⟩
  obtain ⟨layer, real, leads, other, -, price⟩ := exists_least_price_not_isClock (G := ZMod 5)
    (height := 8 / 5) (by rw [ZMod.card]; decide) (by rw [ZMod.card]; norm_num)
  rw [ZMod.card] at price
  exact ⟨layer, real, leads, other, by exact_mod_cast price⟩

end Transformer.TwoBases.TablePrice
