module

public import Transformer.TwoBases.TablePrice.Real

/-!
# The cheapest clock with real weights

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. On a group of odd order:

* `realClockLayer` writes `Re (character (q - x - c))` as four products of cosines and sines, for
  every character but the trivial one. It costs `(|G| - 1) √(2 |G|)` (`price_realClockLayer`).
* `isLeast_real_clock`: this is the least price of a clock with real weights that leads by `1` at
  some pair, and `isLeast_real_of_all_seen`: that of any layer with real weights that leads by `1`
  at every pair.
* `isLeast_real_readsOnePair`: the price of units that read one pair each is the complex one.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

/-- The real or the imaginary part. -/
def partOf (imaginary : Bool) (value : ℂ) : ℝ := if imaginary then value.im else value.re

/-- What the unit writes that reads the given parts of `x` and `c`. -/
def writtenPart (first second : Bool) (value : ℂ) : ℝ :=
  if first = second then (if first then -value.re else value.re) else value.im

/-- **The cosine of a difference in four products.** -/
lemma sum_parts (first second answer : ℂ) :
    ∑ sides : Bool × Bool, partOf sides.1 first * partOf sides.2 second *
      writtenPart sides.1 sides.2 answer = (answer * conj first * conj second).re := by
  rw [Fintype.sum_prod_type]
  simp only [Fintype.sum_bool, partOf, writtenPart, ite_true, Bool.false_eq_true, ite_false,
    reduceCtorEq, Complex.mul_re, Complex.mul_im, Complex.conj_re, Complex.conj_im]
  ring

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The squares of either part of a character that is not real sum to `|G| / 2`. -/
lemma sum_partOf_sq (odd : Odd (Fintype.card G)) {character : AddChar G ℂ}
    (nontrivial : character ≠ 0) (imaginary : Bool) :
    ∑ x, partOf imaginary (character x) ^ 2 = (Fintype.card G : ℝ) / 2 := by
  have double_ne : character + character ≠ 0 := fun zero =>
    neg_ne_of_odd odd nontrivial (neg_eq_of_add_eq_zero_left zero)
  have double : ∑ x, (character x ^ 2).re = 0 := by
    have h := congrArg Complex.re (AddChar.sum_eq_zero_iff_ne_zero.mpr double_ne)
    rw [Complex.re_sum, Complex.zero_re] at h
    rw [← h]
    exact sum_congr rfl fun x _ => by rw [AddChar.add_apply, sq]
  have term : ∀ x, partOf imaginary (character x) ^ 2 =
      1 / 2 + (if imaginary then -1 / 2 else 1 / 2) * (character x ^ 2).re := fun x => by
    have one : (character x).re * (character x).re + (character x).im * (character x).im = 1 := by
      rw [← Complex.normSq_apply, Complex.normSq_eq_norm_sq, AddChar.norm_apply, one_pow]
    rw [sq (character x), Complex.mul_re]
    cases imaginary <;> simp only [partOf, ite_true, Bool.false_eq_true, ite_false] <;>
      linear_combination (1 / 2) * one
  simp only [term, sum_add_distrib, ← mul_sum, double, sum_const, card_univ, nsmul_eq_mul]
  ring

open Classical in
/-- **The clock with real weights**: four products for each character but the trivial one. -/
noncomputable def realClockLayer (G : Type*) [AddCommGroup G] [Fintype G] : Layer G :=
  .ofUnits (k := AddChar G ℂ × Bool × Bool) (fun unit x => partOf unit.2.1 (unit.1 x))
    (fun unit c => partOf unit.2.2 (unit.1 c)) fun unit q =>
      ((if unit.1 = 0 then 0 else
        (Fintype.card G : ℝ)⁻¹ * writtenPart unit.2.1 unit.2.2 (unit.1 q) : ℝ) : ℂ)

lemma isReal_realClockLayer : (realClockLayer G).IsReal := fun j x => by
  simp [realClockLayer, Layer.ofUnits]

variable [DecidableEq G]

/-- The scores are the label less its mean. -/
lemma scores_realClockLayer (first second answer : G) :
    (realClockLayer G).scores first second answer =
      centered (Pi.single (first + second) 1) answer := by
  classical
  have unit : ∀ character : AddChar G ℂ, ∑ sides : Bool × Bool,
      ((partOf sides.1 (character first) : ℝ) : ℂ) * (partOf sides.2 (character second) : ℝ) *
        ((if character = 0 then 0 else (Fintype.card G : ℝ)⁻¹ *
          writtenPart sides.1 sides.2 (character answer) : ℝ) : ℂ) =
      ((if character = 0 then 0 else
        (Fintype.card G : ℂ)⁻¹ * character (answer - first - second)).re : ℂ) := fun character => by
    split_ifs with trivial
    · simp
    · have h := sum_parts (character first) (character second) (character answer)
      have move : character (answer - first - second) =
          character answer * conj (character first) * conj (character second) := by
        rw [sub_eq_add_neg, sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul,
          AddChar.map_neg_eq_conj, AddChar.map_neg_eq_conj]
      rw [move, ← Complex.ofReal_natCast, ← Complex.ofReal_inv, Complex.re_ofReal_mul, ← h, mul_sum,
        Complex.ofReal_sum]
      refine sum_congr rfl fun sides _ => ?_
      push_cast
      ring
  have total := congrArg Complex.re (sum_nontrivial_characters (answer - first - second))
  rw [Complex.re_sum] at total
  rw [realClockLayer, Layer.scores_ofUnits, Fintype.sum_prod_type]
  simp only [unit]
  rw [← Complex.ofReal_sum, total, if_congr sub_sub_eq_zero rfl rfl, centered_single,
    ← Complex.ofReal_natCast, ← Complex.ofReal_inv]
  split_ifs <;> simp

omit [DecidableEq G] in
open Classical in
/-- The product of the sizes of one unit of the clock with real weights. -/
lemma real_clock_unit_price (odd : Odd (Fintype.card G)) (character : AddChar G ℂ)
    (first second : Bool) :
    size (fun x => ((partOf first (character x) : ℝ) : ℂ)) *
      size (fun c => ((partOf second (character c) : ℝ) : ℂ)) *
      size (fun q => ((if character = 0 then 0 else (Fintype.card G : ℝ)⁻¹ *
        writtenPart first second (character q) : ℝ) : ℂ)) =
    if character = 0 then 0 else √(2 * Fintype.card G : ℝ) / 4 := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  split_ifs with trivial
  · simp [size]
  · have half : ∀ side, size (fun x => ((partOf side (character x) : ℝ) : ℂ)) =
        √(Fintype.card G / 2 : ℝ) := fun side => by
      simp only [size, Complex.norm_real, Real.norm_eq_abs, sq_abs, sum_partOf_sq odd trivial]
    have written : ∀ q, ‖(((Fintype.card G : ℝ)⁻¹ *
        writtenPart first second (character q) : ℝ) : ℂ)‖ ^ 2 =
        ((Fintype.card G : ℝ)⁻¹) ^ 2 * partOf (first != second) (character q) ^ 2 := fun q => by
      rw [Complex.norm_real, Real.norm_eq_abs, sq_abs, mul_pow]
      cases first <;> cases second <;> simp [writtenPart, partOf]
    have out : size (fun q => (((Fintype.card G : ℝ)⁻¹ *
        writtenPart first second (character q) : ℝ) : ℂ)) =
        (Fintype.card G : ℝ)⁻¹ * √(Fintype.card G / 2 : ℝ) := by
      rw [size, sum_congr rfl fun q _ => written q, ← mul_sum, sum_partOf_sq odd trivial,
        Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity)]
    have double : √(2 * Fintype.card G : ℝ) = 2 * √(Fintype.card G / 2 : ℝ) := by
      rw [show (2 * Fintype.card G : ℝ) = 2 ^ 2 * (Fintype.card G / 2) by ring,
        Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]
    have square := Real.mul_self_sqrt (show (0 : ℝ) ≤ Fintype.card G / 2 by positivity)
    rw [half, half, out, double, square]
    field_simp
    norm_num

omit [DecidableEq G] in
/-- **The clock with real weights costs `(|G| - 1) √(2 |G|)`.** -/
theorem price_realClockLayer (odd : Odd (Fintype.card G)) :
    (realClockLayer G).price = (Fintype.card G - 1) * √(2 * Fintype.card G : ℝ) := by
  classical
  rw [realClockLayer, Layer.price_ofUnits, Fintype.sum_prod_type]
  simp only [real_clock_unit_price odd, sum_const, card_univ, Fintype.card_prod, Fintype.card_bool]
  rw [← smul_sum, sum_nontrivial_const, nsmul_eq_mul]
  push_cast
  ring

lemma leads_realClockLayer (seen : Finset (G × G)) : (realClockLayer G).Leads seen :=
  fun pair _ answer wrong => by
    simp only [scores_realClockLayer, re_centered_single, wrong, ite_false, ite_true]
    linarith

lemma isClock_realClockLayer : (realClockLayer G).IsClock :=
  ⟨centered (Pi.single 0 1), fun x c q => by
    rw [scores_realClockLayer, centered_single, centered_single,
      if_congr sub_sub_eq_zero rfl rfl]⟩

/-- **With real weights and every pair seen, the clock is the cheapest of all layers**, at
`(|G| - 1) √(2 |G|)`, on a group of odd order. -/
theorem isLeast_real_of_all_seen (odd : Odd (Fintype.card G)) :
    IsLeast (Layer.price '' {layer : Layer G | layer.Leads univ ∧ layer.IsReal})
      ((Fintype.card G - 1) * √(2 * Fintype.card G : ℝ)) := by
  refine ⟨⟨realClockLayer G, ⟨leads_realClockLayer univ, isReal_realClockLayer⟩,
    price_realClockLayer odd⟩, ?_⟩
  rintro _ ⟨layer, ⟨leads, real⟩, rfl⟩
  exact leads.real_price_ge real odd

/-- **The least price of a clock with real weights** that leads by `1` at some pair. -/
theorem isLeast_real_clock (odd : Odd (Fintype.card G)) {seen : Finset (G × G)}
    (nonempty : seen.Nonempty) :
    IsLeast (Layer.price '' {layer : Layer G | layer.Leads seen ∧ layer.IsClock ∧ layer.IsReal})
      ((Fintype.card G - 1) * √(2 * Fintype.card G : ℝ)) := by
  refine ⟨⟨realClockLayer G, ⟨leads_realClockLayer seen, isClock_realClockLayer,
    isReal_realClockLayer⟩, price_realClockLayer odd⟩, ?_⟩
  rintro _ ⟨layer, ⟨leads, clock, real⟩, rfl⟩
  exact (clock.leads_univ nonempty leads).real_price_ge real odd

/-- **The least price of units with real weights that read one pair each** is that with complex
ones. Other units may have the same scores for less (`exists_same_scores_real`). -/
theorem isLeast_real_readsOnePair (seen : Finset (G × G)) :
    IsLeast
      (Layer.price '' {layer : Layer G | layer.Leads seen ∧ layer.ReadsOnePair ∧ layer.IsReal})
      (√(1 - 1 / (Fintype.card G : ℝ)) * #seen) := by
  refine ⟨⟨tableLayer seen, ⟨leads_tableLayer seen, readsOnePair_tableLayer seen,
    isReal_tableLayer seen⟩, price_tableLayer seen⟩, ?_⟩
  rintro _ ⟨layer, ⟨leads, table, -⟩, rfl⟩
  exact leads.onePair_price_ge table

example := price_realClockLayer (G := ZMod 5) (by rw [ZMod.card]; decide)

example := (leads_realClockLayer (univ : Finset (ZMod 5 × ZMod 5))).real_price_ge
  isReal_realClockLayer (by rw [ZMod.card]; decide)

end Transformer.TwoBases.TablePrice
