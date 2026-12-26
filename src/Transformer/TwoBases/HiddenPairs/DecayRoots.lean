module

public import Transformer.TwoBases.HiddenPairs.DecayMisfit
public import Transformer.TwoBases.HiddenPairs.Irregular

/-!
# The steps for the cost at a given weight decay

Source: the bookkeeping of `DecayExcess`, for the ordinary weight decay on the layers of
`experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*.

* `roots_bounds`: the square and the cube of the sixth root of `1 - lost`, to the second order in `lost`,
  for a share `lost` of at most a tenth. Here `lost` is the share of an answer that is hidden.
* `excess_bound`: what these give for all answers together.
* `unitRoot_sq_le`: a unit cannot be much larger than those of the clock, for the levels of `DecayLevels`
  leave nothing to pay for it.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

/-- The roots of a number a share `lost` below another one, to the second order. -/
lemma roots_bounds {base root lost : ℝ} (base_nonneg : 0 ≤ base) (root_nonneg : 0 ≤ root)
    (lost_nonneg : 0 ≤ lost) (lost_le : lost ≤ 1 / 10) (power : root ^ 6 = base ^ 6 * (1 - lost)) :
    base ^ 3 * (1 - lost / 2 - lost ^ 2 / 7) ≤ root ^ 3 ∧
      root ^ 3 ≤ base ^ 3 * (1 - lost / 2 - lost ^ 2 / 8) ∧
        base ^ 2 * (1 - lost / 3 - lost ^ 2 / 8) ≤ root ^ 2 := by
  have cube_nonneg := pow_nonneg base_nonneg 3
  have six_nonneg := pow_nonneg base_nonneg 6
  have square_nonneg := sq_nonneg lost
  have square_le : lost ^ 2 ≤ lost / 10 := by nlinarith
  refine ⟨?_, ?_, ?_⟩
  · refine le_of_sq_le_sq ?_ (pow_nonneg root_nonneg 3)
    have inner : (1 - lost / 2 - lost ^ 2 / 7) ^ 2 ≤ 1 - lost := by
      nlinarith [mul_nonneg square_nonneg (sub_nonneg.mpr lost_le), mul_nonneg square_nonneg
        (sub_nonneg.mpr square_le)]
    calc _ = base ^ 6 * (1 - lost / 2 - lost ^ 2 / 7) ^ 2 := by ring
      _ ≤ base ^ 6 * (1 - lost) := mul_le_mul_of_nonneg_left inner six_nonneg
      _ = _ := by rw [← power]; ring
  · refine le_of_sq_le_sq ?_ (mul_nonneg cube_nonneg (by linarith))
    have inner : 1 - lost ≤ (1 - lost / 2 - lost ^ 2 / 8) ^ 2 := by
      nlinarith [pow_nonneg lost_nonneg 3, pow_nonneg lost_nonneg 4]
    calc _ = base ^ 6 * (1 - lost) := by rw [← power]; ring
      _ ≤ base ^ 6 * (1 - lost / 2 - lost ^ 2 / 8) ^ 2 := mul_le_mul_of_nonneg_left inner six_nonneg
      _ = _ := by ring
  · refine le_of_pow_le_pow_left₀ three_ne_zero (sq_nonneg root) ?_
    have inner : (1 - lost / 3 - lost ^ 2 / 8) ^ 3 ≤ 1 - lost := by
      have third_nonneg : 0 ≤ (lost / 3 + lost ^ 2 / 8) ^ 3 := by positivity
      have expand : (1 - lost / 3 - lost ^ 2 / 8) ^ 3 = 1 - lost - lost ^ 2 * (1 / 24 - lost / 4 -
          3 * lost ^ 2 / 64) - (lost / 3 + lost ^ 2 / 8) ^ 3 := by ring
      rw [expand]
      nlinarith [mul_nonneg square_nonneg (show 0 ≤ 1 / 24 - lost / 4 - 3 * lost ^ 2 / 64 by nlinarith)]
    calc _ = base ^ 6 * (1 - lost / 3 - lost ^ 2 / 8) ^ 3 := by ring
      _ ≤ base ^ 6 * (1 - lost) := mul_le_mul_of_nonneg_left inner six_nonneg
      _ = _ := by rw [← power]; ring

/-- The arithmetic of the excess: `lost` is the share of all hidden pairs, `squares` the sum of the
squares of the shares of the answers. -/
lemma excess_bound {lost squares more : ℝ} (lost_nonneg : 0 ≤ lost) (squares_nonneg : 0 ≤ squares)
    (squares_le : squares ≤ lost ^ 2) (squares_small : squares ≤ lost / 10) (more_nonneg : 0 ≤ more) :
    -(lost / 2) - squares / 8 + 3 / 2 * (1 + (lost / 2 + squares / 7 + more) / 2) *
        (more + lost / 3 + squares / 8) ≤
      lost ^ 2 / 5 + more * (3 / 2 + 3 / 4 * (lost + more)) := by
  have first : (lost / 2 + squares / 7) * (lost / 3 + squares / 8) ≤
      (36 / 70 * lost) * (83 / 240 * lost) :=
    mul_le_mul (by linarith) (by linarith) (by positivity) (by positivity)
  have second : more * (lost / 2 + squares / 7 + (lost / 3 + squares / 8)) ≤ more * lost :=
    mul_le_mul_of_nonneg_left (by linarith) more_nonneg
  nlinarith

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {k : Type*} [Fintype k]
  {left right out : k → G → ℂ} {seen : Finset (G × G)}

omit [DecidableEq G] in
lemma card_rpow_three_halves :
    (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) = √(Fintype.card G) * Fintype.card G := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  refine mul_left_cancel₀ (Real.sqrt_pos.mpr card_pos).ne' (sqrt_mul_rpow.trans ?_)
  rw [← mul_assoc, Real.mul_self_sqrt card_pos.le, sq]

omit [AddCommGroup G] [DecidableEq G] in
lemma sum_second_order (share : G → ℝ) (first second : ℝ) :
    ∑ z, (1 - share z / first - share z ^ 2 / second) =
      Fintype.card G - (∑ z, share z) / first - (∑ z, share z ^ 2) / second := by
  simp only [sum_sub_distrib, ← sum_div, sum_const, card_univ, nsmul_eq_mul, mul_one]

/-- A unit cannot be much larger than those of the clock: what it has too much is missing elsewhere. -/
lemma unitRoot_sq_le (few : ∀ z, 10 * #(hiddenOn seen 2 z) ≤ Fintype.card G) {base : ℝ}
    (base_pos : 0 < base) (root_le : ∀ z, answerRoot seen z ≤ base) (left right out : k → G → ℂ)
    (j : k) : base * unitRoot left right out j ^ 2 ≤ base * ∑ i, unitRoot left right out i ^ 2 +
      base ^ 3 - (1 - lostPart seen left right out) * ∑ z, answerRoot seen z ^ 3 := by
  classical
  have levels := levels_of_misfit few left right out (base ^ 3) (by positivity)
  rw [sum_congr rfl fun z _ => min_eq_left (pow_le_pow_left₀ (answerRoot_nonneg seen z) (root_le z) 3)]
    at levels
  have cut (i : k) : min (unitRoot left right out i ^ 3) (base ^ 3) ≤
      base * min (unitRoot left right out i ^ 2) (base ^ 2) := by
    have nonneg := unitRoot_nonneg left right out i
    rcases le_total (unitRoot left right out i) base with small | large
    · rw [min_eq_left (pow_le_pow_left₀ nonneg small 2)]
      refine (min_le_left _ _).trans ?_
      nlinarith [sq_nonneg (unitRoot left right out i)]
    · rw [min_eq_right (pow_le_pow_left₀ base_pos.le large 2)]
      exact (min_le_right _ _).trans_eq (by ring)
  have rest : ∑ i, min (unitRoot left right out i ^ 2) (base ^ 2) ≤
      base ^ 2 + (∑ i, unitRoot left right out i ^ 2 - unitRoot left right out j ^ 2) := by
    rw [← add_sum_erase univ _ (mem_univ j),
      ← add_sum_erase univ (fun i => unitRoot left right out i ^ 2) (mem_univ j), add_sub_cancel_left]
    exact add_le_add (min_le_right _ _) (sum_le_sum fun i _ => min_le_left _ _)
  have total := levels.trans ((sum_le_sum fun i _ => cut i).trans_eq (mul_sum _ _ _).symm)
  have scaled := mul_le_mul_of_nonneg_left rest base_pos.le
  nlinarith

/-! ## The witnesses -/

/-- The witness of `roots_bounds`: nothing is lost. -/
example := roots_bounds (base := 1) (root := 1) (lost := 0) zero_le_one zero_le_one le_rfl
  (by norm_num) (by norm_num)

/-- The witness of `excess_bound`: one pair of a tenth of an answer. -/
example := excess_bound (lost := 1 / 10) (squares := 1 / 100) (more := 1) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num)

/-- The witness of `unitRoot_sq_le`: modulo 11 the pair `(0, 0)` is hidden, for any layer. -/
example (left right out : Fin 3 → ZMod 11 → ℂ) := unitRoot_sq_le (few_hidden_eleven 2) (base := 2)
  two_pos (fun z => by
    refine le_of_pow_le_pow_left₀ three_ne_zero zero_le_two ?_
    rw [answerRoot_cube, Real.sqrt_le_iff]
    have count := (card_filter_le (onLine 2 z)
      (· ∈ ({((0 : ZMod 11), (0 : ZMod 11))}ᶜ : Finset _))).trans_eq (card_onLine 2 z)
    rw [ZMod.card] at count
    have real : (#(seenOn {((0 : ZMod 11), (0 : ZMod 11))}ᶜ 2 z) : ℝ) ≤ 11 := by exact_mod_cast count
    exact ⟨by norm_num, real.trans (by norm_num)⟩) left right out 0

end Transformer.TwoBases.HiddenPairs
