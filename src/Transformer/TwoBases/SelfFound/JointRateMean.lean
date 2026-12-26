module

public import Transformer.TwoBases.SelfFound.SizeThree
public import Mathlib.Algebra.Order.Chebyshev
public import Mathlib.Algebra.BigOperators.Fin

/-!
# Six numbers with a given sum

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`. This file is about real numbers.

A score is a sum of products of six weights, one from each of the six tables of the network. Its
derivatives have products of five and of four sizes of tables, with one or two sizes of a direction
in the place of the others.

* `sum_five_le`, `sum_four_le`: the sums of the products of five, and of four, of six nonnegative
  numbers are largest when the numbers are equal (Maclaurin).
* `first_order_le`, `second_order_le`: so the first derivative is at most `√6 * mean ^ (5 / 2)`
  times the size of the direction and the second at most `5 * mean ^ 2` times its square, where
  `mean` is a sixth of the sum of the squared sizes of the six tables.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset

/-- Two numbers may be replaced by their mean: no product falls. -/
lemma mul_le_mean_sq (x y : ℝ) : x * y ≤ ((x + y) / 2) ^ 2 := by nlinarith [sq_nonneg (x - y)]

/-- The pair products of three nonnegative numbers. -/
lemma pairs_le_mean {x y z : ℝ} : x * y + y * z + z * x ≤ 3 * ((x + y + z) / 3) ^ 2 := by
  nlinarith [sq_nonneg (x - y), sq_nonneg (y - z), sq_nonneg (z - x)]

/-- **Products of five of six numbers** with a given sum are largest for equal numbers. -/
lemma sum_five_le {a b c d e f : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) (hd : 0 ≤ d)
    (he : 0 ≤ e) (hf : 0 ≤ f) :
    b * c * d * e * f + a * c * d * e * f + a * b * d * e * f + a * b * c * e * f +
        a * b * c * d * f + a * b * c * d * e ≤ 6 * ((a + b + c + d + e + f) / 6) ^ 5 := by
  set x := (a + b) / 2 with x_eq
  set y := (c + d) / 2 with y_eq
  set z := (e + f) / 2 with z_eq
  have hx : 0 ≤ x := by positivity
  have hy : 0 ≤ y := by positivity
  have hz : 0 ≤ z := by positivity
  have first := mul_le_mean_sq a b
  have second := mul_le_mean_sq c d
  have third := mul_le_mean_sq e f
  have total : (a + b + c + d + e + f) / 6 = (x + y + z) / 3 := by ring
  set mean := (x + y + z) / 3 with mean_eq
  have mean_nonneg : 0 ≤ mean := by positivity
  calc _ = 2 * x * ((c * d) * (e * f)) + 2 * y * ((a * b) * (e * f)) +
        2 * z * ((a * b) * (c * d)) := by rw [x_eq, y_eq, z_eq]; ring
    _ ≤ 2 * x * (y ^ 2 * z ^ 2) + 2 * y * (x ^ 2 * z ^ 2) + 2 * z * (x ^ 2 * y ^ 2) := by
        gcongr
    _ = 2 * (x * y * z) * (x * y + y * z + z * x) := by ring
    _ ≤ 2 * mean ^ 3 * (3 * mean ^ 2) := by
        gcongr
        · exact mul_le_mean_cube hx hy hz
        · exact pairs_le_mean
    _ = _ := by rw [total]; ring

/-- **Products of four of six numbers** with a given sum are largest for equal numbers. -/
lemma sum_four_le {a b c d e f : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) (hd : 0 ≤ d)
    (he : 0 ≤ e) (hf : 0 ≤ f) :
    c * d * e * f + b * d * e * f + b * c * e * f + b * c * d * f + b * c * d * e +
        a * d * e * f + a * c * e * f + a * c * d * f + a * c * d * e + a * b * e * f +
        a * b * d * f + a * b * d * e + a * b * c * f + a * b * c * e + a * b * c * d ≤
      15 * ((a + b + c + d + e + f) / 6) ^ 4 := by
  set x := (a + b) / 2 with x_eq
  set y := (c + d) / 2 with y_eq
  set z := (e + f) / 2 with z_eq
  have hx : 0 ≤ x := by positivity
  have hy : 0 ≤ y := by positivity
  have hz : 0 ≤ z := by positivity
  have first := mul_le_mean_sq a b
  have second := mul_le_mean_sq c d
  have third := mul_le_mean_sq e f
  have total : (a + b + c + d + e + f) / 6 = (x + y + z) / 3 := by ring
  set mean := (x + y + z) / 3 with mean_eq
  have mean_nonneg : 0 ≤ mean := by positivity
  calc _ = (c * d) * (e * f) + (a * b) * (e * f) + (a * b) * (c * d) + 4 * x * y * (e * f) +
        4 * x * z * (c * d) + 4 * y * z * (a * b) := by rw [x_eq, y_eq, z_eq]; ring
    _ ≤ y ^ 2 * z ^ 2 + x ^ 2 * z ^ 2 + x ^ 2 * y ^ 2 + 4 * x * y * z ^ 2 + 4 * x * z * y ^ 2 +
        4 * y * z * x ^ 2 := by gcongr
    _ = (x * y + y * z + z * x) ^ 2 + 2 * (x * y * z) * (x + y + z) := by ring
    _ ≤ (3 * mean ^ 2) ^ 2 + 2 * mean ^ 3 * (3 * mean) := by
        have : x + y + z = 3 * mean := by rw [mean_eq]; ring
        rw [this]
        gcongr
        · exact pairs_le_mean
        · exact mul_le_mean_cube hx hy hz
    _ = _ := by rw [total]; ring

example := sum_five_le (a := 1) (b := 2) (c := 3) (d := 4) (e := 5) (f := 6) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

example := sum_four_le (a := 1) (b := 2) (c := 3) (d := 4) (e := 5) (f := 6) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

/-- The sizes of six factors, where those in `changed` belong to a direction. -/
def mixedSizes (sizes speeds : Fin 6 → ℝ) (changed : Finset (Fin 6)) (slot : Fin 6) : ℝ :=
  if slot ∈ changed then speeds slot else sizes slot

/-- The six ways to change one factor. -/
lemma sum_card_one (value : Finset (Fin 6) → ℝ) : ∑ changed with #changed = 1, value changed =
    value {0} + value {1} + value {2} + value {3} + value {4} + value {5} := by
  rw [show ({changed | #changed = 1} : Finset (Finset (Fin 6))) =
    {{0}, {1}, {2}, {3}, {4}, {5}} by decide]
  repeat rw [sum_insert (by decide)]
  rw [sum_singleton]
  ring

/-- The fifteen ways to change two factors. -/
lemma sum_card_two (value : Finset (Fin 6) → ℝ) : ∑ changed with #changed = 2, value changed =
    value {0, 1} + value {0, 2} + value {0, 3} + value {0, 4} + value {0, 5} + value {1, 2} +
      value {1, 3} + value {1, 4} + value {1, 5} + value {2, 3} + value {2, 4} + value {2, 5} +
      value {3, 4} + value {3, 5} + value {4, 5} := by
  rw [show ({changed | #changed = 2} : Finset (Finset (Fin 6))) =
    {{0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}, {1, 2}, {1, 3}, {1, 4}, {1, 5}, {2, 3}, {2, 4},
      {2, 5}, {3, 4}, {3, 5}, {4, 5}} by decide]
  repeat rw [sum_insert (by decide)]
  rw [sum_singleton]
  ring

/-- A product with some factors changed splits into the changed ones and the others. -/
lemma prod_mixedSizes (sizes speeds : Fin 6 → ℝ) (changed : Finset (Fin 6)) :
    ∏ slot, mixedSizes sizes speeds changed slot =
      (∏ slot, mixedSizes 1 speeds changed slot) * ∏ slot, mixedSizes sizes 1 changed slot := by
  rw [← prod_mul_distrib]
  refine prod_congr rfl fun slot _ => ?_
  unfold mixedSizes
  split_ifs <;> simp

/-- **The first derivative of a product of six factors**, in sizes. -/
lemma first_order_le (sizes speeds : Fin 6 → ℝ) :
    (∑ changed with #changed = 1, ∏ slot, mixedSizes sizes speeds changed slot) ^ 2 ≤
      6 * ((∑ slot, sizes slot ^ 2) / 6) ^ 5 * ∑ slot, speeds slot ^ 2 := by
  rw [sum_congr rfl fun changed _ => prod_mixedSizes sizes speeds changed]
  refine (sum_mul_sq_le_sq_mul_sq _ _ _).trans ?_
  rw [mul_comm]
  refine mul_le_mul ?_ (le_of_eq ?_) (sum_nonneg fun _ _ => sq_nonneg _) (by positivity)
  · have h := sum_five_le (sq_nonneg (sizes 0)) (sq_nonneg (sizes 1)) (sq_nonneg (sizes 2))
      (sq_nonneg (sizes 3)) (sq_nonneg (sizes 4)) (sq_nonneg (sizes 5))
    rw [sum_card_one, Fin.sum_univ_six]
    refine le_trans (le_of_eq ?_) h
    simp [Fin.prod_univ_six, mixedSizes]
    ring
  · rw [sum_card_one]
    simp [Fin.sum_univ_six, mixedSizes]

/-- **The second derivative of a product of six factors**, in sizes. The sum has every pair of
factors once, so the second derivative is twice the sum. -/
lemma second_order_le (sizes speeds : Fin 6 → ℝ) :
    2 * ∑ changed with #changed = 2, ∏ slot, mixedSizes sizes speeds changed slot ≤
      5 * ((∑ slot, sizes slot ^ 2) / 6) ^ 2 * ∑ slot, speeds slot ^ 2 := by
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [sum_congr rfl fun changed _ => prod_mixedSizes sizes speeds changed]
  rw [mul_pow]
  refine (mul_le_mul_of_nonneg_left (sum_mul_sq_le_sq_mul_sq _ _ _) (by norm_num)).trans ?_
  have others : ∑ changed : Finset (Fin 6) with #changed = 2,
      (∏ slot, mixedSizes sizes 1 changed slot) ^ 2 ≤
        15 * ((∑ slot, sizes slot ^ 2) / 6) ^ 4 := by
    have h := sum_four_le (sq_nonneg (sizes 0)) (sq_nonneg (sizes 1)) (sq_nonneg (sizes 2))
      (sq_nonneg (sizes 3)) (sq_nonneg (sizes 4)) (sq_nonneg (sizes 5))
    rw [sum_card_two, Fin.sum_univ_six]
    refine le_trans (le_of_eq ?_) h
    simp [Fin.prod_univ_six, mixedSizes]
    ring
  have pairs : ∑ changed : Finset (Fin 6) with #changed = 2,
      (∏ slot, mixedSizes 1 speeds changed slot) ^ 2 ≤ 5 / 12 * (∑ slot, speeds slot ^ 2) ^ 2 := by
    have h := sq_sum_le_card_mul_sum_sq (s := (univ : Finset (Fin 6)))
      (f := fun slot => speeds slot ^ 2)
    rw [sum_card_two]
    simp only [Fin.sum_univ_six, card_univ, Fintype.card_fin, Nat.cast_ofNat] at h ⊢
    simp [Fin.prod_univ_six, mixedSizes]
    linarith
  calc _ ≤ 2 ^ 2 * (5 / 12 * (∑ slot, speeds slot ^ 2) ^ 2 *
        (15 * ((∑ slot, sizes slot ^ 2) / 6) ^ 4)) := by
        gcongr
    _ = _ := by ring

end Transformer.TwoBases.SelfFound
