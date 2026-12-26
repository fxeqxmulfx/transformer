module

public import Transformer.TwoBases.TablePrice.Decay
public import Transformer.TwoBases.TablePrice.Lower

/-!
# Weights of both signs: the seen pairs for, the hidden pairs against

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. Give every seen pair the weight
`1` and every hidden pair the weight `-1` (`sign`). What a unit gets out of the pairs so weighed
compares what it lifts the answers of the seen pairs and of the hidden ones by.

* `sum_norm_sq_meeting`: the squares of the sums over the pairs with one answer, sorted by the shift
  between the two pairs `(x, c)` and `(x - shift, c + shift)` with that answer.
* `IsSpread seen limit`: at no shift but zero do the products of the weights of two such pairs give
  two functions of size one more than `limit`. For all pairs alike they give them `|G|`.
* `norm_sign_pairing_le`: then a unit gets at most `√(1 + limit)` times its sizes.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- **Sums over the pairs with one answer, sorted by the shift between two of them.** -/
lemma sum_norm_sq_meeting (table : G → G → ℂ) :
    ((∑ answer, ‖∑ x, table x (answer - x)‖ ^ 2 : ℝ) : ℂ) =
      ∑ shift, ∑ x, ∑ c, table x c * conj (table (x - shift) (c + shift)) := by
  calc _ = ∑ answer, ∑ x, ∑ y, table x (answer - x) * conj (table y (answer - y)) := by
        push_cast
        refine sum_congr rfl fun answer _ => ?_
        rw [← Complex.mul_conj', map_sum, sum_mul_sum]
    _ = ∑ x, ∑ c, ∑ shift, table x c * conj (table (x - shift) (c + shift)) := by
        rw [Finset.sum_comm]
        refine sum_congr rfl fun x _ => ?_
        rw [← Equiv.sum_comp (Equiv.addLeft x)]
        refine sum_congr rfl fun c _ => ?_
        rw [← Equiv.sum_comp (Equiv.subLeft x)]
        refine sum_congr rfl fun shift _ => ?_
        simp only [Equiv.coe_addLeft, Equiv.subLeft_apply, add_sub_cancel_left]
        rw [show x + c - (x - shift) = c + shift by abel]
    _ = _ := by
        rw [Finset.sum_comm]
        rw [sum_congr rfl fun c _ => Finset.sum_comm, Finset.sum_comm]
        exact sum_congr rfl fun shift _ => Finset.sum_comm

variable [DecidableEq G]

/-- The weight `1` on every seen pair and `-1` on every hidden one. -/
def sign (seen : Finset (G × G)) (pair : G × G) : ℝ := if pair ∈ seen then 1 else -1

omit [AddCommGroup G] [Fintype G] in
lemma sign_mul_self (seen : Finset (G × G)) (pair : G × G) :
    sign seen pair * sign seen pair = 1 := by
  unfold sign
  split_ifs <;> norm_num

/-- **The hidden pairs are spread out**: at each shift but zero, the products of the weights of the
pairs `(x, c)` and `(x - shift, c + shift)`, which have the same answer, give two functions of `x`
and of `c` at most `limit` times the mean of the squares of their sizes. -/
def IsSpread (seen : Finset (G × G)) (limit : ℝ) : Prop :=
  ∀ shift : G, shift ≠ 0 → ∀ left right : G → ℂ,
    ‖∑ x, ∑ c, ((sign seen (x, c) * sign seen (x - shift, c + shift) : ℝ) : ℂ) *
      (left x * right c)‖ ≤ limit * ((size left ^ 2 + size right ^ 2) / 2)

omit [AddCommGroup G] [DecidableEq G] in
lemma size_fourth (function : G → ℂ) :
    size function ^ 4 = (∑ x, ‖function x‖ ^ 2) * ∑ x, ‖function x‖ ^ 2 := by
  rw [← size_sq_eq_sum]
  ring

omit [DecidableEq G] in
/-- The products of a function with its shifts have together the fourth power of its size. -/
lemma sum_size_shift_sq (function : G → ℂ) :
    ∑ shift, size (fun x => function x * conj (function (x - shift))) ^ 2 = size function ^ 4 := by
  rw [size_fourth, sum_mul_sum]
  simp only [size_sq_eq_sum, norm_mul, RCLike.norm_conj, mul_pow]
  rw [Finset.sum_comm]
  refine sum_congr rfl fun x _ => ?_
  exact Equiv.sum_comp (Equiv.subLeft x) fun y => ‖function x‖ ^ 2 * ‖function y‖ ^ 2

omit [DecidableEq G] in
lemma sum_size_shift_add_sq (function : G → ℂ) :
    ∑ shift, size (fun c => function c * conj (function (c + shift))) ^ 2 = size function ^ 4 := by
  rw [← sum_size_shift_sq function, ← Equiv.sum_comp (Equiv.neg G)]
  simp only [Equiv.neg_apply, ← sub_eq_add_neg]

/-- What two functions give the pairs with one answer, weighed by the signs. -/
lemma sum_norm_sq_sign_le {seen : Finset (G × G)} {limit : ℝ} (limit_nonneg : 0 ≤ limit)
    (spread : IsSpread seen limit) (left right : G → ℂ) :
    ∑ answer, ‖∑ x, (sign seen (x, answer - x) : ℂ) * (left x * right (answer - x))‖ ^ 2 ≤
      size left ^ 2 * size right ^ 2 + limit * ((size left ^ 4 + size right ^ 4) / 2) := by
  set part : G → ℂ := fun shift => ∑ x, ∑ c,
    ((sign seen (x, c) * sign seen (x - shift, c + shift) : ℝ) : ℂ) *
      ((left x * conj (left (x - shift))) * (right c * conj (right (c + shift)))) with part_def
  have sorted := sum_norm_sq_meeting fun x c => (sign seen (x, c) : ℂ) * (left x * right c)
  have same : ∑ shift, part shift = ∑ shift, ∑ x, ∑ c, (sign seen (x, c) : ℂ) *
      (left x * right c) * conj ((sign seen (x - shift, c + shift) : ℂ) *
        (left (x - shift) * right (c + shift))) := by
    refine sum_congr rfl fun shift _ => sum_congr rfl fun x _ => sum_congr rfl fun c _ => ?_
    simp only [map_mul, Complex.conj_ofReal]
    push_cast
    ring
  rw [← same, ← add_sum_erase univ part (mem_univ (0 : G))] at sorted
  have none : part 0 = ((size left ^ 2 * size right ^ 2 : ℝ) : ℂ) := by
    simp only [part_def, sub_zero, add_zero, sign_mul_self, Complex.ofReal_one, one_mul,
      Complex.mul_conj']
    rw [size_sq_eq_sum, size_sq_eq_sum, sum_mul_sum]
    push_cast
    rfl
  have rest : ‖∑ shift ∈ univ.erase 0, part shift‖ ≤
      limit * ((size left ^ 4 + size right ^ 4) / 2) := by
    calc _ ≤ ∑ shift ∈ univ.erase (0 : G), limit *
          ((size (fun x => left x * conj (left (x - shift))) ^ 2 +
            size (fun c => right c * conj (right (c + shift))) ^ 2) / 2) :=
          (norm_sum_le _ _).trans (sum_le_sum fun shift member =>
            spread shift (ne_of_mem_erase member) _ _)
      _ ≤ ∑ shift, limit * ((size (fun x => left x * conj (left (x - shift))) ^ 2 +
            size (fun c => right c * conj (right (c + shift))) ^ 2) / 2) :=
          sum_le_univ_sum_of_nonneg fun shift => by positivity
      _ = _ := by
          rw [← mul_sum, ← sum_div, sum_add_distrib, sum_size_shift_sq, sum_size_shift_add_sq]
  have total := congrArg norm sorted
  rw [Complex.norm_real, Real.norm_of_nonneg (sum_nonneg fun _ _ => sq_nonneg _)] at total
  rw [total]
  refine (norm_add_le _ _).trans (add_le_add (le_of_eq ?_) rest)
  rw [none, Complex.norm_real, Real.norm_of_nonneg (by positivity)]

/-- **A unit gets at most `√(1 + limit)` times its sizes out of the signed pairs.** -/
theorem norm_sign_pairing_le {seen : Finset (G × G)} {limit : ℝ} (limit_nonneg : 0 ≤ limit)
    (spread : IsSpread seen limit) (left right out : G → ℂ) :
    ‖weighedPairing (sign seen) left right out‖ ≤
      √(1 + limit) * (size left * size right * size out) := by
  -- for functions of size one
  have unit : ∀ left right : G → ℂ, size left = 1 → size right = 1 →
      ‖weighedPairing (sign seen) left right out‖ ≤ √(1 + limit) * size out :=
    fun left right left_one right_one => by
      have h := Transformer.Grokking.FlatSpectrum.norm_sum_star_mul_le univ (fun answer =>
        star (∑ x, (sign seen (x, answer - x) : ℂ) * (left x * right (answer - x)))) out
      simp only [star_star, norm_star] at h
      rw [weighedPairing_eq_sum]
      refine h.trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt ?_) (zero_le_size out))
      refine (sum_norm_sq_sign_le limit_nonneg spread left right).trans_eq ?_
      rw [left_one, right_one]
      ring
  by_cases left_zero : left = 0
  · simp [left_zero, weighedPairing, size]
  by_cases right_zero : right = 0
  · simp [right_zero, weighedPairing, size]
  have left_pos := (zero_le_size left).lt_of_ne' (size_ne_zero.mpr left_zero)
  have right_pos := (zero_le_size right).lt_of_ne' (size_ne_zero.mpr right_zero)
  have h := unit (fun x => (((size left)⁻¹ : ℝ) : ℂ) * left x)
    (fun c => (((size right)⁻¹ : ℝ) : ℂ) * right c)
    (by rw [Layer.smul_size _ (inv_pos.mpr left_pos).le, inv_mul_cancel₀ left_pos.ne'])
    (by rw [Layer.smul_size _ (inv_pos.mpr right_pos).le, inv_mul_cancel₀ right_pos.ne'])
  have scaled : weighedPairing (sign seen) (fun x => (((size left)⁻¹ : ℝ) : ℂ) * left x)
      (fun c => (((size right)⁻¹ : ℝ) : ℂ) * right c) out =
        (((size left)⁻¹ * (size right)⁻¹ : ℝ) : ℂ) *
          weighedPairing (sign seen) left right out := by
    simp only [weighedPairing, mul_sum]
    exact sum_congr rfl fun pair _ => by push_cast; ring
  rw [scaled, norm_mul, Complex.norm_real, Real.norm_of_nonneg (by positivity), ← mul_inv,
    inv_mul_le_iff₀ (by positivity)] at h
  exact h.trans_eq (by ring)

end Transformer.TwoBases.TablePrice
