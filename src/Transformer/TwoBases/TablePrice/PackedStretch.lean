module

public import Transformer.TwoBases.TablePrice.PackedPower

/-!
# The bound of `PackedPower.lean` for functions on the remainders modulo 97

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.

* `size_table_le`: if `powerExcess table ≤ 97 · limit ^ 16`, a function of mean zero on the rows of
  the table comes out at most `limit` times as large on its columns.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

section Stretch

variable {G : Type*} [Fintype G]

/-- **One squaring**: what a matrix stretches a function by, against what the products of its rows
stretch it by. -/
lemma stretch_sq_le {H : Type*} [Fintype H] (matrix : G → H → ℝ) (function : G → ℂ) :
    (∑ place, ‖∑ x, (matrix x place : ℂ) * function x‖ ^ 2) ^ 2 ≤
      size function ^ 2 * ∑ y, ‖∑ x, ((∑ place, matrix x place * matrix y place : ℝ) : ℂ) *
        function x‖ ^ 2 := by
  have value : ((∑ place, ‖∑ x, (matrix x place : ℂ) * function x‖ ^ 2 : ℝ) : ℂ) =
      ∑ y, star (function y) * ∑ x, ((∑ place, matrix x place * matrix y place : ℝ) : ℂ) *
        function x := by
    calc _ = ∑ place, ∑ y, ∑ x, star (function y) * ((matrix x place * matrix y place : ℝ) : ℂ) *
          function x := by
          push_cast
          refine sum_congr rfl fun place _ => ?_
          rw [← Complex.conj_mul', map_sum, sum_mul_sum]
          refine sum_congr rfl fun y _ => sum_congr rfl fun x _ => ?_
          rw [map_mul, Complex.conj_ofReal, Complex.star_def]
          ring
      _ = _ := by
          rw [Finset.sum_comm]
          refine sum_congr rfl fun y _ => ?_
          rw [Finset.sum_comm, mul_sum]
          refine sum_congr rfl fun x _ => ?_
          push_cast
          rw [sum_mul, mul_sum]
          exact sum_congr rfl fun place _ => by ring
  have h := Transformer.Grokking.FlatSpectrum.norm_sum_star_mul_le univ function fun y =>
    ∑ x, ((∑ place, matrix x place * matrix y place : ℝ) : ℂ) * function x
  rw [← value, Complex.norm_real, Real.norm_of_nonneg (sum_nonneg fun _ _ => sq_nonneg _)] at h
  refine (pow_le_pow_left₀ (sum_nonneg fun _ _ => sq_nonneg _) h 2).trans_eq ?_
  rw [mul_pow, Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _),
    Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _), size_sq_eq_sum]

end Stretch

/-- A sum over the remainders is one over the numbers below 97. -/
lemma sum_val {M : Type*} [AddCommMonoid M] (value : ℕ → M) :
    ∑ x : ZMod 97, value x.val = ∑ number ∈ range 97, value number :=
  Fin.sum_univ_eq_sum_range value 97

lemma cast_square (table : ℕ → ℕ → ℕ) (x y : ZMod 97) :
    ∑ place : ZMod 97, (table x.val place.val : ℝ) * table y.val place.val =
      square table x.val y.val := by
  rw [square, ← sum_val fun place => table x.val place * table y.val place]
  push_cast
  rfl

lemma square_comm (table : ℕ → ℕ → ℕ) (row other : ℕ) :
    square table row other = square table other row :=
  sum_congr rfl fun _ _ => mul_comm _ _

/-- **One squaring** of a table of natural numbers. -/
lemma stretch_table_le (table : ℕ → ℕ → ℕ) (function : ZMod 97 → ℂ) :
    (∑ place : ZMod 97, ‖∑ x : ZMod 97, (table x.val place.val : ℂ) * function x‖ ^ 2) ^ 2 ≤
      size function ^ 2 * ∑ place : ZMod 97,
        ‖∑ x : ZMod 97, (square table x.val place.val : ℂ) * function x‖ ^ 2 := by
  have h := stretch_sq_le (fun x place : ZMod 97 => (table x.val place.val : ℝ)) function
  simp only [cast_square, Complex.ofReal_natCast] at h
  exact h

/-- What a symmetric table stretches a function of mean zero by, from its entries alone. -/
lemma stretch_entries_le {table : ℕ → ℕ → ℕ} (symmetric : ∀ row other,
    table row other = table other row) {function : ZMod 97 → ℂ} (mean : ∑ x, function x = 0) :
    97 * ∑ place : ZMod 97, ‖∑ x : ZMod 97, (table x.val place.val : ℂ) * function x‖ ^ 2 ≤
      ((∑ row ∈ range 97, (97 * ∑ other ∈ range 97, table row other ^ 2 -
        (∑ other ∈ range 97, table row other) ^ 2) : ℕ) : ℝ) * size function ^ 2 := by
  have same : centered function = function := by
    funext x
    simp [centered, mean]
  rw [← sum_val fun row => 97 * ∑ other ∈ range 97, table row other ^ 2 -
    (∑ other ∈ range 97, table row other) ^ 2, Nat.cast_sum, mul_sum, sum_mul]
  refine sum_le_sum fun place _ => ?_
  have h := norm_sum_mul_centered_sq_le (fun x : ZMod 97 => (table x.val place.val : ℝ)) function
  rw [same, ZMod.card] at h
  simp only [Complex.ofReal_natCast] at h
  have squares : ∑ x : ZMod 97, (table x.val place.val : ℝ) ^ 2 =
      ((∑ other ∈ range 97, table place.val other ^ 2 : ℕ) : ℝ) := by
    rw [← sum_val fun other => table place.val other ^ 2]
    push_cast
    exact sum_congr rfl fun x _ => by rw [symmetric]
  have total : ∑ x : ZMod 97, (table x.val place.val : ℝ) =
      ((∑ other ∈ range 97, table place.val other : ℕ) : ℝ) := by
    rw [← sum_val fun other => table place.val other]
    push_cast
    exact sum_congr rfl fun x _ => by rw [symmetric]
  rw [squares, total] at h
  have cut : (97 : ℝ) * ((∑ other ∈ range 97, table place.val other ^ 2 : ℕ) : ℝ) -
      ((∑ other ∈ range 97, table place.val other : ℕ) : ℝ) ^ 2 ≤
        ((97 * ∑ other ∈ range 97, table place.val other ^ 2 -
          (∑ other ∈ range 97, table place.val other) ^ 2 : ℕ) : ℝ) := by
    rw [sub_le_iff_le_add]
    exact_mod_cast le_tsub_add
  refine le_trans ?_ (mul_le_mul_of_nonneg_right cut (sq_nonneg _))
  have scaled := mul_le_mul_of_nonneg_left h (by norm_num : (0 : ℝ) ≤ 97)
  refine scaled.trans_eq ?_
  push_cast
  ring

/-- **How much a table stretches a function of mean zero.** -/
theorem size_table_le {table : ℕ → ℕ → ℕ} (le : ∀ row place, table row place ≤ 2 ^ 34) {limit : ℕ}
    (small : powerExcess table ≤ 97 * limit ^ 16) {function : ZMod 97 → ℂ}
    (mean : ∑ x, function x = 0) :
    size (fun place : ZMod 97 => ∑ x : ZMod 97, (table x.val place.val : ℂ) * function x) ≤
      limit * size function := by
  have first := stretch_table_le table function
  have second := stretch_table_le (square table) function
  have third := stretch_table_le (square (square table)) function
  have last := stretch_entries_le (square_comm (square (square table))) mean
  rw [← powerExcess_eq le] at last
  set whole := size function ^ 2 with whole_def
  have whole_nonneg : 0 ≤ whole := sq_nonneg _
  have cast : (powerExcess table : ℝ) ≤ 97 * (limit : ℝ) ^ 16 := by exact_mod_cast small
  set zero := ∑ place : ZMod 97, ‖∑ x : ZMod 97, (table x.val place.val : ℂ) * function x‖ ^ 2
  set one := ∑ place : ZMod 97,
    ‖∑ x : ZMod 97, (square table x.val place.val : ℂ) * function x‖ ^ 2
  set two := ∑ place : ZMod 97,
    ‖∑ x : ZMod 97, (square (square table) x.val place.val : ℂ) * function x‖ ^ 2
  set three := ∑ place : ZMod 97,
    ‖∑ x : ZMod 97, (square (square (square table)) x.val place.val : ℂ) * function x‖ ^ 2
  have zero_nonneg : 0 ≤ zero := sum_nonneg fun _ _ => sq_nonneg _
  have least : three ≤ (limit : ℝ) ^ 16 * whole := by
    linarith [mul_le_mul_of_nonneg_right cast whole_nonneg]
  have two_sq : two ^ 2 ≤ (limit : ℝ) ^ 16 * whole ^ 2 := by
    linarith [mul_le_mul_of_nonneg_left least whole_nonneg]
  have one_fourth : one ^ 4 ≤ (limit : ℝ) ^ 16 * whole ^ 4 := by
    calc one ^ 4 = (one ^ 2) ^ 2 := by ring
      _ ≤ (whole * two) ^ 2 := pow_le_pow_left₀ (sq_nonneg _) second 2
      _ = whole ^ 2 * two ^ 2 := by ring
      _ ≤ whole ^ 2 * ((limit : ℝ) ^ 16 * whole ^ 2) :=
          mul_le_mul_of_nonneg_left two_sq (sq_nonneg _)
      _ = _ := by ring
  have zero_eighth : zero ^ 8 ≤ ((limit : ℝ) ^ 2 * whole) ^ 8 := by
    calc zero ^ 8 = (zero ^ 2) ^ 4 := by ring
      _ ≤ (whole * one) ^ 4 := pow_le_pow_left₀ (sq_nonneg _) first 4
      _ = whole ^ 4 * one ^ 4 := by ring
      _ ≤ whole ^ 4 * ((limit : ℝ) ^ 16 * whole ^ 4) :=
          mul_le_mul_of_nonneg_left one_fourth (by positivity)
      _ = _ := by ring
  have bound : zero ≤ (limit : ℝ) ^ 2 * whole :=
    le_of_pow_le_pow_left₀ (by norm_num) (by positivity) zero_eighth
  refine le_of_sq_le_sq ?_ (mul_nonneg (Nat.cast_nonneg _) (zero_le_size _))
  rw [size_sq_eq_sum, mul_pow]
  exact bound

end Transformer.TwoBases.TablePrice
