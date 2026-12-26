module

public import Transformer.TwoBases.TablePrice.Shifts

/-!
# A matrix of signs with even rows and columns

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `Flips.lean`. Take a
table of numbers that are not negative twice from a matrix of ones.

* `norm_one_sub_two_mul_le`: if the rows and the columns of the table have sums at most `most` and
  nearly the same sums, the matrix gives two functions at most `limit` times the mean of the squares
  of their sizes. The means of the two functions see the mean of the matrix. What is across the
  means sees how uneven the sums are, and a table of small rows and columns.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [Fintype G]

/-- A product of two numbers of which one is small, against the two squares. -/
lemma two_mul_le_of_sq_le {first second product even across rest : ℝ} (even_nonneg : 0 ≤ even)
    (across_nonneg : 0 ≤ across) (small : product ^ 2 ≤ rest * second ^ 2)
    (enough : 4 * rest ≤ even * across) :
    2 * (first * product) ≤ (even * first ^ 2 + across * second ^ 2) / 2 := by
  refine le_of_sq_le_sq ?_ (by positivity)
  calc (2 * (first * product)) ^ 2 = 4 * first ^ 2 * product ^ 2 := by ring
    _ ≤ 4 * first ^ 2 * (rest * second ^ 2) := by gcongr
    _ = 4 * rest * (first ^ 2 * second ^ 2) := by ring
    _ ≤ even * across * (first ^ 2 * second ^ 2) := by gcongr
    _ ≤ ((even * first ^ 2 + across * second ^ 2) / 2) ^ 2 := by
        nlinarith [sq_nonneg (even * first ^ 2 - across * second ^ 2)]


/-- A sum against a function of mean zero sees only how far the values are from their mean. -/
lemma norm_sum_mul_centered_sq_le [Nonempty G] (values : G → ℝ) (function : G → ℂ) :
    ‖∑ x, (values x : ℂ) * centered function x‖ ^ 2 ≤
      (∑ x, values x ^ 2 - (∑ x, values x) ^ 2 / Fintype.card G) *
        size (centered function) ^ 2 := by
  have card_ne : (Fintype.card G : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  set mean : ℝ := (∑ x, values x) / Fintype.card G with mean_def
  have shifted : ∑ x, (values x : ℂ) * centered function x =
      ∑ x, star ((values x - mean : ℝ) : ℂ) * centered function x := by
    have term : ∀ x, star ((values x - mean : ℝ) : ℂ) * centered function x =
        values x * centered function x - mean * centered function x := fun x => by
      rw [Complex.star_def, Complex.conj_ofReal]
      push_cast
      ring
    rw [sum_congr rfl fun x _ => term x, sum_sub_distrib, ← mul_sum, sum_centered, mul_zero,
      sub_zero]
  have squares : ∑ x, ‖((values x - mean : ℝ) : ℂ)‖ ^ 2 =
      ∑ x, values x ^ 2 - (∑ x, values x) ^ 2 / Fintype.card G := by
    simp only [Complex.norm_real, Real.norm_eq_abs, sq_abs, sub_sq, sum_add_distrib,
      sum_sub_distrib, ← sum_mul, ← mul_sum, sum_const, card_univ, nsmul_eq_mul, mean_def]
    field_simp
    ring
  have h := Transformer.Grokking.FlatSpectrum.norm_sum_star_mul_le univ
    (fun x => ((values x - mean : ℝ) : ℂ)) (centered function)
  rw [shifted]
  refine (pow_le_pow_left₀ (norm_nonneg _) h 2).trans_eq ?_
  rw [mul_pow, Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _), squares,
    Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _), size_sq_eq_sum]

/-- **A table of small rows and columns with nearly the same sums, taken twice from ones.** -/
theorem norm_one_sub_two_mul_le [Nonempty G] {table : G → G → ℝ} (nonneg : ∀ x c, 0 ≤ table x c)
    {most limit : ℝ} (rows : ∀ x, ∑ c, table x c ≤ most) (columns : ∀ c, ∑ x, table x c ≤ most)
    (small : 2 * most ≤ limit)
    (many : |(Fintype.card G : ℝ) ^ 2 - 2 * ∑ x, ∑ c, table x c| ≤ Fintype.card G * limit)
    (even_rows : 4 * (∑ x, (∑ c, table x c) ^ 2 - (∑ x, ∑ c, table x c) ^ 2 / Fintype.card G) ≤
      (Fintype.card G * limit - |(Fintype.card G : ℝ) ^ 2 - 2 * ∑ x, ∑ c, table x c|) *
        (limit - 2 * most))
    (even_columns : 4 * (∑ c, (∑ x, table x c) ^ 2 -
      (∑ x, ∑ c, table x c) ^ 2 / Fintype.card G) ≤
        (Fintype.card G * limit - |(Fintype.card G : ℝ) ^ 2 - 2 * ∑ x, ∑ c, table x c|) *
          (limit - 2 * most))
    (left right : G → ℂ) :
    ‖∑ x, ∑ c, ((1 - 2 * table x c : ℝ) : ℂ) * (left x * right c)‖ ≤
      limit * ((size left ^ 2 + size right ^ 2) / 2) := by
  have card_ne : (Fintype.card G : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have swapped : ∑ c, ∑ x, table x c = ∑ x, ∑ c, table x c := Finset.sum_comm
  set total := ∑ x, ∑ c, table x c with total_def
  set left_mean : ℂ := (∑ x, left x) / Fintype.card G with left_mean_def
  set right_mean : ℂ := (∑ c, right c) / Fintype.card G with right_mean_def
  have left_sum : ∑ x, centered left x = 0 := sum_centered left
  have right_sum : ∑ c, centered right c = 0 := sum_centered right
  have left_split : ∀ x, left x = left_mean + centered left x := fun x => by simp [centered,
    left_mean_def]
  have right_split : ∀ c, right c = right_mean + centered right c := fun c => by simp [centered,
    right_mean_def]
  -- the four parts
  have parts : ∑ x, ∑ c, ((1 - 2 * table x c : ℝ) : ℂ) * (left x * right c) =
      (((Fintype.card G : ℝ) ^ 2 - 2 * total : ℝ) : ℂ) * (left_mean * right_mean) -
        2 * (left_mean * ∑ c, ((∑ x, table x c : ℝ) : ℂ) * centered right c) -
        2 * (right_mean * ∑ x, ((∑ c, table x c : ℝ) : ℂ) * centered left x) -
        2 * ∑ x, ∑ c, (table x c : ℂ) * (centered left x * centered right c) := by
    have term : ∀ x c, ((1 - 2 * table x c : ℝ) : ℂ) * (left x * right c) =
        left_mean * right_mean + left_mean * centered right c + right_mean * centered left x +
          centered left x * centered right c - 2 * (left_mean * right_mean) * table x c -
          2 * left_mean * (table x c * centered right c) -
          2 * right_mean * (table x c * centered left x) -
          2 * (table x c * (centered left x * centered right c)) := fun x c => by
      rw [left_split x, right_split c]
      push_cast
      ring
    have cross : ∑ x, ∑ c, (table x c : ℂ) * centered right c =
        ∑ c, ((∑ x, table x c : ℝ) : ℂ) * centered right c := by
      rw [Finset.sum_comm]
      simp only [Complex.ofReal_sum, sum_mul]
    have along : ∑ x, ∑ c, (table x c : ℂ) * centered left x =
        ∑ x, ((∑ c, table x c : ℝ) : ℂ) * centered left x := by
      simp only [Complex.ofReal_sum, sum_mul]
    have whole : ∑ x, ∑ c, (table x c : ℂ) = (total : ℂ) := by
      rw [total_def]
      push_cast
      rfl
    simp only [term, sum_sub_distrib, sum_add_distrib, ← mul_sum, sum_const, card_univ,
      nsmul_eq_mul, left_sum, right_sum, cross, along, whole, mul_zero]
    push_cast
    ring
  have across : ‖∑ x, ∑ c, (table x c : ℂ) * (centered left x * centered right c)‖ ≤
      most * ((size (centered left) ^ 2 + size (centered right) ^ 2) / 2) := by
    calc _ ≤ ∑ x, ∑ c, table x c * ((‖centered left x‖ ^ 2 + ‖centered right c‖ ^ 2) / 2) := by
          refine (norm_sum_le _ _).trans (sum_le_sum fun x _ => (norm_sum_le _ _).trans
            (sum_le_sum fun c _ => ?_))
          rw [norm_mul, norm_mul, Complex.norm_real, Real.norm_of_nonneg (nonneg x c)]
          refine mul_le_mul_of_nonneg_left ?_ (nonneg x c)
          linarith [two_mul_le_add_sq ‖centered left x‖ ‖centered right c‖]
      _ = ((∑ x, (∑ c, table x c) * ‖centered left x‖ ^ 2) +
          ∑ c, (∑ x, table x c) * ‖centered right c‖ ^ 2) / 2 := by
          have flipped : ∑ c, (∑ x, table x c) * ‖centered right c‖ ^ 2 =
              ∑ x, ∑ c, table x c * ‖centered right c‖ ^ 2 := by
            simp only [sum_mul]
            exact Finset.sum_comm
          rw [flipped, ← sum_add_distrib, sum_div]
          refine sum_congr rfl fun x _ => ?_
          rw [sum_mul, ← sum_add_distrib, sum_div]
          exact sum_congr rfl fun c _ => by ring
      _ ≤ (∑ x, most * ‖centered left x‖ ^ 2 + ∑ c, most * ‖centered right c‖ ^ 2) / 2 := by
          gcongr with x _ c _
          · exact rows x
          · exact columns c
      _ = _ := by
          rw [← mul_sum, ← mul_sum, size_sq_eq_sum, size_sq_eq_sum]
          ring
  have even_nonneg := sub_nonneg.mpr many
  have rest_nonneg := sub_nonneg.mpr small
  have by_columns := two_mul_le_of_sq_le even_nonneg rest_nonneg
    (first := ‖left_mean‖) (norm_sum_mul_centered_sq_le (fun c => ∑ x, table x c) right)
    (by rw [swapped]; exact even_columns)
  have by_rows := two_mul_le_of_sq_le even_nonneg rest_nonneg
    (first := ‖right_mean‖) (norm_sum_mul_centered_sq_le (fun x => ∑ c, table x c) left) even_rows
  have means : ‖(((Fintype.card G : ℝ) ^ 2 - 2 * total : ℝ) : ℂ) * (left_mean * right_mean)‖ ≤
      |(Fintype.card G : ℝ) ^ 2 - 2 * total| * ((‖left_mean‖ ^ 2 + ‖right_mean‖ ^ 2) / 2) := by
    rw [norm_mul, norm_mul, Complex.norm_real, Real.norm_eq_abs]
    refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
    linarith [two_mul_le_add_sq ‖left_mean‖ ‖right_mean‖]
  have left_size : size left ^ 2 =
      Fintype.card G * ‖left_mean‖ ^ 2 + size (centered left) ^ 2 := by
    rw [size_centered_sq, left_mean_def, norm_div, Complex.norm_natCast]
    field_simp
    ring
  have right_size : size right ^ 2 =
      Fintype.card G * ‖right_mean‖ ^ 2 + size (centered right) ^ 2 := by
    rw [size_centered_sq, right_mean_def, norm_div, Complex.norm_natCast]
    field_simp
    ring
  rw [parts]
  refine (norm_sub_le _ _).trans ((add_le_add (norm_sub_le _ _) le_rfl).trans
    ((add_le_add (add_le_add (norm_sub_le _ _) le_rfl) le_rfl).trans ?_))
  rw [norm_mul 2, norm_mul 2, norm_mul 2, norm_mul left_mean, norm_mul right_mean,
    Complex.norm_ofNat, left_size, right_size]
  linarith

/-- The table of nothing: a matrix of ones on a group of five gives at most five times the mean. -/
example := norm_one_sub_two_mul_le (table := fun _ _ : ZMod 5 => 0) (most := 0) (limit := 5)
  (fun _ _ => le_rfl) (by simp) (by simp) (by norm_num) (by simp [ZMod.card]; norm_num)
  (by simp [ZMod.card, sq]) (by simp [ZMod.card, sq])

end Transformer.TwoBases.TablePrice
