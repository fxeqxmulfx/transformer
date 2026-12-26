module

public import Transformer.TwoBases.TablePrice.Faint
public import Transformer.TwoBases.TablePrice.Shifts

/-!
# What two functions get out of weights that rows hardly share

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `SplitFaint.lean`, on
the way to `RecordedReal.lean`, and of `SunkAnswers.lean`. The weights of the pairs with one `x`
make a row, sorted by the answer, and so do those with one `c`. Two rows *share* the sum of the
products of their absolute values.

* `size_meeting_sq_le_unit`, `size_meeting_le_of_overlap`: if no two different rows of `x` share
  more than `rows`, no two of `c` more than `columns`, and no weight has a square above `top`, two
  functions give the answers at most the root of `(rows + columns) / 2 + top` times their sizes.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] {weight : G × G → ℝ} {rows columns top : ℝ}

/-- The products at one shift between two pairs with the same answer. -/
lemma norm_shift_le {shift : G} (shift_ne : shift ≠ 0)
    (rows_le : ∀ x y, x ≠ y →
      ∑ answer, |weight (x, answer - x)| * |weight (y, answer - y)| ≤ rows)
    (columns_le : ∀ c d, c ≠ d →
      ∑ answer, |weight (answer - c, c)| * |weight (answer - d, d)| ≤ columns)
    (left right : G → ℂ) :
    ‖∑ x, ∑ c, (weight (x, c) * (left x * right c) : ℂ) *
        conj (weight (x - shift, c + shift) * (left (x - shift) * right (c + shift)) : ℂ)‖ ≤
      (rows * size (fun x => left x * conj (left (x - shift))) ^ 2 +
        columns * size (fun c => right c * conj (right (c + shift))) ^ 2) / 2 := by
  set shared : G → G → ℝ := fun x c => |weight (x, c)| * |weight (x - shift, c + shift)|
  set first : G → ℝ := fun x => ‖left x * conj (left (x - shift))‖
  set second : G → ℝ := fun c => ‖right c * conj (right (c + shift))‖
  have by_row : ∀ x, ∑ c, shared x c ≤ rows := fun x => by
    have h := rows_le x (x - shift) fun same => shift_ne (sub_eq_self.mp same.symm)
    rw [← Equiv.sum_comp (Equiv.addLeft x)] at h
    refine (sum_congr rfl fun c _ => ?_).trans_le h
    simp only [Equiv.coe_addLeft, add_sub_cancel_left]
    rw [show x + c - (x - shift) = c + shift by abel]
  have by_column : ∀ c, ∑ x, shared x c ≤ columns := fun c => by
    have h := columns_le c (c + shift) fun same => shift_ne (left_eq_add.mp same)
    rw [← Equiv.sum_comp (Equiv.addRight c)] at h
    refine (sum_congr rfl fun x _ => ?_).trans_le h
    simp only [Equiv.coe_addRight, add_sub_cancel_right]
    rw [show x + c - (c + shift) = x - shift by abel]
  calc _ ≤ ∑ x, ∑ c, shared x c * ((first x ^ 2 + second c ^ 2) / 2) := by
        refine (norm_sum_le _ _).trans (sum_le_sum fun x _ => (norm_sum_le _ _).trans
          (sum_le_sum fun c _ => ?_))
        have value : ‖(weight (x, c) * (left x * right c) : ℂ) *
            conj (weight (x - shift, c + shift) * (left (x - shift) * right (c + shift)) : ℂ)‖ =
              shared x c * (first x * second c) := by
          simp only [shared, first, second, norm_mul, RCLike.norm_conj, Complex.norm_real,
            Real.norm_eq_abs]
          ring
        rw [value]
        refine mul_le_mul_of_nonneg_left ?_ (by positivity)
        linarith [two_mul_le_add_sq (first x) (second c)]
    _ = ((∑ x, (∑ c, shared x c) * first x ^ 2) + ∑ c, (∑ x, shared x c) * second c ^ 2) / 2 := by
        have flipped : ∑ c, (∑ x, shared x c) * second c ^ 2 =
            ∑ x, ∑ c, shared x c * second c ^ 2 := by
          simp only [sum_mul]
          exact Finset.sum_comm
        rw [flipped, ← sum_add_distrib, sum_div]
        refine sum_congr rfl fun x _ => ?_
        rw [sum_mul, ← sum_add_distrib, sum_div]
        exact sum_congr rfl fun c _ => by ring
    _ ≤ (∑ x, rows * first x ^ 2 + ∑ c, columns * second c ^ 2) / 2 := by
        gcongr with x _ c _
        · exact by_row x
        · exact by_column c
    _ = _ := by
        rw [← mul_sum, ← mul_sum, size_sq_eq_sum, size_sq_eq_sum]

/-- **What two functions of size one give the answers.** -/
theorem size_meeting_sq_le_unit
    (rows_le : ∀ x y, x ≠ y →
      ∑ answer, |weight (x, answer - x)| * |weight (y, answer - y)| ≤ rows)
    (columns_le : ∀ c d, c ≠ d →
      ∑ answer, |weight (answer - c, c)| * |weight (answer - d, d)| ≤ columns)
    (rows_nonneg : 0 ≤ rows) (columns_nonneg : 0 ≤ columns) (top_le : ∀ pair, weight pair ^ 2 ≤ top)
    {left right : G → ℂ} (left_one : size left = 1) (right_one : size right = 1) :
    size (meeting weight left right) ^ 2 ≤ (rows + columns) / 2 + top := by
  classical
  set part : G → ℂ := fun shift => ∑ x, ∑ c, (weight (x, c) * (left x * right c) : ℂ) *
    conj (weight (x - shift, c + shift) * (left (x - shift) * right (c + shift)) : ℂ) with part_def
  have sorted : ((size (meeting weight left right) ^ 2 : ℝ) : ℂ) = ∑ shift, part shift := by
    rw [size_sq_eq_sum]
    exact sum_norm_sq_meeting fun x c => (weight (x, c) : ℂ) * (left x * right c)
  rw [← add_sum_erase univ part (mem_univ (0 : G))] at sorted
  have none : ‖part 0‖ ≤ top := by
    have ones : ∑ x, ∑ c, ‖left x‖ ^ 2 * ‖right c‖ ^ 2 = 1 := by
      rw [← sum_mul_sum, ← size_sq_eq_sum, ← size_sq_eq_sum, left_one, right_one]
      norm_num
    calc _ ≤ ∑ x, ∑ c, top * (‖left x‖ ^ 2 * ‖right c‖ ^ 2) := by
          refine (norm_sum_le _ _).trans (sum_le_sum fun x _ => (norm_sum_le _ _).trans
            (sum_le_sum fun c _ => ?_))
          rw [sub_zero, add_zero, Complex.mul_conj', ← Complex.ofReal_pow, Complex.norm_real,
            Real.norm_of_nonneg (sq_nonneg _), norm_mul, norm_mul, Complex.norm_real, mul_pow,
            mul_pow, Real.norm_eq_abs, sq_abs]
          exact mul_le_mul_of_nonneg_right (top_le _) (by positivity)
      _ = top * ∑ x, ∑ c, ‖left x‖ ^ 2 * ‖right c‖ ^ 2 := by simp only [mul_sum]
      _ = top := by rw [ones, mul_one]
  have rest : ‖∑ shift ∈ univ.erase 0, part shift‖ ≤ (rows + columns) / 2 := by
    calc _ ≤ ∑ shift ∈ univ.erase (0 : G),
          (rows * size (fun x => left x * conj (left (x - shift))) ^ 2 +
            columns * size (fun c => right c * conj (right (c + shift))) ^ 2) / 2 :=
          (norm_sum_le _ _).trans (sum_le_sum fun shift member =>
            norm_shift_le (ne_of_mem_erase member) rows_le columns_le left right)
      _ ≤ ∑ shift, (rows * size (fun x => left x * conj (left (x - shift))) ^ 2 +
            columns * size (fun c => right c * conj (right (c + shift))) ^ 2) / 2 :=
          sum_le_univ_sum_of_nonneg fun shift => by positivity
      _ = _ := by
          rw [← sum_div, sum_add_distrib, ← mul_sum, ← mul_sum, sum_size_shift_sq,
            sum_size_shift_add_sq, left_one, right_one]
          ring
  have total := congrArg norm sorted
  rw [Complex.norm_real, Real.norm_of_nonneg (sq_nonneg _)] at total
  rw [total]
  linarith [norm_add_le (part 0) (∑ shift ∈ univ.erase 0, part shift)]

/-- **What two functions give the answers**, for functions of any size. -/
theorem size_meeting_le_of_overlap {bound : ℝ}
    (rows_le : ∀ x y, x ≠ y →
      ∑ answer, |weight (x, answer - x)| * |weight (y, answer - y)| ≤ rows)
    (columns_le : ∀ c d, c ≠ d →
      ∑ answer, |weight (answer - c, c)| * |weight (answer - d, d)| ≤ columns)
    (rows_nonneg : 0 ≤ rows) (columns_nonneg : 0 ≤ columns) (top_le : ∀ pair, weight pair ^ 2 ≤ top)
    (bound_nonneg : 0 ≤ bound) (enough : (rows + columns) / 2 + top ≤ bound ^ 2)
    (left right : G → ℂ) :
    size (meeting weight left right) ≤ bound * (size left * size right) := by
  by_cases left_zero : left = 0
  · simp [left_zero, meeting, size]
  by_cases right_zero : right = 0
  · simp [right_zero, meeting, size]
  have left_pos := (zero_le_size left).lt_of_ne' (size_ne_zero.mpr left_zero)
  have right_pos := (zero_le_size right).lt_of_ne' (size_ne_zero.mpr right_zero)
  have h := le_of_sq_le_sq ((size_meeting_sq_le_unit rows_le columns_le rows_nonneg columns_nonneg
    top_le (size_unit left_pos) (size_unit right_pos)).trans enough) bound_nonneg
  have scaled : meeting weight (fun x => (((size left)⁻¹ : ℝ) : ℂ) * left x)
      (fun c => (((size right)⁻¹ : ℝ) : ℂ) * right c) = fun answer =>
        (((size left)⁻¹ * (size right)⁻¹ : ℝ) : ℂ) * meeting weight left right answer := by
    funext answer
    simp only [meeting, mul_sum]
    exact sum_congr rfl fun x _ => by push_cast; ring
  rw [scaled, size_mul_of_norm (value := (size left)⁻¹ * (size right)⁻¹) (by positivity) fun _ => by
    rw [Complex.norm_real, Real.norm_of_nonneg (by positivity)], ← mul_inv,
    inv_mul_le_iff₀ (by positivity)] at h
  exact h.trans_eq (by ring)

end Transformer.TwoBases.TablePrice
