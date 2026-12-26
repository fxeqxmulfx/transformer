module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersPhases

/-!
# Two directions for a table of phases

Source: `review/flat_spectrum.md`, items WD10 and WD20, for the directions `(a zᴴ, b zᴴ)`; the table
`ψ(a / b) ψ(c)` of the task of `experiments/capri_milli_v3/README.md`. The statements are not there.

At a second-order limit of AdamW for the table `K i c = left i · right c` the form over a frame of
the kernel of `V` is used twice.

* `reading_nonneg`: the direction `b = conj right`. A row `i` gains `|reading i|²` and pays for the
  first-order change of the product, in one of two ways. Left as it is, it pays `n` for each square
  of `U i · z`. Rescaled by `-conj (left i) · (U z) i` it pays the squares of its errors and the
  cost of the rescaling, which is little for a row of small weights: `X i` is `K i` up to the error,
  and `conj (left i) · K i` is the row `bᴴ` of the change.
* `column_nonneg`: the direction `b = e_c` for one column `c` of the table, with rows as they are.
  It gains the squares of the errors in that column.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

variable {m n k index : Type*} [Fintype m] [Fintype n] [Fintype k] [Fintype index]
  {Ω : Set (m × n)} {K : Matrix m n ℂ} {eps decay margin : ℝ} {U : Matrix m k ℂ} {V : Matrix n k ℂ}
  {frame : index → k → ℂ} {left : m → ℂ} {right : n → ℂ}

omit [Fintype m] in
/-- A row that is rescaled by `-conj (left i)` leaves its errors only. -/
lemma sum_norm_sq_rescaled (left_unit : ∀ i, ‖left i‖ = 1) (X : Matrix m n ℂ) (scale : m → ℂ)
    {row : m} (chosen : scale row = -star (left row)) :
    ∑ c, ‖mask Ω (of fun i c => scale i * X i c + star (star (right c))) row c‖ ^ 2 =
      ∑ c, ‖mask Ω (X - vecMulVec left right) row c‖ ^ 2 := by
  refine Finset.sum_congr rfl fun c _ => ?_
  simp only [mask, of_apply, Matrix.sub_apply, vecMulVec_apply, star_star, chosen]
  split_ifs
  · have length : star (left row) * left row = 1 := by
      rw [Complex.star_def, Complex.conj_mul', left_unit]
      norm_num
    have value : -star (left row) * X row c + right c =
        -star (left row) * (X row c - left row * right c) := by
      linear_combination -(right c) * length
    rw [value, norm_mul, norm_neg, norm_star, left_unit, one_mul]
  · rfl

/-- **The form in the direction of the table.** Let every row have a bound for what it adds to the
form: as it is, with some size `turn` of the first factor, or rescaled, with a bound `most` on its
weights. Then these bounds and the costs of the rows of `V` are together nonnegative. -/
theorem reading_nonneg (isFrame : IsKernelFrame V frame) (left_unit : ∀ i, ‖left i‖ = 1)
    (right_unit : ∀ c, ‖right c‖ = 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (margin_nonneg : 0 ≤ margin)
    (curved : ∀ direction, -margin * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Ω (X - vecMulVec left right)) eps decay (pairCoords U V) direction)
    {bound : m → ℝ} (rows : ∀ i,
      (∃ turn : ℝ, -(4 * Fintype.card index * turn *
          ‖reading (mask Ω (U * Vᴴ - vecMulVec left right)) right i‖ ^ 2) +
        turn ^ 2 * ‖reading (mask Ω (U * Vᴴ - vecMulVec left right)) right i‖ ^ 2 *
          frameCost (firstWeight eps decay margin (mask Ω (U * Vᴴ - vecMulVec left right)) V i)
            frame +
        2 * Fintype.card n * ∑ l, ‖∑ j, U i j * frame l j‖ ^ 2 ≤ bound i) ∨
      ∃ turn most : ℝ, (∀ j part, firstWeight eps decay margin
          (mask Ω (U * Vᴴ - vecMulVec left right)) V i j part ≤ most) ∧
        -(4 * Fintype.card index * turn *
          ‖reading (mask Ω (U * Vᴴ - vecMulVec left right)) right i‖ ^ 2) +
        2 * (turn ^ 2 * ‖reading (mask Ω (U * Vᴴ - vecMulVec left right)) right i‖ ^ 2 *
          frameCost (firstWeight eps decay margin (mask Ω (U * Vᴴ - vecMulVec left right)) V i)
            frame) +
        2 * (∑ l, ‖∑ j, U i j * frame l j‖ ^ 2) *
          (∑ c, ‖mask Ω (U * Vᴴ - vecMulVec left right) i c‖ ^ 2 +
            2 * most * ∑ j, ‖U i j‖ ^ 2) ≤ bound i) :
    0 ≤ ∑ i, bound i + ∑ c, frameCost (secondWeight eps decay margin
      (mask Ω (U * Vᴴ - vecMulVec left right)) U c) frame := by
  set G := mask Ω (U * Vᴴ - vecMulVec left right) with G_def
  have gain (i : m) (turn : ℝ) : (star (reading G right i) * (-(turn : ℂ) * reading G right i)).re =
      -(turn * ‖reading G right i‖ ^ 2) := by
    have square := Complex.conj_mul' (reading G right i)
    have value : star (reading G right i) * (-(turn : ℂ) * reading G right i) =
        ((-(turn * ‖reading G right i‖ ^ 2) : ℝ) : ℂ) := by
      push_cast
      rw [← square, Complex.star_def]
      ring
    rw [value, Complex.ofReal_re]
  have size (i : m) (turn : ℝ) : ‖-(turn : ℂ) * reading G right i‖ ^ 2 =
      turn ^ 2 * ‖reading G right i‖ ^ 2 := by
    rw [norm_mul, mul_pow, norm_neg, Complex.norm_real, Real.norm_eq_abs, sq_abs]
  have chosen (i : m) : ∃ step scale : ℂ, ∀ scales : m → ℂ, scales i = scale →
      4 * Fintype.card index * (star (reading G right i) * step).re +
        2 * (∑ l, ‖∑ j, U i j * frame l j‖ ^ 2) *
          ∑ c, ‖mask Ω (of fun i c => scales i * (U * Vᴴ) i c + star (star (right c))) i c‖ ^ 2 +
        turnCost (firstWeight eps decay margin G V i) frame (U i) step scale ≤ bound i := by
    rcases rows i with ⟨turn, le⟩ | ⟨turn, most, weight_le, le⟩
    · refine ⟨-(turn : ℂ) * reading G right i, 0, fun scales zero => ?_⟩
      have full : ∑ c, ‖mask Ω (of fun i c => scales i * (U * Vᴴ) i c +
          star (star (right c))) i c‖ ^ 2 ≤ Fintype.card n := by
        refine (Finset.sum_le_sum fun c _ => (?_ : _ ≤ (1 : ℝ))).trans_eq (by simp)
        simp only [mask, of_apply, zero, zero_mul, zero_add, star_star]
        split_ifs
        · rw [right_unit, one_pow]
        · simp
      have sent : 0 ≤ ∑ l, ‖∑ j, U i j * frame l j‖ ^ 2 := by positivity
      rw [gain, turnCost_zero, size]
      nlinarith [mul_le_mul_of_nonneg_left full sent]
    · refine ⟨-(turn : ℂ) * reading G right i, -star (left i), fun scales same => ?_⟩
      have paid := turnCost_le (fun j part => coordinateWeight_nonneg eps_pos decay_pos
        margin_nonneg (reIm ((G * V) i j) part)) weight_le frame (U i)
          (-(turn : ℂ) * reading G right i) (-star (left i))
      rw [size, norm_neg, norm_star, left_unit, one_pow, one_mul] at paid
      rw [gain, sum_norm_sq_rescaled left_unit _ scales same]
      have := paid
      unfold firstWeight at this ⊢
      unfold firstWeight at le
      linarith
  choose step scale fits using chosen
  have total := frame_nonneg isFrame curved step scale fun c => star (right c)
  simp only [norm_star, right_unit, one_pow, one_mul] at total
  refine total.trans (add_le_add_left (Finset.sum_le_sum fun i _ => ?_) _)
  exact fits i scale rfl

/-- **The form in the direction of one column of the table** bounds the errors in that column. Here
`K` is any table and `most` a bound on the costs of the rows of `U`. -/
theorem column_nonneg (isFrame : IsKernelFrame V frame)
    (curved : ∀ direction, -margin * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Ω (X - K)) eps decay (pairCoords U V) direction)
    {most : ℝ} (most_pos : 0 < most)
    (costs : ∀ i, frameCost (firstWeight eps decay margin (mask Ω (U * Vᴴ - K)) V i) frame ≤ most)
    (column : n) :
    4 * (Fintype.card index : ℝ) ^ 2 * ∑ i, ‖mask Ω (U * Vᴴ - K) i column‖ ^ 2 ≤
      most * (2 * ∑ i, ∑ l, ‖∑ j, U i j * frame l j‖ ^ 2 +
        frameCost (secondWeight eps decay margin (mask Ω (U * Vᴴ - K)) U column) frame) := by
  classical
  set G := mask Ω (U * Vᴴ - K) with G_def
  set turn : ℝ := 2 * Fintype.card index / most with turn_def
  have total := frame_nonneg isFrame curved (fun i => -(turn : ℂ) * G i column) (fun _ => 0)
    (Pi.single column 1)
  have second : ∑ c, ‖(Pi.single column 1 : n → ℂ) c‖ ^ 2 *
      frameCost (secondWeight eps decay margin G U c) frame =
        frameCost (secondWeight eps decay margin G U column) frame := by
    rw [Finset.sum_eq_single column (fun c _ different => by simp [different]) (by simp)]
    simp
  have rows (i : m) : 4 * Fintype.card index * (star (∑ c, G i c * (Pi.single column 1 : n → ℂ) c) *
        (-(turn : ℂ) * G i column)).re +
      2 * (∑ l, ‖∑ j, U i j * frame l j‖ ^ 2) * ∑ c, ‖mask Ω (of fun _ c => 0 * (U * Vᴴ) i c +
        star ((Pi.single column 1 : n → ℂ) c)) i c‖ ^ 2 +
      turnCost (firstWeight eps decay margin G V i) frame (U i) (-(turn : ℂ) * G i column) 0 ≤
        2 * ∑ l, ‖∑ j, U i j * frame l j‖ ^ 2 +
          (turn ^ 2 * most - 4 * Fintype.card index * turn) * ‖G i column‖ ^ 2 := by
    have picked : ∑ c, G i c * (Pi.single column 1 : n → ℂ) c = G i column := by
      rw [Finset.sum_eq_single column (fun c _ different => by simp [different]) (by simp)]
      simp
    have gain : (star (G i column) * (-(turn : ℂ) * G i column)).re = -(turn * ‖G i column‖ ^ 2) := by
      have square := Complex.conj_mul' (G i column)
      have value : star (G i column) * (-(turn : ℂ) * G i column) =
          ((-(turn * ‖G i column‖ ^ 2) : ℝ) : ℂ) := by
        push_cast
        rw [← square, Complex.star_def]
        ring
      rw [value, Complex.ofReal_re]
    have one : ∑ c, ‖mask Ω (of fun _ c => 0 * (U * Vᴴ) i c +
        star ((Pi.single column 1 : n → ℂ) c)) i c‖ ^ 2 ≤ 1 := by
      rw [Finset.sum_eq_single column (fun c _ different => by simp [mask, different]) (by simp)]
      simp only [mask, of_apply, Pi.single_eq_same]
      split_ifs <;> simp
    have sent : 0 ≤ ∑ l, ‖∑ j, U i j * frame l j‖ ^ 2 := by positivity
    have size : ‖-(turn : ℂ) * G i column‖ ^ 2 = turn ^ 2 * ‖G i column‖ ^ 2 := by
      rw [norm_mul, mul_pow, norm_neg, Complex.norm_real, Real.norm_eq_abs, sq_abs]
    rw [picked, gain, turnCost_zero, size]
    have paid := mul_le_mul_of_nonneg_left (costs i)
      (by positivity : 0 ≤ turn ^ 2 * ‖G i column‖ ^ 2)
    nlinarith [mul_le_mul_of_nonneg_left one sent]
  have summed := total.trans (add_le_add_left (Finset.sum_le_sum fun i _ => rows i) _)
  rw [second, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at summed
  have value : turn ^ 2 * most - 4 * Fintype.card index * turn =
      -(4 * (Fintype.card index : ℝ) ^ 2 / most) := by
    rw [turn_def]
    field_simp
    ring
  rw [value] at summed
  have cleared : 4 * (Fintype.card index : ℝ) ^ 2 / most * ∑ i, ‖G i column‖ ^ 2 ≤
      2 * ∑ i, ∑ l, ‖∑ j, U i j * frame l j‖ ^ 2 +
        frameCost (secondWeight eps decay margin G U column) frame := by linarith
  rwa [div_mul_eq_mul_div, div_le_iff₀' most_pos] at cleared

example := sum_norm_sq_rescaled (Ω := Set.univ) (left := fun _ : Fin 1 => Complex.I)
  (right := ![1, 2]) (by simp) !![3, 4] (fun _ => Complex.I) (row := 0) (by simp)

end Transformer.Grokking.Protocol.AdamConvergence
