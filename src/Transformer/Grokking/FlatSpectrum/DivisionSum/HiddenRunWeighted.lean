module

public import Transformer.Grokking.FlatSpectrum.Training.SquaredBounds

/-!
# The squared loss with a weight on each cell

Source: `review/flat_spectrum.md`, *Training reaches the optimal fit* (added), item WD7, whose
squared loss counts every seen cell once. Here the cell `(i, j)` has a weight `w i j ≥ 0`, as
when it is seen several times:

    L X = ½ Σ w i j |X i j - K i j|²,    G X = [w i j (X i j - K i j)].

The four facts that the convergence theorems of `Training.AlmostEvery` ask of a loss hold with
no further condition on the weights: `L` is nonnegative (`weightedLoss_nonneg`), real-analytic in
the entries (`analyticAt_weightedLoss`), its gradient is continuous (`continuous_weightedGradient`),
and `L X + ⟨G X, Y - X⟩ ≤ L Y` (`weightedLoss_first_order`), since the two sides differ by
`½ Σ w i j |Y i j - X i j|²`. The zeros of `L` are the matrices equal to `K` on the cells of
nonzero weight (`weightedLoss_eq_zero_iff`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix
open Transformer.Grokking.FlatSpectrum.Training

variable {m n : Type*} [Fintype m] [Fintype n]

/-- The weighted squared loss `½ Σ w i j |X i j - K i j|²`. -/
noncomputable def weightedLoss (weight : m → n → ℝ) (K X : Matrix m n ℂ) : ℝ :=
  (∑ row, ∑ column, weight row column * ‖X row column - K row column‖ ^ 2) / 2

/-- The gradient `[w i j (X i j - K i j)]` of the weighted squared loss. -/
noncomputable def weightedGradient (weight : m → n → ℝ) (K X : Matrix m n ℂ) : Matrix m n ℂ :=
  Matrix.of fun row column => weight row column • (X row column - K row column)

lemma weightedLoss_nonneg {weight : m → n → ℝ} (nonneg : ∀ row column, 0 ≤ weight row column)
    (K X : Matrix m n ℂ) : 0 ≤ weightedLoss weight K X :=
  div_nonneg (Finset.sum_nonneg fun row _ => Finset.sum_nonneg fun column _ =>
    mul_nonneg (nonneg row column) (sq_nonneg _)) zero_le_two

example := weightedLoss_nonneg (m := Fin 1) (n := Fin 1) (weight := fun _ _ => 2)
  (fun _ _ => zero_le_two) 1 0

lemma continuous_weightedLoss (weight : m → n → ℝ) (K : Matrix m n ℂ) :
    Continuous (weightedLoss weight K) :=
  (continuous_finsetSum _ fun row _ => continuous_finsetSum _ fun column _ =>
    continuous_const.mul (((continuous_id.matrix_elem row column).sub
      continuous_const).norm.pow 2)).div_const 2

omit [Fintype m] [Fintype n] in
lemma continuous_weightedGradient (weight : m → n → ℝ) (K : Matrix m n ℂ) :
    Continuous (weightedGradient weight K) :=
  continuous_matrix fun row column =>
    ((continuous_id.matrix_elem row column).sub continuous_const).const_smul (weight row column)

/-- **The weighted squared loss is real-analytic in the entries**: a polynomial in their real and
imaginary parts. -/
theorem analyticAt_weightedLoss (weight : m → n → ℝ) (K : Matrix m n ℂ)
    (point : EuclideanSpace ℂ (m × n)) :
    AnalyticAt ℝ (fun entries : EuclideanSpace ℂ (m × n) =>
      weightedLoss weight K (Matrix.of fun row column => entries (row, column))) point := by
  unfold weightedLoss
  exact AnalyticAt.div_const (Finset.analyticAt_fun_sum _ fun row _ =>
    Finset.analyticAt_fun_sum _ fun column _ => analyticAt_const.fun_mul
      (analyticAt_norm_sq ((((EuclideanSpace.proj (row, column)).restrictScalars ℝ).analyticAt
        point).fun_sub analyticAt_const)))

/-- One cell of the first-order inequality:
`½ |y - k|² - ½ |x - k|² - Re (conj (x - k) (y - x)) = ½ |y - x|² ≥ 0`. -/
lemma half_norm_sub_sq_add_le (x y k : ℂ) :
    ‖x - k‖ ^ 2 / 2 + (star (x - k) * (y - x)).re ≤ ‖y - k‖ ^ 2 / 2 := by
  have key : ‖y - k‖ ^ 2 / 2 - ‖x - k‖ ^ 2 / 2 - (star (x - k) * (y - x)).re =
      ‖y - x‖ ^ 2 / 2 := by
    simp only [Complex.sq_norm, Complex.normSq_apply, Complex.mul_re, Complex.star_def,
      Complex.conj_re, Complex.conj_im, Complex.sub_re, Complex.sub_im]
    ring
  linarith [sq_nonneg ‖y - x‖]

/-- **The weighted squared loss satisfies the first-order inequality** with the gradient
`[w i j (X i j - K i j)]` (`review/flat_spectrum.md`, item WD7, with weights). -/
theorem weightedLoss_first_order {weight : m → n → ℝ}
    (nonneg : ∀ row column, 0 ≤ weight row column) (K X Y : Matrix m n ℂ) :
    weightedLoss weight K X + pairing (weightedGradient weight K X) (Y - X) ≤
      weightedLoss weight K Y := by
  rw [pairing, trace_conjTranspose_mul, Complex.re_sum]
  simp only [Complex.re_sum, weightedLoss, Finset.sum_div, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun row _ => Finset.sum_le_sum fun column _ => ?_
  have cell := mul_le_mul_of_nonneg_left
    (half_norm_sub_sq_add_le (X row column) (Y row column) (K row column)) (nonneg row column)
  have entry : (star (weightedGradient weight K X row column) * (Y - X) row column).re =
      weight row column *
        (star (X row column - K row column) * (Y row column - X row column)).re := by
    simp only [weightedGradient, of_apply, Matrix.sub_apply, star_smul, star_trivial,
      smul_mul_assoc, Complex.smul_re, smul_eq_mul]
  rw [entry]
  linarith

example := weightedLoss_first_order (m := Fin 1) (n := Fin 1) (weight := fun _ _ => 2)
  (fun _ _ => zero_le_two) 1 0 1

/-- **The weighted squared loss vanishes exactly at the fits**: at the matrices equal to `K` on
the cells of nonzero weight. -/
theorem weightedLoss_eq_zero_iff {weight : m → n → ℝ}
    (nonneg : ∀ row column, 0 ≤ weight row column) {K X : Matrix m n ℂ} :
    weightedLoss weight K X = 0 ↔
      ∀ row column, weight row column ≠ 0 → X row column = K row column := by
  have terms (row : m) (column : n) :
      0 ≤ weight row column * ‖X row column - K row column‖ ^ 2 :=
    mul_nonneg (nonneg row column) (sq_nonneg _)
  rw [weightedLoss, div_eq_zero_iff, or_iff_left two_ne_zero,
    Finset.sum_eq_zero_iff_of_nonneg fun row _ => Finset.sum_nonneg fun column _ =>
      terms row column]
  simp only [Finset.mem_univ, true_implies]
  refine forall_congr' fun row => ?_
  rw [Finset.sum_eq_zero_iff_of_nonneg fun column _ => terms row column]
  simp only [Finset.mem_univ, true_implies]
  refine forall_congr' fun column => ?_
  rw [mul_eq_zero, sq_eq_zero_iff, norm_eq_zero, sub_eq_zero, or_iff_not_imp_left]

example := (weightedLoss_eq_zero_iff (m := Fin 1) (n := Fin 1) (weight := fun _ _ => 2)
  (fun _ _ => zero_le_two) (K := 1) (X := 1)).mpr fun _ _ _ => rfl

end Transformer.Grokking.FlatSpectrum.DivisionSum
