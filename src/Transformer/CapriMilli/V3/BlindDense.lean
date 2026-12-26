module

public import Transformer.CapriMilli.V3.Analytic
public import Transformer.CapriMilli.V3.BlindSplits

/-!
# A matrix that does not read what separates the rows

Source: `experiments/capri_milli_convergence/task.md`, hypothesis A, for the matrices of
`experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`.

`Separate.dense`: when a matrix gives `0` on the unread rows, up to which the rows are `Separate`,
the products of the rows with it split, also while the matrix itself begins to move. For the rows
depend on one of the two numbers only, and so does the change that the matrix brings.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Landscape.Neural (dense)

variable {E C H : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [Fintype C] {point : E}

lemma dense_add (matrix : C → H → ℝ) (first second : C → ℝ) :
    dense matrix (first + second) = dense matrix first + dense matrix second := by
  funext output
  simp [dense, add_mul, Finset.sum_add_distrib]

lemma dense_sub (matrix : C → H → ℝ) (first second : C → ℝ) :
    dense matrix (first - second) = dense matrix first - dense matrix second := by
  funext output
  simp [dense, sub_mul, Finset.sum_sub_distrib]

/-- The change of a row times a matrix: the row times the change of the matrix, and the change of
the row times the matrix. -/
lemma hasFDerivAt_dense {matrix : E → C → H → ℝ} {row : E → C → ℝ}
    (matrix_smooth : ∀ input output, DifferentiableAt ℝ
    (fun other => matrix other input output) point)
    (row_smooth : DifferentiableAt ℝ row point) :
    DifferentiableAt ℝ (fun other => dense (matrix other) (row other)) point ∧ ∀ direction,
      fderiv ℝ (fun other => dense (matrix other) (row other)) point direction =
        dense (fun input output => fderiv ℝ (fun other => matrix other input output)
          point direction) (row point) + dense (matrix point) (fderiv ℝ row point direction) := by
  have entry (output : H) := HasFDerivAt.fun_sum fun input (_ : input ∈ Finset.univ) =>
    ((hasFDerivAt_pi'.1 row_smooth.hasFDerivAt input).fun_mul
      (matrix_smooth input output).hasFDerivAt)
  have total : HasFDerivAt (fun other => dense (matrix other) (row other)) _ point :=
    hasFDerivAt_pi.2 entry
  refine ⟨total.differentiableAt, fun direction => ?_⟩
  rw [total.fderiv]
  funext output
  simp [dense, Finset.sum_add_distrib, mul_comm]

/-- **A matrix that does not read the unread rows makes separate rows split.** -/
theorem Separate.dense [Fintype H] {unread : Submodule ℝ (C → ℝ)}
    {family : ZMod 97 → (ZMod 97)ˣ → E → C → ℝ}
    (separate : Separate unread family point) {matrix : E → C → H → ℝ}
    (matrix_smooth : ∀ input output, DifferentiableAt ℝ
    (fun other => matrix other input output) point)
    (blind : ∀ row ∈ unread, Landscape.Neural.dense (matrix point) row = 0) :
    Splits (fun numerator denominator other =>
      Landscape.Neural.dense (matrix other) (family numerator denominator other)) point := by
  have slopes (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) :=
    hasFDerivAt_dense matrix_smooth (separate.differentiable numerator denominator)
  refine ⟨fun numerator denominator => (slopes numerator denominator).1,
    fun first second one other alike => ?_, fun first second one other alike direction => ?_⟩
  · rw [← sub_eq_zero, ← dense_sub]
    exact blind _ (separate.near first second one other alike)
  · have rest := blind _ (separate.mixed first second one other alike direction)
    rw [dense_sub, sub_eq_zero, dense_add, dense_add] at rest
    rw [(slopes first one).2, (slopes second other).2, (slopes second one).2,
      (slopes first other).2]
    rcases separate.apart with equal | equal
    · rw [equal first second one alike, equal first second other alike]
      linear_combination rest
    · rw [equal first one other, equal second one other]
      linear_combination rest

end Transformer.CapriMilli.V3
