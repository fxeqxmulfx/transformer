module

public import Transformer.CapriMilli.Wide.Defs
public import Transformer.Grokking.FlatSpectrum.Training.Logits

/-!
# A much wider Capri-Milli, all weights trained together: the loss in the last write

The first of the files on joint training. The last block writes `rmsNorm eps vector` for a question,
where `vector` is the product of the features of its last layer with the matrix `Down`. The
cross-entropy of the question is convex in this write, and `writeSlope` is its gradient there:

* no other write is better by more than the slope says (`crossEntropy_sub_le`);
* the slope pairs with a vector of mean square at most `1` to at most `2 scale` times the number of
  channels (`abs_writeSlope_dotProduct_le`), for rows of the table of mean square at most `1`;
* a direction with the same score against every class changes nothing
  (`crossEntropy_add_neutral`), and the slope is orthogonal to it (`writeSlope_neutral`).

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3.Defs`.
-/

@[expose] public section

open Transformer.Grokking.Geometry (probability probability_pos sum_probability)
open Transformer.Landscape.Neural (crossEntropy)

namespace Transformer.CapriMilli.Wide

variable {channel category : Type*} [Fintype channel]

theorem scoresAfter_eq (scale : ℝ) (rows : category → channel → ℝ) (base write : channel → ℝ)
    (answer : category) : scoresAfter scale rows base write answer =
      base ⬝ᵥ rows answer + scale * (rows answer ⬝ᵥ write) := by
  simp only [scoresAfter, dotProduct, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun index _ => by ring

/-- The Cauchy-Schwarz inequality for two vectors of squared length at most a number. -/
theorem abs_dotProduct_le_of_le {left right : channel → ℝ} {bound : ℝ} (bound_nonneg : 0 ≤ bound)
    (left_le : left ⬝ᵥ left ≤ bound) (right_le : right ⬝ᵥ right ≤ bound) :
    |left ⬝ᵥ right| ≤ bound := by
  refine abs_le_of_sq_le_sq ?_ bound_nonneg
  have product := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ left right
  simp only [dotProduct, ← sq] at left_le right_le ⊢
  exact product.trans ((mul_le_mul left_le right_le (by positivity) bound_nonneg).trans_eq
    (sq bound).symm)

variable [Fintype category]

/-- The gradient of a question's cross-entropy in its write: `scale` times the mean row of the table
under the softmax minus the row of the right class. -/
noncomputable def writeSlope (scale : ℝ) (rows : category → channel → ℝ) (base write : channel → ℝ)
    (target : category) : channel → ℝ :=
  scale • (∑ answer, probability (scoresAfter scale rows base write) answer • rows answer -
    rows target)

variable {scale : ℝ} {rows : category → channel → ℝ} (base : channel → ℝ) (target : category)

theorem writeSlope_dotProduct (scale : ℝ) (rows : category → channel → ℝ)
    (write vector : channel → ℝ) :
    writeSlope scale rows base write target ⬝ᵥ vector =
      scale * (∑ answer, probability (scoresAfter scale rows base write) answer *
        (rows answer ⬝ᵥ vector) - rows target ⬝ᵥ vector) := by
  simp only [writeSlope, smul_dotProduct, sub_dotProduct, sum_dotProduct, smul_eq_mul]

/-- **Convexity.** A write is worse than another by at most its slope times the difference. -/
theorem crossEntropy_sub_le (scale : ℝ) (rows : category → channel → ℝ)
    (write other : channel → ℝ) :
    crossEntropy (scoresAfter scale rows base write) target -
        crossEntropy (scoresAfter scale rows base other) target ≤
      writeSlope scale rows base write target ⬝ᵥ write -
        writeSlope scale rows base write target ⬝ᵥ other := by
  have convex := Grokking.FlatSpectrum.Training.crossEntropy_first_order
    (scoresAfter scale rows base write) (scoresAfter scale rows base other) target
  have change (answer : category) : scoresAfter scale rows base other answer -
      scoresAfter scale rows base write answer =
        scale * (rows answer ⬝ᵥ other - rows answer ⬝ᵥ write) := by
    rw [scoresAfter_eq, scoresAfter_eq]
    ring
  simp only [change] at convex
  rw [writeSlope_dotProduct, writeSlope_dotProduct]
  have split : ∑ answer, probability (scoresAfter scale rows base write) answer *
      (scale * (rows answer ⬝ᵥ other - rows answer ⬝ᵥ write)) =
      scale * (∑ answer, probability (scoresAfter scale rows base write) answer *
        (rows answer ⬝ᵥ other)) - scale * ∑ answer, probability (scoresAfter scale rows base write)
          answer * (rows answer ⬝ᵥ write) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun answer _ => by ring
  rw [split] at convex
  linarith

/-- **The slope is bounded**, for rows of the table of mean square at most `1`. -/
theorem abs_writeSlope_dotProduct_le (scale_nonneg : 0 ≤ scale)
    (rows_le : ∀ answer, rows answer ⬝ᵥ rows answer ≤ Fintype.card channel)
    (write : channel → ℝ) {vector : channel → ℝ}
    (vector_le : vector ⬝ᵥ vector ≤ Fintype.card channel) :
    |writeSlope scale rows base write target ⬝ᵥ vector| ≤ 2 * scale * Fintype.card channel := by
  have pairing (answer : category) : |rows answer ⬝ᵥ vector| ≤ Fintype.card channel :=
    abs_dotProduct_le_of_le (Nat.cast_nonneg _) (rows_le answer) vector_le
  have mean : |∑ answer, probability (scoresAfter scale rows base write) answer *
      (rows answer ⬝ᵥ vector)| ≤ Fintype.card channel := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc _ ≤ ∑ answer, probability (scoresAfter scale rows base write) answer *
          (Fintype.card channel : ℝ) := Finset.sum_le_sum fun answer _ => by
            rw [abs_mul, abs_of_pos (probability_pos _ _)]
            exact mul_le_mul_of_nonneg_left (pairing answer) (probability_pos _ _).le
      _ = _ := by rw [← Finset.sum_mul, sum_probability _ target, one_mul]
  rw [writeSlope_dotProduct, abs_mul, abs_of_nonneg scale_nonneg, mul_comm 2 scale, mul_assoc]
  refine mul_le_mul_of_nonneg_left ((abs_sub _ _).trans ?_) scale_nonneg
  linarith [pairing target]

/-- The slope is orthogonal to a direction that has the same score against every class. -/
theorem writeSlope_neutral {direction : channel → ℝ} (write : channel → ℝ)
    (neutral : ∀ answer, rows answer ⬝ᵥ direction = rows target ⬝ᵥ direction) :
    writeSlope scale rows base write target ⬝ᵥ direction = 0 := by
  rw [writeSlope_dotProduct]
  simp only [neutral, ← Finset.sum_mul, sum_probability _ target, one_mul, sub_self, mul_zero]

/-- A direction with the same score against every class does not change the cross-entropy. -/
theorem crossEntropy_add_neutral {direction : channel → ℝ} (write : channel → ℝ)
    (neutral : ∀ answer, rows answer ⬝ᵥ direction = rows target ⬝ᵥ direction) :
    crossEntropy (scoresAfter scale rows base (write + direction)) target =
      crossEntropy (scoresAfter scale rows base write) target := by
  have shift (answer : category) : scoresAfter scale rows base (write + direction) answer =
      scoresAfter scale rows base write answer + scale * (rows target ⬝ᵥ direction) := by
    rw [scoresAfter_eq, scoresAfter_eq, dotProduct_add, neutral]
    ring
  simp only [crossEntropy, shift, Real.exp_add, ← Finset.sum_mul]
  rw [Real.log_mul (Landscape.Neural.sum_exp_pos _ target).ne' (Real.exp_pos _).ne', Real.log_exp]
  ring

/-! The witnesses: two channels, two classes with the rows `(1, 0)` and `(-1, 0)`, and the direction
`(0, 1)`, which both classes score alike. -/

example := abs_dotProduct_le_of_le (left := ![1, 0]) (right := ![0, 1]) (bound := 1) zero_le_one
  (by simp) (by simp)

example := abs_writeSlope_dotProduct_le (scale := 1) (rows := ![![1, 0], ![-1, 0]]) 0 0 zero_le_one
  (fun answer => by fin_cases answer <;> simp) 0 (vector := ![0, 1]) (by simp)

example := writeSlope_neutral (scale := 1) (rows := ![![1, 0], ![-1, 0]]) 0 0
  (direction := ![0, 1]) 0 fun answer => by fin_cases answer <;> simp

example := crossEntropy_add_neutral (scale := 1) (rows := ![![1, 0], ![-1, 0]]) 0 0
  (direction := ![0, 1]) 0 fun answer => by fin_cases answer <;> simp

end Transformer.CapriMilli.Wide
