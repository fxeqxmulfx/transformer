module

public import Transformer.CapriMilli.Wide.Defs

/-!
# A much wider Capri-Milli: what one write does to the loss of a question

The scores of the classes are the products of the stream's row with the rows of the table, as in
`logits` of `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`. The loss of one
question is the cross-entropy of these scores, and its exponential is the sum over the classes of
`exp (score of the class - score of the right class)` (`exp_crossEntropy`).

Let `direction` be a row whose product with the row of the right class exceeds its product with the
row of every other class by at least `gap`. Adding `scale * direction` to the stream lowers every
term of a wrong class by the factor `exp (-scale * gap)` and keeps the term `1` of the right class.
So a write that is nearly as good as `direction` brings the exponential of the loss down to at most
`exp tolerance * (1 + exp (-scale * gap) * (exponential before - 1))`
(`exp_crossEntropy_after_le`). A loss below `log 2` means that the right class has the strictly
largest score (`score_lt_of_crossEntropy_lt_log_two`).
-/

@[expose] public section

open Transformer.Landscape.Neural (crossEntropy meanSquare sum_exp_pos)

namespace Transformer.CapriMilli.Wide

variable {channel category : Type*} [Fintype channel] [Fintype category]

/-- The exponential of the loss is the sum over the classes of the exponentials of the scores
relative to the right class. -/
theorem exp_crossEntropy (scores : category → ℝ) (target : category) :
    Real.exp (crossEntropy scores target) =
      ∑ answer, Real.exp (scores answer - scores target) := by
  simp only [crossEntropy, Real.exp_sub, Real.exp_log (sum_exp_pos scores target), Finset.sum_div]

/-- **A loss below `log 2` answers right**: every other class has a smaller score. -/
theorem score_lt_of_crossEntropy_lt_log_two {scores : category → ℝ} {target : category}
    (small : crossEntropy scores target < Real.log 2) {answer : category}
    (other : answer ≠ target) : scores answer < scores target := by
  classical
  by_contra! high
  have two_le : (2 : ℝ) ≤ Real.exp (crossEntropy scores target) := by
    rw [exp_crossEntropy, ← Finset.add_sum_erase _ _ (Finset.mem_univ target), sub_self,
      Real.exp_zero]
    have single := Finset.single_le_sum
      (f := fun other => Real.exp (scores other - scores target))
      (fun _ _ => (Real.exp_pos _).le) (Finset.mem_erase.2 ⟨other, Finset.mem_univ answer⟩)
    have one_le : 1 ≤ Real.exp (scores answer - scores target) :=
      Real.one_le_exp (sub_nonneg.2 high)
    linarith
  exact small.not_ge ((Real.log_le_iff_le_exp two_pos).2 two_le)

/-- The loss is at most the logarithm of the number of classes plus the largest lead of a class
over the right one. -/
theorem exp_crossEntropy_le {scores : category → ℝ} {target : category} {deficit : ℝ}
    (behind : ∀ answer, scores answer - scores target ≤ deficit) :
    Real.exp (crossEntropy scores target) ≤ Fintype.card category * Real.exp deficit := by
  rw [exp_crossEntropy, ← nsmul_eq_mul, ← Finset.card_univ, ← Finset.sum_const]
  exact Finset.sum_le_sum fun answer _ => Real.exp_le_exp.2 (behind answer)

omit [Fintype category] in
/-- The scores after a write, relative to the right class. -/
theorem scoresAfter_sub (scale : ℝ) (rows : category → channel → ℝ) (base write : channel → ℝ)
    (answer target : category) :
    scoresAfter scale rows base write answer - scoresAfter scale rows base write target =
      (∑ index, base index * rows answer index - ∑ index, base index * rows target index) -
        scale * ∑ index, write index * (rows target index - rows answer index) := by
  simp only [scoresAfter, Finset.mul_sum, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun index _ => by ring

/-- **One write along a separating direction.** The part of the exponential of the loss that the
wrong classes hold falls by the factor `exp (-scale * gap)`. -/
theorem exp_crossEntropy_scoresAfter_le {scale gap : ℝ} (scale_nonneg : 0 ≤ scale)
    {rows : category → channel → ℝ} {target : category} {direction : channel → ℝ}
    (separates : ∀ answer ≠ target,
      gap ≤ ∑ index, direction index * (rows target index - rows answer index))
    (base : channel → ℝ) :
    Real.exp (crossEntropy (scoresAfter scale rows base direction) target) ≤
      1 + Real.exp (-(scale * gap)) *
        (Real.exp (crossEntropy (fun answer => ∑ index, base index * rows answer index) target) -
          1) := by
  classical
  rw [exp_crossEntropy, exp_crossEntropy, ← Finset.add_sum_erase _ _ (Finset.mem_univ target),
    ← Finset.add_sum_erase Finset.univ (fun answer => Real.exp (_ - _)) (Finset.mem_univ target),
    sub_self, sub_self, Real.exp_zero, add_sub_cancel_left, Finset.mul_sum]
  refine add_le_add_right (Finset.sum_le_sum fun answer member => ?_) 1
  rw [← Real.exp_add, scoresAfter_sub]
  have gained := mul_le_mul_of_nonneg_left (separates answer (Finset.ne_of_mem_erase member))
    scale_nonneg
  exact Real.exp_le_exp.2 (by linarith)

/-- **One stage that is nearly the best.** A write whose loss exceeds the loss of `direction` by at
most `tolerance`. -/
theorem exp_crossEntropy_after_le {scale gap tolerance : ℝ} (scale_nonneg : 0 ≤ scale)
    {rows : category → channel → ℝ} {target : category} {direction : channel → ℝ}
    (separates : ∀ answer ≠ target,
      gap ≤ ∑ index, direction index * (rows target index - rows answer index))
    {base write : channel → ℝ}
    (near : crossEntropy (scoresAfter scale rows base write) target ≤
      crossEntropy (scoresAfter scale rows base direction) target + tolerance) :
    Real.exp (crossEntropy (scoresAfter scale rows base write) target) ≤
      Real.exp tolerance * (1 + Real.exp (-(scale * gap)) *
        (Real.exp (crossEntropy (fun answer => ∑ index, base index * rows answer index) target) -
          1)) :=
  calc _ ≤ Real.exp tolerance *
        Real.exp (crossEntropy (scoresAfter scale rows base direction) target) := by
        rw [← Real.exp_add, add_comm tolerance]
        exact Real.exp_le_exp.2 near
    _ ≤ _ := mul_le_mul_of_nonneg_left
        (exp_crossEntropy_scoresAfter_le scale_nonneg separates base) (Real.exp_pos _).le

/-! The witnesses. `twoRows` is also used by the files that follow. -/

example : (0 : ℝ) < 1 :=
  score_lt_of_crossEntropy_lt_log_two (scores := ![1, 0]) (target := 0) (answer := 1) (by
    have less : Real.exp (0 - 1) < 1 := Real.exp_lt_one_iff.2 (by norm_num)
    rw [← Real.exp_lt_exp, exp_crossEntropy, Real.exp_log two_pos]
    simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, sub_self,
      Real.exp_zero]
    linarith) (by decide)

example := exp_crossEntropy_le (scores := ![0, 3]) (target := 0) (deficit := 3)
  fun answer => by fin_cases answer <;> norm_num

/-- The witness: two classes with the rows `1` and `-1` in one channel. -/
def twoRows : Fin 2 → Fin 1 → ℝ := ![fun _ => 1, fun _ => -1]

/-- The row of the first class separates the two classes by the gap `2`. -/
theorem twoRows_separate (answer : Fin 2) (other : answer ≠ 0) : (2 : ℝ) ≤
    ∑ index : Fin 1, (fun _ => (1 : ℝ)) index * (twoRows 0 index - twoRows answer index) := by
  obtain rfl : answer = 1 := by omega
  norm_num [twoRows]

example := exp_crossEntropy_scoresAfter_le (scale := 1) zero_le_one twoRows_separate 0

example := exp_crossEntropy_after_le (scale := 1) (tolerance := 0) zero_le_one twoRows_separate
  (base := 0) (write := fun _ => 1) (add_zero _).ge

end Transformer.CapriMilli.Wide
