module

public import Transformer.CapriMilli.V3.StaysZeros

/-!
# A checkpoint for SiLU that takes `1` for `0`

Source: `experiments/capri_milli_mixed/src/model.rs`, the network of the ten seeds of
`experiments/capri_milli_convergence/task.md`, in real arithmetic.

`twinTable` is the checkpoint `letterTable`, whose answer is always `c`, with one and the same row
for the numbers `0` and `1`, so it cannot tell these two apart (`questionLogitsWith_twinTable`).
`StaysSharp` finds with it a wrong answer at a loss just above the threshold. A tie between two
classes costs little more than `log 2` when the others are far below (`crossEntropy_le_of_tie`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel Token rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (crossEntropy silu tiedReadout)

/-- The row that a number has in `twinTable`: its own, but `0` and `1` share that of `0`. -/
def twin (token : Token trainedShape.toShape) : Token trainedShape.toShape :=
  if token = residueToken (shape := trainedShape) 1 then residueToken (shape := trainedShape) 0
    else token

/-- `letterTable` with the row of `0` for `1` too. -/
noncomputable def twinTable : Weights trainedShape
  | .table token channel => letterTable (.table (twin token) channel)
  | other => letterTable other

theorem abs_twinTable_le (coordinate : Coordinate trainedShape) : |twinTable coordinate| ≤ 1 := by
  cases coordinate <;> simp only [twinTable, letterTable] <;> (try split_ifs) <;> norm_num

/-- A logit of `twinTable` is about `128` for the classes with the row of `c`, and `0` for the
others. -/
theorem questionLogitsWith_twinTable (question : Question) (token : Token trainedShape.toShape) :
    questionLogitsWith (shape := trainedShape) silu twinTable question token =
      if twin token = twin (residueToken (shape := trainedShape) question.2) then
        1 / (rowEps + 1 / 128) else 0 := by
  have eps_pos : 0 < rowEps + 1 / 128 := by norm_num [rowEps]
  rw [questionLogitsWith_eq_of_down_eq_zero silu (boundedSilu 6) (shape := trainedShape)
    (weights := twinTable) fun _ _ _ => rfl]
  change tiedReadout (tableRow twinTable) (hidden 6 twinTable _ 2) token = _
  rw [hidden_of_writes_eq_zero 6 (weights := twinTable) (fun _ _ _ => rfl) fun _ _ _ => rfl]
  have last : questionTokens (shape := trainedShape) question 2 = residueToken question.2 := rfl
  have rows (other : Token trainedShape.toShape) :
      tableRow twinTable other = tableRow letterTable (twin other) := rfl
  simp only [tiedReadout, last, rows, tableRow_letterTable, ite_mul, zero_mul, Finset.sum_ite_eq',
    Finset.mem_univ, ite_true, mul_ite, mul_zero, letter.injective.eq_iff]
  simp only [eq_comm (a := twin token)]
  split_ifs
  · rw [div_mul_div_comm, Real.mul_self_sqrt eps_pos.le, one_mul]
  · rfl

/-- **A tie between two classes costs little more than `log 2`** when the others are far below. -/
theorem crossEntropy_le_of_tie {category : Type*} [Fintype category] [DecidableEq category]
    {scores : category → ℝ} {target rival : category} {margin : ℝ} (different : rival ≠ target)
    (tie : scores rival = scores target)
    (gap : ∀ other, other ≠ target → other ≠ rival → scores other + margin ≤ scores target) :
    crossEntropy scores target ≤
      Real.log 2 + Fintype.card category * Real.exp (-margin) := by
  have positive : 0 < ∑ other, Real.exp (scores other) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨target, Finset.mem_univ _⟩
  have total : ∑ other, Real.exp (scores other) ≤ Real.exp (scores target) *
      (2 + Fintype.card category * Real.exp (-margin)) := by
    calc _ ≤ ∑ other, ((if other = target then Real.exp (scores target) else 0) +
          (if other = rival then Real.exp (scores target) else 0) +
            Real.exp (scores target) * Real.exp (-margin)) := by
          refine Finset.sum_le_sum fun other _ => ?_
          have rest : 0 ≤ Real.exp (scores target) * Real.exp (-margin) := by positivity
          by_cases first : other = target
          · subst first
            rw [ite_eq_left rfl, ite_eq_right different.symm]
            linarith
          by_cases second : other = rival
          · subst second
            rw [ite_eq_right first, ite_eq_left rfl, tie]
            linarith
          rw [ite_eq_right first, ite_eq_right second, zero_add, zero_add, ← Real.exp_add]
          exact Real.exp_le_exp.2 (by linarith [gap other first second])
      _ = _ := by
          rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_ite_eq',
            Finset.sum_ite_eq', ite_eq_left (Finset.mem_univ _), ite_eq_left (Finset.mem_univ _),
            Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
          ring
  have share : 2 + Fintype.card category * Real.exp (-margin) ≤
      2 * Real.exp (Fintype.card category * Real.exp (-margin)) := by
    have := Real.add_one_le_exp (Fintype.card category * Real.exp (-margin))
    have : 0 ≤ Fintype.card category * Real.exp (-margin) := by positivity
    linarith
  rw [crossEntropy, sub_le_iff_le_add, Real.log_le_iff_le_exp positive, Real.exp_add,
    Real.exp_add, Real.exp_log two_pos, mul_comm]
  exact total.trans (mul_le_mul_of_nonneg_left share (Real.exp_pos _).le)

/-! The witness: three classes, of which the first two are tied. -/

example := crossEntropy_le_of_tie (scores := ![(5 : ℝ), 5, 0]) (target := 0) (rival := 1)
  (margin := 5) (by decide) rfl fun other first second => by fin_cases other <;> simp_all

end Transformer.CapriMilli.V3
