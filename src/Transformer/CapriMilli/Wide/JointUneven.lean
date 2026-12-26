module

public import Transformer.CapriMilli.V3.ActivationTraining
public import Transformer.CapriMilli.Wide.JointTrap

/-!
# On an uneven set of seen triples there is a way down from the zero weights

Source: `experiments/capri_milli_mixed/src/model.rs`, the network, and `src/data.rs`,
`Divide::hiding`, the seen triples of the ten seeds of
`experiments/capri_milli_convergence/task.md`; real arithmetic. The theorems are not in the source.

The trap of `JointTrap*` needs the full table. There each class is the answer equally often for each
`c`, so near weights whose table and matrices are `0` the mean loss is `log 97 + o(‖step‖²)`, and
the decay decides. Here is what happens when the counts are not even.

Raise the one row of the table that belongs to a number `c`, and leave all else at `0`
(`raisedRow`). Nothing is written, so the logits are exact: at a triple with the summand `c` the
class `c` has some `size > 0`, and every other logit is `0` (`questionLogitsWith_raisedRow`). If `c`
is the answer in more than `1 / 97` of the seen triples with this summand (`UnevenAt`), the loss
falls (`sum_crossEntropy_raisedRow_le`). `JointUnevenEnergy` adds the price of the decay.

The seen halves of all ten seeds are such: for `59` to `67` of the `97` numbers `c`, counted with
the program's own split and its `500` hidden pairs.
-/

@[expose] public section

open Transformer.Capri (Channel Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Landscape.Neural (crossEntropy meanSquare rmsNorm silu tiedReadout)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- The offsets and gains of the start, one row of the table with all entries `height`, and `0`
everywhere else. -/
def raisedRow (shape : Shape) (row : Token shape.toShape) (height : ℝ) : Weights shape
  | .table token _ => if token = row then height else 0
  | .gain _ _ => 1
  | _ => 0

theorem tableRow_raisedRow (row token : Token shape.toShape) (height : ℝ)
    (channel : Channel shape.toShape) : tableRow (raisedRow shape row height) token channel =
      if token = row then height / √(rowEps + height ^ 2) else 0 := by
  split_ifs with same
  · simp [tableRow, rmsNorm, raisedRow, meanSquare, same]
  · simp [tableRow, rmsNorm, raisedRow, same]

/-- The logit that the raised row gives itself. -/
noncomputable def raisedSize (shape : Shape) (height : ℝ) : ℝ :=
  shape.width * (height ^ 2 / (rowEps + height ^ 2))

/-- **The logits with one raised row, exactly**, for every activation. -/
theorem questionLogitsWith_raisedRow (activation : ℝ → ℝ) (summand : ZMod 97) (height : ℝ)
    (question : Question) (token : Token (divisionShape shape).toShape) :
    questionLogitsWith activation (raisedRow (divisionShape shape) (residueToken summand) height)
      question token =
        if question.2 = summand ∧ token = residueToken summand then raisedSize shape height
          else 0 := by
  have positive : 0 < rowEps + height ^ 2 := by
    have : (0 : ℝ) < rowEps := rowEps_pos
    positivity
  have count := card_channel (divisionShape shape)
  rw [questionLogitsWith_eq_of_down_eq_zero activation (boundedSilu 1) fun _ _ _ => rfl]
  change tiedReadout (tableRow _) (hidden 1 _ _ 2) token = _
  rw [hidden_of_writes_eq_zero 1 (fun _ _ _ => rfl) fun _ _ _ => rfl]
  have last : questionTokens (shape := shape) question 2 = residueToken question.2 := rfl
  simp only [tiedReadout, last, tableRow_raisedRow, residueToken_injective.eq_iff]
  by_cases first : question.2 = summand
  · by_cases second : token = residueToken summand
    · simp only [first, second, ite_true, and_self, Finset.sum_const, Finset.card_univ, count,
        nsmul_eq_mul, div_mul_div_comm, Real.mul_self_sqrt positive.le, raisedSize]
      rw [← sq]
      rfl
    · simp [second]
  · simp [first]

/-- The cross-entropy when one class has the logit `size` and the others `0`. -/
theorem crossEntropy_raised_le {size : ℝ} (size_nonneg : 0 ≤ size) (size_le : size ≤ 1)
    (row target : Token (divisionShape shape).toShape) :
    crossEntropy (fun token => if token = row then size else 0) target ≤
      Real.log 97 + (size + size ^ 2) / 97 - if target = row then size else 0 := by
  have total : ∑ token : Token (divisionShape shape).toShape,
      Real.exp (if token = row then size else 0) = 97 * (1 + (Real.exp size - 1) / 97) := by
    have split (token : Token (divisionShape shape).toShape) :
        Real.exp (if token = row then size else 0) =
          (if token = row then Real.exp size - 1 else 0) + 1 := by split_ifs <;> simp
    simp only [split, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true,
      Finset.sum_const, Finset.card_univ, nsmul_one]
    rw [show Fintype.card (Token (divisionShape shape).toShape) = 97 from Fintype.card_fin 97]
    push_cast
    ring
  have grows : Real.exp size - 1 ≤ size + size ^ 2 := by
    have close := Real.abs_exp_sub_one_sub_id_le (abs_le.2 ⟨by linarith, size_le⟩)
    linarith [le_abs_self (Real.exp size - 1 - size)]
  have least : 0 ≤ Real.exp size - 1 := by linarith [Real.add_one_le_exp size]
  rw [crossEntropy, total, Real.log_mul (by norm_num) (by positivity)]
  have log_le := Real.log_le_sub_one_of_pos (by positivity : 0 < 1 + (Real.exp size - 1) / 97)
  have : (Real.exp size - 1) / 97 ≤ (size + size ^ 2) / 97 := by gcongr
  linarith

open scoped Classical in
/-- The number of seen triples with this summand `c`. -/
noncomputable def seenAt (seen : Finset Question) (summand : ZMod 97) : ℕ :=
  (seen.filter fun question => question.2 = summand).card

open scoped Classical in
/-- The number of seen triples with this summand `c` and the answer `c`, so with `a = 0`. -/
noncomputable def rightAt (seen : Finset Question) (summand : ZMod 97) : ℕ :=
  (seen.filter fun question => question.2 = summand ∧ answer question = summand).card

/-- **Uneven at a summand**: among the seen triples with this `c`, the answer is `c` itself more
often than once in `97`. -/
def UnevenAt (seen : Finset Question) (summand : ZMod 97) : Prop :=
  seenAt seen summand < 97 * rightAt seen summand

/-- **The mean loss with one raised row.** -/
theorem sum_crossEntropy_raisedRow_le (activation : ℝ → ℝ) (seen : Finset Question)
    (summand : ZMod 97) {height : ℝ} (size_le : raisedSize shape height ≤ 1) :
    ∑ question ∈ seen, crossEntropy (questionLogitsWith activation
        (raisedRow (divisionShape shape) (residueToken summand) height) question)
          (residueToken (answer question)) ≤
      seen.card * Real.log 97 + seenAt seen summand *
        ((raisedSize shape height + raisedSize shape height ^ 2) / 97) -
          rightAt seen summand * raisedSize shape height := by
  classical
  set size := raisedSize shape height with size_eq
  have size_nonneg : 0 ≤ size := by
    have : (0 : ℝ) < rowEps := rowEps_pos
    rw [size_eq, raisedSize]
    positivity
  have each (question : Question) : crossEntropy (questionLogitsWith activation
      (raisedRow (divisionShape shape) (residueToken summand) height) question)
        (residueToken (answer question)) ≤ Real.log 97 +
          (if question.2 = summand then (size + size ^ 2) / 97 else 0) -
            if question.2 = summand ∧ answer question = summand then size else 0 := by
    have scores := funext (questionLogitsWith_raisedRow (shape := shape) activation summand height
      question)
    rw [scores]
    by_cases same : question.2 = summand
    · have bound := crossEntropy_raised_le (shape := shape) size_nonneg size_le
        (residueToken summand) (residueToken (answer question))
      simpa only [same, true_and, ite_true, residueToken_injective.eq_iff] using bound
    · have bound := crossEntropy_raised_le (shape := shape) (size := 0) le_rfl zero_le_one
        (residueToken summand) (residueToken (answer question))
      simpa [same] using bound
  refine (Finset.sum_le_sum fun question _ => each question).trans_eq ?_
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul,
    ← Finset.sum_filter, ← Finset.sum_filter, Finset.sum_const, Finset.sum_const, nsmul_eq_mul,
    nsmul_eq_mul]
  rfl

/-! The witnesses, at the trained shape: the logit `1`, and one seen triple, `(0, 1, 5)`. -/

example := crossEntropy_raised_le (shape := trainedShape) (size := 1) zero_le_one le_rfl 0 1

example := sum_crossEntropy_raisedRow_le (shape := trainedShape) silu {((0, 1), 5)} 5
  (height := 0) (by simp [raisedSize])

end Transformer.CapriMilli.Wide
