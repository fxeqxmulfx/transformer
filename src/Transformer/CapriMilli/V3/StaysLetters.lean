module

public import Transformer.CapriMilli.V3.ExistsTrained
public import Transformer.CapriMilli.V3.StaysSeeds

/-!
# A checkpoint for SiLU that is right on the triples with `a = 0`

Source: `experiments/capri_milli_mixed/src/model.rs`, the network of the ten seeds of
`experiments/capri_milli_convergence/task.md`, in real arithmetic.

For `a = 0` the answer is `c`, which the table alone can give. `letterTable` has a one in the row of
each number, in a channel of its own, and no other weight. With SiLU its logit of a class is about
`128` for `c` and `0` for the others (`questionLogitsWith_letterTable`), so the mean loss over the
`9312` triples with `a = 0` (`zeroTriples`, `card_zeroTriples`) is at most `10⁻⁶`
(`meanLossWith_letterTable_le`), and its penalty is at most `97` (`seedPenalty_letterTable_le`).
`StaysZeros` starts a training from here. This is no solution of the task.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel Token rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Grokking.FlatSpectrum.Training (adamPenalty adamPenalty_le)
open Landscape.Neural (crossEntropy meanSquare rmsNorm silu tiedReadout)

/-- A different channel for each number. -/
noncomputable def letter : Token trainedShape.toShape ↪ Channel trainedShape.toShape :=
  (Function.Embedding.nonempty_of_card_le (by
    rw [Fintype.card_fin, card_channel]
    decide)).some

/-- The checkpoint that repeats `c`: a one in the row of each number, in a channel of its own, the
gains `1`, and every other number `0`. -/
noncomputable def letterTable : Weights trainedShape
  | .table token channel => if channel = letter token then 1 else 0
  | .gain _ _ => 1
  | _ => 0

theorem tableRow_letterTable (token : Token trainedShape.toShape)
    (channel : Channel trainedShape.toShape) : tableRow letterTable token channel =
      if channel = letter token then 1 / √(rowEps + 1 / 128) else 0 := by
  have size : meanSquare (fun channel => letterTable (.table token channel)) = 1 / 128 := by
    have count : (Fintype.card (Channel trainedShape.toShape) : ℝ) = 128 := by
      rw [card_channel, width_trainedShape]
      norm_num
    rw [meanSquare, count]
    simp [letterTable]
  rw [tableRow, rmsNorm, size]
  simp only [letterTable]
  split_ifs <;> simp

/-- With `Down` and `Out` zero a logit is a product of two rows of the table, for SiLU too. -/
theorem questionLogitsWith_letterTable (question : Question) (token : Token trainedShape.toShape) :
    questionLogitsWith (shape := trainedShape) silu letterTable question token =
      if token = residueToken (shape := trainedShape) question.2 then 1 / (rowEps + 1 / 128)
        else 0 := by
  have eps_pos : 0 < rowEps + 1 / 128 := by norm_num [rowEps]
  rw [questionLogitsWith_eq_of_down_eq_zero silu (boundedSilu 6) (shape := trainedShape)
    (weights := letterTable) fun _ _ _ => rfl]
  change tiedReadout (tableRow letterTable) (hidden 6 letterTable _ 2) token = _
  rw [hidden_of_writes_eq_zero 6 (weights := letterTable) (fun _ _ _ => rfl) fun _ _ _ => rfl]
  have last : questionTokens (shape := trainedShape) question 2 = residueToken question.2 := rfl
  simp only [tiedReadout, last, tableRow_letterTable, ite_mul, zero_mul, Finset.sum_ite_eq',
    Finset.mem_univ, ite_true, mul_ite, mul_zero, letter.injective.eq_iff]
  simp only [eq_comm (a := token)]
  split_ifs
  · rw [div_mul_div_comm, Real.mul_self_sqrt eps_pos.le, one_mul]
  · rfl

open scoped Classical in
/-- The triples with `a = 0`, whose answer is `c`. -/
noncomputable def zeroTriples : Finset Question :=
  Finset.univ.filter fun question => question.1.1 = 0

theorem mem_zeroTriples (question : Question) : question ∈ zeroTriples ↔ question.1.1 = 0 := by
  rw [zeroTriples, Finset.mem_filter_univ]

-- Lean would otherwise unfold the 903264 triples when it reads a proof of membership.
attribute [irreducible] zeroTriples

theorem card_zeroTriples : zeroTriples.card = 9312 := by
  have product : zeroTriples = ({0} ×ˢ Finset.univ) ×ˢ Finset.univ := by
    ext question
    rw [mem_zeroTriples, Finset.mem_product, Finset.mem_product, Finset.mem_singleton]
    simp only [Finset.mem_univ, and_true]
  rw [product, Finset.card_product, Finset.card_product, Finset.card_singleton,
    Finset.card_univ, Finset.card_univ, ZMod.card, ZMod.card_units_eq_totient,
    Nat.totient_prime (by norm_num)]

attribute [local instance] Grokking.FlatSpectrum.DivisionSum.fact97 in
/-- The loss of the checkpoint on a triple with `a = 0`, with SiLU. -/
theorem crossEntropy_letterTable_le {question : Question} (numerator : question.1.1 = 0) :
    crossEntropy (questionLogitsWith (shape := trainedShape) silu letterTable question)
      (residueToken (answer question)) ≤ 1 / 10 ^ 6 := by
  have large : (2 : ℝ) ^ 100 ≤ Real.exp 100 := by
    rw [show (100 : ℝ) = (100 : ℕ) * 1 by norm_num, Real.exp_natCast_mul]
    exact pow_le_pow_left₀ two_pos.le (by linarith [Real.add_one_le_exp (1 : ℝ)]) _
  have small : Real.exp (-100) ≤ 1 / 10 ^ 9 := by
    rw [Real.exp_neg, inv_eq_one_div]
    exact one_div_le_one_div_of_le (by norm_num) ((by norm_num : (10 : ℝ) ^ 9 ≤ 2 ^ 100).trans
      large)
  have right : answer question = question.2 := by simp [answer, numerator]
  refine (crossEntropy_le_of_margin (margin := 100) fun token wrong => ?_).trans ?_
  · rw [right] at wrong ⊢
    rw [questionLogitsWith_letterTable, questionLogitsWith_letterTable, ite_eq_right wrong,
      ite_eq_left rfl, rowEps]
    norm_num
  · have classes : (Fintype.card (Token trainedShape.toShape) : ℝ) = 97 := by
      exact_mod_cast Fintype.card_fin 97
    rw [classes]
    linarith

/-- **The checkpoint has a low loss for `a = 0`**, with SiLU. -/
theorem meanLossWith_letterTable_le : meanLossWith (shape := trainedShape) silu zeroTriples
    (WithLp.toLp 2 letterTable) ≤ 1 / 10 ^ 6 := by
  rw [meanLossWith, Landscape.Neural.meanCrossEntropy, div_le_iff₀ (by
    rw [card_zeroTriples]
    norm_num)]
  refine (Finset.sum_le_card_nsmul zeroTriples _ (1 / 10 ^ 6) ?_).trans_eq
    (by rw [nsmul_eq_mul, mul_comm])
  intro question member
  rw [mem_zeroTriples] at member
  exact crossEntropy_letterTable_le member


/-- The penalty of the checkpoint: `97` ones. -/
theorem seedPenalty_letterTable_le : seedPenalty letterTable ≤ 97 := by
  let place (token : Token trainedShape.toShape) : Coordinate trainedShape :=
    .table token (letter token)
  have one_le : adamPenalty (1 / 100) 1 ≤ 1 :=
    (adamPenalty_le (by norm_num) (by norm_num)).trans (by norm_num)
  have support : seedPenalty letterTable = ∑ coordinate ∈ Finset.univ.image place,
      if decays coordinate then adamPenalty (1 / 100) (letterTable coordinate) else 0 := by
    refine (Finset.sum_subset (Finset.subset_univ _) fun coordinate _ outside => ?_).symm
    split_ifs with decayed
    · have zero : letterTable coordinate = 0 := by
        cases coordinate with
        | table token channel =>
          exact ite_eq_right fun same => outside (Finset.mem_image.2
            ⟨token, Finset.mem_univ _, by rw [same]⟩)
        | gain => exact absurd decayed Bool.false_ne_true
        | _ => rfl
      simp [zero, adamPenalty]
    · rfl
  rw [support]
  refine (Finset.sum_le_card_nsmul _ _ 1 fun coordinate member => ?_).trans ?_
  · obtain ⟨token, -, rfl⟩ := Finset.mem_image.1 member
    simpa [place, letterTable, decays] using one_le
  · rw [nsmul_one]
    exact_mod_cast Finset.card_image_le.trans_eq (Fintype.card_fin 97)

/-! The witness: the triple `(0, 1, 5)`. -/

example := crossEntropy_letterTable_le (question := ((0, 1), 5)) rfl

end Transformer.CapriMilli.V3
