module

public import Transformer.CapriMilli.Wide.FeaturesRows
public import Transformer.CapriMilli.Wide.JointPaceRun
public import Transformer.CapriMilli.Wide.JointPaceTable
public import Transformer.CapriMilli.V3.ExistsTrained

/-!
# A much wider Capri-Milli, all weights trained together: one write that answers

One block and one pass. If the table is small (`JointPaceTable.lean`) and the attention writes a
row of mean square at most `1 / 400`, then for every question some last write of mean square at most
`1` gives a loss of at most `96 exp (-C / 32)`, for `C` channels (`reaches_of_small`). With enough
channels that is below any bound. `JointPaceQuiet.lean` says when the attention writes so little.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`. One block and a small table are chosen here; the recorded network has four
blocks.
-/

@[expose] public section

open Transformer.Capri (Channel Token)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Landscape.Neural (dense meanSquare rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- With one block the last feed-forward layer reads the rows of the table after one attention. -/
theorem lastStream_of_one_block (one_block : shape.layers = 1) (activationBound : ℝ)
    (weights : Weights (divisionShape shape)) :
    lastStream activationBound weights =
      attendedRow weights (lastBlock (divisionShape shape)) := by
  have none : ((divisionShape shape).layers : ℕ) - 1 = 0 := by
    rw [show (divisionShape shape).layers = 1 from one_block, PNat.one_coe]
  funext question
  rw [lastStream, beforeLast, List.eq_nil_of_length_eq_zero (l := List.finRange _)
    (by rw [List.length_finRange, none])]
  rfl

/-- **Every question reaches a small loss with one write**, if the network has one block and one
pass, its table is small and its attention writes little. -/
theorem reaches_of_small (one_block : shape.layers = 1) (one_pass : shape.passes = 1)
    (activationBound : ℝ) {parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (small : SmallTable fun (token : Token (divisionShape shape).toShape) channel =>
      parameters (.table token channel))
    (quiet : ∀ question : Question, meanSquare (attentionWrite (WithLp.ofLp parameters)
      (lastBlock (divisionShape shape)) 2 fun key =>
        tableRow (WithLp.ofLp parameters) (questionTokens question key)) ≤ 1 / 400) :
    Reaches activationBound (96 * Real.exp (-((divisionShape shape).width / 32))) parameters := by
  have count : (Fintype.card (Channel (divisionShape shape).toShape) : ℝ) =
      (divisionShape shape).width := by rw [card_channel]
  have : Nonempty (Channel (divisionShape shape).toShape) :=
    Fintype.card_pos_iff.1 (by
      rw [card_channel]
      exact Nat.mul_pos shape.heads.pos (Nat.mul_pos two_pos shape.bands.pos))
  have scale_ge : 7 / 10 ≤ writeScale (divisionShape shape) := by
    have square := writeScale_sq (divisionShape shape)
    rw [show (divisionShape shape).layers = 1 from one_block,
      show (divisionShape shape).passes = 1 from one_pass, PNat.one_coe, Nat.cast_one] at square
    nlinarith [writeScale_pos (divisionShape shape)]
  intro question
  refine ⟨(23 / 5 : ℝ) • tableRow (WithLp.ofLp parameters) (residueToken (answer question)), ?_, ?_⟩
  · have size := (small.normalized_self (residueToken (answer question))).2
    rw [dotProduct_self_eq_card_mul] at size
    have positive : (0 : ℝ) < Fintype.card (Channel (divisionShape shape).toShape) := by
      exact_mod_cast Fintype.card_pos
    have bounded : meanSquare (tableRow (WithLp.ofLp parameters)
        (residueToken (shape := shape) (answer question))) ≤ 1 / 22 :=
      le_of_mul_le_mul_left (size.trans_eq (by ring)) positive
    have scaled : meanSquare ((23 / 5 : ℝ) • tableRow (WithLp.ofLp parameters)
        (residueToken (shape := shape) (answer question))) = (23 / 5) ^ 2 *
          meanSquare (tableRow (WithLp.ofLp parameters)
            (residueToken (shape := shape) (answer question))) := by
      simp only [meanSquare, Pi.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum, mul_div_assoc]
    rw [scaled]
    linarith
  · rw [lastStream_of_one_block one_block]
    refine (crossEntropy_le_of_margin (margin := (divisionShape shape).width / 32)
      fun other wrong => ?_).trans_eq ?_
    · have lead := small.lead_of_small scale_ge (quiet question) (residueToken question.2) wrong
      rw [count] at lead
      exact lead
    · have classes : (Fintype.card (Token (divisionShape shape).toShape) : ℝ) = 97 := by
        exact_mod_cast Fintype.card_fin 97
      rw [classes]
      norm_num

/-! The witness: the recorded shape with one block in place of four, a small table and zeros
everywhere else, so an attention that writes nothing. -/

/-- The recorded shape with one block. -/
abbrev oneBlockShape : Shape := ⟨⟨97, 4, 16, 1, 3, some 128⟩, 1⟩

example : ∃ parameters : EuclideanSpace ℝ (Coordinate (divisionShape oneBlockShape)),
    Reaches (shape := oneBlockShape) 6 (96 * Real.exp (-((128 : ℕ) / 32))) parameters := by
  obtain ⟨raw, small⟩ := exists_smallTable
    (token := Token (divisionShape oneBlockShape).toShape)
    (channel := Channel (divisionShape oneBlockShape).toShape)
    (by rw [Fintype.card_fin, card_channel]; decide)
  refine ⟨WithLp.toLp 2 fun
    | .table token channel => raw token channel
    | _ => 0, reaches_of_small (shape := oneBlockShape) rfl rfl 6 small fun question => ?_⟩
  simp [attentionWrite, dense, rmsNorm, meanSquare]

end Transformer.CapriMilli.Wide
