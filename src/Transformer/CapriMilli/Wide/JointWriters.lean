module

public import Transformer.CapriMilli.Wide.JointShort
public import Transformer.CapriMilli.V3.ExistsTrained

/-!
# A much wider Capri-Milli, all weights trained together: how many blocks must write

The stream starts as the row of the table of `c`, which is also the row that the class `c` is scored
against, and each write is short (`JointShort.lean`). So the right class overtakes `c` only after
enough writes. If only `writers` of the `L` blocks have a nonzero `Out` or `Down`, and the network
answers every question right in `R` passes, then any two rows of the table satisfy

`L · meanSquare (row - other row) < 8 R writers²` (`writers_of_right`).

Rows of mean square `1` that are orthogonal are at the mean square distance `2`, and then more than
`√(L / (4 R))` blocks have to write. This does not depend on the width of the feed-forward layer.

`JointEnough.lean` applies this to the last block alone.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, its opening comment and `struct Reference`,
in the real arithmetic of `CapriMilli.V3`.
-/

@[expose] public section

open Transformer.Capri (Channel Token)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Transformer.Landscape.Neural (meanSquare)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape} {activationBound : ℝ} {weights : Weights (divisionShape shape)}

/-- A row of the table minus another. -/
noncomputable def rowGap (weights : Weights (divisionShape shape)) (left right : ZMod 97) :
    Channel (divisionShape shape).toShape → ℝ :=
  tableRow weights (residueToken left) - tableRow weights (residueToken right)

theorem meanSquare_rowGap_comm (left right : ZMod 97) :
    meanSquare (rowGap weights left right) = meanSquare (rowGap weights right left) := by
  simp only [meanSquare, rowGap, Pi.sub_apply]
  congr 1
  exact Finset.sum_congr rfl fun channel _ => by ring

/-- **One right answer needs enough blocks that write**, if the row of the right class is not longer
than the row of `c`. -/
theorem writers_of_largestLogit {question : Question} (moved : answer question ≠ question.2)
    (shorter : tableRow weights (residueToken (answer question)) ⬝ᵥ
        tableRow weights (residueToken (answer question)) ≤
      tableRow weights (residueToken question.2) ⬝ᵥ tableRow weights (residueToken question.2))
    (right : LargestLogit activationBound weights question) :
    (shape.layers : ℕ) * meanSquare (rowGap weights (answer question) question.2) <
      8 * (shape.passes : ℕ) * (writers weights : ℝ) ^ 2 := by
  set gap := rowGap weights (answer question) question.2 with gap_eq
  set row := tableRow weights (residueToken question.2) with row_eq
  set scale := writeScale (divisionShape shape) with scale_eq
  have channels : (0 : ℝ) < Fintype.card (Channel (divisionShape shape).toShape) := by
    rw [card_channel]
    exact_mod_cast Nat.mul_pos shape.heads.pos (Nat.mul_pos two_pos shape.bands.pos)
  have moves := (abs_le.1 (abs_hidden_dotProduct_sub_le activationBound weights
    (questionTokens question) 2 gap)).2
  have ahead : 0 < V3.hidden activationBound weights (questionTokens question) 2 ⬝ᵥ gap := by
    have less := right (residueToken question.2) fun same =>
      moved (residueToken_injective same).symm
    rw [gap_eq, rowGap, dotProduct_sub, sub_pos]
    exact less
  have behind : row ⬝ᵥ gap ≤ -(gap ⬝ᵥ gap) / 2 := by
    have expand : gap ⬝ᵥ gap = tableRow weights (residueToken (answer question)) ⬝ᵥ
        tableRow weights (residueToken (answer question)) - row ⬝ᵥ row - 2 * (row ⬝ᵥ gap) := by
      rw [gap_eq, rowGap, ← row_eq, sub_dotProduct, dotProduct_sub, dotProduct_sub,
        dotProduct_comm (tableRow weights _) row]
      ring
    linarith
  change _ - row ⬝ᵥ gap ≤ _ at moves
  set size := gap ⬝ᵥ gap with size_eq
  have size_nonneg : 0 ≤ size := dotProduct_self_nonneg' _
  set reach := (shape.passes : ℕ) * (writers weights * (2 * scale)) with reach_eq
  have reach_nonneg : 0 ≤ reach := by
    have := (writeScale_pos (divisionShape shape)).le
    positivity
  have half : size / 2 <
      reach * √(Fintype.card (Channel (divisionShape shape).toShape) * size) := by
    have bound : (shape.passes : ℕ) * (writers weights * (2 * scale *
        √(Fintype.card (Channel (divisionShape shape).toShape) * size))) =
          reach * √(Fintype.card (Channel (divisionShape shape).toShape) * size) := by
      rw [reach_eq]
      ring
    rw [← bound]
    exact lt_of_lt_of_le (by linarith) moves
  have squares := pow_lt_pow_left₀ half (by positivity) two_ne_zero
  rw [mul_pow, Real.sq_sqrt (by positivity)] at squares
  have size_pos : 0 < size := by
    rcases size_nonneg.eq_or_lt with zero | positive
    · rw [← zero] at half
      simp at half
    · exact positive
  have divided : size < 4 * reach ^ 2 * Fintype.card (Channel (divisionShape shape).toShape) := by
    refine lt_of_mul_lt_mul_right ?_ size_pos.le
    linarith
  have scale_square := writeScale_sq (divisionShape shape)
  have mean : meanSquare gap = size / Fintype.card (Channel (divisionShape shape).toShape) := by
    simp only [meanSquare, size_eq, dotProduct, sq]
  rw [mean, ← mul_div_assoc, div_lt_iff₀ channels]
  have layers : (0 : ℝ) < (shape.layers : ℕ) := by exact_mod_cast shape.layers.pos
  refine (mul_lt_mul_of_pos_left divided layers).trans_eq ?_
  change 2 * (shape.layers : ℕ) * (shape.passes : ℕ) * scale ^ 2 = 1 at scale_square
  rw [reach_eq]
  linear_combination 8 * (shape.passes : ℕ) * (writers weights : ℝ) ^ 2 *
    Fintype.card (Channel (divisionShape shape).toShape) * scale_square

attribute [local instance] fact97 in
/-- **How many blocks must write.** If every question is answered right, any two rows of the table
are closer than `8 R writers² / L` in mean square. -/
theorem writers_of_right (right : ∀ question, LargestLogit activationBound weights question)
    {left other : ZMod 97} (different : left ≠ other) :
    (shape.layers : ℕ) * meanSquare (rowGap weights left other) <
      8 * (shape.passes : ℕ) * (writers weights : ℝ) ^ 2 := by
  have one_way {first second : ZMod 97} (different : first ≠ second)
      (shorter : tableRow weights (residueToken first) ⬝ᵥ tableRow weights (residueToken first) ≤
        tableRow weights (residueToken second) ⬝ᵥ tableRow weights (residueToken second)) :
      (shape.layers : ℕ) * meanSquare (rowGap weights first second) <
        8 * (shape.passes : ℕ) * (writers weights : ℝ) ^ 2 := by
    have value : answer ((first - second, 1), second) = first := by simp [answer]
    have bound := writers_of_largestLogit (question := ((first - second, 1), second))
      (by rw [value]; exact different) (by rw [value]; exact shorter) (right _)
    rwa [value] at bound
  rcases le_total (tableRow weights (residueToken left) ⬝ᵥ tableRow weights (residueToken left))
    (tableRow weights (residueToken other) ⬝ᵥ tableRow weights (residueToken other)) with le | le
  · exact one_way different le
  · rw [meanSquare_rowGap_comm]
    exact one_way different.symm le

/-! The witness: weights of the trained shape that answer everything, from `ExistsTrained.lean`. -/

example : ∃ weights : Weights trainedShape, (4 : ℝ) * meanSquare (rowGap (shape := trainedShape)
    weights 0 1) < 8 * 1 * (writers weights : ℝ) ^ 2 := by
  obtain ⟨weights, -, -, margin⟩ := exists_trained_weights_margin (activationBound := 6)
    (by norm_num) (margin := 0) (by norm_num)
  refine ⟨weights, ?_⟩
  have right (question : Question) : LargestLogit (shape := trainedShape) 6 weights question :=
    fun token wrong => by simpa using margin question token wrong
  exact_mod_cast writers_of_right (shape := trainedShape) right (left := 0) (other := 1) (by decide)

attribute [local instance] fact97 in
example : ∃ (weights : Weights trainedShape) (question : Question), (4 : ℕ) * meanSquare
    (rowGap (shape := trainedShape) weights (answer question) question.2) <
      8 * (1 : ℕ) * (writers weights : ℝ) ^ 2 := by
  obtain ⟨weights, -, -, margin⟩ := exists_trained_weights_margin (activationBound := 6)
    (by norm_num) (margin := 0) (by norm_num)
  have right (question : Question) : LargestLogit (shape := trainedShape) 6 weights question :=
    fun token wrong => by simpa using margin question token wrong
  have first : answer ((1, 1), 0) = 1 := by simp [answer]
  have second : answer ((-1, 1), 1) = 0 := by simp [answer]
  rcases le_total (tableRow weights (residueToken (shape := trainedShape) 1) ⬝ᵥ
      tableRow weights (residueToken (shape := trainedShape) 1))
    (tableRow weights (residueToken (shape := trainedShape) 0) ⬝ᵥ
      tableRow weights (residueToken (shape := trainedShape) 0)) with shorter | shorter
  · exact ⟨weights, ((1, 1), 0), writers_of_largestLogit (shape := trainedShape)
      (by rw [first]; decide) (by rw [first]; exact shorter) (right _)⟩
  · exact ⟨weights, ((-1, 1), 1), writers_of_largestLogit (shape := trainedShape)
      (by rw [second]; decide) (by rw [second]; exact shorter) (right _)⟩

end Transformer.CapriMilli.Wide
