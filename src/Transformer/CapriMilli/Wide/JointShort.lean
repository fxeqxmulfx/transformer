module

public import Transformer.CapriMilli.Wide.JointPoint
public import Transformer.CapriMilli.V3.StaysRight

/-!
# A much wider Capri-Milli, all weights trained together: the writes are short

One visit of a block adds two writes to a row, each `γ = 1 / √(2 L R)` times a vector of mean square
below `1`. So the pairing of a row of the stream with a fixed vector moves by at most two short
writes for each visit of a block that writes, and a block whose `Out` and `Down` are zero leaves the
stream alone (`visit_of_not_writes`, `abs_hidden_dotProduct_sub_le`). `JointWriters.lean` draws the
conclusion: how many blocks have to write for right answers.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, its opening comment and `struct Reference`,
in the real arithmetic of `CapriMilli.V3.Defs`.
-/

@[expose] public section

open Transformer.Capri (Channel Layer Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Landscape.Neural (dense meanSquare rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape} {length : ℕ}

/-- A block writes if its `Out` or its `Down` is not zero. -/
def Writes (weights : Weights shape) (block : Layer shape.toShape) : Prop :=
  (∃ input output, weights (.out block input output) ≠ 0) ∨
    ∃ input output, weights (.down block input output) ≠ 0

open Classical in
/-- The number of blocks that write. -/
noncomputable def writers (weights : Weights shape) : ℕ :=
  (Finset.univ.filter (Writes weights)).card

/-- A write pairs with a vector to at most the root of `C` times the length of the vector. -/
theorem abs_rmsNorm_dotProduct_le {eps : ℝ} (eps_pos : 0 < eps) {index : Type*} [Fintype index]
    (vector direction : index → ℝ) :
    |rmsNorm eps vector ⬝ᵥ direction| ≤ √(Fintype.card index * (direction ⬝ᵥ direction)) := by
  refine Real.abs_le_sqrt ((dotProduct_sq_le _ _).trans ?_)
  exact mul_le_mul_of_nonneg_right (dotProduct_self_le_card (meanSquare_rmsNorm_lt eps_pos _).le)
    (dotProduct_self_nonneg' _)

/-- **A block that does not write leaves the stream alone.** -/
theorem visit_of_not_writes (activationBound : ℝ) {weights : Weights shape}
    {block : Layer shape.toShape} (still : ¬ Writes weights block)
    (rows : Fin length → Row shape.toShape ℝ) :
    visit activationBound weights block rows = rows := by
  simp only [Writes, not_or, not_exists, not_not] at still
  have attention (position : ℕ) (visible : Fin (position + 1) → Row shape.toShape ℝ) :
      attentionWrite weights block position visible = 0 := by
    funext channel
    simp [attentionWrite, dense, still.1, rmsNorm]
  have units (row : Row shape.toShape ℝ) :
      feedForwardWrite activationBound weights block row = 0 := by
    funext channel
    simp [feedForwardWrite, dense, still.2, rmsNorm]
  funext position channel
  simp [visit, afterAttention, addScaled, attention, units]

/-- One visit of a block moves the pairing of a row with a vector by at most two writes. -/
theorem abs_visit_dotProduct_sub_le (activationBound : ℝ) (weights : Weights shape)
    (block : Layer shape.toShape) (rows : Fin length → Row shape.toShape ℝ) (position : Fin length)
    (direction : Row shape.toShape ℝ) :
    |visit activationBound weights block rows position ⬝ᵥ direction -
        rows position ⬝ᵥ direction| ≤
      2 * writeScale shape *
        √(Fintype.card (Channel shape.toShape) * (direction ⬝ᵥ direction)) := by
  have split : visit activationBound weights block rows position = rows position +
      writeScale shape • (attentionWrite weights block position fun key =>
        rows (key.castLE position.isLt)) + writeScale shape •
          feedForwardWrite activationBound weights block
            (afterAttention weights block rows position) := rfl
  have first := abs_rmsNorm_dotProduct_le rowEps_pos (dense (fun input output =>
    weights (.out block input output)) (mixedValues weights block position fun key =>
      rows (key.castLE position.isLt))) direction
  have second := abs_rmsNorm_dotProduct_le rowEps_pos (dense (fun input output =>
    weights (.down block input output)) fun unit => boundedSilu activationBound
      (dense (fun input output => weights (.up block input output))
        (afterAttention weights block rows position) unit)) direction
  have scale_pos := writeScale_pos shape
  rw [split, add_dotProduct, add_dotProduct, smul_dotProduct, smul_dotProduct, smul_eq_mul,
    smul_eq_mul, add_assoc, add_sub_cancel_left]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul, abs_of_pos scale_pos]
  have both := add_le_add (mul_le_mul_of_nonneg_left first scale_pos.le)
    (mul_le_mul_of_nonneg_left second scale_pos.le)
  refine both.trans_eq ?_
  ring

/-- **All passes move the pairing of a row with a vector** by at most two writes for each visit of a
block that writes. -/
theorem abs_hidden_dotProduct_sub_le (activationBound : ℝ) (weights : Weights shape)
    (tokens : Fin length → Token shape.toShape) (position : Fin length)
    (direction : Row shape.toShape ℝ) :
    |V3.hidden activationBound weights tokens position ⬝ᵥ direction -
        tableRow weights (tokens position) ⬝ᵥ direction| ≤
      (shape.passes : ℕ) * (writers weights * (2 * writeScale shape *
        √(Fintype.card (Channel shape.toShape) * (direction ⬝ᵥ direction)))) := by
  classical
  set step := 2 * writeScale shape *
    √(Fintype.card (Channel shape.toShape) * (direction ⬝ᵥ direction)) with step_eq
  have step_nonneg : 0 ≤ step := by
    have := (writeScale_pos shape).le
    positivity
  have one_block (block : Layer shape.toShape) (rows : Fin length → Row shape.toShape ℝ) :
      |visit activationBound weights block rows position ⬝ᵥ direction -
        rows position ⬝ᵥ direction| ≤ if Writes weights block then step else 0 := by
    split_ifs with active
    · exact abs_visit_dotProduct_sub_le activationBound weights block rows position direction
    · rw [visit_of_not_writes activationBound active, sub_self, abs_zero]
  have blocks (list : List (Layer shape.toShape)) (rows : Fin length → Row shape.toShape ℝ) :
      |list.foldl (fun current block => visit activationBound weights block current) rows position
        ⬝ᵥ direction - rows position ⬝ᵥ direction| ≤
          (list.map fun block => if Writes weights block then step else 0).sum := by
    induction list generalizing rows with
    | nil => simp
    | cons block list induct =>
      rw [List.foldl_cons, List.map_cons, List.sum_cons]
      refine (abs_sub_le _ (visit activationBound weights block rows position ⬝ᵥ direction)
        _).trans ?_
      linarith [induct (visit activationBound weights block rows), one_block block rows]
  have one_pass (rows : Fin length → Row shape.toShape ℝ) :
      |V3.pass activationBound weights rows position ⬝ᵥ direction - rows position ⬝ᵥ direction| ≤
        writers weights * step := by
    refine (blocks (List.finRange (shape.layers : ℕ)) rows).trans_eq ?_
    rw [← List.ofFn_eq_map, List.sum_ofFn, ← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
    rfl
  have all_passes (passes : ℕ) (rows : Fin length → Row shape.toShape ℝ) :
      |(V3.pass activationBound weights)^[passes] rows position ⬝ᵥ direction -
        rows position ⬝ᵥ direction| ≤ passes * (writers weights * step) := by
    induction passes generalizing rows with
    | zero => simp
    | succ passes induct =>
      rw [Function.iterate_succ_apply]
      refine (abs_sub_le _ (V3.pass activationBound weights rows position ⬝ᵥ direction)
        _).trans ?_
      push_cast
      linarith [induct (V3.pass activationBound weights rows), one_pass rows]
  exact all_passes shape.passes _

/-! The witnesses: two vectors, and the zero weights of the trained shape, where no block writes. -/

example := abs_rmsNorm_dotProduct_le one_pos ![(1 : ℝ), 2] ![1, 1]

example := visit_of_not_writes (shape := trainedShape) 6 (weights := 0) (block := 0)
  (by simp [Writes]) (fun (_ : Fin 2) _ => 1)

end Transformer.CapriMilli.Wide
