module

public import Transformer.CapriMilli.V3.SpreadDefs

/-!
# Weights of Capri-Milli v3 that copy `c`, and weights that read `b` again

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, at the shape of the
recorded runs. These weights are written down by hand; no run ends at them. They serve as witnesses
for the statements about the spread of the readout's row within a cell.

`probeWeights entry strength` gives every residue its own channel of the table, with the given
entry. All blocks but the last write nothing (`visit_eq_self`). In the last block the attention
looks at the three positions evenly and turns the token `2` into the direction of the residue `3`,
with the given strength; every other token is passed over.

* At strength `0` the row at the position of `c` is the row of `c` in the table, for every triple
  (`readoutRow_probe`), so the network answers `c`.
* At a positive strength the triple `(0, 1, 5)` still has that row and the triple `(0, 2, 5)` of the
  same cell has another one, although the rows at the position of `c` are equal before the last
  block.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel Layer Row Token rowEps ssmaxRowLog)
open Landscape.Neural (dense meanSquare rmsNorm)

section Blocks

variable {shape : Shape} {length : ℕ}

theorem rmsNorm_zero_row {index : Type*} [Fintype index] (epsilon : ℝ) :
    rmsNorm epsilon (0 : index → ℝ) = 0 := by
  funext channel
  simp [rmsNorm]

theorem addScaled_zero (row : Row shape.toShape ℝ) : addScaled shape row 0 = row := by
  funext channel
  simp [addScaled]

/-- The feed-forward network writes nothing when its last matrix is zero. -/
theorem feedForwardWrite_eq_zero (activationBound : ℝ) {weights : Weights shape}
    {block : Layer shape.toShape} (down : ∀ input output, weights (.down block input output) = 0)
    (row : Row shape.toShape ℝ) : feedForwardWrite activationBound weights block row = 0 := by
  rw [feedForwardWrite, ← rmsNorm_zero_row rowEps]
  exact congrArg _ (funext fun channel => by simp [dense, down])

/-- **A block whose two output matrices are zero leaves the stream alone.** -/
theorem visit_eq_self (activationBound : ℝ) {weights : Weights shape} {block : Layer shape.toShape}
    (out : ∀ input output, weights (.out block input output) = 0)
    (down : ∀ input output, weights (.down block input output) = 0)
    (rows : Fin length → Row shape.toShape ℝ) :
    visit activationBound weights block rows = rows := by
  funext position
  have attention (visible) : attentionWrite weights block position visible = 0 := by
    rw [attentionWrite, ← rmsNorm_zero_row rowEps]
    exact congrArg _ (funext fun channel => by simp [dense, out])
  rw [visit, feedForwardWrite_eq_zero activationBound down, addScaled_zero, afterAttention,
    attention, addScaled_zero]

/-- At gain `0` a head looks at all visible positions evenly. -/
theorem attentionWeight_of_gain_eq_zero {weights : Weights shape} {block : Layer shape.toShape}
    {head : Capri.Head shape.toShape} (gain : weights (.gain block head) = 0) (position : ℕ)
    (visible : Fin (position + 1) → Row shape.toShape ℝ) (key : Fin (position + 1)) :
    attentionWeight weights block head position visible key = 1 / (position + 1) := by
  simp [attentionWeight, score, gain]

end Blocks

/-- A vector with one entry stays such a vector under RMSNorm. -/
theorem rmsNorm_piSingle {index : Type*} [Fintype index] [DecidableEq index] (epsilon : ℝ)
    (place : index) (value : ℝ) : rmsNorm epsilon (Pi.single place value) =
      Pi.single place (value / √(epsilon + value ^ 2 / Fintype.card index)) := by
  have size : meanSquare (Pi.single place value : index → ℝ) = value ^ 2 / Fintype.card index := by
    rw [meanSquare, Finset.sum_eq_single place]
    · rw [Pi.single_eq_same]
    · intro other _ different
      rw [Pi.single_eq_of_ne different, zero_pow two_ne_zero]
    · exact fun absent => absurd (Finset.mem_univ _) absent
  funext channel
  rw [rmsNorm, size]
  rcases eq_or_ne channel place with rfl | different
  · rw [Pi.single_eq_same, Pi.single_eq_same]
  · rw [Pi.single_eq_of_ne different, Pi.single_eq_of_ne different, zero_div]

/-- The channel of a residue in the table: 4 heads of 2 sides of 16 bands hold 128 of them. -/
def tokenChannel (token : Token trainedShape.toShape) : Channel trainedShape.toShape :=
  (⟨token.val / 32, by have := token.isLt; change _ < 4; change _ < 97 at this; omega⟩,
    ⟨token.val / 16 % 2, by omega⟩, ⟨token.val % 16, by change _ < 16; omega⟩)

theorem tokenChannel_injective : Function.Injective tokenChannel := by
  intro first second same
  simp only [tokenChannel, Prod.mk.injEq, Fin.mk.injEq] at same
  exact Fin.ext (by omega)

/-- Weights that copy `c`, and in the last block write the direction of `3` where they see `2`. -/
noncomputable def probeWeights (entry strength : ℝ) : Weights trainedShape
  | .table token channel => if channel = tokenChannel token then entry else 0
  | .projection block role input output =>
    if block = 3 ∧ role = 2 ∧ input = tokenChannel 2 ∧ output = tokenChannel 3 then strength else 0
  | .out block input output =>
    if block = 3 ∧ input = tokenChannel 3 ∧ output = tokenChannel 3 then 1 else 0
  | _ => 0

/-- The one entry of a normalized row of a table with the given `entry` in each row. -/
noncomputable def tableHeight (entry : ℝ) : ℝ := entry / √(rowEps + entry ^ 2 / 128)

theorem tableHeight_pos {entry : ℝ} (positive : 0 < entry) : 0 < tableHeight entry := by
  have := rowEps_pos
  rw [tableHeight]
  positivity

theorem tableRow_probe (entry strength : ℝ) (token : Token trainedShape.toShape) :
    tableRow (probeWeights entry strength) token =
      Pi.single (tokenChannel token) (tableHeight entry) := by
  have entries : (fun channel => probeWeights entry strength (.table token channel)) =
      Pi.single (tokenChannel token) entry := by
    funext channel
    rcases eq_or_ne channel (tokenChannel token) with rfl | different
    · simp [probeWeights]
    · simp [probeWeights, different]
  rw [tableRow, entries, rmsNorm_piSingle, tableHeight]
  simp

/-- Only the last block of `probeWeights` writes, and only its attention. -/
theorem hidden_probe (activationBound entry strength : ℝ) {length : ℕ}
    (tokens : Fin length → Token trainedShape.toShape) :
    hidden activationBound (probeWeights entry strength) tokens =
      afterAttention (probeWeights entry strength) 3 fun position =>
        tableRow (probeWeights entry strength) (tokens position) := by
  have quiet {block : Layer trainedShape.toShape} (early : block ≠ 3)
      (rows : Fin length → Row trainedShape.toShape ℝ) :
      visit activationBound (probeWeights entry strength) block rows = rows :=
    visit_eq_self activationBound (fun input output => by simp [probeWeights, early])
      (fun input output => rfl) rows
  have order : List.finRange (trainedShape.layers : ℕ) = [0, 1, 2, 3] := rfl
  change pass activationBound (probeWeights entry strength) _ = _
  rw [pass, order, List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons,
    List.foldl_nil, quiet (block := 0) (by decide), quiet (block := 1) (by decide),
    quiet (block := 2) (by decide)]
  funext position
  rw [visit, feedForwardWrite_eq_zero activationBound fun _ _ => rfl, addScaled_zero]

/-- The values that the last block of `probeWeights` mixes: the number of visible tokens `2`. -/
theorem mixedValues_probe (entry strength : ℝ) (position : ℕ)
    (visible : Fin (position + 1) → Token trainedShape.toShape) :
    mixedValues (probeWeights entry strength) 3 position
        (fun key => tableRow (probeWeights entry strength) (visible key)) =
      Pi.single (tokenChannel 3)
        ((∑ key, if visible key = 2 then tableHeight entry * strength else 0) /
          (position + 1)) := by
  have value (token : Token trainedShape.toShape) :
      projected (probeWeights entry strength) 3 2 (tableRow (probeWeights entry strength) token) =
        Pi.single (tokenChannel 3) (if token = 2 then tableHeight entry * strength else 0) := by
    funext output
    rw [projected, dense, tableRow_probe, Finset.sum_eq_single (tokenChannel token)]
    · rcases eq_or_ne token 2 with rfl | other
      · rcases eq_or_ne output (tokenChannel 3) with rfl | different
        · simp [probeWeights]
        · simp [probeWeights, different]
      · simp [probeWeights, other, tokenChannel_injective.ne other]
    · intro input _ different
      rw [Pi.single_eq_of_ne different, zero_mul]
    · exact fun absent => absurd (Finset.mem_univ _) absent
  funext channel
  simp only [mixedValues, value, attentionWeight_of_gain_eq_zero
    (weights := probeWeights entry strength) (block := 3) rfl, Prod.mk.eta]
  rcases eq_or_ne channel (tokenChannel 3) with rfl | different
  · simp only [Pi.single_eq_same, Finset.sum_div, one_div_mul_eq_div]
  · simp only [Pi.single_eq_of_ne different, mul_zero, Finset.sum_const_zero]

/-- The attention of the last block writes `γ` times one normalized entry. -/
theorem afterAttention_probe (entry strength : ℝ) {length : ℕ}
    (tokens : Fin length → Token trainedShape.toShape) (position : Fin length) :
    afterAttention (probeWeights entry strength) 3
        (fun place => tableRow (probeWeights entry strength) (tokens place)) position =
      Pi.single (tokenChannel (tokens position)) (tableHeight entry) + writeScale trainedShape •
        rmsNorm rowEps (Pi.single (tokenChannel 3)
          ((∑ key : Fin (position + 1),
            if tokens (key.castLE position.isLt) = 2 then tableHeight entry * strength else 0) /
              (position + 1))) := by
  have identity (value : ℝ) : dense (fun input output =>
      probeWeights entry strength (.out 3 input output)) (Pi.single (tokenChannel 3) value) =
        Pi.single (tokenChannel 3) value := by
    funext output
    rw [dense, Finset.sum_eq_single (tokenChannel 3)]
    · rcases eq_or_ne output (tokenChannel 3) with rfl | different
      · simp [probeWeights]
      · simp [probeWeights, different]
    · intro input _ different
      rw [Pi.single_eq_of_ne different, zero_mul]
    · exact fun absent => absurd (Finset.mem_univ _) absent
  rw [afterAttention, attentionWrite, mixedValues_probe, identity, tableRow_probe]
  rfl

end Transformer.CapriMilli.V3
