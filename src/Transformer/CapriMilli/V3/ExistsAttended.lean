module

public import Transformer.CapriMilli.V3.ExistsSwitch

/-!
# Weights that answer: what the attention adds in the limit

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, on the checkpoint of
`ExistsWeights.lean`. If the third row of the stream before a block tends to `Plan.limitRow`, the
row after its attention tends to `Plan.limitMiddle` (`tendsto_afterAttention`). The channel of the
constant holds `1` at every position, block and scale (`visit_constant`), so the heads keep their
gaze.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3.Plan

open Filter Topology
open Capri (Channel Layer Row rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question)
open Landscape.Neural (dense meanSquare rmsNorm)

variable {shape : Shape} {plan : Plan shape} {activationBound : ℝ} (question : Question)

/-- No block writes to the channel of the constant. -/
theorem visit_constant (scale : ℝ) (block : Layer (divisionShape shape).toShape)
    (rows : Fin 3 → Row (divisionShape shape).toShape ℝ) (position : Fin 3) :
    visit activationBound (plan.weights activationBound scale) block rows position
      (plan.channels (.inr .constant)) = rows position (plan.channels (.inr .constant)) := by
  rw [visit, addScaled, feedForwardWrite_constant, afterAttention, addScaled,
    attentionWrite_constant, mul_zero, add_zero, add_zero]

/-- The size of what the attention of blocks `1` and `2` writes is right: half the letter. -/
theorem eraser_eq (block : ℕ) (index : Fin 49) (early : block = 1 ∨ block = 2) :
    -plan.eraser block * plan.limitRow question block (.inl index) =
      √(rowEps / (1 - meanSquare (spread plan.channels (letters (-plan.erased) question.2)))) *
        (-plan.erased * code question.2 index) := by
  obtain ⟨one, two, _⟩ := limitRow_erased (plan := plan) question index
  rw [meanSquare_letters, neg_sq]
  rcases early with rfl | rfl
  · rw [one, eraser, ite_eq_left rfl, erased]
    ring
  · rw [two, eraser, ite_eq_right (by decide), erased]
    ring

/-- The attention of blocks `1` and `2` tends to half the letter of `c`, with a minus sign. -/
theorem tendsto_attentionWrite_letters (fits : plan.Fits)
    {block : Layer (divisionShape shape).toShape} (early : block.val = 1 ∨ block.val = 2)
    {rows : ℝ → Fin 3 → Row (divisionShape shape).toShape ℝ}
    (converges : Tendsto (fun scale => rows scale 2) atTop
      (𝓝 (spread plan.channels (plan.limitRow question block.val))))
    (one : ∀ scale position, rows scale position (plan.channels (.inr .constant)) = 1) :
    Tendsto (fun scale => attentionWrite (plan.weights activationBound scale) block 2
        fun key : Fin (2 + 1) => rows scale key) atTop
      (𝓝 (spread plan.channels (letters (-plan.erased) question.2))) := by
  have below : meanSquare (spread plan.channels (letters (-plan.erased) question.2)) < 1 := by
    rw [meanSquare_letters, neg_sq, div_lt_one card_channel_pos]
    exact fits.erased_size
  rw [← rmsNorm_unnormalize rowEps_pos below, unnormalize_spread]
  have written (scale : ℝ) := attentionWrite_letters plan activationBound scale fits.heads
    fits.last_mixes (visible := fun key : Fin (2 + 1) => rows scale key) (one scale)
    (by omega : block.val ≠ 0) (by omega)
  simp only [written]
  refine (((continuous_rmsNorm rowEps_pos).comp (continuous_spread plan.channels)).tendsto _).comp
    (tendsto_pi_nhds.2 fun place => ?_)
  cases place with
  | inl index =>
    have letter := (tendsto_pi_nhds.1 converges (plan.channels (.inl index))).const_mul
      (-plan.eraser block)
    rw [spread_apply, eraser_eq question block index early] at letter
    exact letter
  | inr slot => simp

/-- The row that the units of a block read tends to its limit. Block `0` sees the rows of the
table. -/
theorem tendsto_afterAttention (fits : plan.Fits) {block : Layer (divisionShape shape).toShape}
    {rows : ℝ → Fin 3 → Row (divisionShape shape).toShape ℝ}
    (converges : Tendsto (fun scale => rows scale 2) atTop
      (𝓝 (spread plan.channels (plan.limitRow question block.val))))
    (one : ∀ scale position, rows scale position (plan.channels (.inr .constant)) = 1)
    (fresh : block.val = 0 → ∀ scale position, rows scale position =
      tableRow (plan.weights activationBound scale) (questionTokens question position)) :
    Tendsto (fun scale => afterAttention (plan.weights activationBound scale) block (rows scale) 2)
      atTop (𝓝 (spread plan.channels (plan.limitMiddle question block.val))) := by
  have write : Tendsto (fun scale => attentionWrite (plan.weights activationBound scale) block 2
      fun key : Fin (2 + 1) => rows scale key) atTop (𝓝 (spread plan.channels
        (if block.val = 0 then Pi.single (.inr .difference)
          (squash rowEps (Fintype.card (Channel (divisionShape shape).toShape))
            (plan.small * plan.logarithm question.1.1 -
              plan.small * plan.logarithm (question.1.2 : ZMod 97)))
        else if block.val < 3 then letters (-plan.erased) question.2 else 0))) := by
    split_ifs with first early
    · refine tendsto_const_nhds.congr fun scale => ?_
      have row (position : Fin 3) (residue : ZMod 97)
          (token : questionTokens (shape := shape) question position = residueToken residue) :
          rows scale position = spread plan.channels (plan.rowValues residue) := by
        rw [fresh first, token, tableRow_weights _ _ _ _ (fits.rowValues_below residue)]
      rw [attentionWrite_difference plan activationBound scale (by linarith [fits.heads])
        fits.difference_mixes (one scale) first]
      change _ = spread plan.channels (Pi.single _ (squash _ _
        (rows scale 0 _ - rows scale 1 _)))
      rw [row 0 question.1.1 rfl, row 1 question.1.2 rfl, spread_apply, spread_apply]
      rfl
    · exact tendsto_attentionWrite_letters question fits (by omega) converges one
    · refine tendsto_const_nhds.congr fun scale => ?_
      rw [attentionWrite_eq_zero plan activationBound scale _ (by omega), spread_zero]
  rw [limitMiddle, attended, spread_add_smul]
  exact tendsto_pi_nhds.2 fun channel => (tendsto_pi_nhds.1 converges channel).add
    ((tendsto_pi_nhds.1 write channel).const_mul _)

end Transformer.CapriMilli.V3.Plan
