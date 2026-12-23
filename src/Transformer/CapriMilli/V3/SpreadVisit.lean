module

public import Transformer.CapriMilli.V3.SpreadBlock

/-!
# One block multiplies the spread by its growth, and adds what it reads again

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, `visit`: a row `x`
becomes `x + γ rms(Out · mixed)` and then `x + γ rms(Down · f(Up · x))`. The bounds are not in the
source.

For two streams in a `Region` let `δ` be the distance of their rows at a position. The attention of
a block changes it by at most `attentionStretch · (δ + rereadDistance)`, its feed-forward network by
at most `feedForwardStretch` times the distance it finds, where

* `attentionStretch = γ ‖Out‖ ‖Value‖ / √(ε + attentionFloor)`,
* `feedForwardStretch = γ · 11/10 · ‖Up‖ ‖Down‖ / √(ε + feedForwardFloor)`,
* `rereadDistance = 2 · position · rereadShare · reach`.

So after the block the distance is at most `growth · (δ + reread)`, with
`growth = (1 + attentionStretch) (1 + feedForwardStretch)` and
`reread = attentionStretch · rereadDistance` (`rowDistance_visit_le`). At `rereadShare = 0`, when
the attention of the position looks at itself alone, a block is Lipschitz with the constant
`growth`.

The numbers can be computed from given weights: the sizes of the matrices are at most the roots of
their sums of squares (`matrixSize_le`), and the region is read off the passes. With floors `0` the
bounds hold for all rows, but with the factor `1 / √ε`, about `316`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel Head Layer Row Token rowEps)
open Landscape.Neural (dense meanSquare rmsNorm)
open scoped NNReal

variable {shape : Shape} {length : ℕ}

/-- `γ ‖Out‖ ‖Value‖ / √(ε + attentionFloor)`. -/
noncomputable def attentionStretch (weights : Weights shape) (region : Region)
    (block : Layer shape.toShape) : ℝ :=
  writeScale shape * (matrixSize (fun input output => weights (.out block input output)) *
    matrixSize (fun input output => weights (.projection block 2 input output)) /
      √(rowEps + region.attentionFloor))

/-- `γ · 11/10 · ‖Up‖ ‖Down‖ / √(ε + feedForwardFloor)`. -/
noncomputable def feedForwardStretch (weights : Weights shape) (region : Region)
    (block : Layer shape.toShape) : ℝ :=
  writeScale shape * (matrixSize (fun input output => weights (.down block input output)) *
    (11 / 10 * matrixSize (fun input output => weights (.up block input output))) /
      √(rowEps + region.feedForwardFloor))

/-- The factor by which a block multiplies the distance of two rows. -/
noncomputable def growth (weights : Weights shape) (region : Region)
    (block : Layer shape.toShape) : ℝ :=
  (1 + attentionStretch weights region block) * (1 + feedForwardStretch weights region block)

/-- The distance that a block adds by reading the earlier positions again. -/
noncomputable def reread (weights : Weights shape) (region : Region) (position : ℕ)
    (block : Layer shape.toShape) : ℝ :=
  attentionStretch weights region block * (2 * position * region.rereadShare * region.reach)

theorem attentionStretch_nonneg (weights : Weights shape) (region : Region)
    (block : Layer shape.toShape) : 0 ≤ attentionStretch weights region block :=
  mul_nonneg (writeScale_pos shape).le (div_nonneg
    (mul_nonneg (matrixSize_nonneg _) (matrixSize_nonneg _)) (Real.sqrt_nonneg _))

theorem feedForwardStretch_nonneg (weights : Weights shape) (region : Region)
    (block : Layer shape.toShape) : 0 ≤ feedForwardStretch weights region block :=
  mul_nonneg (writeScale_pos shape).le (div_nonneg (mul_nonneg (matrixSize_nonneg _)
    (mul_nonneg (by norm_num) (matrixSize_nonneg _))) (Real.sqrt_nonneg _))

theorem one_le_growth (weights : Weights shape) (region : Region) (block : Layer shape.toShape) :
    1 ≤ growth weights region block :=
  one_le_mul_of_one_le_of_one_le
    (le_add_of_nonneg_right (attentionStretch_nonneg weights region block))
    (le_add_of_nonneg_right (feedForwardStretch_nonneg weights region block))

theorem reread_nonneg (weights : Weights shape) (region : Region) (position : ℕ)
    (block : Layer shape.toShape) : 0 ≤ reread weights region position block :=
  mul_nonneg (attentionStretch_nonneg weights region block) (by positivity)

variable {activationBound : ℝ} {weights : Weights shape} {block : Layer shape.toShape}
  {region : Region} {first second : Fin length → Row shape.toShape ℝ} {position : Fin length}

/-- The attention of a block moves two rows apart by at most `attentionStretch` times their
distance and the distance that it reads from the earlier positions. -/
theorem rowDistance_afterAttention_le
    (first_in : InRegion activationBound weights block region first position)
    (second_in : InRegion activationBound weights block region second position) :
    rowDistance (afterAttention weights block first position)
        (afterAttention weights block second position) ≤
      rowDistance (first position) (second position) + attentionStretch weights region block *
        (rowDistance (first position) (second position) +
          2 * position * region.rereadShare * region.reach) := by
  set out := fun input output => weights (.out block input output)
  set value := fun input output => weights (.projection block 2 input output)
  set delta := rowDistance (first position) (second position)
  have mixed : rowDistance (mixedValues weights block position (visibleRows first position))
      (mixedValues weights block position (visibleRows second position)) ≤
        matrixSize value * (delta + 2 * position * region.rereadShare * region.reach) := by
    have near_first := rowDistance_mixedValues_le weights block position
      (visibleRows first position) first_in.weight_le first_in.distance_le
    have near_second := rowDistance_mixedValues_le weights block position
      (visibleRows second position) second_in.weight_le second_in.distance_le
    rw [rowDistance_comm] at near_second
    have own := rowDistance_dense_le value (first position) (second position)
    have through := rowDistance_triangle
      (mixedValues weights block position (visibleRows first position))
      (projected weights block 2 (first position))
      (mixedValues weights block position (visibleRows second position))
    have onward := rowDistance_triangle (projected weights block 2 (first position))
      (projected weights block 2 (second position))
      (mixedValues weights block position (visibleRows second position))
    change _ ≤ matrixSize value * delta at own
    change rowDistance _ (projected weights block 2 (first position)) ≤ _ at near_first
    change rowDistance (projected weights block 2 (second position)) _ ≤ _ at near_second
    change rowDistance (projected weights block 2 (first position))
      (projected weights block 2 (second position)) ≤ _ at own
    linarith
  have write : rowDistance (rmsNorm rowEps (attentionSum weights block first position))
      (rmsNorm rowEps (attentionSum weights block second position)) ≤
        matrixSize out * (matrixSize value *
          (delta + 2 * position * region.rereadShare * region.reach)) /
            √(rowEps + region.attentionFloor) :=
    (rowDistance_rmsNorm_le rowEps_pos region.attentionFloor.coe_nonneg first_in.attentionFloor_le
      second_in.attentionFloor_le).trans (div_le_div_of_nonneg_right
        ((rowDistance_dense_le out _ _).trans (mul_le_mul_of_nonneg_left mixed
          (matrixSize_nonneg out))) (Real.sqrt_nonneg _))
  refine (rowDistance_add_le (first position) (second position) _ _ (writeScale shape)).trans ?_
  rw [abs_of_pos (writeScale_pos shape)]
  refine add_le_add le_rfl ((mul_le_mul_of_nonneg_left write (writeScale_pos shape).le).trans_eq ?_)
  rw [attentionStretch]
  ring

/-- The feed-forward network of a block multiplies a distance by at most
`1 + feedForwardStretch`. -/
theorem rowDistance_feedForward_le (bound_pos : 0 < activationBound)
    {firstRow secondRow : Row shape.toShape ℝ}
    (first_large : region.feedForwardFloor ≤
      meanSquare (feedForwardSum activationBound weights block firstRow))
    (second_large : region.feedForwardFloor ≤
      meanSquare (feedForwardSum activationBound weights block secondRow)) :
    rowDistance (addScaled shape firstRow (feedForwardWrite activationBound weights block firstRow))
        (addScaled shape secondRow (feedForwardWrite activationBound weights block secondRow)) ≤
      (1 + feedForwardStretch weights region block) * rowDistance firstRow secondRow := by
  set up := fun input output => weights (.up block input output)
  set down := fun input output => weights (.down block input output)
  have units := (rowDistance_boundedSilu_le bound_pos (dense up firstRow)
    (dense up secondRow)).trans (mul_le_mul_of_nonneg_left (rowDistance_dense_le up _ _)
        (by norm_num : (0 : ℝ) ≤ 11 / 10))
  have write : rowDistance (feedForwardWrite activationBound weights block firstRow)
      (feedForwardWrite activationBound weights block secondRow) ≤
        matrixSize down * (11 / 10 * (matrixSize up * rowDistance firstRow secondRow)) /
          √(rowEps + region.feedForwardFloor) :=
    (rowDistance_rmsNorm_le rowEps_pos region.feedForwardFloor.coe_nonneg first_large
      second_large).trans (div_le_div_of_nonneg_right ((rowDistance_dense_le down _ _).trans
        (mul_le_mul_of_nonneg_left units (matrixSize_nonneg down))) (Real.sqrt_nonneg _))
  refine (rowDistance_add_le firstRow secondRow _ _ (writeScale shape)).trans ?_
  rw [abs_of_pos (writeScale_pos shape), add_mul, one_mul]
  refine add_le_add le_rfl ((mul_le_mul_of_nonneg_left write (writeScale_pos shape).le).trans_eq ?_)
  rw [feedForwardStretch]
  ring

/-- **A block multiplies the distance of two rows by at most its growth**, after adding what its
attention reads again from the earlier positions. -/
theorem rowDistance_visit_le (bound_pos : 0 < activationBound)
    (first_in : InRegion activationBound weights block region first position)
    (second_in : InRegion activationBound weights block region second position) :
    rowDistance (visit activationBound weights block first position)
        (visit activationBound weights block second position) ≤
      growth weights region block * (rowDistance (first position) (second position) +
        reread weights region position block) := by
  have attention := rowDistance_afterAttention_le first_in second_in
  have feedForward := rowDistance_feedForward_le bound_pos first_in.feedForwardFloor_le
    second_in.feedForwardFloor_le
  refine feedForward.trans ?_
  rw [growth, mul_comm (1 + attentionStretch _ _ _), mul_assoc]
  refine mul_le_mul_of_nonneg_left (attention.trans ?_)
    (by linarith [feedForwardStretch_nonneg weights region block])
  have extra := mul_nonneg (attentionStretch_nonneg weights region block)
    (reread_nonneg weights region position block)
  rw [reread] at extra ⊢
  linarith

/-! The witness: two constant streams of length two, in the region without floors. -/

private def twoTokens : Shape := ⟨⟨2, 1, 1, 1, 3, some 1⟩, 1⟩

private theorem constant_in (weights : Weights twoTokens) (value : ℝ) :
    InRegion 6 weights 0 (everywhere 0) (fun _ : Fin 2 => fun _ => value) 1 :=
  inRegion_everywhere 6 weights 0 fun _ _ => (rowDistance_self _).le

example (weights : Weights twoTokens) := rowDistance_afterAttention_le
  (constant_in weights 1) (constant_in weights 2)

example (weights : Weights twoTokens) := rowDistance_feedForward_le (block := 0) (by norm_num)
  (constant_in weights 1).feedForwardFloor_le (constant_in weights 2).feedForwardFloor_le

example (weights : Weights twoTokens) :=
  rowDistance_visit_le (by norm_num) (constant_in weights 1) (constant_in weights 2)

end Transformer.CapriMilli.V3
