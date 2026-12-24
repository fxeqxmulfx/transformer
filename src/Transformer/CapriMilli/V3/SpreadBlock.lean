module

public import Transformer.CapriMilli.V3.SpreadActivation
public import Transformer.CapriMilli.V3.SpreadWitness

/-!
# How far a block of Capri-Milli v3 moves the rows of two streams apart

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`: a block adds to a row
the scaled normalized writes of its attention and of its feed-forward network. The bounds are not
in the source.

The feed-forward network reads the row alone, so it has a Lipschitz constant. The attention also
reads the rows before it. At the position of `c` these are the rows of `a` and `b`, which differ
between two triples of a cell. So the distance after a block cannot be bounded by the distance
before it alone (`SpreadReread.lean` has weights at which it is zero before the last block and not
after it). The bound here has a second term, for what the attention reads from the earlier
positions: if each of them gets at most the weight `rereadShare` and its row is within `reach`, the
values mixed by the attention are within `position · rereadShare · size of the value matrix · reach`
of the row's own value (`rowDistance_mixedValues_le`). The block as a whole is in
`SpreadVisit.lean`.

A `Region` names these two numbers and lower bounds on the mean squares before the two RMSNorms;
`InRegion` says that a stream visits a block there. All of it can be read off a pass of given
weights.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel Head Layer Row Token rowEps)
open Landscape.Neural (dense meanSquare meanSquare_nonneg rmsNorm)
open scoped NNReal

variable {shape : Shape} {length : ℕ}

/-- What is asked of a stream at the visit of a block, at one position. -/
structure Region where
  /-- A lower bound on the mean square of the attention's write before its RMSNorm. -/
  attentionFloor : ℝ≥0
  /-- A lower bound on the mean square of the feed-forward write before its RMSNorm. -/
  feedForwardFloor : ℝ≥0
  /-- An upper bound on the weight that a head gives to an earlier position. -/
  rereadShare : ℝ≥0
  /-- An upper bound on the distance of the row from the rows at the earlier positions. -/
  reach : ℝ≥0

/-- The rows that the attention at a position sees. -/
def visibleRows (rows : Fin length → Row shape.toShape ℝ) (position : Fin length) :
    Fin (position + 1) → Row shape.toShape ℝ :=
  fun key => rows (key.castLE position.isLt)

/-- The attention's write before its RMSNorm. -/
noncomputable def attentionSum (weights : Weights shape) (block : Layer shape.toShape)
    (rows : Fin length → Row shape.toShape ℝ) (position : Fin length) : Row shape.toShape ℝ :=
  dense (fun input output => weights (.out block input output))
    (mixedValues weights block position (visibleRows rows position))

/-- The feed-forward write before its RMSNorm. -/
noncomputable def feedForwardSum (activationBound : ℝ) (weights : Weights shape)
    (block : Layer shape.toShape) (row : Row shape.toShape ℝ) : Row shape.toShape ℝ :=
  dense (fun input output => weights (.down block input output)) fun unit =>
    boundedSilu activationBound (dense (fun input output => weights (.up block input output)) row
      unit)

/-- A stream meets the bounds of a region when it visits a block. -/
structure InRegion (activationBound : ℝ) (weights : Weights shape) (block : Layer shape.toShape)
    (region : Region) (rows : Fin length → Row shape.toShape ℝ) (position : Fin length) :
    Prop where
  attentionFloor_le : region.attentionFloor ≤ meanSquare (attentionSum weights block rows position)
  feedForwardFloor_le : region.feedForwardFloor ≤ meanSquare
    (feedForwardSum activationBound weights block (afterAttention weights block rows position))
  weight_le : ∀ (head : Head shape.toShape) (earlier : Fin position),
    attentionWeight weights block head position (visibleRows rows position) earlier.castSucc ≤
      region.rereadShare
  distance_le : ∀ earlier : Fin position,
    rowDistance (visibleRows rows position earlier.castSucc) (rows position) ≤ region.reach

theorem attentionWeight_nonneg (weights : Weights shape) (block : Layer shape.toShape)
    (head : Head shape.toShape) (position : ℕ)
    (visible : Fin (position + 1) → Row shape.toShape ℝ) (key : Fin (position + 1)) :
    0 ≤ attentionWeight weights block head position visible key :=
  div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)

/-- The weights of a head add up to one. -/
theorem sum_attentionWeight (weights : Weights shape) (block : Layer shape.toShape)
    (head : Head shape.toShape) (position : ℕ)
    (visible : Fin (position + 1) → Row shape.toShape ℝ) :
    ∑ key, attentionWeight weights block head position visible key = 1 := by
  simp only [attentionWeight, ← Finset.sum_div]
  exact div_self (Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty).ne'

theorem attentionWeight_le_one (weights : Weights shape) (block : Layer shape.toShape)
    (head : Head shape.toShape) (position : ℕ)
    (visible : Fin (position + 1) → Row shape.toShape ℝ) (key : Fin (position + 1)) :
    attentionWeight weights block head position visible key ≤ 1 := by
  rw [← sum_attentionWeight weights block head position visible]
  exact Finset.single_le_sum (fun other _ =>
    attentionWeight_nonneg weights block head position visible other) (Finset.mem_univ key)

/-- The region without floors, in which an earlier position may get all the attention. -/
def everywhere (reach : ℝ≥0) : Region := ⟨0, 0, 1, reach⟩

/-- **Every stream is in the region `everywhere`** once `reach` bounds its distances. -/
theorem inRegion_everywhere (activationBound : ℝ) (weights : Weights shape)
    (block : Layer shape.toShape) {rows : Fin length → Row shape.toShape ℝ} {position : Fin length}
    {reach : ℝ≥0} (near : ∀ earlier : Fin length, earlier ≤ position →
      rowDistance (rows earlier) (rows position) ≤ reach) :
    InRegion activationBound weights block (everywhere reach) rows position where
  attentionFloor_le := meanSquare_nonneg _
  feedForwardFloor_le := meanSquare_nonneg _
  weight_le _ _ := attentionWeight_le_one _ _ _ _ _ _
  distance_le earlier := near _ (Fin.le_def.2 earlier.isLt.le)

/-- Weights of heads between `0` and `share`, applied to a difference of two rows, make it at most
`share` times as long. -/
theorem norm_weighted_le {weight : Head shape.toShape → ℝ} {share : ℝ≥0}
    (nonneg : ∀ head, 0 ≤ weight head) (below : ∀ head, weight head ≤ share)
    (first second : Row shape.toShape ℝ) : ‖WithLp.toLp 2 fun channel : Channel shape.toShape =>
      weight channel.1 * (first channel - second channel)‖ ≤
        share * rowDistance first second := by
  refine le_of_sq_le_sq ?_ (mul_nonneg share.coe_nonneg (rowDistance_nonneg _ _))
  rw [mul_pow, rowDistance_sq, EuclideanSpace.real_norm_sq_eq, Finset.mul_sum]
  refine Finset.sum_le_sum fun channel _ => ?_
  rw [mul_pow]
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (nonneg _) (below _) 2) (sq_nonneg _)

/-- **The attention's mixture stays near the row's own value**, up to what it reads from the earlier
positions: their number times the largest weight times the size of the value matrix times the
largest distance. -/
theorem rowDistance_mixedValues_le (weights : Weights shape) (block : Layer shape.toShape)
    (position : ℕ) (visible : Fin (position + 1) → Row shape.toShape ℝ) {share reach : ℝ≥0}
    (weight_le : ∀ head (earlier : Fin position),
      attentionWeight weights block head position visible earlier.castSucc ≤ share)
    (distance_le : ∀ earlier : Fin position,
      rowDistance (visible earlier.castSucc) (visible (Fin.last position)) ≤ reach) :
    rowDistance (mixedValues weights block position visible)
        (projected weights block 2 (visible (Fin.last position))) ≤
      position * (share * (matrixSize (fun input output =>
        weights (.projection block 2 input output)) * reach)) := by
  set value := fun input output => weights (.projection block 2 input output)
  have split : WithLp.toLp 2 (mixedValues weights block position visible) -
      WithLp.toLp 2 (projected weights block 2 (visible (Fin.last position))) =
        ∑ earlier : Fin position, WithLp.toLp 2 fun channel : Channel shape.toShape =>
          attentionWeight weights block channel.1 position visible earlier.castSucc *
            (projected weights block 2 (visible earlier.castSucc) channel -
              projected weights block 2 (visible (Fin.last position)) channel) := by
    ext channel
    have total := sum_attentionWeight weights block channel.1 position visible
    rw [Fin.sum_univ_castSucc] at total
    simp only [PiLp.sub_apply, WithLp.ofLp_sum, Finset.sum_apply, mixedValues, Prod.mk.eta,
      Fin.sum_univ_castSucc, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
    linear_combination projected weights block 2 (visible (Fin.last position)) channel * total
  rw [rowDistance, split]
  refine (norm_sum_le _ _).trans ((Finset.sum_le_card_nsmul _ _ _ fun earlier _ => ?_).trans_eq
    (by rw [Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]))
  refine (norm_weighted_le (fun head =>
    attentionWeight_nonneg weights block head position visible _)
      (fun head => weight_le head earlier) _ _).trans ?_
  exact mul_le_mul_of_nonneg_left ((rowDistance_dense_le value _ _).trans
    (mul_le_mul_of_nonneg_left (distance_le earlier) (matrixSize_nonneg value))) share.coe_nonneg

/-! The witnesses: the zero weights, two tokens, one head of one band. -/

private def oneBlock : Shape := ⟨⟨2, 1, 1, 1, 3, some 1⟩, 1⟩

example := norm_weighted_le (shape := oneBlock) (weight := fun _ => 1 / 2) (share := 1)
  (fun _ => by norm_num) (fun _ => by norm_num) 1 0

example := rowDistance_mixedValues_le (shape := oneBlock) 0 0 1 0 (share := 1) (reach := 0)
  (fun head earlier => by
    rw [attentionWeight_of_gain_eq_zero rfl]
    norm_num)
  fun _ => (rowDistance_self _).le

example := inRegion_everywhere (shape := oneBlock) 6 0 0 (rows := fun _ : Fin 2 => 1)
  (position := 1) (reach := 0) fun _ _ => (rowDistance_self _).le

end Transformer.CapriMilli.V3
