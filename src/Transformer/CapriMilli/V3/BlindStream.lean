module

public import Transformer.CapriMilli.V3.AnalyticLoss
public import Transformer.CapriMilli.V3.BlindAttention
public import Transformer.CapriMilli.V3.BlindHidden

/-!
# A block keeps the parts of `a` and `b` separate

Source: `experiments/capri_milli_convergence/task.md`, hypothesis A, for
`experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`: the blocks and the passes of
Capri-Milli v3, for any number of blocks, heads, bands, units and passes.

`WritesUnread`: some rows are read by no attention. They are a subspace; the queries, keys and
values of all blocks are `0` on it, and every feed-forward network writes into it.

* `StreamSplits.visit`: then a block keeps the rows at `a` and `b` separate up to the unread rows,
  and the row at `c` split.
* `StreamSplits.iterate`: and so does any number of passes. `BlindLogits` starts them at the table.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Layer Row)
open Landscape.Neural (dense)

variable {shape : Shape}

/-- The attentions do not read the rows of `unread`, and the feed-forward networks write into them.
-/
def WritesUnread (weights : Weights shape) (unread : Submodule ℝ (Row shape.toShape ℝ)) : Prop :=
  (∀ block role, ∀ row ∈ unread, projected weights block role row = 0) ∧
    ∀ block values, dense (fun input output => weights (.down block input output)) values ∈ unread

variable {point : EuclideanSpace ℝ (Coordinate shape)} {unread : Submodule ℝ (Row shape.toShape ℝ)}
  {rows : ZMod 97 → (ZMod 97)ˣ → EuclideanSpace ℝ (Coordinate shape) → Fin 3 → Row shape.toShape ℝ}

/-- The rows at `a` and `b` are separate up to the unread ones, and the row at `c` splits. -/
structure StreamSplits (unread : Submodule ℝ (Row shape.toShape ℝ)) (rows : ZMod 97 → (ZMod 97)ˣ →
    EuclideanSpace ℝ (Coordinate shape) → Fin 3 → Row shape.toShape ℝ)
    (point : EuclideanSpace ℝ (Coordinate shape)) : Prop where
  separate : ∀ position, Separate unread (fun numerator denominator other =>
    rows numerator denominator other position) point
  last : Splits (fun numerator denominator other => rows numerator denominator other 2) point

/-- The feed-forward network writes into the unread rows. -/
lemma feedForwardWrite_mem (writes : WritesUnread (WithLp.ofLp point) unread) (activationBound : ℝ)
    (block : Layer shape.toShape) (row : Row shape.toShape ℝ) :
    feedForwardWrite activationBound (WithLp.ofLp point) block row ∈ unread := by
  have inside := writes.2 block fun unit => boundedSilu activationBound
    (dense (fun input output => WithLp.ofLp point (.up block input output)) row unit)
  have member := unread.smul_mem (√(Capri.rowEps + Landscape.Neural.meanSquare
    (dense (fun input output => WithLp.ofLp point (.down block input output)) fun unit =>
      boundedSilu activationBound (dense (fun input output =>
        WithLp.ofLp point (.up block input output)) row unit))))⁻¹ inside
  convert member using 1
  funext channel
  simp only [feedForwardWrite, Landscape.Neural.rmsNorm, Pi.smul_apply, smul_eq_mul, div_eq_inv_mul]

/-- **A block keeps the split.** -/
theorem StreamSplits.visit (stream : StreamSplits unread rows point)
    (writes : WritesUnread (WithLp.ofLp point) unread) (activationBound : ℝ)
    (block : Layer shape.toShape) :
    StreamSplits unread (fun numerator denominator other => V3.visit activationBound
      (WithLp.ofLp other) block (rows numerator denominator other)) point := by
  have attention (position : Fin 3) := splits_attentionWrite (position := position) (block := block)
    (fun key : Fin ((position : ℕ) + 1) => stream.separate (key.castLE position.isLt))
      (writes.1 block)
  have after (position : Fin 3) :=
    (stream.separate position).add_smul (attention position) (writeScale shape)
  refine ⟨fun position => (after position).add_hidden
    (differentiableAt_feedForwardWrite activationBound block)
    (feedForwardWrite_mem writes activationBound block) (writeScale shape), ?_⟩
  have whole : Splits (fun numerator denominator other => (rows numerator denominator other 2,
      attentionWrite (WithLp.ofLp other) block (2 : Fin 3) fun key : Fin (((2 : Fin 3) : ℕ) + 1) =>
        rows numerator denominator other (key.castLE (2 : Fin 3).isLt))) point :=
    stream.last.prodMk (attention 2)
  have moved := whole.map (map := fun pair : Row shape.toShape ℝ × Row shape.toShape ℝ =>
    pair.1 + writeScale shape • pair.2) fun _ => by fun_prop
  exact ((Splits.const (function := fun other : EuclideanSpace ℝ (Coordinate shape) => other)
    differentiableAt_id).prodMk moved).map (map := fun input :
      EuclideanSpace ℝ (Coordinate shape) × Row shape.toShape ℝ => input.2 + writeScale shape •
        feedForwardWrite activationBound (WithLp.ofLp input.1) block input.2) fun input =>
    differentiableAt_snd.fun_add
      ((differentiableAt_feedForwardWrite activationBound block input).fun_const_smul
        (writeScale shape))

/-- A pass keeps the split. -/
theorem StreamSplits.pass (stream : StreamSplits unread rows point)
    (writes : WritesUnread (WithLp.ofLp point) unread) (activationBound : ℝ) :
    StreamSplits unread (fun numerator denominator other => V3.pass activationBound
      (WithLp.ofLp other) (rows numerator denominator other)) point := by
  unfold V3.pass
  generalize List.finRange (shape.layers : ℕ) = blocks
  induction blocks generalizing rows with
  | nil => exact stream
  | cons block blocks step => exact step (stream.visit writes activationBound block)

/-- Any number of passes keeps the split. -/
theorem StreamSplits.iterate (stream : StreamSplits unread rows point)
    (writes : WritesUnread (WithLp.ofLp point) unread) (activationBound : ℝ) (passes : ℕ) :
    StreamSplits unread (fun numerator denominator other => (V3.pass activationBound
      (WithLp.ofLp other))^[passes] (rows numerator denominator other)) point := by
  induction passes generalizing rows with
  | zero => exact stream
  | succ passes step => exact step (stream.pass writes activationBound)

end Transformer.CapriMilli.V3
