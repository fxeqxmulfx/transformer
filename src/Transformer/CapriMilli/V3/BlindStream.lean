module

public import Transformer.CapriMilli.V3.AnalyticLoss
public import Transformer.CapriMilli.V3.BlindAttention
public import Transformer.CapriMilli.V3.BlindHidden

/-!
# A network that reads only whether a number is `0`: the first change of its logits

Source: `experiments/capri_milli_convergence/task.md`, hypothesis A, for
`experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`: the whole forward pass of
Capri-Milli v3, for any number of blocks, heads, bands, units and passes.

`OnlyZeroRead`: some rows are read by no attention. They are a subspace; the queries, keys and
values of all blocks are `0` on it, every feed-forward network writes into it, and the table rows of
any two nonzero numbers differ by one of its rows. So all that an attention can find out about a
number is whether it is `0`. The last position still sees its own `c` whole, its feed-forward
networks may do with it what they like, and so may the readout.

* `StreamSplits.visit`: a block keeps the rows at `a` and `b` separate up to the unread rows, and
  the row at `c` split.
* `splits_logits`: so the logits split. They depend on `a` only through whether it is `0`, and not
  on `b`; and when the weights move in any direction, their first change is a part of `a` plus a
  part of `b`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Layer Row Token)
open Landscape.Neural (analyticAt_parameter analyticAt_tiedReadout dense tiedReadout)

variable {shape : Shape}

/-- The attentions do not read the rows of `unread`, and the feed-forward networks write into them.
-/
def WritesUnread (weights : Weights shape) (unread : Submodule ℝ (Row shape.toShape ℝ)) : Prop :=
  (∀ block role, ∀ row ∈ unread, projected weights block role row = 0) ∧
    ∀ block values, dense (fun input output => weights (.down block input output)) values ∈ unread

/-- **All that any attention can find out about a number is whether it is `0`.** -/
def OnlyZeroRead (weights : Weights (divisionShape shape)) : Prop :=
  ∃ unread : Submodule ℝ (Row (divisionShape shape).toShape ℝ), WritesUnread weights unread ∧
    ∀ first second : ZMod 97, first ≠ 0 → second ≠ 0 →
      tableRow weights (residueToken first) - tableRow weights (residueToken second) ∈ unread

variable {point : EuclideanSpace ℝ (Coordinate shape)} {unread : Submodule ℝ (Row shape.toShape ℝ)}
  {rows : ZMod 97 → (ZMod 97)ˣ → EuclideanSpace ℝ (Coordinate shape) → Fin 3 → Row shape.toShape ℝ}

/-- The rows at `a` and `b` are separate up to the unread ones, and the row at `c` splits. -/
structure StreamSplits (unread : Submodule ℝ (Row shape.toShape ℝ)) (rows : ZMod 97 → (ZMod 97)ˣ →
    EuclideanSpace ℝ (Coordinate shape) → Fin 3 → Row shape.toShape ℝ)
    (point : EuclideanSpace ℝ (Coordinate shape)) : Prop where
  separate : ∀ position, Separate unread (fun numerator denominator other =>
    rows numerator denominator other position) point
  last : Splits (fun numerator denominator other => rows numerator denominator other 2) point

/-- What the feed-forward network of a block writes, as a function of the weights and the row. -/
lemma differentiableAt_feedForwardWrite (activationBound : ℝ) (block : Layer shape.toShape)
    (input : EuclideanSpace ℝ (Coordinate shape) × Row shape.toShape ℝ) :
    DifferentiableAt ℝ (fun other : EuclideanSpace ℝ (Coordinate shape) × Row shape.toShape ℝ =>
      feedForwardWrite activationBound (WithLp.ofLp other.1) block other.2) input :=
  differentiableAt_pi.2 fun channel => (analyticAt_feedForwardWrite activationBound
    (weights := fun other : EuclideanSpace ℝ (Coordinate shape) × Row shape.toShape ℝ =>
      WithLp.ofLp other.1)
    (fun coordinate => (analyticAt_parameter coordinate input.1).comp analyticAt_fst) block
    (fun channel => ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ)
      channel).analyticAt _).comp analyticAt_snd) channel).differentiableAt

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

section Division

open Grokking.FlatSpectrum.DivisionSum (fact97)

attribute [local instance] fact97

variable {place : EuclideanSpace ℝ (Coordinate (divisionShape shape))}

lemma differentiableAt_tableRow (token : Token shape.toShape) :
    DifferentiableAt ℝ (fun other : EuclideanSpace ℝ (Coordinate shape) =>
      tableRow (WithLp.ofLp other) token) point :=
  differentiableAt_pi.2 fun channel =>
    (analyticAt_tableRow (weights := WithLp.ofLp) (analyticAt_parameter · point) token
      channel).differentiableAt

/-- The table's rows of `a`, `b` and `c`. -/
theorem streamSplits_table {unread : Submodule ℝ (Row (divisionShape shape).toShape ℝ)}
    (alike : ∀ first second : ZMod 97, first ≠ 0 → second ≠ 0 →
      tableRow (WithLp.ofLp place) (residueToken first) -
        tableRow (WithLp.ofLp place) (residueToken second) ∈ unread) (summand : ZMod 97) :
    StreamSplits unread (fun numerator denominator other position =>
      tableRow (WithLp.ofLp other) (questionTokens ((numerator, denominator), summand) position))
      place := by
  have last : Splits (fun (_ : ZMod 97) (_ : (ZMod 97)ˣ)
      (other : EuclideanSpace ℝ (Coordinate (divisionShape shape))) =>
        tableRow (WithLp.ofLp other) (residueToken summand)) place :=
    Splits.const (differentiableAt_tableRow _)
  refine ⟨fun position => ?_, last⟩
  fin_cases position
  · refine ⟨fun _ _ => differentiableAt_tableRow _, fun first second _ _ same => ?_,
      .inr fun _ _ _ => rfl, fun first second one other _ direction => ?_⟩
    · by_cases zero : first = 0
      · have both : second = 0 := same.1 zero
        subst zero both
        change tableRow _ (residueToken 0) - tableRow _ (residueToken 0) ∈ unread
        rw [sub_self]
        exact unread.zero_mem
      · exact alike first second zero fun none => zero (same.2 none)
    · change fderiv ℝ (fun other => tableRow (WithLp.ofLp other) (residueToken first))
        place direction +
        fderiv ℝ (fun other => tableRow (WithLp.ofLp other) (residueToken second)) place direction -
          (fderiv ℝ (fun other => tableRow (WithLp.ofLp other) (residueToken second))
            place direction +
            fderiv ℝ (fun other => tableRow (WithLp.ofLp other) (residueToken first)) place
              direction) ∈ unread
      rw [add_comm, sub_self]
      exact unread.zero_mem
  · refine ⟨fun _ _ => differentiableAt_tableRow _, fun _ _ one other _ =>
      alike one other one.ne_zero other.ne_zero, .inl fun _ _ _ _ => rfl,
      fun first second one other _ direction => ?_⟩
    change fderiv ℝ (fun place => tableRow (WithLp.ofLp place) (residueToken (one : ZMod 97))) place
        direction + fderiv ℝ (fun place => tableRow (WithLp.ofLp place)
          (residueToken (other : ZMod 97))) place direction -
      (fderiv ℝ (fun place => tableRow (WithLp.ofLp place) (residueToken (one : ZMod 97))) place
        direction + fderiv ℝ (fun place => tableRow (WithLp.ofLp place)
          (residueToken (other : ZMod 97))) place direction) ∈ unread
    rw [sub_self]
    exact unread.zero_mem
  · exact last.separate

/-- **The logits split.** At a checkpoint whose attentions read only whether a number is `0`, they
depend on `a` only through whether it is `0`, and not on `b`; and when the weights begin to move,
their change is a part of `a` plus a part of `b`, for `a ≠ 0`. -/
theorem splits_logits (read : OnlyZeroRead (WithLp.ofLp place)) (activationBound : ℝ)
    (summand : ZMod 97) (candidate : Token (divisionShape shape).toShape) :
    Splits (fun numerator denominator other => questionLogits activationBound (WithLp.ofLp other)
      ((numerator, denominator), summand) candidate) place := by
  obtain ⟨unread, writes, alike⟩ := read
  have stream := ((streamSplits_table alike summand).iterate writes activationBound
    shape.passes).last
  refine ((Splits.const (function := fun other :
    EuclideanSpace ℝ (Coordinate (divisionShape shape)) => other) differentiableAt_id).prodMk
      stream).map (map := fun input : EuclideanSpace ℝ (Coordinate (divisionShape shape)) ×
        Row (divisionShape shape).toShape ℝ =>
          tiedReadout (tableRow (WithLp.ofLp input.1)) input.2 candidate) fun input => ?_
  exact (analyticAt_tiedReadout (fun token channel => (analyticAt_tableRow (weights := WithLp.ofLp)
    (analyticAt_parameter · input.1) token channel).comp analyticAt_fst) (fun channel =>
      ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) channel).analyticAt _).comp
        analyticAt_snd) candidate).differentiableAt

end Division

end Transformer.CapriMilli.V3
