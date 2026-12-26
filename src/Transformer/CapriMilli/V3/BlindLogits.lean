module

public import Transformer.CapriMilli.V3.BlindStream

/-!
# Attentions that read only whether a number is `0`: the first change of the logits

Source: `experiments/capri_milli_convergence/task.md`, hypothesis A, for
`experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`: the whole forward pass of
Capri-Milli v3, for any number of blocks, heads, bands, units and passes.

`OnlyZeroRead`: some rows are read by no attention. They are a subspace; the queries, keys and
values of all blocks are `0` on it, every feed-forward network writes into it, and the table rows of
any two nonzero numbers differ by one of its rows. So all that an attention can find out about a
number is whether it is `0`. The last position still sees its own `c` whole, its feed-forward
networks may do with it what they like, and so may the readout.

It is an exact condition on a checkpoint, met by special weights only. Nothing is said here of
checkpoints that meet it nearly.

`splits_logits`: at such a checkpoint the logits split. They depend on `a` only through whether it
is `0`, and not on `b`; and when the weights move in any direction, their first change is a part of
`a` plus a part of `b`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Row Token)
open Grokking.FlatSpectrum.DivisionSum (fact97)
open Landscape.Neural (analyticAt_parameter analyticAt_tiedReadout tiedReadout)

attribute [local instance] fact97

variable {shape : Shape} {point : EuclideanSpace ℝ (Coordinate shape)}

/-- **All that any attention can find out about a number is whether it is `0`.** -/
def OnlyZeroRead (weights : Weights (divisionShape shape)) : Prop :=
  ∃ unread : Submodule ℝ (Row (divisionShape shape).toShape ℝ), WritesUnread weights unread ∧
    ∀ first second : ZMod 97, first ≠ 0 → second ≠ 0 →
      tableRow weights (residueToken first) - tableRow weights (residueToken second) ∈ unread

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

end Transformer.CapriMilli.V3
