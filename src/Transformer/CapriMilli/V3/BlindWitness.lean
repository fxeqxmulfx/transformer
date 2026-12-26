module

public import Transformer.CapriMilli.V3.BlindLoss

/-!
# Checkpoints of Capri-Milli v3 that know only whether a number is `0`

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*, for the network of
`experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`.

* `onlyZeroRead_of_projections`: the checkpoints whose queries, keys and values are all `0`,
  whatever the other weights are.
* `onlyZeroRead_of_channel`: checkpoints whose attentions do tell `0` from the other numbers, by one
  channel that they read alone.

The two witnesses of `BlindLoss` in this file, at the shape that was trained, are the simplest of
each kind and answer next to nothing: many rows of their tables are equal. `BlindGuess` has one with
the answers of the standstill.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Finset
open Capri (Channel)
open Grokking.FlatSpectrum.DivisionSum (fact97)
open Landscape.Neural (dense)

attribute [local instance] fact97

variable {shape : Shape}

/-- With all queries, keys and values `0`, whatever the other weights are, no attention reads
anything. -/
theorem onlyZeroRead_of_projections {weights : Weights (divisionShape shape)}
    (silent : ∀ block role input output, weights (.projection block role input output) = 0) :
    OnlyZeroRead weights :=
  ⟨⊤, ⟨fun block role row _ => by
      funext output
      simp [projected, dense, silent], fun _ _ => Submodule.mem_top⟩,
    fun _ _ _ _ => Submodule.mem_top⟩

/-- **A checkpoint whose attentions tell `0` from the other numbers by one channel**: they read this
channel alone, the feed-forward networks do not write to it, and in it the normalized rows of all
nonzero numbers have the same value. The rest is free. -/
theorem onlyZeroRead_of_channel {weights : Weights (divisionShape shape)}
    (channel : Channel (divisionShape shape).toShape)
    (alone : ∀ block role input output, input ≠ channel →
      weights (.projection block role input output) = 0)
    (free : ∀ block input, weights (.down block input channel) = 0)
    (alike : ∀ first second : ZMod 97, first ≠ 0 → second ≠ 0 →
      tableRow weights (residueToken first) channel = tableRow weights
        (residueToken second) channel) :
    OnlyZeroRead weights := by
  refine ⟨LinearMap.ker (LinearMap.proj (R := ℝ) (φ := fun _ => ℝ) channel), ⟨?_, ?_⟩, ?_⟩
  · intro block role row member
    rw [LinearMap.mem_ker, LinearMap.proj_apply] at member
    funext output
    refine sum_eq_zero fun input _ => ?_
    change row input * weights (.projection block role input output) = 0
    by_cases same : input = channel
    · rw [same, member, zero_mul]
    · rw [alone block role input output same, mul_zero]
  · intro block values
    rw [LinearMap.mem_ker, LinearMap.proj_apply]
    refine sum_eq_zero fun input _ => ?_
    change values input * weights (.down block input channel) = 0
    rw [free block input, mul_zero]
  · intro first second first_ne second_ne
    rw [LinearMap.mem_ker, LinearMap.proj_apply, Pi.sub_apply, alike first second
      first_ne second_ne, sub_self]

/-! The witnesses, at the trained shape. In the first all matrices are `1` but for the queries, keys
and values. In the second the attentions tell `0` from the rest: the table is `0` for the number `0`
and `1` for all others, and the attentions copy one channel to all. -/

private noncomputable def deaf : EuclideanSpace ℝ (Coordinate trainedShape) :=
  WithLp.toLp 2 fun
    | .projection _ _ _ _ => 0
    | _ => 1

private theorem deaf_reads : OnlyZeroRead (shape := trainedShape) (WithLp.ofLp deaf) :=
  onlyZeroRead_of_projections fun _ _ _ _ => rfl

example := gradient_meanLoss_of_onlyZeroRead (shape := trainedShape) deaf_reads 6

example := floor_lt_meanLoss_of_onlyZeroRead (shape := trainedShape) deaf_reads 6

example := card_largestLogit_le_of_onlyZeroRead (shape := trainedShape) deaf_reads 6

private noncomputable def zeroReader : EuclideanSpace ℝ (Coordinate trainedShape) :=
  WithLp.toLp 2 fun
    | .table token _ => if token = 0 then 0 else 1
    | .projection _ _ input _ => if input = (0, 0, 0) then 1 else 0
    | .down _ _ output => if output = (0, 0, 0) then 0 else 1
    | _ => 1

private theorem zeroReader_reads : OnlyZeroRead (shape := trainedShape)
    (WithLp.ofLp zeroReader) := by
  refine onlyZeroRead_of_channel (shape := trainedShape) (0, 0, 0)
    (fun _ _ _ _ other => ite_eq_right other)
    (fun _ _ => rfl) fun first second first_ne second_ne => ?_
  have row (number : ZMod 97) (nonzero : number ≠ 0) (channel : Channel trainedShape.toShape) :
      WithLp.ofLp zeroReader (.table (residueToken (shape := trainedShape) number) channel) = 1 :=
    ite_eq_right fun zero => nonzero (residueToken_injective (shape := trainedShape)
      (zero.trans rfl))
  simp only [tableRow, Landscape.Neural.rmsNorm, Landscape.Neural.meanSquare, row first first_ne,
    row second second_ne]

example := gradient_meanLoss_of_onlyZeroRead (shape := trainedShape) zeroReader_reads 6

end Transformer.CapriMilli.V3
