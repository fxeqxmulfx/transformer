module

public import Transformer.CapriMilli.Wide.JointPaceReach
public import Transformer.CapriMilli.Wide.JointPaceVariance
public import Transformer.CapriMilli.Wide.JointRateStart

/-!
# A much wider Capri-Milli at one learning rate: a group of units as a network of its own

`thinned chosen weights` is the network that keeps the chosen units of the feed-forward layer with
their columns of `Up`, the table and the attention, and has the zero matrix `Down`. Its features are
those of the chosen units (`lastFeatures_thinned`), and its table and its stream before the last
write are the same.

So all that the proof needs of a wide network, except the size of `Down`, can be read off its groups
of units, which are networks of a fixed width.

The construction is chosen here, for `struct Reference` of
`experiments/capri_milli_v3/capri_milli_v3.cu` in the real arithmetic of `CapriMilli.V3`.
-/

@[expose] public section

open Transformer.Capri (Inner)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)

namespace Transformer.CapriMilli.Wide

variable {heads bands few units : ℕ+}

/-- The place of a weight of the thinned network in the wide one. -/
def groupPlace (chosen : Fin few → Fin units) :
    Coordinate (divisionShape (widened heads bands few)) →
      Coordinate (divisionShape (widened heads bands units))
  | .table token channel => .table token channel
  | .projection block role input output => .projection block role input output
  | .out block input output => .out block input output
  | .up block input output => .up block input (chosen output)
  | .down block input output => .down block (chosen input) output
  | .offset band => .offset band
  | .gain block head => .gain block head

theorem groupPlace_injective {chosen : Fin few → Fin units}
    (different : Function.Injective chosen) :
    Function.Injective (groupPlace (heads := heads) (bands := bands) chosen) := by
  intro first second same
  cases first <;> cases second <;> simp only [groupPlace, reduceCtorEq] at same
  case up.up =>
    injection same with block_eq input_eq output_eq
    cases block_eq
    cases input_eq
    cases different output_eq
    rfl
  case down.down =>
    injection same with block_eq input_eq output_eq
    cases block_eq
    cases output_eq
    cases different input_eq
    rfl
  all_goals simp_all

theorem decays_groupPlace (chosen : Fin few → Fin units)
    (coordinate : Coordinate (divisionShape (widened heads bands few))) :
    decays (groupPlace chosen coordinate) = decays coordinate := by
  cases coordinate <;> rfl

/-- The network of the chosen units, with the zero matrix `Down`. -/
def thinned (chosen : Fin few → Fin units)
    (weights : Weights (divisionShape (widened heads bands units))) :
    Weights (divisionShape (widened heads bands few)) :=
  withLast (fun coordinate => weights (groupPlace chosen coordinate)) 0

theorem tableRow_thinned (chosen : Fin few → Fin units)
    (weights : Weights (divisionShape (widened heads bands units))) :
    tableRow (thinned chosen weights) = tableRow weights := rfl

theorem lastStream_thinned (chosen : Fin few → Fin units)
    (weights : Weights (divisionShape (widened heads bands units))) (activationBound : ℝ)
    (question : Question) :
    lastStream (shape := widened heads bands few) activationBound (thinned chosen weights)
        question =
      lastStream (shape := widened heads bands units) activationBound weights question := by
  rw [lastStream_of_one_block rfl, lastStream_of_one_block rfl]
  rfl

/-- **The features of the thinned network are those of the chosen units.** -/
theorem lastFeatures_thinned (chosen : Fin few → Fin units)
    (weights : Weights (divisionShape (widened heads bands units))) (activationBound : ℝ)
    (question : Question) (unit : Fin few) :
    lastFeatures (shape := widened heads bands few) activationBound (thinned chosen weights)
        question unit =
      lastFeatures (shape := widened heads bands units) activationBound weights question
        (chosen unit) := by
  unfold lastFeatures
  rw [lastStream_thinned]
  rfl

/-- The thinned network moves no farther than the wide one, in every weight. -/
theorem abs_thinned_sub_le (chosen : Fin few → Fin units)
    {first second : Weights (divisionShape (widened heads bands units))} {radius : ℝ}
    (radius_nonneg : 0 ≤ radius)
    (near : ∀ coordinate, |first coordinate - second coordinate| ≤ radius)
    (coordinate : Coordinate (divisionShape (widened heads bands few))) :
    |thinned chosen first coordinate - thinned chosen second coordinate| ≤ radius := by
  cases coordinate with
  | down block input output =>
    have only : block = lastBlock (divisionShape (widened heads bands few)) :=
      Subsingleton.elim (α := Fin 1) _ _
    simpa [thinned, withLast, only] using radius_nonneg
  | _ => exact near _

/-! The witnesses: a network of `3` units and the first two units of it. -/

example : Function.Injective (groupPlace (heads := 1) (bands := 1) (few := 2) (units := 3)
    (Fin.castLE (by decide))) := groupPlace_injective (Fin.castLE_injective _)

example := abs_thinned_sub_le (heads := 1) (bands := 1) (few := 2) (units := 3)
  (Fin.castLE (by decide)) (first := 0) (second := 0) le_rfl (by simp)

end Transformer.CapriMilli.Wide
