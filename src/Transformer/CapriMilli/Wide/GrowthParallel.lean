module

public import Transformer.CapriMilli.V3.ExistsNearby
public import Transformer.CapriMilli.V3.ExistsNorm
public import Transformer.CapriMilli.Wide.Defs

/-!
# A much wider Capri-Milli: a row of the table need not separate its own class

Target T9c (`target_stages_suffice` in `GrowthSuffice.lean`) compares every write with the row of
the right class and asks that this row has a larger product with itself than with every other row,
by `gap`. If all normalized rows had the same length, this would hold for every table with different
rows. But RMSNorm divides by `√(ε + mean square)` with `ε = 10⁻⁵`, so a longer vector has a longer
normalized row, and a row that is parallel to a longer one has the larger product with that one. The
tables near a table of parallel rows of two lengths have positive probability
(`initialLaw_row_not_largest_pos`). So the hypothesis cannot hold for almost every start of the
network, and `GrowthRows.lean` separates the classes by other directions.

By hand, not proved: the probability is extremely small. The table starts with variance `1 / 128` in
`128` channels. The root mean square of a normalized row is then about `0.9994` with a standard
deviation of about `0.00008`, so the lengths of typical rows differ by about one part in ten
thousand. The event asks for two rows whose cosine is above the quotient of their lengths, so for
typical lengths above about `0.9999`.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (Channel Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Landscape.Neural (meanSquare rmsNorm)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw initialLaw_pos_of_mem_nhds
  undecayedStart)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- **The row of a class need not be the best write for it.** With positive probability some row of
the table has a larger product with another row than with itself: RMSNorm with `ε > 0` makes a
longer row out of a longer vector, so a row and a longer one nearly parallel to it are such a pair.
So the hypothesis of T9c on the rows fails with positive probability for every `gap ≥ 0`, and a
stage cannot be compared with the row of the class for almost every start. The probability is not
computed; it is that of a neighbourhood of a table whose rows are all parallel. -/
theorem initialLaw_row_not_largest_pos {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) :
    0 < initialLaw decays variance (undecayedStart (divisionShape shape))
      {weights | ∃ target answer, answer ≠ target ∧ ∑ channel, tableRow weights target channel *
        (tableRow weights target channel - tableRow weights answer channel) < 0} := by
  set witness : Weights (divisionShape shape) := fun coordinate => match coordinate with
    | .table token _ => if token.val = 0 then 1 else 2
    | other => undecayedStart _ other
  have continuous : Continuous fun weights : Weights (divisionShape shape) =>
      ∑ channel, tableRow weights (0 : Fin 97) channel *
        (tableRow weights (0 : Fin 97) channel - tableRow weights (1 : Fin 97) channel) := by
    have row (token : Token (divisionShape shape).toShape)
        (channel : Channel (divisionShape shape).toShape) :
        Continuous fun weights : Weights (divisionShape shape) => tableRow weights token channel :=
      (continuous_apply channel).comp ((continuous_rmsNorm rowEps_pos).comp
        (continuous_pi fun _ => continuous_apply _))
    exact continuous_finsetSum _ fun channel _ => (row 0 channel).mul
      ((row 0 channel).sub (row 1 channel))
  have constant (value : ℝ) (channel : Channel (divisionShape shape).toShape) :
      rmsNorm rowEps (fun _ : Channel (divisionShape shape).toShape => value) channel =
        squash rowEps 1 value := by
    simp [rmsNorm, squash, meanSquare]
  have negative : ∑ channel, tableRow witness (0 : Fin 97) channel *
      (tableRow witness (0 : Fin 97) channel - tableRow witness (1 : Fin 97) channel) < 0 := by
    have longer := squash_strictMono rowEps_pos one_pos (one_lt_two (α := ℝ))
    have shorter_pos : 0 < squash rowEps 1 1 :=
      div_pos one_pos (Real.sqrt_pos.2 (by linarith [rowEps_pos]))
    refine Finset.sum_neg (fun channel _ => ?_) Finset.univ_nonempty
    have first : tableRow witness (0 : Fin 97) channel = squash rowEps 1 1 := constant 1 channel
    have second : tableRow witness (1 : Fin 97) channel = squash rowEps 1 2 := constant 2 channel
    rw [first, second]
    exact mul_neg_of_pos_of_neg shorter_pos (sub_neg.2 longer)
  refine initialLaw_pos_of_mem_nhds decays variance_pos (witness := witness)
    (fun coordinate undecayed => ?_) (Filter.mem_of_superset
      (continuous.continuousAt.eventually_lt_const negative) fun weights less =>
        ⟨(0 : Fin 97), (1 : Fin 97), (by decide : (1 : Fin 97) ≠ 0), less⟩)
  cases coordinate <;> first | rfl | exact absurd rfl undecayed

example := initialLaw_row_not_largest_pos (shape := trainedShape) (variance := 1)
  fun _ _ => one_pos

end Transformer.CapriMilli.Wide
