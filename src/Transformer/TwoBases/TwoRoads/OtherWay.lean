module

public import Transformer.TwoBases.TwoRoads.First
public import Transformer.TwoBases.TwoRoads.SteepestUnit

/-!
# Closed examples: the race the other way round, and two states at rest

Source: `experiments/capri_milli_convergence/tracks/roads.md`. The theorems of `RaceStarts`,
`First` and `SteepestUnit` on one network with two units of the common road and three of the other.
Here are the cases that those files leave out: with twice the start of the common road the other
road wins, with a weight decay (`other_alone`) and without one (`other_first`), and descent stands
still at both states with one steepest unit (`common_unit_rests`, `other_unit_rests`). The sine unit
alone is no minimum without a weight decay (`other_unit_not_minimum`).
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Filter Topology
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)

attribute [local instance] fact97

/-- At the weight decay `1` the other road starts at twice the size of the common one, and it is the
one that grows. -/
example : ∃ (common : ℝ → CommonWeights (Fin 2)) (other : ℝ → OtherWeights (Fin 3)) (size : ℝ),
    IsRoadsFlow (networkLoss 1) common other ∧ 0 < size ∧
      common 0 = (1 / 100 : ℝ) • legendreWeights 0 ∧ other 0 = (1 / 50 : ℝ) • sineWeights 4 0 ∧
        Tendsto common atTop (𝓝 0) ∧ Tendsto other atTop (𝓝 (size • sineWeights 4 0)) := by
  have wave_ne : (4 : ZMod 97) ≠ 0 := by decide
  obtain ⟨⟨size, rests⟩, size', rests'⟩ := exists_rests (decay := 1) (by norm_num) (by norm_num)
  have steep := sqrt_common_bounds
  have flat := sqrt_other_bounds
  norm_num at steep flat
  obtain ⟨path, path', begins, begins', -, -, flows⟩ := exists_lines_flow wave_ne (0 : Fin 2)
    (0 : Fin 3) rests rests' (start := 1 / 100) (start' := 1 / 50) (by norm_num)
    (rests.lt_of_dies (by positivity) (by linarith)).le (by norm_num)
    (rests'.lt_of_grows (by linarith)).le
  exact ⟨_, _, size', flows, rests'.1, by simp only [begins], by simp only [begins'],
    other_alone wave_ne 0 0 one_pos (by norm_num) rests' flows (by simp only [begins])
      (by simp only [begins'])⟩

/-- Without a weight decay it is the first to have the size `1`. -/
example : ∃ (common : ℝ → CommonWeights (Fin 2)) (other : ℝ → OtherWeights (Fin 3)) (duration : ℝ),
    IsRoadsFlow (networkLoss 0) common other ∧ other duration = (1 : ℝ) • sineWeights 4 0 ∧
      ∃ size : ℝ, size ≤ 1 / 25 ∧ common duration = size • legendreWeights 0 := by
  have wave_ne : (4 : ZMod 97) ≠ 0 := by decide
  obtain ⟨⟨top, rests⟩, top', rests'⟩ := exists_rests le_rfl (by norm_num)
  have steep := sqrt_common_bounds
  have flat := sqrt_other_bounds
  norm_num at steep flat
  have large := rests.one_lt (by linarith)
  have large' := rests'.one_lt (by linarith)
  obtain ⟨size, size', zero, zero', -, -, lines⟩ := exists_lines_flow wave_ne (0 : Fin 2)
    (0 : Fin 3) rests rests' (start := 1 / 100) (start' := 2 * (1 / 100)) (by norm_num)
    (by linarith) (by norm_num) (by linarith)
  obtain ⟨duration, -, value, last, -, high, value'⟩ := other_first (start := 1 / 100) wave_ne 0 0
    (by norm_num) (by norm_num) lines (by simp only [zero]) (by simp only [zero'])
  exact ⟨_, _, duration, lines, value, last, by linarith, value'⟩

/-- Descent stands still at both states with one steepest unit, in one network at the weight decay
`1`. -/
example : ∃ size size' : ℝ, 0 < size ∧ 0 < size' ∧
    gradient (networkLoss 1 (size • legendreWeights (0 : Fin 2))) (0 : OtherWeights (Fin 3)) = 0 ∧
      gradient (networkLoss 1 (0 : CommonWeights (Fin 2)))
        (size' • sineWeights 4 (0 : Fin 3)) = 0 := by
  obtain ⟨⟨size, rests⟩, size', rests'⟩ := exists_rests (decay := 1) (by norm_num) (by norm_num)
  exact ⟨size, size', rests.1, rests'.1, (common_unit_rests rests 0).2,
    (other_unit_rests (by decide) rests' 0).2⟩

/-- Without a weight decay the sine unit alone, at its rest size, is no local minimum: the network
has two more units of the common road. -/
example : ∃ size : ℝ, IsRestSize √4656 0 size ∧
    ¬ IsLocalMin (fun place : OtherWeights (Fin 3) × CommonWeights (Fin 2) =>
      networkLoss 0 place.2 place.1) (size • sineWeights 4 0, 0) := by
  obtain ⟨-, size, rests⟩ := exists_rests (decay := 0) le_rfl (by norm_num)
  exact ⟨size, rests, other_unit_not_minimum (by decide) size 0⟩

end Transformer.TwoBases.TwoRoads
