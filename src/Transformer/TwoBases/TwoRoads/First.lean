module

public import Transformer.TwoBases.TwoRoads.Ahead
public import Transformer.TwoBases.TwoRoads.RaceStarts

/-!
# Without a weight decay both roads grow on their lines, and the question is which is first

Source: `experiments/capri_milli_convergence/tracks/roads.md`: "We read this
as a race between a wave and a character."

Without a weight decay there is no rim. From any start on the two lines both roads grow to their
rest sizes (`both_grow`), for the two lines do not take from each other. What is left of the race is
the order:

* `common_first`: from the same start of both roads, by the time at which the common road has the
  size `1` the other has grown by at most a factor `4`, however small the start was.
* `other_first`: if the other road starts at twice the size, it is the other way round.

The size `1` is small: the rest sizes are near `4.6` and `4.1`. Being first does not stop the other
road here. The common road is on the line of the Legendre symbol, which does not divide.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Filter Finset Topology
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l] {wave : ZMod 97}
  {commonSize otherSize start start' : ℝ} {common : ℝ → CommonWeights k}
  {other : ℝ → OtherWeights l}

/-- **Without a weight decay both roads grow** to their rest sizes, from any starts on the line of
the Legendre symbol and on that of a sine that are below these sizes. -/
theorem both_grow (wave_ne : wave ≠ 0) (here : k) (there : l)
    (rests : IsRestSize √9312 0 commonSize) (rests' : IsRestSize √4656 0 otherSize)
    (start_pos : 0 < start) (start_lt : start < commonSize) (start_pos' : 0 < start')
    (start_lt' : start' < otherSize)
    (flows : IsRoadsFlow (networkLoss 0) common other)
    (begins : common 0 = start • legendreWeights here)
    (begins' : other 0 = start' • sineWeights wave there) :
    Tendsto common atTop (𝓝 (commonSize • legendreWeights here)) ∧
      Tendsto other atTop (𝓝 (otherSize • sineWeights wave there)) := by
  have ends := roads_by_themselves wave_ne here there rests rests' start_pos start_lt.le start_pos'
    start_lt'.le flows begins begins'
  exact ⟨ends.1.1 (rests.pulled start_pos start_lt), ends.2.1 (rests'.pulled start_pos' start_lt')⟩

/-- **From the same start the common road is first.** At some time it has the size `1`, and by then
the other road has grown by at most a factor `4`. -/
theorem common_first (wave_ne : wave ≠ 0) (here : k) (there : l) (start_pos : 0 < start)
    (small : start < 1) (flows : IsRoadsFlow (networkLoss 0) common other)
    (begins : common 0 = start • legendreWeights here)
    (begins' : other 0 = start • sineWeights wave there) : ∃ duration, 0 ≤ duration ∧
      common duration = (1 : ℝ) • legendreWeights here ∧ ∃ size, start ≤ size ∧
        size ≤ 4 * start ∧ other duration = size • sineWeights wave there := by
  obtain ⟨⟨top, rests⟩, top', rests'⟩ := exists_rests le_rfl (by norm_num)
  have steep := sqrt_common_bounds
  have flat := sqrt_other_bounds
  norm_num at steep flat
  obtain ⟨size, size', zero, zero', moves, moves', lines⟩ := exists_lines_flow wave_ne here there
    rests rests' start_pos.le (small.trans (rests.one_lt (by linarith))).le start_pos.le
    (small.trans (rests'.one_lt (by linarith))).le
  obtain ⟨duration, nonneg, value, low, high⟩ := first_at_one (by linarith) (by linarith) start_pos
    start_pos small small rests (by nlinarith) (fun time _ => (moves time).1)
    (fun time _ => (moves' time).1) (fun time _ => (moves time).2.2) zero zero'
  have same := network_flow_unique lines flows (by simp only [zero, begins])
    (by simp only [zero', begins']) nonneg
  exact ⟨duration, nonneg, by rw [← same.1, value], size' duration, low, high, same.2.symm⟩

/-- **With twice the start the other road is first**: at some time it has the size `1`, and by then
the common road has grown by at most a factor `4`. -/
theorem other_first (wave_ne : wave ≠ 0) (here : k) (there : l) (start_pos : 0 < start)
    (small : 2 * start < 1) (flows : IsRoadsFlow (networkLoss 0) common other)
    (begins : common 0 = start • legendreWeights here)
    (begins' : other 0 = (2 * start) • sineWeights wave there) : ∃ duration, 0 ≤ duration ∧
      other duration = (1 : ℝ) • sineWeights wave there ∧ ∃ size, start ≤ size ∧
        size ≤ 4 * start ∧ common duration = size • legendreWeights here := by
  obtain ⟨⟨top, rests⟩, top', rests'⟩ := exists_rests le_rfl (by norm_num)
  have steep := sqrt_common_bounds
  have flat := sqrt_other_bounds
  norm_num at steep flat
  have small' : start < 1 := by linarith
  obtain ⟨size, size', zero, zero', moves, moves', lines⟩ := exists_lines_flow wave_ne here there
    rests rests' start_pos.le (small'.trans (rests.one_lt (by linarith))).le (by positivity)
    (small.trans (rests'.one_lt (by linarith))).le
  obtain ⟨duration, nonneg, value, low, high⟩ := first_at_one (by linarith) (by linarith)
    (by positivity) start_pos small small' rests' (by nlinarith) (fun time _ => (moves' time).1)
    (fun time _ => (moves time).1) (fun time _ => (moves' time).2.2) zero' zero
  have same := network_flow_unique lines flows (by simp only [zero, begins])
    (by simp only [zero', begins']) nonneg
  exact ⟨duration, nonneg, by rw [← same.2, value], size duration, low, high, same.1.symm⟩

/-- A flow of which `both_grow` speaks: the common road starts at the size `1 / 100` and the other
one at `1 / 20`. -/
example : ∃ (common : ℝ → CommonWeights (Fin 2)) (other : ℝ → OtherWeights (Fin 3))
    (size size' : ℝ), IsRoadsFlow (networkLoss 0) common other ∧
      common 0 = (1 / 100 : ℝ) • legendreWeights 0 ∧ other 0 = (1 / 20 : ℝ) • sineWeights 4 0 ∧
        1 < size ∧ 1 < size' ∧ Tendsto common atTop (𝓝 (size • legendreWeights 0)) ∧
          Tendsto other atTop (𝓝 (size' • sineWeights 4 0)) := by
  have wave_ne : (4 : ZMod 97) ≠ 0 := by decide
  obtain ⟨⟨top, rests⟩, top', rests'⟩ := exists_rests le_rfl (by norm_num)
  have steep := sqrt_common_bounds
  have flat := sqrt_other_bounds
  norm_num at steep flat
  have large := rests.one_lt (by linarith)
  have large' := rests'.one_lt (by linarith)
  obtain ⟨size, size', zero, zero', -, -, lines⟩ := exists_lines_flow wave_ne (0 : Fin 2)
    (0 : Fin 3) rests rests' (start := 1 / 100) (start' := 1 / 20) (by norm_num) (by linarith)
    (by norm_num) (by linarith)
  exact ⟨_, _, top, top', lines, by simp only [zero], by simp only [zero'], large, large',
    both_grow wave_ne 0 0 rests rests' (start := 1 / 100) (start' := 1 / 20) (by norm_num)
      (by linarith) (by norm_num) (by linarith) lines (by simp only [zero]) (by simp only [zero'])⟩

/-- A flow of which `common_first` speaks: both roads start at the size `1 / 100`. -/
example : ∃ (common : ℝ → CommonWeights (Fin 2)) (other : ℝ → OtherWeights (Fin 3)) (duration : ℝ),
    IsRoadsFlow (networkLoss 0) common other ∧ common duration = (1 : ℝ) • legendreWeights 0 ∧
      ∃ size : ℝ, size ≤ 1 / 25 ∧ other duration = size • sineWeights 4 0 := by
  have wave_ne : (4 : ZMod 97) ≠ 0 := by decide
  obtain ⟨⟨top, rests⟩, top', rests'⟩ := exists_rests le_rfl (by norm_num)
  have steep := sqrt_common_bounds
  have flat := sqrt_other_bounds
  norm_num at steep flat
  have large := rests.one_lt (by linarith)
  have large' := rests'.one_lt (by linarith)
  obtain ⟨size, size', zero, zero', -, -, lines⟩ := exists_lines_flow wave_ne (0 : Fin 2)
    (0 : Fin 3) rests rests' (start := 1 / 100) (start' := 1 / 100) (by norm_num) (by linarith)
    (by norm_num) (by linarith)
  obtain ⟨duration, -, value, last, -, high, value'⟩ := common_first (start := 1 / 100) wave_ne 0 0
    (by norm_num) (by norm_num) lines (by simp only [zero]) (by simp only [zero'])
  exact ⟨_, _, duration, lines, value, last, by linarith, value'⟩

end Transformer.TwoBases.TwoRoads
