module

public import Transformer.TwoBases.TwoRoads.Apart
public import Transformer.TwoBases.TwoRoads.Fate
public import Transformer.TwoBases.TwoRoads.Flow

/-!
# Two roads on their steepest lines: each grows from above a rim of its own

Source: `experiments/capri_milli_convergence/tracks/roads.md`: "We read this
as a race between a wave and a character."

The network of `Defs` with any numbers of units, trained by gradient flow with a weight decay. The
common road starts on the line of the Legendre symbol, the other road on the line of one sine, each
at a size of its own: these are the steepest lines of either road (`line_common`, `line_other`).

* `exists_lines_flow`, `network_flow_unique`: from such a start there is one flow. It stays on the
  lines. `exists_flow_on_lines`, `ends_on_lines` are the same for any scores that are left to learn
  and have these two lines for steepest ones; `EvenMemory` takes them from there.
* `roads_by_themselves`: each road ends as if it were alone. Above its rim, near `decay / √9312` for
  the common road and `decay / √4656` for the other, it grows to its rest size, below it the road
  dies. `RaceStarts` and `EqualStarts` have starts for which only one road, both or none grows.

**What this does not say.** On these two lines the roads take nothing from each other: whatever size
the other road starts at *on its own line*, a road ends in the same way. So this is two laws of
growth side by side, and no race in which one road shuts the other out. No other behaviour of the
second road is covered (`BesideLearnt` has one). No random start is on a line. The time is that of
gradient flow on the squared error, summed over all the questions; AdamW divides each step by a
running size of the slope. So this is no estimate of how often a run takes either road.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Filter Finset InnerProductSpace Topology
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

/-- The loss of two roads is smooth, whatever is left to learn. -/
lemma contDiff_roadsLoss (rest : Scores) (decay : ℝ) {order : WithTop ℕ∞} : ContDiff ℝ order
    fun place : CommonWeights k × OtherWeights l =>
      roadsLoss commonScores otherScores rest decay place.1 place.2 := by
  unfold roadsLoss
  have one : ContDiff ℝ order fun place : CommonWeights k × OtherWeights l =>
      commonScores place.1 := (contDiff_roadScores commonCut).comp contDiff_fst
  have two : ContDiff ℝ order fun place : CommonWeights k × OtherWeights l =>
      otherScores place.2 := (contDiff_roadScores otherCut).comp contDiff_snd
  exact (contDiff_const.mul (((one.add two).sub contDiff_const).norm_sq ℝ)).add
    (contDiff_const.mul ((contDiff_fst.norm_sq ℝ).add (contDiff_snd.norm_sq ℝ)))

/-- **From one start the network has one gradient flow.** -/
theorem network_flow_unique {decay : ℝ} {common common' : ℝ → CommonWeights k}
    {other other' : ℝ → OtherWeights l} (flows : IsRoadsFlow (networkLoss decay) common other)
    (flows' : IsRoadsFlow (networkLoss decay) common' other') (same : common 0 = common' 0)
    (same' : other 0 = other' 0) {time : ℝ} (time_nonneg : 0 ≤ time) :
    common time = common' time ∧ other time = other' time := by
  rw [networkLoss_eq] at flows flows'
  exact flow_unique (contDiff_roadsLoss missedScores decay) flows flows' same same' time_nonneg

variable [DecidableEq k] [DecidableEq l] {wave : ZMod 97}

/-- The Legendre symbol is a steepest line of the common road. -/
theorem line_common (here : k) :
    IsLine (commonScores (k := k)) missedScores √9312 (legendreWeights here) where
  smooth := contDiff_roadScores _
  products := roadScores_smul _
  short := norm_roadScores_le _
  weak := inner_missedScores_commonScores_le
  long := norm_sq_legendreWeights here
  holds := inner_missedScores_legendreWeights here
  one := norm_commonScores_legendreWeights here

/-- Each sine is a steepest line of the other road. -/
theorem line_other (wave_ne : wave ≠ 0) (here : l) :
    IsLine (otherScores (l := l)) missedScores √4656 (sineWeights wave here) where
  smooth := contDiff_roadScores _
  products := roadScores_smul _
  short := norm_roadScores_le _
  weak := inner_missedScores_otherScores_le
  long := norm_sq_sineWeights wave_ne here
  holds := inner_missedScores_sineWeights wave_ne here
  one := norm_otherScores_sineWeights wave_ne here

section Lines

variable {rest : Scores} {gain gain' decay top top' start start' : ℝ} {here : k} {there : l}

/-- **From a start on the two lines there is a flow that stays on them**, and the two sizes move as
if each road were alone, whatever is left to learn, as long as the two lines are steepest ones. -/
theorem exists_flow_on_lines (line : IsLine commonScores rest gain (legendreWeights here))
    (line' : IsLine otherScores rest gain' (sineWeights wave there)) (wave_ne : wave ≠ 0)
    (rests : IsRestSize gain decay top) (rests' : IsRestSize gain' decay top')
    (start_nonneg : 0 ≤ start) (start_le : start ≤ top) (start_nonneg' : 0 ≤ start')
    (start_le' : start' ≤ top') : ∃ size size' : ℝ → ℝ, size 0 = start ∧ size' 0 = start' ∧
      (∀ time, HasDerivAt size (speed gain decay (size time)) time ∧
        size time ∈ Set.Icc 0 top) ∧
      (∀ time, HasDerivAt size' (speed gain' decay (size' time)) time ∧
        size' time ∈ Set.Icc 0 top') ∧
      IsRoadsFlow (roadsLoss commonScores otherScores rest decay)
        (fun time => size time • legendreWeights here)
        fun time => size' time • sineWeights wave there := by
  obtain ⟨size, begins, moves⟩ := exists_path rests start_nonneg start_le
  obtain ⟨size', begins', moves'⟩ := exists_path rests' start_nonneg' start_le'
  exact ⟨size, size', begins, begins', moves, moves', lines_flow line line'
    (fun _ _ => quiet_common wave_ne _ _ _ _) (fun _ _ => quiet_other wave_ne _ _ _ _)
    (fun time _ => (moves time).2.1) (fun time _ => (moves' time).2.1)
    (fun time _ => (moves time).1) fun time _ => (moves' time).1⟩

/-- **On the two lines each road ends as if it were alone**, whatever is left to learn, as long as
the two lines are steepest ones. -/
theorem ends_on_lines (line : IsLine commonScores rest gain (legendreWeights here))
    (line' : IsLine otherScores rest gain' (sineWeights wave there)) (wave_ne : wave ≠ 0)
    (gain_nonneg : 0 ≤ gain) (gain_nonneg' : 0 ≤ gain')
    (rests : IsRestSize gain decay top) (rests' : IsRestSize gain' decay top')
    (start_pos : 0 < start) (start_le : start ≤ top) (start_pos' : 0 < start')
    (start_le' : start' ≤ top') {common : ℝ → CommonWeights k} {other : ℝ → OtherWeights l}
    (flows : IsRoadsFlow (roadsLoss commonScores otherScores rest decay) common other)
    (begins : common 0 = start • legendreWeights here)
    (begins' : other 0 = start' • sineWeights wave there) :
    ((decay < gain * start - start ^ 4 →
        Tendsto common atTop (𝓝 (top • legendreWeights here))) ∧
      (gain * start < decay → Tendsto common atTop (𝓝 0))) ∧
    ((decay < gain' * start' - start' ^ 4 →
        Tendsto other atTop (𝓝 (top' • sineWeights wave there))) ∧
      (gain' * start' < decay → Tendsto other atTop (𝓝 0))) := by
  obtain ⟨size, size', zero, zero', moves, moves', lines⟩ := exists_flow_on_lines line line' wave_ne
    rests rests' start_pos.le start_le start_pos'.le start_le'
  have both : ∀ᶠ time in atTop, size time • legendreWeights here = common time ∧
      size' time • sineWeights wave there = other time := by
    filter_upwards [eventually_ge_atTop 0] with time nonneg
    exact flow_unique (contDiff_roadsLoss rest decay) lines flows (by simp only [zero, begins])
      (by simp only [zero', begins']) nonneg
  have same : (fun time => size time • legendreWeights here) =ᶠ[atTop] common :=
    both.mono fun _ equal => equal.1
  have same' : (fun time => size' time • sineWeights wave there) =ᶠ[atTop] other :=
    both.mono fun _ equal => equal.2
  refine ⟨⟨fun above => ?_, fun below => ?_⟩, fun above => ?_, fun below => ?_⟩
  · exact ((tendsto_path_grows rests start_pos above (fun time _ => (moves time).1)
      (fun time _ => (moves time).2.2) zero).smul_const _).congr' same
  · simpa using ((tendsto_path_dies gain_nonneg start_pos below
      (fun time _ => (moves time).1) (fun time _ => (moves time).2.1) zero).smul_const
        (legendreWeights here)).congr' same
  · exact ((tendsto_path_grows rests' start_pos' above (fun time _ => (moves' time).1)
      (fun time _ => (moves' time).2.2) zero').smul_const _).congr' same'
  · simpa using ((tendsto_path_dies gain_nonneg' start_pos' below
      (fun time _ => (moves' time).1) (fun time _ => (moves' time).2.1) zero').smul_const
        (sineWeights wave there)).congr' same'

end Lines

variable {decay commonSize otherSize start start' : ℝ}

/-- `exists_flow_on_lines` for the network of `Defs`. -/
theorem exists_lines_flow (wave_ne : wave ≠ 0) (here : k) (there : l)
    (rests : IsRestSize √9312 decay commonSize) (rests' : IsRestSize √4656 decay otherSize)
    (start_nonneg : 0 ≤ start) (start_le : start ≤ commonSize) (start_nonneg' : 0 ≤ start')
    (start_le' : start' ≤ otherSize) : ∃ size size' : ℝ → ℝ, size 0 = start ∧ size' 0 = start' ∧
      (∀ time, HasDerivAt size (speed √9312 decay (size time)) time ∧
        size time ∈ Set.Icc 0 commonSize) ∧
      (∀ time, HasDerivAt size' (speed √4656 decay (size' time)) time ∧
        size' time ∈ Set.Icc 0 otherSize) ∧
      IsRoadsFlow (networkLoss decay) (fun time => size time • legendreWeights here)
        fun time => size' time • sineWeights wave there := by
  rw [networkLoss_eq]
  exact exists_flow_on_lines (line_common here) (line_other wave_ne there) wave_ne rests rests'
    start_nonneg start_le start_nonneg' start_le'

/-- **On the two steepest lines each road ends as if it were alone.** The common road starts at
`start` times the unit of the Legendre symbol and the other one at `start'` times the unit of a
sine. A road whose pull is above the decay at the start grows to its rest size on its line, and a
road whose pull is below it dies. -/
theorem roads_by_themselves (wave_ne : wave ≠ 0) (here : k) (there : l)
    (rests : IsRestSize √9312 decay commonSize) (rests' : IsRestSize √4656 decay otherSize)
    (start_pos : 0 < start) (start_le : start ≤ commonSize) (start_pos' : 0 < start')
    (start_le' : start' ≤ otherSize) {common : ℝ → CommonWeights k} {other : ℝ → OtherWeights l}
    (flows : IsRoadsFlow (networkLoss decay) common other)
    (begins : common 0 = start • legendreWeights here)
    (begins' : other 0 = start' • sineWeights wave there) :
    ((decay < √9312 * start - start ^ 4 →
        Tendsto common atTop (𝓝 (commonSize • legendreWeights here))) ∧
      (√9312 * start < decay → Tendsto common atTop (𝓝 0))) ∧
    ((decay < √4656 * start' - start' ^ 4 →
        Tendsto other atTop (𝓝 (otherSize • sineWeights wave there))) ∧
      (√4656 * start' < decay → Tendsto other atTop (𝓝 0))) := by
  rw [networkLoss_eq] at flows
  exact ends_on_lines (line_common here) (line_other wave_ne there) wave_ne (Real.sqrt_nonneg _)
    (Real.sqrt_nonneg _) rests rests' start_pos start_le start_pos' start_le' flows begins begins'

end Transformer.TwoBases.TwoRoads
