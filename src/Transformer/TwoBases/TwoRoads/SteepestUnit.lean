module

public import Transformer.TwoBases.Standstill.Network
public import Transformer.TwoBases.TwoRoads.RaceStarts
public import Transformer.TwoBases.TwoRoads.UnitBowl

/-!
# One steepest unit: at rest, a saddle without a weight decay, a minimum with one

Source: `experiments/capri_milli_convergence/tracks/roads.md`: the two roads out of the standstill.

The *state with one steepest unit* of a road has one unit at work, on the steepest line of that road
and at its rest size. All other units of both roads are `0`. For the common road the unit reads the
Legendre symbol and has a table of the sums, for the other it reads one wave and has a table of the
divisions. This is a first step on a road and not a learnt half of the task.

* `common_unit_rests`, `other_unit_rests`: descent stands still there, for any number of units.
* `common_unit_not_minimum`, `other_unit_not_minimum`: without a weight decay the state is no
  minimum. Units of the other road that are as small as one likes lower the loss.
* `common_unit_minimum`, `other_unit_minimum`: with a positive weight decay it is a local minimum
  of the whole network. A product of three small parts wins a third power of its size and pays a
  second power, so nothing new grows from near `0`.

`Costs` has the losses of the two states.

**What this does not say.** One unit takes a small part of the loss, one in 95 or one in 190, and
does not answer the task. That it rests in a minimum does not set it apart: with a weight decay the
standstill itself is a local minimum, for the same reason (`StandstillState`). A road that is learnt
to its end is another state: `LeastRoads` has it for a network with complex weights, and with real
weights it is open. A noise of the batches can carry a run over the rim, and there is none here.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Filter Finset InnerProductSpace Topology
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)
open Transformer.TwoBases.Standstill (partMean)

attribute [local instance] fact97

section Saddle

variable {First Second Score : Type*} [NormedAddCommGroup First] [InnerProductSpace ℝ First]
  [NormedAddCommGroup Second] [InnerProductSpace ℝ Second] [NormedAddCommGroup Score]
  [InnerProductSpace ℝ Score] {one : First → Score} {two : Second → Score} {rest : Score}
  {gain gain' : ℝ} {mode : First} {mode' : Second}

/-- The loss on two lines whose scores share nothing. -/
lemma roadsLoss_lines (line : IsLine one rest gain mode) (line' : IsLine two rest gain' mode')
    (apart : ⟪one mode, two mode'⟫_ℝ = 0) (decay size size' : ℝ) :
    roadsLoss one two rest decay (size • mode) (size' • mode') =
      1 / 2 * ‖rest‖ ^ 2 + floorAt gain decay size + floorAt gain' decay size' := by
  rw [roadsLoss_eq, line.products, line'.products, norm_sub_sq_real, real_inner_smul_left,
    real_inner_smul_left, real_inner_smul_right, real_inner_smul_right, apart, real_inner_comm,
    line.holds, line'.holds, norm_smul, norm_smul, norm_smul, norm_smul, line.one, line'.one]
  simp only [mul_pow, line.long, line'.long, Real.norm_eq_abs, mul_one, sq_abs, floorAt]
  ring

/-- **Without a weight decay a small size of a second line lowers the loss.** -/
lemma not_isLocalMin_line (line : IsLine one rest gain mode) (line' : IsLine two rest gain' mode')
    (apart : ⟪one mode, two mode'⟫_ℝ = 0) (gain_pos' : 0 < gain') (size : ℝ) :
    ¬ IsLocalMin (fun place : First × Second => roadsLoss one two rest 0 place.1 place.2)
      (size • mode, 0) := by
  intro least
  have way : Tendsto (fun size' : ℝ => ((size • mode, size' • mode') : First × Second)) (𝓝[>] 0)
      (𝓝 (size • mode, 0)) := by
    have steady : Continuous fun size' : ℝ => ((size • mode, size' • mode') : First × Second) :=
      continuous_const.prodMk (continuous_id.smul continuous_const)
    simpa using (steady.tendsto 0).mono_left nhdsWithin_le_nhds
  have cube : ∀ᶠ size' : ℝ in 𝓝[>] 0, size' ^ 3 < gain' := by
    have steady : Tendsto (fun size' : ℝ => size' ^ 3) (𝓝[>] 0) (𝓝 (0 ^ 3)) :=
      ((continuous_pow 3).tendsto 0).mono_left nhdsWithin_le_nhds
    exact steady.eventually (gt_mem_nhds (by simpa using gain_pos'))
  obtain ⟨size', ⟨above, small⟩, positive⟩ :=
    ((way.eventually least).and cube).and self_mem_nhdsWithin |>.exists
  have flat := roadsLoss_lines line line' apart 0 size 0
  rw [zero_smul] at flat
  simp only [flat, roadsLoss_lines line line' apart 0 size size', floorAt] at above
  have power := pow_pos (Set.mem_Ioi.1 positive) 3
  nlinarith

end Saddle

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l] {wave : ZMod 97}
  {decay commonSize otherSize : ℝ}

lemma apart_lines (wave : ZMod 97) (here : k) (there : l) :
    ⟪commonScores (legendreWeights here), otherScores (sineWeights wave there)⟫_ℝ = 0 := by
  simpa using inner_lines wave 1 1 here there

omit [DecidableEq l] in
/-- **Descent stands still at the state with one steepest unit of the common road**, in the weights
of both roads. -/
theorem common_unit_rests (rests : IsRestSize √9312 decay commonSize) (here : k) :
    gradient (fun common : CommonWeights k => networkLoss decay common (0 : OtherWeights l))
        (commonSize • legendreWeights here) = 0 ∧
      gradient (networkLoss decay (commonSize • legendreWeights here)) (0 : OtherWeights l) =
        0 := by
  have nothing : otherScores (0 : OtherWeights l) = 0 := by
    simpa [otherScores] using roadScores_smul otherCut 0 (0 : OtherWeights l)
  constructor
  · rw [networkLoss_eq, gradient_line_nonneg (line_common here) _ decay _ rests.1.le (by
      simp only [nothing, inner_zero_right]
      exact hasFDerivAt_const _ _), rests.speed_eq_zero, neg_zero, zero_smul]
  · have swapped : networkLoss decay (commonSize • legendreWeights here) = fun other :
        OtherWeights l => roadsLoss otherScores commonScores missedScores decay other
          (commonSize • legendreWeights here) := by
      rw [networkLoss_eq]
      exact funext fun other => roadsLoss_comm _ _ _ _ _ _
    rw [swapped]
    exact gradient_line_zero (contDiff_roadScores _) (roadScores_smul _) _ _ _

omit [DecidableEq k] in
/-- **Descent stands still at the state with one steepest unit of the other road**, in the weights
of both roads. -/
theorem other_unit_rests (wave_ne : wave ≠ 0) (rests : IsRestSize √4656 decay otherSize)
    (there : l) :
    gradient (fun common : CommonWeights k => networkLoss decay common
        (otherSize • sineWeights wave there)) 0 = 0 ∧
      gradient (networkLoss decay (0 : CommonWeights k)) (otherSize • sineWeights wave there) =
        0 := by
  have nothing : commonScores (0 : CommonWeights k) = 0 := by
    simpa [commonScores] using roadScores_smul commonCut 0 (0 : CommonWeights k)
  constructor
  · rw [networkLoss_eq]
    exact gradient_line_zero (contDiff_roadScores _) (roadScores_smul _) _ _ _
  · have swapped : networkLoss decay (0 : CommonWeights k) = fun other : OtherWeights l =>
        roadsLoss otherScores commonScores missedScores decay other (0 : CommonWeights k) := by
      rw [networkLoss_eq]
      exact funext fun other => roadsLoss_comm _ _ _ _ _ _
    rw [swapped, gradient_line_nonneg (line_other wave_ne there) _ decay _ rests.1.le (by
      simp only [nothing, inner_zero_right]
      exact hasFDerivAt_const _ _), rests.speed_eq_zero, neg_zero, zero_smul]

/-- **Without a weight decay the Legendre unit alone, of any size, is no local minimum**: a small
sine in the other road lowers the loss. -/
theorem common_unit_not_minimum [Nonempty l] (size : ℝ) (here : k) :
    ¬ IsLocalMin (fun place : CommonWeights k × OtherWeights l => networkLoss 0 place.1 place.2)
      (size • legendreWeights here, 0) := by
  rw [networkLoss_eq]
  have wave_ne : (1 : ZMod 97) ≠ 0 := by decide
  exact not_isLocalMin_line (line_common here) (line_other wave_ne (Classical.arbitrary l))
    (apart_lines 1 here _) (by positivity) size

/-- **Without a weight decay the sine unit alone, of any size, is no local minimum**: a small
Legendre symbol in the common road lowers the loss. -/
theorem other_unit_not_minimum [Nonempty k] (wave_ne : wave ≠ 0) (size : ℝ) (there : l) :
    ¬ IsLocalMin (fun place : OtherWeights l × CommonWeights k => networkLoss 0 place.2 place.1)
      (size • sineWeights wave there, 0) := by
  rw [networkLoss_eq]
  simp only [roadsLoss_comm commonScores otherScores]
  refine not_isLocalMin_line (line_other wave_ne there) (line_common (Classical.arbitrary k)) ?_
    (by positivity) size
  rw [real_inner_comm]
  exact apart_lines wave _ there

/-- The scores of a road are at most the third power of its size. -/
lemma norm_roadScores_le_cube {unit place first second third : Type*} [Fintype unit]
    [Fintype place] [Fintype first] [Fintype second] [Fintype third]
    (cut : place ≃ first × second × third) (weights : RoadWeights unit first second third) :
    ‖roadScores cut weights‖ ≤ ‖weights‖ ^ 3 := by
  refine (norm_roadScores_le cut weights).trans (pow_le_pow_left₀ (Real.sqrt_nonneg _) ?_ 3)
  refine Real.sqrt_le_iff.2 ⟨norm_nonneg _, div_le_self (sq_nonneg _) (by norm_num)⟩

omit [DecidableEq l] in
/-- **With a weight decay the Legendre unit alone, at its rest size, is a local minimum of the whole
network.** So is the standstill, `standstill_minimum`. -/
theorem common_unit_minimum (decay_pos : 0 < decay) (rests : IsRestSize √9312 decay commonSize)
    (here : k) :
    IsLocalMin (fun place : CommonWeights k × OtherWeights l => networkLoss decay place.1 place.2)
      (commonSize • legendreWeights here, 0) := by
  rw [networkLoss_eq]
  refine isLocalMin_unit inner_missedScores_common_le ?_ realSize_legendreNumerator
    realSize_legendreDenominator realSize_legendreSums here rests decay_pos
      (norm_roadScores_le_cube otherCut)
  rw [← commonScores_legendreWeights here]
  exact inner_missedScores_legendreWeights here

omit [DecidableEq k] in
/-- **With a weight decay the sine unit alone, at its rest size, is a local minimum of the whole
network.** So is the standstill, `standstill_minimum`. -/
theorem other_unit_minimum (wave_ne : wave ≠ 0) (decay_pos : 0 < decay)
    (rests : IsRestSize √4656 decay otherSize) (there : l) :
    IsLocalMin (fun place : OtherWeights l × CommonWeights k => networkLoss decay place.2 place.1)
      (otherSize • sineWeights wave there, 0) := by
  rw [networkLoss_eq]
  simp only [roadsLoss_comm commonScores otherScores]
  refine isLocalMin_unit inner_missedScores_other_le ?_ (realSize_sineDivisions wave_ne)
    (realSize_cosineSummand wave_ne) (realSize_sineCandidate wave_ne) there rests decay_pos
      (norm_roadScores_le_cube commonCut)
  rw [← otherScores_sineWeights wave there]
  exact inner_missedScores_sineWeights wave_ne there

end Transformer.TwoBases.TwoRoads
