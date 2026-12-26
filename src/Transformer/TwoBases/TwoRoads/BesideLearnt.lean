module

public import Transformer.TwoBases.TwoRoads.AnyScores
public import Transformer.TwoBases.TwoRoads.EvenMemory

/-!
# What one road has learnt is missing from the pull of the other

Source: `experiments/capri_milli_convergence/tracks/roads.md`: a run takes one road or the other.

On the two lines of `Race` the roads take nothing from each other, for a single Legendre unit and a
single sine share nothing. Here is a case in which one does take from the other. Let one road have
the scores `(1 - share) • missedScores`: it has learnt the part `1 - share` of everything that the
guess of the standstill misses. Then descent moves the other road on its steepest line as if its
gain had only the share `share` left (`other_beside_learnt`, `common_beside_learnt`).

* `other_shrinks_beside_learnt`, `common_shrinks_beside_learnt`: so with a weight decay the second
  road shrinks at every size below `decay / (share · gain)`, also where it would grow beside a road
  at rest at `0`.

**What this does not say.** It is the slope at one moment. Nothing is said of how the first road
came to these scores, or that it keeps them: with a weight decay the weights of the closed example
would move on. No run of the model is followed to this point.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question fact97)

attribute [local instance] fact97

section Lines

variable {First Second Score : Type*} [NormedAddCommGroup First] [InnerProductSpace ℝ First]
  [CompleteSpace First] [NormedAddCommGroup Second] [NormedAddCommGroup Score]
  [InnerProductSpace ℝ Score] {one : First → Score} {two : Second → Score} {rest : Score}
  {gain share : ℝ} {mode : First} {second : Second}

/-- **A road on its line beside one that has learnt the part `1 - share`** moves as if the share
`share` of its gain were left. -/
lemma gradient_beside_learnt (line : IsLine one rest gain mode) (share_nonneg : 0 ≤ share)
    (learnt : two second = (1 - share) • rest) (decay : ℝ) {size : ℝ} (size_nonneg : 0 ≤ size) :
    gradient (fun weight => roadsLoss one two rest decay weight second) (size • mode) =
      -speed (share * gain) decay size • mode := by
  have quiet : HasFDerivAt (fun weight : First => ⟪one weight, (0 : Score)⟫_ℝ)
      (0 : First →L[ℝ] ℝ) (size • mode) := by
    simp only [inner_zero_right]
    exact hasFDerivAt_const _ _
  have alone := gradient_line_nonneg (line.share share_nonneg) (fun _ : ℝ => (0 : Score)) decay 0
    size_nonneg quiet
  have same : (fun weight => roadsLoss one two rest decay weight second) = fun weight =>
      roadsLoss one (fun _ : ℝ => (0 : Score)) (share • rest) decay weight 0 +
        decay / 2 * ‖second‖ ^ 2 := by
    funext weight
    have left : one weight + (1 - share) • rest - rest = one weight + 0 - share • rest := by
      rw [sub_smul, one_smul]
      abel
    rw [roadsLoss, roadsLoss, learnt, left, norm_zero]
    ring
  rw [same, gradient, fderiv_add_const, ← gradient, alone]

end Lines

/-- Below its rim a line shrinks. -/
lemma speed_neg {gain decay size : ℝ} (size_pos : 0 < size) (below : gain * size < decay) :
    speed gain decay size < 0 := by
  rw [speed_eq]
  exact mul_neg_of_pos_of_neg size_pos (by linarith [pow_pos size_pos 4])

variable {k l : Type*} [Fintype k] [Fintype l] {wave : ZMod 97} {decay share size : ℝ}

/-- **The other road beside a common road that has learnt the part `1 - share`**: on the line of a
sine it is pulled as if `share · √4656` were its gain. -/
theorem other_beside_learnt [DecidableEq l] (wave_ne : wave ≠ 0) (there : l)
    (share_nonneg : 0 ≤ share) {common : CommonWeights k}
    (learnt : commonScores common = (1 - share) • missedScores) (size_nonneg : 0 ≤ size) :
    gradient (networkLoss decay common) (size • sineWeights wave there) =
      -speed (share * √4656) decay size • sineWeights wave there := by
  have swapped : networkLoss decay common = fun other : OtherWeights l =>
      roadsLoss otherScores commonScores missedScores decay other common := by
    rw [networkLoss_eq]
    exact funext fun other => roadsLoss_comm _ _ _ _ _ _
  rw [swapped]
  exact gradient_beside_learnt (line_other wave_ne there) share_nonneg learnt decay size_nonneg

/-- **The common road beside another road that has learnt the part `1 - share`**: on the line of the
Legendre symbol it is pulled as if `share · √9312` were its gain. -/
theorem common_beside_learnt [DecidableEq k] (here : k) (share_nonneg : 0 ≤ share)
    {other : OtherWeights l} (learnt : otherScores other = (1 - share) • missedScores)
    (size_nonneg : 0 ≤ size) :
    gradient (fun common : CommonWeights k => networkLoss decay common other)
        (size • legendreWeights here) =
      -speed (share * √9312) decay size • legendreWeights here := by
  rw [networkLoss_eq]
  exact gradient_beside_learnt (line_common here) share_nonneg learnt decay size_nonneg

/-- **Beside a common road that has learnt enough the other road shrinks**: at every size below
`decay / (share · √4656)` descent moves it back along its line. -/
theorem other_shrinks_beside_learnt [DecidableEq l] (wave_ne : wave ≠ 0) (there : l)
    (share_nonneg : 0 ≤ share) {common : CommonWeights k}
    (learnt : commonScores common = (1 - share) • missedScores) (size_pos : 0 < size)
    (below : share * √4656 * size < decay) : ∃ rate : ℝ, rate < 0 ∧
      -gradient (networkLoss decay common) (size • sineWeights wave there) =
        rate • sineWeights wave there :=
  ⟨_, speed_neg size_pos below, by
    rw [other_beside_learnt wave_ne there share_nonneg learnt size_pos.le, neg_smul, neg_neg]⟩

/-- **Beside another road that has learnt enough the common road shrinks**: at every size below
`decay / (share · √9312)` descent moves it back along its line. -/
theorem common_shrinks_beside_learnt [DecidableEq k] (here : k) (share_nonneg : 0 ≤ share)
    {other : OtherWeights l} (learnt : otherScores other = (1 - share) • missedScores)
    (size_pos : 0 < size) (below : share * √9312 * size < decay) : ∃ rate : ℝ, rate < 0 ∧
      -gradient (fun common : CommonWeights k => networkLoss decay common other)
        (size • legendreWeights here) = rate • legendreWeights here :=
  ⟨_, speed_neg size_pos below, by
    rw [common_beside_learnt here share_nonneg learnt size_pos.le, neg_smul, neg_neg]⟩

/-- One size, `1 / 60`, and one weight decay, `1`. Beside a common road without weights the sine
unit grows. Beside a common road that has learnt a fifth of everything it shrinks. -/
example : (∃ rate : ℝ, 0 < rate ∧ -gradient (networkLoss 1 (0 : CommonWeights Pair))
      ((1 / 60 : ℝ) • sineWeights 4 (0 : Fin 2)) = rate • sineWeights 4 0) ∧
    ∃ common : CommonWeights Pair, commonScores common = (1 / 5 : ℝ) • missedScores ∧
      ∃ rate : ℝ, rate < 0 ∧ -gradient (networkLoss 1 common)
        ((1 / 60 : ℝ) • sineWeights 4 (0 : Fin 2)) = rate • sineWeights 4 0 := by
  have wave_ne : (4 : ZMod 97) ≠ 0 := by decide
  constructor
  · have nothing : commonScores (0 : CommonWeights Pair) = (1 - 1 : ℝ) • missedScores := by
      have zero := roadScores_smul commonCut 0 (0 : CommonWeights Pair)
      rw [zero_smul, zero_pow three_ne_zero, zero_smul] at zero
      rw [sub_self, zero_smul]
      exact zero
    refine ⟨speed (1 * √4656) 1 (1 / 60), ?_, ?_⟩
    · rw [speed_eq]
      have above := (above_rims one_pos (by norm_num)).2
      exact mul_pos (by norm_num) (by linarith)
    · rw [other_beside_learnt wave_ne 0 zero_le_one nothing (by norm_num), neg_smul, neg_neg]
  · have learnt : commonScores (writeScores ((1 / 5 : ℝ) • missedScores)) =
        (1 - 4 / 5 : ℝ) • missedScores := by
      rw [commonScores_writeScores]
      norm_num
    refine ⟨_, commonScores_writeScores _, other_shrinks_beside_learnt wave_ne 0 (by norm_num)
      learnt (by norm_num) ?_⟩
    have flat := sqrt_other_bounds.2
    norm_num at flat
    linarith

/-- Beside another road that has learnt a half of everything the Legendre unit shrinks too. -/
example : ∃ other : OtherWeights Question, otherScores other = (1 / 2 : ℝ) • missedScores ∧
    ∃ rate : ℝ, rate < 0 ∧ -gradient (fun common : CommonWeights (Fin 2) => networkLoss 1 common
      other) ((1 / 60 : ℝ) • legendreWeights 0) = rate • legendreWeights 0 := by
  have learnt : otherScores (writeScoresOther ((1 / 2 : ℝ) • missedScores)) =
      (1 - 1 / 2 : ℝ) • missedScores := by
    rw [otherScores_writeScoresOther]
    norm_num
  refine ⟨_, otherScores_writeScoresOther _, common_shrinks_beside_learnt 0 (by norm_num) learnt
    (by norm_num) ?_⟩
  have steep := sqrt_common_bounds.2
  norm_num at steep
  linarith

end Transformer.TwoBases.TwoRoads
