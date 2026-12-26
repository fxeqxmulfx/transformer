module

public import Transformer.Landscape.GlobalFlow.Existence
public import Transformer.TwoBases.TwoRoads.Lines

/-!
# Gradient flow of two roads in one network

Source: `experiments/capri_milli_convergence/tracks/roads.md`: the race of the two roads.

* `IsRoadsFlow`: both roads move against the slope of the one loss that they share, from the time
  `0` on.
* `flow_unique`: two such flows from one start are the same, for any smooth loss. So whatever is
  shown of a flow from a start holds for the flow from there.
* `lines_flow`: from starts on a line of each road, two lines that do not feel each other, the flow
  stays on the lines, and the two sizes move as if each road were by itself.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Set InnerProductSpace Metric
open scoped NNReal

variable {First Second : Type*} [NormedAddCommGroup First] [InnerProductSpace ℝ First]
  [NormedAddCommGroup Second] [InnerProductSpace ℝ Second] [CompleteSpace First]
  [CompleteSpace Second]

/-- **Gradient flow of both roads together**, from the time `0` on. -/
def IsRoadsFlow (loss : First → Second → ℝ) (first : ℝ → First) (second : ℝ → Second) : Prop :=
  ∀ time, 0 ≤ time →
    HasDerivAt first (-gradient (fun weight => loss weight (second time)) (first time)) time ∧
      HasDerivAt second (-gradient (loss (first time)) (second time)) time

/-- The slopes of the two roads, together. -/
noncomputable def pulls (loss : First → Second → ℝ) (place : First × Second) : First × Second :=
  (-gradient (fun weight => loss weight place.2) place.1, -gradient (loss place.1) place.2)

lemma contDiff_pulls {loss : First → Second → ℝ}
    (smooth : ContDiff ℝ 2 fun place : First × Second => loss place.1 place.2) :
    ContDiff ℝ 1 (pulls loss) := by
  have slope := smooth.fderiv_right (m := 1) (by norm_num)
  have whole (place : First × Second) :=
    (smooth.differentiable (by norm_num) place).hasFDerivAt
  have one (place : First × Second) : gradient (fun weight => loss weight place.2) place.1 =
      (toDual ℝ First).symm ((fderiv ℝ (fun place : First × Second => loss place.1 place.2)
        place).comp (ContinuousLinearMap.inl ℝ First Second)) := by
    rw [gradient]
    congr 1
    exact ((whole place).comp place.1 (hasFDerivAt_prodMk_left place.1 place.2)).fderiv
  have two (place : First × Second) : gradient (loss place.1) place.2 =
      (toDual ℝ Second).symm ((fderiv ℝ (fun place : First × Second => loss place.1 place.2)
        place).comp (ContinuousLinearMap.inr ℝ First Second)) := by
    rw [gradient]
    congr 1
    exact ((whole place).comp place.2 (hasFDerivAt_prodMk_right place.1 place.2)).fderiv
  unfold pulls
  simp only [one, two]
  exact ((toDual ℝ First).symm.contDiff.comp (slope.clm_comp contDiff_const)).neg.prodMk
    ((toDual ℝ Second).symm.contDiff.comp (slope.clm_comp contDiff_const)).neg

/-- **From one start there is one flow.** -/
theorem flow_unique [FiniteDimensional ℝ First] [FiniteDimensional ℝ Second]
    {loss : First → Second → ℝ}
    (smooth : ContDiff ℝ 2 fun place : First × Second => loss place.1 place.2)
    {first first' : ℝ → First} {second second' : ℝ → Second}
    (flows : IsRoadsFlow loss first second) (flows' : IsRoadsFlow loss first' second')
    (same_first : first 0 = first' 0) (same_second : second 0 = second' 0) {time : ℝ}
    (time_nonneg : 0 ≤ time) : first time = first' time ∧ second time = second' time := by
  have moves (one : ℝ → First) (two : ℝ → Second) (flows : IsRoadsFlow loss one two) :
      ∀ moment ∈ Icc 0 time, HasDerivAt (fun moment => (one moment, two moment))
        (pulls loss (one moment, two moment)) moment := fun moment member =>
    (flows moment member.1).1.prodMk (flows moment member.1).2
  have steady (one : ℝ → First) (two : ℝ → Second) (flows : IsRoadsFlow loss one two) :
      ContinuousOn (fun moment => (one moment, two moment)) (Icc 0 time) := fun moment member =>
    (moves one two flows moment member).continuousAt.continuousWithinAt
  obtain ⟨radius, inside⟩ := isCompact_Icc.exists_bound_of_continuousOn (steady _ _ flows)
  obtain ⟨radius', inside'⟩ := isCompact_Icc.exists_bound_of_continuousOn (steady _ _ flows')
  have : ProperSpace (First × Second) := FiniteDimensional.proper ℝ _
  obtain ⟨steepness, lipschitz⟩ := Landscape.GlobalFlow.exists_lipschitzOnWith_closedBall
    ((contDiff_pulls smooth).locallyLipschitz) (max radius radius')
  have equal := ODE_solution_unique_of_mem_Icc_right (v := fun _ => pulls loss)
    (s := fun _ => closedBall 0 (max radius radius')) (K := steepness)
    (fun _ _ => lipschitz) (steady _ _ flows)
    (fun moment member => (moves _ _ flows moment (Ico_subset_Icc_self member)).hasDerivWithinAt)
    (fun moment member => mem_closedBall_zero_iff.2
      ((inside moment (Ico_subset_Icc_self member)).trans (le_max_left _ _)))
    (steady _ _ flows')
    (fun moment member => (moves _ _ flows' moment (Ico_subset_Icc_self member)).hasDerivWithinAt)
    (fun moment member => mem_closedBall_zero_iff.2
      ((inside' moment (Ico_subset_Icc_self member)).trans (le_max_right _ _)))
    (Prod.ext same_first same_second) (right_mem_Icc.2 time_nonneg)
  exact ⟨congrArg Prod.fst equal, congrArg Prod.snd equal⟩

variable {Score : Type*} [NormedAddCommGroup Score] [InnerProductSpace ℝ Score]
  {one : First → Score} {two : Second → Score} {rest : Score} {gain gain' decay : ℝ}
  {mode : First} {mode' : Second} {size size' : ℝ → ℝ}

/-- **Two lines that do not feel each other are kept by the flow**, and each size moves as if its
road were by itself. -/
theorem lines_flow (line : IsLine one rest gain mode) (line' : IsLine two rest gain' mode')
    (quiet : ∀ here there : ℝ, HasFDerivAt (fun weight => ⟪one weight, two (there • mode')⟫_ℝ)
      (0 : First →L[ℝ] ℝ) (here • mode))
    (quiet' : ∀ here there : ℝ, HasFDerivAt (fun weight => ⟪one (here • mode), two weight⟫_ℝ)
      (0 : Second →L[ℝ] ℝ) (there • mode'))
    (nonneg : ∀ time, 0 ≤ time → 0 ≤ size time) (nonneg' : ∀ time, 0 ≤ time → 0 ≤ size' time)
    (moves : ∀ time, 0 ≤ time → HasDerivAt size (speed gain decay (size time)) time)
    (moves' : ∀ time, 0 ≤ time → HasDerivAt size' (speed gain' decay (size' time)) time) :
    IsRoadsFlow (roadsLoss one two rest decay) (fun time => size time • mode)
      fun time => size' time • mode' := by
  intro time later
  constructor
  · rw [gradient_line_nonneg line two decay _ (nonneg time later) (quiet _ _), neg_smul, neg_neg]
    exact (moves time later).smul_const mode
  · have swapped : roadsLoss one two rest decay (size time • mode) =
        fun weight => roadsLoss two one rest decay weight (size time • mode) :=
      funext fun weight => roadsLoss_comm _ _ _ _ _ _
    have turned : HasFDerivAt (fun weight => ⟪two weight, one (size time • mode)⟫_ℝ)
        (0 : Second →L[ℝ] ℝ) (size' time • mode') := by
      simpa only [real_inner_comm] using quiet' (size time) (size' time)
    rw [swapped, gradient_line_nonneg line' one decay _ (nonneg' time later) turned, neg_smul,
      neg_neg]
    exact (moves' time later).smul_const mode'

end Transformer.TwoBases.TwoRoads
