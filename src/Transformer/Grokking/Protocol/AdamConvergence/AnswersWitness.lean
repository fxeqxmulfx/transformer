module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersNull

/-!
# Witnesses for the comparison of two runs of AdamW near a saddle

Source: arXiv:1710.07406 (Lee et al.), §4; `review/flat_spectrum.md`, item WD17. The theorems on two
runs near a point (`AnswersHistory` to `AnswersNull`) have many hypotheses. This file applies each
of them with all hypotheses proved, so none is empty.

* The loss `-x² / 2` of one variable has the gradient `x ↦ -x`. With `β₁ = β₂ = 0`, `ε = 1`, no decay
  and the rate `1/10000` the point `0` repels. The runs that sit at `0` from some update on satisfy
  `NearRuns` (`nearRuns_repelling`), and their starts form a null set.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Metric Filter MeasureTheory Topology Transformer.Landscape.SaddleAvoidance

/-- The gradient `x ↦ -x` of the loss `-x² / 2`. -/
noncomputable def repellingField : (Fin 1 → ℝ) →L[ℝ] Fin 1 → ℝ := -ContinuousLinearMap.id ℝ _

/-- Plain normalized steps with the rate `1/10000`, `ε = 1` and no decay. -/
noncomputable def repellingHyper : Hyper := ⟨1 / 10000, 0, 0, 0, 1, 0⟩

lemma repellingField_apply (point : Fin 1 → ℝ) : repellingField point = -point := by
  simp [repellingField]

lemma norm_repellingField_le : ‖repellingField‖ ≤ 1 := by
  rw [repellingField, norm_neg]
  exact ContinuousLinearMap.norm_id_le

lemma tameHyper_repelling : TameHyper repellingHyper repellingField 1 1 1 0 := by
  constructor <;> norm_num [repellingHyper, driftConstant, growthFactor]
  · intro first _ second _
    rw [repellingField_apply, repellingField_apply, neg_sub_neg, norm_sub_rev]
  · intro point inside
    rw [repellingField_apply, norm_neg]
    exact inside

/-- Two runs that sit at `0` from the update `enter` on satisfy every condition of the comparison. -/
lemma nearRuns_repelling {first second : Fin 1 → ℝ} {enter step : ℕ}
    (member : first ∈ stayingStarts repellingHyper repellingField 1 {0} enter)
    (member' : second ∈ stayingStarts repellingHyper repellingField 1 {0} enter)
    (late : enter + 1 ≤ step) : NearRuns repellingHyper repellingField 1 1 1 0 first second 0 {0} 0
      (1 / 128) enter 1 step where
  tame := tameHyper_repelling
  stays := member.1
  stays' := member'.1
  inside := mem_closedBall_self zero_le_one
  error_nonneg := le_rfl
  approx := by
    rintro _ rfl _ rfl
    simp
  close := by
    rintro _ rfl
    simp
  slope_le := by
    rw [repellingField.fderiv]
    exact norm_repellingField_le
  entered := member.2
  entered' := member'.2
  late := late
  precision_nonneg := by norm_num
  small1 := by norm_num [repellingHyper, driftConstant]
  small2 := by norm_num
  small3 := by norm_num

/-- The start `0` stays at `0`. -/
lemma zero_mem_stayingStarts : (0 : Fin 1 → ℝ) ∈ stayingStarts repellingHyper repellingField 1 {0} 0 := by
  have rest : ∀ time, adamIterate repellingHyper repellingField 0 time = 0 := by
    intro time
    induction time using Nat.strong_induction_on with
    | _ time previous =>
      rcases time with _ | time
      · rfl
      · funext coordinate
        have seen : ∀ past ∈ Finset.range (time + 1), averageWeight 0 time past *
            repellingField (adamIterate repellingHyper repellingField 0 past) coordinate = 0 :=
          fun past member => by
            rw [previous past (Finset.mem_range.1 member), map_zero, Pi.zero_apply, mul_zero]
        rw [adamIterate_succ_apply (by norm_num [repellingHyper]) (by norm_num [repellingHyper]),
          previous time (Nat.lt_succ_self time)]
        simp only [adamSlope, weightedAverage, repellingHyper] at seen ⊢
        rw [Finset.sum_eq_zero seen]
        simp
  exact ⟨fun step => by rw [rest]; exact mem_closedBall_self zero_le_one, fun step _ => rest step⟩

/-- The runs from `0` after the second update. -/
lemma nearRuns_zero : NearRuns repellingHyper repellingField 1 1 1 0 0 0 0 {0} 0 (1 / 128) 0 1 1 :=
  nearRuns_repelling zero_mem_stayingStarts zero_mem_stayingStarts le_rfl

example := nearRuns_zero.tame.abs_seen_sub_le nearRuns_zero.stays nearRuns_zero.stays'
  nearRuns_zero.error_nonneg nearRuns_zero.approx nearRuns_zero.slope_le nearRuns_zero.entered
  nearRuns_zero.entered' nearRuns_zero.late 0 0 zero_le_one

example := nearRuns_zero.tame.abs_average_change_sub_le nearRuns_zero.stays nearRuns_zero.stays'
  nearRuns_zero.error_nonneg nearRuns_zero.approx nearRuns_zero.slope_le nearRuns_zero.entered
  nearRuns_zero.entered' nearRuns_zero.late 0 (beta := 0) le_rfl one_pos (by norm_num)

example := nearRuns_zero.tame.abs_seen_sub_center_le nearRuns_zero.stays nearRuns_zero.inside
  nearRuns_zero.error_nonneg nearRuns_zero.close nearRuns_zero.entered nearRuns_zero.late 0 0

example := nearRuns_zero.abs_average_sub_le 0

example := nearRuns_zero.abs_root_sub_le 0

example := nearRuns_zero.abs_aligned_le 0

example := nearRuns_zero.abs_update_sub_le (by norm_num [repellingHyper]) 0

example := nearRuns_zero.norm_scaledGap_sub_le (by norm_num [repellingHyper])

/-- `M` is the identity at `0`: the loss bends down with curvature `-1`. -/
lemma stretchMap_repelling : stretchMap (fderiv ℝ repellingField 0) repellingHyper.decay
    (pointScale repellingHyper repellingField 0) = LinearMap.id := by
  ext vector coordinate
  rw [repellingField.fderiv]
  simp [stretchMap, repellingField, pointScale, slopeScale, repellingHyper]

/-- All of the line expands. -/
lemma splitting_repelling : IsExpandingSplitting ((1 + repellingHyper.rate * 0)⁻¹ •
    (LinearMap.id + repellingHyper.rate • stretchMap (fderiv ℝ repellingField 0) repellingHyper.decay
      (pointScale repellingHyper repellingField 0))) LinearMap.id
        (splitRatio repellingHyper.rate 0 1) where
  comm _ := rfl
  norm_le _ := le_rfl
  norm_sub_le vector := by simp
  expand vector := by
    rw [stretchMap_repelling]
    have same : ((1 + repellingHyper.rate * 0)⁻¹ • (LinearMap.id + repellingHyper.rate • LinearMap.id) :
        EuclideanSpace ℝ (Fin 1) →ₗ[ℝ] EuclideanSpace ℝ (Fin 1)) vector =
        (1 + repellingHyper.rate) • vector := by
      simp [add_smul]
    rw [LinearMap.id_apply, same, norm_smul, Real.norm_of_nonneg (by norm_num [repellingHyper])]
    simp [splitRatio]
  contract vector := by simp

lemma small_repelling : √(Fintype.card (Fin 1)) * ((1 + repellingHyper.eps) / repellingHyper.eps) *
    (linearConstant repellingHyper 1 1 0 * (1 / 128)) ≤ 1 / 4 := by
  norm_num [repellingHyper, linearConstant]

example := nearRuns_zero.steep_step (by norm_num [repellingHyper]) (by norm_num [repellingHyper])
  le_rfl one_pos splitting_repelling small_repelling (by simp)

example := eq_of_steep (base := 1) (fun step late => nearRuns_repelling zero_mem_stayingStarts
  zero_mem_stayingStarts (by omega)) (by norm_num [repellingHyper]) (by norm_num [repellingHyper])
  le_rfl one_pos splitting_repelling small_repelling (by simp)

/-- Almost no start has a run that sits at `0` from the third update on. -/
example := volume_stayingStarts_eq_zero (enter := 3) tameHyper_repelling
  (by norm_num [repellingHyper]) repellingField.continuous isClosed_singleton
  (fun _ member _ member' _ late => nearRuns_repelling member member' late) le_rfl one_pos
  (steepest := EuclideanSpace.single 0 1) rfl (by simp) splitting_repelling small_repelling

example := volume_eq_zero_of_image tameHyper_repelling
  (starts := stayingStarts repellingHyper repellingField 1 {0} 0) (fun _ member => member.1) 0
  (measure_mono_null (by rintro _ ⟨_, member, rfl⟩; exact member.2 0 le_rfl) (measure_singleton 0))

end Transformer.Grokking.Protocol.AdamConvergence
