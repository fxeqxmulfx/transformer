module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSteep

/-!
# Runs of AdamW that stay near a saddle meet each line of a steep direction once

Source: arXiv:1710.07406 (Lee et al.), §4; `Landscape.SaddleAvoidance.Cone`. Two runs of AdamW
stay in a ball for ever and near a point `center` from the update `enter` on. From
`enter + delay` on, a steep scaled difference `v` stays steep and its steep part grows
geometrically (`NearRuns.steep_step`), while the ball bounds it. So a steep difference vanishes,
and the two runs coincide (`eq_of_steep`).

The parameters at a fixed update are a continuous function of the start (`continuous_adamIterate`),
although the second moments enter through a square root.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Metric Transformer.Landscape.SaddleAvoidance

variable {ι : Type*} [Fintype ι] {hyper : Hyper} {field : (ι → ℝ) → ι → ℝ}
  {radius lipschitz bound fade : ℝ} {first second center : ι → ℝ} {near : Set (ι → ℝ)}
  {error precision : ℝ} {enter delay base : ℕ}

/-- **Two runs that stay near a saddle and differ by a steep vector are equal**
(arXiv:1710.07406, §4). -/
theorem eq_of_steep
    (runs : ∀ step ≥ base, NearRuns hyper field radius lipschitz bound fade first second center near
      error precision enter delay step) (warm : hyper.warmup < base)
    {P : EuclideanSpace ℝ ι →ₗ[ℝ] EuclideanSpace ℝ ι} {floor gap : ℝ} (rate_pos : 0 < hyper.rate)
    (floor_nonneg : 0 ≤ floor) (gap_pos : 0 < gap)
    (splits : IsExpandingSplitting ((1 + hyper.rate * floor)⁻¹ • (LinearMap.id + hyper.rate •
      stretchMap (fderiv ℝ field center) hyper.decay (pointScale hyper field center))) P
      (splitRatio hyper.rate floor gap))
    (small : √(Fintype.card ι) * ((bound + hyper.eps) / hyper.eps) *
      (linearConstant hyper lipschitz bound fade * precision) ≤ gap / 4)
    (steep : ‖scaledGap hyper field center first second base -
      P (scaledGap hyper field center first second base)‖ ≤
        ‖P (scaledGap hyper field center first second base)‖) :
    adamIterate hyper field first base = adamIterate hyper field second base := by
  have tame := (runs base le_rfl).tame
  have eps_pos := tame.eps_pos
  have bound_nonneg := tame.bound_nonneg
  have larger := one_lt_splitRatio rate_pos floor_nonneg gap_pos
  have grows (age : ℕ) : ‖scaledGap hyper field center first second (base + age) -
      P (scaledGap hyper field center first second (base + age))‖ ≤
        ‖P (scaledGap hyper field center first second (base + age))‖ ∧
      ((splitRatio hyper.rate floor gap + 1) / 2) ^ age *
        ‖P (scaledGap hyper field center first second base)‖ ≤
          ‖P (scaledGap hyper field center first second (base + age))‖ := by
    induction age with
    | zero => exact ⟨steep, by simp⟩
    | succ age previous =>
      obtain ⟨steep', grown⟩ := (runs (base + age) (Nat.le_add_right _ _)).steep_step
        (warm.trans_le (Nat.le_add_right _ _)) rate_pos floor_nonneg gap_pos splits small previous.1
      refine ⟨steep', le_trans ?_ grown⟩
      rw [pow_succ', mul_assoc]
      exact mul_le_mul_of_nonneg_left previous.2 (by linarith)
  have bounded (step : ℕ) : ‖P (scaledGap hyper field center first second step)‖ ≤
      √(Fintype.card ι) * ((bound + hyper.eps) / √hyper.eps * (radius + radius)) := by
    have apart : ‖adamIterate hyper field first step - adamIterate hyper field second step‖ ≤
        radius + radius :=
      (norm_sub_le _ _).trans (add_le_add
        (mem_closedBall_zero_iff.1 ((runs base le_rfl).stays step))
        (mem_closedBall_zero_iff.1 ((runs base le_rfl).stays' step)))
    have positive := (norm_nonneg _).trans apart
    refine (splits.norm_le _).trans (norm_toLp_le (by positivity) fun coordinate => ?_)
    rw [abs_mul, abs_of_pos (pointScale_pos eps_pos center coordinate)]
    exact mul_le_mul (slopeScale_le eps_pos ((norm_le_pi_norm (field center) coordinate).trans
      (tame.field_le _ (runs base le_rfl).inside))) ((norm_le_pi_norm (adamIterate hyper field first
        step - adamIterate hyper field second step) coordinate).trans apart) (abs_nonneg _)
      (by positivity)
  have vanishes : P (scaledGap hyper field center first second base) = 0 := by
    by_contra nonzero
    have positive := norm_pos_iff.2 nonzero
    obtain ⟨age, large⟩ := pow_unbounded_of_one_lt
      (√(Fintype.card ι) * ((bound + hyper.eps) / √hyper.eps * (radius + radius)) /
        ‖P (scaledGap hyper field center first second base)‖)
      (by linarith : 1 < (splitRatio hyper.rate floor gap + 1) / 2)
    rw [div_lt_iff₀ positive] at large
    linarith [(grows age).2, bounded (base + age)]
  rw [vanishes, norm_zero, sub_zero, norm_le_zero_iff] at steep
  have distance := norm_iterate_sub_le_scaledGap (field := field) (center := center)
    (first := first) (second := second) eps_pos base
  rw [steep, norm_zero, mul_zero, norm_le_zero_iff, sub_eq_zero] at distance
  exact distance

omit [Fintype ι] in
/-- **The parameters at every update depend continuously on the start**, for a continuous field. -/
theorem continuous_adamIterate (beta2_nonneg : 0 ≤ hyper.beta2) (beta2_lt : hyper.beta2 < 1)
    (eps_pos : 0 < hyper.eps) (continuous : Continuous field) (step : ℕ) :
    Continuous fun start => adamIterate hyper field start step := by
  induction step using Nat.strong_induction_on with
  | _ step previous =>
    rcases step with _ | step
    · exact continuous_id
    · refine continuous_pi fun coordinate => ?_
      simp only [adamIterate_succ_apply beta2_nonneg beta2_lt]
      have before : Continuous fun start => adamIterate hyper field start step coordinate :=
        (continuous_apply coordinate).comp (previous step (Nat.lt_succ_self step))
      have seen (past : ℕ) (member : past ∈ Finset.range (step + 1)) :
          Continuous fun start => field (adamIterate hyper field start past) coordinate :=
        (continuous_apply coordinate).comp
          (continuous.comp (previous past (Finset.mem_range.1 member)))
      have slope : Continuous fun start => adamSlope hyper field start step coordinate := by
        unfold adamSlope rootAverage weightedAverage
        refine Continuous.div (continuous_finsetSum _ fun past member =>
          continuous_const.mul (seen past member)) ((Real.continuous_sqrt.comp
            (continuous_finsetSum _ fun past member =>
              continuous_const.mul ((seen past member).pow 2))).add continuous_const) fun start => ?_
        positivity
      exact before.sub (continuous_const.mul ((continuous_const.mul before).add slope))

/-- The source's AdamW on the field `point ↦ point`. -/
example := continuous_adamIterate (hyper := Hyper.source 1) (field := fun point : Fin 2 → ℝ => point)
  (by norm_num [Hyper.source]) (by norm_num [Hyper.source]) (by norm_num [Hyper.source])
  continuous_id 5

end Transformer.Grokking.Protocol.AdamConvergence
