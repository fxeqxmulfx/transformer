module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersLinear
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersScale
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSplitting

/-!
# Two runs of AdamW that stay near a saddle never differ in a direction that bends down

Source: arXiv:1710.07406 (Lee et al.), §4, and `Landscape.SaddleAvoidance.Cone`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*. In the scaled coordinates of
`AnswersScale` an update of AdamW near `center` is `1 + rate M` up to an error of at most
`rate · gap / 4 · |v|`, where `gap` separates the eigenvalues of `M` (`exists_gap_splitting`). The
cone estimate `cone_step` applies: a difference of two runs that is steep, `|v - P v| ≤ |P v|`,
stays steep and grows by a fixed factor at each update (`NearRuns.steep_step`). Two runs that stay
near `center` for ever are bounded, so their difference is not steep unless it vanishes
(`eq_of_steep`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Metric Transformer.Landscape.SaddleAvoidance

variable {ι : Type*} [Fintype ι] {hyper : Hyper} {field : (ι → ℝ) → ι → ℝ}
  {radius lipschitz bound fade : ℝ} {first second center : ι → ℝ} {near : Set (ι → ℝ)}
  {error precision : ℝ} {enter delay step : ℕ}

/-- The scales of the coordinates at a point. -/
noncomputable def pointScale (hyper : Hyper) (field : (ι → ℝ) → ι → ℝ) (center : ι → ℝ) (index : ι) :
    ℝ := slopeScale hyper.eps (field center index)

omit [Fintype ι] in
lemma pointScale_pos (eps_pos : 0 < hyper.eps) (center : ι → ℝ) (index : ι) :
    0 < pointScale hyper field center index := slopeScale_pos eps_pos _

/-- The scaled difference of two runs. -/
noncomputable def scaledGap (hyper : Hyper) (field : (ι → ℝ) → ι → ℝ) (center first second : ι → ℝ)
    (step : ℕ) : EuclideanSpace ℝ ι :=
  scaleMap (pointScale hyper field center)
    (adamIterate hyper field first step - adamIterate hyper field second step)

/-- The distance of the runs is at most `|v| / √ε` for their scaled difference `v`. -/
lemma norm_iterate_sub_le_scaledGap (eps_pos : 0 < hyper.eps) (step : ℕ) :
    ‖adamIterate hyper field first step - adamIterate hyper field second step‖ ≤
      (√hyper.eps)⁻¹ * ‖scaledGap hyper field center first second step‖ := by
  have root_pos := Real.sqrt_pos.2 eps_pos
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun coordinate => ?_
  have positive : 0 < pointScale hyper field center coordinate := slopeScale_pos eps_pos _
  have entry := PiLp.norm_apply_le (scaledGap hyper field center first second step) coordinate
  rw [scaledGap, scaleMap_apply, norm_mul, Real.norm_of_nonneg positive.le] at entry
  rw [← div_eq_inv_mul, le_div_iff₀ root_pos, mul_comm]
  exact (mul_le_mul_of_nonneg_right (sqrt_le_slopeScale eps_pos _) (norm_nonneg _)).trans entry

/-- **An update in the scaled coordinates** is `1 + rate M` up to
`rate · √(card ι) (bound + ε) / ε · linearConstant · precision · |v|`. -/
theorem NearRuns.norm_scaledGap_sub_le (runs : NearRuns hyper field radius lipschitz bound fade
      first second center near error precision enter delay step) (warm : hyper.warmup < step) :
    ‖scaledGap hyper field center first second (step + 1) -
        (scaledGap hyper field center first second step + hyper.rate •
          stretchMap (fderiv ℝ field center) hyper.decay (pointScale hyper field center)
            (scaledGap hyper field center first second step))‖ ≤
      hyper.rate * (√(Fintype.card ι) * ((bound + hyper.eps) / hyper.eps) *
        (linearConstant hyper lipschitz bound fade * precision)) *
        ‖scaledGap hyper field center first second step‖ := by
  have eps_pos := runs.tame.eps_pos
  have root_pos := Real.sqrt_pos.2 eps_pos
  have bound_nonneg := runs.tame.bound_nonneg
  have rate_nonneg := runs.tame.rate_nonneg
  have constant_nonneg := runs.tame.linearConstant_nonneg
  have precision_nonneg := runs.precision_nonneg
  have scale_pos (index : ι) : 0 < pointScale hyper field center index := slopeScale_pos eps_pos _
  have distance := norm_iterate_sub_le_scaledGap (field := field) (center := center)
    (first := first) (second := second) eps_pos step
  unfold scaledGap at distance ⊢
  rw [← scaleMap_update scale_pos, ← map_sub]
  refine (norm_toLp_le (size := (bound + hyper.eps) / √hyper.eps * (hyper.rate *
    (linearConstant hyper lipschitz bound fade * (precision *
      ((√hyper.eps)⁻¹ * ‖scaleMap (pointScale hyper field center) (adamIterate hyper field first step -
        adamIterate hyper field second step)‖))))) (by positivity) fun coordinate => ?_).trans
    (le_of_eq ?_)
  · rw [abs_mul, abs_of_pos (scale_pos coordinate)]
    refine mul_le_mul (slopeScale_le eps_pos ((norm_le_pi_norm (field center) coordinate).trans
      (runs.tame.field_le _ runs.inside))) ?_ (abs_nonneg _) (by positivity)
    have update := runs.abs_update_sub_le warm coordinate
    have weight : (pointScale hyper field center coordinate ^ 2)⁻¹ =
        hyper.eps / (|field center coordinate| + hyper.eps) ^ 2 := by
      rw [pointScale, slopeScale_sq eps_pos, inv_div]
    rw [Pi.sub_apply, weight]
    refine update.trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left distance precision_nonneg) constant_nonneg) rate_nonneg)
  · have square : √hyper.eps * √hyper.eps = hyper.eps := Real.mul_self_sqrt eps_pos.le
    rw [show (bound + hyper.eps) / hyper.eps =
      (bound + hyper.eps) / √hyper.eps * (√hyper.eps)⁻¹ by
        rw [div_eq_mul_inv, div_eq_mul_inv, mul_assoc, ← mul_inv, square]]
    ring

/-- The constant of the splitting of `1 + rate M` at the eigenvalues above `floor + gap`. -/
noncomputable def splitRatio (rate floor gap : ℝ) : ℝ :=
  (1 + rate * (floor + gap)) / (1 + rate * floor)

lemma one_lt_splitRatio {rate floor gap : ℝ} (rate_pos : 0 < rate) (floor_nonneg : 0 ≤ floor)
    (gap_pos : 0 < gap) : 1 < splitRatio rate floor gap := by
  have : 0 < rate * gap := mul_pos rate_pos gap_pos
  rw [splitRatio, one_lt_div (by positivity)]
  linarith

/-- **A steep difference stays steep and grows** (arXiv:1710.07406, §4), if the error of the linear
part is at most a quarter of the gap. -/
theorem NearRuns.steep_step (runs : NearRuns hyper field radius lipschitz bound fade
      first second center near error precision enter delay step) (warm : hyper.warmup < step)
    {P : EuclideanSpace ℝ ι →ₗ[ℝ] EuclideanSpace ℝ ι} {floor gap : ℝ} (rate_pos : 0 < hyper.rate)
    (floor_nonneg : 0 ≤ floor) (gap_pos : 0 < gap)
    (splits : IsExpandingSplitting ((1 + hyper.rate * floor)⁻¹ • (LinearMap.id + hyper.rate •
      stretchMap (fderiv ℝ field center) hyper.decay (pointScale hyper field center))) P
      (splitRatio hyper.rate floor gap))
    (small : √(Fintype.card ι) * ((bound + hyper.eps) / hyper.eps) *
      (linearConstant hyper lipschitz bound fade * precision) ≤ gap / 4)
    (steep : ‖scaledGap hyper field center first second step -
      P (scaledGap hyper field center first second step)‖ ≤
        ‖P (scaledGap hyper field center first second step)‖) :
    ‖scaledGap hyper field center first second (step + 1) -
      P (scaledGap hyper field center first second (step + 1))‖ ≤
        ‖P (scaledGap hyper field center first second (step + 1))‖ ∧
    (splitRatio hyper.rate floor gap + 1) / 2 *
      ‖P (scaledGap hyper field center first second step)‖ ≤
        ‖P (scaledGap hyper field center first second (step + 1))‖ := by
  have scale_pos : 0 < 1 + hyper.rate * floor := by positivity
  have larger := one_lt_splitRatio rate_pos floor_nonneg gap_pos
  have linear := runs.norm_scaledGap_sub_le warm
  set present := scaledGap hyper field center first second step
  set next := scaledGap hyper field center first second (step + 1)
  set factor := (1 + hyper.rate * floor)⁻¹
  have factor_pos : 0 < factor := inv_pos.2 scale_pos
  have factor_le : factor ≤ 1 := inv_le_one_of_one_le₀ (by
    have := mul_nonneg rate_pos.le floor_nonneg
    linarith)
  have close : ‖factor • next - ((factor • (LinearMap.id + hyper.rate •
      stretchMap (fderiv ℝ field center) hyper.decay (pointScale hyper field center)) :
        EuclideanSpace ℝ ι →ₗ[ℝ] EuclideanSpace ℝ ι) present)‖ ≤
      (splitRatio hyper.rate floor gap - 1) / 4 * ‖present‖ := by
    have quarter : (splitRatio hyper.rate floor gap - 1) / 4 =
        factor * (hyper.rate * (gap / 4)) := by
      simp only [splitRatio, factor]
      field_simp
      ring
    rw [LinearMap.smul_apply, ← smul_sub, norm_smul, Real.norm_of_nonneg factor_pos.le, quarter,
      mul_assoc]
    refine mul_le_mul_of_nonneg_left (linear.trans ?_) factor_pos.le
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left small rate_pos.le) (norm_nonneg _)
  obtain ⟨steep', grown⟩ := cone_step splits larger steep close
  rw [map_smul, ← smul_sub, norm_smul, norm_smul, Real.norm_of_nonneg factor_pos.le] at steep'
  rw [map_smul, norm_smul, Real.norm_of_nonneg factor_pos.le] at grown
  exact ⟨le_of_mul_le_mul_left steep' factor_pos,
    grown.trans (mul_le_of_le_one_left (norm_nonneg _) factor_le)⟩

end Transformer.Grokking.Protocol.AdamConvergence
