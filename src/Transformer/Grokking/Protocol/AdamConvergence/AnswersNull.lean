module

public import Mathlib.MeasureTheory.Measure.Hausdorff
public import Transformer.Landscape.SaddleAvoidance.Basic
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersRate
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSeparate

/-!
# The starts of AdamW that stay near a saddle form a null set

Source: arXiv:1710.07406 (Lee et al.), §4; `Landscape.SaddleAvoidance.Global`. Let the runs from
the starts of a set stay in the ball for ever and near a point `center` from the update `enter` on
(`stayingStarts`), where the penalized loss bends down at `center`.

* The parameters after a fixed late update form a compact set that each line of one direction meets
  at most once (`eq_of_steep`), so it is null (`measure_eq_zero_of_line_meets_once`).
* The start is a Lipschitz function of these parameters (`TameHyper.norm_iterate_sub_le`), and
  Lipschitz maps of `ℝᵈ` send null sets to null sets, so the set of starts is null
  (`volume_stayingStarts_eq_zero`).

The start of AdamW fixes the moments to zero, so its states fill a set of measure zero among all
states `(parameters, moments)`. A stable manifold in the space of states would say nothing about
the starts. The argument here is carried out in the space of parameters alone.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Metric MeasureTheory Transformer.Landscape.SaddleAvoidance

variable {ι : Type*} [Fintype ι] {hyper : Hyper} {field : (ι → ℝ) → ι → ℝ}
  {radius lipschitz bound fade : ℝ} {center : ι → ℝ} {near : Set (ι → ℝ)}
  {error precision : ℝ} {enter delay : ℕ}

/-- The starts whose run stays in the ball for ever and in `near` from the update `enter` on. -/
def stayingStarts (hyper : Hyper) (field : (ι → ℝ) → ι → ℝ) (radius : ℝ) (near : Set (ι → ℝ))
    (enter : ℕ) : Set (ι → ℝ) :=
  {start | (∀ step, adamIterate hyper field start step ∈ closedBall 0 radius) ∧
    ∀ step ≥ enter, adamIterate hyper field start step ∈ near}

lemma isCompact_stayingStarts (beta2_nonneg : 0 ≤ hyper.beta2) (beta2_lt : hyper.beta2 < 1)
    (eps_pos : 0 < hyper.eps) (continuous : Continuous field) (radius : ℝ) (closed : IsClosed near)
    (enter : ℕ) : IsCompact (stayingStarts hyper field radius near enter) := by
  have run := continuous_adamIterate beta2_nonneg beta2_lt eps_pos continuous
  refine (isCompact_closedBall (0 : ι → ℝ) radius).of_isClosed_subset ?_ fun start member =>
    member.1 0
  have split : stayingStarts hyper field radius near enter =
      (⋂ step, (fun start => adamIterate hyper field start step) ⁻¹' closedBall 0 radius) ∩
        ⋂ step ≥ enter, (fun start => adamIterate hyper field start step) ⁻¹' near := by
    ext start
    simp [stayingStarts]
  rw [split]
  exact (isClosed_iInter fun step => isClosed_closedBall.preimage (run step)).inter
    (isClosed_iInter fun step => isClosed_iInter fun _ => closed.preimage (run step))

/-- **A set of starts is null when their later parameters are**: the start is a Lipschitz function
of the parameters after any update. -/
theorem volume_eq_zero_of_image (tame : TameHyper hyper field radius lipschitz bound fade)
    {starts : Set (ι → ℝ)} (stays : ∀ start ∈ starts, ∀ step,
      adamIterate hyper field start step ∈ closedBall 0 radius) (step : ℕ)
    (null : volume ((fun start => adamIterate hyper field start step) '' starts) = 0) :
    volume starts = 0 := by
  have growth_nonneg : 0 ≤ growthFactor hyper lipschitz bound fade ^ step :=
    pow_nonneg (zero_le_one.trans tame.one_le_growth) _
  have back : ∀ first ∈ starts, ∀ second ∈ starts, ‖first - second‖ ≤
      growthFactor hyper lipschitz bound fade ^ step *
        ‖adamIterate hyper field first step - adamIterate hyper field second step‖ :=
    fun first member second member' =>
      tame.norm_iterate_sub_le (stays first member) (stays second member') step 0 (Nat.zero_le _)
  have injective : Set.InjOn (fun start => adamIterate hyper field start step) starts :=
    fun first member second member' same => by
      have := back first member second member'
      dsimp only at same
      rw [same, sub_self, norm_zero, mul_zero, norm_le_zero_iff, sub_eq_zero] at this
      exact this
  have lipschitzInverse : LipschitzOnWith ⟨_, growth_nonneg⟩
      (Function.invFunOn (fun start => adamIterate hyper field start step) starts)
      ((fun start => adamIterate hyper field start step) '' starts) := by
    refine LipschitzOnWith.of_dist_le_mul ?_
    rintro _ ⟨first, member, rfl⟩ _ ⟨second, member', rfl⟩
    rw [injective.leftInvOn_invFunOn member, injective.leftInvOn_invFunOn member', dist_eq_norm,
      dist_eq_norm]
    exact back first member second member'
  have image := lipschitzInverse.hausdorffMeasure_image_le (d := Fintype.card ι)
    (Nat.cast_nonneg _)
  rw [injective.leftInvOn_invFunOn.image_image, hausdorffMeasure_pi_real, null, mul_zero] at image
  exact le_antisymm image zero_le

/-- **The starts whose runs stay near a saddle form a null set** (arXiv:1710.07406, §4). -/
theorem volume_stayingStarts_eq_zero
    (tame : TameHyper hyper field radius lipschitz bound fade) (rate_pos : 0 < hyper.rate)
    (continuous : Continuous field) (closed : IsClosed near)
    (runs : ∀ first ∈ stayingStarts hyper field radius near enter,
      ∀ second ∈ stayingStarts hyper field radius near enter, ∀ step ≥ enter + delay,
        NearRuns hyper field radius lipschitz bound fade first second center near error precision
          enter delay step)
    {P : EuclideanSpace ℝ ι →ₗ[ℝ] EuclideanSpace ℝ ι} {floor gap : ℝ} {steepest : EuclideanSpace ℝ ι}
    (floor_nonneg : 0 ≤ floor) (gap_pos : 0 < gap) (fixed : P steepest = steepest)
    (nonzero : steepest ≠ 0)
    (splits : IsExpandingSplitting ((1 + hyper.rate * floor)⁻¹ • (LinearMap.id + hyper.rate •
      stretchMap (fderiv ℝ field center) hyper.decay (pointScale hyper field center))) P
      (splitRatio hyper.rate floor gap))
    (small : √(Fintype.card ι) * ((bound + hyper.eps) / hyper.eps) *
      (linearConstant hyper lipschitz bound fade * precision) ≤ gap / 4) :
    volume (stayingStarts hyper field radius near enter) = 0 := by
  set base := enter + delay + hyper.warmup + 1
  have run := continuous_adamIterate tame.beta2_nonneg tame.beta2_lt tame.eps_pos continuous base
  have compact := (isCompact_stayingStarts tame.beta2_nonneg tame.beta2_lt tame.eps_pos continuous
    radius closed enter).image run
  refine volume_eq_zero_of_image tame (fun start member => member.1) base ?_
  set direction : ι → ℝ := fun index => (pointScale hyper field center index)⁻¹ * steepest index
  have scaled : scaleMap (pointScale hyper field center) direction = steepest := by
    ext index
    rw [scaleMap_apply, mul_inv_cancel_left₀ (pointScale_pos tame.eps_pos center index).ne']
  refine measure_eq_zero_of_line_meets_once volume compact.isClosed.measurableSet
    compact.isBounded (e := direction) ?_
  rintro _ ⟨first, member, rfl⟩ time ⟨second, member', shifted⟩
  dsimp only at shifted
  have gap_eq : scaledGap hyper field center second first base = time • steepest := by
    rw [scaledGap, shifted, add_sub_cancel_left, map_smul, scaled]
  have equal := eq_of_steep (first := second) (second := first) (base := base)
    (fun step late => runs second member' first member step (by omega)) (by omega) rate_pos
    floor_nonneg gap_pos splits small (by
      rw [gap_eq, map_smul, fixed, sub_self, norm_zero]
      exact norm_nonneg _)
  rw [scaledGap, equal, sub_self, map_zero] at gap_eq
  exact (smul_eq_zero.1 gap_eq.symm).resolve_right nonzero

end Transformer.Grokking.Protocol.AdamConvergence
