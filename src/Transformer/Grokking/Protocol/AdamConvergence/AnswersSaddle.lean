module

public import Transformer.Landscape.SaddleAvoidance.Global
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersNull

/-!
# Almost no run of AdamW converges to a point where the penalized loss bends down

Source: arXiv:1710.07406 (Lee et al., *First-order methods almost always avoid strict saddle
points*), §4, for AdamW with both moments, bias correction, warmup, `ε > 0` and decoupled decay
(openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`); `review/flat_spectrum.md`, items
WD17 and WD20.

Let the constants be tame and the errors of the linear part small against the height by which the
second-order form of `loss + ε Σ h` bends down at `center`. Then some neighbourhood of `center` has:
the starts whose runs stay in it from some update on form a null set
(`exists_radius_volume_eq_zero`). Countably many of these neighbourhoods cover all points of this
kind, so the starts whose runs converge to one of them form a null set
(`ae_curvature_ge_of_small`). The conditions on the rate do not depend on the point.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Metric Filter MeasureTheory Topology Transformer.Landscape.SaddleAvoidance

variable {ι : Type*} [Fintype ι] {hyper : Hyper} {field : (ι → ℝ) → ι → ℝ}
  {radius lipschitz bound fade error precision margin : ℝ} {delay : ℕ}

/-- The height by which `M` rises where the second-order form is below `-margin |d|²`: the margin
divided by the largest squared scale. -/
noncomputable def bendHeight (hyper : Hyper) (bound margin : ℝ) : ℝ :=
  margin * (hyper.eps / (bound + hyper.eps) ^ 2)

/-- Constants for which the comparison of two runs near a saddle works, for all saddles in the ball
with the margin `margin` together. -/
structure SmallErrors (hyper : Hyper) (field : (ι → ℝ) → ι → ℝ)
    (radius lipschitz bound fade error precision margin : ℝ) (delay : ℕ) : Prop where
  tame : TameHyper hyper field radius lipschitz bound fade
  rate_pos : 0 < hyper.rate
  slope_le : ∀ point ∈ closedBall (0 : ι → ℝ) radius, ‖fderiv ℝ field point‖ ≤ lipschitz
  error_pos : 0 < error
  precision_nonneg : 0 ≤ precision
  small1 : (error + lipschitz * (hyper.rate * driftConstant hyper lipschitz bound fade *
    (1 / (1 - fade))) + 2 * lipschitz * fade ^ delay) / (1 - fade) ≤ precision
  small2 : (error + 2 * bound * fade ^ delay) / (1 - fade) ≤ precision
  small3 : (2 * error ^ 2 + 8 * bound ^ 2 * fade ^ delay) / (1 - fade) ≤ precision ^ 2
  short : hyper.rate * (√(Fintype.card ι) * (hyper.decay + lipschitz / hyper.eps)) ≤ 1
  margin_pos : 0 < margin
  small : √(Fintype.card ι) * ((bound + hyper.eps) / hyper.eps) *
    (linearConstant hyper lipschitz bound fade * precision) ≤
      bendHeight hyper bound margin / (Fintype.card ι + 1) / 4

/-- **Where the second-order form is below `-margin |d|²`, `M` rises above `bendHeight`.** -/
theorem bendHeight_mul_lt {center direction : ι → ℝ} (eps_pos : 0 < hyper.eps)
    (margin_pos : 0 < margin) (bound_nonneg : 0 ≤ bound) (slope_le : ‖field center‖ ≤ bound)
    (bends : penalizedCurvature field hyper.eps hyper.decay center direction <
      -margin * ∑ index, direction index ^ 2) :
    bendHeight hyper bound margin * ‖scaleMap (pointScale hyper field center) direction‖ ^ 2 <
      inner ℝ (stretchMap (fderiv ℝ field center) hyper.decay (pointScale hyper field center)
        (scaleMap (pointScale hyper field center) direction))
        (scaleMap (pointScale hyper field center) direction) := by
  have form := inner_stretchMap_self (field := field) (center := center) (decay := hyper.decay)
    eps_pos direction
  refine lt_of_le_of_lt ?_ (form ▸ (by linarith : margin * ∑ index, direction index ^ 2 <
    -penalizedCurvature field hyper.eps hyper.decay center direction))
  rw [EuclideanSpace.norm_sq_eq, Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_le_sum fun index _ => ?_
  have scale : pointScale hyper field center index ^ 2 ≤ (bound + hyper.eps) ^ 2 / hyper.eps := by
    have here := (norm_le_pi_norm (field center) index).trans slope_le
    rw [Real.norm_eq_abs] at here
    rw [pointScale, slopeScale_sq eps_pos]
    gcongr
  have cancel : hyper.eps / (bound + hyper.eps) ^ 2 * ((bound + hyper.eps) ^ 2 / hyper.eps) = 1 := by
    have : bound + hyper.eps ≠ 0 := by positivity
    field_simp
  rw [scaleMap_apply, Real.norm_eq_abs, sq_abs, mul_pow, bendHeight]
  calc margin * (hyper.eps / (bound + hyper.eps) ^ 2) *
        (pointScale hyper field center index ^ 2 * direction index ^ 2)
      ≤ margin * (hyper.eps / (bound + hyper.eps) ^ 2) *
        ((bound + hyper.eps) ^ 2 / hyper.eps * direction index ^ 2) := by gcongr
    _ = margin * (hyper.eps / (bound + hyper.eps) ^ 2 * ((bound + hyper.eps) ^ 2 / hyper.eps)) *
        direction index ^ 2 := by ring
    _ = margin * direction index ^ 2 := by rw [cancel, mul_one]

/-- **A point where the form bends down has a neighbourhood in which almost no run stays**
(arXiv:1710.07406, §4). -/
theorem exists_radius_volume_eq_zero (smooth : ContDiff ℝ 1 field)
    (errors : SmallErrors hyper field radius lipschitz bound fade error precision margin delay)
    {center direction : ι → ℝ} (inside : center ∈ closedBall (0 : ι → ℝ) radius)
    (symmetric : ∀ first second : ι → ℝ, ∑ i, fderiv ℝ field center first i * second i =
      ∑ i, first i * fderiv ℝ field center second i)
    (bends : penalizedCurvature field hyper.eps hyper.decay center direction <
      -margin * ∑ index, direction index ^ 2) :
    ∃ size > 0, ∀ enter,
      volume (stayingStarts hyper field radius (closedBall center size) enter) = 0 := by
  have tame := errors.tame
  have eps_pos := tame.eps_pos
  have bound_nonneg := tame.bound_nonneg
  have height_pos : 0 < bendHeight hyper bound margin := by
    have := errors.margin_pos
    unfold bendHeight
    positivity
  obtain ⟨P, steepest, floor, floor_nonneg, fixed, nonzero, splits⟩ := exists_gap_splitting
    (stretchMap_isSymmetric (decay := hyper.decay) (scale := pointScale hyper field center) symmetric)
    height_pos (bendHeight_mul_lt eps_pos errors.margin_pos bound_nonneg
      (tame.field_le center inside) bends)
  have split := splits hyper.rate errors.rate_pos fun vector => by
    have operator := norm_stretchMap_le eps_pos tame.decay_nonneg
      (fun index => sqrt_le_slopeScale eps_pos (field center index)) (errors.slope_le center inside)
      vector
    refine (mul_le_mul_of_nonneg_left operator tame.rate_nonneg).trans ?_
    rw [← mul_assoc]
    exact mul_le_of_le_one_left (norm_nonneg _) errors.short
  rw [finrank_euclideanSpace] at split
  obtain ⟨size1, size1_pos, approx⟩ := exists_closedBall_sub_fderiv_le smooth center errors.error_pos
  obtain ⟨size2, size2_pos, close⟩ := Metric.continuous_iff.1 smooth.continuous center error
    errors.error_pos
  refine ⟨min size1 (size2 / 2), lt_min size1_pos (half_pos size2_pos), fun enter => ?_⟩
  exact volume_stayingStarts_eq_zero (delay := delay) (precision := precision) (error := error) tame
    errors.rate_pos smooth.continuous isClosed_closedBall
    (fun first member second member' step late =>
      { tame := tame, stays := member.1, stays' := member'.1, inside := inside
        error_nonneg := errors.error_pos.le
        approx := fun point here other there => approx point
          (closedBall_subset_closedBall (min_le_left _ _) here) other
          (closedBall_subset_closedBall (min_le_left _ _) there)
        close := fun point here => by
          rw [← dist_eq_norm]
          exact (close point (lt_of_le_of_lt (mem_closedBall.1 here)
            ((min_le_right _ _).trans_lt (half_lt_self size2_pos)))).le
        slope_le := errors.slope_le center inside
        entered := member.2, entered' := member'.2, late := late
        precision_nonneg := errors.precision_nonneg
        small1 := errors.small1, small2 := errors.small2, small3 := errors.small3 })
    floor_nonneg (div_pos height_pos (by positivity)) fixed nonzero split errors.small

/-- **Almost no run converges to a point where the form bends down by the margin**
(arXiv:1710.07406, §4): the runs that stay in the ball are considered. -/
theorem ae_curvature_ge_of_small (smooth : ContDiff ℝ 1 field)
    (symmetric : ∀ center first second : ι → ℝ, ∑ i, fderiv ℝ field center first i * second i =
      ∑ i, first i * fderiv ℝ field center second i)
    (errors : SmallErrors hyper field radius lipschitz bound fade error precision margin delay) :
    ∀ᵐ start : ι → ℝ, (∀ step, adamIterate hyper field start step ∈ closedBall 0 radius) →
      ∀ limit, Tendsto (adamIterate hyper field start) atTop (𝓝 limit) → ∀ direction,
        -margin * ∑ index, direction index ^ 2 ≤
          penalizedCurvature field hyper.eps hyper.decay limit direction := by
  set bad := {center : ι → ℝ | center ∈ closedBall (0 : ι → ℝ) radius ∧ ∃ direction,
    penalizedCurvature field hyper.eps hyper.decay center direction <
      -margin * ∑ index, direction index ^ 2}
  have local_null (center : bad) : ∃ size > 0, ∀ enter,
      volume (stayingStarts hyper field radius (closedBall (center : ι → ℝ) size) enter) = 0 := by
    obtain ⟨inside, direction, bends⟩ := center.2
    exact exists_radius_volume_eq_zero smooth errors inside (symmetric center) bends
  choose size size_pos null using local_null
  obtain ⟨chosen, countable, cover⟩ := TopologicalSpace.isOpen_iUnion_countable
    (fun center : bad => ball (center : ι → ℝ) (size center)) fun _ => isOpen_ball
  have union_null : volume (⋃ center ∈ chosen, ⋃ enter,
      stayingStarts hyper field radius (closedBall (center : ι → ℝ) (size center)) enter) = 0 := by
    rw [measure_biUnion_null_iff countable]
    exact fun center _ => measure_iUnion_null fun enter => null center enter
  filter_upwards [measure_eq_zero_iff_ae_notMem.1 union_null] with start outside stays limit
    converges direction
  by_contra! bends
  have inside : limit ∈ closedBall (0 : ι → ℝ) radius :=
    isClosed_closedBall.mem_of_tendsto converges (Eventually.of_forall stays)
  have covered : limit ∈ ⋃ center ∈ chosen, ball (center : ι → ℝ) (size center) := by
    rw [cover]
    exact Set.mem_iUnion.2 ⟨⟨limit, inside, direction, bends⟩, mem_ball_self (size_pos _)⟩
  obtain ⟨center, member, here⟩ := Set.mem_iUnion₂.1 covered
  obtain ⟨enter, stay⟩ := eventually_atTop.1 (converges.eventually (isOpen_ball.mem_nhds here))
  exact outside (Set.mem_iUnion₂.2 ⟨center, member, Set.mem_iUnion.2 ⟨enter, stays,
    fun step late => ball_subset_closedBall (stay step late)⟩⟩)

end Transformer.Grokking.Protocol.AdamConvergence
