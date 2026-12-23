module

public import Transformer.Grokking.Protocol.AdamConvergence.PartialStay
public import Transformer.Grokking.Protocol.AdamConvergence.PartialSlope

/-!
# A box around a compact region, and the length of a step of AdamW from it

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, for the update;
`review/flat_spectrum.md`, items WD13 and WD17, for the open box of the decay. A compact region
whose decayed coordinates are in the open box `decay · |x i| < 1` has a closed box around it, with
`decay · radius < 1`, that also holds every point within some `margin > 0` of the region
(`exists_box_around_region`). While the run has been in the region, its next step has length at most

`rate · √card · (decay · radius + size / ε)`,

where `size` bounds the coordinates of the field on the box (`dist_partialAdamPath_succ_le_of_abs_le`):
the first moment is an average of fields, so a direction is at most `size / ε`
(`abs_partialAdamDirection_le`). For a small rate the step is shorter than `margin` and ends in the
box. There the Lyapunov function changes by at most a constant times the distance
(`exists_partialPenalizedLoss_le_add`), because its gradient is continuous.

The bounds hold for every update, those of the warmup included, and do not depend on the start.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology

variable {ι : Type*} {decays : ι → Bool} {eps decay radius bound size : ℝ}

/-- **The first moment is at most the largest field so far.** -/
theorem abs_partialAdamRun_first_le {hyper : Hyper} (beta1_nonneg : 0 ≤ hyper.beta1)
    (beta1_le : hyper.beta1 ≤ 1) {field : (ι → ℝ) → ι → ℝ} {start : ι → ℝ} (coordinate : ι)
    {step : ℕ} (bounded : ∀ past < step,
      |field (partialAdamRun hyper decays field start past).params coordinate| ≤ size) :
    |(partialAdamRun hyper decays field start step).first coordinate| ≤
      (1 - hyper.beta1 ^ step) * size := by
  induction step with
  | zero => simp [partialAdamRun]
  | succ step previous =>
    have before := previous fun past earlier => bounded past (Nat.lt_succ_of_lt earlier)
    have last := bounded step (Nat.lt_succ_self step)
    have rest : 0 ≤ 1 - hyper.beta1 := sub_nonneg.2 beta1_le
    calc |(partialAdamRun hyper decays field start (step + 1)).first coordinate|
        = |hyper.beta1 * (partialAdamRun hyper decays field start step).first coordinate +
            (1 - hyper.beta1) *
              field (partialAdamRun hyper decays field start step).params coordinate| := rfl
      _ ≤ hyper.beta1 * ((1 - hyper.beta1 ^ step) * size) + (1 - hyper.beta1) * size := by
          refine (abs_add_le _ _).trans ?_
          rw [abs_mul, abs_mul, abs_of_nonneg beta1_nonneg, abs_of_nonneg rest]
          gcongr
      _ = (1 - hyper.beta1 ^ (step + 1)) * size := by ring

/-- **A direction of AdamW is at most `size / ε`** when the fields so far are at most `size`. -/
theorem abs_partialAdamDirection_le {hyper : Hyper} (regular : hyper.Regular)
    {field : (ι → ℝ) → ι → ℝ} {start : ι → ℝ} (coordinate : ι) {step : ℕ}
    (bounded : ∀ past ≤ step,
      |field (partialAdamRun hyper decays field start past).params coordinate| ≤ size) :
    |partialAdamDirection hyper decays field start (step + 1) coordinate| ≤ size / hyper.eps := by
  obtain ⟨-, beta1_nonneg, beta1_lt, -, -, eps_pos⟩ := regular
  have weight := one_sub_pow_pos beta1_nonneg beta1_lt (Nat.succ_pos step)
  have size_nonneg : 0 ≤ size := (abs_nonneg _).trans (bounded step le_rfl)
  have moment := abs_partialAdamRun_first_le (decays := decays) beta1_nonneg beta1_lt.le coordinate
    (step := step + 1) fun past before => bounded past (Nat.le_of_lt_succ before)
  have denominator : hyper.eps ≤
      √((partialAdamRun hyper decays field start (step + 1)).second coordinate) /
        √(1 - hyper.beta2 ^ (step + 1)) + hyper.eps :=
    le_add_of_nonneg_left (div_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
  rw [partialAdamDirection, abs_div, abs_div, abs_of_pos weight,
    abs_of_pos (eps_pos.trans_le denominator)]
  exact div_le_div₀ size_nonneg ((div_le_iff₀' weight).2 moment) eps_pos denominator

variable [Fintype ι]

/-- **The length of a step from the box**, whatever the warmup: at most
`rate · √card · (decay · radius + size / ε)` while the fields so far are at most `size`. -/
theorem dist_partialAdamPath_succ_le_of_abs_le {hyper : Hyper} (regular : hyper.Regular)
    (rate_nonneg : 0 ≤ hyper.rate) (decay_nonneg : 0 ≤ hyper.decay) (radius_nonneg : 0 ≤ radius)
    {field : (ι → ℝ) → ι → ℝ} {start : ι → ℝ} {step : ℕ}
    (member : partialAdamPath hyper decays field start step ∈
      coordinateBox (partialRadii decays radius bound)) (size_nonneg : 0 ≤ size)
    (bounded : ∀ past ≤ step, ∀ coordinate,
      |field (partialAdamRun hyper decays field start past).params coordinate| ≤ size) :
    dist (partialAdamPath hyper decays field start (step + 1))
        (partialAdamPath hyper decays field start step) ≤
      hyper.rate * (√(Fintype.card ι) * (hyper.decay * radius + size / hyper.eps)) := by
  have eps_pos := regular.2.2.2.2.2
  rw [dist_eq_norm, mul_left_comm]
  refine norm_le_sqrt_card_mul (by positivity) fun coordinate => ?_
  rw [PiLp.sub_apply, partialAdamPath_succ_apply, sub_sub_cancel_left, abs_neg, abs_mul,
    abs_of_nonneg (hyper.rateAt_nonneg rate_nonneg _)]
  refine mul_le_mul (hyper.rateAt_le rate_nonneg _) ((abs_add_le _ _).trans ?_) (abs_nonneg _)
    rate_nonneg
  rw [abs_mul, abs_of_nonneg (coordinateDecay_nonneg decay_nonneg decays coordinate)]
  exact add_le_add (coordinateDecay_mul_abs_le decay_nonneg (by positivity) member coordinate)
    (abs_partialAdamDirection_le regular coordinate fun past before =>
      bounded past before coordinate)

/-- **A closed box around a compact region**, with room for every point within `margin` of it. The
decayed coordinates of the region are in the open box of the decay, and those of the closed box
still are. -/
theorem exists_box_around_region (decay_pos : 0 < decay) {region : Set (EuclideanSpace ℝ ι)}
    (compact : IsCompact region)
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1) :
    ∃ radius bound margin : ℝ, 0 ≤ radius ∧ decay * radius < 1 ∧ 0 < margin ∧
      ∀ point ∈ region, ∀ nearby, dist nearby point ≤ margin →
        nearby ∈ coordinateBox (partialRadii decays radius bound) := by
  obtain ⟨extent, extent_le⟩ := compact.isBounded.exists_norm_le
  have covers : ∀ᶠ reach in 𝓝[<] (1 / decay), ∀ coordinate, decays coordinate →
      ∀ point ∈ region, |point coordinate| ≤ reach := eventually_all.2 fun coordinate => by
    by_cases decayed : decays coordinate
    · obtain ⟨least, least_gt, least_le⟩ := compact.exists_forall_le'
        (f := fun point : EuclideanSpace ℝ ι => -|point coordinate|) (a := -(1 / decay))
        (PiLp.continuous_apply 2 (fun _ => ℝ) coordinate).abs.neg.continuousOn
        fun point member => neg_lt_neg ((lt_div_iff₀' decay_pos).2 (inside point member coordinate
          decayed))
      filter_upwards [Ioo_mem_nhdsLT (neg_lt.1 least_gt)] with reach within _ point member
      linarith [least_le point member, within.1]
    · exact Eventually.of_forall fun _ holds => absurd holds decayed
  obtain ⟨reach, reach_le, reach_pos, reach_lt⟩ :=
    (covers.and (Ioo_mem_nhdsLT (one_div_pos.2 decay_pos))).exists
  refine ⟨(reach + 1 / decay) / 2, extent + (1 / decay - reach) / 2, (1 / decay - reach) / 2,
    by positivity, (lt_div_iff₀' decay_pos).1 (by linarith), by linarith,
    fun point member nearby near coordinate => ?_⟩
  have moved : |nearby coordinate| ≤ |point coordinate| + (1 / decay - reach) / 2 := by
    have apart := (PiLp.norm_apply_le (nearby - point) coordinate).trans
      ((dist_eq_norm _ _).symm.trans_le near)
    rw [PiLp.sub_apply, Real.norm_eq_abs] at apart
    linarith [abs_sub_abs_le_abs_sub (nearby coordinate) (point coordinate)]
  unfold partialRadii
  split_ifs with decayed
  · linarith [reach_le coordinate decayed point member]
  · have := (PiLp.norm_apply_le point coordinate).trans (extent_le point member)
    rw [Real.norm_eq_abs] at this
    linarith

/-- **The Lyapunov function changes by at most a constant times the distance** in the box. -/
theorem exists_partialPenalizedLoss_le_add {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (eps_nonneg : 0 ≤ eps) (decay_pos : 0 < decay)
    (radius_lt : decay * radius < 1) (decays : ι → Bool) (bound : ℝ) :
    ∃ steepness ≥ 0, ∀ first ∈ coordinateBox (partialRadii decays radius bound),
      ∀ second ∈ coordinateBox (partialRadii decays radius bound),
        partialPenalizedLoss loss eps decay decays second ≤
          partialPenalizedLoss loss eps decay decays first + steepness * dist second first := by
  have compact := isCompact_coordinateBox (partialRadii decays radius bound)
  have convex := convex_coordinateBox (partialRadii decays radius bound)
  obtain ⟨smoothness, lipschitz⟩ :=
    (contDiff_gradient_of_analytic analytic).contDiffOn.exists_lipschitzOnWith one_ne_zero
      convex compact
  obtain ⟨steepness, steepness_le⟩ := compact.exists_bound_of_continuousOn
    (lipschitzOnWith_partialPenalizedGradient eps_nonneg decay_pos.le radius_lt
      lipschitz).continuousOn
  refine ⟨max steepness 0, le_max_right _ _, fun first first_mem second second_mem => ?_⟩
  have change := Convex.norm_image_sub_le_of_norm_hasFDerivWithin_le (C := max steepness 0)
    (fun point member => (hasGradientAt_partialPenalizedLoss (eps := eps) decay_pos
      (analytic point).differentiableAt (decay_mul_abs_lt_of_mem decay_pos.le radius_lt
        member)).hasFDerivAt.hasFDerivWithinAt)
    (fun point member => by
      rw [LinearIsometryEquiv.norm_map]
      exact (steepness_le point member).trans (le_max_left _ _)) convex first_mem second_mem
  rw [dist_eq_norm]
  linarith [(le_abs_self _).trans ((Real.norm_eq_abs _).symm.trans_le change)]

/-! The witnesses: two coordinates of which the first is decayed, with the field `1`, the source's
AdamW and its first update from `0`; the closed ball of radius `1/2` around `0` with the decay `1`;
and the loss `‖x‖² / 2` in the box with the radii `1/2` and `3`. -/

example (step : ℕ) := abs_partialAdamRun_first_le (hyper := Hyper.source 1)
  (by norm_num [Hyper.source]) (by norm_num [Hyper.source]) (decays := fun index => index = 0)
  (field := fun _ _ => 1) (start := 0) (size := 1) (0 : Fin 2) (step := step) fun _ _ => by simp

example (step : ℕ) := abs_partialAdamDirection_le (Hyper.source_regular 1)
  (decays := fun index => index = 0) (field := fun _ _ => 1) (start := 0) (size := 1) (0 : Fin 2)
  (step := step) fun _ _ => by simp

example := dist_partialAdamPath_succ_le_of_abs_le (Hyper.source_regular 1) (radius := 1)
  (bound := 1) (size := 1) (decays := fun index : Fin 2 => index = 0) (field := fun _ _ => 1)
  (start := 0) (step := 0) (by norm_num [Hyper.source]) (by norm_num [Hyper.source]) zero_le_one
  (fun index => by fin_cases index <;> norm_num [partialRadii, partialAdamPath, partialAdamRun])
  zero_le_one fun _ _ _ => by simp

example := exists_box_around_region (decays := fun index : Fin 2 => index = 0) (decay := 1) one_pos
  (isCompact_closedBall (0 : EuclideanSpace ℝ (Fin 2)) (1 / 2)) fun point member index _ => by
    have := (PiLp.norm_apply_le point index).trans (mem_closedBall_zero_iff.1 member)
    rw [Real.norm_eq_abs] at this
    linarith

example := exists_partialPenalizedLoss_le_add (ι := Fin 2) (eps := 1) (decay := 1)
  (radius := 1 / 2) analyticAt_half_mul_norm_sq zero_le_one one_pos (by norm_num)
  (fun index => index = 0) 3

end Transformer.Grokking.Protocol.AdamConvergence
