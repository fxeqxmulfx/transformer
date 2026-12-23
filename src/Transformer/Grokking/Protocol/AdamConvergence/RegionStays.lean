module

public import Transformer.Grokking.Protocol.AdamConvergence.RegionBox
public import Transformer.Grokking.Protocol.AdamConvergence.RegionDefs
public import Transformer.Grokking.Protocol.AdamConvergence.RegionDescent
public import Transformer.Grokking.Protocol.AdamConvergence.RegionTrap

/-!
# A walled region keeps a run of AdamW with a small learning rate

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` and `finish_backward`, which
`experiments/capri_milli_v3` shares, for the update; `review/flat_spectrum.md`, items WD13 and WD17,
for the energy. Let the energy be at least `barrier` on the frontier of a compact region whose
decayed coordinates are in the open box of the decay. For every small rate, a run that starts in
the region with an energy of at most `level < barrier` is in the region after every update
(`partialAdamPath_mem_region`). The energy is needed only where a step meets the frontier
(`partialAdamPath_mem_of_crossings`).

The rates. Take a closed box around the region with room `margin`, and on it: a bound `size` of the
damped gradient, a bound `steepness` of the change of the energy per distance, and the constants
`decrease` and `perturbation` of an update. With `ratio = max β₁ √β₂` and

`length = √card · (decay · radius + size / ε)`,
`gain = (warmup + 2) · steepness · length + memoryWeight · (length / (1 - ratio))²`,

a step has length at most `rate · length`, and all that the energy can gain is at most
`rate · gain`. The rate is small when it is below the rate of `partialAdamPath_succ_descent`, below
`1`, and

* `rate · length ≤ margin`: a step from the region ends in the box;
* `rate · perturbation < decrease / rate · (1 - ratio)²`: the memory is absorbed;
* `rate · gain < barrier - level`: the gain does not reach the wall.

None of the conditions contains the start, so one bound of the rate serves every start.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

variable {ι : Type*} [Fintype ι]

/-- **A run is in the region while its steps meet the frontier only at high energies.** Take a
compact region inside the decay box. For every small rate, every run that starts inside the region
with energy at most `level < barrier` and every `step`: if the energy is at least `barrier` wherever
one of the first `step` updates meets the frontier, the run is in the region after `step`
updates. -/
theorem partialAdamPath_mem_of_crossings {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (decays : ι → Bool)
    {damping : EuclideanSpace ℝ ι → ι → ℝ}
    (damping_pos : ∀ point i, 0 < damping point i) (damping_le : ∀ point i, damping point i ≤ 1)
    (damping_decayed : ∀ point i, decays i → damping point i = 1)
    (damping_lipschitz : ∀ i, LocallyLipschitz fun point => damping point i)
    {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {region : Set (EuclideanSpace ℝ ι)} (compact : IsCompact region)
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1)
    {level barrier : ℝ} (gap : level < barrier) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start : ι → ℝ,
      WithLp.toLp 2 start ∈ region → energy loss decays eps decay (WithLp.toLp 2 start) ≤ level →
      let path := partialAdamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays
        (dampedField loss damping) start
      ∀ step, (∀ past < step, ∀ point ∈ frontier region,
        point ∈ segment ℝ (path past) (path (past + 1)) →
          barrier ≤ energy loss decays eps decay point) → path step ∈ region := by
  obtain ⟨radius, bound, margin, radius_nonneg, radius_lt, margin_pos, around⟩ :=
    exists_box_around_region decay_pos compact inside
  obtain ⟨size, size_nonneg, size_le⟩ := exists_abs_dampedField_le analytic damping_lipschitz
    (isCompact_coordinateBox (partialRadii decays radius bound))
  obtain ⟨steepness, steepness_nonneg, steep⟩ :=
    exists_partialPenalizedLoss_le_add analytic eps_pos.le decay_pos radius_lt decays bound
  obtain ⟨decrease, decrease_pos, perturbation, perturbation_nonneg, _, _, descentRate,
    descentRate_pos, descends⟩ := partialAdamPath_succ_descent analytic damping_pos damping_le
      damping_decayed damping_lipschitz warmup beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos
      decay_pos radius_lt bound
  obtain ⟨ratio_nonneg, ratio_lt⟩ := momentMemoryRatio_mem beta1_nonneg beta1_lt beta2_lt
  set ratio := momentMemoryRatio beta1 beta2
  have forget : 0 < 1 - ratio := by linarith
  have slack : 0 < decrease * (1 - ratio) ^ 2 := mul_pos decrease_pos (pow_pos forget 2)
  set length := √(Fintype.card ι) * (decay * radius + size / eps)
  have length_nonneg : 0 ≤ length := by positivity
  set weight := memoryWeight ratio decrease perturbation with weight_def
  have weight_nonneg : 0 ≤ weight := by
    rw [weight_def, memoryWeight]
    positivity
  set gain := (warmup + 2) * (steepness * length) + weight * (length / (1 - ratio)) ^ 2
  have gain_nonneg : 0 ≤ gain := by positivity
  have height : 0 < barrier - level := sub_pos.2 gap
  refine ⟨min (min descentRate (margin / (length + 1)))
    (min (min 1 (decrease * (1 - ratio) ^ 2 / (perturbation + 1)))
      ((barrier - level) / (gain + 1))), by positivity,
    fun rate rate_pos rate_lt start start_mem start_le => ?_⟩
  intro path step crossings
  simp only [lt_min_iff] at rate_lt
  obtain ⟨⟨rate_lt_descent, rate_lt_margin⟩, ⟨rate_lt_one, rate_lt_slack⟩, rate_lt_height⟩ :=
    rate_lt
  rw [lt_div_iff₀ (by positivity)] at rate_lt_margin rate_lt_slack rate_lt_height
  have regular : Hyper.Regular ⟨rate, warmup, beta1, beta2, eps, decay⟩ :=
    ⟨rate_pos.ne', beta1_nonneg, beta1_lt, beta2_nonneg, beta2_lt, eps_pos⟩
  have region_subset : region ⊆ coordinateBox (partialRadii decays radius bound) :=
    fun point member => around point member point (by rw [dist_self]; exact margin_pos.le)
  have absorbed : perturbation * rate < decrease / rate * (1 - ratio) ^ 2 := by
    rw [div_mul_eq_mul_div, lt_div_iff₀ rate_pos]
    nlinarith [mul_nonneg perturbation_nonneg rate_pos.le]
  have hidden : memoryWeight ratio (decrease / rate) (perturbation * rate) *
      (rate * length / (1 - ratio)) ^ 2 ≤ rate * weight * (length / (1 - ratio)) ^ 2 := by
    rw [mul_div_assoc, mul_pow, ← mul_assoc]
    exact mul_le_mul_of_nonneg_right
      (memoryWeight_mul_sq_le ratio_lt perturbation_nonneg rate_pos rate_lt_one.le) (sq_nonneg _)
  refine path_mem_of_crossings region_subset (convex_coordinateBox _) (path := path)
    (warmup := warmup) (steepness := steepness) (length := rate * length) ratio_nonneg ratio_lt
    (mul_nonneg perturbation_nonneg rate_pos.le) absorbed steepness_nonneg
    (mul_nonneg rate_pos.le length_nonneg) steep (fun step visited => ?_)
    (fun step late visited => (descends rate rate_pos rate_lt_descent start step late visited).1)
    ?_ start_mem start_le step crossings
  · have short : dist (path (step + 1)) (path step) ≤ rate * length :=
      dist_partialAdamPath_succ_le_of_abs_le regular rate_pos.le decay_pos.le radius_nonneg
        (region_subset (visited step le_rfl)) size_nonneg fun past before =>
          size_le _ (region_subset (visited past before))
    exact ⟨short, around _ (visited step le_rfl) _ (short.trans (by linarith))⟩
  · have total : (warmup + 2) * (steepness * (rate * length)) +
        rate * weight * (length / (1 - ratio)) ^ 2 = rate * gain := by ring
    linarith

/-- **A walled region keeps the run.** Let the energy be at least `barrier` on the frontier of a
compact region inside the decay box. Then for every small rate each run that starts inside the
region with energy at most `level < barrier` is in the region after every update. -/
theorem partialAdamPath_mem_region {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (decays : ι → Bool)
    {damping : EuclideanSpace ℝ ι → ι → ℝ}
    (damping_pos : ∀ point i, 0 < damping point i) (damping_le : ∀ point i, damping point i ≤ 1)
    (damping_decayed : ∀ point i, decays i → damping point i = 1)
    (damping_lipschitz : ∀ i, LocallyLipschitz fun point => damping point i)
    {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {region : Set (EuclideanSpace ℝ ι)} (compact : IsCompact region)
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1)
    {level barrier : ℝ} (gap : level < barrier)
    (wall : ∀ point ∈ frontier region, barrier ≤ energy loss decays eps decay point) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start : ι → ℝ,
      WithLp.toLp 2 start ∈ region → energy loss decays eps decay (WithLp.toLp 2 start) ≤ level →
      ∀ step, partialAdamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays
        (dampedField loss damping) start step ∈ region :=
  let ⟨rateBound, rateBound_pos, stays⟩ := partialAdamPath_mem_of_crossings analytic decays
    damping_pos damping_le damping_decayed damping_lipschitz warmup beta1_nonneg beta1_lt
      beta2_nonneg beta2_lt eps_pos decay_pos compact inside gap
  ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt start start_mem start_le step =>
    stays rate rate_pos rate_lt start start_mem start_le step fun _ _ point member _ =>
      wall point member⟩

/-! The witness: the loss `‖x‖² / 2` on two coordinates with `ε = 1`, of which the first has the
decay `1` and the second has the capped gradient. The region is the closed ball of radius `1/2`
around `0`; on its frontier the energy is at least the loss `1/8`, and the starts have an energy of
at most `1/16`. `partialAdamPath_mem_region` applies `partialAdamPath_mem_of_crossings`. -/

/-- Every coordinate of a point of the ball of radius `1/2` is in the open box of the decay `1`. -/
lemma one_mul_abs_lt_of_mem_closedBall_half {point : EuclideanSpace ℝ ι}
    (member : point ∈ Metric.closedBall 0 (1 / 2)) (coordinate : ι) :
    1 * |point coordinate| < 1 := by
  have := (PiLp.norm_apply_le point coordinate).trans (mem_closedBall_zero_iff.1 member)
  rw [Real.norm_eq_abs] at this
  linarith

/-- On the sphere of radius `1/2` the energy of the loss `‖x‖² / 2` is at least `1/8`. -/
lemma eighth_le_energy_of_mem_frontier (decays : ι → Bool) {point : EuclideanSpace ℝ ι}
    (member : point ∈ frontier (Metric.closedBall (0 : EuclideanSpace ℝ ι) (1 / 2))) :
    1 / 8 ≤ energy (fun point => 1 / 2 * ‖point‖ ^ 2) decays 1 1 point := by
  have sphere := frontier_closedBall (0 : EuclideanSpace ℝ ι) (r := 1 / 2) (by norm_num) ▸ member
  refine le_trans ?_ (loss_le_energy zero_le_one one_pos fun coordinate _ =>
    one_mul_abs_lt_of_mem_closedBall_half (Metric.sphere_subset_closedBall sphere) coordinate)
  rw [mem_sphere_zero_iff_norm.1 sphere]
  norm_num

example := partialAdamPath_mem_region (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (decay := 1) analyticAt_half_mul_norm_sq (fun index => index = 0)
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) 10 (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos (isCompact_closedBall 0 (1 / 2))
  (fun _ member index _ => one_mul_abs_lt_of_mem_closedBall_half member index) (level := 1 / 16)
  (barrier := 1 / 8) (by norm_num) fun _ member => eighth_le_energy_of_mem_frontier _ member

end Transformer.Grokking.Protocol.AdamConvergence
