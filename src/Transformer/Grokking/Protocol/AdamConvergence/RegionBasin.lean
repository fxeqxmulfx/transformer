module

public import Transformer.Grokking.Protocol.AdamConvergence.RegionConvergence
public import Transformer.Grokking.Protocol.AdamConvergence.RegionLaw

/-!
# A basin whose stationary points answer right brings the run to right answers

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, `finish_backward` and the
initialization, which `experiments/capri_milli_v3` shares; `review/flat_spectrum.md`, items WD13 and
WD17, for the energy and the limits of AdamW. Let `good` be an open set of weights, for example
those with which the network answers every question right. A run from a walled region converges in
it to a stationary point of the energy. So if every stationary point of the region with less energy
than the wall is in `good`, the limit is in `good`, and so is every state from some update on
(`partialAdamW_converges_to_good`). The start may be outside `good`: it may have wrong answers.

With the initialization of the program: if the region also reaches the fixed values of the undecayed
coordinates at an energy below `level`, this happens with positive probability, for every small
rate, on one open set of starts for all these rates (`exists_starts_run_to_good`).

What the condition is. It is about the energy and the answers as functions of the weights, for the
update on the full batch. A run that ends at wrong answers does not satisfy it: its rate is not
below the bound, or its start is not below the wall of such a region, or the region has a stationary
point with wrong answers. The energy and the answers of given weights can be computed, but that all
stationary points of a basin answer right is not something a finite list of weights shows. Nothing
here shows that a given network has such a basin, how probable it is, or how small the rate must be.

Only the stationary points below the wall count, because the part of the region below a lower level
is walled at that level (`le_of_mem_frontier_sublevel`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology

variable {ι : Type*} [Fintype ι]

/-- **A run from a basin whose stationary points are good ends at a good point.** Let the energy
be at least `barrier` on the frontier of a compact region inside the decay box, and let every point
of the region where the gradient of the energy is `0` and the energy is below `barrier` be in the
open set `good`. Then for every small rate each run that starts inside the region with energy at
most `level < barrier` stays in the region, converges to a point of `good`, and is in `good` from
some update on. -/
theorem partialAdamW_converges_to_good {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (decays : ι → Bool)
    {damping : EuclideanSpace ℝ ι → ι → ℝ}
    (damping_pos : ∀ point i, 0 < damping point i) (damping_le : ∀ point i, damping point i ≤ 1)
    (damping_decayed : ∀ point i, decays i → damping point i = 1)
    (damping_lipschitz : ∀ i, LocallyLipschitz fun point => damping point i)
    {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {region good : Set (EuclideanSpace ℝ ι)} (compact : IsCompact region)
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1)
    {level barrier : ℝ} (gap : level < barrier)
    (wall : ∀ point ∈ frontier region, barrier ≤ energy loss decays eps decay point)
    (good_open : IsOpen good) (stationary_good : ∀ point ∈ region,
      energy loss decays eps decay point < barrier →
        partialPenalizedGradient loss eps decay decays point = 0 → point ∈ good) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start : ι → ℝ,
      WithLp.toLp 2 start ∈ region → energy loss decays eps decay (WithLp.toLp 2 start) ≤ level →
      let path := partialAdamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays
        (dampedField loss damping) start
      (∀ step, path step ∈ region) ∧ ∃ limit ∈ good, Tendsto path atTop (𝓝 limit) ∧
        ∀ᶠ step in atTop, path step ∈ good := by
  have continuous : ∀ point ∈ region, ContinuousAt (energy loss decays eps decay) point :=
    fun point member => continuousAt_energy (analytic point).continuousAt eps decay_pos
      (inside point member)
  obtain ⟨middle, above, less⟩ := exists_between gap
  have part_compact : IsCompact (region ∩ {point | energy loss decays eps decay point ≤ middle}) :=
    compact.of_isClosed_subset (ContinuousOn.preimage_isClosed_of_isClosed (fun point member =>
      (continuous point member).continuousWithinAt) compact.isClosed isClosed_Iic)
        Set.inter_subset_left
  obtain ⟨rateBound, rateBound_pos, runs⟩ := partialAdamW_converges_in_region analytic decays
    damping_pos damping_le damping_decayed damping_lipschitz warmup beta1_nonneg beta1_lt
      beta2_nonneg beta2_lt eps_pos decay_pos part_compact
      (fun point member => inside point member.1) above fun _ =>
        le_of_mem_frontier_sublevel compact.isClosed continuous less wall
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt start start_mem start_le => ?_⟩
  obtain ⟨stays, limit, ⟨limit_mem, limit_le⟩, converges, critical⟩ :=
    runs rate rate_pos rate_lt start ⟨start_mem, start_le.trans above.le⟩ start_le
  have limit_good : WithLp.toLp 2 limit ∈ good := stationary_good _ limit_mem
    (lt_of_le_of_lt limit_le less)
    ((partialPenalizedGradient_eq_zero_iff eps_pos decay_pos (inside _ limit_mem)).2 critical)
  have path_converges := ((PiLp.continuous_toLp 2 _).tendsto limit).comp converges
  exact ⟨fun step => (stays step).1, _, limit_good, path_converges,
    path_converges.eventually (good_open.mem_nhds limit_good)⟩

/-- **From the initialization a run ends at a good point with positive probability**, when a basin
whose stationary points below the wall are good reaches the fixed values of the undecayed
coordinates at an energy below `level`. The set of starts is open and is the same for all rates
below the bound. -/
theorem exists_starts_run_to_good {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (decays : ι → Bool)
    {damping : EuclideanSpace ℝ ι → ι → ℝ}
    (damping_pos : ∀ point i, 0 < damping point i) (damping_le : ∀ point i, damping point i ≤ 1)
    (damping_decayed : ∀ point i, decays i → damping point i = 1)
    (damping_lipschitz : ∀ i, LocallyLipschitz fun point => damping point i)
    {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {region good : Set (EuclideanSpace ℝ ι)} (compact : IsCompact region)
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1)
    {level barrier : ℝ} (gap : level < barrier)
    (wall : ∀ point ∈ frontier region, barrier ≤ energy loss decays eps decay point)
    (good_open : IsOpen good) (stationary_good : ∀ point ∈ region,
      energy loss decays eps decay point < barrier →
        partialPenalizedGradient loss eps decay decays point = 0 → point ∈ good)
    {variance : ι → NNReal} (variance_pos : ∀ i, decays i → 0 < variance i) {fixed : ι → ℝ}
    {witness : EuclideanSpace ℝ ι} (interior_mem : witness ∈ interior region)
    (below : energy loss decays eps decay witness < level)
    (agrees : ∀ i, ¬ decays i → witness i = fixed i) :
    ∃ starts : Set (ι → ℝ), IsOpen starts ∧ 0 < initialLaw decays variance fixed starts ∧
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start ∈ starts,
        let path := partialAdamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays
          (dampedField loss damping) start
        ∃ limit ∈ good, Tendsto path atTop (𝓝 limit) ∧ ∀ᶠ step in atTop, path step ∈ good := by
  have near := interior_mem_nhds.2 (region_sublevel_mem_nhds (continuous_iff_continuousAt.2
    fun point => (analytic point).continuousAt) decay_pos inside interior_mem below)
  obtain ⟨rateBound, rateBound_pos, runs⟩ := partialAdamW_converges_to_good analytic decays
    damping_pos damping_le damping_decayed damping_lipschitz warmup beta1_nonneg beta1_lt
      beta2_nonneg beta2_lt eps_pos decay_pos compact inside gap wall good_open stationary_good
  exact ⟨_, isOpen_interior, initialLaw_pos_of_mem_nhds decays variance_pos agrees near, rateBound,
    rateBound_pos, fun rate rate_pos rate_lt start start_mem => (runs rate rate_pos rate_lt start
      (interior_subset start_mem).1 (interior_subset start_mem).2).2⟩

/-! The witness: the loss `‖x‖² / 2` on two coordinates with `ε = 1`, of which the first has the
decay `1` and the second has the capped gradient and starts at `1/4`. In the ball of radius `1/2`
the one stationary point is `0`, and `good` is the ball of radius `1/8`. The start `(0, 1/4)` has
the energy `1/32 < 1/16` and is not in `good`. -/

/-- The one stationary point of the energy of `‖x‖² / 2` in the box of the decay is `0`. -/
lemma eq_zero_of_partialPenalizedGradient_half {decays : ι → Bool} {point : EuclideanSpace ℝ ι}
    (inside : ∀ i, decays i → 1 * |point i| < 1) (stationary :
      partialPenalizedGradient (fun point => 1 / 2 * ‖point‖ ^ 2) 1 1 decays point = 0) :
    point = 0 := by
  ext coordinate
  have balance := (partialPenalizedGradient_eq_zero_iff one_pos one_pos inside).1 stationary
    coordinate
  simp only [Landscape.SaddleAvoidance.gradient_half_mul_norm_sq, id_eq] at balance
  split_ifs at balance
  · have size_pos : 0 < |point coordinate| + 1 := by positivity
    rw [one_mul, ← neg_div, eq_div_iff size_pos.ne'] at balance
    have product : point coordinate * (|point coordinate| + 2) = 0 := by linarith
    exact (mul_eq_zero.1 product).resolve_right (by positivity)
  · exact balance

example := partialAdamW_converges_to_good (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1) (decay := 1) analyticAt_half_mul_norm_sq (fun index => index = 0)
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) 10 (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos (isCompact_closedBall 0 (1 / 2))
  (fun _ member index _ => one_mul_abs_lt_of_mem_closedBall_half member index) (level := 1 / 16)
  (barrier := 1 / 8) (by norm_num) (fun _ member => eighth_le_energy_of_mem_frontier _ member)
  (Metric.isOpen_ball (x := 0) (ε := 1 / 8)) fun _ member _ stationary => by
    simp [eq_zero_of_partialPenalizedGradient_half (fun index _ =>
      one_mul_abs_lt_of_mem_closedBall_half member index) stationary]

example := exists_starts_run_to_good (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1) (decay := 1) analyticAt_half_mul_norm_sq (fun index => index = 0)
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) 10 (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos (isCompact_closedBall 0 (1 / 2))
  (fun _ member index _ => one_mul_abs_lt_of_mem_closedBall_half member index) (level := 1 / 16)
  (barrier := 1 / 8) (by norm_num) (fun _ member => eighth_le_energy_of_mem_frontier _ member)
  (Metric.isOpen_ball (x := 0) (ε := 1 / 8)) (fun _ member _ stationary => by
    simp [eq_zero_of_partialPenalizedGradient_half (fun index _ =>
      one_mul_abs_lt_of_mem_closedBall_half member index) stationary])
  (variance := fun _ => 1) (fun _ _ => one_pos) (fixed := ![0, 1 / 4])
  (witness := WithLp.toLp 2 ![0, 1 / 4])
  (mem_interior_iff_mem_nhds.2 (Metric.closedBall_mem_nhds_of_mem (by
    rw [mem_ball_zero_iff, EuclideanSpace.norm_eq]
    norm_num [Fin.sum_univ_two, Real.sqrt_sq_eq_abs, abs_of_pos])))
  (by
    norm_num [energy, EuclideanSpace.norm_eq, Fin.sum_univ_two, Real.sqrt_sq_eq_abs, abs_of_pos,
      Transformer.Grokking.FlatSpectrum.Training.adamPenalty])
  fun _ _ => rfl

end Transformer.Grokking.Protocol.AdamConvergence
