module

public import Transformer.Grokking.Protocol.AdamConvergence.RegionConvergence
public import Transformer.Grokking.Protocol.AdamConvergence.RegionLaw
public import Mathlib.Topology.MetricSpace.Thickening

/-!
# An isolated compact set of minima has a walled region around it

Source: `review/flat_spectrum.md`, items WD13 and WD17, for the energy `loss + ε Σ h`. The condition
of `partialAdamW_converges_in_region` is a region with a wall. Such a region exists around every
compact set `floor` of points of one energy `value`, in the open box of the decay, when every other
point near the set has more energy (`exists_walled_region`). One strict local minimum is the case of
one point. A set is needed when the energy does not change along a curve of weights.

The region is `{x | dist x floor ≤ margin}` for a small `margin`. It is compact, and it lies in any
given neighbourhood of `floor`. Its frontier is compact and has no point of `floor`, so the energy
there has a least value above `value`.

So if a property holds near an isolated set of minima, it is kept (`exists_open_starts_run_mem`): a
run that starts close enough has the property after every update and in its limit, for every small
rate.

The hypothesis `isolated` can be proved at one point by a positive definite second derivative of the
energy, which is not done here. Whether the energy of a given network has such a minimum with right
answers is not said here either.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Metric

variable {ι : Type*} [Fintype ι]

/-- **A walled region around an isolated compact set of minima**, in any neighbourhood of it. -/
theorem exists_walled_region {loss : EuclideanSpace ℝ ι → ℝ} (continuous : Continuous loss)
    {decays : ι → Bool} {eps decay value : ℝ} (decay_pos : 0 < decay)
    {floor good : Set (EuclideanSpace ℝ ι)} (compact : IsCompact floor)
    (inside : ∀ point ∈ floor, ∀ i, decays i → decay * |point i| < 1)
    (isolated : ∀ᶠ point in 𝓝ˢ floor, point ∉ floor → value < energy loss decays eps decay point)
    (good_near : good ∈ 𝓝ˢ floor) :
    ∃ region : Set (EuclideanSpace ℝ ι), IsCompact region ∧ floor ⊆ interior region ∧
      region ⊆ good ∧ (∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1) ∧
      ∃ level barrier : ℝ, value < level ∧ level < barrier ∧
        ∀ point ∈ frontier region, barrier ≤ energy loss decays eps decay point := by
  have box_open : IsOpen {point : EuclideanSpace ℝ ι | ∀ i, decays i → decay * |point i| < 1} := by
    simp only [Set.ofPred_forall]
    exact isOpen_iInter_of_finite fun coordinate => isOpen_iInter_of_finite fun _ =>
      isOpen_lt (continuous_const.mul (PiLp.continuous_apply 2 (fun _ => ℝ) coordinate).abs)
        continuous_const
  obtain ⟨around, around_open, floor_subset, around_subset⟩ := mem_nhdsSet_iff_exists.1
    (inter_mem (inter_mem good_near isolated) (box_open.mem_nhdsSet.2 inside))
  obtain ⟨margin, margin_pos, close⟩ :=
    compact.exists_cthickening_subset_open around_open floor_subset
  have within : cthickening margin floor ⊆ around := close
  have floor_interior : floor ⊆ interior (cthickening margin floor) :=
    (self_subset_thickening margin_pos floor).trans
      (interior_maximal (thickening_subset_cthickening margin floor) isOpen_thickening)
  have region_inside : ∀ point ∈ cthickening margin floor, ∀ i, decays i →
      decay * |point i| < 1 := fun point member => (around_subset (within member)).2
  have frontier_subset : frontier (cthickening margin floor) ⊆ cthickening margin floor :=
    isClosed_cthickening.frontier_subset
  obtain ⟨barrier, above, wall⟩ := (compact.cthickening.of_isClosed_subset isClosed_frontier
    frontier_subset).exists_forall_le' (f := energy loss decays eps decay) (a := value)
    (fun point member => (continuousAt_energy continuous.continuousAt eps decay_pos
      (region_inside point (frontier_subset member))).continuousWithinAt)
    fun point member => (around_subset (within (frontier_subset member))).1.2 fun on_floor =>
      member.2 (floor_interior on_floor)
  exact ⟨cthickening margin floor, compact.cthickening, floor_interior,
    fun point member => (around_subset (within member)).1.1, region_inside, (value + barrier) / 2,
    barrier, by linarith, by linarith, wall⟩

/-- **Near an isolated compact set of minima a run keeps what holds near the set.** Let `floor` be a
compact set of points of energy `value` in the decay box, let every other point near it have more
energy, and let `good` be a neighbourhood of `floor`. Then there is an open set of starts around
`floor` such that for every small rate a run from any of them is in `good` after every update and
converges to a point of `good`. -/
theorem exists_open_starts_run_mem {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (decays : ι → Bool)
    {damping : EuclideanSpace ℝ ι → ι → ℝ}
    (damping_pos : ∀ point i, 0 < damping point i) (damping_le : ∀ point i, damping point i ≤ 1)
    (damping_decayed : ∀ point i, decays i → damping point i = 1)
    (damping_lipschitz : ∀ i, LocallyLipschitz fun point => damping point i)
    {beta1 beta2 eps decay value : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {floor good : Set (EuclideanSpace ℝ ι)} (compact : IsCompact floor)
    (inside : ∀ point ∈ floor, ∀ i, decays i → decay * |point i| < 1)
    (level_floor : ∀ point ∈ floor, energy loss decays eps decay point = value)
    (isolated : ∀ᶠ point in 𝓝ˢ floor, point ∉ floor → value < energy loss decays eps decay point)
    (good_near : good ∈ 𝓝ˢ floor) :
    ∃ starts : Set (ι → ℝ), IsOpen starts ∧ (∀ point ∈ floor, WithLp.ofLp point ∈ starts) ∧
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start ∈ starts,
        let path := partialAdamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays
          (dampedField loss damping) start
        (∀ step, path step ∈ good) ∧ ∃ limit ∈ good, Tendsto path atTop (𝓝 limit) := by
  have continuous : Continuous loss :=
    continuous_iff_continuousAt.2 fun point => (analytic point).continuousAt
  obtain ⟨region, region_compact, floor_interior, region_subset, region_inside, level, barrier,
    above, gap, wall⟩ := exists_walled_region continuous decay_pos compact inside isolated good_near
  obtain ⟨rateBound, rateBound_pos, runs⟩ := partialAdamW_converges_in_region analytic decays
    damping_pos damping_le damping_decayed damping_lipschitz warmup beta1_nonneg beta1_lt
      beta2_nonneg beta2_lt eps_pos decay_pos region_compact region_inside gap wall
  refine ⟨_, isOpen_interior, fun point member => mem_interior_iff_mem_nhds.2
    (region_sublevel_mem_nhds continuous decay_pos region_inside (floor_interior member)
      ((level_floor point member).trans_lt above)), rateBound, rateBound_pos,
    fun rate rate_pos rate_lt start start_mem => ?_⟩
  obtain ⟨start_region, start_le⟩ := interior_subset start_mem
  obtain ⟨stays, limit, limit_mem, converges, -⟩ :=
    runs rate rate_pos rate_lt start start_region start_le
  exact ⟨fun step => region_subset (stays step), _, region_subset limit_mem,
    ((PiLp.continuous_toLp 2 _).tendsto limit).comp converges⟩

/-! The witness: the loss `‖x‖² / 2` on two coordinates with `ε = 1` and the first one decayed by
`1`. Its energy is `0` at `0` and at least the loss near it, so the set `{0}` is isolated. -/

/-- The point `0` is an isolated minimum of the energy of the loss `‖x‖² / 2`. -/
lemma eventually_energy_half_mul_norm_sq_pos (decays : ι → Bool) :
    ∀ᶠ point in 𝓝ˢ {(0 : EuclideanSpace ℝ ι)}, point ∉ ({0} : Set (EuclideanSpace ℝ ι)) →
      0 < energy (fun point => 1 / 2 * ‖point‖ ^ 2) decays 1 1 point := by
  rw [nhdsSet_singleton]
  filter_upwards [closedBall_mem_nhds (0 : EuclideanSpace ℝ ι) (show (0 : ℝ) < 1 / 2 by norm_num)]
    with point member nonzero
  have positive : 0 < ‖point‖ := norm_pos_iff.2 nonzero
  exact lt_of_lt_of_le (by positivity) (loss_le_energy zero_le_one one_pos fun coordinate _ =>
    one_mul_abs_lt_of_mem_closedBall_half member coordinate)

example := exists_walled_region (ι := Fin 2) (loss := fun point => 1 / 2 * ‖point‖ ^ 2)
  (by fun_prop) (decays := fun index => index = 0) (eps := 1) (value := 0) one_pos
  isCompact_singleton (by simp) (eventually_energy_half_mul_norm_sq_pos _)
  (good := ball 0 1) (by simpa using ball_mem_nhds (0 : EuclideanSpace ℝ (Fin 2)) one_pos)

example := exists_open_starts_run_mem (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (decay := 1) (value := 0) analyticAt_half_mul_norm_sq (fun index => index = 0)
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) 10 (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos isCompact_singleton (by simp)
  (by simp [energy, Transformer.Grokking.FlatSpectrum.Training.adamPenalty])
  (eventually_energy_half_mul_norm_sq_pos _)
  (good := ball 0 1) (by simpa using ball_mem_nhds (0 : EuclideanSpace ℝ (Fin 2)) one_pos)

end Transformer.Grokking.Protocol.AdamConvergence
