module

public import Transformer.Grokking.Protocol.AdamConvergence.RegionConvergence
public import Transformer.Grokking.Protocol.AdamConvergence.RegionLaw

/-!
# Right answers from the first update to the limit, with positive probability

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, `finish_backward` and the
initialization, which `experiments/capri_milli_v3` shares; `review/flat_spectrum.md`, items WD13 and
WD17, for the energy. Let `good` be a set of weights, for example those with which the network
answers every question right. If `good` contains a walled region, and the region reaches the values
of the initialization on the undecayed coordinates at an energy below the level of the wall, then
there is an open set of starts, of positive probability under the initialization, such that for
every small rate a run from any of them has weights in `good` after every update and converges to a
point of `good` (`exists_starts_run_mem`). The set of starts is the same for all
these rates. For one rate this gives `initialLaw_run_mem_pos`.

What the condition is. It excludes the runs that end at wrong answers, because their weights are not
in `good` at the end. But it asks much: the start itself is in `good`. So it says when training
keeps right answers and converges at them, not that a start with wrong answers comes to right ones;
for that see `partialAdamW_converges_to_good`, where only the stationary points of the region answer
right. The energy and the answers of given weights can be computed. That some weights of the network
satisfy the condition is not shown here, and the probability is only shown to be positive.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology MeasureTheory

variable {ι : Type*} [Fintype ι]

/-- **An open set of starts of positive probability from which every run with a small rate stays in
`good` and converges in it**, when `good` contains a walled region that reaches the values of the
initialization below the level of the wall. The starts do not depend on
the rate. -/
theorem exists_starts_run_mem {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (decays : ι → Bool)
    {damping : EuclideanSpace ℝ ι → ι → ℝ}
    (damping_pos : ∀ point i, 0 < damping point i) (damping_le : ∀ point i, damping point i ≤ 1)
    (damping_decayed : ∀ point i, decays i → damping point i = 1)
    (damping_lipschitz : ∀ i, LocallyLipschitz fun point => damping point i)
    {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {region good : Set (EuclideanSpace ℝ ι)} (compact : IsCompact region)
    (region_subset : region ⊆ good)
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1)
    {level barrier : ℝ} (gap : level < barrier)
    (wall : ∀ point ∈ frontier region, barrier ≤ energy loss decays eps decay point)
    {variance : ι → NNReal} (variance_pos : ∀ i, decays i → 0 < variance i) {fixed : ι → ℝ}
    {witness : EuclideanSpace ℝ ι} (interior_mem : witness ∈ interior region)
    (below : energy loss decays eps decay witness < level)
    (agrees : ∀ i, ¬ decays i → witness i = fixed i) :
    let slope : (ι → ℝ) → ι → ℝ := fun point i => gradient loss (WithLp.toLp 2 point) i
    let field : (ι → ℝ) → ι → ℝ := fun point i =>
      damping (WithLp.toLp 2 point) i * slope point i
    ∃ starts : Set (ι → ℝ), IsOpen starts ∧ WithLp.ofLp witness ∈ starts ∧
      0 < initialLaw decays variance fixed starts ∧
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start ∈ starts,
        let run := partialAdamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays field start
        (∀ step, WithLp.toLp 2 (run step).params ∈ good) ∧
        ∃ limit : ι → ℝ, WithLp.toLp 2 limit ∈ good ∧
          Tendsto (fun step => (run step).params) atTop (𝓝 limit) ∧
          ∀ i, if decays i then decay * limit i = -(slope limit i / (|slope limit i| + eps))
            else slope limit i = 0 := by
  intro slope field
  have near := interior_mem_nhds.2 (region_sublevel_mem_nhds (continuous_iff_continuousAt.2
    fun point => (analytic point).continuousAt) decay_pos inside interior_mem below)
  obtain ⟨rateBound, rateBound_pos, runs⟩ := partialAdamW_converges_in_region analytic decays
    damping_pos damping_le damping_decayed damping_lipschitz warmup beta1_nonneg beta1_lt
      beta2_nonneg beta2_lt eps_pos decay_pos compact inside gap wall
  refine ⟨_, isOpen_interior, mem_of_mem_nhds near,
    initialLaw_pos_of_mem_nhds decays variance_pos agrees near, rateBound, rateBound_pos,
    fun rate rate_pos rate_lt start start_mem => ?_⟩
  obtain ⟨start_region, start_le⟩ := interior_subset start_mem
  obtain ⟨stays, limit, limit_mem, converges, critical⟩ :=
    runs rate rate_pos rate_lt start start_region start_le
  exact ⟨fun step => region_subset (stays step), limit, region_subset limit_mem, converges,
    critical⟩

/-- **For every small rate a run from the initialization stays in `good` and converges in it with
positive probability**, when `good` contains a walled region that reaches the values of the
initialization below the level of the wall. -/
theorem initialLaw_run_mem_pos {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (decays : ι → Bool)
    {damping : EuclideanSpace ℝ ι → ι → ℝ}
    (damping_pos : ∀ point i, 0 < damping point i) (damping_le : ∀ point i, damping point i ≤ 1)
    (damping_decayed : ∀ point i, decays i → damping point i = 1)
    (damping_lipschitz : ∀ i, LocallyLipschitz fun point => damping point i)
    {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {region good : Set (EuclideanSpace ℝ ι)} (compact : IsCompact region)
    (region_subset : region ⊆ good)
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1)
    {level barrier : ℝ} (gap : level < barrier)
    (wall : ∀ point ∈ frontier region, barrier ≤ energy loss decays eps decay point)
    {variance : ι → NNReal} (variance_pos : ∀ i, decays i → 0 < variance i) {fixed : ι → ℝ}
    {witness : EuclideanSpace ℝ ι} (interior_mem : witness ∈ interior region)
    (below : energy loss decays eps decay witness < level)
    (agrees : ∀ i, ¬ decays i → witness i = fixed i) :
    let field : (ι → ℝ) → ι → ℝ := fun point i =>
      damping (WithLp.toLp 2 point) i * gradient loss (WithLp.toLp 2 point) i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      0 < initialLaw decays variance fixed {start |
        let run := partialAdamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays field start
        (∀ step, WithLp.toLp 2 (run step).params ∈ good) ∧
        ∃ limit : ι → ℝ, WithLp.toLp 2 limit ∈ good ∧
          Tendsto (fun step => (run step).params) atTop (𝓝 limit)} := by
  obtain ⟨starts, -, -, positive, rateBound, rateBound_pos, runs⟩ := exists_starts_run_mem analytic
    decays damping_pos damping_le damping_decayed damping_lipschitz warmup beta1_nonneg beta1_lt
      beta2_nonneg beta2_lt eps_pos decay_pos compact region_subset inside gap wall variance_pos
      interior_mem below agrees
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => positive.trans_le
    (measure_mono fun start start_mem => ?_)⟩
  obtain ⟨stays, limit, limit_mem, converges, -⟩ := runs rate rate_pos rate_lt start start_mem
  exact ⟨stays, limit, limit_mem, converges⟩

/-! The witness: the loss `‖x‖² / 2` on two coordinates with `ε = 1`, of which the first has the
decay `1` and starts from a standard Gaussian and the second has the capped gradient and starts at
`0`. The region and `good` are the closed ball of radius `1/2`. -/

example := exists_starts_run_mem (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (decay := 1) analyticAt_half_mul_norm_sq (fun index => index = 0)
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) 10 (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos (isCompact_closedBall 0 (1 / 2)) subset_rfl
  (fun _ member index _ => one_mul_abs_lt_of_mem_closedBall_half member index) (level := 1 / 16)
  (barrier := 1 / 8) (by norm_num) (fun _ member => eighth_le_energy_of_mem_frontier _ member)
  (variance := fun _ => 1) (fun _ _ => one_pos) (fixed := 0) (witness := 0)
  (mem_interior_iff_mem_nhds.2 (Metric.closedBall_mem_nhds _ (by norm_num)))
  (by norm_num [energy, Transformer.Grokking.FlatSpectrum.Training.adamPenalty]) fun _ _ => rfl

example := initialLaw_run_mem_pos (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (decay := 1) analyticAt_half_mul_norm_sq (fun index => index = 0)
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) 10 (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos (isCompact_closedBall 0 (1 / 2)) subset_rfl
  (fun _ member index _ => one_mul_abs_lt_of_mem_closedBall_half member index) (level := 1 / 16)
  (barrier := 1 / 8) (by norm_num) (fun _ member => eighth_le_energy_of_mem_frontier _ member)
  (variance := fun _ => 1) (fun _ _ => one_pos) (fixed := 0) (witness := 0)
  (mem_interior_iff_mem_nhds.2 (Metric.closedBall_mem_nhds _ (by norm_num)))
  (by norm_num [energy, Transformer.Grokking.FlatSpectrum.Training.adamPenalty]) fun _ _ => rfl

end Transformer.Grokking.Protocol.AdamConvergence
