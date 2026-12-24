module

public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchDivergence
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchSummable

/-!
# With summable rates the limit of AdamW need not be critical

Source: `partialAdamW_converges`, target T7, whose limit solves `decay · x = -(g / (|g| + ε))` in
every coordinate for the gradient `g` of the full batch. `MinibatchSummable` shows that summable
rates make the run converge for every order of the batches. The other half: the sum of the rates
bounds the distance travelled, so a run with a small sum stops near its start.

Let the batches be finitely many continuous fields, and let the start fail the limit equation of
some continuous field `full` in one coordinate. The points near the start fail it too, say within
the distance `reach`. On this ball the gradients are at most some `bound`, and a step is at most
`rate · (|decay| · (|start| + reach) + bound / ε)`. So there is a `budget > 0` such that for all
nonnegative rates with a sum of at most `budget`, for every order of the batches, the run stays in
the ball, converges, and its limit fails the equation
(`exists_budget_limit_not_critical`). This holds for all moment decays in the range of T7.

For the two parabolas `(x ∓ 1)² / 2` of `MinibatchDivergence` with the full batch `x² / 2` this
gives positive rates for every start `≠ 0` (`exists_rates_limit_not_critical`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Metric Transformer.Grokking.AdamW

variable {ι : Type*} [Fintype ι] {rates : ℕ → ℝ} {decays : ι → ℝ} {beta1 beta2 eps : ℝ}

/-- Finitely many continuous fields have one bound on a closed ball. -/
lemma exists_bound_on_closedBall {batch : Type*} [Finite batch]
    {batches : batch → (ι → ℝ) → ι → ℝ} (continuous : ∀ name, Continuous (batches name))
    (center : ι → ℝ) (radius : ℝ) :
    ∃ bound, 0 ≤ bound ∧ ∀ name, ∀ point ∈ closedBall center radius, ∀ coordinate,
      |batches name point coordinate| ≤ bound := by
  choose bounds bounded using fun name =>
    (isCompact_closedBall center radius).exists_bound_of_continuousOn (continuous name).continuousOn
  obtain ⟨bound, above⟩ := (Set.finite_range bounds).bddAbove
  exact ⟨max bound 0, le_max_right _ _, fun name point member coordinate =>
    ((norm_le_pi_norm (batches name point) coordinate).trans (bounded name point member)).trans
      ((above (Set.mem_range_self name)).trans (le_max_left _ _))⟩

/-- **A path whose rates have a small sum stays in the ball** around its start on which the
gradients are at most `bound`: a step is at most `rate · speed`. -/
theorem dist_path_le_of_budget {fields : ℕ → (ι → ℝ) → ι → ℝ} {path : ℕ → ι → ℝ}
    {reach bound : ℝ} (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (eps_pos : 0 < eps)
    (run : IsMinibatchPath rates decays beta1 beta2 eps fields path)
    (rates_nonneg : ∀ update, 0 ≤ rates update) (summable : Summable rates)
    (bounded : ∀ update, ∀ point ∈ closedBall (path 0) reach, ∀ coordinate,
      |fields update point coordinate| ≤ bound)
    (bound_nonneg : 0 ≤ bound) (reach_nonneg : 0 ≤ reach)
    (small : (‖decays‖ * (‖path 0‖ + reach) + bound / eps) * ∑' update, rates update ≤ reach)
    (step : ℕ) : dist (path step) (path 0) ≤ reach := by
  let speed := ‖decays‖ * (‖path 0‖ + reach) + bound / eps
  have speed_nonneg : 0 ≤ speed := by positivity
  have partial_le : ∀ past, speed * ∑ earlier ∈ Finset.range past, rates (earlier + 1) ≤ reach :=
    fun past => (mul_le_mul_of_nonneg_left (sum_rates_le rates_nonneg summable past)
      speed_nonneg).trans small
  suffices ∀ past ≤ step, dist (path past) (path 0) ≤
      speed * ∑ earlier ∈ Finset.range past, rates (earlier + 1) from
    (this step le_rfl).trans (partial_le step)
  induction step with
  | zero =>
    intro past before
    simp [Nat.le_zero.1 before]
  | succ step previous =>
    intro past before
    rcases Nat.lt_or_eq_of_le before with earlier | rfl
    · exact previous past (Nat.lt_succ_iff.1 earlier)
    · have inside : ∀ past ≤ step, path past ∈ closedBall (path 0) reach := fun past before =>
        mem_closedBall.2 ((previous past before).trans (partial_le past))
      have move : dist (path (step + 1)) (path step) ≤ rates (step + 1) * speed := by
        refine (dist_pi_le_iff (mul_nonneg (rates_nonneg _) speed_nonneg)).2 fun coordinate => ?_
        rw [Real.dist_eq]
        refine (abs_step_le run rates_nonneg step
          (history_direction_prefix_abs_bound beta1 beta2 eps
          bound _ (step + 1) beta1_nonneg beta1_lt eps_pos (Nat.succ_pos step) fun past before =>
            bounded _ _ (inside past (Nat.lt_succ_iff.1 before)) coordinate)).trans ?_
        have height : |path step coordinate| ≤ ‖path 0‖ + reach :=
          (norm_le_pi_norm (path step) coordinate).trans
            (norm_le_norm_add_const_of_dist_le (mem_closedBall.1 (inside step le_rfl)))
        have decay_le : |decays coordinate| ≤ ‖decays‖ := norm_le_pi_norm decays coordinate
        have rate_nonneg := rates_nonneg (step + 1)
        simp only [speed]
        gcongr
      rw [Finset.sum_range_succ]
      linarith [dist_triangle (path (step + 1)) (path step) (path 0), previous step le_rfl]

/-- **Summable rates with a small sum give a limit that is not critical**, for every order of the
batches: if the start fails the limit equation of a continuous field `full` in a coordinate, so does
the limit. -/
theorem exists_budget_limit_not_critical {batch : Type*} [Finite batch]
    {batches : batch → (ι → ℝ) → ι → ℝ} (continuous : ∀ name, Continuous (batches name))
    {full : (ι → ℝ) → ι → ℝ} (full_continuous : Continuous full) (beta1_nonneg : 0 ≤ beta1)
    (beta1_lt : beta1 < 1) (eps_pos : 0 < eps) (start : ι → ℝ) {coordinate : ι}
    (not_critical : decays coordinate * start coordinate ≠
      -(full start coordinate / (|full start coordinate| + eps))) :
    ∃ budget > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update) → Summable rates →
      ∑' update, rates update ≤ budget → ∀ (order : ℕ → batch) (path : ℕ → ι → ℝ), path 0 = start →
        IsMinibatchPath rates decays beta1 beta2 eps (fun update => batches (order update)) path →
          ∃ limit, Tendsto path atTop (𝓝 limit) ∧ decays coordinate * limit coordinate ≠
            -(full limit coordinate / (|full limit coordinate| + eps)) := by
  have value : Continuous fun point => full point coordinate :=
    (continuous_apply coordinate).comp full_continuous
  have equation : Continuous fun point : ι → ℝ => decays coordinate * point coordinate +
      full point coordinate / (|full point coordinate| + eps) :=
    (continuous_const.mul (continuous_apply coordinate)).add (value.div (value.abs.add
      continuous_const) fun point => (add_pos_of_nonneg_of_pos (abs_nonneg _) eps_pos).ne')
  have fails : ∀ᶠ point in 𝓝 start, decays coordinate * point coordinate +
      full point coordinate / (|full point coordinate| + eps) ≠ 0 :=
    equation.continuousAt.eventually_ne fun zero => not_critical (eq_neg_of_add_eq_zero_left zero)
  obtain ⟨reach, reach_pos, inside⟩ := nhds_basis_closedBall.eventually_iff.1 fails
  obtain ⟨bound, bound_nonneg, bounded⟩ := exists_bound_on_closedBall continuous start reach
  let speed := ‖decays‖ * (‖start‖ + reach) + bound / eps
  have speed_nonneg : 0 ≤ speed := by positivity
  refine ⟨reach / (speed + 1), by positivity, fun rates rates_nonneg summable small order path
    path_start run => ?_⟩
  subst path_start
  have total : speed * ∑' update, rates update ≤ reach := by
    rw [le_div_iff₀ (by positivity)] at small
    linarith [(tsum_nonneg rates_nonneg : 0 ≤ ∑' update, rates update)]
  have near := dist_path_le_of_budget beta1_nonneg beta1_lt eps_pos run rates_nonneg summable
    (fun update => bounded (order update)) bound_nonneg reach_pos.le total
  obtain ⟨limit, converges⟩ := exists_tendsto_of_summable_rates_of_bounded beta1_nonneg beta1_lt
    eps_pos run rates_nonneg summable fun coordinate past =>
      bounded _ _ (mem_closedBall.2 (near past)) coordinate
  refine ⟨limit, converges, fun critical => ?_⟩
  exact inside (isClosed_closedBall.mem_of_tendsto converges (Eventually.of_forall fun step =>
    mem_closedBall.2 (near step))) (by rw [critical, neg_add_cancel])

/-- **Two parabolas**: from every start `≠ 0` there are positive summable rates such that AdamW on
the samples `(x ∓ 1)² / 2`, in any order, converges to a point that does not solve the limit
equation of the full batch, whose loss is `x² / 2` up to a constant. -/
theorem exists_rates_limit_not_critical {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (eps_pos : 0 < eps) {start : Unit → ℝ}
    (start_ne : start () ≠ 0) : ∃ rates : ℕ → ℝ, (∀ update, 0 < rates update) ∧ Summable rates ∧
      ∀ (order : ℕ → Bool) (path : ℕ → Unit → ℝ), path 0 = start →
        IsMinibatchPath rates (fun _ => decay) beta1 beta2 eps
          (fun update => lossField (shiftedSquare (if order update then 1 else -1))) path →
        ∃ limit, Tendsto path atTop (𝓝 limit) ∧
          decay * limit () ≠ -(lossField (shiftedSquare 0) limit () /
            (|lossField (shiftedSquare 0) limit ()| + eps)) := by
  have smooth : ∀ center, Continuous (lossField (shiftedSquare center)) := fun center =>
    continuous_pi fun coordinate => by
      simp only [lossField_shiftedSquare]
      exact (continuous_apply ()).sub continuous_const
  have not_critical : decay * start () ≠ -(lossField (shiftedSquare 0) start () /
      (|lossField (shiftedSquare 0) start ()| + eps)) := by
    rw [lossField_shiftedSquare, sub_zero]
    intro critical
    have positive : 0 < |start ()| + eps := add_pos_of_nonneg_of_pos (abs_nonneg _) eps_pos
    have factored : (decay + 1 / (|start ()| + eps)) * start () = 0 := by
      rw [add_mul, critical]
      ring
    exact start_ne ((mul_eq_zero.1 factored).resolve_left (by positivity))
  obtain ⟨budget, budget_pos, limits⟩ := exists_budget_limit_not_critical (decays := fun _ => decay)
    (beta2 := beta2) (fun name : Bool => smooth (if name then 1 else -1)) (smooth 0) beta1_nonneg
    beta1_lt eps_pos start not_critical
  exact ⟨fun update => budget / 2 / 2 ^ update, fun update => by positivity,
    summable_geometric_two' budget, limits _ (fun update => by positivity)
      (summable_geometric_two' budget) (tsum_geometric_two' budget).le⟩

/-! The witnesses: the source's `β₁` and `ε`, two batches that ask for `±1` in two coordinates from
the start `(3, 3)`, and Capri-Milli's decay `0.01` from the start `5`. -/

example := exists_budget_limit_not_critical (decays := fun _ : Fin 2 => (0 : ℝ)) (beta2 := 49 / 50)
  (batches := fun (name : Bool) point _ => point 0 - if name then 1 else -1)
  (fun _ => by fun_prop) (full := fun point => point) continuous_id (beta1 := 9 / 10) (by norm_num)
  (by norm_num) (eps := 1 / 10 ^ 8) (by norm_num) (fun _ => 3) (coordinate := 1) (by norm_num)

example := exists_rates_limit_not_critical (decay := 1 / 100) (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1 / 10 ^ 8) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (start := fun _ => 5)
  (by norm_num)

example (step : ℕ) := dist_path_le_of_budget (path := fun _ => (0 : Fin 2 → ℝ)) (bound := 0)
  (reach := 1) (beta1 := 9 / 10) (eps := 1) (by norm_num) (by norm_num) one_pos
  (isMinibatchPath_zero (fun step => 1 / 2 / 2 ^ step) (fun _ => 1 / 2) _ (49 / 50) _)
  (fun _ => by positivity) (summable_geometric_two' 1) (fun _ _ _ _ => by simp) le_rfl zero_le_one
  (by
    rw [tsum_geometric_two', pi_norm_const]
    norm_num) step

end Transformer.Grokking.Protocol.AdamConvergence
