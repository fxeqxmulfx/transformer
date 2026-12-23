module

public import Transformer.Grokking.AdamW.PeriodicMeanDirection
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchLimit

/-!
# What the limit of AdamW on a cycle of batches satisfies

Source: `review/flat_spectrum.md`, *The periodic sampler and a necessary AdamW limit equation* and
item WD13. There the balance is for the cycle of one trained network and for rates that may tend
to `0`, and it is a balance of means. Here the rates tend to a rate other than `0`, and then the
direction at every single phase of the cycle has the same limit.

Let the batches come in a cycle of length `period`, and let the parameters converge to `limit`,
where the gradient of every batch is continuous. Write `g` for the cycle of the gradients of the
batches at the limit in one coordinate (`seenGradient fields fun _ => limit`), `m` and `v` for the
moments that repeat with that cycle (`periodicMoment`).

* At every phase `decays i · limit i = -(m / (√v + ε))` (`decay_mul_eq_periodicDirection`).
* Averaged over the cycle: `decays i · limit i = -(mean g / (mean √v + ε))`, and
  `|mean g| ≤ mean √v` (`decay_mul_eq_cycleMean`, `abs_cycleMean_le_root`). So the limit solves the
  equation of the full batch, whose gradient is `mean g`, only if `mean √v = |mean g|` or
  `mean g = 0`; in general it is closer to `0` (`abs_decay_mul_le_of_cyclic`).
* In a coordinate without decay the limit is critical for the full batch
  (`cycleMean_eq_zero_of_undecayed`).

`MinibatchNotCritical` has a cycle for which the run converges and its limit does not solve the
equation of the full batch. Nothing here says that a run converges.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Transformer.Grokking.AdamW

variable {ι : Type*} {rates : ℕ → ℝ} {decays : ι → ℝ} {beta1 beta2 eps rate : ℝ}
  {fields : ℕ → (ι → ℝ) → ι → ℝ} {path : ℕ → ι → ℝ} {limit : ι → ℝ} {coordinate : ι} {period : ℕ}

/-- The gradients at a fixed point repeat with the cycle of the batches. -/
lemma periodic_seenGradient_const (cyclic : Function.Periodic fields period) (point : ι → ℝ)
    (coordinate : ι) : Function.Periodic (seenGradient fields (fun _ => point) coordinate) period :=
  fun past => by rw [seenGradient, Nat.add_right_comm, cyclic, seenGradient]

/-- Along a convergent path the powers of the gradients seen approach those of the gradients at
the limit. -/
lemma tendsto_seenGradient_pow_sub (period_pos : 0 < period)
    (cyclic : Function.Periodic fields period) (converges : Tendsto path atTop (𝓝 limit))
    (continuous : ∀ update, ContinuousAt (fun point => fields update point coordinate) limit)
    (power : ℕ) :
    Tendsto (fun past => seenGradient fields path coordinate past ^ power -
      seenGradient fields (fun _ => limit) coordinate past ^ power) atTop (𝓝 0) := by
  rw [Metric.tendsto_nhds]
  intro tolerance positive
  have phases : ∀ᶠ past in atTop, ∀ phase ∈ Finset.range period,
      dist (fields (phase + 1) (path past) coordinate ^ power)
        (fields (phase + 1) limit coordinate ^ power) < tolerance :=
    (Filter.eventually_all_finset _).2 fun phase _ =>
      Metric.tendsto_nhds.1 (((continuous (phase + 1)).tendsto.comp converges).pow power) _ positive
  filter_upwards [phases] with past near
  have shifted : Function.Periodic (fun update => fields (update + 1)) period := fun update =>
    (congrArg fields (Nat.add_right_comm update period 1)).trans (cyclic (update + 1))
  have same : fields (past % period + 1) = fields (past + 1) := shifted.map_mod_nat past
  have close := near (past % period) (Finset.mem_range.2 (Nat.mod_lt past period_pos))
  rwa [same, dist_eq_norm, ← dist_zero_right] at close

/-- **The limit equation at every phase of a cycle of batches**: with `m` and `v` the moments that
repeat with the cycle of the gradients at the limit, `decays i · limit i = -(m / (√v + ε))` after
every batch of the cycle. -/
theorem decay_mul_eq_periodicDirection (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps)
    (run : IsMinibatchPath rates decays beta1 beta2 eps fields path) (rate_ne : rate ≠ 0)
    (rates_tendsto : Tendsto rates atTop (𝓝 rate)) (period_pos : 0 < period)
    (cyclic : Function.Periodic fields period) (converges : Tendsto path atTop (𝓝 limit))
    (continuous : ∀ update, ContinuousAt (fun point => fields update point coordinate) limit)
    (phase : ℕ) : decays coordinate * limit coordinate = -periodicDirection beta1 beta2 eps period
      (seenGradient fields (fun _ => limit) coordinate) phase := by
  have directions := tendsto_direction_of_tendsto run rate_ne rates_tendsto
    (tendsto_pi_nhds.1 converges coordinate)
  have clock : Tendsto (fun cycle : ℕ => cycle * period + phase + 1) atTop atTop :=
    tendsto_atTop_mono (fun cycle => (Nat.le_mul_of_pos_right cycle period_pos).trans
      (Nat.le_add_right _ (phase + 1))) tendsto_id
  have phases := direction_tendsto_phase beta1 beta2 eps period 0 0 (fun step => step + 1)
    (seenGradient fields path coordinate) (seenGradient fields (fun _ => limit) coordinate)
    period_pos ⟨beta1_nonneg, beta1_lt⟩ ⟨beta2_nonneg, beta2_lt⟩ eps_pos (tendsto_add_atTop_nat 1)
    (periodic_seenGradient_const cyclic limit coordinate)
    (by simpa only [pow_one] using
      tendsto_seenGradient_pow_sub period_pos cyclic converges continuous 1)
    (tendsto_seenGradient_pow_sub period_pos cyclic converges continuous 2) phase
  rw [← tendsto_nhds_unique (directions.comp clock) phases, neg_neg]

/-- The absolute mean of the gradients of a cycle is at most the mean of the roots of their second
moments. -/
theorem abs_cycleMean_le_root (period_pos : 0 < period) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) {slopes : ℕ → ℝ} (cyclic : Function.Periodic slopes period) :
    |cycleMean period slopes| ≤ cycleMean period fun phase =>
      √(periodicMoment beta2 period (fun past => slopes past ^ 2) (phase + 1)) := by
  refine le_trans ?_
    (cycleMean_sqrt_periodicMoment_sq_ge slopes period_pos beta2_nonneg beta2_lt cyclic)
  rw [cycleMean, abs_div, abs_of_nonneg (Nat.cast_nonneg period : (0 : ℝ) ≤ period)]
  exact div_le_div_of_nonneg_right (Finset.abs_sum_le_sum_abs _ _) (Nat.cast_nonneg period)

section Mean

variable (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
  (beta2_lt : beta2 < 1) (eps_pos : 0 < eps)
  (run : IsMinibatchPath rates decays beta1 beta2 eps fields path) (rate_ne : rate ≠ 0)
  (rates_tendsto : Tendsto rates atTop (𝓝 rate)) (period_pos : 0 < period)
  (cyclic : Function.Periodic fields period) (converges : Tendsto path atTop (𝓝 limit))
  (continuous : ∀ update, ContinuousAt (fun point => fields update point coordinate) limit)

include beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos run rate_ne rates_tendsto period_pos
  cyclic converges continuous

/-- **The limit equation of a cycle of batches in means**: the gradient of the full batch at the
limit, divided by the mean root of the second moments plus `ε`. -/
theorem decay_mul_eq_cycleMean :
    let slopes := seenGradient fields (fun _ => limit) coordinate
    decays coordinate * limit coordinate = -(cycleMean period slopes /
      (cycleMean period (fun phase =>
        √(periodicMoment beta2 period (fun past => slopes past ^ 2) (phase + 1))) + eps)) := by
  intro slopes
  let root := fun phase =>
    √(periodicMoment beta2 period (fun past => slopes past ^ 2) (phase + 1))
  have slopes_cyclic : Function.Periodic slopes period :=
    periodic_seenGradient_const cyclic limit coordinate
  have moment : ∀ phase, periodicMoment beta1 period slopes (phase + 1) =
      -(decays coordinate * limit coordinate) * root phase +
        -(decays coordinate * limit coordinate) * eps := fun phase => by
    have positive : 0 < root phase + eps := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) eps_pos
    have balance := decay_mul_eq_periodicDirection beta1_nonneg beta1_lt beta2_nonneg beta2_lt
      eps_pos run rate_ne rates_tendsto period_pos cyclic converges continuous phase
    rw [← mul_add, balance, neg_neg, periodicDirection]
    exact (div_mul_cancel₀ _ positive.ne').symm
  have means := cycleMean_periodicMoment beta1 slopes period_pos beta1_nonneg beta1_lt slopes_cyclic
  simp only [moment] at means
  rw [cycleMean_add, cycleMean_mul_left, cycleMean_const period_pos, ← mul_add] at means
  have positive : 0 < cycleMean period root + eps := add_pos_of_nonneg_of_pos
    ((abs_nonneg _).trans (abs_cycleMean_le_root period_pos beta2_nonneg beta2_lt slopes_cyclic))
    eps_pos
  rw [← means, mul_div_cancel_right₀ _ positive.ne', neg_neg]

/-- **The limit of a cycle of batches is at most as far from `0` as the equation of the full batch
allows**: `|decays i · limit i| ≤ |mean g| / (|mean g| + ε)`. -/
theorem abs_decay_mul_le_of_cyclic :
    let slope := cycleMean period (seenGradient fields (fun _ => limit) coordinate)
    |decays coordinate * limit coordinate| ≤ |slope| / (|slope| + eps) := by
  intro slope
  have root_ge : |slope| ≤ _ := abs_cycleMean_le_root period_pos beta2_nonneg beta2_lt
    (periodic_seenGradient_const cyclic limit coordinate)
  have positive : 0 < |slope| + eps := add_pos_of_nonneg_of_pos (abs_nonneg _) eps_pos
  rw [decay_mul_eq_cycleMean beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos run rate_ne
    rates_tendsto period_pos cyclic converges continuous, abs_neg, abs_div,
    abs_of_pos (positive.trans_le (add_le_add_left root_ge eps))]
  exact div_le_div_of_nonneg_left (abs_nonneg _) positive (add_le_add_left root_ge eps)

/-- **In a coordinate without decay the limit is critical for the full batch.** -/
theorem cycleMean_eq_zero_of_undecayed (undecayed : decays coordinate = 0) :
    cycleMean period (seenGradient fields (fun _ => limit) coordinate) = 0 := by
  have balance := decay_mul_eq_cycleMean beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos run
    rate_ne rates_tendsto period_pos cyclic converges continuous
  have positive := add_pos_of_nonneg_of_pos ((abs_nonneg _).trans (abs_cycleMean_le_root period_pos
    beta2_nonneg beta2_lt (periodic_seenGradient_const cyclic limit coordinate))) eps_pos
  rw [undecayed, zero_mul, eq_comm, neg_eq_zero, div_eq_zero_iff] at balance
  exact balance.resolve_right positive.ne'

end Mean

/-! The witness: the run that stays at `0` on the zero field, as a cycle of three batches; the
first coordinate is not decayed. -/

example := abs_cycleMean_le_root (period := 2) (beta2 := 49 / 50) (by decide) (by norm_num)
  (by norm_num) (slopes := fun _ => 3) fun _ => rfl

example (phase : ℕ) := decay_mul_eq_periodicDirection (coordinate := (1 : Fin 2)) (limit := 0)
  (fields := fun _ _ => 0) (decays := ![0, 1]) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos
  (isMinibatchPath_zero (fun _ => 1) ![0, 1] _ _ _) one_ne_zero tendsto_const_nhds
  (period := 3) (by decide) (fun _ => rfl) tendsto_const_nhds
  (fun _ => continuousAt_const) phase

example := decay_mul_eq_cycleMean (coordinate := (1 : Fin 2)) (limit := 0)
  (fields := fun _ _ => 0) (decays := ![0, 1]) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos
  (isMinibatchPath_zero (fun _ => 1) ![0, 1] _ _ _) one_ne_zero tendsto_const_nhds
  (period := 3) (by decide) (fun _ => rfl) tendsto_const_nhds
  fun _ => continuousAt_const

example := abs_decay_mul_le_of_cyclic (coordinate := (1 : Fin 2)) (limit := 0)
  (fields := fun _ _ => 0) (decays := ![0, 1]) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos
  (isMinibatchPath_zero (fun _ => 1) ![0, 1] _ _ _) one_ne_zero tendsto_const_nhds
  (period := 3) (by decide) (fun _ => rfl) tendsto_const_nhds
  fun _ => continuousAt_const

example := cycleMean_eq_zero_of_undecayed (coordinate := (0 : Fin 2)) (limit := 0)
  (fields := fun _ _ => 0) (decays := ![0, 1]) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos
  (isMinibatchPath_zero (fun _ => 1) ![0, 1] _ _ _) one_ne_zero tendsto_const_nhds
  (period := 3) (by decide) (fun _ => rfl) tendsto_const_nhds
  (fun _ => continuousAt_const) rfl

end Transformer.Grokking.Protocol.AdamConvergence
