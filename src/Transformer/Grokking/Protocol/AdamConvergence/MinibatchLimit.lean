module

public import Transformer.Grokking.AdamW.MomentLimits
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchPath

/-!
# What the limit of a minibatch run of AdamW satisfies

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` and `triple_windows`;
`review/flat_spectrum.md`, item WD13, whose limit equation is for one gradient field.

Let the rates of a minibatch run tend to a rate other than `0`, for instance be constant after
warmup, and let one coordinate converge to `limit`. No field is assumed continuous or bounded.

* The direction of the update converges to `-(decays i · limit)`
  (`tendsto_direction_of_tendsto`), whatever the batches are: the steps tend to `0`.
* Suppose moreover that one batch is drawn many times in a row, for every number of times, again
  and again (`blocks`), and that its gradient in the coordinate is continuous at the limit. After a
  long block both moments have forgotten what came before, up to `β₁ ^ length` and
  `β₂ ^ length`, so the direction there is close to `slope / (|slope| + ε)` for the gradient `slope`
  of this batch (`direction_eq_of_blocks`). Hence

      decays i · limit = -(slope / (|slope| + ε)),

  the equation of a full-batch run on this one batch (`decay_mul_eq_of_blocks`).

With independent draws every batch of positive probability has such blocks, almost surely
(`MinibatchDraws`). In a fixed cyclic order no batch has them, and the equation is another one
(`MinibatchCyclic`). Nothing here says that a run converges.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Transformer.Grokking.AdamW

variable {ι : Type*} {rates : ℕ → ℝ} {decays : ι → ℝ} {beta1 beta2 eps rate limit : ℝ}
  {fields : ℕ → (ι → ℝ) → ι → ℝ} {path : ℕ → ι → ℝ} {coordinate : ι}

/-- **The direction of a coordinate that converges tends to minus its decay times its limit**,
for rates with a limit other than `0` and for any fields. -/
theorem tendsto_direction_of_tendsto
    (run : IsMinibatchPath rates decays beta1 beta2 eps fields path) (rate_ne : rate ≠ 0)
    (rates_tendsto : Tendsto rates atTop (𝓝 rate))
    (converges : Tendsto (fun step => path step coordinate) atTop (𝓝 limit)) :
    Tendsto (historyDirection beta1 beta2 eps (seenGradient fields path coordinate)) atTop
      (𝓝 (-(decays coordinate * limit))) := by
  have rates_succ := (tendsto_add_atTop_iff_nat 1).2 rates_tendsto
  have moves := (converges.sub ((tendsto_add_atTop_iff_nat 1).2 converges)).div rates_succ rate_ne
  have directions := moves.sub (converges.const_mul (decays coordinate))
  rw [sub_self, zero_div, zero_sub] at directions
  refine (tendsto_add_atTop_iff_nat 1).1 (directions.congr' ?_)
  filter_upwards [rates_succ.eventually_ne rate_ne] with step nonzero
  rw [Pi.div_apply, run step coordinate, sub_sub_cancel, mul_div_cancel_left₀ _ nonzero,
    add_sub_cancel_left]

/-- A moment after a long block of inputs close to one value is close to that value. -/
theorem tendsto_moment_of_blocks {beta bound value : ℝ} (beta_nonneg : 0 ≤ beta)
    (beta_lt : beta < 1) {input : ℕ → ℝ} (bounded : ∀ past, |input past| ≤ bound)
    {begins : ℕ → ℕ} {error : ℕ → ℝ} (error_tendsto : Tendsto error atTop (𝓝 0))
    (blocks : ∀ length, ∀ past < length, |input (begins length + past) - value| ≤ error length) :
    Tendsto (fun length => momentAt beta input 0 (begins length + length)) atTop (𝓝 value) := by
  have bound_nonneg : 0 ≤ bound := (abs_nonneg _).trans (bounded 0)
  have small : Tendsto (fun length => beta ^ length * (bound + |value|) + |error length|) atTop
      (𝓝 0) := by
    simpa using ((tendsto_pow_atTop_nhds_zero_of_lt_one beta_nonneg beta_lt).mul_const
      (bound + |value|)).add error_tendsto.abs
  refine tendsto_iff_norm_sub_tendsto_zero.2 (squeeze_zero (fun _ => norm_nonneg _)
    (fun length => ?_) small)
  have earlier : |momentAt beta input 0 (begins length)| ≤ bound :=
    moment_prefix_abs_bound beta bound 0 input _ beta_nonneg beta_lt.le
      (by simpa using bound_nonneg) fun past _ => bounded past
  have compared := moment_different_prefix_bound beta (momentAt beta input 0 (begins length)) value
    |error length| (fun past => input (begins length + past)) (fun _ => value) length beta_nonneg
    beta_lt.le fun past before => (blocks length past before).trans (le_abs_self _)
  have constant : momentAt beta (fun _ => value) value length = value := by
    rw [moment_constant]
    ring
  rw [constant, ← moment_continue] at compared
  have power := pow_nonneg beta_nonneg length
  have difference := (abs_sub (momentAt beta input 0 (begins length)) value).trans
    (add_le_add_left earlier |value|)
  rw [Real.norm_eq_abs]
  nlinarith [mul_le_mul_of_nonneg_left difference power, mul_nonneg power
      (abs_nonneg (error length))]

/-- **The limit of the direction is the normalized gradient of any batch that comes in long
blocks**: `direction = slope / (|slope| + ε)` if again and again, for every tolerance and every
length, the inputs of so many updates in a row are so close to `slope`. -/
theorem direction_eq_of_blocks (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) {input : ℕ → ℝ}
    {bound slope direction : ℝ} (bounded : ∀ past, |input past| ≤ bound)
    (blocks : ∀ tolerance > 0, ∀ length, ∃ᶠ step in atTop, ∀ past < length,
      |input (step + past) - slope| ≤ tolerance)
    (converges : Tendsto (historyDirection beta1 beta2 eps input) atTop (𝓝 direction)) :
    direction = slope / (|slope| + eps) := by
  obtain ⟨begins, begins_mono, near⟩ := extraction_forall_of_frequently fun length : ℕ =>
    blocks (1 / ((length : ℝ) + 1)) (by positivity) length
  have clock : Tendsto (fun length => begins length + length) atTop atTop :=
    tendsto_atTop_mono (fun length => Nat.le_add_left length (begins length)) tendsto_id
  have first := tendsto_moment_of_blocks beta1_nonneg beta1_lt bounded
    tendsto_one_div_add_atTop_nhds_zero_nat near
  have squared : ∀ length, ∀ past < length, |input (begins length + past) ^ 2 - slope ^ 2| ≤
      (bound + |slope|) * (1 / ((length : ℝ) + 1)) := fun length past before => by
    rw [sq_sub_sq, abs_mul]
    exact mul_le_mul ((abs_add_le _ _).trans (add_le_add_left (bounded _) _))
      (near length past before) (abs_nonneg _)
      (add_nonneg ((abs_nonneg _).trans (bounded 0)) (abs_nonneg _))
  have second := tendsto_moment_of_blocks (bound := bound ^ 2) beta2_nonneg beta2_lt
    (fun past => by rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) (bounded past) 2)
    (by simpa only [mul_zero] using
      tendsto_one_div_add_atTop_nhds_zero_nat.const_mul (bound + |slope|)) squared
  have quotient :=
    (corrected_buffer_clock_tendsto beta1 _ _ _ beta1_nonneg beta1_lt first clock).div
    ((corrected_buffer_clock_tendsto beta2 _ _ _ beta2_nonneg beta2_lt second clock).sqrt.add_const
      eps) (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) eps_pos).ne'
  rw [Real.sqrt_sq_eq_abs] at quotient
  exact tendsto_nhds_unique (converges.comp clock) quotient

/-- **The limit equation at a batch that comes in long blocks.** If the rates tend to a rate other
than `0` and coordinate `i` converges, then `decays i · limit = -(slope / (|slope| + ε))` for the
gradient `slope` that such a batch has in the coordinate at the limit. -/
theorem decay_mul_eq_of_blocks (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps)
    (run : IsMinibatchPath rates decays beta1 beta2 eps fields path) (rate_ne : rate ≠ 0)
    (rates_tendsto : Tendsto rates atTop (𝓝 rate)) {limit : ι → ℝ}
    (converges : Tendsto path atTop (𝓝 limit)) {bound : ℝ}
    (bounded : ∀ past, |seenGradient fields path coordinate past| ≤ bound)
    {batch : (ι → ℝ) → ι → ℝ}
    (continuous : ContinuousAt (fun point => batch point coordinate) limit)
    (blocks : ∀ length, ∃ᶠ step in atTop, ∀ past < length, fields (step + past + 1) = batch) :
    decays coordinate * limit coordinate =
      -(batch limit coordinate / (|batch limit coordinate| + eps)) := by
  rw [← direction_eq_of_blocks beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos bounded ?_
    (tendsto_direction_of_tendsto run rate_ne rates_tendsto
      (tendsto_pi_nhds.1 converges coordinate)),
    neg_neg]
  intro tolerance positive length
  obtain ⟨late, close⟩ := eventually_atTop.1
    ((continuous.tendsto.comp converges).eventually (Metric.closedBall_mem_nhds _ positive))
  refine ((blocks length).and_eventually (eventually_ge_atTop late)).mono
    fun step both past before => ?_
  have value := close (step + past) (both.2.trans (Nat.le_add_right _ _))
  rw [Real.dist_eq] at value
  rwa [seenGradient, both.1 past before]

/-! The witnesses: a run that stays at its start `0` on the field `0`, for the source's constants
without decay, and the constant stream `2`, whose direction is constant. -/

/-- The run on the zero field from `0` stays there. -/
lemma isMinibatchPath_zero (rates : ℕ → ℝ) (decays : ι → ℝ) (beta1 beta2 eps : ℝ) :
    IsMinibatchPath rates decays beta1 beta2 eps (fun _ _ => 0) fun _ => 0 := by
  have still : ∀ (beta : ℝ) (step : ℕ), momentAt beta (fun _ => 0) 0 step = 0 := fun beta step => by
    rw [moment_constant]
    ring
  intro step coordinate
  have seen : seenGradient (fun _ _ => 0) (fun _ => 0) coordinate = fun _ => 0 := rfl
  simp [historyDirection, firstMomentAt, seen, still]

example := tendsto_direction_of_tendsto (coordinate := (0 : Fin 2)) (limit := 0)
  (isMinibatchPath_zero (fun _ => 1) (fun _ => 1) (9 / 10) (49 / 50) (1 / 10 ^ 8)) one_ne_zero
  tendsto_const_nhds tendsto_const_nhds

example := direction_eq_of_blocks (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) one_pos (input := fun _ => 2) (slope := 2) (bound := 2)
  (fun _ => by norm_num) (fun tolerance positive _ => Eventually.frequently
    (Eventually.of_forall fun _ _ _ => by simpa using positive.le))
  (history_direction_tendsto _ _ _ 2 _ (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    one_pos tendsto_const_nhds)

example := decay_mul_eq_of_blocks (coordinate := (0 : Fin 2)) (limit := 0) (bound := 0)
  (batch := fun _ => 0) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) one_pos
  (isMinibatchPath_zero (fun _ => 1) (fun _ => 1) _ _ _) one_ne_zero tendsto_const_nhds
  tendsto_const_nhds (fun _ => by simp [seenGradient]) continuousAt_const
  fun _ => Eventually.frequently (Eventually.of_forall fun _ _ _ => rfl)

example := tendsto_moment_of_blocks (beta := 9 / 10) (bound := 2) (value := 2) (by norm_num)
  (by norm_num) (input := fun _ => 2) (fun _ => by norm_num) (begins := id) (error := 0)
  tendsto_const_nhds fun _ _ _ => by simp

end Transformer.Grokking.Protocol.AdamConvergence
