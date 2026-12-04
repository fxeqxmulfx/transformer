module

public import Transformer.Rotate90.CapriMicro.DivisionExpandedWeights

/-!
# The retained moments over the large-weight window

Source: `review/flat_spectrum.md`, *Choosing the scale of the large-rate
direction*. For a fixed window length the native gradients tend to zero.
Both moments decay in the limit while the original clock advances.
The limiting adaptive direction then tends to zero as the window grows.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Grokking.AdamW
open scoped Topology

/-- The direction after `k` vanishing-gradient updates on the expanded
ray, immediately before the near-cancellation step. -/
noncomputable def divisionExpandedDirectionLimit (base : DivisionAdamWState) (k : ℕ) :
    Weights 8 16 4 := fun i =>
  let opt := base.optimizer i
  nextBufferDirection (9 / 10) (98 / 100) (1 / 100000000)
    ((9 / 10 : ℝ) ^ k * opt.moment) ((98 / 100 : ℝ) ^ k * opt.variance) 0 (opt.clock + k)

variable {seed : UInt32} {oldRate : ℕ → ℝ} {anchor : ℕ}
variable {s : DivisionAdamWState} {path : ℝ → ℕ → DivisionAdamWState}

/-- After a fixed expanded window the two raw moments approach their
post-launch values multiplied by the native geometric forgetting factors. -/
theorem divisionExpanded_buffers_tendsto
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionExpandedRates oldRate anchor δ) t seed =
      some (path δ t))
    (k : ℕ)
    (hreg : ∀ j < k, ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0) a b)
    (i : Coordinate 8 16 4) :
    Tendsto (fun δ => ((path δ (anchor + 1 + k)).optimizer i).moment) (𝓝[>] (0 : ℝ))
      (𝓝 ((9 / 10 : ℝ) ^ k * ((path 0 (anchor + 1)).optimizer i).moment)) ∧
    Tendsto (fun δ => ((path δ (anchor + 1 + k)).optimizer i).variance) (𝓝[>] (0 : ℝ))
      (𝓝 ((98 / 100 : ℝ) ^ k * ((path 0 (anchor + 1)).optimizer i).variance)) := by
  induction k with
  | zero =>
    have hfields (δ : ℝ) :=
      divisionContinuation_optimizer (hpath δ) anchor i
    have hm (δ : ℝ) : ((path δ (anchor + 1)).optimizer i).moment =
        ((path 0 (anchor + 1)).optimizer i).moment := by
      rw [hfields δ, hfields 0, divisionExpandedRates_anchor hs hpath δ,
        divisionExpandedRates_anchor hs hpath 0]
      rfl
    have hv (δ : ℝ) : ((path δ (anchor + 1)).optimizer i).variance =
        ((path 0 (anchor + 1)).optimizer i).variance := by
      rw [hfields δ, hfields 0, divisionExpandedRates_anchor hs hpath δ,
        divisionExpandedRates_anchor hs hpath 0]
      rfl
    simp only [Nat.add_zero, pow_zero, one_mul, hm, hv]
    exact ⟨tendsto_const_nhds, tendsto_const_nhds⟩
  | succ k ih =>
    let t := anchor + 1 + k
    have hg := divisionExpandedGradient_tendsto hs hpath k (hreg k (Nat.lt_succ_self k)) i
    obtain ⟨hm, hv⟩ := ih (fun j hj => hreg j (hj.trans (Nat.lt_succ_self k)))
    have hmoment := (hm.const_mul (9 / 10 : ℝ)).add (hg.const_mul (1 - 9 / 10 : ℝ))
    have hvariance := (hv.const_mul (98 / 100 : ℝ)).add ((hg.pow 2).const_mul (1 - 98 / 100 : ℝ))
    have hsucc (δ : ℝ) := divisionContinuation_optimizer (hpath δ) t i
    constructor
    · rw [pow_succ, mul_comm ((9 / 10 : ℝ) ^ k), mul_assoc]
      have hm' := hmoment.congr' (Eventually.of_forall fun δ =>
        (congrArg ScalarState.moment (hsucc δ)).symm)
      simp only [mul_zero, add_zero] at hm'
      exact hm'
    · rw [pow_succ, mul_comm ((98 / 100 : ℝ) ^ k), mul_assoc]
      have hv' := hvariance.congr' (Eventually.of_forall fun δ =>
        (congrArg ScalarState.variance (hsucc δ)).symm)
      simp only [zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero, add_zero] at hv'
      exact hv'

/-- The direction of the next actual update has a limit after any fixed
number of expanded-weight updates with regular scheduled batches. -/
theorem divisionExpandedDirection_tendsto
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionExpandedRates oldRate anchor δ) t seed =
      some (path δ t))
    (k : ℕ)
    (hreg : ∀ j ≤ k, ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0) a b)
    (i : Coordinate 8 16 4) :
    Tendsto (fun δ => divisionNativeDirection (path δ (anchor + 1 + k)) (anchor + 1 + k) i)
      (𝓝[>] (0 : ℝ)) (𝓝 (divisionExpandedDirectionLimit (path 0 (anchor + 1)) k i)) := by
  obtain ⟨hm, hv⟩ := divisionExpanded_buffers_tendsto hs hpath k (fun j hj => hreg j hj.le) i
  have hg := divisionExpandedGradient_tendsto hs hpath k (hreg k le_rfl) i
  apply (tendsto_divisionBufferDirection hm hv hg (((path 0 (anchor + 1)).optimizer i).clock + k)).congr'
  apply Eventually.of_forall
  intro δ
  simp only [divisionNativeDirection, divisionContinuation_clock_eq (hpath δ),
    divisionContinuation_clock_eq (hpath 0), Nat.add_assoc]

private theorem tendsto_adamw_bias_correction {β : ℝ} (hβ : 0 ≤ β) (hβ' : β < 1) (clock : ℕ) :
    Tendsto (fun (k : ℕ) => 1 - β ^ (clock + k + 1)) atTop (𝓝 1) := by
  have hpow := (tendsto_pow_atTop_nhds_zero_of_lt_one hβ hβ').const_mul (β ^ (clock + 1))
  have h : (fun k : ℕ => 1 - β ^ (clock + k + 1)) =
      (fun k => 1 - β ^ (clock + 1) * β ^ k) := by
    funext k
    rw [show clock + k + 1 = clock + 1 + k by omega, pow_add]
  rw [h]
  simpa only [mul_zero, sub_zero] using (tendsto_const_nhds (x := (1 : ℝ))).sub hpow

/-- Increasing the finite window length can make the limiting adaptive
term arbitrarily small. The bias corrections use the advancing clock. -/
theorem divisionExpandedDirectionLimit_tendsto_zero (base : DivisionAdamWState) :
    Tendsto (divisionExpandedDirectionLimit base) atTop (𝓝 0) := by
  apply tendsto_pi_nhds.mpr
  intro i
  let opt := base.optimizer i
  have h₁ := (tendsto_pow_atTop_nhds_zero_of_lt_one
    (by norm_num : 0 ≤ (9 / 10 : ℝ)) (by norm_num)).mul_const opt.moment
  have h₂ := (tendsto_pow_atTop_nhds_zero_of_lt_one
    (by norm_num : 0 ≤ (98 / 100 : ℝ)) (by norm_num)).mul_const opt.variance
  have hm : Tendsto (fun k : ℕ => (9 / 10 : ℝ) * ((9 / 10 : ℝ) ^ k * opt.moment) /
      (1 - (9 / 10 : ℝ) ^ (opt.clock + k + 1))) atTop (𝓝 0) := by
    have h := (h₁.const_mul (9 / 10 : ℝ)).div
      (tendsto_adamw_bias_correction (β := (9 / 10 : ℝ)) (by norm_num) (by norm_num) opt.clock) one_ne_zero
    simp only [zero_mul, mul_zero, zero_div] at h
    exact h
  have hv : Tendsto (fun k : ℕ => (98 / 100 : ℝ) * ((98 / 100 : ℝ) ^ k * opt.variance) /
      (1 - (98 / 100 : ℝ) ^ (opt.clock + k + 1))) atTop (𝓝 0) := by
    have h := (h₂.const_mul (98 / 100 : ℝ)).div
      (tendsto_adamw_bias_correction (β := (98 / 100 : ℝ)) (by norm_num) (by norm_num) opt.clock) one_ne_zero
    simp only [zero_mul, mul_zero, zero_div] at h
    exact h
  have hden := hv.sqrt.add (tendsto_const_nhds (x := (1 / 100000000 : ℝ)))
  have hh := hm.div hden (by rw [Real.sqrt_zero, zero_add]; norm_num)
  simp only [divisionExpandedDirectionLimit, nextBufferDirection, opt, mul_zero, zero_pow (by decide : (2 : ℕ) ≠ 0),
    add_zero, zero_div, Pi.zero_apply, Real.sqrt_zero, zero_add] at hh ⊢
  exact hh

example (base : DivisionAdamWState) (i : Coordinate 8 16 4) :
    Tendsto (fun k => divisionExpandedDirectionLimit base k i) atTop (𝓝 0) :=
  tendsto_pi_nhds.mp (divisionExpandedDirectionLimit_tendsto_zero base) i

/-- On an initialized division trajectory a zero raw variance forces
that coordinate's retained first moment to be zero. -/
theorem divisionContinuation_moment_eq_zero_of_variance_eq_zero {seed : UInt32} {rate : ℕ → ℝ}
    {path : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (path t))
    (i : Coordinate 8 16 4) (t : ℕ) (hv : ((path t).optimizer i).variance = 0) :
    ((path t).optimizer i).moment = 0 := by
  obtain ⟨full, hfull, hlink⟩ := divisionContinuation_as_scheduled hpath
  obtain ⟨hinit, g, hg⟩ := scheduledRun_scalarHistory hfull i
  have hf := scalar_scheduled_path_fields (9 / 10) (49 / 50) (1 / 100000000) (1 / 100)
    (divisionAdamWExtendedRate rate) (fun k => (full k).optimizer i) g (2000 + t) hg
  rw [hinit] at hf
  have hvariance : secondMomentAt (49 / 50) g (2000 + t) = 0 := by
    rw [hlink t] at hv
    simpa only [hf.2.1, seededScalarState, secondMomentAt] using hv
  have hs := native_initialized_history_square (9 / 10) (49 / 50) g
    (by norm_num) (by norm_num) (by norm_num) (2000 + t)
  rw [hvariance, mul_zero] at hs
  rw [hlink t]
  simpa only [hf.1, seededScalarState, firstMomentAt] using (show firstMomentAt (9 / 10) g (2000 + t) = 0 by
    nlinarith only [hs])

example (i : Coordinate 8 16 4) :=
  divisionContinuation_moment_eq_zero_of_variance_eq_zero
    (fun t => (divisionAdamWContinuation_total (fun _ => 1) t 11).choose_spec) i 2

end Transformer.Rotate90.CapriMicro
