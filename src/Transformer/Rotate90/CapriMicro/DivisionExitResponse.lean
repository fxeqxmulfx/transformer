module

public import Transformer.Rotate90.CapriMicro.DivisionExpandedResponse

/-!
# The weight response after finite AdamW cancellation
Source: `review/flat_spectrum.md`, *First-order response to the actual window batches*.
The rate-100 exit leaves the moment response with the retained variance and clock.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Grokking.AdamW
open scoped Topology

/-- The bias-corrected readout retains the first-order moment term when
the variance has zero first order. At zero limiting variance the limiting
first moment must vanish. -/
theorem divisionMomentQuotient_response {m v : ℝ → ℝ} {μ ν response c d ε : ℝ}
    (hc : 0 < c) (hd : 0 < d) (hε : 0 < ε)
    (hvariance : ∀ δ, 0 ≤ v δ) (hν : 0 ≤ ν) (hzero : ν = 0 → μ = 0)
    (hm : Tendsto (fun δ => (m δ - μ) / δ) (𝓝[>] (0 : ℝ)) (𝓝 response))
    (hv : Tendsto (fun δ => (v δ - ν) / δ) (𝓝[>] (0 : ℝ)) (𝓝 0)) :
    let D := fun u => c * (Real.sqrt (u / d) + ε)
    Tendsto (fun δ => (m δ / D (v δ) - μ / D ν) / δ) (𝓝[>] (0 : ℝ)) (𝓝 (response / D ν)) := by
  let D := fun u => c * (Real.sqrt (u / d) + ε)
  have hD (u : ℝ) : 0 < D u := mul_pos hc (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hε)
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  have hpositive : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have hV : Tendsto v (𝓝[>] (0 : ℝ)) (𝓝 ν) := by
    have h := (hv.mul hδ).add (tendsto_const_nhds (x := ν))
    simp only [mul_zero, zero_add] at h
    apply h.congr'
    filter_upwards [hpositive] with δ hp
    field_simp [hp.ne']
    ring
  have hsqrt := (hV.div_const d).sqrt
  have hDt : Tendsto (fun δ => D (v δ)) (𝓝[>] (0 : ℝ)) (𝓝 (D ν)) :=
    (hsqrt.add (tendsto_const_nhds (x := ε))).const_mul c
  change Tendsto (fun δ => (m δ / D (v δ) - μ / D ν) / δ) _ _
  have hmain := hm.div hDt (hD ν).ne'
  by_cases hμ : μ = 0
  · simp only [hμ, sub_zero, zero_div] at hmain ⊢
    apply hmain.congr'
    exact Eventually.of_forall fun δ => by
      change m δ / δ / D (v δ) = m δ / D (v δ) / δ
      rw [div_div, div_div, mul_comm δ]
  have hν' : 0 < ν := lt_of_le_of_ne hν (fun h => hμ (hzero h.symm))
  have hroot : 0 < Real.sqrt (ν / d) := Real.sqrt_pos.2 (div_pos hν' hd)
  have hrootResponse : Tendsto (fun δ => (Real.sqrt (v δ / d) - Real.sqrt (ν / d)) / δ)
      (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    have h := (hv.div_const d).div (hsqrt.add (tendsto_const_nhds (x := Real.sqrt (ν / d))))
      (add_pos hroot hroot).ne'
    simp only [zero_div] at h
    apply h.congr'
    filter_upwards [hpositive] with δ hp
    change ((v δ - ν) / δ / d) / (Real.sqrt (v δ / d) + Real.sqrt (ν / d)) =
      (Real.sqrt (v δ / d) - Real.sqrt (ν / d)) / δ
    have hsum : 0 < Real.sqrt (v δ / d) + Real.sqrt (ν / d) :=
      add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hroot
    have hid : (v δ - ν) / d = (Real.sqrt (v δ / d) - Real.sqrt (ν / d)) *
        (Real.sqrt (v δ / d) + Real.sqrt (ν / d)) := by
      calc
        _ = v δ / d - ν / d := sub_div _ _ _
        _ = Real.sqrt (v δ / d) ^ 2 - Real.sqrt (ν / d) ^ 2 := by
          rw [Real.sq_sqrt (div_nonneg (hvariance δ) hd.le), Real.sq_sqrt (div_nonneg hν hd.le)]
        _ = _ := by ring
    calc
      _ = ((v δ - ν) / d) / (δ * (Real.sqrt (v δ / d) + Real.sqrt (ν / d))) := by
        simp only [div_div, mul_assoc, mul_left_comm δ d]
      _ = _ := by rw [hid]; field_simp [hsum.ne', hp.ne']
  have hDResponse : Tendsto (fun δ => (D (v δ) - D ν) / δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    have h := hrootResponse.const_mul c
    simp only [mul_zero] at h
    apply h.congr'
    exact Eventually.of_forall fun δ => by dsimp only [D]; ring
  have hcorr := (hDResponse.const_mul μ).div (hDt.mul_const (D ν)) (mul_pos (hD ν) (hD ν)).ne'
  have h := hmain.sub hcorr
  simp only [mul_zero, zero_div, sub_zero] at h
  apply h.congr'
  filter_upwards [hpositive] with δ hp
  change (m δ - μ) / δ / D (v δ) - μ * ((D (v δ) - D ν) / δ) / (D (v δ) * D ν) =
    (m δ / D (v δ) - μ / D ν) / δ
  field_simp [(hD (v δ)).ne', (hD ν).ne', hp.ne']
  ring

/-- At the exact rate-100 exit, the weight tangent is the negative
first-moment response multiplied by 100 and divided by the retained
bias-corrected divisor. It includes the actual gradient on the exit
batch. The argument also covers coordinates with zero residual variance. -/
theorem divisionExpandedExit_weight_response {seed : UInt32} {oldRate : ℕ → ℝ}
    {anchor : ℕ} {s : DivisionAdamWState} {path jump : ℝ → ℕ → DivisionAdamWState}
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionExpandedRates oldRate anchor δ) t seed =
      some (path δ t)) (k : ℕ)
    (hjump : ∀ δ t,
      divisionAdamWContinuation (divisionExpandedExitRates oldRate anchor k 0 δ) t seed = some (jump δ t))
    (hreg : ∀ j ≤ k, ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    (i : Coordinate 8 16 4) :
    let n := anchor + 1 + k + 1
    let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
    let target := divisionExpandedExitState (path 0 (anchor + 1)) (path 0 n) v k 0
    let batch j := (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2
    Tendsto (fun δ => ((jump δ n).weights i - target.weights i) / δ) (𝓝[>] (0 : ℝ))
      (𝓝 (-100 * divisionExpandedMomentResponse v batch (k + 1) i / divisionMomentDivisor (target.optimizer i))) := by
  let t := anchor + 1 + k
  let n := t + 1
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
  let base := (path 0 (anchor + 1)).optimizer i
  let target := divisionExpandedExitState (path 0 (anchor + 1)) (path 0 n) v k 0
  let batch j := (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2
  let μ := (target.optimizer i).moment
  let ν := (target.optimizer i).variance
  let clock := 2000 + n
  let c : ℝ := 1 - (9 / 10 : ℝ) ^ clock
  let d : ℝ := 1 - (98 / 100 : ℝ) ^ clock
  let D := fun u : ℝ => c * (Real.sqrt (u / d) + 1 / 100000000)
  have hc : 0 < c := bias_correction_positive _ _ (by norm_num) (by norm_num) (by dsimp [clock]; omega)
  have hd : 0 < d := bias_correction_positive _ _ (by norm_num) (by norm_num) (by dsimp [clock]; omega)
  have hbv := divisionContinuation_variance_nonneg (hpath 0) i (anchor + 1)
  have hν : 0 ≤ ν := mul_nonneg (by positivity) hbv
  have hzero (h : ν = 0) : μ = 0 := by
    change (98 / 100 : ℝ) ^ (k + 1) * base.variance = 0 at h
    have hbase := (mul_eq_zero.mp h).resolve_left (by positivity)
    change (9 / 10 : ℝ) ^ (k + 1) * base.moment = 0
    rw [divisionContinuation_moment_eq_zero_of_variance_eq_zero (hpath 0) i (anchor + 1) hbase, mul_zero]
  obtain ⟨hm, hv⟩ := divisionExpandedBuffers_response hs hpath (k + 1)
    (fun j hj => hreg j (Nat.le_of_lt_succ hj)) i
  have hquot := divisionMomentQuotient_response hc hd (show (0 : ℝ) < 1 / 100000000 by norm_num)
    (fun δ => divisionContinuation_variance_nonneg (hpath δ) i n) hν hzero hm hv
  have hsame (δ : ℝ) : jump δ t = path δ t := by
    apply Option.some.inj
    exact (hjump δ t).symm.trans ((divisionAdamWContinuation_eq_of_rates t
      (fun j hj => by
        change j < anchor + 1 + k at hj
        simp only [divisionExpandedExitRates, hj, ite_true]) seed).trans (hpath δ t))
  have hr (δ : ℝ) : divisionExpandedExitRates oldRate anchor k 0 δ t = 100 := by
    simp only [divisionExpandedExitRates, t, Nat.lt_irrefl, ite_false, divisionExpandedExitRate,
      zero_mul, add_zero, mul_one]
  have hD (δ : ℝ) : divisionMomentDivisor ((path δ n).optimizer i) = D ((path δ n).optimizer i).variance := by
    unfold divisionMomentDivisor D c d
    rw [divisionContinuation_clock_eq (hpath δ)]
  have htD : divisionMomentDivisor (target.optimizer i) = D ν := by
    change (1 - (9 / 10 : ℝ) ^ ((path 0 n).optimizer i).clock) *
      (Real.sqrt (ν / (1 - (98 / 100 : ℝ) ^ ((path 0 n).optimizer i).clock)) + 1 / 100000000) = D ν
    rw [divisionContinuation_clock_eq (hpath 0)]
  have hW (δ : ℝ) : (jump δ n).weights i = -100 * (((path δ n).optimizer i).moment /
      D ((path δ n).optimizer i).variance) := by
    have hw := divisionAdamW_weight_succ (hjump δ) t i
    rw [hr, hsame δ, show 1 - (100 : ℝ) / 100 = 0 by norm_num, zero_mul, zero_sub] at hw
    rw [hw, ← hD δ, show n = t + 1 by rfl, divisionContinuation_optimizer (hpath δ) t i]
    simp only [divisionMomentDivisor, divisionNativeDirection, scalarNativeStep, nextBufferDirection, div_div]
    ring
  have htarget : target.weights i = -100 * (μ / D ν) := by
    rw [← htD]
    have hclock : ((path 0 n).optimizer i).clock = base.clock + k + 1 := by
      dsimp only [base, n, t]
      rw [divisionContinuation_clock_eq (hpath 0), divisionContinuation_clock_eq (hpath 0)]
      omega
    dsimp only [target, DivisionAdamWState.weights, divisionExpandedExitState] at hclock ⊢
    simp only [divisionExpandedDirectionLimit, nextBufferDirection, divisionMomentDivisor, μ,
      zero_mul, zero_sub, zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero, add_zero, div_div]
    change _ = -100 * (((9 / 10 : ℝ) ^ (k + 1) * base.moment) /
      ((1 - (9 / 10 : ℝ) ^ ((path 0 n).optimizer i).clock) *
        (Real.sqrt (((98 / 100 : ℝ) ^ (k + 1) * base.variance) /
          (1 - (98 / 100 : ℝ) ^ ((path 0 n).optimizer i).clock)) + 1 / 100000000)))
    have hm' : (9 / 10 : ℝ) ^ (k + 1) * base.moment = (9 / 10 : ℝ) * ((9 / 10 : ℝ) ^ k * base.moment) := by
      rw [pow_succ]
      ring
    have hv' : (98 / 100 : ℝ) ^ (k + 1) * base.variance =
        (98 / 100 : ℝ) * ((98 / 100 : ℝ) ^ k * base.variance) := by
      rw [pow_succ]
      ring
    rw [hclock, hm', hv']
    ring
  change Tendsto (fun δ => ((jump δ n).weights i - target.weights i) / δ) _
    (𝓝 (-100 * divisionExpandedMomentResponse v batch (k + 1) i / divisionMomentDivisor (target.optimizer i)))
  rw [htD, mul_div_assoc]
  apply (hquot.const_mul (-100 : ℝ)).congr'
  apply Eventually.of_forall
  intro δ
  change -100 * ((((path δ n).optimizer i).moment / D ((path δ n).optimizer i).variance - μ / D ν) / δ) =
    ((jump δ n).weights i - target.weights i) / δ
  rw [hW, htarget, ← mul_div_assoc, mul_sub]

example {initial : DivisionAdamWState} (hs : divisionAdamWRun 2000 17 = some initial)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights initial.weights (divisionNativeDirection initial 0) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b) (i : Coordinate 8 16 4) :=
  divisionExpandedExit_weight_response (oldRate := fun _ => 1) (anchor := 0)
    hs (fun δ t => (divisionAdamWContinuation_total (divisionExpandedRates (fun _ => 1) 0 δ) t 17).choose_spec)
    0 (fun δ t => (divisionAdamWContinuation_total (divisionExpandedExitRates (fun _ => 1) 0 0 0 δ) t 17).choose_spec)
    (fun _ _ slot _ => hreg slot) i

end Transformer.Rotate90.CapriMicro
