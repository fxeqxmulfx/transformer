module

public import Transformer.Grokking.FiniteRecovery.PrimeDivisionGRH
import Mathlib.NumberTheory.AbelSummation

/-!
# From the prime-count error to the von Mangoldt error

This reverses the partial summation in Lee, arXiv:2301.13457, §5.2:
weighting the prime counts by `log` gives the Chebyshev prime sum.
The contribution of higher prime powers is bounded separately.
-/

public section

open ArithmeticFunction Chebyshev Finset MeasureTheory Set
open scoped Interval
open TauCeti.Real (logIntegral)

namespace Transformer.Grokking.FiniteRecovery

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

private theorem thetaAP_eq_primeCountAP_mul_log (r : ZMod 97) {x : ℝ} (hx : 2 ≤ x) :
    thetaAP 97 r x = Real.log x * primeCountAP 97 r x -
      ∫ t in 2..x, (primeCountAP 97 r t : ℝ) / t := by
  let c (n : ℕ) : ℝ := if n.Prime ∧ (n : ZMod 97) = r then 1 else 0
  have hset (t : ℝ) : (Finset.Icc 0 ⌊t⌋₊).filter (fun n : ℕ => n.Prime ∧ (n : ZMod 97) = r) =
      (Nat.primesLE ⌊t⌋₊).filter (fun n : ℕ => (n : ZMod 97) = r) := by
    ext n
    simp [Nat.mem_primesLE, and_assoc]
  have hsum (t : ℝ) : ∑ n ∈ Finset.Icc 0 ⌊t⌋₊, c n = primeCountAP 97 r t := by
    rw [primeCountAP_def, ← hset, Finset.card_eq_sum_ones, Nat.cast_sum, Finset.sum_filter]
    simp only [c, Nat.cast_one]
  have htheta : ∑ n ∈ Finset.Icc 0 ⌊x⌋₊, Real.log n * c n = thetaAP 97 r x := by
    rw [thetaAP_def, ← hset, Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro n _
    by_cases h : n.Prime ∧ (n : ZMod 97) = r <;> simp [c, h]
  have hdiff : ∀ t ∈ Set.Icc 2 x, DifferentiableAt ℝ Real.log t :=
    fun t ht => Real.differentiableAt_log (by linarith [ht.1])
  have hint : IntegrableOn (deriv Real.log) (Set.Icc 2 x) := by
    rw [show deriv Real.log = (fun t : ℝ => t⁻¹) from funext Real.deriv_log]
    exact ((continuousOn_id : ContinuousOn id (Set.Icc (2 : ℝ) x)).inv₀ (fun t ht => show t ≠ 0 by linarith [ht.1])).integrableOn_Icc
  have h := sum_mul_eq_sub_integral_mul₁ c (f := Real.log)
    (by simp [c, Nat.not_prime_zero]) (by simp [c, Nat.not_prime_one]) x hdiff hint
  rw [htheta, ← intervalIntegral.integral_of_le hx] at h
  simpa only [hsum, Real.deriv_log, div_eq_mul_inv, mul_comm] using h

private theorem log_mul_logIntegral_sub_integral {x : ℝ} (hx : 2 ≤ x) :
    Real.log x * logIntegral x - (∫ t in 2..x, logIntegral t / t) = x - 2 := by
  have hli (t : ℝ) (ht : t ∈ Set.uIcc 2 x) : HasDerivAt logIntegral (Real.log t)⁻¹ t := by
    rw [uIcc_of_le hx] at ht
    exact TauCeti.Real.hasDerivAt_logIntegral (by linarith [ht.1])
  have hi : IntervalIntegrable (fun t => logIntegral t / t) volume 2 x := by
    apply ContinuousOn.intervalIntegrable
    have hc : ContinuousOn logIntegral (Set.uIcc 2 x) :=
      fun t ht => (hli t ht).continuousAt.continuousWithinAt
    exact hc.div continuousOn_id
      (fun t ht => by rw [uIcc_of_le hx] at ht; linarith [ht.1])
  have hderiv : ∀ t ∈ Set.uIcc 2 x, HasDerivAt (fun t => Real.log t * logIntegral t)
      (1 + logIntegral t / t) t := by
    intro t ht
    have ht₂ : 2 ≤ t := (uIcc_of_le hx ▸ ht).1
    have hl := (Real.log_pos (by linarith : 1 < t)).ne'
    convert (Real.hasDerivAt_log (by linarith : t ≠ 0)).mul (hli t ht) using 1
    rw [mul_inv_cancel₀ hl, add_comm, div_eq_mul_inv, mul_comm]
  have h := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv
    ((intervalIntegrable_const (c := (1 : ℝ))).add hi)
  rw [intervalIntegral.integral_add intervalIntegrable_const hi, intervalIntegral.integral_const,
    smul_eq_mul, mul_one, TauCeti.Real.logIntegral_two, mul_zero, sub_zero] at h
  linarith

private theorem abs_thetaAP_sub_linear_le {C x : ℝ} (hC : 0 ≤ C) (r : ZMod 97)
    (hx : 2 ≤ x)
    (h : ∀ t ≥ 2, |(primeCountAP 97 r t : ℝ) - logIntegral t / 96| ≤
      C * (Real.sqrt t * Real.log t)) :
    |thetaAP 97 r x - x / 96| ≤
      (C + 2 * C / Real.log 2 + 2 / (96 * Real.log 2 ^ 2)) * (Real.sqrt x * Real.log x ^ 2) := by
  let E (t : ℝ) := (primeCountAP 97 r t : ℝ) - logIntegral t / 96
  let g (t : ℝ) := C * Real.log x / Real.sqrt t
  have h₀ : 0 < Real.log 2 := Real.log_pos one_lt_two
  have hlog : Real.log 2 ≤ Real.log x := Real.log_le_log (by norm_num) hx
  have hlogx : 0 ≤ Real.log x := h₀.le.trans hlog
  have hli : ContinuousOn logIntegral (Set.uIcc 2 x) := by
    rw [uIcc_of_le hx]
    exact TauCeti.Real.differentiableOn_logIntegral.continuousOn.mono
      (fun t ht => show 1 < t by linarith [ht.1])
  have hI (t : ℝ) (ht : t ∈ Set.uIcc 2 x) : t ≠ 0 := by
    rw [uIcc_of_le hx] at ht
    linarith [ht.1]
  have hPmono : Monotone (fun t : ℝ => (primeCountAP 97 r t : ℝ)) :=
    fun _ _ h => Nat.cast_le.mpr (primeCountAP_mono 97 r h)
  have hP := hPmono.intervalIntegrable (μ := volume) (a := 2) (b := x)
  have hpinv : ContinuousOn (fun t : ℝ => t⁻¹) (Set.uIcc 2 x) := continuousOn_id.inv₀ hI
  have hL : IntervalIntegrable (fun t => logIntegral t / t) volume 2 x :=
    (hli.div continuousOn_id hI).intervalIntegrable
  have hE : IntervalIntegrable (fun t => E t / t) volume 2 x := by
    simpa only [E, div_eq_mul_inv] using
      (hP.sub (hli.div_const 96).intervalIntegrable).mul_continuousOn hpinv
  have hG : IntervalIntegrable g volume 2 x := by
    apply ContinuousOn.intervalIntegrable
    rw [uIcc_of_le hx]
    exact continuousOn_const.div Real.continuous_sqrt.continuousOn (fun t ht =>
      ne_of_gt (Real.sqrt_pos.2 (by linarith [ht.1])))
  have hsplit : (∫ t in 2..x, (primeCountAP 97 r t : ℝ) / t) =
      (∫ t in 2..x, E t / t) + (∫ t in 2..x, logIntegral t / t) / 96 := by
    rw [← intervalIntegral.integral_div, ← intervalIntegral.integral_add hE (hL.div_const 96)]
    refine intervalIntegral.integral_congr fun t ht => ?_
    dsimp only [E]
    ring
  have hInt : |∫ t in 2..x, E t / t| ≤ 2 * C * Real.sqrt x * Real.log x := by
    rw [← Real.norm_eq_abs]
    refine (intervalIntegral.norm_integral_le_integral_norm hx).trans
      ((intervalIntegral.integral_mono_on hx hE.norm hG (fun t ht => ?_)).trans ?_)
    · have ht₀ : 0 < t := by linarith [ht.1]
      have hs := Real.sqrt_pos.2 ht₀
      rw [Real.norm_eq_abs, abs_div, abs_of_pos ht₀]
      apply (div_le_iff₀ ht₀).2
      calc
        |E t| ≤ C * (Real.sqrt t * Real.log t) := h t ht.1
        _ ≤ C * (Real.sqrt t * Real.log x) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_left (Real.log_le_log ht₀ ht.2) (Real.sqrt_nonneg t)) hC
        _ = g t * t := by
          dsimp only [g]
          field_simp
          rw [Real.sq_sqrt ht₀.le]
          ring
    · have hcalc : (∫ t in 2..x, g t) =
          2 * C * Real.log x * Real.sqrt x - 2 * C * Real.log x * Real.sqrt 2 := by
        apply intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t =>
          2 * C * Real.log x * Real.sqrt t) _ hG
        intro t ht
        rw [uIcc_of_le hx] at ht
        have htpos : 0 < t := by linarith [ht.1]
        convert (Real.hasDerivAt_sqrt htpos.ne').const_mul (2 * C * Real.log x) using 1
        dsimp [g]
        field_simp
      rw [hcalc]
      linarith [mul_nonneg (show 0 ≤ 2 * C * Real.log x by positivity) (Real.sqrt_nonneg 2)]
  have he : thetaAP 97 r x - x / 96 =
      Real.log x * E x - (∫ t in 2..x, E t / t) - 2 / 96 := by
    rw [thetaAP_eq_primeCountAP_mul_log r hx, hsplit]
    have hmain := log_mul_logIntegral_sub_integral hx
    dsimp [E]
    linarith only [hmain]
  have hs : 1 ≤ Real.sqrt x := by simpa using Real.sqrt_le_sqrt (show 1 ≤ x by linarith)
  have hscale : Real.sqrt x * Real.log x ≤ Real.sqrt x * Real.log x ^ 2 / Real.log 2 := by
    apply (le_div_iff₀ h₀).2
    nlinarith only [mul_nonneg (sub_nonneg.mpr hlog)
      (mul_nonneg (Real.sqrt_nonneg x) hlogx)]
  have hscale₂ : 1 ≤ Real.sqrt x * Real.log x ^ 2 / Real.log 2 ^ 2 := by
    apply (le_div_iff₀ (by positivity)).2
    calc
      _ ≤ Real.log x ^ 2 := by simpa using pow_le_pow_left₀ h₀.le hlog (2 : ℕ)
      _ ≤ Real.sqrt x * Real.log x ^ 2 := le_mul_of_one_le_left (sq_nonneg _) hs
  rw [he]
  calc
    _ ≤ |Real.log x * E x| + |∫ t in 2..x, E t / t| + 2 / 96 := by
      refine (abs_sub _ _).trans ?_
      rw [abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2 / 96)]
      exact add_le_add (abs_sub _ _) le_rfl
    _ ≤ C * (Real.sqrt x * Real.log x ^ 2) + 2 * C * (Real.sqrt x * Real.log x) + 2 / 96 := by
      rw [abs_mul, abs_of_nonneg hlogx]
      have hb := mul_le_mul_of_nonneg_left (h x hx) hlogx
      have hb' := add_le_add hb hInt
      linarith only [hb']
    _ ≤ C * (Real.sqrt x * Real.log x ^ 2) +
        (2 * C) * (Real.sqrt x * Real.log x ^ 2 / Real.log 2) +
        (2 / 96) * (Real.sqrt x * Real.log x ^ 2 / Real.log 2 ^ 2) := by
      have ha := mul_le_mul_of_nonneg_left hscale (show 0 ≤ 2 * C by positivity)
      have hb := mul_le_mul_of_nonneg_left hscale₂ (show (0 : ℝ) ≤ 2 / 96 by norm_num)
      linarith only [ha, hb]
    _ = _ := by ring

/-- The converse transfer from the prime-count estimate at denominator one to
the compensated von Mangoldt estimates in all reduced classes. -/
theorem exists_abs_psiAP_sub_linear_le_of_primeDivisionCount
    (h : ∃ C > 0, ∀ r : ZMod 97, r ≠ 0 → ∀ x ≥ 2,
      |(primeDivisionCount 1 r x : ℝ) - logIntegral x / 96| ≤ C * (Real.sqrt x * Real.log x)) :
    ∃ C > 0, ∀ r : ZMod 97, r ≠ 0 → ∀ x ≥ 2,
      |psiAP 97 r x - x / 96| ≤ C * (Real.sqrt x * Real.log x ^ 2) := by
  obtain ⟨C, hC, hb⟩ := h
  let D := C + 2 * C / Real.log 2 + 2 / (96 * Real.log 2 ^ 2)
  let B := 2 * Real.log 4 / Real.log 2 ^ 2
  refine ⟨D + B, by dsimp [D, B]; positivity, fun r hr x hx => ?_⟩
  have hθ := abs_thetaAP_sub_linear_le hC.le r hx (fun t ht => by
    simpa only [primeDivisionCount_eq_primeCountAP 1 r one_ne_zero, one_mul] using hb r hr t ht)
  have hΨ : |psiAP 97 r x - thetaAP 97 r x| ≤ B * (Real.sqrt x * Real.log x ^ 2) := by
    rw [abs_of_nonneg (sub_nonneg.mpr (thetaAP_le_psiAP 97 r x))]
    simpa only [B, mul_assoc] using psiAP_sub_thetaAP_le r hx
  rw [show psiAP 97 r x - x / 96 =
    (psiAP 97 r x - thetaAP 97 r x) + (thetaAP 97 r x - x / 96) by ring]
  refine (abs_add_le _ _).trans ((add_le_add hΨ hθ).trans_eq ?_)
  dsimp only [D]
  ring

end Transformer.Grokking.FiniteRecovery
