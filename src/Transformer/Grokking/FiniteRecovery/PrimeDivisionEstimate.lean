module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision
import Mathlib.Analysis.SpecialFunctions.Sqrt
import TauCeti.NumberTheory.Chebyshev.PsiSubTheta

/-!
# Error estimates for prime numerators modulo 97

Lee, Corollary 1.1 and §5.2, passes from Chebyshev sums to
prime counts by partial summation. The analytic input here is an explicit bound
on the von Mangoldt sum for the residue class selected by the quotient.
-/

public section

open Asymptotics Filter Finset MeasureTheory Set
open scoped Chebyshev Interval
open TauCeti.Real (logIntegral)

namespace Transformer.Grokking.FiniteRecovery

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

private theorem abs_primeCountAP_sub_logIntegral_le (r : ZMod 97) {C x : ℝ}
    (hC : 0 ≤ C) (hx : 2 ≤ x)
    (hθ : ∀ t ≥ 2, |Chebyshev.thetaAP 97 r t - t / 96| ≤ C * Real.sqrt t * Real.log t ^ 2) :
    |(Chebyshev.primeCountAP 97 r x : ℝ) - logIntegral x / 96| ≤
      (C + (2 * C + 2 / (96 * Real.log 2)) / Real.log 2) * (Real.sqrt x * Real.log x) := by
  let E (t : ℝ) := Chebyshev.thetaAP 97 r t - t / 96
  have hx' : 1 < x := by linarith
  have hl : 0 < Real.log 2 := Real.log_pos one_lt_two
  have hlx : Real.log 2 ≤ Real.log x := Real.log_le_log (by norm_num) hx
  have hlogx := hl.trans_le hlx
  have hsx : 1 ≤ Real.sqrt x := by
    rw [← Real.sqrt_one]
    exact Real.sqrt_le_sqrt (by linarith)
  have hE : IntervalIntegrable (fun t => E t / (t * Real.log t ^ 2)) volume 2 x :=
    TauCeti.Real.intervalIntegrable_div_mul_log_sq one_lt_two hx'
      ((Chebyshev.thetaAP_mono 97 r).intervalIntegrable.sub
        ((continuous_id.div_const 96).intervalIntegrable 2 x))
  have hI : IntervalIntegrable (fun t : ℝ => C / Real.sqrt t) volume 2 x := by
    apply ContinuousOn.intervalIntegrable
    rw [uIcc_of_le hx]
    exact continuousOn_const.div Real.continuous_sqrt.continuousOn fun t ht =>
      ne_of_gt (Real.sqrt_pos.2 (by linarith [ht.1]))
  have hInt : |∫ t in 2..x, E t / (t * Real.log t ^ 2)| ≤ 2 * C * Real.sqrt x := by
    rw [← Real.norm_eq_abs]
    refine (intervalIntegral.norm_integral_le_integral_norm hx).trans
      ((intervalIntegral.integral_mono_on hx hE.norm hI ?_).trans ?_)
    · intro t ht
      have ht0 : 0 < t := by linarith [ht.1]
      have hs := Real.sqrt_pos.2 ht0
      have hlt : 0 < Real.log t := Real.log_pos (by linarith [ht.1])
      have hd := mul_pos ht0 (pow_pos hlt 2)
      rw [Real.norm_eq_abs, abs_div, abs_of_pos hd]
      apply (div_le_iff₀ hd).2
      calc |E t| ≤ C * Real.sqrt t * Real.log t ^ 2 := hθ t ht.1
        _ = (C / Real.sqrt t) * (t * Real.log t ^ 2) := by
          have he : t * Real.log t ^ 2 = (Real.sqrt t) ^ 2 * Real.log t ^ 2 := by
            rw [Real.sq_sqrt ht0.le]
          rw [he]
          field_simp
    · have hcalc : (∫ t in 2..x, C / Real.sqrt t) =
          2 * C * Real.sqrt x - 2 * C * Real.sqrt 2 := by
        refine intervalIntegral.integral_eq_sub_of_hasDerivAt
          (f := fun t => 2 * C * Real.sqrt t) ?_ hI
        intro t ht
        rw [uIcc_of_le hx] at ht
        have ht0 : 0 < t := by linarith [ht.1]
        have hs := (Real.sqrt_pos.2 ht0).ne'
        convert (Real.hasDerivAt_sqrt ht0.ne').const_mul (2 * C) using 1
        field_simp
      rw [hcalc]
      exact sub_le_self _ (by positivity)
  have hEnd : |E x / Real.log x| ≤ C * Real.sqrt x * Real.log x := by
    rw [abs_div, abs_of_pos hlogx, div_le_iff₀ hlogx]
    simpa only [pow_two, mul_assoc] using hθ x hx
  let k : ℝ := 2 / (96 * Real.log 2)
  have hk : 0 ≤ k := by dsimp [k]; positivity
  have hsmall : (2 * C + k) * Real.sqrt x ≤
      ((2 * C + k) / Real.log 2) * (Real.sqrt x * Real.log x) := by
    calc (2 * C + k) * Real.sqrt x =
          ((2 * C + k) / Real.log 2) * (Real.sqrt x * Real.log 2) := by field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hlx (Real.sqrt_nonneg x))
        (by positivity)
  rw [primeCountAP_sub_logIntegral_eq r hx]
  change |E x / Real.log x + (∫ t in 2..x, E t / (t * Real.log t ^ 2)) + k| ≤ _
  calc _ ≤ |E x / Real.log x| + |∫ t in 2..x, E t / (t * Real.log t ^ 2)| + k := by
        refine (abs_add_le _ _).trans ?_
        rw [abs_of_nonneg hk]
        gcongr
        exact abs_add_le _ _
    _ ≤ C * Real.sqrt x * Real.log x + 2 * C * Real.sqrt x + k := by linarith
    _ ≤ C * (Real.sqrt x * Real.log x) + (2 * C + k) * Real.sqrt x := by
      have := mul_le_mul_of_nonneg_left hsx hk
      linarith only [this, show C * Real.sqrt x * Real.log x = C * (Real.sqrt x * Real.log x) by ring,
        show (2 * C + k) * Real.sqrt x = 2 * C * Real.sqrt x + k * Real.sqrt x by ring]
    _ ≤ C * (Real.sqrt x * Real.log x) +
        ((2 * C + k) / Real.log 2) * (Real.sqrt x * Real.log x) := add_le_add le_rfl hsmall
    _ = _ := by dsimp [k]; ring

/-- The prime-power gap in any residue class is bounded by the gap of the
ordinary Chebyshev functions. See Lee, arXiv:2301.13457, Corollary 4.4. -/
theorem psiAP_sub_thetaAP_le (r : ZMod 97) {x : ℝ} (hx : 2 ≤ x) :
    Chebyshev.psiAP 97 r x - Chebyshev.thetaAP 97 r x ≤
      2 * Real.log 4 / Real.log 2 ^ 2 * Real.sqrt x * Real.log x ^ 2 := by
  have hgap : Chebyshev.psiAP 97 r x - Chebyshev.thetaAP 97 r x ≤ ψ x - θ x := by
    rw [← Chebyshev.sum_psiAP (q := 97) x, ← Chebyshev.sum_thetaAP (q := 97) x,
      ← Finset.sum_sub_distrib]
    exact Finset.single_le_sum
      (f := fun r : ZMod 97 => Chebyshev.psiAP 97 r x - Chebyshev.thetaAP 97 r x)
      (fun a _ => sub_nonneg.mpr (Chebyshev.thetaAP_le_psiAP 97 a x))
      (Finset.mem_univ r)
  have hp : x ^ ((1 : ℝ) / 3) ≤ Real.sqrt x := by
    rw [Real.sqrt_eq_rpow]
    exact Real.rpow_le_rpow_of_exponent_le (by linarith) (by norm_num)
  have hl : 0 < Real.log 2 := Real.log_pos one_lt_two
  have hu : 1 ≤ Real.log x / Real.log 2 :=
    (le_div_iff₀ hl).2 (by simpa using Real.log_le_log (by norm_num) hx)
  have hu₂ : Real.log x / Real.log 2 ≤ (Real.log x / Real.log 2) ^ 2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hu) (zero_le_one.trans hu)]
  have hmax : max (Real.log x / Real.log 2 - 2) 0 ≤ (Real.log x / Real.log 2) ^ 2 :=
    max_le ((sub_le_self _ (by norm_num)).trans hu₂) (sq_nonneg _)
  have hlarge : ψ x - θ x ≤ 2 * Real.log 4 / Real.log 2 ^ 2 * Real.sqrt x * Real.log x ^ 2 := by
    calc _ ≤ Real.log 4 * (Real.sqrt x + max (Real.log x / Real.log 2 - 2) 0 *
          x ^ ((1 : ℝ) / 3)) := Chebyshev.psi_sub_theta_le_log_four_mul (by linarith)
      _ ≤ Real.log 4 * ((Real.log x / Real.log 2) ^ 2 * Real.sqrt x +
            (Real.log x / Real.log 2) ^ 2 * Real.sqrt x) := by
          gcongr
          simpa using mul_le_mul_of_nonneg_right (hu.trans hu₂) (Real.sqrt_nonneg x)
      _ = _ := by rw [div_pow]; ring
  exact hgap.trans hlarge

/-- Lee, arXiv:2301.13457, Corollary 1.1. The residue-class von Mangoldt bound
`ψ(x; 97, r) = x / 96 + O(√x log² x)` gives the stated error for the number of
prime numerators. Removing prime powers and summing by parts are unconditional. -/
theorem exists_abs_primeDivisionCount_sub_logIntegral_le_of_psiAP
    (hψ : ∃ C > 0, ∀ r : ZMod 97, r ≠ 0 → ∀ x ≥ 2,
      |Chebyshev.psiAP 97 r x - x / 96| ≤ C * Real.sqrt x * Real.log x ^ 2) :
    ∃ C > 0, ∀ b q : ZMod 97, b ≠ 0 → q ≠ 0 → ∀ x ≥ 2,
      |(primeDivisionCount b q x : ℝ) - logIntegral x / 96| ≤
        C * (Real.sqrt x * Real.log x) := by
  obtain ⟨C, hC, hψ⟩ := hψ
  let D := C + 2 * Real.log 4 / Real.log 2 ^ 2
  have hD : 0 ≤ D := by dsimp [D]; positivity
  refine ⟨D + (2 * D + 2 / (96 * Real.log 2)) / Real.log 2,
    by dsimp [D]; positivity, fun b q hb hq x hx => ?_⟩
  have hθ (x : ℝ) (hx : 2 ≤ x) :
      |Chebyshev.thetaAP 97 (b * q) x - x / 96| ≤ D * Real.sqrt x * Real.log x ^ 2 := by
    have hnonneg := sub_nonneg.mpr (Chebyshev.thetaAP_le_psiAP (q := 97) (a := b * q) (x := x))
    calc _ ≤ |Chebyshev.psiAP 97 (b * q) x - x / 96| +
          (Chebyshev.psiAP 97 (b * q) x - Chebyshev.thetaAP 97 (b * q) x) := by
          have he : Chebyshev.thetaAP 97 (b * q) x - x / 96 =
              Chebyshev.psiAP 97 (b * q) x - x / 96 -
                (Chebyshev.psiAP 97 (b * q) x - Chebyshev.thetaAP 97 (b * q) x) := by ring
          rw [he, sub_eq_add_neg]
          exact (abs_add_le _ _).trans_eq (by rw [abs_neg, abs_of_nonneg hnonneg])
      _ ≤ _ := by
        dsimp [D]
        rw [add_mul, add_mul]
        exact add_le_add (hψ _ (mul_ne_zero hb hq) x hx) (psiAP_sub_thetaAP_le (b * q) hx)
  rw [primeDivisionCount_eq_primeCountAP b q hb]
  exact abs_primeCountAP_sub_logIntegral_le (b * q) hD hx hθ

/-- The prime-count asymptotic with the von Mangoldt estimate as input.
See Lee, arXiv:2301.13457, Corollary 1.1. -/
theorem primeDivisionCount_sub_logIntegral_isBigO_of_psiAP (b q : ZMod 97)
    (hb : b ≠ 0) (hq : q ≠ 0)
    (hψ : ∃ C > 0, ∀ r : ZMod 97, r ≠ 0 → ∀ x ≥ 2,
      |Chebyshev.psiAP 97 r x - x / 96| ≤ C * Real.sqrt x * Real.log x ^ 2) :
    (fun x : ℝ => (primeDivisionCount b q x : ℝ) - logIntegral x / 96) =O[atTop]
      (fun x => Real.sqrt x * Real.log x) := by
  obtain ⟨C, _, hC⟩ := exists_abs_primeDivisionCount_sub_logIntegral_le_of_psiAP hψ
  refine isBigO_iff.mpr ⟨C, (eventually_ge_atTop 2).mono fun x hx => ?_⟩
  have hscale := mul_nonneg (Real.sqrt_nonneg x) (Real.log_nonneg (by linarith))
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg hscale]
  exact hC b q hb hq x hx

end Transformer.Grokking.FiniteRecovery
