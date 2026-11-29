module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.ZeroCount
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.ZeroWeights
public import TauCeti.Analysis.Complex.Hadamard.Riesz
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import TauCeti.Analysis.Meromorphic.Divisor

/-!
# Differences of first Riesz zero series on the critical line

For a zero on the critical line, differentiation controls the increment of
`y^ρ` for small `‖ρ‖`. The two endpoint values control it for large `‖ρ‖`.
Together with the dyadic zero count this gives the square-root error for
the unsmoothed sum.
-/

public section

open Complex ComplexConjugate Set TauCeti

namespace Transformer.Grokking.FiniteRecovery

/-- The linear combination of adjacent first Riesz values that removes the smoothing. -/
@[expose] noncomputable def rieszDifference (f : ℝ → ℂ) (x : ℝ) : ℂ :=
  (x : ℂ) * (f (x + 1) - f x) - f x

private theorem norm_cpow_difference_le {z : ℂ} (hz : z.re = 1 / 2) {x : ℝ} (hx : 0 < x) :
    ‖((x + 1 : ℝ) : ℂ) ^ z - (x : ℂ) ^ z‖ ≤ ‖z‖ / Real.sqrt x := by
  have hz₀ : z ≠ 0 := by rintro rfl; norm_num at hz
  have hd (y : ℝ) (hy : y ∈ Icc x (x + 1)) :
      HasDerivWithinAt (fun t : ℝ => (t : ℂ) ^ z) (z * (y : ℂ) ^ (z - 1)) (Icc x (x + 1)) y :=
    (hasDerivAt_ofReal_cpow_const (hx.trans_le hy.1).ne' hz₀).hasDerivWithinAt
  have hb (y : ℝ) (hy : y ∈ Icc x (x + 1)) :
      ‖z * (y : ℂ) ^ (z - 1)‖ ≤ ‖z‖ / Real.sqrt x := by
    rw [norm_mul, norm_cpow_eq_rpow_re_of_pos (hx.trans_le hy.1),
      sub_re, one_re, hz, show (1 / 2 : ℝ) - 1 = -(1 / 2) by norm_num,
      Real.rpow_neg (hx.trans_le hy.1).le, ← Real.sqrt_eq_rpow, div_eq_mul_inv]
    exact mul_le_mul_of_nonneg_left (inv_anti₀ (Real.sqrt_pos.2 hx) (Real.sqrt_le_sqrt hy.1))
      (norm_nonneg z)
  have h := (convex_Icc x (x + 1)).norm_image_sub_le_of_norm_hasDerivWithin_le hd hb
    (show x ∈ Icc x (x + 1) by simp) (show x + 1 ∈ Icc x (x + 1) by simp)
  simpa only [add_sub_cancel_left, norm_one, mul_one] using h

private theorem norm_rieszDifference_cpow_le {z : ℂ} (hz : z.re = 1 / 2) {x : ℝ}
    (hx : 2 ≤ x) :
    ‖rieszDifference (fun y : ℝ => (y : ℂ) ^ z) x‖ ≤
      Real.sqrt x * min (3 * ‖z‖) (4 * x) := by
  have hx₀ : 0 < x := by linarith
  have hx₁ : 0 < x + 1 := by linarith
  have hz₁ : 1 / 2 ≤ ‖z‖ := hz ▸ re_le_norm z
  have hs := Real.sq_sqrt hx₀.le
  have hs₀ := Real.sqrt_pos.2 hx₀
  have hxval : ‖(x : ℂ) ^ z‖ = Real.sqrt x := by
    rw [norm_cpow_eq_rpow_re_of_pos hx₀, hz, Real.sqrt_eq_rpow]
  have hxval' : ‖((x + 1 : ℝ) : ℂ) ^ z‖ ≤ 2 * Real.sqrt x := by
    rw [norm_cpow_eq_rpow_re_of_pos hx₁, hz, ← Real.sqrt_eq_rpow]
    have hs' := Real.sq_sqrt hx₁.le
    nlinarith [Real.sqrt_nonneg (x + 1)]
  rw [mul_min_of_nonneg _ _ hs₀.le]
  refine (norm_sub_le _ _).trans ?_
  rw [norm_mul, norm_real, Real.norm_eq_abs, abs_of_pos hx₀, hxval]
  apply le_min
  · have hdiv : x * (‖z‖ / Real.sqrt x) = Real.sqrt x * ‖z‖ := by
      field_simp
      exact hs.symm
    have h := mul_le_mul_of_nonneg_left (norm_cpow_difference_le hz hx₀) hx₀.le
    rw [hdiv] at h
    nlinarith [mul_nonneg hs₀.le (show 0 ≤ 2 * ‖z‖ - 1 by linarith)]
  · have h := mul_le_mul_of_nonneg_left
      ((norm_sub_le ((↑(x + 1) : ℂ) ^ z) ((x : ℂ) ^ z)).trans
        (add_le_add hxval' hxval.le)) hx₀.le
    nlinarith [mul_nonneg hs₀.le (show 0 ≤ x - 1 by linarith)]

private theorem norm_rieszCoefficient {f : ℂ → ℂ} (hf : Differentiable ℂ f)
    (ρ : (MeromorphicOn.divisor f univ).support) (hz : (ρ : ℂ).re = 1 / 2) :
    ‖((MeromorphicOn.divisor f univ ρ).toNat : ℂ) / (ρ * (1 - ρ))‖ =
      (MeromorphicOn.divisor f univ ρ : ℝ) / ‖(ρ : ℂ)‖ ^ 2 := by
  have he : (1 : ℂ) - ρ = conj (ρ : ℂ) := by
    apply Complex.ext
    · simp [hz]; norm_num
    · simp
  have hd := MeromorphicOn.AnalyticOnNhd.divisor_nonneg (U := univ)
    (fun z _ => hf.analyticAt z) ρ
  rw [norm_div, norm_mul, he, norm_conj, Complex.norm_natCast, ← pow_two]
  congr 1
  exact_mod_cast Int.toNat_of_nonneg hd

/-- Critical-line zeros give the `√x log² x` estimate for the first Riesz difference.
The weighted zero count is Jensen's estimate with the completed L-function growth bound.
This is the Riesz version of the zero-sum estimate in Lee, arXiv:2301.13457, §4. -/
theorem exists_norm_rieszDifference_zeroSeries_le {f : ℂ → ℂ} (hf : Differentiable ℂ f)
    (h₀ : f 0 ≠ 0) {C : ℝ} (hC : 0 < C)
    (hg : ∀ z, ‖f z‖ ≤ Real.exp (C * (1 + ‖z‖) * Real.log (2 + ‖z‖)))
    (hline : ∀ z, f z = 0 → z.re = 1 / 2) :
    ∃ B > 0, ∀ x ≥ 2, ‖rieszDifference (rieszZeroSeries f) x‖ ≤
      B * Real.sqrt x * Real.log x ^ 2 := by
  let S := (MeromorphicOn.divisor f univ).support
  let r (ρ : S) := 2 * ‖(ρ : ℂ)‖
  let w (ρ : S) : ℝ := MeromorphicOn.divisor f univ ρ
  have hρ (ρ : S) : (ρ : ℂ).re = 1 / 2 :=
    hline ρ ((hf.analyticAt _).apply_eq_zero_of_divisor_ne_zero ρ.prop)
  have hr (ρ : S) : 1 ≤ r ρ := by
    dsimp [r]
    linarith [re_le_norm (ρ : ℂ), hρ ρ]
  have hw (ρ : S) : 0 ≤ w ρ := by
    dsimp [w]
    exact_mod_cast MeromorphicOn.AnalyticOnNhd.divisor_nonneg (U := univ)
      (fun z _ => hf.analyticAt z) ρ
  have hfin (R : ℝ) : {ρ : S | r ρ ≤ R}.Finite :=
    (MeromorphicOn.divisor_norm_sublevel_finite f (R / 2)).subset (fun {ρ} h => by
      change r ρ ≤ R at h
      rw [Set.mem_ofPred_eq]
      dsimp [r] at h
      linarith)
  obtain ⟨D, hD, hc⟩ := exists_dyadic_divisor_count_le hf h₀ hC hg
  refine ⟨16 * (64 * D / Real.log 2 ^ 2), by positivity, fun x hx => ?_⟩
  obtain ⟨hs, hb⟩ := summable_and_tsum_weighted_min_le r w hr hw hfin hD hc hx
  let c (ρ : S) : ℂ := ((MeromorphicOn.divisor f univ ρ).toNat : ℂ) / (ρ * (1 - ρ))
  let term (y : ℝ) (ρ : S) : ℂ := c ρ * (y : ℂ) ^ (ρ : ℂ)
  let a (ρ : S) := (x : ℂ) * (term (x + 1) ρ - term x ρ) - term x ρ
  have ha (ρ : S) : ‖a ρ‖ ≤ (16 * Real.sqrt x) * (w ρ * min (r ρ)⁻¹ (x / (r ρ) ^ 2)) := by
    have hr₀ : 0 < r ρ := zero_lt_one.trans_le (hr ρ)
    have hnorm : ‖c ρ‖ = 4 * w ρ / (r ρ) ^ 2 := by
      rw [norm_rieszCoefficient hf ρ (hρ ρ)]
      dsimp [r, w]
      ring
    have he : a ρ = c ρ * rieszDifference (fun y : ℝ => (y : ℂ) ^ (ρ : ℂ)) x := by
      dsimp [a, term, rieszDifference]
      ring
    rw [he, norm_mul, hnorm]
    refine (mul_le_mul_of_nonneg_left (norm_rieszDifference_cpow_le (hρ ρ) hx)
      (by positivity [hw ρ])).trans ?_
    let p := 4 * w ρ / (r ρ) ^ 2 * Real.sqrt x
    let q := 16 * Real.sqrt x * w ρ
    have hp : 0 ≤ p := by dsimp [p]; positivity [hw ρ]
    have hq : 0 ≤ q := by dsimp [q]; positivity [hw ρ]
    rw [← mul_assoc, show (16 * Real.sqrt x) * (w ρ * min (r ρ)⁻¹ (x / (r ρ) ^ 2)) =
        q * min (r ρ)⁻¹ (x / (r ρ) ^ 2) from by dsimp [q]; ring]
    change p * min (3 * ‖(ρ : ℂ)‖) (4 * x) ≤ q * min (r ρ)⁻¹ (x / (r ρ) ^ 2)
    rw [mul_min_of_nonneg _ _ hp, mul_min_of_nonneg _ _ hq]
    apply min_le_min
    · dsimp [p, q]
      have hn : ‖(ρ : ℂ)‖ = r ρ / 2 := by dsimp [r]; ring
      rw [hn]
      field_simp [hr₀.ne']
      nlinarith only [hw ρ]
    · exact le_of_eq (by dsimp [p, q]; ring)
  have has : Summable (fun ρ => ‖a ρ‖) :=
    (hs.mul_left _).of_nonneg_of_le (fun _ => norm_nonneg _) ha
  have hord := orderLE_one_of_norm_le_exp_mul_log hg
  have hsum (y : ℝ) (hy : 1 ≤ y) : Summable (term y) :=
    (hord.summable_norm_rieszZeroSeries hf (by norm_num) (fun _ hz => (hline _ hz).le) hy).of_norm
  have hbase := hsum x (by linarith)
  have hplus := hsum (x + 1) (by linarith)
  have he : (∑' ρ, a ρ) = rieszDifference (rieszZeroSeries f) x := by
    dsimp only [a]
    rw [Summable.tsum_sub ((hplus.sub hbase).mul_left _) hbase,
      tsum_mul_left, Summable.tsum_sub hplus hbase,
      rieszDifference, rieszZeroSeries_def, rieszZeroSeries_def]
  rw [← he]
  calc
    _ ≤ ∑' ρ, ‖a ρ‖ := norm_tsum_le_tsum_norm has
    _ ≤ ∑' ρ, (16 * Real.sqrt x) * (w ρ * min (r ρ)⁻¹ (x / (r ρ) ^ 2)) :=
      has.tsum_le_tsum ha (hs.mul_left _)
    _ ≤ _ := by
      rw [tsum_mul_left]
      convert mul_le_mul_of_nonneg_left hb (show 0 ≤ 16 * Real.sqrt x by positivity) using 1
      ring

example := exists_norm_rieszDifference_zeroSeries_le (f := fun _ => (1 : ℂ))
  (by fun_prop) one_ne_zero (C := 1) (by norm_num)
  (fun z => by
    have hl : 0 ≤ Real.log (2 + ‖z‖) := Real.log_nonneg (by linarith [norm_nonneg z])
    rw [norm_one]
    apply Real.one_le_exp
    positivity)
  (fun _ hz => (one_ne_zero hz).elim)

end Transformer.Grokking.FiniteRecovery
