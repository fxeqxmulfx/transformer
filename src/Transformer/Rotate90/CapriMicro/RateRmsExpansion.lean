module

public import Transformer.Rotate90.CapriMicro.RateExpansion

/-!
# Finite right Taylor bounds for RMS normalization

Source: the positive-epsilon RMS normalization of mask 675.
The reciprocal square root has a rational error identity in the two
square roots. The radicand estimate can improve the denominator floor
beyond the fixed epsilon for a particular row and rate interval.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm.RateExpansion

open Landscape.Neural
open CapriMini (epsilon)

private theorem invSqrt_error {x y floor : ℝ} (hx : 0 < x) (hf : 0 < floor)
    (hfy : floor ≤ y) :
    |1 / y - (1 / x - (y ^ 2 - x ^ 2) / (2 * x ^ 3))| ≤
      (y ^ 2 - x ^ 2) ^ 2 * (1 / (x ^ 4 * floor)) := by
  have hy : 0 < y := hf.trans_le hfy
  have hxy : 0 < x + y := add_pos hx hy
  have hfactor : (y + 2 * x) / (2 * x ^ 3 * y * (x + y) ^ 2) ≤ 1 / (x ^ 4 * floor) := by
    apply (div_le_div_iff₀ (by positivity) (by positivity)).2
    have hstep : (y + 2 * x) * x ≤ 2 * (x + y) ^ 2 := by
      nlinarith only [mul_nonneg hx.le hy.le, sq_nonneg y]
    calc
      _ = x ^ 3 * (((y + 2 * x) * x) * floor) := by ring
      _ ≤ x ^ 3 * (2 * (x + y) ^ 2 * y) :=
        mul_le_mul_of_nonneg_left
          (mul_le_mul hstep hfy hf.le (by positivity)) (by positivity)
      _ = _ := by ring
  have heq : 1 / y - (1 / x - (y ^ 2 - x ^ 2) / (2 * x ^ 3)) =
      (y ^ 2 - x ^ 2) ^ 2 * ((y + 2 * x) / (2 * x ^ 3 * y * (x + y) ^ 2)) := by
    field_simp [hx.ne', hy.ne', hxy.ne']
    ring
  rw [heq, abs_of_nonneg (by positivity)]
  exact mul_le_mul_of_nonneg_left hfactor (sq_nonneg _)

/-- A bound on absolute change divided by the rate on the interval. -/
def drift (stop : ℝ) (x : RateExpansion) : ℝ := |x.slope| + stop * x.error

theorem abs_change_le {t stop u : ℝ} {x : RateExpansion}
    (ht : 0 ≤ t) (hle : t ≤ stop) (hx : x.Contains t u) :
    |u - x.value| ≤ t * drift stop x := by
  have herr := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hle hx.1) ht
  rw [show u - x.value = (u - (x.value + t * x.slope)) + t * x.slope by ring]
  have hadd : |t * x.slope| = t * |x.slope| := by rw [abs_mul, abs_of_nonneg ht]
  refine (abs_add_le ..).trans ((add_le_add hx.2 hadd.le).trans ?_)
  unfold drift
  nlinarith only [herr]

/-- A lower bound on the actual radicand throughout the rate interval. -/
def radicandFloor (stop eps : ℝ) (r : RateExpansion) : ℝ :=
  max eps (r.value - stop * drift stop r)

/-- The expansion of the reciprocal square root, using a positive
floor for the whole interval and the actual square root at zero. -/
noncomputable def invSqrt (stop eps : ℝ) (r : RateExpansion) : RateExpansion :=
  let x := Real.sqrt r.value
  ⟨1 / x, -r.slope / (2 * x ^ 3),
    r.error / (2 * x ^ 3) + drift stop r ^ 2 / (x ^ 4 * Real.sqrt (radicandFloor stop eps r))⟩

theorem contains_invSqrt {t stop eps s : ℝ} {r : RateExpansion}
    (ht : 0 ≤ t) (hle : t ≤ stop) (heps : 0 < eps) (hr : eps ≤ r.value)
    (hs : eps ≤ s) (hc : r.Contains t s) : (invSqrt stop eps r).Contains t (1 / Real.sqrt s) := by
  let x := Real.sqrt r.value
  let y := Real.sqrt s
  let floor := Real.sqrt (radicandFloor stop eps r)
  have hx : 0 < x := Real.sqrt_pos.mpr (heps.trans_le hr)
  have hf : 0 < floor := Real.sqrt_pos.mpr (heps.trans_le (le_max_left ..))
  have hD : 0 ≤ drift stop r := add_nonneg (abs_nonneg _) (mul_nonneg (ht.trans hle) hc.1)
  have hchange := abs_change_le ht hle hc
  have hfs : floor ≤ y := by
    apply Real.sqrt_le_sqrt
    refine max_le hs ?_
    have hbound := mul_le_mul_of_nonneg_right hle hD
    linarith only [neg_abs_le (s - r.value), hchange, hbound]
  have hden : 0 < 2 * x ^ 3 := by positivity
  have hd : 0 < x ^ 4 * floor := by positivity
  refine ⟨add_nonneg (div_nonneg hc.1 hden.le) (div_nonneg (sq_nonneg _) hd.le), ?_⟩
  have htaylor := invSqrt_error hx hf hfs
  rw [show y ^ 2 = s from Real.sq_sqrt (heps.trans_le hs).le,
    show x ^ 2 = r.value from Real.sq_sqrt (heps.trans_le hr).le] at htaylor
  have hrs := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg _) hchange 2)
    (show 0 ≤ 1 / (x ^ 4 * floor) by positivity)
  rw [sq_abs] at hrs
  have hlinear :
      |(1 / x - (s - r.value) / (2 * x ^ 3)) - (1 / x + t * (-r.slope / (2 * x ^ 3)))| ≤
        t ^ 2 * (r.error / (2 * x ^ 3)) := by
    rw [show (1 / x - (s - r.value) / (2 * x ^ 3)) - (1 / x + t * (-r.slope / (2 * x ^ 3))) =
      -(s - (r.value + t * r.slope)) / (2 * x ^ 3) by ring,
      abs_div, abs_neg, abs_of_pos hden, ← mul_div_assoc]
    exact div_le_div_of_nonneg_right hc.2 hden.le
  change |1 / y - (1 / x + t * (-r.slope / (2 * x ^ 3)))| ≤
    t ^ 2 * (r.error / (2 * x ^ 3) + drift stop r ^ 2 / (x ^ 4 * floor))
  refine (abs_sub_le _ (1 / x - (s - r.value) / (2 * x ^ 3)) _).trans
    ((add_le_add (htaylor.trans hrs) hlinear).trans_eq ?_)
  ring

/-- The radicand in the native RMS formula. -/
noncomputable def rmsRadicand {I : Type*} [Fintype I] (stop : ℝ) (x : I → RateExpansion) : RateExpansion :=
  add (affine epsilon 0) (scale ((Fintype.card I : ℝ)⁻¹) (sum fun j => mul stop (x j) (x j)))

/-- Normalize each coordinate using the same estimated inverse RMS. -/
noncomputable def rms {I : Type*} [Fintype I] (stop : ℝ) (x : I → RateExpansion) (i : I) :
    RateExpansion :=
  mul stop (x i) (invSqrt stop epsilon (rmsRadicand stop x))

theorem contains_rms {I : Type*} [Fintype I] {t stop : ℝ} {x : I → RateExpansion}
    {u : I → ℝ} (ht : 0 ≤ t) (hle : t ≤ stop) (h : ∀ i, (x i).Contains t (u i)) (i : I) :
    (rms stop x i).Contains t (rmsNorm epsilon u i) := by
  have hr : epsilon ≤ (rmsRadicand stop x).value := by
    change epsilon ≤ epsilon + (Fintype.card I : ℝ)⁻¹ * ∑ j, (x j).value * (x j).value
    rw [show (Fintype.card I : ℝ)⁻¹ * (∑ j, (x j).value * (x j).value) =
      meanSquare (fun j => (x j).value) by simp only [meanSquare, div_eq_inv_mul, pow_two]]
    exact le_add_of_nonneg_right (meanSquare_nonneg _)
  have hs : epsilon ≤ epsilon + meanSquare u := le_add_of_nonneg_right (meanSquare_nonneg _)
  have hc : (rmsRadicand stop x).Contains t (epsilon + meanSquare u) := by
    unfold rmsRadicand
    simpa only [meanSquare, div_eq_inv_mul, pow_two, mul_zero, add_zero] using
      contains_add (contains_affine epsilon 0 t)
        (contains_scale ((Fintype.card I : ℝ)⁻¹) (contains_sum fun j => contains_mul ht hle (h j) (h j)))
  simpa only [rms, rmsNorm, div_eq_mul_inv, one_mul] using
    contains_mul ht hle (h i) (contains_invSqrt ht hle (by norm_num [epsilon]) hr hs hc)

example (t : ℝ) (ht : 0 ≤ t) :
    (rms t (fun _ : Fin 1 => affine 1 2) 0).Contains
      t (rmsNorm epsilon (fun _ : Fin 1 => 1 + t * 2) 0) :=
  contains_rms ht le_rfl (fun _ => contains_affine ..) 0

end Transformer.Rotate90.CapriMicro.CapriNorm.RateExpansion
