module

public import Transformer.Grokking.AdamW.PeriodicMean
public import Transformer.Grokking.AdamW.PeriodicDirection
public import Transformer.Grokking.AdamW.PeriodicTracking
public import Mathlib.Algebra.Order.Chebyshev

/-!
# Mean normalization on a frozen AdamW cycle

Source: `review/flat_spectrum.md`, *The adaptive mean from two input moments*.
The square root of the second-moment buffer is bounded below by filtering
the absolute gradient. Its dispersion controls the error made by using
one reference denominator for the mean direction.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Finset

private theorem cycleMean_add (p : ℕ) (f g : ℕ → ℝ) :
    cycleMean p (fun t => f t + g t) = cycleMean p f + cycleMean p g := by
  simp only [cycleMean, sum_add_distrib, add_div]

private theorem cycleMean_sub (p : ℕ) (f g : ℕ → ℝ) :
    cycleMean p (fun t => f t - g t) = cycleMean p f - cycleMean p g := by
  simp only [cycleMean, sum_sub_distrib, sub_div]

private theorem cycleMean_mul_left (p : ℕ) (c : ℝ) (g : ℕ → ℝ) :
    cycleMean p (fun t => c * g t) = c * cycleMean p g := by
  unfold cycleMean
  rw [← mul_sum, mul_div_assoc]

private theorem cycleMean_div_const (p : ℕ) (g : ℕ → ℝ) (c : ℝ) :
    cycleMean p (fun t => g t / c) = cycleMean p g / c := by
  rw [cycleMean, ← sum_div, cycleMean, div_div, div_div, mul_comm c]

private theorem cycleMean_const {p : ℕ} (hp : 0 < p) (c : ℝ) : cycleMean p (fun _ => c) = c := by
  simp only [cycleMean, sum_const, card_range, nsmul_eq_mul]
  exact mul_div_cancel_left₀ _ (Nat.cast_pos.mpr hp).ne'

private theorem cycleMean_mono {p : ℕ} {f g : ℕ → ℝ} (h : ∀ t, f t ≤ g t) :
    cycleMean p f ≤ cycleMean p g :=
  div_le_div_of_nonneg_right (sum_le_sum fun t _ => h t) (Nat.cast_nonneg p)

private theorem abs_cycleMean_le (p : ℕ) (g : ℕ → ℝ) :
    |cycleMean p g| ≤ cycleMean p (fun t => |g t|) := by
  simp only [cycleMean, abs_div, abs_of_nonneg (Nat.cast_nonneg p : 0 ≤ (p : ℝ))]
  exact div_le_div_of_nonneg_right (abs_sum_le_sum_abs g (range p)) (Nat.cast_nonneg p)

private theorem cycleMean_abs_le_sqrt {p : ℕ} (hp : 0 < p) (g : ℕ → ℝ) :
    cycleMean p (fun t => |g t|) ≤ √(cycleMean p (fun t => g t ^ 2)) := by
  have hp' : 0 < (p : ℝ) := Nat.cast_pos.mpr hp
  have hs := sq_sum_le_card_mul_sum_sq (s := range p) (f := fun t => |g t|)
  simp only [card_range, sq_abs] at hs
  apply Real.le_sqrt_of_sq_le
  simp only [cycleMean, div_pow]
  apply (div_le_iff₀ (sq_pos_of_pos hp')).mpr
  rw [show (∑ k ∈ range p, g k ^ 2) / (p : ℝ) * (p : ℝ) ^ 2 =
    (p : ℝ) * ∑ k ∈ range p, g k ^ 2 by field_simp]
  exact hs

/-- The mean root of the periodic variance buffer is at least the
mean absolute batch gradient. -/
theorem cycleMean_sqrt_periodicMoment_sq_ge {beta : ℝ} {p : ℕ} (g : ℕ → ℝ)
    (hp : 0 < p) (hb : 0 ≤ beta) (hβ : beta < 1) (hg : Function.Periodic g p) :
    cycleMean p (fun t => |g t|) ≤
      cycleMean p (fun t => √(periodicMoment beta p (fun k => g k ^ 2) (t + 1))) := by
  let v := periodicMoment beta p (fun k => g k ^ 2)
  let u (t : ℕ) := √(v t)
  have hv (t : ℕ) : 0 ≤ v t := periodicMoment_sq_nonneg g hp hb hβ t
  have hvper : Function.Periodic v p :=
    periodicMoment_periodic beta p _ hp hb hβ (fun t => congrArg (fun x : ℝ => x ^ 2) (hg t))
  have hs (t : ℕ) : u t ^ 2 = v t := Real.sq_sqrt (hv t)
  have hj (t : ℕ) : beta * u t + (1 - beta) * |g t| ≤ u (t + 1) := by
    have hn : 0 ≤ beta * u t + (1 - beta) * |g t| :=
      add_nonneg (mul_nonneg hb (Real.sqrt_nonneg (v t)))
      (mul_nonneg (sub_nonneg.mpr hβ.le) (abs_nonneg (g t)))
    apply (sq_le_sq₀ hn (Real.sqrt_nonneg _)).mp
    have hr : v (t + 1) = beta * v t + (1 - beta) * (g t) ^ 2 := rfl
    rw [hs, hr, ← hs t, ← sq_abs (g t)]
    nlinarith only [mul_nonneg (mul_nonneg hb (sub_nonneg.mpr hβ.le)) (sq_nonneg (u t - |g t|))]
  have hmean : cycleMean p (fun t => u (t + 1)) = cycleMean p u := by
    unfold cycleMean
    rw [sum_periodic_succ (fun t => congrArg Real.sqrt (hvper t))]
  have h := cycleMean_mono (p := p) hj
  rw [cycleMean_add, cycleMean_mul_left, cycleMean_mul_left, hmean] at h
  change _ ≤ cycleMean p (fun t => u (t + 1))
  rw [hmean]
  apply (mul_le_mul_iff_right₀ (sub_pos.mpr hβ)).mp
  linarith only [h]

/-- Bound the mean adaptive direction using the mean and mean square of
the periodic batch gradients, with any upper bound on the average
absolute change in the variance root. -/
theorem abs_cycleMean_periodicDirection_sub_rms_le_of_root_error (epsilon : ℝ) (heps : 0 < epsilon)
    {p : ℕ} (hp : 0 < p) (g : ℕ → ℝ) (hg : Function.Periodic g p) (D : ℝ) :
    let G := cycleMean p g
    let S := cycleMean p (fun k => g k ^ 2)
    let R := √S + epsilon
    cycleMean p (fun t => |√S - √(periodicMoment (49 / 50) p (fun k => g k ^ 2) (t + 1))|) ≤ D →
    |cycleMean p (periodicDirection (9 / 10) (49 / 50) epsilon p g) - G / R| ≤
      (17 / 10) * D / R := by
  dsimp only
  intro hD
  let R := √(cycleMean p (fun k => g k ^ 2)) + epsilon
  let d := periodicDirection (9 / 10) (49 / 50) epsilon p g
  let m (t : ℕ) := periodicMoment (9 / 10) p g (t + 1)
  let u (t : ℕ) := √(periodicMoment (49 / 50) p (fun k => g k ^ 2) (t + 1))
  have hR : 0 < R := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) heps
  have hm : cycleMean p m = cycleMean p g :=
    cycleMean_periodicMoment _ g hp (by norm_num) (by norm_num) hg
  have heq (t : ℕ) : d t - m t / R = d t * (R - epsilon - u t) / R := by
    have hD : 0 < u t + epsilon := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) heps
    have hmul : m t = d t * (u t + epsilon) := (div_mul_cancel₀ _ hD.ne').symm
    rw [hmul]
    apply (eq_div_iff hR.ne').mpr
    rw [sub_mul, div_mul_cancel₀ _ hR.ne']
    ring
  change |cycleMean p d - cycleMean p g / R| ≤ _
  rw [← hm, ← cycleMean_div_const, ← cycleMean_sub]
  simp only [heq]
  refine (abs_cycleMean_le p _).trans ?_
  have hterm (t : ℕ) : |d t * (R - epsilon - u t) / R| ≤
      (17 / 10) * |√(cycleMean p (fun k => g k ^ 2)) - u t| / R := by
    rw [abs_div, abs_mul, abs_of_pos hR, show R - epsilon = √(cycleMean p (fun k => g k ^ 2)) by
      exact add_sub_cancel_right _ _]
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right
      (periodic_original_direction_ceiling epsilon heps hp g hg t) (abs_nonneg _)) hR.le
  apply (cycleMean_mono (p := p) hterm).trans
  rw [cycleMean_div_const, cycleMean_mul_left]
  exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hD (by norm_num)) hR.le

/-- Bound the mean adaptive direction using the mean and mean square of
the periodic batch gradients. The bound also applies at zero mean square
and uses the native AdamW coefficients. -/
theorem abs_cycleMean_periodicDirection_sub_rms_le (epsilon : ℝ) (heps : 0 < epsilon)
    {p : ℕ} (hp : 0 < p) (g : ℕ → ℝ) (hg : Function.Periodic g p) :
    let G := cycleMean p g
    let S := cycleMean p (fun k => g k ^ 2)
    let R := √S + epsilon
    |cycleMean p (periodicDirection (9 / 10) (49 / 50) epsilon p g) - G / R| ≤
      (17 / 10) * √(2 * S - 2 * √S * |G|) / R := by
  dsimp only
  let G := cycleMean p g
  let S := cycleMean p (fun k => g k ^ 2)
  let v (t : ℕ) := periodicMoment (49 / 50) p (fun k => g k ^ 2) (t + 1)
  let u (t : ℕ) := √(v t)
  have hS : 0 ≤ S := div_nonneg (sum_nonneg fun k _ => sq_nonneg (g k)) (Nat.cast_nonneg p)
  have hv (t : ℕ) : 0 ≤ v t := periodicMoment_sq_nonneg g hp (by norm_num) (by norm_num) _
  have hg₂ : Function.Periodic (fun t => g t ^ 2) p := fun t => congrArg (fun x : ℝ => x ^ 2) (hg t)
  have hvar : cycleMean p v = S := cycleMean_periodicMoment _ _ hp (by norm_num) (by norm_num) hg₂
  have hu : |G| ≤ cycleMean p u :=
    (abs_cycleMean_le p g).trans (cycleMean_sqrt_periodicMoment_sq_ge g hp (by norm_num) (by norm_num) hg)
  have hdisp : cycleMean p (fun t => (√S - u t) ^ 2) ≤ 2 * S - 2 * √S * |G| := by
    have hsq (t : ℕ) : (√S - u t) ^ 2 = S + v t - (2 * √S) * u t := by
      have hs := Real.sq_sqrt (hv t)
      change u t ^ 2 = v t at hs
      nlinarith only [Real.sq_sqrt hS, hs]
    simp only [hsq, cycleMean_sub, cycleMean_add, cycleMean_const hp, cycleMean_mul_left, hvar]
    linarith only [mul_le_mul_of_nonneg_left hu (by positivity : 0 ≤ 2 * √S)]
  exact abs_cycleMean_periodicDirection_sub_rms_le_of_root_error epsilon heps hp g hg _
    ((cycleMean_abs_le_sqrt hp (fun t => √S - u t)).trans (Real.sqrt_le_sqrt hdisp))

example := abs_cycleMean_periodicDirection_sub_rms_le 1 (by norm_num) (p := 1)
  (by decide) (fun _ => 1) (fun _ => rfl)

end Transformer.Grokking.AdamW
