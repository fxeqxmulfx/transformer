module

public import Transformer.Grokking.AdamW.PeriodicWindowEnergy
public import Transformer.Grokking.AdamW.PeriodicWindowDerivative

/-!
# Bounding the adaptive mean from gradient pairs

Source: `review/flat_spectrum.md`, *Lagged squared-gradient correlations*.
Expand a squared gradient around the cycle mean. The linear part retains
the cancellation in short windows, while the quadratic part is bounded
by the input variance. Only pairs of ordinary gradients are needed.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Finset

/-- The difference between the frozen variance buffer and the mean
square separates into the filtered centered gradient and the filtered
square of that centered gradient. -/
theorem periodicMoment_sq_sub_mean_eq {p : ℕ} (hp : 0 < p) {beta : ℝ}
    (hb : 0 ≤ beta) (hb' : beta < 1) {g : ℕ → ℝ} (hg : Function.Periodic g p) (t : ℕ) :
    let G := cycleMean p g
    let S := cycleMean p (fun k => g k ^ 2)
    let V := S - G ^ 2
    periodicMoment beta p (fun k => g k ^ 2) t - S =
      2 * G * (periodicMoment beta p g t - G) +
        (periodicMoment beta p (fun k => (g k - G) ^ 2) t - V) := by
  let G := cycleMean p g
  let S := cycleMean p (fun k => g k ^ 2)
  let weight := periodicMomentWeight beta p
  have hsq : Function.Periodic (fun k => g k ^ 2) p := fun k =>
    congrArg (fun x : ℝ => x ^ 2) (hg k)
  have hcenter : Function.Periodic (fun k => (g k - G) ^ 2) p := fun k =>
    congrArg (fun x : ℝ => (x - G) ^ 2) (hg k)
  have hsum : ∑ k ∈ range p, weight k * g (t + k) ^ 2 =
      (2 * G) * (∑ k ∈ range p, weight k * g (t + k)) +
        (∑ k ∈ range p, weight k * (g (t + k) - G) ^ 2) -
          (∑ k ∈ range p, weight k) * G ^ 2 := by
    rw [mul_sum, sum_mul, ← sum_add_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  change periodicMoment beta p (fun k => g k ^ 2) t - S =
    2 * G * (periodicMoment beta p g t - G) +
      (periodicMoment beta p (fun k => (g k - G) ^ 2) t - (S - G ^ 2))
  rw [periodicMoment_eq_weighted_sum hp hb hb' hsq, periodicMoment_eq_weighted_sum hp hb hb' hg,
    periodicMoment_eq_weighted_sum hp hb hb' hcenter]
  change (∑ k ∈ range p, weight k * g (t + k) ^ 2) - S = _
  rw [hsum]
  have hone : ∑ k ∈ range p, weight k = 1 := sum_periodicMomentWeight_eq_one hp hb hb'
  rw [hone]
  ring

/-- Use an ordinary-gradient window energy and the input variance to
bound the native mean normalization error without fourth moments. -/
theorem abs_cycleMean_periodicDirection_sub_rms_le_of_pair_window_energy
    {p L : ℕ} (hp : 0 < p) (hL : 0 < L) {g : ℕ → ℝ} (hper : Function.Periodic g p)
    (epsilon : ℝ) (he : 0 < epsilon) :
    let G := cycleMean p g
    let S := cycleMean p (fun k => g k ^ 2)
    let V := S - G ^ 2
    let E := cycleMean p (fun t => momentAt (49 / 50) (fun k => g (t + k) - G) 0 L ^ 2)
    0 < S →
    |cycleMean p (periodicDirection (9 / 10) (49 / 50) epsilon p g) - G / (√S + epsilon)| ≤
      (17 / 10) * ((2 * |G| * (√E / (1 - (49 / 50 : ℝ) ^ L)) + 2 * V) / √S) /
        (√S + epsilon) := by
  dsimp only
  intro hS
  let G := cycleMean p g
  let S := cycleMean p (fun k => g k ^ 2)
  let V := S - G ^ 2
  let E := cycleMean p (fun t => momentAt (49 / 50) (fun k => g (t + k) - G) 0 L ^ 2)
  let m := periodicMoment (49 / 50) p g
  let v := periodicMoment (49 / 50) p (fun k => g k ^ 2)
  let r := periodicMoment (49 / 50) p (fun k => (g k - G) ^ 2)
  have hc : Function.Periodic (fun k => (g k - G) ^ 2) p := fun k =>
    congrArg (fun x : ℝ => (x - G) ^ 2) (hper k)
  have hV : cycleMean p (fun k => (g k - G) ^ 2) = V := by
    simpa only [Nat.add_zero, ← pow_two] using cycleMean_centered_lag_product hp hper 0
  have hV₀ : 0 ≤ V := by
    rw [← hV, cycleMean]
    exact div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)
  have hr : cycleMean p (fun t => r (t + 1)) = V :=
    (cycleMean_periodicMoment _ _ hp (by norm_num) (by norm_num) hc).trans hV
  have hstep (t : ℕ) : |v (t + 1) - S| ≤
      (2 * |G|) * |m (t + 1) - G| + (r (t + 1) + V) := by
    have h := periodicMoment_sq_sub_mean_eq hp (by norm_num : 0 ≤ (49 / 50 : ℝ))
      (by norm_num) hper (t + 1)
    change v (t + 1) - S = 2 * G * (m (t + 1) - G) + (r (t + 1) - V) at h
    rw [h]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul (2 * G), abs_mul 2, abs_of_nonneg (by norm_num : 0 ≤ (2 : ℝ))]
    apply add_le_add le_rfl
    have hr₀ : 0 ≤ r (t + 1) :=
      periodicMoment_sq_nonneg (fun k => g k - G) hp (by norm_num) (by norm_num) _
    exact (abs_sub_le (r (t + 1)) 0 V).trans_eq
      (by rw [sub_zero, zero_sub, abs_neg, abs_of_nonneg hr₀, abs_of_nonneg hV₀])
  have hm : cycleMean p (fun t => |m (t + 1) - G|) ≤ √E / (1 - (49 / 50 : ℝ) ^ L) := by
    have hmper : Function.Periodic m p :=
      periodicMoment_periodic _ p g hp (by norm_num) (by norm_num) hper
    have hperr : Function.Periodic (fun t => |m t - G|) p := fun t =>
      congrArg (fun x : ℝ => |x - G|) (hmper t)
    rw [show (fun t => |m (t + 1) - G|) = (fun t => |m (1 + t) - G|) by
      funext t; rw [Nat.add_comm], cycleMean_shift hperr 1]
    exact cycleMean_abs_periodicMoment_sub_const_le_window_rms hp hL (by norm_num) (by norm_num) hper G
  have hb := cycleMean_mono (p := p) hstep
  rw [cycleMean_add, cycleMean_mul_left, cycleMean_add, hr, cycleMean_const hp] at hb
  have hbound : cycleMean p (fun t => |v (t + 1) - S|) ≤
      2 * |G| * (√E / (1 - (49 / 50 : ℝ) ^ L)) + 2 * V := by
    linarith only [hb, mul_le_mul_of_nonneg_left hm (by positivity : 0 ≤ 2 * |G|)]
  apply abs_cycleMean_periodicDirection_sub_rms_le_of_root_error epsilon he hp g hper
  refine (cycleMean_mono (p := p) (fun t => abs_sqrt_sub_sqrt_le_div_sqrt hS
    (periodicMoment_sq_nonneg g hp (by norm_num) (by norm_num) (t + 1)))).trans ?_
  rw [cycleMean_div_const]
  exact div_le_div_of_nonneg_right hbound (Real.sqrt_nonneg _)

example (t : ℕ) := periodicMoment_sq_sub_mean_eq (p := 2) (by decide) (beta := 49 / 50)
  (by norm_num) (by norm_num) (g := fun _ => 1) (fun _ => rfl) t

end Transformer.Grokking.AdamW
