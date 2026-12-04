module

public import Transformer.Grokking.AdamW.PeriodicMomentDiscrepancy
public import Transformer.Grokking.AdamW.PeriodicMomentDerivative

/-!
# Mean adaptive direction from short-window energy

Source: `review/flat_spectrum.md`, *Lagged squared-gradient correlations*.
Average the retained-buffer identity before bounding its error. The
remaining short-window square expands into lagged products of the inputs.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Finset

/-- Finite summation commutes with the cycle mean. -/
theorem cycleMean_sum {ι : Type*} (p : ℕ) (s : Finset ι) (f : ℕ → ι → ℝ) :
    cycleMean p (fun t => ∑ j ∈ s, f t j) = ∑ j ∈ s, cycleMean p (fun t => f t j) := by
  simp only [cycleMean]
  rw [sum_comm, sum_div]

/-- The joint mean of two shifts depends only on the distance between them. -/
theorem cycleMean_mul_shifts {p : ℕ} {q : ℕ → ℝ} (hq : Function.Periodic q p) (j k : ℕ) :
    cycleMean p (fun t => q (t + j) * q (t + k)) =
      cycleMean p (fun t => q t * q (t + (j - k + (k - j)))) := by
  have h (a b : ℕ) (hab : a ≤ b) :
      cycleMean p (fun t => q (t + a) * q (t + b)) =
        cycleMean p (fun t => q t * q (t + (b - a))) := by
    let f (t : ℕ) := q t * q (t + (b - a))
    have hf : Function.Periodic f p := by
      intro t
      simp only [f, Nat.add_right_comm t p (b - a), hq t, hq (t + (b - a))]
    have hs : (fun t => q (t + a) * q (t + b)) = fun t => f (a + t) := by
      funext t
      dsimp only [f]
      rw [Nat.add_comm a t, Nat.add_assoc, Nat.add_sub_of_le hab]
    rw [hs, cycleMean_shift hf a]
  rcases le_total j k with hj | hk
  · simpa only [Nat.sub_eq_zero_of_le hj, Nat.zero_add] using h j k hj
  · simp_rw [mul_comm (q (_ + j)) (q (_ + k))]
    simpa only [Nat.sub_eq_zero_of_le hk, Nat.add_zero] using h k j hk

/-- Centering a lagged product subtracts the square of the common mean. -/
theorem cycleMean_centered_lag_product {p : ℕ} (hp : 0 < p) {g : ℕ → ℝ}
    (hg : Function.Periodic g p) (lag : ℕ) :
    let S := cycleMean p g
    cycleMean p (fun t => (g t - S) * (g (t + lag) - S)) =
      cycleMean p (fun t => g t * g (t + lag)) - S ^ 2 := by
  let S := cycleMean p g
  have hs : cycleMean p (fun t => g (t + lag)) = S := by
    simpa only [Nat.add_comm] using cycleMean_shift hg lag
  have he (t : ℕ) : (g t - S) * (g (t + lag) - S) =
      (g t * g (t + lag) - S * g t - S * g (t + lag)) + S ^ 2 := by ring
  change cycleMean p (fun t => (g t - S) * (g (t + lag) - S)) = _
  simp only [he, cycleMean_add, cycleMean_sub, cycleMean_mul_left, cycleMean_const hp, hs]
  change _ - S * S - S * S + S ^ 2 = _ - S ^ 2
  ring

/-- The mean-square output of a short zero-initialized buffer uses only
lagged products up to the window length minus one. -/
theorem cycleMean_window_moment_sq (beta : ℝ) {p : ℕ} {q : ℕ → ℝ}
    (hq : Function.Periodic q p) (L : ℕ) :
    let weight (j : ℕ) := (1 - beta) * beta ^ (L - 1 - j)
    cycleMean p (fun t => momentAt beta (fun j => q (t + j)) 0 L ^ 2) =
      ∑ j ∈ range L, ∑ k ∈ range L, (weight j * weight k) *
        cycleMean p (fun t => q t * q (t + (j - k + (k - j)))) := by
  let weight (j : ℕ) := (1 - beta) * beta ^ (L - 1 - j)
  have he (t : ℕ) : momentAt beta (fun j => q (t + j)) 0 L ^ 2 =
      ∑ j ∈ range L, ∑ k ∈ range L, (weight j * weight k) * (q (t + j) * q (t + k)) := by
    rw [momentAt_eq_input_sum, mul_zero, zero_add, pow_two, sum_mul]
    simp_rw [mul_sum]
    refine sum_congr rfl fun j _ => sum_congr rfl fun k _ => ?_
    dsimp only [weight]
    ring
  change _ = ∑ j ∈ range L, ∑ k ∈ range L, (weight j * weight k) *
    cycleMean p (fun t => q t * q (t + (j - k + (k - j))))
  simp only [he, cycleMean_sum, cycleMean_mul_left, cycleMean_mul_shifts hq]

/-- The mean absolute retained-buffer error is bounded by the short
window's RMS error after accounting for its discounted initial value. -/
theorem cycleMean_abs_periodicMoment_sub_const_le_window_rms
    {beta : ℝ} {p L : ℕ} (hp : 0 < p) (hL : 0 < L) (hb : 0 ≤ beta) (hb' : beta < 1)
    {g : ℕ → ℝ} (hg : Function.Periodic g p) (S : ℝ) :
    cycleMean p (fun t => |periodicMoment beta p g t - S|) ≤
      √(cycleMean p (fun t => momentAt beta (fun j => g (t + j) - S) 0 L ^ 2)) /
        (1 - beta ^ L) := by
  let v := periodicMoment beta p g
  let err (t : ℕ) := |v t - S|
  let window (t : ℕ) := momentAt beta (fun j => g (t + j) - S) 0 L
  have hsplit (t : ℕ) : v (t + L) - S = window t + beta ^ L * (v t - S) := by
    have h := moment_initial_difference beta (fun j => g (t + j) - S) (v t - S) 0 L
    rw [sub_zero] at h
    rw [periodicMoment_sub_const_after]
    exact eq_add_of_sub_eq' h
  have herr : Function.Periodic err p :=
    (periodicMoment_periodic beta p g hp hb hb' hg).comp (fun x => |x - S|)
  have he (t : ℕ) : err (t + L) ≤ |window t| + beta ^ L * err t := by
    change |v (t + L) - S| ≤ _
    rw [hsplit]
    refine (abs_add_le _ _).trans_eq ?_
    rw [abs_mul, abs_of_nonneg (pow_nonneg hb _)]
  have hs : cycleMean p (fun t => err (t + L)) = cycleMean p err := by
    simpa only [Nat.add_comm] using cycleMean_shift herr L
  have hm := cycleMean_mono (p := p) (fun t => he t)
  rw [hs, cycleMean_add, cycleMean_mul_left] at hm
  have hr := cycleMean_abs_le_sqrt hp window
  change cycleMean p err ≤ √(cycleMean p (fun t => window t ^ 2)) / (1 - beta ^ L)
  apply (le_div_iff₀ (sub_pos.mpr (pow_lt_one₀ hb hb' hL.ne'))).mpr
  linarith only [hm, hr]

/-- Mean-square short-window estimates control the mean native
adaptive direction relative to its RMS reference. -/
theorem abs_cycleMean_periodicDirection_sub_rms_le_of_window_energy
    {p L : ℕ} (hp : 0 < p) (hL : 0 < L) {g : ℕ → ℝ} (hper : Function.Periodic g p)
    (epsilon : ℝ) (he : 0 < epsilon) :
    let S := cycleMean p (fun k => g k ^ 2)
    let E := cycleMean p (fun t => momentAt (49 / 50) (fun k => g (t + k) ^ 2 - S) 0 L ^ 2)
    0 < S →
    |cycleMean p (periodicDirection (9 / 10) (49 / 50) epsilon p g) -
        cycleMean p g / (√S + epsilon)| ≤
      (17 / 10) * ((√E / (1 - (49 / 50 : ℝ) ^ L)) / √S) / (√S + epsilon) := by
  dsimp only
  intro hS
  let S := cycleMean p (fun k => g k ^ 2)
  let q (t : ℕ) := g t ^ 2
  let v := periodicMoment (49 / 50) p q
  have hq : Function.Periodic q p := hper.comp (fun x => x ^ 2)
  have hpv : Function.Periodic v p := periodicMoment_periodic _ p q hp (by norm_num) (by norm_num) hq
  have hs : cycleMean p (fun t => |v (t + 1) - S|) = cycleMean p (fun t => |v t - S|) := by
    have he : Function.Periodic (fun t => |v t - S|) p := fun t =>
      congrArg (fun x : ℝ => |x - S|) (hpv t)
    simpa only [Nat.add_comm] using cycleMean_shift he 1
  apply abs_cycleMean_periodicDirection_sub_rms_le_of_root_error epsilon he hp g hper
  refine (cycleMean_mono (p := p) (fun t => abs_sqrt_sub_sqrt_le_div_sqrt hS
    (periodicMoment_sq_nonneg g hp (by norm_num) (by norm_num) (t + 1)))).trans ?_
  change cycleMean p (fun t => |v (t + 1) - S| / √S) ≤ _
  rw [cycleMean_div_const, hs]
  exact div_le_div_of_nonneg_right
    (cycleMean_abs_periodicMoment_sub_const_le_window_rms hp hL (by norm_num) (by norm_num) hq S)
    (Real.sqrt_nonneg _)

example :
    cycleMean 2 (fun t => momentAt (49 / 50) (fun j => (((t + j) % 2 : ℕ) : ℝ) - 1 / 2) 0 2 ^ 2) =
      (1 / 5000 : ℝ) ^ 2 := by
  norm_num [cycleMean, sum_range_succ, momentAt]

end Transformer.Grokking.AdamW
