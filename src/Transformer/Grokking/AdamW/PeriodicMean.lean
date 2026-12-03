module

public import Transformer.Grokking.AdamW.PeriodicMoments
public import Mathlib.Algebra.BigOperators.Ring.Finset

/-!
# Mean raw AdamW buffers on a cycle

Source: `review/flat_spectrum.md`, *Moment means from permutation orbits*.
Over a full period the two shifted sums of a periodic buffer agree.
Summing its update equates its mean to the mean of its input.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Finset

/-- Mean of a scalar stream over the given number of updates. -/
noncomputable def cycleMean (len : ℕ) (g : ℕ → ℝ) : ℝ :=
  (∑ k ∈ range len, g k) / len

private theorem sum_mul_blocks (g : ℕ → ℝ) (p n : ℕ) :
    (∑ k ∈ range (n * p), g k) = ∑ b ∈ range n, ∑ r ∈ range p, g (b * p + r) := by
  induction n with
  | zero => simp
  | succ n ih => rw [Nat.succ_mul, sum_range_add, ih, sum_range_succ]

/-- A cycle mean can first average the repeats at each position in the
block. -/
theorem cycleMean_blocks (g : ℕ → ℝ) (n p : ℕ) :
    cycleMean (n * p) g =
      (∑ r ∈ range p, cycleMean n (fun k => g (k * p + r))) / p := by
  unfold cycleMean
  rw [sum_mul_blocks, sum_comm, ← sum_div, div_div, Nat.cast_mul]

/-- Averaging over a positive multiple of a period preserves the mean. -/
theorem cycleMean_eq_of_period_dvd {g : ℕ → ℝ} {d n : ℕ} (hper : Function.Periodic g d)
    (hdiv : d ∣ n) (hn : 0 < n) : cycleMean n g = cycleMean d g := by
  obtain ⟨k, rfl⟩ := hdiv
  have hk : 0 < k := Nat.pos_of_mul_pos_left hn
  have hk' : (k : ℝ) ≠ 0 := by exact_mod_cast hk.ne'
  rw [Nat.mul_comm d k, cycleMean_blocks, cycleMean]
  have he (r : ℕ) : cycleMean k (fun a => g (a * d + r)) = g r := by
    have hh (a : ℕ) : g (a * d + r) = g r := by
      rw [Nat.add_comm]
      exact (hper.nat_mul a) r
    simp only [cycleMean, hh, sum_const, card_range, nsmul_eq_mul]
    field_simp [hk']
  simp only [he]

/-- The post-update values of a periodic moment have the mean of their
input. Apply this to gradients for the first buffer and to squared
batch gradients for the second. -/
theorem cycleMean_periodicMoment (beta : ℝ) {p : ℕ} (g : ℕ → ℝ)
    (hp : 0 < p) (hb : 0 ≤ beta) (hβ : beta < 1) (hg : Function.Periodic g p) :
    cycleMean p (fun t => periodicMoment beta p g (t + 1)) = cycleMean p g := by
  let m := periodicMoment beta p g
  have hs : (∑ k ∈ range p, m (k + 1)) = ∑ k ∈ range p, m k := by
    have he := (sum_range_succ' m p).symm.trans (sum_range_succ m p)
    have h0 : m p = m 0 := by
      simpa only [Nat.zero_add] using periodicMoment_periodic beta p g hp hb hβ hg 0
    rw [h0] at he
    exact add_right_cancel he
  have hrec (t : ℕ) : m (t + 1) = beta * m t + (1 - beta) * g t := rfl
  have hsum : (∑ k ∈ range p, m (k + 1)) =
      beta * (∑ k ∈ range p, m k) + (1 - beta) * (∑ k ∈ range p, g k) := by
    simp only [hrec, sum_add_distrib, mul_sum]
  rw [hs] at hsum
  have hf : (1 - beta) * ((∑ k ∈ range p, m k) - ∑ k ∈ range p, g k) = 0 :=
    by linarith only [hsum]
  have he := (mul_eq_zero.mp hf).resolve_left (sub_pos.mpr hβ).ne'
  change (∑ k ∈ range p, m (k + 1)) / p = _
  rw [hs, sub_eq_zero.mp he]
  rfl

example := cycleMean_periodicMoment (1 / 2) (p := 2) (fun _ => 3) (by decide)
  (by norm_num) (by norm_num) (fun _ => rfl)

end Transformer.Grokking.AdamW
