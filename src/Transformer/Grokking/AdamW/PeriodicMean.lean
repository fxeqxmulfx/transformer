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

open Filter Finset

/-- Mean of a scalar stream over the given number of updates. -/
noncomputable def cycleMean (len : ℕ) (g : ℕ → ℝ) : ℝ :=
  (∑ k ∈ range len, g k) / len

/-- Finite cycle means preserve sums. -/
theorem cycleMean_add (p : ℕ) (f g : ℕ → ℝ) :
    cycleMean p (fun t => f t + g t) = cycleMean p f + cycleMean p g := by
  simp only [cycleMean, sum_add_distrib, add_div]

/-- Finite cycle means preserve differences. -/
theorem cycleMean_sub (p : ℕ) (f g : ℕ → ℝ) :
    cycleMean p (fun t => f t - g t) = cycleMean p f - cycleMean p g := by
  simp only [cycleMean, sum_sub_distrib, sub_div]

/-- A constant scalar can be taken outside the cycle mean. -/
theorem cycleMean_mul_left (p : ℕ) (c : ℝ) (g : ℕ → ℝ) :
    cycleMean p (fun t => c * g t) = c * cycleMean p g := by
  unfold cycleMean
  rw [← mul_sum, mul_div_assoc]

/-- Pointwise bounds are preserved by the cycle mean. -/
theorem cycleMean_mono {p : ℕ} {f g : ℕ → ℝ} (h : ∀ t, f t ≤ g t) :
    cycleMean p f ≤ cycleMean p g :=
  div_le_div_of_nonneg_right (sum_le_sum fun t _ => h t) (Nat.cast_nonneg p)

/-- The mean of a constant over a nonempty cycle is the same constant. -/
theorem cycleMean_const {p : ℕ} (hp : 0 < p) (c : ℝ) : cycleMean p (fun _ => c) = c := by
  simp only [cycleMean, sum_const, card_range, nsmul_eq_mul]
  exact mul_div_cancel_left₀ _ (Nat.cast_pos.mpr hp).ne'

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

/-- A shift by one preserves the sum over a full period. -/
theorem sum_periodic_succ {g : ℕ → ℝ} {p : ℕ} (hg : Function.Periodic g p) :
    (∑ k ∈ range p, g (k + 1)) = ∑ k ∈ range p, g k := by
  have he := (sum_range_succ' g p).symm.trans (sum_range_succ g p)
  have h0 : g p = g 0 := by simpa only [Nat.zero_add] using hg 0
  rw [h0] at he
  exact add_right_cancel he

/-- The mean of a full cycle is independent of its starting update. -/
theorem cycleMean_shift {g : ℕ → ℝ} {p : ℕ} (hg : Function.Periodic g p) (start : ℕ) :
    cycleMean p (fun t => g (start + t)) = cycleMean p g := by
  induction start with
  | zero => simp only [Nat.zero_add]
  | succ a ih =>
    have ha : Function.Periodic (fun t => g (a + t)) p := by
      intro t
      change g (a + (t + p)) = g (a + t)
      rw [← Nat.add_assoc, hg]
    have he (t : ℕ) : a + 1 + t = a + (t + 1) := by omega
    change cycleMean p (fun t => g (a + 1 + t)) = _
    simp only [he, cycleMean, sum_periodic_succ ha]
    exact ih

/-- Two periodic descriptions of the same eventual stream have the
same full-cycle mean, even when their period lengths differ. -/
theorem cycleMean_eq_of_eventuallyEq_periodic {f g : ℕ → ℝ} {p q : ℕ}
    (hp : 0 < p) (hq : 0 < q)
    (hf : Function.Periodic f p) (hg : Function.Periodic g q) (heq : f =ᶠ[atTop] g) :
    cycleMean p f = cycleMean q g := by
  obtain ⟨a, ha⟩ := eventually_atTop.mp heq
  have hf' : Function.Periodic f (q * p) := hf.nat_mul q
  have hg' : Function.Periodic g (q * p) := by
    rw [Nat.mul_comm q p]
    exact hg.nat_mul p
  have hpos := Nat.mul_pos hq hp
  have he : f = g := by
    funext t
    have hle : a ≤ t + a * (q * p) :=
      (Nat.le_mul_of_pos_right a hpos).trans (Nat.le_add_left _ _)
    exact ((hf'.nat_mul a t).symm.trans (ha _ hle)).trans (hg'.nat_mul a t)
  calc
    _ = cycleMean (q * p) f := (cycleMean_eq_of_period_dvd hf (Nat.dvd_mul_left p q) hpos).symm
    _ = cycleMean (q * p) g := congrArg (cycleMean (q * p)) he
    _ = _ := cycleMean_eq_of_period_dvd hg (Nat.dvd_mul_right q p) hpos

/-- The post-update values of a periodic moment have the mean of their
input. Apply this to gradients for the first buffer and to squared
batch gradients for the second. -/
theorem cycleMean_periodicMoment (beta : ℝ) {p : ℕ} (g : ℕ → ℝ)
    (hp : 0 < p) (hb : 0 ≤ beta) (hβ : beta < 1) (hg : Function.Periodic g p) :
    cycleMean p (fun t => periodicMoment beta p g (t + 1)) = cycleMean p g := by
  let m := periodicMoment beta p g
  have hs : (∑ k ∈ range p, m (k + 1)) = ∑ k ∈ range p, m k :=
    sum_periodic_succ (periodicMoment_periodic beta p g hp hb hβ hg)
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
