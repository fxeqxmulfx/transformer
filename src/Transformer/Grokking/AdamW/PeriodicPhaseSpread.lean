module

public import Transformer.Grokking.AdamW.PeriodicWindowEnergy
public import Transformer.Grokking.AdamW.PeriodicMomentDiscrepancy
public import Mathlib.Data.Finset.Max

/-!
# Detecting a spread between periodic first moments

Source: `review/flat_spectrum.md`, *Checking the phase comparison from batch correlations*.
If no first moment exceeds twice another, its variance is at most one
eighth of the squared mean. A short centered input window can disprove
that bound without evaluating every periodic moment.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Finset

private theorem cycleMean_variance_le_of_factorTwo {p : ℕ} (hp : 0 < p) {m : ℕ → ℝ}
    (hper : Function.Periodic m p) (hbound : ∀ r s, m r ≤ 2 * m s) :
    let μ := cycleMean p m
    cycleMean p (fun t => (m t - μ) ^ 2) ≤ μ ^ 2 / 8 := by
  let μ := cycleMean p m
  obtain ⟨j, _, hj⟩ := exists_min_image (range p) m (nonempty_range_iff.mpr hp.ne')
  let a := m j
  have ha (t : ℕ) : a ≤ m t := by
    rw [← hper.map_mod_nat t]
    exact hj _ (mem_range.mpr (Nat.mod_lt _ hp))
  have hpoint (t : ℕ) : m t ^ 2 ≤ 3 * a * m t - 2 * a ^ 2 := by
    nlinarith only [mul_nonneg (sub_nonneg.mpr (ha t)) (sub_nonneg.mpr (hbound t j))]
  have hmean := cycleMean_mono (p := p) hpoint
  rw [cycleMean_sub, cycleMean_mul_left, cycleMean_const hp] at hmean
  have hvar : cycleMean p (fun t => (m t - μ) ^ 2) = cycleMean p (fun t => m t ^ 2) - μ ^ 2 := by
    simpa only [pow_two, Nat.add_zero] using cycleMean_centered_lag_product hp hper 0
  change cycleMean p (fun t => (m t - μ) ^ 2) ≤ μ ^ 2 / 8
  change cycleMean p (fun t => m t ^ 2) ≤ 3 * a * μ - 2 * a ^ 2 at hmean
  rw [hvar]
  nlinarith only [hmean, sq_nonneg (a - 3 * μ / 4)]

/-- If the centered input window has more squared energy than a factor-two
range of first moments can support, two actual batch phases satisfy the
strict phase comparison. Both the window length and period can be arbitrary. -/
theorem exists_periodicMoment_factorTwo_of_window_energy {p L : ℕ} (hp : 0 < p) {beta : ℝ}
    (hb : 0 ≤ beta) (hb' : beta < 1) {g : ℕ → ℝ} (hper : Function.Periodic g p)
    (henergy : let μ := cycleMean p g
      (1 + beta ^ L) ^ 2 * μ ^ 2 <
        8 * cycleMean p (fun t => momentAt beta (fun j => g (t + j) - μ) 0 L ^ 2)) :
    ∃ r s : ℕ, 2 * periodicMoment beta p g (s + 1) < periodicMoment beta p g (r + 1) := by
  let μ := cycleMean p g
  let m := periodicMoment beta p g
  let d (t : ℕ) := m t - μ
  let b := beta ^ L
  have hm := periodicMoment_periodic beta p g hp hb hb' hper
  by_contra! hbad
  have hshift (t : ℕ) : m (t + p - 1 + 1) = m t := by
    rw [show t + p - 1 + 1 = t + p by omega]
    exact hm t
  have hvar := cycleMean_variance_le_of_factorTwo hp hm (fun r s => by
    have h := hbad (r + p - 1) (s + p - 1)
    change m (r + p - 1 + 1) ≤ 2 * m (s + p - 1 + 1) at h
    simpa only [hshift] using h)
  have hμ : cycleMean p m = μ := by
    calc
      _ = cycleMean p (fun t => m (1 + t)) := (cycleMean_shift hm 1).symm
      _ = μ := by simpa only [add_comm 1] using cycleMean_periodicMoment beta g hp hb hb' hper
  change cycleMean p (fun t => (m t - cycleMean p m) ^ 2) ≤ (cycleMean p m) ^ 2 / 8 at hvar
  rw [hμ] at hvar
  have hwindow (t : ℕ) : momentAt beta (fun j => g (t + j) - μ) 0 L = d (t + L) - b * d t := by
    have h := periodicMoment_sub_const_after beta μ p g t L
    have he := moment_initial_difference beta (fun j => g (t + j) - μ) (d t) 0 L
    simp only [sub_zero] at he
    change d (t + L) = momentAt beta (fun j => g (t + j) - μ) (d t) L at h
    rw [h]
    linarith only [he]
  have hb0 : 0 ≤ b := pow_nonneg hb _
  have hpoint (t : ℕ) : momentAt beta (fun j => g (t + j) - μ) 0 L ^ 2 ≤
      (1 + b) * (d (t + L) ^ 2 + b * d t ^ 2) := by
    rw [hwindow]
    nlinarith only [mul_nonneg hb0 (sq_nonneg (d (t + L) + d t))]
  have he := cycleMean_mono (p := p) hpoint
  have hdper : Function.Periodic (fun t => d t ^ 2) p := hm.comp (fun m => (m - μ) ^ 2)
  rw [cycleMean_mul_left, cycleMean_add, cycleMean_mul_left,
    show (fun t => d (t + L) ^ 2) = (fun t => d (L + t) ^ 2) by funext t; rw [Nat.add_comm],
    cycleMean_shift hdper L] at he
  have hupper : (1 + b) * (cycleMean p (fun t => d t ^ 2) + b * cycleMean p (fun t => d t ^ 2)) ≤
      (1 + b) ^ 2 * (μ ^ 2 / 8) := by
    calc
      _ = (1 + b) ^ 2 * cycleMean p (fun t => d t ^ 2) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hvar (sq_nonneg _)
  have ht := he.trans hupper
  change (1 + b) ^ 2 * μ ^ 2 < 8 * cycleMean p (fun t => momentAt beta (fun j => g (t + j) - μ) 0 L ^ 2) at henergy
  linarith only [henergy, ht]

example :
    let g (t : ℕ) : ℝ := if t % 2 = 0 then 1 else -1
    ∃ r s : ℕ, 2 * periodicMoment (9 / 10) 2 g (s + 1) < periodicMoment (9 / 10) 2 g (r + 1) := by
  let g (t : ℕ) : ℝ := if t % 2 = 0 then 1 else -1
  have hper : Function.Periodic g 2 := by intro t; simp only [g, Nat.add_mod_right]
  apply exists_periodicMoment_factorTwo_of_window_energy (L := 1) (by decide) (by norm_num) (by norm_num) hper
  have hmean : cycleMean 2 g = 0 := by norm_num [cycleMean, sum_range_succ, g]
  dsimp only
  rw [hmean]
  norm_num [cycleMean, momentAt, sum_range_succ, g]

end Transformer.Grokking.AdamW
