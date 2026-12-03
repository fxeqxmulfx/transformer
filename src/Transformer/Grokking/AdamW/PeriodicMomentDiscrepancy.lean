module

public import Transformer.Grokking.AdamW.PeriodicWindowDirection
public import Transformer.Grokking.AdamW.PeriodicMeanDirection

/-!
# Periodic moments from bounded cumulative discrepancies

Source: `review/flat_spectrum.md`, *Short-window discrepancy of squared gradients*.
Summation by parts lets signed cancellations in an input window bound
its exponential average. This yields an error bound for a periodic
moment using input windows of a chosen length.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Finset

/-- A zero-initialized moment of a window is bounded by the largest
absolute plain suffix sum times the new-gradient share. -/
theorem abs_momentAt_le_of_suffix_sums (beta : ℝ) (hb : 0 ≤ beta) (hb' : beta ≤ 1)
    (q : ℕ → ℝ) (L : ℕ) (D : ℝ)
    (hD : ∀ j ≤ L, |∑ k ∈ range (L - j), q (j + k)| ≤ D) :
    |momentAt beta q 0 L| ≤ (1 - beta) * D := by
  let tail (j : ℕ) := ∑ k ∈ range (L - j), q (j + k)
  let shifted (j : ℕ) := momentAt beta q 0 j + (1 - beta) * tail j
  have hr (j : ℕ) (hj : j < L) : tail j = tail (j + 1) + q j := by
    dsimp only [tail]
    rw [show L - j = (L - (j + 1)) + 1 by omega, sum_range_succ']
    simp only [Nat.add_zero, ← Nat.add_assoc, Nat.add_right_comm]
  have hshift (j : ℕ) (hj : j < L) :
      shifted (j + 1) = beta * shifted j + (1 - beta) * ((1 - beta) * tail j) := by
    unfold shifted
    rw [momentAt, hr j hj]
    ring
  have h (j : ℕ) (hj : j ≤ L) : |shifted j| ≤ (1 - beta) * D := by
    induction j with
    | zero =>
      simp only [shifted, momentAt, zero_add, abs_mul, abs_of_nonneg (sub_nonneg.mpr hb')]
      exact mul_le_mul_of_nonneg_left (hD 0 (Nat.zero_le _)) (sub_nonneg.mpr hb')
    | succ j ih =>
      have he := ih (Nat.le_of_succ_le hj)
      have ht : |(1 - beta) * tail j| ≤ (1 - beta) * D := by
        rw [abs_mul, abs_of_nonneg (sub_nonneg.mpr hb')]
        exact mul_le_mul_of_nonneg_left (hD j (Nat.le_of_succ_le hj)) (sub_nonneg.mpr hb')
      rw [hshift j (Nat.lt_of_succ_le hj)]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul beta, abs_mul (1 - beta), abs_of_nonneg hb, abs_of_nonneg (sub_nonneg.mpr hb')]
      linarith only [mul_le_mul_of_nonneg_left he hb,
        mul_le_mul_of_nonneg_left ht (sub_nonneg.mpr hb')]
  simpa only [shifted, tail, Nat.sub_self, range_zero, sum_empty, mul_zero, add_zero] using h L le_rfl

/-- Centering the inputs and retained state commutes with the moment update. -/
theorem periodicMoment_sub_const_after (beta S : ℝ) (p : ℕ) (g : ℕ → ℝ)
    (start L : ℕ) :
    periodicMoment beta p g (start + L) - S =
      momentAt beta (fun j => g (start + j) - S) (periodicMoment beta p g start - S) L := by
  induction L with
  | zero => rfl
  | succ L ih =>
    rw [← Nat.add_assoc]
    change beta * periodicMoment beta p g (start + L) + (1 - beta) * g (start + L) - S =
      beta * momentAt beta (fun j => g (start + j) - S) (periodicMoment beta p g start - S) L +
        (1 - beta) * (g (start + L) - S)
    rw [← ih]
    ring

/-- A bound on the signed input discrepancy over any interval of at
most `L` updates bounds the periodic moment's pointwise deviation.
The period length affects which input windows occur. -/
theorem abs_periodicMoment_sub_const_le_of_interval_sums {beta : ℝ} {p L : ℕ} {g : ℕ → ℝ}
    (hp : 0 < p) (hL : 0 < L) (hb : 0 ≤ beta) (hb' : beta < 1) (hper : Function.Periodic g p)
    (S D : ℝ) (hD : ∀ start n, n ≤ L → |∑ j ∈ range n, (g (start + j) - S)| ≤ D)
    (t : ℕ) :
    |periodicMoment beta p g t - S| ≤ (1 - beta) * D / (1 - beta ^ L) := by
  let v := periodicMoment beta p g
  let error (j : ℕ) := |v j - S|
  have hne : (range p).Nonempty := nonempty_range_iff.mpr hp.ne'
  let M := (range p).sup' hne error
  have heper : Function.Periodic error p :=
    (periodicMoment_periodic beta p g hp hb hb' hper).comp (fun x => |x - S|)
  have hmax (j : ℕ) : error j ≤ M := by
    rw [← heper.map_mod_nat j]
    exact le_sup' error (mem_range.mpr (Nat.mod_lt _ hp))
  have hstep (j : ℕ) : error (j + 1) ≤ beta ^ L * M + (1 - beta) * D := by
    let start := periodicWindowStart p j L
    let q (k : ℕ) := g (start + k) - S
    have hsame : v (start + L) = v (j + 1) := by
      rw [periodicWindowStart_add_length hp]
      exact (periodicMoment_periodic beta p g hp hb hb' hper).nat_mul L (j + 1)
    have hsmall : |momentAt beta q 0 L| ≤ (1 - beta) * D := by
      apply abs_momentAt_le_of_suffix_sums beta hb hb'.le
      intro a _
      simpa only [q, ← Nat.add_assoc] using hD (start + a) (L - a) (Nat.sub_le _ _)
    have hsplit : v (start + L) - S = momentAt beta q 0 L + beta ^ L * (v start - S) := by
      have h := moment_initial_difference beta q (v start - S) 0 L
      rw [sub_zero] at h
      rw [periodicMoment_sub_const_after]
      exact eq_add_of_sub_eq' h
    change |v (j + 1) - S| ≤ _
    rw [← hsame, hsplit]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_of_nonneg (pow_nonneg hb _)]
    linarith only [hsmall, mul_le_mul_of_nonneg_left (hmax start) (pow_nonneg hb L)]
  have hzero : error 0 = error p := by simpa only [Nat.zero_add] using (heper 0).symm
  have hM : M ≤ beta ^ L * M + (1 - beta) * D := by
    apply sup'_le
    intro j _
    cases j with
    | zero =>
      obtain ⟨k, hk⟩ := Nat.exists_eq_succ_of_ne_zero hp.ne'
      rw [hzero, hk]
      exact hstep k
    | succ j => exact hstep j
  apply (hmax t).trans
  apply (le_div_iff₀ (sub_pos.mpr (pow_lt_one₀ hb hb' hL.ne'))).mpr
  linarith only [hM]

example (t : ℕ) :
    |periodicMoment (49 / 50) 2 (fun _ => 1) t - 1| ≤ 0 := by
  simpa only [mul_zero, zero_div] using abs_periodicMoment_sub_const_le_of_interval_sums
    (p := 2) (L := 2) (g := fun _ => 1) (by decide) (by decide) (by norm_num) (by norm_num)
    (fun _ => rfl) 1 0
    (by intro _ _ _; simp only [sub_self, sum_const_zero, abs_zero, le_refl]) t

/-- The variance error controls its root error linearly at a positive reference. -/
theorem abs_sqrt_sub_sqrt_le_div_sqrt {S v : ℝ} (hS : 0 < S) (hv : 0 ≤ v) :
    |√S - √v| ≤ |v - S| / √S := by
  have hden : 0 < √S := Real.sqrt_pos.mpr hS
  have hfactor : (√S - √v) * (√S + √v) = S - v := by
    nlinarith only [Real.sq_sqrt hS.le, Real.sq_sqrt hv]
  have hprod : |√S - √v| * (√S + √v) = |v - S| := by
    rw [abs_sub_comm v S, ← hfactor, abs_mul, abs_of_nonneg (by positivity : 0 ≤ √S + √v)]
  apply (le_div_iff₀ hden).mpr
  calc
    _ ≤ |√S - √v| * (√S + √v) :=
      mul_le_mul_of_nonneg_left (le_add_of_nonneg_right (Real.sqrt_nonneg _)) (abs_nonneg _)
    _ = |v - S| := hprod

/-- Short-interval cancellation of squared gradients tightens the mean
adaptive direction bound around the same RMS reference. At positive
mean square the bound is linear in the interval discrepancy. -/
theorem abs_cycleMean_periodicDirection_sub_rms_le_of_interval_squares
    {p L : ℕ} (hp : 0 < p) (hL : 0 < L) {g : ℕ → ℝ} (hper : Function.Periodic g p)
    (epsilon : ℝ) (heps : 0 < epsilon) (D : ℝ) :
    let G := cycleMean p g
    let S := cycleMean p (fun k => g k ^ 2)
    let E := (1 - (49 / 50 : ℝ)) * D / (1 - (49 / 50 : ℝ) ^ L)
    0 < S → (∀ start n, n ≤ L → |∑ j ∈ range n, (g (start + j) ^ 2 - S)| ≤ D) →
    |cycleMean p (periodicDirection (9 / 10) (49 / 50) epsilon p g) - G / (√S + epsilon)| ≤
      (17 / 10) * (E / √S) / (√S + epsilon) := by
  dsimp only
  intro hS hD
  let S := cycleMean p (fun k => g k ^ 2)
  let E := (1 - (49 / 50 : ℝ)) * D / (1 - (49 / 50 : ℝ) ^ L)
  let v (t : ℕ) := periodicMoment (49 / 50) p (fun k => g k ^ 2) (t + 1)
  have hroot (t : ℕ) : |√S - √(v t)| ≤ E / √S := by
    have hvariance : |v t - S| ≤ E := abs_periodicMoment_sub_const_le_of_interval_sums
      hp hL (by norm_num) (by norm_num) (fun j => congrArg (fun x : ℝ => x ^ 2) (hper j))
      S D hD (t + 1)
    have hv : 0 ≤ v t := periodicMoment_sq_nonneg g hp (by norm_num) (by norm_num) _
    exact (abs_sqrt_sub_sqrt_le_div_sqrt hS hv).trans
      (div_le_div_of_nonneg_right hvariance (Real.sqrt_nonneg _))
  apply abs_cycleMean_periodicDirection_sub_rms_le_of_root_error epsilon heps hp g hper
  have hp' : 0 < (p : ℝ) := Nat.cast_pos.mpr hp
  change (∑ j ∈ range p, |√S - √(v j)|) / p ≤ E / √S
  calc
    _ ≤ (∑ _k ∈ range p, E / √S) / p :=
      div_le_div_of_nonneg_right (sum_le_sum fun j _ => hroot j) hp'.le
    _ = _ := by
      simp only [sum_const, card_range, nsmul_eq_mul]
      exact mul_div_cancel_left₀ _ hp'.ne'

example :
    let g (j : ℕ) : ℝ := if j % 2 = 0 then 1 else -1
    cycleMean 2 (periodicDirection (9 / 10) (49 / 50) (1 / 100000000) 2 g) = 0 := by
  intro g
  have hper : Function.Periodic g 2 := by
    intro t
    simp only [g, Nat.add_mod_right]
  have hsq (j : ℕ) : g j ^ 2 = 1 := by
    dsimp only [g]
    split_ifs <;> norm_num
  have hS : cycleMean 2 (fun j => g j ^ 2) = 1 := by
    norm_num [cycleMean, hsq]
  have hG : cycleMean 2 g = 0 := by norm_num [cycleMean, g, sum_range_succ]
  have h := abs_cycleMean_periodicDirection_sub_rms_le_of_interval_squares
    (L := 2) (by decide) (by decide) hper (1 / 100000000) (by norm_num) 0
    (by rw [hS]; norm_num) (by
      intro _ _ _
      rw [hS]
      simp only [hsq, sub_self, sum_const_zero, abs_zero, le_refl])
  simp only [hG, zero_div, sub_zero, mul_zero, abs_nonpos_iff] at h
  exact h

end Transformer.Grokking.AdamW
