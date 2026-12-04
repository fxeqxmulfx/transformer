module

public import Transformer.Grokking.AdamW.PeriodicMomentDerivative

/-!
# Prescribing the first moment over two signed periods

Source: `review/flat_spectrum.md`, *Canceling the incoming moment over two periods*.
Positive inverse scales in the first period and negative inverse scales in
the second cancel the inherited periodic moment column by column. Small
coefficient changes then prescribe a signed combination of the inputs.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Finset

/-- Inverse weight scales. The second period cancels the first period
and the incoming periodic moment before adding the control. -/
noncomputable def signedPeriodScale (β : ℝ) (p : ℕ) (coeff : ℕ → ℝ) (size : ℝ) (j : ℕ) : ℝ :=
  if j < p then (j : ℝ) + 1 else
    -(β ^ p) * ((j - p : ℕ) + 1 : ℝ) - (β ^ p) ^ 2 / (1 - β ^ p) + size * coeff (j - p)

/-- In each phase, the contribution from the two periods and the
inherited moment leaves exactly the prescribed signed coefficient. -/
theorem momentAt_signedPeriodScale {β : ℝ} (hβ : 0 < β) (hβ' : β < 1)
    {p : ℕ} (hp : 0 < p) {g : ℕ → ℝ} (hg : Function.Periodic g p) (coeff : ℕ → ℝ) (size : ℝ) :
    momentAt β (fun j => signedPeriodScale β p coeff size j * g j) (periodicMoment β p g 0) (p + p) =
      size * ∑ j ∈ range p, ((1 - β) * β ^ (p - 1 - j)) * coeff j * g j := by
  let alpha := signedPeriodScale β p coeff size
  let weight (j : ℕ) := (1 - β) * β ^ (p - 1 - j)
  have hden : 1 - β ^ p ≠ 0 := (sub_pos.mpr (pow_lt_one₀ hβ.le hβ' hp.ne')).ne'
  have hbefore : periodicMoment β p g 0 = ∑ j ∈ range p, (weight j / (1 - β ^ p)) * g j := by
    rw [periodicMoment_eq_weighted_sum hp hβ.le hβ' hg]
    simp only [periodicMomentWeight, weight, zero_add]
  change momentAt β (fun j => alpha j * g j) (periodicMoment β p g 0) (p + p) = _
  rw [moment_continue, momentAt_eq_input_sum, momentAt_eq_input_sum, hbefore]
  change β ^ p *
      (β ^ p * (∑ j ∈ range p, (weight j / (1 - β ^ p)) * g j) +
        ∑ j ∈ range p, weight j * (alpha j * g j)) +
        ∑ j ∈ range p, weight j * (alpha (p + j) * g (p + j)) =
      size * ∑ j ∈ range p, weight j * coeff j * g j
  rw [mul_add]
  simp_rw [mul_sum]
  rw [← sum_add_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun j hj => ?_
  have hjp := mem_range.mp hj
  have hleft : alpha j = (j : ℝ) + 1 := ite_eq_left hjp
  have hright : alpha (p + j) =
      -(β ^ p) * ((j : ℝ) + 1) - (β ^ p) ^ 2 / (1 - β ^ p) + size * coeff j := by
    simp only [alpha, signedPeriodScale, show ¬ p + j < p by omega, ite_false, Nat.add_sub_cancel_left]
  have hgj : g (p + j) = g j := by rw [Nat.add_comm, hg j]
  rw [hleft, hright, hgj]
  field_simp [hden]
  ring

/-- A positive control size can prescribe arbitrary signed coefficients
while every successive inverse-scale ratio gives a positive decay rate. -/
theorem exists_signedPeriodScale_legal {β : ℝ} (hβ : 0 < β) (hβ' : β < 1)
    {p : ℕ} (hp : 0 < p) (coeff : ℕ → ℝ) :
    ∃ size > (0 : ℝ),
      (∀ j < p + p, signedPeriodScale β p coeff size j ≠ 0) ∧
      (∀ j : ℕ, j + 1 < p + p →
        signedPeriodScale β p coeff size j / signedPeriodScale β p coeff size (j + 1) < 1) := by
  let bound : ℝ := 1 + ∑ j ∈ range p, |coeff j|
  let size := β ^ p / (4 * bound)
  let alpha := signedPeriodScale β p coeff size
  have hbound : 0 < bound := add_pos_of_pos_of_nonneg one_pos (sum_nonneg fun _ _ => abs_nonneg _)
  have hb : 0 < β ^ p := pow_pos hβ _
  have hsize : 0 < size := div_pos hb (by positivity)
  have hbase : 0 ≤ (β ^ p) ^ 2 / (1 - β ^ p) :=
    div_nonneg (sq_nonneg _) (sub_nonneg.mpr (pow_lt_one₀ hβ.le hβ' hp.ne').le)
  have habs (j : ℕ) (hj : j < p) : |size * coeff j| ≤ β ^ p / 4 := by
    rw [abs_mul, abs_of_pos hsize]
    have hs : |coeff j| ≤ ∑ k ∈ range p, |coeff k| :=
      single_le_sum (fun k _ => abs_nonneg (coeff k)) (mem_range.mpr hj)
    have hsmall : |coeff j| ≤ bound := by dsimp only [bound]; linarith only [hs]
    calc
      size * |coeff j| ≤ size * bound := mul_le_mul_of_nonneg_left hsmall hsize.le
      _ = β ^ p / 4 := by dsimp only [size]; field_simp [hbound.ne']
  have hleft {j : ℕ} (hj : j < p) : alpha j = (j : ℝ) + 1 := ite_eq_left hj
  have hright (j : ℕ) : alpha (p + j) =
      -(β ^ p) * ((j : ℝ) + 1) - (β ^ p) ^ 2 / (1 - β ^ p) + size * coeff j := by
    simp only [alpha, signedPeriodScale, show ¬ p + j < p by omega, ite_false, Nat.add_sub_cancel_left]
  have hneg {j : ℕ} (hj : j < p) : alpha (p + j) < 0 := by
    rw [hright]
    have hj' : 0 ≤ (j : ℝ) := Nat.cast_nonneg _
    nlinarith only [hb, hbase, mul_nonneg hb.le hj', (abs_le.mp (habs j hj)).2]
  refine ⟨size, hsize, ?_, ?_⟩
  · intro j hj
    change alpha j ≠ 0
    by_cases h : j < p
    · rw [hleft h]
      positivity
    · rw [show j = p + (j - p) by omega]
      exact (hneg (by omega)).ne
  · intro j hj
    change alpha j / alpha (j + 1) < 1
    by_cases h : j + 1 < p
    · rw [hleft (by omega), hleft h, div_lt_one (by positivity)]
      push_cast
      linarith
    · by_cases hj' : j < p
      · have hp' : j + 1 = p + 0 := by omega
        rw [hp', hleft hj']
        exact (div_nonpos_of_nonneg_of_nonpos (by positivity) (hneg hp).le).trans_lt one_pos
      · let k := j - p
        have he : j = p + k := by dsimp only [k]; omega
        have hk : k + 1 < p := by omega
        rw [he, Nat.add_assoc, div_lt_iff_of_neg (hneg hk), one_mul, hright, hright]
        push_cast
        linarith only [hb, (abs_le.mp (habs k (by omega))).1, (abs_le.mp (habs (k + 1) hk)).2]

example (g : ℕ → ℝ) (hg : Function.Periodic g 3) :
    momentAt (9 / 10) (fun j => signedPeriodScale (9 / 10) 3 (fun _ => 0) 1 j * g j)
      (periodicMoment (9 / 10) 3 g 0) 6 = 0 := by
  rw [show (6 : ℕ) = 3 + 3 from rfl,
    momentAt_signedPeriodScale (by norm_num) (by norm_num) (by decide) hg]
  simp

end Transformer.Grokking.AdamW
