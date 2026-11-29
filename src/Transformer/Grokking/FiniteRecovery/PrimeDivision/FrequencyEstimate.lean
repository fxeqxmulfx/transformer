module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.Frequency
public import Transformer.Grokking.FiniteRecovery.PrimeDivisionGRH
import Mathlib.Analysis.Asymptotics.AsymptoticEquivalent
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.FieldTheory.Finite.Basic
import Transformer.GRH

/-!
# Uniform relative error for prime quotient frequencies

Normalize the uniform prime-count error from Lee, arXiv:2301.13457,
Corollary 1.1, using the prime number theorem for one reduced class.
-/

public section

open Asymptotics Filter Finset
open scoped Topology
open TauCeti.Real (logIntegral)

namespace Transformer.Grokking.FiniteRecovery

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

local notation "Units97" => (ZMod 97)ˣ

private theorem eventually_div_log_le_primeUnitNumerators97 :
    ∃ D > 0, ∀ᶠ x : ℝ in atTop, x / (96 * Real.log x) ≤ D * (primeUnitNumerators97 x).card := by
  have hO := (primeDivisionCount_isEquivalent 1 1 one_ne_zero one_ne_zero).symm.isBigO
  obtain ⟨D, hD, hO⟩ := hO.exists_pos
  refine ⟨D, hD, ?_⟩
  filter_upwards [hO.bound] with x hxO
  have h := Finset.single_le_sum
    (f := fun q : Units97 => primeDivisionCount 1 q x) (fun _ _ => Nat.zero_le _) (mem_univ 1)
  have hcard : primeDivisionCount 1 1 x ≤ (primeUnitNumerators97 x).card := by
    rw [← sum_primeDivisionCount_eq_card97 (1 : Units97) x]
    simpa only [Units.val_one] using h
  refine (le_abs_self _).trans ?_
  rw [Real.norm_eq_abs, Real.norm_of_nonneg (Nat.cast_nonneg _)] at hxO
  exact hxO.trans (mul_le_mul_of_nonneg_left (Nat.cast_le.mpr hcard) hD.le)

private theorem abs_card_sub_logIntegral_le (b : Units97) (x : ℝ) {B : ℝ}
    (h : ∀ r : Units97, |(primeDivisionCount b r x : ℝ) - logIntegral x / 96| ≤ B) :
    |((primeUnitNumerators97 x).card : ℝ) - logIntegral x| ≤ 96 * B := by
  let A := logIntegral x / 96
  let E (r : Units97) := (primeDivisionCount b r x : ℝ) - A
  have hc : Fintype.card Units97 = 96 := by rw [ZMod.card_units]
  have hsum : ∑ r : Units97, E r = (primeUnitNumerators97 x).card - logIntegral x := by
    dsimp [E, A]
    rw [Finset.sum_sub_distrib, ← Nat.cast_sum, sum_primeDivisionCount_eq_card97,
      sum_const, card_univ, hc, nsmul_eq_mul]
    ring
  rw [← hsum]
  calc
    _ ≤ ∑ r : Units97, |E r| := by simpa only [Real.norm_eq_abs] using
      (norm_sum_le (Finset.univ : Finset Units97) E)
    _ ≤ ∑ _r : Units97, B := Finset.sum_le_sum (fun r _ => h r)
    _ = _ := by simp only [sum_const, card_univ, hc, nsmul_eq_mul]; norm_num

private theorem relativeError_le_div_card (b : Units97) {x B : ℝ} (hx : 2 ≤ x)
    (h : ∀ r : Units97, |(primeDivisionCount b r x : ℝ) - logIntegral x / 96| ≤ B) :
    primeDivisionRelativeError97 b x ≤ 192 * B / (primeUnitNumerators97 x).card := by
  let M : ℝ := (primeUnitNumerators97 x).card
  have hM : 0 < M := Nat.cast_pos.mpr (primeUnitNumerators97_card_pos hx)
  apply Finset.sup'_le
  intro q _
  let N : ℝ := primeDivisionCount b q x
  let L := logIntegral x
  have he : 96 * (N / M) - 1 = (96 * (N - L / 96) - (M - L)) / M := by
    field_simp
    ring
  rw [primeDivisionFrequency97]
  change |96 * (N / M) - 1| ≤ _
  rw [he, abs_div, abs_of_pos hM]
  apply div_le_div_of_nonneg_right _ hM.le
  calc
    _ ≤ |96 * (N - L / 96)| + |M - L| := abs_sub _ _
    _ ≤ 96 * B + 96 * B := by
      rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 96)]
      exact add_le_add (mul_le_mul_of_nonneg_left (h q) (by norm_num))
        (abs_card_sub_logIntegral_le b x h)
    _ = _ := by ring

/-- An explicit per-class prime-count error yields an explicit relative frequency error.
The denominator is positive whenever the sum of the 96 error bounds is smaller than `Li(x)`. -/
theorem primeDivisionRelativeError97_le_of_count_bound (b : Units97) {x B : ℝ} (hx : 2 ≤ x)
    (h : ∀ r : Units97, |(primeDivisionCount b r x : ℝ) - logIntegral x / 96| ≤ B)
    (hL : 96 * B < logIntegral x) :
    primeDivisionRelativeError97 b x ≤ 192 * B / (logIntegral x - 96 * B) := by
  have hM : logIntegral x - 96 * B ≤ ((primeUnitNumerators97 x).card : ℝ) := by
    linarith only [(abs_le.mp (abs_card_sub_logIntegral_le b x h)).1]
  have hB : 0 ≤ B := (abs_nonneg _).trans (h 1)
  exact (relativeError_le_div_card b hx h).trans
    (div_le_div_of_nonneg_left (by positivity) (sub_pos.mpr hL) hM)

/-- Under GRH the relative error is uniformly `O(log² x / √x)`, simultaneously for
all fixed unit denominators. The normalization uses the count excluding the prime 97. -/
theorem eventually_primeDivisionRelativeError97_le_of_grh (grh : DirichletLZerosOnLine) :
    ∃ C > 0, ∀ᶠ x : ℝ in atTop, ∀ b : Units97,
      primeDivisionRelativeError97 b x ≤ C * (Real.log x ^ 2 / Real.sqrt x) := by
  obtain ⟨B, hB, h⟩ := exists_abs_primeDivisionCount_sub_logIntegral_le_of_grh grh
  obtain ⟨D, hD, hd⟩ := eventually_div_log_le_primeUnitNumerators97
  refine ⟨192 * B * D * 96, by positivity, ?_⟩
  filter_upwards [eventually_ge_atTop (2 : ℝ), hd] with x hx hD' b
  let M : ℝ := (primeUnitNumerators97 x).card
  have hM : 0 < M := Nat.cast_pos.mpr (primeUnitNumerators97_card_pos hx)
  have hpos : 0 < x := by linarith
  have hlog : 0 < Real.log x := Real.log_pos (by linarith)
  have hroot : 0 < Real.sqrt x := Real.sqrt_pos.2 hpos
  have hinv : 1 / M ≤ D * 96 * Real.log x / x := by
    apply (div_le_div_iff₀ hM hpos).2
    have hh := (div_le_iff₀ (show 0 < 96 * Real.log x by positivity)).1 hD'
    change x ≤ D * M * (96 * Real.log x) at hh
    simpa only [one_mul, mul_one, mul_assoc, mul_comm, mul_left_comm] using hh
  calc
    _ ≤ (192 * (B * (Real.sqrt x * Real.log x))) / M :=
      relativeError_le_div_card b hx (fun r => h b r b.ne_zero r.ne_zero x hx)
    _ = (192 * (B * (Real.sqrt x * Real.log x))) * (1 / M) := by ring
    _ ≤ (192 * (B * (Real.sqrt x * Real.log x))) * (D * 96 * Real.log x / x) :=
      mul_le_mul_of_nonneg_left hinv (by positivity)
    _ = _ := by
      field_simp [hroot.ne', hpos.ne']
      nlinarith only [Real.sq_sqrt hpos.le]

/-- Squaring the GRH frequency estimate gives a uniform logarithmic fourth-power rate. -/
theorem eventually_sq_primeDivisionRelativeError97_le_of_grh (grh : DirichletLZerosOnLine) :
    ∃ C > 0, ∀ᶠ x : ℝ in atTop, ∀ b : Units97,
      primeDivisionRelativeError97 b x ^ 2 ≤ C * (Real.log x ^ 4 / x) := by
  obtain ⟨C, hC, h⟩ := eventually_primeDivisionRelativeError97_le_of_grh grh
  refine ⟨C ^ 2, sq_pos_of_pos hC, ?_⟩
  filter_upwards [h, eventually_ge_atTop (2 : ℝ)] with x hx h₂ b
  have h₀ := (abs_nonneg _).trans (abs_primeDivisionFrequency97_le b 1 x)
  calc
    _ ≤ (C * (Real.log x ^ 2 / Real.sqrt x)) ^ 2 :=
      (sq_le_sq₀ h₀ (by positivity)).mpr (hx b)
    _ = _ := by rw [mul_pow, div_pow, Real.sq_sqrt (by linarith)]; ring

/-- The fixed-denominator version of the uniform relative error estimate. -/
theorem primeDivisionRelativeError97_isBigO_of_grh (grh : DirichletLZerosOnLine) (b : Units97) :
    primeDivisionRelativeError97 b =O[atTop] (fun x => Real.log x ^ 2 / Real.sqrt x) := by
  obtain ⟨C, _, hC⟩ := eventually_primeDivisionRelativeError97_le_of_grh grh
  refine isBigO_iff.mpr ⟨C, hC.mono fun x hx => ?_⟩
  have he := (abs_nonneg _).trans (abs_primeDivisionFrequency97_le b 1 x)
  rw [Real.norm_of_nonneg he, Real.norm_of_nonneg (by positivity)]
  exact hx b

/-- The worst relative deviation of the prime quotient frequencies tends to zero under GRH. -/
theorem tendsto_primeDivisionRelativeError97_of_grh (grh : DirichletLZerosOnLine) (b : Units97) :
    Tendsto (primeDivisionRelativeError97 b) atTop (𝓝 0) := by
  apply (primeDivisionRelativeError97_isBigO_of_grh grh b).trans_tendsto
  simpa only [Real.rpow_two, ← Real.sqrt_eq_rpow] using
    (isLittleO_log_rpow_rpow_atTop (s := 1 / 2) 2 (by norm_num)).tendsto_div_nhds_zero

/-- For any positive tolerance, GRH places all denominators below that tolerance
once the cutoff is sufficiently large. -/
theorem eventually_primeDivisionRelativeError97_lt_of_grh (grh : DirichletLZerosOnLine)
    {δ : ℝ} (hδ : 0 < δ) :
    ∀ᶠ x : ℝ in atTop, ∀ b : Units97, primeDivisionRelativeError97 b x < δ :=
  Filter.eventually_all.mpr fun b =>
    (tendsto_order.mp (tendsto_primeDivisionRelativeError97_of_grh grh b)).2 δ hδ

/-- GRH gives a multiplicative transfer of all nonnegative losses on the unit
quotient classes, with the same error constant for every denominator and loss. -/
theorem eventually_primeDivisionLoss97_bounds_of_grh (grh : DirichletLZerosOnLine) :
    ∃ C > 0, ∀ᶠ x : ℝ in atTop, ∀ (b : Units97) (loss : Units97 → ℝ), (∀ q, 0 ≤ loss q) →
      (1 - C * (Real.log x ^ 2 / Real.sqrt x)) * ((∑ q, loss q) / 96) ≤
          primeDivisionLoss97 b x loss ∧
        primeDivisionLoss97 b x loss ≤
          (1 + C * (Real.log x ^ 2 / Real.sqrt x)) * ((∑ q, loss q) / 96) := by
  obtain ⟨C, hC, he⟩ := eventually_primeDivisionRelativeError97_le_of_grh grh
  refine ⟨C, hC, he.mono fun x hx b loss hloss => ?_⟩
  have hU : 0 ≤ (∑ q, loss q) / 96 :=
    div_nonneg (Finset.sum_nonneg (fun q _ => hloss q)) (by norm_num)
  obtain ⟨hlo, hhi⟩ := primeDivisionLoss97_bounds b x loss hloss
  exact ⟨(mul_le_mul_of_nonneg_right (sub_le_sub_left (hx b) _) hU).trans hlo,
    hhi.trans (mul_le_mul_of_nonneg_right (add_le_add le_rfl (hx b)) hU)⟩

example := eventually_primeDivisionRelativeError97_le_of_grh Transformer.GRH.LFunction_eq_zero_re
example := primeDivisionRelativeError97_isBigO_of_grh Transformer.GRH.LFunction_eq_zero_re 1
example := tendsto_primeDivisionRelativeError97_of_grh Transformer.GRH.LFunction_eq_zero_re 1
example := eventually_primeDivisionRelativeError97_lt_of_grh Transformer.GRH.LFunction_eq_zero_re
  (δ := 2 / 25) (by norm_num)
example := eventually_primeDivisionLoss97_bounds_of_grh Transformer.GRH.LFunction_eq_zero_re

end Transformer.Grokking.FiniteRecovery
