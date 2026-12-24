module

public import Transformer.Grokking.FiniteRecovery.PrimeDivisionGRH
import Transformer.GRH
import TauCeti.Analysis.SpecialFunctions.Integrals.InvLog

/-!
# Prime division samples in short intervals

Subtract the two endpoint estimates in Lee, arXiv:2301.13457,
Corollary 1.1. The logarithmic integral increment dominates the error in
intervals of length at least a constant times `√x log² x`.
-/

public section

open Finset MeasureTheory Set
open TauCeti.Real (logIntegral)

namespace Transformer.Grokking.FiniteRecovery

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

private theorem log_add_le_two_mul_log {x H : ℝ} (hx : 2 ≤ x) (hH : 0 ≤ H) (hHx : H ≤ x) :
    Real.log (x + H) ≤ 2 * Real.log x := by
  have hx₀ : 0 ≤ x := by linarith
  have hp : x + H ≤ x ^ 2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hx) hx₀]
  refine (Real.log_le_log (by linarith) hp).trans_eq ?_
  rw [Real.log_pow]
  norm_num

private theorem sqrt_add_mul_log_add_le {x H : ℝ}
    (hx : 2 ≤ x) (hH : 0 ≤ H) (hHx : H ≤ x) :
    Real.sqrt (x + H) * Real.log (x + H) ≤ 4 * (Real.sqrt x * Real.log x) := by
  have hs : Real.sqrt (x + H) ≤ 2 * Real.sqrt x := by
    refine (Real.sqrt_le_sqrt (show x + H ≤ 4 * x by linarith)).trans_eq ?_
    rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4)]
    norm_num
  calc
    _ ≤ (2 * Real.sqrt x) * (2 * Real.log x) :=
      mul_le_mul hs (log_add_le_two_mul_log hx hH hHx)
        (Real.log_nonneg (by linarith)) (by positivity)
    _ = _ := by ring

/-- The count of examples in `(x, x + H]` differs from the logarithmic integral
increment divided by 96 by at most `C √x log x`, uniformly for `0 ≤ H ≤ x`. -/
theorem exists_abs_primeDivisionCount_increment_le_of_grh (grh : DirichletLZerosOnLine) :
    ∃ C > 0, ∀ (b q : ZMod 97), b ≠ 0 → q ≠ 0 → ∀ x H : ℝ,
      2 ≤ x → 0 ≤ H → H ≤ x →
      |(primeDivisionCount b q (x + H) : ℝ) - (primeDivisionCount b q x : ℝ) -
        (logIntegral (x + H) - logIntegral x) / 96| ≤ C * (Real.sqrt x * Real.log x) := by
  obtain ⟨B, hB, hb⟩ := exists_abs_primeDivisionCount_sub_logIntegral_le_of_grh grh
  refine ⟨5 * B, by positivity, fun b q hb₀ hq x H hx hH hHx => ?_⟩
  let E (y : ℝ) := (primeDivisionCount b q y : ℝ) - logIntegral y / 96
  have he : (primeDivisionCount b q (x + H) : ℝ) - (primeDivisionCount b q x : ℝ) -
      (logIntegral (x + H) - logIntegral x) / 96 = E (x + H) - E x := by
    dsimp [E]
    ring
  rw [he]
  calc
    _ ≤ |E (x + H)| + |E x| := abs_sub _ _
    _ ≤ B * (Real.sqrt (x + H) * Real.log (x + H)) + B * (Real.sqrt x * Real.log x) :=
      add_le_add (hb b q hb₀ hq _ (by linarith)) (hb b q hb₀ hq _ hx)
    _ ≤ B * (4 * (Real.sqrt x * Real.log x)) + B * (Real.sqrt x * Real.log x) :=
      add_le_add (mul_le_mul_of_nonneg_left (sqrt_add_mul_log_add_le hx hH hHx) hB.le) le_rfl
    _ = _ := by ring

private theorem logIntegral_increment_lower_bound {x H : ℝ}
    (hx : 2 ≤ x) (hH : 0 ≤ H) (hHx : H ≤ x) :
    H / (2 * Real.log x) ≤ logIntegral (x + H) - logIntegral x := by
  have hx' : 1 < x := by linarith
  have hxH' : 1 < x + H := by linarith
  have hlog : 0 < Real.log x := Real.log_pos hx'
  have hI {a b : ℝ} (ha : 1 < a) (hb : 1 < b) :
      IntervalIntegrable (fun t => (Real.log t)⁻¹) volume a b := by
    simpa only [pow_one] using TauCeti.Real.intervalIntegrable_inv_log_pow 1 ha hb
  have he : logIntegral (x + H) - logIntegral x = ∫ t in x..x + H, (Real.log t)⁻¹ := by
    rw [TauCeti.Real.logIntegral_def, TauCeti.Real.logIntegral_def,
      ← intervalIntegral.integral_add_adjacent_intervals (hI one_lt_two hx') (hI hx' hxH')]
    ring
  rw [he]
  have hb : (∫ t in x..x + H, (2 * Real.log x)⁻¹) ≤ ∫ t in x..x + H, (Real.log t)⁻¹ := by
    refine intervalIntegral.integral_mono_on (by linarith) (intervalIntegrable_const)
      (hI hx' hxH') (fun t ht => ?_)
    have ht' : 1 < t := hx'.trans_le ht.1
    apply inv_anti₀ (Real.log_pos ht')
    exact (Real.log_le_log (by linarith) ht.2).trans (log_add_le_two_mul_log hx hH hHx)
  simpa only [intervalIntegral.integral_const, smul_eq_mul, add_sub_cancel_left, div_eq_mul_inv] using hb

/-- Under GRH a sufficiently long interval `(x, x + H]` of length at most `x`
contains a prime numerator for every nonzero quotient of every nonzero denominator.
The threshold is a constant times `√x log² x`, simultaneously for all the classes. -/
theorem exists_primeDivision_in_shortInterval_of_grh (grh : DirichletLZerosOnLine) :
    ∃ C > 0, ∀ (b q : ZMod 97), b ≠ 0 → q ≠ 0 → ∀ x H : ℝ,
      2 ≤ x → C * Real.sqrt x * Real.log x ^ 2 ≤ H → H ≤ x →
      ∃ a : ℕ, a.Prime ∧ x < (a : ℝ) ∧ (a : ℝ) ≤ x + H ∧ (a : ZMod 97) / b = q := by
  obtain ⟨B, hB, hb⟩ := exists_abs_primeDivisionCount_increment_le_of_grh grh
  refine ⟨192 * (B + 1), by positivity, fun b q hb₀ hq x H hx hH hHx => ?_⟩
  have hh : 0 ≤ H := (by positivity : 0 ≤ 192 * (B + 1) * Real.sqrt x * Real.log x ^ 2).trans hH
  have hlog : 0 < Real.log x := Real.log_pos (by linarith)
  have hs : 0 < Real.sqrt x * Real.log x := mul_pos (Real.sqrt_pos.2 (by linarith)) hlog
  have hmain : (B + 1) * (Real.sqrt x * Real.log x) ≤
      (logIntegral (x + H) - logIntegral x) / 96 := by
    have h := div_le_div_of_nonneg_right (logIntegral_increment_lower_bound hx hh hHx)
      (show (0 : ℝ) ≤ 96 by norm_num)
    refine le_trans ?_ h
    rw [div_div]
    apply (le_div_iff₀ (by positivity)).2
    nlinarith only [hH]
  have herror := (abs_le.mp (hb b q hb₀ hq x H hx hh hHx)).1
  have hlt : primeDivisionCount b q x < primeDivisionCount b q (x + H) := by
    exact_mod_cast (show (primeDivisionCount b q x : ℝ) < (primeDivisionCount b q (x + H) : ℝ) by
      linarith only [herror, hmain, hs])
  rw [primeDivisionCount_def, primeDivisionCount_def] at hlt
  obtain ⟨a, ha, hnot⟩ := Finset.exists_mem_notMem_of_card_lt_card hlt
  obtain ⟨⟨hale, hap⟩, haq⟩ := (Finset.mem_filter.mp ha).imp_left Nat.mem_primesLE.mp
  have hxlt : x < (a : ℝ) := by
    apply lt_of_not_ge
    intro hax
    exact hnot (Finset.mem_filter.mpr ⟨Nat.mem_primesLE.mpr
      ⟨(Nat.le_floor_iff' hap.ne_zero).mpr hax, hap⟩, haq⟩)
  exact ⟨a, hap, hxlt, (Nat.le_floor_iff' hap.ne_zero).mp hale, haq⟩

example := exists_abs_primeDivisionCount_increment_le_of_grh Transformer.GRH.LFunction_eq_zero_re
example := exists_primeDivision_in_shortInterval_of_grh Transformer.GRH.LFunction_eq_zero_re

end Transformer.Grokking.FiniteRecovery
