module

public import Transformer.Grokking.FlatSpectrum.TablePart.E6CosTable
public import Transformer.TwoBases.TablePrice.FewWaves

/-!
# Eight waves modulo 97 with a wide gap

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. The eight waves of the
frequencies `8 ^ i mod 97`, `1, 8, 64, 27, 22, 79, 50, 12`, up to sign the subgroup of order 16 of
the units modulo 97, sum to at most `8 - 6.207` at every distance `d ≠ 0` from the answer
(`eightWaves_gap`). So a clock of these eight leads by `1` everywhere at the volume `1 / 6.207` of
each, with less weight decay than the clock of all 96 (`exists_clock_of_waves`,
`exists_real_clock_of_waves`).

`re_stdAddChar_le_cosHigh` bounds the values of a wave from above, by the exact powers of the
rational point `zHat` of `E6CosTable`, and the kernel adds the bounds up.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.Grokking.FlatSpectrum.TablePart
open Transformer.Grokking.FlatSpectrum.TablePart.E6

attribute [local instance] fact_prime_97

/-- An upper bound on `10⁶ cos (2π r / 97)`. -/
def cosHigh (r : ℕ) : ℤ := 1000000 * (zPow r).1 / 10 ^ (9 * r) + 1 + 3 * r

/-- **An upper bound on the real part of every value of a wave.** -/
theorem re_stdAddChar_le_cosHigh (x : ZMod 97) :
    (ZMod.stdAddChar x : ℂ).re ≤ (cosHigh x.val : ℝ) / 10 ^ 6 := by
  set r := x.val with r_def
  have value : (ZMod.stdAddChar x : ℂ) = (ZMod.stdAddChar (1 : ZMod 97) : ℂ) ^ r := by
    rw [← stdAddChar_natCast, r_def, ZMod.natCast_zmod_val]
  have power_pos : (0 : ℝ) < 10 ^ (9 * r) := by positivity
  have floor : (1000000 * ((zPow r).1 : ℝ)) / 10 ^ (9 * r) ≤
      ((1000000 * (zPow r).1 / 10 ^ (9 * r) + 1 : ℤ) : ℝ) := by
    rw [div_le_iff₀ power_pos]
    have h := (Int.lt_ediv_add_one_mul_self (1000000 * (zPow r).1)
      (show (0 : ℤ) < 10 ^ (9 * r) by positivity)).le
    exact_mod_cast h
  have near := norm_pow_sub_pow_le (a := (ZMod.stdAddChar (1 : ZMod 97) : ℂ)) (by simp)
    norm_zHat_le r
  have small := mul_le_mul_of_nonneg_left norm_zeta_sub_le (Nat.cast_nonneg (α := ℝ) r)
  have part := (abs_le.mp (Complex.abs_re_le_norm
    ((ZMod.stdAddChar (1 : ZMod 97) : ℂ) ^ r - zHat ^ r))).2
  rw [Complex.sub_re, (zHat_pow r).1] at part
  rw [value, cosHigh]
  push_cast at floor ⊢
  have split : ((zPow r).1 : ℝ) / 10 ^ (9 * r) =
      1000000 * ((zPow r).1 : ℝ) / 10 ^ (9 * r) / 10 ^ 6 := by
    field_simp
    norm_num
  rw [split] at part
  have scaled := div_le_div_of_nonneg_right floor (show (0 : ℝ) ≤ 10 ^ 6 by positivity)
  rw [add_div, mul_comm (3 : ℝ), mul_div_assoc]
  linarith

/-- The eight waves of the frequencies `8 ^ i`. -/
noncomputable def eightWaves (i : Fin 8) : AddChar (ZMod 97) ℂ :=
  AddChar.mulShift ZMod.stdAddChar (8 ^ (i : ℕ))

lemma eightWaves_ne_zero (i : Fin 8) : eightWaves i ≠ 0 := by
  intro zero
  have h := DFunLike.congr_fun zero ((8 ^ (i : ℕ))⁻¹ : ZMod 97)
  rw [eightWaves, AddChar.mulShift_apply, mul_inv_cancel₀ (pow_ne_zero _ (by decide)),
    AddChar.zero_apply, ← (ZMod.stdAddChar (N := 97)).map_zero_eq_one] at h
  exact one_ne_zero (ZMod.injective_stdAddChar h)

/-- The kernel adds the upper bounds up. -/
lemma sum_cosHigh_le : ∀ distance : ZMod 97, distance ≠ 0 →
    ∑ i : Fin 8, cosHigh (8 ^ (i : ℕ) * distance).val ≤ 1793000 := by
  decide +kernel

/-- **The gap of the eight waves**: `6.207` of the `8` at every distance from the answer. -/
theorem eightWaves_gap (distance : ZMod 97) (wrong : distance ≠ 0) :
    6207 / 1000 ≤ ∑ i, (1 - (eightWaves i distance).re) := by
  have table : ((∑ i : Fin 8, cosHigh (8 ^ (i : ℕ) * distance).val : ℤ) : ℝ) ≤ 1793000 := by
    exact_mod_cast sum_cosHigh_le distance wrong
  have waves : ∑ i, (eightWaves i distance).re ≤
      ((∑ i : Fin 8, cosHigh (8 ^ (i : ℕ) * distance).val : ℤ) : ℝ) / 10 ^ 6 := by
    rw [Int.cast_sum, sum_div]
    refine sum_le_sum fun i _ => ?_
    rw [eightWaves, AddChar.mulShift_apply]
    exact re_stdAddChar_le_cosHigh _
  rw [sum_sub_distrib]
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  norm_num at waves table ⊢
  linarith

example := eightWaves_gap 1 (by decide)

example := exists_clock_of_waves (by norm_num) eightWaves_gap

example := exists_real_clock_of_waves (by rw [ZMod.card]; decide) eightWaves_ne_zero (by norm_num)
  eightWaves_gap

end Transformer.TwoBases.TablePrice
