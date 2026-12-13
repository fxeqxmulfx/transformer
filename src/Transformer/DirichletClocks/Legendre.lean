module

public import Mathlib.NumberTheory.LegendreSymbol.Basic
public import Mathlib.RingTheory.RootsOfUnity.Complex
public import Transformer.DirichletClocks.Characters

/-!
# Every character is some `χₖ`, and `χ₄₈` is the Legendre symbol

Source: Field Notes, *Capri-Micro divides with Dirichlet clocks*, § *What does a wave look like on
the remainders?* (`experiments/rotate90_analytic/blog/src/dirichlet-clocks.ts`): "Choosing 5 was a
convenience: another primitive root numbers the notches differently, but it yields the same 96
characters, only under different values of k." And: "χ₄₈(a) = exp(πi · log a) = (−1)^(log a) is
+1 when log a is even and −1 when it is odd. The remainders with an even logarithm are exactly the
squares modulo 97 … Number theorists know it as the Legendre symbol."

* `mulChar_ext_five`: a character on `ZMod 97` is fixed by its value at `5`.
* `existsUnique_chi`: every multiplicative character `ZMod 97 → ℂ`, however its notches are
  numbered, is `χₖ` for exactly one `k`; in particular so is each character built from another
  primitive root.
* `chi_48_eq_neg_one_pow`, `log_even_iff_isSquare`, `chi_48_eq_one_iff`, `chi_48_eq_legendreSym`.
-/

@[expose] public section

namespace Transformer.DirichletClocks

open Complex
open scoped Real

local instance fact97'' : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- A character on `ZMod 97` is fixed by its value at the primitive root `5`. -/
theorem mulChar_ext_five {χ χ' : MulChar (ZMod 97) ℂ} (h : χ 5 = χ' 5) : χ = χ' := by
  ext u
  have hu : five ^ (dlog u).val = u := (dlog_eq_iff u _).mp (ZMod.natCast_zmod_val _).symm
  rw [← hu, Units.val_pow_eq_pow_val, map_pow, map_pow]
  exact congrArg (· ^ (dlog u).val) h

lemma chi_five (k : ZMod 96) : chi k 5 = wave k 1 := by
  rw [chi_apply_of_ne _ (by decide), log_values.2.1]

/-- **Every character is some `χₖ`, for exactly one `k`.** -/
theorem existsUnique_chi (χ : MulChar (ZMod 97) ℂ) : ∃! k : ZMod 96, chi k = χ := by
  have hx : χ.toUnitHom five ∈ rootsOfUnity 96 ℂ := by
    have h96 : five ^ 96 = 1 := orderOf_five_unit ▸ pow_orderOf_eq_one five
    rw [_root_.mem_rootsOfUnity, ← map_pow, h96, map_one]
  obtain ⟨i, -, hi⟩ := (Complex.mem_rootsOfUnity 96 _).mp hx
  have hχ : χ 5 = exp (2 * π * I * (i / 96)) := by
    have h := hi.symm
    rw [MulChar.coe_toUnitHom] at h
    exact_mod_cast h
  have hw : wave i 1 = exp (2 * π * I * (i / 96)) := by
    have h := wave_natCast i 1
    simp only [Nat.cast_one] at h
    rw [h]
    ring_nf
  refine ⟨i, mulChar_ext_five ?_, fun k hk => ?_⟩
  · rw [chi_five, hχ, hw]
  · have h5 : chi k 5 = chi i 5 := by rw [hk, chi_five, hχ, hw]
    rw [chi_five, chi_five, wave, wave, mul_one, mul_one] at h5
    exact ZMod.injective_stdAddChar h5

/-- Different frequencies give different characters. -/
theorem chi_injective : Function.Injective chi := fun _ m h =>
  (existsUnique_chi (chi m)).unique h rfl

lemma wave_48 (n : ℕ) : wave 48 n = (-1) ^ n := by
  have h := wave_natCast 48 n
  push_cast at h
  rw [h, show 2 * (π : ℂ) * I * 48 * n / 96 = n * (π * I) by ring, Complex.exp_natCast_mul,
    exp_pi_mul_I]

/-- `χ₄₈(a) = (−1)^(log a)`. -/
theorem chi_48_eq_neg_one_pow {a : ZMod 97} (ha : a ≠ 0) : chi 48 a = (-1) ^ (log a).val := by
  rw [chi_apply_of_ne _ ha, ← wave_48, ZMod.natCast_zmod_val]

/-- **The remainders with an even logarithm are exactly the squares** among the nonzero ones. -/
theorem log_even_iff_isSquare {a : ZMod 97} (ha : a ≠ 0) : Even (log a).val ↔ IsSquare a := by
  constructor
  · rintro ⟨j, hj⟩
    exact ⟨5 ^ j, by rw [← five_pow_log ha, hj, pow_add]⟩
  · rintro ⟨x, rfl⟩
    have hx : x ≠ 0 := fun h => ha (by rw [h, mul_zero])
    rw [log_mul hx hx, ZMod.val_add, Nat.even_iff]
    omega

/-- `χ₄₈(a) = 1` exactly when `a` is a nonzero square. -/
theorem chi_48_eq_one_iff {a : ZMod 97} (ha : a ≠ 0) : chi 48 a = 1 ↔ IsSquare a := by
  rw [chi_48_eq_neg_one_pow ha, neg_one_pow_eq_one_iff_even (by norm_num), log_even_iff_isSquare ha]

lemma quadraticChar_five : quadraticChar (ZMod 97) 5 = -1 := by
  rw [quadraticChar_eq_pow_of_char_ne_two (by rw [ZMod.ringChar_zmod_n]; decide) (by decide),
    ZMod.card]
  decide

/-- **`χ₄₈` is the Legendre symbol**: `χ₄₈(n mod 97) = (n / 97)` for every integer `n`. -/
theorem chi_48_eq_legendreSym (n : ℤ) : chi 48 n = legendreSym 97 n := by
  have h : chi 48 = (quadraticChar (ZMod 97)).ringHomComp (Int.castRingHom ℂ) := by
    refine mulChar_ext_five ?_
    rw [MulChar.ringHomComp_apply, quadraticChar_five, chi_48_eq_neg_one_pow (by decide),
      log_values.2.1, show (1 : ZMod 96).val = 1 from rfl]
    simp
  rw [h, MulChar.ringHomComp_apply, legendreSym]
  rfl

example := chi_48_eq_neg_one_pow (a := 5) (by decide)

example := log_even_iff_isSquare (a := 25) (by decide)

example := chi_48_eq_one_iff (a := 61) (by decide)

example := mulChar_ext_five (χ := chi 48) (χ' := chi 48) rfl

end Transformer.DirichletClocks
