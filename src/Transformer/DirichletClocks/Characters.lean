module

public import Mathlib.NumberTheory.MulChar.Basic
public import Transformer.DirichletClocks.Log97
public import Transformer.DirichletClocks.Waves

/-!
# The Dirichlet characters modulo 97

Source: Field Notes, *Capri-Micro divides with Dirichlet clocks*, § *What does a wave look like on
the remainders?* and § *What does division do to the arrows?*
(`experiments/rotate90_analytic/blog/src/dirichlet-clocks.ts`). The note reads the wave of
frequency `k` at the notch of `a`: `χₖ(a) = exp(2πi · k · log a / 96)`, and `χₖ(0) = 0`.

* `chi k` is a multiplicative character (`chi_mul`), with `chi k a = wave k (log a)` for `a ≠ 0`
  (`chi_apply_of_ne`) and arrows of length 1 (`norm_chi`).
* `sum_chi_mul_conj`: the overlap `Σₐ χₖ(a) · conj χₘ(a)` is `96` if `k = m` and `0` otherwise.
* `existsUnique_chi_expansion`: every function of a nonzero remainder is a sum of the `χₖ` in
  exactly one way.
* `chi_div`: `χₖ(a / b) = χₖ(a) · conj χₖ(b)`; `chi_one_values`, `chi_one_hidden`: the note's
  numbers at `k = 1`.
-/

@[expose] public section

namespace Transformer.DirichletClocks

open Complex
open scoped ComplexConjugate Real

local instance fact97' : Fact (Nat.Prime 97) := ⟨by decide⟩

lemma dlog_one : dlog 1 = 0 := by
  simp [dlog]

lemma wave_zero_right (k : ZMod 96) : wave k 0 = 1 := by
  simp [wave]

lemma wave_mul_conj (k m t : ZMod 96) : wave k t * conj (wave m t) = wave (k - m) t := by
  rw [wave, wave, wave, ← AddChar.map_neg_eq_conj, ← AddChar.map_add_eq_mul]
  ring_nf

lemma norm_wave (k t : ZMod 96) : ‖wave k t‖ = 1 := by
  rw [wave, ZMod.stdAddChar_apply, Circle.norm_coe]

/-- The character `χₖ` on units, as a hom into the units of `ℂ`. -/
noncomputable def chiHom (k : ZMod 96) : (ZMod 97)ˣ →* ℂˣ where
  toFun u := Circle.toUnits (ZMod.toCircle (k * dlog u))
  map_one' := by simp [dlog_one]
  map_mul' u v := by simp [dlog_mul, mul_add, AddChar.map_add_eq_mul]

/-- **The Dirichlet character** `χₖ(a) = exp(2πi · k · log a / 96)`, with `χₖ(0) = 0`. -/
noncomputable def chi (k : ZMod 96) : MulChar (ZMod 97) ℂ := MulChar.ofUnitHom (chiHom k)

theorem chi_unit (k : ZMod 96) (u : (ZMod 97)ˣ) : chi k u = wave k (dlog u) := by
  rw [chi, MulChar.ofUnitHom_coe, wave, ZMod.stdAddChar_apply]
  rfl

/-- `χₖ(a)` is the wave of frequency `k` at the notch `log a`. -/
theorem chi_apply_of_ne (k : ZMod 96) {a : ZMod 97} (ha : a ≠ 0) : chi k a = wave k (log a) := by
  rw [log_of_ne ha, ← chi_unit]
  rfl

/-- On natural numbers, `χₖ(a) = exp(2πi · k · log a / 96)`. -/
theorem chi_eq_exp (k : ℕ) {a : ZMod 97} (ha : a ≠ 0) :
    chi k a = exp (2 * π * I * k * (log a).val / 96) := by
  rw [chi_apply_of_ne _ ha, ← wave_natCast, ZMod.natCast_zmod_val]

theorem chi_zero (k : ZMod 96) : chi k 0 = 0 := MulChar.map_zero _

/-- **The first property**: `χₖ(ab) = χₖ(a) · χₖ(b)`. -/
theorem chi_mul (k : ZMod 96) (a b : ZMod 97) : chi k (a * b) = chi k a * chi k b :=
  map_mul _ a b

/-- The arrows of the nonzero remainders have length 1. -/
theorem norm_chi (k : ZMod 96) {a : ZMod 97} (ha : a ≠ 0) : ‖chi k a‖ = 1 := by
  rw [chi_apply_of_ne _ ha, norm_wave]

lemma chi_mul_conj (k m : ZMod 96) (a : ZMod 97) : chi k a * conj (chi m a) = chi (k - m) a := by
  by_cases ha : a = 0
  · simp [ha, chi_zero]
  · rw [chi_apply_of_ne _ ha, chi_apply_of_ne _ ha, chi_apply_of_ne _ ha, wave_mul_conj]

/-- `χⱼ` is the trivial character exactly at `j = 0`. -/
theorem chi_eq_one_iff (j : ZMod 96) : chi j = 1 ↔ j = 0 := by
  constructor
  · intro h
    have h5 : chi j 5 = 1 := by
      rw [h, MulChar.one_apply (Ne.isUnit (show (5 : ZMod 97) ≠ 0 by decide))]
    rw [chi_apply_of_ne _ (by decide), log_values.2.1, wave, mul_one,
      ← AddChar.map_zero_eq_one (ZMod.stdAddChar (N := 96))] at h5
    exact ZMod.injective_stdAddChar h5
  · rintro rfl
    ext u
    rw [chi_unit, wave, zero_mul, AddChar.map_zero_eq_one, MulChar.one_apply_coe]

/-- **The second property**: the characters are orthogonal. -/
theorem sum_chi_mul_conj (k m : ZMod 96) :
    ∑ a : ZMod 97, chi k a * conj (chi m a) = if k = m then 96 else 0 := by
  simp_rw [chi_mul_conj]
  split_ifs with h
  · rw [h, sub_self, (chi_eq_one_iff 0).mpr rfl, MulChar.sum_one_eq_card_units, ZMod.card_units]
    norm_num
  · exact MulChar.sum_eq_zero_of_ne_one ((chi_eq_one_iff _).not.mpr (sub_ne_zero.mpr h))

/-- `χₖ(5ⁿ)` is the wave of frequency `k` at notch `n`. -/
theorem chi_five_pow (k : ZMod 96) (n : ℕ) : chi k (5 ^ n) = wave k n := by
  have h5 : (5 : ZMod 97) ^ n ≠ 0 := pow_ne_zero _ (by decide)
  rw [chi_apply_of_ne _ h5, (log_eq_iff h5 n).mpr rfl]

/-- **The third property**: every function of a nonzero remainder is a sum of the `χₖ` in exactly
one way. -/
theorem existsUnique_chi_expansion (f : ZMod 97 → ℂ) :
    ∃! c : ZMod 96 → ℂ, ∀ a, a ≠ 0 → f a = ∑ k, c k * chi k a := by
  let g : ZMod 96 → ℂ := fun t => f (5 ^ t.val)
  have key : ∀ c : ZMod 96 → ℂ,
      (∀ a, a ≠ 0 → f a = ∑ k, c k * chi k a) ↔ ∀ t, g t = ∑ k, c k * wave k t := by
    intro c
    constructor
    · intro h t
      simp_rw [g, h _ (pow_ne_zero _ (show (5 : ZMod 97) ≠ 0 by decide)), chi_five_pow,
        ZMod.natCast_zmod_val]
    · intro h a ha
      have hg : g (log a) = f a := congrArg f (five_pow_log ha)
      rw [← hg, h]
      simp_rw [chi_apply_of_ne _ ha]
  obtain ⟨c, hc, huniq⟩ := existsUnique_wave_expansion g
  exact ⟨c, (key c).mpr hc, fun c' hc' => huniq c' ((key c').mp hc')⟩

/-- **Division turns the arrow of `a` back by the arrow of `b`**: `χₖ(a/b) = χₖ(a) · conj χₖ(b)`.
At `b = 0` both sides are `0`, since `a / 0 = 0` in `ZMod 97`. -/
theorem chi_div (k : ZMod 96) (a b : ZMod 97) : chi k (a / b) = chi k a * conj (chi k b) := by
  by_cases hb : b = 0
  · simp [hb, chi_zero]
  by_cases ha : a = 0
  · simp [ha, chi_zero]
  rw [chi_apply_of_ne _ (div_ne_zero ha hb), chi_apply_of_ne _ ha, chi_apply_of_ne _ hb,
    log_div ha hb, wave, wave, wave, ← AddChar.map_neg_eq_conj, ← AddChar.map_add_eq_mul]
  ring_nf

lemma wave_one_natCast (n : ℕ) : wave 1 n = exp (2 * π * I * n / 96) := by
  have h := wave_natCast 1 n
  push_cast at h
  rw [h, mul_one]

/-- The note's numbers at `k = 1`: `χ₁(5)`, `χ₁(25)` and `χ₁(28)` are `1/96`, `2/96` and `3/96`
of a turn, and `χ₁(5) · χ₁(25) = χ₁(28)`. -/
theorem chi_one_values :
    chi 1 5 = exp (2 * π * I * 1 / 96) ∧ chi 1 25 = exp (2 * π * I * 2 / 96) ∧
      chi 1 28 = exp (2 * π * I * 3 / 96) ∧ chi 1 5 * chi 1 25 = chi 1 28 := by
  obtain ⟨-, h5, h25, h28, -⟩ := log_values
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [chi_apply_of_ne _ (by decide), h5]
    exact_mod_cast wave_one_natCast 1
  · rw [chi_apply_of_ne _ (by decide), h25]
    exact_mod_cast wave_one_natCast 2
  · rw [chi_apply_of_ne _ (by decide), h28]
    exact_mod_cast wave_one_natCast 3
  · rw [← chi_mul]
    congr 1

/-- **The hidden cell `(68, 52)` at `k = 1`**: the arrow of 68 sits at notch 61, the arrow of 52 at
notch 93, turning back gives `61 − 93 = 64` notches around the circle, and that is the arrow of the
answer `61 = 68 / 52`. -/
theorem chi_one_hidden :
    chi 1 68 = wave 1 61 ∧ chi 1 52 = wave 1 93 ∧ (61 - 93 : ZMod 96) = 64 ∧
      chi 1 (68 / 52) = wave 1 64 ∧ chi 1 61 = wave 1 64 := by
  obtain ⟨-, -, -, -, h68, h52, h61, hq⟩ := log_values
  refine ⟨?_, ?_, by decide, ?_, ?_⟩
  · rw [chi_apply_of_ne _ (by decide), h68]
  · rw [chi_apply_of_ne _ (by decide), h52]
  · rw [hq, chi_apply_of_ne _ (by decide), h61]
  · rw [chi_apply_of_ne _ (by decide), h61]

example := chi_apply_of_ne 1 (a := 68) (by decide)

example := chi_eq_exp 12 (a := 61) (by decide)

example := norm_chi 48 (a := 52) (by decide)

end Transformer.DirichletClocks
