module

public import Mathlib.NumberTheory.GaussSum
public import Transformer.DirichletClocks.Characters

/-!
# No function of a remainder is simple in both bases

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*, § *Can one wave be simple in
both bases?* (`experiments/rotate90_analytic/blog/src/two-bases.ts`). The note reads a function of
a remainder `v` modulo 97 in two bases: the additive waves `ψₘ(v) = exp(2πi · m · v / 97)`, which a
shift only turns, and the Dirichlet characters `χₖ`, which a product only turns. Each basis element
is spread evenly over the other basis, because every Gauss sum `Σᵥ χₖ(v) ψₘ(v)` with `k ≠ 0` and
`m ≠ 0` has size `√97`.

* `addWave m` is the wave `ψₘ` (`addWave_natCast`).
* `norm_gaussSum`: for `k ≠ 0` and `m ≠ 0`, `‖Σᵥ χₖ(v) ψₘ(v)‖ = √97`.
* `chi_eq_sum_addWave`: a nontrivial character is the sum of the 96 nonconstant waves, each with an
  amount of size `1/√97` (`norm_chi_amount`), and no constant.
* `addWave_eq_sum_chi`: on the nonzero remainders, a nonconstant wave is the sum of the 96
  characters, the 95 nontrivial ones with amounts of size `√97/96` (`norm_addWave_amount`) and the
  trivial one with `−1/96` (`addWave_amount_zero`).
-/

@[expose] public section

namespace Transformer.TwoBases

open Complex Transformer.DirichletClocks
open scoped ComplexConjugate Real

local instance fact97Gauss : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- **The additive wave of frequency `m`**, `ψₘ(v) = exp(2πi · m · v / 97)`. -/
noncomputable def addWave (m : ZMod 97) : AddChar (ZMod 97) ℂ := ZMod.stdAddChar.mulShift m

lemma addWave_apply (m v : ZMod 97) : addWave m v = ZMod.stdAddChar (m * v) :=
  AddChar.mulShift_apply

/-- On natural numbers, `ψₘ(v) = exp(2πi · m · v / 97)`. -/
theorem addWave_natCast (m v : ℕ) : addWave m v = exp (2 * π * I * m * v / 97) := by
  rw [addWave_apply, ← Nat.cast_mul, ZMod.stdAddChar_apply, ZMod.toCircle_natCast]
  push_cast
  ring_nf

lemma addWave_zero_left (v : ZMod 97) : addWave 0 v = 1 := by
  rw [addWave_apply, zero_mul, AddChar.map_zero_eq_one]

lemma conj_addWave (m v : ZMod 97) : conj (addWave m v) = addWave (-m) v := by
  rw [addWave_apply, addWave_apply, ← AddChar.map_neg_eq_conj, neg_mul]

lemma addWave_mul_conj (m v w : ZMod 97) : addWave m v * conj (addWave m w) = addWave m (v - w) := by
  rw [conj_addWave, addWave_apply, addWave_apply, addWave_apply, ← AddChar.map_add_eq_mul]
  ring_nf

/-- The 97 waves at one point sum to `97` at `v = 0` and to `0` elsewhere. -/
lemma sum_addWave (v : ZMod 97) : ∑ m, addWave m v = if v = 0 then 97 else 0 := by
  simp_rw [addWave_apply]
  rw [AddChar.sum_mulShift v (ZMod.isPrimitive_stdAddChar 97), ZMod.card]
  split_ifs <;> simp

lemma conj_chi (k : ZMod 96) (v : ZMod 97) : conj (chi k v) = chi (-k) v := by
  by_cases hv : v = 0
  · simp [hv, chi_zero]
  · have h := chi_mul_conj 0 k v
    rwa [zero_sub, chi_apply_of_ne _ hv, wave, zero_mul, AddChar.map_zero_eq_one, one_mul] at h

lemma chi_ne_one {k : ZMod 96} (hk : k ≠ 0) : chi k ≠ 1 := (chi_eq_one_iff k).not.mpr hk

/-- With the standard wave, `‖G(χₖ)‖² = 97`: `G(χ, ψ) · G(χ⁻¹, ψ⁻¹) = 97`, and the second factor
is the conjugate of the first. -/
lemma norm_sq_gaussSum_std {k : ZMod 96} (hk : k ≠ 0) :
    ‖gaussSum (chi k) ZMod.stdAddChar‖ ^ 2 = 97 := by
  have h := gaussSum_mul_gaussSum_eq_card (chi_ne_one hk) (ZMod.isPrimitive_stdAddChar 97)
  rw [← star_gaussSum_eq, Complex.star_def, Complex.mul_conj, ZMod.card,
    Complex.normSq_eq_norm_sq] at h
  exact_mod_cast h

/-- **Every Gauss sum of a nontrivial character and a nonconstant wave has size `√97`.** -/
theorem norm_gaussSum {k : ZMod 96} (hk : k ≠ 0) {m : ZMod 97} (hm : m ≠ 0) :
    ‖gaussSum (chi k) (addWave m)‖ = √97 := by
  have h := gaussSum_mulShift (chi k) ZMod.stdAddChar (Units.mk0 m hm)
  rw [Units.val_mk0] at h
  have h1 := congrArg norm h
  rw [norm_mul, norm_chi k hm, one_mul] at h1
  rw [addWave, h1, ← Real.sqrt_sq (norm_nonneg _), norm_sq_gaussSum_std hk]

/-- The overlap of a function with a wave, `⟨f, ψₘ⟩ = Σᵥ f(v) · conj ψₘ(v)`, of a character is a
Gauss sum. -/
lemma overlap_chi_addWave (k : ZMod 96) (m : ZMod 97) :
    ∑ v, chi k v * conj (addWave m v) = gaussSum (chi k) (addWave (-m)) := by
  simp_rw [conj_addWave]
  rfl

/-- **A character, written in waves**: for every `v`,
`χₖ(v) = Σₘ (⟨χₖ, ψₘ⟩ / 97) · ψₘ(v)`. -/
theorem chi_eq_sum_addWave (k : ZMod 96) (v : ZMod 97) :
    chi k v = ∑ m, (∑ w, chi k w * conj (addWave m w)) / 97 * addWave m v := by
  have h : ∀ m, (∑ w, chi k w * conj (addWave m w)) / 97 * addWave m v =
      ∑ w, chi k w * addWave m (v - w) / 97 := by
    intro m
    rw [Finset.sum_div, Finset.sum_mul]
    refine Finset.sum_congr rfl fun w _ => ?_
    rw [← addWave_mul_conj]
    ring
  simp_rw [h]
  rw [Finset.sum_comm]
  have h2 : ∀ w, ∑ m, chi k w * addWave m (v - w) / 97 = if w = v then chi k v else 0 := by
    intro w
    rw [← Finset.sum_div, ← Finset.mul_sum, sum_addWave]
    by_cases hw : w = v
    · subst hw
      simp
    · simp [hw, sub_ne_zero.mpr (Ne.symm hw)]
  simp_rw [h2]
  simp

/-- **A nontrivial character holds every nonconstant wave in the same amount**, of size `1/√97`. -/
theorem norm_chi_amount {k : ZMod 96} (hk : k ≠ 0) {m : ZMod 97} (hm : m ≠ 0) :
    ‖(∑ w, chi k w * conj (addWave m w)) / 97‖ = 1 / √97 := by
  rw [overlap_chi_addWave, norm_div, norm_gaussSum hk (neg_ne_zero.mpr hm)]
  have h : ‖(97 : ℂ)‖ = √97 * √97 := by
    rw [Real.mul_self_sqrt (by norm_num)]
    norm_num
  rw [h, div_mul_eq_div_div, div_self (by positivity)]

/-- A nontrivial character holds no constant. -/
theorem chi_amount_zero {k : ZMod 96} (hk : k ≠ 0) : ∑ w, chi k w * conj (addWave 0 w) = 0 := by
  simp_rw [addWave_zero_left, map_one, mul_one]
  exact MulChar.sum_eq_zero_of_ne_one (chi_ne_one hk)

/-- **Every function of a nonzero remainder, written in characters**: for `v ≠ 0`,
`f(v) = Σₖ (⟨f, χₖ⟩ / 96) · χₖ(v)`. -/
theorem eq_sum_chi (f : ZMod 97 → ℂ) {v : ZMod 97} (hv : v ≠ 0) :
    f v = ∑ k, (∑ w, f w * conj (chi k w)) / 96 * chi k v := by
  obtain ⟨c, hc, -⟩ := existsUnique_chi_expansion f
  have hamount : ∀ k, (∑ w, f w * conj (chi k w)) / 96 = c k := by
    intro k
    have hw : ∀ w, f w * conj (chi k w) = (∑ j, c j * chi j w) * conj (chi k w) := by
      intro w
      by_cases h0 : w = 0
      · simp [h0, chi_zero]
      · rw [hc w h0]
    simp_rw [hw, Finset.sum_mul]
    rw [Finset.sum_comm]
    simp_rw [mul_assoc, ← Finset.mul_sum, sum_chi_mul_conj]
    simp
  simp_rw [hamount]
  exact hc v hv

lemma overlap_addWave_chi (m : ZMod 97) (k : ZMod 96) :
    ∑ w, addWave m w * conj (chi k w) = gaussSum (chi (-k)) (addWave m) := by
  simp_rw [conj_chi, mul_comm (addWave m _)]
  rfl

/-- **A wave, written in characters**: for `v ≠ 0`, `ψₘ(v) = Σₖ (⟨ψₘ, χₖ⟩ / 96) · χₖ(v)`. -/
theorem addWave_eq_sum_chi (m : ZMod 97) {v : ZMod 97} (hv : v ≠ 0) :
    addWave m v = ∑ k, (∑ w, addWave m w * conj (chi k w)) / 96 * chi k v :=
  eq_sum_chi (addWave m) hv

/-- **A nonconstant wave holds every nontrivial character in the same amount**, of size
`√97/96`. -/
theorem norm_addWave_amount {m : ZMod 97} (hm : m ≠ 0) {k : ZMod 96} (hk : k ≠ 0) :
    ‖(∑ w, addWave m w * conj (chi k w)) / 96‖ = √97 / 96 := by
  rw [overlap_addWave_chi, norm_div, norm_gaussSum (neg_ne_zero.mpr hk) hm]
  norm_num

/-- A nonconstant wave holds the trivial character in the amount `−1/96`. -/
theorem addWave_amount_zero {m : ZMod 97} (hm : m ≠ 0) :
    (∑ w, addWave m w * conj (chi 0 w)) / 96 = -1 / 96 := by
  have hsum : ∑ w, addWave m w = 0 := by
    simp_rw [addWave_apply, mul_comm m]
    rw [AddChar.sum_mulShift m (ZMod.isPrimitive_stdAddChar 97)]
    simp [hm]
  have h : ∀ w, addWave m w * conj (chi 0 w) = addWave m w - if w = 0 then 1 else 0 := by
    intro w
    by_cases h0 : w = 0
    · simp [h0, chi_zero]
    · rw [chi_apply_of_ne _ h0, wave, zero_mul, AddChar.map_zero_eq_one, map_one, mul_one]
      simp [h0]
  simp_rw [h]
  rw [Finset.sum_sub_distrib, hsum, Finset.sum_ite_eq' Finset.univ (0 : ZMod 97)]
  simp

/-- **A shifted character, as a table of `c` and `q`**: `χₖ(q − c)` is the sum over the 97 waves
of `(⟨χₖ, ψₘ⟩ / 97) · ψₘ(q) · conj ψₘ(c)`, each a function of `q` times a function of `c`. -/
theorem chi_sub_eq_sum (k : ZMod 96) (c q : ZMod 97) :
    chi k (q - c) = ∑ m, (∑ w, chi k w * conj (addWave m w)) / 97 *
      (addWave m q * conj (addWave m c)) := by
  simp_rw [addWave_mul_conj]
  exact chi_eq_sum_addWave k (q - c)

example : ‖gaussSum (chi 1) (addWave 1)‖ = √97 := norm_gaussSum (by decide) (by decide)

example : ‖(∑ w, chi 45 w * conj (addWave 12 w)) / 97‖ = 1 / √97 :=
  norm_chi_amount (by decide) (by decide)

example : ∑ w, chi 45 w * conj (addWave 0 w) = 0 := chi_amount_zero (by decide)

example := eq_sum_chi (fun v => (v.val : ℂ)) (v := 61) (by decide)

example := addWave_eq_sum_chi 43 (v := 61) (by decide)

example : ‖(∑ w, addWave 43 w * conj (chi 1 w)) / 96‖ = √97 / 96 :=
  norm_addWave_amount (by decide) (by decide)

example : (∑ w, addWave 43 w * conj (chi 0 w)) / 96 = -1 / 96 := addWave_amount_zero (by decide)

end Transformer.TwoBases
