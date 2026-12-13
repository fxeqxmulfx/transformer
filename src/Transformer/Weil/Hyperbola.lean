module

public import Mathlib.NumberTheory.DirichletCharacter.Bounds
public import Transformer.Weil.PowRadical

/-!
# Weil's bound for `φ(μ) η(G(μ))`, `G` quadratic

For `p` odd, `φ ≠ 1` a character of `𝔽_p`, `η` the Legendre symbol and `δ ≠ 0`:
`|∑_μ φ(μ) η(a ((μ + b)² − δ))| ≤ 2 √p`. A sum of two characters, reduced to one.

The points `(v, w)` of the hyperbola `w² = v² − δ`, `η(v² − δ) + 1` of them above each `v`, are
`((s + δ/s)/2, (δ/s − s)/2)` for `s = v − w ≠ 0`. So the sum is `η(a) ∑_{s ≠ 0} φ((s + δ/s)/2 − b)`
(`∑_v φ(v − b) = 0`), and `(s + δ/s)/2 − b = (2s)^{p − 2} (s² − 2 b s + δ)`: one character at
`X^{p − 2} Q`, `Q = 2^{p − 2} (X² − 2 b X + δ)`, with `deg (X Q) = 3` and `p − 2` prime to the
order of `φ`, which divides `p − 1`. `PowRadical` gives `(3 − 1) √p`.
-/

@[expose] public section

namespace Transformer.Weil

open Polynomial Finset

variable {p : ℕ} [Fact p.Prime]

/-- **The points of the hyperbola `w² = v² − δ`**, `δ ≠ 0`, are `((s + δ/s)/2, (δ/s − s)/2)` for
`s = v − w ≠ 0`: `∑_v g(v) #{w | w² = v² − δ} = ∑_{s ≠ 0} g((s + δ/s)/2)`. -/
theorem sum_mul_card_sq_eq_sub_sq (hp : p ≠ 2) {δ : ZMod p} (hδ : δ ≠ 0) (g : ZMod p → ℂ) :
    ∑ v, g v * ((univ.filter fun w : ZMod p => w ^ 2 = v ^ 2 - δ).card : ℂ) =
      ∑ s ∈ univ.filter (· ≠ (0 : ZMod p)), g ((s + δ / s) / 2) := by
  have h2 : (2 : ZMod p) ≠ 0 := Ring.two_ne_zero (by rwa [ZMod.ringChar_zmod_n])
  have hne (x : ZMod p × ZMod p) (hx : x.2 ^ 2 = x.1 ^ 2 - δ) : x.1 - x.2 ≠ 0 := fun h => hδ (by
    rw [sub_eq_zero.mp h] at hx
    linear_combination hx)
  have hq (x : ZMod p × ZMod p) (hx : x.2 ^ 2 = x.1 ^ 2 - δ) : δ / (x.1 - x.2) = x.1 + x.2 := by
    rw [div_eq_iff (hne x hx)]
    linear_combination hx
  rw [show ∑ v, g v * ((univ.filter fun w : ZMod p => w ^ 2 = v ^ 2 - δ).card : ℂ) =
      ∑ x ∈ univ.filter (fun x : ZMod p × ZMod p => x.2 ^ 2 = x.1 ^ 2 - δ), g x.1 by
    rw [sum_filter, Fintype.sum_prod_type]
    refine sum_congr rfl fun v _ => ?_
    rw [← sum_filter]
    simp [sum_const, nsmul_eq_mul, mul_comm]]
  refine sum_nbij' (fun x => x.1 - x.2) (fun s => ((s + δ / s) / 2, (δ / s - s) / 2)) ?_ ?_ ?_ ?_
    ?_
  · intro x hx
    simp only [mem_filter, mem_univ, true_and] at hx ⊢
    exact hne x hx
  · intro s hs
    simp only [mem_filter, mem_univ, true_and] at hs ⊢
    field_simp
    ring
  · intro x hx
    simp only [mem_filter, mem_univ, true_and] at hx
    rw [hq x hx]
    ext <;> field_simp <;> ring
  · intro s hs
    simp only [mem_filter, mem_univ, true_and] at hs
    field_simp
    ring
  · intro x hx
    simp only [mem_filter, mem_univ, true_and] at hx
    rw [hq x hx]
    congr 1
    field_simp
    ring

/-- **The hyperbola identity**: for `p` odd, any character `φ` and `δ ≠ 0`,
`∑_μ φ(μ) η(a ((μ + b)² − δ)) = η(a) (∑_{s ≠ 0} φ((s + δ/s)/2 − b) − ∑_v φ(v − b))`. -/
theorem sum_mulChar_mul_quadraticChar_eq (hp : p ≠ 2) (φ : MulChar (ZMod p) ℂ)
    {a b δ : ZMod p} (hδ : δ ≠ 0) :
    ∑ μ, φ μ * (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) (a * ((μ + b) ^ 2 - δ)) =
      (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) a *
        (∑ s ∈ univ.filter (· ≠ (0 : ZMod p)), φ ((s + δ / s) / 2 - b) - ∑ v, φ (v - b)) := by
  set η := (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)
  have hF : ringChar (ZMod p) ≠ 2 := by rwa [ZMod.ringChar_zmod_n]
  have hcard (c : ZMod p) : η c = ((univ.filter fun w : ZMod p => w ^ 2 = c).card : ℂ) - 1 := by
    have h := quadraticChar_card_sqrts hF c
    rw [Set.toFinset_ofPred] at h
    have h' : ((quadraticChar (ZMod p) c : ℤ) : ℂ) =
        (((univ.filter fun w : ZMod p => w ^ 2 = c).card : ℤ) : ℂ) - 1 := by
      rw [h]
      push_cast
      ring
    simpa [η] using h'
  have hshift : ∑ μ, φ μ * η (a * ((μ + b) ^ 2 - δ)) = η a * ∑ v, φ (v - b) * η (v ^ 2 - δ) := by
    rw [mul_sum, ← Equiv.sum_comp (Equiv.subRight b)]
    refine sum_congr rfl fun v _ => ?_
    simp only [Equiv.subRight_apply, sub_add_cancel, map_mul]
    ring
  rw [hshift]
  congr 1
  simp_rw [hcard, mul_sub, mul_one, sum_sub_distrib]
  rw [sum_mul_card_sq_eq_sub_sq hp hδ (fun v => φ (v - b))]

example := sum_mulChar_mul_quadraticChar_eq (p := 3) (by norm_num) 1 (a := 1) (b := 0) one_ne_zero

/-- **Weil's bound for `φ(μ) η(G(μ))`, `G` quadratic**: for `p` odd, `φ ≠ 1`, `η` the Legendre
symbol and `δ ≠ 0`, `|∑_μ φ(μ) η(a ((μ + b)² − δ))| ≤ 2 √p`. -/
theorem norm_sum_mulChar_mul_quadraticChar_le (hp : p ≠ 2) {φ : MulChar (ZMod p) ℂ} (hφ : φ ≠ 1)
    {a b δ : ZMod p} (hδ : δ ≠ 0) :
    ‖∑ μ, φ μ * (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)
      (a * ((μ + b) ^ 2 - δ))‖ ≤ 2 * √p := by
  set η := (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)
  have hF : ringChar (ZMod p) ≠ 2 := by rwa [ZMod.ringChar_zmod_n]
  have h2 : (2 : ZMod p) ≠ 0 := Ring.two_ne_zero hF
  have hp3 : 3 ≤ p := by have := (Fact.out : p.Prime).two_le; omega
  have hzero : ∑ v, φ (v - b) = 0 :=
    (Equiv.sum_comp (Equiv.subRight b) φ).trans (MulChar.sum_eq_zero_of_ne_one hφ)
  set Q : (ZMod p)[X] := C (2 ^ (p - 2)) * X ^ 2 + C (-(2 ^ (p - 2) * (2 * b))) * X +
    C (2 ^ (p - 2) * δ) with hQ
  have hpoly : ∑ s ∈ univ.filter (· ≠ (0 : ZMod p)), φ ((s + δ / s) / 2 - b) =
      ∑ s, φ ((X ^ (p - 2) * Q).eval s) := by
    rw [sum_filter]
    refine sum_congr rfl fun s _ => ?_
    split_ifs with hs
    · have key : (2 * s) ^ (p - 2) * (2 * s) = 1 := by
        rw [← pow_succ, show p - 2 + 1 = p - 1 by omega]
        exact ZMod.pow_card_sub_one_eq_one (mul_ne_zero h2 hs)
      have hinv : (2 * s) ^ (p - 2) = (2 * s)⁻¹ := eq_inv_of_mul_eq_one_left key
      congr 1
      simp only [hQ, eval_mul, eval_pow, eval_X, eval_add, eval_C]
      rw [show s ^ (p - 2) * (2 ^ (p - 2) * s ^ 2 + -(2 ^ (p - 2) * (2 * b)) * s +
          2 ^ (p - 2) * δ) = (2 * s) ^ (p - 2) * (s ^ 2 - 2 * b * s + δ) by rw [mul_pow]; ring,
        hinv]
      field_simp
      ring
    · rw [not_not] at hs
      rw [hs, eval_mul, eval_pow, eval_X, zero_pow (by omega), zero_mul, MulChar.map_zero]
  have hQ2 : Q.natDegree = 2 := natDegree_quadratic (pow_ne_zero _ h2)
  have hQ0 : Q ≠ 0 := fun h => by rw [h, natDegree_zero] at hQ2; omega
  have hXQ : ¬X ∣ Q := by
    intro h
    have hc : Q.coeff 0 = 2 ^ (p - 2) * δ := by
      rw [hQ, coeff_add, coeff_add, coeff_C_mul_X_pow, coeff_C_mul_X, coeff_C_zero,
        ite_eq_right (by norm_num), ite_eq_right (by norm_num), zero_add, zero_add]
    exact mul_ne_zero (pow_ne_zero _ h2) hδ (hc ▸ X_dvd_iff.mp h)
  have hco : Nat.Coprime (orderOf φ) (p - 2) := by
    have hd := MulChar.orderOf_dvd_card_sub_one (ZMod p) φ
    rw [ZMod.card, show p - 1 = p - 2 + 1 by omega] at hd
    exact Nat.Coprime.coprime_dvd_left hd (Nat.coprime_self_add_left.mpr (Nat.coprime_one_left _))
  have hW := norm_sum_mulChar_eval_le_of_pow_mul_mul hφ monic_X irreducible_X hXQ hco
  rw [natDegree_mul X_ne_zero hQ0, natDegree_X, hQ2] at hW
  rw [sum_mulChar_mul_quadraticChar_eq hp φ hδ, hzero, sub_zero, hpoly, norm_mul]
  calc ‖η a‖ * ‖∑ s, φ ((X ^ (p - 2) * Q).eval s)‖ ≤ 1 * (((1 + 2 : ℕ) : ℝ) - 1) * √p := by
        rw [mul_assoc]
        exact mul_le_mul (DirichletCharacter.norm_le_one _ _) hW (norm_nonneg _) zero_le_one
    _ = 2 * √p := by push_cast; ring

section Examples

attribute [local instance] fact_prime_71

example := sum_mul_card_sq_eq_sub_sq (p := 71) (by norm_num) (δ := 1) one_ne_zero fun _ => 1

/-- For a character `χ` of order `5` of `𝔽₇₁`: `|∑_μ χ(μ) η(μ² − 1)| ≤ 2 √71`. -/
example : ∃ χ : MulChar (ZMod 71) ℂ, orderOf χ = 5 ∧
    ‖∑ μ : ZMod 71, χ μ * (quadraticChar (ZMod 71)).ringHomComp (Int.castRingHom ℂ)
      (1 * ((μ + 0) ^ 2 - 1))‖ ≤ 2 * √71 := by
  obtain ⟨χ, hχ⟩ := exists_mulChar_zmod71_orderOf_eq_five
  exact ⟨χ, hχ, norm_sum_mulChar_mul_quadraticChar_le (by norm_num)
    (by rintro rfl; rw [orderOf_one] at hχ; omega) one_ne_zero⟩

end Examples

end Transformer.Weil
