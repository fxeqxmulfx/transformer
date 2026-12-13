module

public import Mathlib.RingTheory.RootsOfUnity.AlgebraicallyClosed
public import Mathlib.Analysis.Complex.Polynomial.Basic
public import Mathlib.RingTheory.RootsOfUnity.Complex
public import Mathlib.NumberTheory.MulChar.Duality
public import Mathlib.NumberTheory.LegendreSymbol.Basic
public import Transformer.Weil.Hyperbola

/-!
# Weil's bound for `χ(ν) η(F(ν))`, `F` an even quartic

For every character `χ` of `𝔽_p`, `p` odd, `η` the Legendre symbol and `δ ≠ 0`:

  `|∑_ν χ(ν) η(a ((ν² + b)² − δ))| ≤ 4 √p`.

* `χ(−1) = −1`: the sum is `0`, by `ν ↦ −ν`.
* `χ(−1) = 1`: `χ = ψ²` for a character `ψ`. A character `ω` of order `p − 1` generates all
  characters, `ω(−1) = −1` as `ω^{(p − 1)/2} ≠ 1`, so `χ = ω^j` with `j` even. Then
  `#{ν | ν² = μ} = 1 + η(μ)` gives `∑_μ ψ(μ) η(G(μ)) + ∑_μ (ψ η)(μ) η(G(μ))` with
  `G(μ) = a ((μ + b)² − δ)`, two sums of `Hyperbola`: at most `2 √p` each for a nontrivial
  character, and at most `2` for the trivial one, where the hyperbola identity leaves
  `−η(a) #{s ≠ 0 | s² − 2 b s + δ = 0}`.
-/

@[expose] public section

namespace Transformer.Weil

open Polynomial Finset

variable {p : ℕ} [Fact p.Prime]

/-- A monic quadratic has at most two roots: `#{s | s² − 2 b s + δ = 0} ≤ 2`. -/
lemma card_filter_quadratic_le (b δ : ZMod p) :
    (univ.filter fun s : ZMod p => s ^ 2 - 2 * b * s + δ = 0).card ≤ 2 := by
  by_cases h : ∃ s₀ : ZMod p, s₀ ^ 2 - 2 * b * s₀ + δ = 0
  · obtain ⟨s₀, hs₀⟩ := h
    refine (card_le_card fun s hs => ?_).trans (card_le_two (a := s₀) (b := 2 * b - s₀))
    simp only [mem_filter, mem_univ, true_and] at hs
    have h0 : (s - s₀) * (s - (2 * b - s₀)) = 0 := by linear_combination hs - hs₀
    rcases mul_eq_zero.mp h0 with h1 | h1
    · simp [sub_eq_zero.mp h1]
    · simp [sub_eq_zero.mp h1]
  · simp only [not_exists] at h
    simp [h]

/-- **The trivial character**: `|∑_μ 1(μ) η(a ((μ + b)² − δ))| ≤ 2` for `p` odd and `δ ≠ 0`. -/
theorem norm_sum_one_mul_quadraticChar_le (hp : p ≠ 2) {a b δ : ZMod p} (hδ : δ ≠ 0) :
    ‖∑ μ, (1 : MulChar (ZMod p) ℂ) μ * (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)
      (a * ((μ + b) ^ 2 - δ))‖ ≤ 2 := by
  have hone (z : ZMod p) : (1 : MulChar (ZMod p) ℂ) z = if z = 0 then 0 else 1 := by
    split_ifs with hz
    · rw [hz, MulChar.map_zero]
    · exact MulChar.one_apply (Ne.isUnit hz)
  have hT : (univ.filter (· ≠ (0 : ZMod p))).card = p - 1 := by
    rw [filter_ne' (univ : Finset (ZMod p)) 0, card_erase_of_mem (mem_univ _), card_univ,
      ZMod.card]
  set Z := (univ.filter (· ≠ (0 : ZMod p))).filter fun s => (s + δ / s) / 2 - b = 0
  have hsum : ∑ v, (1 : MulChar (ZMod p) ℂ) (v - b) = ((p - 1 : ℕ) : ℂ) := by
    have h := Equiv.sum_comp (Equiv.subRight b) (1 : MulChar (ZMod p) ℂ)
    simp only [Equiv.subRight_apply] at h
    rw [h, MulChar.sum_one_eq_card_units, ZMod.card_units]
  have hS : ∑ s ∈ univ.filter (· ≠ (0 : ZMod p)), (1 : MulChar (ZMod p) ℂ) ((s + δ / s) / 2 - b) +
      Z.card = ((p - 1 : ℕ) : ℂ) := by
    simp_rw [hone]
    rw [sum_ite, sum_const_zero, zero_add, sum_const, nsmul_one, ← Nat.cast_add, ← hT,
      add_comm, card_filter_add_card_filter_not]
  have hZ : Z.card ≤ 2 := by
    refine (card_le_card fun s hs => ?_).trans (card_filter_quadratic_le b δ)
    simp only [Z, mem_filter, mem_univ, true_and] at hs ⊢
    obtain ⟨hs0, h⟩ := hs
    have h2 : (2 : ZMod p) ≠ 0 := Ring.two_ne_zero (by rwa [ZMod.ringChar_zmod_n])
    field_simp at h
    linear_combination h
  rw [sum_mulChar_mul_quadraticChar_eq hp 1 hδ, hsum, ← hS, sub_add_cancel_left, norm_mul,
    norm_neg, Complex.norm_natCast]
  calc ‖(quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) a‖ * (Z.card : ℝ)
      ≤ 1 * 2 := mul_le_mul (DirichletCharacter.norm_le_one _ _) (by exact_mod_cast hZ)
        (Nat.cast_nonneg _) zero_le_one
    _ = 2 := one_mul 2

/-- **Weil's bound for `φ(μ) η(G(μ))`, every `φ`**: `|∑_μ φ(μ) η(a ((μ + b)² − δ))| ≤ 2 √p`
for `p` odd and `δ ≠ 0`. -/
theorem norm_sum_mulChar_mul_quadraticChar_le_two_sqrt (hp : p ≠ 2) (φ : MulChar (ZMod p) ℂ)
    {a b δ : ZMod p} (hδ : δ ≠ 0) :
    ‖∑ μ, φ μ * (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)
      (a * ((μ + b) ^ 2 - δ))‖ ≤ 2 * √p := by
  rcases eq_or_ne φ 1 with rfl | hφ
  · refine (norm_sum_one_mul_quadraticChar_le hp hδ).trans ?_
    have : (1 : ℝ) ≤ √p := Real.one_le_sqrt.mpr (by exact_mod_cast (Fact.out : p.Prime).one_le)
    linarith
  · exact norm_sum_mulChar_mul_quadraticChar_le hp hφ hδ

example := norm_sum_one_mul_quadraticChar_le (p := 3) (a := 1) (b := 0) (by norm_num) one_ne_zero

example := norm_sum_mulChar_mul_quadraticChar_le_two_sqrt (p := 3) (by norm_num) 1 (a := 1) (b := 0)
  one_ne_zero

/-- `ℂ` has the roots of unity that the characters of `(ZMod p)ˣ` need. -/
local instance instHasEnoughRootsOfUnityEvenQuartic :
    HasEnoughRootsOfUnity ℂ (Monoid.exponent (ZMod p)ˣ) :=
  have : NeZero (Monoid.exponent (ZMod p)ˣ) := ⟨Monoid.exponent_ne_zero_of_finite⟩
  IsSepClosed.hasEnoughRootsOfUnity ℂ _

/-- **Even characters are squares**: for `p` odd, a character `χ` of `𝔽_p` with `χ(−1) = 1` is
`ψ²` for a character `ψ`. A character `ω` of order `p − 1` generates them all, and
`ω(−1) = −1`, else `ω^{(p − 1)/2} = 1`; so `χ = ω^n` with `n` even. -/
theorem exists_sq_eq_of_apply_neg_one (hp : p ≠ 2) {χ : MulChar (ZMod p) ℂ} (hχ : χ (-1) = 1) :
    ∃ ψ : MulChar (ZMod p) ℂ, ψ ^ 2 = χ := by
  have hp3 : 2 < p := (Fact.out : p.Prime).two_le.lt_of_ne' hp
  obtain ⟨ω, hω⟩ := MulChar.exists_mulChar_orderOf_eq_card_units (ZMod p)
    (Complex.isPrimitiveRoot_exp _ Fintype.card_ne_zero)
  rw [ZMod.card_units] at hω
  have htop : Subgroup.zpowers ω = ⊤ := Subgroup.eq_top_of_card_eq _ (by
    rw [Nat.card_zpowers, hω, MulChar.card_eq_card_units_of_hasEnoughRootsOfUnity,
      Nat.card_eq_fintype_card, ZMod.card_units])
  obtain ⟨n, rfl⟩ : χ ∈ Submonoid.powers ω :=
    mem_powers_iff_mem_zpowers.mpr (htop ▸ Subgroup.mem_top χ)
  have hneg : ω (-1) = -1 := by
    have h1 : ω (-1) * ω (-1) = 1 := by rw [← map_mul, neg_one_mul, neg_neg, map_one]
    refine (mul_self_eq_one_iff.mp h1).resolve_left fun h => ?_
    have hpow : ω ^ (p / 2) = 1 := MulChar.ext fun x => by
      rw [MulChar.pow_apply_coe, MulChar.one_apply_coe, ← map_pow]
      rcases ZMod.pow_div_two_eq_neg_one_or_one p x.ne_zero with hx | hx
      · rw [hx, map_one]
      · rw [hx, h]
    have := Nat.le_of_dvd (Nat.div_pos hp3.le two_pos) (hω ▸ orderOf_dvd_of_pow_eq_one hpow)
    omega
  rcases Nat.even_or_odd n with ⟨m, rfl⟩ | hn
  · exact ⟨ω ^ m, by rw [← pow_mul, mul_two]⟩
  · rw [MulChar.pow_apply' _ hn.pos.ne', hneg, hn.neg_one_pow] at hχ
    norm_num at hχ

example := exists_sq_eq_of_apply_neg_one (p := 3) (χ := 1) (by norm_num)
  (MulChar.one_apply isUnit_one.neg)

/-- **Counting square roots**: `#{ν | ν² = μ} = 1 + η(μ)`, so `∑_ν g(ν²) = ∑_μ (1 + η(μ)) g(μ)`
for `p` odd. -/
theorem sum_comp_sq_eq (hp : p ≠ 2) (g : ZMod p → ℂ) :
    ∑ ν, g (ν ^ 2) =
      ∑ μ, (1 + (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) μ) * g μ := by
  rw [← sum_fiberwise univ (fun ν : ZMod p => ν ^ 2) fun ν => g (ν ^ 2)]
  refine sum_congr rfl fun μ _ => ?_
  rw [sum_congr rfl fun ν hν => congrArg g (mem_filter.mp hν).2, sum_const, nsmul_eq_mul]
  congr 1
  have h := quadraticChar_card_sqrts (F := ZMod p) (by rwa [ZMod.ringChar_zmod_n]) μ
  rw [Set.toFinset_ofPred] at h
  rw [MulChar.ringHomComp_apply, eq_intCast, add_comm]
  exact_mod_cast h

example := sum_comp_sq_eq (p := 3) (by norm_num) fun _ => 0

/-- **Weil's bound for `χ(ν) η(F(ν))`, `F` an even quartic**: for `p` odd, any character `χ` of
`𝔽_p`, `η` the Legendre symbol and `δ ≠ 0`, `|∑_ν χ(ν) η(a ((ν² + b)² − δ))| ≤ 4 √p`. -/
theorem norm_sum_mulChar_mul_quadraticChar_sq_le (hp : p ≠ 2) (χ : MulChar (ZMod p) ℂ)
    {a b δ : ZMod p} (hδ : δ ≠ 0) :
    ‖∑ ν, χ ν * (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)
      (a * ((ν ^ 2 + b) ^ 2 - δ))‖ ≤ 4 * √p := by
  set η := (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)
  have h1 : χ (-1) * χ (-1) = 1 := by rw [← map_mul, neg_one_mul, neg_neg, map_one]
  rcases mul_self_eq_one_iff.mp h1 with hχ | hχ
  · obtain ⟨ψ, rfl⟩ := exists_sq_eq_of_apply_neg_one hp hχ
    have hsq (ν : ZMod p) : (ψ ^ 2) ν * η (a * ((ν ^ 2 + b) ^ 2 - δ)) =
        (fun μ => ψ μ * η (a * ((μ + b) ^ 2 - δ))) (ν ^ 2) := by
      rw [MulChar.pow_apply' _ two_ne_zero, ← map_pow]
    rw [sum_congr rfl fun ν _ => hsq ν, sum_comp_sq_eq hp fun μ => ψ μ * η (a * ((μ + b) ^ 2 - δ))]
    simp_rw [add_mul, one_mul, sum_add_distrib]
    have h2 : ∑ μ, η μ * (ψ μ * η (a * ((μ + b) ^ 2 - δ))) =
        ∑ μ, (ψ * η) μ * η (a * ((μ + b) ^ 2 - δ)) :=
      sum_congr rfl fun μ _ => by rw [MulChar.mul_apply]; ring
    rw [h2]
    calc _ ≤ _ := norm_add_le _ _
      _ ≤ 2 * √p + 2 * √p :=
        add_le_add (norm_sum_mulChar_mul_quadraticChar_le_two_sqrt hp _ hδ)
          (norm_sum_mulChar_mul_quadraticChar_le_two_sqrt hp _ hδ)
      _ = 4 * √p := by ring
  · have hS : ∑ ν, χ ν * η (a * ((ν ^ 2 + b) ^ 2 - δ)) =
        -∑ ν, χ ν * η (a * ((ν ^ 2 + b) ^ 2 - δ)) := by
      conv_lhs => rw [← Equiv.sum_comp (Equiv.neg (ZMod p))]
      rw [neg_eq_neg_one_mul, mul_sum]
      refine sum_congr rfl fun ν _ => ?_
      rw [Equiv.neg_apply, neg_sq, neg_eq_neg_one_mul ν, map_mul χ (-1) ν, hχ]
      ring
    rw [self_eq_neg.mp hS, norm_zero]
    positivity

example := norm_sum_mulChar_mul_quadraticChar_sq_le (p := 3) (by norm_num) 1 (a := 1) (b := 0)
  one_ne_zero

end Transformer.Weil
