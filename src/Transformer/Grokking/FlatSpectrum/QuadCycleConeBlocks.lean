module

public import Transformer.Grokking.FlatSpectrum.QuadCycleConeBound
public import Transformer.Grokking.FlatSpectrum.QuadCycleTwist
public import Transformer.Grokking.FlatSpectrum.ScaleBlocks

/-!
# Every scaling block of the generic four-cycle matrix is at least `−4p`

Source: `review/flat_spectrum.md`, XS5 (added). The `χ`-component `T_χ(x) = ∑_λ χ(λ) Φ(λ x)`
satisfies `T_χ(c x) = χ(c⁻¹) T_χ(x)` (`scaleComp_smul`). On such a vector the twisted kernel
`K_χ(x, y) = ∑_ν χ(ν) K(x, ν y)` is `p − 1` copies of `K` (`sum_sum_mul_scaleTwist_of_smul`):
the substitution `y ↦ ν⁻¹ y` turns `conj T_χ(y)` into `conj χ(ν) conj T_χ(y)`. With
`(p − 1)² ⟨Φ, K_χ Φ⟩ = ⟨T_χ, K_χ T_χ⟩` (`natCast_sq_mul_sum_scaleTwist`), the lower bound
`Re ⟨Φ, A Φ⟩ ≥ −4p ‖Φ‖²` (`neg_four_mul_le_re_sum_quadCycleGeneric`) and
`‖T_χ‖² ≤ (p − 1)² ‖Φ‖²` (`sum_sum_norm_sq_scaleComp`), for the generic part `A`:

  `Re ∑_{x, y} Φ(x) conj Φ(y) A_χ(x, y) ≥ −4p (p − 1) ∑ |Φ|²`.

`A_χ / (p − 1)` is the `χ`-block of `A`, so every block is `≥ −4p`: the lower half of
`‖block‖ = O(p)`. The upper half is open.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveQuadCycleConeBlocks : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- `T_χ(c x) = χ(c⁻¹) T_χ(x)` for `c ≠ 0`. -/
lemma scaleComp_smul (χ : MulChar (ZMod p) ℂ) (Φ : ZMod p × ZMod p → ℂ) {c : ZMod p}
    (hc : c ≠ 0) (x : ZMod p × ZMod p) : scaleComp χ Φ (c • x) = χ c⁻¹ * scaleComp χ Φ x := by
  unfold scaleComp
  rw [mul_sum, ← Equiv.sum_comp (Equiv.mulLeft₀ c⁻¹ (inv_ne_zero hc))]
  refine sum_congr rfl fun μ _ => ?_
  simp only [Equiv.mulLeft₀_apply]
  rw [smul_smul, show c⁻¹ * μ * c = μ by field_simp, map_mul]
  ring

example := scaleComp_smul (p := 2) 1 0 one_ne_zero 0

/-- On a vector with `T(c x) = χ(c⁻¹) T(x)` the twisted kernel is `p − 1` copies of `K`:
`∑ T(x) conj T(y) K_χ(x, y) = (p − 1) ∑ T(x) conj T(y) K(x, y)`. -/
lemma sum_sum_mul_scaleTwist_of_smul (χ : MulChar (ZMod p) ℂ) {T : ZMod p × ZMod p → ℂ}
    (hT : ∀ c : ZMod p, c ≠ 0 → ∀ x, T (c • x) = χ c⁻¹ * T x)
    (K : ZMod p × ZMod p → ZMod p × ZMod p → ℂ) :
    ∑ x, ∑ y, T x * star (T y) * scaleTwist χ K x y =
      ((p - 1 : ℕ) : ℂ) * ∑ x, ∑ y, T x * star (T y) * K x y := by
  set S := ∑ x, ∑ y, T x * star (T y) * K x y
  have hν (ν : ZMod p) : χ ν * ∑ x, ∑ y, T x * star (T y) * K x (ν • y) =
      if ν = 0 then 0 else S := by
    by_cases hν : ν = 0
    · simp [hν, MulChar.map_zero χ]
    · rw [ite_eq_right_iff.mpr fun h => absurd h hν, mul_sum]
      refine sum_congr rfl fun x _ => ?_
      rw [← sum_smul_eq (inv_ne_zero hν) fun y => T x * star (T y) * K x (ν • y), mul_sum]
      refine sum_congr rfl fun y _ => ?_
      rw [smul_smul, mul_inv_cancel₀ hν, one_smul, hT _ (inv_ne_zero hν), inv_inv, star_mul]
      linear_combination (T x * star (T y) * K x y) * star_mulChar_mul_self χ hν
  calc ∑ x, ∑ y, T x * star (T y) * scaleTwist χ K x y
      = ∑ ν, χ ν * ∑ x, ∑ y, T x * star (T y) * K x (ν • y) := by
        unfold scaleTwist
        simp_rw [mul_sum]
        symm
        rw [sum_comm]
        refine sum_congr rfl fun x _ => ?_
        rw [sum_comm]
        exact sum_congr rfl fun y _ => sum_congr rfl fun ν _ => by ring
    _ = ∑ ν : ZMod p, if ν = 0 then 0 else S := sum_congr rfl fun ν _ => hν ν
    _ = ((p - 1 : ℕ) : ℂ) * S := by
        rw [sum_ite, sum_const_zero, zero_add, sum_const, nsmul_eq_mul]
        congr 2
        simpa only [ne_eq] using card_filter_ne_zero (p := p)

example := sum_sum_mul_scaleTwist_of_smul (p := 2) 1 (T := 0) (fun _ _ _ => by simp) 0

/-- **Every scaling block of the generic four-cycle matrix is at least `−4p`**: for `p ≠ 2, 3`
and every character `χ` of `𝔽_p^×`,
`Re ∑_{x, y} Φ(x) conj Φ(y) A_χ(x, y) ≥ −4p (p − 1) ∑ |Φ|²` with `A_χ = (p − 1) × block`. -/
theorem neg_le_re_sum_scaleTwist_quadCycleGeneric (hp : p ≠ 2) (hp3 : p ≠ 3)
    (χ : MulChar (ZMod p) ℂ) (Φ : ZMod p × ZMod p → ℂ) :
    -(4 * p * (p - 1 : ℕ) * ∑ x, ‖Φ x‖ ^ 2) ≤
      (∑ x, ∑ y, Φ x * star (Φ y) * scaleTwist χ quadCycleGeneric x y).re := by
  set n : ℝ := ((p - 1 : ℕ) : ℝ) with hn_def
  set N := ∑ x, ‖Φ x‖ ^ 2
  set NT := ∑ x, ‖scaleComp χ Φ x‖ ^ 2
  have hn : 0 < n := by
    have := (Fact.out : p.Prime).two_le
    rw [hn_def]
    exact_mod_cast (show 0 < p - 1 by omega)
  have hpos : (0 : ℝ) ≤ p := Nat.cast_nonneg p
  have hid := (natCast_sq_mul_sum_scaleTwist (fun c hc x y => quadCycleGeneric_smul hc x y)
    χ Φ).trans
      (sum_sum_mul_scaleTwist_of_smul χ (fun c hc x => scaleComp_smul χ Φ hc x) quadCycleGeneric)
  have hre : n ^ 2 * (∑ x, ∑ y, Φ x * star (Φ y) * scaleTwist χ quadCycleGeneric x y).re =
      n * (∑ x, ∑ y, scaleComp χ Φ x * star (scaleComp χ Φ y) * quadCycleGeneric x y).re := by
    have h := congrArg Complex.re hid
    rwa [show ((p - 1 : ℕ) : ℂ) = ((n : ℝ) : ℂ) by rw [hn_def, Complex.ofReal_natCast],
      ← Complex.ofReal_pow, Complex.re_ofReal_mul, Complex.re_ofReal_mul] at h
  have hA := neg_four_mul_le_re_sum_quadCycleGeneric hp hp3 (scaleComp χ Φ)
  have hT : NT ≤ n ^ 2 * N := by
    have h := sum_sum_norm_sq_scaleComp Φ
    rw [← hn_def] at h
    rw [← h]
    exact single_le_sum (f := fun ψ : DirichletCharacter ℂ p => ∑ x, ‖scaleComp ψ Φ x‖ ^ 2)
      (fun _ _ => by positivity) (mem_univ χ)
  have h : n ^ 2 * (-(4 * p * n * N)) ≤
      n ^ 2 * (∑ x, ∑ y, Φ x * star (Φ y) * scaleTwist χ quadCycleGeneric x y).re := by
    rw [hre]
    calc n ^ 2 * (-(4 * p * n * N)) = n * (-(4 * p * (n ^ 2 * N))) := by ring
      _ ≤ n * (-(4 * p * NT)) := by
          refine mul_le_mul_of_nonneg_left (neg_le_neg ?_) hn.le
          exact mul_le_mul_of_nonneg_left hT (by positivity)
      _ ≤ _ := mul_le_mul_of_nonneg_left hA hn.le
  exact le_of_mul_le_mul_left h (by positivity)

example := neg_le_re_sum_scaleTwist_quadCycleGeneric (p := 5) (by decide) (by decide) 1 0

end Transformer.Grokking.FlatSpectrum
