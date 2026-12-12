module

public import Transformer.Grokking.FlatSpectrum.Basic
public import Transformer.Grokking.FlatSpectrum.QuadTwoVariableAverage

/-!
# The generic four-cycles of `a² + a b + b²`

Source: `review/flat_spectrum.md`, XS5 (added). On the pairs `x = (b, d)`, `y = (b', d')` with
`(b − d)² ≠ (b' − d')²` the four-cycle count is `1 + η(Δ(x, y))` (`quadCycles_eq`), with
`Δ(x, y) = quadCycleDisc (b − d) (b + d) (b' − d') (b' + d')`. For any `Φ` on `𝔽_p²`,

  `|∑_{x, y generic} Φ(x) conj Φ(y) η(Δ(x, y))| ≤ √(7 p³ √p) ∑ |Φ|²`

for `p ≥ 5`: Cauchy–Schwarz in `x` leaves `∑_{y, z} conj Φ(y) Φ(z) ∑_x A(x, y) A(x, z)` with
`A(x, y) = [generic] η(Δ(x, y))` real, the inner sum is the two-variable correlation `W` at
`L y`, `L z` for the bijection `L(b, d) = (b − d, b + d)`, and
`sum_sum_mul_norm_quadCycleCorr_le` bounds the rest.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveQuadCycleEnergy : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- `(b, d) ↦ (b − d, b + d)`, a bijection of `𝔽_p²` for `p` odd. -/
def subAddEquiv (hp : p ≠ 2) : ZMod p × ZMod p ≃ ZMod p × ZMod p where
  toFun x := (x.1 - x.2, x.1 + x.2)
  invFun y := ((y.2 + y.1) / 2, (y.2 - y.1) / 2)
  left_inv x := by
    have := two_ne_zero_of_ne hp
    ext <;> field_simp <;> ring
  right_inv y := by
    have := two_ne_zero_of_ne hp
    ext <;> field_simp <;> ring

/-- The Legendre symbol in `ℂ` is real. -/
lemma star_quadraticChar (a : ZMod p) :
    star ((quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) a) =
      (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) a := by
  simp [MulChar.ringHomComp_apply]

example := star_quadraticChar (p := 2) 1

/-- The generic part `A(x, y) = [(b − d)² ≠ (b' − d')²] η(Δ(x, y))` of the four-cycle count. -/
noncomputable def quadCycleGeneric (x y : ZMod p × ZMod p) : ℂ :=
  if (x.1 - x.2) ^ 2 ≠ (y.1 - y.2) ^ 2 then
    (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)
      (quadCycleDisc (x.1 - x.2) (x.1 + x.2) (y.1 - y.2) (y.1 + y.2))
  else 0

/-- `∑_x A(x, y) A(x, z) = W(L y, L z)`. -/
lemma sum_quadCycleGeneric_mul (hp : p ≠ 2) (y z : ZMod p × ZMod p) :
    ∑ x, quadCycleGeneric x y * quadCycleGeneric x z =
      quadCycleCorr (subAddEquiv hp y) (subAddEquiv hp z) := by
  conv_rhs => rw [quadCycleCorr, ← Equiv.sum_comp (subAddEquiv hp)]
  refine sum_congr rfl fun x _ => ?_
  simp only [quadCycleGeneric, subAddEquiv, Equiv.coe_fn_mk]
  by_cases h1 : (x.1 - x.2) ^ 2 = (y.1 - y.2) ^ 2 <;>
    by_cases h2 : (x.1 - x.2) ^ 2 = (z.1 - z.2) ^ 2 <;> simp [h1, h2]

example := sum_quadCycleGeneric_mul (p := 3) (by decide) (0, 0) (1, 0)

/-- **The generic four-cycles**: `|∑_{x, y} Φ(x) conj Φ(y) A(x, y)| ≤ √(7 p³ √p) ∑ |Φ|²`. -/
theorem norm_sum_quadCycleGeneric_le (hp5 : 5 ≤ p) (Φ : ZMod p × ZMod p → ℂ) :
    ‖∑ x, ∑ y, Φ x * star (Φ y) * quadCycleGeneric x y‖ ≤
      √(7 * p ^ 3 * √p) * ∑ x, ‖Φ x‖ ^ 2 := by
  have hp : p ≠ 2 := by omega
  set e := subAddEquiv hp
  set V : ZMod p × ZMod p → ℂ := fun x => ∑ y, star (Φ y) * quadCycleGeneric x y
  set N := ∑ x, ‖Φ x‖ ^ 2
  have hN : 0 ≤ N := sum_nonneg fun _ _ => sq_nonneg _
  have hE : ∑ x, ∑ y, Φ x * star (Φ y) * quadCycleGeneric x y = ∑ x, star (star (Φ x)) * V x := by
    refine sum_congr rfl fun x _ => ?_
    rw [star_star, mul_sum]
    exact sum_congr rfl fun y _ => by ring
  have hV : ∑ x, ‖V x‖ ^ 2 ≤ 7 * p ^ 3 * √p * N := by
    have hexp : ((∑ x, ‖V x‖ ^ 2 : ℝ) : ℂ) = ∑ y, ∑ z, star (Φ y) * Φ z *
        quadCycleCorr (e y) (e z) := by
      have : ((∑ x, ‖V x‖ ^ 2 : ℝ) : ℂ) = ∑ x, V x * star (V x) := by
        push_cast
        exact sum_congr rfl fun x _ => by rw [Complex.star_def, Complex.mul_conj']
      rw [this]
      simp only [V, star_sum, star_mul', star_star, sum_mul_sum]
      rw [sum_comm]
      refine sum_congr rfl fun y _ => ?_
      rw [sum_comm]
      refine sum_congr rfl fun z _ => ?_
      rw [← sum_quadCycleGeneric_mul hp, mul_sum]
      refine sum_congr rfl fun x _ => ?_
      have hs : star (quadCycleGeneric x z) = quadCycleGeneric x z := by
        unfold quadCycleGeneric
        split_ifs
        · exact star_quadraticChar _
        · exact star_zero _
      rw [hs]
      ring
    have hle : ∑ x, ‖V x‖ ^ 2 ≤ ∑ y, ∑ z, ‖Φ y‖ * ‖Φ z‖ * ‖quadCycleCorr (e y) (e z)‖ := by
      calc ∑ x, ‖V x‖ ^ 2 = ‖((∑ x, ‖V x‖ ^ 2 : ℝ) : ℂ)‖ :=
            (Complex.norm_of_nonneg (sum_nonneg fun _ _ => sq_nonneg _)).symm
        _ ≤ _ := by
            rw [hexp]
            refine (norm_sum_le _ _).trans (sum_le_sum fun y _ => (norm_sum_le _ _).trans
              (sum_le_sum fun z _ => ?_))
            rw [norm_mul, norm_mul, norm_star]
    have hre : ∑ y, ∑ z, ‖Φ y‖ * ‖Φ z‖ * ‖quadCycleCorr (e y) (e z)‖ =
        ∑ y, ∑ z, ‖Φ (e.symm y)‖ * ‖Φ (e.symm z)‖ * ‖quadCycleCorr y z‖ := by
      conv_rhs => rw [← Equiv.sum_comp e]
      refine sum_congr rfl fun y _ => ?_
      conv_rhs => rw [← Equiv.sum_comp e]
      simp only [Equiv.symm_apply_apply]
    have hN' : ∑ y, ‖Φ (e.symm y)‖ ^ 2 = N := Equiv.sum_comp e.symm fun y => ‖Φ y‖ ^ 2
    have := sum_sum_mul_norm_quadCycleCorr_le hp5 (w := fun y => ‖Φ (e.symm y)‖)
      fun _ => norm_nonneg _
    rw [hN'] at this
    linarith
  calc ‖∑ x, ∑ y, Φ x * star (Φ y) * quadCycleGeneric x y‖
      ≤ √N * √(∑ x, ‖V x‖ ^ 2) := by
        rw [hE]
        have := norm_sum_star_mul_le univ (fun x => star (Φ x)) V
        simp only [norm_star] at this
        exact this
    _ ≤ √N * √(7 * p ^ 3 * √p * N) :=
        mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hV) (Real.sqrt_nonneg _)
    _ = √(7 * p ^ 3 * √p) * N := by
        rw [Real.sqrt_mul (by positivity), mul_comm, mul_assoc, Real.mul_self_sqrt hN]

example := norm_sum_quadCycleGeneric_le (p := 5) (by norm_num) fun _ => 1

end Transformer.Grokking.FlatSpectrum
