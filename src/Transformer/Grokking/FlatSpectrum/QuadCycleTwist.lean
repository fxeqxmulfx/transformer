module

public import Transformer.Grokking.FlatSpectrum.QuadCycleEnergy
public import Transformer.Grokking.FlatSpectrum.ScaleTwist
public import Transformer.Weil.EvenQuartic

/-!
# Twisted entries of the generic four-cycle matrix

Source: `review/flat_spectrum.md`, XS5 (added). The generic matrix
`A(x, y) = [(b − d)² ≠ (b' − d')²] η(Δ(x, y))` of `QuadCycleEnergy` is invariant under scaling,
as `Δ` is a quartic form: `Δ(c x, c y) = c⁴ Δ(x, y)`. Along the line through `y`,

  `Δ(x, ν y) = lead(y) ν⁴ + mid(x, y) ν² + lead(x)`,

with `lead(b, d) = 4 u² (3 s² + u²)` for `u = b − d`, `s = b + d`. When `lead(y) ≠ 0` and the
discriminant `mid² − 4 lead(y) lead(x)` is not `0`, `μ ↦ Δ(x, √μ y)` is `a ((μ + β)² − δ)` with
`δ ≠ 0`, and `Weil.EvenQuartic` bounds the twisted entry `A_χ(x, y) = ∑_ν χ(ν) A(x, ν y)` by
`4 √p`, up to the at most two `ν` with `(b − d)² = ν² (b' − d')²`. Every `A_χ` is at most
`p − 1`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveQuadCycleTwist : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- `lead(b, d) = 4 u² (3 s² + u²)` with `u = b − d`, `s = b + d`: the coefficient of `ν⁴` in
`Δ(x, ν y)` at `y`, and its constant term at `x`. -/
def quadCycleLead (x : ZMod p × ZMod p) : ZMod p :=
  4 * (x.1 - x.2) ^ 2 * (3 * (x.1 + x.2) ^ 2 + (x.1 - x.2) ^ 2)

/-- The coefficient of `ν²` in `Δ(x, ν y)`: `−18 u u' s s' − 3 u² s'² − 3 u'² s² − 8 u² u'²`. -/
def quadCycleMid (x y : ZMod p × ZMod p) : ZMod p :=
  -(18 * (x.1 - x.2) * (y.1 - y.2) * (x.1 + x.2) * (y.1 + y.2)) -
    3 * (x.1 - x.2) ^ 2 * (y.1 + y.2) ^ 2 - 3 * (y.1 - y.2) ^ 2 * (x.1 + x.2) ^ 2 -
    8 * (x.1 - x.2) ^ 2 * (y.1 - y.2) ^ 2

/-- The discriminant `mid(x, y)² − 4 lead(y) lead(x)` of `μ ↦ Δ(x, √μ y)`. -/
def quadCycleDiscr (x y : ZMod p × ZMod p) : ZMod p :=
  quadCycleMid x y ^ 2 - 4 * quadCycleLead y * quadCycleLead x

/-- `Δ(x, ν y) = lead(y) ν⁴ + mid(x, y) ν² + lead(x)`. -/
lemma quadCycleDisc_smul_right (x y : ZMod p × ZMod p) (ν : ZMod p) :
    quadCycleDisc (x.1 - x.2) (x.1 + x.2) ((ν • y).1 - (ν • y).2) ((ν • y).1 + (ν • y).2) =
      quadCycleLead y * (ν ^ 2) ^ 2 + quadCycleMid x y * ν ^ 2 + quadCycleLead x := by
  simp only [Prod.smul_fst, Prod.smul_snd, smul_eq_mul, quadCycleDisc, quadCycleLead,
    quadCycleMid]
  ring

/-- `lead(c x) = (c²)² lead(x)`. -/
lemma quadCycleLead_smul (c : ZMod p) (x : ZMod p × ZMod p) :
    quadCycleLead (c • x) = (c ^ 2) ^ 2 * quadCycleLead x := by
  simp only [quadCycleLead, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
  ring

/-- The discriminant is symmetric. -/
lemma quadCycleDiscr_comm (x y : ZMod p × ZMod p) : quadCycleDiscr x y = quadCycleDiscr y x := by
  simp only [quadCycleDiscr, quadCycleMid, quadCycleLead]
  ring

/-- **Scaling**: `A(c x, c y) = A(x, y)` for `c ≠ 0`, as `Δ(c x, c y) = (c²)² Δ(x, y)`. -/
lemma quadCycleGeneric_smul {c : ZMod p} (hc : c ≠ 0) (x y : ZMod p × ZMod p) :
    quadCycleGeneric (c • x) (c • y) = quadCycleGeneric x y := by
  have hc2 : c ^ 2 ≠ 0 := pow_ne_zero 2 hc
  have hgen : ((c • x).1 - (c • x).2) ^ 2 = ((c • y).1 - (c • y).2) ^ 2 ↔
      (x.1 - x.2) ^ 2 = (y.1 - y.2) ^ 2 := by
    simp only [Prod.smul_fst, Prod.smul_snd, smul_eq_mul, ← mul_sub, mul_pow]
    exact mul_right_inj' hc2
  have hdisc : quadCycleDisc ((c • x).1 - (c • x).2) ((c • x).1 + (c • x).2)
      ((c • y).1 - (c • y).2) ((c • y).1 + (c • y).2) =
      (c ^ 2) ^ 2 * quadCycleDisc (x.1 - x.2) (x.1 + x.2) (y.1 - y.2) (y.1 + y.2) := by
    simp only [Prod.smul_fst, Prod.smul_snd, smul_eq_mul, quadCycleDisc]
    ring
  unfold quadCycleGeneric
  split_ifs with h1 h2 h2
  · rw [hdisc, map_mul, MulChar.ringHomComp_apply, quadraticChar_sq_one' hc2, map_one, one_mul]
  · exact absurd (hgen.mpr (not_not.mp h2)) h1
  · exact absurd (hgen.mp (not_not.mp h1)) h2
  · rfl

example := quadCycleGeneric_smul (p := 5) one_ne_zero 0 0

/-- `|∑_ν χ(ν) η(a ν⁴ + m ν² + c)| ≤ 4 √p` for `p` odd, `a ≠ 0` and `m² − 4 a c ≠ 0`: it is
`η(a ((ν² + m/(2a))² − (m² − 4 a c)/(2a)²))`, and `Weil.EvenQuartic` applies. -/
theorem norm_sum_mulChar_mul_quadraticChar_biquadratic_le (hp : p ≠ 2)
    (χ : MulChar (ZMod p) ℂ) {a m c : ZMod p} (ha : a ≠ 0) (hD : m ^ 2 - 4 * a * c ≠ 0) :
    ‖∑ ν, χ ν * (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)
      (a * (ν ^ 2) ^ 2 + m * ν ^ 2 + c)‖ ≤ 4 * √p := by
  have h2 : (2 : ZMod p) ≠ 0 := two_ne_zero_of_ne hp
  have h2a : 2 * a ≠ 0 := mul_ne_zero h2 ha
  have hG (ν : ZMod p) : a * (ν ^ 2) ^ 2 + m * ν ^ 2 + c =
      a * ((ν ^ 2 + m / (2 * a)) ^ 2 - (m ^ 2 - 4 * a * c) / (2 * a) ^ 2) := by
    field_simp
    ring
  simp_rw [hG]
  exact Weil.norm_sum_mulChar_mul_quadraticChar_sq_le hp χ (div_ne_zero hD (pow_ne_zero 2 h2a))

example := norm_sum_mulChar_mul_quadraticChar_biquadratic_le (p := 5) (by decide) 1
  (a := 1) (m := 1) (c := 0) one_ne_zero (by decide)

/-- **A twisted entry**: for `p` odd, every character `χ`, `lead(y) ≠ 0` and
`mid(x, y)² − 4 lead(y) lead(x) ≠ 0`, `|A_χ(x, y)| ≤ 4 √p + 2`. -/
theorem norm_scaleTwist_quadCycleGeneric_le (hp : p ≠ 2) (χ : MulChar (ZMod p) ℂ)
    {x y : ZMod p × ZMod p} (hy : quadCycleLead y ≠ 0) (hD : quadCycleDiscr x y ≠ 0) :
    ‖scaleTwist χ quadCycleGeneric x y‖ ≤ 4 * √p + 2 := by
  have hu : y.1 - y.2 ≠ 0 := fun h => hy (by simp [quadCycleLead, h])
  set F : ZMod p → ℂ := fun ν => χ ν * (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)
    (quadCycleLead y * (ν ^ 2) ^ 2 + quadCycleMid x y * ν ^ 2 + quadCycleLead x)
  have hsplit : scaleTwist χ quadCycleGeneric x y = ∑ ν, F ν -
      ∑ ν ∈ univ.filter (fun ν : ZMod p => (x.1 - x.2) ^ 2 = (ν * (y.1 - y.2)) ^ 2), F ν := by
    rw [eq_sub_iff_add_eq, ← sum_filter_not_add_sum_filter univ
      (fun ν : ZMod p => (x.1 - x.2) ^ 2 = (ν * (y.1 - y.2)) ^ 2)]
    congr 1
    unfold scaleTwist quadCycleGeneric
    rw [sum_filter]
    refine sum_congr rfl fun ν _ => ?_
    have hν : (ν • y).1 - (ν • y).2 = ν * (y.1 - y.2) := by
      simp only [Prod.smul_fst, Prod.smul_snd, smul_eq_mul, mul_sub]
    rw [quadCycleDisc_smul_right, hν]
    by_cases h : (x.1 - x.2) ^ 2 = (ν * (y.1 - y.2)) ^ 2 <;> simp [h, F]
  have hE : (univ.filter fun ν : ZMod p => (x.1 - x.2) ^ 2 = (ν * (y.1 - y.2)) ^ 2).card ≤ 2 := by
    refine (card_le_card fun ν hν => ?_).trans
      (card_le_two (a := (x.1 - x.2) / (y.1 - y.2)) (b := -((x.1 - x.2) / (y.1 - y.2))))
    simp only [mem_filter, mem_univ, true_and] at hν
    simp only [mem_insert, mem_singleton]
    have h0 : (ν * (y.1 - y.2) - (x.1 - x.2)) * (ν * (y.1 - y.2) + (x.1 - x.2)) = 0 := by
      linear_combination -hν
    rcases mul_eq_zero.mp h0 with h | h
    · left
      field_simp
      linear_combination h
    · right
      field_simp
      linear_combination h
  rw [hsplit]
  refine (norm_sub_le _ _).trans (add_le_add (norm_sum_mulChar_mul_quadraticChar_biquadratic_le
    (a := quadCycleLead y) (m := quadCycleMid x y) (c := quadCycleLead x) hp χ hy hD) ?_)
  refine (norm_sum_le _ _).trans ?_
  calc _ ≤ ∑ ν ∈ univ.filter (fun ν : ZMod p => (x.1 - x.2) ^ 2 = (ν * (y.1 - y.2)) ^ 2),
        (1 : ℝ) := sum_le_sum fun ν _ => by
          rw [norm_mul]
          exact (mul_le_of_le_one_left (norm_nonneg _) (DirichletCharacter.norm_le_one _ _)).trans
            (DirichletCharacter.norm_le_one _ _)
    _ ≤ 2 := by
        rw [sum_const, nsmul_one]
        exact_mod_cast hE

example := norm_scaleTwist_quadCycleGeneric_le (p := 5) (by decide) 1 (x := (1, 0)) (y := (1, 3))
  (by decide) (by decide)

/-- **The trivial bound**: `|K_χ(x, y)| ≤ p − 1` when `|K| ≤ 1`, as `χ(0) = 0`. -/
lemma norm_scaleTwist_le (χ : MulChar (ZMod p) ℂ) {K : ZMod p × ZMod p → ZMod p × ZMod p → ℂ}
    (hK : ∀ x y, ‖K x y‖ ≤ 1) (x y : ZMod p × ZMod p) :
    ‖scaleTwist χ K x y‖ ≤ ((p - 1 : ℕ) : ℝ) := by
  unfold scaleTwist
  rw [← sum_filter_of_ne (p := (· ≠ (0 : ZMod p))) fun ν _ h hν =>
    h (by rw [hν, MulChar.map_zero, zero_mul])]
  refine (norm_sum_le _ _).trans ?_
  calc _ ≤ ∑ ν ∈ univ.filter (· ≠ (0 : ZMod p)), (1 : ℝ) := sum_le_sum fun ν _ => by
        rw [norm_mul]
        exact (mul_le_of_le_one_left (norm_nonneg _) (DirichletCharacter.norm_le_one _ _)).trans
          (hK _ _)
    _ = _ := by rw [sum_const, nsmul_one, card_filter_ne_zero]

example := norm_scaleTwist_le (p := 5) 1 (K := 0) (fun _ _ => by simp) 0 0

/-- `|A(x, y)| ≤ 1`. -/
lemma norm_quadCycleGeneric_le (x y : ZMod p × ZMod p) : ‖quadCycleGeneric x y‖ ≤ 1 := by
  unfold quadCycleGeneric
  split_ifs
  · exact DirichletCharacter.norm_le_one _ _
  · simp

end Transformer.Grokking.FlatSpectrum
