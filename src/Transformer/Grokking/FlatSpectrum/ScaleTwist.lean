module

public import Mathlib.NumberTheory.DirichletCharacter.Bounds
public import Mathlib.NumberTheory.DirichletCharacter.Orthogonality
public import Mathlib.FieldTheory.Finite.Basic

/-!
# Kernels invariant under scaling: a bound through twisted row sums

Source: `review/flat_spectrum.md`, XS5 (added). A kernel `K` on `𝔽_p²` with `K(λ x, λ y) = K(x, y)`
for `λ ≠ 0` commutes with the scaling action of `𝔽_p^×`, so the characters `χ` of `𝔽_p^×` split
the form `∑ Φ(x) conj Φ(y) K(x, y)` into blocks. With the twisted kernels
`K_χ(x, y) = ∑_ν χ(ν) K(x, ν y)` and a bound `|K_χ(x, y)| ≤ B(x, y)` for every `χ`,

  `|∑_{x, y} Φ(x) conj Φ(y) K(x, y)| ≤ R/(p − 1) ∑ |Φ|²`

if every row and every column of `B` sums to at most `R`.

* `K = (p − 1)⁻¹ ∑_χ K_χ`, by `∑_χ χ(ν) = (p − 1) [ν = 1]`.
* `K_χ(λ x, y) = χ(λ) K_χ(x, y)` and `K_χ(x, λ y) = χ(λ⁻¹) K_χ(x, y)`. Averaging over `λ`,
  `(p − 1)² ∑ Φ(x) conj Φ(y) K_χ(x, y) = ∑ T_χ(x) conj T_χ(y) K_χ(x, y)` with
  `T_χ(x) = ∑_λ χ(λ) Φ(λ x)`.
* Schur's test bounds that by `R ∑ |T_χ|²`, and `∑_χ ∑_x |T_χ(x)|² = (p − 1)² ∑ |Φ|²` by
  `∑_χ χ(a⁻¹) χ(b) = (p − 1) [a = b]`.

A row of `B` sums `|K_χ(x, ·)|` over the `p² − 1` points of `p + 1` lines through `0`, each
point `p − 1` times: Weil's `√p` cancellation in `ν` then gives `R/(p − 1) = O(p √p)`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

/-- The twisted kernel `K_χ(x, y) = ∑_ν χ(ν) K(x, ν y)`. -/
noncomputable def scaleTwist (χ : MulChar (ZMod p) ℂ)
    (K : ZMod p × ZMod p → ZMod p × ZMod p → ℂ) (x y : ZMod p × ZMod p) : ℂ :=
  ∑ ν : ZMod p, χ ν * K x (ν • y)

/-- The `χ`-component `T_χ(x) = ∑_λ χ(λ) Φ(λ x)`. -/
noncomputable def scaleComp (χ : MulChar (ZMod p) ℂ) (Φ : ZMod p × ZMod p → ℂ)
    (x : ZMod p × ZMod p) : ℂ :=
  ∑ c : ZMod p, χ c * Φ (c • x)

/-- Scaling by `c ≠ 0` permutes `𝔽_p²`. -/
lemma sum_smul_eq {M : Type*} [AddCommMonoid M] {c : ZMod p} (hc : c ≠ 0)
    (f : ZMod p × ZMod p → M) : ∑ x, f (c • x) = ∑ x, f x :=
  Equiv.sum_comp (MulAction.toPerm (Units.mk0 c hc)) f

example := sum_smul_eq (p := 2) (M := ℕ) one_ne_zero fun _ => 1

/-- `#{c ≠ 0} = p − 1`. -/
lemma card_filter_ne_zero : (univ.filter (· ≠ (0 : ZMod p))).card = p - 1 := by
  rw [filter_ne' univ 0, card_erase_of_mem (mem_univ _), card_univ, ZMod.card]

section Right

variable {K : ZMod p × ZMod p → ZMod p × ZMod p → ℂ}

/-- `K_χ(x, c y) = χ(c⁻¹) K_χ(x, y)` for `c ≠ 0`. -/
lemma scaleTwist_smul_right (χ : MulChar (ZMod p) ℂ) {c : ZMod p} (hc : c ≠ 0)
    (x y : ZMod p × ZMod p) : scaleTwist χ K x (c • y) = χ c⁻¹ * scaleTwist χ K x y := by
  unfold scaleTwist
  rw [mul_sum, ← Equiv.sum_comp (Equiv.mulLeft₀ c⁻¹ (inv_ne_zero hc))]
  refine sum_congr rfl fun μ _ => ?_
  simp only [Equiv.mulLeft₀_apply]
  rw [smul_smul, show c⁻¹ * μ * c = μ by field_simp, map_mul]
  ring

/-- `(p − 1) ∑_y conj Φ(y) K_χ(x, y) = ∑_y conj T_χ(y) K_χ(x, y)`. -/
lemma natCast_mul_sum_scaleTwist_right (χ : MulChar (ZMod p) ℂ) (Φ : ZMod p × ZMod p → ℂ)
    (x : ZMod p × ZMod p) :
    ((p - 1 : ℕ) : ℂ) * ∑ y, star (Φ y) * scaleTwist χ K x y =
      ∑ y, star (scaleComp χ Φ y) * scaleTwist χ K x y := by
  calc ((p - 1 : ℕ) : ℂ) * ∑ y, star (Φ y) * scaleTwist χ K x y
      = ∑ c ∈ univ.filter (· ≠ (0 : ZMod p)), ∑ y, star (Φ (c • y)) *
          scaleTwist χ K x (c • y) := by
        rw [sum_congr rfl fun c hc =>
          sum_smul_eq (mem_filter.mp hc).2 fun y => star (Φ y) * scaleTwist χ K x y, sum_const,
          card_filter_ne_zero, nsmul_eq_mul]
    _ = ∑ y, (∑ c ∈ univ.filter (· ≠ (0 : ZMod p)), star (χ c * Φ (c • y))) *
          scaleTwist χ K x y := by
        rw [sum_comm]
        refine sum_congr rfl fun y _ => ?_
        rw [sum_mul]
        refine sum_congr rfl fun c hc => ?_
        rw [scaleTwist_smul_right χ (mem_filter.mp hc).2, star_mul, MulChar.star_apply',
          MulChar.inv_apply']
        ring
    _ = ∑ y, star (scaleComp χ Φ y) * scaleTwist χ K x y := by
        refine sum_congr rfl fun y _ => ?_
        rw [scaleComp, star_sum, sum_filter_of_ne fun c _ h => ?_]
        rintro rfl
        exact h (by rw [MulChar.map_zero, zero_mul, star_zero])

end Right

section Twist

variable {K : ZMod p × ZMod p → ZMod p × ZMod p → ℂ}
  (hK : ∀ c : ZMod p, c ≠ 0 → ∀ x y, K (c • x) (c • y) = K x y)

include hK

/-- `K_χ(c x, y) = χ(c) K_χ(x, y)` for `c ≠ 0`. -/
lemma scaleTwist_smul_left (χ : MulChar (ZMod p) ℂ) {c : ZMod p} (hc : c ≠ 0)
    (x y : ZMod p × ZMod p) : scaleTwist χ K (c • x) y = χ c * scaleTwist χ K x y := by
  unfold scaleTwist
  rw [mul_sum, ← Equiv.sum_comp (Equiv.mulLeft₀ c hc)]
  refine sum_congr rfl fun μ _ => ?_
  have h : K (c • x) ((c * μ) • y) = K x (μ • y) := by
    rw [← hK c⁻¹ (inv_ne_zero hc), smul_smul, smul_smul, inv_mul_cancel₀ hc, one_smul,
      ← mul_assoc, inv_mul_cancel₀ hc, one_mul]
  simp only [Equiv.mulLeft₀_apply]
  rw [h, map_mul]
  ring

/-- `(p − 1) ∑_x Φ(x) K_χ(x, y) = ∑_x T_χ(x) K_χ(x, y)`. -/
lemma natCast_mul_sum_scaleTwist_left (χ : MulChar (ZMod p) ℂ) (Φ : ZMod p × ZMod p → ℂ)
    (y : ZMod p × ZMod p) :
    ((p - 1 : ℕ) : ℂ) * ∑ x, Φ x * scaleTwist χ K x y =
      ∑ x, scaleComp χ Φ x * scaleTwist χ K x y := by
  calc ((p - 1 : ℕ) : ℂ) * ∑ x, Φ x * scaleTwist χ K x y
      = ∑ c ∈ univ.filter (· ≠ (0 : ZMod p)), ∑ x, Φ (c • x) * scaleTwist χ K (c • x) y := by
        rw [sum_congr rfl fun c hc =>
          sum_smul_eq (mem_filter.mp hc).2 fun x => Φ x * scaleTwist χ K x y, sum_const,
          card_filter_ne_zero, nsmul_eq_mul]
    _ = ∑ x, (∑ c ∈ univ.filter (· ≠ (0 : ZMod p)), χ c * Φ (c • x)) *
          scaleTwist χ K x y := by
        rw [sum_comm]
        refine sum_congr rfl fun x _ => ?_
        rw [sum_mul]
        refine sum_congr rfl fun c hc => ?_
        rw [scaleTwist_smul_left hK χ (mem_filter.mp hc).2]
        ring
    _ = ∑ x, scaleComp χ Φ x * scaleTwist χ K x y := by
        refine sum_congr rfl fun x _ => ?_
        rw [scaleComp, sum_filter_of_ne fun c _ h => ?_]
        rintro rfl
        exact h (by rw [MulChar.map_zero, zero_mul])

end Twist

example := scaleTwist_smul_right (p := 3) (K := fun _ _ => 1) 1 (c := 1) one_ne_zero 0 0

example := natCast_mul_sum_scaleTwist_right (p := 3) (K := fun _ _ => 1) 1 (fun _ => 1) 0

example := scaleTwist_smul_left (p := 3) (K := fun _ _ => 1) (fun _ _ _ _ => rfl) 1 (c := 1)
  one_ne_zero 0 0

example := natCast_mul_sum_scaleTwist_left (p := 3) (K := fun _ _ => 1) (fun _ _ _ _ => rfl) 1
  (fun _ => 1) 0

end Transformer.Grokking.FlatSpectrum
