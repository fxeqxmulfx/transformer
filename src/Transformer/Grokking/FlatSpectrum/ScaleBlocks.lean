module

public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Analysis.Complex.Polynomial.Basic
public import Mathlib.RingTheory.RootsOfUnity.AlgebraicallyClosed
public import Transformer.Grokking.FlatSpectrum.ScaleTwist

/-!
# Kernels invariant under scaling: the bound

Source: `review/flat_spectrum.md`, XS5 (added). For `K` on `𝔽_p²` with `K(λ x, λ y) = K(x, y)`,
`|K_χ(x, y)| ≤ B(x, y)` for every character `χ` of `𝔽_p^×`, and rows and columns of `B` summing
to at most `R`:

  `|∑_{x, y} Φ(x) conj Φ(y) K(x, y)| ≤ R/(p − 1) ∑ |Φ|²`.

`K = (p − 1)⁻¹ ∑_χ K_χ` (`sum_scaleTwist`); each `χ`-term is
`(p − 1)⁻² ∑ T_χ(x) conj T_χ(y) K_χ(x, y)` (`ScaleTwist`); Schur's test bounds it by
`(p − 1)⁻² R ∑ |T_χ|²`; and `∑_χ ∑ |T_χ|² = (p − 1)² ∑ |Φ|²` (`sum_sum_norm_sq_scaleComp`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

/-- `ℂ` has the roots of unity that the characters of `𝔽_p^×` take. -/
local instance instHasEnoughRootsOfUnityScaleBlocks :
    HasEnoughRootsOfUnity ℂ (Monoid.exponent (ZMod p)ˣ) :=
  have : NeZero (Monoid.exponent (ZMod p)ˣ) := ⟨Monoid.exponent_ne_zero_of_finite⟩
  IsSepClosed.hasEnoughRootsOfUnity ℂ _

/-- **Fourier inversion on `𝔽_p^×`**: `∑_χ K_χ(x, y) = (p − 1) K(x, y)`. -/
lemma sum_scaleTwist (K : ZMod p × ZMod p → ZMod p × ZMod p → ℂ) (x y : ZMod p × ZMod p) :
    ∑ χ : DirichletCharacter ℂ p, scaleTwist χ K x y = ((p - 1 : ℕ) : ℂ) * K x y := by
  simp only [scaleTwist]
  rw [sum_comm]
  simp_rw [← sum_mul, DirichletCharacter.sum_characters_eq, ite_mul, zero_mul]
  rw [sum_ite_eq' univ (1 : ZMod p), ite_eq_left (mem_univ _), one_smul,
    Nat.totient_prime (Fact.out : p.Prime)]

/-- **Plancherel on `𝔽_p^×`**: `∑_χ |∑_c χ(c) a(c)|² = (p − 1) ∑_{c ≠ 0} |a(c)|²`. -/
lemma sum_norm_sq_sum_mulChar (a : ZMod p → ℂ) :
    ∑ χ : DirichletCharacter ℂ p, ‖∑ c, χ c * a c‖ ^ 2 =
      ((p - 1 : ℕ) : ℝ) * ∑ c ∈ univ.filter (· ≠ (0 : ZMod p)), ‖a c‖ ^ 2 := by
  apply Complex.ofReal_injective
  push_cast
  simp_rw [← Complex.mul_conj', map_sum, map_mul, sum_mul_sum, ← Complex.star_def,
    MulChar.star_apply', MulChar.inv_apply']
  rw [sum_comm]
  rw [mul_sum]
  refine (sum_congr rfl fun c _ => ?_).trans (sum_filter _ _).symm
  rw [sum_comm]
  simp_rw [show ∀ (χ : DirichletCharacter ℂ p) (c' : ZMod p),
      χ c * a c * (χ c'⁻¹ * star (a c')) = a c * star (a c') * (χ c'⁻¹ * χ c) from
    fun _ _ => by ring, ← mul_sum]
  split_ifs with hc
  · rw [sum_eq_single c (fun c' _ hc' => ?_) (fun h => absurd (mem_univ c) h),
      DirichletCharacter.sum_char_inv_mul_char_eq ℂ (Ne.isUnit hc), ite_eq_left rfl,
      Nat.totient_prime (Fact.out : p.Prime), Complex.star_def, Complex.mul_conj']
    · ring
    rcases eq_or_ne c' 0 with rfl | hc'0
    · simp [MulChar.map_zero]
    rw [DirichletCharacter.sum_char_inv_mul_char_eq ℂ (Ne.isUnit hc'0), ite_eq_right hc', mul_zero]
  · rw [not_not] at hc
    subst hc
    simp [MulChar.map_zero]

/-- **`∑_χ ∑_x |T_χ(x)|² = (p − 1)² ∑ |Φ|²`**. -/
lemma sum_sum_norm_sq_scaleComp (Φ : ZMod p × ZMod p → ℂ) :
    ∑ χ : DirichletCharacter ℂ p, ∑ x, ‖scaleComp χ Φ x‖ ^ 2 =
      ((p - 1 : ℕ) : ℝ) ^ 2 * ∑ x, ‖Φ x‖ ^ 2 := by
  rw [sum_comm]
  simp_rw [scaleComp, sum_norm_sq_sum_mulChar, ← mul_sum]
  rw [sum_comm, sum_congr rfl fun c hc => sum_smul_eq (mem_filter.mp hc).2 fun x => ‖Φ x‖ ^ 2,
    sum_const, card_filter_ne_zero, nsmul_eq_mul]
  ring

/-- **Schur's test**: `|∑ T(x) conj T(y) k(x, y)| ≤ R ∑ |T|²` if `|k| ≤ B` and the rows and
columns of `B` sum to at most `R`. -/
lemma norm_sum_sum_star_mul_le {ι : Type*} [Fintype ι] (T : ι → ℂ) (k : ι → ι → ℂ)
    (B : ι → ι → ℝ) (hB : ∀ x y, ‖k x y‖ ≤ B x y) {R : ℝ} (hrow : ∀ x, ∑ y, B x y ≤ R)
    (hcol : ∀ y, ∑ x, B x y ≤ R) :
    ‖∑ x, ∑ y, T x * star (T y) * k x y‖ ≤ R * ∑ x, ‖T x‖ ^ 2 := by
  have hB0 (x y : ι) : 0 ≤ B x y := (norm_nonneg _).trans (hB x y)
  calc ‖∑ x, ∑ y, T x * star (T y) * k x y‖
      ≤ ∑ x, ∑ y, (‖T x‖ ^ 2 * B x y / 2 + ‖T y‖ ^ 2 * B x y / 2) := by
        refine (norm_sum_le _ _).trans (sum_le_sum fun x _ => (norm_sum_le _ _).trans
          (sum_le_sum fun y _ => ?_))
        rw [norm_mul, norm_mul, norm_star]
        have h := mul_le_mul_of_nonneg_left (hB x y) (by positivity : 0 ≤ ‖T x‖ * ‖T y‖)
        nlinarith [sq_nonneg (‖T x‖ - ‖T y‖), hB0 x y]
    _ = (∑ x, ‖T x‖ ^ 2 * ∑ y, B x y + ∑ y, ‖T y‖ ^ 2 * ∑ x, B x y) / 2 := by
        rw [sum_comm (f := fun x y => ‖T x‖ ^ 2 * B x y / 2 + ‖T y‖ ^ 2 * B x y / 2)]
        simp_rw [sum_add_distrib, mul_sum, ← sum_div]
        rw [sum_comm]
        ring
    _ ≤ (∑ x, ‖T x‖ ^ 2 * R + ∑ y, ‖T y‖ ^ 2 * R) / 2 := by
        gcongr with x _ y _
        · exact hrow x
        · exact hcol y
    _ = R * ∑ x, ‖T x‖ ^ 2 := by
        rw [← sum_mul]
        ring

example := norm_sum_sum_star_mul_le (ι := Unit) (fun _ => 1) (fun _ _ => 1) (fun _ _ => 1)
  (fun _ _ => by simp) (R := 1) (fun _ => by simp) (fun _ => by simp)

/-- For `K` invariant under scaling,
`(p − 1)² ∑ Φ(x) conj Φ(y) K_χ(x, y) = ∑ T_χ(x) conj T_χ(y) K_χ(x, y)`. -/
lemma natCast_sq_mul_sum_scaleTwist {K : ZMod p × ZMod p → ZMod p × ZMod p → ℂ}
    (hK : ∀ c : ZMod p, c ≠ 0 → ∀ x y, K (c • x) (c • y) = K x y) (χ : MulChar (ZMod p) ℂ)
    (Φ : ZMod p × ZMod p → ℂ) :
    ((p - 1 : ℕ) : ℂ) ^ 2 * ∑ x, ∑ y, Φ x * star (Φ y) * scaleTwist χ K x y =
      ∑ x, ∑ y, scaleComp χ Φ x * star (scaleComp χ Φ y) * scaleTwist χ K x y := by
  calc ((p - 1 : ℕ) : ℂ) ^ 2 * ∑ x, ∑ y, Φ x * star (Φ y) * scaleTwist χ K x y
      = ((p - 1 : ℕ) : ℂ) * ∑ x, Φ x *
          (((p - 1 : ℕ) : ℂ) * ∑ y, star (Φ y) * scaleTwist χ K x y) := by
        simp_rw [mul_sum]
        refine sum_congr rfl fun x _ => sum_congr rfl fun y _ => ?_
        ring
    _ = ((p - 1 : ℕ) : ℂ) * ∑ y, star (scaleComp χ Φ y) *
          ∑ x, Φ x * scaleTwist χ K x y := by
        simp_rw [natCast_mul_sum_scaleTwist_right χ Φ, mul_sum]
        rw [sum_comm]
        refine sum_congr rfl fun y _ => sum_congr rfl fun x _ => ?_
        ring
    _ = ∑ x, ∑ y, scaleComp χ Φ x * star (scaleComp χ Φ y) * scaleTwist χ K x y := by
        rw [mul_sum]
        simp_rw [mul_left_comm ((p - 1 : ℕ) : ℂ), natCast_mul_sum_scaleTwist_left hK χ Φ,
          mul_sum]
        rw [sum_comm]
        refine sum_congr rfl fun x _ => sum_congr rfl fun y _ => ?_
        ring

example := natCast_sq_mul_sum_scaleTwist (p := 3) (K := fun _ _ => 0) (fun _ _ _ _ => rfl) 1
  fun _ => 1

/-- **A kernel invariant under scaling, through its twisted row sums**: if
`K(c x, c y) = K(x, y)` for `c ≠ 0`, `|K_χ(x, y)| ≤ B(x, y)` for every character `χ` of `𝔽_p^×`
and the rows and columns of `B` sum to at most `R`, then
`|∑_{x, y} Φ(x) conj Φ(y) K(x, y)| ≤ R/(p − 1) ∑ |Φ|²`. -/
theorem norm_sum_sum_mul_le_of_scaleTwist {K : ZMod p × ZMod p → ZMod p × ZMod p → ℂ}
    (hK : ∀ c : ZMod p, c ≠ 0 → ∀ x y, K (c • x) (c • y) = K x y)
    (B : ZMod p × ZMod p → ZMod p × ZMod p → ℝ)
    (hB : ∀ (χ : MulChar (ZMod p) ℂ) x y, ‖scaleTwist χ K x y‖ ≤ B x y) {R : ℝ}
    (hrow : ∀ x, ∑ y, B x y ≤ R) (hcol : ∀ y, ∑ x, B x y ≤ R) (Φ : ZMod p × ZMod p → ℂ) :
    ‖∑ x, ∑ y, Φ x * star (Φ y) * K x y‖ ≤ R / ((p - 1 : ℕ) : ℝ) * ∑ x, ‖Φ x‖ ^ 2 := by
  set n : ℕ := p - 1
  have hn : (0 : ℝ) < ((p - 1 : ℕ) : ℝ) := by
    have := (Fact.out : p.Prime).two_le
    exact_mod_cast (show 0 < p - 1 by omega)
  have hS (χ : MulChar (ZMod p) ℂ) := natCast_sq_mul_sum_scaleTwist hK χ Φ
  have hsum : ∑ χ : DirichletCharacter ℂ p, ∑ x, ∑ y, Φ x * star (Φ y) * scaleTwist χ K x y =
      ((p - 1 : ℕ) : ℂ) * ∑ x, ∑ y, Φ x * star (Φ y) * K x y := by
    calc ∑ χ : DirichletCharacter ℂ p, ∑ x, ∑ y, Φ x * star (Φ y) * scaleTwist χ K x y
        = ∑ x, ∑ y, ∑ χ : DirichletCharacter ℂ p, Φ x * star (Φ y) * scaleTwist χ K x y := by
          rw [sum_comm]
          exact sum_congr rfl fun x _ => sum_comm
      _ = ∑ x, ∑ y, Φ x * star (Φ y) * (((p - 1 : ℕ) : ℂ) * K x y) := by
          simp_rw [← mul_sum, sum_scaleTwist]
      _ = ((p - 1 : ℕ) : ℂ) * ∑ x, ∑ y, Φ x * star (Φ y) * K x y := by
          rw [mul_sum]
          refine sum_congr rfl fun x _ => ?_
          rw [mul_sum]
          refine sum_congr rfl fun y _ => ?_
          ring
  have h3 : ((p - 1 : ℕ) : ℝ) ^ 2 *
      (((p - 1 : ℕ) : ℝ) * ‖∑ x, ∑ y, Φ x * star (Φ y) * K x y‖) ≤
        ((p - 1 : ℕ) : ℝ) ^ 2 * (R * ∑ x, ‖Φ x‖ ^ 2) := by
    calc ((p - 1 : ℕ) : ℝ) ^ 2 * (((p - 1 : ℕ) : ℝ) * ‖∑ x, ∑ y, Φ x * star (Φ y) * K x y‖)
        = ‖((p - 1 : ℕ) : ℂ) ^ 2 *
            (((p - 1 : ℕ) : ℂ) * ∑ x, ∑ y, Φ x * star (Φ y) * K x y)‖ := by
          rw [norm_mul, norm_mul, norm_pow, Complex.norm_natCast]
      _ ≤ ∑ χ : DirichletCharacter ℂ p,
            ‖((p - 1 : ℕ) : ℂ) ^ 2 * ∑ x, ∑ y, Φ x * star (Φ y) * scaleTwist χ K x y‖ := by
          rw [← hsum, mul_sum]
          exact norm_sum_le _ _
      _ ≤ ∑ χ : DirichletCharacter ℂ p, R * ∑ x, ‖scaleComp χ Φ x‖ ^ 2 := by
          refine sum_le_sum fun χ _ => ?_
          rw [hS]
          exact norm_sum_sum_star_mul_le _ _ B (hB χ) hrow hcol
      _ = ((p - 1 : ℕ) : ℝ) ^ 2 * (R * ∑ x, ‖Φ x‖ ^ 2) := by
          rw [← mul_sum, sum_sum_norm_sq_scaleComp]
          ring
  have h4 := le_of_mul_le_mul_left h3 (by positivity)
  rw [div_mul_eq_mul_div, le_div_iff₀ hn]
  linarith

example := norm_sum_sum_mul_le_of_scaleTwist (p := 3) (K := fun _ _ => 0)
  (fun _ _ _ _ => rfl) (fun _ _ => 0) (fun _ _ _ => by simp [scaleTwist]) (R := 0)
  (fun _ => by simp) (fun _ => by simp) fun _ => 1

end Transformer.Grokking.FlatSpectrum
