module

public import Transformer.Grokking.FlatSpectrum.OneHotFill

/-!
# The one-hot kernels of `a² + a b + b²`: `K² = K + D`

Source: `review/flat_spectrum.md`, *The six tasks of a spectral-edge paper*, XS4 (added). For
`f(a, b) = a² + a b + b²` over a prime `p` and any answer `c`, the one-hot kernel
`K = [f(a, b) = c]` is real and symmetric, so `Kᴴ = K`, and

  `K² = K + D`,  `D = diag(N_a − [3 a² = c])`,  `N_a = #{b | f(a, b) = c}`.

Off the diagonal, `f(a, b) − f(a', b) = (a − a')(a + a' + b)`, so for `a ≠ a'` rows `a` and `a'`
can share only the column `b = −a − a'`, and `f(a, −a − a') = f(a, a')`: they share it exactly
when `K(a, a') = 1`. On the diagonal, `(K²)(a, a) = N_a` and `K(a, a) = [3 a² = c]`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Matrix Finset

variable {p : ℕ} [Fact p.Prime]

/-- Two rows `a ≠ a'` of `[a² + a b + b² = c]` meet only in the column `b = −a − a'`, and meet
there exactly when `a² + a a' + a'² = c`. -/
lemma quad_eq_and_quad_eq_iff {a a' : ZMod p} (h : a ≠ a') (b c : ZMod p) :
    (a ^ 2 + a * b + b ^ 2 = c ∧ a' ^ 2 + a' * b + b ^ 2 = c) ↔
      (b = -a - a' ∧ a ^ 2 + a * a' + a' ^ 2 = c) := by
  constructor
  · rintro ⟨h1, h2⟩
    have hfac : (a - a') * (a + a' + b) = 0 := by linear_combination h1 - h2
    have hb : b = -a - a' := by
      linear_combination (mul_eq_zero.1 hfac).resolve_left (sub_ne_zero.2 h)
    subst hb
    exact ⟨rfl, by linear_combination h1⟩
  · rintro ⟨rfl, h1⟩
    exact ⟨by linear_combination h1, by linear_combination h1⟩

example := quad_eq_and_quad_eq_iff (p := 3) (a := 0) (a' := 1) (by decide) 2 1

/-- The one-hot kernel of `a² + a b + b²` is real and symmetric: `Kᴴ = K`. -/
lemma conjTranspose_classKernel_quad (c : ZMod p) :
    (classKernel (fun a b : ZMod p => a ^ 2 + a * b + b ^ 2) c)ᴴ =
      classKernel (fun a b : ZMod p => a ^ 2 + a * b + b ^ 2) c := by
  ext a b
  have hsym : (b ^ 2 + b * a + a ^ 2 = c) ↔ (a ^ 2 + a * b + b ^ 2 = c) := by
    constructor <;> intro h <;> linear_combination h
  simp only [conjTranspose_apply, classKernel, taskKernel, of_apply, hsym]
  split_ifs <;> simp

example := conjTranspose_classKernel_quad (p := 3) 1

/-- **`K² = K + D` for the one-hot kernels of `a² + a b + b²`** (`review/flat_spectrum.md`,
XS4): for a prime `p`, every answer `c` and `K = [a² + a b + b² = c]`,
`K² = K + diag(N_a − [3 a² = c])` with `N_a = #{b | a² + a b + b² = c}`. -/
theorem classKernel_quad_mul_self (c : ZMod p) :
    classKernel (fun a b : ZMod p => a ^ 2 + a * b + b ^ 2) c *
        classKernel (fun a b : ZMod p => a ^ 2 + a * b + b ^ 2) c =
      classKernel (fun a b : ZMod p => a ^ 2 + a * b + b ^ 2) c +
        diagonal fun a => ((#{b | a ^ 2 + a * b + b ^ 2 = c} : ℕ) : ℂ) -
          if 3 * a ^ 2 = c then 1 else 0 := by
  ext a a'
  have hsym (b : ZMod p) : (b ^ 2 + b * a' + a' ^ 2 = c) ↔ (a' ^ 2 + a' * b + b ^ 2 = c) := by
    constructor <;> intro h <;> linear_combination h
  simp only [Matrix.mul_apply, Matrix.add_apply, diagonal_apply, classKernel, taskKernel,
    of_apply, hsym, boole_mul, ← ite_and]
  rw [sum_boole]
  rcases eq_or_ne a a' with rfl | haa
  · have hdiag : (a ^ 2 + a * a + a ^ 2 = c) ↔ (3 * a ^ 2 = c) := by
      constructor <;> intro h <;> linear_combination h
    simp only [and_self, hdiag, ite_true]
    ring
  · simp only [quad_eq_and_quad_eq_iff haa, haa, ite_false, add_zero, ← hsym a]
    by_cases hc : a ^ 2 + a * a' + a' ^ 2 = c <;> simp [hc, Finset.filter_eq']

example := classKernel_quad_mul_self (p := 3) 0

/-- **The Gram matrix of a one-hot kernel of `a² + a b + b²`** (`review/flat_spectrum.md`, XS4):
`Kᴴ K = K + diag(N_a − [3 a² = c])`. -/
theorem conjTranspose_mul_classKernel_quad (c : ZMod p) :
    (classKernel (fun a b : ZMod p => a ^ 2 + a * b + b ^ 2) c)ᴴ *
        classKernel (fun a b : ZMod p => a ^ 2 + a * b + b ^ 2) c =
      classKernel (fun a b : ZMod p => a ^ 2 + a * b + b ^ 2) c +
        diagonal fun a => ((#{b | a ^ 2 + a * b + b ^ 2 = c} : ℕ) : ℂ) -
          if 3 * a ^ 2 = c then 1 else 0 := by
  rw [conjTranspose_classKernel_quad, classKernel_quad_mul_self]

example := conjTranspose_mul_classKernel_quad (p := 2) 1

end Transformer.Grokking.FlatSpectrum
