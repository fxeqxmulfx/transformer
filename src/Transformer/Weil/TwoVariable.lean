module

public import Transformer.Weil.QuadraticWeil
public import Mathlib.NumberTheory.DirichletCharacter.Bounds

/-!
# A two-variable Weil-type estimate for the Legendre symbol

Let `p` be odd, `η` the Legendre symbol of `𝔽_p`, and `P_u ∈ 𝔽_p[X]` polynomials of degree at
most `d ≥ 1`, one for each `u` of a finite set `s`. The sum over two variables `(u, x)` of
`η(P_u(x))` has square-root cancellation in `x` on every fiber where `P_u` is not a constant times
a square (`norm_sum_quadraticChar_eval_le_of_ne`), and is at most `p` on the others:

  `|∑_{u ∈ s} ∑_{x ∈ 𝔽_p} η(P_u(x))| ≤ #s (d − 1) √p + p · #{u ∈ s | P_u = c g²}`.

With `s = 𝔽_p` and a bounded number of exceptional fibers this is `O(p^{3/2})` against the trivial
`p²`, the Lang–Weil saving for a surface. For the bivariate `F(u, x)` the fibers are
`F(u, ·) = F.map (evalRingHom u)` (`norm_sum_sum_quadraticChar_bivariate_le`).
-/

@[expose] public section

namespace Transformer.Weil

open Finset Polynomial

variable {p : ℕ} [Fact p.Prime]

/-- The trivial bound: a sum of `p` Legendre symbols has norm at most `p`. -/
lemma norm_sum_quadraticChar_le_card (f : ZMod p → ZMod p) :
    ‖∑ x : ZMod p, (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) (f x)‖ ≤ p := by
  refine (norm_sum_le _ _).trans ?_
  calc ∑ x : ZMod p, ‖(quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) (f x)‖
      ≤ ∑ _x : ZMod p, (1 : ℝ) := sum_le_sum fun x _ => DirichletCharacter.norm_le_one _ _
    _ = p := by rw [sum_const, card_univ, ZMod.card, nsmul_eq_mul, mul_one]

example := norm_sum_quadraticChar_le_card (p := 2) id

open scoped Classical in
/-- **A two-variable Weil-type estimate**: for `p` odd and polynomials `P_u` of degree at most
`d ≥ 1`, `|∑_{u ∈ s} ∑_x η(P_u(x))| ≤ #s (d − 1) √p + p #{u ∈ s | P_u = c g²}`. -/
theorem norm_sum_sum_quadraticChar_le (hp : p ≠ 2) {ι : Type*} (s : Finset ι)
    (P : ι → (ZMod p)[X]) {d : ℕ} (hd1 : 1 ≤ d) (hd : ∀ u ∈ s, (P u).natDegree ≤ d) :
    ‖∑ u ∈ s, ∑ x : ZMod p, (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)
        ((P u).eval x)‖ ≤
      #s * ((d : ℝ) - 1) * √p + p * #{u ∈ s | ∃ (c : ZMod p) (g : (ZMod p)[X]), P u = C c * g ^ 2} := by
  set bad := {u ∈ s | ∃ (c : ZMod p) (g : (ZMod p)[X]), P u = C c * g ^ 2}
  have hd0 : (0 : ℝ) ≤ (d : ℝ) - 1 := by
    have : (1 : ℝ) ≤ d := by exact_mod_cast hd1
    linarith
  have hfib (u : ι) (hu : u ∈ s) :
      ‖∑ x : ZMod p, (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) ((P u).eval x)‖ ≤
        ((d : ℝ) - 1) * √p + if u ∈ bad then (p : ℝ) else 0 := by
    split_ifs with hb
    · exact (norm_sum_quadraticChar_le_card _).trans
        (le_add_of_nonneg_left (mul_nonneg hd0 (Real.sqrt_nonneg _)))
    · have hgood : ∀ (c : ZMod p) (g : (ZMod p)[X]), P u ≠ C c * g ^ 2 := fun c g hcg =>
        hb (mem_filter.2 ⟨hu, c, g, hcg⟩)
      refine (norm_sum_quadraticChar_eval_le_of_ne hp hgood).trans ?_
      rw [add_zero]
      refine mul_le_mul_of_nonneg_right ?_ (Real.sqrt_nonneg _)
      have : ((P u).natDegree : ℝ) ≤ d := by exact_mod_cast hd u hu
      linarith
  refine (norm_sum_le _ _).trans ((sum_le_sum hfib).trans ?_)
  have hfilt : ({u ∈ s | u ∈ bad} : Finset ι) = bad := by
    ext u
    simp only [mem_filter, bad]
    tauto
  rw [sum_add_distrib, sum_const, nsmul_eq_mul, ← sum_filter, hfilt, sum_const, nsmul_eq_mul]
  apply le_of_eq
  ring

example := norm_sum_sum_quadraticChar_le (p := 3) (by decide) (univ : Finset (ZMod 3))
  (fun _ => X) le_rfl fun _ _ => natDegree_X_le

open scoped Classical in
/-- **The two-variable estimate for a bivariate polynomial**: for `p` odd and `F(u, x)` of degree
at most `d ≥ 1` in `x`, `|∑_{u, x} η(F(u, x))| ≤ p (d − 1) √p + p #{u | F(u, ·) = c g²}`. -/
theorem norm_sum_sum_quadraticChar_bivariate_le (hp : p ≠ 2) (F : (ZMod p)[X][X]) {d : ℕ}
    (hd1 : 1 ≤ d) (hd : F.natDegree ≤ d) :
    ‖∑ u : ZMod p, ∑ x : ZMod p, (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)
        ((F.map (evalRingHom u)).eval x)‖ ≤
      p * ((d : ℝ) - 1) * √p +
        p * #{u | ∃ (c : ZMod p) (g : (ZMod p)[X]), F.map (evalRingHom u) = C c * g ^ 2} := by
  have h := norm_sum_sum_quadraticChar_le hp univ (fun u => F.map (evalRingHom u)) hd1
    fun u _ => natDegree_map_le.trans hd
  rwa [card_univ, ZMod.card] at h

example := norm_sum_sum_quadraticChar_bivariate_le (p := 3) (by decide) X le_rfl natDegree_X_le

end Transformer.Weil
