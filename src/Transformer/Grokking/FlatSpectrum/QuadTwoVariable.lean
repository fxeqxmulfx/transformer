module

public import Transformer.Grokking.FlatSpectrum.QuadCyclePoly
public import Transformer.Weil.TwoVariable

/-!
# The two-variable estimate for the four-cycles of `a² + a b + b²`

Source: `review/flat_spectrum.md`, XS5 (added). For `y = (u', s')` and `z = (u'', s'')` let

  `W(y, z) = ∑_{x = (u, s), u² ≠ u'², u² ≠ u''²} η(Δ(x, y)) η(Δ(x, z))`,

a sum over two variables of the Legendre symbol of `q_y(s) q_z(s)` (`quadCyclePoly`). On a fiber
`u` the polynomial has degree at most 4, so Weil's bound gives `3 √p` unless `u` is exceptional
for `y` (`u = 0`, `4 u² = u'²` or `4 u² = 3 s'² + u'²`, at most five `u`) or `q_z` is a multiple
of `q_y` (at most `2 p` points `z` for each other `u`). Weighted by any `w ≥ 0` this gives

  `∑_{y, z} w(y) w(z) |W(y, z)| ≤ 7 p³ √p ∑ w²`

for `p ≥ 5`, against the trivial `p⁴ ∑ w²`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset Polynomial Transformer.Weil

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveQuadTwoVariable : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- The exceptional fibers of `y = (u', s')`: `u = 0`, `4 u² = u'²` or `4 u² = 3 s'² + u'²`. -/
def QuadFiberBad (u : ZMod p) (y : ZMod p × ZMod p) : Prop :=
  u = 0 ∨ 4 * u ^ 2 = y.1 ^ 2 ∨ 4 * u ^ 2 = 3 * y.2 ^ 2 + y.1 ^ 2

instance (u : ZMod p) (y : ZMod p × ZMod p) : Decidable (QuadFiberBad u y) := by
  unfold QuadFiberBad
  infer_instance

/-- The two-variable correlation `W(y, z)` of the four-cycle discriminants. -/
noncomputable def quadCycleCorr (y z : ZMod p × ZMod p) : ℂ :=
  ∑ x : ZMod p × ZMod p, if x.1 ^ 2 ≠ y.1 ^ 2 ∧ x.1 ^ 2 ≠ z.1 ^ 2 then
    (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) (quadCycleDisc x.1 x.2 y.1 y.2) *
      (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) (quadCycleDisc x.1 x.2 z.1 z.2)
  else 0

open scoped Classical in
/-- **One fiber**: for `u² ≠ u'²` the sum over `s` is at most `3 √p`, or `p` on an exceptional
fiber or when `q_z` is a multiple of `q_y`. -/
lemma norm_sum_quadCycle_fiber_le (hp5 : 5 ≤ p) {u : ZMod p} {y z : ZMod p × ZMod p}
    (hy : u ^ 2 ≠ y.1 ^ 2) :
    ‖∑ s : ZMod p,
        (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) (quadCycleDisc u s y.1 y.2) *
          (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) (quadCycleDisc u s z.1 z.2)‖ ≤
      3 * √p + (if QuadFiberBad u y then (p : ℝ) else 0) +
        (if ¬QuadFiberBad u y ∧ ∃ l, quadCyclePoly u z.1 z.2 = C l * quadCyclePoly u y.1 y.2
          then (p : ℝ) else 0) := by
  have hp2 : p ≠ 2 := by omega
  have hp3 : p ≠ 3 := by omega
  set Q := quadCyclePoly u y.1 y.2 * quadCyclePoly u z.1 z.2
  have hη (s : ZMod p) :
      (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) (quadCycleDisc u s y.1 y.2) *
        (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) (quadCycleDisc u s z.1 z.2) =
      (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) (Q.eval s) := by
    rw [eval_mul, map_mul, eval_quadCyclePoly, eval_quadCyclePoly]
  rw [sum_congr rfl fun s _ => hη s]
  have htriv := norm_sum_quadraticChar_le_card (p := p) fun s => Q.eval s
  have h3 : 0 ≤ 3 * √(p : ℝ) := by positivity
  by_cases hb : QuadFiberBad u y
  · rw [ite_eq_left hb]
    have : 0 ≤ (if ¬QuadFiberBad u y ∧ ∃ l, quadCyclePoly u z.1 z.2 = C l * quadCyclePoly u y.1 y.2
        then (p : ℝ) else 0) := by split_ifs <;> positivity
    linarith
  by_cases hZ : ∃ l, quadCyclePoly u z.1 z.2 = C l * quadCyclePoly u y.1 y.2
  · rw [ite_eq_right hb, ite_eq_left ⟨hb, hZ⟩]
    linarith
  rw [ite_eq_right hb, ite_eq_right fun h => hZ h.2, add_zero, add_zero]
  simp only [QuadFiberBad, not_or] at hb
  obtain ⟨-, hu3, hu2⟩ := hb
  have hgood : ∀ (c : ZMod p) (g : (ZMod p)[X]), Q ≠ C c * g ^ 2 := fun c g h =>
    hZ (exists_quadCyclePoly_eq_C_mul hp2 hp3 hy hu2 hu3 h)
  refine (norm_sum_quadraticChar_eval_le_of_ne hp2 hgood).trans ?_
  have hdeg : (Q.natDegree : ℝ) ≤ 4 := by
    have : Q.natDegree ≤ 2 + 2 := natDegree_mul_le.trans (add_le_add natDegree_quadratic_le
      natDegree_quadratic_le)
    exact_mod_cast this
  exact mul_le_mul_of_nonneg_right (by linarith) (Real.sqrt_nonneg _)

example := norm_sum_quadCycle_fiber_le (p := 5) (by decide) (u := 1) (y := (0, 0)) (z := (0, 0))
  (by decide)

open scoped Classical in
/-- `|W(y, z)|` is at most the sum over `u` of the fiber bounds. -/
lemma norm_quadCycleCorr_le (hp5 : 5 ≤ p) (y z : ZMod p × ZMod p) :
    ‖quadCycleCorr y z‖ ≤ ∑ u : ZMod p, (3 * √p + (if QuadFiberBad u y then (p : ℝ) else 0) +
      (if ¬QuadFiberBad u y ∧ ∃ l, quadCyclePoly u z.1 z.2 = C l * quadCyclePoly u y.1 y.2
        then (p : ℝ) else 0)) := by
  unfold quadCycleCorr
  rw [Fintype.sum_prod_type]
  refine (norm_sum_le _ _).trans (sum_le_sum fun u _ => ?_)
  by_cases hc : u ^ 2 ≠ y.1 ^ 2 ∧ u ^ 2 ≠ z.1 ^ 2
  · simp only [hc, ne_eq, not_false_eq_true, and_self, ite_true]
    exact norm_sum_quadCycle_fiber_le hp5 hc.1
  · simp only [hc, ite_false, sum_const_zero, norm_zero]
    positivity

example := norm_quadCycleCorr_le (p := 5) (by decide) (0, 0) (0, 0)

end Transformer.Grokking.FlatSpectrum
