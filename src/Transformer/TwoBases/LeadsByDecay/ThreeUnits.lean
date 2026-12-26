module

public import Transformer.TwoBases.LeadsByDecay.ThreeUnitsLoud
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
public import Mathlib.Analysis.SpecialFunctions.Complex.Arg

/-!
# A wave written by real units costs what three equal units cost

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*; the networks of the
runs have real weights. A real unit holds a wave together with its conjugate, so besides the wave of
`q - x - c` it writes three others, those of `q - x + c`, `q + x - c` and `q + x + c`. In a clock the units
have to cancel these three among themselves.

`three_units_le` of `ThreeUnitsSum` is about the parts `first j`, `second j`, `third j` of the units at one wave, complex numbers.
If the three sums that have to vanish do, then

`3 ^ (1/3) · |∑ first · second · third| ^ (2/3) ≤ ∑ |first · second · third| ^ (2/3)`.

Three units of one size whose parts are turned by thirds of a full turn attain it.

**The proof.** Two units cannot cancel the three waves and still write the first one: the three phases between
them would be half turns, and the fourth phase is their sum, a half turn again. So the units other than the
two loudest have to be large enough, and the bound `re_mul_mul_ge` on the sum of three angles says how
large. The rest is the inequality of `ThreeUnitsNumbers` and `ThreeUnitsLoud`.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open scoped ComplexConjugate

/-- **Three turns by at most a sixth of a full turn each** add up to at most three times the largest. -/
lemma re_mul_mul_ge {p q s : ℂ} (p_one : ‖p‖ = 1) (q_one : ‖q‖ = 1) (s_one : ‖s‖ = 1) {least : ℝ}
    (half : 1 / 2 ≤ least) (p_ge : least ≤ p.re) (q_ge : least ≤ q.re) (s_ge : least ≤ s.re) :
    4 * least ^ 3 - 3 * least ≤ (p * q * s).re := by
  have polar {z : ℂ} (one : ‖z‖ = 1) : z = Complex.exp (z.arg * Complex.I) := by
    have h := Complex.norm_mul_exp_arg_mul_I z
    rw [one, Complex.ofReal_one, one_mul] at h
    exact h.symm
  have angle {z : ℂ} (one : ‖z‖ = 1) (ge : least ≤ z.re) : |z.arg| ≤ Real.arccos least := by
    have value : z.re = Real.cos |z.arg| := by
      rw [Real.cos_abs, ← Complex.exp_ofReal_mul_I_re, ← polar one]
    rw [← Real.arccos_cos (abs_nonneg z.arg) (Complex.abs_arg_le_pi z), ← value]
    exact Real.arccos_le_arccos ge
  have least_le : least ≤ 1 := p_ge.trans ((Complex.re_le_norm p).trans_eq p_one)
  have third : Real.arccos least ≤ Real.pi / 3 := by
    have h := Real.arccos_le_arccos half
    rwa [← Real.cos_pi_div_three, Real.arccos_cos (by positivity) (by linarith [Real.pi_pos])] at h
  have total : |p.arg + q.arg + s.arg| ≤ 3 * Real.arccos least := by
    linarith [abs_add_three p.arg q.arg s.arg, angle p_one p_ge, angle q_one q_ge, angle s_one s_ge]
  have value : (p * q * s).re = Real.cos |p.arg + q.arg + s.arg| := by
    rw [Real.cos_abs, ← Complex.exp_ofReal_mul_I_re]
    nth_rw 1 [polar p_one, polar q_one, polar s_one]
    rw [← Complex.exp_add, ← Complex.exp_add]
    push_cast
    ring_nf
  rw [value]
  refine le_trans (le_of_eq ?_) (Real.cos_le_cos_of_nonneg_of_le_pi (abs_nonneg _) (by linarith) total)
  rw [Real.cos_three_mul, Real.cos_arccos (by linarith) least_le]

/-- The square of a sum of two numbers of known size. -/
lemma norm_sq_add_eq (z w : ℂ) : ‖z + w‖ ^ 2 = ‖z‖ ^ 2 + ‖w‖ ^ 2 + 2 * (w * conj z).re := by
  rw [← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq, add_comm z w,
    Complex.normSq_add]
  ring

/-- **What two units lose** when the others are too faint to cancel the three waves for them. The units have
the volumes `x` and `y`, and each of the three sums is at most `tail`. -/
lemma norm_sq_two_units_le {a₁ b₁ c₁ a₂ b₂ c₂ : ℂ} {x y tail : ℝ} (x_eq : ‖a₁ * b₁ * c₁‖ = x)
    (y_eq : ‖a₂ * b₂ * c₂‖ = y) (x_pos : 0 < x) (y_pos : 0 < y)
    (first : ‖conj a₁ * b₁ * c₁ + conj a₂ * b₂ * c₂‖ ≤ tail)
    (second : ‖a₁ * conj b₁ * c₁ + a₂ * conj b₂ * c₂‖ ≤ tail)
    (third : ‖a₁ * b₁ * conj c₁ + a₂ * b₂ * conj c₂‖ ≤ tail)
    (gap : 0 ≤ x ^ 2 + y ^ 2 - x * y - tail ^ 2) :
    ‖a₁ * b₁ * c₁ + a₂ * b₂ * c₂‖ ^ 2 ≤
      (x + y) ^ 2 - 3 * (x ^ 2 + y ^ 2 - x * y - tail ^ 2) ^ 2 / (x * y) := by
  have product_pos : 0 < x * y := mul_pos x_pos y_pos
  have product_ne : ((x * y : ℝ) : ℂ) ≠ 0 := by exact_mod_cast product_pos.ne'
  set turn : ℂ → ℂ → ℂ := fun z w => -(w * conj z) / ((x * y : ℝ) : ℂ) with turn_def
  have turn_one {z w : ℂ} (z_eq : ‖z‖ = x) (w_eq : ‖w‖ = y) : ‖turn z w‖ = 1 := by
    rw [turn_def, norm_div, norm_neg, norm_mul, RCLike.norm_conj, z_eq, w_eq, Complex.norm_real,
      Real.norm_of_nonneg product_pos.le, mul_comm y x, div_self product_pos.ne']
  have turn_re (z w : ℂ) : (w * conj z).re = -(x * y) * (turn z w).re := by
    rw [turn_def, Complex.div_ofReal_re, Complex.neg_re]
    field_simp
  have turn_ge {z w : ℂ} (z_eq : ‖z‖ = x) (w_eq : ‖w‖ = y) (le : ‖z + w‖ ≤ tail) :
      (x ^ 2 + y ^ 2 - tail ^ 2) / (2 * (x * y)) ≤ (turn z w).re := by
    have square := pow_le_pow_left₀ (norm_nonneg _) le 2
    rw [norm_sq_add_eq, z_eq, w_eq, turn_re] at square
    rw [div_le_iff₀ (by positivity)]
    linarith
  have sizes (a b c : ℂ) : ‖conj a * b * c‖ = ‖a * b * c‖ ∧ ‖a * conj b * c‖ = ‖a * b * c‖ ∧
      ‖a * b * conj c‖ = ‖a * b * c‖ := by simp only [norm_mul, RCLike.norm_conj, and_self]
  have joined : turn (conj a₁ * b₁ * c₁) (conj a₂ * b₂ * c₂) * turn (a₁ * conj b₁ * c₁) (a₂ * conj b₂ * c₂) *
      turn (a₁ * b₁ * conj c₁) (a₂ * b₂ * conj c₂) = turn (a₁ * b₁ * c₁) (a₂ * b₂ * c₂) := by
    have square (z : ℂ) : z * conj z = ((‖z‖ ^ 2 : ℝ) : ℂ) := by rw [Complex.mul_conj', Complex.ofReal_pow]
    have x_sq := square (a₁ * b₁ * c₁)
    have y_sq := square (a₂ * b₂ * c₂)
    rw [x_eq] at x_sq
    rw [y_eq] at y_sq
    simp only [turn_def, map_mul, Complex.conj_conj] at x_sq y_sq ⊢
    rw [div_mul_div_comm, div_mul_div_comm, div_eq_div_iff (by simp [x_pos.ne', y_pos.ne']) product_ne]
    push_cast at x_sq y_sq ⊢
    linear_combination -(a₂ * b₂ * c₂ * (conj a₁ * conj b₁ * conj c₁)) * (x : ℂ) * y *
      ((a₂ * b₂ * c₂ * (conj a₂ * conj b₂ * conj c₂)) * x_sq + (x : ℂ) ^ 2 * y_sq)
  set least := (x ^ 2 + y ^ 2 - tail ^ 2) / (2 * (x * y)) with least_def
  have least_eq : 2 * least - 1 = (x ^ 2 + y ^ 2 - x * y - tail ^ 2) / (x * y) := by
    rw [least_def]
    field_simp
    ring
  have half : 1 / 2 ≤ least := by
    have : 0 ≤ 2 * least - 1 := least_eq ▸ div_nonneg gap product_pos.le
    linarith
  have sum := re_mul_mul_ge (turn_one ((sizes a₁ b₁ c₁).1.trans x_eq) ((sizes a₂ b₂ c₂).1.trans y_eq))
    (turn_one ((sizes a₁ b₁ c₁).2.1.trans x_eq) ((sizes a₂ b₂ c₂).2.1.trans y_eq))
    (turn_one ((sizes a₁ b₁ c₁).2.2.trans x_eq) ((sizes a₂ b₂ c₂).2.2.trans y_eq)) half
    (turn_ge ((sizes a₁ b₁ c₁).1.trans x_eq) ((sizes a₂ b₂ c₂).1.trans y_eq) first)
    (turn_ge ((sizes a₁ b₁ c₁).2.1.trans x_eq) ((sizes a₂ b₂ c₂).2.1.trans y_eq) second)
    (turn_ge ((sizes a₁ b₁ c₁).2.2.trans x_eq) ((sizes a₂ b₂ c₂).2.2.trans y_eq) third)
  rw [joined] at sum
  have loss : 3 * (x ^ 2 + y ^ 2 - x * y - tail ^ 2) ^ 2 / (x * y) = 3 * (2 * least - 1) ^ 2 * (x * y) := by
    rw [least_eq]
    field_simp
  rw [norm_sq_add_eq, x_eq, y_eq, turn_re, loss]
  have cubic : 0 ≤ x * y * (2 * least - 1) ^ 3 :=
    mul_nonneg product_pos.le (pow_nonneg (by linarith) 3)
  linarith [mul_le_mul_of_nonneg_left sum product_pos.le]

end Transformer.TwoBases.LeadsByDecay
