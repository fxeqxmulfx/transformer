module

public import Transformer.TwoBases.SelfFound.DescentBalance
public import Transformer.TwoBases.SelfFound.DescentSaddle
public import Transformer.TwoBases.SelfFound.TrainingBestUnit

/-!
# Tilting a unit along the characters of a table

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `descend` of `TrainingDescent` on a table of `TrainingTables`.

`tiltUnit` moves the three functions of a unit along their parts in the characters, each part by its
own real number `tilt i`. This file computes what happens on the way.

* `size_tiltPart_line`, `size_tiltWave_line`: the squared size of each function is a parabola in the
  time.
* `share_line`: the share of the character `i` in the correlation is multiplied by the third power
  of `1 + time * tilt i`, for all three functions hold it.

`DescentSpread` uses it to show that a critical unit with two characters is a strict saddle.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

variable {A B I : Type*} [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
  {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass : ℝ}

/-- The parts of a function of the first input, each times its own number. -/
noncomputable def tiltPart (part : I → Matrix A A ℂ) (tilt : I → ℝ) (function : A → ℂ) : A → ℂ :=
  ∑ i, (tilt i : ℂ) • part i *ᵥ function

/-- The waves in a function of the second input, each times its own number. -/
noncomputable def tiltWave (wave : I → B → ℂ) (mass : ℝ) (tilt : I → ℝ) (function : B → ℂ) :
    B → ℂ := ∑ i, ((tilt i / mass : ℝ) * amount wave function i) • wave i

/-- The direction that tilts all three functions of a unit. -/
noncomputable def tiltUnit (wave : I → B → ℂ) (part : I → Matrix A A ℂ) (mass : ℝ) (tilt : I → ℝ)
    (unit : ProductUnit A B A) : ProductUnit A B A :=
  (tiltPart part tilt unit.1, tiltWave wave mass tilt unit.2.1,
    star (tiltPart part tilt (star unit.2.2)))

/-- The squared size of a sum of orthogonal waves. -/
lemma size_sum_wave (waves : IsOrthogonal wave mass) (scale : I → ℂ) :
    size (∑ i, scale i • wave i) ^ 2 = mass * ∑ i, ‖scale i‖ ^ 2 := by
  have h : star (∑ i, scale i • wave i) ⬝ᵥ ∑ i, scale i • wave i =
      ((mass * ∑ i, ‖scale i‖ ^ 2 : ℝ) : ℂ) := by
    have one (i : I) : star (∑ j, scale j • wave j) ⬝ᵥ wave i = conj (scale i) * mass := by
      rw [star_sum, sum_dotProduct, sum_eq_single i]
      · rw [star_smul, smul_dotProduct]
        refine congrArg₂ _ rfl ((waves.inner i i).trans (ite_eq_left rfl))
      · intro j _ other
        rw [star_smul, smul_dotProduct, show star (wave j) ⬝ᵥ wave i = 0 from
          (waves.inner j i).trans (ite_eq_right other), smul_zero]
      · simp
    simp only [dotProduct_sum, dotProduct_smul, one, smul_eq_mul]
    push_cast
    rw [mul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [← Complex.mul_conj']
    ring
  rw [star_dotProduct_self] at h
  exact_mod_cast h

/-- The squared size of a function of the first input or of the answer while it is tilted. -/
lemma size_tiltPart_line (parts : IsParts part) (tilt : I → ℝ) (function : A → ℂ) (time : ℝ) :
    size (function + time • tiltPart part tilt function) ^ 2 = size function ^ 2 +
      2 * time * (∑ i, tilt i * size (part i *ᵥ function) ^ 2) +
        time ^ 2 * ∑ i, tilt i ^ 2 * size (part i *ᵥ function) ^ 2 := by
  have one (i : I) : star function ⬝ᵥ part i *ᵥ function =
      ((size (part i *ᵥ function) ^ 2 : ℝ) : ℂ) := by
    rw [star_dotProduct_part parts, star_dotProduct_self]
  have slope : (∑ a, conj (function a) * tiltPart part tilt function a).re =
      ∑ i, tilt i * size (part i *ᵥ function) ^ 2 := by
    change (star function ⬝ᵥ tiltPart part tilt function).re = _
    rw [tiltPart, dotProduct_sum, Complex.re_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [dotProduct_smul, one, smul_eq_mul, ← Complex.ofReal_mul, Complex.ofReal_re]
  rw [size_line, slope, tiltPart, size_sum_part parts]
  simp only [Complex.norm_real, Real.norm_eq_abs, sq_abs]

/-- The squared size of a function of the second input while it is tilted. -/
lemma size_tiltWave_line (waves : IsOrthogonal wave mass) (tilt : I → ℝ) (function : B → ℂ)
    (time : ℝ) : size (function + time • tiltWave wave mass tilt function) ^ 2 =
      size function ^ 2 + 2 * time * (∑ i, tilt i * (‖amount wave function i‖ ^ 2 / mass)) +
        time ^ 2 * ∑ i, tilt i ^ 2 * (‖amount wave function i‖ ^ 2 / mass) := by
  have mass_ne := waves.mass_pos.ne'
  have one (i : I) : star function ⬝ᵥ wave i = conj (amount wave function i) := by
    simp only [amount, map_sum, map_mul, Complex.conj_conj, dotProduct, Pi.star_apply,
      RCLike.star_def]
    exact sum_congr rfl fun b _ => mul_comm _ _
  have slope : (∑ b, conj (function b) * tiltWave wave mass tilt function b).re =
      ∑ i, tilt i * (‖amount wave function i‖ ^ 2 / mass) := by
    change (star function ⬝ᵥ tiltWave wave mass tilt function).re = _
    rw [tiltWave, dotProduct_sum, Complex.re_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [dotProduct_smul, one, smul_eq_mul, mul_assoc, Complex.mul_conj', ← Complex.ofReal_pow,
      ← Complex.ofReal_mul, Complex.ofReal_re]
    ring
  rw [size_line, slope, tiltWave, size_sum_wave waves]
  simp only [norm_mul, mul_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs]
  congr 2
  rw [mul_sum]
  exact sum_congr rfl fun i _ => by field_simp

/-- **The share of a character while the unit is tilted.** -/
lemma share_line (parts : IsParts part) (waves : IsOrthogonal wave mass) (tilt : I → ℝ)
    (unit : ProductUnit A B A) (time : ℝ) (i : I) :
    share wave part (unit + time • tiltUnit wave part mass tilt unit) i =
      (1 + time * tilt i) ^ 3 * share wave part unit i := by
  have mass_ne : (mass : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr waves.mass_pos.ne'
  have grows (function : A → ℂ) : part i *ᵥ tiltPart part tilt function =
      (tilt i : ℂ) • part i *ᵥ function :=
    mulVec_sum_direction (fun i j => parts.mulVec_component function i j) _ i
  have real (scale : ℝ) (function : A → ℂ) :
      scale • function = (scale : ℂ) • function := by
    funext x
    simp
  have left : part i *ᵥ (unit.1 + time • tiltPart part tilt unit.1) =
      ((1 + time * tilt i : ℝ) : ℂ) • part i *ᵥ unit.1 := by
    rw [real, mulVec_add, mulVec_smul, grows, smul_smul]
    push_cast
    rw [add_smul, one_smul]
  have right : amount wave (unit.2.1 + time • tiltWave wave mass tilt unit.2.1) i =
      ((1 + time * tilt i : ℝ) : ℂ) * amount wave unit.2.1 i := by
    have h := amount_sum_wave waves
      (fun i => ((tilt i / mass : ℝ) : ℂ) * amount wave unit.2.1 i) i
    have linear : amount wave (unit.2.1 + time • tiltWave wave mass tilt unit.2.1) i =
        amount wave unit.2.1 i + time * amount wave (tiltWave wave mass tilt unit.2.1) i := by
      simp only [amount, Pi.add_apply, Pi.smul_apply, Complex.real_smul, mul_sum,
        ← sum_add_distrib]
      exact sum_congr rfl fun b _ => by ring
    rw [linear, tiltWave, h]
    push_cast
    field_simp
  have answer : (unit.2.2 + time • star (tiltPart part tilt (star unit.2.2))) ⬝ᵥ
      part i *ᵥ unit.1 = ((1 + time * tilt i : ℝ) : ℂ) * (unit.2.2 ⬝ᵥ part i *ᵥ unit.1) := by
    have own : unit.2.2 ⬝ᵥ part i *ᵥ unit.1 =
        star (part i *ᵥ star unit.2.2) ⬝ᵥ (part i *ᵥ unit.1) := by
      rw [← star_dotProduct_part parts, star_star]
    rw [real, add_dotProduct, smul_dotProduct, star_dotProduct_part parts, grows, star_smul,
      smul_dotProduct, ← own, RCLike.star_def, Complex.conj_ofReal, smul_eq_mul, smul_eq_mul]
    push_cast
    ring
  show (amount wave (unit.2.1 + time • tiltWave wave mass tilt unit.2.1) i *
    ((unit.2.2 + time • star (tiltPart part tilt (star unit.2.2))) ⬝ᵥ
      part i *ᵥ (unit.1 + time • tiltPart part tilt unit.1))).re = _
  rw [left, right, dotProduct_smul, answer, share, ← Complex.re_ofReal_mul]
  refine congrArg _ ?_
  push_cast
  simp only [smul_eq_mul]
  ring

end Transformer.TwoBases.SelfFound
