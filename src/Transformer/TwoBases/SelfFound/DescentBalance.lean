module

public import Transformer.TwoBases.SelfFound.DescentWeights
public import Transformer.TwoBases.SelfFound.TrainingAlternate

/-!
# The balance of the characters at a critical unit, on a table of characters

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `descend` of `TrainingDescent` on `gain` times a table of `TrainingTables`. Such a table is a
sum over the characters, each times an orthogonal projection, and characters may be missing or have
projections of more than one dimension. `DynamicsCritical` and `DynamicsSpread` have the same for
the full table of one group.

`share` is what one character adds to the correlation of the unit with the table
(`correlation_form`). At a critical unit the share of a character holds the part of each of the
three functions that belongs to it (`share_eq`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

variable {A B I : Type*} [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
  {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass gain : ℝ} {unit : ProductUnit A B A}

/-- What one character adds to the correlation of a unit with the table, before the gain. -/
noncomputable def share (wave : I → B → ℂ) (part : I → Matrix A A ℂ) (unit : ProductUnit A B A)
    (i : I) : ℝ := (amount wave unit.2.1 i * (unit.2.2 ⬝ᵥ part i *ᵥ unit.1)).re

/-- The correlation is the sum of the shares, times the gain. -/
lemma correlation_form (parts : IsParts part) (gain : ℝ) (unit : ProductUnit A B A) :
    correlation ((gain : ℂ) • formTable wave part) unit = gain * ∑ i, share wave part unit i := by
  rw [show unit = (unit.1, unit.2.1, unit.2.2) from rfl, correlation_eq_answer,
    pullAnswer_form parts]
  simp only [share, ← Complex.re_sum]
  rw [← Complex.re_ofReal_mul]
  refine congrArg _ ?_
  simp only [Pi.smul_apply, Pi.star_apply, Finset.sum_apply, smul_eq_mul, map_mul,
    Complex.conj_ofReal, RCLike.star_def, Complex.conj_conj, dotProduct, mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun i _ => sum_congr rfl fun c _ => by ring

/-- **The balance at a critical unit**, character by character. -/
lemma critical_components (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (critical : unitGradient ((gain : ℂ) • formTable wave part) unit = 0) (i : I) :
    ((size unit.2.1 ^ 2 * size unit.2.2 ^ 2 : ℝ) : ℂ) • part i *ᵥ unit.1 =
        ((gain : ℂ) * conj (amount wave unit.2.1 i)) • part i *ᵥ star unit.2.2 ∧
      ((size unit.1 ^ 2 * size unit.2.1 ^ 2 : ℝ) : ℂ) • part i *ᵥ star unit.2.2 =
        ((gain : ℂ) * amount wave unit.2.1 i) • part i *ᵥ unit.1 ∧
      ((size unit.1 ^ 2 * size unit.2.2 ^ 2 : ℝ) : ℂ) * amount wave unit.2.1 i =
        gain * mass * (star unit.1 ⬝ᵥ part i *ᵥ star unit.2.2) := by
  have first := sub_eq_zero.mp (congrArg Prod.fst critical)
  have second := sub_eq_zero.mp (congrArg (fun unit => unit.2.1) critical)
  have third := sub_eq_zero.mp (congrArg (fun unit => unit.2.2) critical)
  simp only [pullLeft_form, pullRight_form, pullAnswer_form parts] at first second third
  have directions (function : A → ℂ) (i j : I) := parts.mulVec_component function i j
  refine ⟨?_, ?_, ?_⟩
  · have h := congrArg (part i *ᵥ ·) first
    simp only [mulVec_smul, mulVec_sum_direction (directions _)] at h
    rw [h, smul_smul]
  · have h := congrArg (fun function => part i *ᵥ star function) third
    simp only [star_smul, star_star, RCLike.star_def, Complex.conj_ofReal, mulVec_smul,
      mulVec_sum_direction (directions _)] at h
    rw [h, smul_smul]
  · have h := congrArg (fun function => amount wave function i) second
    have linear (scale : ℂ) (function : B → ℂ) :
        amount wave (scale • function) i = scale * amount wave function i := by
      simp only [amount, Pi.smul_apply, smul_eq_mul, mul_sum]
      exact sum_congr rfl fun b _ => by ring
    simp only [linear, amount_sum_wave waves] at h
    rw [h]
    ring

/-- **The share of a character holds its part in each of the three functions.** -/
lemma share_eq (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (critical : unitGradient ((gain : ℂ) • formTable wave part) unit = 0) (i : I) :
    size unit.2.1 ^ 2 * size unit.2.2 ^ 2 * size (part i *ᵥ unit.1) ^ 2 =
        gain * share wave part unit i ∧
      size unit.1 ^ 2 * size unit.2.1 ^ 2 * size (part i *ᵥ star unit.2.2) ^ 2 =
        gain * share wave part unit i ∧
      size unit.1 ^ 2 * size unit.2.2 ^ 2 * (‖amount wave unit.2.1 i‖ ^ 2 / mass) =
        gain * share wave part unit i := by
  obtain ⟨first, third, second⟩ := critical_components parts waves critical i
  have turned : unit.2.2 ⬝ᵥ part i *ᵥ unit.1 =
      star (part i *ᵥ star unit.2.2) ⬝ᵥ (part i *ᵥ unit.1) := by
    rw [← star_dotProduct_part parts, star_star]
  have back : star unit.1 ⬝ᵥ part i *ᵥ star unit.2.2 =
      conj (unit.2.2 ⬝ᵥ part i *ᵥ unit.1) := by
    rw [star_dotProduct_part parts, turned, ← RCLike.star_def, ← star_dotProduct_star, star_star,
      dotProduct_comm]
  have real {value : ℝ} {pair : ℂ} (h : (value : ℂ) = gain * pair) : value = gain * pair.re := by
    rw [← Complex.re_ofReal_mul, ← h, Complex.ofReal_re]
  refine ⟨real ?_, real ?_, ?_⟩
  · have h := congrArg (star (part i *ᵥ unit.1) ⬝ᵥ ·) first
    simp only [dotProduct_smul, star_dotProduct_self, smul_eq_mul] at h
    rw [← star_dotProduct_part parts, back] at h
    have h' := congrArg conj h
    simp only [map_mul, Complex.conj_ofReal, Complex.conj_conj] at h'
    push_cast at h' ⊢
    rw [h']
    ring
  · have h := congrArg (star (part i *ᵥ star unit.2.2) ⬝ᵥ ·) third
    simp only [dotProduct_smul, star_dotProduct_self, smul_eq_mul, ← turned] at h
    push_cast at h ⊢
    rw [h]
    ring
  · have mass_ne := waves.mass_pos.ne'
    have h := congrArg (fun value => conj value * amount wave unit.2.1 i) second
    simp only [map_mul, Complex.conj_ofReal, back, Complex.conj_conj] at h
    have h' : ((size unit.1 ^ 2 * size unit.2.2 ^ 2 * ‖amount wave unit.2.1 i‖ ^ 2 : ℝ) : ℂ) =
        ((gain * mass : ℝ) : ℂ) * (amount wave unit.2.1 i * (unit.2.2 ⬝ᵥ part i *ᵥ unit.1)) := by
      push_cast at h ⊢
      rw [← Complex.conj_mul']
      linear_combination h
    have value : size unit.1 ^ 2 * size unit.2.2 ^ 2 * ‖amount wave unit.2.1 i‖ ^ 2 =
        gain * mass * share wave part unit i := by
      rw [share, ← Complex.re_ofReal_mul, ← h', Complex.ofReal_re]
    rw [← mul_div_assoc, value]
    field_simp

end Transformer.TwoBases.SelfFound
