module

public import Transformer.Grokking.FlatSpectrum.QuotientRoute
public import Transformer.TwoBases.SelfFound.SizeQuotientWaves
import Mathlib.Analysis.Complex.Polynomial.Basic
import Mathlib.NumberTheory.MulChar.Duality
import Mathlib.RingTheory.RootsOfUnity.AlgebraicallyClosed

/-!
# The Dirichlet characters as a basis of the functions of the denominator

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `exists_basis_of_characters`: the `96` Dirichlet characters, over `√96`, are orthonormal functions
  of the denominator, as `basisNetwork` of `JointBasis` wants them.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {living : Finset (ZMod 97)ˣ}

/-- **The Dirichlet characters are a basis**: over `√96` they are `96` orthonormal functions of the
denominator. -/
theorem exists_basis_of_characters (full : ∀ b, b ∈ living) :
    ∃ character : living ≃ MulChar (ZMod 97) ℂ, ∀ i j, ∑ b : (ZMod 97)ˣ,
      ((√96 : ℝ) : ℂ)⁻¹ * character i (b : ZMod 97) *
        conj (((√96 : ℝ) : ℂ)⁻¹ * character j (b : ZMod 97)) = if i = j then 1 else 0 := by
  obtain ⟨equal⟩ := MulChar.mulEquiv_units (ZMod 97) ℂ
  set character : living ≃ MulChar (ZMod 97) ℂ :=
    (Equiv.subtypeUnivEquiv full).trans equal.toEquiv.symm
  refine ⟨character, fun i j => ?_⟩
  have root : ((√96 : ℝ) : ℂ)⁻¹ * ((√96 : ℝ) : ℂ)⁻¹ = 96⁻¹ := by
    rw [← mul_inv, ← Complex.ofReal_mul, Real.mul_self_sqrt (by norm_num)]
    norm_num
  have term (b : (ZMod 97)ˣ) : ((√96 : ℝ) : ℂ)⁻¹ * character i (b : ZMod 97) *
      conj (((√96 : ℝ) : ℂ)⁻¹ * character j (b : ZMod 97)) =
        96⁻¹ * (character i * (character j)⁻¹) (b : ZMod 97) := by
    rw [MulChar.mul_apply, ← MulChar.star_eq_inv, MulChar.star_apply, RCLike.star_def, map_mul,
      map_inv₀, Complex.conj_ofReal, ← root]
    ring
  simp only [term, ← mul_sum]
  split_ifs with same
  · subst same
    rw [mul_inv_cancel]
    simp only [MulChar.one_apply_coe, sum_const, card_univ, card_nonzero, nsmul_eq_mul, mul_one]
    norm_num
  · rw [Transformer.Grokking.FlatSpectrum.sum_units_mulChar_eq_zero, mul_zero]
    exact fun one => same (character.injective (mul_inv_eq_one.mp one))

/-- For the set of all denominators. -/
example := exists_basis_of_characters (living := univ) (by simp)

end Transformer.TwoBases.SelfFound
