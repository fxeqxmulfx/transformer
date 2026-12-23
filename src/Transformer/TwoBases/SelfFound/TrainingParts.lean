module

public import Mathlib.LinearAlgebra.Matrix.DotProduct
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.Data.Matrix.Basis
public import Transformer.TwoBases.SelfFound.TrainingDefs

/-!
# The tables that the training meets

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `TrainingDefs`. This file is about the residual, not about the model. The labels of a
sum or of a quotient, and every residual on the way, are a `formTable`: a sum over the characters
`i` of the group of second inputs, the character times an orthogonal projection `part i` on the
functions of the first input. The projections belong to pairwise orthogonal spaces.

A finished unit is a `SingleWave`: its function of the second input is a multiple of one character
`i`, its function of the first input lies in the space of `part i`, and its function of the answer
is a multiple of the conjugate of that one. Taking its direction out of `part i` leaves projections
again (`IsParts.takeOut`), and the dimensions add up to one less (`sum_trace_takeOut`).

The spaces may have more than one dimension. For the quotient `a / b` the space of the trivial
character has two: the constants on `a ≠ 0` and the indicator of `a = 0`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate ComplexOrder

variable {A B I : Type*} [Fintype A] [DecidableEq I]

/-- Orthogonal projections onto pairwise orthogonal spaces. -/
structure IsParts (part : I → Matrix A A ℂ) : Prop where
  /-- Each one is its own adjoint. -/
  adjoint : ∀ i, (part i)ᴴ = part i
  /-- Each one is its own square, and two of them multiply to `0`. -/
  product : ∀ i j, part i * part j = if i = j then part i else 0

/-- The sum over `i` of `wave i` in the second input and `part i` in the first and the answer. -/
def formTable [Fintype I] (wave : I → B → ℂ) (part : I → Matrix A A ℂ) (first : A) (second : B)
    (answer : A) : ℂ :=
  ∑ i, wave i second * part i first answer

/-- A unit with the single wave `i`. -/
structure SingleWave (wave : I → B → ℂ) (part : I → Matrix A A ℂ) (i : I)
    (unit : ProductUnit A B A) : Prop where
  /-- The function of the first input lies in the space of `part i`. -/
  within : part i *ᵥ unit.1 = unit.1
  /-- It is not zero. -/
  nonzero : unit.1 ≠ 0
  /-- The function of the second input is a multiple of `wave i`. -/
  right : ∃ scale : ℂ, scale ≠ 0 ∧ unit.2.1 = scale • wave i
  /-- The function of the answer is a multiple of the conjugate of that of the first input. -/
  out : ∃ scale : ℂ, scale ≠ 0 ∧ unit.2.2 = scale • star unit.1

/-- The projection onto the line of a function. -/
noncomputable def lineOf (function : A → ℂ) : Matrix A A ℂ :=
  (star function ⬝ᵥ function)⁻¹ • vecMulVec function (star function)

/-- The parts with the line of a function taken out of `part i`. -/
noncomputable def takeOut (part : I → Matrix A A ℂ) (i : I) (function : A → ℂ) :
    I → Matrix A A ℂ :=
  Function.update part i (part i - lineOf function)

lemma star_dotProduct_self_ne_zero {function : A → ℂ} (nonzero : function ≠ 0) :
    star function ⬝ᵥ function ≠ 0 :=
  fun h => nonzero (dotProduct_star_self_eq_zero.mp h)

lemma lineOf_adjoint (function : A → ℂ) : (lineOf function)ᴴ = lineOf function := by
  have real : star (star function ⬝ᵥ function) = star function ⬝ᵥ function := by
    rw [← star_dotProduct_star, star_star, dotProduct_comm]
  rw [lineOf, conjTranspose_smul, conjTranspose_vecMulVec, star_star, star_inv₀, real]

lemma lineOf_mul_self {function : A → ℂ} (nonzero : function ≠ 0) :
    lineOf function * lineOf function = lineOf function := by
  have h := star_dotProduct_self_ne_zero nonzero
  rw [lineOf, smul_mul_smul_comm, vecMulVec_mul_vecMulVec, vecMulVec_smul, smul_smul]
  congr 1
  field_simp

lemma mul_lineOf (matrix : Matrix A A ℂ) (function : A → ℂ) :
    matrix * lineOf function =
      (star function ⬝ᵥ function)⁻¹ • vecMulVec (matrix *ᵥ function) (star function) := by
  rw [lineOf, mul_smul_comm, mul_vecMulVec]

lemma trace_lineOf {function : A → ℂ} (nonzero : function ≠ 0) : (lineOf function).trace = 1 := by
  rw [lineOf, trace_smul, trace_vecMulVec, dotProduct_comm function, smul_eq_mul,
    inv_mul_cancel₀ (star_dotProduct_self_ne_zero nonzero)]

namespace IsParts

variable {part : I → Matrix A A ℂ} {i : I} {function : A → ℂ}

lemma mul_self (parts : IsParts part) (j : I) : part j * part j = part j := by
  rw [parts.product, ite_eq_left rfl]

lemma mul_line (parts : IsParts part) (within : part i *ᵥ function = function) (j : I) :
    part j * lineOf function = if j = i then lineOf function else 0 := by
  rw [mul_lineOf]
  split_ifs with h
  · rw [h, within, lineOf]
  · rw [← within, mulVec_mulVec, parts.product, ite_eq_right h, zero_mulVec, zero_vecMulVec,
      smul_zero]

lemma line_mul (parts : IsParts part) (within : part i *ᵥ function = function) (j : I) :
    lineOf function * part j = if j = i then lineOf function else 0 := by
  have h := congrArg conjTranspose (parts.mul_line within j)
  rw [conjTranspose_mul, lineOf_adjoint, parts.adjoint] at h
  rw [h]
  split_ifs
  · exact lineOf_adjoint function
  · exact conjTranspose_zero

/-- **Taking a line out of one of the parts leaves parts.** -/
theorem takeOut (parts : IsParts part) (within : part i *ᵥ function = function)
    (nonzero : function ≠ 0) : IsParts (takeOut part i function) where
  adjoint j := by
    obtain rfl | h := eq_or_ne j i
    · rw [SelfFound.takeOut, Function.update_self, conjTranspose_sub, parts.adjoint,
        lineOf_adjoint]
    · rw [SelfFound.takeOut, Function.update_of_ne h, parts.adjoint]
  product j l := by
    simp only [SelfFound.takeOut]
    by_cases hj : j = i <;> by_cases hl : l = i
    · rw [hj, hl, Function.update_self, sub_mul, mul_sub, mul_sub, parts.mul_self,
        parts.mul_line within, parts.line_mul within, lineOf_mul_self nonzero]
      simp
    · rw [hj, Function.update_self, Function.update_of_ne hl, sub_mul, parts.product,
        parts.line_mul within, ite_eq_right hl, ite_eq_right (Ne.symm hl),
        ite_eq_right (Ne.symm hl), sub_zero]
    · rw [hl, Function.update_self, Function.update_of_ne hj, mul_sub, parts.product,
        parts.mul_line within, ite_eq_right hj, ite_eq_right hj, sub_zero]
    · rw [Function.update_of_ne hj, Function.update_of_ne hl, parts.product]

/-- What is left of a part lies within the part. -/
lemma mul_takeOut (parts : IsParts part) (within : part i *ᵥ function = function) (j : I) :
    part j * SelfFound.takeOut part i function j = SelfFound.takeOut part i function j := by
  obtain rfl | h := eq_or_ne j i
  · rw [SelfFound.takeOut, Function.update_self, mul_sub, parts.mul_self, parts.mul_line within,
      ite_eq_left rfl]
  · rw [SelfFound.takeOut, Function.update_of_ne h, parts.mul_self]

/-- A part is `0` as soon as its trace, the dimension of its space, is `0`. -/
lemma eq_zero_of_trace (parts : IsParts part) (h : (part i).trace = 0) : part i = 0 := by
  rw [← parts.mul_self, ← parts.adjoint i, parts.adjoint i] at h
  exact trace_conjTranspose_mul_self_eq_zero_iff.mp ((parts.adjoint i).symm ▸ h)

end IsParts

lemma trace_takeOut (part : I → Matrix A A ℂ) (i j : I) {function : A → ℂ}
    (nonzero : function ≠ 0) :
    (takeOut part i function j).trace = (part j).trace - if j = i then 1 else 0 := by
  obtain rfl | h := eq_or_ne j i
  · rw [takeOut, Function.update_self, trace_sub, trace_lineOf nonzero, ite_eq_left rfl]
  · rw [takeOut, Function.update_of_ne h, ite_eq_right h, sub_zero]

/-- The dimensions of the spaces add up to one less. -/
theorem sum_trace_takeOut [Fintype I] (part : I → Matrix A A ℂ) (i : I) {function : A → ℂ}
    (nonzero : function ≠ 0) :
    ∑ j, (takeOut part i function j).trace = ∑ j, (part j).trace - 1 := by
  simp [trace_takeOut part i _ nonzero]

end Transformer.TwoBases.SelfFound
