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
is a multiple of the conjugate of that one.

The spaces may have more than one dimension. For the quotient `a / b` the space of the trivial
character has two: the constants on `a ≠ 0` and the indicator of `a = 0`.

`diagonalWave`, `diagonalPart` and `diagonalUnit` are the running example: the table whose label is
`1` where the first input, the second input and the answer agree.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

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

section Diagonal

variable [Fintype I]

/-- The waves of the diagonal table, whose label is `1` where the first input, the second input and
the answer agree and `0` elsewhere. It is the running example of a table of this form. -/
def diagonalWave (i : I) : I → ℂ := Pi.single i 1

/-- The parts of the diagonal table: one place each. -/
def diagonalPart (i : I) : Matrix I I ℂ := Matrix.single i i 1

/-- A unit that answers at one place. -/
def diagonalUnit (i : I) : ProductUnit I I I := (Pi.single i 1, Pi.single i 1, Pi.single i 1)

lemma isParts_diagonal : IsParts (diagonalPart : I → Matrix I I ℂ) where
  adjoint i := by simp [diagonalPart]
  product i j := by
    split_ifs with h
    · simp [diagonalPart, h]
    · simp [diagonalPart, Matrix.single_mul_single_of_ne, h]

lemma singleWave_diagonal (i : I) : SingleWave diagonalWave diagonalPart i (diagonalUnit i) where
  within := by
    rw [diagonalPart, diagonalUnit, mulVec_single_one]
    funext j
    simp [Matrix.single_apply, Pi.single_apply, eq_comm]
  nonzero := by simp [diagonalUnit]
  right := ⟨1, one_ne_zero, by simp [diagonalUnit, diagonalWave]⟩
  out := ⟨1, one_ne_zero, by
    funext j
    obtain rfl | h := eq_or_ne j i <;> simp [diagonalUnit, *]⟩

lemma sum_trace_diagonal : ∑ i : I, (diagonalPart i).trace = Fintype.card I := by
  simp [diagonalPart]

omit [Fintype I] in
lemma diagonalPart_ne_zero [Nonempty I] : (diagonalPart : I → Matrix I I ℂ) ≠ 0 := by
  obtain ⟨i⟩ := ‹Nonempty I›
  intro h
  simpa [diagonalPart] using congrFun (congrFun (congrFun h i) i) i

end Diagonal

end Transformer.TwoBases.SelfFound
