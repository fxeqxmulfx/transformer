module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.HiddenDefs

/-!
# Two layers for `a / b + c`: Dirichlet characters, then additive waves

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`). The quotient is a product in the basis of
Dirichlet characters, `χ (a / b) = χ a · conj (χ b)`, and the sum is a product in the basis of
additive waves, `ψ (x + c) = ψ x · ψ c`. The model here joins the two.

* The first layer is a matrix over numerators and denominators. Trained by `questionGradient` it
  approaches `χ (a / b)`.
* `powerFeatures` raises its output `z` to the powers `0, …, 96`. At `z = χ (a / b)` these are the
  constant and all Dirichlet characters of the quotient.
* The second layer is a matrix over the powers and the summands. `secondLoss` compares the output of
  both layers with `ψ (a / b + c)` on the seen questions, with the first layer frozen.

`QuotientCovered` asks that every quotient is seen with every summand, by some pair. `fewPairs`
shows the pairs `(x, 1)` and `(a, a)` only.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Training

/-- Every quotient is seen with every summand, by some pair. -/
def QuotientCovered (Ω : Set Question) : Prop :=
  ∀ quotient summand : ZMod 97, ∃ denominator : (ZMod 97)ˣ,
    (((quotient * denominator, denominator), summand) : Question) ∈ Ω

/-- The features of the first layer: the powers `1, z, …, z ^ 96` of its output `z` at a pair.
At `z = χ (a / b)` they are the constant and every Dirichlet character of the quotient. -/
noncomputable def powerFeatures (first : Matrix (ZMod 97) (ZMod 97)ˣ ℂ) :
    Matrix Pair (Fin 97) ℂ :=
  Matrix.of fun pair power => first pair.1 pair.2 ^ (power : ℕ)

/-- The output of both layers: the second one reads the features and the summand. -/
noncomputable def output (first : Matrix (ZMod 97) (ZMod 97)ˣ ℂ)
    (second : Matrix (Fin 97) (ZMod 97) ℂ) : Matrix Pair (ZMod 97) ℂ :=
  powerFeatures first * second

/-- The squared loss of the second layer on the seen questions, against `ψ (a / b + c)`. -/
noncomputable def secondLoss (first : Matrix (ZMod 97) (ZMod 97)ˣ ℂ) (Ω : Set Question)
    (second : Matrix (Fin 97) (ZMod 97) ℂ) : ℝ :=
  fitLoss Ω answerKernel (output first second)

/-- Its gradient in the second layer. -/
noncomputable def secondGradient (first : Matrix (ZMod 97) (ZMod 97)ˣ ℂ) (Ω : Set Question)
    (second : Matrix (Fin 97) (ZMod 97) ℂ) : Matrix (Fin 97) (ZMod 97) ℂ :=
  (powerFeatures first)ᴴ * mask Ω (output first second - answerKernel)

/-- The product of the two factors of a run after `step` updates. -/
noncomputable def product {m n k : Type*} [Fintype k]
    (run : ℕ → Matrix m k ℂ × Matrix n k ℂ) (step : ℕ) : Matrix m n ℂ :=
  (run step).1 * (run step).2ᴴ

/-- The pairs `(x, 1)` and `(a, a)`: 192 of the 9312, each with every summand. -/
def fewPairs : Set Question := {question | question.1.2 = 1 ∨ question.1.1 = question.1.2}

end Transformer.Grokking.FlatSpectrum.DivisionSum
