module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.Defs

/-!
# Pairs that were never seen: definitions

Source: `experiments/capri_milli_v3/README.md`, the task `(a / b + c) mod 97`, held-out pairs.
Once the summand `c` of a seen question is subtracted from its answer `q`, what is left is
`q - c = a / b`. Written with a multiplicative character `χ`, a model of the quotient is a matrix
`X` with a row for each numerator and a column for each denominator, and a seen question
`((a, b), c)` asks for `X a b = χ (q - c)`.

* `PairLearnable Ω`: the seen questions, forgetting the summand, connect the nonzero numerators
  with the denominators and contain the graph of a permutation.
* `questionLoss χ Ω`: half the squared error over the seen questions, one term for each question,
  so a pair seen with several summands counts several times.
* `questionGradient χ Ω`: the gradient of `questionLoss χ Ω` for the real inner product
  `Re tr (Aᴴ B)`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix

/-- The seen questions, forgetting the summand, connect the nonzero numerators with the
denominators and contain the graph of a permutation. -/
def PairLearnable (Ω : Set Question) : Prop :=
  (patternGraph {cell : (ZMod 97)ˣ × (ZMod 97)ˣ |
    ∃ summand, ((((cell.1 : ZMod 97), cell.2), summand) : Question) ∈ Ω}).Connected ∧
  ∃ matching : Equiv.Perm (ZMod 97)ˣ, ∀ numerator, ∃ summand,
    (((((numerator : (ZMod 97)ˣ) : ZMod 97), matching numerator), summand) : Question) ∈ Ω

open scoped Classical in
/-- The squared loss over the seen questions, each with the target `χ (q - c)` read off its label. -/
noncomputable def questionLoss (χ : MulChar (ZMod 97) ℂ) (Ω : Set Question)
    (X : Matrix (ZMod 97) (ZMod 97)ˣ ℂ) : ℝ :=
  (∑ question : Question, if question ∈ Ω then
    ‖X question.1.1 question.1.2 - χ (answer question - question.2)‖ ^ 2 else 0) / 2

open scoped Classical in
/-- The gradient of `questionLoss χ Ω`: the errors of a pair, summed over the summands it was seen
with. -/
noncomputable def questionGradient (χ : MulChar (ZMod 97) ℂ) (Ω : Set Question)
    (X : Matrix (ZMod 97) (ZMod 97)ˣ ℂ) : Matrix (ZMod 97) (ZMod 97)ˣ ℂ :=
  Matrix.of fun numerator denominator => ∑ summand : ZMod 97,
    if (((numerator, denominator), summand) : Question) ∈ Ω then
      X numerator denominator - χ (answer ((numerator, denominator), summand) - summand) else 0

end Transformer.Grokking.FlatSpectrum.DivisionSum
