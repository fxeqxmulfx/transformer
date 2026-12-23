module

public import Transformer.Grokking.FlatSpectrum.PatternGraph
public import Transformer.Grokking.FlatSpectrum.Training.AlmostEvery
public import Transformer.Grokking.FlatSpectrum.Transport

/-!
# The task `a / b + c = q` modulo 97 as a table

Source: `experiments/capri_milli_v3/README.md`, the task `(a / b + c) mod 97`. A question is a
pair `(a, b)` with `b ≠ 0` and a summand `c`; there are `97 · 96 · 97 = 903264` of them
(`card_question`). Written with the additive character `ψ`, the answers form the table
`K((a, b), c) = ψ(a / b + c) = ψ(a / b) ψ(c)`, a product of a function of the pair and a function
of the summand (`answerKernel_eq_vecMulVec`).

A model is a matrix `X` with a row for each pair and a column for each summand. Its score of the
candidate `q` is `Re (conj ψ(q) · X((a, b), c))`, and it answers a question when the right
candidate has the strictly largest score (`Answers`).

A set `Ω` of seen questions is `Learnable` when some transport plan from the uniform mass on the
pairs to the uniform mass on the summands is carried by cells of `Ω` that connect all rows and
columns.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix

local instance fact97 : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- A numerator and a nonzero denominator. -/
abbrev Pair := ZMod 97 × (ZMod 97)ˣ

/-- A pair and a summand. -/
abbrev Question := Pair × ZMod 97

/-- The answer `a / b + c`. -/
def answer (question : Question) : ZMod 97 :=
  question.1.1 / (question.1.2 : ZMod 97) + question.2

/-- The table `ψ(a / b + c)`. -/
noncomputable def answerKernel : Matrix Pair (ZMod 97) ℂ :=
  Matrix.of fun pair summand => ZMod.stdAddChar (answer (pair, summand))

/-- The score of the candidate `q` for the entry `z`: `Re (conj ψ(q) · z)`. -/
noncomputable def score (z : ℂ) (q : ZMod 97) : ℝ :=
  (star (ZMod.stdAddChar q : ℂ) * z).re

/-- The right candidate has the strictly largest score. -/
def Answers (X : Matrix Pair (ZMod 97) ℂ) (question : Question) : Prop :=
  ∀ q, q ≠ answer question →
    score (X question.1 question.2) q < score (X question.1 question.2) (answer question)

/-- The seen questions carry a transport plan between the uniform masses whose cells connect
every pair with every summand. -/
def Learnable (Ω : Set Question) : Prop :=
  ∃ plan : Pair → ZMod 97 → ℝ, IsTransportPlan Ω (fun _ => 97) (fun _ => 9312) plan ∧
    (patternGraph {cell : Question | 0 < plan cell.1 cell.2}).Connected

theorem card_pair : Fintype.card Pair = 9312 := by
  rw [Fintype.card_prod, ZMod.card, ZMod.card_units_eq_totient, Nat.totient_prime (by decide)]

theorem card_question : Fintype.card Question = 903264 := by
  rw [Fintype.card_prod, card_pair, ZMod.card]

/-- **The table is a product** `ψ(a / b) ψ(c)`. -/
theorem answerKernel_eq_vecMulVec : answerKernel =
    vecMulVec (fun pair : Pair => (ZMod.stdAddChar (pair.1 / (pair.2 : ZMod 97)) : ℂ))
      (fun summand => ZMod.stdAddChar summand) := by
  ext pair summand
  simp [answerKernel, answer, vecMulVec_apply, AddChar.map_add_eq_mul]

end Transformer.Grokking.FlatSpectrum.DivisionSum
