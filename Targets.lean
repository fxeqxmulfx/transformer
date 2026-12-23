import Transformer.Grokking.FlatSpectrum.DivisionSum.Defs
import Transformer.Grokking.FlatSpectrum.Training.CrossEntropyRun
import Transformer.Grokking.FlatSpectrum.Training.AnswerCode
import Transformer.Grokking.Protocol.Adam

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.FlatSpectrum.DivisionSum
open scoped Classical in
/-- T1: squared loss. -/
theorem target_squared {Ω : Set Question} (seen : Learnable Ω) {k : Type} [Fintype k]
    (width : 97 ≤ Fintype.card k) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ level : ℝ,
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
        ∀ᵐ start : EuclideanSpace ℂ ((Pair ⊕ ZMod 97) × k),
          flatLoss (fitLoss Ω answerKernel) decay start ≤ level →
            ∃ (U : Matrix Pair k ℂ) (V : Matrix (ZMod 97) k ℂ),
              Tendsto (decayRun (fun X => mask Ω (X - answerKernel)) rate decay
                (factors start).1 (factors start).2) atTop (𝓝 (U, V)) ∧
              IsDecayedMin (fitLoss Ω answerKernel) decay U V ∧
              ∀ᶠ step in atTop, ∀ question, Answers
                ((decayRun (fun X => mask Ω (X - answerKernel)) rate decay
                  (factors start).1 (factors start).2 step).1 *
                 (decayRun (fun X => mask Ω (X - answerKernel)) rate decay
                  (factors start).1 (factors start).2 step).2ᴴ) question := by
  sorry

open scoped Classical in
/-- T2: cross-entropy on the 97 candidates. -/
theorem target_crossEntropy {Ω : Set Question} (seen : Learnable Ω) {k : Type} [Fintype k]
    (width : 97 ≤ Fintype.card k) :
    let probe := codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) (fun question : Ω => question.1)
    let label := fun question : Ω => answer question.1
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ level : ℝ,
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
        ∀ᵐ start : EuclideanSpace ℂ ((Pair ⊕ ZMod 97) × k),
          flatLoss (ceLoss probe label) decay start ≤ level →
            ∃ (U : Matrix Pair k ℂ) (V : Matrix (ZMod 97) k ℂ),
              Tendsto (decayRun (ceGrad probe label) rate decay
                (factors start).1 (factors start).2) atTop (𝓝 (U, V)) ∧
              IsDecayedMin (ceLoss probe label) decay U V ∧
              ∀ᶠ step in atTop, ∀ question, Answers
                ((decayRun (ceGrad probe label) rate decay
                  (factors start).1 (factors start).2 step).1 *
                 (decayRun (ceGrad probe label) rate decay
                  (factors start).1 (factors start).2 step).2ᴴ) question := by
  sorry

open scoped Classical in
/-- T3: almost every half split is learnable. -/
theorem target_split :
    ((((Finset.univ : Finset Question).powersetCard 451632).filter
      fun Ω : Finset Question => ¬ Learnable (↑Ω : Set Question)).card : ℝ) ≤
      10 ^ (-20 : ℤ) * ((Finset.univ : Finset Question).powersetCard 451632).card := by
  sorry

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
noncomputable def questionGradient (χ : MulChar (ZMod 97) ℂ) (Ω : Set Question)
    (X : Matrix (ZMod 97) (ZMod 97)ˣ ℂ) : Matrix (ZMod 97) (ZMod 97)ˣ ℂ :=
  Matrix.of fun numerator denominator => ∑ summand : ZMod 97,
    if (((numerator, denominator), summand) : Question) ∈ Ω then
      X numerator denominator - χ (answer ((numerator, denominator), summand) - summand) else 0

/-- T4: pairs that were never seen are answered too. -/
theorem target_hiddenPairs {Ω : Set Question} (seen : PairLearnable Ω)
    {χ : MulChar (ZMod 97) ℂ} (faithful : Function.Injective χ) {k : Type} [Fintype k]
    (width : 96 ≤ Fintype.card k) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ level : ℝ,
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
        ∀ᵐ start : EuclideanSpace ℂ ((ZMod 97 ⊕ (ZMod 97)ˣ) × k),
          flatLoss (questionLoss χ Ω) decay start ≤ level →
            ∃ (U : Matrix (ZMod 97) k ℂ) (V : Matrix (ZMod 97)ˣ k ℂ),
              let run := decayRun (questionGradient χ Ω) rate decay (factors start).1 (factors start).2
              Tendsto run atTop (𝓝 (U, V)) ∧ IsDecayedMin (questionLoss χ Ω) decay U V ∧
              ∀ᶠ step in atTop, ∀ question : Question, ∀ q, q ≠ answer question →
                ‖((run step).1 * (run step).2ᴴ) question.1.1 question.1.2 -
                    χ (answer question - question.2)‖ <
                  ‖((run step).1 * (run step).2ᴴ) question.1.1 question.1.2 -
                    χ (q - question.2)‖ := by
  sorry

open Transformer.Grokking.Protocol in
/-- T5: full-batch AdamW with both moments, `ε > 0`, decoupled decay and warmup converges from
every start in the open box `decay * |θ i| < 1`, for every small constant rate, and its limit
balances the decay against the normalized gradient. -/
theorem target_adamW {ι : Type} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (start : ι → ℝ) (inside : ∀ i, decay * |start i| < 1) :
    let field : (ι → ℝ) → ι → ℝ := fun point i => gradient loss (WithLp.toLp 2 point) i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∃ limit : ι → ℝ,
      Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ (fun _ => field)
        start step).params) atTop (𝓝 limit) ∧
      ∀ i, decay * limit i = -(field limit i / (|field limit i| + eps)) := by
  sorry
