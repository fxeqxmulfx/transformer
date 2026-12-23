import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisDefs

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.FlatSpectrum.DivisionSum

/-- **T6.** Two bases, trained in stages. The first layer learns the division in the Dirichlet
basis. It is stopped at any late enough step and frozen. The second layer learns the conversion to
the additive basis together with the summand. From almost every start of each stage the second run
converges, and from some step on the two layers answer every question, hidden pairs included. -/
theorem target_twoBasis {Ω : Set Question} (seen : PairLearnable Ω) (covered : QuotientCovered Ω)
    {χ : MulChar (ZMod 97) ℂ} (faithful : Function.Injective χ)
    {k l : Type} [Fintype k] [Fintype l] (firstWidth : 96 ≤ Fintype.card k)
    (secondWidth : 97 ≤ Fintype.card l) :
    ∃ firstDecayBound > 0, ∃ secondDecayBound > 0,
      ∀ firstDecay, 0 < firstDecay → firstDecay < firstDecayBound → ∀ firstLevel : ℝ,
      ∃ firstRateBound > 0, ∀ firstRate, 0 < firstRate → firstRate < firstRateBound →
      ∀ᵐ firstStart : EuclideanSpace ℂ ((ZMod 97 ⊕ (ZMod 97)ˣ) × k),
        flatLoss (questionLoss χ Ω) firstDecay firstStart ≤ firstLevel →
      let firstRun := decayRun (questionGradient χ Ω) firstRate firstDecay
        (factors firstStart).1 (factors firstStart).2
      ∀ᶠ stop in atTop,
      ∀ secondDecay, 0 < secondDecay → secondDecay < secondDecayBound → ∀ secondLevel : ℝ,
      ∃ secondRateBound > 0, ∀ secondRate, 0 < secondRate → secondRate < secondRateBound →
      ∀ᵐ secondStart : EuclideanSpace ℂ ((Fin 97 ⊕ ZMod 97) × l),
        flatLoss (secondLoss (product firstRun stop) Ω) secondDecay secondStart ≤ secondLevel →
      let secondRun := decayRun (secondGradient (product firstRun stop) Ω) secondRate secondDecay
        (factors secondStart).1 (factors secondStart).2
      (∃ limit, Tendsto secondRun atTop (𝓝 limit)) ∧
      ∀ᶠ step in atTop, ∀ question,
        Answers (output (product firstRun stop) (product secondRun step)) question := by
  sorry

/-- **T6, example.** 192 pairs satisfy both conditions, so 9120 pairs are never seen. -/
theorem target_fewPairs : PairLearnable fewPairs ∧ QuotientCovered fewPairs ∧
    {pair : Pair | ∃ summand, (pair, summand) ∈ fewPairs}.ncard = 192 := by
  sorry
