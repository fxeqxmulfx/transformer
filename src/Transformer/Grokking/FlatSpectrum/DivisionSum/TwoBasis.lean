module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisStages

/-!
# Two layers for `a / b + c`, trained in stages, converge and answer every question

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`), for the model of `TwoBasisDefs`,
`experiments/capri_milli_v3/README.md`, the task `(a / b + c) mod 97` with held-out pairs, and
`review/flat_spectrum.md`, items WD7 and WD10, for the training of one matrix.

The first layer learns the division: gradient descent with weight decay on the squared loss against
`χ (q - c) = χ (a / b)`, read off the labels of the seen questions. It is stopped at any late enough
step and frozen, so it is near its limit but need not reach it. The second layer reads the powers
`1, z, …, z ^ 96` of the frozen output `z` together with the summand, and learns the conversion from
the basis of Dirichlet characters to that of additive waves, against `ψ (a / b + c)`.

`twoBasis_answers` joins the two stages (`TwoBasisStages`). Two conditions on the seen questions are
enough: `PairLearnable`, for the division, and `QuotientCovered`, for the sum. The first weight
decay is chosen so small that the first layer comes within `sin (π/97) / 50601602` of `χ (a / b)` at
every pair. That error, and the bound `6 sin² (π/97) / 97²` on the second weight decay, are fixed
before the first run. The bound on the second rate is chosen after the first layer is frozen, since
it depends on that layer.

`twoBasis_answers_fewPairs` is the case of the pairs `(x, 1)` and `(a, a)`: the model is trained on
`192` of the `9312` pairs, `9120` are never seen, and it ends with all `903264` questions right.
By `isLeast_ncard_seenPairs_of_learnable_and_covered` no set of fewer than `192` pairs meets the two
conditions.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum.Training

attribute [local instance] fact97

/-- **T6. Two layers in two bases, trained in stages, converge and answer every question.** The
first layer learns the division in the Dirichlet basis. It is stopped at any late enough step and
frozen. The second layer learns the conversion to the additive basis together with the summand. Let
the seen questions be pair-learnable and show every quotient with every summand. Then for all small
weight decays, all levels and all small rates, from almost every start of each stage the second run
converges, and from some step on the right answer has the strictly largest score at every question,
the pairs that were never seen included. -/
theorem twoBasis_answers {Ω : Set Question} (seen : PairLearnable Ω) (covered : QuotientCovered Ω)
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
  have radius_pos := sin_pi_div_ninetySeven_pos
  obtain ⟨firstDecayBound, firstDecayBound_pos, stageOne⟩ := exists_decayBound_ae_first_near seen
    faithful (tolerance := Real.sin (Real.pi / 97) / 50601602) (by positivity) firstWidth
  refine ⟨firstDecayBound, firstDecayBound_pos, 6 * Real.sin (Real.pi / 97) ^ 2 / 97 ^ 2,
    by positivity, fun firstDecay firstDecay_pos firstDecay_lt firstLevel => ?_⟩
  obtain ⟨firstRateBound, firstRateBound_pos, firstRuns⟩ :=
    stageOne firstDecay firstDecay_pos firstDecay_lt firstLevel
  refine ⟨firstRateBound, firstRateBound_pos, fun firstRate firstRate_pos firstRate_lt => ?_⟩
  filter_upwards [firstRuns firstRate firstRate_pos firstRate_lt] with firstStart reaches below
  filter_upwards [(reaches below).2] with stop near secondDecay secondDecay_pos secondDecay_lt
  exact exists_rateBound_ae_second_answers covered faithful near secondWidth secondDecay_pos
    secondDecay_lt

/-- An injective character, the pairs `(x, 1)` and `(a, a)` and the least widths `96` and `97`
satisfy every hypothesis. -/
example := (exists_injective_mulChar (p := 97)).imp fun _ faithful =>
  twoBasis_answers (k := Fin 96) (l := Fin 97) pairLearnable_fewPairs quotientCovered_fewPairs
    faithful (Fintype.card_fin 96).ge (Fintype.card_fin 97).ge

/-- A model answers all `903264` questions exactly when it answers each of them. -/
lemma ncard_setOf_answers_eq_iff (X : Matrix Pair (ZMod 97) ℂ) :
    {question | Answers X question}.ncard = 903264 ↔ ∀ question, Answers X question := by
  rw [← card_question, ← Nat.card_eq_fintype_card, ← Set.eq_univ_iff_ncard, Set.eq_univ_iff_forall]
  rfl

/-- **Trained on `192` of the `9312` pairs, the two layers answer all `903264` questions.** The seen
pairs are `(x, 1)` and `(a, a)`, each with every summand, and the other `9120` pairs are never seen.
For all small weight decays, all levels and all small rates, from almost every start of each stage
the second run converges, and from some step on the number of questions answered right is `903264`,
the number of all questions (`card_question`). -/
theorem twoBasis_answers_fewPairs {χ : MulChar (ZMod 97) ℂ} (faithful : Function.Injective χ)
    {k l : Type} [Fintype k] [Fintype l] (firstWidth : 96 ≤ Fintype.card k)
    (secondWidth : 97 ≤ Fintype.card l) :
    (seenPairs fewPairs).ncard = 192 ∧ (seenPairs fewPairs)ᶜ.ncard = 9120 ∧
    ∃ firstDecayBound > 0, ∃ secondDecayBound > 0,
      ∀ firstDecay, 0 < firstDecay → firstDecay < firstDecayBound → ∀ firstLevel : ℝ,
      ∃ firstRateBound > 0, ∀ firstRate, 0 < firstRate → firstRate < firstRateBound →
      ∀ᵐ firstStart : EuclideanSpace ℂ ((ZMod 97 ⊕ (ZMod 97)ˣ) × k),
        flatLoss (questionLoss χ fewPairs) firstDecay firstStart ≤ firstLevel →
      let firstRun := decayRun (questionGradient χ fewPairs) firstRate firstDecay
        (factors firstStart).1 (factors firstStart).2
      ∀ᶠ stop in atTop,
      ∀ secondDecay, 0 < secondDecay → secondDecay < secondDecayBound → ∀ secondLevel : ℝ,
      ∃ secondRateBound > 0, ∀ secondRate, 0 < secondRate → secondRate < secondRateBound →
      ∀ᵐ secondStart : EuclideanSpace ℂ ((Fin 97 ⊕ ZMod 97) × l),
        flatLoss (secondLoss (product firstRun stop) fewPairs) secondDecay secondStart ≤
          secondLevel →
      let secondRun := decayRun (secondGradient (product firstRun stop) fewPairs) secondRate
        secondDecay (factors secondStart).1 (factors secondStart).2
      (∃ limit, Tendsto secondRun atTop (𝓝 limit)) ∧
      ∀ᶠ step in atTop, {question | Answers
        (output (product firstRun stop) (product secondRun step)) question}.ncard = 903264 := by
  refine ⟨ncard_seenPairs_fewPairs, ncard_hiddenPairs_fewPairs, ?_⟩
  simp only [ncard_setOf_answers_eq_iff]
  exact twoBasis_answers pairLearnable_fewPairs quotientCovered_fewPairs faithful firstWidth
    secondWidth

example := (exists_injective_mulChar (p := 97)).imp fun _ faithful =>
  twoBasis_answers_fewPairs (k := Fin 96) (l := Fin 97) faithful (Fintype.card_fin 96).ge
    (Fintype.card_fin 97).ge

end Transformer.Grokking.FlatSpectrum.DivisionSum
