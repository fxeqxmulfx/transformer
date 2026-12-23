module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.Defs
public import Transformer.TwoBases.ConditionUnseen
public import Transformer.TwoBases.Roads

/-!
# The clock of `a / b + c` and the table of its pairs

Source: `experiments/capri_milli_v3/README.md`, § *Pairs never met in training*: "Each of the 97 ·
97 = 9,409 pairs (x, c) comes back in 96 triples, about 48 of them in training, so a table of the
pairs answers the held-out half without any addition"; `experiments/capri_milli_mixed/README.md`
for the mean `G(x, c, q)` over the 96 pairs `(a, b)` of a quotient (`pairMean`) and what depends on
`a` and `b` beyond it (`beyondPair`). The inequalities are not in those files.

The questions are all triples with `b ≠ 0`. Those with `a = 0` are the 96 questions of the quotient
0 for each `c`; nothing here leaves them out.

* `clockMean_eq_clockPart`: the clock over all questions is the clock of the table `G`, the
  Reynolds operator of `Roads`. `clockRest_eq_add`: so the rest is what lies beyond the pair and
  the part of the table that is no clock.
* `right_of_pair_right`: for a question whose pair has another question, seen and right with the
  margin `m`, the table need not be a clock. It is enough that what lies beyond the pair is at most
  `delta`, or differs by at most `2 delta` between a candidate and the answer, with `4 delta < m`.
  With no such part one right question answers all 96 of its pair (`beyondPair_table`).
* `clockMean_of_summand_only`: scores that read only `c` have a clock with no gap. By
  `clockMean_lt_of_right` they do not answer everything.

So a table of the pairs can answer the unseen half of a random split, however large its rest is.
The clock is then right too, as a mean of right answers (`clockMean_lt_of_right`), but it is not
what answers. For the pairs that no seen question has a small rest is enough, and a table fails
some of them once it lifts the seen ones enough (`ConditionHidden`).
-/

@[expose] public section

namespace Transformer.TwoBases

open Finset
open Grokking.FlatSpectrum (DivisionSum.Question DivisionSum.answer DivisionSum.card_question
  DivisionSum.fact97)

attribute [local instance] DivisionSum.fact97

/-- The quotient `a / b` of a question. -/
def quotientOf (question : DivisionSum.Question) : ZMod 97 :=
  question.1.1 / (question.1.2 : ZMod 97)

/-- The question `(x b, b, c)` of the pair `(x, c)`. -/
def pairQuestion (quotient summand : ZMod 97) (denominator : (ZMod 97)ˣ) : DivisionSum.Question :=
  ((quotient * denominator, denominator), summand)

theorem quotientOf_pairQuestion (quotient summand : ZMod 97) (denominator : (ZMod 97)ˣ) :
    quotientOf (pairQuestion quotient summand denominator) = quotient :=
  mul_div_cancel_right₀ _ denominator.ne_zero

theorem answer_pairQuestion (quotient summand : ZMod 97) (denominator : (ZMod 97)ˣ) :
    DivisionSum.answer (pairQuestion quotient summand denominator) = quotient + summand :=
  congrArg (· + summand) (quotientOf_pairQuestion quotient summand denominator)

theorem pairQuestion_quotientOf (question : DivisionSum.Question) :
    pairQuestion (quotientOf question) question.2 question.1.2 = question := by
  obtain ⟨⟨numerator, denominator⟩, summand⟩ := question
  rw [pairQuestion, quotientOf, div_mul_cancel₀ _ denominator.ne_zero]

/-- **Every question is one of the 96 of its pair `(x, c)`, once.** -/
def questionEquiv : (ZMod 97 × ZMod 97) × (ZMod 97)ˣ ≃ DivisionSum.Question where
  toFun place := pairQuestion place.1.1 place.1.2 place.2
  invFun question := ((quotientOf question, question.2), question.1.2)
  left_inv place := by
    simp only [quotientOf_pairQuestion]
    rfl
  right_inv := pairQuestion_quotientOf

theorem sum_question (values : DivisionSum.Question → ℝ) : ∑ question, values question =
    ∑ quotient, ∑ summand, ∑ denominator, values (pairQuestion quotient summand denominator) := by
  rw [← Equiv.sum_comp questionEquiv, Fintype.sum_prod_type, Fintype.sum_prod_type]
  rfl

/-- The table `G(x, c, q)` of the pairs: the mean of the scores over the 96 questions of a pair. -/
noncomputable def pairMean (scores : DivisionSum.Question → ZMod 97 → ℝ)
    (quotient summand candidate : ZMod 97) : ℝ :=
  (∑ denominator, scores (pairQuestion quotient summand denominator) candidate) / 96

/-- What the scores know of `a` and `b` beyond the pair `(a / b, c)`. -/
noncomputable def beyondPair (scores : DivisionSum.Question → ZMod 97 → ℝ)
    (question : DivisionSum.Question) (candidate : ZMod 97) : ℝ :=
  scores question candidate - pairMean scores (quotientOf question) question.2 candidate

variable {scores : DivisionSum.Question → ZMod 97 → ℝ}

theorem totient97 : Nat.totient 97 = 96 := Nat.totient_prime (by decide)

theorem card_units97 : Fintype.card (ZMod 97)ˣ = 96 := by rw [ZMod.card_units_eq_totient, totient97]

/-- **The clock over all questions is the clock of the table of the pairs.** -/
theorem clockMean_eq_clockPart (quotient summand candidate : ZMod 97) :
    clockMean DivisionSum.answer scores (candidate - quotient - summand) =
      clockPart (pairMean scores) quotient summand candidate := by
  have moved : ∀ first second : ZMod 97, first + second + (candidate - quotient - summand) =
      candidate - quotient - summand + first + second := fun first second => by ring
  rw [clockPart_eq, clockMean, sum_question, DivisionSum.card_question, ZMod.card]
  simp only [answer_pairQuestion, pairMean, ← sum_div, moved]
  rw [div_div]
  norm_num

/-- **The rest is what lies beyond the pair and the part of the table that is no clock.** -/
theorem clockRest_eq_add (question : DivisionSum.Question) (candidate : ZMod 97) :
    clockRest DivisionSum.answer scores question candidate = beyondPair scores question candidate +
      (pairMean scores (quotientOf question) question.2 candidate -
        clockPart (pairMean scores) (quotientOf question) question.2 candidate) := by
  rw [← clockMean_eq_clockPart, clockRest, beyondPair, DivisionSum.answer, ← quotientOf, sub_sub]
  ring

/-- **A right question answers the others of its pair, whatever the clock's gap.** Let one question
be right with the margin `margin`, and let what lies beyond the pairs differ by at most `2 delta`
between a candidate and the answer of its question, with `4 delta < margin`. Then every question
with the same quotient and the same summand is right. -/
theorem right_of_pair_right {margin delta : ℝ}
    (near : ∀ question candidate, |beyondPair scores question candidate -
      beyondPair scores question (DivisionSum.answer question)| ≤ 2 * delta)
    {known question : DivisionSum.Question} (same_quotient : quotientOf known = quotientOf question)
    (same_summand : known.2 = question.2)
    (margin_known : ∀ candidate, candidate ≠ DivisionSum.answer known →
      margin ≤ scores known (DivisionSum.answer known) - scores known candidate)
    (enough : 4 * delta < margin) : RightAt DivisionSum.answer scores question := by
  rw [← pairQuestion_quotientOf known, same_quotient, same_summand] at margin_known
  rw [answer_pairQuestion] at margin_known
  have rest_eq : ∀ denominator candidate,
      clockRest (fun _ : (ZMod 97)ˣ => quotientOf question + question.2)
        (fun other => scores (pairQuestion (quotientOf question) question.2 other)) denominator
          candidate =
        beyondPair scores (pairQuestion (quotientOf question) question.2 denominator)
          candidate := by
    intro denominator candidate
    rw [clockRest, clockMean, beyondPair, quotientOf_pairQuestion, pairMean, card_units97]
    simp only [add_sub_cancel]
    rfl
  have nonneg : 0 ≤ delta := by linarith [(abs_nonneg _).trans (near question 0)]
  have right := right_of_seen_margin (seen := {known.1.2}) (margin := margin) (delta := delta)
    (answer := fun _ : (ZMod 97)ˣ => quotientOf question + question.2)
    (scores := fun other => scores (pairQuestion (quotientOf question) question.2 other))
    (singleton_nonempty _) (fun denominator candidate => by
      rw [rest_eq, rest_eq]
      simpa only [answer_pairQuestion] using
        near (pairQuestion (quotientOf question) question.2 denominator) candidate)
    (fun denominator mem => by rw [mem_singleton.mp mem]; exact margin_known)
    ((mul_le_mul_of_nonneg_right (min_le_left _ _) nonneg).trans_lt enough) question.1.2
  simp only [RightAt] at right
  rw [pairQuestion_quotientOf] at right
  exact right

/-- Scores that are a function of the pair have nothing beyond it. -/
theorem beyondPair_table (table : ZMod 97 → ZMod 97 → ZMod 97 → ℝ) :
    beyondPair (fun question => table (quotientOf question) question.2) = 0 := by
  funext question candidate
  simp only [beyondPair, pairMean, quotientOf_pairQuestion]
  simp [pairQuestion, totient97]

/-- **Scores that read only `c` have a clock with no gap**, so they do not answer every question.
They are what a model has that has not used `a / b` yet. -/
theorem clockMean_of_summand_only (vote : ZMod 97 → ZMod 97 → ℝ) (distance : ZMod 97) :
    clockMean DivisionSum.answer (fun question => vote question.2) distance =
      clockMean DivisionSum.answer (fun question => vote question.2) 0 := by
  have every : ∀ offset, ∑ question : DivisionSum.Question,
      vote question.2 (DivisionSum.answer question + offset) =
        ∑ summand, ∑ candidate, 96 * vote summand candidate := fun offset => by
    rw [sum_question, sum_comm]
    refine sum_congr rfl fun summand _ => ?_
    rw [← Equiv.sum_comp (Equiv.addRight (summand + offset))
      fun candidate => 96 * vote summand candidate]
    refine sum_congr rfl fun quotient _ => ?_
    simp only [answer_pairQuestion]
    simp [pairQuestion, totient97, add_assoc]
  rw [clockMean, clockMean, every, every]

/-! The witnesses: the scores of the clock `spike`, a function of the pair, on two questions of the
pair `(0, 5)`, both with `a = 0`. -/

lemma spike_lead {quotient summand candidate : ZMod 97} (wrong : candidate ≠ quotient + summand) :
    spike quotient summand (quotient + summand) - spike quotient summand candidate = 1 := by
  have differs : candidate - quotient - summand ≠ 0 := fun zero =>
    wrong (by linear_combination zero)
  simp [spike, differs]

example := right_of_pair_right (scores := fun question => spike (quotientOf question) question.2)
  (margin := 1) (delta := 0) (known := pairQuestion 0 5 1) (question := pairQuestion 0 5 (-1))
  (fun question candidate => by rw [beyondPair_table]; simp)
  (by rw [quotientOf_pairQuestion, quotientOf_pairQuestion]) rfl
  (fun candidate wrong => by
    rw [answer_pairQuestion] at wrong ⊢
    rw [quotientOf_pairQuestion]
    exact (spike_lead wrong).ge)
  (by norm_num)

example := clockMean_of_summand_only
  (fun summand candidate => if candidate = summand then 1 else 0) 3

end Transformer.TwoBases
