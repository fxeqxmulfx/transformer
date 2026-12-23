module

public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Positivity
public import Transformer.TwoBases.ConditionTilt

/-!
# From the seen questions to the unseen ones

Source: `experiments/capri_milli_mixed/README.md`, § *Reading a trained model*, for the clock and
its rest; `experiments/capri_milli_v3/README.md` for the split, half of the 903,264 triples. The
inequalities here are not in those files.

Let the seen questions, `|S|` of `N`, be right with the margin `m`, and let the rest be at most
`delta` at every question and candidate, unseen ones included. It is enough that the rest of a
candidate differs from that of the answer by at most `2 delta`, which a number added to all the
scores of a question does not change. The clock has then a gap, as it is a mean over all questions,
and an unseen question has the clock too.

* `margin_sub_le_lead`: every question, seen or not, leads by at least
  `m − min (4, 2 N / |S|) · delta`.
* `right_of_seen_margin`: so if `min (4, 2 N / |S|) · delta < m`, every question is right.
  `right_of_four_mul_lt`: `4 delta < m` is enough for any seen set that is not empty.
* The constant is the best for every seen set (`exists_seen_margin_eq` in `ConditionSharp`): with
  that times `delta` for `m`, some scores answer an unseen question wrong. For the half split of
  the recorded runs, and for every smaller seen set, it is 4 (`seenConstant_eq_four`).

The hypothesis on the rest is about the unseen questions as well. The training loss does not give
it: for scores in general, those of the seen questions go with any scores of the unseen ones
(`exists_same_on_seen` in `Roads`, for tables of the pairs). On given weights it can be checked at
the price of all the scores.
-/

@[expose] public section

namespace Transformer.TwoBases

open Finset

variable {Question Residue : Type*} [AddCommGroup Residue] [Fintype Question]
  {answer : Question → Residue} {scores : Question → Residue → ℝ} {seen : Finset Question}
  {margin delta : ℝ}

/-- The constant of `right_of_seen_margin`, `min (4, 2 N / |S|)` for `|S|` seen questions of `N`. -/
noncomputable def seenConstant (seen : Finset Question) : ℝ :=
  min 4 (2 * Fintype.card Question / seen.card)

/-- With at most half of the questions seen the constant is 4. -/
theorem seenConstant_eq_four (nonempty : seen.Nonempty)
    (half : 2 * seen.card ≤ Fintype.card Question) : seenConstant seen = 4 := by
  have count : (0 : ℝ) < seen.card := Nat.cast_pos.mpr nonempty.card_pos
  refine min_eq_left ((le_div_iff₀ count).mpr ?_)
  have half_real : (2 : ℝ) * seen.card ≤ Fintype.card Question := by exact_mod_cast half
  linarith

/-- With at least half of the questions seen the constant is `2 N / |S|`, between 2 and 4. -/
theorem seenConstant_eq_div (half : Fintype.card Question ≤ 2 * seen.card) :
    seenConstant seen = 2 * Fintype.card Question / seen.card := by
  refine min_eq_right (div_le_of_le_mul₀ (Nat.cast_nonneg _) (by norm_num) ?_)
  have half_real : (Fintype.card Question : ℝ) ≤ 2 * seen.card := by exact_mod_cast half
  linarith

/-- A rest of at most `delta` differs by at most `2 delta` between a candidate and the answer. -/
theorem abs_sub_le_two_mul
    (small : ∀ question candidate, |clockRest answer scores question candidate| ≤ delta)
    (question : Question) (candidate : Residue) : |clockRest answer scores question candidate -
      clockRest answer scores question (answer question)| ≤ 2 * delta := by
  linarith [abs_sub (clockRest answer scores question candidate)
    (clockRest answer scores question (answer question)), small question candidate,
    small question (answer question)]

/-- **What a margin on the seen questions leaves of itself on every question.** If the seen
questions lead by `margin` and the rest of a candidate is nowhere more than `2 delta` from that of
the answer, every question leads every wrong candidate by at least
`margin − min (4, 2 N / |S|) · delta`. -/
theorem margin_sub_le_lead (nonempty : seen.Nonempty)
    (near : ∀ question candidate, |clockRest answer scores question candidate -
      clockRest answer scores question (answer question)| ≤ 2 * delta)
    (margin_seen : ∀ question ∈ seen, ∀ candidate, candidate ≠ answer question →
      margin ≤ scores question (answer question) - scores question candidate)
    (question : Question) {candidate : Residue} (wrong : candidate ≠ answer question) :
    margin - seenConstant seen * delta ≤
      scores question (answer question) - scores question candidate := by
  classical
  set distance := candidate - answer question with distance_eq
  have nonzero : distance ≠ 0 := sub_ne_zero.mpr wrong
  set gap := clockMean answer scores 0 - clockMean answer scores distance with gap_eq
  let lead : Question → ℝ := fun other =>
    scores other (answer other) - scores other (answer other + distance)
  have lead_question : lead question =
      scores question (answer question) - scores question candidate := by
    simp only [lead, distance_eq, add_sub_cancel]
  have close : ∀ other, |lead other - gap| ≤ 2 * delta := by
    intro other
    have apart := near other (answer other + distance)
    rw [clockRest_answer, clockRest_add, abs_sub_comm] at apart
    refine le_of_eq_of_le (congrArg _ ?_) apart
    simp only [lead, gap_eq]
    ring
  have seen_lead : ∀ other ∈ seen, margin ≤ lead other := fun other mem =>
    margin_seen other mem _ (by simpa using nonzero)
  have total : ∑ other, (lead other - gap) = 0 := by
    have at_answer := sum_clockRest (answer := answer) (scores := scores) 0
    have at_rival := sum_clockRest (answer := answer) (scores := scores) distance
    rw [← sub_eq_zero.mpr (at_answer.trans at_rival.symm), ← sum_sub_distrib]
    refine sum_congr rfl fun other _ => ?_
    rw [clockRest_add, clockRest_add, add_zero]
    simp only [lead, gap_eq]
    ring
  have delta_nonneg : 0 ≤ 2 * delta := (abs_nonneg _).trans (near question candidate)
  rw [← lead_question]
  have below := (abs_le.mp (close question)).1
  have count : (0 : ℝ) < seen.card := Nat.cast_pos.mpr nonempty.card_pos
  rcases min_choice (4 : ℝ) (2 * Fintype.card Question / seen.card) with four | ratio
  · obtain ⟨witness, mem⟩ := nonempty
    rw [seenConstant, four]
    linarith [seen_lead witness mem, (abs_le.mp (close witness)).2]
  · rw [seenConstant, ratio]
    have on_seen : (seen.card : ℝ) * (margin - gap) ≤ ∑ other ∈ seen, (lead other - gap) := by
      simpa using card_nsmul_le_sum seen _ (margin - gap) fun other mem =>
        sub_le_sub_right (seen_lead other mem) gap
    have on_unseen : (seenᶜ.card : ℝ) * -(2 * delta) ≤ ∑ other ∈ seenᶜ, (lead other - gap) := by
      simpa using card_nsmul_le_sum seenᶜ _ (-(2 * delta)) fun other _ =>
        (abs_le.mp (close other)).1
    have split := sum_add_sum_compl seen fun other => lead other - gap
    have sizes : (seen.card : ℝ) + seenᶜ.card = Fintype.card Question := by
      exact_mod_cast card_add_card_compl seen
    have bound : seen.card * (margin - gap - 2 * delta * (seenᶜ.card / seen.card)) ≤ 0 := by
      have cancel : seen.card * (2 * delta * (seenᶜ.card / seen.card)) =
          seenᶜ.card * (2 * delta) := by
        field_simp
      rw [mul_sub, cancel]
      linarith
    have gap_ge := nonpos_of_mul_nonpos_right bound count
    have constant : 2 * Fintype.card Question / seen.card * delta =
        2 * delta + 2 * delta * (seenᶜ.card / seen.card) := by
      rw [← sizes]
      field_simp
    rw [constant]
    linarith

/-- **From the seen questions to every question.** If the seen questions are right with the margin
`margin`, and the rest of a candidate is nowhere more than `2 delta` from that of the answer, with
`min (4, 2 N / |S|) · delta < margin`, then every question is right. -/
theorem right_of_seen_margin (nonempty : seen.Nonempty)
    (near : ∀ question candidate, |clockRest answer scores question candidate -
      clockRest answer scores question (answer question)| ≤ 2 * delta)
    (margin_seen : ∀ question ∈ seen, ∀ candidate, candidate ≠ answer question →
      margin ≤ scores question (answer question) - scores question candidate)
    (enough : seenConstant seen * delta < margin) (question : Question) :
    RightAt answer scores question := by
  intro candidate wrong
  linarith [margin_sub_le_lead nonempty near margin_seen question wrong]

/-- **A rest of at most `delta` with `4 delta < margin` is enough**, whatever the seen set, if one
question is seen. -/
theorem right_of_four_mul_lt (nonempty : seen.Nonempty)
    (small : ∀ question candidate, |clockRest answer scores question candidate| ≤ delta)
    (margin_seen : ∀ question ∈ seen, ∀ candidate, candidate ≠ answer question →
      margin ≤ scores question (answer question) - scores question candidate)
    (enough : 4 * delta < margin) (question : Question) : RightAt answer scores question :=
  right_of_seen_margin nonempty (abs_sub_le_two_mul small) margin_seen
    ((mul_le_mul_of_nonneg_right (min_le_left _ _)
      ((abs_nonneg _).trans (small question 0))).trans_lt enough) question

/-! The witnesses, on the pairs `(x, c)` modulo 97 with the answer `x + c` and the pair `(0, 0)`
seen: the clock that is 1 at the answer, and scores that are 0. -/

example : seenConstant {((0, 0) : ZMod 97 × ZMod 97)} = 4 :=
  seenConstant_eq_four (singleton_nonempty _) (by simp [ZMod.card])

example : seenConstant (univ : Finset (ZMod 97 × ZMod 97)) = 2 * 9409 / 9409 := by
  rw [seenConstant_eq_div (by rw [card_univ]; omega)]
  simp [ZMod.card]

example : ∀ question : ZMod 97 × ZMod 97, RightAt (fun pair => pair.1 + pair.2)
    (tiltedScores (fun pair => pair.1 + pair.2) 1 0) question :=
  right_of_four_mul_lt (seen := {(0, 0)}) (margin := 1) (delta := 0) (singleton_nonempty _)
    (fun question candidate => by rw [abs_clockRest_tiltedScores (by simp)]; simp)
    (fun question _ candidate wrong => by rw [lead_tiltedScores question wrong]; simp) (by simp)

example : ∀ question : ZMod 97 × ZMod 97, RightAt (fun pair => pair.1 + pair.2)
    (tiltedScores (fun pair => pair.1 + pair.2) 1 0) question :=
  right_of_seen_margin (seen := {(0, 0)}) (margin := 1) (delta := 0) (singleton_nonempty _)
    (abs_sub_le_two_mul fun question candidate => by
      rw [abs_clockRest_tiltedScores (by simp)]; simp)
    (fun question _ candidate wrong => by rw [lead_tiltedScores question wrong]; simp) (by simp)

example := margin_sub_le_lead (seen := {((0, 0) : ZMod 97 × ZMod 97)}) (margin := 1) (delta := 0)
  (scores := tiltedScores (fun pair => pair.1 + pair.2) 1 0) (singleton_nonempty _)
  (abs_sub_le_two_mul fun question candidate => by
    rw [abs_clockRest_tiltedScores (by simp)]; simp)
  (fun question _ candidate wrong => by rw [lead_tiltedScores question wrong]; simp) (3, 4)
  (candidate := 8) (by decide)

end Transformer.TwoBases
