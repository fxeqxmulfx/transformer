module

public import Mathlib.Data.Fintype.Lattice
public import Transformer.TwoBases.ConditionUnseen

/-!
# The constant from the seen questions to the unseen ones is the best

Source: `experiments/capri_milli_v3/README.md` for the split; the scores here are made up and are
not those of a trained model.

`right_of_seen_margin` asks for a margin of more than `min (4, 2 N / |S|)` times the largest rest
on the `|S|` seen questions of `N`. At exactly that margin some scores answer an unseen question
wrong, whatever the seen set (`exists_seen_margin_eq`). In these scores the rest lifts each seen
answer and sinks as many unseen ones, or all of them if they are fewer.
`le_mul_abs_sub_of_not_right` is the condition turned around: a model with the margin `m` on the
seen questions and a wrong answer somewhere has two rests at one question, the answer's and a
rival's, at least `2 m / min (4, 2 N / |S|)` apart.

The recorded runs see 451,632 of the 903,264 triples, half of them, so their constant is 4
(`exists_four_mul_margin`).
-/

@[expose] public section

namespace Transformer.TwoBases

open Finset

variable {Question Residue : Type*} [AddCommGroup Residue] [Fintype Question]
  {seen : Finset Question} {delta : ℝ}

/-- **What a wrong answer says of the rest.** In a model that answers the seen questions with the
margin `margin` and some question wrong, the rest of some candidate differs from that of the answer
of its question by at least `2 margin / min (4, 2 N / |S|)`. -/
theorem le_mul_abs_sub_of_not_right [Finite Residue] {answer : Question → Residue}
    {scores : Question → Residue → ℝ} {margin : ℝ} (nonempty : seen.Nonempty)
    (margin_seen : ∀ question ∈ seen, ∀ candidate, candidate ≠ answer question →
      margin ≤ scores question (answer question) - scores question candidate)
    {question : Question} (wrong : ¬ RightAt answer scores question) :
    ∃ other candidate, margin ≤ seenConstant seen / 2 *
      |clockRest answer scores other candidate - clockRest answer scores other (answer other)| := by
  have : Nonempty Question := ⟨question⟩
  obtain ⟨⟨other, candidate⟩, largest⟩ := Finite.exists_max fun place : Question × Residue =>
    |clockRest answer scores place.1 place.2 - clockRest answer scores place.1 (answer place.1)|
  refine ⟨other, candidate, not_lt.mp fun enough => wrong ?_⟩
  rw [div_mul_eq_mul_div, mul_div_assoc] at enough
  exact right_of_seen_margin nonempty
    (fun question candidate => (largest (question, candidate)).trans_eq (by ring)) margin_seen
    enough question

variable [Nontrivial Residue]

/-- **The constant `min (4, 2 N / |S|)` is the best**, for every seen set with a question in it and
one outside. There are scores with the rest at most `delta` everywhere, whose seen questions lead
every rival by exactly `min (4, 2 N / |S|) · delta`, that answer an unseen question wrong. -/
theorem exists_seen_margin_eq (answer : Question → Residue) (nonempty : seen.Nonempty)
    (unseen : ∃ question, question ∉ seen) (nonneg : 0 ≤ delta) :
    ∃ scores : Question → Residue → ℝ,
      (∀ question candidate, |clockRest answer scores question candidate| ≤ delta) ∧
      (∀ question ∈ seen, ∀ candidate, candidate ≠ answer question →
        scores question (answer question) - scores question candidate = seenConstant seen * delta) ∧
      ∃ question, question ∉ seen ∧ ¬ RightAt answer scores question := by
  classical
  obtain ⟨outside, outside_mem⟩ := unseen
  have : Nonempty Question := ⟨outside⟩
  obtain ⟨sunk, sunk_subset, sunk_card⟩ :=
    exists_subset_card_eq (min_le_right seen.card seenᶜ.card)
  have apart : ∀ question ∈ sunk, question ∉ seen := fun question mem =>
    mem_compl.mp (sunk_subset mem)
  have count : (0 : ℝ) < seen.card := Nat.cast_pos.mpr nonempty.card_pos
  set part : ℝ := sunk.card / seen.card with part_eq
  have part_nonneg : 0 ≤ part := by positivity
  have part_le : part ≤ 1 := (div_le_one count).mpr <| Nat.cast_le.mpr <|
    sunk_card.trans_le (min_le_left _ _)
  let tilt : Question → ℝ := fun question =>
    (if question ∈ sunk then delta else 0) - if question ∈ seen then part * delta else 0
  have balanced : ∑ question, tilt question = 0 := by
    simp only [tilt, sum_sub_distrib, sum_ite_mem, univ_inter, sum_const, nsmul_eq_mul, part_eq]
    field_simp
    ring
  have tilt_seen : ∀ question ∈ seen, tilt question = -(part * delta) := fun question mem => by
    have other : question ∉ sunk := fun sunk_mem => apart question sunk_mem mem
    simp [tilt, mem, other]
  have constant : seenConstant seen = 2 + 2 * part := by
    have sizes : (seen.card : ℝ) + seenᶜ.card = Fintype.card Question := by
      exact_mod_cast card_add_card_compl seen
    have ratio : 2 * (Fintype.card Question : ℝ) / seen.card =
        2 + 2 * (seenᶜ.card / seen.card) := by
      rw [← sizes]
      field_simp
    rw [seenConstant, ratio, part_eq, sunk_card, Nat.cast_min, ← min_div_div_right count.le,
      div_self count.ne', mul_min_of_nonneg _ _ zero_le_two, ← min_add_add_left]
    norm_num
  refine ⟨tiltedScores answer (2 * delta) tilt, fun question candidate => ?_,
    fun question mem candidate wrong => ?_, ?_⟩
  · rw [abs_clockRest_tiltedScores balanced]
    by_cases mem : question ∈ seen
    · rw [tilt_seen question mem, abs_neg, abs_of_nonneg (mul_nonneg part_nonneg nonneg)]
      exact mul_le_of_le_one_left nonneg part_le
    · simp only [tilt, mem, ite_false, sub_zero]
      split_ifs <;> simp [abs_of_nonneg nonneg, nonneg]
  · rw [lead_tiltedScores question wrong, tilt_seen question mem, constant]
    ring
  · have sunk_nonempty : sunk.Nonempty := card_pos.mp <| sunk_card ▸
      lt_min nonempty.card_pos (card_pos.mpr ⟨outside, mem_compl.mpr outside_mem⟩)
    obtain ⟨question, mem⟩ := sunk_nonempty
    refine ⟨question, apart question mem, ?_⟩
    rw [rightAt_tiltedScores]
    simp [tilt, mem, apart question mem]

/-- **For a seen half, or less, `4 delta` is not enough.** -/
theorem exists_four_mul_margin (answer : Question → Residue) (nonempty : seen.Nonempty)
    (half : 2 * seen.card ≤ Fintype.card Question) (nonneg : 0 ≤ delta) :
    ∃ scores : Question → Residue → ℝ,
      (∀ question candidate, |clockRest answer scores question candidate| ≤ delta) ∧
      (∀ question ∈ seen, ∀ candidate, candidate ≠ answer question →
        scores question (answer question) - scores question candidate = 4 * delta) ∧
      ∃ question, question ∉ seen ∧ ¬ RightAt answer scores question := by
  rw [← seenConstant_eq_four nonempty half]
  refine exists_seen_margin_eq answer nonempty (not_forall.mp fun all => ?_) nonneg
  have full : seen.card = Fintype.card Question := by rw [eq_univ_iff_forall.mpr all, card_univ]
  have := nonempty.card_pos
  omega

/-! The witnesses: one pair `(x, c)` modulo 97 seen of 9,409, with the answer `x + c`. -/

example := le_mul_abs_sub_of_not_right (seen := {((0, 0) : ZMod 97 × ZMod 97)}) (margin := 0)
  (answer := fun pair => pair.1 + pair.2) (scores := fun _ _ => 0) (question := (0, 1))
  (singleton_nonempty _) (fun _ _ _ _ => (sub_self _).ge)
  fun right => absurd (right 0 (by decide)) (lt_irrefl _)

example :=
  haveI : Fact (1 < 97) := ⟨by decide⟩
  exists_seen_margin_eq (seen := {((0, 0) : ZMod 97 × ZMod 97)})
  (fun pair => pair.1 + pair.2) (singleton_nonempty _) ⟨(0, 1), by decide⟩ zero_le_one

example :=
  haveI : Fact (1 < 97) := ⟨by decide⟩
  exists_four_mul_margin (seen := {((0, 0) : ZMod 97 × ZMod 97)})
  (fun pair => pair.1 + pair.2) (singleton_nonempty _) (by simp [ZMod.card]) zero_le_one

end Transformer.TwoBases
