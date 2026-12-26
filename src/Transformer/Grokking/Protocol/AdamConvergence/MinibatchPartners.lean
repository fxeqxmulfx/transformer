module

public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Transformer.Grokking.FlatSpectrum.DivisionSum.Defs

/-!
# Every question on `a / b + c` has two partners in a large training set

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `shuffled_triples` and `train_division`: the
training half has `451632` of the `903264` triples. `MinibatchThreeStates` needs, for a question,
two seen questions whose answers `r₁ ≠ r₂` differ from its answer, such that none of the three
questions has `r₁` or `r₂` among its tokens `a`, `b`, `c`.

Every set of at least `103015` questions has them for every question (`exists_partners`), so every
half of the triples does, whichever it is. The count: `9312` questions have a given answer
(`card_answer_le`), and at most `291` of them have a given residue among their tokens
(`card_answer_reads_le`), because the answer, the residue and one more token fix the question. If at
most five answers had more than `582` seen questions, there would be at most
`5 · 9312 + 97 · 582 = 103014` seen questions. So six answers do, and two of them are neither a
token nor the answer of the given question. Each of these has more than `2 · 291` seen questions, so
one that reads neither.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

/-- The residue is one of the tokens `a`, `b`, `c` of the question. -/
def Reads (question : Question) (residue : ZMod 97) : Prop :=
  question.1.1 = residue ∨ (question.1.2 : ZMod 97) = residue ∨ question.2 = residue

instance (question : Question) (residue : ZMod 97) : Decidable (Reads question residue) := by
  unfold Reads
  infer_instance

/-- At most `9312` questions have a given answer: the pair fixes the summand. -/
lemma card_answer_le (seen : Finset Question) (result : ZMod 97) :
    (seen.filter fun question => answer question = result).card ≤ 9312 := by
  refine (Finset.card_le_card_of_injOn (t := Finset.univ) Prod.fst
    (fun _ _ => Finset.mem_coe.2 (Finset.mem_univ _)) ?_).trans_eq
      (Finset.card_univ.trans card_pair)
  intro first first_member second second_member same
  have first_answer := (Finset.mem_filter.1 first_member).2
  have second_answer := (Finset.mem_filter.1 second_member).2
  refine Prod.ext same ?_
  rw [answer, same] at first_answer
  rw [answer] at second_answer
  exact add_left_cancel (first_answer.trans second_answer.symm)

/-- A property that, with the answer, leaves one free residue holds for at most `97` questions. -/
lemma card_le_of_free (seen : Finset Question) {condition : Question → Prop}
    [DecidablePred condition]
    (free : Question → ZMod 97) (fixed : ∀ first second, condition first → condition second →
      free first = free second → first = second) :
    (seen.filter condition).card ≤ 97 := by
  refine (Finset.card_le_card_of_injOn (t := Finset.univ) free
    (fun _ _ => Finset.mem_coe.2 (Finset.mem_univ _)) ?_).trans_eq
      (Finset.card_univ.trans (ZMod.card 97))
  intro first first_member second second_member
  rw [Finset.mem_coe, Finset.mem_filter] at first_member second_member
  exact fixed first second first_member.2 second_member.2

/-- At most `291` questions with a given answer have a given residue among their tokens. -/
lemma card_answer_reads_le (seen : Finset Question) (result residue : ZMod 97) :
    (seen.filter fun question => answer question = result ∧ Reads question residue).card ≤
      291 := by
  have numerators := card_le_of_free seen (condition := fun question => answer question = result ∧
    question.1.1 = residue) (fun question => question.1.2) fun first second one two same => by
      have denominators : first.1.2 = second.1.2 := Units.ext same
      have pairs : first.1 = second.1 := Prod.ext (one.2.trans two.2.symm) denominators
      have answers := one.1.trans two.1.symm
      rw [answer, answer, pairs] at answers
      exact Prod.ext pairs (add_left_cancel answers)
  have denominators := card_le_of_free seen (condition := fun question => answer question = result ∧
    (question.1.2 : ZMod 97) = residue) (fun question => question.1.1)
      fun first second one two same => by
      have pairs : first.1 = second.1 := Prod.ext same (Units.ext (one.2.trans two.2.symm))
      have answers := one.1.trans two.1.symm
      rw [answer, answer, pairs] at answers
      exact Prod.ext pairs (add_left_cancel answers)
  have summands := card_le_of_free seen (condition := fun question => answer question = result ∧
    question.2 = residue) (fun question => question.1.2) fun first second one two same => by
      have denominators : first.1.2 = second.1.2 := Units.ext same
      have last : first.2 = second.2 := one.2.trans two.2.symm
      have answers := one.1.trans two.1.symm
      rw [answer, answer, last, denominators] at answers
      have numerators := (div_left_inj₀ second.1.2.ne_zero).1 (add_right_cancel answers)
      exact Prod.ext (Prod.ext numerators denominators) last
  have cover : (seen.filter fun question => answer question = result ∧ Reads question residue) ⊆
      (seen.filter fun question => answer question = result ∧ question.1.1 = residue) ∪
        ((seen.filter fun question => answer question = result ∧
          (question.1.2 : ZMod 97) = residue) ∪ seen.filter fun question =>
            answer question = result ∧ question.2 = residue) := fun question member => by
    rw [Finset.mem_filter] at member
    obtain ⟨inside, result_eq, reads⟩ := member
    simp only [Finset.mem_union, Finset.mem_filter, inside, true_and, result_eq]
    exact reads
  have outer := (Finset.card_le_card cover).trans (Finset.card_union_le _ _)
  have inner := Finset.card_union_le (seen.filter fun question => answer question = result ∧
    (question.1.2 : ZMod 97) = residue) (seen.filter fun question =>
      answer question = result ∧ question.2 = residue)
  omega

/-- An answer with more than `582` seen questions has one that reads neither of two residues. -/
lemma exists_not_reads {seen : Finset Question} {result : ZMod 97}
    (many : 582 < (seen.filter fun question => answer question = result).card)
    (one two : ZMod 97) :
    ∃ question ∈ seen, answer question = result ∧ ¬Reads question one ∧ ¬Reads question two := by
  by_contra none
  push Not at none
  have cover : (seen.filter fun question => answer question = result) ⊆
      (seen.filter fun question => answer question = result ∧ Reads question one) ∪
        seen.filter fun question => answer question = result ∧ Reads question two :=
    fun question member => by
      rw [Finset.mem_filter] at member
      obtain ⟨inside, result_eq⟩ := member
      simp only [Finset.mem_union, Finset.mem_filter, inside, true_and, result_eq]
      exact or_iff_not_imp_left.2 (none question inside result_eq)
  have both := (Finset.card_le_card cover).trans (Finset.card_union_le _ _)
  have first_le := card_answer_reads_le seen result one
  have second_le := card_answer_reads_le seen result two
  omega

/-- **Every question has two partners in every set of at least `103015` questions**: seen questions
with answers `r₁ ≠ r₂`, both different from its answer, such that none of the three questions reads
`r₁` or `r₂`. -/
theorem exists_partners {seen : Finset Question} (many : 103015 ≤ seen.card) (question : Question) :
    ∃ first ∈ seen, ∃ second ∈ seen, answer first ≠ answer second ∧
      answer first ≠ answer question ∧ answer second ≠ answer question ∧
      ∀ sample, ¬Reads (![first, second, question] sample) (answer first) ∧
        ¬Reads (![first, second, question] sample) (answer second) := by
  let fiber := fun result => seen.filter fun question => answer question = result
  let rich := Finset.univ.filter fun result => 582 < (fiber result).card
  let excluded : Finset (ZMod 97) :=
    {question.1.1, (question.1.2 : ZMod 97), question.2, answer question}
  have total : seen.card = ∑ result, (fiber result).card :=
    Finset.card_eq_sum_card_fiberwise fun _ _ => Finset.mem_coe.2 (Finset.mem_univ _)
  have rich_many : 5 < rich.card := by
    by_contra few
    push Not at few
    have bound : ∑ result, (fiber result).card ≤ ∑ result : ZMod 97,
        ((if 582 < (fiber result).card then 9312 else 0) + 582) := by
      refine Finset.sum_le_sum fun result _ => ?_
      split_ifs with large
      · exact (card_answer_le seen result).trans (Nat.le_add_right _ _)
      · omega
    rw [Finset.sum_add_distrib, ← Finset.sum_filter, Finset.sum_const, Finset.sum_const,
      Finset.card_univ, ZMod.card, smul_eq_mul, smul_eq_mul] at bound
    change _ ≤ rich.card * 9312 + 97 * 582 at bound
    omega
  have left : 1 < (rich \ excluded).card := by
    have removed : excluded.card ≤ 4 := Finset.card_le_four
    have split := Finset.le_card_sdiff excluded rich
    omega
  obtain ⟨one, one_member, two, two_member, different⟩ := Finset.one_lt_card.1 left
  have one_rich := Finset.mem_sdiff.1 one_member
  have two_rich := Finset.mem_sdiff.1 two_member
  simp only [excluded, Finset.mem_insert, Finset.mem_singleton, not_or] at one_rich two_rich
  obtain ⟨first, first_seen, first_answer, first_one, first_two⟩ :=
    exists_not_reads (Finset.mem_filter.1 one_rich.1).2 one two
  obtain ⟨second, second_seen, second_answer, second_one, second_two⟩ :=
    exists_not_reads (Finset.mem_filter.1 two_rich.1).2 one two
  refine ⟨first, first_seen, second, second_seen, ?_⟩
  rw [first_answer, second_answer]
  refine ⟨different, one_rich.2.2.2.2, two_rich.2.2.2.2, fun sample => ?_⟩
  fin_cases sample
  · exact ⟨first_one, first_two⟩
  · exact ⟨second_one, second_two⟩
  · exact ⟨fun reads => reads.elim (fun same => one_rich.2.1 same.symm) fun reads => reads.elim
      (fun same => one_rich.2.2.1 same.symm) fun same => one_rich.2.2.2.1 same.symm,
      fun reads => reads.elim (fun same => two_rich.2.1 same.symm) fun reads => reads.elim
      (fun same => two_rich.2.2.1 same.symm) fun same => two_rich.2.2.2.1 same.symm⟩

/-! The witness: all `903264` questions. -/

example (question : Question) := exists_partners (seen := Finset.univ)
  (by rw [Finset.card_univ, card_question]; norm_num) question

example := card_le_of_free Finset.univ (condition := fun question => question.1 = (0, 1))
  Prod.snd fun _ _ one two same => Prod.ext (one.trans two.symm) same

end Transformer.Grokking.Protocol.AdamConvergence
