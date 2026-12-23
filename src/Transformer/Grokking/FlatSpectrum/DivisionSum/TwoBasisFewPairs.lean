module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.HiddenRecoveryAnswers
public import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisDefs

/-!
# Two layers for `a / b + c`: the least number of seen pairs

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`), `experiments/capri_milli_v3/README.md`,
the task `(a / b + c) mod 97`, held-out pairs, and `review/flat_spectrum.md`, *Exact recovery of a
rank-one kernel*, Scope: "A rigid pattern is connected, so it has at least `2p − 1` cells".

The staged training of the two layers asks two things of the seen questions: `PairLearnable`, for
the division, and `QuotientCovered`, for the sum. How few pairs can satisfy both? The answer is
`192 = 191 + 1` of the `9312` pairs.

* **192 pairs are enough** (`fewPairs_learnable_and_covered`). `fewPairs` shows `(x, 1)` for all
  `97` numerators `x` and `(a, a)` for the `96` denominators `a`; the pair `(1, 1)` is in both
  families, so `97 + 96 - 1 = 192` pairs are seen and `9120` are hidden
  (`ncard_hiddenPairs_fewPairs`).
* **192 pairs are needed** (`le_ncard_seenPairs_of_learnable_of_covered`). `PairLearnable` speaks
  only of nonzero numerators, and a connected graph on `96` numerators and `96` denominators has
  at least `96 + 96 - 1 = 191` edges. `QuotientCovered` asks for the quotient `0` as well, and
  `0 / b` is the only way to write it. That pair has numerator `0`, so it is not among the `191`.

So `192` is the least number for both conditions together
(`isLeast_ncard_seenPairs_of_learnable_and_covered`), and fewer pairs break one of them
(`not_learnable_or_not_covered_of_ncard_seenPairs_lt`). `QuotientCovered` alone needs one pair for
each quotient, `97` pairs, and the pairs `(x, 1)` attain that (`isLeast_ncard_seenPairs_covered`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

local instance fact97TwoBasisFewPairs : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The pairs `(x, 1)` and `(a, a)` are pair-learnable: every nonzero numerator meets the
denominator `1`, the numerator `a` meets the denominator `a`, and `a ↦ a` is the permutation. -/
theorem pairLearnable_fewPairs : PairLearnable fewPairs := by
  refine ⟨connected_of_rigid (G := ℂ) fun row column vanishes numerator denominator => ?_, 1,
    fun _ => ⟨0, .inr rfl⟩⟩
  have first := vanishes (numerator, 1) ⟨0, .inl rfl⟩
  have second := vanishes (denominator, 1) ⟨0, .inl rfl⟩
  have third := vanishes (denominator, denominator) ⟨0, .inr rfl⟩
  linear_combination first - second + third

/-- The pairs `(x, 1)` show every quotient `x` with every summand. -/
theorem quotientCovered_fewPairs : QuotientCovered fewPairs := fun _ _ => ⟨1, .inl rfl⟩

variable {Ω : Set Question}

/-- **Covered quotients need at least `97` pairs**: each of the `97` quotients is the quotient of
some seen pair. -/
theorem le_ncard_seenPairs_of_covered (covered : QuotientCovered Ω) :
    97 ≤ (seenPairs Ω).ncard := by
  have every : (fun pair : Pair => pair.1 / (pair.2 : ZMod 97)) '' seenPairs Ω = Set.univ := by
    refine Set.eq_univ_of_forall fun quotient => ?_
    obtain ⟨denominator, seen⟩ := covered quotient 0
    exact ⟨(quotient * denominator, denominator), ⟨0, seen⟩,
      mul_div_cancel_right₀ quotient denominator.ne_zero⟩
  have quotients := Set.ncard_image_le (s := seenPairs Ω)
    (f := fun pair : Pair => pair.1 / (pair.2 : ZMod 97)) (Set.toFinite _)
  rwa [every, Set.ncard_univ, Nat.card_zmod] at quotients

example := le_ncard_seenPairs_of_covered quotientCovered_fewPairs

/-- The number `97` is the least one for `QuotientCovered` alone: the pairs `(x, 1)` attain it. -/
theorem isLeast_ncard_seenPairs_covered :
    IsLeast {count | ∃ Ω, QuotientCovered Ω ∧ (seenPairs Ω).ncard = count} 97 := by
  refine ⟨⟨{question | question.1.2 = 1}, fun _ _ => ⟨1, rfl⟩, ?_⟩, ?_⟩
  · have line : seenPairs {question | question.1.2 = 1} =
        Set.range fun numerator : ZMod 97 => ((numerator, 1) : Pair) := by
      ext ⟨numerator, denominator⟩
      exact ⟨fun ⟨_, one⟩ => ⟨numerator, Prod.ext rfl one.symm⟩,
        fun ⟨_, same⟩ => ⟨0, (congrArg Prod.snd same).symm⟩⟩
    rw [line, Set.ncard_range_of_injective (Prod.mk_left_injective 1), Nat.card_zmod]
  · rintro count ⟨Ω, covered, rfl⟩
    exact le_ncard_seenPairs_of_covered covered

/-- Pair-learnability speaks only of nonzero numerators: the questions with numerator `0` can be
dropped. -/
lemma PairLearnable.of_numerator_ne_zero (seen : PairLearnable Ω) :
    PairLearnable {question ∈ Ω | question.1.1 ≠ 0} := by
  have same (cell : (ZMod 97)ˣ × (ZMod 97)ˣ) :
      (∃ summand, ((((cell.1 : ZMod 97), cell.2), summand) : Question) ∈
        {question ∈ Ω | question.1.1 ≠ 0}) ↔
      ∃ summand, ((((cell.1 : ZMod 97), cell.2), summand) : Question) ∈ Ω :=
    exists_congr fun _ => and_iff_left cell.1.ne_zero
  obtain ⟨connected, matching, shown⟩ := seen
  exact ⟨by simpa only [same] using connected, matching,
    fun numerator => (same (numerator, matching numerator)).mpr (shown numerator)⟩

example := pairLearnable_fewPairs.of_numerator_ne_zero

/-- **Both conditions together need at least `192` pairs**: `191` pairs with a nonzero numerator,
the edges of a connected graph on `96 + 96` vertices, and one more pair for the quotient `0`, whose
numerator is `0`. -/
theorem le_ncard_seenPairs_of_learnable_of_covered (seen : PairLearnable Ω)
    (covered : QuotientCovered Ω) : 192 ≤ (seenPairs Ω).ncard := by
  obtain ⟨denominator, zero⟩ := covered 0 0
  rw [zero_mul] at zero
  have extra : ((0, denominator) : Pair) ∉ seenPairs {question ∈ Ω | question.1.1 ≠ 0} :=
    fun ⟨_, _, nonzero⟩ => nonzero rfl
  have inside : insert ((0, denominator) : Pair)
      (seenPairs {question ∈ Ω | question.1.1 ≠ 0}) ⊆ seenPairs Ω :=
    Set.insert_subset ⟨0, zero⟩ fun _ ⟨summand, shown, _⟩ => ⟨summand, shown⟩
  have total := Set.ncard_le_ncard inside
  rw [Set.ncard_insert_of_notMem extra] at total
  exact (Nat.succ_le_succ (le_ncard_seenPairs seen.of_numerator_ne_zero)).trans total

example := le_ncard_seenPairs_of_learnable_of_covered pairLearnable_fewPairs
  quotientCovered_fewPairs

/-- `fewPairs` shows exactly `192 = 97 + 95` pairs: `(x, 1)` for every `x`, and `(a, a)` for every
`a` other than `0` and `1`. -/
theorem ncard_seenPairs_fewPairs : (seenPairs fewPairs).ncard = 192 := by
  refine le_antisymm ?_
    (le_ncard_seenPairs_of_learnable_of_covered pairLearnable_fewPairs quotientCovered_fewPairs)
  have cover : seenPairs fewPairs ⊆
      Set.range (fun numerator : ZMod 97 => ((numerator, 1) : Pair)) ∪
        (fun denominator : (ZMod 97)ˣ => (((denominator : ZMod 97), denominator) : Pair)) ''
          {1}ᶜ := by
    rintro ⟨numerator, denominator⟩ ⟨_, one | same⟩
    · exact .inl ⟨numerator, Prod.ext rfl one.symm⟩
    · by_cases principal : denominator = 1
      · exact .inl ⟨numerator, Prod.ext rfl principal.symm⟩
      · exact .inr ⟨denominator, principal, Prod.ext same.symm rfl⟩
  have line : (Set.range fun numerator : ZMod 97 => ((numerator, 1) : Pair)).ncard ≤ 97 := by
    rw [Set.ncard_range_of_injective (Prod.mk_left_injective 1), Nat.card_zmod]
  have diagonal : ((fun denominator : (ZMod 97)ˣ =>
      (((denominator : ZMod 97), denominator) : Pair)) '' {1}ᶜ).ncard ≤ 95 := by
    refine (Set.ncard_image_le (Set.toFinite _)).trans ?_
    rw [Set.ncard_compl, Nat.card_eq_fintype_card, ZMod.card_units, Set.ncard_singleton]
  exact (Set.ncard_le_ncard cover).trans ((Set.ncard_union_le _ _).trans (add_le_add line diagonal))

/-- The other `9312 - 192 = 9120` pairs are never seen. -/
theorem ncard_hiddenPairs_fewPairs : (seenPairs fewPairs)ᶜ.ncard = 9120 := by
  rw [Set.ncard_compl, Nat.card_eq_fintype_card, card_pair, ncard_seenPairs_fewPairs]

/-- **T6, example.** The `192` pairs `(x, 1)` and `(a, a)`, each with every summand, satisfy both
conditions of the staged training, so `9120` pairs are never seen. -/
theorem fewPairs_learnable_and_covered : PairLearnable fewPairs ∧ QuotientCovered fewPairs ∧
    {pair : Pair | ∃ summand, (pair, summand) ∈ fewPairs}.ncard = 192 :=
  ⟨pairLearnable_fewPairs, quotientCovered_fewPairs, ncard_seenPairs_fewPairs⟩

/-- **The least number of pairs for both conditions together is `192`.** -/
theorem isLeast_ncard_seenPairs_of_learnable_and_covered :
    IsLeast {count | ∃ Ω, PairLearnable Ω ∧ QuotientCovered Ω ∧ (seenPairs Ω).ncard = count}
      192 := by
  refine ⟨⟨fewPairs, fewPairs_learnable_and_covered⟩, ?_⟩
  rintro count ⟨Ω, seen, covered, rfl⟩
  exact le_ncard_seenPairs_of_learnable_of_covered seen covered

/-- **With fewer than `192` pairs one of the two conditions fails**: the questions are not
pair-learnable, or some quotient is not seen with some summand. -/
theorem not_learnable_or_not_covered_of_ncard_seenPairs_lt (fewer : (seenPairs Ω).ncard < 192) :
    ¬ PairLearnable Ω ∨ ¬ QuotientCovered Ω :=
  not_and_or.mp fun ⟨seen, covered⟩ =>
    fewer.not_ge (le_ncard_seenPairs_of_learnable_of_covered seen covered)

/-- The `191` pairs of `starQuestions` are pair-learnable, so they miss a quotient. -/
example : ¬ QuotientCovered starQuestions :=
  (not_learnable_or_not_covered_of_ncard_seenPairs_lt
    (ncard_seenPairs_star.trans_lt (by norm_num))).resolve_left (not_not.mpr pairLearnable_star)

/-- Some questions on `97` pairs cover every quotient, so they are not pair-learnable. -/
example : ∃ Ω, QuotientCovered Ω ∧ ¬ PairLearnable Ω := by
  obtain ⟨Ω, covered, count⟩ := isLeast_ncard_seenPairs_covered.1
  exact ⟨Ω, covered, (not_learnable_or_not_covered_of_ncard_seenPairs_lt
    (count.trans_lt (by norm_num))).resolve_right (not_not.mpr covered)⟩

end Transformer.Grokking.FlatSpectrum.DivisionSum
