module

public import Transformer.CapriMilli.Renaming.Start

/-!
# Capri-Milli v3: the expected score before the first update

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, for the start;
`experiments/capri_milli_convergence/task.md`: "The score stays near 2/97, which is what `q = c` for
`a = 0` and a guess elsewhere gives". The theorems are not in the source.

The answer of a triple is one of its own numbers for at most `3 / 97` of the triples
(`card_answer_in_window_le`). For the others the chance of a right answer before training is at most
`1 / 94` (`Start`). So a random start answers a random triple right with a chance of at most
`3 / 97 + 1 / 94`, about `4.2%` (`programStart_share_le`). The bound counts all triples of the first
kind as right.

This is about the start alone. The score of the standstill, after thousands of updates, is near the
same size, but nothing here bounds it: the training knows the names of the tokens from the task.
-/

@[expose] public section

open MeasureTheory Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Grokking.FlatSpectrum.DivisionSum (Question answer card_pair card_question fact97)
open Grokking.Protocol.AdamConvergence (isProbabilityMeasure_initialLaw undecayedStart)
open Landscape.Neural (analyticAt_silu)
open Wide (programVariance)

variable {shape : Shape} {activation : ℝ → ℝ}

/-- As many items are chosen at most as there are images, if the image tells the chosen ones
apart. -/
theorem card_filter_le_of_injective {item image : Type*} [Fintype item] [Fintype image]
    {chosen : item → Prop} [DecidablePred chosen] (read : item → image)
    (injective : ∀ one other, chosen one → chosen other → read one = read other → one = other) :
    (Finset.univ.filter chosen).card ≤ Fintype.card image :=
  (Finset.card_le_card_of_injOn read (fun _ _ => Finset.mem_coe.2 (Finset.mem_univ _))
    fun one first other second => injective one other (Finset.mem_filter.1 first).2
      (Finset.mem_filter.1 second).2).trans_eq Finset.card_univ

attribute [local instance] fact97 in
/-- **For at most `3 / 97` of the triples, `27936` of `903264`, the answer is one of their own
numbers**: it is `c` only for `a = 0`, and for each pair `(a, b)` it is `a` for one `c` and `b` for
one `c`. -/
theorem card_answer_in_window_le : (Finset.univ.filter AnswerInWindow).card ≤ 27936 := by
  have summand : (Finset.univ.filter fun question : Question =>
      answer question = question.2).card ≤ 9312 := by
    refine (card_filter_le_of_injective (fun question : Question => (question.1.2, question.2))
      fun one other first second same => ?_).trans_eq ?_
    · have zero (question : Question) (right : answer question = question.2) :
          question.1.1 = 0 :=
        (div_eq_zero_iff.1 (add_eq_right.1 right)).resolve_right question.1.2.ne_zero
      exact Prod.ext (Prod.ext ((zero one first).trans (zero other second).symm)
        (congrArg (fun place : (ZMod 97)ˣ × ZMod 97 => place.1) same))
          (congrArg (fun place : (ZMod 97)ˣ × ZMod 97 => place.2) same)
    · rw [Fintype.card_prod, TwoBases.card_units97, ZMod.card]
  have fixed (read : Grokking.FlatSpectrum.DivisionSum.Pair → ZMod 97) :
      (Finset.univ.filter fun question : Question =>
        answer question = read question.1).card ≤ 9312 :=
    (card_filter_le_of_injective (fun question : Question => question.1)
      fun one other first second same => Prod.ext same (by
        have both := first.trans ((congrArg read same).trans second.symm)
        rw [answer, answer, same] at both
        exact add_left_cancel both)).trans_eq card_pair
  have parts : Finset.univ.filter AnswerInWindow =
      (Finset.univ.filter fun question : Question => answer question = question.2) ∪
        ((Finset.univ.filter fun question : Question => answer question = question.1.1) ∪
          Finset.univ.filter fun question : Question =>
            answer question = (question.1.2 : ZMod 97)) := by
    rw [← Finset.filter_or, ← Finset.filter_or]
    rfl
  rw [parts]
  refine (Finset.card_union_le _ _).trans ((Nat.add_le_add summand ((Finset.card_union_le _ _).trans
    (Nat.add_le_add (fixed Prod.fst) (fixed fun pair => pair.2)))).trans (by norm_num))

/-- **Before the first update the expected share of right answers is at most `3 / 97 + 1 / 94`**:
the chance that a random start answers a triple right that is drawn evenly from all `903264`. -/
theorem programStart_share_le (smooth : ∀ value, AnalyticAt ℝ activation value) :
    evenChance (programStart (divisionShape shape)) (fun question weights =>
      RightOn activation weights (questionLesson answer question)) ≤ 3 / 97 + 1 / 94 := by
  have law : IsProbabilityMeasure (programStart (divisionShape shape)) :=
    isProbabilityMeasure_initialLaw decays (programVariance _) (undecayedStart _)
  have each (question : Question) : programStart (divisionShape shape)
      {weights | RightOn activation weights (questionLesson answer question)} ≤
        (if AnswerInWindow question then 1 else 0) + 1 / 94 := by
    split_ifs with inside
    · exact prob_le_one.trans le_self_add
    · exact (programStart_question_le smooth inside).trans_eq (zero_add _).symm
  have count : ((903264 : ℕ) : ENNReal) = 97 * 9312 := by norm_num
  have third : (3 / 97 : ENNReal) * (97 * 9312) = (27936 : ℕ) := by
    rw [← mul_assoc, ENNReal.div_mul_cancel (by norm_num) (by norm_num)]
    norm_num
  unfold evenChance
  rw [card_question]
  refine ENNReal.div_le_of_le_mul ((Finset.sum_le_sum fun question _ => each question).trans ?_)
  rw [Finset.sum_add_distrib, Finset.sum_boole, Finset.sum_const, Finset.card_univ, card_question,
    nsmul_eq_mul, add_mul, count, third, mul_comm (97 * 9312 : ENNReal)]
  exact add_le_add_left (Nat.cast_le.2 card_answer_in_window_le) _

/-! The witnesses: the numbers below `10` that are below `3`, told apart by their rest modulo `3`,
and SiLU at the recorded shape. -/

example : (Finset.univ.filter fun number : Fin 10 => number.val < 3).card ≤ Fintype.card (Fin 3) :=
  card_filter_le_of_injective (fun number => Fin.ofNat 3 number.val) (by decide)

example := programStart_share_le (shape := trainedShape) analyticAt_silu

end Transformer.CapriMilli.Renaming
