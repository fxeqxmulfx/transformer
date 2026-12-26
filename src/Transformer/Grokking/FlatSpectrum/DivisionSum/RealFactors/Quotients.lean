module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Wave

/-!
# From the limits to the runs, for sets of questions with few kinds of pairs

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step` and `_step` (a mean loss); the
task `(a / b + c) mod 97`. The statements are not there.

The kind of a pair says its quotient `a / b` and the summands it is seen with. At a limit pairs of one
kind have one code, so a width of at least the number of the kinds and `31` is enough
(`realRunAnswers_of_kinds`). If a question is seen or not according to `a / b` and `c`, there are `97`
kinds, and the width is `128` (`realRunAnswers_of_quotients`). If every pair is a kind of its own, the
set of the questions is any and the width is `9343`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

variable {width : Type*} [Fintype width]

/-- **From the second-order limits to the answers of the runs.** -/
theorem realRunAnswers_of_second_order {Ω goal : Set Question} {count eps decay margin : ℝ}
    (count_pos : 0 < count) (eps_pos : 0 < eps) (decay_pos : 0 < decay) (margin_pos : 0 < margin)
    (answers : ∀ weights : RealPlace (ZMod 97) Pair width → ℝ,
      RealLimit (Prod.swap ⁻¹' Ω) waveTable (count * eps) decay (readoutOf weights) (codeOf weights) →
      RealCurved (Prod.swap ⁻¹' Ω) waveTable (count * eps) decay margin (readoutOf weights)
        (codeOf weights) → ∀ question ∈ goal, Answers (realOutput weights) question) :
    RealRunAnswers Ω goal count eps decay width := by
  intro beta1 beta2 beta1_nonneg beta1_lt beta2_nonneg beta2_lt warmup size size_lt
  obtain ⟨rateBound, rateBound_pos, converges⟩ := exists_rateBound_of_real_second_order count_pos
    eps_pos decay_pos margin_pos answers beta1_nonneg beta1_lt beta2_nonneg beta2_lt warmup size_lt
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [converges rate rate_pos rate_lt] with start run_converges start_le
  obtain ⟨limit, tends, correct⟩ := run_converges start_le
  rw [realWaveLoss_eq]
  exact ⟨limit, tends, correct, ((continuous_realOutput.tendsto limit).comp tends).eventually
    ((isOpen_setOf_answers_of_mem goal).mem_nhds correct)⟩

/-- **Any set of seen questions, for a width above the number of the kinds of pairs.** Let every pair
have a kind that says its quotient `a / b` and the summands it is seen with, and let the width be at
least the number of the kinds and `31`. If `85 · decay ≤ count · ε`, `decay ≤ 1 / 1000` and
`count · ε · decay ≤ 10⁻⁵`, then full-batch AdamW with a small rate converges from almost every
start of a box to two real matrices that answer every seen question.

Not promised: the hidden questions; a value of the bound on the rate; that a width this large is needed.
Some width above the `2` units that hold the table is: at `2` the statement is false for some sets
(`not_realRunAnswers_two_units`). The wave `ψ(a / b + c)` is given with the loss. -/
theorem realRunAnswers_of_kinds (Ω : Set Question) {kind : Type*} [Fintype kind]
    (kindOf : Pair → kind)
    (sameQuotient : ∀ first second, kindOf first = kindOf second →
      first.1 / (first.2 : ZMod 97) = second.1 / (second.2 : ZMod 97))
    (sameSeen : ∀ first second, kindOf first = kindOf second →
      ∀ summand, (first, summand) ∈ Ω ↔ (second, summand) ∈ Ω)
    {count eps decay : ℝ} (count_pos : 0 < count) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (ratio : 85 * decay ≤ count * eps) (decay_le : decay ≤ 1 / 1000)
    (strength_le : count * eps * decay ≤ 1 / 10 ^ 5)
    (wide : Fintype.card kind + 31 ≤ Fintype.card width) :
    RealRunAnswers Ω Ω count eps decay width := by
  refine realRunAnswers_of_second_order count_pos eps_pos decay_pos
    (margin := count * eps * decay / 100) (by positivity) fun weights limit curved question member =>
      ?_
  have small := rank_code_le kindOf (mul_pos count_pos eps_pos) decay_pos limit
    (fun first second same summand => sameSeen first second same summand)
      fun first second same summand => by
        simp only [waveTable, vecMulVec_apply, sameQuotient first second same]
  rw [realOutput_eq]
  exact answers_of_rank_code decay_pos ratio decay_le strength_le (by omega) limit curved member

/-- The questions whose quotient and summand are in a set of pairs. -/
def askedQuestions (asked : Set (ZMod 97 × ZMod 97)) : Set Question :=
  {question | (question.1.1 / (question.1.2 : ZMod 97), question.2) ∈ asked}

/-- **Real factors of width `128` come to answer every seen question, if a question is seen or not
according to `a / b` and `c`.** The set `asked` of the seen pairs `(a / b, c)` is any, and the
constants are those of `realRunAnswers_of_kinds`. -/
theorem realRunAnswers_of_quotients (asked : Set (ZMod 97 × ZMod 97)) {count eps decay : ℝ}
    (count_pos : 0 < count) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (ratio : 85 * decay ≤ count * eps) (decay_le : decay ≤ 1 / 1000)
    (strength_le : count * eps * decay ≤ 1 / 10 ^ 5) (wide : 128 ≤ Fintype.card width) :
    RealRunAnswers (askedQuestions asked) (askedQuestions asked) count eps decay width := by
  refine realRunAnswers_of_kinds (askedQuestions asked) (fun pair => pair.1 / (pair.2 : ZMod 97))
    (fun _ _ same => same) (fun first second same summand => ?_) count_pos eps_pos decay_pos ratio
      decay_le strength_le (by rwa [ZMod.card])
  simp only [askedQuestions, Set.mem_ofPred_eq]
  rw [same]

/-- Any set of questions at the width `9343 = 9312 + 31`, where every pair is a kind of its own. -/
example (Ω : Set Question) : RealRunAnswers Ω Ω 903264 (1 / 10 ^ 8) (1 / 10 ^ 4) (Fin 9343) :=
  realRunAnswers_of_kinds Ω (fun pair => pair) (fun _ _ same => by rw [same])
    (fun _ _ same _ => by rw [same]) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by rw [card_pair, Fintype.card_fin])

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
