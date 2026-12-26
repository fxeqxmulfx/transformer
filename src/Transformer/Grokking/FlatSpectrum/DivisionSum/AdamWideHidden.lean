module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamWideSeen
public import Transformer.Grokking.FlatSpectrum.Training.NuclearMin
public import Transformer.Grokking.FlatSpectrum.Training.Scope.MarginContinuity

/-!
# In a wide model AdamW answers what weight decay answers, whatever `decay / ε` is

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step` and `_step`; the task
`(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`; `review/flat_spectrum.md`, Theorem G
and items WD7, WD10 and WD18. The statements are not there.

`AdamWideSeen` is about the questions trained on. Here are the others. The strength of the nuclear
norm that AdamW on a mean over `count` questions leaves is `count · ε · decay`.

* If every least fit with weight decay of this strength answers all questions, then from some width
  on AdamW does, for almost every start and every small rate (`exists_widthBound_meanRunAnswers`).
  The reason is that a second-order limit is as near to a minimum as one likes when the width grows
  (`fitLoss_add_nuclearNorm_le_of_wide`), and that near-minima answer what the minima do
  (`exists_near_min_answers`).
* So for a learnable set only `count · ε · decay` has to be small. The second condition of
  `Learnable.exists_adamW_answers_mean`, `decay < threshold · (count · ε)`, is not needed at large
  widths (`Learnable.exists_widthBound_meanRunAnswers`).
* For the `893952` questions whose answer is not `0` the strength may be anything up to `900`
  (`AdamWideZero`), which holds for all recorded constants.

What this leaves open.

* The width comes from a compactness argument and is not computed. It is above `9409` complex
  numbers; the programs have `128` real ones. At `128` complex ones only the seen questions
  are settled, for the decays `0.01` and `10⁻⁴` (`AdamRecorded`).
* The half splits of the runs. Almost all of them are learnable (`card_not_learnable_le`), but their
  threshold for the strength is not computed: the bound `10⁻¹²` that holds for all learnable sets
  (`answers_of_learnable`) is below the strengths of the runs, `4.5 · 10⁻⁷` and more.
* The wave `ψ(a / b + c)` is the target of the loss (`AdamWideRun`). That is why an answer that was
  never seen can come out at all: in a trained table of free logits the row of an unseen question is
  zero (`Training.IsDecayedMin.row_eq_zero_of_classProbe`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Filter Topology
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

universe u

/-- **Near-minima answer what the minima answer**, at a fixed strength: if every minimum of
`½ ‖X - K‖²_Ω + strength ‖X‖_S1` answers all questions, so does every `X` that is within a factor
`1 + near` of all competitors in the nuclear norm. `near` depends on `Ω` and the strength; it exists
by compactness and is not computed. -/
theorem exists_near_min_answers {Ω : Set Question} {strength : ℝ} (strength_pos : 0 < strength)
    (minima : ∀ X, IsNuclearMin (fitLoss Ω answerKernel) strength X →
      ∀ question, Answers X question) :
    ∃ near > 0, ∀ X, (∀ other, fitLoss Ω answerKernel X + strength * nuclearNorm X ≤
        fitLoss Ω answerKernel other + strength * (1 + near) * nuclearNorm other) →
      ∀ question, Answers X question := by
  by_contra! fails
  choose X near failed using fun index : ℕ => fails (1 / ((index : ℝ) + 1)) (by positivity)
  have vanish : Tendsto (fun index : ℕ => 1 / ((index : ℝ) + 1)) atTop (𝓝 0) :=
    tendsto_one_div_add_atTop_nhds_zero_nat
  have table_nonneg := nuclearNorm_nonneg answerKernel
  have bounded (index : ℕ) : nuclearNorm (X index) ≤ 2 * nuclearNorm answerKernel := by
    have against := near index answerKernel
    rw [fitLoss_eq_zero_iff.2 fun _ _ => rfl, zero_add] at against
    have share_le : 1 / ((index : ℝ) + 1) ≤ 1 := by
      have : (0 : ℝ) ≤ index := Nat.cast_nonneg index
      exact div_le_one_of_le₀ (by linarith) (by linarith)
    refine le_of_mul_le_mul_left ?_ strength_pos
    have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (by linarith :
      1 + 1 / ((index : ℝ) + 1) ≤ 2) strength_pos.le) table_nonneg
    linarith [fitLoss_nonneg Ω answerKernel (X index)]
  have : FirstCountableTopology (Matrix Pair (ZMod 97) ℂ) :=
    inferInstanceAs (FirstCountableTopology (Pair → ZMod 97 → ℂ))
  obtain ⟨limit, -, subsequence, increasing, tends⟩ :=
    (isCompact_setOf_norm_apply_le (2 * nuclearNorm answerKernel)).tendsto_subseq (x := X)
      fun index pair summand => (norm_apply_le_nuclearNorm _ pair summand).trans (bounded index)
  have least : IsNuclearMin (fitLoss Ω answerKernel) strength limit := fun other => by
    have left := (((continuous_fitLoss Ω answerKernel).add
      (Scope.continuous_nuclearNorm.const_mul strength)).tendsto limit).comp tends
    have right : Tendsto (fun index => fitLoss Ω answerKernel other + strength *
        (1 + 1 / ((subsequence index : ℝ) + 1)) * nuclearNorm other) atTop
        (𝓝 (fitLoss Ω answerKernel other + strength * (1 + 0) * nuclearNorm other)) :=
      ((((vanish.comp increasing.tendsto_atTop).const_add 1).const_mul strength).mul_const
        _).const_add _
    rw [add_zero, mul_one] at right
    exact le_of_tendsto_of_tendsto' left right fun index => near (subsequence index) other
  obtain ⟨index, answers⟩ := (tends.eventually
    (isOpen_setOf_answers.mem_nhds (minima limit least))).exists
  obtain ⟨question, wrong⟩ := failed (subsequence index)
  exact wrong (answers question)

/-- **What the least fits with weight decay answer, wide AdamW answers.** Let every factorization of
least weight-decayed squared loss on `Ω`, at the weight decay `count · ε · decay`, answer all
questions. Then there is a `widthBound` such that at every width from it on full-batch AdamW on the
mean loss ends, for almost every start and every small rate, at factors that answer all `903264`
questions (`MeanRunAnswers`), and nothing is asked of `decay / ε`.

Not promised: a value of `widthBound`, which depends on `Ω` and all three constants, or of the bound
on the rate; anything at a smaller width; a model or a loss other than those of `MeanRunAnswers`. -/
theorem exists_widthBound_meanRunAnswers {Ω : Set Question} {count eps decay : ℝ}
    (count_pos : 0 < count) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (minima : ∀ (U : Matrix Pair (ZMod 97) ℂ) (V : Matrix (ZMod 97) (ZMod 97) ℂ),
      IsDecayedMin (fitLoss Ω answerKernel) (count * eps * decay) U V →
        ∀ question, Answers (U * Vᴴ) question) :
    ∃ widthBound : ℕ, ∀ (k : Type u) [Fintype k], widthBound ≤ Fintype.card k →
      MeanRunAnswers Ω Set.univ count eps decay k := by
  have unit_pos := mul_pos count_pos eps_pos
  have strength_pos := mul_pos unit_pos decay_pos
  obtain ⟨near, near_pos, answers⟩ := exists_near_min_answers strength_pos fun X least => by
    obtain ⟨U, V, rfl, minimal⟩ := least.exists_isDecayedMin strength_pos.le
    exact minima U V minimal
  obtain ⟨share, share_pos, margin, margin_pos, least, least_pos, bounded⟩ :=
    exists_room_wideSlope_le unit_pos decay_pos (by norm_num : (0 : ℝ) ≤ 2328) near_pos
  refine ⟨9410 + ⌈least⌉₊, fun k _ wide => meanRunAnswers_of_second_order count_pos eps_pos
    decay_pos margin_pos fun U V limit curved question _ => ?_⟩
  refine answers _ (fun other => ?_) question
  refine (fitLoss_add_nuclearNorm_le_of_wide Ω answerKernel unit_pos decay_pos share_pos
    (by rw [card_pair, ZMod.card]; omega) energy_answerKernel.1 energy_answerKernel.2 limit curved
    other).trans ?_
  have room : least ≤ (Fintype.card k : ℝ) - Fintype.card Pair - Fintype.card (ZMod 97) := by
    have ceiling := Nat.le_ceil least
    have := (Nat.cast_le (α := ℝ)).2 wide
    rw [card_pair, ZMod.card]
    push_cast at this ⊢
    linarith
  gcongr
  · exact nuclearNorm_nonneg other
  · exact bounded _ room

/-- **For a learnable set only `count · ε · decay` has to be small**, if the width is large: the
`threshold` depends on `Ω` alone, the bound on the width also on `count`, `ε` and the decay. Neither
is computed. Compare `Learnable.exists_adamW_answers_mean`, which holds from the width `98` on and
also asks for `decay < threshold · (count · ε)`. -/
theorem Learnable.exists_widthBound_meanRunAnswers {Ω : Set Question} (seen : Learnable Ω) :
    ∃ threshold > 0, ∀ count eps decay : ℝ, 0 < count → 0 < eps → 0 < decay →
      count * eps * decay < threshold → ∃ widthBound : ℕ, ∀ (k : Type u) [Fintype k],
        widthBound ≤ Fintype.card k → MeanRunAnswers Ω Set.univ count eps decay k := by
  obtain ⟨threshold, threshold_pos, minima⟩ := seen.exists_forall_isDecayedMin_answers (ZMod 97)
  exact ⟨threshold, threshold_pos, fun count eps decay count_pos eps_pos decay_pos small =>
    DivisionSum.exists_widthBound_meanRunAnswers count_pos eps_pos decay_pos
      (minima _ (mul_pos (mul_pos count_pos eps_pos) decay_pos) small)⟩

example := learnable_answer_ne_zero.exists_widthBound_meanRunAnswers.{0}

end Transformer.Grokking.FlatSpectrum.DivisionSum
