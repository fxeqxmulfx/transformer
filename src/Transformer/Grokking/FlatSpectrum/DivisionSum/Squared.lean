module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.Recovery
public import Transformer.Grokking.FlatSpectrum.Training.AlmostEvery
public import Transformer.Grokking.FlatSpectrum.Training.Recovery

/-!
# Training on the squared loss answers every question of `a / b + c` modulo 97

Source: `experiments/capri_milli_v3/README.md`, the task `(a / b + c) mod 97`, and
`review/flat_spectrum.md`, *Training reaches the optimal fit* (added), items WD7 and WD10.

The model is `X = U Vᴴ` with a row for each pair, a column for each summand and width at least
`97`. It is trained by gradient descent with weight decay on the squared loss over a learnable
set `Ω` of questions. The proof has three steps.

* The right candidate scores `1` on the table and every other candidate `Re ψ(x)` with `x ≠ 0`,
  which is less than `1` (`answers_answerKernel`). A strict inequality between finitely many
  continuous scores survives a small change of the matrix, so every matrix near the table
  answers every question (`isOpen_setOf_answers`).
* The table is the only least completion of `Ω` (`Learnable.isMinOn_iff`), so decayed minima
  tend to it as the weight decay tends to `0`. Below some `decayBound` all of them answer every
  question, those never seen included (`Learnable.exists_forall_isDecayedMin_answers`).
* The loss is a polynomial, so by the Łojasiewicz inequality small steps converge, and almost no
  start leads to a strict saddle. At width `97`, the number of summands, any other critical point
  is a decayed minimum. The products along the run tend to the product of the limit, so from some
  step on they answer every question (`Learnable.exists_decayBound_ae_tendsto_answers`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum.Training

attribute [local instance] fact97

/-- The score of the candidate `q` for the entry `ψ(r)` is `Re ψ(r - q)`. -/
lemma score_stdAddChar (right candidate : ZMod 97) :
    score (ZMod.stdAddChar right) candidate = (ZMod.stdAddChar (right - candidate) : ℂ).re := by
  rw [score, sub_eq_neg_add, AddChar.map_add_eq_mul, AddChar.map_neg_eq_conj]
  rfl

/-- **The table answers every question**: the right candidate scores `1`, and every other one
less, because `ψ` takes the value `1` only at `0`. -/
theorem answers_answerKernel (question : Question) : Answers answerKernel question := by
  intro candidate wrong
  have entry : answerKernel question.1 question.2 = ZMod.stdAddChar (answer question) := rfl
  have modulus : ‖(ZMod.stdAddChar (answer question - candidate) : ℂ)‖ = 1 := by simp
  rw [entry, score_stdAddChar, score_stdAddChar, sub_self, AddChar.map_zero_eq_one,
    Complex.one_re]
  refine lt_of_le_of_ne (modulus ▸ Complex.re_le_norm _) fun equal => wrong ?_
  have value : (ZMod.stdAddChar (answer question - candidate) : ℂ) = 1 := by
    refine Complex.ext equal ?_
    have square := Complex.sq_norm (ZMod.stdAddChar (answer question - candidate) : ℂ)
    rw [modulus, Complex.normSq_apply, equal] at square
    exact mul_self_eq_zero.mp (by linarith)
  rw [← AddChar.map_zero_eq_one (ZMod.stdAddChar : AddChar (ZMod 97) ℂ)] at value
  exact (sub_eq_zero.mp (ZMod.injective_stdAddChar value)).symm

/-- **Answering every question is an open condition** on the matrix. -/
theorem isOpen_setOf_answers :
    IsOpen {X : Matrix Pair (ZMod 97) ℂ | ∀ question, Answers X question} := by
  have continuous_score (question : Question) (candidate : ZMod 97) :
      Continuous fun X : Matrix Pair (ZMod 97) ℂ =>
        score (X question.1 question.2) candidate :=
    Complex.continuous_re.comp
      (continuous_const.mul (continuous_id.matrix_elem question.1 question.2))
  simp only [Answers, Set.ofPred_forall]
  exact isOpen_iInter_of_finite fun question => isOpen_iInter_of_finite fun candidate =>
    isOpen_iInter_of_finite fun _ =>
      isOpen_lt (continuous_score question candidate) (continuous_score question _)

/-- **Decayed minima answer every question** once the weight decay is small: for a learnable `Ω`
and a width there is a `decayBound > 0` such that every factorization of least weight-decayed
squared loss on `Ω` with a weight decay below it answers all questions, seen or not. Otherwise
minima that fail would exist for weight decays tending to `0`, and their products tend to the
table, which answers everything. -/
theorem Learnable.exists_forall_isDecayedMin_answers {Ω : Set Question} (seen : Learnable Ω)
    (k : Type*) [Fintype k] :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      ∀ (U : Matrix Pair k ℂ) (V : Matrix (ZMod 97) k ℂ),
        IsDecayedMin (fitLoss Ω answerKernel) decay U V →
          ∀ question, Answers (U * Vᴴ) question := by
  by_contra! fails
  choose decays positive below lefts rights isMin failed using
    fun index : ℕ => fails (1 / ((index : ℝ) + 1)) (by positivity)
  have vanish : Tendsto decays atTop (𝓝 0) :=
    squeeze_zero (fun index => (positive index).le) (fun index => (below index).le)
      tendsto_one_div_add_atTop_nhds_zero_nat
  obtain ⟨index, answers⟩ := ((tendsto_mul_conjTranspose_of_forall_isMinOn seen.isMinOn_iff
    positive vanish isMin).eventually
      (isOpen_setOf_answers.mem_nhds answers_answerKernel)).exists
  obtain ⟨question, wrong⟩ := failed index
  exact wrong (answers question)

/-- **Training on the squared loss answers every question of `a / b + c` modulo 97.** Let `Ω` be
a learnable set of questions and let the width be at least `97`. For every weight decay
`0 < decay < decayBound`, every level and every rate `0 < rate < rateBound`, gradient descent
with weight decay on the squared loss over `Ω` converges from almost every start whose
weight-decayed loss is at most the level. Its limit has the least weight-decayed loss among the
factorizations of every width, and from some step on the model answers all `903264` questions,
those outside `Ω` included. "Almost every" refers to the Lebesgue measure of the factor space;
`decayBound` depends on `Ω` and the width, `rateBound` also on the weight decay and the level. -/
theorem Learnable.exists_decayBound_ae_tendsto_answers {Ω : Set Question} (seen : Learnable Ω)
    {k : Type*} [Fintype k] (width : 97 ≤ Fintype.card k) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ level : ℝ,
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
        ∀ᵐ start : EuclideanSpace ℂ ((Pair ⊕ ZMod 97) × k),
          flatLoss (fitLoss Ω answerKernel) decay start ≤ level →
            ∃ (U : Matrix Pair k ℂ) (V : Matrix (ZMod 97) k ℂ),
              Tendsto (decayRun (fun X => mask Ω (X - answerKernel)) rate decay
                (factors start).1 (factors start).2) atTop (𝓝 (U, V)) ∧
              IsDecayedMin (fitLoss Ω answerKernel) decay U V ∧
              ∀ᶠ step in atTop, ∀ question, Answers
                ((decayRun (fun X => mask Ω (X - answerKernel)) rate decay
                  (factors start).1 (factors start).2 step).1 *
                 (decayRun (fun X => mask Ω (X - answerKernel)) rate decay
                  (factors start).1 (factors start).2 step).2ᴴ) question := by
  obtain ⟨decayBound, decayBound_pos, minima⟩ := seen.exists_forall_isDecayedMin_answers k
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt level => ?_⟩
  obtain ⟨rateBound, rateBound_pos, runs⟩ := exists_pos_ae_tendsto_decayRun_isDecayedMin (k := k)
    (fitLoss_first_order Ω answerKernel) (continuous_mask_sub Ω answerKernel)
    (analyticAt_fitLoss Ω answerKernel) decay_pos (fitLoss_nonneg Ω answerKernel) level
    (Or.inr (by rwa [ZMod.card]))
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [runs rate rate_pos rate_lt] with start converges below
  obtain ⟨U, V, limit, isMin⟩ := converges below
  exact ⟨U, V, limit, isMin, ((continuous_mul_conjTranspose.tendsto (U, V)).comp limit).eventually
    (isOpen_setOf_answers.mem_nhds (minima decay decay_pos decay_lt U V isMin))⟩

example := learnable_answer_ne_zero.exists_forall_isDecayedMin_answers (Fin 97)

/-- Width `97` and the questions whose answer is not `0`: the trained model also gives the
answer `0`, which it never saw. -/
example := learnable_answer_ne_zero.exists_decayBound_ae_tendsto_answers (k := Fin 97)
  (Fintype.card_fin 97).ge

end Transformer.Grokking.FlatSpectrum.DivisionSum
