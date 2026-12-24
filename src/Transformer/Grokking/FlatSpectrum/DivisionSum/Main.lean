module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.CrossEntropy
public import Transformer.Grokking.FlatSpectrum.DivisionSum.Hall
public import Transformer.Grokking.FlatSpectrum.DivisionSum.HiddenRecoveryAnswers
public import Transformer.Grokking.FlatSpectrum.DivisionSum.HiddenRun
public import Transformer.Grokking.FlatSpectrum.DivisionSum.MaxMargin
public import Transformer.Grokking.FlatSpectrum.DivisionSum.SplitBlocks
public import Transformer.Grokking.FlatSpectrum.DivisionSum.Squared

/-!
# Training a factorized model on a / b + c modulo 97 answers every question

Source: `review/flat_spectrum.md`, Theorems E to G and items WD7, WD10; the task of
`experiments/capri_milli_v3/README.md`, § *The second task, (a / b + c) mod 97*.

* `Learnable.exists_decayBound_crossEntropy_answers`: from a learnable set of seen questions,
  cross-entropy training converges from almost every start and answers all `903264` questions.
* `card_not_learnable_le`: at most a share `10 ^ (-20)` of the half splits is not learnable.
* `exists_splits_trainingAnswers`: the two together.
* `PairLearnable.exists_decayBound_answers`: with the targets `χ (q - c)`, pairs `(a, b)` that were
  never seen with any summand are answered too.

The model is a product `U Vᴴ` of two complex matrices, trained by full-batch gradient descent with
weight decay; it is not a transformer. The bounds of the decay and of the rate are positive and not
computed. In the first three the rows of `U` belong to the pairs `(a, b)`, so the quotient is
learned pair by pair. In the last the character `χ` is given with the targets.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Filter Finset Matrix MeasureTheory Topology Training

variable {Ω : Set Question} {k : Type} [Fintype k]

open scoped Classical in
/-- **Cross-entropy training on a learnable set answers every question** of `a / b + c` modulo 97:
for every small weight decay, every level and every small rate, gradient descent from almost every
start of loss at most the level converges to factors of least decayed loss, and from some step on
the right answer has the largest score at every question, seen or not. -/
theorem Learnable.exists_decayBound_crossEntropy_answers (seen : Learnable Ω)
    (width : 97 ≤ Fintype.card k) :
    let probe := codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) (fun question : Ω => question.1)
    let label := fun question : Ω => answer question.1
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ level : ℝ,
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
        ∀ᵐ start : EuclideanSpace ℂ ((Pair ⊕ ZMod 97) × k),
          flatLoss (ceLoss probe label) decay start ≤ level →
            ∃ (U : Matrix Pair k ℂ) (V : Matrix (ZMod 97) k ℂ),
              Tendsto (decayRun (ceGrad probe label) rate decay
                (factors start).1 (factors start).2) atTop (𝓝 (U, V)) ∧
              IsDecayedMin (ceLoss probe label) decay U V ∧
              ∀ᶠ step in atTop, ∀ question, Answers
                ((decayRun (ceGrad probe label) rate decay
                  (factors start).1 (factors start).2 step).1 *
                 (decayRun (ceGrad probe label) rate decay
                  (factors start).1 (factors start).2 step).2ᴴ) question :=
  DivisionSum.exists_decayBound_crossEntropy_answers seen.exists_mem
    (fun _ norm_le largest => eq_inv_smul_answerKernel seen norm_le largest) width

example := learnable_all_but_one.exists_decayBound_crossEntropy_answers (k := Fin 97) (by simp)

open scoped Classical in
/-- If at most a share `share` of a finite family lacks a property, at least `1 - share` has it. -/
lemma one_sub_mul_card_le_filter {item : Type*} (family : Finset item) (Property : item → Prop)
    {share : ℝ} (few : ((family.filter fun member => ¬ Property member).card : ℝ) ≤
      share * family.card) :
    (1 - share) * family.card ≤ (family.filter Property).card := by
  have parts : (family.card : ℝ) = (family.filter Property).card +
      (family.filter fun member => ¬ Property member).card := by
    rw [← Nat.cast_add, card_filter_add_card_filter_not]
  linarith

example := one_sub_mul_card_le_filter (univ : Finset (Fin 2)) (fun _ => True) (share := 0) (by simp)

open scoped Classical in
/-- **Almost every half split is learnable**: of the sets of `451632` questions, half of the
`903264`, at most a share `10 ^ (-20)` is not. -/
theorem card_not_learnable_le :
    (((univ : Finset Question).powersetCard 451632).filter
      fun Ω : Finset Question => ¬ Learnable (↑Ω : Set Question)).card ≤
      (10 : ℝ) ^ (-20 : ℤ) * ((univ : Finset Question).powersetCard 451632).card := by
  have blocked : ∀ Ω : Set Question, ¬ Learnable Ω → Blocked Ω := fun Ω hole => by
    rw [learnable_iff_forall_exists_mem] at hole
    push Not at hole
    obtain ⟨pairs, pairs_nonempty, summands, summands_nonempty, large, unseen⟩ := hole
    exact ⟨pairs, summands, pairs_nonempty, summands_nonempty, large, unseen⟩
  exact card_not_le_of_blocked blocked card_pair (ZMod.card 97) card_question

open scoped Classical in
/-- Cross-entropy training on the seen questions `Ω` at the width of `k` answers every question: for
every small weight decay, every level, every small rate and almost every start of loss at most the
level, the run converges and from some step on the right answer has the largest score everywhere. -/
def TrainingAnswers (Ω : Set Question) (k : Type) [Fintype k] : Prop :=
  let probe := codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) (fun question : Ω => question.1)
  let label := fun question : Ω => answer question.1
  ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ level : ℝ,
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∀ᵐ start : EuclideanSpace ℂ ((Pair ⊕ ZMod 97) × k),
        flatLoss (ceLoss probe label) decay start ≤ level →
          let run := decayRun (ceGrad probe label) rate decay (factors start).1 (factors start).2
          (∃ limit, Tendsto run atTop (𝓝 limit)) ∧
            ∀ᶠ step in atTop, ∀ question, Answers ((run step).1 * (run step).2ᴴ) question

theorem Learnable.trainingAnswers (seen : Learnable Ω) (width : 97 ≤ Fintype.card k) :
    TrainingAnswers Ω k := by
  obtain ⟨decayBound, decayBound_pos, trained⟩ :=
    seen.exists_decayBound_crossEntropy_answers width
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt level => ?_⟩
  obtain ⟨rateBound, rateBound_pos, runs⟩ := trained decay decay_pos decay_lt level
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [runs rate rate_pos rate_lt] with start converges below
  obtain ⟨U, V, limit, -, answered⟩ := converges below
  exact ⟨⟨(U, V), limit⟩, answered⟩

example := learnable_all_but_one.trainingAnswers (k := Fin 97) (by simp)

open scoped Classical in
/-- If at most the share `share` of a family of sets of questions is not learnable, training answers
every question from a part of the family of share at least `1 - share`. -/
theorem exists_subfamily_trainingAnswers {family : Finset (Finset Question)} {share : ℝ}
    (few : ((family.filter fun Ω : Finset Question => ¬ Learnable (↑Ω : Set Question)).card : ℝ) ≤
      share * family.card) (width : 97 ≤ Fintype.card k) :
    ∃ splits ⊆ family, (1 - share) * family.card ≤ splits.card ∧
      ∀ Ω ∈ splits, TrainingAnswers (↑Ω : Set Question) k :=
  ⟨_, filter_subset _ _, one_sub_mul_card_le_filter _ _ few,
    fun _ member => (mem_filter.1 member).2.trainingAnswers width⟩

example := exists_subfamily_trainingAnswers (k := Fin 97) (family := ∅) (share := 0)
  (by rw [filter_empty, card_empty, Nat.cast_zero, zero_mul]) (by simp)

open scoped Classical in
/-- **Training on a random half answers the other half too.** Some family of half splits holds all
but a share `10 ^ (-20)` of them, and from each split of the family cross-entropy training, at every
width of at least `97`, answers all `903264` questions. -/
theorem exists_splits_trainingAnswers (width : 97 ≤ Fintype.card k) :
    ∃ splits ⊆ (univ : Finset Question).powersetCard 451632,
      (1 - (10 : ℝ) ^ (-20 : ℤ)) * ((univ : Finset Question).powersetCard 451632).card ≤
        splits.card ∧
      ∀ Ω ∈ splits, TrainingAnswers (↑Ω : Set Question) k :=
  exists_subfamily_trainingAnswers card_not_learnable_le width

example := exists_splits_trainingAnswers (k := Fin 97) (by simp)

/-- **Pairs that were never seen are answered too**: if the seen pairs `(a, b)` connect the nonzero
numerators with the denominators and contain the graph of a permutation, training on the targets
`χ (q - c)`, at every width of at least `96`, converges from almost every start and from some step
on answers every question, whatever its pair. The character `χ` is part of the targets. -/
theorem PairLearnable.exists_decayBound_answers (seen : PairLearnable Ω)
    {χ : MulChar (ZMod 97) ℂ} (faithful : Function.Injective χ) (width : 96 ≤ Fintype.card k) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ level : ℝ,
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
        ∀ᵐ start : EuclideanSpace ℂ ((ZMod 97 ⊕ (ZMod 97)ˣ) × k),
          flatLoss (questionLoss χ Ω) decay start ≤ level →
            ∃ (U : Matrix (ZMod 97) k ℂ) (V : Matrix (ZMod 97)ˣ k ℂ),
              let run := decayRun (questionGradient χ Ω) rate decay (factors start).1
                (factors start).2
              Tendsto run atTop (𝓝 (U, V)) ∧ IsDecayedMin (questionLoss χ Ω) decay U V ∧
              ∀ᶠ step in atTop, ∀ question : Question, ∀ q, q ≠ answer question →
                ‖((run step).1 * (run step).2ᴴ) question.1.1 question.1.2 -
                    χ (answer question - question.2)‖ <
                  ‖((run step).1 * (run step).2ᴴ) question.1.1 question.1.2 -
                    χ (q - question.2)‖ :=
  hiddenPairs_of_recovery ((forall_isMinOn_quotientKernel_iff χ Ω).2 seen) faithful width

attribute [local instance] fact97 in
example : ∃ χ : MulChar (ZMod 97) ℂ, Function.Injective χ := exists_injective_mulChar (p := 97)

example {χ : MulChar (ZMod 97) ℂ} (faithful : Function.Injective χ) :=
  pairLearnable_star.exists_decayBound_answers faithful (k := Fin 96) (by simp)

end Transformer.Grokking.FlatSpectrum.DivisionSum
