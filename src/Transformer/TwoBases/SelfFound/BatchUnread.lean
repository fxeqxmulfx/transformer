module

public import Transformer.TwoBases.SelfFound.BatchStays

/-!
# What a batch with one question takes away

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `triple_windows`, for the batches, which are drawn
with replacement. So a batch may have the same question in every window.

* `Unread question place`: the scores at the question do not depend on the weight at this place. It
  belongs to another numerator, another denominator or another summand.
* `batchSlope_unread`: a batch that has only this question gives such a weight no slope but that of
  the weight decay. So steps with it multiply the weight by `1 - rate * decay`.
* `norm_jointScores_le`: the scores at every other question have a factor among these weights.
* `le_jointError_of_unread`: when they are small, the error is close to `903263 / 2`, that of a
  network that knows a single answer.

`BatchReturns` uses this for batches that are drawn for ever.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l] {count : ℕ}

/-- The places of the weights of both layers. -/
abbrev Place (k l : Type*) :=
  k × (ZMod 97 ⊕ (ZMod 97)ˣ ⊕ ZMod 97) ⊕ l × (ZMod 97 ⊕ ZMod 97 ⊕ ZMod 97)

/-- The weight at this place belongs to another numerator, denominator or summand. -/
def Unread (question : Question) : Place k l → Prop
  | .inl (_, .inl numerator) => numerator ≠ question.1.1
  | .inl (_, .inr (.inl denominator)) => denominator ≠ question.1.2
  | .inr (_, .inr (.inl summand)) => summand ≠ question.2
  | _ => False

/-- The scores at a question depend only on the weights that it reads. -/
lemma jointScores_congr {question : Question} {weights other : AllWeights k l}
    (same : ∀ place, ¬ Unread question place → weights place = other place)
    (candidate : ZMod 97) :
    jointScores weights question candidate = jointScores other question candidate := by
  have one (j : k) := same (.inl (j, .inl question.1.1)) (by simp [Unread])
  have two (j : k) := same (.inl (j, .inr (.inl question.1.2))) (by simp [Unread])
  have three (j : k) (i : ZMod 97) := same (.inl (j, .inr (.inr i))) (by simp [Unread])
  have four (u : l) (i : ZMod 97) := same (.inr (u, .inl i)) (by simp [Unread])
  have five (u : l) := same (.inr (u, .inr (.inl question.2))) (by simp [Unread])
  have six (u : l) (q : ZMod 97) := same (.inr (u, .inr (.inr q))) (by simp [Unread])
  simp only [jointScores, twoLayerScores, one, two, three, four, five, six]

/-- The slope at a question is zero at the places that it does not read. -/
lemma questionSlope_unread {question : Question} (weights : AllWeights k l) {place : Place k l}
    (unread : Unread question place) : questionSlope weights question place = 0 := by
  classical
  have zero (value : ℂ) : inner ℝ (questionSlope weights question place) value = 0 := by
    have line := inner_gradient_eq_deriv
      ((contDiff_questionError question).differentiable one_ne_zero weights)
      (EuclideanSpace.single place value)
    have constant : (fun time : ℝ => questionError (weights + time • EuclideanSpace.single place
        value) question) = fun _ => questionError weights question := by
      funext time
      have scores (candidate : ZMod 97) := jointScores_congr (question := question)
        (weights := weights + time • EuclideanSpace.single place value) (other := weights)
        (fun other read => by
          have : other ≠ place := fun same => read (same ▸ unread)
          simp [this]) candidate
      simp only [questionError, scores]
    rw [constant, deriv_const, PiLp.inner_apply, sum_eq_single place] at line
    · simpa [questionSlope] using line
    · intro other _ differs
      simp [differs]
    · simp
  exact inner_self_eq_zero.mp (zero _)

/-- **A batch that has only one question** moves the weights that this does not read by the weight
decay alone. -/
lemma batchStep_unread {question : Question} (decay : ℝ) (rates : ℕ → ℝ) (time : ℕ)
    (weights : AllWeights k l) {place : Place k l} (unread : Unread question place) :
    batchStep (count := count) decay rates time weights (fun _ => question) place =
      ((1 - rates time * decay : ℝ) : ℂ) * weights place := by
  have none := questionSlope_unread weights unread
  simp only [batchStep, batchSlope, sum_const, card_univ, Fintype.card_fin, PiLp.sub_apply,
    PiLp.smul_apply, PiLp.add_apply, none, smul_zero, zero_add, Complex.real_smul]
  push_cast
  ring

/-- The scores at every other question are small when the weights that this one does not read are
small. -/
lemma norm_jointScores_le {question other : Question} (differs : other ≠ question)
    {weights : AllWeights k l} {small large : ℝ} (small_nonneg : 0 ≤ small)
    (sizes : ∀ place, ‖weights place‖ ≤ large)
    (faint : ∀ place, Unread question place → ‖weights place‖ ≤ small) (candidate : ZMod 97) :
    ‖jointScores weights other candidate‖ ≤
      Fintype.card (k × ZMod 97 × l) * (small * large ^ 5) := by
  rw [← mixedScores_same, mixedScores_apply, ← nsmul_eq_mul, ← card_univ]
  refine (norm_sum_le _ _).trans (sum_le_card_nsmul _ _ _ fun path _ => ?_)
  have large_nonneg : 0 ≤ large := (norm_nonneg _).trans (sizes (.inl (path.1, .inl 0)))
  rw [norm_prod, Fin.prod_univ_six]
  have one := sizes (.inl (path.1, .inl other.1.1))
  have two := sizes (.inl (path.1, .inr (.inl other.1.2)))
  have three := sizes (.inl (path.1, .inr (.inr path.2.1)))
  have four := sizes (.inr (path.2.2, .inl path.2.1))
  have five := sizes (.inr (path.2.2, .inr (.inl other.2)))
  have six := sizes (.inr (path.2.2, .inr (.inr candidate)))
  simp only [termFactors, numerators, denominators, writes, reads, summands, outs,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
  have parts : other.1.1 ≠ question.1.1 ∨ other.1.2 ≠ question.1.2 ∨ other.2 ≠ question.2 := by
    by_contra all
    push Not at all
    exact differs (Prod.ext (Prod.ext all.1 all.2.1) all.2.2)
  rcases parts with first | second | third
  · calc _ ≤ small * large * large * large * large * large := by
          gcongr
          exact faint (.inl (path.1, .inl other.1.1)) first
      _ = _ := by ring
  · calc _ ≤ large * small * large * large * large * large := by
          gcongr
          exact faint (.inl (path.1, .inr (.inl other.1.2))) second
      _ = _ := by ring
  · calc _ ≤ large * large * large * large * small * large := by
          gcongr
          exact faint (.inr (path.2.2, .inr (.inl other.2))) third
      _ = _ := by ring

/-- A sum of numbers of which all but one are at least `least`. -/
lemma mul_le_sum_of_others {index : Type*} [Fintype index] {value : index → ℝ}
    (nonneg : ∀ i, 0 ≤ value i) {least : ℝ} (one : index)
    (others : ∀ other ≠ one, least ≤ value other) :
    (Fintype.card index - 1 : ℝ) * least ≤ ∑ i, value i := by
  classical
  have h := card_nsmul_le_sum (univ.erase one) value least
    fun other member => others other (ne_of_mem_erase member)
  rw [card_erase_of_mem (mem_univ one), card_univ, nsmul_eq_mul,
    Nat.cast_pred (Fintype.card_pos_iff.mpr ⟨one⟩)] at h
  exact h.trans (sum_le_univ_sum_of_nonneg nonneg)

/-- **When all other scores are small the error is close to that of a network which knows one
answer.** -/
lemma le_jointError_of_scores {question : Question} {weights : AllWeights k l} {small : ℝ}
    (small_le : small ≤ 1) (faint : ∀ other ≠ question, ∀ candidate,
      ‖jointScores weights other candidate‖ ≤ small) :
    903263 / 2 * (1 - small) ^ 2 ≤ jointError weights := by
  have each (other : Question) (differs : other ≠ question) :
      (1 - small) ^ 2 / 2 ≤ questionError weights other := by
    have own : (1 - small) ^ 2 ≤ ‖jointScores weights other (answer other) -
        if answer other = answer other then 1 else 0‖ ^ 2 := by
      refine pow_le_pow_left₀ (by linarith) ?_ 2
      have h := norm_sub_norm_le (1 : ℂ) (jointScores weights other (answer other))
      rw [norm_one, norm_sub_rev] at h
      rw [ite_eq_left rfl]
      linarith [faint other differs (answer other)]
    have sum := le_univ_sum (value := fun candidate : ZMod 97 => ‖jointScores weights other
      candidate - if candidate = answer other then 1 else 0‖ ^ 2) (fun _ => sq_nonneg _)
        (answer other)
    unfold questionError
    linarith
  have total := mul_le_sum_of_others (questionError_nonneg weights) question each
  rw [card_question, sum_questionError] at total
  push_cast at total
  linarith

end Transformer.TwoBases.SelfFound
