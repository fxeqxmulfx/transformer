module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.HiddenDefs
public import Transformer.Grokking.FlatSpectrum.DivisionSum.HiddenRunLimit
public import Transformer.Grokking.FlatSpectrum.DivisionSum.HiddenRunWeighted
public import Transformer.Grokking.FlatSpectrum.ReadoutChoice

/-!
# Pairs that were never seen are answered: the run

Source: `experiments/capri_milli_v3/README.md`, the task `(a / b + c) mod 97`, and
`review/flat_spectrum.md`, items WD7 and WD10. The label `q` and the summand `c` of a seen question
give the target `χ(q - c) = χ(a / b)`, which does not depend on `c`. So the loss over the seen
questions is a weighted squared loss against the table `K (a, b) = χ(a / b)`, where the weight of
a pair is the number of its seen summands (`questionLoss_eq_weightedLoss`,
`questionGradient_eq_weightedGradient`). It vanishes exactly at the matrices equal to `K` on the
seen pairs (`questionLoss_eq_zero_iff`).

For an injective `χ` the matrices whose entry at every pair `(a, b)` is nearer to `χ(q - c)` for
the right answer `q` than for every other one form an open set (`isOpen_decodes`) that contains
`K` (`quotients_mem_decodes`). This covers the row `a = 0`, where the right value is `0` and the
others have modulus `1`.

`hiddenPairs_of_recovery` puts these together. Suppose `K` is the only matrix of least nuclear norm
among those equal to it on the seen pairs. Then for every small weight decay, every small rate and
almost every start of a sublevel set, gradient descent on the factors of width at least `96`
converges to a decayed minimum, and from some step on it answers every question, those on pairs
that were never seen included.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum.Training

attribute [local instance] fact97

open scoped Classical in
/-- The number of summands with which a pair is seen. -/
noncomputable def seenCount (Ω : Set Question) (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) :
    ℝ :=
  ∑ summand : ZMod 97, if (((numerator, denominator), summand) : Question) ∈ Ω then 1 else 0

lemma seenCount_nonneg (Ω : Set Question) (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) :
    0 ≤ seenCount Ω numerator denominator :=
  Finset.sum_nonneg fun _ _ => by split_ifs <;> norm_num

/-- A pair has a nonzero count exactly when it is seen. -/
lemma seenCount_ne_zero_iff {Ω : Set Question} {numerator : ZMod 97} {denominator : (ZMod 97)ˣ} :
    seenCount Ω numerator denominator ≠ 0 ↔
      ∃ summand, (((numerator, denominator), summand) : Question) ∈ Ω := by
  rw [seenCount, Ne, Finset.sum_eq_zero_iff_of_nonneg fun _ _ => by split_ifs <;> norm_num]
  simp

/-- The value `χ(q - c)` read off the right answer `q` is `χ(a / b)`. -/
lemma mulChar_answer_sub (χ : MulChar (ZMod 97) ℂ) (question : Question) :
    χ (answer question - question.2) = χ (question.1.1 / (question.1.2 : ZMod 97)) := by
  rw [answer, add_sub_cancel_right]

/-- **The loss over the seen questions is the weighted squared loss** against `χ(a / b)`, with
the number of seen summands as the weight of a pair. -/
theorem questionLoss_eq_weightedLoss (χ : MulChar (ZMod 97) ℂ) (Ω : Set Question) :
    questionLoss χ Ω = weightedLoss (seenCount Ω)
      (Matrix.of fun (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) =>
        χ (numerator / (denominator : ZMod 97))) := by
  funext X
  rw [questionLoss, weightedLoss, Fintype.sum_prod_type, Fintype.sum_prod_type]
  refine congrArg (· / 2) (Finset.sum_congr rfl fun numerator _ =>
    Finset.sum_congr rfl fun denominator _ => ?_)
  rw [seenCount, Finset.sum_mul]
  refine Finset.sum_congr rfl fun summand _ => ?_
  rw [mulChar_answer_sub, ite_mul, one_mul, zero_mul, of_apply]

/-- The gradient of the loss over the seen questions is that of the weighted squared loss. -/
theorem questionGradient_eq_weightedGradient (χ : MulChar (ZMod 97) ℂ) (Ω : Set Question) :
    questionGradient χ Ω = weightedGradient (seenCount Ω)
      (Matrix.of fun (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) =>
        χ (numerator / (denominator : ZMod 97))) := by
  funext X
  ext numerator denominator
  rw [questionGradient, weightedGradient, of_apply, of_apply, of_apply, seenCount,
    Finset.sum_smul]
  refine Finset.sum_congr rfl fun summand _ => ?_
  rw [mulChar_answer_sub χ ((numerator, denominator), summand), ite_smul, one_smul, zero_smul]

/-- **The loss over the seen questions vanishes exactly at the matrices equal to `χ(a / b)` on the
seen pairs.** -/
theorem questionLoss_eq_zero_iff {χ : MulChar (ZMod 97) ℂ} {Ω : Set Question}
    (X : Matrix (ZMod 97) (ZMod 97)ˣ ℂ) :
    questionLoss χ Ω X = 0 ↔ ∀ pair ∈ {pair : Pair | ∃ summand, (pair, summand) ∈ Ω},
      X pair.1 pair.2 = χ (pair.1 / (pair.2 : ZMod 97)) := by
  rw [questionLoss_eq_weightedLoss, weightedLoss_eq_zero_iff (seenCount_nonneg Ω), Prod.forall]
  simp only [seenCount_ne_zero_iff]
  rfl

/-- The matrices that answer every question: at each pair `(a, b)` the entry is nearer to
`χ(q - c)` for the right answer `q` than for every other one. -/
def decodes (χ : MulChar (ZMod 97) ℂ) : Set (Matrix (ZMod 97) (ZMod 97)ˣ ℂ) :=
  {X | ∀ question : Question, ∀ q, q ≠ answer question →
    ‖X question.1.1 question.1.2 - χ (answer question - question.2)‖ <
      ‖X question.1.1 question.1.2 - χ (q - question.2)‖}

/-- Answering every question is an open condition. -/
lemma isOpen_decodes (χ : MulChar (ZMod 97) ℂ) : IsOpen (decodes χ) := by
  simp only [decodes, Set.ofPred_forall]
  exact isOpen_iInter_of_finite fun question => isOpen_iInter_of_finite fun q =>
    isOpen_iInter_of_finite fun _ => isOpen_lt
      ((continuous_id.matrix_elem question.1.1 question.1.2).sub continuous_const).norm
      ((continuous_id.matrix_elem question.1.1 question.1.2).sub continuous_const).norm

/-- **The table `χ(a / b)` of an injective `χ` answers every question**, the row `a = 0`
included: at the right answer the distance is `0`, and elsewhere it is positive. -/
theorem quotients_mem_decodes {χ : MulChar (ZMod 97) ℂ} (faithful : Function.Injective χ) :
    (Matrix.of fun (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) =>
      χ (numerator / (denominator : ZMod 97))) ∈ decodes χ := by
  intro question q wrong
  rw [of_apply, ← mulChar_answer_sub, sub_self, norm_zero, norm_pos_iff, sub_ne_zero]
  exact fun equal => wrong (sub_left_injective (faithful equal)).symm

example : ∃ χ : MulChar (ZMod 97) ℂ,
    (Matrix.of fun (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) =>
      χ (numerator / (denominator : ZMod 97))) ∈ decodes χ :=
  (exists_injective_mulChar (p := 97)).imp fun _ => quotients_mem_decodes

/-- **Pairs that were never seen are answered too**, from recovery: let `χ` be an injective
multiplicative character modulo 97 and let `K (a, b) = χ(a / b)` be the only matrix of least
nuclear norm among those equal to it on the seen pairs. Then for every weight decay below some
bound, every level and every rate below some bound that depends on both, gradient descent with
weight decay on `questionLoss`, from almost every start of loss at most the level and at every
width at least `96`, converges to factors of least decayed loss among those of every width, and
from some step on its product answers every question. -/
theorem hiddenPairs_of_recovery {Ω : Set Question} {χ : MulChar (ZMod 97) ℂ}
    (recovery : ∀ X ∈ {X : Matrix (ZMod 97) (ZMod 97)ˣ ℂ |
        ∀ pair ∈ {pair : Pair | ∃ summand, (pair, summand) ∈ Ω},
          X pair.1 pair.2 = χ (pair.1 / (pair.2 : ZMod 97))},
      (IsMinOn nuclearNorm {X | ∀ pair ∈ {pair : Pair | ∃ summand, (pair, summand) ∈ Ω},
          X pair.1 pair.2 = χ (pair.1 / (pair.2 : ZMod 97))} X ↔
        X = Matrix.of fun (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) =>
          χ (numerator / (denominator : ZMod 97))))
    (faithful : Function.Injective χ) {k : Type} [Fintype k] (width : 96 ≤ Fintype.card k) :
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
                    χ (q - question.2)‖ := by
  have nonneg (X) : 0 ≤ questionLoss χ Ω X := by
    rw [questionLoss_eq_weightedLoss]
    exact weightedLoss_nonneg (seenCount_nonneg Ω) _ X
  obtain ⟨decayBound, decayBound_pos, near⟩ := exists_decayBound_mul_conjTranspose_mem
    (loss := questionLoss χ Ω)
    (by rw [questionLoss_eq_weightedLoss]; exact continuous_weightedLoss _ _) nonneg
    questionLoss_eq_zero_iff recovery (isOpen_decodes χ) (quotients_mem_decodes faithful)
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt level => ?_⟩
  have card_units : Fintype.card (ZMod 97)ˣ ≤ Fintype.card k := by
    rwa [ZMod.card_units_eq_totient, Nat.totient_prime Fact.out]
  obtain ⟨rateBound, rateBound_pos, converges⟩ := exists_pos_ae_tendsto_decayRun_isDecayedMin
    (k := k) (L := questionLoss χ Ω) (G := questionGradient χ Ω) (lam := decay) (l₀ := 0)
    (by
      rw [questionLoss_eq_weightedLoss, questionGradient_eq_weightedGradient]
      exact weightedLoss_first_order (seenCount_nonneg Ω) _)
    (by rw [questionGradient_eq_weightedGradient]; exact continuous_weightedGradient _ _)
    (by rw [questionLoss_eq_weightedLoss]; exact analyticAt_weightedLoss _ _)
    decay_pos nonneg level (Or.inr card_units)
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [converges rate rate_pos rate_lt] with start reaches below
  obtain ⟨U, V, limit, minimum⟩ := reaches below
  exact ⟨U, V, limit, minimum, ((continuous_mul_conjTranspose.tendsto (U, V)).comp limit).eventually
    ((isOpen_decodes χ).mem_nhds (near decay decay_pos decay_lt U V minimum))⟩

/-- With every question seen the table is the only fit, so recovery holds, and the run of width
`96` ends with every answer right. -/
example := (exists_injective_mulChar (p := 97)).imp fun χ faithful =>
  hiddenPairs_of_recovery (Ω := Set.univ) (k := Fin 96) (by
    rw [Set.eq_univ_of_forall (s := {pair : Pair | ∃ summand : ZMod 97, (pair, summand) ∈
      (Set.univ : Set Question)}) fun _ => ⟨0, trivial⟩]
    exact recovery_univ (Matrix.of fun (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) =>
      χ (numerator / (denominator : ZMod 97)))) faithful (Fintype.card_fin 96).ge

end Transformer.Grokking.FlatSpectrum.DivisionSum
