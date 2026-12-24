module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.CrossEntropyFits

/-!
# Cross-entropy training on `a / b + c` modulo 97 converges and answers every question

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`; the convergence is
`review/flat_spectrum.md`, *Training with cross-entropy*, item XE3 with WD10, the direction is item
XE10 in the form of `CrossEntropySlack`.

The factorization `X = U Vᴴ` of width at least 97 is trained by gradient descent on the
cross-entropy of the seen questions `Ω` over the 97 candidates, with weight decay. Suppose that `Ω`
is nonempty and that the normalized table `K / ‖K‖_S1` of the answers is the only product of the
unit ball of the nuclear norm with the largest margin on `Ω`. Then there is a bound on the decay
below which, for every level of the loss, small steps from almost every start below that level
converge to a factorization of least weight-decayed cross-entropy, and from some step on the table
of the run answers all 903264 questions, seen or not (`exists_decayBound_crossEntropy_answers`).

The run converges by Łojasiewicz's theorem and avoids the saddles from almost every start
(`exists_pos_ae_tendsto_decayRun_ceLoss_isDecayedMin`). Its limit answers every question
(`exists_decayBound_forall_answers_of_unique`), and answering is an open condition
(`eventually_forall_answers`).

A learnable `Ω` is nonempty (`Learnable.exists_mem`), since its plan moves the mass `97` out of
every row.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Filter Topology MeasureTheory Transformer.Grokking.FlatSpectrum.Training

/-- A learnable set of questions is nonempty: the row of the pair `(0, 1)` sends out its mass. -/
theorem Learnable.exists_mem {Ω : Set Question} (seen : Learnable Ω) : Ω.Nonempty := by
  obtain ⟨plan, transport, -⟩ := seen
  by_contra empty
  have row := transport.2.2.1 (0, 1)
  rw [Finset.sum_eq_zero fun summand _ => transport.2.1 (0, 1) summand fun inside =>
    empty ⟨_, inside⟩] at row
  norm_num at row

variable {k : Type*} [Fintype k]

open scoped Classical in
/-- **Cross-entropy training on `a / b + c` modulo 97 converges to a factorization that answers
every question**: let `Ω` be a nonempty set of seen questions for which the normalized table of the
answers is the only product of the unit ball of the nuclear norm with the largest margin. Then some
`decayBound > 0` has, for every weight decay below it, every width at least 97 and every level: for
some `rateBound > 0`, every rate below it and almost every start whose weight-decayed cross-entropy
is at most the level, the run of gradient descent converges, its limit has the least weight-decayed
cross-entropy among the factorizations of every width, and from some step on the run answers every
question, seen or not. -/
theorem exists_decayBound_crossEntropy_answers {Ω : Set Question} (nonempty : Ω.Nonempty)
    (unique : ∀ Z : Matrix Pair (ZMod 97) ℂ, nuclearNorm Z ≤ 1 →
      margin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) (fun question : Ω => question.1))
        (fun question : Ω => answer question.1) Z =
          maxMargin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) (fun question : Ω => question.1))
            (fun question : Ω => answer question.1) →
      Z = (nuclearNorm answerKernel)⁻¹ • answerKernel)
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
                  (factors start).1 (factors start).2 step).2ᴴ) question := by
  intro probe label
  have := nonempty.to_subtype
  obtain ⟨decayBound, bound_pos, answered⟩ := exists_decayBound_forall_answers_of_unique unique
  refine ⟨decayBound, bound_pos, fun decay decay_pos decay_lt level => ?_⟩
  obtain ⟨rateBound, rateBound_pos, converges⟩ :=
    exists_pos_ae_tendsto_decayRun_ceLoss_isDecayedMin (k := k) probe label decay_pos level
      (Or.inr (by rwa [ZMod.card]))
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [converges rate rate_pos rate_lt] with start run level_ge
  obtain ⟨U, V, limit, trained⟩ := run level_ge
  refine ⟨U, V, limit, trained, eventually_forall_answers (limit := U * Vᴴ) ?_
    (answered decay decay_pos decay_lt k U V trained)⟩
  exact ((continuous_fst.matrix_mul continuous_snd.matrix_conjTranspose).tendsto (U, V)).comp
    limit

/-! The witness: every question is seen, and the width is `97`. The normalized table is then the
only product of largest margin (`eq_inv_smul_answerKernel_of_margin_eq`). -/

example := exists_decayBound_crossEntropy_answers (Ω := Set.univ) (k := Fin 97) Set.univ_nonempty
  (fun _ => eq_inv_smul_answerKernel_of_margin_eq fun question => ⟨⟨question, trivial⟩, rfl⟩)
  (Fintype.card_fin 97).ge

/-- With every question seen the plan of the mass `1` on every cell connects all pairs with all
summands. -/
lemma learnable_all_questions : Learnable (Set.univ : Set Question) := by
  refine ⟨fun _ _ => 1, ⟨fun _ _ => zero_le_one, fun _ _ outside => absurd trivial outside,
    fun _ => ?_, fun _ => ?_⟩, ?_⟩
  · rw [Finset.sum_const, Finset.card_univ, ZMod.card, nsmul_eq_mul, mul_one]
    norm_num
  · rw [Finset.sum_const, Finset.card_univ, card_pair, nsmul_eq_mul, mul_one]
    norm_num
  · have joined : ∀ (pair : Pair) (summand : ZMod 97),
        (patternGraph {cell : Question | (0 : ℝ) < (fun _ _ => 1 : Pair → ZMod 97 → ℝ) cell.1
          cell.2}).Adj (.inl pair) (.inr summand) := fun pair summand =>
      patternGraph_adj_inl_inr.mpr (one_pos : (0 : ℝ) < 1)
    refine (SimpleGraph.connected_iff_exists_forall_reachable _).mpr ⟨.inr 0, ?_⟩
    rintro (pair | summand)
    · exact (joined pair 0).symm.reachable
    · exact (joined (0, 1) 0).symm.reachable.trans (joined (0, 1) summand).reachable

example : (Set.univ : Set Question).Nonempty := learnable_all_questions.exists_mem

end Transformer.Grokking.FlatSpectrum.DivisionSum
