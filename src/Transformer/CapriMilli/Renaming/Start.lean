module

public import Transformer.CapriMilli.Renaming.Multiplied

/-!
# Capri-Milli v3: the score before the first update

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, for the start;
`experiments/capri_milli_convergence/task.md`: "The score stays near 2/97, which is what `q = c` for
`a = 0` and a guess elsewhere gives". The theorems are not in the source.

Before the first update the network knows no task, so its law is kept by every permutation of the
tokens and not only by those that keep a task. For one window all tokens that do not stand in it are
then as likely to get the largest logit. At most one of them does, so the chance that a given one
does is at most one over their number (`programStart_right_le`): for a triple whose answer is
neither `a` nor `b` nor `c`, at most `1 / 94` (`programStart_question_le`).

For the tokens in the window the names say nothing: the last one has its own row in the stream.
`StartShare` adds up the triples: before training the expected share of right answers is at most
`3 / 97 + 1 / 94`.

After an update this argument is gone, for the training knows the names of the tokens from the task.
-/

@[expose] public section

open MeasureTheory Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Landscape.Neural (analyticAt_parameter analyticAt_silu silu)

variable {shape : Shape} {length : ℕ} {activation : ℝ → ℝ}

theorem isOpen_rightOn (smooth : ∀ value, AnalyticAt ℝ activation value)
    (lesson : Lesson shape length) :
    IsOpen {weights : Weights shape | RightOn activation weights lesson} := by
  have logit (token : Token shape.toShape) : Continuous fun weights : Weights shape =>
      lessonLogits activation weights lesson token :=
    (continuous_iff_continuousAt.2 fun point : EuclideanSpace ℝ (Coordinate shape) =>
      (analyticAt_logitsWith smooth (analyticAt_parameter · point) lesson.tokens
        (Fin.last length) token).continuousAt).comp (PiLp.continuous_toLp 2 _)
  simp only [RightOn, Set.ofPred_forall]
  exact isOpen_iInter_of_finite fun token => isOpen_iInter_of_finite fun _ =>
    isOpen_lt (logit token) (logit _)

/-- The tokens that do not stand in a window. -/
def absentTokens (lesson : Lesson shape length) : Finset (Token shape.toShape) :=
  Finset.univ.filter fun token => ∀ place, lesson.tokens place ≠ token

/-- **Before the first update every token that is not in the window has the same chance to get the
largest logit**, so the chance of the asked one is at most one over their number. -/
theorem programStart_right_le (smooth : ∀ value, AnalyticAt ℝ activation value)
    {lesson : Lesson shape length} (absent : lesson.right ∈ absentTokens lesson) :
    programStart shape {weights | RightOn activation weights lesson} ≤
      1 / (absentTokens lesson).card := by
  let event (token : Token shape.toShape) : Set (Weights shape) :=
    {weights | RightOn activation weights ⟨lesson.tokens, token⟩}
  have equal (token : Token shape.toShape) (outside : token ∈ absentTokens lesson) :
      programStart shape (event token) = programStart shape (event lesson.right) := by
    have moved : (⟨lesson.tokens, token⟩ : Lesson shape length) =
        lesson.renamed (Equiv.swap lesson.right token) := by
      refine (Lesson.mk.injEq _ _ _ _).mpr ⟨funext fun place => ?_, ?_⟩
      · exact (Equiv.swap_apply_of_ne_of_ne ((Finset.mem_filter.1 absent).2 place)
          ((Finset.mem_filter.1 outside).2 place)).symm
      · exact (Equiv.swap_apply_left _ _).symm
    rw [← (measurePreserving_renamed (Equiv.swap lesson.right token)).measure_preimage_equiv]
    refine congrArg (programStart shape) (Set.ext fun weights => ?_)
    simp only [event, moved, Set.mem_preimage, Set.mem_ofPred_eq, renamedEquiv_apply,
      rightOn_renamed]
  have disjoint (one other : Token shape.toShape) (different : one ≠ other) :
      Disjoint (event one) (event other) :=
    Set.disjoint_left.2 fun weights first second =>
      lt_asymm (first other different.symm) (second one different)
  have total : ∑ token ∈ absentTokens lesson, programStart shape (event token) ≤ 1 :=
    (measure_biUnion_finset (fun one _ other _ => disjoint one other) fun token _ =>
      (isOpen_rightOn smooth ⟨lesson.tokens, token⟩).measurableSet).symm.trans_le
        (measure_univ (μ := programStart shape) ▸ measure_mono (Set.subset_univ _))
  rw [Finset.sum_congr rfl equal, Finset.sum_const, nsmul_eq_mul, mul_comm] at total
  exact (ENNReal.le_div_iff_mul_le (.inl (Nat.cast_ne_zero.2
    (Finset.card_ne_zero_of_mem absent))) (.inl (ENNReal.natCast_ne_top _))).2 total

/-- A window of three tokens leaves at least `94` of the `97` out. -/
theorem card_absentTokens_ge (lesson : Lesson (divisionShape shape) 2) :
    94 ≤ (absentTokens lesson).card := by
  have inside : (absentTokens lesson)ᶜ ⊆ Finset.univ.image lesson.tokens := by
    intro token out
    simp only [absentTokens, Finset.mem_compl, Finset.mem_filter, Finset.mem_univ, true_and,
      not_forall, not_not] at out
    exact Finset.mem_image.2 (out.imp fun place same => ⟨Finset.mem_univ _, same⟩)
  have few : (absentTokens lesson)ᶜ.card ≤ 3 :=
    (Finset.card_le_card inside).trans (Finset.card_image_le.trans_eq (Finset.card_fin 3))
  have all : Fintype.card (Token (divisionShape shape).toShape) = 97 := Fintype.card_fin 97
  rw [Finset.card_compl, all] at few
  omega

/-- The answer of the triple is one of its own numbers. -/
def AnswerInWindow (question : Question) : Prop :=
  answer question = question.2 ∨ answer question = question.1.1 ∨
    answer question = (question.1.2 : ZMod 97)

/-- **Before the first update a triple whose answer is not one of its numbers is answered right with
a chance of at most `1 / 94`.** -/
theorem programStart_question_le (smooth : ∀ value, AnalyticAt ℝ activation value)
    {question : Question} (outside : ¬ AnswerInWindow question) :
    programStart (divisionShape shape)
      {weights | RightOn activation weights (questionLesson answer question)} ≤ 1 / 94 := by
  have absent : (questionLesson (shape := shape) answer question).right ∈
      absentTokens (questionLesson answer question) := by
    refine Finset.mem_filter.2 ⟨Finset.mem_univ _, fun place same => outside ?_⟩
    fin_cases place
    · exact .inr (.inl (residueToken_injective (shape := shape) same.symm))
    · exact .inr (.inr (residueToken_injective (shape := shape) same.symm))
    · exact .inl (residueToken_injective (shape := shape) same.symm)
  refine (programStart_right_le smooth absent).trans (ENNReal.div_le_div_left ?_ 1)
  exact_mod_cast card_absentTokens_ge (questionLesson (shape := shape) answer question)

instance : DecidablePred AnswerInWindow := fun _ => inferInstanceAs (Decidable (_ ∨ _ ∨ _))

/-! The witnesses: SiLU at the recorded shape, the window `0, 1, 2` asked for `3`, and the triple
`(1, 1, 1)` with the answer `2`. -/

example := isOpen_rightOn (shape := trainedShape) analyticAt_silu ⟨![0, 1, 2], 3⟩

example := programStart_right_le (shape := trainedShape) analyticAt_silu
  (lesson := (⟨![0, 1, 2], 3⟩ : Lesson trainedShape 2))
  (Finset.mem_filter.2 ⟨Finset.mem_univ _, by decide⟩)

attribute [local instance] fact97 in
example := programStart_question_le (shape := trainedShape) analyticAt_silu
  (question := ((1, 1), 1)) (by
    simp only [AnswerInWindow, answer, Units.val_one, div_one]
    decide)

end Transformer.CapriMilli.Renaming
