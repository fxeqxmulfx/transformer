module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.Defs
public import Transformer.Grokking.FlatSpectrum.Training.CharacterCode

/-!
# A table near a positive multiple of the answers answers every question

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`.
Two of the 97 answers have codewords at the distance at least `2 sin (π/97)`
(`two_mul_sin_le_norm_sub`), the side of the regular 97-gon. If the entry of a question is within
`size · sin (π/97)` of `size · ψ(answer)`, half of that side at the scale `size`, the right
candidate has the strictly largest score (`answers_of_norm_sub_lt_mul_sin`).

Answering is unchanged by a positive factor (`answers_smul_of_pos_iff`), and it is an open
condition: a sequence of tables that converges to one that answers every question answers every
question from some step on (`eventually_forall_answers`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Filter Topology Transformer.Grokking.FlatSpectrum.Training
open scoped ComplexConjugate

lemma sin_pi_div_pos : 0 < Real.sin (Real.pi / 97) :=
  Real.sin_pos_of_pos_of_lt_pi (by positivity) (by linarith [Real.pi_pos])

/-- **The codewords of two answers are at least the side of the 97-gon apart**:
`2 sin (π/97) ≤ |ψ(first) − ψ(second)|`. -/
lemma two_mul_sin_le_norm_sub {first second : ZMod 97} (different : second ≠ first) :
    2 * Real.sin (Real.pi / 97) ≤ ‖(ZMod.stdAddChar first : ℂ) - ZMod.stdAddChar second‖ := by
  have apart := (isMirroredCode_stdAddChar (p := 97) (by norm_num)).2.1 first second different
  have double : Real.cos (2 * Real.pi / (97 : ℕ)) = 2 * Real.cos (Real.pi / 97) ^ 2 - 1 := by
    rw [← Real.cos_two_mul]
    congr 1
    push_cast
    ring
  rw [double] at apart
  refine le_of_sq_le_sq ?_ (norm_nonneg _)
  linarith [Real.sin_sq_add_cos_sq (Real.pi / 97)]

example := two_mul_sin_le_norm_sub (first := 0) (second := 1) (by decide)

/-- The score of the label minus the score of a candidate, at an entry `size · ψ(label) + rest`:
half the squared distance of the two codewords for `size`, and the reading of `rest`. -/
lemma score_sub_score (entry : ℂ) (size : ℝ) (label candidate : ZMod 97) :
    score entry label - score entry candidate =
      size * (‖(ZMod.stdAddChar label : ℂ) - ZMod.stdAddChar candidate‖ ^ 2 / 2) +
        (conj ((ZMod.stdAddChar label : ℂ) - ZMod.stdAddChar candidate) *
          (entry - size * ZMod.stdAddChar label)).re := by
  have unit_label : ‖(ZMod.stdAddChar label : ℂ)‖ = 1 := AddChar.norm_apply _ _
  have unit_candidate : ‖(ZMod.stdAddChar candidate : ℂ)‖ = 1 := AddChar.norm_apply _ _
  simp only [score, Complex.star_def]
  generalize (ZMod.stdAddChar label : ℂ) = right at *
  generalize (ZMod.stdAddChar candidate : ℂ) = wrong at *
  have right_sq : right.re * right.re + right.im * right.im = 1 := by
    rw [← Complex.normSq_apply, ← Complex.sq_norm, unit_label, one_pow]
  have wrong_sq : wrong.re * wrong.re + wrong.im * wrong.im = 1 := by
    rw [← Complex.normSq_apply, ← Complex.sq_norm, unit_candidate, one_pow]
  rw [Complex.sq_norm, Complex.normSq_apply]
  simp only [Complex.mul_re, Complex.sub_re, Complex.sub_im, Complex.conj_re, Complex.conj_im,
    Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, map_sub]
  linear_combination (size / 2) * right_sq - (size / 2) * wrong_sq

/-- **An entry within half a side of the scaled codeword is read correctly**: if
`|X(pair, summand) − size · ψ(answer)| < size · sin (π/97)`, the right candidate has the strictly
largest score. -/
theorem answers_of_norm_sub_lt_mul_sin {X : Matrix Pair (ZMod 97) ℂ} {question : Question}
    {size : ℝ} (close : ‖X question.1 question.2 - size * ZMod.stdAddChar (answer question)‖ <
      size * Real.sin (Real.pi / 97)) : Answers X question := by
  intro candidate different
  have size_pos : 0 < size :=
    pos_of_mul_pos_left ((norm_nonneg _).trans_lt close) sin_pi_div_pos.le
  have distance_ge := two_mul_sin_le_norm_sub different
  have expansion := score_sub_score (X question.1 question.2) size (answer question) candidate
  have reading := neg_le_of_abs_le ((Complex.abs_re_le_norm
    (conj ((ZMod.stdAddChar (answer question) : ℂ) - ZMod.stdAddChar candidate) *
      (X question.1 question.2 - size * ZMod.stdAddChar (answer question)))).trans_eq
        ((norm_mul _ _).trans (by rw [Complex.norm_conj])))
  generalize ‖(ZMod.stdAddChar (answer question) : ℂ) - ZMod.stdAddChar candidate‖ = distance
    at *
  have distance_pos : 0 < distance := by linarith [sin_pi_div_pos]
  have room : ‖X question.1 question.2 - size * ZMod.stdAddChar (answer question)‖ <
      size * (distance / 2) :=
    close.trans_le (mul_le_mul_of_nonneg_left (by linarith) size_pos.le)
  have positive := mul_lt_mul_of_pos_left room distance_pos
  refine sub_pos.mp ?_
  rw [expansion]
  linarith

/-- The table of the answers is read correctly at every question. -/
example (question : Question) : Answers answerKernel question :=
  answers_of_norm_sub_lt_mul_sin (size := 1) (by
    simpa [answerKernel] using sin_pi_div_pos)

/-- **Answering does not depend on the scale**: a positive factor changes no comparison. -/
theorem answers_smul_of_pos_iff {factor : ℝ} (factor_pos : 0 < factor)
    {X : Matrix Pair (ZMod 97) ℂ} {question : Question} :
    Answers (factor • X) question ↔ Answers X question := by
  have score_smul : ∀ candidate, score ((factor • X) question.1 question.2) candidate =
      factor * score (X question.1 question.2) candidate := fun candidate => by
    rw [score, score, Matrix.smul_apply, Complex.real_smul, mul_left_comm, Complex.re_ofReal_mul]
  simp only [Answers, score_smul, mul_lt_mul_iff_right₀ factor_pos]

example := answers_smul_of_pos_iff two_pos (X := answerKernel) (question := ((0, 1), 0))

/-- A score is continuous in the entry. -/
lemma continuous_score (candidate : ZMod 97) : Continuous fun entry => score entry candidate :=
  Complex.continuous_re.comp (continuous_const.mul continuous_id)

/-- **Answering every question is an open condition**: tables that converge to one that answers
every question answer every question from some step on. -/
theorem eventually_forall_answers {ι : Type*} {steps : Filter ι}
    {tables : ι → Matrix Pair (ZMod 97) ℂ} {limit : Matrix Pair (ZMod 97) ℂ}
    (converges : Tendsto tables steps (𝓝 limit))
    (answers : ∀ question, Answers limit question) :
    ∀ᶠ step in steps, ∀ question, Answers (tables step) question := by
  refine eventually_all.mpr fun question => eventually_all.mpr fun candidate => ?_
  by_cases different : candidate = answer question
  · exact Eventually.of_forall fun step wrong => absurd different wrong
  · have entry := tendsto_pi_nhds.mp (tendsto_pi_nhds.mp converges question.1) question.2
    filter_upwards [(((continuous_score candidate).tendsto _).comp entry).eventually_lt
      (((continuous_score (answer question)).tendsto _).comp entry)
      (answers question candidate different)] with step less _
    exact less

example := eventually_forall_answers (steps := atTop) (tables := fun _ : ℕ => answerKernel)
  tendsto_const_nhds fun question => answers_of_norm_sub_lt_mul_sin (size := 1) (by
    simpa [answerKernel] using sin_pi_div_pos)

end Transformer.Grokking.FlatSpectrum.DivisionSum
