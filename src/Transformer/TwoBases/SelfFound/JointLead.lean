module

public import Transformer.TwoBases.SelfFound.JointAnswers
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

/-!
# By how much one wave gives the right answer the largest score

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `score_and_lead_table`: with one wave and a table at rest every score has a size below `1 / 97`,
  where the label asks for `1`, and the right answer leads the next candidate by less than
  `2.2 / 10 ^ 5`.
* `eventually_answers_table`, `eventually_faint_table`, `eventually_silent_table`: what networks
  near this one answer.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

/-- The real part of the first wave at `1` is nearly `1`. -/
lemma re_stdAddChar_one : 1 - (2 * Real.pi / 97) ^ 2 / 2 ≤
    (ZMod.stdAddChar (1 : ZMod 97)).re := by
  have value : ZMod.stdAddChar (1 : ZMod 97) = Complex.exp (((2 * Real.pi / 97 : ℝ) : ℂ) *
      Complex.I) := by
    have h := ZMod.stdAddChar_coe (N := 97) 1
    rw [Int.cast_one] at h
    rw [h]
    congr 1
    push_cast
    ring
  rw [value, Complex.exp_ofReal_mul_I_re]
  exact Real.one_sub_sq_div_two_le_cos

/-- Every wave that is not constant takes the value of the first wave at `1`, and not at `0`. -/
lemma exists_wave_eq {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1) :
    ∃ x ≠ 0, wave x = ZMod.stdAddChar (1 : ZMod 97) := by
  have injective := AddChar.to_mulShift_inj_of_isPrimitive (ZMod.isPrimitive_stdAddChar 97)
  obtain ⟨frequency, rfl⟩ := ((Fintype.bijective_iff_injective_and_card _).mpr
    ⟨injective, AddChar.card_eq.symm⟩).surjective wave
  have frequency_ne : frequency ≠ 0 := fun zero => wave_ne (by rw [zero, AddChar.mulShift_zero])
  refine ⟨frequency⁻¹, inv_ne_zero frequency_ne, ?_⟩
  rw [AddChar.mulShift_apply, mul_inv_cancel₀ frequency_ne]

variable {k l : Type*} [Fintype k] [Fintype l] {living : Finset (ZMod 97)ˣ}
  {wave : AddChar (ZMod 97) ℂ} {place : living ↪ k} {unit : l}

/-- **One wave ranks the right answer first by very little.** When the product of the scales is
positive and below `√97`, as it is at rest (`scales_of_critical`), every score is below `1 / 97` in
size, and some wrong candidate comes within `2.2 / 10 ^ 5` of the right one. -/
theorem score_and_lead_table (wave_ne : wave ≠ 1) {first second : Fin 3 → ℂ} {size : ℝ}
    (size_nonneg : 0 ≤ size) (size_lt : size < √97) (product : strength first second = (size : ℂ))
    (question : Question) :
    (∀ candidate, ‖jointScores (tableNetwork wave place unit first second) question candidate‖ <
      1 / 97) ∧
    ∃ candidate ≠ answer question,
      (jointScores (tableNetwork wave place unit first second) question (answer question)).re -
        (jointScores (tableNetwork wave place unit first second) question candidate).re <
          2.2 / 10 ^ 5 := by
  set level : ℝ := size * (√97)⁻¹ ^ 3 with hlevel
  have level_nonneg : 0 ≤ level := by positivity
  have level_lt : level < 1 / 97 := by
    have root_pos : 0 < √(97 : ℝ) := by positivity
    calc level < √97 * (√97)⁻¹ ^ 3 := mul_lt_mul_of_pos_right size_lt (by positivity)
      _ = (√97 ^ 2)⁻¹ := by field_simp
      _ = 1 / 97 := by rw [Real.sq_sqrt (by norm_num), one_div]
  have score (candidate : ZMod 97) :
      jointScores (tableNetwork wave place unit first second) question candidate =
        if question.1.2 ∈ living then (level : ℂ) * wave (answer question - candidate) else 0 := by
    rw [jointScores_tableNetwork, product]
    refine if_congr Iff.rfl ?_ rfl
    rw [hlevel]
    push_cast
    ring
  refine ⟨fun candidate => ?_, ?_⟩
  · rw [score]
    split_ifs
    · rwa [norm_mul, AddChar.norm_apply, mul_one, Complex.norm_real,
        Real.norm_of_nonneg level_nonneg]
    · norm_num
  · obtain ⟨step, step_ne, value⟩ := exists_wave_eq wave_ne
    refine ⟨answer question - step, by simpa using step_ne, ?_⟩
    rw [score, score, sub_self, sub_sub_cancel, AddChar.map_zero_eq_one, mul_one, value]
    split_ifs
    · rw [Complex.re_ofReal_mul, Complex.ofReal_re]
      have near := re_stdAddChar_one
      have pi := Real.pi_lt_d2
      have angle : (2 * Real.pi / 97) ^ 2 / 2 < 2.12 / 10 ^ 3 := by nlinarith [Real.pi_pos]
      nlinarith
    · norm_num

/-- Near a table whose product of scales has the phase of the wave at `shift` all questions of the
table are answered, off by `shift`. -/
lemma eventually_answers_table (wave_ne : wave ≠ 1) {first second : Fin 3 → ℂ} {size : ℝ}
    (size_pos : 0 < size) {shift : ZMod 97} (phase : strength first second = size * wave shift) :
    ∀ᶠ weights in 𝓝 (tableNetwork wave place unit first second), ∀ question : Question,
      question.1.2 ∈ living → PicksFirst weights question (answer question + shift) := by
  refine eventually_all.mpr fun question => ?_
  by_cases listed : question.1.2 ∈ living
  · exact (eventually_picksFirst (picksFirst_table wave_ne size_pos phase listed)).mono
      fun _ h _ => h
  · exact Eventually.of_forall fun _ h => absurd h listed

/-- Near a table at rest the scores and the lead of the right answer are as small as there. -/
lemma eventually_faint_table (wave_ne : wave ≠ 1) {first second : Fin 3 → ℂ} {size : ℝ}
    (size_nonneg : 0 ≤ size) (size_lt : size < √97) (product : strength first second = (size : ℂ)) :
    ∀ᶠ weights in 𝓝 (tableNetwork wave place unit first second), ∀ question : Question,
      (∀ candidate, ‖jointScores weights question candidate‖ < 1 / 97) ∧
      ∃ candidate ≠ answer question, (jointScores weights question (answer question)).re -
        (jointScores weights question candidate).re < 2.2 / 10 ^ 5 := by
  refine eventually_all.mpr fun question => ?_
  obtain ⟨small, candidate, differs, lead⟩ := score_and_lead_table (place := place) (unit := unit)
    wave_ne size_nonneg size_lt product question
  have continuous (candidate) :=
    (contDiff_jointScores (k := k) (l := l) question candidate).continuous
  refine (eventually_all.mpr fun candidate =>
    ((continuous candidate).norm.tendsto _).eventually_lt_const (small candidate)).and ?_
  exact ((((Complex.continuous_re.comp (continuous (answer question))).sub
    (Complex.continuous_re.comp (continuous candidate))).tendsto _).eventually_lt_const lead).mono
      fun _ h => ⟨candidate, differs, h⟩

/-- Near a table the scores of all other denominators are small. -/
lemma eventually_silent_table (first second : Fin 3 → ℂ) {tolerance : ℝ}
    (tolerance_pos : 0 < tolerance) :
    ∀ᶠ weights in 𝓝 (tableNetwork wave place unit first second), ∀ question : Question,
      question.1.2 ∉ living → ∀ candidate,
        ‖jointScores weights question candidate‖ < tolerance := by
  refine eventually_all.mpr fun question => ?_
  by_cases listed : question.1.2 ∈ living
  · exact Eventually.of_forall fun _ h => absurd listed h
  · refine (eventually_all.mpr fun candidate => ?_).mono fun _ h _ => h
    refine ((contDiff_jointScores question candidate).continuous.tendsto _).norm
      |>.eventually_lt_const ?_
    rw [jointScores_table_of_notMem _ _ listed, norm_zero]
    exact tolerance_pos

/-- One wave with a table of the denominator `1` and all scales equal to `1`. -/
example := score_and_lead_table (k := ({1} : Finset (ZMod 97)ˣ)) (l := Unit) (living := {1})
  (place := Function.Embedding.refl _) (unit := ()) stdAddChar_ne (first := fun _ => 1)
  (second := fun _ => 1) (size := 1) zero_le_one (by rw [Real.lt_sqrt] <;> norm_num)
  (by simp [strength])

end Transformer.TwoBases.SelfFound
