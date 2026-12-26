module

public import Transformer.TwoBases.SelfFound.JointQuiet
public import Transformer.TwoBases.SelfFound.JointTableScores

/-!
# What a network with one wave and a table answers

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `PicksFirst`: the network gives a value the strictly largest score.
* `picksFirst_table`: one wave is enough for this. The table answers every question with a
  denominator in it right when the product of the scales is positive, and off by `shift` when the
  product has the phase of the wave at `shift`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

/-- The network gives this value the strictly largest score of all candidates. -/
def PicksFirst (weights : AllWeights k l) (question : Question) (value : ZMod 97) : Prop :=
  ∀ candidate ≠ value,
    (jointScores weights question candidate).re < (jointScores weights question value).re

/-- A network picks one value at most. -/
lemma PicksFirst.unique {weights : AllWeights k l} {question : Question} {value other : ZMod 97}
    (first : PicksFirst weights question value) (second : PicksFirst weights question other) :
    value = other := by
  by_contra differs
  exact (first other (Ne.symm differs)).asymm (second value differs)

lemma eventually_picksFirst {weights : AllWeights k l} {question : Question} {value : ZMod 97}
    (picks : PicksFirst weights question value) :
    ∀ᶠ other in 𝓝 weights, PicksFirst other question value := by
  refine eventually_all.mpr fun candidate => ?_
  by_cases h : candidate = value
  · exact Eventually.of_forall fun _ differs => absurd h differs
  · have score (candidate : ZMod 97) : Continuous fun weights : AllWeights k l =>
        (jointScores weights question candidate).re :=
      Complex.continuous_re.comp (contDiff_jointScores question candidate).continuous
    exact (((score candidate).tendsto weights).eventually_lt ((score value).tendsto weights)
      (picks candidate h)).mono fun _ less _ => less

/-- A wave that is not constant has its largest real part at `0` alone. -/
lemma re_wave_lt_one {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1) {x : ZMod 97}
    (x_ne : x ≠ 0) : (wave x).re < 1 := by
  refine lt_of_le_of_ne ((Complex.re_le_norm _).trans_eq (AddChar.norm_apply _ _)) fun top => ?_
  have one : wave x = 1 := by
    have norm := AddChar.norm_apply wave x
    have square := Complex.normSq_eq_norm_sq (wave x)
    rw [norm, Complex.normSq_apply, top] at square
    refine Complex.ext top ?_
    rw [Complex.one_im]
    nlinarith
  refine wave_ne (DFunLike.ext _ _ fun y => ?_)
  have multiple : y = (y / x).val • x := by
    rw [nsmul_eq_mul, ZMod.natCast_val, ZMod.cast_id, div_mul_cancel₀ _ x_ne]
  rw [multiple, AddChar.map_nsmul_eq_pow, one, one_pow, one_apply]

variable {living : Finset (ZMod 97)ˣ} {wave : AddChar (ZMod 97) ℂ} {place : living ↪ k} {unit : l}

/-- **One wave is enough to answer**: with the phase of the wave at `shift` in the product of the
scales, every question with a denominator in the table gets the answer `a / b + c + shift`. -/
theorem picksFirst_table (wave_ne : wave ≠ 1) {first second : Fin 3 → ℂ} {size : ℝ}
    (size_pos : 0 < size) {shift : ZMod 97} (phase : strength first second = size * wave shift)
    {question : Question} (listed : question.1.2 ∈ living) :
    PicksFirst (tableNetwork wave place unit first second) question (answer question + shift) := by
  have score (candidate : ZMod 97) :
      (jointScores (tableNetwork wave place unit first second) question candidate).re =
        size * (√97)⁻¹ ^ 3 * (wave (answer question + shift - candidate)).re := by
    rw [jointScores_tableNetwork, ite_eq_left listed, phase]
    have h : (size : ℂ) * wave shift *
        (((√97 : ℝ) : ℂ)⁻¹ ^ 3 * wave (answer question - candidate)) =
        ((size * (√97)⁻¹ ^ 3 : ℝ) : ℂ) * wave (answer question + shift - candidate) := by
      rw [show answer question + shift - candidate = shift + (answer question - candidate) by ring,
        AddChar.map_add_eq_mul]
      push_cast
      ring
    rw [h, Complex.re_ofReal_mul]
  intro candidate differs
  rw [score, score, sub_self, AddChar.map_zero_eq_one, Complex.one_re]
  exact mul_lt_mul_of_pos_left (re_wave_lt_one wave_ne (sub_ne_zero.mpr differs.symm))
    (by positivity)

/-- Denominators that are not in the table get no score at all. -/
lemma jointScores_table_of_notMem (first second : Fin 3 → ℂ) {question : Question}
    (unlisted : question.1.2 ∉ living) (candidate : ZMod 97) :
    jointScores (tableNetwork wave place unit first second) question candidate = 0 := by
  rw [jointScores_tableNetwork, ite_eq_right unlisted]

/-- The first wave with a table of the denominator `1` and all scales equal to `1` answers
`a / 1 + c` right. -/
example (a c : ZMod 97) := picksFirst_table (k := ({1} : Finset (ZMod 97)ˣ)) (l := Unit)
  (living := {1}) (place := Function.Embedding.refl _) (unit := ()) stdAddChar_ne
  (first := fun _ => 1) (second := fun _ => 1) (size := 1) one_pos (shift := 0)
  (by simp [strength]) (question := ((a, 1), c)) (mem_singleton_self _)

end Transformer.TwoBases.SelfFound
