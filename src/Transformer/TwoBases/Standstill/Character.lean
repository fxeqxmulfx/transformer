module

public import Transformer.TwoBases.Gauss
public import Transformer.TwoBases.Standstill.Way

/-!
# The signal of one character and one wave is a Gauss sum

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*, for the network of
`Network`.

One way through the network reads `a` and `b` in a Dirichlet character, and `c` and the candidate in
an additive wave. Each of these parts has the size `1` and adds up to `0`.

* `sum_missed_wayTable`: what such a way holds of what the guess of the standstill misses is the
  Gauss sum of the character and the wave. Its size is `√97` for each of the 95 · 96 choices
  (`norm_gaussSum`).
* `modePhase` turns it to a positive number.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset
open scoped ComplexConjugate
open Transformer.DirichletClocks (chi chi_div chi_zero norm_chi)
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer fact97)

attribute [local instance] fact97

/-- The part of `a`: a character, of size `1`. -/
noncomputable def characterPart (character : ZMod 96) (number : ZMod 97) : ℂ :=
  chi character number / (√96 : ℝ)

/-- The part of the candidate: a wave, of size `1`. -/
noncomputable def wavePart (wave : ZMod 97) (number : ZMod 97) : ℂ :=
  addWave wave number / (√97 : ℝ)

/-- The turn that makes the signal of the mode a positive number. -/
noncomputable def modePhase (character : ZMod 96) (wave : ZMod 97) : ℂ :=
  conj (gaussSum (chi character) (addWave wave)) / (√97 : ℝ)

variable {character : ZMod 96} {wave : ZMod 97}

lemma partSize_characterPart (character : ZMod 96) : partSize (characterPart character) = 1 := by
  have single (number : ZMod 97) : ‖characterPart character number‖ ^ 2 =
      if number = 0 then 0 else 1 / 96 := by
    by_cases zero : number = 0
    · simp [characterPart, zero, chi_zero]
    · rw [characterPart, norm_div, norm_chi character zero, div_pow, Complex.norm_real,
        Real.norm_eq_abs, sq_abs, Real.sq_sqrt (by norm_num), ite_eq_right zero, one_pow]
  rw [partSize, sum_congr rfl fun number _ => single number, sum_ite_card]
  norm_num

lemma norm_wavePart_sq (wave number : ZMod 97) : ‖wavePart wave number‖ ^ 2 = 1 / 97 := by
  rw [wavePart, norm_div, AddChar.norm_apply, div_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs,
    Real.sq_sqrt (by norm_num), one_pow]

lemma partSize_wavePart (wave : ZMod 97) : partSize (wavePart wave) = 1 := by
  rw [partSize, sum_congr rfl fun number _ => norm_wavePart_sq wave number, sum_const, card_univ,
    ZMod.card]
  norm_num

/-- The conjugate of a part has the same size. -/
lemma partSize_conj {index : Type*} [Fintype index] (part : index → ℂ) :
    partSize (fun place => conj (part place)) = partSize part := by
  simp only [partSize, RCLike.norm_conj]

/-- The sum over the nonzero numbers, of a function that is `0` at `0`. -/
lemma sum_units {F M : Type*} [Field F] [Fintype F] [DecidableEq F] [Fintype Fˣ] [AddCommGroup M]
    {function : F → M} (zero : function 0 = 0) :
    ∑ number : Fˣ, function number = ∑ number, function number := by
  rw [← add_sum_erase univ function (mem_univ 0), zero, zero_add]
  refine sum_bij (fun number _ => (number : F)) (fun number _ => mem_erase.2
    ⟨number.ne_zero, mem_univ _⟩) (fun _ _ _ _ same => Units.ext same)
      (fun number member => ⟨Units.mk0 number (ne_of_mem_erase member), mem_univ _, rfl⟩)
        fun _ _ => rfl

lemma partSize_denominator (character : ZMod 96) :
    partSize (fun number : (ZMod 97)ˣ => conj (characterPart character number)) = 1 := by
  rw [← partSize_characterPart character, partSize, partSize]
  simp only [RCLike.norm_conj]
  rw [sum_units (function := fun number => ‖characterPart character number‖ ^ 2)]
  simp [characterPart, chi_zero]

lemma norm_modePhase (character_ne : character ≠ 0) (wave_ne : wave ≠ 0) :
    ‖modePhase character wave‖ = 1 := by
  rw [modePhase, norm_div, RCLike.norm_conj, norm_gaussSum character_ne wave_ne, Complex.norm_real,
    Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _), div_self (by positivity)]


/-- The parts of the mode add up to `0`: a character over `a` and over `b`, a wave over `c`. -/
lemma sum_characterPart (character_ne : character ≠ 0) :
    ∑ number, characterPart character number = 0 := by
  simp only [characterPart, ← sum_div]
  rw [MulChar.sum_eq_zero_of_ne_one (chi_ne_one character_ne), zero_div]

lemma sum_denominator (character_ne : character ≠ 0) :
    ∑ number : (ZMod 97)ˣ, conj (characterPart character number) = 0 := by
  rw [sum_units (function := fun number => conj (characterPart character number)) (by
    simp [characterPart, chi_zero]), ← map_sum, sum_characterPart character_ne, map_zero]

lemma sum_wavePart (wave_ne : wave ≠ 0) : ∑ number, conj (wavePart wave number) = 0 := by
  have nothing : ∑ number, addWave wave number = 0 := by
    simp_rw [addWave_apply, mul_comm wave]
    rw [AddChar.sum_mulShift wave (ZMod.isPrimitive_stdAddChar 97)]
    simp [wave_ne]
  rw [← map_sum]
  simp only [wavePart, ← sum_div]
  rw [nothing, zero_div, map_zero]

/-- One way that reads the quotient in a character and adds `c` in a wave holds a Gauss sum. -/
lemma sum_missed_wayTable (character_ne : character ≠ 0) (wave : ZMod 97) :
    ∑ question, ∑ candidate, (missed question candidate : ℂ) * wayTable (characterPart character)
      (fun number => conj (characterPart character number))
        (fun number => conj (wavePart wave number))
        (wavePart wave) (question, candidate) = gaussSum (chi character) (addWave wave) := by
  have squares : ((√96 : ℝ) : ℂ) * (√96 : ℝ) = 96 ∧ ((√97 : ℝ) : ℂ) * (√97 : ℝ) = 97 := by
    constructor <;> rw [← Complex.ofReal_mul, Real.mul_self_sqrt (by norm_num)] <;> norm_num
  have labels (first : ZMod 97) (second : (ZMod 97)ˣ) (third : ZMod 97) :
      ∑ candidate, (label ((first, second), third) candidate : ℂ) *
        ((characterPart character first * wavePart wave candidate) *
          (conj (characterPart character second) * conj (wavePart wave third))) =
        chi character (first / second) * addWave wave (first / second) / (96 * 97) := by
    have turn := addWave_mul_conj wave (first / (second : ZMod 97) + third) third
    rw [add_sub_cancel_right] at turn
    have cast (candidate : ZMod 97) : (label ((first, second), third) candidate : ℂ) =
        if candidate = first / (second : ZMod 97) + third then 1 else 0 := by
      unfold label answer
      split_ifs <;> simp
    simp only [cast, ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ, ite_true]
    rw [← turn, chi_div, ← squares.1, ← squares.2]
    simp only [characterPart, wavePart, map_div₀, Complex.conj_ofReal]
    ring
  have guesses (first : ZMod 97) : ∑ second : (ZMod 97)ˣ, ∑ third, ∑ candidate,
      (guess ((first, second), third) candidate : ℂ) *
        ((characterPart character first * wavePart wave candidate) *
          (conj (characterPart character second) * conj (wavePart wave third))) = 0 := by
    have term (second : (ZMod 97)ˣ) (third candidate : ZMod 97) :
        (guess ((first, second), third) candidate : ℂ) *
          ((characterPart character first * wavePart wave candidate) *
            (conj (characterPart character second) * conj (wavePart wave third))) =
          conj (characterPart character second) * ((guess ((first, 1), third) candidate : ℂ) *
            (characterPart character first * wavePart wave candidate * conj
              (wavePart wave third))) := by
      change (guess ((first, 1), third) candidate : ℂ) * _ = _
      ring
    simp only [term, ← mul_sum, ← sum_mul]
    rw [sum_denominator character_ne, zero_mul]
  have row (first : ZMod 97) : ∑ second : (ZMod 97)ˣ, ∑ third, ∑ candidate,
      (missed ((first, second), third) candidate : ℂ) * wayTable (characterPart character)
        (fun number => conj (characterPart character number))
          (fun number => conj (wavePart wave number)) (wavePart wave)
            (((first, second), third), candidate) =
      ∑ second : (ZMod 97)ˣ,
        chi character (first / second) * addWave wave (first / second) / 96 := by
    have single (second : (ZMod 97)ˣ) (third : ZMod 97) : ∑ candidate,
        (missed ((first, second), third) candidate : ℂ) * wayTable (characterPart character)
          (fun number => conj (characterPart character number))
            (fun number => conj (wavePart wave number)) (wavePart wave)
              (((first, second), third), candidate) =
        chi character (first / second) * addWave wave (first / second) / (96 * 97) -
          ∑ candidate, (guess ((first, second), third) candidate : ℂ) *
            ((characterPart character first * wavePart wave candidate) *
              (conj (characterPart character second) * conj (wavePart wave third))) := by
      rw [← labels first second third, ← sum_sub_distrib]
      refine sum_congr rfl fun candidate _ => ?_
      simp only [missed, wayTable, Complex.ofReal_sub, sub_mul]
    simp only [single, sum_sub_distrib]
    rw [guesses first, sub_zero]
    refine sum_congr rfl fun second _ => ?_
    rw [sum_const, card_univ, ZMod.card, nsmul_eq_mul]
    push_cast
    ring
  have column (second : (ZMod 97)ˣ) :
      ∑ first : ZMod 97, chi character (first / second) * addWave wave (first / second) / 96 =
        gaussSum (chi character) (addWave wave) / 96 := by
    rw [← sum_div]
    exact congrArg (· / 96) (Equiv.sum_comp (Equiv.divRight₀ (second : ZMod 97) second.ne_zero)
      fun quotient => chi character quotient * addWave wave quotient)
  rw [sum_question, sum_congr rfl fun first _ => row first, sum_comm,
    sum_congr rfl fun second _ => column second, sum_const, card_univ, card_units, nsmul_eq_mul]
  push_cast
  ring

example := sum_missed_wayTable (character := 1) (by decide) 1

end Transformer.TwoBases.Standstill
