module

public import Transformer.TwoBases.Standstill.Character
public import Transformer.TwoBases.TablePrice.RealClock
public import Transformer.TwoBases.TwoRoads.OneUnit
public import Transformer.TwoBases.TwoRoads.Slopes

/-!
# The steepest way into the other road: one wave, read by two rows

Source: `experiments/capri_milli_convergence/tracks/roads.md`, the other road, which divides by a
table of the pairs `(a, b)` and adds by a clock of one additive wave.

`sineWeights wave here`: one unit of the other road has the sine of `a / b` in its table of the
divisions, reads `c` in the cosine and writes the candidate in the sine of one wave. Each part has
the size `1`.

`inner_missedScores_sineWeights`: it holds `√4656` of what the guess of the standstill misses, the
most that any product of the other road with real weights holds. It does so for each of the 96 waves
that are not constant, of which two opposite ones give the same scores up to the sign.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question fact97)
open Transformer.TwoBases.Standstill (card_units missed sum_units)
open Transformer.TwoBases.TablePrice (partOf sum_partOf_sq)

attribute [local instance] fact97

/-- The cosine of a wave. -/
noncomputable def cosine (wave number : ZMod 97) : ℝ := (addWave wave number).re

/-- The sine of a wave. -/
noncomputable def sine (wave number : ZMod 97) : ℝ := (addWave wave number).im

variable {wave : ZMod 97}

lemma sine_zero (wave : ZMod 97) : sine wave 0 = 0 := by
  rw [sine, AddChar.map_zero_eq_one, Complex.one_im]

lemma sine_neg (wave number : ZMod 97) : sine wave (-number) = -sine wave number := by
  rw [sine, AddChar.map_neg_eq_conj, Complex.conj_im]
  rfl

/-- The sine of a sum. -/
lemma sine_add (wave first second : ZMod 97) : sine wave (first + second) =
    sine wave first * cosine wave second + cosine wave first * sine wave second := by
  rw [sine, AddChar.map_add_eq_mul, Complex.mul_im]
  simp only [sine, cosine]
  ring

lemma addWave_ne_zero (wave_ne : wave ≠ 0) : addWave wave ≠ 0 := by
  rw [← AddChar.sum_eq_zero_iff_ne_zero]
  simp_rw [addWave_apply, mul_comm wave]
  rw [AddChar.sum_mulShift wave (ZMod.isPrimitive_stdAddChar 97)]
  simp [wave_ne]

lemma sum_sine (wave_ne : wave ≠ 0) : ∑ number, sine wave number = 0 := by
  have nothing := AddChar.sum_eq_zero_iff_ne_zero.2 (addWave_ne_zero wave_ne)
  simpa only [sine, Complex.im_sum, Complex.zero_im] using congrArg Complex.im nothing

lemma sum_sine_sq (wave_ne : wave ≠ 0) : ∑ number, sine wave number ^ 2 = 97 / 2 := by
  simpa [sine, partOf, ZMod.card] using sum_partOf_sq (G := ZMod 97) (by rw [ZMod.card]; decide)
    (addWave_ne_zero wave_ne) true

lemma sum_cosine_sq (wave_ne : wave ≠ 0) : ∑ number, cosine wave number ^ 2 = 97 / 2 := by
  simpa [cosine, partOf, ZMod.card] using sum_partOf_sq (G := ZMod 97) (by rw [ZMod.card]; decide)
    (addWave_ne_zero wave_ne) false

/-- The cosine and the sine of a wave share nothing, for one is even and the other odd. -/
lemma sum_cosine_mul_sine (wave : ZMod 97) :
    ∑ number, cosine wave number * sine wave number = 0 := by
  have turned := Equiv.sum_comp (Equiv.neg (ZMod 97)) fun number =>
    cosine wave number * sine wave number
  have even (number : ZMod 97) : cosine wave (-number) = cosine wave number := by
    rw [cosine, AddChar.map_neg_eq_conj, Complex.conj_re]
    rfl
  simp only [Equiv.neg_apply, even, sine_neg, mul_neg, sum_neg_distrib] at turned
  linarith

/-- The table of the divisions: the sine of the quotient, of size `1`. -/
noncomputable def sineDivisions (wave : ZMod 97) (pair : Pair) : ℝ :=
  sine wave (pair.1 / (pair.2 : ZMod 97)) / √4656

/-- The row of `c`, of size `1`. -/
noncomputable def cosineSummand (wave number : ZMod 97) : ℝ := cosine wave number / √(97 / 2)

/-- The row of the candidate, of size `1`. -/
noncomputable def sineCandidate (wave number : ZMod 97) : ℝ := sine wave number / √(97 / 2)

lemma realSize_sineDivisions (wave_ne : wave ≠ 0) : realSize (sineDivisions wave) = 1 := by
  refine realSize_div (by norm_num) ?_
  rw [sum_pair_eq fun quotient _ => sine wave quotient ^ 2]
  simp only [sum_const, card_univ, card_units, nsmul_eq_mul, ← mul_sum, sum_sine_sq wave_ne]
  norm_num

lemma realSize_cosineSummand (wave_ne : wave ≠ 0) : realSize (cosineSummand wave) = 1 :=
  realSize_div (by norm_num) (sum_cosine_sq wave_ne)

lemma realSize_sineCandidate (wave_ne : wave ≠ 0) : realSize (sineCandidate wave) = 1 :=
  realSize_div (by norm_num) (sum_sine_sq wave_ne)

variable {l : Type*} [Fintype l] [DecidableEq l]

/-- **The steepest unit of the other road**, for one wave. -/
noncomputable def sineWeights (wave : ZMod 97) (here : l) : OtherWeights l :=
  oneUnit here (sineDivisions wave) (cosineSummand wave) (sineCandidate wave)

lemma otherScores_sineWeights (wave : ZMod 97) (here : l) : otherScores (sineWeights wave here) =
    product otherCut (sineDivisions wave) (cosineSummand wave) (sineCandidate wave) :=
  roadScores_oneUnit _ _ _ _ _

/-- The weights have `partMean 3 = 1`. -/
lemma norm_sq_sineWeights (wave_ne : wave ≠ 0) (here : l) : ‖sineWeights wave here‖ ^ 2 = 3 := by
  rw [sineWeights, norm_sq_oneUnit, realSize_sineDivisions wave_ne, realSize_cosineSummand wave_ne,
    realSize_sineCandidate wave_ne]
  norm_num

/-- The scores have the size `1`. -/
lemma norm_otherScores_sineWeights (wave_ne : wave ≠ 0) (here : l) :
    ‖otherScores (sineWeights wave here)‖ = 1 := by
  rw [otherScores_sineWeights, norm_product, realSize_sineDivisions wave_ne,
    realSize_cosineSummand wave_ne, realSize_sineCandidate wave_ne]
  norm_num

lemma quotientSum_sine (wave quotient : ZMod 97) :
    quotientSum (sineDivisions wave) quotient = 96 / √4656 * sine wave quotient := by
  have term (denominator : (ZMod 97)ˣ) : sineDivisions wave (quotient * denominator, denominator) =
      sine wave quotient / √4656 := by
    rw [sineDivisions, mul_div_cancel_right₀ _ denominator.ne_zero]
  rw [quotientSum, sum_congr rfl fun denominator _ => term denominator, sum_const, card_univ,
    card_units, nsmul_eq_mul]
  push_cast
  ring

/-- The two rows add: together they give the sine of the difference `q - c`. -/
lemma differenceSum_sine (wave_ne : wave ≠ 0) (quotient : ZMod 97) : differenceSum
    (fun pair : ZMod 97 × ZMod 97 => cosineSummand wave pair.1 * sineCandidate wave pair.2)
      quotient = sine wave quotient := by
  have root := Real.mul_self_sqrt (show (0 : ℝ) ≤ 97 / 2 by norm_num)
  have term (summand : ZMod 97) : cosineSummand wave summand *
      sineCandidate wave (quotient + summand) = 2 / 97 * (sine wave quotient *
        cosine wave summand ^ 2 + cosine wave quotient *
          (cosine wave summand * sine wave summand)) := by
    rw [cosineSummand, sineCandidate, sine_add, div_mul_div_comm, root]
    ring
  rw [differenceSum, sum_congr rfl fun summand _ => term summand, ← mul_sum, sum_add_distrib,
    ← mul_sum, ← mul_sum, sum_cosine_sq wave_ne, sum_cosine_mul_sine]
  ring

/-- **One wave makes the other road as steep as real weights allow**: `√4656`. -/
theorem inner_missedScores_sineWeights (wave_ne : wave ≠ 0) (here : l) :
    ⟪missedScores, otherScores (sineWeights wave here)⟫_ℝ = √4656 := by
  have even : lessMean (sineDivisions wave) = sineDivisions wave := by
    funext pair
    have nothing : ∑ other : (ZMod 97)ˣ, sineDivisions wave (pair.1, other) = 0 := by
      by_cases zero : pair.1 = 0
      · simp [sineDivisions, zero, sine_zero]
      have term (other : (ZMod 97)ˣ) : sineDivisions wave (pair.1, other) =
          sine wave (Equiv.divLeft (Units.mk0 pair.1 zero) other : (ZMod 97)ˣ) / √4656 := by
        rw [Equiv.divLeft_apply, Units.val_div_eq_div_val, Units.val_mk0, sineDivisions]
      rw [sum_congr rfl fun other _ => term other, ← sum_div,
        Equiv.sum_comp (Equiv.divLeft (Units.mk0 pair.1 zero))
          fun number : (ZMod 97)ˣ => sine wave number,
        sum_units (function := sine wave) (sine_zero wave), sum_sine wave_ne, zero_div]
    simp only [lessMean, nothing, zero_div, sub_zero]
  have held : ∑ question, ∑ candidate, missed question candidate * (sineDivisions wave question.1 *
      (cosineSummand wave question.2 * sineCandidate wave candidate)) = _ :=
    sum_missed_mul_eq (𝕜 := ℝ) (sineDivisions wave)
      fun pair => cosineSummand wave pair.1 * sineCandidate wave pair.2
  rw [otherScores_sineWeights, inner_missedScores]
  refine Eq.trans ?_ (held.trans ?_)
  · refine sum_congr rfl fun question _ => sum_congr rfl fun candidate _ => ?_
    rw [← mul_assoc (sineDivisions wave question.1)]
    rfl
  have term (quotient : ZMod 97) : 96 / √4656 * sine wave quotient * sine wave quotient =
      96 / √4656 * sine wave quotient ^ 2 := by ring
  simp only [even, quotientSum_sine, differenceSum_sine wave_ne, term, ← mul_sum,
    sum_sine_sq wave_ne]
  rw [div_mul_eq_mul_div, div_eq_iff (by positivity), Real.mul_self_sqrt (by norm_num)]
  norm_num

example := inner_missedScores_sineWeights (wave := 4) (by decide) (0 : Fin 2)

end Transformer.TwoBases.TwoRoads
