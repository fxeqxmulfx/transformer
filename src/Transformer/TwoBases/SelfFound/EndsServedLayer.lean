module

public import Transformer.TwoBases.SelfFound.EndsServedCost

/-!
# The characters of the units of a first layer, by its excess

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`), for any weights of the network that multiplies its inputs. The hypothesis of
`EndsServed`, that a unit serves the waves well, is replaced by the `excess` of the path sizes of
the layer (`EndsServedCost`).

* `characters_of_layer`: characters that agree at all ratios of the waves hold all of the
  denominators of a unit but a rest. The rests, each times the path size of its unit, add up to at
  most `4 * excess / (1 - blur)`.
* `characters_of_small_excess`: the same for one unit.
* `characters_of_no_excess`: without excess this holds for every living unit, and exactly.

All of this is for complex weights. For real ones the excess is large as soon as the waves tell the
characters of the units from their conjugates; `EndsServedRealLayer` has the statement for them.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

variable {k l : Type*} [Fintype k] [Fintype l] {waves : Finset (ZMod 97)ˣ}
  (weights : AllWeights k l)

omit [Fintype k] in
/-- What lies outside of the best class of one unit, by what the unit lacks in service. -/
lemma exists_rest_le_lack (nonempty : waves.Nonempty) (j : k) :
    ∃ character, pathSize waves weights j *
      (1 - characterShare (denominators weights j) (agreeing waves character)) ≤
        4 / (1 - blur waves) * (pathSize waves weights j *
          (1 - √(meanService waves (numerators weights j) (denominators weights j)))) := by
  have room : 0 < 1 - blur waves := sub_pos.mpr blur_lt_one
  by_cases empty : denominators weights j = 0
  · exact ⟨1, by simp [pathSize, empty, size]⟩
  obtain ⟨character, share⟩ := le_characterShare_of_service (waves := waves)
    (numerator := numerators weights j) nonempty empty
  refine ⟨character, ?_⟩
  set served := meanService waves (numerators weights j) (denominators weights j) with hserved
  have root_sq : √served ^ 2 = served := Real.sq_sqrt meanService_nonneg
  have root_le : √served ≤ 1 := Real.sqrt_le_one.mpr meanService_le_one
  have lack : 2 * (1 - served) / (1 - blur waves) ≤ 4 / (1 - blur waves) * (1 - √served) := by
    rw [div_mul_eq_mul_div]
    refine div_le_div_of_nonneg_right ?_ room.le
    nlinarith [Real.sqrt_nonneg served]
  rw [mul_left_comm]
  exact mul_le_mul_of_nonneg_left (by linarith) (pathSize_nonneg waves weights j)

/-- **What the weights of a first layer say of its characters.** Take any weights of both layers and
any nonempty set of waves. Then there is a character for each unit of the first layer such that the
following holds. Let `rest` of a unit be the share of the square of its denominators that lies in
characters that differ from its character at some ratio of the waves. The sum of the `rest`s, each
times the path size of its unit, is at most `4 * excess / (1 - blur)`.

The path sizes are computed from the weights, the excess from them and the scores, the blur from the
set of the waves. Nothing is assumed of the training, of the units of the second layer, or of how
well a unit serves the waves.

**What it does not say.** It is empty unless the excess is small beside the path sizes. That is
proved for the ends of `EndsServedEnds` alone and not for what training finds. For real weights the
excess is not small if the waves tell the characters of the units from their conjugates
(`meanService_le_of_told`); `real_pairs_of_layer` is for those. The network is the one that
multiplies its inputs. -/
theorem characters_of_layer (nonempty : waves.Nonempty) :
    ∃ character : k → MulChar (ZMod 97) ℂ, ∑ j, pathSize waves weights j *
      (1 - characterShare (denominators weights j) (agreeing waves (character j))) ≤
        4 * excess waves weights / (1 - blur waves) := by
  have room : 0 < 1 - blur waves := sub_pos.mpr blur_lt_one
  choose character rest using exists_rest_le_lack weights nonempty
  refine ⟨character, (sum_le_sum fun j _ => rest j).trans ?_⟩
  rw [← mul_sum, mul_div_right_comm]
  exact mul_le_mul_of_nonneg_left (sum_lack_le_excess weights nonempty) (by positivity)

/-- **One unit.** Characters that agree at all ratios of the waves hold all of the square of the
denominators of a unit with a path size but the share `4 * excess / (pathSize * (1 - blur))`.

**What it does not say.** The excess is that of the whole layer, so that a unit that is small beside
it can hold anything. The limits of `characters_of_layer` hold here too: for real weights this is
empty if the waves tell all characters of the unit from their conjugates. -/
theorem characters_of_small_excess (nonempty : waves.Nonempty) {j : k}
    (living : 0 < pathSize waves weights j) :
    ∃ character, 1 - 4 * excess waves weights / (pathSize waves weights j * (1 - blur waves)) ≤
      characterShare (denominators weights j) (agreeing waves character) := by
  have room : 0 < 1 - blur waves := sub_pos.mpr blur_lt_one
  obtain ⟨character, rest⟩ := characters_of_layer weights nonempty
  refine ⟨character j, ?_⟩
  have one := (single_le_sum (fun j _ => mul_nonneg (pathSize_nonneg waves weights j)
    (sub_nonneg.mpr (characterShare_le_one (denominator := denominators weights j)
      (agreeing waves (character j))))) (mem_univ j)).trans rest
  rw [← le_div_iff₀' living, div_div, mul_comm (1 - blur waves)] at one
  linarith

/-- **Without excess every living unit holds characters that agree at all ratios of the waves.**

**What it does not say.** For real weights the excess is not `0` if the waves tell the characters of
a unit with a path size from their conjugates. -/
theorem characters_of_no_excess (nonempty : waves.Nonempty) (least : excess waves weights = 0)
    {j : k} (living : 0 < pathSize waves weights j) {character another : MulChar (ZMod 97) ℂ}
    (share : characterPart (denominators weights j) character ≠ 0)
    (also : characterPart (denominators weights j) another ≠ 0) :
    AgreeOn waves character another := by
  have one := ((single_le_sum (fun j _ => lack_nonneg weights j) (mem_univ j)).trans
    (sum_lack_le_excess weights nonempty)).trans_eq least
  have full := nonpos_of_mul_nonpos_right one living
  exact agree_of_full_service nonempty (Real.one_le_sqrt.mp (by linarith)) share also

end Transformer.TwoBases.SelfFound
