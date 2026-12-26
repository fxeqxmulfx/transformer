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
* `takes_alike_of_no_excess`: and the second layer takes the unit with one modulus for all waves.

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

/-- How unevenly the second layer takes the units for the waves, each with the sizes of its two
functions, adds up to at most the excess too. -/
lemma sum_uneven_le_excess (nonempty : waves.Nonempty) :
    ∑ j, size (numerators weights j) * size (denominators weights j) *
      (size (takes waves weights j) - (∑ r, ‖takes waves weights j r‖) / √waves.card) ≤
        excess waves weights := by
  have root : 0 < √(waves.card : ℝ) :=
    Real.sqrt_pos.mpr (Nat.cast_pos.mpr (card_pos.mpr nonempty))
  have bound : delivered waves weights ≤ √97 * ∑ j, size (numerators weights j) *
      size (denominators weights j) * ∑ r, ‖takes waves weights j r‖ := by
    rw [delivered_eq]
    refine (sum_le_sum fun r _ => norm_sum_le_of_le _ fun j _ => (norm_mul _ _).le).trans ?_
    rw [sum_comm, mul_sum]
    refine sum_le_sum fun j _ => ?_
    rw [mul_sum, mul_sum]
    refine sum_le_sum fun r _ => ?_
    exact (mul_le_mul_of_nonneg_left (norm_wavePairing_le (waveAt_ne r) _ _)
      (norm_nonneg _)).trans_eq (by ring)
  have least : delivered waves weights / √(97 * waves.card) ≤ ∑ j, size (numerators weights j) *
      size (denominators weights j) * ((∑ r, ‖takes waves weights j r‖) / √waves.card) := by
    rw [div_le_iff₀ (by positivity), Real.sqrt_mul (by norm_num)]
    refine bound.trans_eq ?_
    rw [mul_sum, sum_mul]
    exact sum_congr rfl fun j _ => by field_simp
  simp only [mul_sub, sum_sub_distrib]
  exact sub_le_sub_left least _

/-- **Without excess every living unit is taken with one modulus for all waves.** Its phases are
free. -/
theorem takes_alike_of_no_excess (nonempty : waves.Nonempty) (least : excess waves weights = 0)
    {j : k} (living : 0 < pathSize waves weights j) (r s : waves) :
    ‖takes waves weights j r‖ = ‖takes waves weights j s‖ := by
  have card_pos : (0 : ℝ) < waves.card := Nat.cast_pos.mpr (card_pos.mpr nonempty)
  have root := Real.sqrt_pos.mpr card_pos
  have product (i : k) : 0 ≤ size (numerators weights i) * size (denominators weights i) :=
    mul_nonneg (zero_le_size _) (zero_le_size _)
  have mean_le (i : k) : (∑ r, ‖takes waves weights i r‖) / √waves.card ≤
      size (takes waves weights i) := by
    rw [div_le_iff₀ root, size, ← Real.sqrt_mul (by positivity)]
    refine Real.le_sqrt_of_sq_le ?_
    have h := sq_sum_le_card_mul_sum_sq (s := (univ : Finset waves))
      (f := fun r => ‖takes waves weights i r‖)
    rwa [card_univ, Fintype.card_coe, mul_comm] at h
  have one := ((single_le_sum (fun i _ => mul_nonneg (product i) (sub_nonneg.mpr (mean_le i)))
    (mem_univ j)).trans (sum_uneven_le_excess weights nonempty)).trans_eq least
  have factor : 0 < size (numerators weights j) * size (denominators weights j) :=
    (product j).lt_of_ne fun zero => by simp [pathSize, ← zero] at living
  have full := (mean_le j).antisymm (sub_nonpos.mp (nonpos_of_mul_nonpos_right one factor))
  set mean := (∑ r, ‖takes waves weights j r‖) / waves.card with hmean
  have squares : ∑ r, (‖takes waves weights j r‖ - mean) ^ 2 = 0 := by
    have whole : ∑ r, ‖takes waves weights j r‖ ^ 2 =
        (∑ r, ‖takes waves weights j r‖) ^ 2 / waves.card := by
      have h := congrArg (· ^ 2) full
      simp only [div_pow, Real.sq_sqrt card_pos.le, size] at h
      rw [h, Real.sq_sqrt (by positivity)]
    simp only [sub_sq, sum_add_distrib, sum_sub_distrib, ← sum_mul, ← mul_sum, whole, sum_const,
      card_univ, Fintype.card_coe, nsmul_eq_mul, hmean]
    field_simp
    ring
  have each (r : waves) : ‖takes waves weights j r‖ = mean := by
    have h := (sum_eq_zero_iff_of_nonneg fun r _ => sq_nonneg _).mp squares r (mem_univ r)
    exact sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp h)
  rw [each r, each s]

end Transformer.TwoBases.SelfFound
