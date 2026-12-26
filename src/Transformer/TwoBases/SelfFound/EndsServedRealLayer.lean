module

public import Transformer.TwoBases.SelfFound.EndsServedLayer
public import Transformer.TwoBases.SelfFound.EndsServedMost

/-!
# The characters of the units of a real first layer, by its excess

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`), for the real weights of a trained network.

A real unit cannot serve its waves with `1` where these tell its characters from their conjugates.
So the least path size of a real layer is larger than that of a complex one, and
`characters_of_layer` says nothing for it. Here the path size of each unit is compared with the most
that a real unit can serve (`mostService`).

* `realExcess`: the path sizes of the units, each times the root of its `mostService`, less the
  least that can deliver as much. It is not negative for real weights (`realExcess_nonneg`).
* `real_pairs_of_layer`: if it is small beside the path sizes, the units that hold little of the
  characters that are their own conjugates at the ratios hold mostly one class of characters with
  the class of the conjugates.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

variable {k l : Type*} [Fintype k] [Fintype l] {waves : Finset (ZMod 97)ˣ}
  (weights : AllWeights k l)

variable (waves) in
/-- **The excess of a real first layer** over the least path sizes with which real units that hold
as much of the characters that are their own conjugates can deliver as much. -/
noncomputable def realExcess : ℝ :=
  ∑ j, pathSize waves weights j *
      √(mostService waves (numerators weights j) (denominators weights j)) -
    delivered waves weights / √(97 * waves.card)

/-- What the units lack beside the most service of a real unit is at most the excess. -/
lemma sum_real_lack_le (nonempty : waves.Nonempty) : ∑ j, pathSize waves weights j *
    (√(mostService waves (numerators weights j) (denominators weights j)) -
      √(meanService waves (numerators weights j) (denominators weights j))) ≤
        realExcess waves weights := by
  have h := sum_lack_le_excess weights nonempty
  simp only [excess, mul_sub, mul_one, sum_sub_distrib] at h
  simp only [realExcess, mul_sub, sum_sub_distrib]
  linarith

variable {weights}

omit [Fintype k] in
lemma real_lack_nonneg (real : ∀ place, conj (weights place) = weights place)
    (nonempty : waves.Nonempty) (j : k) : 0 ≤ pathSize waves weights j *
      (√(mostService waves (numerators weights j) (denominators weights j)) -
        √(meanService waves (numerators weights j) (denominators weights j))) :=
  mul_nonneg (pathSize_nonneg waves weights j) (sub_nonneg.mpr (Real.sqrt_le_sqrt
    (meanService_le_mostService (fun _ => real _) (fun _ => real _) nonempty)))

lemma realExcess_nonneg (real : ∀ place, conj (weights place) = weights place)
    (nonempty : waves.Nonempty) : 0 ≤ realExcess waves weights :=
  (sum_nonneg fun j _ => real_lack_nonneg real nonempty j).trans
    (sum_real_lack_le weights nonempty)

open scoped Classical in
/-- **What real weights of a first layer say of its characters.** Take real weights of both layers
and a nonempty set of waves, and those units of the first layer that hold at most `1 / 4` of the
characters that agree with their own conjugates at all ratios of the waves. There is a character for
each such that the following holds. Let `rest` of a unit be the share of the square of its
denominators that lies in characters that agree at all ratios neither with its character nor with
the conjugate one. The sum of the `rest`s, each times the path size of its unit, is at most
`8 * realExcess / (1 - blur)`.

**What it does not say.** It is empty unless `realExcess` is small beside the path sizes, which is
not proved for any network that training finds. The closed example is a network with one unit in
each layer (`sampleReal_layer`), and what runs give is in
`experiments/capri_milli_convergence/tracks/units-and-waves.md`. The other units, such as one with
the trivial character, are left out. The network is the one that multiplies its inputs. -/
theorem real_pairs_of_layer (real : ∀ place, conj (weights place) = weights place)
    (nonempty : waves.Nonempty) : ∃ character : k → MulChar (ZMod 97) ℂ,
      ∑ j with ownHolding waves (numerators weights j) (denominators weights j) ≤ 1 / 4,
        pathSize waves weights j *
          (1 - characterShare (denominators weights j) (agreeingPair waves (character j))) ≤
            8 * realExcess waves weights / (1 - blur waves) := by
  have room : 0 < 1 - blur waves := sub_pos.mpr blur_lt_one
  have each (j : k) : ∃ character : MulChar (ZMod 97) ℂ,
      ownHolding waves (numerators weights j) (denominators weights j) ≤ 1 / 4 →
        pathSize waves weights j *
          (1 - characterShare (denominators weights j) (agreeingPair waves character)) ≤
            8 / (1 - blur waves) * (pathSize waves weights j *
              (√(mostService waves (numerators weights j) (denominators weights j)) -
                √(meanService waves (numerators weights j) (denominators weights j)))) := by
    by_cases empty : denominators weights j = 0
    · exact ⟨1, fun _ => by simp [pathSize, empty, size]⟩
    by_cases few : ownHolding waves (numerators weights j) (denominators weights j) ≤ 1 / 4
    swap
    · exact ⟨1, fun holds => absurd holds few⟩
    obtain ⟨character, share⟩ := pair_of_near_service (waves := waves)
      (numerator := numerators weights j) (denominator := denominators weights j)
        (fun _ => real _) (fun _ => real _) nonempty empty few
    refine ⟨character, fun _ => ?_⟩
    have bound := meanService_le_mostService (waves := waves) (numerator := numerators weights j)
      (denominator := denominators weights j) (fun _ => real _) (fun _ => real _) nonempty
    have most_le := mostService_le_one (waves := waves) (numerator := numerators weights j)
      (denominator := denominators weights j)
    rw [← mostService_eq (few.trans (by norm_num))] at share
    set served := meanService waves (numerators weights j) (denominators weights j) with hserved
    set most := mostService waves (numerators weights j) (denominators weights j) with hmost
    have served_nonneg : 0 ≤ served := meanService_nonneg
    have gap : 4 * (most - served) / (1 - blur waves) ≤
        8 / (1 - blur waves) * (√most - √served) := by
      rw [div_mul_eq_mul_div]
      refine div_le_div_of_nonneg_right ?_ room.le
      have one : √most ≤ 1 := Real.sqrt_le_one.mpr most_le
      have less : √served ≤ √most := Real.sqrt_le_sqrt bound
      have first := Real.sq_sqrt served_nonneg
      have second := Real.sq_sqrt (served_nonneg.trans bound)
      nlinarith [Real.sqrt_nonneg served]
    rw [mul_left_comm]
    exact mul_le_mul_of_nonneg_left (by linarith) (pathSize_nonneg waves weights j)
  choose character rest using each
  refine ⟨character, (sum_le_sum fun j member => rest j (mem_filter.mp member).2).trans ?_⟩
  refine (sum_le_univ_sum_of_nonneg fun j => mul_nonneg (by positivity)
    (real_lack_nonneg real nonempty j)).trans ?_
  rw [← mul_sum, mul_div_right_comm]
  exact mul_le_mul_of_nonneg_left (sum_real_lack_le weights nonempty) (by positivity)

end Transformer.TwoBases.SelfFound
