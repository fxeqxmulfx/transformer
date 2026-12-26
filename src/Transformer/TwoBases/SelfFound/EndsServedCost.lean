module

public import Transformer.TwoBases.SelfFound.EndsServedCases

/-!
# A first layer without excess has units that serve their waves

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`). There it is a hypothesis that a unit serves the waves well. Here it follows from the
size of the weights beside what the layer delivers to the readers of the waves.

* `pathSize`: the product of the sizes of the two functions of a unit and of what the readers take
  of its writes.
* `delivered`: how much of its wave each reader gets, added over the readers.
* `norm_delivered_le`: `delivered` is at most `√(97 * n)`, for `n` waves, times the sum of the path
  sizes, each times the root of the mean service of the unit. So the `excess` of the path sizes over
  the least that deliver as much is at least what the units lack in service (`sum_lack_le_excess`).
* `characters_of_small_excess`: a unit whose path size is large beside the excess holds characters
  that agree at all ratios of the waves, up to an explicit share.
* `characters_of_no_excess`: without excess this holds for every living unit, and exactly.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

variable {k l : Type*} [Fintype k] {waves : Finset (ZMod 97)ˣ} (reader : waves ↪ l)
  (weights : AllWeights k l)

/-- What the reader of a wave takes of the writes of a unit of the first layer. -/
def takes (j : k) (r : waves) : ℂ := ∑ i, reads weights (reader r) i * writes weights j i

/-- **The path size of a unit of the first layer**: the size of its function of the numerator, times
that of the denominator, times that of what the readers of the waves take of its writes. -/
noncomputable def pathSize (j : k) : ℝ :=
  size (numerators weights j) * size (denominators weights j) * size (takes reader weights j)

/-- How much of its own wave of the quotient each reader gets, added over the readers. -/
noncomputable def delivered : ℂ :=
  ∑ r : waves, ∑ pair : Pair, layerRead weights (reader r) pair *
    conj (waveAt r (pair.1 / (pair.2 : ZMod 97)))

/-- **The excess of a first layer**: its path sizes, less the least that can deliver as much. -/
noncomputable def excess : ℝ :=
  ∑ j, pathSize reader weights j - ‖delivered reader weights‖ / √(97 * waves.card)

omit [Fintype k] in
lemma pathSize_nonneg (j : k) : 0 ≤ pathSize reader weights j :=
  mul_nonneg (mul_nonneg (zero_le_size _) (zero_le_size _)) (zero_le_size _)

lemma layerRead_eq_takes (r : waves) (pair : Pair) : layerRead weights (reader r) pair =
    ∑ j, takes reader weights j r *
      (numerators weights j pair.1 * denominators weights j pair.2) := by
  simp only [layerRead, takes, mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring

lemma delivered_eq : delivered reader weights = ∑ j, ∑ r : waves, takes reader weights j r *
    wavePairing (waveAt r) (numerators weights j) (denominators weights j) := by
  rw [delivered, sum_comm (s := univ) (t := univ) (γ := k)]
  refine sum_congr rfl fun r _ => ?_
  have pairing (j : k) : wavePairing (waveAt r) (numerators weights j) (denominators weights j) =
      ∑ pair : Pair, numerators weights j pair.1 * denominators weights j pair.2 *
        conj (waveAt r (pair.1 / (pair.2 : ZMod 97))) := by
    rw [wavePairing, Fintype.sum_prod_type]
  simp only [layerRead_eq_takes, pairing, sum_mul, mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun pair _ => mul_assoc _ _ _

lemma norm_wavePairing_sq (r : (ZMod 97)ˣ) (numerator : ZMod 97 → ℂ)
    (denominator : (ZMod 97)ˣ → ℂ) : ‖wavePairing (waveAt r) numerator denominator‖ ^ 2 =
      97 * (size numerator * size denominator) ^ 2 * service (waveAt r) numerator denominator := by
  have room : (√97 : ℝ) ^ 2 = 97 := Real.sq_sqrt (by norm_num)
  by_cases zero : size numerator * size denominator = 0
  · have h := norm_wavePairing_le (waveAt_ne r) numerator denominator
    rw [zero, mul_zero] at h
    rw [le_antisymm h (norm_nonneg _), zero]
    ring
  · rw [service, div_pow, mul_pow √97, room, mul_div_cancel₀ _ (by positivity)]

/-- **What a layer delivers is bounded by its path sizes and the service of its units.** -/
theorem norm_delivered_le : ‖delivered reader weights‖ ≤ √(97 * waves.card) *
    ∑ j, pathSize reader weights j *
      √(meanService waves (numerators weights j) (denominators weights j)) := by
  rw [delivered_eq, mul_sum]
  refine norm_sum_le_of_le _ fun j _ => ?_
  set served := meanService waves (numerators weights j) (denominators weights j) with hserved
  have total : ∑ r : waves, ‖wavePairing (waveAt r) (numerators weights j)
      (denominators weights j)‖ ^ 2 = 97 * waves.card *
        (size (numerators weights j) * size (denominators weights j)) ^ 2 * served := by
    simp only [norm_wavePairing_sq, ← mul_sum]
    rw [hserved, meanService, ← sum_coe_sort waves]
    by_cases empty : (waves.card : ℝ) = 0
    · have none : IsEmpty waves := by
        rw [isEmpty_coe_sort, ← card_eq_zero]
        exact_mod_cast empty
      simp
    · field_simp
  calc _ ≤ ∑ r : waves, ‖takes reader weights j r‖ * ‖wavePairing (waveAt r)
        (numerators weights j) (denominators weights j)‖ :=
        norm_sum_le_of_le _ fun r _ => (norm_mul _ _).le
    _ ≤ √(∑ r : waves, ‖takes reader weights j r‖ ^ 2) * √(∑ r : waves, ‖wavePairing (waveAt r)
        (numerators weights j) (denominators weights j)‖ ^ 2) :=
        Real.sum_mul_le_sqrt_mul_sqrt _ _ _
    _ = _ := by
        have := mul_nonneg (zero_le_size (numerators weights j))
          (zero_le_size (denominators weights j))
        have taken : √(∑ r : waves, ‖takes reader weights j r‖ ^ 2) =
          size (takes reader weights j) := rfl
        rw [total, Real.sqrt_mul (by positivity), Real.sqrt_mul (by positivity),
          Real.sqrt_sq this, pathSize, taken]
        ring

/-- **What the units lack in service is at most the excess of the path sizes.** -/
theorem sum_lack_le_excess (nonempty : waves.Nonempty) : ∑ j, pathSize reader weights j *
    (1 - √(meanService waves (numerators weights j) (denominators weights j))) ≤
      excess reader weights := by
  have room : 0 < √(97 * waves.card : ℝ) :=
    Real.sqrt_pos.mpr (mul_pos (by norm_num) (Nat.cast_pos.mpr (card_pos.mpr nonempty)))
  have h := (div_le_iff₀' room).mpr (norm_delivered_le reader weights)
  simp only [mul_sub, mul_one, sum_sub_distrib]
  rw [excess]
  linarith

lemma excess_nonneg (nonempty : waves.Nonempty) : 0 ≤ excess reader weights :=
  (sum_nonneg fun j _ => mul_nonneg (pathSize_nonneg reader weights j) (sub_nonneg.mpr
    (Real.sqrt_le_one.mpr meanService_le_one))).trans (sum_lack_le_excess reader weights nonempty)

open scoped Classical in
/-- **What can be read off the weights of an end.** Take any weights, readers of a nonempty set of
waves, and a unit `j` of the first layer with a path size that is not zero. Then there is a
character such that those that agree with it at all ratios of the waves hold all of the square of
the denominators of `j` but the share `4 * excess / (pathSize * (1 - blur))`.

All numbers here are computed from the weights and the set of the waves. Nothing is assumed of the
training, of how well a unit serves the waves, or of the other weights.

**What it does not say.** A unit that is small beside the excess can hold anything. That the excess
is small is not proved for trained weights, only for the ends of `EndsServedEnds`. The weights are
those of the two-layer network that multiplies its inputs, and complex: with real ones the excess is
large if the waves tell the characters of the units from their conjugates (`EndsServedReal`). -/
theorem characters_of_small_excess (nonempty : waves.Nonempty) {j : k}
    (living : 0 < pathSize reader weights j) :
    ∃ character, (1 - 4 * excess reader weights / (pathSize reader weights j * (1 - blur waves))) *
      size (denominators weights j) ^ 2 ≤ ∑ another with AgreeOn waves character another,
        ‖characterPart (denominators weights j) another‖ ^ 2 := by
  set served := meanService waves (numerators weights j) (denominators weights j) with hserved
  have one : pathSize reader weights j * (1 - √served) ≤ excess reader weights :=
    (single_le_sum (f := fun j => pathSize reader weights j * (1 - √(meanService waves
      (numerators weights j) (denominators weights j)))) (fun j _ => mul_nonneg
        (pathSize_nonneg reader weights j) (sub_nonneg.mpr (Real.sqrt_le_one.mpr
          meanService_le_one))) (mem_univ j)).trans (sum_lack_le_excess reader weights nonempty)
  have root : 1 - excess reader weights / pathSize reader weights j ≤ √served := by
    have := (le_div_iff₀' living).mpr one
    linarith
  have served_nonneg : 0 ≤ served := meanService_nonneg
  have mean : 1 - 2 * (excess reader weights / pathSize reader weights j) ≤ served := by
    have square := Real.sq_sqrt served_nonneg
    by_cases small : excess reader weights / pathSize reader weights j ≤ 1
    · nlinarith [Real.sqrt_nonneg served,
        sq_nonneg (excess reader weights / pathSize reader weights j)]
    · linarith
  obtain ⟨character, share⟩ := characters_of_near_service nonempty mean
  refine ⟨character, le_of_eq_of_le (congrArg (· * _) ?_) share⟩
  have room : 1 - blur waves ≠ 0 := (sub_pos.mpr blur_lt_one).ne'
  field_simp
  ring

/-- **Without excess every living unit holds characters that agree at all ratios of the waves.** -/
theorem characters_of_no_excess (nonempty : waves.Nonempty) (least : excess reader weights = 0)
    {j : k} (living : 0 < pathSize reader weights j) {character another : MulChar (ZMod 97) ℂ}
    (share : characterPart (denominators weights j) character ≠ 0)
    (also : characterPart (denominators weights j) another ≠ 0) :
    AgreeOn waves character another := by
  set served := meanService waves (numerators weights j) (denominators weights j) with hserved
  have one : pathSize reader weights j * (1 - √served) ≤ 0 :=
    ((single_le_sum (f := fun j => pathSize reader weights j * (1 - √(meanService waves
      (numerators weights j) (denominators weights j)))) (fun j _ => mul_nonneg
        (pathSize_nonneg reader weights j) (sub_nonneg.mpr (Real.sqrt_le_one.mpr
          meanService_le_one))) (mem_univ j)).trans
            (sum_lack_le_excess reader weights nonempty)).trans_eq least
  have full : 1 ≤ served := by
    have h := nonpos_of_mul_nonpos_right one living
    exact Real.one_le_sqrt.mp (by linarith)
  exact agree_of_full_service nonempty full share also

end Transformer.TwoBases.SelfFound
