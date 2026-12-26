module

public import Transformer.TwoBases.SelfFound.EndsServedCases

/-!
# What the units of a first layer lack in service is at most the excess of its path sizes

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`). There it is a hypothesis that a unit serves the waves well. Here it follows from the
size of the weights beside what the layer delivers to the readers of the waves.

* `pathSize`: the product of the sizes of the two functions of a unit and of what the readers take
  of its writes.
* `delivered`: how much of its wave each reader gets, as a modulus, added over the readers.
* `delivered_le`: `delivered` is at most `√(97 * n)`, for `n` waves, times the sum of the path
  sizes, each times the root of the mean service of the unit. So the `excess` of the path sizes over
  the least that deliver as much is at least what the units lack in service (`sum_lack_le_excess`).
* `excess_of_turned_reads`: the excess does not change when a unit of the second layer is turned by
  a phase, which leaves the scores and the loss as they are. This is why `delivered` adds moduli.

`EndsServedLayer` reads the characters of the units off the excess.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

variable {k l : Type*} {waves : Finset (ZMod 97)ˣ} (reader : waves ↪ l) (weights : AllWeights k l)

/-- What the reader of a wave takes of the writes of a unit of the first layer. -/
def takes (j : k) (r : waves) : ℂ := ∑ i, reads weights (reader r) i * writes weights j i

/-- **The path size of a unit of the first layer**: the size of its function of the numerator, times
that of the denominator, times that of what the readers of the waves take of its writes. -/
noncomputable def pathSize (j : k) : ℝ :=
  size (numerators weights j) * size (denominators weights j) * size (takes reader weights j)

lemma pathSize_nonneg (j : k) : 0 ≤ pathSize reader weights j :=
  mul_nonneg (mul_nonneg (zero_le_size _) (zero_le_size _)) (zero_le_size _)

variable [Fintype k]

/-- **How much of its own wave of the quotient each reader gets**, as a modulus, added over the
readers. -/
noncomputable def delivered : ℝ :=
  ∑ r : waves, ‖∑ pair : Pair, layerRead weights (reader r) pair *
    conj (waveAt r (pair.1 / (pair.2 : ZMod 97)))‖

/-- **The excess of a first layer**: its path sizes, less the least that can deliver as much. It is
`0` only if each unit is taken by all readers alike, so that a larger reader with smaller summands
changes it and keeps the scores. -/
noncomputable def excess : ℝ :=
  ∑ j, pathSize reader weights j - delivered reader weights / √(97 * waves.card)

lemma layerRead_eq_takes (r : waves) (pair : Pair) : layerRead weights (reader r) pair =
    ∑ j, takes reader weights j r *
      (numerators weights j pair.1 * denominators weights j pair.2) := by
  simp only [layerRead, takes, mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring

/-- What a reader gets of its wave comes from the pairings of the units with this wave. -/
lemma delivered_eq : delivered reader weights = ∑ r : waves, ‖∑ j, takes reader weights j r *
    wavePairing (waveAt r) (numerators weights j) (denominators weights j)‖ := by
  refine sum_congr rfl fun r _ => congrArg _ ?_
  have pairing (j : k) : wavePairing (waveAt r) (numerators weights j) (denominators weights j) =
      ∑ pair : Pair, numerators weights j pair.1 * denominators weights j pair.2 *
        conj (waveAt r (pair.1 / (pair.2 : ZMod 97))) := by
    rw [wavePairing, Fintype.sum_prod_type]
  simp only [layerRead_eq_takes, pairing, sum_mul, mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun pair _ => mul_assoc _ _ _

/-- **Turning the readers by phases changes no excess.** Let two networks have the same first layer,
and let the reads of each reader in one be those in the other times a constant of modulus `1`. With
the conjugate constants at the summands the scores are the same too. -/
theorem excess_of_turned_reads {other : AllWeights k l} {phase : waves → ℂ}
    (unit : ∀ r, ‖phase r‖ = 1) (numerators_eq : numerators other = numerators weights)
    (denominators_eq : denominators other = denominators weights)
    (writes_eq : writes other = writes weights)
    (turned : ∀ r i, reads other (reader r) i = phase r * reads weights (reader r) i) :
    excess reader other = excess reader weights := by
  have taken (j : k) (r : waves) : takes reader other j r = phase r * takes reader weights j r := by
    simp only [takes, turned, writes_eq, mul_sum, mul_assoc]
  have path (j : k) : pathSize reader other j = pathSize reader weights j := by
    simp only [pathSize, numerators_eq, denominators_eq, size, taken, norm_mul, unit, one_mul]
  have whole : delivered reader other = delivered reader weights := by
    simp only [delivered_eq, taken, numerators_eq, denominators_eq, mul_assoc, ← mul_sum, norm_mul,
      unit, one_mul]
  simp only [excess, path, whole]

omit [Fintype k] in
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
theorem delivered_le : delivered reader weights ≤ √(97 * waves.card) *
    ∑ j, pathSize reader weights j *
      √(meanService waves (numerators weights j) (denominators weights j)) := by
  rw [delivered_eq]
  refine (sum_le_sum fun r _ => norm_sum_le_of_le _ fun j _ => (norm_mul _ _).le).trans ?_
  rw [sum_comm, mul_sum]
  refine sum_le_sum fun j _ => ?_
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
  refine (Real.sum_mul_le_sqrt_mul_sqrt _ _ _).trans_eq ?_
  have := mul_nonneg (zero_le_size (numerators weights j)) (zero_le_size (denominators weights j))
  have taken : √(∑ r : waves, ‖takes reader weights j r‖ ^ 2) = size (takes reader weights j) := rfl
  rw [total, Real.sqrt_mul (by positivity), Real.sqrt_mul (by positivity), Real.sqrt_sq this,
    pathSize, taken]
  ring

/-- **What the units lack in service is at most the excess of the path sizes.** -/
theorem sum_lack_le_excess (nonempty : waves.Nonempty) : ∑ j, pathSize reader weights j *
    (1 - √(meanService waves (numerators weights j) (denominators weights j))) ≤
      excess reader weights := by
  have room : 0 < √(97 * waves.card : ℝ) :=
    Real.sqrt_pos.mpr (mul_pos (by norm_num) (Nat.cast_pos.mpr (card_pos.mpr nonempty)))
  have h := (div_le_iff₀' room).mpr (delivered_le reader weights)
  simp only [mul_sub, mul_one, sum_sub_distrib]
  rw [excess]
  linarith

omit [Fintype k] in
lemma lack_nonneg (j : k) : 0 ≤ pathSize reader weights j *
    (1 - √(meanService waves (numerators weights j) (denominators weights j))) :=
  mul_nonneg (pathSize_nonneg reader weights j)
    (sub_nonneg.mpr (Real.sqrt_le_one.mpr meanService_le_one))

lemma excess_nonneg (nonempty : waves.Nonempty) : 0 ≤ excess reader weights :=
  (sum_nonneg fun j _ => lack_nonneg reader weights j).trans
    (sum_lack_le_excess reader weights nonempty)

end Transformer.TwoBases.SelfFound
