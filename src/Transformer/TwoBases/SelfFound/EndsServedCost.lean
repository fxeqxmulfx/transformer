module

public import Transformer.TwoBases.SelfFound.EndsServedCases

/-!
# What the units of a first layer lack in service is at most the excess of its path sizes

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`). There it is a hypothesis that a unit serves the waves well. Here it follows from the
size of the weights beside what the scores have of the waves.

* `pathSize`: the product of the sizes of the two functions of a unit and of what the second layer
  takes of its writes for the waves (`takes`).
* `delivered`: how much of the waves of `a / b + c - q` the scores have. It is computed from the
  scores alone, and `delivered_eq` says what the units of the first layer add to it.
* `delivered_le`: `delivered` is at most `√(97 * n)`, for `n` waves, times the sum of the path
  sizes, each times the root of the mean service of the unit. So the `excess` of the path sizes over
  the least that deliver as much is at least what the units lack in service (`sum_lack_le_excess`).

The second layer may be any: its units need not have one wave each. A unit of it that is multiplied
in its reads and divided in its summands leaves all of these numbers as they are, for only the
products `waveRead` enter. `EndsServedLayer` reads the characters of the units off the excess.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

variable {k l : Type*} [Fintype l] (waves : Finset (ZMod 97)ˣ) (weights : AllWeights k l)

/-- What the second layer reads for a wave: the reads of its units, each times what the unit has of
the wave in the summand and in the answer together. -/
noncomputable def waveRead (r : (ZMod 97)ˣ) (channel : ZMod 97) : ℂ :=
  ∑ u, pull (waveAt r) (summands weights u) (outs weights u) * reads weights u channel

/-- What the second layer takes of the writes of a unit of the first layer for each of the waves. -/
noncomputable def takes (j : k) (r : waves) : ℂ := ∑ i, waveRead weights r i * writes weights j i

/-- **The path size of a unit of the first layer**: the size of its function of the numerator, times
that of the denominator, times that of what the second layer takes of its writes for the waves. -/
noncomputable def pathSize (j : k) : ℝ :=
  size (numerators weights j) * size (denominators weights j) * size (takes waves weights j)

lemma pathSize_nonneg (j : k) : 0 ≤ pathSize waves weights j :=
  mul_nonneg (mul_nonneg (zero_le_size _) (zero_le_size _)) (zero_le_size _)

variable [Fintype k]

/-- **How much of the waves the scores have**: for each wave the modulus of its share in the scores
as a function of the answer less the candidate, added over the waves. -/
noncomputable def delivered : ℝ :=
  ∑ r : waves, ‖(97 : ℂ)⁻¹ * ∑ question : Question, ∑ candidate : ZMod 97,
    jointScores weights question candidate * conj (waveAt r (answer question - candidate))‖

/-- **The excess of a first layer**: its path sizes, less the least that can deliver as much. Two
networks with the same scores differ in it only by their path sizes. It is `0` only if each unit is
taken alike for all waves. -/
noncomputable def excess : ℝ :=
  ∑ j, pathSize waves weights j - delivered waves weights / √(97 * waves.card)

/-- What the second layer reads for a wave, at one pair of inputs. -/
lemma sum_layerRead (r : waves) (pair : Pair) : ∑ u, layerRead weights u pair *
    pull (waveAt r) (summands weights u) (outs weights u) = ∑ j, takes waves weights j r *
      (numerators weights j pair.1 * denominators weights j pair.2) := by
  simp only [layerRead, takes, waveRead, sum_mul, mul_sum]
  conv_lhs => rw [sum_comm]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun u _ => by ring

/-- What the scores have of a wave, by what the second layer reads for it at each pair of inputs. -/
lemma score_share_pairs (r : waves) : (97 : ℂ)⁻¹ * ∑ question : Question, ∑ candidate : ZMod 97,
    jointScores weights question candidate * conj (waveAt r (answer question - candidate)) =
      ∑ pair : Pair, (∑ u, layerRead weights u pair *
        pull (waveAt r) (summands weights u) (outs weights u)) *
          conj (waveAt r (pair.1 / (pair.2 : ZMod 97))) := by
  have pair_share (pair : Pair) : ∑ c : ZMod 97, ∑ q : ZMod 97,
      jointScores weights (pair, c) q * conj (waveAt r (answer (pair, c) - q)) =
        97 * ∑ u, layerRead weights u pair * conj (waveAt r (pair.1 / (pair.2 : ZMod 97))) *
          pull (waveAt r) (summands weights u) (outs weights u) := by
    have term (c q : ZMod 97) : jointScores weights (pair, c) q *
        conj (waveAt r (answer (pair, c) - q)) = ∑ u, layerRead weights u pair *
          conj (waveAt r (pair.1 / (pair.2 : ZMod 97))) * ((summands weights u c *
            conj (waveAt r c)) * (outs weights u q * waveAt r q)) := by
      rw [jointScores, twoLayerScores, sum_mul]
      refine sum_congr rfl fun u _ => ?_
      simp only [layerRead, reads, numerators, denominators, writes, summands, outs, answer,
        sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_neg_eq_conj, map_mul,
        Complex.conj_conj]
      ring
    simp only [term]
    rw [sum_congr rfl fun c _ => sum_comm, sum_comm, mul_sum]
    refine sum_congr rfl fun u _ => ?_
    simp only [← mul_sum, ← sum_mul]
    rw [pull]
    ring
  rw [Fintype.sum_prod_type, sum_congr rfl fun pair _ => pair_share pair, ← mul_sum,
    inv_mul_cancel_left₀ (by norm_num)]
  refine sum_congr rfl fun pair _ => ?_
  rw [sum_mul]
  exact sum_congr rfl fun u _ => by ring

/-- What the scores have of a wave comes from the pairings of the units of the first layer. -/
lemma score_share (r : waves) : (97 : ℂ)⁻¹ * ∑ question : Question, ∑ candidate : ZMod 97,
    jointScores weights question candidate * conj (waveAt r (answer question - candidate)) =
      ∑ j, takes waves weights j r *
        wavePairing (waveAt r) (numerators weights j) (denominators weights j) := by
  rw [score_share_pairs]
  simp only [sum_layerRead, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => ?_
  rw [wavePairing, Fintype.sum_prod_type]
  simp only [mul_sum]
  exact sum_congr rfl fun a _ => sum_congr rfl fun b _ => by ring

/-- So does what they have of all the waves. -/
lemma delivered_eq : delivered waves weights = ∑ r : waves, ‖∑ j, takes waves weights j r *
    wavePairing (waveAt r) (numerators weights j) (denominators weights j)‖ :=
  sum_congr rfl fun r _ => congrArg _ (score_share waves weights r)

omit [Fintype k] [Fintype l] in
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

/-- **What the scores have of the waves, by the path sizes and the service of the units.** -/
theorem delivered_le : delivered waves weights ≤ √(97 * waves.card) *
    ∑ j, pathSize waves weights j *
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
  have taken : √(∑ r : waves, ‖takes waves weights j r‖ ^ 2) = size (takes waves weights j) := rfl
  rw [total, Real.sqrt_mul (by positivity), Real.sqrt_mul (by positivity), Real.sqrt_sq this,
    pathSize, taken]
  ring

variable {waves}

/-- **What the units lack in service is at most the excess of the path sizes.** -/
theorem sum_lack_le_excess (nonempty : waves.Nonempty) : ∑ j, pathSize waves weights j *
    (1 - √(meanService waves (numerators weights j) (denominators weights j))) ≤
      excess waves weights := by
  have room : 0 < √(97 * waves.card : ℝ) :=
    Real.sqrt_pos.mpr (mul_pos (by norm_num) (Nat.cast_pos.mpr (card_pos.mpr nonempty)))
  have h := (div_le_iff₀' room).mpr (delivered_le waves weights)
  simp only [mul_sub, mul_one, sum_sub_distrib]
  rw [excess]
  linarith

omit [Fintype k] in
lemma lack_nonneg (j : k) : 0 ≤ pathSize waves weights j *
    (1 - √(meanService waves (numerators weights j) (denominators weights j))) :=
  mul_nonneg (pathSize_nonneg waves weights j)
    (sub_nonneg.mpr (Real.sqrt_le_one.mpr meanService_le_one))

lemma excess_nonneg (nonempty : waves.Nonempty) : 0 ≤ excess waves weights :=
  (sum_nonneg fun j _ => lack_nonneg weights j).trans (sum_lack_le_excess weights nonempty)

end Transformer.TwoBases.SelfFound
