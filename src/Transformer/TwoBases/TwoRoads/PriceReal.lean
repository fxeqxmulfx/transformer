module

public import Transformer.TwoBases.TwoRoads.PriceCommon
public import Transformer.TwoBases.TwoRoads.Slopes

/-!
# What every finished network of this kind pays

Source: `experiments/capri_milli_convergence/tracks/roads.md`. `Price` for the network of `Defs`,
with real weights and units of both roads in any numbers.

* `network_price_ge`: if the scores of the two roads together are the plain labels, the products of
  the sizes of the three parts add up to `97 · √9312` at least, over the units of both roads.
* `network_decay_ge`: so the square of all its weights, which the weight decay pays for, is `1332`
  at least, whatever the share of the two roads in the work is.

**What this does not say.** No network with real weights is said to come near these numbers. At a
half-learnt state the square is `3 · size²`, near `63` and `50` without a weight decay (`Costs`).
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question fact97)
open Transformer.TwoBases.Standstill (label partMean partSize)

attribute [local instance] fact97

lemma sq_partMean_three {Weight : Type*} [NormedAddCommGroup Weight] (weight : Weight) :
    partMean 3 weight ^ 2 = ‖weight‖ ^ 2 / 3 := by
  rw [partMean, Real.sq_sqrt (by positivity)]
  norm_num

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **A finished network of the two roads has products of the size `97 · √9312` together.** -/
theorem network_price_ge {common : CommonWeights k} {other : OtherWeights l}
    (fits : ∀ question candidate, commonScores common (question, candidate) +
      otherScores other (question, candidate) = label question candidate) :
    97 * √9312 ≤ ∑ which, realSize (firstPart common which) * realSize (secondPart common which) *
      realSize (thirdPart common which) + ∑ which, realSize (firstPart other which) *
        realSize (secondPart other which) * realSize (thirdPart other which) := by
  have price := price_ge (unit := k ⊕ l)
    (Sum.elim (fun which pair => ((firstPart common which pair.1 *
      secondPart common which pair.2 : ℝ) : ℂ)) fun which pair => (firstPart other which pair : ℂ))
    (Sum.elim (fun which pair => (thirdPart common which pair : ℂ)) fun which pair =>
      ((secondPart other which pair.1 * thirdPart other which pair.2 : ℝ) : ℂ))
    fun question candidate => by
      rw [Fintype.sum_sum_type, ← fits, commonScores_apply, otherScores_apply]
      push_cast
      simp only [Sum.elim_inl, Sum.elim_inr, mul_assoc]
  refine price.trans_eq ?_
  rw [Fintype.sum_sum_type]
  simp only [Sum.elim_inl, Sum.elim_inr]
  refine congrArg₂ (· + ·) (sum_congr rfl fun which _ => ?_) (sum_congr rfl fun which _ => ?_)
  · rw [partSize_ofReal fun pair : Pair => firstPart common which pair.1 *
      secondPart common which pair.2, partSize_ofReal (thirdPart common which), realSize_mul]
  · rw [partSize_ofReal fun pair : ZMod 97 × ZMod 97 => secondPart other which pair.1 *
      thirdPart other which pair.2, partSize_ofReal (firstPart other which), realSize_mul,
      mul_assoc]

/-- **A finished network of the two roads has weights of the square `1332` at least**, for any
numbers of units and any share of the two roads in the work. -/
theorem network_decay_ge {common : CommonWeights k} {other : OtherWeights l}
    (fits : ∀ question candidate, commonScores common (question, candidate) +
      otherScores other (question, candidate) = label question candidate) :
    1332 ≤ ‖common‖ ^ 2 + ‖other‖ ^ 2 := by
  have price := (network_price_ge fits).trans (add_le_add (sum_sizes_le common)
    (sum_sizes_le other))
  have one_nonneg : 0 ≤ partMean 3 common := Real.sqrt_nonneg _
  have two_nonneg : 0 ≤ partMean 3 other := Real.sqrt_nonneg _
  rw [← sub_nonneg, show ‖common‖ ^ 2 + ‖other‖ ^ 2 - 1332 =
    3 * (partMean 3 common ^ 2 + partMean 3 other ^ 2 - 444) by
      rw [sq_partMean_three, sq_partMean_three]
      ring]
  set one := partMean 3 common
  set two := partMean 3 other
  set total := one ^ 2 + two ^ 2 with total_eq
  have total_nonneg : 0 ≤ total := by positivity
  have one_le : one ≤ √total := Real.le_sqrt_of_sq_le (by linarith [sq_nonneg two])
  have two_le : two ≤ √total := Real.le_sqrt_of_sq_le (by linarith [sq_nonneg one])
  have cubes : 97 * √9312 ≤ total * √total := by
    have first := mul_le_mul_of_nonneg_left one_le (sq_nonneg one)
    have second := mul_le_mul_of_nonneg_left two_le (sq_nonneg two)
    refine price.trans (le_trans (le_of_eq ?_) ((add_le_add first second).trans_eq ?_))
    · ring
    · rw [total_eq]
      ring
  have sixth := pow_le_pow_left₀ (by positivity) cubes 2
  rw [mul_pow, mul_pow, Real.sq_sqrt (by norm_num), Real.sq_sqrt total_nonneg] at sixth
  have large : 444 ≤ total := by
    by_contra small
    have third := pow_le_pow_left₀ total_nonneg (not_le.1 small).le 3
    norm_num at sixth third
    linarith
  linarith

/-- One unit of the common road for each division: a finished network, though not a cheap one. -/
noncomputable def finishedWeights : CommonWeights Pair :=
  WithLp.toLp 2 fun
    | (pair, .inl numerator) => if pair.1 = numerator then 1 else 0
    | (pair, .inr (.inl denominator)) => if pair.2 = denominator then 1 else 0
    | (pair, .inr (.inr place)) => label (pair, place.1) place.2

lemma commonScores_finishedWeights (question : Question) (candidate : ZMod 97) :
    commonScores finishedWeights (question, candidate) = label question candidate := by
  obtain ⟨⟨numerator, denominator⟩, summand⟩ := question
  rw [commonScores_apply]
  change ∑ pair : Pair, (if pair.1 = numerator then (1 : ℝ) else 0) *
    (if pair.2 = denominator then 1 else 0) * label (pair, summand) candidate = _
  rw [sum_eq_single (numerator, denominator)]
  · simp
  · intro pair _ other
    by_cases one : pair.1 = numerator
    · have two : pair.2 ≠ denominator := fun two => other (Prod.ext one two)
      simp [two]
    · simp [one]
  · exact fun absent => absurd (mem_univ _) absent

/-- A finished network with units of both roads, where the other road is idle. -/
example : 1332 ≤ ‖finishedWeights‖ ^ 2 + ‖(0 : OtherWeights (Fin 2))‖ ^ 2 :=
  network_decay_ge fun question candidate => by
    rw [commonScores_finishedWeights, otherScores_apply]
    refine (congrArg _ (sum_eq_zero fun which _ => ?_)).trans (add_zero _)
    change (0 : ℝ) * _ * _ = 0
    ring

end Transformer.TwoBases.TwoRoads
