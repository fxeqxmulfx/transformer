module

public import Transformer.TwoBases.TwoRoads.AnyScores
public import Transformer.TwoBases.TwoRoads.KeptLabels
public import Transformer.TwoBases.TwoRoads.RealCosts

/-!
# What every network with real weights pays whose scores are right to the last digit

Source: `experiments/capri_milli_convergence/tracks/roads.md`: what each road costs, for units of
both roads with real weights, in any numbers and any mix. The *price* is the sum over the units of
the product of the sizes of their three parts, and the weight decay pays for the square of all
weights.

* `network_price_ge`, `network_decay_ge`: if the two roads write **the plain labels by themselves**,
  without the guess of the standstill, the price is `97 · √9312` at least and the square of all
  weights `291 · 9312 ^ (1 / 3)`, near `6122`.
* `missed_price_ge`, `missed_decay_ge`: if they write **what the guess misses**, as in `networkLoss`
  of `Defs`, where the guess is given, it is `95 · √9312` and `285 · 9312 ^ (1 / 3)`, near `5996`.
  This is where the squared error of `networkLoss` is `0`.

With complex weights the two numbers for the labels are reached by each road alone (`Price`,
`PriceCommon`, `DecayPrice`).

**What this does not say.** No network with real weights is said to come near these numbers, and
nothing here tells which road is the cheaper one with real weights. With a weight decay a network
does not write its scores to the last digit; `LeastLoss` has the loss for that case.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question fact97)
open Transformer.TwoBases.Standstill (label missed)

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

/-- A third root in numbers. -/
lemma third_root_bounds : 21.038 < (9312 : ℝ) ^ (1 / 3 : ℝ) := by
  refine lt_of_pow_lt_pow_left₀ 3 (by positivity) ?_
  rw [← Real.rpow_natCast ((9312 : ℝ) ^ (1 / 3 : ℝ)), ← Real.rpow_mul (by norm_num)]
  norm_num

section Labels

variable {common : CommonWeights k} {other : OtherWeights l}
  (fits : ∀ question candidate, commonScores common (question, candidate) +
    otherScores other (question, candidate) = label question candidate)

include fits

/-- **Two roads that write the plain labels by themselves pay `97 · √9312` in products.** -/
theorem network_price_ge :
    97 * √9312 ≤ ∑ which, realPrice common which + ∑ which, realPrice other which := by
  have costs := (network_costs_of_family (EuclideanSpace.basisFun (ZMod 97) ℂ).orthonormal fits
    fun which => label_keeps _).1
  rw [ZMod.card] at costs
  exact_mod_cast costs

/-- **Two roads that write the plain labels by themselves have weights of the square
`291 · 9312 ^ (1 / 3)` at least**, above `6122`, whatever the share of each road is. -/
theorem network_decay_ge : 291 * (9312 : ℝ) ^ (1 / 3 : ℝ) ≤ ‖common‖ ^ 2 + ‖other‖ ^ 2 ∧
    6122 < ‖common‖ ^ 2 + ‖other‖ ^ 2 := by
  have costs := (network_costs_of_family (EuclideanSpace.basisFun (ZMod 97) ℂ).orthonormal fits
    fun which => label_keeps _).2
  rw [ZMod.card] at costs
  push_cast at costs
  have root := third_root_bounds
  norm_num at root
  constructor <;> linarith

end Labels

section Missed

variable {common : CommonWeights k} {other : OtherWeights l}

/-- What two roads pay for the scores that the guess of the standstill misses. -/
lemma missed_costs (fits : commonScores common + otherScores other = missedScores) :
    95 * √9312 ≤ ∑ which, realPrice common which + ∑ which, realPrice other which ∧
      285 * (9312 : ℝ) ^ (1 / 3 : ℝ) ≤ ‖common‖ ^ 2 + ‖other‖ ^ 2 := by
  have costs := network_costs_of_family (scores := missed) (common := common) (other := other)
    (orthonormal_characterVector.comp (fun which : {character : ZMod 96 // character ≠ 0} =>
      (which : ZMod 96)) Subtype.val_injective)
    (fun question candidate => congrArg (fun scores : Scores => scores (question, candidate)) fits)
    fun which => missed_keeps (characterVector_zero _) (sum_characterVector which.2)
  have number : Fintype.card {character : ZMod 96 // character ≠ 0} = 95 := by
    rw [Fintype.card_subtype_compl, Fintype.card_subtype_eq, ZMod.card]
  rw [number] at costs
  push_cast at costs
  exact ⟨costs.1, by linarith [costs.2]⟩

/-- **Two roads that give what the guess misses pay `95 · √9312` in products.** The guess of the
standstill is given, as in `networkLoss`, and the squared error there is `0`. -/
theorem missed_price_ge (fits : commonScores common + otherScores other = missedScores) :
    95 * √9312 ≤ ∑ which, realPrice common which + ∑ which, realPrice other which :=
  (missed_costs fits).1

/-- **Two roads that give what the guess misses have weights of the square `285 · 9312 ^ (1 / 3)` at
least**, above `5995`. -/
theorem missed_decay_ge (fits : commonScores common + otherScores other = missedScores) :
    285 * (9312 : ℝ) ^ (1 / 3 : ℝ) ≤ ‖common‖ ^ 2 + ‖other‖ ^ 2 ∧
      5995 < ‖common‖ ^ 2 + ‖other‖ ^ 2 := by
  have root := third_root_bounds
  norm_num at root
  have costs := (missed_costs fits).2
  exact ⟨costs, by linarith⟩

end Missed

/-- Two networks of which this speaks: the common road with a unit for each division writes the
labels, or what the guess misses, and the other road is idle. -/
example : 6122 < ‖writeScores (WithLp.toLp 2 fun place => label place.1 place.2)‖ ^ 2 +
      ‖(0 : OtherWeights (Fin 2))‖ ^ 2 ∧
    5995 < ‖writeScores missedScores‖ ^ 2 + ‖(0 : OtherWeights (Fin 2))‖ ^ 2 := by
  have idle : otherScores (0 : OtherWeights (Fin 2)) = 0 := by
    simpa [otherScores] using roadScores_smul otherCut 0 (0 : OtherWeights (Fin 2))
  constructor
  · refine (network_decay_ge fun question candidate => ?_).2
    rw [commonScores_writeScores, idle]
    exact add_zero _
  · exact (missed_decay_ge (by rw [commonScores_writeScores, idle, add_zero])).2

end Transformer.TwoBases.TwoRoads
