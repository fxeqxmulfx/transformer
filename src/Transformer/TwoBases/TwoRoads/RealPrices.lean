module

public import Transformer.TwoBases.TwoRoads.CheapCommon
public import Transformer.TwoBases.TwoRoads.Costs
public import Transformer.TwoBases.TwoRoads.PriceReal

/-!
# With real weights the products of the common road are a third of a percent smaller

Source: `experiments/capri_milli_convergence/tracks/roads.md`: what each road costs in the size of
the products that have to grow. The network is that of `Defs`: real weights, the guess of the
standstill is given, and a road alone has to give all that it misses.

* `other_alone_price_ge`: the products of the other road alone add up to `190 · √4656` at least,
  near `12964.6`, whatever the number of its units is.
* `sum_realPrice_cheapWeights`: the common road alone does it for `188 · √4656 + √9312`, near
  `12924.7`.
* `common_cheaper`: so it is cheaper than every network of the other road, by more than `39`.

With complex weights the two roads pay the same for the plain labels (`Price`). With real ones a
wave cannot be had whole by one unit, nor can a character that is not real, and the other road pays
`√2` times `95 · √9312` or more. The weights here of the common road pay `√2` times as much for 94
of the 95 characters too. What is left between the roads is one character, the Legendre symbol.

**What this does not say.** The price is not the weight decay, which goes with the power `2 / 3` of
the products and so also counts how many units share the work. Which road needs the lower weight
decay with real weights is open. A difference of one part in 320 is no reason for a share of 30 to
2, and nothing here says that descent finds the cheaper road.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.DirichletClocks (chi)
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)

attribute [local instance] fact97

variable {l : Type*} [Fintype l]

/-- **The other road alone pays `190 · √4656` at least** with real weights, for giving all that the
guess of the standstill misses. -/
theorem other_alone_price_ge {other : OtherWeights l} (fits : otherScores other = missedScores) :
    190 * √4656 ≤ ∑ which, realPrice other which := by
  have held : ⟪missedScores, otherScores other⟫_ℝ ≤ √4656 * ∑ which, realPrice other which := by
    rw [otherScores, roadScores_eq_sum, inner_sum, mul_sum]
    exact sum_le_sum fun which _ => inner_missedScores_other_le _ _ _
  rw [fits, real_inner_self_eq_norm_sq, norm_sq_missedScores] at held
  have root := Real.mul_self_sqrt (show (0 : ℝ) ≤ 4656 by norm_num)
  refine le_of_mul_le_mul_left (le_trans (le_of_eq ?_) held)
    (Real.sqrt_pos.2 (show (0 : ℝ) < 4656 by norm_num))
  linear_combination 190 * root

/-- Each of the nine units of a character has the product `√4656 / 4.5`. -/
lemma realPrice_cheapWeights_some (which : NotReal × ZMod 3 × ZMod 3) :
    realPrice cheapWeights (some which) = 48 * (√4656 / 216) := by
  obtain ⟨⟨character, not_real⟩, turn, other⟩ := which
  have not_real' : -character + -character ≠ 0 := fun zero => not_real (by
    rwa [← neg_add, neg_eq_zero] at zero)
  have one : realSize (firstPart cheapWeights (some (⟨character, not_real⟩, turn, other))) = √48 :=
    congrArg Real.sqrt (sum_turned_sq not_real turn)
  have two : realSize (secondPart cheapWeights (some (⟨character, not_real⟩, turn, other))) = √48 :=
    congrArg Real.sqrt (sum_turned_sq_units not_real' other)
  have three : realSize (thirdPart cheapWeights (some (⟨character, not_real⟩, turn, other))) =
      √4656 / 216 := by
    have row (summand : ZMod 97) : ∑ candidate, (phase (-(turn + other)) *
        chi (-character) (candidate - summand)).re ^ 2 = 48 :=
      (Equiv.sum_comp (Equiv.subRight summand) fun number =>
        (phase (-(turn + other)) * chi (-character) number).re ^ 2).trans
          (sum_turned_sq not_real' _)
    have total : ∑ pair : ZMod 97 × ZMod 97, ((phase (-(turn + other)) *
        chi (-character) (pair.2 - pair.1)).re / 216) ^ 2 = 4656 / 216 ^ 2 := by
      simp only [div_pow, ← sum_div]
      rw [Fintype.sum_prod_type, sum_congr rfl fun summand _ => row summand, sum_const, card_univ,
        ZMod.card, nsmul_eq_mul]
      norm_num
    refine (congrArg Real.sqrt total).trans ?_
    rw [Real.sqrt_div (by norm_num), Real.sqrt_sq (by norm_num)]
  rw [realPrice, one, two, three, Real.mul_self_sqrt (by norm_num)]

/-- The unit of the Legendre symbol has the product `√9312`. -/
lemma realPrice_cheapWeights_none : realPrice cheapWeights none = √9312 := by
  have three : realSize (thirdPart cheapWeights none) = √9312 := by
    refine congrArg Real.sqrt ?_
    change ∑ pair : ZMod 97 × ZMod 97, legendre (pair.2 - pair.1) ^ 2 = 9312
    have row (summand : ZMod 97) : ∑ candidate, legendre (candidate - summand) ^ 2 = 96 :=
      (Equiv.sum_comp (Equiv.subRight summand) fun number => legendre number ^ 2).trans
        sum_legendre_sq
    rw [Fintype.sum_prod_type, sum_congr rfl fun summand _ => row summand, sum_const, card_univ,
      ZMod.card, nsmul_eq_mul]
    norm_num
  rw [realPrice, three]
  change realSize legendreNumerator * realSize legendreDenominator * √9312 = √9312
  rw [realSize_legendreNumerator, realSize_legendreDenominator, one_mul, one_mul]

/-- **The common road alone does it for `188 · √4656 + √9312`.** -/
theorem sum_realPrice_cheapWeights :
    ∑ which, realPrice cheapWeights which = 188 * √4656 + √9312 := by
  have count : Fintype.card NotReal = 94 := by decide
  rw [Fintype.sum_option, realPrice_cheapWeights_none,
    sum_congr rfl fun which _ => realPrice_cheapWeights_some which, sum_const, card_univ,
    Fintype.card_prod, Fintype.card_prod, count, ZMod.card, nsmul_eq_mul]
  push_cast
  ring

/-- **With real weights the common road gets by with smaller products**: there are weights of it
that give all that the guess of the standstill misses, and their products add up to `39` less than
those of any weights of the other road that do the same alone. -/
theorem common_cheaper : ∃ common : CommonWeights CheapUnit, commonScores common = missedScores ∧
    ∀ other : OtherWeights l, otherScores other = missedScores →
      ∑ which, realPrice common which + 39 < ∑ which, realPrice other which := by
  refine ⟨cheapWeights, commonScores_cheapWeights, fun other fits => ?_⟩
  have dear := other_alone_price_ge fits
  have flat := sqrt_other_bounds.1
  have steep := sqrt_common_bounds.2
  norm_num at flat steep
  rw [sum_realPrice_cheapWeights]
  linarith

/-- A network of the other road of which this speaks. -/
example : 190 * √4656 ≤ ∑ which, realPrice (writeScoresOther missedScores) which :=
  other_alone_price_ge (otherScores_writeScoresOther _)

end Transformer.TwoBases.TwoRoads
