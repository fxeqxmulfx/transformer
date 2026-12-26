module

public import Transformer.TwoBases.TablePrice.Flips
public import Transformer.TwoBases.TablePrice.Real

/-!
# What the price of a layer says of the answers of the hidden pairs

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E, and the question of the page,
why training ends at right answers on pairs that it never saw. The *lift* of an answer is its score
less the mean score of the candidates, the measure of the experiment
(`experiments/capri_milli_mixed/README.md`). A clock that leads by `1` lifts every answer by
`1 - 1 / |G|` at least. A table of the seen pairs is silent at the hidden ones and lifts their
answers by `0`, and the tables of the experiment sink them.

* `seen_lift_le`: if the hidden pairs are spread out (`IsSpread`), what a layer lifts the answers of
  the seen pairs by, less what it lifts those of the hidden pairs by, is at most `√(1 + limit)`
  times its price. For all pairs alike the factor is `√|G|`.
* `Layer.Leads.card_le_of_spread`: so a layer that leads by `1` at the seen pairs pays for what it
  leaves undone at the hidden ones.
* `Layer.Leads.hidden_lift_ge`: and one that is no dearer than the clock must lift the answers of
  the hidden pairs.
* `Layer.IsReal.sum_lift_le`: with real weights all lifts together are at most `√(|G| / 2)` times
  the price. With the weight `-1` at the hidden pairs this file has no better factor for real units
  than the one for complex ones, `√(1 + limit)`, which does not order the two for real weights.
  `RecordedReal.lean` orders them, with other weights and a bound for real units.

The layers have any number of units of any kind, with complex weights if real ones are not named.
`Recorded.lean` has the numbers for the splits of the experiment.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {limit : ℝ}

/-- **The seen answers' lift against the hidden ones'.** Nothing is asked of the scores of the
layer. -/
theorem seen_lift_le (limit_nonneg : 0 ≤ limit) (spread : IsSpread seen limit) (layer : Layer G) :
    ∑ pair ∈ seen, layer.lift pair - ∑ pair ∈ seenᶜ, layer.lift pair ≤
      √(1 + limit) * layer.price := by
  have split : ∑ pair, sign seen pair * layer.lift pair =
      ∑ pair ∈ seen, layer.lift pair - ∑ pair ∈ seenᶜ, layer.lift pair := by
    rw [← sum_add_sum_compl seen, sub_eq_add_neg, ← sum_neg_distrib]
    congr 1
    · exact sum_congr rfl fun pair member => by rw [sign, ite_eq_left member, one_mul]
    · exact sum_congr rfl fun pair member => by
        rw [sign, ite_eq_right (mem_compl.mp member), neg_one_mul]
  have units : ∑ j, (weighedPairing (sign seen) (layer.left j) (layer.right j)
      (centered (layer.out j))).re = ∑ pair, sign seen pair * layer.lift pair := by
    have h := congrArg Complex.re (sum_weighedPairing layer (sign seen))
    rw [Complex.re_sum, Complex.re_sum] at h
    simp only [Complex.re_ofReal_mul] at h
    exact h
  rw [← split, ← units, Layer.price, mul_sum]
  exact sum_le_sum fun j _ => Layer.re_centered_le (Real.sqrt_nonneg _)
    (norm_sign_pairing_le limit_nonneg spread _ _ _)

/-- **What a layer pays for the hidden answers that it does not lift.** -/
theorem Layer.Leads.card_le_of_spread {layer : Layer G} (leads : layer.Leads seen)
    (limit_nonneg : 0 ≤ limit) (spread : IsSpread seen limit) :
    (1 - 1 / (Fintype.card G : ℝ)) * #seen ≤
      √(1 + limit) * layer.price + ∑ pair ∈ seenᶜ, layer.lift pair := by
  have h : #seen • (1 - 1 / (Fintype.card G : ℝ)) ≤ ∑ pair ∈ seen, layer.lift pair :=
    card_nsmul_le_sum _ _ _ fun pair member => leads.le_lift member
  rw [nsmul_eq_mul] at h
  linarith [seen_lift_le limit_nonneg spread layer]

/-- **A layer that is no dearer than the clock lifts the answers of the hidden pairs**, if they are
spread out and it leads by `1` at the seen ones. The bound is of use when `√(1 + limit)` is below
`#seen / |G|²` times `√|G|`. -/
theorem Layer.Leads.hidden_lift_ge {layer : Layer G} (leads : layer.Leads seen)
    (limit_nonneg : 0 ≤ limit) (spread : IsSpread seen limit)
    (cheap : layer.price ≤ (Fintype.card G - 1) * √(Fintype.card G : ℝ)) :
    (1 - 1 / (Fintype.card G : ℝ)) * #seen -
      √(1 + limit) * ((Fintype.card G - 1) * √(Fintype.card G : ℝ)) ≤
        ∑ pair ∈ seenᶜ, layer.lift pair := by
  linarith [leads.card_le_of_spread limit_nonneg spread,
    mul_le_mul_of_nonneg_left cheap (Real.sqrt_nonneg (1 + limit))]

omit [DecidableEq G] in
/-- **All lifts together, with real weights**: at most `√(|G| / 2)` times the price, on a group of
odd order. The clock with real weights attains it. -/
theorem Layer.IsReal.sum_lift_le {layer : Layer G} (real : layer.IsReal)
    (odd : Odd (Fintype.card G)) :
    ∑ pair, layer.lift pair ≤ √(Fintype.card G / 2 : ℝ) * layer.price := by
  have units : ∑ j, (weighedPairing (fun _ => 1) (layer.left j) (layer.right j)
      (centered (layer.out j))).re = ∑ pair, layer.lift pair := by
    have h := congrArg Complex.re (sum_weighedPairing layer fun _ => 1)
    rw [Complex.re_sum, Complex.re_sum] at h
    simp only [Complex.re_ofReal_mul, one_mul] at h
    exact h
  rw [← units, Layer.price, mul_sum]
  exact sum_le_sum fun j _ => Layer.re_centered_le (Real.sqrt_nonneg _)
    (norm_weighedPairing_one_real_le odd (fun x => (real j x).1) (transform_centered_zero _))

omit [DecidableEq G] in
/-- The scores of a layer that is silent at a pair do not lift its answer. -/
lemma Layer.lift_eq_zero {layer : Layer G} {pair : G × G}
    (silent : ∀ q, layer.scores pair.1 pair.2 q = 0) : layer.lift pair = 0 := by
  simp [Layer.lift, centered, silent]

/-- What has the scores of the table of the seen pairs lifts no hidden answer. -/
lemma sum_hidden_lift_eq_zero {layer : Layer G}
    (same : ∀ x c q, layer.scores x c q = (tableLayer seen).scores x c q) :
    ∑ pair ∈ seenᶜ, layer.lift pair = 0 :=
  sum_eq_zero fun pair hidden => Layer.lift_eq_zero fun q => by
    rw [same, scores_tableLayer, ite_eq_right (mem_compl.mp hidden)]

/-! The witnesses: with every pair seen the limit is `|G|`, and the clock is as cheap as asked. -/

example := (isReal_tableLayer (univ : Finset (ZMod 5 × ZMod 5))).sum_lift_le
  (by rw [ZMod.card]; decide)

example := seen_lift_le (Nat.cast_nonneg _) isSpread_univ (clockLayer (univ : Finset (ZMod 5)))

example := Layer.Leads.card_le_of_spread (layer := clockLayer (univ : Finset (ZMod 5)))
  (fun pair _ => leads_clockLayer univ pair (by simp)) (Nat.cast_nonneg _) isSpread_univ

example := Layer.Leads.hidden_lift_ge (layer := clockLayer (univ : Finset (ZMod 5)))
  (fun pair _ => leads_clockLayer univ pair (by simp)) (Nat.cast_nonneg _) isSpread_univ
  (by rw [price_clockLayer, card_univ])

end Transformer.TwoBases.TablePrice
