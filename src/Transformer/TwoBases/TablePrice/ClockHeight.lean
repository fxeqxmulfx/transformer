module

public import Transformer.TwoBases.Roads
public import Transformer.TwoBases.TablePrice.RecordedReal
public import Transformer.TwoBases.TablePrice.SunkPrice

/-!
# The recorded splits: a price by how much of a clock there is

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E, and
`experiments/capri_milli_mixed/README.md`, *What the scores are made of*. The trained network has a
clock and a table side by side, so neither the price of a clock alone nor that of a layer without
one is about it. The *height* here is the mean lift of all 9,409 answers. It is the lift of the
clock among the terms of the scores, for all other terms lift the answers by nothing on the mean
(`Roads.lean`), and the experiment measures it at any update. The whole clock that leads by `1` has
the height `96 / 97`.

* `sum_lift_eq_clockPart`: the height is what the clock part of the scores lifts every answer by.
* `recorded_height_le`: what a layer pays at least that leads by `1` at the seen pairs, by its
  height. The bounds, one for any weights and one for real ones, fall as the height grows.
* `recorded_low_height_dearer`: below the height `0.95` a layer with real weights is dearer than the
  clock.
* `exists_height`: with real weights some layer of any height up to `96 / 97` costs less than one
  clock and `7.08` more for each unit that the height lacks.
* `Layer.Leads.hidden_lift_le`: such a layer has a height below `0.937` only by hidden answers under
  the mean candidate. The recorded networks with most hidden pairs wrong have theirs near it. When
  their mean lift of the seen answers is brought to `96 / 97`, their heights are `0.93` to `0.95`,
  and lower ones are not like them.

So the bounds from below and the price of this construction fall as the clock grows. That the prices
themselves fall is in `HeightFalls.lean`, and nothing is said of training. The numbers are for a
lead of `1` at every seen pair, which no recorded network with most hidden pairs wrong has.
`SeenLift.lean` has bounds for the lifts of the seen answers alone. A network is no layer of product
units.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

/-- **The lifts of the answers sum to `|G|²` times the lift of the clock part**, the mean score at
the answers of the part of the scores that is a function of `q - x - c`. -/
theorem sum_lift_eq_clockPart {G : Type*} [AddCommGroup G] [Fintype G] (layer : Layer G) :
    ∑ pair, layer.lift pair = Fintype.card G ^ 2 *
      clockPart (fun x c q => (centered (layer.scores x c) q).re) 0 0 0 := by
  have none := sum_lift_nonClock fun x c q => (centered (layer.scores x c) q).re
  have same : ∀ x c : G, clockPart (fun x c q => (centered (layer.scores x c) q).re) x c (x + c) =
      clockPart (fun x c q => (centered (layer.scores x c) q).re) 0 0 0 := fun x c => by
    have move := shiftInvariant_clockPart
      (fun x c q => (centered (layer.scores x c) q).re) x c 0 0 0
    simpa only [zero_add] using move
  have lifts : ∀ x c : G, layer.lift (x, c) = (centered (layer.scores x c) (x + c)).re :=
    fun _ _ => rfl
  simp only [same, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul] at none
  simp only [Fintype.sum_prod_type, lifts]
  linear_combination none

variable {layer : Layer (ZMod 97)} {height : ℝ}

/-- **What a layer pays by the height of its clock** on a recorded split, if it leads by `1` at the
seen pairs: a bound for any layer, and a second one for layers with real weights. Neither asks
anything of the hidden pairs. -/
theorem recorded_height_le {seed : Fin 10} (leads : layer.Leads (recordedSeen seed))
    (value : ∑ pair, layer.lift pair = 9409 * height) :
    96 / 97 * 8909 - 9409 * height ≤ √5 * layer.price ∧
      (layer.IsReal → 145 / 100 * (96 / 97 * 8909) - 45 / 100 * (9409 * height) ≤
        654 / 100 * layer.price) := by
  have few := (abs_le.mp (recorded_sunk_le seed layer)).1
  have lifted := leads.card_mul_le_sum_lift
  rw [recorded_card, cast_card_97] at lifted
  rw [← sum_add_sum_compl (recordedSeen seed)] at value
  norm_num at lifted
  refine ⟨by linarith, fun real => ?_⟩
  linarith [recorded_real_card_le leads real]

/-- **A layer whose clock has at most the height `0.95` is dearer than the whole clock.** On a
recorded split it leads by `1` at the seen pairs, its weights are real, and all lifts together are
at most those of a clock of that height. The whole clock has the height `96 / 97`, about `0.99`.

It is about the product of the three sizes, not about the plain weight decay, and about least
prices, not about where training ends. -/
theorem recorded_low_height_dearer {seed : Fin 10} (leads : layer.Leads (recordedSeen seed))
    (real : layer.IsReal) (low : ∑ pair, layer.lift pair ≤ 9409 * (95 / 100)) :
    (realClockLayer (ZMod 97)).price < layer.price := by
  have h := (recorded_height_le (height := (∑ pair, layer.lift pair) / 9409) leads (by ring)).2 real
  linarith [price_realClock_lt]

/-- **How a layer that leads at the seen pairs comes to a small height**: by its hidden answers. If
it leads by `1` at 8,909 seen pairs, whichever they are, the 500 hidden answers are lifted by at
most `18.82 · height - 17.63` on the mean.

So below the height `0.937` they stand under the mean candidate on the mean, and at the height
`1 / 2` by more than `8`. A layer with half a clock, the lead at all seen pairs and hidden answers
near the mean candidate does not exist. -/
theorem Layer.Leads.hidden_lift_le {seen : Finset (ZMod 97 × ZMod 97)} (count : #seen = 8909)
    (leads : layer.Leads seen) (value : ∑ pair, layer.lift pair = 9409 * height) :
    ∑ pair ∈ seenᶜ, layer.lift pair ≤ 9409 * height - 96 / 97 * 8909 := by
  have lifted := leads.card_mul_le_sum_lift
  rw [count, cast_card_97] at lifted
  rw [← sum_add_sum_compl seen] at value
  norm_num at lifted
  linarith

/-- **A layer of any height up to that of the clock**, with real weights: the clock less a multiple
of its scores at the hidden pairs, which may be any 500. Below the height `0.937` the multiple is
greater than `1` and turns the hidden answers down. The layer leads by `1` at the seen pairs and
costs less than one clock and `7.08` more for each unit that the height lacks. That no layer of the
height does it for less is not said. -/
theorem exists_height {seen : Finset (ZMod 97 × ZMod 97)} (count : #seen = 8909)
    (low : height < 96 / 97) : ∃ layer : Layer (ZMod 97), layer.IsReal ∧ layer.Leads seen ∧
      ∑ pair, layer.lift pair = 9409 * height ∧
      layer.price < (1 + 708 / 100 * (96 / 97 - height)) * (realClockLayer (ZMod 97)).price := by
  have lacks : 0 < 96 / 97 - height := sub_pos.mpr low
  obtain ⟨layer, real, leads, sum, price⟩ := exists_less_table odd_card seen
    (gain := (96 / 97 - height) * (9409 * 97 / (96 * 500))) (by positivity)
  obtain ⟨-, double, -, unit⟩ := sunk_numbers
  rw [card_hidden, count, cast_card_97] at sum price
  refine ⟨layer, real, leads, sum.trans (by push_cast; ring), ?_⟩
  rw [price, price_realClockLayer odd_card, cast_card_97]
  have scaled := mul_lt_mul_of_pos_left (show √(1 - 1 / (97 : ℝ)) * (9409 * 97 / 96) <
    708 / 100 * ((97 - 1) * √(2 * 97)) by linarith) lacks
  push_cast
  linarith

/-! The witnesses: a layer of the height `1 / 2`, whose hidden answers are turned down. -/

example : ∃ layer : Layer (ZMod 97), layer.Leads (recordedSeen 4) ∧
    ∑ pair ∈ (recordedSeen 4)ᶜ, layer.lift pair < 500 * -8 := by
  obtain ⟨layer, -, leads, value, -⟩ := exists_height (height := 1 / 2) (recorded_card 4)
    (by norm_num)
  exact ⟨layer, leads, (leads.hidden_lift_le (recorded_card 4) value).trans_lt (by norm_num)⟩

example : ∃ layer : Layer (ZMod 97), layer.IsReal ∧ layer.Leads (recordedSeen 4) ∧
    145 / 100 * (96 / 97 * 8909) - 45 / 100 * (9409 * (1 / 2)) ≤ 654 / 100 * layer.price ∧
      layer.price < (1 + 708 / 100 * (96 / 97 - 1 / 2)) * (realClockLayer (ZMod 97)).price := by
  obtain ⟨layer, real, leads, value, less⟩ := exists_height (height := 1 / 2) (recorded_card 4)
    (by norm_num)
  exact ⟨layer, real, leads, (recorded_height_le leads value).2 real, less⟩

example : ∃ layer : Layer (ZMod 97), (realClockLayer (ZMod 97)).price < layer.price := by
  obtain ⟨layer, real, leads, value, -⟩ := exists_height (height := 1 / 2) (recorded_card 4)
    (by norm_num)
  exact ⟨layer, recorded_low_height_dearer leads real (by rw [value]; norm_num)⟩

end Transformer.TwoBases.TablePrice
