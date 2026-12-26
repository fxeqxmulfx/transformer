module

public import Transformer.TwoBases.TablePrice.ClockHeight
public import Transformer.TwoBases.TablePrice.HeightAbove
public import Transformer.TwoBases.TablePrice.RecordedLeast

/-!
# The recorded splits: the price falls as the height grows, up to the clock's

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E, and
`experiments/capri_milli_mixed/README.md`, *What the scores are made of*. The *height* of a layer is
the mean lift of all its answers, and the clock that leads by `1` has the height `96 / 97`.
`ClockHeight.lean` has bounds for the price of a layer of a given height that leads by `1` at the
seen pairs of a recorded split. They fall as the height grows, but that the prices do was open.

Price and height are linear along the mixes of a layer with the clock (`LayerMix.lean`). So where
the clock is the cheaper of the two, all mixes are cheaper than the layer, and that is all that the
first two theorems add to the order against the clock.

* `recorded_height_falls`: with complex weights, for each layer of less height than the clock and
  each greater height up to the clock's, the mix of that height is cheaper.
* `recorded_height_falls_real`: with real weights the same for layers of at most the height `0.95`.
* `recorded_real_clock_le`: what is known with real weights by the height: up to `0.95` and from
  `96 / 97` on no layer that leads at the seen pairs is cheaper than the clock. Between them it is
  open.
* `exists_height_price`: what the construction of `exists_height` costs, as a formula.

From the clock's height on the least price is in proportion to the height (`HeightAbove.lean`). So
with complex weights the prices have their only bottom at the clock. They are least prices for a
lead of `1` at the seen pairs and not a path that a network takes.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {seed : Fin 10} {layer : Layer (ZMod 97)} {height : ℝ}

/-- The height of a clock that writes the label of the answer less its mean. -/
lemma sum_lift_clock {clock : Layer (ZMod 97)}
    (label : ∀ x c q, clock.scores x c q = centered (Pi.single (x + c) 1) q) :
    ∑ pair, clock.lift pair = 9409 * (96 / 97) := by
  rw [Layer.sum_lift_of_scores (gain := 1) fun x c q => by
    rw [label, Complex.ofReal_one, one_mul], ZMod.card]
  norm_num

/-- **With complex weights the prices fall as the height grows, up to the clock's.** On a recorded
split take any layer that leads by `1` at the seen pairs and any height that is greater than its own
and at most `96 / 97`. Some mix of the layer with the clock leads there too, has this height and is
cheaper than the layer.

This is `recorded_height_dearer`, the clock being cheaper than the layer, and a straight line
between the two. By how much the mix is cheaper is not said, and the hidden pairs may come out in
any way. -/
theorem recorded_height_falls (leads : layer.Leads (recordedSeen seed))
    (above : ∑ pair, layer.lift pair < 9409 * height) (below : height ≤ 96 / 97) :
    ∃ part, 0 < part ∧ part ≤ 1 ∧
      (layer.mix (clockLayer univ) part).Leads (recordedSeen seed) ∧
        ∑ pair, (layer.mix (clockLayer univ) part).lift pair = 9409 * height ∧
          (layer.mix (clockLayer univ) part).price < layer.price :=
  exists_mix_of_height leads (fun pair _ => leads_clockLayer univ pair (by simp))
    (recorded_height_dearer leads (by linarith)) above
    (by rw [sum_lift_clock scores_clockLayer_univ]; linarith)

/-- **The same with real weights, for a layer of at most the height `0.95`**, by the mixes with the
clock with real weights. Between `0.95` and `96 / 97` it is not known whether some layer with real
weights is cheaper than the clock, and nothing is said of it. -/
theorem recorded_height_falls_real (leads : layer.Leads (recordedSeen seed)) (real : layer.IsReal)
    (low : ∑ pair, layer.lift pair ≤ 9409 * (95 / 100))
    (above : ∑ pair, layer.lift pair < 9409 * height) (below : height ≤ 96 / 97) :
    ∃ part, 0 < part ∧ part ≤ 1 ∧ (layer.mix (realClockLayer _) part).IsReal ∧
      (layer.mix (realClockLayer _) part).Leads (recordedSeen seed) ∧
        ∑ pair, (layer.mix (realClockLayer _) part).lift pair = 9409 * height ∧
          (layer.mix (realClockLayer _) part).price < layer.price := by
  obtain ⟨part, positive, le_one, rest⟩ := exists_mix_of_height leads (leads_realClockLayer _)
    (recorded_low_height_dearer leads real low) above
    (by rw [sum_lift_clock scores_realClockLayer]; linarith)
  exact ⟨part, positive, le_one, real.mix isReal_realClockLayer _, rest⟩

/-- **Where no layer with real weights is cheaper than the clock**, by the height, on a recorded
split: at heights of at most `0.95`, and at `96 / 97` or more. The layer leads by `1` at the seen
pairs.

So if some layer with real weights leads there for less than one clock, its height lies strictly
between `0.95` and `96 / 97`, about `0.99`. Whether there is one is open. -/
theorem recorded_real_clock_le (leads : layer.Leads (recordedSeen seed)) (real : layer.IsReal)
    (far : ∑ pair, layer.lift pair ≤ 9409 * (95 / 100) ∨
      9409 * (96 / 97) ≤ ∑ pair, layer.lift pair) :
    (realClockLayer (ZMod 97)).price ≤ layer.price := by
  rcases far with low | high
  · exact (recorded_low_height_dearer leads real low).le
  · have : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩
    have least := (isLeast_real_price_of_height odd_card (recordedSeen seed)
      (height := (∑ pair, layer.lift pair) / 9409) (by rw [cast_card_97]; linarith)).2
        ⟨layer, ⟨real, leads, by rw [cast_card_97]; ring⟩, rfl⟩
    rw [price_realClockLayer odd_card]
    rw [cast_card_97] at least ⊢
    refine le_trans ?_ least
    have scaled := mul_le_mul_of_nonneg_left high (Real.sqrt_nonneg (2 * 97 : ℝ))
    linarith

/-- **A layer of any height up to the clock's, with its price**: the clock with real weights less a
multiple of its scores at the hidden pairs, which may be any 500. The price is that of the clock,
`96 √194`, and `(9409 · 97 / 96) √(96 / 97)` more for each unit that the height lacks.

At the height `0.937` the multiple is `1` and the hidden pairs get no scores. Below it the multiple
is greater and the hidden answers stand under the mean candidate, at the height `1 / 2` by `8.2`. A
lead of `1` at the seen pairs leaves no other way (`Layer.Leads.hidden_lift_le`), so these are no
layers with a part of a clock and hidden answers near the mean candidate.

That no layer of the height costs less is not said. The bounds of `recorded_height_le` lie well
below: at the height `1 / 2` this is more than four clocks, and they give less than two. -/
theorem exists_height_price {seen : Finset (ZMod 97 × ZMod 97)} (count : #seen = 8909)
    (low : height ≤ 96 / 97) : ∃ layer : Layer (ZMod 97), layer.IsReal ∧ layer.Leads seen ∧
      ∑ pair, layer.lift pair = 9409 * height ∧
      layer.price = 96 * √194 + (96 / 97 - height) * (9409 * 97 / 96) * √(96 / 97) := by
  obtain ⟨layer, real, leads, sum, price⟩ := exists_less_table odd_card seen
    (gain := (96 / 97 - height) * (9409 * 97 / (96 * 500)))
    (mul_nonneg (sub_nonneg.mpr low) (by norm_num))
  rw [card_hidden, count, cast_card_97] at sum price
  refine ⟨layer, real, leads, sum.trans (by push_cast; ring), ?_⟩
  rw [price, show (2 * 97 : ℝ) = 194 by norm_num, show 1 - 1 / (97 : ℝ) = 96 / 97 by norm_num]
  push_cast
  ring

/-! The witnesses, on the split of seed 4: from a layer of the height `0.94`, which lifts the hidden
answers by little, to a mix of the height `0.97`, and the two ends of `recorded_real_clock_le`. -/

example : ∃ (layer : Layer (ZMod 97)) (part : ℝ), ∑ pair, layer.lift pair = 9409 * (94 / 100) ∧
    ∑ pair, (layer.mix (clockLayer univ) part).lift pair = 9409 * (97 / 100) ∧
      (layer.mix (clockLayer univ) part).price < layer.price := by
  obtain ⟨layer, -, leads, sum, -⟩ := exists_height_price (height := 94 / 100) (recorded_card 4)
    (by norm_num)
  obtain ⟨part, -, -, -, rest⟩ := recorded_height_falls (height := 97 / 100) leads
    (by rw [sum]; norm_num) (by norm_num)
  exact ⟨layer, part, sum, rest⟩

example : ∃ (layer : Layer (ZMod 97)) (part : ℝ), ∑ pair, layer.lift pair = 9409 * (94 / 100) ∧
    (layer.mix (realClockLayer _) part).IsReal ∧
      ∑ pair, (layer.mix (realClockLayer _) part).lift pair = 9409 * (97 / 100) ∧
        (layer.mix (realClockLayer _) part).price < layer.price := by
  obtain ⟨layer, real, leads, sum, -⟩ := exists_height_price (height := 94 / 100) (recorded_card 4)
    (by norm_num)
  obtain ⟨part, -, -, mixed, -, rest⟩ := recorded_height_falls_real (height := 97 / 100) leads real
    (by rw [sum]; norm_num) (by rw [sum]; norm_num) (by norm_num)
  exact ⟨layer, part, sum, mixed, rest⟩

example := recorded_real_clock_le (leads_realClockLayer (recordedSeen 4)) isReal_realClockLayer
  (.inr (sum_lift_clock scores_realClockLayer).ge)

example : ∃ layer : Layer (ZMod 97), (realClockLayer (ZMod 97)).price ≤ layer.price := by
  obtain ⟨layer, real, leads, sum, -⟩ := exists_height_price (height := 94 / 100) (recorded_card 4)
    (by norm_num)
  exact ⟨layer, recorded_real_clock_le leads real (.inl (by rw [sum]; norm_num))⟩

end Transformer.TwoBases.TablePrice
