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

A part of a dearer layer beside the rest of a clock leads as they do, has a height between theirs
and is cheaper. So:

* `recorded_height_falls`: with complex weights, for each layer of less height than the clock and
  each greater height up to the clock's, some layer of that height is cheaper.
* `recorded_height_falls_real`: with real weights the same for layers of at most the height `0.95`.
* `exists_height_price`: what the construction of `exists_height` costs, as a formula.

Beyond the clock's height the least price is in proportion to the height (`HeightAbove.lean`). So
with complex weights the prices have their only bottom at the clock. They are least prices for a
lead of `1` at the seen pairs and not a path that a network takes.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*}

/-- A part of the second layer beside the rest of the first. -/
noncomputable def Layer.mix (first second : Layer G) (part : ℝ) : Layer G :=
  (first.times (1 - part)).less (second.times (-part))

lemma Layer.scores_mix (first second : Layer G) (part : ℝ) (x c q : G) :
    (first.mix second part).scores x c q =
      ((1 - part : ℝ) : ℂ) * first.scores x c q + (part : ℂ) * second.scores x c q := by
  rw [mix, scores_less, scores_times, scores_times]
  push_cast
  ring

lemma Layer.IsReal.mix {first second : Layer G} (first_real : first.IsReal)
    (second_real : second.IsReal) (part : ℝ) : (first.mix second part).IsReal :=
  (first_real.times _).less (second_real.times _)

lemma Layer.price_mix [Fintype G] (first second : Layer G) {part : ℝ} (nonneg : 0 ≤ part)
    (le_one : part ≤ 1) :
    (first.mix second part).price = (1 - part) * first.price + part * second.price := by
  rw [mix, price_less, price_times _ (sub_nonneg.mpr le_one), price_times_abs, abs_neg,
    abs_of_nonneg nonneg]

variable [AddCommGroup G]

lemma Layer.lift_mix [Fintype G] (first second : Layer G) (part : ℝ) (pair : G × G) :
    (first.mix second part).lift pair = (1 - part) * first.lift pair + part * second.lift pair := by
  have value : centered ((first.mix second part).scores pair.1 pair.2) (pair.1 + pair.2) =
      ((1 - part : ℝ) : ℂ) * centered (first.scores pair.1 pair.2) (pair.1 + pair.2) +
        (part : ℂ) * centered (second.scores pair.1 pair.2) (pair.1 + pair.2) := by
    simp only [centered, scores_mix, sum_add_distrib, ← mul_sum]
    ring
  rw [lift, value, Complex.add_re, Complex.re_ofReal_mul, Complex.re_ofReal_mul]
  rfl

lemma Layer.Leads.mix {first second : Layer G} {seen : Finset (G × G)}
    (first_leads : first.Leads seen) (second_leads : second.Leads seen) {part : ℝ}
    (nonneg : 0 ≤ part) (le_one : part ≤ 1) : (first.mix second part).Leads seen :=
  fun pair member answer wrong => by
    have near := first_leads pair member answer wrong
    have far := second_leads pair member answer wrong
    simp only [Layer.scores_mix, Complex.add_re, Complex.re_ofReal_mul]
    nlinarith

/-- **Between a layer and a cheaper one that has more height**, some mix of the two has any height
between and is cheaper than the first. -/
theorem exists_mix_of_height [Fintype G] {first second : Layer G} {seen : Finset (G × G)}
    (first_leads : first.Leads seen) (second_leads : second.Leads seen)
    (dearer : second.price < first.price) {sum : ℝ} (above : ∑ pair, first.lift pair < sum)
    (below : sum ≤ ∑ pair, second.lift pair) : ∃ layer : Layer G,
      (first.IsReal → second.IsReal → layer.IsReal) ∧ layer.Leads seen ∧
        ∑ pair, layer.lift pair = sum ∧ layer.price < first.price := by
  set low := ∑ pair, first.lift pair
  set high := ∑ pair, second.lift pair
  have wide : 0 < high - low := by linarith
  have positive : 0 < (sum - low) / (high - low) := div_pos (by linarith) wide
  have le_one : (sum - low) / (high - low) ≤ 1 := (div_le_one wide).mpr (by linarith)
  refine ⟨first.mix second ((sum - low) / (high - low)), fun first_real second_real =>
    first_real.mix second_real _, first_leads.mix second_leads positive.le le_one, ?_, ?_⟩
  · simp only [Layer.lift_mix, sum_add_distrib, ← mul_sum]
    change (1 - (sum - low) / (high - low)) * low + (sum - low) / (high - low) * high = sum
    field_simp
    ring
  · rw [Layer.price_mix _ _ positive.le le_one]
    nlinarith

variable {seed : Fin 10} {layer : Layer (ZMod 97)} {height : ℝ}

/-- The height of a clock that writes the label of the answer less its mean. -/
lemma sum_lift_clock {clock : Layer (ZMod 97)}
    (label : ∀ x c q, clock.scores x c q = centered (Pi.single (x + c) 1) q) :
    ∑ pair, clock.lift pair = 9409 * (96 / 97) := by
  rw [sum_congr rfl fun pair _ => Layer.lift_of_scores (gain := 1) fun q => by
    rw [label, Complex.ofReal_one, one_mul], sum_const, card_univ, Fintype.card_prod, ZMod.card]
  norm_num

/-- **With complex weights the prices fall as the height grows, up to the clock's.** On a recorded
split take any layer that leads by `1` at the seen pairs and any height that is greater than its own
and at most `96 / 97`. Some layer that leads there too has this height and is cheaper. By how much
is not said, and the hidden pairs may come out in any way. -/
theorem recorded_height_falls (leads : layer.Leads (recordedSeen seed))
    (above : ∑ pair, layer.lift pair < 9409 * height) (below : height ≤ 96 / 97) :
    ∃ other : Layer (ZMod 97), other.Leads (recordedSeen seed) ∧
      ∑ pair, other.lift pair = 9409 * height ∧ other.price < layer.price := by
  obtain ⟨other, -, rest⟩ := exists_mix_of_height leads
    (fun pair _ => leads_clockLayer univ pair (by simp))
    (recorded_height_dearer leads (by linarith)) above
    (by rw [sum_lift_clock scores_clockLayer_univ]; linarith)
  exact ⟨other, rest⟩

/-- **The same with real weights, for a layer of at most the height `0.95`.** Between `0.95` and
`96 / 97` it is not known whether some layer with real weights is cheaper than the clock, and
nothing is said of it. -/
theorem recorded_height_falls_real (leads : layer.Leads (recordedSeen seed)) (real : layer.IsReal)
    (low : ∑ pair, layer.lift pair ≤ 9409 * (95 / 100))
    (above : ∑ pair, layer.lift pair < 9409 * height) (below : height ≤ 96 / 97) :
    ∃ other : Layer (ZMod 97), other.IsReal ∧ other.Leads (recordedSeen seed) ∧
      ∑ pair, other.lift pair = 9409 * height ∧ other.price < layer.price := by
  obtain ⟨other, stays, rest⟩ := exists_mix_of_height leads (leads_realClockLayer _)
    (recorded_low_height_dearer leads real low) above
    (by rw [sum_lift_clock scores_realClockLayer]; linarith)
  exact ⟨other, stays real isReal_realClockLayer, rest⟩

/-- **A layer of any height up to the clock's, with its price**: the clock with real weights less a
part of its scores at the hidden pairs, which may be any 500. The price is that of the clock,
`96 √194`, and `(9409 · 97 / 96) √(96 / 97)` more for each unit that the height lacks. That no layer
of the height costs less is not said. The bounds of `recorded_height_le` lie well below: at the
height `1 / 2` this is more than four clocks, and they give less than two. -/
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

/-! The witnesses: from a layer with half a clock to one with three quarters. -/

example : ∃ layer other : Layer (ZMod 97), other.Leads (recordedSeen 4) ∧
    ∑ pair, layer.lift pair = 9409 * (1 / 2) ∧ ∑ pair, other.lift pair = 9409 * (3 / 4) ∧
      other.price < layer.price := by
  obtain ⟨layer, -, leads, sum, -⟩ := exists_height_price (height := 1 / 2) (recorded_card 4)
    (by norm_num)
  obtain ⟨other, rest⟩ := recorded_height_falls (height := 3 / 4) leads (by rw [sum]; norm_num)
    (by norm_num)
  exact ⟨layer, other, rest.1, sum, rest.2⟩

example : ∃ layer other : Layer (ZMod 97), other.IsReal ∧ other.Leads (recordedSeen 4) ∧
    ∑ pair, layer.lift pair = 9409 * (1 / 2) ∧ ∑ pair, other.lift pair = 9409 * (3 / 4) ∧
      other.price < layer.price := by
  obtain ⟨layer, real, leads, sum, -⟩ := exists_height_price (height := 1 / 2) (recorded_card 4)
    (by norm_num)
  obtain ⟨other, other_real, rest⟩ := recorded_height_falls_real (height := 3 / 4) leads real
    (by rw [sum]; norm_num) (by rw [sum]; norm_num) (by norm_num)
  exact ⟨layer, other, other_real, rest.1, sum, rest.2⟩

end Transformer.TwoBases.TablePrice
