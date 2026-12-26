module

public import Transformer.TwoBases.TablePrice.PairWeightsWinners
public import Transformer.TwoBases.TablePrice.RealLeast
public import Transformer.TwoBases.TablePrice.WrongWinner

/-!
# The price of a wrong winner at each of 500 hidden pairs

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E, with 500 of the 9,409 pairs
hidden. The numbers of `WrongWinner.lean`, for product units with real weights and the product of
the three sizes.

* `wrong_winner_price`: a wrong candidate `lead` above the answer at each hidden pair, for less than
  `1 + 0.17 (1 + lead)` clocks. With `lead = 0`, a tie, that is `1.17`, and with `lead = 1` it is
  `1.34`.
* `strict_wrong_winner_price`: a wrong candidate that wins at each hidden pair, by little, for less
  than `1.17` clocks as well.
* `recorded_wrong_winner`: on a recorded split some such layer costs less than `1.17` clocks and
  each more than `0.994`. The second number is the bound for leading at the seen pairs and uses no
  wrong winner. Whether one of them costs a clock or less is open. With complex weights, against the
  complex clock, none does (`RecordedLeast.lean`).

`RecordedReal.lean` puts a layer above the clock that does not lift the hidden answers on the mean.
The layers here lift them, so it says nothing of them. Nor can other weights on the pairs alone put
all layers with a wrong winner at every hidden pair above the clock: whatever the weights are, for
some such layer they prove less than one clock (`pair_weights_miss_wrong_winners`). A bound above
one clock has to use the wrong candidates.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

/-- What the wrong winners cost, against the clock with real weights. -/
lemma raise_numbers :
    √(97 * 500 : ℝ) + 5 < 16915 / 100000 * (realClockLayer (ZMod 97)).price := by
  obtain ⟨-, double, -, -⟩ := sunk_numbers
  have root : √(97 * 500 : ℝ) < 22023 / 100 := (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)
  rw [price_realClockLayer odd_card, cast_card_97]
  linarith

/-- **A wrong candidate `lead` above the answer at each hidden pair.** Any 500 of the 9,409 pairs
are hidden, and the layer has real weights and leads by `1` at the seen pairs. With `lead = 0` the
answer and the wrong candidate tie, for less than `1.17` clocks with real weights. With `lead = 1`
it costs less than `1.34`. That it costs more than one clock is not said. -/
theorem wrong_winner_price {seen : Finset (ZMod 97 × ZMod 97)} (count : #seen = 8909) {lead : ℝ}
    (nonneg : 0 ≤ lead) : ∃ layer : Layer (ZMod 97), layer.IsReal ∧ layer.Leads seen ∧
      (∀ pair ∉ seen, ∃ wrong ≠ pair.1 + pair.2,
        (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re + lead =
          (layer.scores pair.1 pair.2 wrong).re) ∧
      layer.price < (1 + 16915 / 100000 * (1 + lead)) * (realClockLayer (ZMod 97)).price := by
  have : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩
  have hidden : #seenᶜ = 500 := by
    rw [card_compl, count, Fintype.card_prod, ZMod.card]
  obtain ⟨layer, real, leads, wrong, -, price⟩ := exists_wrong_winner seen (most := 5)
    (by rw [hidden, ZMod.card]; norm_num) nonneg
  have scaled := mul_lt_mul_of_pos_left raise_numbers (show 0 < 1 + lead by linarith)
  rw [hidden, cast_card_97] at price
  exact ⟨layer, real, leads, wrong, price.trans_lt ((add_lt_add_right scaled _).trans_eq (by ring))⟩

/-- **A wrong candidate that wins at each hidden pair, for less than `1.17` clocks** with real
weights. Any 500 of the 9,409 pairs are hidden, and the layer leads by `1` at the seen pairs. The
wrong candidate wins by `1 / 200`, which is little against that lead. -/
theorem strict_wrong_winner_price {seen : Finset (ZMod 97 × ZMod 97)} (count : #seen = 8909) :
    ∃ layer : Layer (ZMod 97), layer.IsReal ∧ layer.Leads seen ∧
      (∀ pair ∉ seen, ∃ wrong, (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re <
        (layer.scores pair.1 pair.2 wrong).re) ∧
      layer.price < 117 / 100 * (realClockLayer (ZMod 97)).price := by
  obtain ⟨layer, real, leads, wrong, price⟩ :=
    wrong_winner_price count (lead := 1 / 200) (by norm_num)
  refine ⟨layer, real, leads, fun pair outside => ?_, price.trans_le
    (mul_le_mul_of_nonneg_right (by norm_num) (Layer.price_nonneg _))⟩
  obtain ⟨candidate, -, value⟩ := wrong pair outside
  exact ⟨candidate, by linarith⟩

/-- **What is known on a recorded split of the price of being wrong at each hidden pair**, with real
weights and a lead of `1` at the seen pairs: every such layer costs more than `0.994` clocks, and
some such layer less than `1.17`. The first half asks nothing of the hidden pairs. Whether being
wrong there costs more than a clock is open. -/
theorem recorded_wrong_winner (seed : Fin 10) :
    (∀ layer : Layer (ZMod 97), layer.IsReal → layer.Leads (recordedSeen seed) →
      994 / 1000 * (realClockLayer (ZMod 97)).price < layer.price) ∧
    ∃ layer : Layer (ZMod 97), layer.IsReal ∧ layer.Leads (recordedSeen seed) ∧
      (∀ pair ∉ recordedSeen seed, ∃ wrong,
        (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re <
          (layer.scores pair.1 pair.2 wrong).re) ∧
      layer.price < 117 / 100 * (realClockLayer (ZMod 97)).price :=
  ⟨fun _ real leads => recorded_real_least leads real,
    strict_wrong_winner_price (recorded_card seed)⟩

/-! The witnesses: the split of seed 4. -/

example := wrong_winner_price (recorded_card 4) zero_le_one

example := strict_wrong_winner_price (recorded_card 4)

end Transformer.TwoBases.TablePrice
