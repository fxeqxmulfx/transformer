module

public import Transformer.TwoBases.TablePrice.RealClock

/-!
# The numbers for `(a / b + c) mod 97`: one unit a pair, against the clock

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. The pairs `(x, c)`,
`x = a / b`, are the 9,409 pairs of remainders modulo 97, and in the runs of the page 500 of them
are hidden, so 8,909 are seen. The layers are those of product units and the size is the sum over
the units of the products of their three sizes. That is not the weight decay, whose numbers are in
`DecayNumbers.lean`.

A *one-pair table* here is a layer whose units each read one pair (`Layer.ReadsOnePair`). Its scores
can be much cheaper out of other units (`SameScoresNumbers.lean`), so these are not the numbers at
which knowing the seen pairs only becomes the dearer solution.

* `price_turns`: up to 950 seen pairs a one-pair table is cheaper than every clock, from 951 on a
  clock is cheaper than every one-pair table. `real_price_turns`: with real weights the numbers are
  1,344 and 1,345.
* `summands_turn`: with every `x` and few values of `c` a one-pair table is cheaper than a clock up
  to 9 values, but never cheaper than the clock cut to the seen values, which has the same scores.
* `recorded_pairs`: on 8,909 seen pairs every one-pair table costs more than 9 times the clock,
  every layer whose units read at most 86 values of `x` or of `c` costs more than the clock, and no
  layer at all costs less than `8909 / 9409` of it.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

local instance fact97TablePrice : Fact (Nat.Prime 97) := ⟨by decide⟩

variable {seen : Finset (ZMod 97 × ZMod 97)}

/-- **Where the order of one unit a pair and the clock turns.** Among layers of product units that
lead by `1` at the seen pairs, one unit for each of at most 950 pairs costs less than every clock,
and a clock costs less than every layer whose units read one pair each, of 951 pairs or more. The
price of a layer is the sum over its units of the product of their three sizes, and the weights may
be complex.

`table` in the statement means the units and not the scores: from 5,180 pairs on other units have
the very scores of the one-pair table for less (`same_scores_lt_onePair`). Nothing is said about
other layers, nor about training. -/
theorem price_turns (nonempty : seen.Nonempty) :
    (#seen ≤ 950 → ∀ clock : Layer (ZMod 97), clock.Leads seen → clock.IsClock →
      (tableLayer seen).price < clock.price) ∧
    (951 ≤ #seen → ∀ table : Layer (ZMod 97), table.Leads seen → table.ReadsOnePair →
      (clockLayer (univ : Finset (ZMod 97))).price < table.price) := by
  have nontrivial : 1 < Fintype.card (ZMod 97) := by rw [ZMod.card]; norm_num
  constructor
  · intro few clock leads is_clock
    rw [price_tableLayer]
    refine lt_of_lt_of_le ?_ ((isLeast_clock nonempty).2 ⟨clock, ⟨leads, is_clock⟩, rfl⟩)
    have h := (onePair_price_lt_iff nontrivial #seen 1).mpr (by rw [ZMod.card]; nlinarith)
    simpa using h
  · intro many table leads one_pair
    rw [price_clockLayer, card_univ]
    refine lt_of_lt_of_le ?_ ((isLeast_readsOnePair seen).2 ⟨table, ⟨leads, one_pair⟩, rfl⟩)
    have h := (clock_price_lt_iff nontrivial #seen 1).mpr (by rw [ZMod.card]; nlinarith)
    simpa using h

lemma odd_card : Odd (Fintype.card (ZMod 97)) := by rw [ZMod.card]; decide

/-- **Where this order turns with real weights**: at 1,344 pairs in place of 950, for a clock costs
`√2` times as much and one unit a pair no more. The clock of the second clause has real weights, and
beats even units with complex ones. As in `price_turns` the tables are those of units that read one
pair each. -/
theorem real_price_turns (nonempty : seen.Nonempty) :
    (#seen ≤ 1344 → ∀ clock : Layer (ZMod 97), clock.Leads seen → clock.IsClock → clock.IsReal →
      (tableLayer seen).price < clock.price) ∧
    (1345 ≤ #seen → ∀ table : Layer (ZMod 97), table.Leads seen → table.ReadsOnePair →
      (realClockLayer (ZMod 97)).price < table.price) := by
  have nontrivial : 1 < Fintype.card (ZMod 97) := by rw [ZMod.card]; norm_num
  constructor
  · intro few clock leads is_clock real
    rw [price_tableLayer]
    exact lt_of_lt_of_le ((onePair_price_lt_iff nontrivial #seen 2).mpr
      (by rw [ZMod.card]; nlinarith))
      ((isLeast_real_clock odd_card nonempty).2 ⟨clock, ⟨leads, is_clock, real⟩, rfl⟩)
  · intro many table leads one_pair
    rw [price_realClockLayer odd_card]
    exact lt_of_lt_of_le ((clock_price_lt_iff nontrivial #seen 2).mpr
      (by rw [ZMod.card]; nlinarith))
      ((isLeast_readsOnePair seen).2 ⟨table, ⟨leads, one_pair⟩, rfl⟩)

/-- **A split with 8,909 of the 9,409 pairs seen**, whichever they are. A layer whose units each
read one pair costs more than 9 times the clock. A layer whose units read at most 86 of the 97
values of `x`, or of `c`, costs more than the clock. And no layer that leads by `1` at the seen
pairs costs less than `8909 / 9409` of the clock, whatever it is. The prices are those of
`price_turns`, with complex weights allowed.

The 9 clocks are for units of one pair. The scores of such a table, zero at the hidden pairs, cost
less than `1.53` clocks (`recorded_same_scores`), and on the ten splits of the experiment more than
`1.036` (`recorded_silent_price`). -/
theorem recorded_pairs (count : #seen = 8909) {layer : Layer (ZMod 97)} (leads : layer.Leads seen) :
    (layer.ReadsOnePair → 9 * (clockLayer (univ : Finset (ZMod 97))).price < layer.price) ∧
    (layer.ReadsAtMost 86 → (clockLayer (univ : Finset (ZMod 97))).price < layer.price) ∧
    8909 / 9409 * (clockLayer (univ : Finset (ZMod 97))).price ≤ layer.price := by
  have card : (Fintype.card (ZMod 97) : ℝ) = 97 := by rw [ZMod.card]; norm_num
  have root : √(97 : ℝ) * √97 = 97 := Real.mul_self_sqrt (by norm_num)
  have root_pos : 0 < √(97 : ℝ) := Real.sqrt_pos.mpr (by norm_num)
  rw [price_clockLayer, card_univ]
  refine ⟨fun table => ?_, fun reads => ?_, ?_⟩
  · refine lt_of_lt_of_le ?_ (leads.onePair_price_ge table)
    rw [count, card]
    refine lt_of_pow_lt_pow_left₀ 2 (by positivity) ?_
    rw [mul_pow, mul_pow, mul_pow, Real.sq_sqrt (by norm_num), Real.sq_sqrt (by norm_num)]
    norm_num
  · exact clock_price_lt_of_reads leads reads (by rw [ZMod.card]; norm_num)
      (by rw [count, ZMod.card]; norm_num)
  · have h := leads.card_le_of_reads layer.readsAtMost_card
    rw [count, card] at h
    push_cast at h
    refine le_of_mul_le_mul_left (le_trans (le_of_eq ?_) h) root_pos
    rw [card]
    linear_combination (8909 / 9409 * 96 : ℝ) * root

/-- **Every `x` seen, and few values of `c`.** One unit a pair is cheaper than a clock up to 9
values of `c`, and dearer from 10 on. The clock cut to the seen values is cheaper than every layer
whose units read one pair each, for any number of values.

The third clause compares two ways to build one function: the cut clock has the scores of the table
of the seen pairs and is silent at the other `c` (`scores_clockLayer_eq`). It costs `96 √b` for `b`
values, less than the whole clock for every `b < 97` (`isLeast_of_summands`). Every pair with a seen
value of `c` is seen here, so nothing is said of pairs hidden among the values in use, which is what
the switch of the experiment is about. -/
theorem summands_turn {summands : Finset (ZMod 97)} (nonempty : summands.Nonempty) :
    (#summands ≤ 9 → ∀ clock : Layer (ZMod 97), clock.Leads (univ ×ˢ summands) → clock.IsClock →
      (tableLayer (univ ×ˢ summands)).price < clock.price) ∧
    (10 ≤ #summands → ∀ table : Layer (ZMod 97), table.Leads (univ ×ˢ summands) →
      table.ReadsOnePair → (clockLayer (univ : Finset (ZMod 97))).price < table.price) ∧
    ∀ table : Layer (ZMod 97), table.Leads (univ ×ˢ summands) → table.ReadsOnePair →
      (clockLayer summands).price < table.price := by
  have pairs : #((univ : Finset (ZMod 97)) ×ˢ summands) = 97 * #summands := by
    rw [card_product, card_univ, ZMod.card]
  have turns := price_turns (univ_nonempty.product nonempty)
  refine ⟨fun few => turns.1 (by omega), fun many => turns.2 (by omega),
    fun table leads one_pair => ?_⟩
  have one : (1 : ℝ) ≤ #summands := by exact_mod_cast nonempty.card_pos
  refine lt_of_lt_of_le ?_ ((isLeast_readsOnePair _).2 ⟨table, ⟨leads, one_pair⟩, rfl⟩)
  rw [price_clockLayer, pairs, ZMod.card]
  refine lt_of_pow_lt_pow_left₀ 2 (by positivity) ?_
  rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by norm_num)]
  push_cast
  nlinarith

/-! The witnesses: tables and clocks of the pairs with small `c`, of any number up to `9409`. -/

/-- Some set of pairs has any number of them up to `9409`. -/
lemma exists_seen {count : ℕ} (le : count ≤ 9409) :
    ∃ seen : Finset (ZMod 97 × ZMod 97), #seen = count := by
  obtain ⟨seen, -, card⟩ := exists_subset_card_eq (s := (univ : Finset (ZMod 97 × ZMod 97)))
    (n := count) (by rw [card_univ, Fintype.card_prod, ZMod.card]; exact le)
  exact ⟨seen, card⟩

example : ∃ seen : Finset (ZMod 97 × ZMod 97), (tableLayer seen).price <
    (clockLayer (univ : Finset (ZMod 97))).price := by
  obtain ⟨seen, card⟩ := exists_seen (count := 950) (by norm_num)
  exact ⟨seen, (price_turns (card_pos.mp (by omega))).1 card.le _
    (fun pair _ => leads_clockLayer univ pair (by simp)) isClock_clockLayer⟩

example : ∃ seen : Finset (ZMod 97 × ZMod 97),
    9 * (clockLayer (univ : Finset (ZMod 97))).price < (tableLayer seen).price := by
  obtain ⟨seen, card⟩ := exists_seen (count := 8909) (by norm_num)
  exact ⟨seen, (recorded_pairs card (leads_tableLayer seen)).1 (readsOnePair_tableLayer seen)⟩

example : ∃ seen : Finset (ZMod 97 × ZMod 97),
    (tableLayer seen).price < (realClockLayer (ZMod 97)).price := by
  obtain ⟨seen, card⟩ := exists_seen (count := 1344) (by norm_num)
  exact ⟨seen, (real_price_turns (card_pos.mp (by omega))).1 card.le _ (leads_realClockLayer seen)
    isClock_realClockLayer isReal_realClockLayer⟩

example : ∃ seen : Finset (ZMod 97 × ZMod 97),
    (realClockLayer (ZMod 97)).price < (tableLayer seen).price := by
  obtain ⟨seen, card⟩ := exists_seen (count := 1345) (by norm_num)
  exact ⟨seen, (real_price_turns (card_pos.mp (by omega))).2 card.ge _ (leads_tableLayer seen)
    (readsOnePair_tableLayer seen)⟩

example := (summands_turn (singleton_nonempty (0 : ZMod 97))).2.2 _ (leads_tableLayer _)
  (readsOnePair_tableLayer _)

example := (isLeast_real_of_all_seen (G := ZMod 97) odd_card).2
  ⟨_, ⟨leads_realClockLayer univ, isReal_realClockLayer⟩, rfl⟩

example := isLeast_real_clock (G := ZMod 97) odd_card (singleton_nonempty (0, 0))

end Transformer.TwoBases.TablePrice
