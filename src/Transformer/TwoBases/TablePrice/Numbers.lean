module

public import Transformer.TwoBases.TablePrice.DecayTurn

/-!
# The numbers for `(a / b + c) mod 97`

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. The pairs `(x, c)`,
`x = a / b`, are the 9,409 pairs of remainders modulo 97, and in the runs of the page 500 of them
are hidden, so 8,909 are seen. The layers are those of product units.

* `price_turns`: up to 950 seen pairs a table is cheaper than every clock, from 951 on a clock is
  cheaper than every table. `real_price_turns`: with real weights the numbers are 1,344 and 1,345.
* `decay_turns`: in the plain weight decay a table is the cheaper one up to 96 pairs, and some clock
  from 443 on, with real weights from 886 on. Between these numbers the order is open.
* `recorded_pairs`: on 8,909 seen pairs every table costs more than 9 times the clock, every layer
  whose units read at most 86 values of `x` or of `c` costs more than the clock, and no layer at all
  costs less than `8909 / 9409` of it.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

local instance fact97TablePrice : Fact (Nat.Prime 97) := ⟨by decide⟩

variable {seen : Finset (ZMod 97 × ZMod 97)}

/-- **Where the order turns.** For layers of product units that lead by `1` at the seen pairs, a
table of at most 950 pairs costs less than every clock, and a clock costs less than every table of
951 pairs or more. The price of a layer is the sum over its units of the product of their three
sizes, the weights may be complex, and a table has units that read one pair each. Nothing is said
about layers between the two, nor about training. -/
theorem price_turns (nonempty : seen.Nonempty) :
    (#seen ≤ 950 → ∀ clock : Layer (ZMod 97), clock.Leads seen → clock.IsClock →
      (tableLayer seen).price < clock.price) ∧
    (951 ≤ #seen → ∀ table : Layer (ZMod 97), table.Leads seen → table.IsTable →
      (clockLayer (univ : Finset (ZMod 97))).price < table.price) := by
  have nontrivial : 1 < Fintype.card (ZMod 97) := by rw [ZMod.card]; norm_num
  constructor
  · intro few clock leads is_clock
    rw [price_tableLayer]
    refine lt_of_lt_of_le ?_ ((isLeast_clock nonempty).2 ⟨clock, ⟨leads, is_clock⟩, rfl⟩)
    have h := (table_price_lt_iff nontrivial #seen 1).mpr (by rw [ZMod.card]; nlinarith)
    simpa using h
  · intro many table leads is_table
    rw [price_clockLayer, card_univ]
    refine lt_of_lt_of_le ?_ ((isLeast_table seen).2 ⟨table, ⟨leads, is_table⟩, rfl⟩)
    have h := (clock_price_lt_iff nontrivial #seen 1).mpr (by rw [ZMod.card]; nlinarith)
    simpa using h

lemma odd_card : Odd (Fintype.card (ZMod 97)) := by rw [ZMod.card]; decide

/-- **Where the order turns with real weights**: at 1,344 pairs in place of 950, for a clock costs
`√2` times as much and a table no more. -/
theorem real_price_turns (nonempty : seen.Nonempty) :
    (#seen ≤ 1344 → ∀ clock : Layer (ZMod 97), clock.Leads seen → clock.IsClock → clock.IsReal →
      (tableLayer seen).price < clock.price) ∧
    (1345 ≤ #seen → ∀ table : Layer (ZMod 97), table.Leads seen → table.IsTable →
      (realClockLayer (ZMod 97)).price < table.price) := by
  have nontrivial : 1 < Fintype.card (ZMod 97) := by rw [ZMod.card]; norm_num
  constructor
  · intro few clock leads is_clock real
    rw [price_tableLayer]
    exact lt_of_lt_of_le ((table_price_lt_iff nontrivial #seen 2).mpr
      (by rw [ZMod.card]; nlinarith))
      ((isLeast_real_clock odd_card nonempty).2 ⟨clock, ⟨leads, is_clock, real⟩, rfl⟩)
  · intro many table leads is_table
    rw [price_realClockLayer odd_card]
    exact lt_of_lt_of_le ((clock_price_lt_iff nontrivial #seen 2).mpr
      (by rw [ZMod.card]; nlinarith)) ((isLeast_table seen).2 ⟨table, ⟨leads, is_table⟩, rfl⟩)

/-- **The order in the plain weight decay**: up to 96 pairs some table needs less than every clock,
from 443 on some clock needs less than every table, and from 886 on some clock with real weights.
What happens between is not settled here, as the least weight decay of a clock is not known. -/
theorem decay_turns (nonempty : seen.Nonempty) :
    (#seen ≤ 96 → ∃ table : Layer (ZMod 97), table.Leads seen ∧ table.IsTable ∧
      ∀ clock : Layer (ZMod 97), clock.Leads seen → clock.IsClock → table.decay < clock.decay) ∧
    (443 ≤ #seen → ∃ clock : Layer (ZMod 97), clock.Leads univ ∧ clock.IsClock ∧
      ∀ table : Layer (ZMod 97), table.Leads seen → table.IsTable → clock.decay < table.decay) ∧
    (886 ≤ #seen → ∃ clock : Layer (ZMod 97), clock.Leads univ ∧ clock.IsClock ∧ clock.IsReal ∧
      ∀ table : Layer (ZMod 97), table.Leads seen → table.IsTable → clock.decay < table.decay) := by
  have card : (Fintype.card (ZMod 97) : ℝ) = 97 := by rw [ZMod.card]; norm_num
  have table_cube : ((1 - 1 / 97 : ℝ) ^ (1 / 3 : ℝ) * #seen) ^ 3 = 96 / 97 * (#seen : ℝ) ^ 3 := by
    rw [mul_pow, rpow_third_cube (by norm_num)]
    norm_num
  have clock_cube : (96 * (97 : ℝ) ^ (1 / 3 : ℝ)) ^ 3 = 96 ^ 3 * 97 := by
    rw [mul_pow, rpow_third_cube (by norm_num)]
  have table_ge : ∀ table : Layer (ZMod 97), table.Leads seen → table.IsTable →
      3 * ((1 - 1 / 97 : ℝ) ^ (1 / 3 : ℝ) * #seen) ≤ table.decay := fun table leads is_table => by
    simpa only [card] using (isLeast_decay_table seen).2 ⟨table, ⟨leads, is_table⟩, rfl⟩
  refine ⟨fun few => ?_, fun many => ?_, fun many => ?_⟩
  · obtain ⟨table, ⟨leads, is_table⟩, decay⟩ := (isLeast_decay_table seen).1
    refine ⟨table, leads, is_table, fun clock leads is_clock => ?_⟩
    refine lt_of_lt_of_le ?_ (le_decay_of_isClock nonempty leads is_clock)
    have few_cube : (#seen : ℝ) ^ 3 ≤ 96 ^ 3 := by gcongr; exact_mod_cast few
    rw [decay, card]
    refine mul_lt_mul_of_pos_left (lt_of_pow_lt_pow_left₀ 3 (by positivity) ?_) (by norm_num)
    rw [table_cube, show (97 - 1 : ℝ) = 96 by norm_num, rpow_two_thirds_cube (by positivity),
      mul_pow, Real.sq_sqrt (by norm_num)]
    linarith
  · obtain ⟨clock, leads, is_clock, decay⟩ := exists_clock_decay_eq (ZMod 97)
    refine ⟨clock, leads, is_clock, fun table leads is_table =>
      lt_of_lt_of_le ?_ (table_ge table leads is_table)⟩
    have many_cube : (443 : ℝ) ^ 3 ≤ (#seen : ℝ) ^ 3 := by gcongr; exact_mod_cast many
    rw [decay, card, show (97 - 1 : ℝ) = 96 by norm_num]
    refine mul_lt_mul_of_pos_left (lt_of_pow_lt_pow_left₀ 3 (by positivity) ?_) (by norm_num)
    rw [table_cube, clock_cube]
    linarith
  · obtain ⟨clock, leads, is_clock, real, decay⟩ := exists_real_clock_decay_eq odd_card
    refine ⟨clock, leads, is_clock, real, fun table leads is_table =>
      lt_of_lt_of_le ?_ (table_ge table leads is_table)⟩
    have many_cube : (886 : ℝ) ^ 3 ≤ (#seen : ℝ) ^ 3 := by gcongr; exact_mod_cast many
    rw [decay, card, show 6 * ((97 - 1) * (97 : ℝ) ^ (1 / 3 : ℝ)) =
      3 * (2 * (96 * (97 : ℝ) ^ (1 / 3 : ℝ))) by ring]
    refine mul_lt_mul_of_pos_left (lt_of_pow_lt_pow_left₀ 3 (by positivity) ?_) (by norm_num)
    rw [table_cube, mul_pow, clock_cube]
    linarith

/-- **The recorded split, with 8,909 of the 9,409 pairs seen.** A table costs more than 9 times the
clock. A layer whose units read at most 86 of the 97 values of `x`, or of `c`, costs more than the
clock. And no layer that leads by `1` at the seen pairs costs less than `8909 / 9409` of the clock,
whatever it is. The prices are those of `price_turns`, with complex weights allowed. -/
theorem recorded_pairs (count : #seen = 8909) {layer : Layer (ZMod 97)} (leads : layer.Leads seen) :
    (layer.IsTable → 9 * (clockLayer (univ : Finset (ZMod 97))).price < layer.price) ∧
    (layer.ReadsAtMost 86 → (clockLayer (univ : Finset (ZMod 97))).price < layer.price) ∧
    8909 / 9409 * (clockLayer (univ : Finset (ZMod 97))).price ≤ layer.price := by
  have card : (Fintype.card (ZMod 97) : ℝ) = 97 := by rw [ZMod.card]; norm_num
  have root : √(97 : ℝ) * √97 = 97 := Real.mul_self_sqrt (by norm_num)
  have root_pos : 0 < √(97 : ℝ) := Real.sqrt_pos.mpr (by norm_num)
  rw [price_clockLayer, card_univ]
  refine ⟨fun table => ?_, fun reads => ?_, ?_⟩
  · refine lt_of_lt_of_le ?_ (leads.table_price_ge table)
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
  exact ⟨seen, (recorded_pairs card (leads_tableLayer seen)).1 (isTable_tableLayer seen)⟩

end Transformer.TwoBases.TablePrice
