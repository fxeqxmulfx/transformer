module

public import Transformer.TwoBases.TablePrice.DecayNumbers
public import Transformer.TwoBases.TablePrice.SameScores

/-!
# The numbers for the scores of a table, `(a / b + c) mod 97`

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. `Numbers.lean` prices a table
by its units, one for each pair. Here are the same scores, exactly those of `tableLayer seen` and
zero at the hidden pairs, out of the clock and one unit for each hidden pair (`SameScores.lean`).

* `same_scores_lt_onePair`: from 5,180 of the 9,409 pairs on these cost less than any layer whose
  units read one pair each.
* `recorded_same_scores`: on 8,909 seen pairs they cost less than `1.53` clocks, and with real
  weights less than `1.38` clocks with real weights, where units of one pair each cost more than 9.
* `recorded_same_scores_decay`: in the plain weight decay they need, with real weights, less than a
  sixth of what units of one pair each need.

All are bounds from above. `Recorded.lean` has one from below.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {seen : Finset (ZMod 97 × ZMod 97)}

/-- The hidden pairs are the rest of the 9,409. -/
lemma card_hidden (seen : Finset (ZMod 97 × ZMod 97)) : (#seenᶜ : ℝ) = 9409 - #seen := by
  have h := card_add_card_compl seen
  rw [Fintype.card_prod, ZMod.card] at h
  rw [eq_sub_iff_add_eq, add_comm]
  exact_mod_cast h

/-- What a unit of a table costs, and the root of 97, in numbers. -/
lemma table_numbers : 99483 / 100000 < √(1 - 1 / (97 : ℝ)) ∧ √(1 - 1 / (97 : ℝ)) < 1 ∧
    98488 / 10000 < √(97 : ℝ) ∧ √(97 : ℝ) < 98489 / 10000 ∧
    139 / 10 < √(2 * 97 : ℝ) := by
  refine ⟨Real.lt_sqrt_of_sq_lt (by norm_num), ?_, Real.lt_sqrt_of_sq_lt (by norm_num), ?_,
    Real.lt_sqrt_of_sq_lt (by norm_num)⟩
  · exact (Real.sqrt_lt' one_pos).mpr (by norm_num)
  · exact (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)

/-- **From 5,180 seen pairs on the scores of the table are had for less than one unit a pair.** The
layer has exactly the scores of `tableLayer seen`. -/
theorem same_scores_lt_onePair (many : 5180 ≤ #seen) :
    ∃ layer : Layer (ZMod 97), (∀ x c q, layer.scores x c q = (tableLayer seen).scores x c q) ∧
      ∀ table : Layer (ZMod 97), table.Leads seen → table.ReadsOnePair →
        layer.price < table.price := by
  obtain ⟨layer, same, price⟩ := exists_same_scores seen
  refine ⟨layer, same, fun table leads one_pair => lt_of_lt_of_le ?_
    ((isLeast_readsOnePair seen).2 ⟨table, ⟨leads, one_pair⟩, rfl⟩)⟩
  obtain ⟨unit_gt, -, -, root_lt, -⟩ := table_numbers
  have cast : (5180 : ℝ) ≤ #seen := by exact_mod_cast many
  rw [price, card_hidden, cast_card_97]
  nlinarith

/-- **The recorded split, 8,909 pairs seen: the scores of the table for less than `1.53` clocks**,
and with real weights for less than `1.38` clocks with real weights. The layers have exactly the
scores of `tableLayer seen`, zero at the 500 hidden pairs. -/
theorem recorded_same_scores (count : #seen = 8909) :
    (∃ layer : Layer (ZMod 97), (∀ x c q, layer.scores x c q = (tableLayer seen).scores x c q) ∧
      layer.price < 153 / 100 * (clockLayer (univ : Finset (ZMod 97))).price) ∧
    ∃ layer : Layer (ZMod 97), layer.IsReal ∧
      (∀ x c q, layer.scores x c q = (tableLayer seen).scores x c q) ∧
      layer.price < 138 / 100 * (realClockLayer (ZMod 97)).price := by
  obtain ⟨-, unit_lt, root_gt, -, real_gt⟩ := table_numbers
  constructor
  · obtain ⟨layer, same, price⟩ := exists_same_scores seen
    refine ⟨layer, same, ?_⟩
    rw [price, price_clockLayer, card_univ, card_hidden, count, cast_card_97]
    push_cast
    linarith
  · obtain ⟨layer, real, same, price⟩ := exists_same_scores_real odd_card seen
    refine ⟨layer, real, same, ?_⟩
    rw [price, price_realClockLayer odd_card, card_hidden, count, cast_card_97]
    push_cast
    linarith

/-- **The recorded split in the plain weight decay**: real weights make the scores of the table with
less than a sixth of the sum of squares that units of one pair each need, real or complex. -/
theorem recorded_same_scores_decay (count : #seen = 8909) :
    ∃ layer : Layer (ZMod 97), layer.IsReal ∧
      (∀ x c q, layer.scores x c q = (tableLayer seen).scores x c q) ∧
      ∀ table : Layer (ZMod 97), table.Leads seen → table.ReadsOnePair →
        6 * layer.decay < table.decay := by
  obtain ⟨layer, real, same, decay⟩ := exists_same_scores_decay odd_card seen
  refine ⟨layer, real, same, fun table leads one_pair => lt_of_lt_of_le ?_
    ((isLeast_decay_readsOnePair seen).2 ⟨table, ⟨leads, one_pair⟩, rfl⟩)⟩
  have wave : (97 : ℝ) ^ (1 / 3 : ℝ) < 46 / 10 := by
    refine lt_of_pow_lt_pow_left₀ 3 (by norm_num) ?_
    rw [rpow_third_cube (by norm_num)]
    norm_num
  have unit : (996 / 1000 : ℝ) < (1 - 1 / 97 : ℝ) ^ (1 / 3 : ℝ) := by
    refine lt_of_pow_lt_pow_left₀ 3 (Real.rpow_nonneg (by norm_num) _) ?_
    rw [rpow_third_cube (by norm_num)]
    norm_num
  rw [decay, card_hidden, count, cast_card_97]
  push_cast
  linarith

/-! The witnesses: any 8,909 pairs. -/

example : ∃ (seen : Finset (ZMod 97 × ZMod 97)) (layer : Layer (ZMod 97)), layer.Leads seen ∧
    ¬ layer.ReadsOnePair ∧ layer.price < (tableLayer seen).price := by
  obtain ⟨seen, card⟩ := exists_seen (count := 5180) (by norm_num)
  obtain ⟨layer, same, less⟩ := same_scores_lt_onePair card.ge
  have leads := (leads_tableLayer seen).of_scores_eq same
  exact ⟨seen, layer, leads, fun one_pair => (less layer leads one_pair).false,
    less _ (leads_tableLayer seen) (readsOnePair_tableLayer seen)⟩

example : ∃ seen : Finset (ZMod 97 × ZMod 97), ∃ layer : Layer (ZMod 97), layer.IsReal ∧
    layer.Leads seen ∧ 6 * layer.decay < (tableLayer seen).decay := by
  obtain ⟨seen, card⟩ := exists_seen (count := 8909) (by norm_num)
  obtain ⟨layer, real, same, less⟩ := recorded_same_scores_decay card
  exact ⟨seen, layer, real, (leads_tableLayer seen).of_scores_eq same,
    less _ (leads_tableLayer seen) (readsOnePair_tableLayer seen)⟩

example : ∃ seen : Finset (ZMod 97 × ZMod 97), ∃ layer : Layer (ZMod 97), layer.Leads seen ∧
    layer.price < 153 / 100 * (clockLayer (univ : Finset (ZMod 97))).price := by
  obtain ⟨seen, card⟩ := exists_seen (count := 8909) (by norm_num)
  obtain ⟨⟨layer, same, less⟩, -⟩ := recorded_same_scores card
  exact ⟨seen, layer, (leads_tableLayer seen).of_scores_eq same, less⟩

end Transformer.TwoBases.TablePrice
