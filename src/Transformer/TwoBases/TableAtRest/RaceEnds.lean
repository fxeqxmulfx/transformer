module

public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Transformer.TwoBases.TableAtRest.Race

/-!
# The start of the race decides its end

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3, on the model of
`Race.lean`: a clock and a table, two blocks of units of three factors.

* `leadShare`: the part of the lead at a seen pair that the clock gives. `leastShare`: the value
  `tableGain² / (clockGain² + tableGain²)`.
* `IsRace.table_tendsto_zero`, `IsRace.clock_tendsto_zero`: with any decay the table dies if the
  share starts above that value, and the clock dies if it starts below. The loss does not matter.
* `IsRace.ahead_iff`: the share never crosses that value.
* `IsRace.hasDerivAt_log_ratio`: how fast. While the loss falls with the lead, as the cross-entropy
  does at every lead, the share moves away from that value (`RaceFlow.lean`). Where the loss rises
  with the lead, as a squared error does past the label, it moves back towards it.

With two factors a unit in place of three there is no such value: the block of the larger gain wins
from every start (`IsTakeover.table_tendsto_zero`).
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Set Filter Topology

/-- The part of the lead at a seen pair that the clock gives. -/
noncomputable def leadShare (clockGain tableGain clock table : ℝ) : ℝ :=
  clockGain * clock ^ 3 / (clockGain * clock ^ 3 + tableGain * table ^ 3)

/-- The share of the lead that a clock must have to win. -/
noncomputable def leastShare (clockGain tableGain : ℝ) : ℝ :=
  tableGain ^ 2 / (clockGain ^ 2 + tableGain ^ 2)

/-- **The share is above the least share exactly when `gain * length` is larger for the clock.** -/
theorem leastShare_lt_iff {clockGain tableGain clock table : ℝ} (clock_gain : 0 < clockGain)
    (table_gain : 0 < tableGain) (clock_length : 0 < clock) (table_length : 0 < table) :
    leastShare clockGain tableGain < leadShare clockGain tableGain clock table ↔
      tableGain * table < clockGain * clock := by
  rw [leastShare, leadShare, div_lt_div_iff₀ (by positivity) (by positivity),
    ← pow_lt_pow_iff_left₀ (a := tableGain * table) (n := 3) (by positivity)
      (by positivity) three_ne_zero]
  constructor <;> intro h <;> nlinarith

/-- The other side: the share is below the least share exactly when the clock is behind. -/
lemma leadShare_lt_iff {clockGain tableGain clock table : ℝ} (clock_gain : 0 < clockGain)
    (table_gain : 0 < tableGain) (clock_length : 0 < clock) (table_length : 0 < table) :
    leadShare clockGain tableGain clock table < leastShare clockGain tableGain ↔
      clockGain * clock < tableGain * table := by
  rw [leastShare, leadShare, div_lt_div_iff₀ (by positivity) (by positivity),
    ← pow_lt_pow_iff_left₀ (a := clockGain * clock) (n := 3) (by positivity)
      (by positivity) three_ne_zero]
  constructor <;> intro h <;> nlinarith

namespace IsRace

variable {pull : ℝ → ℝ} {clockGain tableGain decay : ℝ} {clock table : ℝ → ℝ}

/-- **Who is ahead stays ahead**, whatever the loss and the decay. So the share is above the least
share at one time exactly when it is at every time. -/
theorem ahead_iff (race : IsRace pull clockGain tableGain decay clock table)
    (continuous : ContinuousOn pull (Ici 0)) (clock_gain : 0 < clockGain)
    (table_gain : 0 < tableGain) (clock_start : 0 < clock 0) (table_start : 0 < table 0) {t : ℝ}
    (after : 0 ≤ t) :
    tableGain * table t < clockGain * clock t ↔ tableGain * table 0 < clockGain * clock 0 := by
  have law := race.gap_law continuous clock_gain table_gain clock_start table_start after
  have clock_now := race.clock_pos continuous clock_start after
  have table_now := race.table_pos continuous table_start after
  have grows := Real.exp_pos (decay * t)
  rw [← one_div_lt_one_div (mul_pos clock_gain clock_now) (mul_pos table_gain table_now),
    ← one_div_lt_one_div (mul_pos clock_gain clock_start) (mul_pos table_gain table_start),
    ← sub_neg, law, ← sub_neg (b := 1 / (tableGain * table 0))]
  constructor
  · intro h
    by_contra! other
    exact absurd h (mul_nonneg other grows.le).not_gt
  · exact fun h => mul_neg_of_neg_of_pos h grows

/-- **How fast the balance of the two leads moves**: the log of the clock's lead over the table's
grows at the rate `9 · pull · (clockGain · clock - tableGain · table)`. The decay falls
out. Where the pull is positive the rate has the sign of the difference, so it is negative below the
least share. Where the loss rises with the lead the pull is negative, and the signs are exchanged. -/
theorem hasDerivAt_log_ratio (race : IsRace pull clockGain tableGain decay clock table)
    (clock_gain : 0 < clockGain) (table_gain : 0 < tableGain) {t : ℝ} (after : 0 ≤ t)
    (clock_now : 0 < clock t) (table_now : 0 < table t) :
    HasDerivAt (fun s => Real.log (clockGain * clock s ^ 3) - Real.log (tableGain * table s ^ 3))
      (9 * pull t * (clockGain * clock t - tableGain * table t)) t := by
  have first := (((race.clock t after).fun_pow 3).const_mul clockGain).log
    (mul_pos clock_gain (pow_pos clock_now 3)).ne'
  have second := (((race.table t after).fun_pow 3).const_mul tableGain).log
    (mul_pos table_gain (pow_pos table_now 3)).ne'
  refine (first.sub second).congr_deriv ?_
  field_simp
  push_cast
  ring

/-- **What is left of a table that is behind**: at most a fixed multiple of `exp (-decay * t)`. -/
theorem table_le (race : IsRace pull clockGain tableGain decay clock table)
    (continuous : ContinuousOn pull (Ici 0)) (clock_gain : 0 < clockGain)
    (table_gain : 0 < tableGain) (table_start : 0 < table 0)
    (ahead : tableGain * table 0 < clockGain * clock 0) {t : ℝ} (after : 0 ≤ t) :
    tableGain * table t ≤ Real.exp (-(decay * t)) /
      (1 / (tableGain * table 0) - 1 / (clockGain * clock 0)) := by
  have table_first := mul_pos table_gain table_start
  have clock_start : 0 < clock 0 := pos_of_mul_pos_right (table_first.trans ahead) clock_gain.le
  have law := race.gap_law continuous clock_gain table_gain clock_start table_start after
  have clock_now := mul_pos clock_gain (race.clock_pos continuous clock_start after)
  have table_now := mul_pos table_gain (race.table_pos continuous table_start after)
  have gap : 0 < 1 / (tableGain * table 0) - 1 / (clockGain * clock 0) :=
    sub_pos.mpr (one_div_lt_one_div_of_lt table_first ahead)
  have grows := Real.exp_pos (decay * t)
  have least : (1 / (tableGain * table 0) - 1 / (clockGain * clock 0)) * Real.exp (decay * t) ≤
      1 / (tableGain * table t) := by
    have rest := one_div_pos.mpr clock_now
    linarith
  rw [Real.exp_neg, ← one_div, div_div, le_div_iff₀ (mul_pos grows gap)]
  rw [le_div_iff₀ table_now] at least
  linarith

/-- **A table that is behind dies**, for every loss and every positive decay. *Behind* means that
the clock's share of the lead starts above `leastShare` (`leastShare_lt_iff`). Whether the clock
then stands is `RaceWinner.lean`. -/
theorem table_tendsto_zero (race : IsRace pull clockGain tableGain decay clock table)
    (continuous : ContinuousOn pull (Ici 0)) (clock_gain : 0 < clockGain)
    (table_gain : 0 < tableGain) (decays : 0 < decay) (table_start : 0 < table 0)
    (ahead : tableGain * table 0 < clockGain * clock 0) : Tendsto table atTop (𝓝 0) := by
  have falls : Tendsto (fun t => Real.exp (-(decay * t)) /
      (1 / (tableGain * table 0) - 1 / (clockGain * clock 0)) / tableGain) atTop (𝓝 0) := by
    simpa using ((Real.tendsto_exp_neg_atTop_nhds_zero.comp
      (tendsto_id.const_mul_atTop decays)).div_const _).div_const tableGain
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds falls ?_ ?_
  · filter_upwards [eventually_ge_atTop 0] with t after
    exact (race.table_pos continuous table_start after).le
  · filter_upwards [eventually_ge_atTop 0] with t after
    rw [le_div_iff₀' table_gain]
    exact race.table_le continuous clock_gain table_gain table_start ahead after

/-- **A clock that is behind dies**, for every loss and every positive decay. So the clock comes to
nothing if its share of the lead starts below `leastShare` (`leadShare_lt_iff`), however long the
training. -/
theorem clock_tendsto_zero (race : IsRace pull clockGain tableGain decay clock table)
    (continuous : ContinuousOn pull (Ici 0)) (clock_gain : 0 < clockGain)
    (table_gain : 0 < tableGain) (decays : 0 < decay) (clock_start : 0 < clock 0)
    (behind : clockGain * clock 0 < tableGain * table 0) : Tendsto clock atTop (𝓝 0) :=
  race.swap.table_tendsto_zero continuous table_gain clock_gain decays clock_start behind

end IsRace

example := isRace_no_pull.table_tendsto_zero continuousOn_const two_pos one_pos one_pos (by simp)
  (by norm_num)

example := isRace_no_pull.swap.clock_tendsto_zero continuousOn_const one_pos two_pos one_pos
  (by simp) (by norm_num)

example := isRace_no_pull.hasDerivAt_log_ratio two_pos one_pos zero_le_one (by positivity)
  (by positivity)

/-- A clock of twice the gain wins from a fifth of the lead on. -/
example : leastShare 2 1 = 1 / 5 := by norm_num [leastShare]

example : leastShare 2 1 < leadShare 2 1 3 4 :=
  (leastShare_lt_iff two_pos one_pos three_pos four_pos).mpr (by norm_num)

example : leadShare 2 1 1 3 < leastShare 2 1 :=
  (leadShare_lt_iff two_pos one_pos one_pos three_pos).mpr (by norm_num)

end Transformer.TwoBases.TableAtRest
