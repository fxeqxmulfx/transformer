module

public import Transformer.TwoBases.SelfFedStep
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith

/-!
# The balance of the clock and the table while the margin rests

Source: `experiments/capri_milli_mixed/README.md`, § *What makes the clock grow by its share*: what
is left as the cause there is the difference between the force of the loss and the blur of the
steps. Here a seen pair has the margin `clock + table`, and the labels are right. The pull of its
loss, one for both, moves the log of a part by the pull times `clockPull` or `tablePull`, and the
blur of the steps (`SelfFedStep.lean`) by `clockBlur` or `tableBlur`. For a product of two equal
factors the pull per size is a constant, for more factors it grows with the part, and where a push
moves the log of a part by a fixed amount it is in proportion to the part (`SelfFedTie.lean`).

* `balance_atRest`: while the margin rests, the log of the clock over the table goes at `(clock +
  table) (tableBlur · clockPull − clockBlur · tablePull) / (clock · clockPull + table · tablePull)`.
  The pull, and the loss with it, cancels.
* `balance_ratio_le`: with products of two factors, and a clock that does not lose, that rate stays
  within the ratio of the two pulls per size at all shares. So it can be in proportion to the
  clock's share over no wider range of the shares than that.

From 5.2% to 67% the rate that seed 4 is read at goes up 23 times. By the second theorem the pulls
per size are then apart by a factor of 23, with the table's the larger, and the clock can gain only
if a step takes 23 times less of it than of the table. The network's takes four to eight times more.
-/

@[expose] public section

namespace Transformer.TwoBases

variable {clock table pull clockPull tablePull clockBlur tableBlur : ℝ}

/-- **The pull while the margin rests**: what the blur takes from the two parts over what a pull of
1 gives them. -/
theorem pull_atRest (hpositive : 0 < clock * clockPull + table * tablePull)
    (hrest : clock * (pull * clockPull - clockBlur) + table * (pull * tablePull - tableBlur) = 0) :
    pull = (clock * clockBlur + table * tableBlur) / (clock * clockPull + table * tablePull) := by
  rw [eq_div_iff hpositive.ne']
  linarith

/-- **The balance while the margin rests.** The rate of the log of the clock over the table, in
which no pull and no loss is left. -/
theorem balance_atRest (hpositive : 0 < clock * clockPull + table * tablePull)
    (hrest : clock * (pull * clockPull - clockBlur) + table * (pull * tablePull - tableBlur) = 0) :
    (pull * clockPull - clockBlur) - (pull * tablePull - tableBlur) =
      (clock + table) * (tableBlur * clockPull - clockBlur * tablePull) /
        (clock * clockPull + table * tablePull) := by
  rw [pull_atRest hpositive hrest]
  field_simp
  ring

/-- **Products of two factors have an even balance**: their pulls per size are constants, and then
the rates at rest at any two pairs of sizes are within the ratio of the two pulls per size of each
other, for all blurs under which the clock does not lose (`hlead`). A rate in proportion to the
clock's share goes up as the share does, so it can be of this kind over no wider a range of the
shares. -/
theorem balance_ratio_le {clock' table' : ℝ} (hclock : 0 < clock) (htable : 0 < table)
    (hclock' : 0 < clock') (htable' : 0 < table') (hclockPull : 0 < clockPull)
    (htablePull : 0 < tablePull) (hlead : clockBlur * tablePull ≤ tableBlur * clockPull) :
    (clock' + table') * (tableBlur * clockPull - clockBlur * tablePull) /
        (clock' * clockPull + table' * tablePull) * min clockPull tablePull ≤
      (clock + table) * (tableBlur * clockPull - clockBlur * tablePull) /
        (clock * clockPull + table * tablePull) * max clockPull tablePull := by
  have hnonneg := sub_nonneg.mpr hlead
  set lead := tableBlur * clockPull - clockBlur * tablePull
  -- Both rates lie between `lead / max` and `lead / min`.
  trans lead
  · rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
    have : (clock' + table') * min clockPull tablePull ≤
        clock' * clockPull + table' * tablePull := by
      rw [add_mul]
      gcongr
      · exact min_le_left _ _
      · exact min_le_right _ _
    calc (clock' + table') * lead * min clockPull tablePull
        = lead * ((clock' + table') * min clockPull tablePull) := by ring
      _ ≤ _ := by gcongr
  · rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
    have : clock * clockPull + table * tablePull ≤ (clock + table) * max clockPull tablePull := by
      rw [add_mul]
      gcongr
      · exact le_max_left _ _
      · exact le_max_right _ _
    calc lead * (clock * clockPull + table * tablePull)
        ≤ lead * ((clock + table) * max clockPull tablePull) := by gcongr
      _ = _ := by ring

/-- A clock of 1 and a table of 3 at rest under a pull of 7/10, from the cross-entropy of a margin
of 4 or any other loss: the clock gains, by 1/10 against −1/30. -/
example : ((7 / 10 : ℝ) * 3 - 2) - (7 / 10 * (29 / 21) - 1) =
    (1 + 3) * (1 * 3 - 2 * (29 / 21)) / (1 * 3 + 3 * (29 / 21)) :=
  balance_atRest (by norm_num) (by norm_num)

example : (7 / 10 : ℝ) = (1 * 2 + 3 * 1) / (1 * 3 + 3 * (29 / 21)) :=
  pull_atRest (by norm_num) (by norm_num)

/-- With a pull per size of the table twice the clock's, the balance goes at most twice as fast at a
clock of three quarters as at one of a quarter. -/
example : ((3 + 1) * (3 * 1 - 1 * 2) / (3 * 1 + 1 * 2) * min 1 2 : ℝ) ≤
    (1 + 3) * (3 * 1 - 1 * 2) / (1 * 1 + 3 * 2) * max 1 2 :=
  balance_ratio_le (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)

end Transformer.TwoBases
