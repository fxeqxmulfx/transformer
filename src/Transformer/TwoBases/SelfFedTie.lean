module

public import Transformer.TwoBases.SelfFedRest

/-!
# A slow balance is a tie

Source: `experiments/capri_milli_mixed/README.md`, §§ *What the loss pushes* and *What makes the
clock grow by its share*. A step takes 13.5 · 10⁻⁴ of the network's table, the loss gives it back,
and the drift of the balance is what is left of the two. On the rate of `balance_atRest`:

* `half_blur_le_balance`: let a push move the log of either part by a fixed amount, as the README
  reads it, and a step take as much of the clock as of the table or more. Then the clock dies under
  some size, and at twice a size at which it holds its own the balance goes by half of the table's
  blur or more: there is no slow growth.
* `tie_of_slow`: while the balance is slow against the blurs, the pulls per size of the two parts
  are in the ratio of their blurs, nearly.

**Seed 4 is no such run.** Its clock gains at a share of 5.2%, and at 24% it is 2.4 times as large
against the table. If the margins go with the sizes, the log of the ratio should go there by 0.67 or
more a thousand updates, and it goes by 0.09. So, by the second theorem and with that blur of the
table, the two parts would be tied at every share that was read, to one part in a hundred at 5% and
to about a quarter at 67%, although the clock's share changes 13 times. This model says what the
drift is once the tie is off, and nothing of why there should be a tie. So it cannot settle what
makes the clock grow by its share: that is in the rest that the tie leaves.
-/

@[expose] public section

namespace Transformer.TwoBases

variable {clock table clockPull tablePull clockBlur tableBlur : ℝ}

/-- **A clock past its tie is fast.** Let the logs of both parts have fixed mobilities and the blur
take as much of the clock as of the table or more. If the clock does not lose at one pair of sizes,
then at twice that ratio of the sizes the balance goes by half of the table's blur or more. -/
theorem half_blur_le_balance {clock' table' clockMobility tableMobility : ℝ} (hclock : 0 < clock)
    (htable : 0 < table) (hclock' : 0 < clock') (htable' : 0 < table')
    (hclockMobility : 0 < clockMobility) (htableMobility : 0 < tableMobility)
    (htableBlur : 0 < tableBlur) (hblur : tableBlur ≤ clockBlur)
    (hholds : 0 ≤ (clock + table) * (tableBlur * (clockMobility * clock) -
      clockBlur * (tableMobility * table)) /
        (clock * (clockMobility * clock) + table * (tableMobility * table)))
    (htwice : 2 * (clock / table) ≤ clock' / table') :
    tableBlur / 2 ≤ (clock' + table') * (tableBlur * (clockMobility * clock') -
      clockBlur * (tableMobility * table')) /
        (clock' * (clockMobility * clock') + table' * (tableMobility * table')) := by
  have hlead : clockBlur * (tableMobility * table) ≤ tableBlur * (clockMobility * clock) := by
    rw [le_div_iff₀ (by positivity), zero_mul] at hholds
    exact sub_nonneg.mp (nonneg_of_mul_nonneg_right hholds (add_pos hclock htable))
  rw [← mul_div_assoc, div_le_div_iff₀ htable htable'] at htwice
  -- The lead at twice the ratio is half of the clock's own part of it at least.
  have hdouble : 2 * (clockBlur * (tableMobility * table')) ≤
      tableBlur * (clockMobility * clock') := by
    refine le_of_mul_le_mul_right ?_ htable
    calc 2 * (clockBlur * (tableMobility * table')) * table
        = 2 * table' * (clockBlur * (tableMobility * table)) := by ring
      _ ≤ 2 * table' * (tableBlur * (clockMobility * clock)) := by gcongr
      _ = tableBlur * clockMobility * (2 * clock * table') := by ring
      _ ≤ tableBlur * clockMobility * (clock' * table) := by gcongr
      _ = tableBlur * (clockMobility * clock') * table := by ring
  have hmore : tableMobility * table' ≤ clockMobility * clock' := by
    refine le_of_mul_le_mul_left ?_ htableBlur
    calc tableBlur * (tableMobility * table')
        ≤ 2 * (clockBlur * (tableMobility * table')) := by
          have : 0 < tableMobility * table' := by positivity
          nlinarith
      _ ≤ _ := hdouble
  have hwall : clock' * (clockMobility * clock') + table' * (tableMobility * table') ≤
      (clock' + table') * (clockMobility * clock') := by
    rw [add_mul]
    gcongr
  rw [div_le_div_iff₀ two_pos (by positivity)]
  have hsum : 0 < clock' + table' := add_pos hclock' htable'
  calc tableBlur * (clock' * (clockMobility * clock') + table' * (tableMobility * table'))
      ≤ tableBlur * ((clock' + table') * (clockMobility * clock')) := by gcongr
    _ = (clock' + table') * (tableBlur * (clockMobility * clock')) := by ring
    _ ≤ (clock' + table') * (2 * (tableBlur * (clockMobility * clock') -
          clockBlur * (tableMobility * table'))) := by
        refine mul_le_mul_of_nonneg_left ?_ hsum.le
        linarith
    _ = _ := by ring

/-- **A slow balance is a tie**: the pulls per size are in the ratio of the blurs, up to what the
rate is against them. -/
theorem tie_of_slow {slow : ℝ} (hclock : 0 < clock) (htable : 0 < table)
    (hclockPull : 0 < clockPull) (htablePull : 0 < tablePull)
    (hslow : |(clock + table) * (tableBlur * clockPull - clockBlur * tablePull) /
      (clock * clockPull + table * tablePull)| ≤ slow) :
    |tableBlur * clockPull - clockBlur * tablePull| ≤ slow * max clockPull tablePull := by
  have hsum : 0 < clock + table := add_pos hclock htable
  have hwall : 0 < clock * clockPull + table * tablePull := by positivity
  rw [abs_div, abs_mul, abs_of_pos hsum, abs_of_pos hwall, div_le_iff₀ hwall] at hslow
  have hslowNonneg : 0 ≤ slow := nonneg_of_mul_nonneg_left
    ((mul_nonneg hsum.le (abs_nonneg _)).trans hslow) hwall
  refine le_of_mul_le_mul_left (hslow.trans ?_) hsum
  have : clock * clockPull + table * tablePull ≤ (clock + table) * max clockPull tablePull := by
    rw [add_mul]
    gcongr
    · exact le_max_left _ _
    · exact le_max_right _ _
  calc slow * (clock * clockPull + table * tablePull)
      ≤ slow * ((clock + table) * max clockPull tablePull) := by gcongr
    _ = _ := by ring

/-- A clock that holds its own against an equal table, and one three times as large. -/
example : (1 : ℝ) / 2 ≤ (3 + 1) * (1 * (2 * 3) - 2 * (1 * 1)) / (3 * (2 * 3) + 1 * (1 * 1)) :=
  half_blur_le_balance (clock := 1) (table := 1) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num)

example : |(1 : ℝ) * 3 - 2 * 1| ≤ 1 / 2 * max 3 1 :=
  tie_of_slow (clock := 1) (table := 1) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num)

end Transformer.TwoBases
