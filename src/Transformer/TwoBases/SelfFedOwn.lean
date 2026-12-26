module

public import Transformer.TwoBases.SelfFedCoins
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Topology.Algebra.Order.Field

/-!
# With a denominator for each weight the clock does not grow by its own share

Source: `experiments/capri_milli_mixed/README.md`, § *What makes the clock grow by its share*, on
the road of `SelfFedMoves.lean`: a clock and a table give the margin together and the loss holds it
from both sides. AdamW divides the gradient of each weight by that weight's own root mean square.

* `own_balance_drift`: then one update moves the log of the clock over the table by `ownDrift` on
  the mean. The loss, the noise and the denominators cancel. What stays of the number of the pairs
  is `cancel`, the root mean square of the pull of one pair over that of their mean: 1 if the pulls
  go together, and the root of the number of the pairs if they do not (`integral_mean_pull_sq`).
* `ownDrift_fixedMobility`, `tendsto_ownRate`: if a step moves the log of each part by a fixed
  amount, the rate of a small clock goes to `step² / 2 · clockRoot (cancel · tableRoot − clockRoot)`
  and not to 0. So the clock grows at one rate while it is small, not by its share.
* `ownRate_growth`: from the share `share` to the share `later` that rate goes up
  `(1 − share) / (1 − later)` times at most, whatever the mobilities and the number of pairs are.

**Against seed 4**: from a share of 5.2% to one of 67% its rate goes up 23 times, and here at most
2.9 times (the example on seed 4). So this road, with these parts, is not what makes the network's
clock grow as it does. Only the start is alike, seen after the fact: from a share of 0.9% to one of
7.4% seed 4 goes by 0.044 a thousand updates on the mean, and by 0.032 and 0.041 at 5.2% and 7.7%,
which is about one rate. Then it speeds up, and this model does not. `SelfFedWallShare.lean` has the
law of the share, for one denominator over all weights and one pair: AdamW has neither.

A clock and a table are here one number and an entry for each pair. In the network each is made by
many weights, most of which serve both, and momentum is left out.
-/

@[expose] public section

namespace Transformer.TwoBases

open MeasureTheory Filter Topology

/-- What an update moves the log of the clock over the table by, if the gradient of each weight is
divided by its own root mean square. -/
noncomputable def ownDrift (step cancel clock clockSlope clockBend table tableSlope tableBend : ℝ) :
    ℝ :=
  step ^ 2 / 2 * ((clock + table) * (cancel * clockSlope * tableBend - clockBend * tableSlope) /
    (clock * table * (cancel * clockSlope + tableSlope)))

/-- **The drift of the balance with a denominator for each weight.** The clock is pulled by the mean
over the pairs, of the root mean square `clockSize`, and an entry by its own pair, of `tableSize`;
`step` over the root mean square of its gradient is the rate of each. Both are at rest about the
road, and the mean slope `rest` of the loss is such that the margin stays. -/
theorem own_balance_drift {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {clockError clockPull tableError tablePull : Ω → ℝ} {step clockSize tableSize clock clockSlope
      clockBend table tableSlope tableBend rest : ℝ} (hstep : step ≠ 0) (hclockSize : 0 < clockSize)
    (htableSize : 0 < tableSize) (hclock : 0 < clock) (htable : 0 < table)
    (hclockSlope : 0 < clockSlope) (htableSlope : 0 < tableSlope)
    (hclockMean : ∫ ω, clockPull ω ^ 2 ∂μ = clockSize ^ 2)
    (htableMean : ∫ ω, tablePull ω ^ 2 ∂μ = tableSize ^ 2)
    (hclockRest : IsAtRest μ clockError clockPull (step / (clockSlope * clockSize) * clockSlope))
    (htableRest : IsAtRest μ tableError tablePull (step / (tableSlope * tableSize) * tableSlope))
    (hmargin : clockSlope * ∫ ω, noisyMove (step / (clockSlope * clockSize)) clockSlope clockBend
        rest (clockError ω) (clockPull ω) ∂μ +
      tableSlope * ∫ ω, noisyMove (step / (tableSlope * tableSize)) tableSlope tableBend rest
        (tableError ω) (tablePull ω) ∂μ = 0) :
    clockSlope / clock * ∫ ω, noisyMove (step / (clockSlope * clockSize)) clockSlope clockBend rest
        (clockError ω) (clockPull ω) ∂μ -
      tableSlope / table * ∫ ω, noisyMove (step / (tableSlope * tableSize)) tableSlope tableBend
        rest (tableError ω) (tablePull ω) ∂μ =
      ownDrift step (tableSize / clockSize) clock clockSlope clockBend table tableSlope
        tableBend := by
  have hclockMove := integral_noisyMove hclockRest (by positivity) hclockSlope.ne' clockBend rest
  have htableMove := integral_noisyMove htableRest (by positivity) htableSlope.ne' tableBend rest
  rw [hclockMean] at hclockMove
  rw [htableMean] at htableMove
  have hwall : step / (clockSlope * clockSize) * clockSlope ^ 2 +
      step / (tableSlope * tableSize) * tableSlope ^ 2 =
        step * (tableSize * clockSlope + clockSize * tableSlope) / (clockSize * tableSize) := by
    field_simp
  rw [balance_of_moves hclock.ne' htable.ne' (by rw [hwall]; positivity) hclockMove htableMove
    hmargin, hwall, ownDrift]
  field_simp

/-- **Who gains**: the bend of a part counts against its own slope. -/
theorem ownDrift_pos_iff {step cancel clock clockSlope clockBend table tableSlope tableBend : ℝ}
    (hstep : step ≠ 0) (hcancel : 0 < cancel) (hclock : 0 < clock) (htable : 0 < table)
    (hclockSlope : 0 < clockSlope) (htableSlope : 0 < tableSlope) :
    0 < ownDrift step cancel clock clockSlope clockBend table tableSlope tableBend ↔
      clockBend / clockSlope < cancel * (tableBend / tableSlope) := by
  rw [ownDrift, mul_pos_iff_of_pos_left (by positivity), div_pos_iff_of_pos_right (by positivity),
    mul_pos_iff_of_pos_left (by positivity), sub_pos, ← mul_div_assoc,
    div_lt_div_iff₀ hclockSlope htableSlope, mul_right_comm cancel tableBend clockSlope]

section FixedMobility

variable {step cancel clockRoot tableRoot : ℝ}

/-- The drift if a step of 1 moves the log of the clock by `clockRoot` and that of the table by
`tableRoot` (`hasDerivAt_fixedMobility`), at the clock's share of the margin. -/
noncomputable def ownRate (step cancel clockRoot tableRoot share : ℝ) : ℝ :=
  step ^ 2 / 2 * (clockRoot * tableRoot * (cancel * tableRoot - clockRoot)) /
    (cancel * clockRoot * share + tableRoot * (1 - share))

theorem ownDrift_fixedMobility {clock table : ℝ} (hclock : 0 < clock) (htable : 0 < table) :
    ownDrift step cancel clock (clockRoot * clock) (clockRoot ^ 2 * clock) table (tableRoot * table)
        (tableRoot ^ 2 * table) =
      ownRate step cancel clockRoot tableRoot (clock / (clock + table)) := by
  have hsum : clock + table ≠ 0 := by positivity
  have hbelow : cancel * clockRoot * (clock / (clock + table)) +
      tableRoot * (1 - clock / (clock + table)) =
        (cancel * (clockRoot * clock) + tableRoot * table) / (clock + table) := by
    field_simp
    ring
  rw [ownRate, hbelow, ownDrift]
  rcases eq_or_ne (cancel * (clockRoot * clock) + tableRoot * table) 0 with hzero | hne
  · simp [hzero]
  · field_simp

/-- **A small clock grows at one rate**, and not by its share. -/
theorem tendsto_ownRate (step cancel clockRoot : ℝ) (htableRoot : tableRoot ≠ 0) :
    Tendsto (ownRate step cancel clockRoot tableRoot) (𝓝 0)
      (𝓝 (step ^ 2 / 2 * (clockRoot * (cancel * tableRoot - clockRoot)))) := by
  have hcontinuous : ContinuousAt (ownRate step cancel clockRoot tableRoot) 0 := by
    unfold ownRate
    exact ContinuousAt.div (by fun_prop) (by fun_prop) (by simpa using htableRoot)
  refine hcontinuous.tendsto.trans_eq ?_
  congr 1
  simp only [ownRate, mul_zero, zero_add, sub_zero, mul_one]
  field_simp

/-- **The rate cannot go up much**: between two shares at most as the table's share falls. -/
theorem ownRate_growth (hcancel : 0 < cancel) (hclockRoot : 0 < clockRoot)
    (htableRoot : 0 < tableRoot) (hgains : clockRoot ≤ cancel * tableRoot) {share later : ℝ}
    (hshare : 0 ≤ share) (hlater : share ≤ later) (hlt : later < 1) :
    ownRate step cancel clockRoot tableRoot later ≤
      (1 - share) / (1 - later) * ownRate step cancel clockRoot tableRoot share := by
  have hrest : 0 < 1 - later := sub_pos.mpr hlt
  have hrestShare : 0 < 1 - share := by linarith
  have hlead : 0 ≤ step ^ 2 / 2 * (clockRoot * tableRoot * (cancel * tableRoot - clockRoot)) := by
    have := sub_nonneg.mpr hgains
    positivity
  have hbelow : 0 < cancel * clockRoot * share + tableRoot * (1 - share) := by positivity
  have hbelowLater : 0 < cancel * clockRoot * later + tableRoot * (1 - later) := by
    have := hshare.trans hlater
    positivity
  rw [ownRate, ownRate, div_mul_div_comm, div_le_div_iff₀ hbelowLater (by positivity)]
  have hcross : (1 - later) * (cancel * clockRoot * share + tableRoot * (1 - share)) ≤
      (1 - share) * (cancel * clockRoot * later + tableRoot * (1 - later)) := by
    have : 0 ≤ cancel * clockRoot * (later - share) :=
      mul_nonneg (by positivity) (sub_nonneg.mpr hlater)
    linarith
  calc _ ≤ step ^ 2 / 2 * (clockRoot * tableRoot * (cancel * tableRoot - clockRoot)) *
        ((1 - share) * (cancel * clockRoot * later + tableRoot * (1 - later))) := by gcongr
    _ = _ := by ring

/-- **Seed 4 breaks it.** At a share of 5.2% its rate was read as 0.032 ± 0.006 a thousand updates
and at one of 67% as 0.753 ± 0.007. No step, no mobilities and no number of pairs give both. -/
example (hcancel : 0 < cancel) (hclockRoot : 0 < clockRoot) (htableRoot : 0 < tableRoot)
    (hgains : clockRoot ≤ cancel * tableRoot)
    (hearly : ownRate step cancel clockRoot tableRoot (52 / 1000) ≤ 5 / 100) :
    ownRate step cancel clockRoot tableRoot (67 / 100) ≤ 15 / 100 := by
  have := ownRate_growth (step := step) hcancel hclockRoot htableRoot hgains
    (share := 52 / 1000) (later := 67 / 100) (by norm_num) (by norm_num) (by norm_num)
  linarith

/-- A clock a third as mobile as the table, under four pairs that do not go together. -/
example : ownRate (1 / 10) 2 1 3 (1 / 2) ≤
    (1 - 1 / 4) / (1 - 1 / 2) * ownRate (1 / 10) 2 1 3 (1 / 4) :=
  ownRate_growth two_pos one_pos three_pos (by norm_num) (by norm_num) (by norm_num) (by norm_num)

example := tendsto_ownRate (1 / 10) 2 1 (three_ne_zero (α := ℝ))

example := ownDrift_fixedMobility (step := 1 / 10) (cancel := 2) (clockRoot := 1) (tableRoot := 3)
  one_pos two_pos

end FixedMobility

/-- One pair at rest under the two coins of `isAtRest_coins`, the table bending twice as much. -/
example := own_balance_drift (step := 6 / 5) (clockSize := 5) (tableSize := 5) (clock := 1)
  (clockSlope := 1) (clockBend := 1) (table := 1) (tableSlope := 1) (tableBend := 2)
  (rest := -9 / 2) (by norm_num) (by norm_num) (by norm_num) one_pos one_pos one_pos one_pos
  integral_coinPull_sq integral_coinPull_sq (by norm_num; exact isAtRest_coins)
  (by norm_num; exact isAtRest_coins) (by
    rw [integral_coins, integral_coins]
    norm_num [noisyMove, coinError, coinPull, side])

example : 0 < ownDrift (6 / 5) 1 1 1 1 1 1 2 :=
  (ownDrift_pos_iff (by norm_num) one_pos one_pos one_pos one_pos one_pos).mpr (by norm_num)

end Transformer.TwoBases
