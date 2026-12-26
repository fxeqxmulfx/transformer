module

public import Transformer.TwoBases.SelfFedCoins
public import Transformer.TwoBases.SelfFedWallDrift

/-!
# The law of the share holds for one pair and not for many

Source: `experiments/capri_milli_mixed/README.md`, § *What makes the clock grow by its share*. The
runs have 8,909 seen pairs, each with an entry of its own in the table, under one clock.
`SelfFedWallDrift.lean` has a clock and one entry. Here are `pairs` entries, alike and with noises
that do not go together, and as there one denominator for the whole gradient. (AdamW has one for
each weight, `SelfFedOwn.lean`.)

* `many_balance_drift`: one update moves the log of the clock over an entry by `manyDrift` on the
  mean, `manyDrift_one`: for one pair that is `wallDrift`.
* `manyDrift_fixedMobility`: if a step moves the log of each part by a fixed amount, that is the
  clock's share times the same gain times `overMany`. At a small clock it is still 1.
* `share_mul_overMany_le`: but the share times it is `1 / (pairs · ratio · share)` at most. So the
  rate goes up with the share only as long as `pairs · ratio · share²` is small, and then falls.

With 8,909 pairs and the ratio 0.17 that was fitted to seed 4, the rate at a share of 67% is less
than a tenth of that at 5.2% (last examples), where 23 times as much was read. When the clock grows,
every entry has to come down for the margins to stay. So the road is longer the more entries there
are, and a step of a fixed size gets less far along it.
-/

@[expose] public section

namespace Transformer.TwoBases

open MeasureTheory

/-- What an update moves the log of the clock over an entry by, with `pairs` entries under one clock
and one denominator for the whole gradient. -/
noncomputable def manyDrift
    (step pairs clock clockSlope clockBend table tableSlope tableBend : ℝ) : ℝ :=
  step ^ 2 / 2 * ((clock + table) * (clockSlope ^ 2 * tableSlope ^ 2) * (tableBend - clockBend) /
    (clock * table * ((clockSlope ^ 2 + tableSlope ^ 2) *
      (pairs * clockSlope ^ 2 + tableSlope ^ 2))))

theorem manyDrift_one (step clock clockSlope clockBend table tableSlope tableBend : ℝ) :
    manyDrift step 1 clock clockSlope clockBend table tableSlope tableBend =
      wallDrift step clock clockSlope clockBend table tableSlope tableBend := by
  rw [manyDrift, wallDrift, one_mul, ← sq]

/-- **The drift of the balance with many entries.** The loss is a mean over the pairs, so an entry
sees its own pair's slope over `pairs`, and the clock the mean of all. A pull of the mean square
`meanSquare` of each pair gives the clock one of `meanSquare / pairs` (`integral_mean_pull_sq`).
`size` is the root mean square of the whole gradient, of the clock and all entries. -/
theorem many_balance_drift {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {clockError clockPull tableError tablePull : Ω → ℝ} {step size pairs meanSquare clock clockSlope
      clockBend table tableSlope tableBend rest : ℝ} (hstep : step ≠ 0) (hsize : 0 < size)
    (hpairs : 0 < pairs) (hclock : 0 < clock) (htable : 0 < table) (hclockSlope : clockSlope ≠ 0)
    (htableSlope : tableSlope ≠ 0)
    (hclockMean : ∫ ω, clockPull ω ^ 2 ∂μ = meanSquare / pairs)
    (htableMean : ∫ ω, tablePull ω ^ 2 ∂μ = meanSquare)
    (hmean : size ^ 2 = clockSlope ^ 2 * (meanSquare / pairs) +
      pairs * ((tableSlope / pairs) ^ 2 * meanSquare))
    (hclockRest : IsAtRest μ clockError clockPull (step / size * clockSlope))
    (htableRest : IsAtRest μ tableError tablePull (step / (size * pairs) * tableSlope))
    (hmargin : clockSlope * ∫ ω, noisyMove (step / size) clockSlope clockBend rest
        (clockError ω) (clockPull ω) ∂μ +
      tableSlope * ∫ ω, noisyMove (step / (size * pairs)) tableSlope tableBend rest
        (tableError ω) (tablePull ω) ∂μ = 0) :
    clockSlope / clock * ∫ ω, noisyMove (step / size) clockSlope clockBend rest
        (clockError ω) (clockPull ω) ∂μ -
      tableSlope / table * ∫ ω, noisyMove (step / (size * pairs)) tableSlope tableBend rest
        (tableError ω) (tablePull ω) ∂μ =
      manyDrift step pairs clock clockSlope clockBend table tableSlope tableBend := by
  have hclockMove := integral_noisyMove hclockRest (by positivity) hclockSlope clockBend rest
  have htableMove := integral_noisyMove htableRest (by positivity) htableSlope tableBend rest
  rw [hclockMean] at hclockMove
  rw [htableMean] at htableMove
  have hslopes : 0 < clockSlope ^ 2 + tableSlope ^ 2 := by positivity
  have hsquare : meanSquare = size ^ 2 * pairs / (clockSlope ^ 2 + tableSlope ^ 2) := by
    rw [eq_div_iff hslopes.ne', hmean]
    field_simp
  have hwall : step / size * clockSlope ^ 2 + step / (size * pairs) * tableSlope ^ 2 =
      step * (pairs * clockSlope ^ 2 + tableSlope ^ 2) / (size * pairs) := by
    field_simp
  rw [balance_of_moves hclock.ne' htable.ne' (by rw [hwall]; positivity) hclockMove htableMove
    hmargin, hwall, manyDrift, hsquare]
  field_simp

/-- What the rate over the share of a clock with `pairs` entries is against that of a small one. -/
noncomputable def overMany (ratio pairs share : ℝ) : ℝ :=
  (1 - share) * (1 - (1 + ratio) * share) /
    ((ratio * share ^ 2 + (1 - share) ^ 2) * (pairs * ratio * share ^ 2 + (1 - share) ^ 2))

/-- For one pair it is `overShare`. -/
lemma overMany_one (ratio share : ℝ) : overMany ratio 1 share = overShare ratio share := by
  rw [overMany, overShare, one_mul, ← sq]

theorem manyDrift_fixedMobility {step pairs clock table clockRoot tableRoot : ℝ}
    (hpairs : 0 < pairs) (hclock : 0 < clock) (htable : 0 < table) (htableRoot : tableRoot ≠ 0) :
    manyDrift step pairs clock (clockRoot * clock) (clockRoot ^ 2 * clock) table (tableRoot * table)
        (tableRoot ^ 2 * table) =
      (step * clockRoot) ^ 2 / 2 * (clock / (clock + table)) *
        overMany ((clockRoot / tableRoot) ^ 2) pairs (clock / (clock + table)) := by
  have hsum : clock + table ≠ 0 := by positivity
  have hrest : 1 - clock / (clock + table) = table / (clock + table) := by
    field_simp
    ring
  have hlast : 1 - (1 + (clockRoot / tableRoot) ^ 2) * (clock / (clock + table)) =
      (tableRoot ^ 2 * table - clockRoot ^ 2 * clock) / (tableRoot ^ 2 * (clock + table)) := by
    field_simp
    ring
  have hbelow : ∀ count : ℝ, count * (clockRoot / tableRoot) ^ 2 * (clock / (clock + table)) ^ 2 +
      (table / (clock + table)) ^ 2 =
        (count * (clockRoot * clock) ^ 2 + (tableRoot * table) ^ 2) /
          (tableRoot ^ 2 * (clock + table) ^ 2) := fun count => by
    field_simp
  have hone := hbelow 1
  rw [one_mul, one_mul] at hone
  have hwall : 0 < (clockRoot * clock) ^ 2 + (tableRoot * table) ^ 2 := by positivity
  have hwallMany : 0 < pairs * (clockRoot * clock) ^ 2 + (tableRoot * table) ^ 2 := by positivity
  rw [overMany, hlast, hrest, hbelow, hone, manyDrift]
  field_simp

/-- **With many pairs the rate falls again**: it is at most the gain over `pairs · ratio · share`.
-/
theorem share_mul_overMany_le {ratio pairs share : ℝ} (hratio : 0 < ratio) (hpairs : 0 < pairs)
    (hshare : 0 < share) (hlt : share < 1) :
    share * overMany ratio pairs share ≤ 1 / (pairs * ratio * share) := by
  have hrest : 0 < 1 - share := sub_pos.mpr hlt
  rw [overMany, mul_div_assoc', div_le_div_iff₀ (by positivity) (by positivity), one_mul]
  have hnumerator : (1 - share) * (1 - (1 + ratio) * share) ≤
      ratio * share ^ 2 + (1 - share) ^ 2 := by
    nlinarith [mul_pos hratio hshare, mul_pos (mul_pos hratio hshare) hrest,
      mul_pos hratio (pow_pos hshare 2)]
  calc _ = (1 - share) * (1 - (1 + ratio) * share) * (pairs * ratio * share ^ 2) := by ring
    _ ≤ (ratio * share ^ 2 + (1 - share) ^ 2) * (pairs * ratio * share ^ 2) := by gcongr
    _ ≤ _ := by
        gcongr
        exact le_add_of_nonneg_right (by positivity)

/-- **Seed 4's 8,909 pairs** at the ratio 0.17: the rate at a share of 67% is less than a tenth of
that at 5.2%, and that is less than the one at 3%. -/
example : 0.67 * overMany 0.17 8909 0.67 < 0.052 * overMany 0.17 8909 0.052 / 10 ∧
    0.052 * overMany 0.17 8909 0.052 < 0.03 * overMany 0.17 8909 0.03 := by
  norm_num [overMany]

example : 1 / 2 * overMany (17 / 100) 8909 (1 / 2) ≤ 1 / (8909 * (17 / 100) * (1 / 2)) :=
  share_mul_overMany_le (by norm_num) (by norm_num) (by norm_num) (by norm_num)

example := manyDrift_fixedMobility (step := 1 / 10) (pairs := 4) (clock := 1) (table := 2)
  (clockRoot := 1) (tableRoot := 3) (by norm_num) one_pos two_pos (by norm_num)

/-- Four pairs, on the two coins of `isAtRest_coins`: an entry is pulled twice as hard as the clock.
-/
example := many_balance_drift (μ := coins) (step := 25 / 2) (size := 25 / 2) (pairs := 4)
  (meanSquare := 25) (clockError := fun faces => 25 / 4 * coinError faces)
  (clockPull := fun faces => coinPull faces / 2)
  (tableError := fun faces => 25 / 6 * coinError faces) (tablePull := coinPull) (clock := 1)
  (clockSlope := 3) (clockBend := 1) (table := 1)
  (tableSlope := 4) (tableBend := 14) (rest := -125 / 8) (by norm_num) (by norm_num) (by norm_num)
  one_pos one_pos (by norm_num) (by norm_num)
  (by rw [integral_coins]; norm_num [coinPull, side])
  (by rw [integral_coins]; norm_num [coinPull, side]) (by norm_num)
  ⟨.of_discrete, .of_discrete, by rw [integral_coins]; norm_num [coinError, side],
    by rw [integral_coins]; norm_num [coinPull, side],
    by rw [integral_coins, integral_coins]; norm_num [coinError, coinPull, side]⟩
  ⟨.of_discrete, .of_discrete, by rw [integral_coins]; norm_num [coinError, side],
    by rw [integral_coins]; norm_num [coinPull, side],
    by rw [integral_coins, integral_coins]; norm_num [coinError, coinPull, side]⟩
  (by rw [integral_coins, integral_coins]; norm_num [noisyMove, coinError, coinPull, side])

end Transformer.TwoBases
