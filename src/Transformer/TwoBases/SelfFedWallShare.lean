module

public import Transformer.TwoBases.SelfFedWallDrift
public import Mathlib.Topology.Algebra.Order.Field

/-!
# How far the law of the wall is from the law of the share, and from seed 4

Source: `experiments/capri_milli_mixed/README.md`, §§ *Why the switch is so sharp* and *What makes
the clock grow by its share*: read off seed 4, the rate over the share is 0.50 at a share of 13% and
of 18% and then doubles, to 1.12 at 67%. For the clock and the one entry of `SelfFedWallDrift.lean`
the rate over the share of the margin is `gain · overShare ratio share` (`wallDrift_fixedMobility`),
`ratio` the mobility of the clock's log over that of the table's.

* `tendsto_overShare`: at a small clock it is `gain`: the law of `SelfFed.lean`.
* `one_le_overShare`, `overShare_le`: up to a half it is between that and `gain / (1 − share)²`, if
  the clock's mobility is a fifth of the table's or less.
* `two_le_overShare_half_iff`: at a half it has doubled exactly if the ratio is `√5 − 2 = 0.236` or
  less.
* `overShare_pos_iff`: the clock gains up to the share `1 / (1 + ratio)`, where the wall is the
  least steep, and no further.
* `seed4_missed`: **no such law fits seed 4.** Its clock passes a share of 93% by update 130,000 and
  stays there. A law that lets it get there misses the rate at a share of 5.2% or at one of 67% by
  38% or more, whatever the gain is.

With `gain = 0.45` a thousand updates and `ratio = 0.17`, both chosen after the fact, the law is
within 26% of the eight drifts read from 5% to 67% (an example below), where the best law in
proportion to the share, with one number, is off by a factor of 1.5. But then the clock stops at a
share of 85%, and from 52% to 67% the rate over the share falls, where the read one goes on up. In
the errors of the readings the law is 9 off at 52% and 18 at 67%. So the two numbers bend a curve
through eight points and say nothing on the cause.

**What the law stands on.** Four things are put in to get it:

* one denominator for the whole gradient. AdamW has one for each weight, and then the rate of a
  small clock is a constant (`tendsto_ownRate`);
* one pair. With the 8,909 of the runs the rate falls again from a share of 3% on
  (`share_mul_overMany_le`);
* parts that are exponentials of their places. Products of factors give another power of the share
  (`tendsto_wallDrift_over_share`);
* a loss that holds the margin from above. With right labels cross-entropy does not.

The first two are not so in the runs. For the third they speak in part: a push moves the log of the
clock over the table by about one amount at all shares, which was not read for either alone. For the
fourth nothing does. So this is a law of a model and no account of the network. It is also too slow
under 5% (`SelfFedWallWait.lean`), and a share changed by hand goes back, which no law of the share
does (`IsPaced.rises_where_other_rises`). All of this reads the README's share, of mean squares, as
the share of the margin.
-/

@[expose] public section

namespace Transformer.TwoBases

open Filter Topology

variable {ratio share : ℝ}

lemma overShare_zero (ratio : ℝ) : overShare ratio 0 = 1 := by simp [overShare]

/-- **The wall in terms of the share**: with fixed mobilities it is in proportion to
`ratio · share² + (1 − share)²`, for a small ratio the square of the table's share. -/
theorem wall_fixedMobility {steep clock table clockRoot tableRoot : ℝ} (hsum : clock + table ≠ 0)
    (htableRoot : tableRoot ≠ 0) :
    steep * ((clockRoot * clock) ^ 2 + (tableRoot * table) ^ 2) =
      steep * (tableRoot * (clock + table)) ^ 2 * ((clockRoot / tableRoot) ^ 2 *
        (clock / (clock + table)) ^ 2 + (1 - clock / (clock + table)) ^ 2) := by
  field_simp
  ring

/-- What stands under the rate is above 0. -/
lemma overShare_below_pos (hratio : 0 ≤ ratio) (hshare : share < 1) :
    0 < ratio * share ^ 2 + (1 - share) ^ 2 := by
  have : 0 < 1 - share := sub_pos.mpr hshare
  positivity

/-- **A small clock grows by its own share**: the rate over the share goes to the gain. -/
theorem tendsto_overShare (ratio : ℝ) : Tendsto (overShare ratio) (𝓝 0) (𝓝 1) := by
  have : ContinuousAt (overShare ratio) 0 := by
    unfold overShare
    exact ContinuousAt.div (by fun_prop) (by fun_prop) (by norm_num)
  simpa [overShare_zero] using this.tendsto

/-- The rate over the share is never above `1 / (1 − share)²` times the gain. -/
theorem overShare_le (hratio : 0 ≤ ratio) (hshare : 0 ≤ share) (hlt : share < 1) :
    overShare ratio share ≤ 1 / (1 - share) ^ 2 := by
  have hrest : 0 < 1 - share := sub_pos.mpr hlt
  rw [overShare, div_le_div_iff₀ (pow_pos (overShare_below_pos hratio hlt) 2) (by positivity)]
  have hnumerator : (1 - share) * (1 - (1 + ratio) * share) ≤ (1 - share) ^ 2 := by
    nlinarith [mul_nonneg hratio hshare]
  have hbelow : ((1 - share) ^ 2) ^ 2 ≤ (ratio * share ^ 2 + (1 - share) ^ 2) ^ 2 :=
    pow_le_pow_left₀ (by positivity) (le_add_of_nonneg_left (by positivity)) 2
  calc _ ≤ (1 - share) ^ 2 * (1 - share) ^ 2 := by gcongr
    _ = ((1 - share) ^ 2) ^ 2 := by ring
    _ ≤ _ := by rwa [one_mul]

/-- **Up to a half the clock grows by its share or faster**, if the clock's log is a fifth as mobile
as the table's or less. -/
theorem one_le_overShare (hratio : 0 ≤ ratio) (hfifth : ratio ≤ 1 / 5) (hshare : 0 ≤ share)
    (hhalf : share ≤ 1 / 2) : 1 ≤ overShare ratio share := by
  rw [overShare, one_le_div (pow_pos (overShare_below_pos hratio (by linarith)) 2)]
  have hbelow : (ratio * share ^ 2 + (1 - share) ^ 2) ^ 2 ≤
      (1 / 5 * share ^ 2 + (1 - share) ^ 2) ^ 2 := by gcongr
  have habove : (1 - share) * (1 - (1 + 1 / 5) * share) ≤
      (1 - share) * (1 - (1 + ratio) * share) := by
    gcongr
    linarith
  refine hbelow.trans (le_trans ?_ habove)
  nlinarith [mul_nonneg hshare (sub_nonneg.mpr hhalf), mul_nonneg (mul_nonneg hshare hshare)
    (sub_nonneg.mpr hhalf), mul_nonneg (mul_nonneg (mul_nonneg hshare hshare) hshare)
      (sub_nonneg.mpr hhalf)]

/-- **At a half the rate over the share has doubled** exactly if the ratio is at most `√5 − 2`. -/
theorem two_le_overShare_half_iff (hratio : 0 ≤ ratio) :
    2 ≤ overShare ratio (1 / 2) ↔ ratio ≤ √5 - 2 := by
  have hform : overShare ratio (1 / 2) = 4 * (1 - ratio) / (1 + ratio) ^ 2 := by
    rw [overShare]
    field_simp
    ring
  rw [hform, le_div_iff₀ (by positivity), le_sub_iff_add_le, Real.le_sqrt' (by positivity)]
  constructor <;> intro h <;> nlinarith

/-- **The clock gains up to the share `1 / (1 + ratio)`**, and loses above it. -/
theorem overShare_pos_iff (hratio : 0 ≤ ratio) (hlt : share < 1) :
    0 < overShare ratio share ↔ share < 1 / (1 + ratio) := by
  rw [overShare, div_pos_iff_of_pos_right (pow_pos (overShare_below_pos hratio hlt) 2),
    mul_pos_iff_of_pos_left (sub_pos.mpr hlt), sub_pos, lt_div_iff₀ (by positivity), mul_comm]

/-- With products of two factors the drift stays above a bound as the clock goes to 0, wherever the
table's gain is the larger: no law of the share. -/
theorem tendsto_wallDrift_twoFactors {step clockGain tableGain second : ℝ}
    (hclockGain : 0 < clockGain) (htableGain : 0 < tableGain) (hsecond : second ≠ 0) :
    Tendsto (fun first => wallDrift step (clockGain * first ^ 2 / 2) (clockGain * first) clockGain
      (tableGain * second ^ 2 / 2) (tableGain * second) tableGain) (𝓝[≠] 0)
      (𝓝 (step ^ 2 * (clockGain * (tableGain - clockGain)) / (tableGain ^ 2 * second ^ 2))) := by
  have hcontinuous : ContinuousAt (fun first => step ^ 2 * (clockGain * tableGain *
      (tableGain - clockGain)) * (clockGain * first ^ 2 / 2 + tableGain * second ^ 2 / 2) /
        (2 * (clockGain * (clockGain * first ^ 2 / 2) +
          tableGain * (tableGain * second ^ 2 / 2)) ^ 2)) 0 :=
    ContinuousAt.div (by fun_prop) (by fun_prop) (by positivity)
  have hlimit := hcontinuous.tendsto.mono_left (nhdsWithin_le_nhds (s := {0}ᶜ))
  refine (hlimit.congr' ?_).trans_eq ?_
  · filter_upwards [self_mem_nhdsWithin] with first hfirst
    exact (wallDrift_twoFactors hclockGain htableGain hfirst hsecond).symm
  · congr 1
    field_simp
    ring

/-- At the ratio of seed 4 below, over the shares up to a half. -/
example : 1 ≤ overShare (17 / 100) (1 / 3) ∧ 2 ≤ overShare (17 / 100) (1 / 2) ∧
    0 < overShare (17 / 100) (4 / 5) :=
  ⟨one_le_overShare (by norm_num) (by norm_num) (by norm_num) (by norm_num),
    (two_le_overShare_half_iff (by norm_num)).mpr (by
      rw [le_sub_iff_add_le]
      exact Real.le_sqrt_of_sq_le (by norm_num)),
    (overShare_pos_iff (by norm_num) (by norm_num)).mpr (by norm_num)⟩

/-- **No gain and ratio fit seed 4.** If the clock gains at a share of 93%, as seed 4's does, then
the law is off by 38% or more at one of two shares: 5.2%, where 0.032 a thousand updates was read,
and 67%, where 0.753 was. -/
theorem seed4_missed {gain : ℝ} (hgain : 0 ≤ gain) (hratio : 0 ≤ ratio)
    (hpasses : 0 < overShare ratio 0.93) :
    0.38 * 0.032 ≤ |gain * 0.052 * overShare ratio 0.052 - 0.032| ∨
      0.38 * 0.753 ≤ |gain * 0.67 * overShare ratio 0.67 - 0.753| := by
  have hsmall : ratio ≤ 0.0753 := by
    have := (overShare_pos_iff hratio (by norm_num)).mp hpasses
    rw [lt_div_iff₀ (by positivity)] at this
    linarith
  have hearly := overShare_le hratio (share := 0.052) (by norm_num) (by norm_num)
  have hlate : 4.53 ≤ overShare ratio 0.67 := by
    rw [overShare, le_div_iff₀ (pow_pos (overShare_below_pos hratio (by norm_num)) 2)]
    nlinarith
  by_contra! hmisses
  have hone := (abs_lt.mp hmisses.1).1
  have htwo := (abs_lt.mp hmisses.2).2
  have hgainOne := mul_le_mul_of_nonneg_left hearly (show 0 ≤ gain * 0.052 by positivity)
  have hgainTwo := mul_le_mul_of_nonneg_left hlate (show 0 ≤ gain * 0.67 by positivity)
  norm_num at hone htwo hgainOne hgainTwo
  linarith

example : 0.38 * 0.032 ≤ |0.33 * 0.052 * overShare 0.07 0.052 - 0.032| ∨
    0.38 * 0.753 ≤ |0.33 * 0.67 * overShare 0.07 0.67 - 0.753| :=
  seed4_missed (by norm_num) (by norm_num) (by norm_num [overShare])

/-- The clock's share and the drift of the balance a thousand updates in seed 4, over 16 orders of
the batches, at the updates 90,000 to 123,000, and the law at the gain 0.45 and the ratio 0.17:
within 26%, -/
example : ∀ point ∈ [((0.052 : ℝ), (0.032 : ℝ)), (0.077, 0.041), (0.127, 0.064), (0.177, 0.089),
    (0.240, 0.184), (0.329, 0.290), (0.521, 0.523), (0.670, 0.753)],
    |0.45 * point.1 * overShare 0.17 point.1 - point.2| ≤ 0.26 * point.2 := by
  simp only [List.forall_mem_cons, List.not_mem_nil, IsEmpty.forall_iff, implies_true, and_true,
    overShare]
  norm_num [abs_le]

/-- but it turns down where seed 4 goes on up, and has the clock lose at a share it passes. -/
example : overShare 0.17 0.67 < overShare 0.17 0.521 ∧ (0.523 : ℝ) / 0.521 < 0.753 / 0.67 ∧
    overShare 0.17 0.88 < 0 := by norm_num [overShare]

end Transformer.TwoBases
