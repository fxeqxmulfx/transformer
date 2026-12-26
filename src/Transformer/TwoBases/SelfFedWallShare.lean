module

public import Transformer.TwoBases.SelfFedWallDrift
public import Mathlib.Topology.Algebra.Order.Field

/-!
# How far the clock's growth is from its share

Source: `experiments/capri_milli_mixed/README.md`, §§ *Why the switch is so sharp* and *What makes
the clock grow by its share*: read off seed 4, the rate over the share is 0.50 at a share of 13% and
of 18% and then doubles, to 1.12 at 67%. On the road with walls of `SelfFedWall.lean` the rate over
the share of the margin is `gain · overShare ratio share` (`wallDrift_fixedMobility`), `ratio` the
mobility of the clock's log over that of the table's.

* `tendsto_overShare`: at a small clock it is `gain`: the law of `SelfFed.lean`.
* `one_le_overShare`, `overShare_le`: up to a half it is between that and `gain / (1 − share)²`, if
  the clock's mobility is a fifth of the table's or less.
* `two_le_overShare_half_iff`: at a half it has doubled exactly if the ratio is `√5 − 2 = 0.236` or
  less.
* `overShare_pos_iff`: the clock gains up to the share `1 / (1 + ratio)`, where the wall is the
  least steep, and no further.

**Against seed 4.** With `gain = 0.45` a thousand updates and `ratio = 0.17`, both chosen after the
fact, the law is within 26% of all eight drifts read between the shares 5% and 67% (last example),
where the best law of the share alone is off by a factor of 1.5. This reads the README's share, of
mean squares, as the share of the margin. What speaks for that: on a road where the margin stays,
the log of the table falls by `clock / table` times what the log of the clock grows. On the first
four legs under *What the loss pushes* that ratio is 0.10, 0.19, 0.39 and 1.7, where `A² / T²` is
about 0.1, 0.2, 0.6 and 2 and `A / T` is 0.3, 0.45, 0.8 and 1.4.

**What speaks against it.**

* Under 5% the law is too slow: seed 4 goes from a share of 0.9% at 50,000 to 7.4% at 100,000, and
  this law asks for four times as long (`SelfFedWallRun.lean`), as that of `SelfFed.lean` for three.
* The training loss should go with the wall (`loss_atRest`). From a share of 7% to one of 88% this
  wall falls by a factor of 5.9 (`wall_fixedMobility`), and the loss by 2.7.
* A step takes more of the network's clock than of its table, and a small `ratio` says that a push
  moves the table more easily. The two mobilities were read only together.
* A share changed by hand goes back within 4,000 updates. No law of the share alone does that
  (`IsPaced.rises_where_other_rises`).

So a law of this form follows from assumptions on the loss and the steps, and that the network's
drift comes from there is not shown.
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

/-- **Seed 4.** The clock's share and the drift of the balance a thousand updates, over 16 orders of
the batches, at the updates 90,000 to 123,000, and the law at the gain 0.45 and the ratio 0.17. -/
example : ∀ point ∈ [((0.052 : ℝ), (0.032 : ℝ)), (0.077, 0.041), (0.127, 0.064), (0.177, 0.089),
    (0.240, 0.184), (0.329, 0.290), (0.521, 0.523), (0.670, 0.753)],
    |0.45 * point.1 * overShare 0.17 point.1 - point.2| ≤ 0.26 * point.2 := by
  simp only [List.forall_mem_cons, List.not_mem_nil, IsEmpty.forall_iff, implies_true, and_true,
    overShare]
  norm_num [abs_le]

end Transformer.TwoBases
