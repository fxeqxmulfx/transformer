module

public import Transformer.TwoBases.SelfFedWallDrift
public import Mathlib.Topology.Algebra.Order.Field

/-!
# The law of the share is put in with the parts: products of factors have another

Source: `experiments/capri_milli_mixed/README.md`, § *What makes the clock grow by its share*.
`wallDrift_fixedMobility` has a clock that grows by its own share. That comes from what is assumed
of the parts, that each is an exponential of its place in the weights, and not from the loss or the
steps. Here the clock is `gain · place ^ factors`, a product of equal factors, on the same road with
the same steps.

* `wallDrift_power`, `tendsto_wallDrift_power`: the rate of a small clock goes as `place ^ (factors
  − 2)`, the power `1 − 2 / factors` of the clock's size: a constant for two factors, the root for
  four, and the first power, the law of the share, for no number of factors.
* `tendsto_wallDrift_over_share`: so for every number of factors above two the rate over the share
  grows without bound as the clock goes to 0. For two the rate itself goes to a constant
  (`tendsto_wallDrift_twoFactors`), so there too, if the table's gain is the larger.

A network's clock is a product over several layers. What was read in the runs is that a push moves
the log of the clock over the table by about one amount at all shares, which is a statement on the
two together and does not make either an exponential.
-/

@[expose] public section

namespace Transformer.TwoBases

open Filter Topology

/-- A product of equal factors has these slopes and bends. -/
theorem hasDerivAt_power (gain : ℝ) (more : ℕ) (place : ℝ) :
    HasDerivAt (fun place => gain * place ^ (more + 2)) (gain * (more + 2) * place ^ (more + 1))
        place ∧
      HasDerivAt (fun place => gain * (more + 2) * place ^ (more + 1))
        (gain * (more + 2) * (more + 1) * place ^ more) place := by
  constructor
  · refine ((hasDerivAt_pow (more + 2) place).const_mul gain).congr_deriv ?_
    push_cast
    ring
  · refine ((hasDerivAt_pow (more + 1) place).const_mul (gain * (more + 2))).congr_deriv ?_
    push_cast
    ring

/-- The drift of a clock of `more + 2` equal factors, against any table, over `place ^ more`. -/
theorem wallDrift_power {step gain place table tableSlope tableBend : ℝ} (more : ℕ)
    (hgain : 0 < gain) (hplace : 0 < place) (htable : 0 < table) (htableSlope : tableSlope ≠ 0) :
    wallDrift step (gain * place ^ (more + 2)) (gain * (more + 2) * place ^ (more + 1))
        (gain * (more + 2) * (more + 1) * place ^ more) table tableSlope tableBend / place ^ more =
      step ^ 2 / 2 * (gain * (more + 2) ^ 2 * ((gain * place ^ (more + 2) + table) *
        tableSlope ^ 2 * (tableBend - gain * (more + 2) * (more + 1) * place ^ more)) /
          (table * ((gain * (more + 2) * place ^ (more + 1)) ^ 2 + tableSlope ^ 2) ^ 2)) := by
  have hwall : 0 < (gain * (more + 2) * place ^ (more + 1)) ^ 2 + tableSlope ^ 2 := by positivity
  have hslope : (gain * (more + 2) * place ^ (more + 1)) ^ 2 =
      gain * (more + 2) ^ 2 * place ^ more * (gain * place ^ (more + 2)) := by ring
  rw [wallDrift]
  set below := ((gain * (more + 2) * place ^ (more + 1)) ^ 2 + tableSlope ^ 2) ^ 2 with hbelow
  have hbelowPos : 0 < below := by positivity
  rw [hslope]
  field_simp

/-- **A small clock's rate goes as `place ^ more`**, the power `1 − 2 / (more + 2)` of its size. -/
theorem tendsto_wallDrift_power {step gain table tableSlope tableBend : ℝ} (more : ℕ)
    (hgain : 0 < gain) (htable : 0 < table) (htableSlope : tableSlope ≠ 0) :
    Tendsto (fun place => wallDrift step (gain * place ^ (more + 2))
      (gain * (more + 2) * place ^ (more + 1)) (gain * (more + 2) * (more + 1) * place ^ more) table
        tableSlope tableBend / place ^ more) (𝓝[>] 0)
      (𝓝 (step ^ 2 / 2 * (gain * (more + 2) ^ 2 *
        (tableBend - gain * (more + 2) * (more + 1) * 0 ^ more) / tableSlope ^ 2))) := by
  have hcontinuous : ContinuousAt (fun place : ℝ => step ^ 2 / 2 * (gain * (more + 2) ^ 2 *
      ((gain * place ^ (more + 2) + table) * tableSlope ^ 2 *
        (tableBend - gain * (more + 2) * (more + 1) * place ^ more)) /
          (table * ((gain * (more + 2) * place ^ (more + 1)) ^ 2 + tableSlope ^ 2) ^ 2))) 0 :=
    continuousAt_const.mul (ContinuousAt.div (by fun_prop) (by fun_prop) (by positivity))
  refine ((hcontinuous.tendsto.mono_left nhdsWithin_le_nhds).congr' ?_).trans_eq ?_
  · filter_upwards [self_mem_nhdsWithin] with place hplace
    exact (wallDrift_power more hgain hplace htable htableSlope).symm
  · congr 1
    simp only [ne_eq, Nat.add_eq_zero_iff, OfNat.ofNat_ne_zero, one_ne_zero, and_false,
      not_false_eq_true, zero_pow, mul_zero, zero_add]
    field_simp

/-- **No number of factors gives the law of the share.** Beyond two factors, and with a table that
bends up, the rate over the clock's share of the margin grows without bound as the clock goes to 0.
-/
theorem tendsto_wallDrift_over_share {step gain table tableSlope tableBend : ℝ} (more : ℕ)
    (hmore : more ≠ 0) (hstep : step ≠ 0) (hgain : 0 < gain) (htable : 0 < table)
    (htableSlope : tableSlope ≠ 0) (htableBend : 0 < tableBend) :
    Tendsto (fun place => wallDrift step (gain * place ^ (more + 2))
      (gain * (more + 2) * place ^ (more + 1)) (gain * (more + 2) * (more + 1) * place ^ more) table
        tableSlope tableBend / (gain * place ^ (more + 2) / (gain * place ^ (more + 2) + table)))
      (𝓝[>] 0) atTop := by
  have hlimit := tendsto_wallDrift_power (step := step) (tableBend := tableBend) more hgain htable
    htableSlope
  have hpositive : 0 < step ^ 2 / 2 * (gain * (more + 2) ^ 2 *
      (tableBend - gain * (more + 2) * (more + 1) * 0 ^ more) / tableSlope ^ 2) := by
    rw [zero_pow hmore, mul_zero, sub_zero]
    positivity
  have hsquare : Tendsto (fun place : ℝ => place ^ 2) (𝓝[>] 0) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
    · simpa using ((continuous_pow 2).tendsto (0 : ℝ)).mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with place hplace
      exact pow_pos hplace 2
  have hsum : Tendsto (fun place : ℝ => (gain * place ^ (more + 2) + table) / gain) (𝓝[>] 0)
      (𝓝 (table / gain)) := by
    have : ContinuousAt (fun place : ℝ => (gain * place ^ (more + 2) + table) / gain) 0 := by
      fun_prop
    simpa using this.tendsto.mono_left nhdsWithin_le_nhds
  have hall := (hlimit.mul hsum).pos_mul_atTop (by positivity)
    (tendsto_inv_nhdsGT_zero.comp hsquare)
  refine hall.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with place hplace
  have hplacePos : 0 < place := hplace
  have hbelow : 0 < gain * place ^ (more + 2) + table := by positivity
  simp only [Function.comp_apply]
  field_simp
  ring

/-- A clock of four factors, beside a table of the size, slope and bend 1. -/
example : Tendsto (fun place : ℝ => wallDrift (1 / 10) (1 * place ^ (2 + 2))
    (1 * ((2 : ℕ) + 2) * place ^ (2 + 1)) (1 * ((2 : ℕ) + 2) * ((2 : ℕ) + 1) * place ^ 2) 1 1 1 /
      (1 * place ^ (2 + 2) / (1 * place ^ (2 + 2) + 1))) (𝓝[>] 0) atTop :=
  tendsto_wallDrift_over_share 2 two_ne_zero (by norm_num) one_pos one_pos one_ne_zero one_pos

example := tendsto_wallDrift_power (step := 1 / 10) (tableBend := 1) 2 (one_pos (α := ℝ)) one_pos
  (one_ne_zero (α := ℝ))

example := wallDrift_power (step := 1 / 10) (tableBend := 1) 2 (one_pos (α := ℝ)) (two_pos (α := ℝ))
  one_pos (one_ne_zero (α := ℝ))

end Transformer.TwoBases
