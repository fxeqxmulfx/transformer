module

public import Transformer.TwoBases.SelfFedWall
public import Transformer.TwoBases.Valley
public import Mathlib.Analysis.SpecialFunctions.Sqrt

/-!
# The drift of the balance on a road with walls

Source: `experiments/capri_milli_mixed/README.md`, §§ *Where the square comes from* and *What makes
the clock grow by its share*. `SelfFedWall.lean` has the wall and how it changes along the road, and
`Valley.lean` the error at rest under noisy steps of a fixed size. Together:

* `balance_drift`: one update moves the log of the clock over the table by `wallDrift` on the mean.
* `wallDrift_pos_iff`: the clock gains where its part bends less than the table's.
* `wallDrift_fixedMobility`: if a step moves the log of each part by a fixed amount, that is the
  clock's share of the margin times `step² · mobility / 2`, times `overShare`, which is 1 at a small
  clock. So the clock grows by its own share, from the loss and the steps alone.
* `hasDerivAt_balance_rate`: noise along the road, which `Valley.lean` leaves out, adds to that
  drift a part of itself, so it raises the gain and leaves the law.
* `wallDrift_twoFactors`: if each part is a product of two equal factors, the drift does not go to 0
  with the clock, and is no law of the share.

`SelfFedWallShare.lean` reads the first case against the runs.
-/

@[expose] public section

namespace Transformer.TwoBases

open MeasureTheory

/-- What an update moves the log of the clock over the table by, from the sizes, slopes and bends of
the two parts. -/
noncomputable def wallDrift (step clock clockSlope clockBend table tableSlope tableBend : ℝ) : ℝ :=
  step ^ 2 / 2 * ((clock + table) * (clockSlope ^ 2 * tableSlope ^ 2) * (tableBend - clockBend) /
    (clock * table * (clockSlope ^ 2 + tableSlope ^ 2) ^ 2))

/-- **The drift of the balance.** Let the wall be `steep · (clockSlope² + tableSlope²)`, as
`hasDerivAt_slope_across` has it, and the error across the road at rest under steps of the size
`step` over the root mean square of a noisy gradient. The mean gradient along the road is half the
error's mean square times what the wall changes by (`hasDerivAt_wall_along`), and the balance goes
by it as in `hasDerivAt_balance_along`. Then `steep`, the noise and the gradient's size cancel.

This is the mean move at one place, to the second order in the error. It says nothing of a loss
without a margin of rest, and nothing of momentum. -/
theorem balance_drift {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {error draw : Ω → ℝ}
    (herror : MemLp error 2 μ) (hdraw : MemLp draw 2 μ) (hapart : ∫ ω, error ω * draw ω ∂μ = 0)
    (hunit : ∫ ω, draw ω ^ 2 ∂μ = 1)
    {steep noise step size clock clockSlope clockBend table tableSlope tableBend : ℝ}
    (hsteep : 0 < steep) (hslopes : 0 < clockSlope ^ 2 + tableSlope ^ 2) (hstep : 0 < step)
    (hsize : 0 < size) (hmean : size ^ 2 = (steep * (clockSlope ^ 2 + tableSlope ^ 2)) ^ 2 *
      ∫ ω, error ω ^ 2 ∂μ + noise ^ 2)
    (hrest : ∫ ω, (error ω - step * ((steep * (clockSlope ^ 2 + tableSlope ^ 2) * error ω +
      noise * draw ω) / size)) ^ 2 ∂μ = ∫ ω, error ω ^ 2 ∂μ) :
    clockSlope * tableSlope * (clock + table) /
        (clock * table * √(clockSlope ^ 2 + tableSlope ^ 2)) *
      -(step * (steep * (2 * clockSlope * tableSlope * (clockBend - tableBend)) /
        √(clockSlope ^ 2 + tableSlope ^ 2) * (∫ ω, error ω ^ 2 ∂μ) / 2 / size)) =
      wallDrift step clock clockSlope clockBend table tableSlope tableBend := by
  have hwall : 0 < steep * (clockSlope ^ 2 + tableSlope ^ 2) := mul_pos hsteep hslopes
  have hbalance := (atRest_iff herror hdraw hapart hunit hsize hstep hmean).mp hrest
  rw [drift_atRest hwall.ne' hsize.ne' hbalance, wallDrift]
  set slopes := clockSlope ^ 2 + tableSlope ^ 2
  have hroot : √slopes ^ 2 = slopes := Real.sq_sqrt hslopes.le
  have hrootPos : 0 < √slopes := Real.sqrt_pos.mpr hslopes
  calc _ = step ^ 2 / 2 * ((clock + table) * (clockSlope ^ 2 * tableSlope ^ 2) *
        (tableBend - clockBend) / (clock * table * (√slopes ^ 2 * slopes))) := by
        field_simp
        ring
    _ = _ := by rw [hroot, sq slopes]

/-- **The part that bends less wins.** -/
theorem wallDrift_pos_iff {step clock clockSlope clockBend table tableSlope tableBend : ℝ}
    (hstep : step ≠ 0) (hclock : 0 < clock) (htable : 0 < table) (hclockSlope : clockSlope ≠ 0)
    (htableSlope : tableSlope ≠ 0) :
    0 < wallDrift step clock clockSlope clockBend table tableSlope tableBend ↔
      clockBend < tableBend := by
  have hone : 0 < step ^ 2 / 2 := by positivity
  have htwo : 0 < (clock + table) * (clockSlope ^ 2 * tableSlope ^ 2) := by positivity
  have hthree : 0 < clock * table * (clockSlope ^ 2 + tableSlope ^ 2) ^ 2 := by positivity
  rw [wallDrift, mul_pos_iff_of_pos_left hone, div_pos_iff_of_pos_right hthree,
    mul_pos_iff_of_pos_left htwo, sub_pos]

/-- What the rate over the share of a clock is against that of a small one: `ratio` is the mobility
of the clock's log over that of the table's. -/
noncomputable def overShare (ratio share : ℝ) : ℝ :=
  (1 - share) * (1 - (1 + ratio) * share) / (ratio * share ^ 2 + (1 - share) ^ 2) ^ 2

/-- A part whose log a step moves by a fixed amount has these slopes and bends. -/
theorem hasDerivAt_fixedMobility (root place : ℝ) :
    HasDerivAt (fun place => Real.exp (root * place)) (root * Real.exp (root * place)) place ∧
      HasDerivAt (fun place => root * Real.exp (root * place)) (root ^ 2 * Real.exp (root * place))
        place := by
  have h : HasDerivAt (fun place => Real.exp (root * place)) (root * Real.exp (root * place))
      place := (hasDerivAt_const_mul root).exp.congr_deriv (mul_comm _ _)
  exact ⟨h, (h.const_mul root).congr_deriv (by ring)⟩

/-- **The clock grows by its own share**, if a step moves the log of the clock and that of the table
by fixed amounts, `clockRoot` and `tableRoot` for a step of 1. The gain of a small clock is half the
square of what a step moves its log by; the loss, the noise, the margin and the table are not in it.
-/
theorem wallDrift_fixedMobility {step clock table clockRoot tableRoot : ℝ} (hclock : 0 < clock)
    (htable : 0 < table) (htableRoot : tableRoot ≠ 0) :
    wallDrift step clock (clockRoot * clock) (clockRoot ^ 2 * clock) table (tableRoot * table)
        (tableRoot ^ 2 * table) =
      (step * clockRoot) ^ 2 / 2 * (clock / (clock + table)) *
        overShare ((clockRoot / tableRoot) ^ 2) (clock / (clock + table)) := by
  have hsum : clock + table ≠ 0 := by positivity
  have hwall : 0 < clockRoot ^ 2 * clock ^ 2 + tableRoot ^ 2 * table ^ 2 := by positivity
  have hrest : 1 - clock / (clock + table) = table / (clock + table) := by
    field_simp
    ring
  have hover : overShare ((clockRoot / tableRoot) ^ 2) (clock / (clock + table)) =
      (clock + table) ^ 2 * table * tableRoot ^ 2 *
        (tableRoot ^ 2 * table - clockRoot ^ 2 * clock) /
          (clockRoot ^ 2 * clock ^ 2 + tableRoot ^ 2 * table ^ 2) ^ 2 := by
    have hlast : 1 - (1 + (clockRoot / tableRoot) ^ 2) * (clock / (clock + table)) =
        (tableRoot ^ 2 * table - clockRoot ^ 2 * clock) / (tableRoot ^ 2 * (clock + table)) := by
      field_simp
      ring
    have hbelow : (clockRoot / tableRoot) ^ 2 * (clock / (clock + table)) ^ 2 +
        (table / (clock + table)) ^ 2 = (clockRoot ^ 2 * clock ^ 2 + tableRoot ^ 2 * table ^ 2) /
          (tableRoot ^ 2 * (clock + table) ^ 2) := by
      field_simp
    rw [overShare, hlast, hrest, hbelow]
    field_simp
  rw [hover, wallDrift, mul_pow, mul_pow]
  field_simp

/-- **Noise along the road only raises the gain.** With fixed mobilities the balance goes along the
road at `clockRoot · tableRoot · margin` over the root of the squares of the slopes (`slopes`, which
change as `hasDerivAt_wall_along` has it), and that rate changes by twice what `wallDrift` is for a
step of 1. So noise along the road whose mean square is a part of `step²` adds to the mean of the
balance, by half of its mean square times this change, the same part of `wallDrift`. -/
theorem hasDerivAt_balance_rate {slopes : ℝ → ℝ} {clock table clockRoot tableRoot : ℝ}
    (hclock : 0 < clock) (htable : 0 < table) (hclockRoot : clockRoot ≠ 0)
    (hzero : slopes 0 = (clockRoot * clock) ^ 2 + (tableRoot * table) ^ 2)
    (hslopes : HasDerivAt slopes (2 * (clockRoot * clock) * (tableRoot * table) *
      (clockRoot ^ 2 * clock - tableRoot ^ 2 * table) / √(slopes 0)) 0) :
    HasDerivAt (fun time => clockRoot * tableRoot * (clock + table) / √(slopes time))
      (2 * wallDrift 1 clock (clockRoot * clock) (clockRoot ^ 2 * clock) table (tableRoot * table)
        (tableRoot ^ 2 * table)) 0 := by
  have hpositive : 0 < slopes 0 := by
    rw [hzero]
    positivity
  have hroot : 0 < √(slopes 0) := Real.sqrt_pos.mpr hpositive
  refine ((hasDerivAt_const 0 _).div (hslopes.sqrt hpositive.ne') hroot.ne').congr_deriv ?_
  rw [wallDrift, ← hzero]
  calc _ = -(clockRoot * tableRoot * (clock + table)) * ((clockRoot * clock) * (tableRoot * table) *
        (clockRoot ^ 2 * clock - tableRoot ^ 2 * table)) / (√(slopes 0) ^ 2) ^ 2 := by
        field_simp
        ring
    _ = _ := by
        rw [Real.sq_sqrt hpositive.le]
        field_simp
        ring

/-- **Products of two factors give no such law**: with the gains `clockGain` and `tableGain` the
drift of a small clock goes to `step² · clockGain (tableGain − clockGain) / (2 · tableGain ·
margin)` and not to 0 (`tendsto_wallDrift_twoFactors`). (Two equal factors `x` move together by `√2`
for a step of 1, so their place is `√2 x`.) -/
theorem wallDrift_twoFactors {step clockGain tableGain first second : ℝ}
    (hclockGain : 0 < clockGain) (htableGain : 0 < tableGain) (hfirst : first ≠ 0)
    (hsecond : second ≠ 0) :
    wallDrift step (clockGain * first ^ 2 / 2) (clockGain * first) clockGain
        (tableGain * second ^ 2 / 2) (tableGain * second) tableGain =
      step ^ 2 * (clockGain * tableGain * (tableGain - clockGain)) *
        (clockGain * first ^ 2 / 2 + tableGain * second ^ 2 / 2) /
          (2 * (clockGain * (clockGain * first ^ 2 / 2) +
            tableGain * (tableGain * second ^ 2 / 2)) ^ 2) := by
  have hwall : 0 < clockGain ^ 2 * first ^ 2 + tableGain ^ 2 * second ^ 2 := by positivity
  rw [wallDrift]
  field_simp

/-- An error of 1 and a fair coin of noise 4, on the wall `3 = 3 / 2 · (1 + 1)` of a clock and a
table of the size 1 and the slope 1, the table bending twice as much. -/
example : (1 : ℝ) * 1 * (1 + 1) / (1 * 1 * √(1 ^ 2 + 1 ^ 2)) *
    -(6 / 5 * (3 / 2 * (2 * 1 * 1 * (1 - 2)) / √(1 ^ 2 + 1 ^ 2) *
      (∫ _, (1 : ℝ) ^ 2 ∂coin) / 2 / 5)) = wallDrift (6 / 5) 1 1 1 1 1 2 :=
  balance_drift (error := fun _ => 1) (draw := side) .of_discrete .of_discrete
    (by rw [integral_coin]; norm_num [side]) (by rw [integral_coin]; norm_num [side]) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (noise := 4) (by rw [integral_coin]; norm_num)
    (by rw [integral_coin, integral_coin]; norm_num [side])

/-- A clock of a third of the margin, whose log is a third as mobile as that of the table. -/
example := wallDrift_fixedMobility (step := 1 / 10) (clock := 1) (table := 2) (clockRoot := 1)
  (tableRoot := 3) one_pos two_pos (by norm_num)

example := wallDrift_twoFactors (step := 1 / 10) (clockGain := 1) (tableGain := 2) (first := 1)
  (second := 1) one_pos two_pos one_ne_zero one_ne_zero

example := hasDerivAt_balance_rate (slopes := fun time => 13 + 60 / √13 * time) (clock := 1)
  (table := 1) (clockRoot := 3) (tableRoot := 2) one_pos one_pos three_ne_zero (by norm_num)
  (((hasDerivAt_const_mul (60 / √13)).const_add 13).congr_deriv (by norm_num))

example : 0 < wallDrift (6 / 5) 1 1 1 1 1 2 :=
  (wallDrift_pos_iff (by norm_num) one_pos one_pos one_ne_zero one_ne_zero).mpr one_lt_two

end Transformer.TwoBases
