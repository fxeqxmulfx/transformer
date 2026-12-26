module

public import Transformer.TwoBases.SelfFedWallDrift

/-!
# Noise along the road leaves the drift as it is

Source: `experiments/capri_milli_mixed/README.md`, § *Where the square comes from*. `Valley.lean`
and `SelfFedWallDrift.lean` put all noise across the road. Here a part of it goes along the road,
and the steps have the same size as before, as the optimizer sees to that.

* `wall_mul_atRest`: then less of a step goes against the wall, and the error at rest is smaller by
  the part of the step's mean square that goes along the road. So is the push of the wall.
* `hasDerivAt_balance_rate`: the noise along the road moves the balance on the mean as well, since
  the balance goes at a rate that changes along the road, by twice the drift of a step of 1.
* `balance_drift_along`: the second makes up for the first exactly, so the drift is `wallDrift`
  however the noise is split. More noise along the road does not hasten the clock.

This is for parts whose logs a step moves by fixed amounts and one denominator for the whole
gradient.
-/

@[expose] public section

namespace Transformer.TwoBases

open MeasureTheory

/-- **How the balance's rate changes along the road.** With fixed mobilities the balance goes along
the road at `clockRoot · tableRoot · margin` over the root of the squares of the slopes (`slopes`,
which change as `hasDerivAt_wall_along` has it), and that rate changes by twice what `wallDrift` is
for a step of 1. A draw along the road with the mean square `part` then moves the balance on the
mean by half of `part` times this. -/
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

section Along

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {error draw : Ω → ℝ}
  (herror : MemLp error 2 μ) (hdraw : MemLp draw 2 μ) (hapart : ∫ ω, error ω * draw ω ∂μ = 0)
  (hunit : ∫ ω, draw ω ^ 2 ∂μ = 1)

include herror hdraw hapart hunit

/-- **The error at rest** when the noise `along` the road is a part of the gradient's size. Without
it this is `atRest_iff`. -/
theorem wall_mul_atRest {wall noise along step size : ℝ} (hsize : 0 < size) (hstep : step ≠ 0)
    (hmean : size ^ 2 = wall ^ 2 * ∫ ω, error ω ^ 2 ∂μ + noise ^ 2 + along ^ 2)
    (hrest : ∫ ω, (error ω - step * ((wall * error ω + noise * draw ω) / size)) ^ 2 ∂μ =
      ∫ ω, error ω ^ 2 ∂μ) :
    wall * ∫ ω, error ω ^ 2 ∂μ = (1 - (along / size) ^ 2) * (step * size / 2) := by
  have hform := integral_combination_sq herror hdraw hapart hunit (1 - step * wall / size)
    (-(step * noise / size))
  rw [show (fun ω => ((1 - step * wall / size) * error ω + -(step * noise / size) * draw ω) ^ 2) =
    fun ω => (error ω - step * ((wall * error ω + noise * draw ω) / size)) ^ 2 from
      funext fun ω => by ring, hrest] at hform
  field_simp at hform ⊢
  refine mul_left_cancel₀ hstep ?_
  linear_combination hform - step ^ 2 * hmean

/-- **However the noise is split between the wall and the road, the drift is `wallDrift`**, for
steps of one size. The first term is the push of the wall, as in `balance_drift`, and the second
what the noise along the road adds by `hasDerivAt_balance_rate`. -/
theorem balance_drift_along {steep noise along step size clock table clockRoot tableRoot : ℝ}
    (hsteep : 0 < steep) (hclock : 0 < clock) (htable : 0 < table) (hclockRoot : clockRoot ≠ 0)
    (hstep : step ≠ 0) (hsize : 0 < size)
    (hmean : size ^ 2 = (steep * ((clockRoot * clock) ^ 2 + (tableRoot * table) ^ 2)) ^ 2 *
      ∫ ω, error ω ^ 2 ∂μ + noise ^ 2 + along ^ 2)
    (hrest : ∫ ω, (error ω - step * ((steep * ((clockRoot * clock) ^ 2 + (tableRoot * table) ^ 2) *
      error ω + noise * draw ω) / size)) ^ 2 ∂μ = ∫ ω, error ω ^ 2 ∂μ) :
    clockRoot * tableRoot * (clock + table) / √((clockRoot * clock) ^ 2 + (tableRoot * table) ^ 2) *
        -(step * (steep * (2 * (clockRoot * clock) * (tableRoot * table) *
          (clockRoot ^ 2 * clock - tableRoot ^ 2 * table)) /
            √((clockRoot * clock) ^ 2 + (tableRoot * table) ^ 2) *
              (∫ ω, error ω ^ 2 ∂μ) / 2 / size)) +
      (step * along / size) ^ 2 / 2 * (2 * wallDrift 1 clock (clockRoot * clock)
        (clockRoot ^ 2 * clock) table (tableRoot * table) (tableRoot ^ 2 * table)) =
      wallDrift step clock (clockRoot * clock) (clockRoot ^ 2 * clock) table (tableRoot * table)
        (tableRoot ^ 2 * table) := by
  have hslopes : 0 < (clockRoot * clock) ^ 2 + (tableRoot * table) ^ 2 := by positivity
  have hwall := wall_mul_atRest herror hdraw hapart hunit hsize hstep hmean hrest
  set slopes := (clockRoot * clock) ^ 2 + (tableRoot * table) ^ 2 with hslopesDef
  set meanSquare := ∫ ω, error ω ^ 2 ∂μ
  have hsquare : meanSquare = (1 - (along / size) ^ 2) * (step * size / 2) / (steep * slopes) := by
    rw [← hwall, mul_div_cancel_left₀ _ (mul_pos hsteep hslopes).ne']
  have hroot : √slopes ^ 2 = slopes := Real.sq_sqrt hslopes.le
  have hrootPos : 0 < √slopes := Real.sqrt_pos.mpr hslopes
  have hpush : clockRoot * tableRoot * (clock + table) / √slopes *
      -(step * (steep * (2 * (clockRoot * clock) * (tableRoot * table) *
        (clockRoot ^ 2 * clock - tableRoot ^ 2 * table)) / √slopes * meanSquare / 2 / size)) =
      (1 - (along / size) ^ 2) * wallDrift step clock (clockRoot * clock) (clockRoot ^ 2 * clock)
        table (tableRoot * table) (tableRoot ^ 2 * table) := by
    calc _ = (1 - (along / size) ^ 2) * (step ^ 2 / 2 * ((clock + table) *
          ((clockRoot * clock) ^ 2 * (tableRoot * table) ^ 2) *
            (tableRoot ^ 2 * table - clockRoot ^ 2 * clock) /
              (clock * table * (√slopes ^ 2 * slopes)))) := by
          rw [hsquare]
          field_simp
          ring
      _ = _ := by rw [hroot, wallDrift, ← hslopesDef, sq slopes]
  rw [hpush, wallDrift, wallDrift]
  field_simp
  ring

end Along

/-- An error of 1 and a fair coin, on a wall of `3 / 5 · (1 + 4)` with a noise of 4: with a noise of
12 along the road the gradient's size is 13 in place of 5, and the error is at rest under steps of
`78 / 25`. -/
example := balance_drift_along (μ := coin) (error := fun _ => 1) (draw := side) (steep := 3 / 5)
  (noise := 4) (along := 12) (step := 78 / 25) (size := 13) (clock := 1) (table := 1)
  (clockRoot := 1) (tableRoot := 2) .of_discrete .of_discrete
  (by rw [integral_coin]; norm_num [side])
  (by rw [integral_coin]; norm_num [side]) (by norm_num) one_pos one_pos one_ne_zero (by norm_num)
  (by norm_num) (by rw [integral_coin]; norm_num)
  (by rw [integral_coin, integral_coin]; norm_num [side])

example := hasDerivAt_balance_rate (slopes := fun time => 13 + 60 / √13 * time) (clock := 1)
  (table := 1) (clockRoot := 3) (tableRoot := 2) one_pos one_pos three_ne_zero (by norm_num)
  (((hasDerivAt_const_mul (60 / √13)).const_add 13).congr_deriv (by norm_num))

end Transformer.TwoBases
