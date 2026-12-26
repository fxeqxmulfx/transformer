module

public import Transformer.TwoBases.Valley
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.LinearCombination

/-!
# What noisy steps move the clock and the table by, whatever divides the gradients

Source: `experiments/capri_milli_mixed/README.md`, § *Where the square comes from*, for a clock and
a table that give the margin of a seen pair together, `clock + table`, and a loss that holds it from
both sides. `Valley.lean` divides the whole gradient by one number. AdamW divides that of each
weight by its own root mean square, and the runs have thousands of pairs under one clock. So here
the two parts have any two rates, and the pull of the pairs on the clock is another draw than that
of one pair on its entry.

* `IsAtRest.integral_mul`: a weight whose place about the road is at rest lies with the pull against
  it, by half of what its step adds.
* `integral_change_of_rest`: then the mean of a function of the weight changes by its slope times
  the mean move. What its bend adds is made up for.
* `integral_noisyMove`: the mean move itself, to the second order. The loss's mean slope gives a
  first power of the rate, and the bend of the part a square.
* `balance_of_moves`: the mean slope is what keeps the margin. Put in, the log of the clock over the
  table moves by a number in which only the slopes, the bends, the rates and the noise are left.

`SelfFedCoins.lean` has the noise of a mean over many pairs, and an instance to try this on.
`SelfFedOwn.lean` puts the denominators of AdamW in, and `SelfFedWallMany.lean` one for all weights.
Momentum is left out, a denominator is an exact root mean square, and it is all to the second order
in the error at one place of the road.
-/

@[expose] public section

namespace Transformer.TwoBases

open MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

section Weight

variable {error pull : Ω → ℝ} {rate slope : ℝ}

/-- The place of a weight about the road is at rest under steps of `rate` times a pull: both are 0
on the mean, and a step leaves the mean square of the place. -/
structure IsAtRest (μ : Measure Ω) (error pull : Ω → ℝ) (rate : ℝ) : Prop where
  memLp_error : MemLp error 2 μ
  memLp_pull : MemLp pull 2 μ
  integral_error : ∫ ω, error ω ∂μ = 0
  integral_pull : ∫ ω, pull ω ∂μ = 0
  rest : ∫ ω, (error ω - rate * pull ω) ^ 2 ∂μ = ∫ ω, error ω ^ 2 ∂μ

/-- **Rest**: error and pull go together by half of what the step adds. -/
theorem IsAtRest.integral_mul (h : IsAtRest μ error pull rate) (hrate : rate ≠ 0) :
    ∫ ω, error ω * pull ω ∂μ = rate * (∫ ω, pull ω ^ 2 ∂μ) / 2 := by
  have hcross : Integrable (fun ω => 2 * rate * (error ω * pull ω)) μ :=
    (h.memLp_error.integrable_mul h.memLp_pull).const_mul _
  have hform : ∫ ω, (error ω - rate * pull ω) ^ 2 ∂μ = ∫ ω, error ω ^ 2 ∂μ -
      2 * rate * ∫ ω, error ω * pull ω ∂μ + rate ^ 2 * ∫ ω, pull ω ^ 2 ∂μ := by
    have hdifference : Integrable (fun ω => error ω ^ 2 - 2 * rate * (error ω * pull ω)) μ :=
      h.memLp_error.integrable_sq.sub hcross
    rw [← integral_const_mul, ← integral_const_mul,
      ← integral_sub h.memLp_error.integrable_sq hcross,
      ← integral_add hdifference (h.memLp_pull.integrable_sq.const_mul _)]
    exact integral_congr_ae (.of_forall fun ω => by ring)
  have hrest := h.rest
  rw [hform] at hrest
  refine mul_left_cancel₀ (mul_ne_zero two_ne_zero hrate) ?_
  linarith

/-- **At rest a bend adds nothing.** The mean of `slope · x + bend / 2 · x²` over the places `x` of
a weight, after any step that leaves their mean square: it changes by the slope times the mean step.
So the margin, and the log of a part, go by the mean moves of the weights alone. -/
theorem integral_change_of_rest [IsFiniteMeasure μ] {step : Ω → ℝ} (herror : MemLp error 2 μ)
    (hstep : MemLp step 2 μ) (hrest : ∫ ω, (error ω + step ω) ^ 2 ∂μ = ∫ ω, error ω ^ 2 ∂μ)
    (slope bend : ℝ) :
    ∫ ω, (slope * (error ω + step ω) + bend / 2 * (error ω + step ω) ^ 2) ∂μ -
      ∫ ω, (slope * error ω + bend / 2 * error ω ^ 2) ∂μ = slope * ∫ ω, step ω ∂μ := by
  have hone : Integrable error μ := herror.integrable one_le_two
  have htwo : Integrable step μ := hstep.integrable one_le_two
  have hsum : Integrable (fun ω => slope * (error ω + step ω)) μ := (hone.add htwo).const_mul _
  have hbend : Integrable (fun ω => bend / 2 * (error ω + step ω) ^ 2) μ :=
    (herror.add hstep).integrable_sq.const_mul _
  rw [integral_add hsum hbend, integral_add (hone.const_mul _) (herror.integrable_sq.const_mul _),
    integral_const_mul, integral_const_mul, integral_const_mul, integral_const_mul, hrest,
    integral_add hone htwo]
  ring

/-- A step against the gradient of a weight: the slope of the loss, `rest` on the mean and `pull`
about it, times the slope of the weight's own part, which bends with the error. -/
def noisyMove (rate slope bend rest error pull : ℝ) : ℝ :=
  -(rate * ((slope + bend * error) * (rest + pull)))

/-- **The mean move of a weight.** -/
theorem integral_noisyMove [IsProbabilityMeasure μ] (h : IsAtRest μ error pull (rate * slope))
    (hrate : rate ≠ 0) (hslope : slope ≠ 0) (bend rest : ℝ) :
    ∫ ω, noisyMove rate slope bend rest (error ω) (pull ω) ∂μ =
      -(rate * slope * rest) - rate ^ 2 * slope * bend * (∫ ω, pull ω ^ 2 ∂μ) / 2 := by
  have hone : Integrable error μ := h.memLp_error.integrable one_le_two
  have htwo : Integrable pull μ := h.memLp_pull.integrable one_le_two
  have hcross : Integrable (fun ω => error ω * pull ω) μ :=
    h.memLp_error.integrable_mul h.memLp_pull
  have hfirst : Integrable (fun ω => rate * slope * rest + rate * slope * pull ω) μ :=
    (integrable_const _).add (htwo.const_mul _)
  have hsecond : Integrable (fun ω => rate * slope * rest + rate * slope * pull ω +
      rate * bend * rest * error ω) μ := hfirst.add (hone.const_mul _)
  have hform : (fun ω => noisyMove rate slope bend rest (error ω) (pull ω)) = fun ω =>
      -(rate * slope * rest + rate * slope * pull ω + rate * bend * rest * error ω +
        rate * bend * (error ω * pull ω)) := by
    funext ω
    rw [noisyMove]
    ring
  rw [hform, integral_neg, integral_add hsecond (hcross.const_mul _),
    integral_add hfirst (hone.const_mul _), integral_add (integrable_const _) (htwo.const_mul _),
    integral_const, integral_const_mul, integral_const_mul, integral_const_mul, h.integral_error,
    h.integral_pull, h.integral_mul (mul_ne_zero hrate hslope)]
  simp
  ring

end Weight

/-- **The balance.** The clock and the table move by `integral_noisyMove` at the rates `clockRate`
and `tableRate` under pulls of the mean squares `clockNoise` and `tableNoise`, and the mean slope
`rest` of the loss is such that the margin stays. -/
theorem balance_of_moves {clock clockSlope clockBend clockRate clockNoise clockMove table tableSlope
    tableBend tableRate tableNoise tableMove rest : ℝ} (hclock : clock ≠ 0) (htable : table ≠ 0)
    (hwall : clockRate * clockSlope ^ 2 + tableRate * tableSlope ^ 2 ≠ 0)
    (hclockMove : clockMove = -(clockRate * clockSlope * rest) -
      clockRate ^ 2 * clockSlope * clockBend * clockNoise / 2)
    (htableMove : tableMove = -(tableRate * tableSlope * rest) -
      tableRate ^ 2 * tableSlope * tableBend * tableNoise / 2)
    (hmargin : clockSlope * clockMove + tableSlope * tableMove = 0) :
    clockSlope / clock * clockMove - tableSlope / table * tableMove =
      (clock + table) * (clockRate * tableRate * clockSlope ^ 2 * tableSlope ^ 2) *
        (tableRate * tableBend * tableNoise - clockRate * clockBend * clockNoise) /
          (2 * (clock * table) * (clockRate * clockSlope ^ 2 + tableRate * tableSlope ^ 2)) := by
  set wall := clockRate * clockSlope ^ 2 + tableRate * tableSlope ^ 2 with hwallDef
  -- What the clock's move gives the margin, freed from the mean slope.
  have hgives : clockSlope * clockMove * (2 * wall) =
      clockRate * tableRate * clockSlope ^ 2 * tableSlope ^ 2 *
        (tableRate * tableBend * tableNoise - clockRate * clockBend * clockNoise) := by
    rw [hclockMove, htableMove] at hmargin
    rw [hclockMove, hwallDef]
    linear_combination (2 * clockRate * clockSlope ^ 2) * hmargin
  have htakes : tableSlope * tableMove = -(clockSlope * clockMove) := by linarith
  calc clockSlope / clock * clockMove - tableSlope / table * tableMove
      = clockSlope * clockMove / clock - tableSlope * tableMove / table := by ring
    _ = (clock + table) * (clockSlope * clockMove * (2 * wall)) / (2 * (clock * table) * wall) := by
        rw [htakes]
        field_simp
        ring
    _ = _ := by rw [hgives, mul_assoc (clock + table)]

end Transformer.TwoBases
