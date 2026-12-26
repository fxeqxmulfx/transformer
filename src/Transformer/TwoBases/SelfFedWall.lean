module

public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# On a road with walls the part that bends less wins

Source: `experiments/capri_milli_mixed/README.md`, §§ *Where the square comes from* and *Why the
switch is so sharp*: noisy steps of a fixed size go to where the walls of the road are less steep
(`Valley.lean`), and if the steepness goes by a power of the table's share, the clock grows by its
own share (`drift_shareWall`). Whether it does was open. Here the steepness is worked out.

One seen pair has the margin `clock first + table second`, any functions of two places in the
weights, in which a step has a fixed size. The loss is any function of the margin that rests at one
margin, with walls on both sides. The road is where the margin rests. A clock that many entries of a
table share has another road (`SelfFedWallMany.lean`).

* `hasDerivAt_loss_across`, `hasDerivAt_slope_across`: straight across the road the loss bends by
  `steep · (clockSlope² + tableSlope²)`, `steep` its own bend at the margin of rest: the wall.
* `hasDerivAt_margin_along`, `hasDerivAt_wall_along`, `hasDerivAt_balance_along`: how the margin,
  the wall and the log of the clock over the table change along the road.

`SelfFedWallDrift.lean` puts the error of `Valley.lean` on this wall: one update then moves that log
on the mean by `wallDrift`, in which neither the steepness of the loss nor the noise is left, and
the clock gains exactly where its part bends less than the table's. That is for one denominator over
the whole gradient; `SelfFedOwn.lean` has one for each weight, as AdamW does. `SelfFedPrice.lean`
has a cross-entropy with such a margin of rest.

The labels of the runs are all right, and what holds their margins from above is not known. The road
is taken to the second order across it, as in `Valley.lean`, and momentum is left out.
-/

@[expose] public section

namespace Transformer.TwoBases

section Road

variable {loss lossSlope clock clockSlope table tableSlope : ℝ → ℝ}
  {steep clockBend tableBend first second : ℝ}
  (hclock : ∀ place, HasDerivAt clock (clockSlope place) place)
  (htable : ∀ place, HasDerivAt table (tableSlope place) place)

/-- A place that moves on a line. -/
private lemma hasDerivAt_line (start speed time : ℝ) :
    HasDerivAt (fun time => start + speed * time) speed time :=
  (hasDerivAt_const_mul speed).const_add start

include hclock htable

/-- The slope of the loss on a line through the place `(first, second)`. -/
theorem hasDerivAt_loss_across (hloss : ∀ margin, HasDerivAt loss (lossSlope margin) margin)
    (one two time : ℝ) : HasDerivAt
      (fun time => loss (clock (first + one * time) + table (second + two * time)))
      (lossSlope (clock (first + one * time) + table (second + two * time)) *
        (clockSlope (first + one * time) * one + tableSlope (second + two * time) * two)) time :=
  (hloss _).comp time (((hclock _).comp time (hasDerivAt_line first one time)).add
    ((htable _).comp time (hasDerivAt_line second two time)))

/-- **The wall**: at a margin of rest that slope changes at `steep · (clockSlope · one + tableSlope
· two)²`. Straight across the road, along the slopes of the margin, that is `steep` times the sum of
their squares. -/
theorem hasDerivAt_slope_across (hrest : lossSlope (clock first + table second) = 0)
    (hsteep : HasDerivAt lossSlope steep (clock first + table second))
    (hclockBend : HasDerivAt clockSlope clockBend first)
    (htableBend : HasDerivAt tableSlope tableBend second) (one two : ℝ) : HasDerivAt
      (fun time => lossSlope (clock (first + one * time) + table (second + two * time)) *
        (clockSlope (first + one * time) * one + tableSlope (second + two * time) * two))
      (steep * (clockSlope first * one + tableSlope second * two) ^ 2) 0 := by
  have hone := hasDerivAt_line first one 0
  have htwo := hasDerivAt_line second two 0
  have hmargin := ((hclock (first + one * 0)).comp 0 hone).add
    ((htable (second + two * 0)).comp 0 htwo)
  simp only [mul_zero, add_zero] at hmargin
  have houter : HasDerivAt lossSlope steep
      (((clock ∘ fun time => first + one * time) + table ∘ fun time => second + two * time) 0) := by
    simpa using hsteep
  have hbends := ((HasDerivAt.comp (0 : ℝ) (by simpa using hclockBend) hone).mul_const one).add
    ((HasDerivAt.comp (0 : ℝ) (by simpa using htableBend) htwo).mul_const two)
  refine ((houter.comp 0 hmargin).mul hbends).congr_deriv ?_
  simp [hrest]
  ring

/-- Along the road, at a right angle to the slopes, the margin stays, -/
theorem hasDerivAt_margin_along (size : ℝ) : HasDerivAt
    (fun time => clock (first + tableSlope second / size * time) +
      table (second + -(clockSlope first / size) * time)) 0 0 := by
  refine ((HasDerivAt.comp (0 : ℝ) (by simpa using hclock first)
    (hasDerivAt_line first (tableSlope second / size) 0)).add
      (HasDerivAt.comp (0 : ℝ) (by simpa using htable second)
        (hasDerivAt_line second (-(clockSlope first / size)) 0))).congr_deriv ?_
  ring

/-- and the log of the clock over the table goes by the slopes. -/
theorem hasDerivAt_balance_along (hclockPos : 0 < clock first) (htablePos : 0 < table second)
    (size : ℝ) : HasDerivAt
      (fun time => Real.log (clock (first + tableSlope second / size * time)) -
      Real.log (table (second + -(clockSlope first / size) * time)))
      (clockSlope first * tableSlope second * (clock first + table second) /
        (clock first * table second * size)) 0 := by
  have hone := HasDerivAt.comp (0 : ℝ) (by simpa using hclock first)
    (hasDerivAt_line first (tableSlope second / size) 0)
  have htwo := HasDerivAt.comp (0 : ℝ) (by simpa using htable second)
    (hasDerivAt_line second (-(clockSlope first / size)) 0)
  refine ((hone.log (by simpa using hclockPos.ne')).sub
    (htwo.log (by simpa using htablePos.ne'))).congr_deriv ?_
  simp only [Function.comp_apply, mul_zero, add_zero]
  rcases eq_or_ne size 0 with rfl | hsize
  · simp
  · field_simp
    ring

omit hclock htable in
/-- The wall changes along the road by the difference of the bends of the two parts. The steepness
of the loss itself stays, as the margin does. -/
theorem hasDerivAt_wall_along (hclockBend : HasDerivAt clockSlope clockBend first)
    (htableBend : HasDerivAt tableSlope tableBend second) (size : ℝ) : HasDerivAt
      (fun time => steep * (clockSlope (first + tableSlope second / size * time) ^ 2 +
        tableSlope (second + -(clockSlope first / size) * time) ^ 2))
      (steep * (2 * clockSlope first * tableSlope second * (clockBend - tableBend)) / size) 0 := by
  have hone := HasDerivAt.comp (0 : ℝ) (by simpa using hclockBend)
    (hasDerivAt_line first (tableSlope second / size) 0)
  have htwo := HasDerivAt.comp (0 : ℝ) (by simpa using htableBend)
    (hasDerivAt_line second (-(clockSlope first / size)) 0)
  refine (((hone.pow 2).add (htwo.pow 2)).const_mul steep).congr_deriv ?_
  simp
  ring

end Road

end Transformer.TwoBases
