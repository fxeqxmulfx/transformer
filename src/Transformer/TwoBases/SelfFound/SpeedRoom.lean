module

public import Transformer.TwoBases.SelfFound.SpeedRun

/-!
# How small the rate has to be, in numbers

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, for `IsDescent.stays` of `SpeedRun`.

Let `total` be the sum of the three squared lengths at the start, `gain` the square of the size of
the features, `root` the square root of the size of the waves, and `margin` a number whose cube is
at least `root ^ 2`. The theorem `room_fits` says that `64 * gain * (total + margin) ^ 2 * rate ≤ 1`
is small enough for the rate, and that the three vectors then stay at most `reachOf total margin`
long, where `reachOf total margin ^ 2 = 2 * (total + margin)`. The numbers leave room for features
and labels that are up to five hundredths off, as those that a layer reads from one that was
trained for finitely many steps.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open scoped RealInnerProductSpace

/-- How long the three functions of a unit can become. -/
noncomputable def reachOf (total margin : ℝ) : ℝ := √(2 * (total + margin))

variable {total margin gain root volume rate : ℝ}

lemma reachOf_sq (total_nonneg : 0 ≤ total) (margin_pos : 0 < margin) :
    reachOf total margin ^ 2 = 2 * (total + margin) :=
  Real.sq_sqrt (by positivity)

lemma reachOf_pos (total_nonneg : 0 ≤ total) (margin_pos : 0 < margin) :
    0 < reachOf total margin :=
  Real.sqrt_pos.mpr (by positivity)

/-- The mean of three numbers is at least their geometric mean. -/
lemma mul_mul_le_cube {first second third : ℝ} (first_nonneg : 0 ≤ first)
    (second_nonneg : 0 ≤ second) (third_nonneg : 0 ≤ third) :
    27 * (first * second * third) ≤ (first + second + third) ^ 3 := by
  nlinarith [mul_nonneg first_nonneg (sq_nonneg (second - third)),
    mul_nonneg second_nonneg (sq_nonneg (first - third)),
    mul_nonneg third_nonneg (sq_nonneg (first - second)),
    mul_nonneg first_nonneg (sq_nonneg (first - second)),
    mul_nonneg first_nonneg (sq_nonneg (first - third)),
    mul_nonneg second_nonneg (sq_nonneg (second - third)),
    mul_nonneg second_nonneg (sq_nonneg (second - first)),
    mul_nonneg third_nonneg (sq_nonneg (third - first)),
    mul_nonneg third_nonneg (sq_nonneg (third - second))]

/-- The product of the lengths times the root, in the sum of the squares and the margin. -/
lemma volume_mul_root_le (total_nonneg : 0 ≤ total) (margin_pos : 0 < margin)
    (volume_sq : 27 * volume ^ 2 ≤ total ^ 3) (root_sq : root ^ 2 ≤ margin ^ 3) :
    volume * root ≤ (total ^ 2 * margin + total * margin ^ 2) / 10 := by
  refine le_of_abs_le (abs_le_of_sq_le_sq ?_ (by positivity))
  have one : (volume * root) ^ 2 ≤ total ^ 3 / 27 * margin ^ 3 := by
    rw [mul_pow]
    exact mul_le_mul (by linarith) root_sq (sq_nonneg _) (by positivity)
  have two : 0 ≤ (total * margin) ^ 2 * (total - margin) ^ 2 := by positivity
  have three : 0 ≤ total ^ 3 * margin ^ 3 := by positivity
  nlinarith

/-- The two sides of the reach: what the product of the lengths can become. -/
lemma volume_add_root_sq_le (total_nonneg : 0 ≤ total) (margin_pos : 0 < margin)
    (volume_sq : 27 * volume ^ 2 ≤ total ^ 3) (root_sq : root ^ 2 ≤ margin ^ 3) :
    (volume + root) ^ 2 ≤ (total + margin) ^ 3 := by
  have cross := volume_mul_root_le total_nonneg margin_pos volume_sq root_sq
  have one : 0 ≤ total ^ 2 * margin := by positivity
  have two : 0 ≤ total * margin ^ 2 := by positivity
  have three : 0 ≤ total ^ 3 := by positivity
  nlinarith

/-- **An explicit rate that is small enough**, with an explicit reach. -/
lemma room_fits (total_nonneg : 0 ≤ total) (margin_pos : 0 < margin) (gain_pos : 0 < gain)
    (root_nonneg : 0 ≤ root) (volume_nonneg : 0 ≤ volume)
    (volume_sq : 27 * volume ^ 2 ≤ total ^ 3) (root_sq : root ^ 2 ≤ margin ^ 3)
    (rate_pos : 0 < rate) (small : 64 * gain * (total + margin) ^ 2 * rate ≤ 1)
    {low bound strength : ℝ} (low_pos : 0 < low) (strength_nonneg : 0 ≤ strength)
    (low_ge : 361 / 400 * gain ≤ low ^ 2) (bound_nonneg : 0 ≤ bound)
    (bound_le : bound ^ 2 ≤ 441 / 400 * gain)
    (strength_le : strength ≤ 53 / 50 * gain * root) :
    rate * bend bound strength (reachOf total margin) ≤ 13 / 16 ∧
      (bound * low * volume + 2 * strength) ^ 2 ≤
        low ^ 4 * (2 / 5 * total + 9 / 5 * margin) ^ 3 ∧
      total + rate * (bound * volume + strength / low) ^ 2 + (2 / 5 * total + 9 / 5 * margin) ≤
        reachOf total margin ^ 2 := by
  have reach_sq := reachOf_sq total_nonneg margin_pos
  have reach_nonneg := (reachOf_pos total_nonneg margin_pos).le
  set reach := reachOf total margin
  have cross := volume_mul_root_le total_nonneg margin_pos volume_sq root_sq
  have total_two : 0 ≤ total ^ 2 * margin := by positivity
  have total_one : 0 ≤ total * margin ^ 2 := by positivity
  have total_three : 0 ≤ total ^ 3 := by positivity
  have margin_three : 0 ≤ margin ^ 3 := by positivity
  have both_pos : 0 < total + margin := by positivity
  refine ⟨?_, ?_, ?_⟩
  · have root_reach : root * reach ≤ 3 / 2 * (total + margin) ^ 2 := by
      refine le_of_abs_le (abs_le_of_sq_le_sq ?_ (by positivity))
      rw [mul_pow, reach_sq]
      have one : root ^ 2 ≤ (total + margin) ^ 3 := root_sq.trans
        (pow_le_pow_left₀ margin_pos.le (by linarith) 3)
      have two := mul_le_mul_of_nonneg_right one (show 0 ≤ 2 * (total + margin) by positivity)
      have three : 0 ≤ (total + margin) ^ 4 := by positivity
      nlinarith
    have four : reach ^ 4 = 4 * (total + margin) ^ 2 := by
      rw [show reach ^ 4 = (reach ^ 2) ^ 2 by ring, reach_sq]
      ring
    have first : 10 * bound ^ 2 * reach ^ 4 ≤ 45 * gain * (total + margin) ^ 2 := by
      rw [four]
      have := mul_le_mul_of_nonneg_right bound_le (sq_nonneg (total + margin))
      have := mul_nonneg gain_pos.le (sq_nonneg (total + margin))
      linarith
    have second : 4 * strength * reach ≤ 7 * gain * (total + margin) ^ 2 := by
      have one := mul_le_mul_of_nonneg_right strength_le reach_nonneg
      have two := mul_le_mul_of_nonneg_left root_reach gain_pos.le
      have three := mul_nonneg gain_pos.le (sq_nonneg (total + margin))
      nlinarith
    have third : 0 ≤ gain * (total + margin) ^ 2 * rate := by positivity
    have sum : bend bound strength reach ≤ 52 * gain * (total + margin) ^ 2 := by
      rw [bend]
      linarith
    have := mul_le_mul_of_nonneg_left sum rate_pos.le
    linarith
  · have product : bound * low ≤ bound ^ 2 / 2 + low ^ 2 / 2 := by
      nlinarith [sq_nonneg (bound - low)]
    have scaled : bound * low * volume + 2 * strength ≤
        low ^ 2 * (21 / 19 * volume + 212 / 361 * 4 * root) := by
      have bound_low : bound * low ≤ 21 / 19 * low ^ 2 := by
        have : bound ≤ 21 / 19 * low := by
          refine le_of_abs_le (abs_le_of_sq_le_sq ?_ (by positivity))
          rw [mul_pow]
          linarith
        nlinarith
      have one := mul_le_mul_of_nonneg_right bound_low volume_nonneg
      have two := mul_le_mul_of_nonneg_right low_ge root_nonneg
      nlinarith
    have nonneg : 0 ≤ bound * low * volume + 2 * strength := by positivity
    refine (pow_le_pow_left₀ nonneg scaled 2).trans ?_
    rw [mul_pow, ← pow_mul]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    nlinarith
  · have quotient : strength / low ≤ 106 / 95 * (√gain * root) := by
      rw [div_le_iff₀ low_pos]
      have root_low : 19 / 20 * √gain ≤ low := by
        refine le_of_abs_le (abs_le_of_sq_le_sq ?_ low_pos.le)
        rw [mul_pow, Real.sq_sqrt gain_pos.le]
        linarith
      have one := mul_le_mul_of_nonneg_left root_low
        (mul_nonneg (Real.sqrt_nonneg gain) root_nonneg)
      have two := Real.mul_self_sqrt gain_pos.le
      nlinarith
    have above : bound ≤ 21 / 20 * √gain := by
      refine le_of_abs_le (abs_le_of_sq_le_sq ?_ (by positivity))
      rw [mul_pow, Real.sq_sqrt gain_pos.le]
      linarith
    have sum : bound * volume + strength / low ≤ 106 / 95 * (√gain * (volume + root)) := by
      have := mul_le_mul_of_nonneg_right above volume_nonneg
      have := mul_nonneg (Real.sqrt_nonneg gain) volume_nonneg
      nlinarith
    have nonneg : 0 ≤ bound * volume + strength / low := by positivity
    have square := pow_le_pow_left₀ nonneg sum 2
    rw [mul_pow, mul_pow, Real.sq_sqrt gain_pos.le] at square
    have cube := volume_add_root_sq_le total_nonneg margin_pos volume_sq root_sq
    have fall : (bound * volume + strength / low) ^ 2 ≤ 5 / 4 * (gain * (total + margin) ^ 3) := by
      have := mul_le_mul_of_nonneg_left cube gain_pos.le
      have := mul_nonneg gain_pos.le (sq_nonneg (volume + root))
      nlinarith
    have drift := mul_le_mul_of_nonneg_left fall rate_pos.le
    have bounded := mul_le_mul_of_nonneg_right small both_pos.le
    rw [reach_sq]
    nlinarith

end Transformer.TwoBases.SelfFound
