module

public import Transformer.Grokking.FlatSpectrum.Training.AdamCritical

/-!
# The normalized gradient of AdamW and the slope of its penalty

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`; `review/flat_spectrum.md`,
items WD13 and WD17. With exact moments the update of AdamW moves a coordinate `x` with the
gradient `g` by `-rate · (decay · x + φ(g))`, where `φ(s) = s / (|s| + ε)` (`normalizedSlope`).
The penalty `h` of item WD17 has the slope `h'(x) = decay · x / (1 - decay · |x|)`
(`penaltySlope`), and `φ(ε h'(x)) = decay · x` inside the box `decay · |x| < 1`
(`normalizedSlope_penaltySlope`). So the direction of the update is `φ(g) - φ(-ε h'(x))`, a
difference of values of one increasing function, and the total slope `s = g + ε h'(x)` of
`loss + ε Σ h` is the difference of its arguments.

Proved here, for one coordinate, with `u = decay · x + φ(g)`:

* `φ` is `1/ε`-Lipschitz (`abs_normalizedSlope_sub_le`), and `|φ(s)| ≤ G / (G + ε)` for
  `|s| ≤ G` (`abs_normalizedSlope_le`);
* `ε u² ≤ s u` (`eps_mul_sq_direction_le`): the update goes down the slope;
* `|s| ≤ (M + ε)² / ε · |u|` when `|g|` and `|ε h'(x)|` are at most `M`
  (`abs_totalSlope_le`): the update vanishes only where the total slope does.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Transformer.Grokking.FlatSpectrum.Training

variable {eps decay : ℝ}

/-- The gradient of one coordinate divided by its absolute value plus `ε`: the direction of
AdamW without decay when both moments are exact. -/
noncomputable def normalizedSlope (eps slope : ℝ) : ℝ := slope / (|slope| + eps)

/-- The slope `decay · x / (1 - decay · |x|)` of the penalty `adamPenalty decay` at `x`
(`hasDerivAt_adamPenalty`). -/
noncomputable def penaltySlope (decay coordinate : ℝ) : ℝ :=
  decay * coordinate / (1 - decay * |coordinate|)

lemma normalizedSlope_neg (eps slope : ℝ) :
    normalizedSlope eps (-slope) = -normalizedSlope eps slope := by
  rw [normalizedSlope, normalizedSlope, abs_neg, neg_div]

/-- **The decay is a normalized slope of the penalty**: `φ(ε h'(x)) = decay · x` in the box. -/
theorem normalizedSlope_penaltySlope (eps_pos : 0 < eps) (decay_nonneg : 0 ≤ decay)
    {coordinate : ℝ} (inside : decay * |coordinate| < 1) :
    normalizedSlope eps (eps * penaltySlope decay coordinate) = decay * coordinate := by
  have room : 0 < 1 - decay * |coordinate| := by linarith
  have size : |eps * (decay * coordinate / (1 - decay * |coordinate|))| + eps =
      eps / (1 - decay * |coordinate|) := by
    rw [abs_mul, abs_div, abs_mul, abs_of_pos eps_pos, abs_of_nonneg decay_nonneg, abs_of_pos room]
    field_simp
    ring
  rw [normalizedSlope, penaltySlope, size]
  field_simp

/-- **The normalized slope is at most** `G / (G + ε) < 1` when the slope is at most `G`. -/
theorem abs_normalizedSlope_le (eps_pos : 0 < eps) {slope bound : ℝ} (bounded : |slope| ≤ bound) :
    |normalizedSlope eps slope| ≤ bound / (bound + eps) := by
  have slope_nonneg := abs_nonneg slope
  rw [normalizedSlope, abs_div, abs_of_pos (by positivity : 0 < |slope| + eps),
    div_le_div_iff₀ (by positivity) (by linarith)]
  nlinarith

/-- The numerator of `φ(a) - φ(b)`, apart from `ε (a - b)`, has the sign of `a - b`. -/
private lemma cross_nonneg (first second : ℝ) :
    0 ≤ (first - second) * (first * |second| - second * |first|) := by
  have product : first * second ≤ |first| * |second| :=
    (le_abs_self _).trans_eq (abs_mul _ _)
  have expand : (first - second) * (first * |second| - second * |first|) =
      (|first| + |second|) * (|first| * |second| - first * second) := by
    linear_combination (-|second|) * sq_abs first + (-|first|) * sq_abs second
  rw [expand]
  exact mul_nonneg (by positivity) (by linarith)

private lemma normalizedSlope_sub (eps_pos : 0 < eps) (first second : ℝ) :
    normalizedSlope eps first - normalizedSlope eps second =
      (eps * (first - second) + (first * |second| - second * |first|)) /
        ((|first| + eps) * (|second| + eps)) := by
  have first_ne : |first| + eps ≠ 0 := by positivity
  have second_ne : |second| + eps ≠ 0 := by positivity
  rw [normalizedSlope, normalizedSlope]
  field_simp
  ring

/-- `|a |b| - b |a|| ≤ |a - b| (|a| + |b|)`. -/
private lemma abs_cross_le (first second : ℝ) :
    |(first * |second| - second * |first|)| ≤ |first - second| * (|first| + |second|) := by
  have split : first * |second| - second * |first| =
      (first - second) * |second| + second * (|second| - |first|) := by ring
  have split' : first * |second| - second * |first| =
      (first - second) * |first| + first * (|second| - |first|) := by ring
  have reverse : |(|second| - |first|)| ≤ |first - second| :=
    (abs_abs_sub_abs_le _ _).trans_eq (abs_sub_comm _ _)
  have bound : |(first * |second| - second * |first|)| ≤ 2 * (|first - second| * |second|) := by
    rw [split]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_abs]
    nlinarith [mul_le_mul_of_nonneg_left reverse (abs_nonneg second)]
  have bound' : |(first * |second| - second * |first|)| ≤ 2 * (|first - second| * |first|) := by
    rw [split']
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_abs]
    nlinarith [mul_le_mul_of_nonneg_left reverse (abs_nonneg first)]
  linarith

/-- **The normalized slope is `1/ε`-Lipschitz.** -/
theorem abs_normalizedSlope_sub_le (eps_pos : 0 < eps) (first second : ℝ) :
    |normalizedSlope eps first - normalizedSlope eps second| ≤ |first - second| / eps := by
  have denominator_pos : 0 < (|first| + eps) * (|second| + eps) := by positivity
  rw [normalizedSlope_sub eps_pos, abs_div, abs_of_pos denominator_pos,
    div_le_div_iff₀ denominator_pos eps_pos]
  have numerator := (abs_add_le (eps * (first - second))
    (first * |second| - second * |first|)).trans (add_le_add_right (abs_cross_le first second) _)
  rw [abs_mul, abs_of_pos eps_pos] at numerator
  have spare : 0 ≤ |first - second| * (|first| * |second|) := by positivity
  nlinarith [mul_le_mul_of_nonneg_right numerator eps_pos.le]

/-- The direction of the update is a difference of two values of `φ`. -/
private lemma direction_eq_sub (eps_pos : 0 < eps) (decay_nonneg : 0 ≤ decay) {coordinate : ℝ}
    (inside : decay * |coordinate| < 1) (slope : ℝ) :
    decay * coordinate + normalizedSlope eps slope = normalizedSlope eps slope -
      normalizedSlope eps (-(eps * penaltySlope decay coordinate)) := by
  rw [normalizedSlope_neg, normalizedSlope_penaltySlope eps_pos decay_nonneg inside]
  ring

/-- **The direction of the update goes down the total slope.** With `u = decay · x + φ(g)`
and `s = g + ε h'(x)`, `ε u² ≤ s u` in the box. Only the penalty `h` is in the source (WD17). -/
theorem eps_mul_sq_direction_le (eps_pos : 0 < eps) (decay_nonneg : 0 ≤ decay) {coordinate : ℝ}
    (inside : decay * |coordinate| < 1) (slope : ℝ) :
    eps * (decay * coordinate + normalizedSlope eps slope) ^ 2 ≤
      (slope + eps * penaltySlope decay coordinate) *
        (decay * coordinate + normalizedSlope eps slope) := by
  have shift := direction_eq_sub eps_pos decay_nonneg inside slope
  have lipschitz := abs_normalizedSlope_sub_le eps_pos slope
    (-(eps * penaltySlope decay coordinate))
  have cross := cross_nonneg slope (-(eps * penaltySlope decay coordinate))
  have formula := normalizedSlope_sub eps_pos slope (-(eps * penaltySlope decay coordinate))
  rw [← shift] at lipschitz formula
  rw [sub_neg_eq_add] at lipschitz cross formula
  set total := slope + eps * penaltySlope decay coordinate
  set direction := decay * coordinate + normalizedSlope eps slope
  have aligned : 0 ≤ total * direction := by
    rw [formula, mul_div_assoc', mul_add]
    exact div_nonneg (by nlinarith [mul_nonneg eps_pos.le (sq_nonneg total)]) (by positivity)
  rw [le_div_iff₀ eps_pos] at lipschitz
  calc eps * direction ^ 2 = |direction| * eps * |direction| := by
        rw [← sq_abs direction]
        ring
    _ ≤ |total| * |direction| := mul_le_mul_of_nonneg_right lipschitz (abs_nonneg _)
    _ = total * direction := by rw [← abs_mul, abs_of_nonneg aligned]

/-- **The direction of the update vanishes only with the total slope** (penalty `h` of item WD17):
`|g + ε h'(x)| ≤ (M + ε)² / ε · |decay · x + φ(g)|` when `|g|` and `|ε h'(x)|` are at most `M`. -/
theorem abs_totalSlope_le (eps_pos : 0 < eps) (decay_nonneg : 0 ≤ decay) {coordinate : ℝ}
    (inside : decay * |coordinate| < 1) {slope bound : ℝ} (slope_le : |slope| ≤ bound)
    (penalty_le : |eps * penaltySlope decay coordinate| ≤ bound) :
    |slope + eps * penaltySlope decay coordinate| ≤
      (bound + eps) ^ 2 / eps * |decay * coordinate + normalizedSlope eps slope| := by
  have shift := direction_eq_sub eps_pos decay_nonneg inside slope
  have cross := cross_nonneg slope (-(eps * penaltySlope decay coordinate))
  rw [shift, normalizedSlope_sub eps_pos]
  rw [abs_neg, sub_neg_eq_add] at *
  set penalty := eps * penaltySlope decay coordinate
  set total := slope + penalty
  set twist := slope * |penalty| - -penalty * |slope|
  have denominator_pos : 0 < (|slope| + eps) * (|penalty| + eps) := by positivity
  have bound_nonneg : 0 ≤ bound := (abs_nonneg _).trans slope_le
  have denominator_le : (|slope| + eps) * (|penalty| + eps) ≤ (bound + eps) ^ 2 := by
    rw [sq]
    gcongr
  have grows : eps * |total| ≤ |eps * total + twist| := by
    rw [← abs_of_pos eps_pos, ← abs_mul, abs_of_pos eps_pos, ← sq_le_sq]
    nlinarith [sq_nonneg twist, mul_nonneg eps_pos.le cross]
  rw [abs_div, abs_of_pos denominator_pos, div_mul_div_comm, le_div_iff₀ (by positivity)]
  calc |total| * (eps * ((|slope| + eps) * (|penalty| + eps)))
      = (eps * |total|) * ((|slope| + eps) * (|penalty| + eps)) := by ring
    _ ≤ |eps * total + twist| * (bound + eps) ^ 2 :=
        mul_le_mul grows denominator_le denominator_pos.le (abs_nonneg _)
    _ = (bound + eps) ^ 2 * |eps * total + twist| := mul_comm _ _

/-! The witnesses: `ε = 1`, `decay = 1`, the coordinate `1/2` with `h'(1/2) = 1`, the slope `1`. -/

example := normalizedSlope_penaltySlope (eps := 1) (decay := 1) (coordinate := 1 / 2) one_pos
  zero_le_one (by norm_num)

example := abs_normalizedSlope_le (eps := 1) (slope := 1) (bound := 1) one_pos (by simp)

example := abs_normalizedSlope_sub_le (eps := 1) one_pos 1 (-1)

example := eps_mul_sq_direction_le (eps := 1) (decay := 1) (coordinate := 1 / 2) one_pos
  zero_le_one (by norm_num) 1

example := abs_totalSlope_le (eps := 1) (decay := 1) (coordinate := 1 / 2) (slope := 1)
  (bound := 1) one_pos zero_le_one (by norm_num) (by simp) (by norm_num [penaltySlope])

end Transformer.Grokking.Protocol.AdamConvergence
