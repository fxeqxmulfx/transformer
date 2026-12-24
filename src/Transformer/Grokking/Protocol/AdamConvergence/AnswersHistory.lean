module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersBackward

/-!
# What two runs of AdamW near one point have seen

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*. Two runs have been in a neighbourhood of
a point `center` for at least `delay` updates; before that they were in the ball of `TameHyper`.
Let `Δ` be their present difference and `H` the derivative of the field at `center`.

* The gradients that they have seen in one coordinate differ by `(H Δ) i`, up to three errors: the
  field is not linear, the runs moved relative to each other since, and the updates before the
  neighbourhood was entered are not controlled by `H` (`TameHyper.abs_seen_sub_le`).
* All three fade in the average of a moment, so the averages differ by `(H Δ) i` up to a small
  multiple of `‖Δ‖` (`TameHyper.abs_average_change_sub_le`).
* The gradients seen are those at `center` up to an error of the same kind
  (`TameHyper.abs_seen_sub_center_le`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Metric

/-- `1` from the age `delay` on, and `0` before. -/
noncomputable def lateIndicator (delay age : ℕ) : ℝ := if delay ≤ age then 1 else 0

lemma lateIndicator_nonneg (delay age : ℕ) : 0 ≤ lateIndicator delay age := by
  unfold lateIndicator
  split_ifs <;> norm_num

/-- What is seen only at a great age has faded. -/
lemma pow_mul_lateIndicator_le {fade : ℝ} (nonneg : 0 ≤ fade) (less : fade < 1) (delay age : ℕ) :
    fade ^ age * lateIndicator delay age ≤ fade ^ delay := by
  unfold lateIndicator
  split_ifs with late
  · rw [mul_one]
    exact pow_le_pow_of_le_one nonneg less.le late
  · rw [mul_zero]
    exact pow_nonneg nonneg delay

variable {ι : Type*} [Fintype ι] {hyper : Hyper} {field : (ι → ℝ) → ι → ℝ}
  {radius lipschitz bound fade : ℝ} {first second center : ι → ℝ} {near : Set (ι → ℝ)}
  {error : ℝ} {enter delay step : ℕ}

namespace TameHyper

/-- **The difference of the gradients seen at a past update** is `(H Δ) i` for the present
difference `Δ`, up to `(error + lipschitz · rate · drift · age + 2 lipschitz [age ≥ delay]) ·
growth ^ age · ‖Δ‖`. -/
theorem abs_seen_sub_le (tame : TameHyper hyper field radius lipschitz bound fade)
    (stays : ∀ step, adamIterate hyper field first step ∈ closedBall 0 radius)
    (stays' : ∀ step, adamIterate hyper field second step ∈ closedBall 0 radius)
    (error_nonneg : 0 ≤ error)
    (approx : ∀ point ∈ near, ∀ other ∈ near,
      ‖field point - field other - fderiv ℝ field center (point - other)‖ ≤ error * ‖point - other‖)
    (slope_le : ‖fderiv ℝ field center‖ ≤ lipschitz)
    (entered : ∀ time ≥ enter, adamIterate hyper field first time ∈ near)
    (entered' : ∀ time ≥ enter, adamIterate hyper field second time ∈ near)
    (late : enter + delay ≤ step) (coordinate : ι) (past : ℕ) (member : past ≤ step) :
    |field (adamIterate hyper field first past) coordinate -
        field (adamIterate hyper field second past) coordinate -
        fderiv ℝ field center (adamIterate hyper field first step -
          adamIterate hyper field second step) coordinate| ≤
      (error + lipschitz * (hyper.rate * driftConstant hyper lipschitz bound fade *
        (step - past : ℕ)) + 2 * lipschitz * lateIndicator delay (step - past)) *
        ‖adamIterate hyper field first step - adamIterate hyper field second step‖ *
        growthFactor hyper lipschitz bound fade ^ (step - past) := by
  have shrink := tame.norm_iterate_sub_le stays stays' step past member
  have moved := tame.norm_iterate_sub_sub_le stays stays' step past member
  have large := tame.one_le_growth
  have speed := mul_nonneg tame.rate_nonneg tame.drift_nonneg
  have power : 1 ≤ growthFactor hyper lipschitz bound fade ^ (step - past) := one_le_pow₀ large
  have slope_nonneg := tame.lipschitz_nonneg
  have indicator := lateIndicator_nonneg delay (step - past)
  set present := adamIterate hyper field first step - adamIterate hyper field second step
  set old := adamIterate hyper field first past - adamIterate hyper field second past with old_eq
  set growth := growthFactor hyper lipschitz bound fade ^ (step - past)
  set product := hyper.rate * driftConstant hyper lipschitz bound fade
  have operator (vector : ι → ℝ) : |fderiv ℝ field center vector coordinate| ≤
      lipschitz * ‖vector‖ :=
    (norm_le_pi_norm (fderiv ℝ field center vector) coordinate).trans
      ((ContinuousLinearMap.le_opNorm _ _).trans
        (mul_le_mul_of_nonneg_right slope_le (norm_nonneg _)))
  by_cases inside : enter ≤ past
  · have linear := (norm_le_pi_norm _ coordinate).trans
      (approx _ (entered past inside) _ (entered' past inside))
    rw [← old_eq, Real.norm_eq_abs, Pi.sub_apply, Pi.sub_apply] at linear
    have shift := operator (old - present)
    rw [map_sub, Pi.sub_apply] at shift
    have triangle := (abs_sub_le (field (adamIterate hyper field first past) coordinate -
        field (adamIterate hyper field second past) coordinate) (fderiv ℝ field center old coordinate)
      (fderiv ℝ field center present coordinate)).trans (add_le_add linear shift)
    refine triangle.trans ((add_le_add (mul_le_mul_of_nonneg_left shrink error_nonneg)
      (mul_le_mul_of_nonneg_left moved slope_nonneg)).trans ?_)
    have spare : 0 ≤ 2 * lipschitz * lateIndicator delay (step - past) * ‖present‖ * growth := by
      positivity
    linarith
  · have old_age : delay ≤ step - past := by omega
    have seen := tame.abs_field_sub_le stays stays' shrink coordinate
    have triangle := (abs_sub _ _).trans (add_le_add seen (operator present))
    refine triangle.trans ?_
    rw [lateIndicator, ite_eq_left old_age]
    have spare : 0 ≤ (error + lipschitz * (product * (step - past : ℕ))) * ‖present‖ * growth := by
      positivity
    have more : lipschitz * ‖present‖ ≤ lipschitz * (growth * ‖present‖) :=
      mul_le_mul_of_nonneg_left (le_mul_of_one_le_left (norm_nonneg _) power) slope_nonneg
    linarith

/-- **The averages of the gradients seen differ by `(H Δ) i`** up to a small multiple of `‖Δ‖`. -/
theorem abs_average_change_sub_le (tame : TameHyper hyper field radius lipschitz bound fade)
    (stays : ∀ step, adamIterate hyper field first step ∈ closedBall 0 radius)
    (stays' : ∀ step, adamIterate hyper field second step ∈ closedBall 0 radius)
    (error_nonneg : 0 ≤ error)
    (approx : ∀ point ∈ near, ∀ other ∈ near,
      ‖field point - field other - fderiv ℝ field center (point - other)‖ ≤ error * ‖point - other‖)
    (slope_le : ‖fderiv ℝ field center‖ ≤ lipschitz)
    (entered : ∀ time ≥ enter, adamIterate hyper field first time ∈ near)
    (entered' : ∀ time ≥ enter, adamIterate hyper field second time ∈ near)
    (late : enter + delay ≤ step) (coordinate : ι) {beta : ℝ} (beta_nonneg : 0 ≤ beta)
    (beta_lt : beta < 1) (memory : beta * growthFactor hyper lipschitz bound fade ^ 2 ≤ fade ^ 2) :
    |weightedAverage beta step (fun past => field (adamIterate hyper field first past) coordinate -
        field (adamIterate hyper field second past) coordinate) -
        fderiv ℝ field center (adamIterate hyper field first step -
          adamIterate hyper field second step) coordinate| ≤
      (error + lipschitz * (hyper.rate * driftConstant hyper lipschitz bound fade * (1 / (1 - fade)))
        + 2 * lipschitz * fade ^ delay) *
        ‖adamIterate hyper field first step - adamIterate hyper field second step‖ / (1 - fade) := by
  have speed := mul_nonneg tame.rate_nonneg tame.drift_nonneg
  have slope_nonneg := tame.lipschitz_nonneg
  have fade_nonneg := tame.fade_nonneg
  have fades := abs_weightedAverage_le_of_fade (step := step) beta_nonneg beta_lt tame.one_le_growth
    tame.fade_nonneg tame.fade_lt memory (bound := fun age => (error + lipschitz * (hyper.rate *
      driftConstant hyper lipschitz bound fade * (age : ℕ)) + 2 * lipschitz * lateIndicator delay age)
      * ‖adamIterate hyper field first step - adamIterate hyper field second step‖)
    (fun age => by
      have := lateIndicator_nonneg delay age
      positivity)
    (size := (error + lipschitz * (hyper.rate * driftConstant hyper lipschitz bound fade *
      (1 / (1 - fade))) + 2 * lipschitz * fade ^ delay) *
      ‖adamIterate hyper field first step - adamIterate hyper field second step‖) (fun age => by
      have ages := mul_le_mul_of_nonneg_left (age_mul_pow_le fade_nonneg tame.fade_lt age) speed
      have old := pow_mul_lateIndicator_le fade_nonneg tame.fade_lt delay age
      have shrink := mul_le_of_le_one_left error_nonneg (pow_le_one₀ (n := age) fade_nonneg
        tame.fade_lt.le)
      rw [← mul_assoc]
      refine mul_le_mul_of_nonneg_right ?_ (norm_nonneg _)
      linarith [mul_le_mul_of_nonneg_left ages slope_nonneg,
        mul_le_mul_of_nonneg_left old (mul_nonneg zero_le_two slope_nonneg)])
    fun past member => tame.abs_seen_sub_le stays stays' error_nonneg approx slope_le entered
      entered' late coordinate past member
  rwa [← weightedAverage_sub, weightedAverage_const beta_nonneg beta_lt] at fades

/-- **The gradients seen are nearly those at `center`**: up to
`error + 2 bound [age ≥ delay]`. -/
theorem abs_seen_sub_center_le (tame : TameHyper hyper field radius lipschitz bound fade)
    (stays : ∀ step, adamIterate hyper field first step ∈ closedBall 0 radius)
    (inside : center ∈ closedBall (0 : ι → ℝ) radius) (error_nonneg : 0 ≤ error)
    (close : ∀ point ∈ near, ‖field point - field center‖ ≤ error)
    (entered : ∀ time ≥ enter, adamIterate hyper field first time ∈ near)
    (late : enter + delay ≤ step) (coordinate : ι) (past : ℕ) :
    |field (adamIterate hyper field first past) coordinate - field center coordinate| ≤
      error + 2 * bound * lateIndicator delay (step - past) := by
  have bound_nonneg := tame.bound_nonneg
  by_cases recent : enter ≤ past
  · have := (norm_le_pi_norm _ coordinate).trans (close _ (entered past recent))
    rw [Real.norm_eq_abs, Pi.sub_apply] at this
    linarith [mul_nonneg (mul_nonneg zero_le_two bound_nonneg)
      (lateIndicator_nonneg delay (step - past))]
  · have old_age : delay ≤ step - past := by omega
    have seen := (norm_le_pi_norm (field _) coordinate).trans (tame.field_le _ (stays past))
    have here := (norm_le_pi_norm (field center) coordinate).trans (tame.field_le _ inside)
    rw [Real.norm_eq_abs] at seen here
    rw [lateIndicator, ite_eq_left old_age]
    linarith [abs_sub (field (adamIterate hyper field first past) coordinate)
      (field center coordinate)]

end TameHyper

end Transformer.Grokking.Protocol.AdamConvergence
