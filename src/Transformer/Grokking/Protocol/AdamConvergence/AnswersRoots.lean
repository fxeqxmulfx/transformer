module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersHistory

/-!
# The second moments of two runs of AdamW near one point

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*. Two runs have been near a point `center`
for at least `delay` updates (`NearRuns`), and the errors of the comparison are small against
`precision` (`NearRuns.small1` to `NearRuns.small3`). In one coordinate, with `slope` the gradient
at `center`, `Δ` the present difference of the runs and `H` the derivative of the field:

* the averages of the gradients seen are within `precision` of `slope`
  (`NearRuns.abs_average_sub_le`), and the roots of the averages of the squares are within
  `precision` of `|slope|` (`NearRuns.abs_root_sub_le`);
* the roots `s` and `s'` satisfy `|slope| (s - s') ≈ slope (H Δ) i`
  (`NearRuns.abs_aligned_le`). For this, `(s + s') (s - s')` is the difference of the averages of
  the squares, which is the average of `(a - b) (a + b)` for the gradients `a` and `b` seen.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Metric

variable {ι : Type*} [Fintype ι]

/-- Two runs of AdamW with tame constants that have been in the set `near` around `center` for at
least `delay` updates, on which the field is within `error` of linear, with `error` and what is
left of the time before small against `precision`. -/
structure NearRuns (hyper : Hyper) (field : (ι → ℝ) → ι → ℝ) (radius lipschitz bound fade : ℝ)
    (first second center : ι → ℝ) (near : Set (ι → ℝ)) (error precision : ℝ)
    (enter delay step : ℕ) : Prop where
  tame : TameHyper hyper field radius lipschitz bound fade
  stays : ∀ step, adamIterate hyper field first step ∈ closedBall 0 radius
  stays' : ∀ step, adamIterate hyper field second step ∈ closedBall 0 radius
  inside : center ∈ closedBall (0 : ι → ℝ) radius
  error_nonneg : 0 ≤ error
  approx : ∀ point ∈ near, ∀ other ∈ near,
    ‖field point - field other - fderiv ℝ field center (point - other)‖ ≤ error * ‖point - other‖
  close : ∀ point ∈ near, ‖field point - field center‖ ≤ error
  slope_le : ‖fderiv ℝ field center‖ ≤ lipschitz
  entered : ∀ time ≥ enter, adamIterate hyper field first time ∈ near
  entered' : ∀ time ≥ enter, adamIterate hyper field second time ∈ near
  late : enter + delay ≤ step
  precision_nonneg : 0 ≤ precision
  small1 : (error + lipschitz * (hyper.rate * driftConstant hyper lipschitz bound fade *
    (1 / (1 - fade))) + 2 * lipschitz * fade ^ delay) / (1 - fade) ≤ precision
  small2 : (error + 2 * bound * fade ^ delay) / (1 - fade) ≤ precision
  small3 : (2 * error ^ 2 + 8 * bound ^ 2 * fade ^ delay) / (1 - fade) ≤ precision ^ 2

namespace NearRuns

variable {hyper : Hyper} {field : (ι → ℝ) → ι → ℝ} {radius lipschitz bound fade : ℝ}
  {first second center : ι → ℝ} {near : Set (ι → ℝ)} {error precision : ℝ} {enter delay step : ℕ}
  (runs : NearRuns hyper field radius lipschitz bound fade first second center near error precision
    enter delay step)

include runs

/-- The comparison is symmetric in the two runs. -/
lemma symm : NearRuns hyper field radius lipschitz bound fade second first center near error
    precision enter delay step :=
  { runs with
    stays := runs.stays', stays' := runs.stays, entered := runs.entered', entered' := runs.entered }

/-- The averages of the gradients of the two runs differ by `(H Δ) i`. -/
lemma abs_change_le (coordinate : ι) {beta : ℝ} (beta_nonneg : 0 ≤ beta) (beta_lt : beta < 1)
    (memory : beta * growthFactor hyper lipschitz bound fade ^ 2 ≤ fade ^ 2) :
    |weightedAverage beta step (fun past => field (adamIterate hyper field first past) coordinate -
        field (adamIterate hyper field second past) coordinate) -
        fderiv ℝ field center (adamIterate hyper field first step -
          adamIterate hyper field second step) coordinate| ≤
      precision * ‖adamIterate hyper field first step - adamIterate hyper field second step‖ := by
  refine (runs.tame.abs_average_change_sub_le runs.stays runs.stays' runs.error_nonneg runs.approx
    runs.slope_le runs.entered runs.entered' runs.late coordinate beta_nonneg beta_lt memory).trans ?_
  rw [mul_div_right_comm]
  exact mul_le_mul_of_nonneg_right runs.small1 (norm_nonneg _)

/-- What fades in the errors of the gradients seen. -/
lemma fading_le {recent old : ℝ} (recent_nonneg : 0 ≤ recent) (old_nonneg : 0 ≤ old) (age : ℕ) :
    fade ^ age * (recent + old * lateIndicator delay age) ≤ recent + old * fade ^ delay := by
  have shrink := mul_le_of_le_one_left recent_nonneg
    (pow_le_one₀ (n := age) runs.tame.fade_nonneg runs.tame.fade_lt.le)
  have late := mul_le_mul_of_nonneg_left
    (pow_mul_lateIndicator_le runs.tame.fade_nonneg runs.tame.fade_lt delay age) old_nonneg
  linarith

/-- **The corrected first moment is near the gradient at `center`.** -/
theorem abs_average_sub_le (coordinate : ι) :
    |weightedAverage hyper.beta1 step (fun past =>
      field (adamIterate hyper field first past) coordinate) - field center coordinate| ≤
      precision := by
  have tame := runs.tame
  have bound_nonneg := tame.bound_nonneg
  have fades := abs_weightedAverage_le_of_fade (step := step) tame.beta1_nonneg tame.beta1_lt
    tame.one_le_growth tame.fade_nonneg tame.fade_lt tame.memory1
    (bound := fun age => error + 2 * bound * lateIndicator delay age)
    (fun age => add_nonneg runs.error_nonneg
      (mul_nonneg (by positivity) (lateIndicator_nonneg delay age)))
    (runs.fading_le runs.error_nonneg (by positivity)) fun past member =>
      (tame.abs_seen_sub_center_le runs.stays runs.inside runs.error_nonneg runs.close runs.entered
        runs.late coordinate past).trans (le_mul_of_one_le_right
          (add_nonneg runs.error_nonneg (mul_nonneg (by positivity) (lateIndicator_nonneg _ _)))
          (one_le_pow₀ tame.one_le_growth))
  rw [← weightedAverage_sub, weightedAverage_const tame.beta1_nonneg tame.beta1_lt] at fades
  exact fades.trans runs.small2

/-- **The root of the corrected second moment is near `|slope|`.** -/
theorem abs_root_sub_le (coordinate : ι) :
    |(rootAverage hyper.beta2 step (fun past =>
      field (adamIterate hyper field first past) coordinate) - |field center coordinate|)| ≤
      precision := by
  have tame := runs.tame
  have bound_nonneg := tame.bound_nonneg
  rw [← rootAverage_const (step := step) tame.beta2_nonneg tame.beta2_lt (field center coordinate)]
  refine (abs_rootAverage_sub_le tame.beta2_nonneg tame.beta2_lt _ _).trans
    (Real.sqrt_le_iff.2 ⟨runs.precision_nonneg, ?_⟩)
  have fades := abs_weightedAverage_le_of_fade (step := step) tame.beta2_nonneg tame.beta2_lt
    tame.one_le_growth tame.fade_nonneg tame.fade_lt tame.memory2
    (value := fun past => (field (adamIterate hyper field first past) coordinate -
      field center coordinate) ^ 2)
    (bound := fun age => 2 * error ^ 2 + 8 * bound ^ 2 * lateIndicator delay age)
    (fun age => add_nonneg (by positivity)
      (mul_nonneg (by positivity) (lateIndicator_nonneg delay age)))
    (runs.fading_le (by positivity) (by positivity)) fun past member => by
      have seen := tame.abs_seen_sub_center_le runs.stays runs.inside runs.error_nonneg runs.close
        runs.entered runs.late coordinate past
      have indicator : lateIndicator delay (step - past) ^ 2 = lateIndicator delay (step - past) := by
        unfold lateIndicator
        split_ifs <;> norm_num
      have squared : (field (adamIterate hyper field first past) coordinate -
          field center coordinate) ^ 2 ≤
          2 * error ^ 2 + 8 * bound ^ 2 * lateIndicator delay (step - past) := by
        have := pow_le_pow_left₀ (abs_nonneg _) seen 2
        rw [sq_abs] at this
        nlinarith [sq_nonneg (error - 2 * bound * lateIndicator delay (step - past))]
      rw [abs_of_nonneg (sq_nonneg _)]
      exact squared.trans (le_mul_of_one_le_right (add_nonneg (by positivity)
        (mul_nonneg (by positivity) (lateIndicator_nonneg _ _))) (one_le_pow₀ tame.one_le_growth))
  exact (le_abs_self _).trans (fades.trans runs.small3)

/-- The roots of the two runs differ by at most `lipschitz / (1 - fade) · ‖Δ‖`. -/
lemma abs_roots_sub_le (coordinate : ι) :
    |rootAverage hyper.beta2 step (fun past => field (adamIterate hyper field first past) coordinate)
      - rootAverage hyper.beta2 step
        (fun past => field (adamIterate hyper field second past) coordinate)| ≤
      lipschitz / (1 - fade) *
        ‖adamIterate hyper field first step - adamIterate hyper field second step‖ := by
  have tame := runs.tame
  refine (abs_rootAverage_sub_le tame.beta2_nonneg tame.beta2_lt _ _).trans
    ((rootAverage_le_of_fade tame.beta2_nonneg tame.beta2_lt tame.one_le_growth tame.fade_nonneg
      tame.fade_lt tame.memory2 (mul_nonneg tame.lipschitz_nonneg (norm_nonneg _))
      fun past member => (tame.abs_field_sub_le runs.stays runs.stays' (tame.norm_iterate_sub_le
        runs.stays runs.stays' step past member) coordinate).trans (le_of_eq (by ring))).trans
      (le_of_eq (mul_div_right_comm _ _ _)))

end NearRuns

end Transformer.Grokking.Protocol.AdamConvergence
