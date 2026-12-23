module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersQuotient
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersRoots

/-!
# The linear part of an update of AdamW

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*; `review/flat_spectrum.md`, item WD17.
Two runs have been near a point `center` long enough (`NearRuns`). With `H` the derivative of the
gradient field and `g` its value at `center`, one update sends the difference `Δ` of the runs to

`Δ - rate · (decay · Δ + ε / (|g| + ε)² · H Δ)`

in every coordinate, up to `rate · linearConstant · precision · ‖Δ‖`
(`NearRuns.abs_update_sub_le`). The moments delay the gradients and the root of the second moment
is not differentiable where the gradient vanishes, but both enter this comparison only through
`precision`, which is small for a small rate, a small neighbourhood and a long stay in it.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Metric

variable {ι : Type*} [Fintype ι] {hyper : Hyper} {field : (ι → ℝ) → ι → ℝ}
  {radius lipschitz bound fade : ℝ} {first second center : ι → ℝ} {near : Set (ι → ℝ)}
  {error precision : ℝ} {enter delay step : ℕ}

/-- The factor of the error in the linear part of an update. -/
noncomputable def linearConstant (hyper : Hyper) (lipschitz bound fade : ℝ) : ℝ :=
  hyper.eps⁻¹ + (lipschitz + lipschitz / (1 - fade) + (lipschitz + bound + lipschitz / (1 - fade))) *
    hyper.eps⁻¹ ^ 2 + 2 * bound * lipschitz * hyper.eps⁻¹ ^ 3

lemma TameHyper.linearConstant_nonneg (tame : TameHyper hyper field radius lipschitz bound fade) :
    0 ≤ linearConstant hyper lipschitz bound fade := by
  have := tame.eps_pos
  have := tame.bound_nonneg
  have := tame.lipschitz_nonneg
  have : 0 < 1 - fade := by linarith [tame.fade_lt]
  unfold linearConstant
  positivity

namespace NearRuns

variable (runs : NearRuns hyper field radius lipschitz bound fade first second center near error
  precision enter delay step)

include runs

/-- **The roots move with the gradient**: `|slope| (s - s') ≈ slope (H Δ) i`. -/
theorem abs_aligned_le (coordinate : ι) :
    |(|field center coordinate| *
      (rootAverage hyper.beta2 step
          (fun past => field (adamIterate hyper field first past) coordinate) -
        rootAverage hyper.beta2 step
          (fun past => field (adamIterate hyper field second past) coordinate)) -
      field center coordinate * fderiv ℝ field center (adamIterate hyper field first step -
        adamIterate hyper field second step) coordinate)| ≤
      precision * (lipschitz + bound + lipschitz / (1 - fade)) *
        ‖adamIterate hyper field first step - adamIterate hyper field second step‖ := by
  have tame := runs.tame
  have bound_nonneg := tame.bound_nonneg
  have slope_nonneg := tame.lipschitz_nonneg
  have average := runs.abs_change_le coordinate tame.beta2_nonneg tame.beta2_lt tame.memory2
  have root1 := runs.abs_root_sub_le coordinate
  have root2 := runs.symm.abs_root_sub_le coordinate
  have roots := runs.abs_roots_sub_le coordinate
  have here : |field center coordinate| ≤ bound :=
    (norm_le_pi_norm (field center) coordinate).trans (tame.field_le _ runs.inside)
  set distance := ‖adamIterate hyper field first step - adamIterate hyper field second step‖
    with distance_eq
  have distance_nonneg : 0 ≤ distance := norm_nonneg _
  set change := fderiv ℝ field center (adamIterate hyper field first step -
    adamIterate hyper field second step) coordinate
  set slope := field center coordinate
  set seen := fun past => field (adamIterate hyper field first past) coordinate with seen_eq
  set seen' := fun past => field (adamIterate hyper field second past) coordinate with seen'_eq
  have products := abs_weightedAverage_le_of_fade (step := step) tame.beta2_nonneg tame.beta2_lt
    tame.one_le_growth tame.fade_nonneg tame.fade_lt tame.memory2
    (value := fun past => (seen past - seen' past) * (seen past + seen' past - 2 * slope))
    (bound := fun age => 2 * lipschitz * distance * error +
      4 * lipschitz * distance * bound * lateIndicator delay age)
    (fun age => add_nonneg (mul_nonneg (by positivity) runs.error_nonneg)
      (mul_nonneg (by positivity) (lateIndicator_nonneg delay age)))
    (runs.fading_le (mul_nonneg (by positivity) runs.error_nonneg) (by positivity))
    fun past member => by
      have factor1 := tame.abs_field_sub_le runs.stays runs.stays' (tame.norm_iterate_sub_le
        runs.stays runs.stays' step past member) coordinate
      have near1 := tame.abs_seen_sub_center_le runs.stays runs.inside runs.error_nonneg runs.close
        runs.entered runs.late coordinate past
      have near2 := tame.abs_seen_sub_center_le runs.stays' runs.inside runs.error_nonneg runs.close
        runs.entered' runs.late coordinate past
      have factor2 : |seen past + seen' past - 2 * slope| ≤
          2 * (error + 2 * bound * lateIndicator delay (step - past)) := by
        have split : seen past + seen' past - 2 * slope =
            (seen past - slope) + (seen' past - slope) := by ring
        rw [split]
        exact (abs_add_le _ _).trans ((add_le_add near1 near2).trans (le_of_eq (by ring)))
      rw [abs_mul]
      refine (mul_le_mul factor1 factor2 (abs_nonneg _) (mul_nonneg slope_nonneg
        (mul_nonneg (pow_nonneg (zero_le_one.trans tame.one_le_growth) _) distance_nonneg))).trans
        (le_of_eq ?_)
      rw [← distance_eq]
      ring
  have products' : |weightedAverage hyper.beta2 step fun past =>
      (seen past - seen' past) * (seen past + seen' past - 2 * slope)| ≤
      2 * lipschitz * distance * precision := by
    refine products.trans (le_trans (le_of_eq ?_)
      (mul_le_mul_of_nonneg_left runs.small2 (by positivity)))
    ring
  have squares (value : ℕ → ℝ) : rootAverage hyper.beta2 step value ^ 2 =
      weightedAverage hyper.beta2 step fun past => value past ^ 2 :=
    Real.sq_sqrt (weightedAverage_nonneg tame.beta2_nonneg tame.beta2_lt fun _ => sq_nonneg _)
  have expand : rootAverage hyper.beta2 step seen ^ 2 - rootAverage hyper.beta2 step seen' ^ 2 =
      weightedAverage hyper.beta2 step (fun past =>
        (seen past - seen' past) * (seen past + seen' past - 2 * slope)) +
      2 * slope * weightedAverage hyper.beta2 step fun past => seen past - seen' past := by
    rw [squares, squares, weightedAverage_sub]
    simp only [weightedAverage, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun past _ => by ring
  set root := rootAverage hyper.beta2 step seen
  set other := rootAverage hyper.beta2 step seen'
  set mean := weightedAverage hyper.beta2 step fun past => seen past - seen' past
  set product := weightedAverage hyper.beta2 step fun past =>
    (seen past - seen' past) * (seen past + seen' past - 2 * slope)
  have split : |slope| * (root - other) - slope * change =
      (product + 2 * slope * (mean - change) -
        ((root - |slope|) + (other - |slope|)) * (root - other)) / 2 := by
    linear_combination (1 / 2 : ℝ) * expand
  have term1 : |2 * slope * (mean - change)| ≤ 2 * bound * (precision * distance) := by
    rw [abs_mul, abs_mul, abs_two]
    exact mul_le_mul (mul_le_mul_of_nonneg_left here zero_le_two) average (abs_nonneg _)
      (by positivity)
  have term2 : |((root - |slope|) + (other - |slope|)) * (root - other)| ≤
      (precision + precision) * (lipschitz / (1 - fade) * distance) := by
    rw [abs_mul]
    exact mul_le_mul ((abs_add_le _ _).trans (add_le_add root1 root2)) roots (abs_nonneg _)
      (add_nonneg runs.precision_nonneg runs.precision_nonneg)
  rw [split, abs_div, abs_two, div_le_iff₀ zero_lt_two]
  refine (abs_sub _ _).trans ((add_le_add ((abs_add_le _ _).trans (add_le_add products' term1))
    term2).trans (le_of_eq ?_))
  ring

/-- **The linear part of an update after the warmup** (`review/flat_spectrum.md`, item WD17). -/
theorem abs_update_sub_le (warm : hyper.warmup < step) (coordinate : ι) :
    |(adamIterate hyper field first (step + 1) - adamIterate hyper field second (step + 1))
          coordinate -
        ((adamIterate hyper field first step - adamIterate hyper field second step) coordinate -
          hyper.rate * (hyper.decay * (adamIterate hyper field first step -
              adamIterate hyper field second step) coordinate +
            hyper.eps / (|field center coordinate| + hyper.eps) ^ 2 *
              fderiv ℝ field center (adamIterate hyper field first step -
                adamIterate hyper field second step) coordinate))| ≤
      hyper.rate * (linearConstant hyper lipschitz bound fade * (precision *
        ‖adamIterate hyper field first step - adamIterate hyper field second step‖)) := by
  have tame := runs.tame
  have moments := runs.abs_change_le coordinate tame.beta1_nonneg tame.beta1_lt tame.memory1
  rw [← weightedAverage_sub] at moments
  have slopes := abs_direction_sub_linear_le (linear := lipschitz)
    (roots := lipschitz / (1 - fade)) (mixed := lipschitz + bound + lipschitz / (1 - fade))
    tame.eps_pos (rootAverage_nonneg _) (rootAverage_nonneg _) runs.precision_nonneg (norm_nonneg _)
    tame.lipschitz_nonneg (div_nonneg tame.lipschitz_nonneg (by linarith [tame.fade_lt]))
    (add_nonneg (add_nonneg tame.lipschitz_nonneg tame.bound_nonneg)
      (div_nonneg tame.lipschitz_nonneg (by linarith [tame.fade_lt])))
    ((norm_le_pi_norm (field center) coordinate).trans (tame.field_le _ runs.inside))
    ((norm_le_pi_norm (fderiv ℝ field center _) coordinate).trans
      ((ContinuousLinearMap.le_opNorm _ _).trans
        (mul_le_mul_of_nonneg_right runs.slope_le (norm_nonneg _))))
    (runs.abs_roots_sub_le coordinate) moments (runs.symm.abs_average_sub_le coordinate)
    (runs.abs_root_sub_le coordinate) (runs.symm.abs_root_sub_le coordinate)
    (runs.abs_aligned_le coordinate)
  have rate_eq : hyper.rateAt (step + 1) = hyper.rate := Hyper.rateAt_of_lt (by simpa using warm)
  have split : (adamIterate hyper field first (step + 1) - adamIterate hyper field second (step + 1))
        coordinate -
      ((adamIterate hyper field first step - adamIterate hyper field second step) coordinate -
        hyper.rate * (hyper.decay * (adamIterate hyper field first step -
            adamIterate hyper field second step) coordinate +
          hyper.eps / (|field center coordinate| + hyper.eps) ^ 2 *
            fderiv ℝ field center (adamIterate hyper field first step -
              adamIterate hyper field second step) coordinate)) =
      -(hyper.rate * (adamSlope hyper field first step coordinate -
        adamSlope hyper field second step coordinate -
        hyper.eps / (|field center coordinate| + hyper.eps) ^ 2 *
          fderiv ℝ field center (adamIterate hyper field first step -
            adamIterate hyper field second step) coordinate)) := by
    simp only [Pi.sub_apply, adamIterate_succ_apply tame.beta2_nonneg tame.beta2_lt, rate_eq]
    ring
  rw [split, abs_neg, abs_mul, abs_of_nonneg tame.rate_nonneg]
  exact mul_le_mul_of_nonneg_left slopes tame.rate_nonneg

end NearRuns

end Transformer.Grokking.Protocol.AdamConvergence
