module

public import Transformer.Grokking.Protocol.AdamConvergence.RateGrows

/-!
# A sharp minimum repels the run of AdamW from zero moments, in one coordinate

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares). `RateAvoid` is about almost every state of all coordinates and
cannot speak of one run from zero moments. Here the gradient of one coordinate depends on that
coordinate alone (`separate`), it vanishes at `center`, and its derivative there exceeds the flip
weight `(2 - rate · decay) (1 + β₁) ε / (rate (1 - β₁))`.

Without warmup every run from zero moments that starts away from `center` is at some update farther
from it than a fixed radius (`exists_radius_leaves`), however near it starts. It may come back: that
the run does not converge to `center` is not said here (`RateArrives` tells how it would have to).

The gradient need only be differentiable at `center`. The coordinates of a trained network are not
separate, so this is a model of one direction and not a statement about the network.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology

variable {ι : Type*} {hyper : Hyper} {decays : ι → Bool} {field : (ι → ℝ) → ι → ℝ}
  {start : ι → ℝ} {i : ι} {slope : ℝ → ℝ} {center curvature low : ℝ}

/-- While the gradients of a coordinate are at most `size`, the root of its corrected second moment
is. -/
lemma corrected_root_le (steady : SteadyHyper hyper) {size : ℝ} (size_nonneg : 0 ≤ size)
    (bounded : ∀ step, |field (partialAdamRun hyper decays field start step).params i| ≤ size)
    (step : ℕ) : √((partialAdamRun hyper decays field start (step + 1)).second i) /
      √(1 - hyper.beta2 ^ (step + 1)) ≤ size := by
  have rest_nonneg : 0 ≤ 1 - hyper.beta2 := by linarith [steady.beta2_lt]
  have total (count : ℕ) : (partialAdamRun hyper decays field start count).second i ≤
      (1 - hyper.beta2 ^ count) * size ^ 2 := by
    induction count with
    | zero => simp [partialAdamRun]
    | succ count previous =>
      have square : field (partialAdamRun hyper decays field start count).params i ^ 2 ≤ size ^ 2 :=
        sq_le_sq' (by linarith [(abs_le.1 (bounded count)).1]) (abs_le.1 (bounded count)).2
      calc (partialAdamRun hyper decays field start (count + 1)).second i =
            hyper.beta2 * (partialAdamRun hyper decays field start count).second i +
              (1 - hyper.beta2) *
                field (partialAdamRun hyper decays field start count).params i ^ 2 := rfl
        _ ≤ hyper.beta2 * ((1 - hyper.beta2 ^ count) * size ^ 2) +
              (1 - hyper.beta2) * size ^ 2 := by
            have := steady.beta2_pos
            gcongr
        _ = _ := by ring
  have correction_pos := one_sub_pow_pos steady.beta2_pos.le steady.beta2_lt (Nat.succ_pos step)
  rw [div_le_iff₀ (Real.sqrt_pos.2 correction_pos)]
  refine (Real.sqrt_le_sqrt (total (step + 1))).trans (le_of_eq ?_)
  rw [Real.sqrt_mul correction_pos.le, Real.sqrt_sq size_nonneg, mul_comm]

/-- **A sharp minimum repels the run from zero moments**: if the derivative of the gradient at
`center` exceeds the flip weight and there is no warmup, every run whose coordinate does not start
at `center` is at some update farther from `center` than a fixed radius. -/
theorem exists_radius_leaves (steady : SteadyHyper hyper) (immediate : hyper.warmup = 0)
    (separate : ∀ point, field point i = slope (point i))
    (smooth : HasDerivAt slope curvature center) (rest : slope center = 0)
    (free : coordinateDecay hyper.decay decays i * center = 0)
    (steep : flipWeight hyper (coordinateDecay hyper.decay decays i) 0 < curvature) :
    ∃ radius > 0, ∀ start : ι → ℝ, start i ≠ center → ∃ step,
      radius < |(partialAdamRun hyper decays field start step).params i - center| := by
  have shrinks : hyper.rate * coordinateDecay hyper.decay decays i ≤ 1 :=
    (mul_le_mul_of_nonneg_left (coordinateDecay_le steady.decay_nonneg decays i)
      steady.rate_pos.le).trans steady.shrinks.le
  obtain ⟨low, low_gt, low_lt⟩ := exists_between steep
  obtain ⟨low_pos, width, width_pos, strong⟩ := exists_width steady shrinks low_gt
  obtain ⟨reach, reach_pos, near⟩ := exists_slope_bounds smooth rest low_lt
  have size_pos : 0 < |curvature| + 1 := by positivity
  refine ⟨min reach (width / (|curvature| + 1)), lt_min reach_pos (div_pos width_pos size_pos),
    fun start apart => ?_⟩
  by_contra! stays
  have bounds (step : ℕ) := near _ ((stays step).trans (min_le_left _ _))
  have scales := corrected_root_le (hyper := hyper) (decays := decays) (field := field)
    (start := start) (i := i) steady width_pos.le fun step => by
      rw [separate]
      refine (bounds step).2.trans ?_
      calc (|curvature| + 1) * |(partialAdamRun hyper decays field start step).params i - center| ≤
            (|curvature| + 1) * (width / (|curvature| + 1)) :=
            mul_le_mul_of_nonneg_left ((stays step).trans (min_le_right _ _)) size_pos.le
        _ = width := by field_simp
  have still : (partialAdamRun hyper decays field start 1).params i = start i := by
    have update := partialAdamPath_succ_apply hyper decays field start 0 i
    rw [Hyper.rateAt_one, zero_mul, sub_zero] at update
    exact update
  have moment : (partialAdamRun hyper decays field start 1).first i =
      (1 - hyper.beta1) * slope (start i) := by
    rw [← separate]
    change hyper.beta1 * 0 + (1 - hyper.beta1) * field start i = _
    ring
  have outward : 0 ≤ (start i - center) * slope (start i) := by
    have := (bounds 0).1
    change low * (start i - center) ^ 2 ≤ slope (start i) * (start i - center) at this
    nlinarith [mul_nonneg low_pos.le (sq_nonneg (start i - center))]
  have height_nonneg : 0 ≤ low * ((1 - hyper.beta1) / (1 + hyper.beta1)) :=
    mul_nonneg low_pos.le (div_nonneg (by linarith [steady.beta1_lt])
      (by linarith [steady.beta1_pos]))
  have grows (count : ℕ) := grows_of_overshoots (start := start) (count := count) steady separate
    free (begun := 1) (by omega) low_pos width_pos strong (fun step _ _ => scales step)
    (fun step _ _ => (bounds step).1) (by
      rw [still, moment]
      refine ⟨sub_ne_zero.2 apart, ?_⟩
      nlinarith [mul_nonneg height_nonneg (sq_nonneg (start i - center)),
        mul_nonneg (by linarith [steady.beta1_lt] : 0 ≤ 1 - hyper.beta1) outward])
  rw [still] at grows
  have offset_pos : 0 < |start i - center| := abs_pos.2 (sub_ne_zero.2 apart)
  obtain ⟨count, large⟩ := pow_unbounded_of_one_lt
    (min reach (width / (|curvature| + 1)) / |start i - center|)
    (by linarith : 1 < hyper.rate / (width + hyper.eps) *
      (low * ((1 - hyper.beta1) / (1 + hyper.beta1))) -
        (1 - hyper.rate * coordinateDecay hyper.decay decays i))
  rw [div_lt_iff₀ offset_pos] at large
  linarith [(grows count).2, stays (1 + count)]

/-! The witnesses: the constants of the source without warmup, whose flip weight without decay is
`38 / 10⁵`, and one coordinate with the gradient `x`. -/

example := exists_radius_leaves (i := ()) (field := id) (slope := id) (decays := fun _ => false)
  steadyHyper_immediate rfl (fun _ => rfl) (hasDerivAt_id 0) rfl (by simp) (by
    rw [flipWeight_zero_slope steadyHyper_immediate]
    norm_num [Hyper.source, coordinateDecay])

example := corrected_root_le (i := ()) (field := fun _ _ => 1) (decays := fun _ => true)
  (start := 0) (size := 1) steadyHyper_source zero_le_one (fun _ => by simp) 4

end Transformer.Grokking.Protocol.AdamConvergence
