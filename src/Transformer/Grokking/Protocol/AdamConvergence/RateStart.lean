module

public import Transformer.Grokking.Protocol.AdamConvergence.RateOvershoot
public import Transformer.Grokking.Protocol.AdamConvergence.RateRest

/-!
# Runs of AdamW in one coordinate near a sharp minimum

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares). The gradient of one coordinate depends on that coordinate
alone (`separate`) and vanishes at `center`. `offset_succ` writes an update after the warmup as
`u ↦ (1 - rate · decay) u - gain · m` with `gain = rate / (1 - β₁ ^ step) / (√v̂ + ε)`. A
curvature above the flip weight leaves room for a positive bound on the root `√v̂` of the corrected
second moment under which the gain is still too large (`exists_width`). The runs are followed in
`RateGrows`, and the theorems about them are in `RateRepels` and `RateArrives`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology

/-- A gradient that vanishes at `center` with the derivative `curvature > low` is at least
`low · |u|` and at most `(|curvature| + 1) |u|` near `center`. -/
lemma exists_slope_bounds {slope : ℝ → ℝ} {center curvature low : ℝ}
    (smooth : HasDerivAt slope curvature center) (rest : slope center = 0)
    (less : low < curvature) :
    ∃ radius > 0, ∀ value, |value - center| ≤ radius →
      low * (value - center) ^ 2 ≤ slope value * (value - center) ∧
        |slope value| ≤ (|curvature| + 1) * |value - center| := by
  have tolerance_pos : 0 < min 1 (curvature - low) := lt_min one_pos (by linarith)
  obtain ⟨radius, radius_pos, near⟩ := Metric.eventually_nhds_iff.1
    ((hasDerivAt_iff_isLittleO.1 smooth).def tolerance_pos)
  refine ⟨radius / 2, by positivity, fun value close => ?_⟩
  have error := near (y := value) (by rw [Real.dist_eq]; linarith)
  rw [rest, sub_zero, smul_eq_mul, Real.norm_eq_abs, Real.norm_eq_abs] at error
  have error1 := error.trans (mul_le_mul_of_nonneg_right (min_le_left _ _) (abs_nonneg _))
  have error2 := error.trans (mul_le_mul_of_nonneg_right (min_le_right _ _) (abs_nonneg _))
  constructor
  · have product : |(slope value - (value - center) * curvature) * (value - center)| ≤
        (curvature - low) * (value - center) ^ 2 := by
      rw [abs_mul, ← sq_abs (value - center), sq, ← mul_assoc]
      exact mul_le_mul_of_nonneg_right error2 (abs_nonneg _)
    nlinarith [(abs_le.1 product).1]
  · calc |slope value| = |(slope value - (value - center) * curvature) +
          (value - center) * curvature| := by rw [sub_add_cancel]
      _ ≤ 1 * |value - center| + |value - center| * |curvature| :=
          (abs_add_le _ _).trans (add_le_add error1 (abs_mul _ _).le)
      _ = _ := by ring

variable {ι : Type*} {hyper : Hyper} {decays : ι → Bool} {field : (ι → ℝ) → ι → ℝ}
  {start : ι → ℝ} {i : ι} {slope : ℝ → ℝ} {center curvature low : ℝ}

/-- The factor of the first moment in update `step`: `rate / (1 - β₁ ^ step) / (√v̂ + ε)`. -/
noncomputable def momentGain (hyper : Hyper) (step : ℕ) (second : ℝ) : ℝ :=
  hyper.rate / (1 - hyper.beta1 ^ step) / (√second / √(1 - hyper.beta2 ^ step) + hyper.eps)

/-- The offset of a coordinate after an update at the peak rate. -/
lemma offset_succ (free : coordinateDecay hyper.decay decays i * center = 0) {step : ℕ}
    (late : hyper.warmup < step) :
    (partialAdamRun hyper decays field start (step + 1)).params i - center =
      (1 - hyper.rate * coordinateDecay hyper.decay decays i) *
          ((partialAdamRun hyper decays field start step).params i - center) -
        momentGain hyper (step + 1)
            ((partialAdamRun hyper decays field start (step + 1)).second i) *
          (partialAdamRun hyper decays field start (step + 1)).first i := by
  have update := partialAdamPath_succ_apply hyper decays field start step i
  rw [Hyper.rateAt_of_lt (by omega : hyper.warmup < step + 1 - 1), partialAdamDirection] at update
  change (partialAdamRun hyper decays field start (step + 1)).params i = _ at update
  rw [update, momentGain]
  change (partialAdamRun hyper decays field start step).params i - _ - center = _
  change (partialAdamRun hyper decays field start step).params i - hyper.rate *
    (coordinateDecay hyper.decay decays i *
      (partialAdamRun hyper decays field start step).params i + _) - center = _
  linear_combination (-hyper.rate) * free

/-- A curvature above the flip weight leaves room for a positive scale of the second moment. -/
lemma exists_width (steady : SteadyHyper hyper) {decay : ℝ} (shrinks : hyper.rate * decay ≤ 1)
    (steep : flipWeight hyper decay 0 < low) :
    0 < low ∧ ∃ width > 0, 1 + (1 - hyper.rate * decay) < hyper.rate / (width + hyper.eps) *
      (low * ((1 - hyper.beta1) / (1 + hyper.beta1))) := by
  have rate_pos := steady.rate_pos
  have eps_pos := steady.eps_pos
  have room : 0 < 1 - hyper.beta1 := by linarith [steady.beta1_lt]
  have more : 0 < 1 + hyper.beta1 := by linarith [steady.beta1_pos]
  have two_pos : 0 < 2 - hyper.rate * decay := by linarith
  rw [flipWeight_zero_slope steady, div_lt_iff₀ (by positivity)] at steep
  have low_pos : 0 < low := by
    by_contra! nonpositive
    have : 0 < (2 - hyper.rate * decay) * (1 + hyper.beta1) * hyper.eps := by positivity
    nlinarith [mul_nonneg (neg_nonneg.2 nonpositive) (mul_pos rate_pos room).le]
  refine ⟨low_pos, ?_⟩
  set height := low * (hyper.rate * (1 - hyper.beta1)) with height_eq
  set price := (2 - hyper.rate * decay) * (1 + hyper.beta1) with price_eq
  have price_pos : 0 < price := by positivity
  refine ⟨(height - price * hyper.eps) / (2 * price), div_pos (by linarith) (by positivity), ?_⟩
  have scale_pos : 0 < (height - price * hyper.eps) / (2 * price) + hyper.eps :=
    add_pos (div_pos (by linarith) (by positivity)) eps_pos
  have product : hyper.rate / ((height - price * hyper.eps) / (2 * price) + hyper.eps) *
      (low * ((1 - hyper.beta1) / (1 + hyper.beta1))) = height /
        ((1 + hyper.beta1) * ((height - price * hyper.eps) / (2 * price) + hyper.eps)) := by
    rw [height_eq]
    field_simp
  rw [product, lt_div_iff₀ (by positivity)]
  have expand : (1 + (1 - hyper.rate * decay)) *
      ((1 + hyper.beta1) * ((height - price * hyper.eps) / (2 * price) + hyper.eps)) =
      (height + price * hyper.eps) / 2 := by
    rw [show (1 + (1 - hyper.rate * decay)) * ((1 + hyper.beta1) *
      ((height - price * hyper.eps) / (2 * price) + hyper.eps)) =
        price * ((height - price * hyper.eps) / (2 * price) + hyper.eps) by rw [price_eq]; ring]
    field_simp
    ring
  rw [expand]
  linarith

/-! The witnesses: the constants of the source, whose flip weight without decay is `38 / 10⁵`, and
one coordinate with the gradient `x`. -/

example := exists_slope_bounds (slope := id) (hasDerivAt_id 0) rfl (one_half_lt_one (α := ℝ))

example := exists_width (hyper := Hyper.source 1) (decay := 0) (low := 1) steadyHyper_source
  (by simp) (by rw [flipWeight_zero_slope steadyHyper_source]; norm_num [Hyper.source])

example := offset_succ (hyper := Hyper.source 1) (decays := fun _ : Unit => false) (field := id)
  (start := 1) (i := ()) (center := 0) (by simp) (step := 11) (by norm_num [Hyper.source])

end Transformer.Grokking.Protocol.AdamConvergence
