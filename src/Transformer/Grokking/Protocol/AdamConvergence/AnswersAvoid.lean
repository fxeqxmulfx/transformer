module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSaddle

/-!
# Full-batch AdamW avoids strict saddles of its penalized loss

Source: arXiv:1710.07406 (Lee et al., *First-order methods almost always avoid strict saddle
points*), §4, for AdamW with both moments, bias correction, warmup, `ε > 0` and decoupled decay
(openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`); `review/flat_spectrum.md`, items
WD17 and WD20.

For a gradient field with a continuous and symmetric derivative, a ball and a margin there is a
rate bound such that for every smaller rate and every warmup, almost every start has: if the run
stays in the ball and converges, the second-order form of `loss + ε Σ h` at the limit is at least
`-margin · |d|²` (`exists_rateBound_ae_curvature`).

The margin comes from the moments: they delay the gradient by a time that does not shrink with the
rate, which moves the growth rates of an update by an amount proportional to the rate squared. A
saddle that bends down less than that is not excluded at a given rate. The rate bound depends on
the margin and the ball, and not on the saddle points, of which there may be infinitely many.
Whether the run converges is not treated here.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Metric Filter MeasureTheory Topology

/-- A linear function of a small nonnegative number is small. -/
lemma exists_small_mul_le (slope : ℝ) {room : ℝ} (room_pos : 0 < room) :
    ∃ size > 0, ∀ value, 0 ≤ value → value ≤ size → slope * value ≤ room := by
  refine ⟨room / (|slope| + 1), by positivity, fun value nonneg small => ?_⟩
  rw [le_div_iff₀ (by positivity)] at small
  nlinarith [mul_le_mul_of_nonneg_right (le_abs_self slope) nonneg]

variable {ι : Type*} [Fintype ι] {field : (ι → ℝ) → ι → ℝ}
  {beta1 beta2 eps decay radius lipschitz bound margin : ℝ}

/-- **Small rates have small errors**: the conditions `SmallErrors` hold for every small rate and
every warmup, with an error, a precision and a delay that do not depend on the rate. -/
theorem exists_rate_smallErrors (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_nonneg : 0 ≤ decay)
    (margin_pos : 0 < margin) (lipschitz_nonneg : 0 ≤ lipschitz) (bound_nonneg : 0 ≤ bound)
    (field_sub_le : ∀ first ∈ closedBall (0 : ι → ℝ) radius,
      ∀ second ∈ closedBall (0 : ι → ℝ) radius,
        ‖field first - field second‖ ≤ lipschitz * ‖first - second‖)
    (field_le : ∀ point ∈ closedBall (0 : ι → ℝ) radius, ‖field point‖ ≤ bound)
    (slope_le : ∀ point ∈ closedBall (0 : ι → ℝ) radius, ‖fderiv ℝ field point‖ ≤ lipschitz) :
    ∃ (error precision : ℝ) (delay : ℕ), ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∀ warmup : ℕ, SmallErrors ⟨rate, warmup, beta1, beta2, eps, decay⟩ field radius lipschitz bound
        (fadeRatio beta1 beta2) error precision margin delay := by
  have fade_lt := fadeRatio_lt_one beta1_lt beta2_lt
  have fade_nonneg : 0 ≤ fadeRatio beta1 beta2 := Real.sqrt_nonneg _
  set fade := fadeRatio beta1 beta2
  have room_pos : 0 < 1 - fade := by linarith
  have room_le : 1 - fade ≤ 1 := by linarith
  obtain ⟨linear, linear_eq⟩ : ∃ linear, linear =
      linearConstant ⟨0, 0, beta1, beta2, eps, decay⟩ lipschitz bound fade := ⟨_, rfl⟩
  obtain ⟨drift, drift_eq⟩ : ∃ drift, drift =
      driftConstant ⟨0, 0, beta1, beta2, eps, decay⟩ lipschitz bound fade := ⟨_, rfl⟩
  have height_pos : 0 < margin * (eps / (bound + eps) ^ 2) / (Fintype.card ι + 1) / 4 := by
    positivity
  obtain ⟨precision, precision_pos, precise⟩ := exists_small_mul_le
    (√(Fintype.card ι) * ((bound + eps) / eps) * linear) height_pos
  have third_pos : 0 < precision * (1 - fade) / 3 := by positivity
  have half_pos' : 0 < precision ^ 2 * (1 - fade) / 2 := by positivity
  obtain ⟨old1, old1_pos, faded1⟩ := exists_small_mul_le (2 * lipschitz) third_pos
  obtain ⟨old2, old2_pos, faded2⟩ := exists_small_mul_le (2 * bound) third_pos
  obtain ⟨old3, old3_pos, faded3⟩ := exists_small_mul_le (8 * bound ^ 2) half_pos'
  obtain ⟨delay, old⟩ := exists_pow_lt_of_lt_one (lt_min old1_pos (lt_min old2_pos old3_pos)) fade_lt
  have left_nonneg : 0 ≤ fade ^ delay := pow_nonneg fade_nonneg delay
  have faded1' := faded1 _ left_nonneg (old.le.trans (min_le_left _ _))
  have faded2' := faded2 _ left_nonneg (old.le.trans ((min_le_right _ _).trans (min_le_left _ _)))
  have faded3' := faded3 _ left_nonneg (old.le.trans ((min_le_right _ _).trans (min_le_right _ _)))
  obtain ⟨tameBound, tameBound_pos, tame⟩ := exists_rate_tameHyper (field := field)
    (radius := radius) beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_nonneg
    lipschitz_nonneg bound_nonneg field_sub_le field_le
  obtain ⟨rate1, rate1_pos, slow1⟩ := exists_small_mul_le (lipschitz * drift * (1 / (1 - fade)))
    third_pos
  obtain ⟨rate2, rate2_pos, slow2⟩ := exists_small_mul_le
    (√(Fintype.card ι) * (decay + lipschitz / eps)) one_pos
  refine ⟨precision * (1 - fade) / 3, precision, delay, min tameBound (min rate1 rate2),
    lt_min tameBound_pos (lt_min rate1_pos rate2_pos), fun rate rate_pos rate_lt warmup => ?_⟩
  have rate_le1 := slow1 rate rate_pos.le (rate_lt.le.trans ((min_le_right _ _).trans
    (min_le_left _ _)))
  have rate_le2 := slow2 rate rate_pos.le (rate_lt.le.trans ((min_le_right _ _).trans
    (min_le_right _ _)))
  have same_drift : driftConstant ⟨rate, warmup, beta1, beta2, eps, decay⟩ lipschitz bound fade =
      drift := drift_eq.symm
  have same_linear : linearConstant ⟨rate, warmup, beta1, beta2, eps, decay⟩ lipschitz bound fade =
      linear := linear_eq.symm
  refine ⟨tame rate rate_pos.le (rate_lt.le.trans (min_le_left _ _)) warmup, rate_pos, slope_le,
    third_pos, precision_pos.le, ?_, ?_, ?_, ?_, margin_pos, ?_⟩
  · rw [same_drift, div_le_iff₀ room_pos]
    linarith
  · rw [div_le_iff₀ room_pos]
    linarith
  · rw [div_le_iff₀ room_pos]
    nlinarith [mul_nonneg (mul_nonneg (sq_nonneg precision) room_pos.le) fade_nonneg]
  · linarith
  · rw [same_linear, bendHeight, ← mul_assoc]
    exact precise precision precision_pos.le le_rfl

/-- **Full-batch AdamW avoids strict saddles of its penalized loss** (arXiv:1710.07406, §4;
`review/flat_spectrum.md`, item WD17). Let the gradient field have a continuous symmetric
derivative, let `0 ≤ β₁, β₂ < 1`, `ε > 0` and `decay ≥ 0`. For every ball and every margin there is
a `rateBound > 0` such that for every rate below it and every warmup, almost every start has: if
the run stays in the ball and converges, the second-order form of `loss + ε Σ h` at the limit is at
least `-margin · |d|²`. -/
theorem exists_rateBound_ae_curvature (smooth : ContDiff ℝ 1 field)
    (symmetric : ∀ center first second : ι → ℝ, ∑ i, fderiv ℝ field center first i * second i =
      ∑ i, first i * fderiv ℝ field center second i)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_nonneg : 0 ≤ decay) (margin_pos : 0 < margin)
    (radius : ℝ) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ warmup : ℕ, ∀ᵐ start : ι → ℝ,
      (∀ step, adamIterate ⟨rate, warmup, beta1, beta2, eps, decay⟩ field start step ∈
        closedBall 0 radius) → ∀ limit,
      Tendsto (adamIterate ⟨rate, warmup, beta1, beta2, eps, decay⟩ field start) atTop (𝓝 limit) →
      ∀ direction, -margin * ∑ index, direction index ^ 2 ≤
        penalizedCurvature field eps decay limit direction := by
  obtain ⟨lipschitz, bound, lipschitz_nonneg, bound_nonneg, field_sub_le, field_le, slope_le⟩ :=
    exists_lipschitz_bound smooth radius
  obtain ⟨error, precision, delay, rateBound, rateBound_pos, errors⟩ := exists_rate_smallErrors
    beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_nonneg margin_pos lipschitz_nonneg
    bound_nonneg field_sub_le field_le slope_le
  exact ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt warmup =>
    ae_curvature_ge_of_small smooth symmetric (errors rate rate_pos rate_lt warmup)⟩

/-- The gradient `(x, y) ↦ (x, -y)` of the saddle `(x² - y²)/2`. -/
noncomputable def saddleField : (Fin 2 → ℝ) →L[ℝ] Fin 2 → ℝ :=
  ContinuousLinearMap.pi ![ContinuousLinearMap.proj 0, -ContinuousLinearMap.proj 1]

/-- The saddle `(x² - y²)/2` with the source's `β₁` and `β₂`, `ε = 1` and `decay = 1/2`. At `0` the
second-order form is `(3/2) x² - (1/2) y²`, below `-(1/4) (x² + y²)` at `(0, 1)`: almost no run
that stays in the unit ball converges to `0`. -/
example := exists_rateBound_ae_curvature (field := saddleField) (beta1 := 9 / 10)
  (beta2 := 49 / 50) (eps := 1) (decay := 1 / 2) (margin := 1 / 4) saddleField.contDiff
  (fun center first second => by
    rw [saddleField.fderiv]
    simp [saddleField, Fin.sum_univ_two])
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos (by norm_num) (by norm_num) 1

end Transformer.Grokking.Protocol.AdamConvergence

