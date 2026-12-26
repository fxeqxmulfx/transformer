module

public import Transformer.CapriMilli.Renaming.FirstStep

/-!
# The slope that an undecayed number tells after the first update

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial` and `adamw`. The theorems are not
in the source.

A gain of the network starts at `1` and is not decayed. So after the first update it is
`1 - rate · g / (|g| + ε)`, and it tells its slope `g`, however small the rate is (`ae_told_eq`).
The other numbers tell the start, up to an error that goes to `0` with the rate. So as the rate goes
to `0`, the mean of the told slope, with a weight that depends on all numbers after the update, goes
to the mean of the slope at the start with the weight of the start (`tendsto_integral_told`).
`SmallRate` draws the conclusion for two programs with one law.
-/

@[expose] public section

open Filter MeasureTheory Topology

namespace Transformer.CapriMilli.Renaming

variable {index draws : Type*} [Fintype index] [Fintype draws] {law : Measure (index → ℝ)}
  [IsProbabilityMeasure law] {eps : ℝ} {decay : index → ℝ}
  {fields : draws → (index → ℝ) → index → ℝ} {place : index} {value : ℝ}

/-- A weight that is positive in the ball around `point` and `0` outside. -/
noncomputable def bump (point : index → ℝ) (radius : ℝ) (weights : index → ℝ) : ℝ :=
  max 0 (radius - dist weights point)

theorem continuous_bump (point : index → ℝ) (radius : ℝ) : Continuous (bump point radius) :=
  continuous_const.max (continuous_const.sub (continuous_id.dist continuous_const))

theorem bump_of_notMem {point weights : index → ℝ} {radius : ℝ}
    (outside : weights ∉ Metric.ball point radius) : bump point radius weights = 0 := by
  rw [Metric.mem_ball, not_lt] at outside
  exact max_eq_left (sub_nonpos.2 outside)

/-- The weight times a slope that is read off a step is at most the radius times the bound. -/
theorem norm_bump_mul_slopeOf_le (eps_pos : 0 < eps) {bound radius : ℝ} (bound_nonneg : 0 ≤ bound)
    (radius_pos : 0 < radius) (point weights : index → ℝ) (slope : ℝ) :
    ‖bump point radius weights * slopeOf eps bound (firstStep eps slope)‖ ≤
      radius * (bound + eps) := by
  rw [norm_mul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (le_max_left _ _)]
  exact mul_le_mul (max_le radius_pos.le (sub_le_self _ dist_nonneg))
    (abs_slopeOf_le eps_pos bound_nonneg _) (abs_nonneg _) radius_pos.le

omit [Fintype draws] [IsProbabilityMeasure law] in
/-- **The slope that the number at `place` tells after the first update**, with the weight. -/
theorem ae_told_eq (free : decay place = 0) (fixed : ∀ᵐ start ∂law, start place = value) {rate : ℝ}
    (rate_pos : 0 < rate) (point : index → ℝ) (radius bound : ℝ) (draw : draws) :
    ∀ᵐ start ∂law, bump point radius (firstUpdate rate eps decay (fields draw start) start) *
        slopeOf eps bound ((value -
          firstUpdate rate eps decay (fields draw start) start place) / rate) =
      bump point radius (firstUpdate rate eps decay (fields draw start) start) *
        slopeOf eps bound (firstStep eps (fields draw start place)) := by
  filter_upwards [fixed] with start start_eq
  have step : (value - firstUpdate rate eps decay (fields draw start) start place) / rate =
      firstStep eps (fields draw start place) := by
    rw [firstUpdate, free, start_eq]
    field_simp
    ring
  rw [step]

/-- As the rate goes to `0`, the mean of the told slope goes to that of the slope at the start. -/
theorem tendsto_integral_told (eps_pos : 0 < eps) (free : decay place = 0)
    (fixed : ∀ᵐ start ∂law, start place = value) (continuous : ∀ draw, Continuous (fields draw))
    {bound radius : ℝ} (bound_nonneg : 0 ≤ bound) (radius_pos : 0 < radius)
    (point : index → ℝ) :
    Tendsto (fun rate => ∫ weights, bump point radius weights *
        slopeOf eps bound ((value - weights place) / rate)
          ∂firstUpdateLaw law eps decay fields rate) (𝓝[>] 0)
      (𝓝 (∑ draw, ∫ start, bump point radius start *
        slopeOf eps bound (firstStep eps (fields draw start place)) ∂law)) := by
  have reading (draw : draws) : Continuous fun start =>
      slopeOf eps bound (firstStep eps (fields draw start place)) :=
    (continuous_slopeOf eps_pos bound_nonneg).comp ((continuous_firstStep eps_pos).comp
      ((continuous_apply place).comp (continuous draw)))
  have limit := tendsto_finsetSum Finset.univ fun (draw : draws) _ =>
    tendsto_integral_filter_of_dominated_convergence (μ := law)
      (F := fun rate start =>
        bump point radius (firstUpdate rate eps decay (fields draw start) start) *
          slopeOf eps bound (firstStep eps (fields draw start place)))
      (fun _ => radius * (bound + eps)) (.of_forall fun rate =>
        (((continuous_bump point radius).comp (continuous_firstUpdate eps_pos rate decay
          (continuous draw))).mul (reading draw)).aestronglyMeasurable)
      (.of_forall fun rate => .of_forall fun start =>
        norm_bump_mul_slopeOf_le eps_pos bound_nonneg radius_pos point _ _) (integrable_const _)
          (.of_forall fun start => (((continuous_bump point radius).tendsto start).comp
            (tendsto_firstUpdate eps decay (fields draw start) start)).mul_const _)
  refine limit.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with rate rate_pos
  have line : Continuous fun weights : index → ℝ => (value - weights place) / rate := by fun_prop
  have value_continuous : Continuous fun weights : index → ℝ => bump point radius weights *
      slopeOf eps bound ((value - weights place) / rate) :=
    (continuous_bump point radius).mul ((continuous_slopeOf eps_pos bound_nonneg).comp line)
  rw [integral_firstUpdateLaw eps_pos continuous value_continuous.stronglyMeasurable
      (bound := radius * (bound + eps)) fun draw =>
        (ae_told_eq free fixed rate_pos point radius bound draw).mono fun start same => same ▸
          norm_bump_mul_slopeOf_le eps_pos bound_nonneg radius_pos point _ _]
  exact Finset.sum_congr rfl fun draw _ =>
    integral_congr_ae ((ae_told_eq free fixed rate_pos point radius bound draw).mono
      fun _ same => same.symm)

/-! The witness: a number that starts at `1`, with its value there as the slope. -/

example := tendsto_integral_told (law := Measure.dirac (1 : Fin 1 → ℝ)) (eps := 1) one_pos
  (decay := 0) (place := 0) rfl (value := 1) (by simp [ae_dirac_eq])
  (fields := fun (_ : Unit) start => start) (fun _ => continuous_id) (bound := 2) (radius := 1)
  zero_le_two one_pos 1

example := ae_told_eq (law := Measure.dirac (1 : Fin 1 → ℝ)) (eps := 1) (decay := 0) (place := 0)
  rfl (value := 1) (by simp [ae_dirac_eq]) (fields := fun (_ : Unit) start => start)
  (rate := 1 / 2) (by norm_num) 1 1 2 ()

example := bump_of_notMem (point := (0 : Fin 1 → ℝ)) (weights := 1) (radius := 1) (by simp)

example := norm_bump_mul_slopeOf_le (eps := 1) one_pos (bound := 2) (radius := 1) zero_le_two
  one_pos (0 : Fin 1 → ℝ) 0 1

end Transformer.CapriMilli.Renaming
