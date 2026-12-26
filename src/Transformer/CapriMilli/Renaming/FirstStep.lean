module

public import Mathlib.MeasureTheory.Integral.DominatedConvergence
public import Mathlib.MeasureTheory.Integral.Bochner.Set
public import Mathlib.Topology.MetricSpace.Pseudo.Pi
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchPath

/-!
# The first update of AdamW from a random start

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, at the update `1`, where the
moments and their corrections cancel. The theorems are not in the source.

The first update moves each number by the rate times `decay · w + g / (|g| + ε)`
(`scheduledAdamRun_one`).
`firstUpdateLaw` is the law of the weights after it, when the start has a law and one of finitely
many draws decides which gradient is seen: the sum over the draws, so its total mass is their
number. A step `g / (|g| + ε)` tells the slope `g` (`slopeOf_firstStep`), and `slopeOf` stays
bounded on all steps (`abs_slopeOf_le`). `ToldSlope`, `SmallRate` and `EntireRate` use this.
-/

@[expose] public section

open Filter MeasureTheory Topology

namespace Transformer.CapriMilli.Renaming

open Grokking.Protocol.AdamConvergence (scheduledAdamRun)

variable {index draws : Type*}

/-- The step of the first update for one number, before the rate: `g / (|g| + ε)`. -/
noncomputable def firstStep (eps slope : ℝ) : ℝ := slope / (|slope| + eps)

/-- The weights after the first update of AdamW, for the gradient `slope` at the start. -/
noncomputable def firstUpdate (rate eps : ℝ) (decay slope start : index → ℝ) : index → ℝ :=
  fun place => start place - rate * (decay place * start place + firstStep eps (slope place))

/-- **The first update of AdamW in one formula**: the moments and their corrections cancel. -/
theorem scheduledAdamRun_one (rates : ℕ → ℝ) (decay : index → ℝ) {beta1 beta2 : ℝ}
    (beta1_ne : beta1 ≠ 1) (beta2_ne : beta2 ≠ 1) (eps : ℝ)
    (fields : ℕ → (index → ℝ) → index → ℝ) (start : index → ℝ) :
    (scheduledAdamRun rates decay beta1 beta2 eps fields start 1).params =
      firstUpdate (rates 1) eps decay (fields 1 start) start := by
  have first := sub_ne_zero.2 beta1_ne.symm
  have second := sub_ne_zero.2 beta2_ne.symm
  funext place
  simp only [scheduledAdamRun, Pi.zero_apply, mul_zero, zero_add, pow_one,
    mul_div_cancel_left₀ _ first, mul_div_cancel_left₀ _ second, Real.sqrt_sq_eq_abs, firstUpdate,
    firstStep]

/-- Reads the slope off its step, for slopes of size at most `bound`. -/
noncomputable def slopeOf (eps bound step : ℝ) : ℝ :=
  eps * step / max (1 - |step|) (eps / (bound + eps))

variable {eps : ℝ}

theorem continuous_firstStep (eps_pos : 0 < eps) : Continuous (firstStep eps) :=
  continuous_id.div (continuous_abs.add continuous_const) fun slope =>
    (add_pos_of_nonneg_of_pos (abs_nonneg slope) eps_pos).ne'

theorem one_sub_abs_firstStep (eps_pos : 0 < eps) (slope : ℝ) :
    1 - |firstStep eps slope| = eps / (|slope| + eps) := by
  have total_pos := add_pos_of_nonneg_of_pos (abs_nonneg slope) eps_pos
  rw [firstStep, abs_div, abs_of_pos total_pos]
  field_simp
  ring

theorem abs_firstStep_le_one (eps_pos : 0 < eps) (slope : ℝ) : |firstStep eps slope| ≤ 1 := by
  have rest := one_sub_abs_firstStep eps_pos slope
  have : 0 < eps / (|slope| + eps) := by positivity
  linarith

/-- **A step tells its slope**, up to the bound. -/
theorem slopeOf_firstStep (eps_pos : 0 < eps) {bound slope : ℝ} (small : |slope| ≤ bound) :
    slopeOf eps bound (firstStep eps slope) = slope := by
  have total_pos := add_pos_of_nonneg_of_pos (abs_nonneg slope) eps_pos
  rw [slopeOf, one_sub_abs_firstStep eps_pos, max_eq_left (div_le_div_of_nonneg_left eps_pos.le
    total_pos (add_le_add_left small eps)), firstStep]
  field_simp

theorem continuous_slopeOf (eps_pos : 0 < eps) {bound : ℝ} (bound_nonneg : 0 ≤ bound) :
    Continuous (slopeOf eps bound) := by
  have floor_pos : 0 < eps / (bound + eps) := by positivity
  exact (continuous_const.mul continuous_id).div ((continuous_const.sub continuous_abs).max
    continuous_const) fun step => (floor_pos.trans_le (le_max_right _ _)).ne'

theorem abs_slopeOf_le (eps_pos : 0 < eps) {bound : ℝ} (bound_nonneg : 0 ≤ bound) (slope : ℝ) :
    |slopeOf eps bound (firstStep eps slope)| ≤ bound + eps := by
  have floor_pos : 0 < eps / (bound + eps) := by positivity
  rw [slopeOf, abs_div, abs_mul, abs_of_pos eps_pos, abs_of_pos (floor_pos.trans_le
    (le_max_right _ _))]
  calc eps * |firstStep eps slope| / max (1 - |firstStep eps slope|) (eps / (bound + eps))
      ≤ eps * 1 / (eps / (bound + eps)) :=
        div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left (abs_firstStep_le_one eps_pos _)
          eps_pos.le) floor_pos (le_max_right _ _)
    _ = bound + eps := by field_simp

/-- As the rate goes to `0`, the first update goes to the start. -/
theorem tendsto_firstUpdate (eps : ℝ) (decay slope start : index → ℝ) :
    Tendsto (fun rate => firstUpdate rate eps decay slope start) (𝓝[>] 0) (𝓝 start) := by
  refine tendsto_pi_nhds.2 fun place => ?_
  have line : Continuous fun rate : ℝ => start place -
      rate * (decay place * start place + firstStep eps (slope place)) := by fun_prop
  exact ((line.tendsto 0).mono_left nhdsWithin_le_nhds).trans_eq (by rw [zero_mul, sub_zero])

theorem continuous_firstUpdate (eps_pos : 0 < eps) (rate : ℝ) (decay : index → ℝ)
    {field : (index → ℝ) → index → ℝ} (continuous : Continuous field) :
    Continuous fun start => firstUpdate rate eps decay (field start) start :=
  continuous_pi fun place => (continuous_apply place).sub (continuous_const.mul
    ((continuous_const.mul (continuous_apply place)).add
      ((continuous_firstStep eps_pos).comp ((continuous_apply place).comp continuous))))

variable [Fintype index] [Fintype draws]

/-- The law of the weights after the first update, summed over the draws: `fields draw` is the
gradient that the update sees for a draw. -/
noncomputable def firstUpdateLaw (law : Measure (index → ℝ)) (eps : ℝ) (decay : index → ℝ)
    (fields : draws → (index → ℝ) → index → ℝ) (rate : ℝ) : Measure (index → ℝ) :=
  ∑ draw, law.map fun start => firstUpdate rate eps decay (fields draw start) start

theorem firstUpdateLaw_apply (law : Measure (index → ℝ)) (eps_pos : 0 < eps)
    (decay : index → ℝ) {fields : draws → (index → ℝ) → index → ℝ}
    (continuous : ∀ draw, Continuous (fields draw)) (rate : ℝ) {weights : Set (index → ℝ)}
    (measurable : MeasurableSet weights) :
    firstUpdateLaw law eps decay fields rate weights =
      ∑ draw, law {start | firstUpdate rate eps decay (fields draw start) start ∈ weights} := by
  rw [firstUpdateLaw, _root_.sum_apply]
  exact Finset.sum_congr rfl fun draw _ => Measure.map_apply
    (continuous_firstUpdate eps_pos rate decay (continuous draw)).measurable measurable

/-- The mean of a bounded function of the weights after the first update. -/
theorem integral_firstUpdateLaw {law : Measure (index → ℝ)} [IsProbabilityMeasure law]
    (eps_pos : 0 < eps) {rate : ℝ} {decay : index → ℝ}
    {fields : draws → (index → ℝ) → index → ℝ} (continuous : ∀ draw, Continuous (fields draw))
    {space : Type*} [NormedAddCommGroup space] [NormedSpace ℝ space] {value : (index → ℝ) → space}
    (measurable : StronglyMeasurable value) {bound : ℝ} (le : ∀ draw, ∀ᵐ start ∂law,
      ‖value (firstUpdate rate eps decay (fields draw start) start)‖ ≤ bound) :
    ∫ weights, value weights ∂firstUpdateLaw law eps decay fields rate =
      ∑ draw, ∫ start, value (firstUpdate rate eps decay (fields draw start) start) ∂law := by
  have moves (draw : draws) : Measurable fun start =>
      firstUpdate rate eps decay (fields draw start) start :=
    (continuous_firstUpdate eps_pos rate decay (continuous draw)).measurable
  rw [firstUpdateLaw, integral_finsetSum_measure fun draw _ => ?_]
  · exact Finset.sum_congr rfl fun draw _ =>
      integral_map (moves draw).aemeasurable measurable.aestronglyMeasurable
  · exact (integrable_map_measure measurable.aestronglyMeasurable (moves draw).aemeasurable).2
      (.of_bound (measurable.comp_measurable (moves draw)).aestronglyMeasurable bound (le draw))

/-! The witnesses: the `ε` of the runs, and one number that starts at `1` and sees the slope `±1` by
the toss of a coin. -/

example (rates : ℕ → ℝ) (start : Fin 2 → ℝ) := scheduledAdamRun_one rates (fun _ => 1 / 100)
  (beta1 := 9 / 10) (beta2 := 49 / 50) (by norm_num) (by norm_num) (1 / 10 ^ 8)
  (fun _ weights => weights) start

example := continuous_firstStep (eps := 1 / 10 ^ 8) (by norm_num)

example := one_sub_abs_firstStep (eps := 1 / 10 ^ 8) (by norm_num) (-2)

example := abs_firstStep_le_one (eps := 1 / 10 ^ 8) (by norm_num) (-2)

example := continuous_slopeOf (eps := 1 / 10 ^ 8) (by norm_num) (bound := 3) (by norm_num)

example := continuous_firstUpdate (index := Fin 2) (eps := 1 / 10 ^ 8) (by norm_num) (1 / 100) 1
  (field := fun start => start) continuous_id

example := slopeOf_firstStep (eps := 1 / 10 ^ 8) (by norm_num) (bound := 3) (slope := -2)
  (by norm_num)

example := abs_slopeOf_le (eps := 1 / 10 ^ 8) (by norm_num) (bound := 3) (by norm_num) 5

example (rate : ℝ) := integral_firstUpdateLaw (law := Measure.dirac (1 : Fin 1 → ℝ)) (eps := 1)
  one_pos (rate := rate) (decay := 0) (fields := fun (coin : Bool) _ _ => if coin then 1 else -1)
  (fun _ => continuous_const) (value := fun _ => (1 : ℝ)) stronglyMeasurable_const (bound := 1)
  fun _ => .of_forall fun _ => by norm_num

end Transformer.CapriMilli.Renaming
