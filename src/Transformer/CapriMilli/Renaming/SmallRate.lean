module

public import Mathlib.Logic.Equiv.Bool
public import Transformer.CapriMilli.Renaming.ToldSlope
public import Transformer.CapriMilli.Wide.Features
public import Transformer.Grokking.Protocol.AdamConvergence.RegionLaw

/-!
# What the first updates at small rates tell of the gradients

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial` and `adamw`. The theorems are not
in the source.

Take two programs that start from one law and see different gradients. If at rates as small as one
likes the weights after the first update have the same law, then the slopes in a number that starts
at one value and is not decayed, summed over the draws, agree at every point where the start can be
(`sum_slope_eq_of_frequently`). If they did not, they would differ in one direction in a whole ball
around the point. The number tells its slope after the update (`ToldSlope`), and the mean of the
told slope with a weight inside the ball would be different for the two programs.
-/

@[expose] public section

open Filter MeasureTheory Topology

namespace Transformer.CapriMilli.Renaming

open Grokking.Protocol.AdamConvergence (initialLaw initialLaw_pos_of_mem_nhds
  isProbabilityMeasure_initialLaw)

variable {index draws : Type*} [Fintype index] [Fintype draws] {law : Measure (index → ℝ)}
  [IsProbabilityMeasure law] {eps : ℝ} {decay : index → ℝ}
  {first second : draws → (index → ℝ) → index → ℝ} {place : index} {value : ℝ}

/-- One half of `sum_slope_eq_of_frequently`. -/
theorem sum_slope_le_of_frequently (eps_pos : 0 < eps) (first_continuous : ∀ draw,
      Continuous (first draw)) (second_continuous : ∀ draw, Continuous (second draw))
    (free : decay place = 0) (fixed : ∀ᵐ start ∂law, start place = value)
    (same : ∃ᶠ rate in 𝓝[>] 0, firstUpdateLaw law eps decay first rate =
      firstUpdateLaw law eps decay second rate)
    {point : index → ℝ} (possible : ∀ near ∈ 𝓝 point, 0 < law near) :
    ∑ draw, first draw point place ≤ ∑ draw, second draw point place := by
  by_contra less
  rw [not_le] at less
  have reads {fields : draws → (index → ℝ) → index → ℝ} (continuous : ∀ draw,
      Continuous (fields draw)) (draw : draws) : Continuous fun start => fields draw start place :=
    (continuous_apply place).comp (continuous draw)
  -- Near the point the slopes are below a bound and their sums keep their order.
  set bound := ∑ draw, (|first draw point place| + |second draw point place|) + 1
  have bound_nonneg : 0 ≤ bound := add_nonneg (Finset.sum_nonneg fun _ _ => by positivity)
    zero_le_one
  have sizes (draw : draws) : |first draw point place| < bound ∧
      |second draw point place| < bound := by
    have one := Finset.single_le_sum (f := fun draw => |first draw point place| +
      |second draw point place|) (fun _ _ => by positivity) (Finset.mem_univ draw)
    have := abs_nonneg (first draw point place)
    have := abs_nonneg (second draw point place)
    constructor <;> simp only [bound] at * <;> linarith
  obtain ⟨radius, radius_pos, inside⟩ : ∃ radius > 0, ∀ start ∈ Metric.ball point radius,
      ∑ draw, second draw start place < ∑ draw, first draw start place ∧
        ∀ draw, |first draw start place| < bound ∧ |second draw start place| < bound := by
    refine Metric.eventually_nhds_iff_ball.1 (((continuous_finsetSum _ fun draw _ =>
      reads second_continuous draw).continuousAt.eventually_lt (continuous_finsetSum _
        fun draw _ => reads first_continuous draw).continuousAt less).and
          (eventually_all.2 fun draw => ?_))
    exact ((reads first_continuous draw).abs.continuousAt.eventually_lt_const (sizes draw).1).and
      ((reads second_continuous draw).abs.continuousAt.eventually_lt_const (sizes draw).2)
  -- There the told slope is the slope.
  have mean {fields : draws → (index → ℝ) → index → ℝ} (continuous : ∀ draw,
      Continuous (fields draw)) (small : ∀ start ∈ Metric.ball point radius, ∀ draw,
        |fields draw start place| < bound) :
      Integrable (fun start => bump point radius start * ∑ draw, fields draw start place) law ∧
        ∑ draw, ∫ start, bump point radius start *
          slopeOf eps bound (firstStep eps (fields draw start place)) ∂law =
            ∫ start, bump point radius start * ∑ draw, fields draw start place ∂law := by
    have told (draw : draws) (start : index → ℝ) : bump point radius start *
        slopeOf eps bound (firstStep eps (fields draw start place)) =
          bump point radius start * fields draw start place := by
      by_cases within : start ∈ Metric.ball point radius
      · rw [slopeOf_firstStep eps_pos (small start within draw).le]
      · rw [bump_of_notMem within, zero_mul, zero_mul]
    have integrable (draw : draws) :
        Integrable (fun start => bump point radius start * fields draw start place) law :=
      .of_bound ((continuous_bump point radius).mul (reads continuous draw)).aestronglyMeasurable
        (radius * (bound + eps)) (.of_forall fun start => told draw start ▸
          norm_bump_mul_slopeOf_le eps_pos bound_nonneg radius_pos point _ _)
    simp only [told, Finset.mul_sum]
    exact ⟨integrable_finsetSum _ fun draw _ => integrable draw,
      (integral_finsetSum _ fun draw _ => integrable draw).symm⟩
  obtain ⟨first_integrable, first_mean⟩ := mean first_continuous fun start within draw =>
    ((inside start within).2 draw).1
  obtain ⟨second_integrable, second_mean⟩ := mean second_continuous fun start within draw =>
    ((inside start within).2 draw).2
  have equal := tendsto_nhds_unique_of_frequently_eq
    (tendsto_integral_told eps_pos free fixed first_continuous bound_nonneg radius_pos point)
    (tendsto_integral_told eps_pos free fixed second_continuous bound_nonneg radius_pos point)
    (same.mono fun rate same => by rw [same])
  rw [first_mean, second_mean, ← sub_eq_zero, ← integral_sub first_integrable
    second_integrable] at equal
  simp only [← mul_sub] at equal
  refine ((integral_pos_iff_support_of_nonneg (fun start => ?_) ?_).2 ?_).ne' equal
  · by_cases within : start ∈ Metric.ball point radius
    · exact mul_nonneg (le_max_left _ _) (sub_nonneg.2 (inside start within).1.le)
    · rw [bump_of_notMem within]
      exact (zero_mul _).ge
  · exact (first_integrable.sub second_integrable).congr (.of_forall fun start =>
      (mul_sub _ _ _).symm)
  · refine (possible _ (Metric.ball_mem_nhds point radius_pos)).trans_le (measure_mono
      fun start within => ?_)
    exact (mul_pos (lt_max_of_lt_right (sub_pos.2 (Metric.mem_ball.1 within)))
      (sub_pos.2 (inside start within).1)).ne'

/-- **Equal laws at small rates mean equal slopes.** Let the number at `place` start at one value
and not be decayed. If the weights after the first update have the same law for both fields at rates
as small as one likes, then the slopes at `place`, summed over the draws, agree at every point that
the start can be near to. -/
theorem sum_slope_eq_of_frequently (eps_pos : 0 < eps) (first_continuous : ∀ draw,
      Continuous (first draw)) (second_continuous : ∀ draw, Continuous (second draw))
    (free : decay place = 0) (fixed : ∀ᵐ start ∂law, start place = value)
    (same : ∃ᶠ rate in 𝓝[>] 0, firstUpdateLaw law eps decay first rate =
      firstUpdateLaw law eps decay second rate)
    {point : index → ℝ} (possible : ∀ near ∈ 𝓝 point, 0 < law near) :
    ∑ draw, first draw point place = ∑ draw, second draw point place :=
  (sum_slope_le_of_frequently eps_pos first_continuous second_continuous free fixed same
    possible).antisymm (sum_slope_le_of_frequently eps_pos second_continuous first_continuous free
      fixed (same.mono fun _ same => same.symm) possible)

/-! The witness: two numbers, a Gaussian and one that starts at `1`, whose slopes are the Gaussian
and its square by the toss of a coin. The second family has the sides of the coin exchanged, so the
laws are the same at every rate. -/

example :=
  let law := initialLaw (fun place : Fin 2 => place = 0) 1 1
  have := isProbabilityMeasure_initialLaw (fun place : Fin 2 => place = 0) 1 1
  let sides (coin : Bool) (start : Fin 2 → ℝ) (_ : Fin 2) : ℝ := start 0 ^ (cond coin 1 2)
  sum_slope_eq_of_frequently (law := law) (eps := 1) one_pos (decay := 0) (place := 1) (value := 1)
    (first := sides) (second := fun coin => sides !coin) (fun _ => by fun_prop)
    (fun _ => by fun_prop) rfl ((Wide.ae_agrees _ _ _).mono fun _ agrees => agrees 1 (by decide))
    (Frequently.of_forall fun _ => (Equiv.sum_comp Equiv.boolNot _).symm) (point := 1)
    fun near inside => initialLaw_pos_of_mem_nhds _ (fun _ _ => one_pos) (fun _ _ => rfl) inside

/-! The same laws and slopes satisfy the hypotheses of the first half. -/

example :=
  let law := initialLaw (fun place : Fin 2 => place = 0) 1 1
  have := isProbabilityMeasure_initialLaw (fun place : Fin 2 => place = 0) 1 1
  let sides (coin : Bool) (start : Fin 2 → ℝ) (_ : Fin 2) : ℝ := start 0 ^ (cond coin 1 2)
  sum_slope_le_of_frequently (law := law) (eps := 1) one_pos (decay := 0) (place := 1) (value := 1)
    (first := sides) (second := fun coin => sides !coin) (fun _ => by fun_prop)
    (fun _ => by fun_prop) rfl ((Wide.ae_agrees _ _ _).mono fun _ agrees => agrees 1 (by decide))
    (Frequently.of_forall fun _ => (Equiv.sum_comp Equiv.boolNot _).symm) (point := 1)
    fun near inside => initialLaw_pos_of_mem_nhds _ (fun _ _ => one_pos) (fun _ _ => rfl) inside

end Transformer.CapriMilli.Renaming
