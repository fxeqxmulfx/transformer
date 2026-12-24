module

public import Transformer.TwoBases.SelfFound.DynamicsFlowLimit
public import Transformer.TwoBases.SelfFound.DynamicsRace

/-!
# The leader stays ahead and the other places empty

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

From an even start (`DynamicsEven`) the place with the largest product at the start is the one with
the largest size, the leader.

* `leader_stays`: it stays ahead of every other place, and its lead in `1 / size` never shrinks.
* `others_vanish`: at the limit every other place is empty. A critical unit has equal sizes at the
  places where it is not empty, and equal sizes would close the lead.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter MeasureTheory
open scoped Topology
open Transformer.Landscape.SaddleAvoidance

variable {mode : Type*} [Fintype mode] [DecidableEq mode] {gain decay : ℝ}
  {curve : ℝ → RoleWeights mode}

/-- **The leader stays ahead**, and its lead in `1 / size` never shrinks. -/
theorem leader_stays (gain_nonneg : 0 ≤ gain) (decay_nonneg : 0 ≤ decay)
    (start : EvenStart (curve 0))
    (solves : IsTrainingFlow (modeLoss gain decay) curve) {time : ℝ}
    (time_nonneg : 0 ≤ time) {leader other : mode} (second : 0 < ‖curve 0 (0, other)‖)
    (ahead : ‖curve 0 (0, other)‖ < ‖curve 0 (0, leader)‖) :
    1 / ‖curve 0 (0, other)‖ - 1 / ‖curve 0 (0, leader)‖ ≤
        1 / ‖curve time (0, other)‖ - 1 / ‖curve time (0, leader)‖ ∧
      ‖curve time (0, other)‖ < ‖curve time (0, leader)‖ := by
  have hfirst := second.trans ahead
  have h := race_exact gain_nonneg decay_nonneg start solves time_nonneg hfirst second
  have hlead : 0 < 1 / ‖curve 0 (0, other)‖ - 1 / ‖curve 0 (0, leader)‖ :=
    sub_pos.2 (one_div_lt_one_div_of_lt second ahead)
  have hsum : 0 ≤ ∫ moment in (0 : ℝ)..time, roleRate decay (curve moment) 0 :=
    intervalIntegral.integral_nonneg time_nonneg fun moment _ =>
      roleRate_nonneg decay_nonneg (curve moment) 0
  have hgrow : 1 / ‖curve 0 (0, other)‖ - 1 / ‖curve 0 (0, leader)‖ ≤
      1 / ‖curve time (0, other)‖ - 1 / ‖curve time (0, leader)‖ := by
    rw [h]
    exact le_mul_of_one_le_right hlead.le (Real.one_le_exp hsum)
  have hpos := (flow_size_pos_iff gain_nonneg decay_nonneg start solves time_nonneg leader).2 hfirst
  have hposother :=
    (flow_size_pos_iff gain_nonneg decay_nonneg start solves time_nonneg other).2 second
  exact ⟨hgrow, (one_div_lt_one_div hpos hposother).1 (by linarith)⟩

/-- From the even start with sizes `1` and `1 / 2` the first place stays ahead. -/
example : ∃ curve : ℝ → RoleWeights (Fin 2), IsTrainingFlow (modeLoss 1 0) curve ∧
    ‖curve 1 (0, 1)‖ < ‖curve 1 (0, 0)‖ := by
  obtain ⟨curve, hzero, hsolves⟩ := exists_flow (gain := 1) (decay := 0) one_pos.le le_rfl
    (WithLp.toLp 2 fun place => if place.2 = 0 then 1 else 1 / 2 : RoleWeights (Fin 2))
  refine ⟨curve, hsolves, (leader_stays one_pos.le le_rfl (hzero ▸ evenStart_example) hsolves
    zero_le_one ?_ ?_).2⟩ <;> rw [hzero] <;> norm_num

/-- The size `1 / 2` is below the size `1`. -/
lemma ahead_example : ∀ other ≠ (0 : Fin 2),
    ‖(WithLp.toLp 2 fun place => if place.2 = 0 then 1 else 1 / 2 :
        RoleWeights (Fin 2)) (0, other)‖ <
      ‖(WithLp.toLp 2 fun place => if place.2 = 0 then 1 else 1 / 2 :
        RoleWeights (Fin 2)) (0, 0)‖ :=
  fun other hother => by norm_num [hother]

/-- **The others die out**: at the limit of the flow every place but the leader is empty. -/
theorem others_vanish (gain_pos : 0 < gain) (decay_nonneg : 0 ≤ decay)
    (start : EvenStart (curve 0))
    (solves : IsTrainingFlow (modeLoss gain decay) curve)
    {leader : mode} (ahead : ∀ other ≠ leader, ‖curve 0 (0, other)‖ < ‖curve 0 (0, leader)‖)
    {limit : RoleWeights mode}
    (critical : gradient (modeLoss gain decay) limit = 0)
    (settles : Tendsto curve atTop (𝓝 limit)) :
    ∀ other ≠ leader, ∀ role, limit (role, other) = 0 := by
  have hweight : ∀ place, Tendsto (fun time => ‖curve time place‖) atTop (𝓝 ‖limit place‖) :=
    fun place => ((PiLp.continuous_apply 2 (fun _ => ℂ) place).norm.tendsto limit).comp settles
  intro other hother role
  by_contra hfull
  have heven : ∀ role other, ‖limit (role, other)‖ = ‖limit (0, other)‖ := fun role other => by
    refine tendsto_nhds_unique (hweight (role, other)) ((hweight (0, other)).congr' ?_)
    filter_upwards [eventually_ge_atTop 0] with time htime
    exact ((flow_even gain_pos.le start solves htime).even role other).symm
  have hsize : 0 < ‖limit (0, other)‖ := by
    rw [← heven role other]
    exact norm_pos_iff.2 hfull
  have hsecond : 0 < ‖curve 0 (0, other)‖ := by
    obtain ⟨time, htime, hpos⟩ := ((eventually_ge_atTop (0 : ℝ)).and
      ((hweight (0, other)).eventually (lt_mem_nhds hsize))).exists
    exact (flow_size_pos_iff gain_pos.le decay_nonneg start solves htime other).1 hpos
  have hleader : ‖limit (0, other)‖ ≤ ‖limit (0, leader)‖ := by
    refine le_of_tendsto_of_tendsto (hweight (0, other)) (hweight (0, leader)) ?_
    filter_upwards [eventually_ge_atTop 0] with time htime
    exact (leader_stays gain_pos.le decay_nonneg start solves htime hsecond
      (ahead other hother)).2.le
  have halive : ∀ other, 0 < ‖limit (0, other)‖ → modeProduct limit other ≠ 0 :=
    fun other hother => by
      rw [← norm_pos_iff, modeProduct, norm_mul, norm_mul, heven 1, heven 2]
      positivity
  obtain ⟨amount, hamount, height, hheight, hall⟩ :=
    critical_spread gain_pos decay_nonneg critical ⟨other, halive other hsize⟩
  have hequal : ‖limit (0, other)‖ = ‖limit (0, leader)‖ := by
    have h1 := (hall other).resolve_right fun h => by simp [h 0] at hsize
    have h2 := (hall leader).resolve_right fun h => by
      have := hsize.trans_le hleader
      simp [h 0] at this
    rw [h1.2 0, h2.2 0]
  have hlead : 0 < 1 / ‖curve 0 (0, other)‖ - 1 / ‖curve 0 (0, leader)‖ :=
    sub_pos.2 (one_div_lt_one_div_of_lt hsecond (ahead other hother))
  have hlimit : Tendsto
      (fun time => 1 / ‖curve time (0, other)‖ - 1 / ‖curve time (0, leader)‖) atTop
      (𝓝 (1 / ‖limit (0, other)‖ - 1 / ‖limit (0, leader)‖)) := by
    simp only [one_div]
    exact ((hweight (0, other)).inv₀ hsize.ne').sub
      ((hweight (0, leader)).inv₀ (hsize.trans_le hleader).ne')
  have hfinal := ge_of_tendsto hlimit (by
    filter_upwards [eventually_ge_atTop 0] with time htime
    exact (leader_stays gain_pos.le decay_nonneg start solves htime hsecond (ahead other hother)).1)
  rw [hequal, sub_self] at hfinal
  linarith

example : ∃ (curve : ℝ → RoleWeights (Fin 2)) (limit : RoleWeights (Fin 2)),
    Tendsto curve atTop (𝓝 limit) ∧ ∀ other ≠ 0, ∀ role, limit (role, other) = 0 := by
  obtain ⟨curve, hzero, hsolves⟩ := exists_flow (gain := 1) (decay := 0) one_pos.le le_rfl
    (WithLp.toLp 2 fun place => if place.2 = 0 then 1 else 1 / 2 : RoleWeights (Fin 2))
  obtain ⟨limit, hcritical, hlimit, -⟩ := flow_converges one_pos.le le_rfl hsolves
  exact ⟨curve, limit, hlimit, others_vanish one_pos le_rfl (hzero ▸ evenStart_example) hsolves
    (by rw [hzero]; exact ahead_example) hcritical hlimit⟩

end Transformer.TwoBases.SelfFound
