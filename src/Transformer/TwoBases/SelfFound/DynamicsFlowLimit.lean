module

public import Transformer.TwoBases.SelfFound.DynamicsFlow

/-!
# Where the gradient flow of one unit ends, in coordinates

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

* `flow_converges`: from every start the flow converges to a critical point, by Łojasiewicz's
  theorem in the compact region of `flow_stays`.
* `flow_settles`: from almost every start the limit is settled on one place or empty, and without
  decay it is not empty, because the two sizes that differ at the start still differ in the end.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter MeasureTheory
open scoped Topology
open Transformer.Landscape.SaddleAvoidance

variable {mode : Type*} [Fintype mode] [DecidableEq mode] {gain decay : ℝ}
  {curve : ℝ → RoleWeights mode}

/-- **Every flow of one unit converges to a critical point**, no higher than its start. Without
decay the differences of the squared sizes at the start are those at the limit. -/
theorem flow_converges (gain_nonneg : 0 ≤ gain) (decay_nonneg : 0 ≤ decay)
    (solves : IsTrainingFlow (modeLoss gain decay) curve) :
    ∃ limit, gradient (modeLoss gain decay) limit = 0 ∧ Tendsto curve atTop (𝓝 limit) ∧
      modeLoss gain decay limit ≤ modeLoss gain decay (curve 0) ∧
      (decay = 0 → ∀ role other, roleSquare limit role - roleSquare limit other =
        roleSquare (curve 0) role - roleSquare (curve 0) other) := by
  set width := ∑ role, ∑ other, |roleSquare (curve 0) role - roleSquare (curve 0) other|
  have hstart : curve 0 ∈
      balancedRegion gain decay (modeLoss gain decay (curve 0)) width := by
    refine ⟨le_rfl, fun role other => ?_⟩
    refine (Finset.single_le_sum (f := fun other =>
      |roleSquare (curve 0) role - roleSquare (curve 0) other|) (fun _ _ => abs_nonneg _)
        (mem_univ other)).trans ?_
    exact Finset.single_le_sum (f := fun role => ∑ other,
      |roleSquare (curve 0) role - roleSquare (curve 0) other|)
        (fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _) (mem_univ role)
  have hbounded : Bornology.IsBounded (curve '' Set.Ici 0) := by
    refine (isCompact_balancedRegion gain_nonneg decay_nonneg
      (modeLoss gain decay (curve 0)) width).isBounded.subset ?_
    rintro _ ⟨time, htime, rfl⟩
    exact flow_stays decay_nonneg htime (fun time htime => solves time htime.1) hstart
  obtain ⟨limit, hcritical, hlimit⟩ := exists_tendsto_gradientFlow_of_isBounded_of_analyticOnNhd
    (analyticOnNhd_modeLoss gain decay) solves hbounded
  refine ⟨limit, hcritical, hlimit, ?_, fun hdecay role other => ?_⟩
  · refine le_of_tendsto (((analyticOnNhd_modeLoss gain decay).contDiff
      (n := 1)).continuous.tendsto limit |>.comp hlimit) ?_
    filter_upwards [eventually_ge_atTop 0] with time htime
    exact flow_loss_le htime fun time htime => solves time htime.1
  · subst hdecay
    have h1 : Tendsto (fun time => roleSquare (curve time) role - roleSquare (curve time) other)
        atTop (𝓝 (roleSquare limit role - roleSquare limit other)) :=
      (((continuous_roleSquare role).sub (continuous_roleSquare other)).tendsto limit).comp hlimit
    refine tendsto_nhds_unique h1 (tendsto_const_nhds.congr' ?_)
    filter_upwards [eventually_ge_atTop 0] with time htime
    rw [flow_sub_roleSquare htime (fun time htime => solves time htime.1) role other]
    simp

example := flow_converges (by norm_num) le_rfl (isTrainingFlow_const critical_even_pair)

/-- **From almost every start the flow of one unit settles on one place or empties the unit**, and
without decay it settles. -/
theorem flow_settles (gain_pos : 0 < gain) (decay_nonneg : 0 ≤ decay)
    (generic : 256 * decay ^ 3 ≠ 27 * gain ^ 4) :
    ∀ᵐ start : RoleWeights mode, ∀ curve : ℝ → RoleWeights mode, curve 0 = start →
      IsTrainingFlow (modeLoss gain decay) curve →
      ∃ limit, Tendsto curve atTop (𝓝 limit) ∧
        modeLoss gain decay limit ≤ modeLoss gain decay start ∧
        (limit = 0 ∨ ∃ place amount, SettledOn gain decay limit place amount) ∧
        (decay = 0 → roleSquare start 0 ≠ roleSquare start 1 → limit ≠ 0) := by
  have hanalytic := analyticOnNhd_modeLoss (mode := mode) gain decay
  filter_upwards [ae_not_tendsto_metricGradient_of_isOpen volume Measure.AbsolutelyContinuous.rfl
    isOpen_univ (fun point _ => hanalytic.contDiff.contDiffAt)
    (G := fun _ => ContinuousLinearMap.id ℝ (RoleWeights mode)) (fun _ _ => contDiffAt_const)
    (fun _ _ => ⟨fun _ _ => rfl, fun direction hdirection =>
      real_inner_self_pos.2 hdirection⟩)] with start hstart curve hcurve hsolves
  obtain ⟨limit, hcritical, hlimit, hle, hsizes⟩ :=
    flow_converges gain_pos.le decay_nonneg hsolves
  refine ⟨limit, hlimit, hcurve ▸ hle, ?_, fun hdecay hdifferent hzero => ?_⟩
  · rcases critical_cases gain_pos decay_nonneg generic hcritical with h | h | h
    · exact Or.inl h
    · exact Or.inr h
    · exact absurd hlimit (hstart curve hcurve (fun _ _ => Set.mem_univ _)
        (fun time htime => (hsolves time htime).hasDerivWithinAt) limit (Set.mem_univ _) h)
  · have h := hsizes hdecay 0 1
    rw [hzero, hcurve] at h
    simp only [roleSquare, PiLp.zero_apply, norm_zero] at h hdifferent
    exact hdifferent (by linarith)

example := flow_settles (mode := Fin 2) one_pos zero_le_one (by norm_num)

end Transformer.TwoBases.SelfFound
