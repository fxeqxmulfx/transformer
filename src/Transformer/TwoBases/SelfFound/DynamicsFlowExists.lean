module

public import Transformer.TwoBases.SelfFound.DynamicsFlow

/-!
# The gradient flow of one unit exists for all time

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

The gradient is a polynomial of degree five, so a flow could run off in finite time. It does not
(`exists_flow`): cut the loss off outside a compact region, follow the flow of the tame loss, and
note that it cannot leave the region, because there it is the flow of the loss itself.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter MeasureTheory InnerProductSpace
open scoped Topology NNReal
open Transformer.Landscape.SaddleAvoidance

variable {mode : Type*} [Fintype mode] {gain decay : ℝ}

/-- Near a compact set a smooth function agrees with one whose gradient is bounded and Lipschitz. -/
lemma exists_tame_eqOn {space : Type*} [NormedAddCommGroup space] [InnerProductSpace ℝ space]
    [FiniteDimensional ℝ space] {loss : space → ℝ} (smooth : ContDiff ℝ 2 loss)
    {region : Set space} (compact : IsCompact region) :
    ∃ tame : space → ℝ, (∃ steepness : ℝ≥0, LipschitzWith steepness (gradient tame)) ∧
      (∃ bound, ∀ point, ‖gradient tame point‖ ≤ bound) ∧
      ∃ near, IsOpen near ∧ region ⊆ near ∧ Set.EqOn tame loss near := by
  obtain ⟨cutoff, hcutoff, -, hsupport, -, near, hnear, hregion, hone⟩ :=
    exists_cutoff compact isOpen_univ (Set.subset_univ region) 2
  set tame : space → ℝ := fun point => cutoff point * loss point
  have htame : ContDiff ℝ 2 tame := hcutoff.mul smooth
  have hzero : ∀ point, point ∉ tsupport cutoff → gradient tame point = 0 := fun point hpoint => by
    have h : tame =ᶠ[𝓝 point] fun _ => 0 := by
      filter_upwards [notMem_tsupport_iff_eventuallyEq.1 hpoint] with other hother
      simp [tame, show cutoff other = 0 from hother]
    rw [h.gradient_eq, gradient_fun_const]
  have hcompact : HasCompactSupport (gradient tame) :=
    hsupport.mono' fun point hpoint => by_contra fun h => hpoint (hzero point h)
  exact ⟨tame, (contDiff_gradient htame).lipschitzWith_of_hasCompactSupport hcompact one_ne_zero,
    hcompact.exists_bound_of_continuous (contDiff_gradient htame).continuous, near, hnear, hregion,
    fun point hpoint => by simp [tame, hone point hpoint]⟩

/-- **From every start the gradient flow of one unit exists for all time.** -/
theorem exists_flow [DecidableEq mode] (gain_nonneg : 0 ≤ gain) (decay_nonneg : 0 ≤ decay)
    (start : RoleWeights mode) :
    ∃ curve : ℝ → RoleWeights mode, curve 0 = start ∧
      IsTrainingFlow (modeLoss gain decay) curve := by
  set width := ∑ role, ∑ other, |roleSquare start role - roleSquare start other|
  set region : Set (RoleWeights mode) :=
    balancedRegion gain decay (modeLoss gain decay start) width with hregion
  have hstart : start ∈ region := by
    refine ⟨le_rfl, fun role other => ?_⟩
    refine (Finset.single_le_sum (f := fun other =>
      |roleSquare start role - roleSquare start other|) (fun _ _ => abs_nonneg _)
        (mem_univ other)).trans ?_
    exact Finset.single_le_sum (f := fun role => ∑ other,
      |roleSquare start role - roleSquare start other|)
        (fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _) (mem_univ role)
  have hcompact : IsCompact region := isCompact_balancedRegion gain_nonneg decay_nonneg _ _
  obtain ⟨tame, ⟨steepness, hsteepness⟩, ⟨bound, hbound⟩, near, hnear, hsubset, hequal⟩ :=
    exists_tame_eqOn (analyticOnNhd_modeLoss (mode := mode) gain decay).contDiff hcompact
  set curve : ℝ → RoleWeights mode := fun time => gradientFlow tame time start with hcurve
  have hzero : curve 0 = start := by
    rw [hcurve]
    exact (isFlowField_neg_gradient hsteepness hbound).flow_self 0 start
  have hderiv : ∀ time, HasDerivAt curve (-gradient tame (curve time)) time := fun time =>
    hasDerivAt_gradientFlow hsteepness hbound time start
  have hcontinuous : Continuous curve :=
    continuous_iff_continuousAt.2 fun time => (hderiv time).continuousAt
  have hsolves : ∀ time, curve time ∈ near →
      HasDerivAt curve (-gradient (modeLoss gain decay) (curve time)) time := fun time htime => by
    have h := hderiv time
    rwa [(Set.EqOn.eventuallyEq_of_mem hequal (hnear.mem_nhds htime)).gradient_eq] at h
  have hstays : ∀ time, 0 ≤ time → curve time ∈ region := fun time htime => by
    have hclosed : IsClosed ({time | curve time ∈ region} ∩ Set.Icc 0 time) :=
      (hcompact.isClosed.preimage hcontinuous).inter isClosed_Icc
    refine hclosed.Icc_subset_of_forall_mem_nhdsWithin (by simpa [hzero] using hstart)
      (fun moment hmoment => ?_) ⟨htime, le_rfl⟩
    have hopen : ∀ᶠ later in 𝓝 moment, curve later ∈ near :=
      (hcontinuous.tendsto moment).eventually (hnear.mem_nhds (hsubset hmoment.1))
    obtain ⟨reach, hreach, hball⟩ := Metric.eventually_nhds_iff.1 hopen
    have hinterval : Set.Ioo moment (moment + reach) ∈ 𝓝[>] moment :=
      Ioo_mem_nhdsGT (by linarith)
    filter_upwards [hinterval] with later hlater
    refine flow_stays decay_nonneg hlater.1.le (fun middle hmiddle => hsolves middle (hball ?_))
      hmoment.1
    rw [Real.dist_eq, abs_of_nonneg (by linarith [hmiddle.1])]
    linarith [hmiddle.2, hlater.2]
  exact ⟨curve, hzero, fun time htime => hsolves time (hsubset (hstays time htime))⟩

example := exists_flow (mode := Fin 2) one_pos.le le_rfl 0

end Transformer.TwoBases.SelfFound
