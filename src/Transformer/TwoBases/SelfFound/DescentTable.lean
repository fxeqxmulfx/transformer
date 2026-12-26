module

public import Transformer.TwoBases.SelfFound.DescentAlive
public import Transformer.TwoBases.SelfFound.DescentRegion

/-!
# Gradient descent on one unit keeps all three functions, on any table that is not zero

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `descend` of `TrainingDescent`. The table is any table that is not zero.

* `ae_always_reads`: almost every run that stays in a compact region reads the table all along. The
  weights that do not are three proper subspaces, and a step of gradient descent with a small rate
  pulls null sets back to null sets.
* `descent_keeps_functions`: for every small rate and almost every start in a ball whose three
  squared sizes are at least `gap` apart, the run converges to a critical point that is no strict
  saddle and whose three functions are not zero. The largest rate depends on the ball, the gap and
  the table. It comes from compactness, so no number is given for it. `ae_keeps_functions_of_curve`
  of `SpeedKeeps` is for a rate that is given.

There is no weight decay here. With it a run from a small start may lose all three functions, as
`joint_descent_empties` of `TrainingJointEmpty` proves for the units of two layers.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

variable {A B C : Type*} [Fintype A] [Fintype B] [Fintype C]

omit [Fintype A] [Fintype B] [Fintype C] in
lemma exists_entry_ne_zero {table : A → B → C → ℂ} (nonzero : table ≠ 0) :
    ∃ a b c, table a b c ≠ 0 := by
  obtain ⟨a, h⟩ := Function.ne_iff.mp nonzero
  obtain ⟨b, h⟩ := Function.ne_iff.mp h
  obtain ⟨c, h⟩ := Function.ne_iff.mp h
  exact ⟨a, b, c, h⟩

omit [Fintype A] [Fintype B] [Fintype C] in
lemma turnTable_ne_zero {table : A → B → C → ℂ} (nonzero : table ≠ 0) : turnTable table ≠ 0 := by
  obtain ⟨a, b, c, entry⟩ := exists_entry_ne_zero nonzero
  exact fun zero => entry (congrFun (congrFun (congrFun zero b) c) a)

/-- The first function of almost every unit reads the table. -/
lemma ae_readLeft_ne_zero {table : A → B → C → ℂ} (nonzero : table ≠ 0) :
    ∀ᵐ weights : UnitWeights A B C, readLeft table (unitOf weights).1 ≠ 0 := by
  classical
  obtain ⟨a, b, c, entry⟩ := exists_entry_ne_zero nonzero
  let line : UnitWeights A B C →ₗ[ℝ] ℂ :=
    { toFun := fun weights => readLeft table (unitOf weights).1 b c
      map_add' := fun first second => by
        simp [readLeft, mul_add, sum_add_distrib]
      map_smul' := fun scale weights => by
        simp only [readLeft, map_smul, Prod.smul_fst, Pi.smul_apply, Complex.real_smul, map_mul,
          Complex.conj_ofReal, RingHom.id_apply, mul_sum]
        exact sum_congr rfl fun _ _ => by ring }
  have proper : LinearMap.ker line ≠ ⊤ := fun all => by
    have h : unitOf.symm (Pi.single a 1, 0, 0) ∈ LinearMap.ker line := all ▸ Submodule.mem_top
    simp [line, readLeft, Pi.single_apply, entry, apply_ite] at h
  have null := Measure.addHaar_submodule volume (LinearMap.ker line) proper
  rw [ae_iff]
  refine measure_mono_null (fun weights silent => ?_) null
  exact congrFun (congrFun (not_not.mp silent) b) c

/-- Every function of almost every unit reads the table. -/
lemma ae_readsTable {table : A → B → C → ℂ} (nonzero : table ≠ 0) :
    ∀ᵐ weights : UnitWeights A B C, ReadsTable table (unitOf weights) := by
  have once := (turnWeights (A := A) (B := B) (C := C)).measurePreserving.quasiMeasurePreserving.ae
    (ae_readLeft_ne_zero (turnTable_ne_zero nonzero))
  have twice := ((turnWeights (A := B) (B := C) (C := A)).measurePreserving.comp
    (turnWeights (A := A) (B := B) (C := C)).measurePreserving).quasiMeasurePreserving.ae
      (ae_readLeft_ne_zero (turnTable_ne_zero (turnTable_ne_zero nonzero)))
  filter_upwards [ae_readLeft_ne_zero nonzero, once, twice] with weights one two three
  exact ⟨one, two, three⟩

/-- **Almost every run that stays in a compact region reads the table all along.** -/
theorem ae_always_reads {table : A → B → C → ℂ} (nonzero : table ≠ 0)
    {region : Set (UnitWeights A B C)} (compact : IsCompact region) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ᵐ start,
      (∀ step, (gradientStep (tableLoss table) rate)^[step] start ∈ region) → ∀ step,
        ReadsTable table (unitOf ((gradientStep (tableLoss table) rate)^[step] start)) := by
  have smooth : ContDiff ℝ 2 (tableLoss table) := (analyticOnNhd_tableLoss table).contDiff
  obtain ⟨curve, bounded⟩ := compact.exists_bound_of_continuousOn
    ((contDiff_gradient smooth).continuous_fderiv one_ne_zero).continuousOn
  refine ⟨1 / (|curve| + 1), by positivity, fun rate rate_pos small => ?_⟩
  rw [lt_div_iff₀ (by positivity)] at small
  have small' : rate * |curve| < 1 := by linarith
  have silent := ae_readsTable nonzero
  rw [ae_iff] at silent
  have all (step : ℕ) := measure_inter_preimage_iterate_eq_zero volume
    (contDiff_gradientStep smooth rate) (S := {start |
      ∀ step, (gradientStep (tableLoss table) rate)^[step] start ∈ region})
    (fun start stays step => by simpa only [Function.iterate_succ_apply] using stays (step + 1))
    (fun start stays => det_fderiv_gradientStep_ne_zero_of_norm_le smooth
      ((bounded start (stays 0)).trans (le_abs_self curve)) rate_pos.le small') silent step
  have none := ae_all_iff.mpr fun step => measure_eq_zero_iff_ae_notMem.mp (all step)
  filter_upwards [none] with start outside stays step
  by_contra silent
  exact outside step ⟨stays, silent⟩

example := ae_always_reads (table := fun _ _ _ : Fin 1 => 1)
  (fun zero => one_ne_zero (congrFun (congrFun (congrFun zero 0) 0) 0))
  (isCompact_closedBall 0 1)

/-- **Gradient descent on one unit keeps all three functions**, for every small rate and from almost
every start in a ball whose three squared sizes are at least `gap` apart. -/
theorem descent_keeps_functions {table : A → B → C → ℂ} (nonzero : table ≠ 0) (radius : ℝ) {gap : ℝ}
    (gap_pos : 0 < gap) : ∃ largest > 0, ∀ rate, 0 < rate → rate < largest →
      ∀ᵐ start : UnitWeights A B C, ‖start‖ ≤ radius →
        (∀ role other, role ≠ other →
          gap ≤ |roleSize (unitOf start) role - roleSize (unitOf start) other|) →
        ∃ limit, Tendsto (fun step => (gradientStep (tableLoss table) rate)^[step] start) atTop
            (𝓝 limit) ∧ gradient (tableLoss table) limit = 0 ∧
          ¬ IsStrictSaddle (tableLoss table) limit ∧
          (unitOf limit).1 ≠ 0 ∧ (unitOf limit).2.1 ≠ 0 ∧ (unitOf limit).2.2 ≠ 0 := by
  have continuous : Continuous (tableLoss table) :=
    ((analyticOnNhd_tableLoss table).contDiff (n := 1)).continuous
  obtain ⟨level, bounded⟩ := (isCompact_closedBall (0 : UnitWeights A B C)
    radius).exists_bound_of_continuousOn continuous.continuousOn
  have compact := isCompact_evenRegion table |level| (radius ^ 2 + 1)
  obtain ⟨first, first_pos, descends⟩ := exists_rate_of_isCompact (analyticOnNhd_tableLoss table)
    compact
  obtain ⟨second, second_pos, reads⟩ := ae_always_reads nonzero compact
  refine ⟨min (min first second) (min (1 / (2 * |level| + 1)) (gap / (2 * |level| + 1))),
    by positivity, fun rate rate_pos small => ?_⟩
  have small_first := small.trans_le ((min_le_left _ _).trans (min_le_left _ _))
  have small_second := small.trans_le ((min_le_left _ _).trans (min_le_right _ _))
  have small_level := small.trans_le ((min_le_right _ _).trans (min_le_left _ _))
  have small_gap := small.trans_le ((min_le_right _ _).trans (min_le_right _ _))
  rw [lt_div_iff₀ (by positivity)] at small_level small_gap
  obtain ⟨lowers, settles⟩ := descends rate rate_pos small_first
  filter_upwards [settles, reads rate rate_pos small_second] with start settles reads inside apart
  have start_low : tableLoss table start ≤ |level| :=
    (le_abs_self _).trans ((bounded start (by simpa using inside)).trans (le_abs_self _))
  have even (role other : Fin 3) :
      |roleSize (unitOf start) role - roleSize (unitOf start) other| ≤ radius ^ 2 := by
    have ball : ‖start‖ ^ 2 ≤ radius ^ 2 := pow_le_pow_left₀ (norm_nonneg _) inside 2
    have one := roleSize_le_norm_sq start role
    have two := roleSize_le_norm_sq start other
    exact abs_le.2 ⟨by linarith [roleSize_nonneg (unitOf start) role],
      by linarith [roleSize_nonneg (unitOf start) other]⟩
  have run := run_stays_even rate_pos (by linarith) lowers start_low even
  obtain ⟨limit, -, tends, critical, -, saddle⟩ := settles fun step => (run step).1
  have tends_unit := (unitOf.continuous.tendsto limit).comp tends
  have falling : FallingRun rate table
      (unitOf ∘ fun step => (gradientStep (tableLoss table) rate)^[step] start) :=
    ⟨fun step => by
      simp only [Function.comp_apply, Function.iterate_succ_apply', unitOf_gradientStep],
    fun step => by
      have h := lowers _ (run step).1
      rw [norm_sq_eq_roleSize, unitOf_gradient,
        ← Function.iterate_succ_apply' (gradientStep (tableLoss table) rate) step start] at h
      exact h⟩
  refine ⟨limit, tends, critical, saddle, falling.functions_ne_zero rate_pos tends_unit critical
    saddle (fun role other same => ?_) (reads fun step => (run step).1)⟩
  by_contra differ
  have limit_gap : Tendsto (fun step =>
      |roleSize (unitOf ((gradientStep (tableLoss table) rate)^[step] start)) role -
        roleSize (unitOf ((gradientStep (tableLoss table) rate)^[step] start)) other|) atTop
      (𝓝 |roleSize (unitOf limit) role - roleSize (unitOf limit) other|) :=
    ((((continuous_roleSize role).sub (continuous_roleSize other)).abs).tendsto _).comp tends_unit
  rw [same, sub_self, abs_zero] at limit_gap
  have stays := ge_of_tendsto' limit_gap fun step => show gap - 2 * rate * |level| ≤ _ by
    have back := ((run step).2.2 role other).2
    have nonneg : 0 ≤ tableLoss table ((gradientStep (tableLoss table) rate)^[step] start) :=
      squaredError_nonneg _ _
    have far := apart role other differ
    nlinarith [mul_nonneg rate_pos.le nonneg, mul_le_mul_of_nonneg_left start_low rate_pos.le]
  linarith

example := descent_keeps_functions (table := fun _ _ _ : Fin 1 => 1)
  (fun zero => one_ne_zero (congrFun (congrFun (congrFun zero 0) 0) 0)) 1 one_pos

end Transformer.TwoBases.SelfFound
