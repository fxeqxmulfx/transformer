module

public import Transformer.TwoBases.SelfFound.DescentTable

/-!
# Almost every run with a known bound on the second derivative keeps three functions

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, for the rule `descend` of `TrainingDescent`. `descent_keeps_functions` of `DescentTable` finds
the largest rate by compactness. Here the rate is given.

`ae_keeps_functions_of_curve`: let `rate * curve < 1`. For almost every start the following holds.
If the second derivative of the loss is at most `curve` along the run, every step lowers the loss,
the run stays bounded, and the three squared sizes stay apart, then it converges to a critical point
that is no strict saddle and whose three functions are not zero.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory
open Transformer.Landscape.SaddleAvoidance

variable {A B C : Type*} [Fintype A] [Fintype B] [Fintype C]

/-- The run of gradient descent against a table. -/
noncomputable def tableRun (table : A → B → C → ℂ) (rate : ℝ) (start : UnitWeights A B C)
    (step : ℕ) : UnitWeights A B C := (gradientStep (tableLoss table) rate)^[step] start

/-- The second derivative of the loss is at most `curve` along the run. -/
def CurvedAtMost (table : A → B → C → ℂ) (rate curve : ℝ) (start : UnitWeights A B C) : Prop :=
  ∀ step, ∀ point ∈ segment ℝ (tableRun table rate start step)
      (tableRun table rate start (step + 1)),
    ‖fderiv ℝ (gradient (tableLoss table)) point‖ ≤ curve

/-- Almost every run with a known bound on the second derivative reads the table all along. -/
lemma ae_reads_of_curve {table : A → B → C → ℂ} (nonzero : table ≠ 0) {rate curve : ℝ}
    (rate_pos : 0 < rate) (small : rate * curve < 1) :
    ∀ᵐ start, CurvedAtMost table rate curve start →
      ∀ step, ReadsTable table (unitOf (tableRun table rate start step)) := by
  have smooth : ContDiff ℝ 2 (tableLoss table) := (analyticOnNhd_tableLoss table).contDiff
  have silent := ae_readsTable nonzero
  rw [ae_iff] at silent
  have all (step : ℕ) := measure_inter_preimage_iterate_eq_zero volume
    (contDiff_gradientStep smooth rate) (S := {start | CurvedAtMost table rate curve start})
    (fun start bounded step => by
      simpa only [tableRun, Function.iterate_succ_apply] using bounded (step + 1))
    (fun start bounded => det_fderiv_gradientStep_ne_zero_of_norm_le smooth
      (bounded 0 start (left_mem_segment ℝ _ _)) rate_pos.le small) silent step
  have none := ae_all_iff.mpr fun step => measure_eq_zero_iff_ae_notMem.mp (all step)
  filter_upwards [none] with start outside bounded step
  by_contra silent
  exact outside step ⟨bounded, silent⟩

/-- **Almost every run with a known bound on the second derivative keeps its three functions**, when
every step lowers the loss, it stays bounded and its three squared sizes stay apart. -/
theorem ae_keeps_functions_of_curve {table : A → B → C → ℂ} (nonzero : table ≠ 0) {rate curve : ℝ}
    (rate_pos : 0 < rate) (small : rate * curve < 1) :
    ∀ᵐ start : UnitWeights A B C, CurvedAtMost table rate curve start →
      (∀ step, tableLoss table (tableRun table rate start (step + 1)) ≤
        tableLoss table (tableRun table rate start step) -
          rate / 2 * ‖gradient (tableLoss table) (tableRun table rate start step)‖ ^ 2) →
      (∃ radius, ∀ step, ‖tableRun table rate start step‖ ≤ radius) →
      (∃ gap > 0, ∀ step role other, role ≠ other →
        gap ≤ |roleSize (unitOf (tableRun table rate start step)) role -
          roleSize (unitOf (tableRun table rate start step)) other|) →
      ∃ limit, Tendsto (tableRun table rate start) atTop (𝓝 limit) ∧
        gradient (tableLoss table) limit = 0 ∧ ¬ IsStrictSaddle (tableLoss table) limit ∧
          (unitOf limit).1 ≠ 0 ∧ (unitOf limit).2.1 ≠ 0 ∧ (unitOf limit).2.2 ≠ 0 := by
  filter_upwards [ae_exists_tendsto_not_isStrictSaddle_or_tendsto_norm_of_segment_of_analyticOnNhd
    volume Measure.AbsolutelyContinuous.rfl (analyticOnNhd_tableLoss table) rate_pos small,
    ae_reads_of_curve nonzero rate_pos small] with start settles reads bounded lowers
      ⟨radius, inside⟩ ⟨gap, gap_pos, apart⟩
  rcases settles bounded with ⟨limit, tends, critical, -, saddle⟩ | escapes
  swap
  · obtain ⟨step, far⟩ := (escapes.eventually_gt_atTop radius).exists
    exact absurd (inside step) (not_le.mpr far)
  have tends_unit := (unitOf.continuous.tendsto limit).comp tends
  have falling : FallingRun rate table (unitOf ∘ tableRun table rate start) :=
    ⟨fun step => by
      simp only [Function.comp_apply, tableRun, Function.iterate_succ_apply', unitOf_gradientStep],
    fun step => by
      have h := lowers step
      rw [norm_sq_eq_roleSize, unitOf_gradient] at h
      exact h⟩
  refine ⟨limit, tends, critical, saddle, falling.functions_ne_zero rate_pos tends_unit critical
    saddle (fun role other same => ?_) (reads bounded)⟩
  by_contra differ
  have limit_gap : Tendsto (fun step =>
      |roleSize (unitOf (tableRun table rate start step)) role -
        roleSize (unitOf (tableRun table rate start step)) other|) atTop
      (𝓝 |roleSize (unitOf limit) role - roleSize (unitOf limit) other|) :=
    ((((continuous_roleSize role).sub (continuous_roleSize other)).abs).tendsto _).comp tends_unit
  rw [same, sub_self, abs_zero] at limit_gap
  exact gap_pos.not_ge (ge_of_tendsto' limit_gap fun step => apart step role other differ)

/-- The table `1` with one place, the rate `1 / 10` and the bound `9`. -/
example := ae_keeps_functions_of_curve (table := fun (_ _ _ : Fin 1) => 1)
  (fun zero => one_ne_zero (congrFun (congrFun (congrFun zero 0) 0) 0)) (rate := 1 / 10)
  (curve := 9) (by norm_num) (by norm_num)

end Transformer.TwoBases.SelfFound
