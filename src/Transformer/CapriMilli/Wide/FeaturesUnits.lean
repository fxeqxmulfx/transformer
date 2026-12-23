module

public import Mathlib.LinearAlgebra.Dimension.StrongRankCondition
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Transformer.CapriMilli.V3.Analytic
public import Transformer.CapriMilli.Wide.FeaturesNull
public import Transformer.CapriMilli.Wide.FeaturesProfile

/-!
# Units that tell any different rows apart

Part of target T9a. A family of features is linearly independent exactly when one of its square
minors is not zero (`linearIndependent_iff_exists_minor`). A minor is a sum of products of the
features, so for features that are analytic in some parameters independence at one place spreads to
almost every place (`exists_analytic_minor`).

For any finite family of different nonzero rows there is a matrix `Up` with one unit for each row
whose units `f(Up · row)` are linearly independent over the rows (`exists_units`). It is written
down in two steps: a direction on which the rows have different nonzero readings, which almost
every direction is, and one factor for each unit, from the independence of the stretched copies of
the activation. So with at least one unit for each row almost every matrix `Up` does
(`ae_linearIndependent_units`). Nothing is asked of the rows but that they are different and not
zero: they may be the rows of a random start or rows that training has made.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

open Filter MeasureTheory
open Transformer.CapriMilli.V3 (analyticAt_boundedSilu boundedSilu)
open Transformer.Landscape.Neural (analyticAt_dense dense)

variable {item unit channel : Type*} [Fintype item] [Fintype channel]

open Classical in
/-- The determinant of the features at one chosen unit for each item. -/
noncomputable def minor (features : item → unit → ℝ) (choice : item → unit) : ℝ :=
  (Matrix.of fun first second => features first (choice second)).det

/-- **Functions are linearly independent exactly when one square minor is not zero.** The units may
be infinitely many. -/
theorem linearIndependent_iff_exists_minor {features : item → unit → ℝ} :
    LinearIndependent ℝ features ↔ ∃ choice : item → unit, minor features choice ≠ 0 := by
  classical
  constructor
  · intro independent
    obtain ⟨kept, place, -, span_eq, kept_independent⟩ :=
      exists_linearIndependent' ℝ fun (output : unit) (first : item) => features first output
    have full : (⊤ : Submodule ℝ (item → ℝ)) ≤
        Submodule.span ℝ (Set.range ((fun output first => features first output) ∘ place)) := by
      rw [span_eq]
      by_contra proper
      obtain ⟨functional, functional_ne, vanishes⟩ :=
        Submodule.exists_le_ker_of_lt_top _ (lt_top_iff_ne_top.2 fun same => proper same.ge)
      have expand (vector : item → ℝ) :
          functional vector = ∑ first, vector first * functional (Pi.single first 1) := by
        conv_lhs => rw [pi_eq_sum_univ' vector, map_sum]
        exact Finset.sum_congr rfl fun first _ => by rw [map_smul, smul_eq_mul]
      have zero := Fintype.linearIndependent_iff.1 independent
        (fun first => functional (Pi.single first 1)) (funext fun output => by
          have value := vanishes (Submodule.subset_span (Set.mem_range_self output))
          rw [LinearMap.mem_ker, expand] at value
          simpa [mul_comm] using value)
      exact functional_ne (LinearMap.ext fun vector => by simp [expand vector, zero])
    set basis := Module.Basis.mk kept_independent full
    set match_kept := (Pi.basisFun ℝ item).indexEquiv basis
    refine ⟨place ∘ match_kept, ?_⟩
    have columns := kept_independent.comp match_kept match_kept.injective
    exact isUnit_iff_ne_zero.1 ((Matrix.isUnit_iff_isUnit_det _).1
      (Matrix.linearIndependent_col_iff_isUnit.1 columns))
  · rintro ⟨choice, nonzero⟩
    exact LinearIndependent.of_comp (LinearMap.funLeft ℝ ℝ choice)
      (Matrix.linearIndependent_rows_of_det_ne_zero nonzero)

/-- **Independence at one place is independence almost everywhere**: features that depend on some
parameters analytically have an analytic minor that is not zero at the place, and where it is not
zero the features are independent. -/
theorem exists_analytic_minor {parameter : Type*} [NormedAddCommGroup parameter]
    [NormedSpace ℝ parameter] {features : parameter → item → unit → ℝ}
    (analytic : ∀ first output point, AnalyticAt ℝ (fun other => features other first output) point)
    {witness : parameter} (independent : LinearIndependent ℝ (features witness)) :
    ∃ value : parameter → ℝ, (∀ point, AnalyticAt ℝ value point) ∧ value witness ≠ 0 ∧
      ∀ point, value point ≠ 0 → LinearIndependent ℝ (features point) := by
  classical
  obtain ⟨choice, nonzero⟩ := linearIndependent_iff_exists_minor.1 independent
  refine ⟨fun point => minor (features point) choice, fun point => ?_, nonzero,
    fun point apart => linearIndependent_iff_exists_minor.2 ⟨choice, apart⟩⟩
  simp only [minor, Matrix.det_apply', Matrix.of_apply]
  exact Finset.analyticAt_fun_sum _ fun order _ => analyticAt_const.fun_mul
    (Finset.analyticAt_fun_prod _ fun first _ => analytic _ _ _)

/-- Some direction reads different nonzero rows as different nonzero numbers. -/
theorem exists_direction {rows : item → channel → ℝ} (different : Function.Injective rows)
    (nonzero : ∀ first, rows first ≠ 0) : ∃ direction : channel → ℝ,
      (Function.Injective fun first => ∑ input, rows first input * direction input) ∧
        ∀ first, ∑ input, rows first input * direction input ≠ 0 := by
  have reads {row : channel → ℝ} (row_ne : row ≠ 0) :
      ∀ᵐ direction : channel → ℝ, ∑ input, row input * direction input ≠ 0 := by
    refine volume_ae_ne_zero (fun point => Finset.analyticAt_fun_sum _ fun input _ =>
      analyticAt_const.fun_mul ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : channel => ℝ)
        input).analyticAt point)) (witness := row) fun zero => row_ne (funext fun input => ?_)
    simpa using (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => mul_self_nonneg _).1 zero input
      (Finset.mem_univ _)
  obtain ⟨direction, apart, away⟩ := ((ae_all_iff.2 fun pair : item × item => ae_all_iff.2
    fun unequal : pair.1 ≠ pair.2 => reads (sub_ne_zero.2 (different.ne unequal))).and
      (ae_all_iff.2 fun first => reads (nonzero first))).exists
  refine ⟨direction, fun first second same => ?_, away⟩
  by_contra unequal
  refine apart (first, second) unequal ?_
  simp only [Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]
  exact sub_eq_zero.2 same

/-- **Units that tell different nonzero rows apart**, whenever there is one unit for each row. -/
theorem exists_units [Fintype unit] (units : Fintype.card item ≤ Fintype.card unit)
    {activationBound : ℝ}
    (bound_pos : 0 < activationBound) {rows : item → channel → ℝ}
    (different : Function.Injective rows) (nonzero : ∀ first, rows first ≠ 0) :
    ∃ up : channel → unit → ℝ, LinearIndependent ℝ fun first output =>
      boundedSilu activationBound (dense up (rows first) output) := by
  obtain ⟨direction, apart, away⟩ := exists_direction different nonzero
  obtain ⟨sample, minor_ne⟩ := linearIndependent_iff_exists_minor.1
    (linearIndependent_boundedSilu bound_pos apart away)
  obtain ⟨place⟩ := Function.Embedding.nonempty_of_card_le units
  refine ⟨fun input output => direction input * Function.extend place sample 0 output,
    linearIndependent_iff_exists_minor.2 ⟨place, ?_⟩⟩
  simpa only [minor, dense, place.injective.extend_apply, ← mul_assoc, ← Finset.sum_mul]
    using minor_ne

/-- **Almost every matrix `Up` tells different nonzero rows apart.** -/
theorem ae_linearIndependent_units [Fintype unit]
    (units : Fintype.card item ≤ Fintype.card unit)
    {activationBound : ℝ} (bound_pos : 0 < activationBound) {rows : item → channel → ℝ}
    (different : Function.Injective rows) (nonzero : ∀ first, rows first ≠ 0) :
    ∀ᵐ up : channel × unit → ℝ, LinearIndependent ℝ fun first output =>
      boundedSilu activationBound (dense (fun input output => up (input, output)) (rows first)
        output) := by
  obtain ⟨witness, independent⟩ := exists_units units bound_pos different nonzero
  obtain ⟨value, analytic, witness_ne, implies⟩ := exists_analytic_minor
    (parameter := channel × unit → ℝ) (witness := fun entry => witness entry.1 entry.2)
    (features := fun up first output => boundedSilu activationBound
      (dense (fun input output => up (input, output)) (rows first) output))
    (fun first output point => analyticAt_boundedSilu activationBound (analyticAt_dense
      (A := fun (up : channel × unit → ℝ) input output => up (input, output))
      (v := fun _ => rows first)
      (fun input output => (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : channel × unit => ℝ)
        (input, output)).analyticAt point) (fun _ => analyticAt_const) output)) independent
  exact (volume_ae_ne_zero analytic witness_ne).mono implies

/-! The witnesses: the two unit vectors of the plane, and as many units. -/

private theorem unit_vectors_injective :
    Function.Injective fun first : Fin 2 => (Pi.single first 1 : Fin 2 → ℝ) :=
  fun first second same => by
    by_contra other
    simpa [other] using congrFun same first

private theorem unit_vectors_ne_zero (first : Fin 2) : (Pi.single first 1 : Fin 2 → ℝ) ≠ 0 := by
  simp

example : LinearIndependent ℝ fun (_ : Fin 1) (_ : Fin 2) => (1 : ℝ) :=
  linearIndependent_iff_exists_minor.2 ⟨fun _ => 0, by simp [minor]⟩

example := exists_direction unit_vectors_injective unit_vectors_ne_zero

example := exists_units (unit := Fin 2) le_rfl (activationBound := 6) (by norm_num)
  unit_vectors_injective unit_vectors_ne_zero

example := ae_linearIndependent_units (unit := Fin 2) le_rfl (activationBound := 6) (by norm_num)
  unit_vectors_injective unit_vectors_ne_zero

example := exists_analytic_minor (features := fun (factor : ℝ) (_ _ : Fin 1) => factor)
  (fun _ _ _ => analyticAt_id) (witness := 1)
  (linearIndependent_iff_exists_minor.2 ⟨id, by simp [minor]⟩)

end Transformer.CapriMilli.Wide
