module

public import Transformer.CapriMilli.V3.Analytic
public import Transformer.CapriMilli.Wide.Defs
public import Transformer.CapriMilli.Wide.FeaturesUnits

/-!
# The rows that a stage leaves behind, for almost every matrix

Part of target T9a, for the blocks after the first. The stage of a block adds the normalized
product of its units with its matrix `Down` to the row of each question (`rowAfterStage`). Two
statements hold for almost every matrix `Down`:

* if the units of the stage are independent over the questions, the new rows of all questions are
  different and not zero, whatever the old rows were (`ae_rowAfterStage`);
* any units of other blocks that are independent on the old rows are independent on the new rows
  (`ae_independent_afterStage`). This asks nothing of the units of the stage itself.

Both are statements about zeros of analytic functions of the matrix. For the first the features
have a matrix that moves the row of one question and of no other (`exists_single_write`). For the
second the matrix `0` changes no row. `FeaturesLater.lean` carries them to trained matrices.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

open Filter MeasureTheory
open Transformer.CapriMilli.V3 (analyticAt_boundedSilu boundedSilu)
open Transformer.Landscape.Neural (analyticAt_dense analyticAt_meanCrossEntropy analyticAt_parameter
  analyticAt_rmsNorm dense rmsNorm rmsNorm_radicand_pos)

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category] {eps scale : ℝ} {features : question → unit → ℝ}

/-- The row of a question after a stage: the old row plus `scale` times the normalized write. -/
noncomputable def rowAfterStage (eps scale : ℝ) (features : question → unit → ℝ)
    (base : question → channel → ℝ) (down : EuclideanSpace ℝ (unit × channel)) (item : question) :
    channel → ℝ :=
  fun index => base item index + scale * written eps features down item index

omit [Fintype question] in
/-- The matrix `0` writes nothing. -/
theorem written_zero_down (item : question) (index : channel) :
    written eps features (0 : EuclideanSpace ℝ (unit × channel)) item index = 0 := by
  simp [written, dense, rmsNorm]

omit [Fintype question] in
theorem rowAfterStage_zero_down (base : question → channel → ℝ) (item : question) :
    rowAfterStage eps scale features base 0 item = base item := by
  funext index
  rw [rowAfterStage, written_zero_down, mul_zero, add_zero]

omit [Fintype question] in
theorem analyticAt_rowAfterStage (eps_pos : 0 < eps) (base : question → channel → ℝ)
    (item : question) (index : channel) (point : EuclideanSpace ℝ (unit × channel)) :
    AnalyticAt ℝ (fun down => rowAfterStage eps scale features base down item index) point :=
  analyticAt_const.fun_add (analyticAt_const.fun_mul (analyticAt_rmsNorm eps_pos
    (analyticAt_dense (v := fun _ => features item)
      (fun input output => analyticAt_parameter (input, output) point) fun _ => analyticAt_const)
    index))

/-- **Independent features can write to one question alone**: some matrix has a nonzero write for
one question, in a given channel, and no write for the others. -/
theorem exists_single_write (eps_pos : 0 < eps) (independent : LinearIndependent ℝ features)
    (item : question) (index : channel) : ∃ down : EuclideanSpace ℝ (unit × channel),
      written eps features down item index ≠ 0 ∧
        ∀ other ≠ item, written eps features down other = 0 := by
  classical
  obtain ⟨inverse, inverts⟩ := LinearMap.exists_leftInverse_of_injective
    (Fintype.linearCombination ℝ features)
    (LinearMap.ker_eq_bot.2
      (linearIndependent_iff_injective_fintypeLinearCombination.1 independent))
  set down : EuclideanSpace ℝ (unit × channel) := WithLp.toLp 2 fun entry =>
    inverse (Pi.single entry.1 1) item * (Pi.single index 1 : channel → ℝ) entry.2
  have reads (other : question) (output : channel) :
      dense (fun input output => down (input, output)) (features other) output =
        (Pi.single other 1 : question → ℝ) item * (Pi.single index 1 : channel → ℝ) output := by
    have applied := congrFun (LinearMap.congr_fun inverts (Pi.single other 1)) item
    rw [LinearMap.comp_apply, Fintype.linearCombination_apply_single, one_smul,
      LinearMap.id_apply] at applied
    rw [← applied]
    conv_rhs => rw [pi_eq_sum_univ' (features other)]
    simp [dense, down, Finset.sum_apply, Finset.sum_mul, mul_assoc]
  refine ⟨down, ?_, fun other different => funext fun output => ?_⟩
  · rw [written, rmsNorm, reads, Pi.single_eq_same, Pi.single_eq_same, mul_one]
    exact div_ne_zero one_ne_zero (Real.sqrt_pos.2 (rmsNorm_radicand_pos eps_pos _)).ne'
  · rw [written, rmsNorm, reads, Pi.single_eq_of_ne different.symm, zero_mul, zero_div,
      Pi.zero_apply]

/-- **For almost every matrix the rows after the stage are different and not zero**, if the units of
the stage are independent over the questions. Nothing is asked of the old rows. -/
theorem ae_rowAfterStage [Nonempty channel] (eps_pos : 0 < eps) (scale_ne : scale ≠ 0)
    (independent : LinearIndependent ℝ features) (base : question → channel → ℝ) :
    ∀ᵐ down : EuclideanSpace ℝ (unit × channel),
      Function.Injective (rowAfterStage eps scale features base down) ∧
        ∀ item, rowAfterStage eps scale features base down item ≠ 0 := by
  obtain ⟨index⟩ := ‹Nonempty channel›
  have moved (item : question) (target : EuclideanSpace ℝ (unit × channel) → ℝ)
      (analytic : ∀ point, AnalyticAt ℝ target point)
      (still : ∀ down, (∀ other ≠ item, written eps features down other = 0) →
        target down = target 0) :
      ∀ᵐ down, rowAfterStage eps scale features base down item index - target down ≠ 0 := by
    obtain ⟨down, writes, silent⟩ := exists_single_write eps_pos independent item index
    by_contra everywhere
    have zero (point : EuclideanSpace ℝ (unit × channel)) :
        rowAfterStage eps scale features base point item index - target point = 0 := by
      by_contra apart
      exact everywhere (euclidean_ae_ne_zero (fun other =>
        (analyticAt_rowAfterStage eps_pos base item index other).fun_sub (analytic other)) apart)
    have first := zero 0
    have second := zero down
    rw [still down silent, rowAfterStage] at second
    rw [rowAfterStage_zero_down] at first
    exact mul_ne_zero scale_ne writes (by linarith)
  have different : ∀ᵐ down : EuclideanSpace ℝ (unit × channel), ∀ pair : question × question,
      pair.1 ≠ pair.2 → rowAfterStage eps scale features base down pair.1 index -
        rowAfterStage eps scale features base down pair.2 index ≠ 0 :=
    ae_all_iff.2 fun pair => ae_all_iff.2 fun unequal => moved pair.1 _
      (analyticAt_rowAfterStage eps_pos base pair.2 index) fun down silent => by
        rw [rowAfterStage_zero_down, rowAfterStage, silent pair.2 (Ne.symm unequal), Pi.zero_apply,
          mul_zero, add_zero]
  have nonzero : ∀ᵐ down : EuclideanSpace ℝ (unit × channel), ∀ item,
      rowAfterStage eps scale features base down item index - 0 ≠ 0 :=
    ae_all_iff.2 fun item => moved item (fun _ => 0) (fun _ => analyticAt_const) fun _ _ => rfl
  filter_upwards [different, nonzero] with down apart away
  refine ⟨fun first second same => ?_, fun item zero => away item (by rw [zero]; simp)⟩
  by_contra unequal
  exact apart (first, second) unequal (by rw [same, sub_self])

/-- **Units of other blocks stay independent for almost every matrix.** If the units with the
matrices `up reader` are independent over the questions on the old rows, then for almost every
matrix of the stage they are independent on the new rows, all readers at once. -/
theorem ae_independent_afterStage {reader : Type*} [Countable reader] {output : Type*}
    (eps_pos : 0 < eps) (activationBound : ℝ) {up : reader → channel → output → ℝ}
    {base : question → channel → ℝ} (independent : ∀ block, LinearIndependent ℝ
      fun item => fun place => boundedSilu activationBound (dense (up block) (base item) place)) :
    ∀ᵐ down : EuclideanSpace ℝ (unit × channel), ∀ block, LinearIndependent ℝ
      fun item => fun place => boundedSilu activationBound
        (dense (up block) (rowAfterStage eps scale features base down item) place) := by
  refine ae_all_iff.2 fun block => ?_
  obtain ⟨value, analytic, nonzero, implies⟩ := exists_analytic_minor
    (parameter := EuclideanSpace ℝ (unit × channel)) (witness := 0)
    (features := fun down item place => boundedSilu activationBound
      (dense (up block) (rowAfterStage eps scale features base down item) place))
    (fun item place point => analyticAt_boundedSilu activationBound (analyticAt_dense
      (A := fun _ => up block) (fun _ _ => analyticAt_const)
      (fun index => analyticAt_rowAfterStage eps_pos base item index point) place))
    (by simpa only [rowAfterStage_zero_down] using independent block)
  exact (euclidean_ae_ne_zero analytic nonzero).mono implies

/-! The witnesses: two questions with the unit vectors as features, two channels, and an old row
that is the same for both questions. -/

private theorem unit_features_independent :
    LinearIndependent ℝ fun first : Fin 2 => (Pi.single first 1 : Fin 2 → ℝ) :=
  Pi.linearIndependent_single_one (Fin 2) ℝ

example := exists_single_write (channel := Fin 2) (eps := 1) one_pos unit_features_independent 0 1

example := ae_rowAfterStage (channel := Fin 2) (eps := 1) (scale := 1) one_pos one_ne_zero
  unit_features_independent fun _ _ => 5

example (item : Fin 2) := analyticAt_rowAfterStage (channel := Fin 2) (eps := 1) (scale := 1)
  (features := fun first => (Pi.single first 1 : Fin 2 → ℝ)) one_pos (fun _ _ => 5) item 0 0

private theorem unit_rows_injective :
    Function.Injective fun first : Fin 2 => (Pi.single first 1 : Fin 2 → ℝ) :=
  unit_features_independent.injective

private theorem witness_units : ∃ up : Fin 2 → Fin 2 → ℝ, LinearIndependent ℝ fun first output =>
    boundedSilu 6 (dense up (Pi.single first 1 : Fin 2 → ℝ) output) :=
  exists_units le_rfl (by norm_num) unit_rows_injective fun first => by simp

example := ae_independent_afterStage (reader := Unit) (unit := Fin 2) (scale := 1)
  (features := fun first => (Pi.single first 1 : Fin 2 → ℝ)) (eps := 1) one_pos 6
  (up := fun _ => witness_units.choose) fun _ => witness_units.choose_spec

end Transformer.CapriMilli.Wide
