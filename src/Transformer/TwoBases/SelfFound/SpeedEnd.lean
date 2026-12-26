module

public import Transformer.TwoBases.SelfFound.DescentRest
public import Transformer.TwoBases.SelfFound.TrainingLayer
public import Transformer.TwoBases.SelfFound.SpeedNear
public import Transformer.TwoBases.SelfFound.SpeedPiece
public import Transformer.TwoBases.SelfFound.TrainingTakeOut

/-!
# At the end of its run a unit misses nothing, and the limits that say so for late residuals

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed, on the data of a layer.

* `missing_eq_zero`: a unit at rest with a single character has won all that one unit can win.
* `missing_eq_error`: what is missing, `featureMass` times, is a difference of two errors on the
  data, so it is continuous in the residual and in the unit together (`continuous_errorGain`).
* `tendsto_run` and `tendsto_errorGain`: when all units are trained longer and longer, the features
  and the residual that a unit gets change with the number of steps. A run of a fixed length and
  what a unit has won go to their limits with them. Tables whose distance goes to zero have the same
  limit.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix Filter Topology
open scoped ComplexConjugate RealInnerProductSpace

/-- How much a unit changes the error on the data. -/
noncomputable def errorGain {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]
    (features : D → A → ℂ) (residual : D → B → C → ℂ) (unit : ProductUnit A B C) : ℝ :=
  dataError features residual unit - dataError features residual 0

lemma continuous_errorGain {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D] :
    Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      errorGain input.1 input.2.1 input.2.2 := by
  unfold errorGain dataError contribution
  fun_prop

section Missing

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq A]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass : ℝ} {unit : ProductUnit A B A} {i : I}

omit [DecidableEq I] in
/-- What is missing as a difference of errors. -/
lemma missing_eq_error (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
    (unit : ProductUnit A B A) : featureMass * missing wave part mass unit =
      errorGain features (formData features wave part) unit + featureMass * mass / 2 := by
  have zero : featureMass * missing wave part mass (0 : ProductUnit A B A) =
      featureMass * mass / 2 := by
    rw [missing, volume3, correlation]
    simp [size]
    ring
  rw [errorGain, dataError_formData (mass := mass) orthogonal unit,
    dataError_formData (mass := mass) orthogonal 0, zero]
  ring

/-- **A unit at rest with a single character misses nothing.** -/
theorem missing_eq_zero (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (single : SingleWave wave part i unit)
    (rest : dataGradient features (formData features wave part) unit = 0) :
    missing wave part mass unit = 0 := by
  have gain_pos := orthogonal.mass_pos
  have piece : contribution features unit =
      formData features wave (Pi.single i (lineOf unit.1)) := by
    rw [← contribution_scaled waves orthogonal single,
      scaled_eq_self rest (single.writes waves orthogonal)]
  have own : volume3 unit ^ 2 = mass := by
    have h := norm_contribution_sq orthogonal unit
    rw [piece, norm_piece_sq waves orthogonal single.nonzero] at h
    exact (mul_left_cancel₀ gain_pos.ne' h).symm
  have alone {other : I → Matrix A A ℂ} (others : IsParts other)
      (within : other i *ᵥ unit.1 = unit.1) : correlation (formTable wave other) unit =
        (amount wave unit.2.1 i * (unit.2.2 ⬝ᵥ unit.1)).re := by
    have form := correlation_form (wave := wave) others 1 unit
    rw [Complex.ofReal_one, one_smul, one_mul] at form
    obtain ⟨scale, -, right⟩ := single.right
    rw [form, sum_eq_single i (fun j _ differ => by
      rw [share, right, amount_smul_wave waves, ite_eq_right differ]
      simp) (by simp), share, within]
  have line : (Pi.single i (lineOf unit.1) : I → Matrix A A ℂ) i *ᵥ unit.1 = unit.1 := by
    rw [Pi.single_eq_same]
    have h := lineOf_mulVec parts unit.1 (i := i) (by rw [single.within]; exact single.nonzero)
    rwa [single.within] at h
  have common : correlation (formTable wave part) unit = mass := by
    have h := inner_contribution (wave := wave) (part := Pi.single i (lineOf unit.1)) orthogonal
      unit
    rw [piece, real_inner_self_eq_norm_sq, norm_piece_sq waves orthogonal single.nonzero,
      alone (isParts_single single.nonzero i) line, ← alone parts single.within] at h
    exact (mul_left_cancel₀ gain_pos.ne' h).symm
  rw [missing, own, common]
  ring

/-- In the diagonal table a unit that answers at one place is at rest there. -/
example := missing_eq_zero (features := fun d i : Fin 1 => diagonalWave i d)
  (isOrthogonal_diagonal (J := Fin 1)) isOrthogonal_diagonal isParts_diagonal
  (singleWave_diagonal 0)
  (by
    simp [dataGradient, unitGradient, gather, readThrough, pullLeft, pullRight, pullAnswer, size,
      formData, formTable, diagonalWave, diagonalPart, diagonalUnit, funext_iff, Prod.ext_iff])

end Missing

section Limits

variable {A B D : Type*} [Fintype A] [Fintype B] [Fintype D] {features : D → A → ℂ}
  {other : ℕ → D → A → ℂ} {gap : ℕ → ℝ}

/-- What goes to zero after a multiplication with `step` goes to zero. -/
lemma tendsto_of_mul {value : ℕ → ℝ} (nonneg : ∀ᶠ step in atTop, 0 ≤ value step)
    (small : Tendsto (fun step : ℕ => step * value step) atTop (𝓝 0)) :
    Tendsto value atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds small nonneg ?_
  filter_upwards [nonneg, eventually_ge_atTop 1] with step value_nonneg large
  exact le_mul_of_one_le_left value_nonneg (by exact_mod_cast large)

/-- What a unit changes goes to its limit with the features, the residual and the unit. -/
lemma tendsto_errorGain {C : Type*} [Fintype C] {residuals : ℕ → D → B → C → ℂ}
    {residual' : D → B → C → ℂ} {units : ℕ → ProductUnit A B C} {unit' : ProductUnit A B C}
    (one : Tendsto other atTop (𝓝 features)) (two : Tendsto residuals atTop (𝓝 residual'))
    (three : Tendsto units atTop (𝓝 unit')) :
    Tendsto (fun step => errorGain (other step) (residuals step) (units step)) atTop
      (𝓝 (errorGain features residual' unit')) := by
  have all : Tendsto (fun step => (other step, residuals step, units step)) atTop
      (𝓝 (features, residual', unit')) := one.prodMk_nhds (two.prodMk_nhds three)
  have h := ((continuous_errorGain (A := A) (B := B) (C := C) (D := D)).tendsto
    (features, residual', unit')).comp all
  rw [Function.comp_def] at h
  exact h

/-- A run of a fixed length goes to its limit with the features and the residual. -/
lemma tendsto_run {C : Type*} [Fintype C] {residuals : ℕ → D → B → C → ℂ}
    {residual' : D → B → C → ℂ} (one : Tendsto other atTop (𝓝 features))
    (two : Tendsto residuals atTop (𝓝 residual')) (rate : ℝ) (start : ProductUnit A B C)
    (few : ℕ) :
    Tendsto (fun step => (dataDescend rate (other step) (residuals step))^[few] start) atTop
      (𝓝 ((dataDescend rate features residual')^[few] start)) := by
  have both : Tendsto (fun step => (other step, residuals step)) atTop
      (𝓝 (features, residual')) := one.prodMk_nhds two
  have h := ((continuous_iterate_dataDescend (D := D) rate start few).tendsto
    (features, residual')).comp both
  rw [Function.comp_def] at h
  exact h

/-- Tables whose distance goes to zero have the same limit. -/
lemma tendsto_of_norm_tensorOf {C : Type*} [Fintype C] {first second : ℕ → D → B → C → ℂ}
    {end' : D → B → C → ℂ} {distance : ℕ → ℝ} (tends : Tendsto first atTop (𝓝 end'))
    (small : Tendsto distance atTop (𝓝 0))
    (le : ∀ᶠ step in atTop, ‖tensorOf (first step - second step)‖ ≤ distance step) :
    Tendsto second atTop (𝓝 end') := by
  refine tendsto_pi_nhds.mpr fun d => tendsto_pi_nhds.mpr fun b => tendsto_pi_nhds.mpr fun c => ?_
  have own : Tendsto (fun step => first step d b c) atTop (𝓝 (end' d b c)) :=
    tendsto_pi_nhds.mp (tendsto_pi_nhds.mp (tendsto_pi_nhds.mp tends d) b) c
  have apart : Tendsto (fun step => first step d b c - second step d b c) atTop (𝓝 0) := by
    refine squeeze_zero_norm' ?_ small
    filter_upwards [le] with step le
    exact (PiLp.norm_apply_le (tensorOf (first step - second step)) (d, b, c)).trans le
  simpa using own.sub apart

/-- Features whose distance goes to zero converge. -/
lemma tendsto_of_featureSize (small : Tendsto gap atTop (𝓝 0))
    (le : ∀ᶠ step in atTop, featureSize (other step - features) ≤ gap step) :
    Tendsto other atTop (𝓝 features) := by
  refine tendsto_pi_nhds.mpr fun d => tendsto_pi_nhds.mpr fun i => ?_
  rw [tendsto_iff_norm_sub_tendsto_zero]
  refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ small
  filter_upwards [le] with step le
  refine le_trans (Real.le_sqrt_of_sq_le ?_) le
  have one := single_le_sum (f := fun j => ‖(other step - features) d j‖ ^ 2)
    (fun _ _ => sq_nonneg _) (mem_univ i)
  have two := single_le_sum (f := fun d => ∑ j, ‖(other step - features) d j‖ ^ 2)
    (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ d)
  exact one.trans two

end Limits

end Transformer.TwoBases.SelfFound
