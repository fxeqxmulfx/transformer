module

public import Transformer.TwoBases.SelfFound.DescentRest
public import Transformer.TwoBases.SelfFound.TrainingLayer
public import Transformer.TwoBases.SelfFound.SpeedPiece
public import Transformer.TwoBases.SelfFound.TrainingTakeOut

/-!
# At the end of its run a unit misses nothing

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed, on the data of a layer.

* `missing_eq_zero`: a unit at rest with a single character has won all that one unit can win.
* `missing_eq_error`: what is missing, `featureMass` times, is a difference of two errors on the
  data, so it is continuous in the residual and in the unit together (`continuous_errorGain`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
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

end Transformer.TwoBases.SelfFound
