module

public import Transformer.TwoBases.SelfFound.SpeedGap
public import Transformer.TwoBases.SelfFound.SpeedCurve

/-!
# What is missing, on the data

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, for the steps `dataDescend` of `DescentData` on exact features and an exact residual.

* `dataError_formData`: the error of a unit on the data is what is missing, `featureMass` times, up
  to a number that does not depend on the unit.
* `mass_mul_missing_le_gradient`: `mass_mul_missing_le` of `SpeedGap` for the gradient on the data.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate RealInnerProductSpace

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq A]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass reach : ℝ}

omit [DecidableEq A] in
/-- The sum of the squared sizes of a unit is the squared length of its three vectors. -/
lemma lengthSq_vectorsOf {C : Type*} [Fintype C] (unit : ProductUnit A B C) :
    lengthSq (vectorsOf unit) = ∑ role, roleSize unit role := by
  rw [Fin.sum_univ_three]
  simp only [lengthSq, vectorsOf, norm_toLp]
  rfl

section Features

variable (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)

include orthogonal

/-- The size of what a unit adds to the scores. -/
lemma norm_contribution_sq (unit : ProductUnit A B A) :
    ‖tensorOf (contribution features unit)‖ ^ 2 = featureMass * volume3 unit ^ 2 := by
  rw [← formOf_vectorsOf, norm_formOf, mul_pow, mul_pow]
  simp only [vectorsOf, norm_toLp]
  rw [size_readThrough orthogonal, volume3]
  ring

omit [DecidableEq I] in
/-- What a unit has in common with the labels of a layer. -/
lemma inner_contribution (unit : ProductUnit A B A) :
    ⟪tensorOf (formData features wave part), tensorOf (contribution features unit)⟫ =
      featureMass * correlation (formTable wave part) unit := by
  have h := inner_tensorOf_formData (features := features) (wave := wave) (part := part)
    (readThrough features unit.1) unit.2.1 unit.2.2
  have own : (fun d b c => readThrough features unit.1 d * unit.2.1 b * unit.2.2 c) =
      contribution features unit := rfl
  rw [own, gather_readThrough orthogonal] at h
  rw [h, correlation, correlation, ← Complex.re_ofReal_mul]
  refine congrArg Complex.re ?_
  simp only [Pi.smul_apply, smul_eq_mul, mul_sum]
  exact sum_congr rfl fun a _ => sum_congr rfl fun b _ => sum_congr rfl fun c _ => by ring

omit [DecidableEq I] in
/-- **The error on the data is what is missing**, `featureMass` times, up to a constant. -/
theorem dataError_formData (unit : ProductUnit A B A) :
    dataError features (formData features wave part) unit =
      1 / 2 * ‖tensorOf (formData features wave part)‖ ^ 2 - featureMass * mass / 2 +
        featureMass * missing wave part mass unit := by
  rw [← tripleError_vectorsOf, tripleError, formOf_vectorsOf, norm_sub_sq_real, real_inner_comm,
    norm_contribution_sq orthogonal, inner_contribution orthogonal, missing]
  ring

omit [DecidableEq I] in
/-- The gradient on the data is that of the table, `featureMass` times. -/
lemma dataGradient_formData (unit : ProductUnit A B A) :
    dataGradient features (formData features wave part) unit =
      featureMass • unitGradient (formTable wave part) unit := by
  rw [dataGradient_eq orthogonal, seen_formData orthogonal]
  refine Prod.ext ?_ (Prod.ext ?_ ?_) <;> funext place <;>
    simp only [unitGradient, pullLeft, pullRight, pullAnswer, Prod.smul_fst, Prod.smul_snd,
      Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Complex.real_smul, mul_sub, mul_sum] <;>
    push_cast <;>
    simp only [mul_assoc]

/-- **While at most a quarter is missing the gradient on the data is long**, against what is
missing. -/
theorem mass_mul_missing_le_gradient (parts : IsParts part) (waves : IsOrthogonal wave mass)
    {unit : ProductUnit A B A} (small : missing wave part mass unit ≤ mass / 8)
    (inside : Within reach (vectorsOf unit)) :
    featureMass * mass * (featureMass * missing wave part mass unit) ≤ 32 * reach ^ 2 *
      lengthSq (vectorsOf (dataGradient features (formData features wave part) unit)) := by
  have sizes (role : Fin 3) : roleSize unit role ≤ reach ^ 2 := by
    rw [← lengths_vectorsOf]
    exact (within_iff_lengths inside.reach_nonneg).mp inside role
  have h := mass_mul_missing_le parts waves small sizes
  rw [dataGradient_formData orthogonal, vectorsOf_smul, lengthSq_smul, lengthSq_vectorsOf]
  have := mul_le_mul_of_nonneg_left h (sq_nonneg featureMass)
  linarith

end Features

/-- Eight data share one channel. -/
example := dataError_formData (features := fun (_ : Fin 8) (_ : Fin 1) => 1) (part := diagonalPart)
  (wave := diagonalWave) (mass := 1) isOrthogonal_shared (diagonalUnit 0)

/-- The unit of the diagonal table with one place misses nothing. -/
example := mass_mul_missing_le (reach := 1) isParts_diagonal (isOrthogonal_diagonal (J := Fin 1))
  (unit := diagonalUnit 0) (by
    simp [missing, volume3, correlation, formTable, diagonalUnit, diagonalWave, diagonalPart, size]
    norm_num)
  (fun role => by fin_cases role <;> simp [roleSize, diagonalUnit, size])

/-- Eight data share one channel, and the unit has reached the label `1` but for a factor. -/
example := mass_mul_missing_le_gradient (features := fun (_ : Fin 8) (_ : Fin 1) => 1) (reach := 1)
  isOrthogonal_shared isParts_diagonal (isOrthogonal_diagonal (J := Fin 1))
  (unit := diagonalUnit 0) (by
    simp [missing, volume3, correlation, formTable, diagonalUnit, diagonalWave, diagonalPart, size]
    norm_num)
  ⟨by simp [vectorsOf, diagonalUnit], by simp [vectorsOf, diagonalUnit],
    by simp [vectorsOf, diagonalUnit]⟩

end Transformer.TwoBases.SelfFound
