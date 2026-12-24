module

public import Transformer.TwoBases.SelfFound.TrainingTables

/-!
# Taking a line out of one of the parts

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
tables of `TrainingTables`. When a finished unit is subtracted, one line, that of its function of
the first input, leaves one of the projections. What is left are projections again
(`IsParts.takeOut`), and the dimensions add up to one less (`sum_trace_takeOut`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate ComplexOrder

variable {A B I : Type*} [Fintype A] [DecidableEq I]

/-- The projection onto the line of a function. -/
noncomputable def lineOf (function : A → ℂ) : Matrix A A ℂ :=
  (star function ⬝ᵥ function)⁻¹ • vecMulVec function (star function)

/-- The parts with the line of a function taken out of `part i`. -/
noncomputable def takeOut (part : I → Matrix A A ℂ) (i : I) (function : A → ℂ) :
    I → Matrix A A ℂ :=
  Function.update part i (part i - lineOf function)

lemma star_dotProduct_self_ne_zero {function : A → ℂ} (nonzero : function ≠ 0) :
    star function ⬝ᵥ function ≠ 0 :=
  fun h => nonzero (dotProduct_star_self_eq_zero.mp h)

lemma lineOf_adjoint (function : A → ℂ) : (lineOf function)ᴴ = lineOf function := by
  have real : star (star function ⬝ᵥ function) = star function ⬝ᵥ function := by
    rw [← star_dotProduct_star, star_star, dotProduct_comm]
  rw [lineOf, conjTranspose_smul, conjTranspose_vecMulVec, star_star, star_inv₀, real]

lemma lineOf_mul_self {function : A → ℂ} (nonzero : function ≠ 0) :
    lineOf function * lineOf function = lineOf function := by
  have h := star_dotProduct_self_ne_zero nonzero
  rw [lineOf, smul_mul_smul_comm, vecMulVec_mul_vecMulVec, vecMulVec_smul, smul_smul]
  congr 1
  field_simp

lemma mul_lineOf (matrix : Matrix A A ℂ) (function : A → ℂ) :
    matrix * lineOf function =
      (star function ⬝ᵥ function)⁻¹ • vecMulVec (matrix *ᵥ function) (star function) := by
  rw [lineOf, mul_smul_comm, mul_vecMulVec]

lemma trace_lineOf {function : A → ℂ} (nonzero : function ≠ 0) : (lineOf function).trace = 1 := by
  rw [lineOf, trace_smul, trace_vecMulVec, dotProduct_comm function, smul_eq_mul,
    inv_mul_cancel₀ (star_dotProduct_self_ne_zero nonzero)]

namespace IsParts

variable {part : I → Matrix A A ℂ} {i : I} {function : A → ℂ}

lemma mul_self (parts : IsParts part) (j : I) : part j * part j = part j := by
  rw [parts.product, ite_eq_left rfl]

lemma mul_line (parts : IsParts part) (within : part i *ᵥ function = function) (j : I) :
    part j * lineOf function = if j = i then lineOf function else 0 := by
  rw [mul_lineOf]
  split_ifs with h
  · rw [h, within, lineOf]
  · rw [← within, mulVec_mulVec, parts.product, ite_eq_right h, zero_mulVec, zero_vecMulVec,
      smul_zero]

lemma line_mul (parts : IsParts part) (within : part i *ᵥ function = function) (j : I) :
    lineOf function * part j = if j = i then lineOf function else 0 := by
  have h := congrArg conjTranspose (parts.mul_line within j)
  rw [conjTranspose_mul, lineOf_adjoint, parts.adjoint] at h
  rw [h]
  split_ifs
  · exact lineOf_adjoint function
  · exact conjTranspose_zero

/-- **Taking a line out of one of the parts leaves parts.** -/
theorem takeOut (parts : IsParts part) (within : part i *ᵥ function = function)
    (nonzero : function ≠ 0) : IsParts (takeOut part i function) where
  adjoint j := by
    obtain rfl | h := eq_or_ne j i
    · rw [SelfFound.takeOut, Function.update_self, conjTranspose_sub, parts.adjoint,
        lineOf_adjoint]
    · rw [SelfFound.takeOut, Function.update_of_ne h, parts.adjoint]
  product j l := by
    simp only [SelfFound.takeOut]
    by_cases hj : j = i <;> by_cases hl : l = i
    · rw [hj, hl, Function.update_self, sub_mul, mul_sub, mul_sub, parts.mul_self,
        parts.mul_line within, parts.line_mul within, lineOf_mul_self nonzero]
      simp
    · rw [hj, Function.update_self, Function.update_of_ne hl, sub_mul, parts.product,
        parts.line_mul within, ite_eq_right hl, ite_eq_right (Ne.symm hl),
        ite_eq_right (Ne.symm hl), sub_zero]
    · rw [hl, Function.update_self, Function.update_of_ne hj, mul_sub, parts.product,
        parts.mul_line within, ite_eq_right hj, ite_eq_right hj, sub_zero]
    · rw [Function.update_of_ne hj, Function.update_of_ne hl, parts.product]

/-- What is left of a part lies within the part. -/
lemma mul_takeOut (parts : IsParts part) (within : part i *ᵥ function = function) (j : I) :
    part j * SelfFound.takeOut part i function j = SelfFound.takeOut part i function j := by
  obtain rfl | h := eq_or_ne j i
  · rw [SelfFound.takeOut, Function.update_self, mul_sub, parts.mul_self, parts.mul_line within,
      ite_eq_left rfl]
  · rw [SelfFound.takeOut, Function.update_of_ne h, parts.mul_self]

/-- A part is `0` as soon as its trace, the dimension of its space, is `0`. -/
lemma eq_zero_of_trace (parts : IsParts part) (h : (part i).trace = 0) : part i = 0 := by
  rw [← parts.mul_self, ← parts.adjoint i, parts.adjoint i] at h
  exact trace_conjTranspose_mul_self_eq_zero_iff.mp ((parts.adjoint i).symm ▸ h)

example : IsParts (SelfFound.takeOut diagonalPart 0 (diagonalUnit (0 : Fin 2)).1) :=
  isParts_diagonal.takeOut (singleWave_diagonal 0).within (singleWave_diagonal 0).nonzero

end IsParts

lemma trace_takeOut (part : I → Matrix A A ℂ) (i j : I) {function : A → ℂ}
    (nonzero : function ≠ 0) :
    (takeOut part i function j).trace = (part j).trace - if j = i then 1 else 0 := by
  obtain rfl | h := eq_or_ne j i
  · rw [takeOut, Function.update_self, trace_sub, trace_lineOf nonzero, ite_eq_left rfl]
  · rw [takeOut, Function.update_of_ne h, ite_eq_right h, sub_zero]

/-- The dimensions of the spaces add up to one less. -/
theorem sum_trace_takeOut [Fintype I] (part : I → Matrix A A ℂ) (i : I) {function : A → ℂ}
    (nonzero : function ≠ 0) :
    ∑ j, (takeOut part i function j).trace = ∑ j, (part j).trace - 1 := by
  simp [trace_takeOut part i _ nonzero]

example : ∑ j, (takeOut diagonalPart 0 (diagonalUnit (0 : Fin 2)).1 j).trace =
    ∑ j : Fin 2, (diagonalPart j).trace - 1 :=
  sum_trace_takeOut diagonalPart 0 (singleWave_diagonal 0).nonzero

lemma trace_nonneg_of_isParts {part : I → Matrix A A ℂ} (parts : IsParts part)
    (i : I) : 0 ≤ (part i).trace := by
  have h := (posSemidef_conjTranspose_mul_self (part i)).trace_nonneg
  rwa [parts.adjoint, parts.mul_self] at h

/-- When the dimensions add up to `0`, every part is `0`. -/
lemma IsParts.eq_zero_of_sum_trace [Fintype I] {part : I → Matrix A A ℂ} (parts : IsParts part)
    (h : ∑ i, (part i).trace = 0) : part = 0 := by
  funext i
  exact parts.eq_zero_of_trace
    ((sum_eq_zero_iff_of_nonneg fun i _ => trace_nonneg_of_isParts parts i).mp h i (mem_univ i))

omit [Fintype A] in
lemma card_before_succ {width : ℕ} (character : Fin width → I) (j : Fin width) (i : I) :
    #{l : Fin width | l.castSucc < j.succ ∧ character l = i} =
      #{l : Fin width | l.castSucc < j.castSucc ∧ character l = i} +
        if i = character j then 1 else 0 := by
  have before (l : Fin width) : l.castSucc < j.succ ↔ l = j ∨ l.castSucc < j.castSucc := by
    simp only [Fin.lt_def, Fin.ext_iff, Fin.val_succ, Fin.val_castSucc]
    omega
  split_ifs with h
  · rw [← card_insert_of_notMem (a := j) (by simp)]
    congr 1
    ext l
    simp only [mem_filter, mem_univ, true_and, mem_insert, before]
    grind
  · rw [add_zero]
    congr 1
    ext l
    simp only [mem_filter, mem_univ, true_and, before]
    grind

end Transformer.TwoBases.SelfFound
