module

public import Transformer.TwoBases.SelfFound.TrainingForm

/-!
# A finished unit leaves a residual of the same form

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `TrainingDefs` and the tables of `TrainingForm`.

* `contribution_scaled`: a unit with a single wave, given its best scale, reproduces the character
  times the projection onto the line of its function of the first input. No trace of its own scales
  is left.
* `formData_sub_contribution`: so the residual keeps its form, with that line taken out.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq I]

variable {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {i : I} {unit : ProductUnit A B A}
  {features : D → A → ℂ} {mass featureMass : ℝ}

omit [Fintype D] in
/-- The pairing of a single wave with the table at one datum. -/
lemma sum_contribution_mul_formData (waves : IsOrthogonal wave mass)
    (single : SingleWave wave part i unit) (d : D) {rightScale outScale : ℂ}
    (right : unit.2.1 = rightScale • wave i) (out : unit.2.2 = outScale • star unit.1) :
    ∑ b, ∑ c, conj (contribution features unit d b c) * formData features wave part d b c =
      conj (rightScale * outScale) * mass *
        (conj (∑ a, unit.1 a * features d a) * ∑ a, unit.1 a * features d a) := by
  have within (a : A) : ∑ c, part i a c * unit.1 c = unit.1 a := congrFun single.within a
  have inner (a c : A) : ∑ b, formTable wave part a b c * conj ((rightScale • wave i) b) =
      conj (rightScale * mass) * part i a c := by
    rw [sum_formTable_mul_conj, sum_eq_single i]
    · rw [amount_smul_wave waves, ite_eq_left rfl]
    · intro j _ hj
      rw [amount_smul_wave waves, ite_eq_right hj, map_zero, zero_mul]
    · simp
  calc ∑ b, ∑ c, conj (contribution features unit d b c) * formData features wave part d b c
      = conj (∑ a, unit.1 a * features d a) * ∑ a, features d a * ∑ c, conj (unit.2.2 c) *
          ∑ b, formTable wave part a b c * conj ((rightScale • wave i) b) := by
        simp only [contribution, formData, ← right, mul_sum, map_mul]
        rw [sum_comm]
        simp only [sum_comm (s := (univ : Finset B)) (t := (univ : Finset A))]
        rw [sum_comm]
        exact sum_congr rfl fun a _ => sum_congr rfl fun c _ => sum_congr rfl fun b _ => by ring
    _ = _ := by
        have h (a : A) : ∑ c, conj (unit.2.2 c) *
            ∑ b, formTable wave part a b c * conj ((rightScale • wave i) b) =
              conj (rightScale * outScale) * mass * unit.1 a := by
          simp only [inner]
          rw [← within a, mul_sum]
          refine sum_congr rfl fun c _ => ?_
          rw [out]
          simp only [Pi.smul_apply, smul_eq_mul, Pi.star_apply, map_mul, RCLike.star_def,
            Complex.conj_conj, Complex.conj_ofReal]
          ring
        simp only [h]
        simp only [mul_sum]
        exact sum_congr rfl fun a _ => by ring

omit [Fintype D] [Fintype I] in
/-- The square size of what a single wave writes at one datum. -/
lemma sum_contribution_mul_self (waves : IsOrthogonal wave mass) (d : D)
    {rightScale outScale : ℂ} (right : unit.2.1 = rightScale • wave i)
    (out : unit.2.2 = outScale • star unit.1) :
    ∑ b, ∑ c, conj (contribution features unit d b c) * contribution features unit d b c =
      conj (rightScale * outScale) * mass * (rightScale * outScale *
        (star unit.1 ⬝ᵥ unit.1)) *
        (conj (∑ a, unit.1 a * features d a) * ∑ a, unit.1 a * features d a) := by
  have h := waves.inner i i
  rw [ite_eq_left rfl] at h
  calc ∑ b, ∑ c, conj (contribution features unit d b c) * contribution features unit d b c
      = conj (rightScale * outScale) * (rightScale * outScale) *
          (conj (∑ a, unit.1 a * features d a) * ∑ a, unit.1 a * features d a) *
          ((∑ b, conj (wave i b) * wave i b) * ∑ c, star unit.1 c * unit.1 c) := by
        rw [sum_mul_sum, mul_sum]
        refine sum_congr rfl fun b _ => ?_
        rw [mul_sum]
        refine sum_congr rfl fun c _ => ?_
        rw [contribution, right, out]
        simp only [Pi.smul_apply, smul_eq_mul, Pi.star_apply, map_mul, RCLike.star_def,
          Complex.conj_conj]
        ring
    _ = _ := by
        rw [h, show star unit.1 ⬝ᵥ unit.1 = ∑ c, star unit.1 c * unit.1 c from rfl]
        ring

omit [Fintype I] [DecidableEq I] [Fintype B] in
/-- Orthogonal features of one size read a function without loss. -/
lemma sum_read [DecidableEq A] (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
    (left : A → ℂ) :
    ∑ d, conj (∑ a, left a * features d a) * ∑ a, left a * features d a =
      featureMass * (star left ⬝ᵥ left) := by
  calc _ = ∑ a, ∑ a', conj (left a) * left a' * ∑ d, conj (features d a) * features d a' := by
        simp only [map_sum, map_mul, sum_mul_sum]
        rw [sum_comm]
        refine sum_congr rfl fun a _ => ?_
        rw [sum_comm]
        refine sum_congr rfl fun a' _ => ?_
        rw [mul_sum]
        exact sum_congr rfl fun d _ => by ring
    _ = _ := by
        simp only [orthogonal.inner, dotProduct, mul_sum, Pi.star_apply, RCLike.star_def]
        refine sum_congr rfl fun a _ => ?_
        rw [sum_eq_single a (fun a' _ h => by rw [ite_eq_right h.symm, mul_zero]) (by simp),
          ite_eq_left rfl]
        ring

/-- The best scale of a single wave undoes the scales of its functions. -/
lemma bestScale_eq [DecidableEq A] (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
    (single : SingleWave wave part i unit) {rightScale outScale : ℂ}
    (rightScale_ne : rightScale ≠ 0) (outScale_ne : outScale ≠ 0)
    (right : unit.2.1 = rightScale • wave i) (out : unit.2.2 = outScale • star unit.1) :
    bestScale features (formData features wave part) unit =
      (rightScale * outScale * (star unit.1 ⬝ᵥ unit.1))⁻¹ := by
  have size_ne := star_dotProduct_self_ne_zero single.nonzero
  have mass_ne : (mass : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr waves.mass_pos.ne'
  have read_ne : ∑ d, conj (∑ a, unit.1 a * features d a) * ∑ a, unit.1 a * features d a ≠ 0 := by
    rw [sum_read orthogonal]
    exact mul_ne_zero (Complex.ofReal_ne_zero.mpr orthogonal.mass_pos.ne') size_ne
  rw [bestScale]
  simp only [sum_contribution_mul_formData waves single _ right out,
    sum_contribution_mul_self waves _ right out, ← mul_sum]
  have conj_ne : conj (rightScale * outScale) ≠ 0 :=
    (map_ne_zero _).mpr (mul_ne_zero rightScale_ne outScale_ne)
  field_simp

/-- The best scale keeps a single wave a single wave. -/
lemma SingleWave.scaled [DecidableEq A] (single : SingleWave wave part i unit)
    (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) :
    SingleWave wave part i (scaled features (formData features wave part) unit) := by
  obtain ⟨rightScale, rightScale_ne, right⟩ := single.right
  obtain ⟨outScale, outScale_ne, out⟩ := single.out
  refine ⟨single.within, single.nonzero, single.right,
    bestScale features (formData features wave part) unit * outScale,
    mul_ne_zero ?_ outScale_ne, ?_⟩
  · rw [bestScale_eq waves orthogonal single rightScale_ne outScale_ne right out]
    exact inv_ne_zero (mul_ne_zero (mul_ne_zero rightScale_ne outScale_ne)
      (star_dotProduct_self_ne_zero single.nonzero))
  · rw [SelfFound.scaled, out, smul_smul]

/-- **A finished unit with its best scale reproduces its character times the projection onto its
line.** The scales that the training left in the unit cancel. -/
lemma contribution_scaled [DecidableEq A] (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
    (single : SingleWave wave part i unit) :
    contribution features (scaled features (formData features wave part) unit) =
      formData features wave (Pi.single i (lineOf unit.1)) := by
  obtain ⟨rightScale, rightScale_ne, right⟩ := single.right
  obtain ⟨outScale, outScale_ne, out⟩ := single.out
  have size_ne := star_dotProduct_self_ne_zero single.nonzero
  have scale := bestScale_eq waves orthogonal single rightScale_ne outScale_ne right out
  funext d b c
  have table (a : A) : formTable wave (Pi.single i (lineOf unit.1)) a b c =
      wave i b * lineOf unit.1 a c := by
    rw [formTable, sum_eq_single i (fun j _ h => by rw [Pi.single_eq_of_ne h]; simp) (by simp),
      Pi.single_eq_same]
  simp only [formData, table]
  simp only [contribution, scaled, scale, right, out, lineOf, Pi.smul_apply,
    Matrix.smul_apply, vecMulVec_apply, smul_eq_mul, sum_mul]
  exact sum_congr rfl fun a _ => by field_simp

/-- **The residual keeps its form**: a finished unit takes its line out of one part. -/
theorem formData_sub_contribution [DecidableEq A] (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
    (single : SingleWave wave part i unit) :
    formData features wave part -
        contribution features (scaled features (formData features wave part) unit) =
      formData features wave (takeOut part i unit.1) := by
  rw [contribution_scaled waves orthogonal single]
  funext d b c
  simp only [Pi.sub_apply, formData, ← sum_sub_distrib, ← mul_sub, formTable, takeOut]
  refine sum_congr rfl fun a _ => ?_
  congr 1
  refine sum_congr rfl fun j _ => ?_
  obtain rfl | h := eq_or_ne j i
  · rw [Pi.single_eq_same, Function.update_self, Matrix.sub_apply]
  · rw [Pi.single_eq_of_ne h, Function.update_of_ne h, Matrix.zero_apply, sub_zero]

example : formData (fun d i => diagonalWave i d) diagonalWave diagonalPart -
      contribution (fun d i => diagonalWave i d) (scaled (fun d i => diagonalWave i d)
        (formData (fun d i => diagonalWave i d) diagonalWave diagonalPart)
          (diagonalUnit (0 : Fin 2))) =
    formData (fun d i => diagonalWave i d) diagonalWave
      (takeOut diagonalPart 0 (diagonalUnit 0).1) :=
  formData_sub_contribution isOrthogonal_diagonal isOrthogonal_diagonal (singleWave_diagonal 0)

end Transformer.TwoBases.SelfFound
