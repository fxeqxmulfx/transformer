module

public import Transformer.TwoBases.SelfFound.DescentWeights

/-!
# The three sizes of a unit in a step of gradient descent, on any table

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `descend` of `TrainingDescent` on any table. `DynamicsDrift` has the same facts for the labels
of one group, written in the amounts of its characters.

* `squaredError_eq`: the loss is that of the unit without weights, plus half the product of the
  three squared sizes, minus the correlation with the table.
* `roleSize_descend`: a step pulls on the three squared sizes with the same force, so their
  differences move by at most `rate² · ‖gradient‖²`.
* `turnUnit`, `turnTable`: the three functions of a unit play the same part. Turning them, and the
  table with them, changes neither the loss nor the training (`iterate_descend_turnUnit`). So what
  is proved for the last function holds for all three.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

variable {A B C : Type*} [Fintype A] [Fintype B] [Fintype C]

/-- The loss from the sizes and the correlation. -/
lemma squaredError_eq (table : A → B → C → ℂ) (unit : ProductUnit A B C) :
    squaredError table unit = squaredError table 0 +
      1 / 2 * (size unit.1 ^ 2 * size unit.2.1 ^ 2 * size unit.2.2 ^ 2) -
        correlation table unit := by
  have h := squaredError_add_left table 0 unit.2.1 unit.2.2 unit.1
  have empty : squaredError table ((0 : A → ℂ), unit.2.1, unit.2.2) = squaredError table 0 := by
    simp [squaredError]
  have pairing : (∑ i, conj (unit.1 i) * (((size unit.2.1 ^ 2 * size unit.2.2 ^ 2 : ℝ) : ℂ) •
      (0 : A → ℂ) - pullLeft table unit.2.1 unit.2.2) i).re = -correlation table unit := by
    rw [show unit = (unit.1, unit.2.1, unit.2.2) from rfl, correlation_eq_left, ← Complex.neg_re,
      ← sum_neg_distrib, Complex.re_sum, Complex.re_sum]
    refine sum_congr rfl fun a _ => ?_
    simp only [smul_zero, zero_sub, Pi.neg_apply, Complex.mul_re, Complex.neg_re, Complex.neg_im,
      Complex.conj_re, Complex.conj_im]
    ring
  rw [zero_add, empty, pairing] at h
  rw [show unit = (unit.1, unit.2.1, unit.2.2) from rfl, h]
  ring

lemma squaredError_nonneg (table : A → B → C → ℂ) (unit : ProductUnit A B C) :
    0 ≤ squaredError table unit := by
  unfold squaredError
  positivity

/-- The squared sizes of the three functions. -/
noncomputable def roleSize (unit : ProductUnit A B C) : Fin 3 → ℝ :=
  ![size unit.1 ^ 2, size unit.2.1 ^ 2, size unit.2.2 ^ 2]

lemma roleSize_nonneg (unit : ProductUnit A B C) (role : Fin 3) : 0 ≤ roleSize unit role := by
  fin_cases role <;> exact sq_nonneg _

lemma continuous_roleSize (role : Fin 3) :
    Continuous fun unit : ProductUnit A B C => roleSize unit role := by
  have first : Continuous fun unit : ProductUnit A B C => size unit.1 ^ 2 :=
    (continuous_size.comp continuous_fst).pow 2
  have second : Continuous fun unit : ProductUnit A B C => size unit.2.1 ^ 2 :=
    (continuous_size.comp (continuous_fst.comp continuous_snd)).pow 2
  have third : Continuous fun unit : ProductUnit A B C => size unit.2.2 ^ 2 :=
    (continuous_size.comp (continuous_snd.comp continuous_snd)).pow 2
  fin_cases role <;> assumption

lemma norm_sq_eq_roleSize (weights : UnitWeights A B C) :
    ‖weights‖ ^ 2 = ∑ role, roleSize (unitOf weights) role := by
  rw [norm_sq_unitOf, Fin.sum_univ_three]
  rfl

lemma roleSize_le_norm_sq (weights : UnitWeights A B C) (role : Fin 3) :
    roleSize (unitOf weights) role ≤ ‖weights‖ ^ 2 := by
  rw [norm_sq_eq_roleSize]
  exact single_le_sum (fun role _ => roleSize_nonneg _ role) (mem_univ role)

private lemma size_step (rate shrink : ℝ) (function pull : A → ℂ) :
    size (function - rate • ((shrink : ℂ) • function - pull)) ^ 2 =
      size function ^ 2 - 2 * rate * (shrink * size function ^ 2 -
        (∑ a, conj (pull a) * function a).re) +
          rate ^ 2 * size ((shrink : ℂ) • function - pull) ^ 2 := by
  simp only [size_sq, Complex.re_sum, mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  refine sum_congr rfl fun a _ => ?_
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Complex.real_smul, Complex.sq_norm,
    Complex.normSq_apply, Complex.sub_re, Complex.sub_im, Complex.mul_re, Complex.mul_im,
    Complex.ofReal_re, Complex.ofReal_im, Complex.conj_re, Complex.conj_im]
  ring

/-- **One step on the squared size of one function.** The force is the same for all three. -/
lemma roleSize_descend (rate : ℝ) (table : A → B → C → ℂ) (unit : ProductUnit A B C)
    (role : Fin 3) : roleSize (descend rate table unit) role = roleSize unit role -
      2 * rate * (size unit.1 ^ 2 * size unit.2.1 ^ 2 * size unit.2.2 ^ 2 -
        correlation table unit) + rate ^ 2 * roleSize (unitGradient table unit) role := by
  obtain ⟨left, right, out⟩ := unit
  fin_cases role
  · refine (size_step rate _ left _).trans ?_
    rw [← correlation_eq_left]
    simp only [roleSize, unitGradient, Fin.zero_eta, Matrix.cons_val_zero]
    ring
  · refine (size_step rate _ right _).trans ?_
    rw [← correlation_eq_right]
    simp only [roleSize, unitGradient, Fin.mk_one, Matrix.cons_val_one, Matrix.cons_val_zero]
    ring
  · refine (size_step rate _ out _).trans ?_
    rw [← correlation_eq_answer]
    simp only [roleSize, unitGradient, Fin.reduceFinMk, Matrix.cons_val]

/-- **The difference of two squared sizes moves by at most `rate² · ‖gradient‖²`.** -/
lemma abs_sub_roleSize_descend (rate : ℝ) (table : A → B → C → ℂ) (weights : UnitWeights A B C)
    (role other : Fin 3) :
    |roleSize (descend rate table (unitOf weights)) role -
        roleSize (descend rate table (unitOf weights)) other -
          (roleSize (unitOf weights) role - roleSize (unitOf weights) other)| ≤
      rate ^ 2 * ‖gradient (tableLoss table) weights‖ ^ 2 := by
  have first := roleSize_le_norm_sq (gradient (tableLoss table) weights) role
  have second := roleSize_le_norm_sq (gradient (tableLoss table) weights) other
  have first_nonneg := roleSize_nonneg (unitOf (gradient (tableLoss table) weights)) role
  have second_nonneg := roleSize_nonneg (unitOf (gradient (tableLoss table) weights)) other
  rw [unitOf_gradient] at first second first_nonneg second_nonneg
  rw [roleSize_descend, roleSize_descend, show ∀ one two force firstPush secondPush : ℝ,
    one - force + firstPush - (two - force + secondPush) - (one - two) = firstPush - secondPush from
      fun _ _ _ _ _ => by ring, ← mul_sub, abs_mul, abs_of_nonneg (sq_nonneg rate)]
  exact mul_le_mul_of_nonneg_left (abs_le.2 ⟨by linarith, by linarith⟩) (sq_nonneg rate)

/-- The unit with its functions turned by one place. -/
def turnUnit (unit : ProductUnit A B C) : ProductUnit B C A := (unit.2.1, unit.2.2, unit.1)

/-- The table with its indices turned by one place. -/
def turnTable (table : A → B → C → ℂ) (second : B) (third : C) (first : A) : ℂ :=
  table first second third

lemma correlation_turnUnit (table : A → B → C → ℂ) (unit : ProductUnit A B C) :
    correlation (turnTable table) (turnUnit unit) = correlation table unit := by
  simp only [correlation, turnTable, turnUnit]
  refine congrArg _ (Eq.symm (sum_comm.trans (sum_congr rfl fun b _ =>
    sum_comm.trans (sum_congr rfl fun c _ => sum_congr rfl fun a _ => ?_))))
  ring

lemma squaredError_turnUnit (table : A → B → C → ℂ) (unit : ProductUnit A B C) :
    squaredError (turnTable table) (turnUnit unit) = squaredError table unit := by
  simp only [squaredError, turnTable, turnUnit]
  refine congrArg _ (Eq.symm (sum_comm.trans (sum_congr rfl fun b _ =>
    sum_comm.trans (sum_congr rfl fun c _ => sum_congr rfl fun a _ => ?_))))
  rw [mul_assoc (unit.1 a), mul_comm (unit.1 a)]

lemma unitGradient_turnUnit (table : A → B → C → ℂ) (unit : ProductUnit A B C) :
    unitGradient (turnTable table) (turnUnit unit) = turnUnit (unitGradient table unit) := by
  refine Prod.ext ?_ (Prod.ext ?_ ?_)
  · funext b
    simp only [unitGradient, turnUnit, pullLeft, pullRight, turnTable, Pi.sub_apply]
    rw [sum_comm, mul_comm (size unit.2.2 ^ 2)]
    simp only [mul_comm (conj (unit.2.2 _))]
  · funext c
    simp only [unitGradient, turnUnit, pullRight, pullAnswer, turnTable, Pi.sub_apply]
    rw [sum_comm, mul_comm (size unit.2.1 ^ 2)]
    simp only [mul_comm (conj (unit.2.1 _))]
  · funext a
    simp only [unitGradient, turnUnit, pullAnswer, pullLeft, turnTable, Pi.sub_apply]

/-- **Turning the functions and the table does not change the training.** -/
lemma iterate_descend_turnUnit (rate : ℝ) (table : A → B → C → ℂ) (unit : ProductUnit A B C)
    (round : ℕ) : (descend rate (turnTable table))^[round] (turnUnit unit) =
      turnUnit ((descend rate table)^[round] unit) :=
  (Function.Semiconj.iterate_right (f := turnUnit) (fun unit => by
    rw [descend_eq, descend_eq, unitGradient_turnUnit]
    rfl) round unit).symm

omit [Fintype A] [Fintype B] [Fintype C] in
lemma continuous_turnUnit : Continuous (turnUnit : ProductUnit A B C → ProductUnit B C A) := by
  unfold turnUnit
  fun_prop

end Transformer.TwoBases.SelfFound
