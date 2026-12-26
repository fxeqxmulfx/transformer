module

public import Transformer.TwoBases.SelfFound.SpeedData

/-!
# The gradient on the data is the gradient of the form

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, for `dataDescend` of `DescentData` in the words of `SpeedData`.

* `isSlope_vectorsOf`: the gradient of the error in the three vectors is `dataGradient`.
* `isDescent_dataDescend`: a run of `dataDescend` is a run of descent.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate RealInnerProductSpace

variable {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]

private lemma sum_slope {X Y : Type*} [Fintype X] [Fintype Y] (function change : X → ℂ)
    (factor : Y → ℂ) (table : X → Y → ℂ) {shrink : ℂ}
    (total : shrink = ∑ y, conj (factor y) * factor y) (real : conj shrink = shrink) :
    ∑ x, conj (shrink * function x - ∑ y, table x y * conj (factor y)) * change x =
      ∑ x, ∑ y, conj (function x * factor y - table x y) * (change x * factor y) := by
  refine sum_congr rfl fun x _ => ?_
  rw [map_sub, map_mul, real, total, map_sum, sub_mul, sum_mul, sum_mul, sum_mul, ← sum_sub_distrib]
  refine sum_congr rfl fun y _ => ?_
  simp only [map_sub, map_mul, Complex.conj_conj]
  ring

private lemma size_sq_eq_sum {Z : Type*} [Fintype Z] (function : Z → ℂ) :
    ((size function ^ 2 : ℝ) : ℂ) = ∑ x, conj (function x) * function x :=
  (star_dotProduct_self function).symm

private lemma shrink_eq {X Y : Type*} [Fintype X] [Fintype Y] (first : X → ℂ) (second : Y → ℂ) :
    ((size first ^ 2 * size second ^ 2 : ℝ) : ℂ) =
      ∑ pair : X × Y, conj (first pair.1 * second pair.2) * (first pair.1 * second pair.2) := by
  rw [Complex.ofReal_mul, size_sq_eq_sum, size_sq_eq_sum, sum_mul_sum, Fintype.sum_prod_type]
  exact sum_congr rfl fun x _ => sum_congr rfl fun y _ => by rw [map_mul]; ring

/-- The gradient against a table, by its pairings with every change of one function. -/
lemma pairing_unitGradient (table : A → B → C → ℂ) (unit : ProductUnit A B C) :
    (∀ change : A → ℂ, ∑ a, conj ((unitGradient table unit).1 a) * change a = ∑ a, ∑ b, ∑ c,
        conj (unit.1 a * unit.2.1 b * unit.2.2 c - table a b c) *
          (change a * unit.2.1 b * unit.2.2 c)) ∧
      (∀ change : B → ℂ, ∑ b, conj ((unitGradient table unit).2.1 b) * change b = ∑ a, ∑ b, ∑ c,
        conj (unit.1 a * unit.2.1 b * unit.2.2 c - table a b c) *
          (unit.1 a * change b * unit.2.2 c)) ∧
      ∀ change : C → ℂ, ∑ c, conj ((unitGradient table unit).2.2 c) * change c = ∑ a, ∑ b, ∑ c,
        conj (unit.1 a * unit.2.1 b * unit.2.2 c - table a b c) *
          (unit.1 a * unit.2.1 b * change c) := by
  obtain ⟨left, right, out⟩ := unit
  refine ⟨fun change => ?_, fun change => ?_, fun change => ?_⟩
  · refine Eq.trans ?_ ((sum_slope left change (fun pair : B × C => right pair.1 * out pair.2)
      (fun a pair => table a pair.1 pair.2) (shrink_eq right out)
        (Complex.conj_ofReal _)).trans ?_)
    · simp only [unitGradient, pullLeft, Fintype.sum_prod_type, map_mul, Pi.sub_apply,
        Pi.smul_apply, smul_eq_mul]
    · simp only [Fintype.sum_prod_type, mul_assoc]
  · refine Eq.trans ?_ ((sum_slope right change (fun pair : A × C => left pair.1 * out pair.2)
      (fun b pair => table pair.1 b pair.2) (shrink_eq left out)
        (Complex.conj_ofReal _)).trans ?_)
    · simp only [unitGradient, pullRight, Fintype.sum_prod_type, map_mul, Pi.sub_apply,
        Pi.smul_apply, smul_eq_mul]
    · simp only [Fintype.sum_prod_type]
      rw [sum_comm]
      refine sum_congr rfl fun a _ => sum_congr rfl fun b _ => sum_congr rfl fun c _ => ?_
      rw [show left a * right b * out c = right b * (left a * out c) by ring,
        show left a * change b * out c = change b * (left a * out c) by ring]
  · refine Eq.trans ?_ ((sum_slope out change (fun pair : A × B => left pair.1 * right pair.2)
      (fun c pair => table pair.1 pair.2 c) (shrink_eq left right)
        (Complex.conj_ofReal _)).trans ?_)
    · simp only [unitGradient, pullAnswer, Fintype.sum_prod_type, map_mul, Pi.sub_apply,
        Pi.smul_apply, smul_eq_mul]
    · simp only [Fintype.sum_prod_type]
      refine (sum_comm.trans (sum_congr rfl fun a _ => sum_comm)).trans ?_
      refine sum_congr rfl fun a _ => sum_congr rfl fun b _ => sum_congr rfl fun c _ => ?_
      rw [mul_comm (out c), mul_comm (change c)]

/-- **The gradient of the form is the gradient on the data.** -/
lemma isSlope_vectorsOf (features : D → A → ℂ) (residual : D → B → C → ℂ)
    (unit : ProductUnit A B C) : IsSlope (formOf features) (tensorOf residual) (vectorsOf unit)
      (vectorsOf (dataGradient features residual unit)) := by
  obtain ⟨first, second, third⟩ :=
    pairing_unitGradient residual (readThrough features unit.1, unit.2)
  refine ⟨fun change => ?_, fun change => ?_, fun change => ?_⟩
  · rw [formOf_vectorsOf, ← tensorOf_sub]
    refine (inner_toLp _ change.ofLp).trans (Eq.trans ?_ (inner_tensorOf _ _).symm)
    refine congrArg Complex.re (Eq.trans ?_ (first (readThrough features change.ofLp)))
    exact (sum_conj_mul_readThrough features _ change.ofLp).symm
  · rw [formOf_vectorsOf, ← tensorOf_sub]
    exact (inner_toLp _ change.ofLp).trans
      ((congrArg Complex.re (second change.ofLp)).trans (inner_tensorOf _ _).symm)
  · rw [formOf_vectorsOf, ← tensorOf_sub]
    exact (inner_toLp _ change.ofLp).trans
      ((congrArg Complex.re (third change.ofLp)).trans (inner_tensorOf _ _).symm)

/-- **A run on the data is a run of descent on the form.** -/
lemma isDescent_dataDescend (features : D → A → ℂ) (residual : D → B → C → ℂ) (rate : ℝ)
    (start : ProductUnit A B C) : IsDescent (formOf features) (tensorOf residual) rate
      (fun step => vectorsOf ((dataDescend rate features residual)^[step] start))
      fun step => vectorsOf (dataGradient features residual
        ((dataDescend rate features residual)^[step] start)) where
  slopes step := isSlope_vectorsOf features residual _
  moves step := by
    rw [Function.iterate_succ_apply']
    rfl

end Transformer.TwoBases.SelfFound
