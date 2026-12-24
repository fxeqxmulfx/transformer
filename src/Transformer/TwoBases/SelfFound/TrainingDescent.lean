module

public import Transformer.TwoBases.SelfFound.TrainingContinuity

/-!
# Gradient descent as the rule for one unit

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `TrainingDefs`.

`descend rate` is one step of gradient descent on `squaredError`, half the squared error of one
unit against the table that it sees, with all three functions moved at once. The theorems
`squaredError_add_left`, `squaredError_add_right` and `squaredError_add_out` expand the error along
each function. The term of first order is the pairing with the function that `descend` subtracts,
so `descend` steps along the gradient in the real and imaginary parts of the weights.

`descentRules` is this descent with the rates `1 / (count + 1)`, as a family of rules for
`ae_layer_of_small_rates` of `TrainingRates`; `measurable_descentRules` is what that theorem asks of
the rules themselves.

**What is not proved here.** The theorem asks further that on every residual that is not zero almost
every start of one unit ends with a single wave for every small enough rate. For the table
of labels of a finite commutative group this is `almost_every_start_finds_character` of
`DynamicsAlmostEvery`. For a multiple of this table, for the quotients with the numerator `0`, and
for a residual that lacks some characters it is open here, and these are the tables that the units
of the two layers meet. So this file states no result on a layer trained by gradient descent. The
rule `alternation`, for which all of it is proved, is in `TrainingLayer`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix MeasureTheory Filter Topology
open scoped ComplexConjugate

section Error

variable {A B C : Type*} [Fintype A] [Fintype B] [Fintype C]

/-- Half the squared error of one unit against a table. -/
noncomputable def squaredError (table : A → B → C → ℂ) (unit : ProductUnit A B C) : ℝ :=
  1 / 2 * ∑ i, ∑ b, ∑ c, ‖unit.1 i * unit.2.1 b * unit.2.2 c - table i b c‖ ^ 2

/-- One step of gradient descent on the squared error, in all three functions at once. -/
noncomputable def descend (rate : ℝ) (table : A → B → C → ℂ) (unit : ProductUnit A B C) :
    ProductUnit A B C :=
  (unit.1 - (rate : ℂ) • (((size unit.2.1 ^ 2 * size unit.2.2 ^ 2 : ℝ) : ℂ) • unit.1 -
      pullLeft table unit.2.1 unit.2.2),
    unit.2.1 - (rate : ℂ) • (((size unit.1 ^ 2 * size unit.2.2 ^ 2 : ℝ) : ℂ) • unit.2.1 -
      pullRight table unit.1 unit.2.2),
    unit.2.2 - (rate : ℂ) • (((size unit.1 ^ 2 * size unit.2.1 ^ 2 : ℝ) : ℂ) • unit.2.2 -
      pullAnswer table unit.1 unit.2.1))

/-- The expansion of a squared error that is linear in one function. -/
private lemma sum_norm_sq_add {X Y : Type*} [Fintype X] [Fintype Y] (function change : X → ℂ)
    (factor : Y → ℂ) (target : X → Y → ℂ) :
    ∑ x, ∑ y, ‖(function x + change x) * factor y - target x y‖ ^ 2 =
      ∑ x, ∑ y, ‖function x * factor y - target x y‖ ^ 2 +
        2 * (∑ x, conj (change x) * ((∑ y, ‖factor y‖ ^ 2 : ℝ) * function x -
          ∑ y, target x y * conj (factor y))).re +
        (∑ y, ‖factor y‖ ^ 2) * ∑ x, ‖change x‖ ^ 2 := by
  have point (x : X) (y : Y) : ‖(function x + change x) * factor y - target x y‖ ^ 2 =
      ‖function x * factor y - target x y‖ ^ 2 + 2 * (conj (change x) *
        (conj (factor y) * (function x * factor y - target x y))).re +
          ‖factor y‖ ^ 2 * ‖change x‖ ^ 2 := by
    simp only [Complex.sq_norm, Complex.normSq_apply, Complex.add_re, Complex.add_im,
      Complex.sub_re, Complex.sub_im, Complex.mul_re, Complex.mul_im, Complex.conj_re,
      Complex.conj_im]
    ring
  have pairing (x : X) : ∑ y, conj (factor y) * (function x * factor y - target x y) =
      (∑ y, ‖factor y‖ ^ 2 : ℝ) * function x - ∑ y, target x y * conj (factor y) := by
    push_cast
    rw [sum_mul, ← sum_sub_distrib]
    refine sum_congr rfl fun y _ => ?_
    rw [← Complex.conj_mul']
    ring
  simp only [point, sum_add_distrib, ← mul_sum, ← Complex.re_sum, pairing, ← sum_mul]

variable (table : A → B → C → ℂ) (left : A → ℂ) (right : B → ℂ) (out : C → ℂ)

private lemma sum_pair (first : B → ℂ) (second : C → ℂ) :
    ∑ pair : B × C, ‖first pair.1 * second pair.2‖ ^ 2 = size first ^ 2 * size second ^ 2 := by
  rw [Fintype.sum_prod_type, size_sq, size_sq, sum_mul_sum]
  simp [mul_pow]

/-- The error along the function of the first input. -/
theorem squaredError_add_left (change : A → ℂ) :
    squaredError table (left + change, right, out) = squaredError table (left, right, out) +
      (∑ i, conj (change i) * (((size right ^ 2 * size out ^ 2 : ℝ) : ℂ) • left -
        pullLeft table right out) i).re +
      1 / 2 * (size right ^ 2 * size out ^ 2) * size change ^ 2 := by
  have h := sum_norm_sq_add left change (fun pair : B × C => right pair.1 * out pair.2)
    fun i pair => table i pair.1 pair.2
  rw [sum_pair, ← size_sq change] at h
  simp only [Fintype.sum_prod_type, map_mul] at h
  simp only [squaredError, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, pullLeft,
    mul_assoc] at h ⊢
  rw [h]
  ring

/-- The error along the function of the second input. -/
theorem squaredError_add_right (change : B → ℂ) :
    squaredError table (left, right + change, out) = squaredError table (left, right, out) +
      (∑ b, conj (change b) * (((size left ^ 2 * size out ^ 2 : ℝ) : ℂ) • right -
        pullRight table left out) b).re +
      1 / 2 * (size left ^ 2 * size out ^ 2) * size change ^ 2 := by
  have h := sum_norm_sq_add right change (fun pair : A × C => left pair.1 * out pair.2)
    fun b pair => table pair.1 b pair.2
  rw [sum_pair, ← size_sq change] at h
  simp only [Fintype.sum_prod_type, map_mul] at h
  have order (function : B → ℂ) : squaredError table (left, function, out) =
      1 / 2 * ∑ b, ∑ i, ∑ c, ‖function b * (left i * out c) - table i b c‖ ^ 2 := by
    have shift (i : A) (b : B) (c : C) : left i * function b * out c =
      function b * (left i * out c) := by ring
    simp only [squaredError, shift]
    rw [sum_comm]
  rw [order, order]
  simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, pullRight] at h ⊢
  rw [h]
  ring

/-- The error along the function of the answer. -/
theorem squaredError_add_out (change : C → ℂ) :
    squaredError table (left, right, out + change) = squaredError table (left, right, out) +
      (∑ c, conj (change c) * (((size left ^ 2 * size right ^ 2 : ℝ) : ℂ) • out -
        pullAnswer table left right) c).re +
      1 / 2 * (size left ^ 2 * size right ^ 2) * size change ^ 2 := by
  have h := sum_norm_sq_add out change (fun pair : A × B => left pair.1 * right pair.2)
    fun c pair => table pair.1 pair.2 c
  rw [sum_pair, ← size_sq change] at h
  simp only [Fintype.sum_prod_type, map_mul] at h
  have order (function : C → ℂ) : squaredError table (left, right, function) =
      1 / 2 * ∑ c, ∑ i, ∑ b, ‖function c * (left i * right b) - table i b c‖ ^ 2 := by
    have shift (i : A) (b : B) (c : C) : left i * right b * function c =
      function c * (left i * right b) := by ring
    simp only [squaredError, shift]
    exact congrArg _ ((sum_congr rfl fun i _ => sum_comm).trans sum_comm)
  rw [order, order]
  simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, pullAnswer] at h ⊢
  rw [h]
  ring

/-- Gradient descent on one unit with the rates `1 / (count + 1)`. -/
noncomputable def descentRules (count : ℕ) : Rule A B C :=
  fun table start round => (descend (1 / ((count : ℝ) + 1)) table)^[round] start

private lemma measurable_move {X Y : Type*} [MeasurableSpace X] [Fintype Y] {weight : ℝ}
    {function pull : X → Y → ℂ} {scale : X → ℝ} (functions : Measurable function)
    (scales : Measurable scale) (pulls : Measurable pull) :
    Measurable fun x => function x - (weight : ℂ) • ((scale x : ℂ) • function x - pull x) := by
  have inner : Measurable fun x => (scale x : ℂ) • function x - pull x :=
    ((Complex.measurable_ofReal.comp scales).smul functions).sub pulls
  exact functions.sub (inner.const_smul (weight : ℂ))

/-- A step of gradient descent is measurable in the table and the unit together. -/
lemma measurable_descend (rate : ℝ) :
    Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C =>
      descend rate input.1 input.2 := by
  have table : Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C => input.1 :=
    measurable_fst
  have left : Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C => input.2.1 :=
    measurable_snd.fst
  have right : Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C => input.2.2.1 :=
    measurable_snd.snd.fst
  have out : Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C => input.2.2.2 :=
    measurable_snd.snd.snd
  have lefts := (continuous_size.measurable.comp left).pow_const 2
  have rights := (continuous_size.measurable.comp right).pow_const 2
  have outs := (continuous_size.measurable.comp out).pow_const 2
  exact (measurable_move left (rights.mul outs) (table.pullLeft right out)).prodMk
    ((measurable_move right (lefts.mul outs) (table.pullRight left out)).prodMk
      (measurable_move out (lefts.mul rights) (table.pullAnswer left right)))

/-- What `ae_layer_of_small_rates` asks of the rules themselves. -/
theorem measurable_descentRules (count round : ℕ) :
    Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C =>
      descentRules count input.1 input.2 round :=
  measurable_iterate (measurable_descend _) round

end Error

end Transformer.TwoBases.SelfFound
