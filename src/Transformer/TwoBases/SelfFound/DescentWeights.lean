module

public import Transformer.TwoBases.SelfFound.DynamicsTrapped
public import Transformer.TwoBases.SelfFound.TrainingBest
public import Transformer.TwoBases.SelfFound.TrainingDescent

/-!
# The rule `descend` is a step of gradient descent against a table

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `descend` of `TrainingDescent`. Here the table is any table of numbers. It may lack characters
or have a numerator `0`, as the tables do that the units of the two layers meet.

* `UnitWeights` holds the three functions of a unit as one vector, and `unitOf` reads them.
* `tableLoss` is half the squared error of one unit against the table, on this space.
* `unitOf_gradient`: its gradient has the three functions `size² · size² · function - pull`.
* `iterate_descend`: a run of `descend` is a run of `gradientStep` on `tableLoss`, so what
  `Transformer.Landscape.SaddleAvoidance` proves about gradient descent applies.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix InnerProductSpace
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

variable {A B C : Type*} [Fintype A] [Fintype B] [Fintype C]

/-- The weights of a product unit as one vector. -/
abbrev UnitWeights (A B C : Type*) := EuclideanSpace ℂ (A ⊕ B ⊕ C)

/-- The three functions of a unit, read from its weights. -/
noncomputable def unitOf : UnitWeights A B C ≃L[ℝ] ProductUnit A B C :=
  LinearEquiv.toContinuousLinearEquiv
    { toFun := fun weights => (fun a => weights (.inl a), fun b => weights (.inr (.inl b)),
        fun c => weights (.inr (.inr c)))
      invFun := fun unit => WithLp.toLp 2 (Sum.elim unit.1 (Sum.elim unit.2.1 unit.2.2))
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl
      left_inv := fun weights => by
        ext place
        rcases place with a | b | c <;> rfl
      right_inv := fun _ => rfl }

/-- The squared size of all weights is the sum over the three functions. -/
lemma norm_sq_unitOf (weights : UnitWeights A B C) : ‖weights‖ ^ 2 =
    size (unitOf weights).1 ^ 2 + size (unitOf weights).2.1 ^ 2 +
      size (unitOf weights).2.2 ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq, Fintype.sum_sum_type, Fintype.sum_sum_type, size_sq, size_sq,
    size_sq, add_assoc]
  rfl

/-- The real inner product of two units. -/
lemma inner_unitOf (first second : UnitWeights A B C) : inner ℝ first second =
    (∑ a, conj ((unitOf first).1 a) * (unitOf second).1 a).re +
      (∑ b, conj ((unitOf first).2.1 b) * (unitOf second).2.1 b).re +
        (∑ c, conj ((unitOf first).2.2 c) * (unitOf second).2.2 c).re := by
  have h : inner ℝ first second = ∑ place, (conj (first place) * second place).re := by
    simp [PiLp.inner_apply, mul_comm]
  rw [h, Fintype.sum_sum_type, Fintype.sum_sum_type, Complex.re_sum, Complex.re_sum,
    Complex.re_sum, add_assoc]
  rfl

/-- Half the squared error of one unit against a table, as a function of its weights. -/
noncomputable def tableLoss (table : A → B → C → ℂ) (weights : UnitWeights A B C) : ℝ :=
  squaredError table (unitOf weights)

/-- The loss is a polynomial in the real and imaginary parts of the weights. -/
theorem analyticOnNhd_tableLoss (table : A → B → C → ℂ) :
    AnalyticOnNhd ℝ (tableLoss table) Set.univ := by
  have place (index : A ⊕ B ⊕ C) : AnalyticOnNhd ℝ
      (fun weights : UnitWeights A B C => weights index) Set.univ :=
    (PiLp.proj 2 (fun _ => ℂ) index : UnitWeights A B C →L[ℝ] ℂ).analyticOnNhd _
  unfold tableLoss squaredError
  refine analyticOnNhd_const.mul (Finset.analyticOnNhd_fun_sum _ fun a _ =>
    Finset.analyticOnNhd_fun_sum _ fun b _ => Finset.analyticOnNhd_fun_sum _ fun c _ => ?_)
  have value : AnalyticOnNhd ℝ (fun weights : UnitWeights A B C =>
      weights (.inl a) * weights (.inr (.inl b)) * weights (.inr (.inr c)) - table a b c)
      Set.univ :=
    (((place _).mul (place _)).mul (place _)).sub analyticOnNhd_const
  have real := (Complex.reCLM.analyticOnNhd Set.univ).comp value (Set.mapsTo_univ _ _)
  have imaginary := (Complex.imCLM.analyticOnNhd Set.univ).comp value (Set.mapsTo_univ _ _)
  refine ((real.mul real).add (imaginary.mul imaginary)).congr isOpen_univ fun weights _ => ?_
  rw [Complex.sq_norm, Complex.normSq_apply]
  rfl

/-- The three functions of the gradient: each function of the unit shrinks at the rate of the
squared sizes of the other two and is pulled to what the table holds for them. -/
noncomputable def unitGradient (table : A → B → C → ℂ) (unit : ProductUnit A B C) :
    ProductUnit A B C :=
  (((size unit.2.1 ^ 2 * size unit.2.2 ^ 2 : ℝ) : ℂ) • unit.1 -
      pullLeft table unit.2.1 unit.2.2,
    ((size unit.1 ^ 2 * size unit.2.2 ^ 2 : ℝ) : ℂ) • unit.2.1 -
      pullRight table unit.1 unit.2.2,
    ((size unit.1 ^ 2 * size unit.2.1 ^ 2 : ℝ) : ℂ) • unit.2.2 -
      pullAnswer table unit.1 unit.2.1)

lemma descend_eq (rate : ℝ) (table : A → B → C → ℂ) (unit : ProductUnit A B C) :
    descend rate table unit = unit - rate • unitGradient table unit := rfl

private lemma fderiv_of_line {space : Type*} [NormedAddCommGroup space] [NormedSpace ℝ space]
    {loss : space → ℝ} {point direction : space} (smooth : DifferentiableAt ℝ loss point)
    {first second : ℝ} (line : ∀ time : ℝ, loss (point + time • direction) =
      loss point + time * first + time ^ 2 * second) : fderiv ℝ loss point direction = first := by
  have moves : HasDerivAt (fun time : ℝ => point + time • direction) direction 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add point
  have h := smooth.hasFDerivAt.comp_hasDerivAt_of_eq 0 moves (by simp)
  have parabola := (((hasDerivAt_id (0 : ℝ)).mul_const first).const_add (loss point)).add
    (((hasDerivAt_id (0 : ℝ)).pow 2).mul_const second)
  simpa using h.unique (parabola.congr_of_eventuallyEq (Filter.Eventually.of_forall line))

private lemma re_pairing_smul (time : ℝ) (change function : A → ℂ) :
    (∑ a, conj ((time • change) a) * function a).re =
      time * (∑ a, conj (change a) * function a).re := by
  rw [← Complex.re_ofReal_mul, mul_sum]
  refine congrArg _ (sum_congr rfl fun a _ => ?_)
  simp only [Pi.smul_apply, Complex.real_smul, map_mul, Complex.conj_ofReal]
  ring

lemma size_sq_time_smul (time : ℝ) (change : A → ℂ) :
    size (time • change) ^ 2 = time ^ 2 * size change ^ 2 := by
  have h : time • change = (time : ℂ) • change := by
    funext a
    simp
  rw [h, size_smul, mul_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs]

/-- **The gradient of the loss**, function by function. -/
theorem unitOf_gradient (table : A → B → C → ℂ) (weights : UnitWeights A B C) :
    unitOf (gradient (tableLoss table) weights) = unitGradient table (unitOf weights) := by
  have smooth : DifferentiableAt ℝ (tableLoss table) weights :=
    ((analyticOnNhd_tableLoss table).contDiff (n := 1)).differentiable one_ne_zero weights
  rw [← (unitOf (A := A) (B := B) (C := C)).apply_symm_apply (unitGradient table (unitOf weights))]
  refine congrArg _ (HasGradientAt.gradient ?_)
  rw [hasGradientAt_iff_hasFDerivAt]
  refine smooth.hasFDerivAt.congr_fderiv (ContinuousLinearMap.ext fun direction => ?_)
  rw [toDual_apply_apply, real_inner_comm, inner_unitOf, ContinuousLinearEquiv.apply_symm_apply]
  have split : direction = unitOf.symm ((unitOf direction).1, 0, 0) +
      unitOf.symm (0, (unitOf direction).2.1, 0) + unitOf.symm (0, 0, (unitOf direction).2.2) := by
    refine (unitOf (A := A) (B := B) (C := C)).injective ?_
    simp only [map_add, ContinuousLinearEquiv.apply_symm_apply]
    ext <;> simp
  conv_lhs => rw [split]
  rw [map_add, map_add]
  refine congrArg₂ _ (congrArg₂ _ (fderiv_of_line smooth (second := 1 / 2 *
    (size (unitOf weights).2.1 ^ 2 * size (unitOf weights).2.2 ^ 2) *
      size (unitOf direction).1 ^ 2) fun time => ?_)
    (fderiv_of_line smooth (second := 1 / 2 *
    (size (unitOf weights).1 ^ 2 * size (unitOf weights).2.2 ^ 2) *
      size (unitOf direction).2.1 ^ 2) fun time => ?_))
    (fderiv_of_line smooth (second := 1 / 2 *
    (size (unitOf weights).1 ^ 2 * size (unitOf weights).2.1 ^ 2) *
      size (unitOf direction).2.2 ^ 2) fun time => ?_)
  · have h := squaredError_add_left table (unitOf weights).1 (unitOf weights).2.1
      (unitOf weights).2.2 (time • (unitOf direction).1)
    rw [re_pairing_smul, size_sq_time_smul] at h
    simp only [tableLoss, map_add, map_smul, ContinuousLinearEquiv.apply_symm_apply]
    refine Eq.trans (congrArg _ ?_) (h.trans ?_)
    · ext <;> simp
    · simp only [unitGradient]
      ring
  · have h := squaredError_add_right table (unitOf weights).1 (unitOf weights).2.1
      (unitOf weights).2.2 (time • (unitOf direction).2.1)
    rw [re_pairing_smul, size_sq_time_smul] at h
    simp only [tableLoss, map_add, map_smul, ContinuousLinearEquiv.apply_symm_apply]
    refine Eq.trans (congrArg _ ?_) (h.trans ?_)
    · ext <;> simp
    · simp only [unitGradient]
      ring
  · have h := squaredError_add_out table (unitOf weights).1 (unitOf weights).2.1
      (unitOf weights).2.2 (time • (unitOf direction).2.2)
    rw [re_pairing_smul, size_sq_time_smul] at h
    simp only [tableLoss, map_add, map_smul, ContinuousLinearEquiv.apply_symm_apply]
    refine Eq.trans (congrArg _ ?_) (h.trans ?_)
    · ext <;> simp
    · simp only [unitGradient]
      ring

/-- A step of `descend` is a step of gradient descent. -/
lemma unitOf_gradientStep (table : A → B → C → ℂ) (rate : ℝ) (weights : UnitWeights A B C) :
    unitOf (gradientStep (tableLoss table) rate weights) = descend rate table (unitOf weights) := by
  rw [gradientStep, map_sub, map_smul, unitOf_gradient, descend_eq]

/-- **A run of `descend` is a run of gradient descent.** -/
theorem iterate_descend (table : A → B → C → ℂ) (rate : ℝ) (round : ℕ)
    (weights : UnitWeights A B C) : unitOf ((gradientStep (tableLoss table) rate)^[round] weights) =
      (descend rate table)^[round] (unitOf weights) :=
  Function.Semiconj.iterate_right (f := unitOf) (unitOf_gradientStep table rate) round weights

end Transformer.TwoBases.SelfFound
