module

public import Transformer.TwoBases.SelfFound.DescentRest
public import Transformer.TwoBases.SelfFound.DescentSizes
public import Transformer.TwoBases.SelfFound.SpeedRoom

/-!
# The training of a unit on the data as descent on a product of three vectors

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, for `dataDescend` of `DescentData`. This file puts that training into the words of
`SpeedForm`: the three functions of a unit are three vectors (`vectorsOf`), what the unit adds to
the scores is a form in them (`formOf`), and the residual is the target (`tensorOf`).

`tripleError_vectorsOf`: the error is `dataError`. That the gradient is `dataGradient` is in
`SpeedGradient`. The features are any features. They need not be orthogonal.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate RealInnerProductSpace

variable {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]

/-- The three functions of a unit as three vectors. -/
noncomputable def vectorsOf (unit : ProductUnit A B C) :
    EuclideanSpace ℂ A × EuclideanSpace ℂ B × EuclideanSpace ℂ C :=
  (WithLp.toLp 2 unit.1, WithLp.toLp 2 unit.2.1, WithLp.toLp 2 unit.2.2)

/-- A table of numbers as one vector. -/
noncomputable def tensorOf (table : D → B → C → ℂ) : EuclideanSpace ℂ (D × B × C) :=
  WithLp.toLp 2 fun place => table place.1 place.2.1 place.2.2

/-- What a unit adds to the scores, as a form in its three functions. -/
noncomputable def formOf (features : D → A → ℂ) (first : EuclideanSpace ℂ A)
    (second : EuclideanSpace ℂ B) (third : EuclideanSpace ℂ C) : EuclideanSpace ℂ (D × B × C) :=
  tensorOf (contribution features (first.ofLp, second.ofLp, third.ofLp))

lemma norm_toLp (function : A → ℂ) : ‖WithLp.toLp 2 function‖ = size function := by
  rw [EuclideanSpace.norm_eq, size]

lemma inner_toLp (first second : A → ℂ) : ⟪WithLp.toLp 2 first, WithLp.toLp 2 second⟫ =
    (∑ x, conj (first x) * second x).re := by
  simp [PiLp.inner_apply, mul_comm]

lemma norm_tensorOf_sq (table : D → B → C → ℂ) :
    ‖tensorOf table‖ ^ 2 = ∑ d, ∑ b, ∑ c, ‖table d b c‖ ^ 2 := by
  rw [tensorOf, EuclideanSpace.norm_sq_eq]
  simp only [Fintype.sum_prod_type]

lemma inner_tensorOf (first second : D → B → C → ℂ) : ⟪tensorOf first, tensorOf second⟫ =
    (∑ d, ∑ b, ∑ c, conj (first d b c) * second d b c).re := by
  rw [tensorOf, tensorOf, inner_toLp]
  simp only [Fintype.sum_prod_type]

omit [Fintype B] [Fintype C] [Fintype D] in
lemma tensorOf_sub (first second : D → B → C → ℂ) :
    tensorOf (first - second) = tensorOf first - tensorOf second := rfl

omit [Fintype B] [Fintype C] [Fintype D] in
lemma tensorOf_add (first second : D → B → C → ℂ) :
    tensorOf (first + second) = tensorOf first + tensorOf second := rfl

omit [Fintype B] [Fintype C] [Fintype D] in
lemma formOf_vectorsOf (features : D → A → ℂ) (unit : ProductUnit A B C) :
    formOf features (vectorsOf unit).1 (vectorsOf unit).2.1 (vectorsOf unit).2.2 =
      tensorOf (contribution features unit) := rfl

lemma lengths_vectorsOf (unit : ProductUnit A B C) : lengths (vectorsOf unit) = roleSize unit := by
  simp only [lengths, vectorsOf, norm_toLp, roleSize]

lemma volumeOf_vectorsOf (unit : ProductUnit A B C) :
    volumeOf (vectorsOf unit) = size unit.1 * size unit.2.1 * size unit.2.2 := by
  simp only [volumeOf, vectorsOf, norm_toLp]

/-- The error of the form is the error on the data. -/
lemma tripleError_vectorsOf (features : D → A → ℂ) (residual : D → B → C → ℂ)
    (unit : ProductUnit A B C) : tripleError (formOf features) (tensorOf residual)
      (vectorsOf unit) = dataError features residual unit := by
  rw [tripleError, formOf_vectorsOf, ← tensorOf_sub, norm_tensorOf_sq, dataError]
  simp only [Pi.sub_apply, norm_sub_rev]

/-- The size of what a unit adds to the scores. -/
lemma norm_formOf (features : D → A → ℂ) (first : EuclideanSpace ℂ A) (second : EuclideanSpace ℂ B)
    (third : EuclideanSpace ℂ C) : ‖formOf features first second third‖ =
      size (readThrough features first.ofLp) * ‖second‖ * ‖third‖ := by
  refine (sq_eq_sq₀ (norm_nonneg _) (mul_nonneg (mul_nonneg (size_nonneg _) (norm_nonneg _))
    (norm_nonneg _))).mp ?_
  rw [formOf, norm_tensorOf_sq, mul_pow, mul_pow, size_sq, EuclideanSpace.norm_sq_eq,
    EuclideanSpace.norm_sq_eq, sum_mul_sum, sum_mul]
  refine sum_congr rfl fun d _ => ?_
  rw [sum_mul_sum]
  refine sum_congr rfl fun b _ => sum_congr rfl fun c _ => ?_
  rw [contribution_eq, norm_mul, norm_mul, mul_pow, mul_pow]

/-- What a unit adds to the scores is additive in each function. -/
lemma isTriple_formOf {features : D → A → ℂ} {bound : ℝ} (bound_nonneg : 0 ≤ bound)
    (reads : ∀ left, size (readThrough features left) ≤ bound * size left) :
    IsTriple (formOf features (B := B) (C := C)) bound where
  bound_nonneg := bound_nonneg
  add_first first change second third := by
    refine Eq.trans (congrArg tensorOf ?_) (tensorOf_add _ _)
    funext d b c
    simp only [contribution, WithLp.ofLp_add, Pi.add_apply, add_mul, sum_add_distrib]
  add_second first second change third := by
    refine Eq.trans (congrArg tensorOf ?_) (tensorOf_add _ _)
    funext d b c
    simp only [contribution, WithLp.ofLp_add, Pi.add_apply]
    ring
  add_third first second third change := by
    refine Eq.trans (congrArg tensorOf ?_) (tensorOf_add _ _)
    funext d b c
    simp only [contribution, WithLp.ofLp_add, Pi.add_apply]
    ring
  norm_le first second third := by
    rw [norm_formOf, ← mul_assoc, ← mul_assoc]
    have h := reads first.ofLp
    rw [← norm_toLp first.ofLp] at h
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h (norm_nonneg _)) (norm_nonneg _)

end Transformer.TwoBases.SelfFound
