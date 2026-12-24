module

public import Transformer.TwoBases.SelfFound.TrainingTables

/-!
# The best scale of a unit

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `TrainingDefs`. A unit that has finished its rounds gets a scale before it is subtracted
from the residual (`scaled`).

* `scaled_leaves_least_squares`: no other scale leaves a smaller sum of squares of the residual.
  This holds for every unit and every table, and for a unit that writes nothing as well.
* `continuousAt_scaled`: the unit with its best scale is continuous in the features, the residual
  and the unit, wherever the unit writes something (`Writes`). `TrainingFinite` needs it.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate

section LeastSquares

variable {X : Type*} [Fintype X]

/-- The sum of squares that a multiple of a function leaves is that of the best multiple plus a
square that measures the distance of the two scales. -/
lemma sum_norm_sub_mul_sq (target function : X → ℂ) (scale : ℂ) :
    ∑ x, ‖target x - scale * function x‖ ^ 2 =
      ∑ x, ‖target x - (∑ y, conj (function y) * target y) /
          (∑ y, conj (function y) * function y) * function x‖ ^ 2 +
        ‖scale - (∑ y, conj (function y) * target y) / ∑ y, conj (function y) * function y‖ ^ 2 *
          ∑ x, ‖function x‖ ^ 2 := by
  set best := (∑ y, conj (function y) * target y) / ∑ y, conj (function y) * function y with hbest
  have total : ∑ y, conj (function y) * function y = ((∑ y, ‖function y‖ ^ 2 : ℝ) : ℂ) := by
    push_cast
    exact sum_congr rfl fun y _ => Complex.conj_mul' _
  have normal : ∑ x, conj (function x) * (target x - best * function x) = 0 := by
    simp only [mul_sub, sum_sub_distrib, mul_left_comm _ best, ← mul_sum]
    by_cases zero : ∑ y, ‖function y‖ ^ 2 = 0
    · have all (x : X) : function x = 0 := by
        simpa using (sum_eq_zero_iff_of_nonneg fun y _ => sq_nonneg ‖function y‖).mp zero x
          (mem_univ x)
      simp [all]
    · rw [hbest, div_mul_cancel₀, sub_self]
      rw [total]
      exact Complex.ofReal_ne_zero.mpr zero
  have point (x : X) : ‖target x - scale * function x‖ ^ 2 =
      ‖target x - best * function x‖ ^ 2 + ‖scale - best‖ ^ 2 * ‖function x‖ ^ 2 -
        2 * (conj (scale - best) * (conj (function x) * (target x - best * function x))).re := by
    simp only [Complex.sq_norm, Complex.normSq_apply, Complex.sub_re, Complex.sub_im,
      Complex.mul_re, Complex.mul_im, Complex.conj_re, Complex.conj_im]
    ring
  simp only [point, sum_sub_distrib, sum_add_distrib, ← mul_sum, ← Complex.re_sum, normal]
  simp

end LeastSquares

variable {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]

/-- **The best scale leaves the least squares of the residual.** The squares of what is left after
the unit with its best scale are at most those after the same unit with any other scale. -/
theorem scaled_leaves_least_squares (features : D → A → ℂ) (residual : D → B → C → ℂ)
    (unit : ProductUnit A B C) (scale : ℂ) :
    ∑ d, ∑ b, ∑ c,
        ‖residual d b c - contribution features (scaled features residual unit) d b c‖ ^ 2 ≤
      ∑ d, ∑ b, ∑ c,
        ‖residual d b c -
          contribution features (unit.1, unit.2.1, scale • unit.2.2) d b c‖ ^ 2 := by
  have linear (other : ℂ) (d : D) (b : B) (c : C) :
      contribution features (unit.1, unit.2.1, other • unit.2.2) d b c =
        other * contribution features unit d b c := by
    simp only [contribution, Pi.smul_apply, smul_eq_mul]
    ring
  have h := sum_norm_sub_mul_sq (fun place : D × B × C => residual place.1 place.2.1 place.2.2)
    (fun place => contribution features unit place.1 place.2.1 place.2.2) scale
  simp only [Fintype.sum_prod_type] at h
  simp only [scaled, linear]
  rw [h]
  exact le_add_of_nonneg_right (by positivity)

/-- The unit adds something to the scores. -/
def Writes (features : D → A → ℂ) (unit : ProductUnit A B C) : Prop :=
  ∑ d, ∑ b, ∑ c, conj (contribution features unit d b c) * contribution features unit d b c ≠ 0

/-- The unit with its best scale is continuous in the features, the residual and the unit. -/
lemma continuousAt_scaled {features : D → A → ℂ} {residual : D → B → C → ℂ}
    {unit : ProductUnit A B C} (writes : Writes features unit) :
    ContinuousAt (fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      scaled input.1 input.2.1 input.2.2) (features, residual, unit) := by
  have top : Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      ∑ d, ∑ b, ∑ c, conj (contribution input.1 input.2.2 d b c) * input.2.1 d b c := by
    unfold contribution
    fun_prop
  have bottom : Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      ∑ d, ∑ b, ∑ c, conj (contribution input.1 input.2.2 d b c) *
        contribution input.1 input.2.2 d b c := by
    unfold contribution
    fun_prop
  have scale : ContinuousAt (fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      bestScale input.1 input.2.1 input.2.2) (features, residual, unit) :=
    top.continuousAt.div bottom.continuousAt writes
  have first : Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      input.2.2.1 := by fun_prop
  have second : Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      input.2.2.2.1 := by fun_prop
  have third : Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      input.2.2.2.2 := by fun_prop
  exact first.continuousAt.prodMk (second.continuousAt.prodMk (scale.smul third.continuousAt))

omit [Fintype B] [Fintype C] [Fintype D] in
lemma continuous_contribution : Continuous fun input : (D → A → ℂ) × ProductUnit A B C =>
    contribution input.1 input.2 := by
  unfold contribution
  fun_prop

/-- In the diagonal table a unit that answers at one place writes something. -/
lemma writes_diagonal {J : Type*} [Fintype J] [DecidableEq J] (place : J) :
    Writes (fun d i : J => diagonalWave i d) (diagonalUnit place) := by
  simp [Writes, contribution, diagonalUnit, diagonalWave, Pi.single_apply]

example := continuousAt_scaled (residual := 0) (writes_diagonal (0 : Fin 2))

end Transformer.TwoBases.SelfFound
