module

public import Transformer.TwoBases.SelfFound.DynamicsCritical
public import Transformer.TwoBases.SelfFound.DynamicsCurvature

/-!
# Scaling the places of a critical unit

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

`scaleModes factor weights` multiplies the three functions at every `place` by the real number
`factor place`. Moving a critical unit in this direction changes its loss by a polynomial of degree
six in time with no linear term. Its square term is `scaleCurvature`. So a critical unit with
`scaleCurvature < 0` for some `factor` is a strict saddle (`isStrictSaddle_of_scaleCurvature`).
`DynamicsSpread` uses two factors: `1` at one place and `-1` at another, and `1` at every place.

`not_isStrictSaddle_zero`: the empty unit is no strict saddle. Without decay its Hessian vanishes.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset InnerProductSpace
open Transformer.Landscape.SaddleAvoidance

variable {mode : Type*} [Fintype mode]

/-- Scaling every `place` of the three functions by its own real factor. -/
noncomputable def scaleModes (factor : mode → ℝ) (weights : RoleWeights mode) :
    RoleWeights mode :=
  WithLp.toLp 2 fun place => (factor place.2 : ℂ) * weights place

/-- The square term of the loss along a scaling of the places, at a critical point. -/
noncomputable def scaleCurvature (gain : ℝ) (factor : mode → ℝ) (weights : RoleWeights mode) :
    ℝ :=
  2 * ((∑ place, factor place * ‖weights (0, place)‖ ^ 2) *
      (∑ place, factor place * ‖weights (1, place)‖ ^ 2) * roleSquare weights 2 +
    (∑ place, factor place * ‖weights (0, place)‖ ^ 2) *
      (∑ place, factor place * ‖weights (2, place)‖ ^ 2) * roleSquare weights 1 +
    (∑ place, factor place * ‖weights (1, place)‖ ^ 2) *
      (∑ place, factor place * ‖weights (2, place)‖ ^ 2) * roleSquare weights 0) -
    3 / 2 * (gain * ∑ place, factor place ^ 2 * (modeProduct weights place).re)

/-- The squared size of a role along a scaling of the places. -/
lemma roleSquare_scale (factor : mode → ℝ) (weights : RoleWeights mode) (role : Fin 3)
    (time : ℝ) :
    roleSquare (weights + time • scaleModes factor weights) role =
      roleSquare weights role + 2 * time * (∑ place, factor place * ‖weights (role, place)‖ ^ 2) +
        time ^ 2 * ∑ place, factor place ^ 2 * ‖weights (role, place)‖ ^ 2 := by
  simp only [roleSquare, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun place _ => ?_
  have h : (weights + time • scaleModes factor weights) (role, place) =
      ((1 + time * factor place : ℝ) : ℂ) * weights (role, place) := by
    simp [scaleModes]
    ring
  rw [h, norm_mul, mul_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs]
  ring

/-- The gain along a scaling of the places. -/
lemma modeProduct_scale (factor : mode → ℝ) (weights : RoleWeights mode) (time : ℝ) :
    (∑ place, (weights + time • scaleModes factor weights) (0, place) *
      (weights + time • scaleModes factor weights) (1, place) *
      (weights + time • scaleModes factor weights) (2, place)).re =
      (∑ place, modeProduct weights place).re +
        3 * time * (∑ place, factor place * (modeProduct weights place).re) +
        3 * time ^ 2 * (∑ place, factor place ^ 2 * (modeProduct weights place).re) +
        time ^ 3 * ∑ place, factor place ^ 3 * (modeProduct weights place).re := by
  simp only [Complex.re_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun place _ => ?_
  have h : ∀ role, (weights + time • scaleModes factor weights) (role, place) =
      ((1 + time * factor place : ℝ) : ℂ) * weights (role, place) := fun role => by
    simp [scaleModes]
    ring
  have hprod : (weights + time • scaleModes factor weights) (0, place) *
      (weights + time • scaleModes factor weights) (1, place) *
      (weights + time • scaleModes factor weights) (2, place) =
      (((1 + time * factor place) ^ 3 : ℝ) : ℂ) * modeProduct weights place := by
    rw [h, h, h, modeProduct]
    push_cast
    ring
  rw [hprod, Complex.re_ofReal_mul]
  ring

/-- **A critical point that curves down along a scaling of its places is a strict saddle.** -/
theorem isStrictSaddle_of_scaleCurvature [DecidableEq mode] {gain decay : ℝ}
    {weights : RoleWeights mode}
    (gain_pos : 0 < gain) (critical : gradient (modeLoss gain decay) weights = 0)
    (factor : mode → ℝ) (negative : scaleCurvature gain factor weights < 0) :
    IsStrictSaddle (modeLoss gain decay) weights := by
  have hrate : ∀ role, ∀ power : ℕ, roleRate decay weights role *
      (∑ place, factor place ^ power * ‖weights (role, place)‖ ^ 2) =
      gain * ∑ place, factor place ^ power * (modeProduct weights place).re := fun role power => by
    simp only [Finset.mul_sum]
    refine Finset.sum_congr rfl fun place _ => ?_
    linear_combination factor place ^ power * (critical_product gain_pos critical role place).2
  have h0 := hrate 0
  have h1 := hrate 1
  have h2 := hrate 2
  have h01 : (0 : Fin 3) + 1 = 1 := rfl
  have h02 : (0 : Fin 3) + 2 = 2 := rfl
  have h12 : (1 : Fin 3) + 1 = 2 := rfl
  have h13 : (1 : Fin 3) + 2 = 0 := rfl
  have h21 : (2 : Fin 3) + 1 = 0 := rfl
  have h22 : (2 : Fin 3) + 2 = 1 := rfl
  simp only [roleRate, h01, h02, h12, h13, h21, h22] at h0 h1 h2
  have hline := fun time => roleSquare_scale factor weights 0 time
  have hline1 := fun time => roleSquare_scale factor weights 1 time
  have hline2 := fun time => roleSquare_scale factor weights 2 time
  unfold scaleCurvature at negative
  have h0first := h0 1
  have h1first := h1 1
  have h2first := h2 1
  simp only [pow_one] at h0first h1first h2first
  set tilt0 := ∑ place, factor place * ‖weights (0, place)‖ ^ 2
  set tilt1 := ∑ place, factor place * ‖weights (1, place)‖ ^ 2
  set tilt2 := ∑ place, factor place * ‖weights (2, place)‖ ^ 2
  have h0second := h0 2
  have h1second := h1 2
  have h2second := h2 2
  set spread0 := ∑ place, factor place ^ 2 * ‖weights (0, place)‖ ^ 2
  set spread1 := ∑ place, factor place ^ 2 * ‖weights (1, place)‖ ^ 2
  set spread2 := ∑ place, factor place ^ 2 * ‖weights (2, place)‖ ^ 2
  set size0 := roleSquare weights 0
  set size1 := roleSquare weights 1
  set size2 := roleSquare weights 2
  refine isStrictSaddle_of_line (analyticOnNhd_modeLoss gain decay).contDiff critical
    (direction := scaleModes factor weights) negative
    (third := 4 * (tilt0 * tilt1 * tilt2) + tilt0 * (spread1 * size2 + spread2 * size1) +
      tilt1 * (spread0 * size2 + spread2 * size0) + tilt2 * (spread0 * size1 + spread1 * size0) -
      gain * ∑ place, factor place ^ 3 * (modeProduct weights place).re)
    (fourth := 2 * (tilt0 * tilt1 * spread2 + tilt0 * tilt2 * spread1 + tilt1 * tilt2 * spread0) +
      1 / 2 * (spread0 * spread1 * size2 + spread0 * spread2 * size1 + spread1 * spread2 * size0))
    (fifth := tilt0 * spread1 * spread2 + tilt1 * spread0 * spread2 + tilt2 * spread0 * spread1)
    (sixth := 1 / 2 * (spread0 * spread1 * spread2)) fun time => ?_
  rw [modeLoss, modeProduct_scale, hline, hline1, hline2, modeLoss]
  simp only [← modeProduct.eq_1]
  linear_combination time * (h0first + h1first + h2first) +
    time ^ 2 / 2 * (h0second + h1second + h2second)

/-- The even pair curves down when one place grows and the other shrinks. -/
example : IsStrictSaddle (modeLoss 4 0) (WithLp.toLp 2 fun _ => 1 : RoleWeights (Fin 2)) :=
  isStrictSaddle_of_scaleCurvature (by norm_num) critical_even_pair ![1, -1] (by
    simp [scaleCurvature, modeProduct])

/-- **The empty unit is no strict saddle**: the Hessian there is `decay` times the identity, so
without decay it is zero. -/
theorem not_isStrictSaddle_zero [DecidableEq mode] (gain : ℝ) {decay : ℝ}
    (decay_nonneg : 0 ≤ decay) :
    ¬ IsStrictSaddle (modeLoss gain decay) (0 : RoleWeights mode) := fun saddle => by
  obtain ⟨direction, negative⟩ := saddle.exists_inner_neg
  have hsize : ∀ (time : ℝ) (role : Fin 3), roleSquare (0 + time • direction) role =
      time ^ 2 * roleSquare direction role := fun time role => by
    simp [roleSquare, Finset.mul_sum, mul_pow]
  rw [inner_fderiv_gradient_of_line (analyticOnNhd_modeLoss gain decay).contDiff
    (second := decay / 2 * ‖direction‖ ^ 2)
    (third := -(gain * (∑ place, modeProduct direction place).re)) (fourth := 0) (fifth := 0)
    (sixth := 1 / 2 * (roleSquare direction 0 * roleSquare direction 1 * roleSquare direction 2))
    fun time => ?_] at negative
  · nlinarith [mul_nonneg decay_nonneg (sq_nonneg ‖direction‖)]
  · have hproduct : (∑ place, (0 + time • direction) (0, place) *
        (0 + time • direction) (1, place) * (0 + time • direction) (2, place)).re =
        time ^ 3 * (∑ place, modeProduct direction place).re := by
      rw [← Complex.re_ofReal_mul, Finset.mul_sum]
      congr 1
      refine Finset.sum_congr rfl fun place _ => ?_
      simp [modeProduct]
      ring
    rw [modeLoss, hproduct, hsize, hsize, hsize, norm_sq_eq_roleSquare]
    simp [modeLoss, roleSquare]
    ring

example := not_isStrictSaddle_zero (mode := Fin 2) 1 le_rfl

end Transformer.TwoBases.SelfFound
