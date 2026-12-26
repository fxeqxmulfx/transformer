module

public import Transformer.TwoBases.SelfFound.JointFamily
public import Transformer.TwoBases.SelfFound.JointSmooth

/-!
# The loss when one scale is turned and stretched

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `hasDerivAt_line_of_critical`: where the gradient of the loss is zero, it is flat along every
  line.
* `jointLoss_first_line`, `jointLoss_second_line`: the loss of a network with one wave and a table
  along the line that multiplies one of its six scales by `1 + time * turn`.
* `slope_of_scale`: the equation that this gives for the scale.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l] {living : Finset (ZMod 97)ˣ}
  {wave : AddChar (ZMod 97) ℂ} {place : living ↪ k} {unit : l}

/-- At a critical point the loss does not change along any line. -/
lemma hasDerivAt_line_of_critical {decay : ℝ} {point : AllWeights k l}
    (critical : gradient (jointLoss decay) point = 0) (direction : AllWeights k l) :
    HasDerivAt (fun time : ℝ => jointLoss decay (point + time • direction)) 0 0 := by
  have smooth : DifferentiableAt ℝ (jointLoss decay) point :=
    (analyticOnNhd_jointLoss decay _ (Set.mem_univ _)).differentiableAt
  have line : HasDerivAt (fun time : ℝ => point + time • direction) direction 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add point
  have flat : fderiv ℝ (jointLoss decay) point = 0 := by
    rwa [gradient, map_eq_zero_iff _ (LinearIsometryEquiv.injective _)] at critical
  have h := smooth.hasFDerivAt
  rw [flat] at h
  exact HasFDerivAt.comp_hasDerivAt_of_eq (0 : ℝ) h line (by simp)

/-- The slope of a square, a linear term and a square along a complex line through one scale. -/
lemma slope_of_scale {strength scale turn : ℂ} {count own rest cost gain decay : ℝ}
    (flat : HasDerivAt (fun time : ℝ => rest +
      count * (1 / 2 * ‖(1 + time * turn) * strength‖ ^ 2 -
        gain * ((1 + time * turn) * strength).re) +
      decay / 2 * (cost + own * ‖(1 + time * turn) * scale‖ ^ 2)) 0 0) :
    count * (turn.re * ‖strength‖ ^ 2 - gain * (turn * strength).re) +
      decay * own * (turn.re * ‖scale‖ ^ 2) = 0 := by
  have square (z : ℂ) (time : ℝ) : ‖(1 + time * turn) * z‖ ^ 2 =
      (1 + 2 * turn.re * time + ‖turn‖ ^ 2 * time ^ 2) * ‖z‖ ^ 2 := by
    rw [norm_mul, mul_pow]
    congr 1
    rw [Complex.sq_norm, Complex.sq_norm, Complex.normSq_apply, Complex.normSq_apply]
    simp only [Complex.add_re, Complex.add_im, Complex.one_re, Complex.one_im,
      Complex.re_ofReal_mul, Complex.im_ofReal_mul]
    ring
  have real (time : ℝ) : ((1 + time * turn) * strength).re =
      strength.re + time * (turn * strength).re := by
    rw [add_mul, one_mul, Complex.add_re, mul_assoc, Complex.re_ofReal_mul]
  simp only [square, real] at flat
  have quadratic (scale : ℝ) : HasDerivAt (fun time : ℝ =>
      (1 + 2 * turn.re * time + ‖turn‖ ^ 2 * time ^ 2) * scale) (2 * turn.re * scale) 0 := by
    have h := (((hasDerivAt_id (0 : ℝ)).const_mul (2 * turn.re)).const_add 1).add
      (((hasDerivAt_id (0 : ℝ)).pow 2).const_mul (‖turn‖ ^ 2))
    refine (h.mul_const scale).congr_deriv ?_ |>.congr_of_eventuallyEq
      (Eventually.of_forall fun time => ?_)
    · simp
    · simp
  have linear : HasDerivAt (fun time : ℝ => strength.re + time * (turn * strength).re)
      (turn * strength).re 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (turn * strength).re).const_add strength.re
  have slope := ((((quadratic (‖strength‖ ^ 2)).const_mul (1 / 2)).sub
    (linear.const_mul gain)).const_mul count |>.const_add rest).add
      ((((quadratic (‖scale‖ ^ 2)).const_mul own).const_add cost).const_mul (decay / 2))
  have := slope.unique flat
  linarith

/-- The loss of the network when one scale of the first layer is turned and stretched. -/
lemma jointLoss_first_line (decay : ℝ) (first second : Fin 3 → ℂ) (i : Fin 3)
    (turn : ℂ) (time : ℝ) :
    jointLoss decay (tableNetwork wave place unit first second +
      time • tableNetwork wave place unit (Pi.single i (turn * first i)) 0) = 903264 / 2 +
      living.card * (1 / 2 * ‖(1 + time * turn) * strength first second‖ ^ 2 -
        √97 * ((1 + time * turn) * strength first second).re) +
      decay / 2 * ((living.card * (‖first 0‖ ^ 2 + ‖first 1‖ ^ 2 + ‖first 2‖ ^ 2 - ‖first i‖ ^ 2) +
        (‖second 0‖ ^ 2 + ‖second 1‖ ^ 2 + ‖second 2‖ ^ 2)) +
          living.card * ‖(1 + time * turn) * first i‖ ^ 2) := by
  rw [smul_tableNetwork, tableNetwork_add, jointLoss_tableNetwork place unit]
  have product : strength (first + time • (Pi.single i (turn * first i) : Fin 3 → ℂ))
      (second + time • 0) = (1 + time * turn) * strength first second := by
    fin_cases i <;> simp [strength] <;> ring
  rw [product]
  have turned (z : ℂ) : z + time * (turn * z) = (1 + time * turn) * z := by ring
  fin_cases i <;> simp [turned] <;> exact Or.inl (by ring)

/-- The loss of the network when one scale of the second layer is turned and stretched. -/
lemma jointLoss_second_line (decay : ℝ) (first second : Fin 3 → ℂ)
    (i : Fin 3) (turn : ℂ) (time : ℝ) :
    jointLoss decay (tableNetwork wave place unit first second +
      time • tableNetwork wave place unit 0 (Pi.single i (turn * second i))) = 903264 / 2 +
      living.card * (1 / 2 * ‖(1 + time * turn) * strength first second‖ ^ 2 -
        √97 * ((1 + time * turn) * strength first second).re) +
      decay / 2 * ((living.card * (‖first 0‖ ^ 2 + ‖first 1‖ ^ 2 + ‖first 2‖ ^ 2) +
        (‖second 0‖ ^ 2 + ‖second 1‖ ^ 2 + ‖second 2‖ ^ 2 - ‖second i‖ ^ 2)) +
          1 * ‖(1 + time * turn) * second i‖ ^ 2) := by
  rw [smul_tableNetwork, tableNetwork_add, jointLoss_tableNetwork place unit]
  have product : strength (first + time • 0)
      (second + time • (Pi.single i (turn * second i) : Fin 3 → ℂ)) =
        (1 + time * turn) * strength first second := by
    fin_cases i <;> simp [strength] <;> ring
  rw [product]
  have turned (z : ℂ) : z + time * (turn * z) = (1 + time * turn) * z := by ring
  fin_cases i <;> simp [turned] <;> exact Or.inl (by ring)

end Transformer.TwoBases.SelfFound
