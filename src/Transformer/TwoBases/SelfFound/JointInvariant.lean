module

public import Transformer.TwoBases.SelfFound.JointBlind
public import Transformer.TwoBases.SelfFound.JointSmooth

/-!
# Gradient descent keeps one wave with a table: the theorem

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `sum_error_change_eq_zero`: along a blind direction the change of the scores shares nothing with
  the error. Each of its parts has a sum over a wave that is zero.
* `gradientStep_mem_tableFamily`: so the gradient at a network of `tableFamily` lies in the family,
  and a run of gradient descent that starts there stays there.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] {living : Finset (ZMod 97)ˣ}
  {wave : AddChar (ZMod 97) ℂ} {place : living ↪ k} {unit : l}

/-- **Along a blind direction the scores do not move towards the labels or away from them.** -/
lemma sum_error_change_eq_zero (wave_ne : wave ≠ 1) {direction : AllWeights k l}
    (blind : IsBlind wave place unit direction) (first second : Fin 3 → ℂ) :
    let point := tableNetwork wave place unit first second
    ∑ question : Question, ∑ candidate : ZMod 97,
      conj (jointScores point question candidate - if candidate = answer question then 1 else 0) *
        (readChange wave place unit first second direction question.1 *
            summands point unit question.2 * outs point unit candidate +
          livingRead place unit point question.1 * summands direction unit question.2 *
            outs point unit candidate +
          livingRead place unit point question.1 * summands point unit question.2 *
            outs direction unit candidate) = 0 := by
  intro point
  have scores (question : Question) (candidate : ZMod 97) :
      jointScores point question candidate = livingRead place unit point question.1 *
        summands point unit question.2 * outs point unit candidate :=
    jointScores_eq_living (restSquares_table wave place unit first second) question candidate
  simp only [scores, mul_add, sum_add_distrib, sum_error_product]
  have shift (x c : ZMod 97) : wave c * conj (wave (x + c)) = conj (wave x) := by
    rw [AddChar.map_add_eq_mul, map_mul, mul_left_comm, Complex.mul_conj', AddChar.norm_apply]
    norm_num
  have summandBlind : ∑ c, conj (summands point unit c) * summands direction unit c = 0 := by
    have h (c : ZMod 97) : conj (summands point unit c) * summands direction unit c =
        conj (second 1) * ((√97 : ℝ) : ℂ)⁻¹ * (conj (wave c) * summands direction unit c) := by
      rw [summands_table]
      simp only [map_mul, map_inv₀, Complex.conj_ofReal]
      ring
    simp only [h, ← mul_sum, blind.summands, mul_zero]
  have outBlind : ∑ q, conj (outs point unit q) * outs direction unit q = 0 := by
    have h (q : ZMod 97) : conj (outs point unit q) * outs direction unit q =
        conj (second 2) * ((√97 : ℝ) : ℂ)⁻¹ * (wave q * outs direction unit q) := by
      rw [outs_table]
      simp only [map_mul, map_inv₀, Complex.conj_ofReal, Complex.conj_conj]
      ring
    simp only [h, ← mul_sum, blind.outs, mul_zero]
  have summandLabels : labelPairing (livingRead place unit point) (summands direction unit)
      (outs point unit) = 0 := by
    refine sum_eq_zero fun pair _ => ?_
    have h (c : ZMod 97) : livingRead place unit point pair * summands direction unit c *
        outs point unit (pair.1 / (pair.2 : ZMod 97) + c) =
        livingRead place unit point pair * second 2 * ((√97 : ℝ) : ℂ)⁻¹ *
          conj (wave (pair.1 / (pair.2 : ZMod 97))) *
            (conj (wave c) * summands direction unit c) := by
      rw [outs_table, AddChar.map_add_eq_mul, map_mul]
      ring
    simp only [h, ← mul_sum, blind.summands, mul_zero]
  have outLabels : labelPairing (livingRead place unit point) (summands point unit)
      (outs direction unit) = 0 := by
    refine sum_eq_zero fun pair _ => ?_
    have h (c : ZMod 97) : livingRead place unit point pair * summands point unit c *
        outs direction unit (pair.1 / (pair.2 : ZMod 97) + c) =
        livingRead place unit point pair * second 1 * ((√97 : ℝ) : ℂ)⁻¹ *
          conj (wave (pair.1 / (pair.2 : ZMod 97))) *
            (wave (pair.1 / (pair.2 : ZMod 97) + c) *
              outs direction unit (pair.1 / (pair.2 : ZMod 97) + c)) := by
      have unimodular : conj (wave (pair.1 / (pair.2 : ZMod 97))) *
          wave (pair.1 / (pair.2 : ZMod 97)) = 1 := by
        rw [Complex.conj_mul', AddChar.norm_apply]; norm_num
      rw [summands_table, AddChar.map_add_eq_mul]
      linear_combination -(livingRead place unit point pair * second 1 * ((√97 : ℝ) : ℂ)⁻¹ *
        wave c * outs direction unit (pair.1 / (pair.2 : ZMod 97) + c)) * unimodular
    simp only [h, ← mul_sum]
    have moved := (Equiv.sum_comp (Equiv.addLeft (pair.1 / (pair.2 : ZMod 97)))
      fun q => wave q * outs direction unit q).trans blind.outs
    simp only [Equiv.coe_addLeft] at moved
    rw [moved, mul_zero]
  have readBlind : ∑ pair : Pair, conj (livingRead place unit point pair) *
      readChange wave place unit first second direction pair = 0 := by
    have h (pair : Pair) : conj (livingRead place unit point pair) *
        readChange wave place unit first second direction pair =
        conj (second 0 * first 2 * first 0 * first 1) * ((√97 : ℝ) : ℂ)⁻¹ *
          ((if pair.2 ∈ living then (1 : ℂ) else 0) * conj (wave (pair.1 / (pair.2 : ZMod 97))) *
            readChange wave place unit first second direction pair) := by
      rw [livingRead_table]
      split_ifs
      · simp only [map_mul, map_inv₀, Complex.conj_ofReal]
        ring
      · simp
    simp only [h, ← mul_sum]
    rw [sum_conj_readChange wave_ne blind first second
      (count := fun b => if b ∈ living then 1 else 0) fun b hb => ite_eq_left hb, mul_zero]
  have readLabels : labelPairing (readChange wave place unit first second direction)
      (summands point unit) (outs point unit) = 0 := by
    have h (pair : Pair) (c : ZMod 97) : readChange wave place unit first second direction pair *
        summands point unit c * outs point unit (pair.1 / (pair.2 : ZMod 97) + c) =
        second 1 * second 2 * (((√97 : ℝ) : ℂ)⁻¹ * ((√97 : ℝ) : ℂ)⁻¹) *
          ((1 : ℂ) * conj (wave (pair.1 / (pair.2 : ZMod 97))) *
            readChange wave place unit first second direction pair) := by
      rw [summands_table, outs_table]
      linear_combination (readChange wave place unit first second direction pair * second 1 *
        second 2 * (((√97 : ℝ) : ℂ)⁻¹ * ((√97 : ℝ) : ℂ)⁻¹)) *
          shift (pair.1 / (pair.2 : ZMod 97)) c
    rw [labelPairing]
    simp only [h, sum_const, card_univ, nsmul_eq_mul, ← mul_sum]
    rw [sum_conj_readChange wave_ne blind first second (count := fun _ => 1) fun _ _ => rfl]
    simp
  rw [summandBlind, outBlind, summandLabels, outLabels, readBlind, readLabels]
  ring

/-- The loss does not change to first order along a direction orthogonal to the family. -/
lemma hasDerivAt_jointLoss_line (wave_ne : wave ≠ 1) (decay : ℝ) (first second : Fin 3 → ℂ)
    {direction : AllWeights k l} (orthogonal : direction ∈ (tableFamily wave place unit)ᗮ) :
    HasDerivAt (fun time : ℝ => jointLoss decay
      (tableNetwork wave place unit first second + time • direction)) 0 0 := by
  set point := tableNetwork wave place unit first second with hpoint
  have error := (HasDerivAt.fun_sum (u := (univ : Finset Question)) fun question _ =>
    HasDerivAt.fun_sum (u := (univ : Finset (ZMod 97))) fun candidate _ =>
      ((hasDerivAt_jointScores (wave := wave) (place := place) (unit := unit) first second
        direction question candidate).sub_const
        (if candidate = answer question then 1 else 0)).norm_sq).const_mul (1 / 2 : ℝ)
  have line : HasDerivAt (fun time : ℝ => point + time • direction) direction 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add point
  have total := error.add (line.norm_sq.const_mul (decay / 2))
  refine total.congr_deriv ?_
  have meets : inner ℝ point direction = 0 := (Submodule.mem_orthogonal _ _).mp orthogonal _
    ((mem_tableFamily wave place unit).mpr ⟨first, second, rfl⟩)
  have still := congrArg Complex.re
    (sum_error_change_eq_zero wave_ne (blind_of_orthogonal orthogonal) first second)
  simp only [Complex.re_sum, Complex.zero_re, ← hpoint, mul_comm (conj _)] at still
  simp only [zero_smul, add_zero, ← hpoint, meets, mul_zero, ← mul_sum, Complex.inner]
  rw [still]
  simp

/-- **The gradient at a network with one wave and a table keeps the wave and the table.** -/
lemma gradient_mem_tableFamily (wave_ne : wave ≠ 1) (decay : ℝ) {point : AllWeights k l}
    (inside : point ∈ tableFamily wave place unit) :
    gradient (jointLoss decay) point ∈ tableFamily wave place unit := by
  obtain ⟨first, second, rfl⟩ := (mem_tableFamily wave place unit).mp inside
  rw [← Submodule.orthogonal_orthogonal (tableFamily wave place unit), Submodule.mem_orthogonal]
  intro direction orthogonal
  have smooth : DifferentiableAt ℝ (jointLoss decay)
      (tableNetwork wave place unit first second) := by
    have h : AnalyticOnNhd ℝ (jointLoss decay : AllWeights k l → ℝ) Set.univ :=
      analyticOnNhd_jointLoss decay
    exact (h _ (Set.mem_univ _)).differentiableAt
  have line : HasDerivAt (fun time : ℝ =>
      tableNetwork wave place unit first second + time • direction) direction 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add
      (tableNetwork wave place unit first second)
  have slope := HasFDerivAt.comp_hasDerivAt_of_eq (0 : ℝ) smooth.hasFDerivAt line (by simp)
  have zero := slope.unique (hasDerivAt_jointLoss_line wave_ne decay first second orthogonal)
  rw [real_inner_comm, ← InnerProductSpace.toDual_apply_apply (𝕜 := ℝ), gradient,
    LinearIsometryEquiv.apply_symm_apply]
  exact zero

/-- **Gradient descent on all weights of both layers keeps one wave with a table**, at every rate.
-/

theorem gradientStep_mem_tableFamily (wave_ne : wave ≠ 1) (decay rate : ℝ)
    {point : AllWeights k l} (inside : point ∈ tableFamily wave place unit) :
    gradientStep (jointLoss decay) rate point ∈ tableFamily wave place unit :=
  Submodule.sub_mem _ inside (Submodule.smul_mem _ rate
    (gradient_mem_tableFamily wave_ne decay inside))

/-- The first wave, with all scales equal to `1` and a table of the denominator `1`. -/
example := gradientStep_mem_tableFamily (k := ({1} : Finset (ZMod 97)ˣ)) (l := Unit)
  (living := {1}) (wave := ZMod.stdAddChar) (place := Function.Embedding.refl _) (unit := ())
  stdAddChar_ne 1 1 ((mem_tableFamily _ _ _).mpr ⟨fun _ => 1, fun _ => 1, rfl⟩)

end Transformer.TwoBases.SelfFound
