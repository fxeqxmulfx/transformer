module

public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Analysis.Complex.Basic

/-!
# Sums of products of nearly orthogonal unit vectors

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`. This file is general. A layer of
product units computes a matrix `∑ j, coefficient j • first j ⊗ second j`, one term for each unit.
The table that it has to learn sees a term best when its two vectors are partners, and then many
different sums of terms are equally good.

* `sum_unit_le`: for unit vectors in nearly orthogonal families the squared size of the sum, less
  its pairing with the table, is at least what the terms would give one by one. What the terms gain
  by meeting each other they lose again in the pairing.

`sum_product_le` of `JointProducts` is the same for vectors of any size.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℂ V] {J : Type*} [Fintype J]

local notation "⟪" x ", " y "⟫" => inner ℂ x y

/-- **What terms gain by meeting each other they lose in the pairing with the table.** -/
lemma sum_unit_le {size : J → ℝ} (size_nonneg : ∀ j, 0 ≤ size j) {first second : J → V}
    (firstUnit : ∀ j, ‖first j‖ = 1) (secondUnit : ∀ j, ‖second j‖ = 1) {scale bound gain : ℝ}
    (scale_nonneg : 0 ≤ scale) (small : scale * bound ≤ gain)
    (firstBessel : ∀ v, ∑ j, size j * ‖⟪v, first j⟫‖ ^ 2 ≤ bound * ‖v‖ ^ 2)
    (secondBessel : ∀ v, ∑ j, size j * ‖⟪v, second j⟫‖ ^ 2 ≤ bound * ‖v‖ ^ 2) :
    ∑ j, (1 / 2 * (scale * size j) ^ 2 - gain * (scale * size j)) ≤
      1 / 2 * scale ^ 2 * ∑ i, ∑ j,
          size i * size j * (⟪first i, first j⟫ * conj ⟪second i, second j⟫).re -
        gain * scale * ∑ j, size j * (⟪second j, first j⟫).re := by
  classical
  set apart : ℝ := ∑ j, size j * ‖first j - second j‖ ^ 2 with hapart
  have apart_nonneg : 0 ≤ apart :=
    sum_nonneg fun j _ => mul_nonneg (size_nonneg j) (sq_nonneg _)
  have pairing : ∑ j, size j * (⟪second j, first j⟫).re = ∑ j, size j - 1 / 2 * apart := by
    rw [hapart, mul_sum, ← sum_sub_distrib]
    refine sum_congr rfl fun j _ => ?_
    have h := norm_sub_sq (𝕜 := ℂ) (first j) (second j)
    rw [firstUnit, secondUnit, ← inner_conj_symm] at h
    simp only [RCLike.re_to_complex, Complex.conj_re] at h
    rw [h]
    ring
  have term (i j : J) : (if i = j then 1 else 0) - 1 / 2 * (‖⟪first i - second i, first j⟫‖ ^ 2 +
      ‖⟪first j - second j, second i⟫‖ ^ 2) ≤
        (⟪first i, first j⟫ * conj ⟪second i, second j⟫).re := by
    split_ifs with h
    · subst h
      rw [inner_self_eq_norm_sq_to_K, inner_self_eq_norm_sq_to_K, firstUnit, secondUnit]
      simp only [map_one, one_pow, mul_one, Complex.one_re]
      linarith [sq_nonneg ‖⟪first i - second i, first i⟫‖,
        sq_nonneg ‖⟪first i - second i, second i⟫‖]
    · set p := ⟪first i - second i, first j⟫ with hp
      set q := ⟪second i, first j - second j⟫ with hq
      have split : ⟪first i, first j⟫ - ⟪second i, second j⟫ = p + q := by
        rw [hp, hq, inner_sub_left, inner_sub_right]; ring
      have hqnorm : ‖⟪first j - second j, second i⟫‖ = ‖q‖ := norm_inner_symm _ _
      have parallelogram : -(1 / 4) * ‖⟪first i, first j⟫ - ⟪second i, second j⟫‖ ^ 2 ≤
          (⟪first i, first j⟫ * conj ⟪second i, second j⟫).re := by
        generalize ⟪first i, first j⟫ = x
        generalize ⟪second i, second j⟫ = y
        rw [Complex.sq_norm, Complex.normSq_apply, Complex.mul_re, Complex.conj_re, Complex.conj_im,
          Complex.sub_re, Complex.sub_im]
        nlinarith [sq_nonneg (x.re + y.re), sq_nonneg (x.im + y.im)]
      have triangle : ‖p + q‖ ^ 2 ≤ 2 * (‖p‖ ^ 2 + ‖q‖ ^ 2) := by
        nlinarith [norm_add_le p q, norm_nonneg (p + q), norm_nonneg p, norm_nonneg q,
          sq_nonneg (‖p‖ - ‖q‖)]
      rw [split] at parallelogram
      rw [hqnorm]
      linarith
  have square : ∑ j, size j ^ 2 - bound * apart ≤ ∑ i, ∑ j,
      size i * size j * (⟪first i, first j⟫ * conj ⟪second i, second j⟫).re := by
    have firstPart : ∑ i, ∑ j, size i * size j * ‖⟪first i - second i, first j⟫‖ ^ 2 ≤
        bound * apart := by
      rw [hapart, mul_sum]
      refine sum_le_sum fun i _ => ?_
      calc _ = size i * ∑ j, size j * ‖⟪first i - second i, first j⟫‖ ^ 2 := by
            rw [mul_sum]; exact sum_congr rfl fun j _ => by ring
        _ ≤ size i * (bound * ‖first i - second i‖ ^ 2) :=
            mul_le_mul_of_nonneg_left (firstBessel _) (size_nonneg i)
        _ = _ := by ring
    have secondPart : ∑ i, ∑ j, size i * size j * ‖⟪first j - second j, second i⟫‖ ^ 2 ≤
        bound * apart := by
      rw [sum_comm, hapart, mul_sum]
      refine sum_le_sum fun j _ => ?_
      calc _ = size j * ∑ i, size i * ‖⟪first j - second j, second i⟫‖ ^ 2 := by
            rw [mul_sum]; exact sum_congr rfl fun i _ => by ring
        _ ≤ size j * (bound * ‖first j - second j‖ ^ 2) :=
            mul_le_mul_of_nonneg_left (secondBessel _) (size_nonneg j)
        _ = _ := by ring
    calc _ ≤ ∑ j, size j ^ 2 -
          1 / 2 * (∑ i, ∑ j, size i * size j * ‖⟪first i - second i, first j⟫‖ ^ 2 +
            ∑ i, ∑ j, size i * size j * ‖⟪first j - second j, second i⟫‖ ^ 2) := by linarith
      _ = ∑ i, ∑ j, size i * size j * ((if i = j then 1 else 0) -
          1 / 2 * (‖⟪first i - second i, first j⟫‖ ^ 2 +
            ‖⟪first j - second j, second i⟫‖ ^ 2)) := by
          rw [← sum_add_distrib, mul_sum, ← sum_sub_distrib]
          refine sum_congr rfl fun i _ => ?_
          rw [← sum_add_distrib, mul_sum]
          simp only [mul_sub, sum_sub_distrib, mul_ite, mul_one, mul_zero, sum_ite_eq, mem_univ,
            ite_true]
          congr 1
          · ring
          · exact sum_congr rfl fun j _ => by ring
      _ ≤ _ := sum_le_sum fun i _ => sum_le_sum fun j _ =>
          mul_le_mul_of_nonneg_left (term i j) (mul_nonneg (size_nonneg i) (size_nonneg j))
  have split : ∑ j, (1 / 2 * (scale * size j) ^ 2 - gain * (scale * size j)) =
      1 / 2 * scale ^ 2 * ∑ j, size j ^ 2 - gain * scale * ∑ j, size j := by
    rw [sum_sub_distrib, mul_sum, mul_sum]
    congr 1 <;> exact sum_congr rfl fun j _ => by ring
  rw [split, pairing]
  have lifted := mul_le_mul_of_nonneg_left square (by positivity : 0 ≤ 1 / 2 * scale ^ 2)
  have rest := mul_nonneg (mul_nonneg scale_nonneg (sub_nonneg.mpr small)) apart_nonneg
  linarith

end Transformer.TwoBases.SelfFound
