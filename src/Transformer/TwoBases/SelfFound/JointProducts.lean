module

public import Transformer.TwoBases.SelfFound.JointGram

/-!
# Sums of products of nearly orthogonal vectors of any size

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`. This file is general.

* `sum_product_le`: the squared size of a sum of products `∑ j, coefficient j • first j ⊗ second j`,
  less its pairing with the table, is at least what the terms would give one by one, when the
  vectors of each of the two families are nearly orthogonal.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℂ V] {J : Type*} [Fintype J]

local notation "⟪" x ", " y "⟫" => inner ℂ x y

/-- **The same for vectors of any size, with coefficients of any phase.** The first sum over two
indices is the squared size of `∑ j, coefficient j • first j ⊗ second j` when the second vectors
enter by their conjugates, and the last sum is its pairing with the table. -/
theorem sum_product_le {coefficient : J → ℂ} (coefficient_ne : ∀ j, coefficient j ≠ 0)
    {first second : J → V} (first_ne : ∀ j, first j ≠ 0) (second_ne : ∀ j, second j ≠ 0)
    {scale bound gain : ℝ} (scale_nonneg : 0 ≤ scale) (small : scale * bound ≤ gain)
    (firstBessel : ∀ v, ∑ j, ‖coefficient j‖ * ‖second j‖ / ‖first j‖ * ‖⟪v, first j⟫‖ ^ 2 ≤
      bound * ‖v‖ ^ 2)
    (secondBessel : ∀ v, ∑ j, ‖coefficient j‖ * ‖first j‖ / ‖second j‖ * ‖⟪v, second j⟫‖ ^ 2 ≤
      bound * ‖v‖ ^ 2) :
    ∑ j, (1 / 2 * (scale * (‖coefficient j‖ * ‖first j‖ * ‖second j‖)) ^ 2 -
        gain * (scale * (‖coefficient j‖ * ‖first j‖ * ‖second j‖))) ≤
      1 / 2 * scale ^ 2 * (∑ i, ∑ j, conj (coefficient i) * coefficient j *
          (⟪first i, first j⟫ * conj ⟪second i, second j⟫)).re -
        gain * scale * ‖∑ j, coefficient j * ⟪second j, first j⟫‖ := by
  obtain ⟨phase, phase_norm, phase_eq⟩ :=
    Complex.exists_norm_eq_mul_self (∑ j, coefficient j * ⟪second j, first j⟫)
  have coefficient_pos (j : J) : 0 < ‖coefficient j‖ := norm_pos_iff.mpr (coefficient_ne j)
  have first_pos (j : J) : 0 < ‖first j‖ := norm_pos_iff.mpr (first_ne j)
  have second_pos (j : J) : 0 < ‖second j‖ := norm_pos_iff.mpr (second_ne j)
  let turned : J → ℂ := fun j => phase * coefficient j / (‖coefficient j‖ * ‖first j‖ : ℝ)
  let shrunk : J → ℂ := fun j => ((‖second j‖⁻¹ : ℝ) : ℂ)
  have turned_norm (j : J) : ‖turned j‖ = ‖first j‖⁻¹ := by
    simp only [turned, norm_div, norm_mul, phase_norm, one_mul, Complex.norm_real,
      Real.norm_of_nonneg (mul_nonneg (coefficient_pos j).le (first_pos j).le)]
    have := (coefficient_pos j).ne'
    have := (first_pos j).ne'
    field_simp
  have shrunk_norm (j : J) : ‖shrunk j‖ = ‖second j‖⁻¹ := by
    simp only [shrunk, Complex.norm_real, Real.norm_of_nonneg (inv_nonneg.mpr (second_pos j).le)]
  have turned_mul (j : J) : ((‖coefficient j‖ * ‖first j‖ : ℝ) : ℂ) * turned j =
      phase * coefficient j :=
    mul_div_cancel₀ _ (Complex.ofReal_ne_zero.mpr (mul_pos (coefficient_pos j) (first_pos j)).ne')
  have shrunk_mul (j : J) : ((‖second j‖ : ℝ) : ℂ) * shrunk j = 1 := by
    simp only [shrunk]
    rw [← Complex.ofReal_mul, mul_inv_cancel₀ (second_pos j).ne', Complex.ofReal_one]
  have shrunk_conj (j : J) : conj (shrunk j) = shrunk j := Complex.conj_ofReal _
  have key := sum_unit_le (size := fun j => ‖coefficient j‖ * ‖first j‖ * ‖second j‖)
    (fun j => by positivity) (first := fun j => turned j • first j)
    (second := fun j => shrunk j • second j)
    (fun j => by rw [norm_smul, turned_norm, inv_mul_cancel₀ (first_pos j).ne'])
    (fun j => by rw [norm_smul, shrunk_norm, inv_mul_cancel₀ (second_pos j).ne'])
    scale_nonneg small
    (fun v => (sum_congr rfl fun j _ => by
      rw [inner_smul_right, norm_mul, turned_norm]
      have := (first_pos j).ne'
      field_simp).trans_le (firstBessel v))
    (fun v => (sum_congr rfl fun j _ => by
      rw [inner_smul_right, norm_mul, shrunk_norm]
      have := (second_pos j).ne'
      field_simp).trans_le (secondBessel v))
  refine key.trans_eq ?_
  have phase_square : conj phase * phase = 1 := by
    rw [Complex.conj_mul', phase_norm]; norm_num
  have rebuild (i j : J) : (((‖coefficient i‖ * ‖first i‖ * ‖second i‖ *
      (‖coefficient j‖ * ‖first j‖ * ‖second j‖) : ℝ) : ℂ)) *
        (⟪turned i • first i, turned j • first j⟫ *
          conj ⟪shrunk i • second i, shrunk j • second j⟫) =
      conj (coefficient i) * coefficient j * (⟪first i, first j⟫ * conj ⟪second i, second j⟫) := by
    rw [inner_smul_left, inner_smul_right, inner_smul_left, inner_smul_right]
    calc _ = conj (((‖coefficient i‖ * ‖first i‖ : ℝ) : ℂ) * turned i) *
          (((‖coefficient j‖ * ‖first j‖ : ℝ) : ℂ) * turned j) *
            (((‖second i‖ : ℝ) : ℂ) * shrunk i) * (((‖second j‖ : ℝ) : ℂ) * shrunk j) *
              (⟪first i, first j⟫ * conj ⟪second i, second j⟫) := by
          simp only [map_mul, Complex.conj_ofReal, shrunk_conj,
            Complex.ofReal_mul]
          ring
      _ = conj phase * phase * (conj (coefficient i) * coefficient j *
            (⟪first i, first j⟫ * conj ⟪second i, second j⟫)) := by
          rw [turned_mul, turned_mul, shrunk_mul, shrunk_mul, map_mul]
          ring
      _ = _ := by rw [phase_square, one_mul]
  congr 1
  · rw [Complex.re_sum]
    congr 1
    refine sum_congr rfl fun i _ => ?_
    rw [Complex.re_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [← rebuild, Complex.re_ofReal_mul]
  · congr 1
    have real : ‖∑ j, coefficient j * ⟪second j, first j⟫‖ =
        (phase * ∑ j, coefficient j * ⟪second j, first j⟫).re := by
      rw [← phase_eq, Complex.ofReal_re]
    rw [real, mul_sum, Complex.re_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [← Complex.re_ofReal_mul]
    congr 1
    rw [inner_smul_left, inner_smul_right, shrunk_conj]
    calc _ = (((‖second j‖ : ℝ) : ℂ) * shrunk j) *
          (((‖coefficient j‖ * ‖first j‖ : ℝ) : ℂ) * turned j) * ⟪second j, first j⟫ := by
          push_cast
          ring
      _ = _ := by rw [shrunk_mul, turned_mul]; ring

/-- One term with the vectors `1` and `1` on the complex line. -/
example := sum_product_le (J := Fin 1) (coefficient := fun _ => 1) (fun _ => one_ne_zero)
  (first := fun _ => (1 : ℂ)) (second := fun _ => (1 : ℂ)) (fun _ => one_ne_zero)
  (fun _ => one_ne_zero) (scale := 1) (bound := 1) (gain := 1) zero_le_one (by norm_num)
  (fun v => by simp) (fun v => by simp)

end Transformer.TwoBases.SelfFound
