module

public import Transformer.TwoBases.SelfFound.SpeedData
public import Transformer.TwoBases.SelfFound.TrainingBestUnit

/-!
# How much a table of characters has in common with one unit

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, on the tables of `TrainingTables`.

* `abs_correlation_form_le`: a table of characters has at most `√mass` times the product of the
  three sizes in common with a unit. `correlation_le_of_form` is the case of three sizes `1`.
* `abs_inner_formData_le`: so, for orthogonal features, the labels of a layer have little in common
  with a product of three functions on the data.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate RealInnerProductSpace

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq I]
  {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ} {mass featureMass : ℝ}

omit [Fintype I] [Fintype A] in
/-- The amount of a wave in a function. -/
lemma norm_amount_le (waves : IsOrthogonal wave mass) (right : B → ℂ) (i : I) :
    ‖amount wave right i‖ ≤ √mass * size right := by
  rw [← size_wave waves i]
  exact norm_pairing_le _ _

/-- **What a table of characters pulls out of two functions** is at most `√mass` times their sizes.
-/
lemma size_pullLeft_form_le (parts : IsParts part) (waves : IsOrthogonal wave mass) (right : B → ℂ)
    (out : A → ℂ) :
    size (pullLeft (formTable wave part) right out) ≤ √mass * (size right * size out) := by
  have form := pullLeft_form (wave := wave) (part := part) 1 right out
  rw [Complex.ofReal_one, one_smul, one_smul] at form
  refine le_of_abs_le (abs_le_of_sq_le_sq ?_ (mul_nonneg (Real.sqrt_nonneg _)
    (mul_nonneg (size_nonneg _) (size_nonneg _))))
  rw [form, size_sum_part parts]
  calc _ ≤ ∑ i, (√mass * size right) ^ 2 * size (part i *ᵥ star out) ^ 2 := by
        refine sum_le_sum fun i _ => mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
        rw [RCLike.norm_conj]
        exact pow_le_pow_left₀ (norm_nonneg _) (norm_amount_le waves right i) 2
    _ ≤ (√mass * size right) ^ 2 * size (star out) ^ 2 := by
        rw [← mul_sum]
        exact mul_le_mul_of_nonneg_left (sum_size_part_le parts _) (sq_nonneg _)
    _ = _ := by
        rw [size_star]
        ring

/-- **A table of characters has at most `√mass` times the three sizes in common with a unit.** -/
theorem abs_correlation_form_le (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (unit : ProductUnit A B A) : |correlation (formTable wave part) unit| ≤
      √mass * (size unit.1 * size unit.2.1 * size unit.2.2) := by
  rw [show unit = (unit.1, unit.2.1, unit.2.2) from rfl, correlation_eq_left]
  refine (Complex.abs_re_le_norm _).trans ((norm_pairing_le _ _).trans ?_)
  have h := mul_le_mul_of_nonneg_right (size_pullLeft_form_le parts waves unit.2.1 unit.2.2)
    (size_nonneg unit.1)
  linarith

example := abs_correlation_form_le isParts_diagonal (isOrthogonal_diagonal (J := Fin 2))
  (diagonalUnit 0)

section Features

variable [DecidableEq A] (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)

include orthogonal

/-- Orthogonal features of one size read a function without loss. -/
lemma size_readThrough_eq (left : A → ℂ) :
    size (readThrough features left) = √featureMass * size left := by
  refine (sq_eq_sq₀ (size_nonneg _) (mul_nonneg (Real.sqrt_nonneg _) (size_nonneg _))).mp ?_
  rw [size_readThrough orthogonal, mul_pow, Real.sq_sqrt orthogonal.mass_pos.le]

/-- Gathering numbers on the data in the channels enlarges them no more than reading does. -/
lemma size_gather_le (values : D → ℂ) :
    size (gather features values) ≤ √featureMass * size values := by
  have adjoint := sum_conj_mul_readThrough features values (gather features values)
  have own : (∑ i, conj (gather features values i) * gather features values i).re =
      size (gather features values) ^ 2 := by
    have h := star_dotProduct_self (gather features values)
    simp only [dotProduct, Pi.star_apply, RCLike.star_def] at h
    rw [h, Complex.ofReal_re]
  have bound := (Complex.re_le_norm _).trans
    (norm_pairing_le values (readThrough features (gather features values)))
  rw [adjoint, own, size_readThrough_eq orthogonal] at bound
  by_contra large
  push Not at large
  have positive : 0 < size (gather features values) :=
    (mul_nonneg (Real.sqrt_nonneg _) (size_nonneg _)).trans_lt large
  nlinarith

omit orthogonal [DecidableEq A] [DecidableEq I] in
/-- The common part of the labels and any product on the data, read in the channels. -/
lemma inner_tensorOf_formData (values : D → ℂ) (right : B → ℂ) (out : A → ℂ) :
    ⟪tensorOf (formData features wave part), tensorOf fun d b c => values d * right b * out c⟫ =
      correlation (formTable wave part) (gather features values, right, out) := by
  rw [inner_tensorOf, correlation]
  refine congrArg Complex.re ?_
  simp only [formData, gather, map_sum, map_mul, sum_mul, mul_sum]
  calc _ = ∑ d, ∑ i, ∑ b, ∑ c, conj (features d i) * conj (formTable wave part i b c) *
        (values d * right b * out c) := by
        exact sum_congr rfl fun d _ => (sum_congr rfl fun b _ => sum_comm).trans sum_comm
    _ = _ := by
        rw [sum_comm]
        refine sum_congr rfl fun i _ => ?_
        rw [sum_comm]
        refine sum_congr rfl fun b _ => ?_
        rw [sum_comm]
        exact sum_congr rfl fun c _ => sum_congr rfl fun d _ => by ring

/-- **The labels of a layer have at most `√(mass * featureMass)` in common with a product of
functions of size `1` on the data.** -/
lemma abs_inner_formData_le (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (values : D → ℂ) (right : B → ℂ) (out : A → ℂ) :
    |⟪tensorOf (formData features wave part), tensorOf fun d b c => values d * right b * out c⟫| ≤
      √featureMass * √mass * (size values * size right * size out) := by
  rw [inner_tensorOf_formData]
  refine (abs_correlation_form_le parts waves _).trans ?_
  have h := mul_le_mul_of_nonneg_right (size_gather_le orthogonal values)
    (mul_nonneg (Real.sqrt_nonneg mass) (mul_nonneg (size_nonneg right) (size_nonneg out)))
  nlinarith

end Features

end Transformer.TwoBases.SelfFound
