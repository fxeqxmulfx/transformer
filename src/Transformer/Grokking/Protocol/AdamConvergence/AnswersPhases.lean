module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersBalance

/-!
# A table of phases: the energy of a row is what the gradient reads of it

Source: `review/flat_spectrum.md`, items WD10 and WD20; the task `(a / b + c) mod 97` of
`experiments/capri_milli_v3/README.md`, whose table is `ψ(a / b) ψ(c)`. The statements are not
there.

Let `K i c = left i · right c` with factors of modulus `1`, and let `G = P_Ω (U Vᴴ - K)`. The
energy `-∑ g θ` of the row `i` of `U` is `-Re ⟨G i, X i⟩`, and `X = K + G` on `Ω`. So the energy and
`∑ |G i c|²` together are at most `|reading i|`, with `reading i = ∑ G i c · conj (right c)`
(`row_energy_add_le`): one number says how large the weights of the row can be. It is
also what the loss gains from the row in the direction `(a zᴴ, conj right zᴴ)` (`AnswersReading`).
The energy of a row of `V` is bounded by the errors in its column (`column_energy_sq_le`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

variable {m n k index : Type*} [Fintype k] [Fintype index]

/-- What the gradient `G` reads of the row `i` of a table of phases. -/
noncomputable def reading [Fintype n] (G : Matrix m n ℂ) (right : n → ℂ) (row : m) : ℂ :=
  ∑ c, G row c * star (right c)

/-- A seen entry of the error against the product: `Re (conj G · X) = |G|² + Re (conj G · K)`. -/
lemma re_star_mask_mul (Ω : Set (m × n)) (K X : Matrix m n ℂ) (row : m) (column : n) :
    (star (mask Ω (X - K) row column) * X row column).re =
      ‖mask Ω (X - K) row column‖ ^ 2 + (star (mask Ω (X - K) row column) * K row column).re := by
  simp only [mask, of_apply, Matrix.sub_apply]
  split_ifs
  · simp only [Complex.sq_norm, Complex.normSq_apply, Complex.star_def, Complex.mul_re,
      Complex.conj_re, Complex.conj_im, Complex.sub_re, Complex.sub_im]
    ring
  · simp

/-- The energy of a row of the first factor, `-∑ g θ`. -/
lemma sum_slope_mul_row [Fintype n] (G : Matrix m n ℂ) (U : Matrix m k ℂ) (V : Matrix n k ℂ)
    (row : m) : ∑ place : k × Bool, reIm ((G * V) row place.1) place.2 *
      reIm (U row place.1) place.2 = ∑ c, (star (G row c) * (U * Vᴴ) row c).re := by
  have value : ∑ j, star ((G * V) row j) * U row j = ∑ c, star (G row c) * (U * Vᴴ) row c := by
    simp only [Matrix.mul_apply, star_sum, star_mul', conjTranspose_apply, Finset.sum_mul,
      Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun j _ => by ring
  rw [← Complex.re_sum, ← value, Complex.re_sum, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Fintype.sum_bool, reIm, Bool.cond_true, Bool.cond_false, Complex.star_def,
    Complex.mul_re, Complex.conj_re, Complex.conj_im]
  ring

/-- The energy of a row of the second factor. -/
lemma sum_slope_mul_column [Fintype m] (G : Matrix m n ℂ) (U : Matrix m k ℂ) (V : Matrix n k ℂ)
    (column : n) : ∑ place : k × Bool, reIm ((Gᴴ * U) column place.1) place.2 *
      reIm (V column place.1) place.2 = ∑ i, (star (G i column) * (U * Vᴴ) i column).re := by
  have value : ∑ j, star (V column j) * (Gᴴ * U) column j =
      ∑ i, star (G i column) * (U * Vᴴ) i column := by
    simp only [Matrix.mul_apply, conjTranspose_apply, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun j _ => by ring
  rw [← Complex.re_sum, ← value, Complex.re_sum, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Fintype.sum_bool, reIm, Bool.cond_true, Bool.cond_false, Complex.star_def,
    Complex.mul_re, Complex.conj_re, Complex.conj_im]
  ring

variable {Ω : Set (m × n)} {left : m → ℂ} {right : n → ℂ} {U : Matrix m k ℂ} {V : Matrix n k ℂ}

/-- **The energy of a row of `U` and the squares of its errors are at most the reading.** -/
theorem row_energy_add_le [Fintype n] (left_unit : ∀ i, ‖left i‖ = 1) (row : m) :
    -∑ place : k × Bool, reIm ((mask Ω (U * Vᴴ - vecMulVec left right) * V) row place.1) place.2 *
        reIm (U row place.1) place.2 +
      ∑ c, ‖mask Ω (U * Vᴴ - vecMulVec left right) row c‖ ^ 2 ≤
        ‖reading (mask Ω (U * Vᴴ - vecMulVec left right)) right row‖ := by
  set G := mask Ω (U * Vᴴ - vecMulVec left right) with G_def
  rw [sum_slope_mul_row]
  simp only [G_def, re_star_mask_mul, Finset.sum_add_distrib]
  rw [← G_def, ← Complex.re_sum]
  have value : ∑ c, star (G row c) * vecMulVec left right row c =
      star (star (left row) * reading G right row) := by
    simp only [reading, star_mul', star_star, star_sum, Finset.mul_sum, vecMulVec_apply]
    exact Finset.sum_congr rfl fun c _ => by ring
  have size : ‖star (star (left row) * reading G right row)‖ = ‖reading G right row‖ := by
    rw [norm_star, norm_mul, norm_star, left_unit, one_mul]
  have bound := neg_le_of_abs_le ((Complex.abs_re_le_norm _).trans_eq size)
  rw [value]
  linarith

/-- The square of a reading is at most the number of the columns times the squares of the errors. -/
lemma norm_reading_sq_le [Fintype n] (G : Matrix m n ℂ) (right_unit : ∀ c, ‖right c‖ = 1)
    (row : m) : ‖reading G right row‖ ^ 2 ≤ Fintype.card n * ∑ c, ‖G row c‖ ^ 2 := by
  have triangle : ‖reading G right row‖ ≤ ∑ c, ‖G row c‖ :=
    (norm_sum_le _ _).trans_eq (Finset.sum_congr rfl fun c _ => by
      rw [norm_mul, norm_star, right_unit, mul_one])
  exact (pow_le_pow_left₀ (norm_nonneg _) triangle 2).trans sq_sum_le_card_mul_sum_sq

/-- **The energy of a row of `V`**: its square is at most the number of the rows of the table times
the squares of the errors in the column. -/
theorem column_energy_sq_le [Fintype m] (left_unit : ∀ i, ‖left i‖ = 1)
    (right_unit : ∀ c, ‖right c‖ = 1) (column : n) {energy : ℝ} (energy_nonneg : 0 ≤ energy)
    (energy_eq : energy = -∑ place : k × Bool,
      reIm (((mask Ω (U * Vᴴ - vecMulVec left right))ᴴ * U) column place.1) place.2 *
        reIm (V column place.1) place.2) :
    energy ^ 2 ≤ Fintype.card m *
      ∑ i, ‖mask Ω (U * Vᴴ - vecMulVec left right) i column‖ ^ 2 := by
  set G := mask Ω (U * Vᴴ - vecMulVec left right) with G_def
  have triangle : energy ≤ ∑ i, ‖G i column‖ := by
    rw [energy_eq, sum_slope_mul_column, ← Finset.sum_neg_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    have size : ‖star (G i column) * vecMulVec left right i column‖ = ‖G i column‖ := by
      rw [norm_mul, norm_star, vecMulVec_apply, norm_mul, left_unit, right_unit, one_mul, mul_one]
    have bound := neg_le_of_abs_le ((Complex.abs_re_le_norm _).trans_eq size)
    rw [G_def, re_star_mask_mul, ← G_def]
    linarith [sq_nonneg ‖G i column‖]
  exact (pow_le_pow_left₀ energy_nonneg triangle 2).trans sq_sum_le_card_mul_sum_sq

/-- The table `(1, i)` and factors of the entries `1 / 2` with the width `1`. -/
example := row_energy_add_le (Ω := Set.univ) (left := fun _ : Fin 1 => 1) (right := ![1, Complex.I])
  (U := of fun _ (_ : Fin 1) => 1 / 2) (V := of fun _ _ => 1 / 2) (by simp) 0

example := norm_reading_sq_le (!![1, 2] : Matrix (Fin 1) (Fin 2) ℂ) (right := ![1, Complex.I])
  (fun c => by fin_cases c <;> simp) 0

/-- The table `1`: the energy of the row `1 / 2` of `V` is `3 / 16`, and the error is `3 / 4`. -/
example := column_energy_sq_le (Ω := Set.univ) (left := fun _ : Fin 1 => 1)
  (right := fun _ : Fin 1 => 1) (U := of fun _ (_ : Fin 1) => 1 / 2) (V := of fun _ _ => 1 / 2)
  (by simp) (by simp) 0 (energy := 3 / 16) (by norm_num) (by
    norm_num [mask, reIm, Matrix.mul_apply, vecMulVec_apply, Fintype.sum_prod_type])

end Transformer.Grokking.Protocol.AdamConvergence
