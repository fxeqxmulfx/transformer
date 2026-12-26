module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersKernel
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersRowEnergy

/-!
# In a wide model the decay of AdamW may be large against `ε`

Source: `review/flat_spectrum.md`, items WD7, WD10, WD17 and WD20; openai/grok at 3d64b1d8,
`grok/training.py`, `CustomAdamW.step`, for the identity of a limit. The theorem is not there.

`AnswersNarrow` bounds the gradient at a second-order limit of AdamW from the width `n + 1` on, and
asks for `80 ‖K‖_S1² decay ≤ slack² ε`: a decay that is small against `ε`. At the programs'
`ε = 10⁻⁸` that excludes every decay in use. Here the width is above `m + n`, and there is no such
condition. Its place is taken by a term that goes to `0` as the width grows.

Take a direction `(a zᴴ, b zᴴ)` with `U z = V z = 0`, along which the product moves by `t² a bᴴ`.
The form there is `2 ⟨G, a bᴴ⟩` and the weights `decay (|g| + ε)² / ε`, and
`(|g| + ε)² ≤ (1 + share) ε² + (1 + 1 / share) g²`. The first part costs `(1 + share) ε decay`. The
second is a cost of the columns whose sum does not depend on the width (`sum_slope_sq_le`), and some
unit vector `z` of the kernel pays its share `1 / (k - m - n)` of it only
(`exists_unit_mulVec_eq_zero_cost_le`). So for every matrix `other`

`-⟨G, other⟩ ≤ wideSlope · ‖other‖_S1`,

`wideSlope = (1 + share) ε decay + margin + (1 + 1 / share) (decay³ energy² / ε + 2 decay² energy) /
(k - m - n)`,

where `4 · energy` bounds the squares of every row and every column of the table
(`neg_pairing_le_of_wide`). What follows for the fit is in `AnswersWideFit`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k]

/-- The bound on the gradient at a second-order limit of AdamW in a model that is wider than `m + n`
by `room`: `ε decay` with a factor `1 + share`, the margin, and a term that goes to `0` as `room`
grows. `share` is any positive number; a small one costs a larger last term. -/
noncomputable def wideSlope (eps decay energy share margin room : ℝ) : ℝ :=
  (1 + share) * (eps * decay) + margin +
    (1 + 1 / share) * (decay ^ 3 * energy ^ 2 / eps + 2 * decay ^ 2 * energy) / room

/-- **In a wide model the gradient at a second-order limit of AdamW is hardly above `ε decay`**
(`review/flat_spectrum.md`, items WD10 and WD20, which have `‖G‖ ≤ λ` for gradient descent). For the
squared loss on `Ω`, a width above `m + n` and rows and columns of the table with squares of at most
`4 · energy`: at factors that satisfy the identity of a limit of AdamW and whose second-order form
is at least `-margin · |d|²`, `-⟨G, other⟩ ≤ wideSlope · ‖other‖_S1` for every matrix `other`.

No relation of the decay and `ε` is asked for. The statement is about such factors and does not say
that a run arrives at them; that is `adamW_converges_to_second_order`. The width is above `m + n`,
which for the table of `a / b + c` is `9409`. -/
theorem neg_pairing_le_of_wide [DecidableEq n] (Ω : Set (m × n)) (K : Matrix m n ℂ)
    {eps decay energy share margin : ℝ} (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (share_pos : 0 < share) (wide : Fintype.card m + Fintype.card n < Fintype.card k)
    (rows : ∀ row, (∑ column, ‖K row column‖ ^ 2) / 4 ≤ energy)
    (columns : ∀ column, (∑ row, ‖K row column‖ ^ 2) / 4 ≤ energy)
    {U : Matrix m k ℂ} {V : Matrix n k ℂ}
    (limit : ∀ q, decay * pairCoords U V q =
      -(pairField (fun X => mask Ω (X - K)) (pairCoords U V) q /
        (|pairField (fun X => mask Ω (X - K)) (pairCoords U V) q| + eps)))
    (curved : ∀ direction, -margin * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Ω (X - K)) eps decay (pairCoords U V) direction)
    (other : Matrix m n ℂ) :
    -pairing (mask Ω (U * Vᴴ - K)) other ≤ wideSlope eps decay energy share margin
      ((Fintype.card k : ℝ) - Fintype.card m - Fintype.card n) * nuclearNorm other := by
  refine neg_pairing_le_mul_nuclearNorm (fun left right => ?_) other
  have room_pos : 0 < (Fintype.card k : ℝ) - Fintype.card m - Fintype.card n := by
    have := (Nat.cast_lt (α := ℝ)).2 wide
    push_cast at this
    linarith
  set room := (Fintype.card k : ℝ) - Fintype.card m - Fintype.card n
  set slope := pairField (fun X => mask Ω (X - K)) (pairCoords U V) with slope_def
  set most := decay ^ 2 * energy ^ 2 + 2 * decay * eps * energy with most_def
  have row_le (i : m) : ∑ j, ∑ part, slope (Sum.inl (i, j), part) ^ 2 ≤ most := by
    rw [← Fintype.sum_prod_type' fun j part => slope (Sum.inl (i, j), part) ^ 2]
    exact sum_slope_sq_le eps_pos decay_pos (fun place => limit _)
      ((neg_sum_slope_mul_row_le Ω K U V i).trans (rows i))
  have column_le (l : n) : ∑ j, ∑ part, slope (Sum.inr (l, j), part) ^ 2 ≤ most := by
    rw [← Fintype.sum_prod_type' fun j part => slope (Sum.inr (l, j), part) ^ 2]
    exact sum_slope_sq_le eps_pos decay_pos (fun place => limit _)
      ((neg_sum_slope_mul_column_le Ω K U V l).trans (columns l))
  obtain ⟨cost, cost_eq⟩ : ∃ cost : k → ℝ, ∀ j, cost j =
      ∑ i, ‖left i‖ ^ 2 * ∑ part, slope (Sum.inl (i, j), part) ^ 2 +
        ∑ l, ‖right l‖ ^ 2 * ∑ part, slope (Sum.inr (l, j), part) ^ 2 := ⟨_, fun _ => rfl⟩
  have cost_nonneg (j : k) : 0 ≤ cost j := by
    rw [cost_eq]
    positivity
  have costs : ∑ j, cost j ≤ most * (∑ i, ‖left i‖ ^ 2 + ∑ l, ‖right l‖ ^ 2) := by
    simp only [cost_eq]
    rw [Finset.sum_add_distrib, mul_add, Finset.mul_sum, Finset.mul_sum]
    refine add_le_add ?_ ?_ <;> rw [Finset.sum_comm] <;> refine Finset.sum_le_sum fun i _ => ?_
    · rw [← Finset.mul_sum, mul_comm most]
      exact mul_le_mul_of_nonneg_left (row_le i) (sq_nonneg _)
    · rw [← Finset.mul_sum, mul_comm most]
      exact mul_le_mul_of_nonneg_left (column_le i) (sq_nonneg _)
  obtain ⟨z, first_kernel, second_kernel, unit, cheap⟩ :=
    exists_unit_mulVec_eq_zero_cost_le wide U V cost_nonneg
  have first : vecMulVec left (star z) * Vᴴ = 0 := by
    rw [vecMulVec_mul, ← star_mulVec, second_kernel, star_zero, vecMulVec_zero]
  have second : U * (vecMulVec right (star z))ᴴ = 0 := by
    rw [conjTranspose_vecMulVec, star_star, mul_vecMulVec, first_kernel, zero_vecMulVec]
  have product : vecMulVec left (star z) * (vecMulVec right (star z))ᴴ =
      vecMulVec left (star right) := by
    have length : star z ⬝ᵥ z = 1 := by
      rw [dotProduct]
      simp only [Pi.star_apply, Complex.star_def, Complex.conj_mul']
      exact_mod_cast unit
    rw [conjTranspose_vecMulVec, star_star, vecMulVec_mul_vecMulVec, length, one_smul]
  have smooth := (contDiff_pairField_mask_sub (k := k) (order := 1) Ω K).differentiable one_ne_zero
    (pairCoords U V)
  have form := curved (pairCoords (vecMulVec left (star z)) (vecMulVec right (star z)))
  rw [penalizedCurvature, sum_fderiv_pairField_mul (continuous_mask_sub Ω K) smooth first second,
    product] at form
  have squares : ∑ q, pairCoords (vecMulVec left (star z)) (vecMulVec right (star z)) q ^ 2 =
      ∑ i, ‖left i‖ ^ 2 + ∑ l, ‖right l‖ ^ 2 := by
    simp_rw [sq (pairCoords _ _ _)]
    rw [sum_pairCoords_mul, pairing_self, pairing_self, frobeniusSq_vecMulVec_star,
      frobeniusSq_vecMulVec_star, unit, mul_one, mul_one]
  have bounded := (sum_mul_sq_pairCoords_le (fun q => sq_nonneg (slope q)) left right z).trans_eq
    (Finset.sum_congr rfl fun j _ => by rw [← cost_eq])
  set direction := pairCoords (vecMulVec left (star z)) (vecMulVec right (star z))
  set size := ∑ i, ‖left i‖ ^ 2 + ∑ l, ‖right l‖ ^ 2
  have paid : ∑ q, slope q ^ 2 * direction q ^ 2 ≤ most * size / room := by
    rw [le_div_iff₀ room_pos, mul_comm]
    exact (mul_le_mul_of_nonneg_left bounded room_pos.le).trans (cheap.trans costs)
  have weights (q : (m × k ⊕ n × k) × Bool) : (|slope q| + eps) ^ 2 / eps * direction q ^ 2 ≤
      (1 + share) * eps * direction q ^ 2 +
        (1 + 1 / share) / eps * (slope q ^ 2 * direction q ^ 2) := by
    have cross : (|slope q| + eps) ^ 2 ≤ (1 + share) * eps ^ 2 + (1 + 1 / share) * slope q ^ 2 := by
      have := sq_nonneg (share * eps - |slope q|)
      have expand : (1 + share) * eps ^ 2 + (1 + 1 / share) * slope q ^ 2 - (|slope q| + eps) ^ 2 =
          (share * eps - |slope q|) ^ 2 / share := by
        rw [← sq_abs (slope q)]
        field_simp
        ring
      have : 0 ≤ (share * eps - |slope q|) ^ 2 / share := by positivity
      linarith
    calc (|slope q| + eps) ^ 2 / eps * direction q ^ 2
        ≤ ((1 + share) * eps ^ 2 + (1 + 1 / share) * slope q ^ 2) / eps * direction q ^ 2 := by
          gcongr
      _ = _ := by field_simp
  have weighted : ∑ q, (|slope q| + eps) ^ 2 / eps * direction q ^ 2 ≤
      (1 + share) * eps * size + (1 + 1 / share) / eps * (most * size / room) := by
    refine (Finset.sum_le_sum fun q _ => weights q).trans ?_
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, squares]
    gcongr
  have scaled := mul_le_mul_of_nonneg_left weighted decay_pos.le
  rw [squares] at form
  have value : wideSlope eps decay energy share margin room * size = margin * size +
      decay * ((1 + share) * eps * size + (1 + 1 / share) / eps * (most * size / room)) := by
    rw [wideSlope, most_def]
    field_simp
    ring
  rw [value]
  linarith

end Transformer.Grokking.Protocol.AdamConvergence
