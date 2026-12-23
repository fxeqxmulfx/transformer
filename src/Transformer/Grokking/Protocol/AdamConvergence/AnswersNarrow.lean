module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersLandscape
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersProduct
public import Transformer.Grokking.FlatSpectrum.Training.Margin

/-!
# The landscape of AdamW on the squared loss is benign beyond the width `n`

Source: `review/flat_spectrum.md`, items WD7, WD10, WD17, WD18 and WD20. For the squared loss over a
set `Ω` of cells the width `n + 1` is enough, where `n` is the number of columns of the kernel.

Let `(U, V)` satisfy the identity of a limit of AdamW, `ρ = ε decay`, `size = ‖U‖² + ‖V‖²`, and let
`σ` be the largest `‖G y‖` over unit vectors `y`, with `G = P_Ω (U Vᴴ - K)`.

* `ρ size ≤ -2 ⟨G, U Vᴴ⟩ ≤ -2 ⟨G, K⟩ ≤ 2 σ ‖K‖_S1`, since `⟨G, U Vᴴ - K⟩ = ‖G‖²`.
* `V z = 0` for a unit vector `z`, and `G V = -ρ (U + R U)` gives
  `‖U z‖² = ‖(R U) z‖² ≤ 4 decay² size²` (`frobeniusSq_mul_kernel_le`).
* A second-order form that is at least `-margin |d|²` has `σ² ≤ total (total + ‖U z‖²)`.

Together `σ² ≤ total² + 16 total (σ ‖K‖_S1 / ε)²`, and `total ≤ 5 ρ` makes the last term at most
`80 (decay / ε) ‖K‖²_S1 σ²`. This is where the constant `80` of the hypothesis on the decay comes
from. What remains is `σ ≤ total / (1 - slack)` (`largest_image_le_of_curvature`), and convexity
gives the inequality of the minima up to a factor near `1`
(`fitLoss_add_nuclearNorm_le_of_curvature`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix Filter Topology
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] {eps decay margin slack : ℝ}

/-- **The kernel of one factor is nearly a kernel of the other** (`review/flat_spectrum.md`, items
WD1 and WD20): at a limit of AdamW with `decay |θ| ≤ 1/2`, if `V z = 0` for a unit vector `z`, then
`‖U z‖² ≤ 4 decay² (‖U‖² + ‖V‖²)²`. -/
theorem frobeniusSq_mul_kernel_le {G : Matrix m n ℂ → Matrix m n ℂ} (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) {U : Matrix m k ℂ} {V : Matrix n k ℂ}
    (limit : ∀ q, decay * pairCoords U V q = -(pairField G (pairCoords U V) q /
      (|pairField G (pairCoords U V) q| + eps)))
    (inside : ∀ q, decay * |pairCoords U V q| ≤ 1 / 2) {z : Matrix k Unit ℂ} (kernel : V * z = 0)
    (unit : frobeniusSq z = 1) :
    frobeniusSq (U * z) ≤ 4 * decay ^ 2 * (frobeniusSq U + frobeniusSq V) ^ 2 := by
  rw [pairField_pairCoords] at limit
  have first := congrArg (· * z) (blocks_eq_of_limit eps_pos decay_pos limit).1
  simp only [Matrix.mul_assoc, kernel, Matrix.mul_zero, Matrix.smul_mul, Matrix.add_mul] at first
  have opposite : U * z = (-1 : ℝ) • (penaltyResidual decay U * z) := by
    have cancelled := (smul_eq_zero.1 first.symm).resolve_left (neg_ne_zero.2
      (mul_pos eps_pos decay_pos).ne')
    rw [eq_neg_of_add_eq_zero_left cancelled, neg_one_smul]
  rw [opposite, frobeniusSq_smul, neg_one_sq, one_mul]
  have product := frobeniusSq_mul_le (penaltyResidual decay U) z
  rw [unit, mul_one] at product
  linarith [frobeniusSq_penaltyResidual_le inside, frobeniusSq_nonneg (penaltyResidual decay V)]

/-- **The gradient at a second-order point of AdamW is at most the weight** (`review/flat_spectrum.md`,
items WD10 and WD20): for the squared loss, a width above `n` and `80 ‖K‖²_S1 decay ≤ slack² ε`, a
limit of AdamW whose second-order form is at least `-margin |d|²` with `margin ≤ ε decay` has
`‖G x‖ ≤ (ε decay / (1 - slack)² + margin) / (1 - slack) · ‖x‖` for every vector `x`. -/
theorem largest_image_le_of_curvature [DecidableEq n] [Nonempty n] (Ω : Set (m × n))
    (K : Matrix m n ℂ) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (wide : Fintype.card n < Fintype.card k) {U : Matrix m k ℂ} {V : Matrix n k ℂ}
    (limit : ∀ q, decay * pairCoords U V q =
      -(pairField (fun X => mask Ω (X - K)) (pairCoords U V) q /
        (|pairField (fun X => mask Ω (X - K)) (pairCoords U V) q| + eps)))
    (slack_pos : 0 < slack) (slack_le : slack ≤ 1 / 2)
    (small : 80 * nuclearNorm K ^ 2 * decay ≤ slack ^ 2 * eps) (margin_nonneg : 0 ≤ margin)
    (margin_le : margin ≤ eps * decay)
    (curved : ∀ direction, -margin * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Ω (X - K)) eps decay (pairCoords U V) direction)
    (x : Matrix n Unit ℂ) :
    frobeniusSq (mask Ω (U * Vᴴ - K) * x) ≤
      ((eps * decay / (1 - slack) ^ 2 + margin) / (1 - slack)) ^ 2 * frobeniusSq x := by
  have table_nonneg := nuclearNorm_nonneg K
  have table_le := frobeniusSq_le_nuclearNorm_sq K
  have strength_pos : 0 < eps * decay := mul_pos eps_pos decay_pos
  have room : 1 / 2 ≤ 1 - slack := by linarith
  have lower := neg_le_pairing_mask_sub Ω K (U * Vᴴ)
  have near : 2 * (frobeniusSq K / 4) * decay ≤ slack ^ 2 * eps := by
    nlinarith [mul_le_mul_of_nonneg_right table_le decay_pos.le,
      mul_nonneg (sq_nonneg (nuclearNorm K)) decay_pos.le]
  have inside := fun q => (decay_mul_abs_le_of_limit (continuous_mask_sub Ω K) eps_pos decay_pos
    limit lower slack_pos.le near q).trans slack_le
  have weights := weight_le_of_limit (continuous_mask_sub Ω K) eps_pos decay_pos limit lower
    slack_pos.le (by linarith) near
  set total := eps * decay / (1 - slack) ^ 2 + margin
  have total_pos : 0 < total := by positivity
  have total_le : total ≤ 5 * (eps * decay) := by
    have : eps * decay / (1 - slack) ^ 2 ≤ 4 * (eps * decay) := by
      rw [div_le_iff₀ (by positivity)]
      nlinarith [mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by norm_num) room 2) strength_pos.le]
    linarith
  obtain ⟨z, kernel, unit⟩ := exists_unit_mul_eq_zero wide V
  obtain ⟨y, y_unit, largest⟩ := exists_largest_image (mask Ω (U * Vᴴ - K))
  obtain ⟨sigma, sigma_nonneg, sigma_eq⟩ : ∃ sigma : ℝ, 0 ≤ sigma ∧
      frobeniusSq (mask Ω (U * Vᴴ - K) * y) = sigma ^ 2 :=
    ⟨_, Real.sqrt_nonneg _, (Real.sq_sqrt (frobeniusSq_nonneg _)).symm⟩
  have bent := frobeniusSq_mul_le_of_curvature Ω K kernel unit total_pos weights curved y_unit
  have leak := frobeniusSq_mul_kernel_le eps_pos decay_pos limit inside kernel unit
  rw [sigma_eq] at bent largest
  have energy := mul_frobeniusSq_le_of_tendsto_adamRun (h := ⟨1, 0, 0, 0, eps, decay⟩)
    ⟨one_ne_zero, le_rfl, one_pos, le_rfl, one_pos, eps_pos⟩ decay_pos (continuous_mask_sub Ω K)
    (tendsto_adamRun_of_decay_mul_eq (h := ⟨1, 0, 0, 0, eps, decay⟩)
      ⟨one_ne_zero, le_rfl, one_pos, le_rfl, one_pos, eps_pos⟩ limit)
  have dual := neg_pairing_le_of_image_le sigma_nonneg largest K
  have square : pairing (mask Ω (U * Vᴴ - K)) (U * Vᴴ - K) = frobeniusSq (mask Ω (U * Vᴴ - K)) := by
    rw [pairing_mask_left, pairing_self]
  rw [pairing_sub_right] at square
  have square_nonneg := frobeniusSq_nonneg (mask Ω (U * Vᴴ - K))
  dsimp only at energy
  set size := frobeniusSq U + frobeniusSq V
  have size_nonneg : 0 ≤ size := add_nonneg (frobeniusSq_nonneg U) (frobeniusSq_nonneg V)
  have size_le : eps * decay * size ≤ 2 * (sigma * nuclearNorm K) := by linarith
  have squared : (eps * decay * size) ^ 2 ≤ (2 * (sigma * nuclearNorm K)) ^ 2 :=
    pow_le_pow_left₀ (mul_nonneg strength_pos.le size_nonneg) size_le 2
  have absorbed : total * frobeniusSq (U * z) ≤ slack * sigma ^ 2 := by
    refine le_of_mul_le_mul_left ?_ eps_pos
    calc eps * (total * frobeniusSq (U * z))
        ≤ eps * (5 * (eps * decay) * (4 * decay ^ 2 * size ^ 2)) := mul_le_mul_of_nonneg_left
          (mul_le_mul total_le leak (frobeniusSq_nonneg _) (by positivity)) eps_pos.le
      _ = 20 * decay * (eps * decay * size) ^ 2 := by ring
      _ ≤ 20 * decay * (2 * (sigma * nuclearNorm K)) ^ 2 :=
          mul_le_mul_of_nonneg_left squared (by positivity)
      _ = 80 * nuclearNorm K ^ 2 * decay * sigma ^ 2 := by ring
      _ ≤ slack ^ 2 * eps * sigma ^ 2 := mul_le_mul_of_nonneg_right small (sq_nonneg _)
      _ ≤ slack * eps * sigma ^ 2 := by
          have : slack ^ 2 ≤ slack := by nlinarith
          gcongr
      _ = eps * (slack * sigma ^ 2) := by ring
  refine (largest x).trans (mul_le_mul_of_nonneg_right ?_ (frobeniusSq_nonneg x))
  rw [div_pow, le_div_iff₀ (by positivity)]
  nlinarith [mul_nonneg (sq_nonneg sigma) (mul_nonneg slack_pos.le (by linarith : 0 ≤ 1 - slack))]

/-- **No bad second-order point beyond the width `n`** (`review/flat_spectrum.md`, items WD10 and
WD18): under the hypotheses of `largest_image_le_of_curvature`, `X = U Vᴴ` satisfies
`½ ‖X - K‖²_Ω + ε decay ‖X‖_S1 ≤ (ε decay / (1 - slack)² + margin) / (1 - slack) · ‖K‖_S1`. -/
theorem fitLoss_add_nuclearNorm_le_of_curvature [DecidableEq n] [Nonempty n] (Ω : Set (m × n))
    (K : Matrix m n ℂ) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (wide : Fintype.card n < Fintype.card k) {U : Matrix m k ℂ} {V : Matrix n k ℂ}
    (limit : ∀ q, decay * pairCoords U V q =
      -(pairField (fun X => mask Ω (X - K)) (pairCoords U V) q /
        (|pairField (fun X => mask Ω (X - K)) (pairCoords U V) q| + eps)))
    (slack_pos : 0 < slack) (slack_le : slack ≤ 1 / 2)
    (small : 80 * nuclearNorm K ^ 2 * decay ≤ slack ^ 2 * eps) (margin_nonneg : 0 ≤ margin)
    (margin_le : margin ≤ eps * decay)
    (curved : ∀ direction, -margin * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Ω (X - K)) eps decay (pairCoords U V) direction) :
    fitLoss Ω K (U * Vᴴ) + eps * decay * nuclearNorm (U * Vᴴ) ≤
      (eps * decay / (1 - slack) ^ 2 + margin) / (1 - slack) * nuclearNorm K := by
  have room : 0 < 1 - slack := by linarith
  have dual := neg_pairing_le_of_image_le (by positivity) (largest_image_le_of_curvature Ω K eps_pos
    decay_pos wide limit slack_pos slack_le small margin_nonneg margin_le curved) K
  have primal := mul_nuclearNorm_le_of_tendsto_adamRun (h := ⟨1, 0, 0, 0, eps, decay⟩)
    ⟨one_ne_zero, le_rfl, one_pos, le_rfl, one_pos, eps_pos⟩ decay_pos (continuous_mask_sub Ω K)
    (tendsto_adamRun_of_decay_mul_eq (h := ⟨1, 0, 0, 0, eps, decay⟩)
      ⟨one_ne_zero, le_rfl, one_pos, le_rfl, one_pos, eps_pos⟩ limit)
  have tangent := fitLoss_first_order Ω K (U * Vᴴ) K
  rw [pairing_sub_right, fitLoss_eq_zero_iff.2 fun _ _ => rfl] at tangent
  dsimp only at primal
  linarith

/-! The witnesses: `1 × 1` factors of width `3` at zero, with the kernel `0`. -/

/-- The zero factors satisfy the identity of a limit for the kernel `0`. -/
lemma limit_mask_zero (q : (Fin 1 × Fin 3 ⊕ Fin 1 × Fin 3) × Bool) :
    (1 : ℝ) * pairCoords (0 : Matrix (Fin 1) (Fin 3) ℂ) (0 : Matrix (Fin 1) (Fin 3) ℂ) q =
      -(pairField (fun X : Matrix (Fin 1) (Fin 1) ℂ => mask Set.univ (X - 0)) (pairCoords 0 0) q /
        (|pairField (fun X : Matrix (Fin 1) (Fin 1) ℂ => mask Set.univ (X - 0)) (pairCoords 0 0) q| +
          1)) := by
  simp [pairField_pairCoords, pairCoords, reIm]

example := frobeniusSq_mul_kernel_le one_pos one_pos limit_mask_zero
  (by simp [pairCoords, reIm]) (z := of fun row _ => if row = 0 then 1 else 0) (by simp)
  (by simp [frobeniusSq, Fin.sum_univ_succ])

example := largest_image_le_of_curvature (margin := 0) (slack := 1 / 2) Set.univ 0 one_pos one_pos
  (by simp) limit_mask_zero (by norm_num) le_rfl (by simp [nuclearNorm_zero]) le_rfl (by norm_num)
  curvature_mask_zero

example := fitLoss_add_nuclearNorm_le_of_curvature (margin := 0) (slack := 1 / 2) Set.univ 0 one_pos
  one_pos (by simp) limit_mask_zero (by norm_num) le_rfl (by simp [nuclearNorm_zero]) le_rfl
  (by norm_num) curvature_mask_zero

end Transformer.Grokking.Protocol.AdamConvergence
