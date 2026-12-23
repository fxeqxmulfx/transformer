module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersDual

/-!
# The landscape of AdamW on the factors is benign beyond the width `m + n`

Source: `review/flat_spectrum.md`, items WD10, WD17, WD18 and WD20. Item WD10 shows for gradient
descent with weight decay that a critical point is a minimum or a strict saddle, and WD17 leaves
the counterpart for the penalty of AdamW open. This file gives one, up to a factor that tends to
`1` as the decay tends to `0`, for every `ε > 0`.

Let `L` be convex with the gradient `G`, let `X = U Vᴴ` where `(U, V)` satisfies the identity
`decay · θ = -g / (|g| + ε)` of a limit of AdamW, and let the width exceed `m + n`.

* The identity gives `ε decay (‖U‖² + ‖V‖²) ≤ -2 ⟨G, X⟩ ≤ 2 low` (WD20) with a bound `low` that
  depends on the loss alone. So `decay |θ| ≤ slack` in every coordinate once
  `2 low decay ≤ slack² ε` (`decay_mul_abs_le_of_limit`), and the weights of the second-order
  form lie between `ε decay` and
  `ε decay / (1 - slack)²` (`weight_le_of_limit`): with a small decay the limits stay away from
  the wall `decay |θ| = 1`, and the penalty is close to weight decay of strength `ε decay`.
* The identity gives `ε decay ‖X‖_S1 ≤ -⟨G, X⟩`, and a second-order form that is at least
  `-margin |d|²` gives `-⟨G, K⟩ ≤ (weight + margin) ‖K‖_S1` (`neg_pairing_le_of_curvature`). With
  convexity, `L X + ε decay ‖X‖_S1 ≤ L K + (weight + margin) ‖K‖_S1` for every matrix `K`
  (`add_nuclearNorm_le_of_curvature`): the inequality of the minima, up to the factor
  `(weight + margin) / (ε decay)`.

Nothing here says that a run converges or that its limit has such a form.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix Filter Topology
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] {G : Matrix m n ℂ → Matrix m n ℂ}
  {eps decay weight margin : ℝ}

/-- **The limits stay away from the wall** (`review/flat_spectrum.md`, item WD20): if
`⟨G X, X⟩ ≥ -low` at the product and `2 · low · decay ≤ slack² · ε`, every coordinate of a limit of
AdamW has `decay |θ| ≤ slack`. -/
theorem decay_mul_abs_le_of_limit (continuous : Continuous G) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) {U : Matrix m k ℂ} {V : Matrix n k ℂ}
    (limit : ∀ q, decay * pairCoords U V q = -(pairField G (pairCoords U V) q /
      (|pairField G (pairCoords U V) q| + eps)))
    {low slack : ℝ} (lower : -low ≤ pairing (G (U * Vᴴ)) (U * Vᴴ)) (slack_nonneg : 0 ≤ slack)
    (small : 2 * low * decay ≤ slack ^ 2 * eps) (q : (m × k ⊕ n × k) × Bool) :
    decay * |pairCoords U V q| ≤ slack := by
  have rest := tendsto_adamRun_of_decay_mul_eq (h := ⟨1, 0, 0, 0, eps, decay⟩)
    ⟨one_ne_zero, le_rfl, one_pos, le_rfl, one_pos, eps_pos⟩ limit
  have energy := mul_frobeniusSq_le_of_tendsto_adamRun
    ⟨one_ne_zero, le_rfl, one_pos, le_rfl, one_pos, eps_pos⟩ decay_pos continuous rest
  have squares : ∑ index, pairCoords U V index ^ 2 = frobeniusSq U + frobeniusSq V := by
    simp_rw [sq]
    rw [sum_pairCoords_mul, pairing_self, pairing_self]
  have single := Finset.single_le_sum (fun index _ => sq_nonneg (pairCoords U V index))
    (Finset.mem_univ q)
  dsimp only at energy single
  rw [squares] at single
  refine abs_le_of_sq_le_sq' ?_ slack_nonneg |>.2
  refine le_of_mul_le_mul_right ?_ eps_pos
  rw [mul_pow, sq_abs]
  have scaled := mul_le_mul_of_nonneg_left single (mul_pos eps_pos decay_pos).le
  have bound : eps * decay * pairCoords U V q ^ 2 ≤ 2 * low := by linarith
  nlinarith [mul_le_mul_of_nonneg_right bound decay_pos.le]

/-- **The weights of the second-order form at a limit of AdamW** (`review/flat_spectrum.md`, items
WD17 and WD20): under the hypotheses of `decay_mul_abs_le_of_limit` with `slack < 1`, every weight is
at most `ε decay / (1 - slack)²`. -/
theorem weight_le_of_limit (continuous : Continuous G) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {U : Matrix m k ℂ} {V : Matrix n k ℂ}
    (limit : ∀ q, decay * pairCoords U V q = -(pairField G (pairCoords U V) q /
      (|pairField G (pairCoords U V) q| + eps)))
    {low slack : ℝ} (lower : -low ≤ pairing (G (U * Vᴴ)) (U * Vᴴ)) (slack_nonneg : 0 ≤ slack)
    (slack_lt : slack < 1) (small : 2 * low * decay ≤ slack ^ 2 * eps)
    (q : (m × k ⊕ n × k) × Bool) :
    decay * ((|pairField G (pairCoords U V) q| + eps) ^ 2 / eps) ≤
      eps * decay / (1 - slack) ^ 2 := by
  have inside := decay_mul_abs_le_of_limit continuous eps_pos decay_pos limit lower slack_nonneg
    small q
  rw [decay_mul_sq_div_eq eps_pos decay_pos (limit q)]
  have room : 0 < 1 - slack := by linarith
  gcongr

/-- **No bad second-order point**
 (`review/flat_spectrum.md`, items WD10 and WD18): let `L` be
convex with the continuous gradient `G`, let the width exceed `m + n`, and let `(U, V)` satisfy
the identity of a limit of AdamW. If the second-order form of `L + ε Σ h` is at least
`-margin · |d|²` and its weights are at most `weight`, then
`L X + ε decay ‖X‖_S1 ≤ L K + (weight + margin) ‖K‖_S1` for `X = U Vᴴ` and every matrix `K`. -/
theorem add_nuclearNorm_le_of_curvature [DecidableEq n] {L : Matrix m n ℂ → ℝ}
    (convex : ∀ X Y, L X + pairing (G X) (Y - X) ≤ L Y) (continuous : Continuous G)
    (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (wide : Fintype.card m + Fintype.card n < Fintype.card k)
    {U : Matrix m k ℂ} {V : Matrix n k ℂ}
    (smooth : DifferentiableAt ℝ (pairField G) (pairCoords U V))
    (limit : ∀ q, decay * pairCoords U V q = -(pairField G (pairCoords U V) q /
      (|pairField G (pairCoords U V) q| + eps)))
    (weights : ∀ q, decay * ((|pairField G (pairCoords U V) q| + eps) ^ 2 / eps) ≤ weight)
    (curved : ∀ direction, -margin * ∑ q, direction q ^ 2 ≤
      penalizedCurvature (pairField G) eps decay (pairCoords U V) direction)
    (K : Matrix m n ℂ) :
    L (U * Vᴴ) + eps * decay * nuclearNorm (U * Vᴴ) ≤ L K + (weight + margin) * nuclearNorm K := by
  obtain ⟨z, left, right, unit⟩ := exists_unit_mulVec_eq_zero wide U V
  have dual := neg_pairing_le_of_curvature continuous smooth left right unit weights curved K
  have rest := tendsto_adamRun_of_decay_mul_eq (h := ⟨1, 0, 0, 0, eps, decay⟩)
    ⟨one_ne_zero, le_rfl, one_pos, le_rfl, one_pos, eps_pos⟩ limit
  have primal := mul_nuclearNorm_le_of_tendsto_adamRun
    ⟨one_ne_zero, le_rfl, one_pos, le_rfl, one_pos, eps_pos⟩ decay_pos continuous rest
  have tangent := convex (U * Vᴴ) K
  rw [pairing_sub_right] at tangent
  dsimp only at primal
  linarith

example := weight_le_of_limit (m := Fin 1) (n := Fin 1) (k := Fin 3) (eps := 1) (decay := 1)
  (G := fun _ => 0) continuous_const one_pos one_pos (U := 0) (V := 0)
  (by simp [pairField_pairCoords, pairCoords, reIm]) (low := 0) (slack := 0)
  (by simp [pairing]) le_rfl one_pos (by simp)

/-- The zero loss of `1 × 1` factors of width `3 > 1 + 1` at the zero factors. -/
example := add_nuclearNorm_le_of_curvature (m := Fin 1) (n := Fin 1) (k := Fin 3) (eps := 1)
  (decay := 1) (weight := 1) (L := fun _ => 0) (G := fun _ => 0) (by simp [pairing])
  continuous_const one_pos one_pos (by simp) (U := 0) (V := 0)
  (by rw [pairField_zero]; exact differentiableAt_const _)
  (by simp [pairField_pairCoords, pairCoords, reIm]) (by simp [pairField_zero])
  curvature_pairField_zero 1

example := decay_mul_abs_le_of_limit (m := Fin 1) (n := Fin 1) (k := Fin 3) (eps := 1) (decay := 1)
  (G := fun _ => 0) continuous_const one_pos one_pos (U := 0) (V := 0)
  (by simp [pairField_pairCoords, pairCoords, reIm]) (low := 0) (slack := 0)
  (by simp [pairing]) le_rfl (by simp)

end Transformer.Grokking.Protocol.AdamConvergence
