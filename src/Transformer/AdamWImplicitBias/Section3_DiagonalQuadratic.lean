module

public import Transformer.AdamWImplicitBias.Section2_SteepestDescent
public import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# §3.1 Derivatives and dual norms of diagonal quadratics

Tools for the synthetic loss of Xie and Li, arXiv:2404.04454, §3.1, eq. (3), which is a sum of
squares of coordinates divided by constants.

* The derivative of `x ↦ ∑ i, (p_i x − a_i)²/c_i` for continuous linear `p_i` is
  `∑ i, (2(p_i y − a_i)/c_i) p_i` (`hasFDerivAt_sum_sq_div`).
* Under the sup norm, the functional `∑ i, b_i x_i` has dual norm `∑ |b_i|`
  (`norm_sum_smul_proj`).
* Under the Euclidean norm, it has dual norm at most `‖b‖₂` (`norm_sum_smul_euclideanProj_le`)
  and at least `|b_i|` for each `i` (`abs_le_norm_sum_smul_euclideanProj`).
-/

@[expose] public section

noncomputable section

namespace Transformer.AdamWImplicitBias

/-- The derivative of `x ↦ ∑ i, (p_i x − a_i)²/c_i` at `y`, for continuous linear `p_i`. -/
theorem hasFDerivAt_sum_sq_div {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {d : ℕ}
    (p : Fin d → StrongDual ℝ E) (a c : Fin d → ℝ) (y : E) :
    HasFDerivAt (fun x => ∑ i, (p i x - a i) ^ 2 / c i)
      (∑ i, (2 * (p i y - a i) / c i) • p i) y := by
  refine HasFDerivAt.fun_sum fun i _ => ?_
  have h := ((((p i).hasFDerivAt (x := y)).sub_const (a i)).pow 2).mul_const (c i)⁻¹
  simp only [div_eq_mul_inv]
  convert h using 1
  ext v
  simp only [smul_apply, smul_eq_mul, nsmul_eq_mul]
  push_cast
  ring

example := hasFDerivAt_sum_sq_div (E := Fin 2 → ℝ) (fun i => ContinuousLinearMap.proj i) 0 1 0

/-- Under the sup norm, the functional `x ↦ ∑ i, b_i x_i` has dual norm `∑ |b_i|`. -/
theorem norm_sum_smul_proj {d : ℕ} (b : Fin d → ℝ) :
    ‖∑ i, b i • (ContinuousLinearMap.proj i : StrongDual ℝ (Fin d → ℝ))‖ = ∑ i, |b i| := by
  rw [opNorm_eq_sum_abs]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp [Pi.single_apply]

/-- Under the Euclidean norm, the functional `x ↦ ∑ i, b_i x_i` has dual norm at most `‖b‖₂`. -/
theorem norm_sum_smul_euclideanProj_le {d : ℕ} (b : Fin d → ℝ) :
    ‖∑ i, b i • EuclideanSpace.proj (𝕜 := ℝ) i‖ ≤ ‖(WithLp.toLp 2 b : EuclideanSpace ℝ (Fin d))‖ :=
  by
  refine ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _) fun v => ?_
  have h : (∑ i, b i • EuclideanSpace.proj (𝕜 := ℝ) i) v =
      inner ℝ (WithLp.toLp 2 b : EuclideanSpace ℝ (Fin d)) v := by
    simp [PiLp.inner_apply, mul_comm]
  rw [h, Real.norm_eq_abs]
  exact abs_real_inner_le_norm _ _

/-- Under the Euclidean norm, the functional `x ↦ ∑ i, b_i x_i` has dual norm at least `|b_j|`. -/
theorem abs_le_norm_sum_smul_euclideanProj {d : ℕ} (b : Fin d → ℝ) (j : Fin d) :
    |b j| ≤ ‖∑ i, b i • EuclideanSpace.proj (𝕜 := ℝ) i‖ := by
  have h := (∑ i, b i • EuclideanSpace.proj (𝕜 := ℝ) i).le_opNorm (EuclideanSpace.single j 1)
  simpa [Pi.single_apply] using h

end Transformer.AdamWImplicitBias
