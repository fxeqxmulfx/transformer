module

public import Transformer.Rotate90.CapriMicro.CapriNorm
public import Transformer.Rotate90.CapriMini.RowAdjoint
public import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# Norm estimates for the capri-norm forward and reverse maps

The normalization and dense maps are those of mask 675 in step 12 of
“Normalization order and residual scaling matter” and in the projected
kernels of `experiments/rotate90_analytic/src/stacks/program.rs`.
The estimates use Euclidean norms on rows and Frobenius norms on weights.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Landscape.Neural
open CapriMini (epsilon)
open CapriMini.Paired (denseAdjoint reluTangent rmsTangent)

variable {I J K : Type*} [Fintype I] [Fintype J]

/-- The Euclidean norm of a row in its original coordinate representation. -/
noncomputable def l2 (x : I → ℝ) : ℝ :=
  ‖(WithLp.toLp 2 x : EuclideanSpace ℝ I)‖

theorem l2_eq (x : I → ℝ) : l2 x = Real.sqrt (∑ i, x i ^ 2) := by
  simp only [l2, EuclideanSpace.norm_eq, Real.norm_eq_abs, sq_abs]

theorem l2_nonneg (x : I → ℝ) : 0 ≤ l2 x := norm_nonneg _

theorem l2_add_le (x y : I → ℝ) :
    l2 (fun i => x i + y i) ≤ l2 x + l2 y :=
  norm_add_le _ _

theorem l2_scale (s : ℝ) (x : I → ℝ) : l2 (fun i => s * x i) = |s| * l2 x := by
  rw [l2_eq, l2_eq]
  simp_rw [mul_pow, ← Finset.mul_sum, Real.sqrt_mul (sq_nonneg s), Real.sqrt_sq_eq_abs]

theorem l2_rotate90 [Fintype K] (x : Channels K → ℝ) : l2 (rotate90 x) = l2 x := by
  simp only [l2_eq, Fintype.sum_prod_type, Fin.sum_univ_two, rotate90, Fin.isValue]
  congr 1
  apply Finset.sum_congr rfl
  intro k _
  norm_num [add_comm]

theorem abs_dot_le (x y : I → ℝ) : |∑ i, x i * y i| ≤ l2 x * l2 y := by
  simpa only [l2_eq, Real.sqrt_sq_eq_abs, Real.sqrt_mul (Finset.sum_nonneg (fun i _ =>
    sq_nonneg (x i)))] using Real.sqrt_le_sqrt (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ x y)

/-- The Frobenius norm, independent of the order in which the entries are stored. -/
noncomputable def frobenius (A : I → J → ℝ) : ℝ :=
  l2 (fun ij : I × J => A ij.1 ij.2)

theorem frobenius_eq (A : I → J → ℝ) :
    frobenius A = Real.sqrt (∑ i, ∑ j, A i j ^ 2) := by
  rw [frobenius, l2_eq, Fintype.sum_prod_type]

theorem frobenius_nonneg (A : I → J → ℝ) : 0 ≤ frobenius A := l2_nonneg _

theorem l2_denseAdjoint_le (A : I → J → ℝ) (u : J → ℝ) :
    l2 (denseAdjoint A u) ≤ frobenius A * l2 u := by
  rw [l2_eq, frobenius_eq, l2_eq, ← Real.sqrt_mul (by positivity)]
  apply Real.sqrt_le_sqrt
  rw [Finset.sum_mul]
  exact Finset.sum_le_sum fun i _ => Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (A i) u

theorem frobenius_outer (x : I → ℝ) (u : J → ℝ) :
    frobenius (fun i j => x i * u j) = l2 x * l2 u := by
  rw [frobenius_eq, l2_eq, l2_eq, ← Real.sqrt_mul (by positivity)]
  simp_rw [mul_pow, ← Finset.mul_sum, ← Finset.sum_mul]

/-- The denominator of a positive-epsilon capri-norm RMSNorm. -/
noncomputable def rmsDivisor (x : I → ℝ) : ℝ :=
  Real.sqrt (epsilon + meanSquare x)

theorem rmsDivisor_pos (x : I → ℝ) : 0 < rmsDivisor x :=
  Real.sqrt_pos.2 (rmsNorm_radicand_pos (by norm_num [epsilon]) x)

private theorem l2_div (x : I → ℝ) {r : ℝ} (hr : 0 < r) :
    l2 (fun i => x i / r) = l2 x / r := by
  have heq : (fun i => x i / r) = fun i => r⁻¹ * x i := by
    funext i
    rw [div_eq_mul_inv, mul_comm]
  rw [heq, l2_scale, abs_of_nonneg (by positivity), div_eq_inv_mul]

example (x : Fin 32 → ℝ) :
    l2 (fun i => x i / rmsDivisor x) = l2 x / rmsDivisor x :=
  l2_div x (rmsDivisor_pos x)

/-- RMS normalization contracts the input by at least the square root
of the supplied positive epsilon. -/
theorem l2_rmsNorm_le_div_sqrt {eps : ℝ} (heps : 0 < eps) (x : I → ℝ) :
    l2 (rmsNorm eps x) ≤ l2 x / Real.sqrt eps := by
  have hmean : 0 ≤ meanSquare x := by unfold meanSquare; positivity
  have hpos : 0 < Real.sqrt (eps + meanSquare x) :=
    Real.sqrt_pos.2 (rmsNorm_radicand_pos heps x)
  change l2 (fun i => x i / Real.sqrt (eps + meanSquare x)) ≤ _
  rw [l2_div x hpos]
  exact div_le_div_of_nonneg_left (l2_nonneg x) (Real.sqrt_pos.2 heps)
    (Real.sqrt_le_sqrt (le_add_of_nonneg_right hmean))

/-- The normalized Euclidean norm is bounded by the square root of the
width for any positive RMS epsilon. -/
theorem normalized_l2_lt_of_epsilon [Nonempty I] {eps : ℝ} (heps : 0 < eps) (x : I → ℝ) :
    l2 (rmsNorm eps x) < Real.sqrt (Fintype.card I : ℝ) := by
  have hn : (0 : ℝ) < Fintype.card I := by exact_mod_cast Fintype.card_pos
  have hs : 0 ≤ ∑ i, x i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg (x i)
  have hpos : 0 < Real.sqrt (eps + meanSquare x) :=
    Real.sqrt_pos.2 (rmsNorm_radicand_pos heps x)
  change l2 (fun i => x i / Real.sqrt (eps + meanSquare x)) < _
  rw [l2_div x hpos, div_lt_iff₀ hpos, l2_eq, ← Real.sqrt_mul hn.le]
  apply Real.sqrt_lt_sqrt hs
  unfold meanSquare
  rw [mul_add, mul_div_cancel₀ _ hn.ne']
  linarith [mul_pos hn heps]

theorem normalized_l2_lt [Nonempty I] (x : I → ℝ) :
    l2 (rmsNorm epsilon x) < Real.sqrt (Fintype.card I : ℝ) :=
  normalized_l2_lt_of_epsilon (by norm_num [epsilon]) x

/-- The RMSNorm adjoint amplifies by at most the inverse of the actual
forward divisor. The rank-one subtraction cannot increase the squared norm. -/
theorem rmsTangent_l2_le [Nonempty I] (x u : I → ℝ) :
    l2 (rmsTangent x u) ≤ l2 u / rmsDivisor x := by
  let y := rmsNorm epsilon x
  let m := (∑ i, y i * u i) / (Fintype.card I : ℝ)
  have hn : (0 : ℝ) < Fintype.card I := by exact_mod_cast Fintype.card_pos
  have hm : (∑ i, y i * u i) = m * (Fintype.card I : ℝ) := by
    simp [m, hn.ne']
  have hy : (∑ i, y i ^ 2) ≤ (Fintype.card I : ℝ) := by
    have hb := (normalized_l2_lt x).le
    change l2 y ≤ _ at hb
    rw [l2_eq] at hb
    exact (Real.sqrt_le_sqrt_iff hn.le).1 hb
  have hterm (i : I) : (u i - y i * m) ^ 2 =
      u i ^ 2 - (y i * u i) * (2 * m) + (y i ^ 2) * m ^ 2 := by ring
  change l2 (fun i => (u i - y i * m) / rmsDivisor x) ≤ _
  rw [l2_div _ (rmsDivisor_pos x)]
  apply div_le_div_of_nonneg_right _ (rmsDivisor_pos x).le
  rw [l2_eq, l2_eq]
  apply Real.sqrt_le_sqrt
  simp only [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, hm]
  nlinarith [mul_le_mul_of_nonneg_right hy (sq_nonneg m), mul_nonneg hn.le (sq_nonneg m)]

theorem reluTangent_l2_le (x u : I → ℝ) :
    l2 (fun i => reluTangent (x i) (u i)) ≤ l2 u := by
  rw [l2_eq, l2_eq]
  apply Real.sqrt_le_sqrt
  apply Finset.sum_le_sum
  intro i _
  by_cases hi : 0 < x i <;> simp [reluTangent, hi, sq_nonneg]

end Transformer.Rotate90.CapriMicro.CapriNorm
