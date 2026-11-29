module

public import Mathlib.Analysis.CStarAlgebra.Matrix
public import Mathlib.Analysis.Calculus.Gradient.Basic
import Mathlib.Analysis.CStarAlgebra.Spectrum
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.Normed.Algebra.GelfandFormula

/-!
# Unit-step least-squares descent for complex features

A self-adjoint Gram with spectral distance at most E from one
gives the coefficient error factor E ^ t after t steps.
-/

public section

open Filter Matrix
open scoped InnerProductSpace Matrix.Norms.L2Operator Pointwise Topology

namespace Transformer.Grokking.FiniteRecovery

variable {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [DecidableEq κ]

/-- The real inner product on complex Euclidean coordinates. -/
@[expose, instance_reducible] noncomputable def complexEuclideanRealInnerProductSpace (α : Type*) [Fintype α] : InnerProductSpace ℝ (EuclideanSpace ℂ α) :=
  InnerProductSpace.complexToReal
attribute [local instance] complexEuclideanRealInnerProductSpace

/-- Applying the normalized Gram is applying the design and its adjoint in succession. -/
theorem normalized_gram_toEuclideanLin_apply (A : Matrix κ ι ℂ) (m : ℝ)
    (u : EuclideanSpace ℂ ι) :
    Matrix.toEuclideanLin (((m : ℂ)⁻¹) • (Aᴴ * A)) u =
      m⁻¹ • LinearMap.adjoint (Matrix.toEuclideanLin A) (Matrix.toEuclideanLin A u) := by
  rw [map_smul, LinearMap.smul_apply, Matrix.toLpLin_mul 2 2 2,
    LinearMap.comp_apply, Matrix.toEuclideanLin_conjTranspose_eq_adjoint,
    ← Complex.ofReal_inv]
  rfl

/-- On complex coefficients viewed as real variables, the normalized Gram
applied to the residual coefficients is the squared-loss gradient. -/
theorem hasGradientAt_normalized_leastSquares (A : Matrix κ ι ℂ) (m : ℝ)
    (wStar w : EuclideanSpace ℂ ι) :
    HasGradientAt (fun u => ‖Matrix.toEuclideanLin A (u - wStar)‖ ^ 2 / (2 * m))
      (Matrix.toEuclideanLin (((m : ℂ)⁻¹) • (Aᴴ * A)) (w - wStar)) w := by
  let L := Matrix.toEuclideanLin A
  let Lr := L.toContinuousLinearMap.restrictScalars ℝ
  have happ (u : EuclideanSpace ℂ ι) : Lr u = L u := rfl
  have hD : HasFDerivAt (fun u => L (u - wStar)) Lr w := by
    simpa only [map_sub, happ] using (Lr.hasFDerivAt (x := w)).sub_const (L wStar)
  rw [hasGradientAt_iff_hasFDerivAt]
  convert hD.norm_sq.const_smul ((1 : ℝ) / (2 * m)) using 1
  · funext u
    simp only [Pi.smul_apply, smul_eq_mul]
    dsimp [L]
    ring
  · ext u
    rw [InnerProductSpace.toDual_apply_apply, normalized_gram_toEuclideanLin_apply,
      real_inner_smul_left]
    have hi : inner ℝ (LinearMap.adjoint L (L (w - wStar))) u =
        inner ℝ (L (w - wStar)) (L u) := by
      rw [real_inner_eq_re_inner ℂ, real_inner_eq_re_inner ℂ, LinearMap.adjoint_inner_left]
    rw [hi]
    simp only [smul_apply, ContinuousLinearMap.comp_apply, innerSL_apply_apply, smul_eq_mul, happ]
    ring

/-- A spectral bound on a self-adjoint Gram controls the Euclidean norm of the error operator. -/
theorem norm_one_sub_gram_le_of_spectrum [Nonempty ι] (G : Matrix ι ι ℂ)
    (hG : IsSelfAdjoint G) {E : ℝ} (h : ∀ z ∈ spectrum ℂ G, ‖1 - z‖ ≤ E) :
    ‖1 - G‖ ≤ E := by
  have hA : IsSelfAdjoint (1 - G) := by
    rw [isSelfAdjoint_iff, star_sub, star_one, hG.star_eq]
  obtain ⟨z, hz, hn⟩ := spectrum.exists_eNorm_eq_spectralRadius (1 - G)
  rw [eNorm_eq_nnNorm, hA.spectralRadius_eq_nnNorm] at hn
  have hnorm : ‖z‖ = ‖1 - G‖ := congrArg NNReal.toReal (ENNReal.coe_injective hn)
  have hz' : z ∈ ({1} : Set ℂ) - spectrum ℂ G := by
    rwa [spectrum.singleton_sub_eq, map_one]
  obtain ⟨u, hu, v, hv, rfl⟩ := Set.mem_sub.mp hz'
  rw [Set.mem_singleton_iff] at hu
  rw [← hnorm, hu]
  exact h v hv

/-- Applying a fixed Gram step repeatedly gives the geometric coefficient bound. -/
theorem norm_iterate_gramStep_sub_le (G : Matrix ι ι ℂ) {E : ℝ} (hG : ‖1 - G‖ ≤ E)
    (wStar w₀ : EuclideanSpace ℂ ι) (t : ℕ) :
    ‖(fun w => w - Matrix.toEuclideanLin G (w - wStar))^[t] w₀ - wStar‖ ≤
      E ^ t * ‖w₀ - wStar‖ := by
  have hstep (w : EuclideanSpace ℂ ι) :
      ‖w - Matrix.toEuclideanLin G (w - wStar) - wStar‖ ≤ E * ‖w - wStar‖ := by
    have he : w - Matrix.toEuclideanLin G (w - wStar) - wStar =
        Matrix.toEuclideanLin (1 - G) (w - wStar) := by
      rw [map_sub Matrix.toEuclideanLin, LinearMap.sub_apply,
        Matrix.toLpLin_one, LinearMap.id_apply]
      abel
    rw [he]
    exact (Matrix.l2_opNorm_mulVec (1 - G) (w - wStar)).trans
      (mul_le_mul_of_nonneg_right hG (norm_nonneg _))
  induction t with
  | zero => simp
  | succ t ht =>
    rw [Function.iterate_succ_apply', pow_succ']
    exact (hstep _).trans (by
      rw [mul_assoc]
      exact mul_le_mul_of_nonneg_left ht ((norm_nonneg _).trans hG))

/-- If the step error has norm less than one, every initial coefficient vector converges. -/
theorem tendsto_iterate_gramStep (G : Matrix ι ι ℂ) {E : ℝ} (hG : ‖1 - G‖ ≤ E)
    (hE : E < 1) (wStar w₀ : EuclideanSpace ℂ ι) :
    Tendsto (fun t : ℕ => (fun w => w - Matrix.toEuclideanLin G (w - wStar))^[t] w₀)
      atTop (𝓝 wStar) := by
  apply tendsto_iff_norm_sub_tendsto_zero.mpr
  refine squeeze_zero (fun _ => norm_nonneg _) (norm_iterate_gramStep_sub_le G hG wStar w₀) ?_
  simpa only [zero_mul] using
    (tendsto_pow_atTop_nhds_zero_of_lt_one ((norm_nonneg _).trans hG) hE).mul_const ‖w₀ - wStar‖

example := hasGradientAt_normalized_leastSquares (1 : Matrix (Fin 1) (Fin 1) ℂ) 1 0 0
example := norm_one_sub_gram_le_of_spectrum (1 : Matrix (Fin 1) (Fin 1) ℂ) (by simp [isSelfAdjoint_iff])
  (E := 0) (by simp [spectrum.one_eq])
example := tendsto_iterate_gramStep (1 : Matrix (Fin 1) (Fin 1) ℂ)
  (E := 0) (by simp) (by norm_num) 0 (WithLp.toLp 2 fun _ => 1)

end Transformer.Grokking.FiniteRecovery
