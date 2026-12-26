module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersCurvature
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSecondOrder

/-!
# AdamW on some of the coordinates of a loss

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`, for the update, which treats
each number by itself; `review/flat_spectrum.md`, item WD20, for the coordinates of a pair of complex
factors. The statements are not there.

A model with fewer weights is often a larger one in which some weights are held at `0`: real factors
are complex ones without imaginary parts. `restrictedLoss loss keep` is the loss of the larger model
at the point that has the given numbers at the places `keep` and `0` elsewhere (`widen`). Then

* its gradient is that of the larger model, read at the kept places (`lossField_restrictedLoss`);
* its second-order form at a limit of AdamW is the form of the larger model along the widened
  directions (`penalizedCurvature_restrictedLoss`).

The larger model need not be at a limit of its own AdamW: at the places that are left out its
gradient may be anything. So a theorem about limits of the larger model says nothing here unless it
uses the kept places only.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Filter Topology
open Transformer.Grokking.Protocol.AdamConvergence

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- The point that has the numbers `point` at the places `keep` and `0` elsewhere. -/
noncomputable def widen (keep : ι ↪ κ) (point : ι → ℝ) : κ → ℝ :=
  Function.extend keep point 0

omit [Fintype ι] [Fintype κ] in
lemma widen_keep (keep : ι ↪ κ) (point : ι → ℝ) (place : ι) :
    widen keep point (keep place) = point place :=
  keep.injective.extend_apply point 0 place

omit [Fintype ι] [Fintype κ] in
lemma widen_of_notMem (keep : ι ↪ κ) (point : ι → ℝ) {place : κ}
    (outside : ∀ kept, keep kept ≠ place) : widen keep point place = 0 :=
  Function.extend_apply' _ _ _ fun ⟨kept, same⟩ => outside kept same

/-- A sum against a widened point is a sum over the kept places. -/
lemma sum_mul_widen (keep : ι ↪ κ) (value : κ → ℝ) (point : ι → ℝ) :
    ∑ place, value place * widen keep point place = ∑ place, value (keep place) * point place := by
  classical
  rw [← Finset.sum_subset (Finset.subset_univ (Finset.univ.map keep)), Finset.sum_map]
  · simp only [widen_keep]
  · intro place _ outside
    rw [widen_of_notMem keep point fun kept same =>
      outside (Finset.mem_map.2 ⟨kept, Finset.mem_univ kept, same⟩), mul_zero]

/-- The widening as a continuous linear map of Euclidean spaces. -/
noncomputable def widenLinear (keep : ι ↪ κ) : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ κ :=
  LinearMap.toContinuousLinearMap ((WithLp.linearEquiv 2 ℝ (κ → ℝ)).symm.toLinearMap ∘ₗ
    Function.ExtendByZero.linearMap ℝ ℝ keep ∘ₗ (WithLp.linearEquiv 2 ℝ (ι → ℝ)).toLinearMap)

lemma widenLinear_apply (keep : ι ↪ κ) (point : EuclideanSpace ℝ ι) :
    widenLinear keep point = WithLp.toLp 2 (widen keep (WithLp.ofLp point)) := rfl

/-- The loss of the larger model at the widened point. -/
noncomputable def restrictedLoss (loss : EuclideanSpace ℝ κ → ℝ) (keep : ι ↪ κ)
    (point : EuclideanSpace ℝ ι) : ℝ :=
  loss (WithLp.toLp 2 (widen keep (WithLp.ofLp point)))

theorem analyticAt_restrictedLoss {loss : EuclideanSpace ℝ κ → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (keep : ι ↪ κ) (point : EuclideanSpace ℝ ι) :
    AnalyticAt ℝ (restrictedLoss loss keep) point :=
  (analytic (widenLinear keep point)).comp ((widenLinear keep).analyticAt point)

/-- **The gradient of a restricted loss** is the gradient of the loss at the kept places. -/
theorem lossField_restrictedLoss {loss : EuclideanSpace ℝ κ → ℝ} (smooth : Differentiable ℝ loss)
    (keep : ι ↪ κ) (point : ι → ℝ) (place : ι) :
    lossField (restrictedLoss loss keep) point place =
      lossField loss (widen keep point) (keep place) := by
  have inner := (smooth (WithLp.toLp 2 (widen keep point))).hasGradientAt.hasFDerivAt.comp
    (WithLp.toLp 2 point) (widenLinear keep).hasFDerivAt
  have gradient_eq : HasGradientAt (restrictedLoss loss keep) (WithLp.toLp 2 fun kept =>
      lossField loss (widen keep point) (keep kept)) (WithLp.toLp 2 point) := by
    rw [hasGradientAt_iff_hasFDerivAt]
    refine inner.congr_fderiv (ContinuousLinearMap.ext fun direction => ?_)
    rw [ContinuousLinearMap.comp_apply, InnerProductSpace.toDual_apply_apply,
      InnerProductSpace.toDual_apply_apply, widenLinear_apply, PiLp.inner_apply, PiLp.inner_apply]
    simp only [RCLike.inner_apply, conj_trivial, mul_comm (widen keep _ _),
      mul_comm (direction _)]
    exact sum_mul_widen keep _ _
  rw [lossField, gradient_eq.gradient]

/-- **The second-order form of a restricted loss** is the form of the loss along the widened
direction. -/
theorem penalizedCurvature_restrictedLoss {loss : EuclideanSpace ℝ κ → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (keep : ι ↪ κ) (eps decay : ℝ)
    (point direction : ι → ℝ) :
    penalizedCurvature (lossField (restrictedLoss loss keep)) eps decay point direction =
      penalizedCurvature (lossField loss) eps decay (widen keep point) (widen keep direction) := by
  have smooth : Differentiable ℝ loss := fun point => (analytic point).differentiableAt
  have field_eq : lossField (restrictedLoss loss keep) = fun point place =>
      lossField loss (widen keep point) (keep place) := by
    funext point place
    exact lossField_restrictedLoss smooth keep point place
  let through : (ι → ℝ) →L[ℝ] (κ → ℝ) :=
    LinearMap.toContinuousLinearMap (Function.ExtendByZero.linearMap ℝ ℝ keep)
  have through_apply (point : ι → ℝ) : through point = widen keep point := rfl
  have derivative := ((contDiff_lossField analytic).differentiable one_ne_zero
    (widen keep point)).hasFDerivAt
  rw [← through_apply] at derivative
  have chain := derivative.comp point through.hasFDerivAt
  have coordinate (place : ι) :
      fderiv ℝ (lossField (restrictedLoss loss keep)) point direction place =
        fderiv ℝ (lossField loss) (widen keep point) (widen keep direction) (keep place) := by
    have kept : HasFDerivAt (lossField (restrictedLoss loss keep))
        (ContinuousLinearMap.pi fun place => (ContinuousLinearMap.proj (R := ℝ)
          (φ := fun _ : κ => ℝ) (keep place)).comp ((fderiv ℝ (lossField loss) (through point)).comp
            through)) point := by
      rw [field_eq]
      exact hasFDerivAt_pi.2 fun place =>
        (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : κ => ℝ) (keep place)).hasFDerivAt.comp
          point chain
    rw [kept.fderiv]
    rfl
  rw [penalizedCurvature, penalizedCurvature]
  simp only [coordinate]
  simp only [field_eq]
  congr 1
  · exact (sum_mul_widen keep _ _).symm
  · congr 1
    have squares (place : κ) : widen keep direction place ^ 2 =
        widen keep direction place * widen keep direction place := sq _
    simp only [squares, ← mul_assoc]
    rw [sum_mul_widen]
    simp only [widen_keep, sq, mul_assoc]

/-! The witnesses: the loss `(x₀ x₁ - 1)²` with the second coordinate held at `0`. -/

example := lossField_restrictedLoss (fun point => (analyticAt_product_loss point).differentiableAt)
  (Fin.castLEEmb (by norm_num : 1 ≤ 2)) ![3] 0

example := penalizedCurvature_restrictedLoss analyticAt_product_loss
  (Fin.castLEEmb (by norm_num : 1 ≤ 2)) 1 1 ![3] ![1]

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
