module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.BatchGram
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.GramDescent

/-!
# Least-squares readout on a fixed prime batch

Duplicate observations remain separate rows. The spectrum of the resulting
Gram determines the geometric rate of full-batch gradient descent.
-/

public section

open Filter Matrix
open scoped Matrix.Norms.L2Operator Topology

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local notation "Weights97" => EuclideanSpace ℂ (MulChar (ZMod 97) ℂ)

attribute [local instance] complexEuclideanRealInnerProductSpace

/-- The squared loss against realizable character labels, normalized by twice the batch size. -/
@[expose] noncomputable def primeDivisionBatchLoss97 {m : ℕ}
    (batch : Fin m → Units97) (wStar w : Weights97) : ℝ :=
  ‖Matrix.toEuclideanLin (primeDivisionBatchCharacterMatrix97 batch) (w - wStar)‖ ^ 2 / (2 * m)

/-- One gradient step on a fixed batch, with step size one. -/
@[expose] noncomputable def primeDivisionBatchStep97 {m : ℕ}
    (batch : Fin m → Units97) (wStar w : Weights97) : Weights97 :=
  w - Matrix.toEuclideanLin (primeDivisionBatchGram97 batch) (w - wStar)

/-- The Gram step is gradient descent on the normalized batch loss. -/
theorem primeDivisionBatchStep97_eq_sub_gradient {m : ℕ}
    (batch : Fin m → Units97) (wStar w : Weights97) :
    primeDivisionBatchStep97 batch wStar w = w - gradient (primeDivisionBatchLoss97 batch wStar) w := by
  have h : HasGradientAt (primeDivisionBatchLoss97 batch wStar)
      (Matrix.toEuclideanLin (primeDivisionBatchGram97 batch) (w - wStar)) w := by
    rw [primeDivisionBatchGram97_eq_gram]
    change HasGradientAt (fun u => ‖Matrix.toEuclideanLin (primeDivisionBatchCharacterMatrix97 batch)
      (u - wStar)‖ ^ 2 / (2 * m)) _ w
    simpa only [Complex.ofReal_natCast] using
      hasGradientAt_normalized_leastSquares (primeDivisionBatchCharacterMatrix97 batch) (m : ℝ) wStar w
  rw [primeDivisionBatchStep97, h.gradient]

private theorem norm_one_sub_primeDivisionBatchGram97_le {m : ℕ}
    (batch : Fin m → Units97) {E : ℝ}
    (h : ∀ z ∈ spectrum ℂ (primeDivisionBatchGram97 batch), z.im = 0 ∧ |z.re - 1| ≤ E) :
    ‖1 - primeDivisionBatchGram97 batch‖ ≤ E := by
  have hG : IsSelfAdjoint (primeDivisionBatchGram97 batch) := by
    rw [isSelfAdjoint_iff, Matrix.star_eq_conjTranspose, primeDivisionBatchGram97_eq_gram]
    dsimp only
    rw [Matrix.conjTranspose_smul, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]
    simp
  refine norm_one_sub_gram_le_of_spectrum _ hG fun z hz => ?_
  obtain ⟨hreal, hdist⟩ := h z hz
  have hz' : z = (z.re : ℂ) := Complex.ext (by simp) (by simpa using hreal)
  calc
    ‖1 - z‖ = ‖(↑(1 - z.re) : ℂ)‖ := by rw [Complex.ofReal_sub, Complex.ofReal_one, ← hz']
    _ ≤ E := by rwa [Complex.norm_real, Real.norm_eq_abs, abs_sub_comm]

/-- Every batch in the spectral interval gives this geometric error bound. -/
theorem norm_primeDivisionBatchStep97_iterate_sub_le {m : ℕ}
    (batch : Fin m → Units97) {E : ℝ}
    (h : ∀ z ∈ spectrum ℂ (primeDivisionBatchGram97 batch), z.im = 0 ∧ |z.re - 1| ≤ E)
    (wStar w₀ : Weights97) (t : ℕ) :
    ‖(primeDivisionBatchStep97 batch wStar)^[t] w₀ - wStar‖ ≤ E ^ t * ‖w₀ - wStar‖ :=
  norm_iterate_gramStep_sub_le _ (norm_one_sub_primeDivisionBatchGram97_le batch h) wStar w₀ t

/-- When the spectral radius of the error step is below one, the iterates
converge to the realizable target from every initialization. -/
theorem tendsto_primeDivisionBatchStep97 {m : ℕ}
    (batch : Fin m → Units97) {E : ℝ}
    (h : ∀ z ∈ spectrum ℂ (primeDivisionBatchGram97 batch), z.im = 0 ∧ |z.re - 1| ≤ E)
    (hE : E < 1) (wStar w₀ : Weights97) :
    Tendsto (fun t : ℕ => (primeDivisionBatchStep97 batch wStar)^[t] w₀) atTop (𝓝 wStar) :=
  tendsto_iterate_gramStep _ (norm_one_sub_primeDivisionBatchGram97_le batch h) hE wStar w₀

example := primeDivisionBatchStep97_eq_sub_gradient (m := 1) (fun _ => 1) 0 0

end Transformer.Grokking.FiniteRecovery
