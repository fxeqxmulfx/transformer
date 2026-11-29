module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.CharacterGram
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.GramDescent
import Transformer.GRH

/-!
# Least-squares readout on unit prime numerators

The fixed character features are those of `FlatSpectrum.FeatureCodes.PoweredDivision`.
The real gradient of the sample squared error is the normal equation. The
character spectrum controls the error map of unit-step gradient descent.
-/

public section

open Filter Matrix
open scoped InnerProductSpace Matrix.Norms.L2Operator Pointwise Topology

namespace Transformer.Grokking.FiniteRecovery

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

local notation "Units97" => (ZMod 97)ˣ
local notation "Weights97" => EuclideanSpace ℂ (MulChar (ZMod 97) ℂ)

attribute [local instance] complexEuclideanRealInnerProductSpace

/-- The linear readout taking character coefficients to values on the prime sample. -/
@[expose] noncomputable def primeDivisionReadout97 (b : Units97) (x : ℝ) :
    Weights97 →ₗ[ℂ] EuclideanSpace ℂ (primeUnitNumerators97 x) :=
  Matrix.toEuclideanLin (primeDivisionCharacterMatrix97 b x)

/-- Squared loss divided by twice the sample size. The data labels are the
values of the target coefficients `wStar` on the prime sample. -/
@[expose] noncomputable def primeDivisionReadoutLoss97 (b : Units97) (x : ℝ)
    (wStar w : Weights97) : ℝ :=
  ‖primeDivisionReadout97 b x (w - wStar)‖ ^ 2 / (2 * (primeUnitNumerators97 x).card)

/-- A unit step using the empirical Gram operator on the coefficient error. -/
@[expose] noncomputable def primeDivisionReadoutStep97 (b : Units97) (x : ℝ)
    (wStar w : Weights97) : Weights97 :=
  w - Matrix.toEuclideanLin (primeDivisionCharacterGram97 b x) (w - wStar)

/-- The empirical Gram applies the readout and its adjoint, normalized by sample size. -/
theorem primeDivisionCharacterGram97_apply_eq_adjoint (b : Units97) (x : ℝ) (u : Weights97) :
    Matrix.toEuclideanLin (primeDivisionCharacterGram97 b x) u =
      ((↑((primeUnitNumerators97 x).card) : ℝ)⁻¹) •
        LinearMap.adjoint (primeDivisionReadout97 b x) (primeDivisionReadout97 b x u) := by
  simpa only [primeDivisionCharacterGram97, primeDivisionReadout97, Complex.ofReal_natCast]
    using normalized_gram_toEuclideanLin_apply (primeDivisionCharacterMatrix97 b x)
      (primeUnitNumerators97 x).card u

/-- The empirical Gram operator applied to the current coefficient error is the real gradient. -/
theorem primeDivisionReadoutLoss97_hasGradientAt (b : Units97) (x : ℝ)
    (wStar w : Weights97) :
    HasGradientAt (primeDivisionReadoutLoss97 b x wStar)
      (Matrix.toEuclideanLin (primeDivisionCharacterGram97 b x) (w - wStar)) w := by
  change HasGradientAt (fun u => ‖Matrix.toEuclideanLin (primeDivisionCharacterMatrix97 b x)
    (u - wStar)‖ ^ 2 / (2 * (primeUnitNumerators97 x).card)) _ w
  simpa only [primeDivisionCharacterGram97, Complex.ofReal_natCast] using
    hasGradientAt_normalized_leastSquares (primeDivisionCharacterMatrix97 b x)
      (primeUnitNumerators97 x).card wStar w

/-- The update is gradient descent on the sample loss with step size one. -/
theorem primeDivisionReadoutStep97_eq_sub_gradient (b : Units97) (x : ℝ)
    (wStar w : Weights97) :
    primeDivisionReadoutStep97 b x wStar w = w - gradient (primeDivisionReadoutLoss97 b x wStar) w := by
  rw [primeDivisionReadoutStep97, (primeDivisionReadoutLoss97_hasGradientAt b x wStar w).gradient]

/-- A label depending on the unit quotient is representable on the whole residue table. -/
theorem exists_primeDivisionReadout97_fits_label (b : Units97) (x : ℝ) (label : Units97 → ℂ) :
    ∃ w : Weights97,
      (∀ q : Units97, (∑ χ : MulChar (ZMod 97) ℂ, χ q * w χ) = label q) ∧
      ∀ a : primeUnitNumerators97 x, primeDivisionReadout97 b x w a = label (primeUnitQuotient97 b a) := by
  obtain ⟨w, hw⟩ := exists_unitCharacterCoefficients97 label
  refine ⟨WithLp.toLp 2 w, hw, fun a => ?_⟩
  simpa only [primeDivisionReadout97, Matrix.toLpLin_apply, Matrix.mulVec, dotProduct,
    primeDivisionCharacterMatrix97, WithLp.ofLp_toLp] using hw (primeUnitQuotient97 b a)

private theorem isSelfAdjoint_primeDivisionCharacterGram97 (b : Units97) (x : ℝ) :
    IsSelfAdjoint (primeDivisionCharacterGram97 b x) := by
  rw [isSelfAdjoint_iff, Matrix.star_eq_conjTranspose, primeDivisionCharacterGram97,
    Matrix.conjTranspose_smul, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]
  simp

/-- In the Euclidean operator norm the step error is bounded by the worst relative class error. -/
theorem norm_one_sub_primeDivisionCharacterGram97_le (b : Units97) (x : ℝ) :
    ‖1 - primeDivisionCharacterGram97 b x‖ ≤ primeDivisionRelativeError97 b x := by
  apply norm_one_sub_gram_le_of_spectrum _ (isSelfAdjoint_primeDivisionCharacterGram97 b x)
  intro v hv
  obtain ⟨q, rfl⟩ := (mem_spectrum_primeDivisionCharacterGram97_iff b x v).mp hv
  rw [← Complex.ofReal_one, ← Complex.ofReal_sub, Complex.norm_real,
    Real.norm_eq_abs, abs_sub_comm]
  exact abs_primeDivisionFrequency97_le b q x

/-- The Euclidean coefficient error after `t` steps is at most `ε^t` times
its initial value, where `ε` is the worst relative prime quotient error. -/
theorem norm_primeDivisionReadout97_iterate_sub_le (b : Units97) (x : ℝ)
    (wStar w₀ : Weights97) (t : ℕ) :
    ‖(primeDivisionReadoutStep97 b x wStar)^[t] w₀ - wStar‖ ≤
      primeDivisionRelativeError97 b x ^ t * ‖w₀ - wStar‖ := by
  exact norm_iterate_gramStep_sub_le _ (norm_one_sub_primeDivisionCharacterGram97_le b x) wStar w₀ t

/-- At relative error below one the interpolating coefficients are the unique
zero-loss coefficients, provided the sample includes the prime 2. -/
theorem primeDivisionReadoutLoss97_eq_zero_iff (b : Units97) {x : ℝ}
    (hx : 2 ≤ x) (hε : primeDivisionRelativeError97 b x < 1) (wStar w : Weights97) :
    primeDivisionReadoutLoss97 b x wStar w = 0 ↔ w = wStar := by
  constructor
  · intro hl
    have hcard : (0 : ℝ) < (primeUnitNumerators97 x).card :=
      Nat.cast_pos.mpr (primeUnitNumerators97_card_pos hx)
    have hpow : ‖primeDivisionReadout97 b x (w - wStar)‖ ^ 2 = 0 := by
      rw [primeDivisionReadoutLoss97] at hl
      exact (div_eq_zero_iff.mp hl).resolve_right (by positivity)
    have hval : primeDivisionReadout97 b x (w - wStar) = 0 := norm_eq_zero.mp (sq_eq_zero_iff.mp hpow)
    have hstep : primeDivisionReadoutStep97 b x wStar w = w := by
      simp only [primeDivisionReadoutStep97, primeDivisionCharacterGram97_apply_eq_adjoint, hval, map_zero,
        smul_zero, sub_zero]
    have hb := norm_primeDivisionReadout97_iterate_sub_le b x wStar w 1
    rw [Function.iterate_one, hstep, pow_one] at hb
    by_contra hne
    have hpos := norm_pos_iff.mpr (sub_ne_zero.mpr hne)
    have hlt := mul_lt_mul_of_pos_right hε hpos
    linarith only [hb, hlt]
  · rintro rfl
    simp [primeDivisionReadoutLoss97]

/-- GRH gives convergence of gradient descent for every sufficiently large cutoff,
uniformly over all unit denominators and all initial and target coefficients. -/
theorem eventually_primeDivisionReadout97_converges_of_grh (grh : DirichletLZerosOnLine) :
    ∀ᶠ x : ℝ in atTop, ∀ (b : Units97) (wStar w₀ : Weights97),
      Tendsto (fun t : ℕ => (primeDivisionReadoutStep97 b x wStar)^[t] w₀) atTop (𝓝 wStar) := by
  refine (eventually_primeDivisionRelativeError97_lt_of_grh grh zero_lt_one).mono
    fun x hx b wStar w₀ => ?_
  exact tendsto_iterate_gramStep _ (norm_one_sub_primeDivisionCharacterGram97_le b x) (hx b) wStar w₀

example := primeDivisionReadoutStep97_eq_sub_gradient 1 97 0 0
example := norm_primeDivisionReadout97_iterate_sub_le 1 97 0 0 10
example := eventually_primeDivisionReadout97_converges_of_grh Transformer.GRH.LFunction_eq_zero_re

end Transformer.Grokking.FiniteRecovery
