module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.CharacterGram
public import Mathlib.Analysis.CStarAlgebra.Matrix
public import Mathlib.Analysis.Calculus.Gradient.Basic
import Mathlib.Analysis.CStarAlgebra.Spectrum
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.Normed.Algebra.GelfandFormula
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

noncomputable local instance : InnerProductSpace ℝ Weights97 :=
  InnerProductSpace.complexToReal

noncomputable local instance (x : ℝ) : InnerProductSpace ℝ
    (EuclideanSpace ℂ (primeUnitNumerators97 x)) := InnerProductSpace.complexToReal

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

private theorem gram_apply_eq_adjoint (b : Units97) (x : ℝ) (u : Weights97) :
    Matrix.toEuclideanLin (primeDivisionCharacterGram97 b x) u =
      ((↑((primeUnitNumerators97 x).card) : ℝ)⁻¹) •
        LinearMap.adjoint (primeDivisionReadout97 b x) (primeDivisionReadout97 b x u) := by
  rw [primeDivisionCharacterGram97, map_smul, LinearMap.smul_apply,
    Matrix.toLpLin_mul 2 2 2, LinearMap.comp_apply,
    Matrix.toEuclideanLin_conjTranspose_eq_adjoint, primeDivisionReadout97]
  rw [← Complex.ofReal_natCast, ← Complex.ofReal_inv]
  rfl

/-- The empirical Gram operator applied to the current coefficient error is the real gradient. -/
theorem primeDivisionReadoutLoss97_hasGradientAt (b : Units97) (x : ℝ)
    (wStar w : Weights97) :
    HasGradientAt (primeDivisionReadoutLoss97 b x wStar)
      (Matrix.toEuclideanLin (primeDivisionCharacterGram97 b x) (w - wStar)) w := by
  let A := primeDivisionReadout97 b x
  let Ar := A.toContinuousLinearMap.restrictScalars ℝ
  let m : ℝ := (primeUnitNumerators97 x).card
  have happ (u : Weights97) : Ar u = A u := rfl
  have hD : HasFDerivAt (fun u => A (u - wStar)) Ar w := by
    simpa only [map_sub, happ] using (Ar.hasFDerivAt (x := w)).sub_const (A wStar)
  rw [hasGradientAt_iff_hasFDerivAt]
  convert hD.norm_sq.const_smul ((1 : ℝ) / (2 * m)) using 1
  · funext u
    simp only [primeDivisionReadoutLoss97, Pi.smul_apply, smul_eq_mul]
    dsimp [A, m]
    ring
  · ext u
    rw [InnerProductSpace.toDual_apply_apply, gram_apply_eq_adjoint,
      real_inner_smul_left]
    have hi : inner ℝ (LinearMap.adjoint A (A (w - wStar))) u =
        inner ℝ (A (w - wStar)) (A u) := by
      rw [real_inner_eq_re_inner ℂ, real_inner_eq_re_inner ℂ, LinearMap.adjoint_inner_left]
    rw [hi]
    simp only [smul_apply, ContinuousLinearMap.comp_apply, innerSL_apply_apply,
      smul_eq_mul, happ]
    ring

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
  let G := primeDivisionCharacterGram97 b x
  have hA : IsSelfAdjoint (1 - G) := by
    rw [isSelfAdjoint_iff, star_sub, star_one, (isSelfAdjoint_primeDivisionCharacterGram97 b x).star_eq]
  obtain ⟨z, hz, hn⟩ := spectrum.exists_eNorm_eq_spectralRadius (1 - G)
  rw [eNorm_eq_nnNorm, hA.spectralRadius_eq_nnNorm] at hn
  have hnorm : ‖z‖ = ‖1 - G‖ := congrArg NNReal.toReal (ENNReal.coe_injective hn)
  have hz' : z ∈ ({1} : Set ℂ) - spectrum ℂ G := by
    rwa [spectrum.singleton_sub_eq, map_one]
  obtain ⟨u, hu, v, hv, he⟩ := Set.mem_sub.mp hz'
  obtain ⟨q, rfl⟩ := (mem_spectrum_primeDivisionCharacterGram97_iff b x v).mp hv
  rw [Set.mem_singleton_iff] at hu
  rw [← hnorm, ← he, hu, ← Complex.ofReal_one, ← Complex.ofReal_sub, Complex.norm_real,
    Real.norm_eq_abs, abs_sub_comm]
  exact abs_primeDivisionFrequency97_le b q x

/-- The Euclidean coefficient error after `t` steps is at most `ε^t` times
its initial value, where `ε` is the worst relative prime quotient error. -/
theorem norm_primeDivisionReadout97_iterate_sub_le (b : Units97) (x : ℝ)
    (wStar w₀ : Weights97) (t : ℕ) :
    ‖(primeDivisionReadoutStep97 b x wStar)^[t] w₀ - wStar‖ ≤
      primeDivisionRelativeError97 b x ^ t * ‖w₀ - wStar‖ := by
  let G := primeDivisionCharacterGram97 b x
  have hstep (w : Weights97) :
      ‖primeDivisionReadoutStep97 b x wStar w - wStar‖ ≤
        primeDivisionRelativeError97 b x * ‖w - wStar‖ := by
    have he : primeDivisionReadoutStep97 b x wStar w - wStar =
        Matrix.toEuclideanLin (1 - G) (w - wStar) := by
      rw [primeDivisionReadoutStep97, map_sub Matrix.toEuclideanLin, LinearMap.sub_apply,
        Matrix.toLpLin_one, LinearMap.id_apply]
      dsimp [G]
      abel
    rw [he]
    exact (Matrix.l2_opNorm_mulVec (1 - G) (w - wStar)).trans
      (mul_le_mul_of_nonneg_right (norm_one_sub_primeDivisionCharacterGram97_le b x) (norm_nonneg _))
  have hε : 0 ≤ primeDivisionRelativeError97 b x :=
    (norm_nonneg _).trans (norm_one_sub_primeDivisionCharacterGram97_le b x)
  induction t with
  | zero => simp
  | succ t ht =>
    rw [Function.iterate_succ_apply', pow_succ']
    exact (hstep _).trans (by
      rw [mul_assoc]
      exact mul_le_mul_of_nonneg_left ht hε)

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
      simp only [primeDivisionReadoutStep97, gram_apply_eq_adjoint, hval, map_zero,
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
  have hε : 0 ≤ primeDivisionRelativeError97 b x :=
    (norm_nonneg _).trans (norm_one_sub_primeDivisionCharacterGram97_le b x)
  apply tendsto_iff_norm_sub_tendsto_zero.mpr
  refine squeeze_zero (fun _ => norm_nonneg _) (norm_primeDivisionReadout97_iterate_sub_le b x wStar w₀) ?_
  simpa only [zero_mul] using
    (tendsto_pow_atTop_nhds_zero_of_lt_one hε (hx b)).mul_const ‖w₀ - wStar‖

example := primeDivisionReadoutStep97_eq_sub_gradient 1 97 0 0
example := norm_primeDivisionReadout97_iterate_sub_le 1 97 0 0 10
example := eventually_primeDivisionReadout97_converges_of_grh Transformer.GRH.LFunction_eq_zero_re

end Transformer.Grokking.FiniteRecovery
