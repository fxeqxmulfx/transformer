module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.Readout
import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
import Transformer.GRH

/-!
# Stability under noise in the prime-division labels

Projection treats the noisy least-squares problem in observation space.
The least eigenvalue bound from the character Gram then controls the
coefficient displacement, including for deterministic label noise.
-/

public section

open Filter Matrix
open scoped InnerProductSpace Matrix.Norms.L2Operator Topology

namespace Transformer.Grokking.FiniteRecovery

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩
local notation "Units97" => (ZMod 97)ˣ
local notation "Weights97" => EuclideanSpace ℂ (MulChar (ZMod 97) ℂ)
local notation "Labels97" x => EuclideanSpace ℂ (primeUnitNumerators97 x)

noncomputable local instance : InnerProductSpace ℝ Weights97 := InnerProductSpace.complexToReal
noncomputable local instance (x : ℝ) : InnerProductSpace ℝ (Labels97 x) :=
  InnerProductSpace.complexToReal

/-- The lower singular-value bound of the unnormalized readout matrix. -/
theorem sqrt_mul_norm_le_primeDivisionReadout97 (b : Units97) {x : ℝ} (hx : 2 ≤ x)
    (hε : primeDivisionRelativeError97 b x < 1) (u : Weights97) :
    Real.sqrt ((primeUnitNumerators97 x).card * (1 - primeDivisionRelativeError97 b x)) * ‖u‖ ≤
      ‖primeDivisionReadout97 b x u‖ := by
  let A := primeDivisionReadout97 b x
  let G := primeDivisionCharacterGram97 b x
  let M : ℝ := (primeUnitNumerators97 x).card
  let e := primeDivisionRelativeError97 b x
  have hM : 0 < M := Nat.cast_pos.mpr (primeUnitNumerators97_card_pos hx)
  have hcoef : 0 ≤ M * (1 - e) := mul_nonneg hM.le (sub_nonneg.mpr hε.le)
  have hG : ⟪Matrix.toEuclideanLin G u, u⟫_ℝ = ‖A u‖ ^ 2 / M := by
    dsimp only [G]
    rw [primeDivisionCharacterGram97_apply_eq_adjoint, real_inner_smul_left]
    change M⁻¹ * ⟪LinearMap.adjoint A (A u), u⟫_ℝ = _
    rw [real_inner_eq_re_inner ℂ, LinearMap.adjoint_inner_left, ← real_inner_eq_re_inner ℂ,
      real_inner_self_eq_norm_sq, div_eq_mul_inv, mul_comm]
  have hsub : (Matrix.toEuclideanLin (1 - G)) u = u - Matrix.toEuclideanLin G u := by
    rw [map_sub Matrix.toEuclideanLin, LinearMap.sub_apply, Matrix.toLpLin_one, LinearMap.id_apply]
  have hN : ‖Matrix.toEuclideanLin (1 - G) u‖ ≤ e * ‖u‖ :=
    (Matrix.l2_opNorm_mulVec (1 - G) u).trans
      (mul_le_mul_of_nonneg_right (norm_one_sub_primeDivisionCharacterGram97_le b x) (norm_nonneg _))
  have hI : ⟪Matrix.toEuclideanLin (1 - G) u, u⟫_ℝ ≤ e * ‖u‖ ^ 2 := by
    calc
      _ ≤ ‖Matrix.toEuclideanLin (1 - G) u‖ * ‖u‖ := real_inner_le_norm _ _
      _ ≤ (e * ‖u‖) * ‖u‖ := mul_le_mul_of_nonneg_right hN (norm_nonneg _)
      _ = _ := by ring
  rw [hsub, inner_sub_left, real_inner_self_eq_norm_sq, hG] at hI
  apply (sq_le_sq₀ (by positivity) (norm_nonneg _)).mp
  rw [mul_pow, Real.sq_sqrt hcoef]
  have hb : (1 - e) * ‖u‖ ^ 2 ≤ ‖A u‖ ^ 2 / M := by linarith only [hI]
  calc
    _ = ((1 - e) * ‖u‖ ^ 2) * M := by ring
    _ ≤ _ := (le_div_iff₀ hM).mp hb

private theorem injective_primeDivisionReadout97 (b : Units97) {x : ℝ} (hx : 2 ≤ x)
    (hε : primeDivisionRelativeError97 b x < 1) :
    Function.Injective (primeDivisionReadout97 b x) := by
  intro u v huv
  have h := sqrt_mul_norm_le_primeDivisionReadout97 b hx hε (u - v)
  rw [map_sub, huv, sub_self, norm_zero] at h
  have hm : (0 : ℝ) < (primeUnitNumerators97 x).card :=
    Nat.cast_pos.mpr (primeUnitNumerators97_card_pos hx)
  have hc := Real.sqrt_pos.2 (mul_pos hm (sub_pos.mpr hε))
  by_contra hne
  exact (not_lt_of_ge h) (mul_pos hc (norm_pos_iff.mpr (sub_ne_zero.mpr hne)))

/-- A unique least-squares fit to (Vw_* + e) exists. Its displacement from
`wStar` is at most `‖e‖ / √(M(1 - ε))`, with no distribution assumed for the noise. -/
theorem existsUnique_primeDivisionReadout97_noisy_leastSquares (b : Units97)
    {x : ℝ} (hx : 2 ≤ x) (hε : primeDivisionRelativeError97 b x < 1)
    (wStar : Weights97) (noise : Labels97 x) :
    let residual (w : Weights97) := ‖primeDivisionReadout97 b x w - (primeDivisionReadout97 b x wStar + noise)‖
    ∃ wHat : Weights97,
      (∀ w, residual wHat ≤ residual w) ∧
      (∀ w, residual w ≤ residual wHat → w = wHat) ∧
      ‖wHat - wStar‖ ≤ ‖noise‖ / Real.sqrt
        ((primeUnitNumerators97 x).card * (1 - primeDivisionRelativeError97 b x)) := by
  let A := primeDivisionReadout97 b x
  let K := LinearMap.range A
  let p := K.starProjection noise
  let y := A wStar + noise
  have hp : p ∈ K := K.starProjection_apply_mem noise
  obtain ⟨u, hu⟩ := hp
  let wHat := wStar + u
  have hHat : A wHat = A wStar + p := by dsimp [wHat]; rw [map_add, hu]
  have hres (w : Weights97) : ‖A w - y‖ ^ 2 = ‖noise - p‖ ^ 2 + ‖p - A (w - wStar)‖ ^ 2 := by
    have hz : p - A (w - wStar) ∈ K := K.sub_mem (K.starProjection_apply_mem _) ⟨_, rfl⟩
    have ho := K.starProjection_inner_eq_zero noise (p - A (w - wStar)) hz
    have h := norm_add_sq_eq_norm_sq_add_norm_sq_of_inner_eq_zero
      (𝕜 := ℂ) (noise - p) (p - A (w - wStar)) ho
    have he : noise - p + (p - A (w - wStar)) = -(A w - y) := by
      dsimp [y]
      rw [map_sub]
      abel
    rw [he, norm_neg] at h
    simpa only [pow_two] using h
  have hzero : p - A (wHat - wStar) = 0 := by rw [map_sub, hHat]; abel
  have hHatN : ‖A wHat - y‖ ^ 2 = ‖noise - p‖ ^ 2 := by rw [hres wHat, hzero]; simp
  have hM : (0 : ℝ) < (primeUnitNumerators97 x).card :=
    Nat.cast_pos.mpr (primeUnitNumerators97_card_pos hx)
  have hcoef := Real.sqrt_pos.2 (mul_pos hM (sub_pos.mpr hε))
  refine ⟨wHat, fun w => ?_, fun w hmin => ?_, ?_⟩
  · apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    change ‖A wHat - y‖ ^ 2 ≤ ‖A w - y‖ ^ 2
    rw [hHatN, hres]
    exact le_add_of_nonneg_right (sq_nonneg _)
  · change ‖A w - y‖ ≤ ‖A wHat - y‖ at hmin
    have hs := (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).2 hmin
    rw [hHatN, hres] at hs
    have hdiff : p - A (w - wStar) = 0 := norm_eq_zero.mp (sq_eq_zero_iff.mp (by
      linarith [sq_nonneg ‖p - A (w - wStar)‖]))
    apply injective_primeDivisionReadout97 b hx hε
    change A w = A wHat
    rw [map_sub, sub_eq_zero] at hdiff
    rw [hHat, hdiff]
    abel
  · apply (le_div_iff₀ hcoef).mpr
    rw [mul_comm]
    refine (sqrt_mul_norm_le_primeDivisionReadout97 b hx hε _).trans ?_
    change ‖A (wHat - wStar)‖ ≤ ‖noise‖
    rw [map_sub, hHat, add_sub_cancel_left]
    exact K.norm_orthogonalProjectionOnto_apply_le noise

/-- GRH ensures the noisy least-squares guarantee for all sufficiently large
prime cutoffs and all unit denominators. -/
theorem eventually_existsUnique_primeDivisionReadout97_noisy_leastSquares_of_grh
    (grh : DirichletLZerosOnLine) :
    ∀ᶠ x : ℝ in atTop, ∀ (b : Units97) (wStar : Weights97) (noise : Labels97 x),
      let residual (w : Weights97) := ‖primeDivisionReadout97 b x w - (primeDivisionReadout97 b x wStar + noise)‖
      ∃ wHat : Weights97,
        (∀ w, residual wHat ≤ residual w) ∧
        (∀ w, residual w ≤ residual wHat → w = wHat) ∧
        ‖wHat - wStar‖ ≤ ‖noise‖ / Real.sqrt
          ((primeUnitNumerators97 x).card * (1 - primeDivisionRelativeError97 b x)) := by
  filter_upwards [eventually_ge_atTop (2 : ℝ),
    eventually_primeDivisionRelativeError97_lt_of_grh grh zero_lt_one] with x hx h b wStar noise
  exact existsUnique_primeDivisionReadout97_noisy_leastSquares b hx (h b) wStar noise

example := eventually_existsUnique_primeDivisionReadout97_noisy_leastSquares_of_grh
  Transformer.GRH.LFunction_eq_zero_re

end Transformer.Grokking.FiniteRecovery
