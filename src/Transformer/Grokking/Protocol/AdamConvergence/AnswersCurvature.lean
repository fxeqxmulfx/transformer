module

public import Mathlib.Analysis.Calculus.Deriv.Prod
public import Transformer.Grokking.FlatSpectrum.Training.AdamRunCritical

/-!
# The second-order form of the penalized loss of AdamW

Source: `review/flat_spectrum.md`, items WD13, WD17 and WD20. A limit `point` of full-batch AdamW
satisfies `decay · point i = -g i / (|g i| + ε)`, which makes it a critical point of
`loss + ε Σ h` for the penalty `h` of item WD17. The second derivative of that function along a
direction `d` is `⟨Dg(point) d, d⟩ + ε Σ h''(point i) d i²`, and at a limit
`ε h''(point i) = ε decay / (1 - decay |point i|)² = decay (|g i| + ε)² / ε`
(`decay_mul_sq_div_eq`). `penalizedCurvature` is this form, written with the field `g` alone. That
it is the second derivative at such a point is proved in `AnswersSecondDerivative`
(`hasDerivAt_deriv_penalizedLoss`); at a point without the identity it need not be.

For the factors `(U, V)` of a matrix and the field `pairField G` of item WD20, take a direction
`(A, B)` with `A Vᴴ = 0` and `U Bᴴ = 0`. The product along it is `U Vᴴ + t² A Bᴴ`, so the first
part of the form is `2 ⟨G(U Vᴴ), A Bᴴ⟩` (`sum_fderiv_pairField_mul`). Directions of this kind
exist when the stacked factors have a kernel: `A = a zᴴ` and `B = b zᴴ` with `U z = V z = 0`
(used in `neg_pairing_le_of_curvature`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix Filter Topology
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

/-- **The second-order form of `loss + ε Σ h`** at a limit `point` of AdamW along `direction`, for
the gradient field `field` (`review/flat_spectrum.md`, item WD17): `⟨Dg d, d⟩` plus
`decay (|g i| + ε)² / ε · d i²` summed over the coordinates. Where
`decay · point i = -g i / (|g i| + ε)` it is the second derivative of `loss + ε Σ h` along
`direction` (`hasDerivAt_deriv_penalizedLoss`); elsewhere it need not be. -/
noncomputable def penalizedCurvature {ι : Type*} [Fintype ι] (field : (ι → ℝ) → ι → ℝ)
    (eps decay : ℝ) (point direction : ι → ℝ) : ℝ :=
  ∑ coordinate, fderiv ℝ field point direction coordinate * direction coordinate +
    decay * ∑ coordinate, (|field point coordinate| + eps) ^ 2 / eps * direction coordinate ^ 2

/-- **The weight of the form is the second derivative of the penalty**: where
`decay · x = -g / (|g| + ε)`, the weight `decay (|g| + ε)² / ε` is `ε decay / (1 - decay |x|)²`,
the derivative of `ε h'(x) = ε decay x / (1 - decay |x|)`. -/
theorem decay_mul_sq_div_eq {eps decay slope coordinate : ℝ} (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (limit : decay * coordinate = -(slope / (|slope| + eps))) :
    decay * ((|slope| + eps) ^ 2 / eps) = eps * decay / (1 - decay * |coordinate|) ^ 2 := by
  have denominator_pos : 0 < |slope| + eps := by positivity
  have size : decay * |coordinate| = |slope| / (|slope| + eps) := by
    have scaled := congrArg abs limit
    rwa [abs_mul, abs_of_pos decay_pos, abs_neg, abs_div,
      abs_of_pos denominator_pos] at scaled
  have room : 1 - decay * |coordinate| = eps / (|slope| + eps) := by
    rw [size]
    field_simp
    ring
  rw [room]
  field_simp

example := decay_mul_sq_div_eq (eps := 1) (decay := 1) (slope := -1) (coordinate := 1 / 2) one_pos
  one_pos (by norm_num)

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] {G : Matrix m n ℂ → Matrix m n ℂ}

/-- **The curvature of the loss along a direction that does not move the product to first order**
(`review/flat_spectrum.md`, items WD10 and WD20): if `A Vᴴ = 0` and `U Bᴴ = 0`, the derivative of
the field along `(A, B)`, paired with `(A, B)`, is `2 ⟨G(U Vᴴ), A Bᴴ⟩`. -/
theorem sum_fderiv_pairField_mul (continuous : Continuous G) {U A : Matrix m k ℂ}
    {V B : Matrix n k ℂ} (smooth : DifferentiableAt ℝ (pairField G) (pairCoords U V))
    (left : A * Vᴴ = 0) (right : U * Bᴴ = 0) :
    ∑ q, fderiv ℝ (pairField G) (pairCoords U V) (pairCoords A B) q * pairCoords A B q =
      2 * pairing (G (U * Vᴴ)) (A * Bᴴ) := by
  have line : HasDerivAt (fun time : ℝ => pairCoords U V + time • pairCoords A B)
      (pairCoords A B) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (pairCoords A B)).const_add (pairCoords U V)
  have along : HasDerivAt (fun time : ℝ => pairField G (pairCoords U V + time • pairCoords A B))
      (fderiv ℝ (pairField G) (pairCoords U V) (pairCoords A B)) 0 := by
    have base : HasFDerivAt (pairField G) (fderiv ℝ (pairField G) (pairCoords U V))
        (pairCoords U V + (0 : ℝ) • pairCoords A B) := by
      simpa using smooth.hasFDerivAt
    exact base.comp_hasDerivAt 0 line
  have paired : HasDerivAt (fun time : ℝ => ∑ q,
      pairField G (pairCoords U V + time • pairCoords A B) q * pairCoords A B q)
      (∑ q, fderiv ℝ (pairField G) (pairCoords U V) (pairCoords A B) q * pairCoords A B q) 0 :=
    HasDerivAt.fun_sum fun q _ => ((hasDerivAt_pi.1 along) q).mul_const _
  have value : (fun time : ℝ => ∑ q,
      pairField G (pairCoords U V + time • pairCoords A B) q * pairCoords A B q) =
      fun time => time * (2 * pairing (G (U * Vᴴ + time • (time • (A * Bᴴ)))) (A * Bᴴ)) := by
    funext time
    have product : (U + time • A) * (V + time • B)ᴴ = U * Vᴴ + time • (time • (A * Bᴴ)) := by
      rw [add_smul_mul_conjTranspose, left, right, add_zero, zero_add]
    have first : A * (V + time • B)ᴴ = time • (A * Bᴴ) := by
      rw [conjTranspose_add, conjTranspose_smul, star_trivial, Matrix.mul_add, left, zero_add,
        Matrix.mul_smul]
    have second : (U + time • A) * Bᴴ = time • (A * Bᴴ) := by
      rw [Matrix.add_mul, right, zero_add, Matrix.smul_mul]
    rw [← pairCoords_add_smul, pairField_pairCoords, sum_pairCoords_mul, product,
      pairing_mul_right, first, pairing_mul_left, conjTranspose_conjTranspose,
      pairing_comm (U + time • A), pairing_mul_right, second, pairing_smul_right]
    ring
  have limit : HasDerivAt (fun time : ℝ =>
      time * (2 * pairing (G (U * Vᴴ + time • (time • (A * Bᴴ)))) (A * Bᴴ)))
      (2 * pairing (G (U * Vᴴ)) (A * Bᴴ)) 0 := by
    have inner : Continuous fun time : ℝ =>
        2 * pairing (G (U * Vᴴ + time • (time • (A * Bᴴ)))) (A * Bᴴ) := by
      refine continuous_const.mul (continuous_pairing (continuous.comp ?_) continuous_const)
      fun_prop
    rw [hasDerivAt_iff_tendsto_slope_zero]
    have near := (inner.tendsto 0).mono_left (nhdsWithin_le_nhds (s := {0}ᶜ))
    simp only [zero_smul, smul_zero, add_zero] at near
    refine near.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with time nonzero
    have nonzero' : time ≠ 0 := nonzero
    simp only [zero_add, zero_mul, sub_zero, smul_eq_mul]
    rw [inv_mul_cancel_left₀ nonzero']
  rw [value] at paired
  exact paired.unique limit

/-- **The field of the squared loss on the factors is smooth**: its coordinates are polynomials
in the real and imaginary parts of the entries of `U` and `V`. -/
theorem contDiff_pairField_mask_sub {order : WithTop ℕ∞} (Ω : Set (m × n)) (K : Matrix m n ℂ) :
    ContDiff ℝ order (pairField (k := k) fun X => mask Ω (X - K)) := by
  have coordinate (index : (m × k ⊕ n × k) × Bool) : ContDiff ℝ order
      fun point : (m × k ⊕ n × k) × Bool → ℝ => (point index : ℂ) :=
    Complex.ofRealCLM.contDiff.comp (contDiff_apply ℝ (fun _ => ℝ) index)
  have left (row : m) (column : k) : ContDiff ℝ order
      fun point : (m × k ⊕ n × k) × Bool → ℝ => coordsU point row column := by
    simp only [coordsU, Matrix.of_apply, Complex.mk_eq_add_mul_I]
    exact (coordinate _).add ((coordinate _).mul contDiff_const)
  have right (row : n) (column : k) : ContDiff ℝ order
      fun point : (m × k ⊕ n × k) × Bool → ℝ => coordsV point row column := by
    simp only [coordsV, Matrix.of_apply, Complex.mk_eq_add_mul_I]
    exact (coordinate _).add ((coordinate _).mul contDiff_const)
  have conjugate {value : ((m × k ⊕ n × k) × Bool → ℝ) → ℂ} (smooth : ContDiff ℝ order value) :
      ContDiff ℝ order fun point => star (value point) :=
    Complex.conjCLE.contDiff.comp smooth
  have residual (row : m) (column : n) : ContDiff ℝ order
      fun point : (m × k ⊕ n × k) × Bool → ℝ =>
        mask Ω (coordsU point * (coordsV point)ᴴ - K) row column := by
    simp only [mask, Matrix.of_apply, Matrix.sub_apply, Matrix.mul_apply, conjTranspose_apply]
    split_ifs
    · exact (ContDiff.sum fun index _ => (left _ _).mul (conjugate (right _ _))).sub contDiff_const
    · exact contDiff_const
  have real {value : ((m × k ⊕ n × k) × Bool → ℝ) → ℂ} (smooth : ContDiff ℝ order value) :
      ContDiff ℝ order fun point => (value point).re := Complex.reCLM.contDiff.comp smooth
  have imaginary {value : ((m × k ⊕ n × k) × Bool → ℝ) → ℂ} (smooth : ContDiff ℝ order value) :
      ContDiff ℝ order fun point => (value point).im := Complex.imCLM.contDiff.comp smooth
  refine contDiff_pi.2 fun ⟨entry, part⟩ => ?_
  rcases entry with ⟨row, column⟩ | ⟨row, column⟩
  · have smooth : ContDiff ℝ order fun point : (m × k ⊕ n × k) × Bool → ℝ =>
        (mask Ω (coordsU point * (coordsV point)ᴴ - K) * coordsV point) row column := by
      simp only [Matrix.mul_apply]
      exact ContDiff.sum fun index _ => (residual _ _).mul (right _ _)
    cases part
    · exact real smooth
    · exact imaginary smooth
  · have smooth : ContDiff ℝ order fun point : (m × k ⊕ n × k) × Bool → ℝ =>
        ((mask Ω (coordsU point * (coordsV point)ᴴ - K))ᴴ * coordsU point) row column := by
      simp only [Matrix.mul_apply, conjTranspose_apply]
      exact ContDiff.sum fun index _ => (conjugate (residual _ _)).mul (left _ _)
    cases part
    · exact real smooth
    · exact imaginary smooth

/-- At the zero factors of the `1 × 1` kernel `1` along `(1, 1)`: the form is `2 ⟨-1, 1⟩ = -2`. -/
example := sum_fderiv_pairField_mul (k := Fin 1)
  (continuous_mask_sub (Set.univ : Set (Fin 1 × Fin 1)) 1) (U := 0) (A := 1) (V := 0) (B := 1)
  ((contDiff_pairField_mask_sub (order := 1) _ _).differentiable one_ne_zero _) (by simp) (by simp)

end Transformer.Grokking.Protocol.AdamConvergence
