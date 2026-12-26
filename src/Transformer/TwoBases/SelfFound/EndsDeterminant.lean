module

public import Transformer.TwoBases.SelfFound.SizeVolume
public import Mathlib.Analysis.Matrix.Normed

/-!
# The determinant of a matrix near a multiple of the identity

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`). This file is about square matrices of any size.

* `volume_square`: the volume of a square matrix is the square of its determinant.
* `frobeniusSq_one_sub`: how far a matrix is from the identity, by its mean diagonal and the rest.
* `frobeniusSq_inverse_le`: the inverse of a matrix near the identity, with the right first order.
* `le_volume_of_near`: so a matrix whose rest is small has nearly the determinant of its mean
  diagonal, and the loss is of the second order in the rest.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Matrix
open Transformer.Grokking.FlatSpectrum

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The volume of a square matrix is the squared modulus of its determinant. -/
lemma volume_square (matrix : Matrix ι ι ℂ) : volume matrix = ‖matrix.det‖ ^ 2 := by
  have h := volume_eq_det matrix
  rw [det_mul, det_conjTranspose, Complex.star_def, Complex.conj_mul'] at h
  exact_mod_cast h

section Norm

attribute [local instance] Matrix.frobeniusNormedRing Matrix.frobeniusNormedSpace

lemma frobeniusSq_eq_norm_sq (matrix : Matrix ι ι ℂ) : frobeniusSq matrix = ‖matrix‖ ^ 2 := by
  rw [frobenius_norm_def, ← Real.sqrt_eq_rpow, Real.sq_sqrt (by positivity)]
  simp [frobeniusSq]

/-- **The inverse near the identity.** The rest has no real trace, so it changes the squared norm of
the inverse in the second order only. -/
lemma frobeniusSq_inverse_le {rest inverse : Matrix ι ι ℂ} (balanced : rest.trace.re = 0)
    (small : frobeniusSq rest ≤ 1 / 16) (inverts : inverse * (1 + rest) = 1) :
    frobeniusSq inverse ≤ Fintype.card ι + 5 * frobeniusSq rest := by
  rw [frobeniusSq_eq_norm_sq rest] at small ⊢
  have size_le : ‖rest‖ ≤ 1 / 4 := by nlinarith [norm_nonneg rest]
  set change := inverse * rest with hchange
  have split : inverse = 1 - change := by
    rw [mul_add, mul_one] at inverts
    exact eq_sub_of_add_eq inverts
  have again : change = rest - change * rest := by
    calc change = (1 - change) * rest := by rw [← split]
      _ = _ := by rw [sub_mul, one_mul]
  have change_le : ‖change‖ ≤ 4 / 3 * ‖rest‖ := by
    have h : ‖change‖ ≤ ‖rest‖ + ‖change‖ * ‖rest‖ := by
      calc ‖change‖ = ‖rest - change * rest‖ := by rw [← again]
        _ ≤ ‖rest‖ + ‖change * rest‖ := norm_sub_le _ _
        _ ≤ _ := by gcongr; exact norm_mul_le _ _
    nlinarith [norm_nonneg change, norm_nonneg rest]
  have trace_le : -change.trace.re ≤ ‖change‖ * ‖rest‖ := by
    have h : change.trace = rest.trace - (change * rest).trace := by
      rw [← trace_sub, ← again]
    rw [h, Complex.sub_re, balanced, zero_sub, neg_neg]
    refine (Complex.re_le_norm _).trans ?_
    have pairing := norm_trace_conjTranspose_mul_le changeᴴ rest
    rwa [conjTranspose_conjTranspose, frobeniusSq_conjTranspose, frobeniusSq_eq_norm_sq,
      frobeniusSq_eq_norm_sq, Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (norm_nonneg _)] at pairing
  have expand : frobeniusSq inverse =
      Fintype.card ι - 2 * change.trace.re + ‖change‖ ^ 2 := by
    rw [← frobeniusSq_eq_norm_sq, frobeniusSq_eq_re_trace, frobeniusSq_eq_re_trace, split,
      conjTranspose_sub, conjTranspose_one, sub_mul, mul_sub, mul_sub, one_mul, one_mul, mul_one,
      trace_sub, trace_sub, trace_sub, trace_one, trace_conjTranspose]
    simp only [Complex.sub_re, Complex.natCast_re, Complex.star_def, Complex.conj_re]
    ring
  rw [expand]
  nlinarith [norm_nonneg change, norm_nonneg rest, mul_le_mul_of_nonneg_right change_le
    (norm_nonneg rest), pow_le_pow_left₀ (norm_nonneg change) change_le 2]

/-- A matrix that differs from the identity by less than its size `1 / 4` has an inverse. -/
lemma exists_inverse {rest : Matrix ι ι ℂ} (small : frobeniusSq rest ≤ 1 / 16) :
    ∃ inverse, inverse * (1 + rest) = 1 := by
  rw [frobeniusSq_eq_norm_sq] at small
  have size_lt : ‖-rest‖ < 1 := by rw [norm_neg]; nlinarith [norm_nonneg rest]
  refine ⟨((Units.oneSub (-rest) size_lt)⁻¹ : (Matrix ι ι ℂ)ˣ), ?_⟩
  have h := Units.inv_mul (Units.oneSub (-rest) size_lt)
  rwa [Units.val_oneSub, sub_neg_eq_add] at h

end Norm

/-- The mean of the diagonal of a matrix. -/
noncomputable def meanDiagonal (matrix : Matrix ι ι ℂ) : ℝ := matrix.trace.re / Fintype.card ι

/-- What a matrix has besides its mean diagonal, in units of it. -/
noncomputable def unevenness (matrix : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  ((meanDiagonal matrix : ℝ) : ℂ)⁻¹ • matrix - 1

lemma eq_meanDiagonal_smul {matrix : Matrix ι ι ℂ} (mean_ne : meanDiagonal matrix ≠ 0) :
    matrix = ((meanDiagonal matrix : ℝ) : ℂ) • (1 + unevenness matrix) := by
  rw [unevenness, add_sub_cancel, smul_smul, mul_inv_cancel₀ (Complex.ofReal_ne_zero.mpr mean_ne),
    one_smul]

variable [Nonempty ι]

lemma re_trace_unevenness {matrix : Matrix ι ι ℂ} (mean_ne : meanDiagonal matrix ≠ 0) :
    (unevenness matrix).trace.re = 0 := by
  have card_ne : (Fintype.card ι : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have trace_eq : matrix.trace.re = meanDiagonal matrix * Fintype.card ι := by
    rw [meanDiagonal, div_mul_cancel₀ _ card_ne]
  rw [unevenness, trace_sub, trace_smul, trace_one, Complex.sub_re, smul_eq_mul,
    ← Complex.ofReal_inv, Complex.re_ofReal_mul, trace_eq, Complex.natCast_re,
    inv_mul_cancel_left₀ mean_ne, sub_self]

/-- **How far a matrix is from the identity.** -/
lemma frobeniusSq_one_sub {matrix : Matrix ι ι ℂ} (mean_ne : meanDiagonal matrix ≠ 0) :
    frobeniusSq (1 - matrix) = Fintype.card ι * (1 - meanDiagonal matrix) ^ 2 +
      meanDiagonal matrix ^ 2 * frobeniusSq (unevenness matrix) := by
  have balanced := re_trace_unevenness mean_ne
  set mean := meanDiagonal matrix
  set rest := unevenness matrix
  have split : 1 - matrix =
      ((1 - mean : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) - ((mean : ℝ) : ℂ) • rest := by
    rw [eq_meanDiagonal_smul mean_ne, smul_add, Complex.ofReal_sub, sub_smul, Complex.ofReal_one,
      one_smul]
    abel
  rw [split, frobeniusSq_eq_re_trace, frobeniusSq_eq_re_trace rest]
  simp only [conjTranspose_sub, conjTranspose_smul, conjTranspose_one, Complex.star_def,
    Complex.conj_ofReal, sub_mul, mul_sub, Matrix.smul_mul, Matrix.mul_smul, one_mul, mul_one,
    trace_sub, trace_smul, trace_one, trace_conjTranspose, smul_eq_mul, Complex.sub_re,
    Complex.re_ofReal_mul, Complex.natCast_re, Complex.conj_re, balanced]
  ring

/-- **Near a multiple of the identity the determinant is nearly that of the mean diagonal.** -/
lemma le_volume_of_near {matrix : Matrix ι ι ℂ} (mean_pos : 0 < meanDiagonal matrix)
    (small : frobeniusSq (unevenness matrix) ≤ 1 / 16) :
    (meanDiagonal matrix ^ 2 / (1 + 5 / Fintype.card ι * frobeniusSq (unevenness matrix))) ^
      Fintype.card ι ≤ volume matrix := by
  have card_pos : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  obtain ⟨inverse, inverts⟩ := exists_inverse small
  have bound := frobeniusSq_inverse_le (re_trace_unevenness mean_pos.ne') small inverts
  have value : volume matrix =
      (meanDiagonal matrix ^ 2) ^ Fintype.card ι * ‖(1 + unevenness matrix).det‖ ^ 2 := by
    conv_lhs => rw [eq_meanDiagonal_smul mean_pos.ne']
    rw [volume_square, det_smul, norm_mul, norm_pow, Complex.norm_real, Real.norm_of_nonneg
      mean_pos.le, mul_pow, ← pow_mul, ← pow_mul, mul_comm (Fintype.card ι) 2]
  have dets : ‖inverse.det‖ * ‖(1 + unevenness matrix).det‖ = 1 := by
    rw [← norm_mul, ← det_mul, inverts, det_one, norm_one]
  have inverse_le : ‖inverse.det‖ ^ 2 ≤
      (1 + 5 / Fintype.card ι * frobeniusSq (unevenness matrix)) ^ Fintype.card ι := by
    rw [← volume_square]
    refine (volume_le inverse).1.trans (pow_le_pow_left₀ (div_nonneg (frobeniusSq_nonneg _)
      card_pos.le) ?_ _)
    rw [div_le_iff₀ card_pos]
    calc _ ≤ _ := bound
      _ = _ := by field_simp
  have base_pos : 0 < 1 + 5 / Fintype.card ι * frobeniusSq (unevenness matrix) := by
    have := frobeniusSq_nonneg (unevenness matrix)
    positivity
  rw [div_pow, value, div_le_iff₀ (pow_pos base_pos _), mul_assoc]
  refine le_mul_of_one_le_right (by positivity) ?_
  calc (1 : ℝ) = ‖(1 + unevenness matrix).det‖ ^ 2 * ‖inverse.det‖ ^ 2 := by
        rw [← mul_pow, mul_comm, dets, one_pow]
    _ ≤ _ := mul_le_mul_of_nonneg_left inverse_le (sq_nonneg _)

/-- The identity itself. -/
example := le_volume_of_near (matrix := (1 : Matrix (Fin 2) (Fin 2) ℂ))
  (by simp [meanDiagonal]) (by simp [meanDiagonal, unevenness, frobeniusSq])

end Transformer.TwoBases.SelfFound
