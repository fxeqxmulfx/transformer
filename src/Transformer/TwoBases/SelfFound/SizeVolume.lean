module

public import Transformer.Grokking.FlatSpectrum.CutRange
public import Transformer.Grokking.FlatSpectrum.Roots
public import Mathlib.Analysis.Matrix.Order
public import Mathlib.Analysis.MeanInequalities

/-!
# How much volume one matrix can add

Source: the question whether weight decay makes product units find their bases by themselves. A
layer of product units is a product of matrices, and its weight decay is the sum of their squared
norms. To bound the decay from below, follow a frame of `|ι|` columns through the matrices.

* `volume frame` is the determinant of the Gram matrix `frameᴴ frame`: the squared volume of the
  box that the columns span.
* `volume_le`: a frame of `|ι|` columns has volume at most `(‖frame‖² / |ι|) ^ |ι|`, by the
  inequality of the arithmetic and geometric means for the eigenvalues of the Gram matrix.
* `exists_seen`: a matrix `layer` multiplies the volume of a frame by at most
  `(seen / |ι|) ^ |ι|`, where `seen` is the part of `‖layer‖²` that acts on the span of the frame.
  When all of `‖layer‖²` is seen, every row of `layer` lies in that span.

For two factors the same bound is the nuclear norm (`nuclearNorm_le_of_eq_mul`), and for three it
is `productCost_le`; the volume handles any number of factors at once and says what happens when
the bound is attained.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Matrix
open scoped ComplexOrder MatrixOrder
open Transformer.Grokking.FlatSpectrum

variable {a b ι : Type*} [Fintype a] [Fintype b] [Fintype ι] [DecidableEq ι]

/-- The squared volume that the columns of a frame span: the determinant of their Gram matrix. -/
noncomputable def volume (frame : Matrix a ι ℂ) : ℝ := (frameᴴ * frame).det.re

lemma volume_eq_det (frame : Matrix a ι ℂ) : (volume frame : ℂ) = (frameᴴ * frame).det := by
  have h := (posSemidef_conjTranspose_mul_self frame).det_nonneg
  exact Complex.ext rfl (Complex.nonneg_iff.mp h).2

lemma volume_nonneg (frame : Matrix a ι ℂ) : 0 ≤ volume frame :=
  (Complex.nonneg_iff.mp (posSemidef_conjTranspose_mul_self frame).det_nonneg).1

/-- A frame whose columns are independent has a volume. -/
lemma volume_pos {frame : Matrix a ι ℂ} (independent : Function.Injective frame.mulVec) :
    0 < volume frame :=
  (Complex.pos_iff.mp (PosDef.conjTranspose_mul_self frame independent).det_pos).1

/-- Columns that are orthogonal and of one squared length `scale` have the volume
`scale ^ |ι|`. -/
lemma volume_of_gram {frame : Matrix a ι ℂ} {scale : ℝ}
    (gram : frameᴴ * frame = (scale : ℂ) • 1) : volume frame = scale ^ Fintype.card ι := by
  rw [volume, gram, det_smul, det_one, mul_one]
  exact_mod_cast Complex.ofReal_re _

example : volume (1 : Matrix (Fin 2) (Fin 2) ℂ) = 1 ^ Fintype.card (Fin 2) :=
  volume_of_gram (by simp)

/-- **A frame of given size has the largest volume when its columns are orthogonal and equal**:
`volume frame ≤ (‖frame‖² / |ι|) ^ |ι|`. -/
theorem volume_le [Nonempty ι] (frame : Matrix a ι ℂ) :
    volume frame ≤ (frobeniusSq frame / Fintype.card ι) ^ Fintype.card ι := by
  set gram := isHermitian_conjTranspose_mul_self frame
  have hnonneg : ∀ i, 0 ≤ gram.eigenvalues i := eigenvalues_conjTranspose_mul_self_nonneg frame
  have hdet : volume frame = ∏ i, gram.eigenvalues i := by
    have h := volume_eq_det frame
    rw [gram.det_eq_prod_eigenvalues] at h
    exact Complex.ofReal_injective (h.trans (Complex.ofReal_prod _ _).symm)
  have htrace : frobeniusSq frame = ∑ i, gram.eigenvalues i := by
    have h := trace_conjTranspose_mul_self frame
    rw [gram.trace_eq_sum_eigenvalues] at h
    exact Complex.ofReal_injective (h.symm.trans (Complex.ofReal_sum _ _).symm)
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have hmean := Real.geom_mean_le_arith_mean_weighted Finset.univ
    (fun _ : ι => (Fintype.card ι : ℝ)⁻¹) gram.eigenvalues (fun _ _ => by positivity)
    (by simp [hcard]) fun i _ => hnonneg i
  rw [← Finset.mul_sum, ← htrace, inv_mul_eq_div,
    Real.finsetProd_rpow _ _ fun i _ => hnonneg i, ← hdet] at hmean
  calc volume frame = (volume frame ^ ((Fintype.card ι : ℝ)⁻¹)) ^ Fintype.card ι := by
        rw [Real.rpow_inv_natCast_pow (volume_nonneg frame) Fintype.card_ne_zero]
    _ ≤ _ := pow_le_pow_left₀ (Real.rpow_nonneg (volume_nonneg frame) _) hmean _

/-- Independent columns span the same space as some orthonormal ones. -/
lemma exists_orthonormal {frame : Matrix a ι ℂ}
    (independent : Function.Injective frame.mulVec) :
    ∃ (orthonormal : Matrix a ι ℂ) (change back : Matrix ι ι ℂ),
      orthonormalᴴ * orthonormal = 1 ∧ frame = orthonormal * change ∧
      orthonormal = frame * back ∧ volume frame = ‖change.det‖ ^ 2 := by
  obtain ⟨change, hunit, hgram⟩ := CStarAlgebra.isStrictlyPositive_iff_eq_star_mul_self.mp
    (PosDef.conjTranspose_mul_self frame independent).isStrictlyPositive
  have hdet : IsUnit change.det := (isUnit_iff_isUnit_det change).mp hunit
  rw [star_eq_conjTranspose] at hgram
  refine ⟨frame * change⁻¹, change, change⁻¹, ?_, ?_, rfl, ?_⟩
  · calc (frame * change⁻¹)ᴴ * (frame * change⁻¹)
        = (change⁻¹)ᴴ * (frameᴴ * frame) * change⁻¹ := by
          simp only [conjTranspose_mul, Matrix.mul_assoc]
      _ = (change * change⁻¹)ᴴ * (change * change⁻¹) := by
          rw [hgram]; simp only [conjTranspose_mul, Matrix.mul_assoc]
      _ = 1 := by rw [mul_nonsing_inv change hdet]; simp
  · rw [Matrix.mul_assoc, nonsing_inv_mul change hdet, Matrix.mul_one]
  · have h := volume_eq_det frame
    rw [hgram, det_mul, det_conjTranspose, Complex.star_def, Complex.conj_mul'] at h
    exact_mod_cast h

/-- What a matrix loses when it reads only the span of orthonormal columns. -/
lemma frobeniusSq_sub_mul (layer : Matrix b a ℂ) {orthonormal : Matrix a ι ℂ}
    (gram : orthonormalᴴ * orthonormal = 1) :
    frobeniusSq (layerᴴ - orthonormal * (orthonormalᴴ * layerᴴ)) =
      frobeniusSq layer - frobeniusSq (layer * orthonormal) := by
  have h : (layerᴴ - orthonormal * (orthonormalᴴ * layerᴴ))ᴴ *
      (layerᴴ - orthonormal * (orthonormalᴴ * layerᴴ)) =
      layerᴴᴴ * layerᴴ - (layer * orthonormal)ᴴᴴ * (layer * orthonormal)ᴴ := by
    have hcross : ∀ other : Matrix ι b ℂ, orthonormalᴴ * (orthonormal * other) = other :=
      fun other => by rw [← Matrix.mul_assoc, gram, Matrix.one_mul]
    simp only [conjTranspose_sub, conjTranspose_mul, conjTranspose_conjTranspose, Matrix.mul_sub,
      Matrix.sub_mul, Matrix.mul_assoc, hcross, sub_self, sub_zero]
  have htrace := congrArg Matrix.trace h
  rw [trace_sub] at htrace
  simp only [trace_conjTranspose_mul_self, frobeniusSq_conjTranspose] at htrace
  exact_mod_cast htrace

/-- **A matrix adds volume only with the part of its size that acts on the frame.** When all of it
does, every row of the matrix is a combination of the columns of the frame. -/
theorem exists_seen [Nonempty ι] (layer : Matrix b a ℂ) {frame : Matrix a ι ℂ}
    (independent : Function.Injective frame.mulVec) :
    ∃ seen : ℝ, 0 ≤ seen ∧ seen ≤ frobeniusSq layer ∧
      volume (layer * frame) ≤ volume frame * (seen / Fintype.card ι) ^ Fintype.card ι ∧
      (seen = frobeniusSq layer → ∃ combination : Matrix ι b ℂ, layerᴴ = frame * combination) := by
  obtain ⟨orthonormal, change, back, gram, hframe, hback, hvolume⟩ := exists_orthonormal independent
  have hloss := frobeniusSq_sub_mul layer gram
  refine ⟨frobeniusSq (layer * orthonormal), frobeniusSq_nonneg _, ?_, ?_, fun heq => ?_⟩
  · have := frobeniusSq_nonneg (layerᴴ - orthonormal * (orthonormalᴴ * layerᴴ))
    linarith
  · have h : volume (layer * frame) = volume frame * volume (layer * orthonormal) := by
      have hgram : (layer * frame)ᴴ * (layer * frame) =
          changeᴴ * ((layer * orthonormal)ᴴ * (layer * orthonormal)) * change := by
        rw [hframe]
        simp only [conjTranspose_mul, Matrix.mul_assoc]
      have h := volume_eq_det (layer * frame)
      rw [hgram, det_mul, det_mul, ← volume_eq_det, det_conjTranspose, mul_right_comm,
        Complex.star_def, Complex.conj_mul'] at h
      rw [hvolume]
      exact_mod_cast h
    rw [h]
    exact mul_le_mul_of_nonneg_left (volume_le _) (volume_nonneg _)
  · rw [heq, sub_self] at hloss
    refine ⟨back * (orthonormalᴴ * layerᴴ), ?_⟩
    rw [← Matrix.mul_assoc, ← hback]
    exact sub_eq_zero.mp (eq_zero_of_frobeniusSq_eq_zero hloss)

example := exists_seen (1 : Matrix (Fin 2) (Fin 2) ℂ) (frame := (1 : Matrix (Fin 2) (Fin 2) ℂ))
  fun _ _ h => by simpa using h

end Transformer.TwoBases.SelfFound
