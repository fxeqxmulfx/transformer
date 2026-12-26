module

public import Transformer.TwoBases.SelfFound.JointRateStretch
public import Mathlib.LinearAlgebra.Matrix.SchurComplement

/-!
# A matrix that stretches one direction much wastes its size

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`. This file is about matrices.

By `exists_seen` of `SizeVolume` a matrix multiplies the volume of a frame of `|ι|` columns by at
most `(size² / |ι|) ^ |ι|`, for its squared size `size²`. Here the bound is better when the matrix
stretches one direction much. Shrink that direction by the factor `keep`, after the matrix has been
applied. This lowers the volume by the factor `keep²` at most (`mul_volume_le_shrunk`), whatever the
direction is, and it lowers the squared size of the matrix by `1 - keep²` times the squared stretch
(`frobeniusSq_shrink_mul`). So the old bound for the smaller matrix is a new one for the matrix
itself (`mul_volume_mul_le`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Matrix
open scoped ComplexOrder
open Transformer.Grokking.FlatSpectrum

variable {a b ι : Type*} [Fintype a] [Fintype b] [Fintype ι] [DecidableEq a] [DecidableEq b]
  [DecidableEq ι]

/-- A vector of length `1`, or the zero vector. -/
def IsUnitOrZero (vector : a → ℂ) : Prop := star vector ⬝ᵥ vector = 1 ∨ vector = 0

/-- The map that multiplies one direction by `keep` and leaves what is orthogonal to it. -/
noncomputable def shrink (keep : ℝ) (vector : a → ℂ) : Matrix a a ℂ :=
  1 - ((1 - keep : ℝ) : ℂ) • vecMulVec vector (star vector)

omit [Fintype a] in
lemma conjTranspose_shrink (keep : ℝ) (vector : a → ℂ) :
    (shrink keep vector)ᴴ = shrink keep vector := by
  rw [shrink, conjTranspose_sub, conjTranspose_one, conjTranspose_smul, conjTranspose_vecMulVec,
    star_star, Complex.star_def, Complex.conj_ofReal]

/-- Shrinking twice is shrinking by the square. -/
lemma shrink_mul_shrink (keep : ℝ) {vector : a → ℂ} (unit : IsUnitOrZero vector) :
    shrink keep vector * shrink keep vector = shrink (keep ^ 2) vector := by
  rcases unit with one | rfl
  · have square : vecMulVec vector (star vector) * vecMulVec vector (star vector) =
        vecMulVec vector (star vector) := by
      rw [vecMulVec_mul_vecMulVec, one, one_smul]
    have twice : ((1 - keep ^ 2 : ℝ) : ℂ) =
        2 * ((1 - keep : ℝ) : ℂ) - ((1 - keep : ℝ) : ℂ) * ((1 - keep : ℝ) : ℂ) := by
      push_cast
      ring
    simp only [shrink, twice, Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one,
      Matrix.smul_mul, Matrix.mul_smul, square]
    module
  · simp [shrink]

omit [DecidableEq a] in
/-- **Shrinking a direction after a matrix takes its share off the squared size.** -/
lemma frobeniusSq_shrink_mul (keep : ℝ) {vector : b → ℂ} (unit : IsUnitOrZero vector)
    (layer : Matrix b a ℂ) : frobeniusSq (shrink keep vector * layer) =
      frobeniusSq layer - (1 - keep ^ 2) * ∑ j, ‖(layerᴴ *ᵥ vector) j‖ ^ 2 := by
  have gram : (shrink keep vector * layer)ᴴ * (shrink keep vector * layer) =
      layerᴴ * layer - ((1 - keep ^ 2 : ℝ) : ℂ) •
        vecMulVec (layerᴴ *ᵥ vector) (star (layerᴴ *ᵥ vector)) := by
    rw [conjTranspose_mul, conjTranspose_shrink, Matrix.mul_assoc, ← Matrix.mul_assoc (shrink _ _),
      shrink_mul_shrink keep unit, shrink, Matrix.sub_mul, Matrix.one_mul, Matrix.mul_sub,
      Matrix.smul_mul, Matrix.mul_smul, vecMulVec_mul, mul_vecMulVec, star_mulVec,
      conjTranspose_conjTranspose]
  have h := congrArg Matrix.trace gram
  have length : layerᴴ *ᵥ vector ⬝ᵥ star (layerᴴ *ᵥ vector) =
      ((∑ j, ‖(layerᴴ *ᵥ vector) j‖ ^ 2 : ℝ) : ℂ) := by
    simp only [dotProduct, Pi.star_apply, Complex.star_def, Complex.mul_conj', Complex.ofReal_sum,
      Complex.ofReal_pow]
  rw [trace_sub, trace_smul, trace_vecMulVec, trace_conjTranspose_mul_self,
    trace_conjTranspose_mul_self, length, smul_eq_mul] at h
  exact_mod_cast h

omit [DecidableEq a] [DecidableEq b] in
/-- A matrix after a frame with independent columns: the frame counts through an orthonormal one of
the same span. -/
lemma volume_mul_eq (layer : Matrix b a ℂ) {orthonormal : Matrix a ι ℂ} (change : Matrix ι ι ℂ) :
    volume (layer * (orthonormal * change)) =
      ‖change.det‖ ^ 2 * volume (layer * orthonormal) := by
  have gram : (layer * (orthonormal * change))ᴴ * (layer * (orthonormal * change)) =
      changeᴴ * ((layer * orthonormal)ᴴ * (layer * orthonormal)) * change := by
    simp only [conjTranspose_mul, Matrix.mul_assoc]
  have h := volume_eq_det (layer * (orthonormal * change))
  rw [gram, det_mul, det_mul, ← volume_eq_det, det_conjTranspose, mul_right_comm,
    Complex.star_def, Complex.conj_mul'] at h
  exact_mod_cast h

/-- **Shrinking one direction by `keep` lowers a volume by the factor `keep²` at most.** -/
theorem mul_volume_le_shrunk {keep : ℝ} (keep_nonneg : 0 ≤ keep) (keep_le : keep ≤ 1)
    {vector : a → ℂ} (unit : IsUnitOrZero vector) {frame : Matrix a ι ℂ}
    (independent : Function.Injective frame.mulVec) :
    keep ^ 2 * volume frame ≤ volume (shrink keep vector * frame) := by
  obtain ⟨orthonormal, change, -, gram, rfl, -, volume_eq⟩ := exists_orthonormal independent
  rw [volume_mul_eq, volume_eq, mul_comm]
  refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
  set seen := orthonormalᴴ *ᵥ vector with seen_eq
  have shrunk : (shrink keep vector * orthonormal)ᴴ * (shrink keep vector * orthonormal) =
      1 + replicateCol Unit (-((1 - keep ^ 2 : ℝ) : ℂ) • seen) * replicateRow Unit (star seen) := by
    rw [conjTranspose_mul, conjTranspose_shrink, Matrix.mul_assoc, ← Matrix.mul_assoc (shrink _ _),
      shrink_mul_shrink keep unit, ← vecMulVec_eq, smul_vecMulVec, shrink, Matrix.sub_mul,
      Matrix.one_mul, Matrix.mul_sub, gram, Matrix.smul_mul, Matrix.mul_smul, vecMulVec_mul,
      mul_vecMulVec, seen_eq, star_mulVec, conjTranspose_conjTranspose, neg_smul, sub_eq_add_neg]
  have length : star seen ⬝ᵥ seen = ((∑ j, ‖seen j‖ ^ 2 : ℝ) : ℂ) := by
    simp only [dotProduct, Pi.star_apply, Complex.star_def, Complex.conj_mul', Complex.ofReal_sum,
      Complex.ofReal_pow]
  have part : ∑ j, ‖seen j‖ ^ 2 ≤ 1 := by
    have h := frobeniusSq_sub_mul (replicateRow Unit (star vector)) gram
    have rest := frobeniusSq_nonneg ((replicateRow Unit (star vector))ᴴ -
      orthonormal * (orthonormalᴴ * (replicateRow Unit (star vector))ᴴ))
    have row : frobeniusSq (replicateRow Unit (star vector) * orthonormal) =
        ∑ j, ‖seen j‖ ^ 2 := by
      rw [frobeniusSq, Fintype.sum_unique]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [← norm_star (seen j), seen_eq]
      congr 2
      simp [Matrix.mul_apply, mulVec, dotProduct, star_sum, mul_comm]
    have whole : frobeniusSq (replicateRow Unit (star vector)) ≤ 1 := by
      rw [frobeniusSq, Fintype.sum_unique]
      simp only [replicateRow_apply, Pi.star_apply, norm_star]
      rcases unit with one | rfl
      · refine le_of_eq ?_
        have h : ((∑ i, ‖vector i‖ ^ 2 : ℝ) : ℂ) = ((1 : ℝ) : ℂ) := by
          rw [Complex.ofReal_one, ← one]
          simp only [dotProduct, Pi.star_apply, Complex.star_def, Complex.conj_mul',
            Complex.ofReal_sum, Complex.ofReal_pow]
        exact_mod_cast h
      · simp
    linarith
  have value : volume (shrink keep vector * orthonormal) =
      1 - (1 - keep ^ 2) * ∑ j, ‖seen j‖ ^ 2 := by
    have h := volume_eq_det (shrink keep vector * orthonormal)
    rw [shrunk, det_one_add_replicateCol_mul_replicateRow, dotProduct_smul, length,
      smul_eq_mul] at h
    have h' : ((volume (shrink keep vector * orthonormal) : ℝ) : ℂ) =
        ((1 - (1 - keep ^ 2) * ∑ j, ‖seen j‖ ^ 2 : ℝ) : ℂ) := by
      rw [h]
      push_cast
      ring
    exact_mod_cast h'
  rw [value]
  have : keep ^ 2 ≤ 1 := pow_le_one₀ keep_nonneg keep_le
  nlinarith [mul_nonneg (sub_nonneg.mpr this) (sub_nonneg.mpr part)]

omit [DecidableEq a] in
/-- **A matrix that stretches one direction much adds little volume for its size.** At the unit
vector `vector` the adjoint of the matrix has the squared stretch `∑ j, ‖(layerᴴ *ᵥ vector) j‖ ^ 2`,
and the bound of `exists_seen` holds with this part of the squared size counted at `keep²` only, up
to the factor `keep²` on the volume. -/
theorem mul_volume_mul_le [Nonempty ι] {keep : ℝ} (keep_nonneg : 0 ≤ keep) (keep_le : keep ≤ 1)
    {vector : b → ℂ} (unit : IsUnitOrZero vector) (layer : Matrix b a ℂ) {frame : Matrix a ι ℂ}
    (independent : Function.Injective (layer * frame).mulVec) :
    keep ^ 2 * volume (layer * frame) ≤ volume frame *
      ((frobeniusSq layer - (1 - keep ^ 2) * ∑ j, ‖(layerᴴ *ᵥ vector) j‖ ^ 2) /
        Fintype.card ι) ^ Fintype.card ι := by
  have before : Function.Injective frame.mulVec := fun x y h =>
    independent (by simp only [← mulVec_mulVec, h])
  obtain ⟨seen, seen_nonneg, seen_le, small, -, -⟩ :=
    exists_seen (shrink keep vector * layer) before
  refine (mul_volume_le_shrunk keep_nonneg keep_le unit independent).trans ?_
  rw [← Matrix.mul_assoc, ← frobeniusSq_shrink_mul keep unit]
  refine small.trans (mul_le_mul_of_nonneg_left ?_ (volume_nonneg _))
  gcongr

example := mul_volume_le_shrunk (keep := 1 / 2) (by norm_num) (by norm_num)
  (vector := (Pi.single 1 1 : Fin 2 → ℂ)) (.inl (by simp)) (frame := (1 : Matrix (Fin 2) (Fin 2) ℂ))
  (fun _ _ h => by simpa using h)

/-- Two columns that a diagonal matrix stretches by `1` and `2`, the second shrunk by a half. -/
example := mul_volume_mul_le (ι := Fin 2) (keep := 1 / 2) (by norm_num) (by norm_num)
  (vector := (Pi.single 1 1 : Fin 2 → ℂ)) (.inl (by simp)) (diagonal ![1, 2])
  (frame := (1 : Matrix (Fin 2) (Fin 2) ℂ)) (fun x y h => by
    funext i
    have entry := congrFun h i
    fin_cases i <;> simpa [mulVec_diagonal] using entry)

end Transformer.TwoBases.SelfFound
