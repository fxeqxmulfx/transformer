module

public import Transformer.Grokking.FlatSpectrum.ProductCostSVD
public import Transformer.TwoBases.SelfFound.JointRateBend
public import Transformer.TwoBases.SelfFound.SizeThree

/-!
# A frame close to an orthogonal one has almost its volume

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`. This file is about matrices.

`le_volume_of_near_orthogonal`: `target` has orthogonal columns of one length, and `frame` differs
from it by at most the share `gap < 1` of this length, all columns taken together. Then with `|ι|`
columns the volume of `frame` is at least that of `target` over
`(1 + gap / ((1 - gap) * √|ι|)) ^ (2 * |ι|)`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Matrix
open Transformer.Grokking.FlatSpectrum

variable {a ι : Type*} [Fintype a] [Fintype ι] [DecidableEq a] [DecidableEq ι]

lemma stretch_one_le : stretch (1 : Matrix ι ι ℂ) ≤ 1 :=
  stretch_le zero_le_one fun vector => by simp

omit [DecidableEq a] in
lemma stretch_sq_eq (layer : Matrix a ι ℂ) : stretch (layerᴴ * layer) = stretch layer ^ 2 := by
  open scoped Matrix.Norms.L2Operator in
  rw [sq]
  exact l2_opNorm_conjTranspose_mul_self layer

omit [DecidableEq a] in
lemma volume_smul (scale : ℝ) (frame : Matrix a ι ℂ) :
    volume ((scale : ℂ) • frame) = (scale ^ 2) ^ Fintype.card ι * volume frame := by
  have gram : ((scale : ℂ) • frame)ᴴ * ((scale : ℂ) • frame) =
      ((scale ^ 2 : ℝ) : ℂ) • (frameᴴ * frame) := by
    rw [conjTranspose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, Complex.star_def,
      Complex.conj_ofReal]
    push_cast
    rw [sq]
  have h := volume_eq_det ((scale : ℂ) • frame)
  rw [gram, det_smul, ← volume_eq_det] at h
  exact_mod_cast h

omit [DecidableEq a] in
/-- A matrix with orthogonal columns of one length stretches by this length. -/
lemma stretch_sq_le_of_gram {layer : Matrix a ι ℂ} {scale : ℝ} (scale_nonneg : 0 ≤ scale)
    (gram : layerᴴ * layer = (scale : ℂ) • 1) : stretch layer ^ 2 ≤ scale := by
  rw [← stretch_sq_eq, gram]
  refine stretch_le scale_nonneg fun vector => le_of_eq ?_
  simp only [smul_mulVec, one_mulVec, Pi.smul_apply, norm_smul, mul_pow, Complex.norm_real,
    Real.norm_eq_abs, sq_abs, Finset.mul_sum]

/-- A square matrix that differs from the identity by a small one has an inverse, whose size is at
most that of the identity and a little more. -/
lemma exists_inverse_of_near {change : Matrix ι ι ℂ} {gap : ℝ} (gap_nonneg : 0 ≤ gap)
    (gap_lt : gap < 1) (small : frobeniusSq change ≤ gap ^ 2) :
    ∃ inverse : Matrix ι ι ℂ, inverse * (1 + change) = 1 ∧
      frobeniusSq inverse ≤ (√(Fintype.card ι) + gap * (1 - gap)⁻¹) ^ 2 := by
  have change_stretch : stretch change ≤ gap :=
    le_of_sq_le_sq ((stretch_sq_le change).trans small) gap_nonneg
  have injective : Function.Injective (1 + change).mulVec := by
    refine (injective_iff_map_eq_zero (1 + change).mulVecLin).mpr fun vector zero => ?_
    have own : vector = -(change *ᵥ vector) := by
      rw [mulVecLin_apply, add_mulVec, one_mulVec] at zero
      exact eq_neg_of_add_eq_zero_left zero
    have h := stretch_mulVec change vector
    have same : ∑ i, ‖(change *ᵥ vector) i‖ ^ 2 = ∑ i, ‖vector i‖ ^ 2 :=
      Finset.sum_congr rfl fun i _ => by
        rw [congrFun own i, Pi.neg_apply, norm_neg]
    have less : stretch change ^ 2 < 1 :=
      pow_lt_one₀ (stretch_nonneg _) (change_stretch.trans_lt gap_lt) two_ne_zero
    rw [same] at h
    have nothing : ∑ i, ‖vector i‖ ^ 2 = 0 := by
      nlinarith [Finset.sum_nonneg fun (i : ι) (_ : i ∈ Finset.univ) => sq_nonneg ‖vector i‖]
    funext i
    have := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => sq_nonneg ‖vector i‖).mp nothing i
      (Finset.mem_univ i)
    simpa using this
  have unit := mulVec_injective_iff_isUnit.mp injective
  have left := nonsing_inv_mul (1 + change) ((isUnit_iff_isUnit_det _).mp unit)
  have right := mul_nonsing_inv (1 + change) ((isUnit_iff_isUnit_det _).mp unit)
  set inverse := (1 + change)⁻¹
  have own : inverse = 1 + -change * inverse := by
    rw [Matrix.add_mul, Matrix.one_mul] at right
    rw [Matrix.neg_mul, ← right]
    abel
  have opposite : stretch (-change) ≤ gap ∧ frobeniusSq (-change) ≤ gap ^ 2 := by
    have size : frobeniusSq (-change) = frobeniusSq change := by simp [frobeniusSq]
    exact ⟨le_of_sq_le_sq ((stretch_sq_le _).trans (size.trans_le small)) gap_nonneg,
      size.trans_le small⟩
  have inverse_stretch : stretch inverse ≤ (1 - gap)⁻¹ := by
    have h : stretch inverse ≤ 1 + gap * stretch inverse := by
      nth_rw 1 [own]
      refine (stretch_add_le _ _).trans (add_le_add stretch_one_le ((stretch_mul _ _).trans ?_))
      exact mul_le_mul_of_nonneg_right opposite.1 (stretch_nonneg _)
    rw [← one_div, le_div_iff₀ (sub_pos.mpr gap_lt)]
    linarith
  refine ⟨inverse, left, ?_⟩
  have rest : frobeniusSq (-change * inverse) ≤ (gap * (1 - gap)⁻¹) ^ 2 :=
    (IsWithin.mul (this := True) (that := False) ⟨opposite.1, fun _ => opposite.2⟩
      ⟨inverse_stretch, False.elim⟩).size_le (.inl trivial)
  have parts := frobeniusSq_sum_le (Finset.univ : Finset (Fin 2))
    (table := ![1, -change * inverse]) (bound := ![√(Fintype.card ι), gap * (1 - gap)⁻¹])
    (fun i _ => by
      fin_cases i
      · exact Real.sqrt_nonneg _
      · exact mul_nonneg gap_nonneg (inv_nonneg.mpr (sub_nonneg.mpr gap_lt.le)))
    (fun i _ => by
      fin_cases i
      · exact (frobeniusSq_one.trans (Real.sq_sqrt (Nat.cast_nonneg _)).symm).le
      · exact rest)
  simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one] at parts
  rwa [← own] at parts

/-- **A frame close to an orthogonal one has almost its volume.** The columns of `target` are
orthogonal and have the squared length `scale`, and the squared size of the difference is at most
`gap² * scale`. -/
theorem le_volume_of_near_orthogonal [Nonempty ι] {frame target : Matrix a ι ℂ} {scale gap : ℝ}
    (scale_pos : 0 < scale) (gram : targetᴴ * target = (scale : ℂ) • 1) (gap_nonneg : 0 ≤ gap)
    (gap_lt : gap < 1) (near : frobeniusSq (frame - target) ≤ gap ^ 2 * scale) :
    Function.Injective frame.mulVec ∧ scale ^ Fintype.card ι ≤ volume frame *
      ((√(Fintype.card ι) + gap * (1 - gap)⁻¹) ^ 2 / Fintype.card ι) ^ Fintype.card ι := by
  have count_pos : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have target_stretch : stretch targetᴴ ^ 2 ≤ scale := by
    rw [stretch_conjTranspose]
    exact stretch_sq_le_of_gram scale_pos.le gram
  set change := ((scale⁻¹ : ℝ) : ℂ) • (targetᴴ * (frame - target)) with change_eq
  have cancel : ((scale⁻¹ : ℝ) : ℂ) * (scale : ℂ) = 1 := by
    rw [← Complex.ofReal_mul, inv_mul_cancel₀ scale_pos.ne', Complex.ofReal_one]
  have small : frobeniusSq change ≤ gap ^ 2 := by
    rw [change_eq, frobeniusSq_smul_eq, Complex.norm_real, Real.norm_eq_abs, sq_abs]
    calc _ ≤ (scale⁻¹) ^ 2 * (stretch targetᴴ ^ 2 * frobeniusSq (frame - target)) :=
          mul_le_mul_of_nonneg_left (frobeniusSq_mul_le_stretch _ _) (sq_nonneg _)
      _ ≤ (scale⁻¹) ^ 2 * (scale * (gap ^ 2 * scale)) := by
          gcongr
          exact frobeniusSq_nonneg _
      _ = gap ^ 2 := by field_simp
  have seen : targetᴴ * frame = (scale : ℂ) • (1 + change) := by
    rw [change_eq, smul_add, smul_smul, mul_comm (scale : ℂ), cancel, one_smul, Matrix.mul_sub,
      gram]
    abel
  obtain ⟨inverse, left, inverse_size⟩ := exists_inverse_of_near gap_nonneg gap_lt small
  have square : Function.Injective (1 + change).mulVec := fun x y h => by
    have := congrArg (inverse *ᵥ ·) h
    simpa only [mulVec_mulVec, left, one_mulVec] using this
  have independent : Function.Injective frame.mulVec := by
    refine independent_of_mul targetᴴ ?_
    rw [seen]
    intro x y h
    simp only [smul_mulVec] at h
    exact square (smul_right_injective _ (Complex.ofReal_ne_zero.mpr scale_pos.ne') h)
  refine ⟨independent, ?_⟩
  obtain ⟨first, first_nonneg, first_le, grows, -, -⟩ := exists_seen targetᴴ independent
  obtain ⟨second, second_nonneg, second_le, returns, -, -⟩ := exists_seen inverse square
  have target_size : frobeniusSq targetᴴ = scale * Fintype.card ι := by
    have h := trace_conjTranspose_mul_self target
    rw [gram, trace_smul, trace_one, smul_eq_mul] at h
    rw [frobeniusSq_conjTranspose]
    exact_mod_cast h.symm
  have one : volume (1 : Matrix ι ι ℂ) = 1 := by
    rw [volume_of_gram (scale := 1) (by simp), one_pow]
  rw [left, one] at returns
  rw [seen, volume_smul] at grows
  have grows' : (scale ^ 2) ^ Fintype.card ι * volume (1 + change) ≤
      volume frame * scale ^ Fintype.card ι := grows.trans (by
    refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ _) (volume_nonneg _)
    rw [div_le_iff₀ count_pos, ← target_size]
    exact first_le)
  have kept : scale ^ Fintype.card ι * volume (1 + change) ≤ volume frame := by
    refine le_of_mul_le_mul_right (a := scale ^ Fintype.card ι) ?_ (by positivity)
    calc _ = (scale ^ 2) ^ Fintype.card ι * volume (1 + change) := by ring
      _ ≤ _ := grows'
  have back : 1 ≤ volume (1 + change) *
      ((√(Fintype.card ι) + gap * (1 - gap)⁻¹) ^ 2 / Fintype.card ι) ^ Fintype.card ι :=
    returns.trans (by
      refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ _) (volume_nonneg _)
      gcongr
      exact second_le.trans inverse_size)
  calc scale ^ Fintype.card ι = scale ^ Fintype.card ι * 1 := (mul_one _).symm
    _ ≤ scale ^ Fintype.card ι * (volume (1 + change) *
        ((√(Fintype.card ι) + gap * (1 - gap)⁻¹) ^ 2 / Fintype.card ι) ^ Fintype.card ι) := by
        gcongr
    _ = scale ^ Fintype.card ι * volume (1 + change) *
        ((√(Fintype.card ι) + gap * (1 - gap)⁻¹) ^ 2 / Fintype.card ι) ^ Fintype.card ι := by ring
    _ ≤ _ := by gcongr

/-- The identity of two columns, with one entry off by a half. -/
example := le_volume_of_near_orthogonal (frame := !![1, 1 / 2; 0, 1])
  (target := (1 : Matrix (Fin 2) (Fin 2) ℂ))
  (scale := 1) (gap := 1 / 2) one_pos (by simp) (by norm_num) (by norm_num)
  (by norm_num [frobeniusSq, Fin.sum_univ_two])

end Transformer.TwoBases.SelfFound
