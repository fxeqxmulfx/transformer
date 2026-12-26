module

public import Transformer.TwoBases.SelfFound.JointCostShrink
public import Transformer.TwoBases.SelfFound.SizeThree

/-!
# How much volume a few matrices add, when they stretch

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

The scores of the network are a product of six matrices, and `least_decay_two_layers` follows the
volume of a frame through them. Here every matrix pays besides for the direction that it stretches
most.

* `exists_stretch_vector`: there is a direction that a matrix stretches most.
* `load`: the squared size of a matrix with the square of its stretch counted at `keep²` only.
* `mul_volume_mul_le_load`, `mul_volume_three_le`: up to a factor `keep²` for each matrix, one and
  three matrices add volume by their loads, by `mul_volume_mul_le`.

`JointCostScores` applies this to the six tables of a network.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Matrix
open Transformer.Grokking.FlatSpectrum

variable {a b c d ι : Type*} [Fintype a] [Fintype b] [Fintype c] [Fintype d] [Fintype ι]
  [DecidableEq a] [DecidableEq b] [DecidableEq c] [DecidableEq d] [DecidableEq ι]

/-- **The stretch is attained**: at a vector of length `1`, or at `0` if there is no other. -/
lemma exists_stretch_vector (layer : Matrix b a ℂ) : ∃ vector, IsUnitOrZero vector ∧
    stretch layer ^ 2 ≤ ∑ j, ‖(layerᴴ *ᵥ vector) j‖ ^ 2 := by
  rw [← stretch_conjTranspose layer]
  rcases isEmpty_or_nonempty b with _ | ⟨⟨place⟩⟩
  · refine ⟨0, .inr rfl, ?_⟩
    have : stretch layerᴴ ≤ 0 := stretch_le le_rfl fun vector => by
      simp [Subsingleton.elim vector 0]
    rw [le_antisymm this (stretch_nonneg _)]
    simp
  · let value (vector : EuclideanSpace ℂ b) : ℝ := ∑ j, ‖(layerᴴ *ᵥ vector.ofLp) j‖ ^ 2
    have continuous : Continuous value := by
      unfold value mulVec dotProduct
      fun_prop
    obtain ⟨best, member, most⟩ := (isCompact_sphere (0 : EuclideanSpace ℂ b) 1).exists_isMaxOn
      ⟨EuclideanSpace.single place 1, by simp⟩ continuous.continuousOn
    have value_nonneg : 0 ≤ value best := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have length : ∑ i, ‖best i‖ ^ 2 = 1 := by
      rw [← EuclideanSpace.norm_sq_eq, mem_sphere_zero_iff_norm.mp member, one_pow]
    refine ⟨best.ofLp, .inl ?_, ?_⟩
    · have h : ((∑ i, ‖best i‖ ^ 2 : ℝ) : ℂ) = 1 := by rw [length, Complex.ofReal_one]
      rw [← h]
      simp only [dotProduct, Pi.star_apply, Complex.star_def, Complex.conj_mul', Complex.ofReal_sum,
        Complex.ofReal_pow]
    · refine (pow_le_pow_left₀ (stretch_nonneg _) (stretch_le (Real.sqrt_nonneg _)
        fun vector => ?_) 2).trans_eq (Real.sq_sqrt value_nonneg)
      rw [Real.sq_sqrt value_nonneg]
      let whole : EuclideanSpace ℂ b := WithLp.toLp 2 vector
      by_cases zero : whole = 0
      · have : vector = 0 := congrArg WithLp.ofLp zero
        simp [this]
      have size_pos : 0 < ‖whole‖ := norm_pos_iff.mpr zero
      have h : value (((‖whole‖⁻¹ : ℝ) : ℂ) • whole) ≤ value best := most (by
        rw [mem_sphere_zero_iff_norm, norm_smul, Complex.norm_real, norm_inv, norm_norm,
          inv_mul_cancel₀ size_pos.ne'])
      have scaled : value (((‖whole‖⁻¹ : ℝ) : ℂ) • whole) =
          (‖whole‖ ^ 2)⁻¹ * ∑ j, ‖(layerᴴ *ᵥ vector) j‖ ^ 2 := by
        simp only [value, whole, WithLp.ofLp_smul, mulVec_smul, Pi.smul_apply, norm_smul, mul_pow,
          Complex.norm_real, norm_inv, norm_norm, inv_pow, Finset.mul_sum]
      have square : ‖whole‖ ^ 2 = ∑ j, ‖vector j‖ ^ 2 := EuclideanSpace.norm_sq_eq _
      rw [scaled, inv_mul_le_iff₀ (by positivity), square] at h
      linarith

/-- The squared size of a matrix, with the square of its stretch counted at `keep²` only. -/
noncomputable def load (keep : ℝ) (layer : Matrix b a ℂ) : ℝ :=
  frobeniusSq layer - (1 - keep ^ 2) * stretch layer ^ 2

omit [DecidableEq b] in
lemma load_nonneg (keep : ℝ) (layer : Matrix b a ℂ) : 0 ≤ load keep layer := by
  have := stretch_sq_le layer
  unfold load
  nlinarith [sq_nonneg (keep * stretch layer)]

variable {keep : ℝ} (keep_nonneg : 0 ≤ keep) (keep_le : keep ≤ 1)

include keep_nonneg keep_le

/-- One matrix adds volume by its load. -/
lemma mul_volume_mul_le_load [Nonempty ι] (layer : Matrix b a ℂ) {frame : Matrix a ι ℂ}
    (independent : Function.Injective (layer * frame).mulVec) : keep ^ 2 * volume (layer * frame) ≤
      volume frame * (load keep layer / Fintype.card ι) ^ Fintype.card ι := by
  obtain ⟨vector, unit, attained⟩ := exists_stretch_vector layer
  refine (mul_volume_mul_le keep_nonneg keep_le unit layer independent).trans ?_
  have least : 0 ≤ frobeniusSq layer - (1 - keep ^ 2) * ∑ j, ‖(layerᴴ *ᵥ vector) j‖ ^ 2 := by
    rw [← frobeniusSq_shrink_mul keep unit]
    exact frobeniusSq_nonneg _
  have : keep ^ 2 ≤ 1 := pow_le_one₀ keep_nonneg keep_le
  refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ _) (volume_nonneg _)
  unfold load
  gcongr

/-- Three matrices add volume by the mean of their loads. -/
lemma mul_volume_three_le [Nonempty ι] (first : Matrix a b ℂ) (second : Matrix b c ℂ)
    (third : Matrix c d ℂ) {frame : Matrix d ι ℂ}
    (independent : Function.Injective (first * (second * (third * frame))).mulVec) :
    keep ^ 6 * volume (first * (second * (third * frame))) ≤ volume frame *
      (((load keep first + load keep second + load keep third) / (3 * Fintype.card ι)) ^ 3) ^
        Fintype.card ι := by
  have after_two := independent_of_mul first independent
  have after_three := independent_of_mul second after_two
  have one := mul_volume_mul_le_load keep_nonneg keep_le first independent
  have two := mul_volume_mul_le_load keep_nonneg keep_le second after_two
  have three := mul_volume_mul_le_load keep_nonneg keep_le third after_three
  have count_pos : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have x := div_nonneg (load_nonneg keep first) count_pos.le
  have y := div_nonneg (load_nonneg keep second) count_pos.le
  have z := div_nonneg (load_nonneg keep third) count_pos.le
  have mean := mul_le_mean_cube x y z
  calc _ = keep ^ 4 * (keep ^ 2 * volume (first * (second * (third * frame)))) := by ring
    _ ≤ keep ^ 4 * (volume (second * (third * frame)) *
        (load keep first / Fintype.card ι) ^ Fintype.card ι) := by gcongr
    _ = keep ^ 2 * (keep ^ 2 * volume (second * (third * frame))) *
        (load keep first / Fintype.card ι) ^ Fintype.card ι := by ring
    _ ≤ keep ^ 2 * (volume (third * frame) * (load keep second / Fintype.card ι) ^ Fintype.card ι) *
        (load keep first / Fintype.card ι) ^ Fintype.card ι := by gcongr
    _ = keep ^ 2 * volume (third * frame) * (load keep second / Fintype.card ι) ^ Fintype.card ι *
        (load keep first / Fintype.card ι) ^ Fintype.card ι := by ring
    _ ≤ volume frame * (load keep third / Fintype.card ι) ^ Fintype.card ι *
        (load keep second / Fintype.card ι) ^ Fintype.card ι *
          (load keep first / Fintype.card ι) ^ Fintype.card ι := by gcongr
    _ = volume frame * (load keep first / Fintype.card ι * (load keep second / Fintype.card ι) *
        (load keep third / Fintype.card ι)) ^ Fintype.card ι := by rw [mul_pow, mul_pow]; ring
    _ ≤ _ := by
        refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
          (mean.trans_eq ?_) _) (volume_nonneg _)
        congr 1
        field_simp

/-- Three identity matrices, with the direction of their stretch counted at a quarter. -/
example := mul_volume_three_le (keep := 1 / 2) (by norm_num) (by norm_num)
  (1 : Matrix (Fin 2) (Fin 2) ℂ) (1 : Matrix (Fin 2) (Fin 2) ℂ) (1 : Matrix (Fin 2) (Fin 2) ℂ)
  (frame := (1 : Matrix (Fin 2) (Fin 2) ℂ)) (fun _ _ h => by simpa using h)

end Transformer.TwoBases.SelfFound
