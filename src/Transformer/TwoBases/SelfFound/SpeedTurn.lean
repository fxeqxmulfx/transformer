module

public import Transformer.TwoBases.SelfFound.SpeedSlope

/-!
# How the second and the third function of a unit turn

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, on the tables of `TrainingTables`.

`IsLed.turning_second` and `IsLed.turning_third` say for the function of the second input and for
that of the answer what `IsLed.turning_first` of `SpeedSlope` says for that of the first input: the
part of the pull that turns the function is at least what the function has beside the leading
character, times the agreement, minus what the other characters pull.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate RealInnerProductSpace

variable {A B I : Type*} [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
  {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass : ℝ} {unit : ProductUnit A B A}
  {i : I}

/-- Conjugating both the function and the pull changes nothing. -/
lemma turning_star {function : A → ℂ} (nonzero : function ≠ 0) (pull : A → ℂ) :
    turning (WithLp.toLp 2 function) (WithLp.toLp 2 (star pull)) =
      turning (WithLp.toLp 2 (star function)) (WithLp.toLp 2 pull) := by
  have one : (WithLp.toLp 2 function : EuclideanSpace ℂ A) ≠ 0 := by simpa using nonzero
  have two : (WithLp.toLp 2 (star function) : EuclideanSpace ℂ A) ≠ 0 := by simpa using nonzero
  refine (sq_eq_sq₀ (turning_nonneg _ _) (turning_nonneg _ _)).mp ?_
  rw [turning_sq one, turning_sq two, inner_toLp_eq, inner_toLp_eq]
  simp only [norm_toLp, size_star, star_star]
  have same : (star function ⬝ᵥ star pull).re = (function ⬝ᵥ pull).re := by
    rw [star_dotProduct_star, dotProduct_comm, RCLike.star_def, Complex.conj_re]
  rw [same]

section Pulls

variable (parts : IsParts part) (waves : IsOrthogonal wave mass)
  (led : IsLed wave part mass unit i)

include waves led parts

/-- How the function of the second input turns. -/
lemma IsLed.turning_second :
    agreementOf wave part mass unit * √(1 - waveShare wave mass unit.2.1 i ^ 2) -
        √(1 - partShare part unit.1 i ^ 2) * √(1 - partShare part (star unit.2.2) i ^ 2) ≤
      turning (WithLp.toLp 2 unit.2.1)
        (WithLp.toLp 2 (pullRight (formTable wave part) unit.1 unit.2.2)) /
          (√mass * (size unit.1 * size unit.2.2)) := by
  obtain ⟨one, two, three⟩ := led.sizes_pos waves
  have root_pos := Real.sqrt_pos.mpr waves.mass_pos
  have root_sq := Real.sq_sqrt waves.mass_pos.le
  have form := pullRight_form (wave := wave) (part := part) 1 unit.1 unit.2.2
  rw [Complex.ofReal_one, one_smul, one_smul] at form
  have paired : (star unit.2.1 ⬝ᵥ pullRight (formTable wave part) unit.1 unit.2.2).re =
      agreementOf wave part mass unit * (√mass * volume3 unit) := by
    rw [← led.correlation_eq waves, show unit = (unit.1, unit.2.1, unit.2.2) from rfl,
      correlation_eq_right, ← inner_toLp_eq, real_inner_comm, inner_toLp]
  have volume_pos : 0 < volume3 unit := mul_pos (mul_pos one two) three
  have h := wave_turning waves (fun j => star unit.1 ⬝ᵥ part j *ᵥ star unit.2.2) unit.2.1 i
  have own : ‖amount wave unit.2.1 i‖ ^ 2 / mass = (‖amount wave unit.2.1 i‖ / √mass) ^ 2 := by
    rw [div_pow, root_sq]
  have relative : waveShare wave mass unit.2.1 i =
      ‖amount wave unit.2.1 i‖ / √mass / size unit.2.1 := by
    rw [waveShare, div_div]
  rw [← form, paired, own] at h
  rw [relative]
  refine le_relative_turning two (mul_pos one three) root_pos (by rw [volume3]; ring)
    (Real.sqrt_nonneg _) (Real.sqrt_nonneg _) ?_ h
  rw [mul_sum]
  refine sum_others_scaled (isShare_part parts unit.1) (isShare_part parts (star unit.2.2)) i
    fun j => ?_
  have pairing := norm_pairing_le (part j *ᵥ unit.1) (part j *ᵥ star unit.2.2)
  have same : ‖star unit.1 ⬝ᵥ part j *ᵥ star unit.2.2‖ ≤
      size (part j *ᵥ unit.1) * size (part j *ᵥ star unit.2.2) := by
    rw [star_dotProduct_part parts]
    exact pairing
  calc _ ≤ mass * (size (part j *ᵥ unit.1) * size (part j *ᵥ star unit.2.2)) ^ 2 :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) same 2) waves.mass_pos.le
    _ = _ := by
        rw [partShare, partShare, size_star, ← root_sq, ← mul_pow, root_sq]
        refine congrArg (· ^ 2) ?_
        field_simp

/-- How the function of the answer turns. -/
lemma IsLed.turning_third :
    agreementOf wave part mass unit * √(1 - partShare part (star unit.2.2) i ^ 2) -
        √(1 - partShare part unit.1 i ^ 2) * √(1 - waveShare wave mass unit.2.1 i ^ 2) ≤
      turning (WithLp.toLp 2 unit.2.2)
        (WithLp.toLp 2 (pullAnswer (formTable wave part) unit.1 unit.2.1)) /
          (√mass * (size unit.1 * size unit.2.1)) := by
  obtain ⟨one, two, three⟩ := led.sizes_pos waves
  have root_pos := Real.sqrt_pos.mpr waves.mass_pos
  have nonzero : unit.2.2 ≠ 0 := fun zero => by simp [zero, size] at three
  have form := pullAnswer_form (wave := wave) parts 1 unit.1 unit.2.1
  rw [Complex.ofReal_one, one_smul, one_smul] at form
  have paired : (star (star unit.2.2) ⬝ᵥ ∑ j, amount wave unit.2.1 j • part j *ᵥ unit.1).re =
      agreementOf wave part mass unit * (√mass * volume3 unit) := by
    rw [← led.correlation_eq waves, show unit = (unit.1, unit.2.1, unit.2.2) from rfl,
      correlation_eq_answer, form, star_star, dotProduct_comm]
    simp only [dotProduct, Pi.star_apply, RCLike.star_def, Complex.conj_conj]
  have volume_pos : 0 < volume3 unit := mul_pos (mul_pos one two) three
  have h := part_turning parts (amount wave unit.2.1) (star unit.2.2) unit.1 i
  rw [paired] at h
  rw [form, turning_star nonzero, partShare]
  refine le_relative_turning (by rwa [size_star]) (mul_pos one two) root_pos
    (by rw [volume3, size_star]; ring) (Real.sqrt_nonneg _) (Real.sqrt_nonneg _) ?_ h
  refine sum_others_scaled (isShare_part parts unit.1) (isShare_wave waves unit.2.1) i fun j => ?_
  rw [← mul_pow]
  refine le_of_eq (congrArg (· ^ 2) ?_)
  rw [waveShare, partShare]
  field_simp

end Pulls

end Transformer.TwoBases.SelfFound
