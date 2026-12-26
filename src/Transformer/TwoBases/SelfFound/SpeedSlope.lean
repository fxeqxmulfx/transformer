module

public import Transformer.TwoBases.SelfFound.SpeedMissing

/-!
# The parts of the gradient of a unit that has a leading character

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, on the tables of `TrainingTables`.

These are the parts of the proof that a unit is not flat before it has won everything
(`mass_mul_missing_le` of `SpeedGap`).

* `gradient_split`: the squared length of the gradient of one function, as the sum of what turns the
  function and what changes its size.
* `IsShare.sum_others_mul_le` and `sum_others_scaled`: what two divisions of a whole into shares
  leave beside the leading character.
* `IsLed.turning_first`: how the function of the first input turns when the unit has a leading
  character. The other two functions are in `SpeedTurn`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate RealInnerProductSpace

/-- The gradient of one function from its turning part and the common force on the sizes. -/
lemma gradient_split {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] {vector pull : V}
    {others root agreement volume : ℝ} (nonzero : vector ≠ 0) (others_pos : 0 < others)
    (root_pos : 0 < root) (volume_eq : ‖vector‖ * others = volume)
    (paired : ⟪vector, pull⟫ = agreement * (root * volume)) :
    ‖others ^ 2 • vector - pull‖ ^ 2 = others ^ 2 * (root ^ 2 *
      (turning vector pull / (root * others)) ^ 2 + (volume - root * agreement) ^ 2) := by
  have size_ne : ‖vector‖ ≠ 0 := norm_ne_zero_iff.mpr nonzero
  rw [norm_smul_sub_sq nonzero, paired, ← volume_eq]
  field_simp

/-- The bound on the turning part, relative to the sizes. -/
lemma le_relative_turning {turn size own others root agreement volume next last : ℝ}
    {rest : ℝ} (size_pos : 0 < size) (others_pos : 0 < others) (root_pos : 0 < root)
    (volume_eq : size * others = volume) (next_nonneg : 0 ≤ next) (last_nonneg : 0 ≤ last)
    (rest_le : rest ≤ (root * others * (next * last)) ^ 2)
    (le : agreement * (root * volume) / size ^ 2 * √(size ^ 2 - own ^ 2) - √rest ≤ turn) :
    agreement * √(1 - (own / size) ^ 2) - next * last ≤ turn / (root * others) := by
  have scale_pos : 0 < root * others := mul_pos root_pos others_pos
  rw [le_div_iff₀ scale_pos]
  have beside : √(size ^ 2 - own ^ 2) = size * √(1 - (own / size) ^ 2) := by
    rw [show size ^ 2 - own ^ 2 = size ^ 2 * (1 - (own / size) ^ 2) by field_simp,
      Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq size_pos.le]
  have far : √rest ≤ root * others * (next * last) :=
    Real.sqrt_le_iff.mpr ⟨by positivity, rest_le⟩
  have same : agreement * (root * volume) / size ^ 2 * (size * √(1 - (own / size) ^ 2)) =
      agreement * √(1 - (own / size) ^ 2) * (root * others) := by
    rw [← volume_eq]
    field_simp
  rw [beside, same] at le
  linarith

variable {A B I : Type*} [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
  {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass : ℝ} {unit : ProductUnit A B A}

/-- What two shares leave beside the leading character. -/
lemma IsShare.sum_others_mul_le {first second : I → ℝ} (one : IsShare first) (two : IsShare second)
    (i : I) : ∑ j ∈ univ.erase i, (first j * second j) ^ 2 ≤
      (√(1 - first i ^ 2) * √(1 - second i ^ 2)) ^ 2 := by
  have rest {share : I → ℝ} (shares : IsShare share) :
      ∑ j ∈ univ.erase i, share j ^ 2 ≤ √(1 - share i ^ 2) ^ 2 := by
    have split := add_sum_erase univ (fun j => share j ^ 2) (mem_univ i)
    have nonneg : 0 ≤ ∑ j ∈ univ.erase i, share j ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
    rw [Real.sq_sqrt (by linarith [shares.sum_sq_le])]
    linarith [shares.sum_sq_le]
  have total : ∑ j ∈ univ.erase i, (first j * second j) ^ 2 ≤
      (∑ j ∈ univ.erase i, first j ^ 2) * ∑ j ∈ univ.erase i, second j ^ 2 := by
    rw [sum_mul]
    refine sum_le_sum fun j hj => ?_
    rw [mul_pow]
    exact mul_le_mul_of_nonneg_left
      (single_le_sum (f := fun j => second j ^ 2) (fun _ _ => sq_nonneg _) hj) (sq_nonneg _)
  rw [mul_pow]
  exact total.trans (mul_le_mul (rest one) (rest two) (sum_nonneg fun _ _ => sq_nonneg _)
    (sq_nonneg _))

/-- The same with a common scale. -/
lemma sum_others_scaled {first second value : I → ℝ} (one : IsShare first)
    (two : IsShare second) (i : I) {scale : ℝ}
    (le : ∀ j, value j ≤ (scale * (first j * second j)) ^ 2) :
    ∑ j ∈ univ.erase i, value j ≤
      (scale * (√(1 - first i ^ 2) * √(1 - second i ^ 2))) ^ 2 := by
  refine (sum_le_sum fun j _ => le j).trans ?_
  simp only [mul_pow scale, ← mul_sum]
  exact mul_le_mul_of_nonneg_left (one.sum_others_mul_le two i) (sq_nonneg _)

section Pulls

variable (parts : IsParts part) (waves : IsOrthogonal wave mass) {i : I}
  (led : IsLed wave part mass unit i)

include waves led

lemma IsLed.sizes_pos : 0 < size unit.1 ∧ 0 < size unit.2.1 ∧ 0 < size unit.2.2 := by
  have volume_pos : 0 < volume3 unit := by
    have := Real.sqrt_pos.mpr waves.mass_pos
    linarith [led.volume_ge]
  have one := (size_nonneg unit.1).lt_of_ne' fun zero => by simp [volume3, zero] at volume_pos
  have two := (size_nonneg unit.2.1).lt_of_ne' fun zero => by simp [volume3, zero] at volume_pos
  have three := (size_nonneg unit.2.2).lt_of_ne' fun zero => by simp [volume3, zero] at volume_pos
  exact ⟨one, two, three⟩

lemma IsLed.correlation_eq : correlation (formTable wave part) unit =
    agreementOf wave part mass unit * (√mass * volume3 unit) := by
  obtain ⟨one, two, three⟩ := led.sizes_pos waves
  have root_pos := Real.sqrt_pos.mpr waves.mass_pos
  rw [agreementOf, div_mul_cancel₀]
  exact (mul_pos root_pos (mul_pos (mul_pos one two) three)).ne'

include parts

/-- How the function of the first input turns, and how strongly the leading character pulls it. -/
lemma IsLed.turning_first :
    let turn := turning (WithLp.toLp 2 unit.1)
      (WithLp.toLp 2 (pullLeft (formTable wave part) unit.2.1 unit.2.2)) /
        (√mass * (size unit.2.1 * size unit.2.2))
    agreementOf wave part mass unit * √(1 - partShare part unit.1 i ^ 2) -
        √(1 - waveShare wave mass unit.2.1 i ^ 2) * √(1 - partShare part (star unit.2.2) i ^ 2) ≤
          turn ∧
      waveShare wave mass unit.2.1 i ^ 2 * partShare part (star unit.2.2) i ^ 2 -
        agreementOf wave part mass unit ^ 2 ≤ turn ^ 2 := by
  intro turn
  obtain ⟨one, two, three⟩ := led.sizes_pos waves
  have root_pos := Real.sqrt_pos.mpr waves.mass_pos
  have form := pullLeft_form (wave := wave) (part := part) 1 unit.2.1 unit.2.2
  rw [Complex.ofReal_one, one_smul, one_smul] at form
  have paired : (star unit.1 ⬝ᵥ pullLeft (formTable wave part) unit.2.1 unit.2.2).re =
      agreementOf wave part mass unit * (√mass * volume3 unit) := by
    rw [← led.correlation_eq waves, show unit = (unit.1, unit.2.1, unit.2.2) from rfl,
      correlation_eq_left, ← inner_toLp_eq, real_inner_comm, inner_toLp]
  have volume_pos : 0 < volume3 unit := mul_pos (mul_pos one two) three
  have others_pos := mul_pos two three
  have volume_eq : size unit.1 * (size unit.2.1 * size unit.2.2) = volume3 unit := by
    rw [volume3, mul_assoc]
  constructor
  · have h := part_turning parts (fun j => conj (amount wave unit.2.1 j)) unit.1 (star unit.2.2) i
    rw [← form, paired] at h
    refine le_relative_turning one others_pos root_pos volume_eq (Real.sqrt_nonneg _)
      (Real.sqrt_nonneg _) ?_ h
    refine sum_others_scaled (isShare_wave waves unit.2.1) (isShare_part parts (star unit.2.2)) i
      fun j => ?_
    rw [RCLike.norm_conj, ← mul_pow]
    refine le_of_eq (congrArg (· ^ 2) ?_)
    rw [waveShare, partShare, size_star]
    field_simp
  · have nonzero : (WithLp.toLp 2 unit.1 : EuclideanSpace ℂ A) ≠ 0 := by
      rw [← norm_pos_iff, norm_toLp]
      exact one
    have large : (‖amount wave unit.2.1 i‖ * size (part i *ᵥ star unit.2.2)) ^ 2 ≤
        size (pullLeft (formTable wave part) unit.2.1 unit.2.2) ^ 2 := by
      rw [form, size_sum_part parts, mul_pow]
      have h := single_le_sum (f := fun j => ‖conj (amount wave unit.2.1 j)‖ ^ 2 *
        size (part j *ᵥ star unit.2.2) ^ 2) (fun _ _ => by positivity) (mem_univ i)
      simpa only [RCLike.norm_conj] using h
    have square := turning_sq nonzero
      (WithLp.toLp 2 (pullLeft (formTable wave part) unit.2.1 unit.2.2))
    rw [inner_toLp_eq, paired, norm_toLp, norm_toLp] at square
    simp only [turn, div_pow, square]
    rw [le_div_iff₀ (by positivity)]
    have same : (waveShare wave mass unit.2.1 i ^ 2 * partShare part (star unit.2.2) i ^ 2 -
        agreementOf wave part mass unit ^ 2) * (√mass * (size unit.2.1 * size unit.2.2)) ^ 2 =
          (‖amount wave unit.2.1 i‖ * size (part i *ᵥ star unit.2.2)) ^ 2 -
            (agreementOf wave part mass unit * (√mass * volume3 unit)) ^ 2 / size unit.1 ^ 2 := by
      rw [waveShare, partShare, size_star, ← volume_eq]
      field_simp
    rw [same]
    linarith

end Pulls

end Transformer.TwoBases.SelfFound
