module

public import Transformer.TwoBases.SelfFound.SpeedExact
public import Transformer.TwoBases.SelfFound.SpeedShift
public import Transformer.TwoBases.SelfFound.SpeedUnit

/-!
# The numbers of a layer that is trained for finitely many steps

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed. In the first layer `featureMass = 1` and `mass = 96`, in the second
`featureMass = 96` and `mass = 97` (`LayerNumbers`).

`slackOf gap error reach` measures how far the features and the residual of a unit are from exact
ones. When it is small (`IsSlight`),
the bounds of `SpeedRun` hold with a small loss (`near_bounds`), and the gradient is near the exact
one (`gradient_shift_le`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate RealInnerProductSpace

/-- The numbers of the two layers for `a / b + c`. -/
structure LayerNumbers (featureMass mass : ℝ) : Prop where
  /-- Every channel is read by at least one datum. -/
  one_le : 1 ≤ featureMass
  /-- It is read by at most `96` data. -/
  le : featureMass ≤ 96
  /-- The group of second inputs has at least `96` elements. -/
  mass_ge : 96 ≤ mass
  /-- It has at most `125`. -/
  mass_le : mass ≤ 125

/-- How far features and a residual are from exact ones, in the unit of the residual. -/
def slackOf (gap error reach : ℝ) : ℝ := error + gap * reach ^ 3

/-- The features and the residual are near enough to the exact ones. -/
structure IsSlight (gap error reach : ℝ) : Prop where
  /-- The distance of the features is not negative. -/
  gap_nonneg : 0 ≤ gap
  /-- The distance of the residual is not negative. -/
  error_nonneg : 0 ≤ error
  /-- Both are small against the reach. -/
  small : slackOf gap error reach * reach ^ 3 ≤ 1

variable {featureMass mass gap error total rate : ℝ}

/-- The reach is not small. -/
lemma reach_facts (total_nonneg : 0 ≤ total) : reachOf total 5 ^ 2 = 2 * (total + 5) ∧
    0 < reachOf total 5 ∧ 31 ≤ reachOf total 5 ^ 3 := by
  have square := reachOf_sq total_nonneg (show (0 : ℝ) < 5 by norm_num)
  have positive := reachOf_pos total_nonneg (show (0 : ℝ) < 5 by norm_num)
  refine ⟨square, positive, ?_⟩
  have large : 63 / 20 ≤ reachOf total 5 := by
    refine le_of_abs_le (abs_le_of_sq_le_sq ?_ positive.le)
    rw [square]
    linarith
  exact le_trans (by norm_num) (pow_le_pow_left₀ (by norm_num) large 3)

lemma LayerNumbers.root_mem (numbers : LayerNumbers featureMass mass) :
    1 ≤ √featureMass ∧ 97 / 10 ≤ √mass ∧ √mass ≤ 56 / 5 := by
  refine ⟨Real.one_le_sqrt.mpr numbers.one_le, Real.le_sqrt_of_sq_le ?_, Real.sqrt_le_iff.mpr
    ⟨by norm_num, ?_⟩⟩
  · linarith [numbers.mass_ge]
  · linarith [numbers.mass_le]

lemma IsSlight.gap_le (slight : IsSlight gap error (reachOf total 5)) (total_nonneg : 0 ≤ total) :
    gap ≤ 1 / 900 ∧ error ≤ 1 / 31 := by
  obtain ⟨-, positive, large⟩ := reach_facts total_nonneg
  obtain ⟨gap_nonneg, error_nonneg, small⟩ := slight
  set cube := reachOf total 5 ^ 3
  rw [slackOf] at small
  have one := mul_le_mul_of_nonneg_left (mul_le_mul large large (by norm_num) (by linarith))
    gap_nonneg
  have two := mul_le_mul_of_nonneg_left large error_nonneg
  have three := mul_nonneg (mul_nonneg gap_nonneg (show 0 ≤ cube by linarith))
    (show 0 ≤ cube by linarith)
  have four := mul_nonneg error_nonneg (show 0 ≤ cube by linarith)
  constructor <;> nlinarith

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq A]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features other : D → A → ℂ}
  {residual : D → B → A → ℂ} {unit : ProductUnit A B A}

section Near

variable (parts : IsParts part) (waves : IsOrthogonal wave mass)
  (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
  (numbers : LayerNumbers featureMass mass) (total_nonneg : 0 ≤ total)
  (near : IsNear features other (formData features wave part) residual gap error)
  (slight : IsSlight gap error (reachOf total 5))

include parts waves orthogonal numbers total_nonneg near slight

/-- The bounds of `SpeedRun` for slightly wrong features and labels. -/
lemma near_bounds : ∃ low bound strength, IsBounded (formOf other) (tensorOf residual) low bound
    strength ∧ 361 / 400 * featureMass ≤ low ^ 2 ∧ bound ^ 2 ≤ 441 / 400 * featureMass ∧
      strength ≤ 53 / 50 * featureMass * √mass := by
  obtain ⟨gap_le, error_le⟩ := slight.gap_le total_nonneg
  obtain ⟨gain_ge, root_ge, root_le⟩ := numbers.root_mem
  have gain_sq := Real.sq_sqrt orthogonal.mass_pos.le
  have gap_nonneg := slight.gap_nonneg
  have error_nonneg := slight.error_nonneg
  refine ⟨_, _, _, isBounded_near parts waves orthogonal near.features (by linarith) near.residual,
    ?_, ?_, ?_⟩
  · have := pow_le_pow_left₀ (by linarith) (show 19 / 20 * √featureMass ≤ √featureMass - gap by
      linarith) 2
    rw [mul_pow, gain_sq] at this
    linarith
  · have := pow_le_pow_left₀ (by linarith) (show √featureMass + gap ≤ 21 / 20 * √featureMass by
      linarith) 2
    rw [mul_pow, gain_sq] at this
    linarith
  · have product : 97 / 10 ≤ √featureMass * √mass := by nlinarith
    have one : √featureMass * √mass + error ≤ 101 / 100 * (√featureMass * √mass) := by linarith
    have two : √featureMass + gap ≤ 101 / 100 * √featureMass := by linarith
    refine (mul_le_mul one two (by linarith) (by linarith)).trans ?_
    have own : 101 / 100 * (√featureMass * √mass) * (101 / 100 * √featureMass) =
        10201 / 10000 * (√featureMass ^ 2 * √mass) := by ring
    rw [own, gain_sq]
    have := mul_nonneg orthogonal.mass_pos.le (Real.sqrt_nonneg mass)
    linarith

/-- **The gradient that a unit follows is near the exact one.** -/
lemma gradient_shift_le (inside : Within (reachOf total 5) (vectorsOf unit)) :
    lengthSq (vectorsOf (dataGradient features (formData features wave part) unit) -
      vectorsOf (dataGradient other residual unit)) ≤
        75 / 4 * featureMass * (reachOf total 5 ^ 2 * slackOf gap error (reachOf total 5)) ^ 2 := by
  obtain ⟨gap_le, error_le⟩ := slight.gap_le total_nonneg
  obtain ⟨-, positive, large⟩ := reach_facts total_nonneg
  obtain ⟨gain_ge, root_ge, root_le⟩ := numbers.root_mem
  have gain_sq := Real.sq_sqrt orthogonal.mass_pos.le
  have gap_nonneg := slight.gap_nonneg
  have error_nonneg := slight.error_nonneg
  have h := lengthSq_slope_shift_le (formOf_split features other)
    (isBounded_exact parts waves orthogonal).triple near.isTriple (by positivity)
    (near.hasStrength parts waves orthogonal) (by simpa only [← tensorOf_sub] using near.residual)
    (isSlope_vectorsOf features (formData features wave part) unit)
    (isSlope_vectorsOf other residual unit) inside
  refine h.trans ?_
  set reach := reachOf total 5
  set gain := √featureMass
  set root := √mass
  have sum : (gain + gap) * gap * reach ^ 3 + gain * root * gap + error * gap +
      gain * (gap * reach ^ 3 + error) ≤ 5 / 2 * gain * slackOf gap error reach := by
    have wide := mul_nonneg gap_nonneg (show 0 ≤ reach ^ 3 by positivity)
    have one := mul_le_mul_of_nonneg_right gap_le wide
    have two := mul_le_mul_of_nonneg_right gain_ge wide
    have three : gain * root * gap ≤ 2 / 5 * (gain * (gap * reach ^ 3)) := by
      have : root * gap ≤ 2 / 5 * (gap * reach ^ 3) := by
        have := mul_le_mul_of_nonneg_right (show root ≤ 2 / 5 * reach ^ 3 by linarith) gap_nonneg
        linarith
      have := mul_le_mul_of_nonneg_left this (show 0 ≤ gain by linarith)
      linarith
    have four := mul_le_mul_of_nonneg_left gap_le error_nonneg
    have five := mul_le_mul_of_nonneg_right gain_ge error_nonneg
    rw [slackOf]
    linarith
  have nonneg : 0 ≤ (gain + gap) * gap * reach ^ 3 + gain * root * gap + error * gap +
      gain * (gap * reach ^ 3 + error) := by positivity
  have scaled := pow_le_pow_left₀ (mul_nonneg (sq_nonneg reach) nonneg)
    (mul_le_mul_of_nonneg_left sum (sq_nonneg reach)) 2
  refine (mul_le_mul_of_nonneg_left scaled (by norm_num : (0 : ℝ) ≤ 3)).trans_eq ?_
  rw [← gain_sq]
  ring

end Near

end Transformer.TwoBases.SelfFound
