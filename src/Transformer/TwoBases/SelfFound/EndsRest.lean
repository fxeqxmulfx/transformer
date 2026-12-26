module

public import Transformer.TwoBases.SelfFound.EndsContinuity
public import Transformer.TwoBases.SelfFound.JointQuiet

/-!
# A network at rest whose first layer serves several waves

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `SharedRest`: what is used of such a network. The table of each wave is the same multiple of the
  identity, the readers have one strength, and none reads anything of what is missed at the waves of
  the others.
* `eventually_le_jointLoss`: near such a network no weights have a smaller loss, among those that
  leave the other units of the second layer empty.

What the units of the first layer hold is not part of `SharedRest`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] {waves : Finset (ZMod 97)ˣ} (reader : waves ↪ l)

/-- **A network at rest whose first layer serves several waves.** -/
structure SharedRest (depth height : ℝ) (point : AllWeights k l) : Prop where
  table : ∀ r, tableAt reader point r = ((depth ^ 3 : ℝ) : ℂ) • 1
  strength : ∀ r, strengthAt reader point r = height
  aside : ∀ (r : waves) (wave : AddChar (ZMod 97) ℂ), waveAt r ≠ wave →
    ∑ pair : Pair, conj (missed reader point wave pair) * layerRead point (reader r) pair = 0

namespace SharedRest

variable {reader} [Nonempty waves] {depth height : ℝ} {point : AllWeights k l}
  (rest : SharedRest reader depth height point) (depth_pos : 0 < depth) (height_pos : 0 < height)

include rest

omit [Nonempty waves] in
lemma thinness_eq : thinness (strengthAt reader point) = waves.card * (height ^ 3)⁻¹ := by
  simp only [thinness, rest.strength, sum_const, card_univ, Fintype.card_coe, nsmul_eq_mul]

include height_pos

omit [Nonempty waves] in
lemma strengthAt_pos (r : waves) : 0 < strengthAt reader point r := by
  rw [rest.strength]; exact height_pos

lemma meanTable_eq : meanTable (tableAt reader point) (strengthAt reader point) =
    ((depth ^ 3 : ℝ) : ℂ) • 1 := by
  have height_ne : (((height ^ 3)⁻¹ : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (inv_ne_zero (pow_pos height_pos 3).ne')
  have card_ne : (waves.card : ℂ) ≠ 0 := by exact_mod_cast (card_waves_pos (waves := waves)).ne'
  simp only [meanTable, rest.thinness_eq, rest.strength, rest.table, sum_const, card_univ,
    Fintype.card_coe, ← Nat.cast_smul_eq_nsmul ℂ, smul_smul]
  congr 1
  push_cast at height_ne ⊢
  field_simp

lemma evenShare_eq (r : waves) : evenShare (strengthAt reader point) r = 1 := by
  have := card_waves_pos (waves := waves)
  have := (pow_pos height_pos 3).ne'
  rw [evenShare, rest.thinness_eq, rest.strength]
  field_simp

lemma meanStrength_eq : meanStrength (strengthAt reader point) = height := by
  have strengths := rest.strengthAt_pos height_pos
  refine (pow_left_inj₀ (meanStrength_pos strengths).le height_pos.le three_ne_zero).mp ?_
  rw [meanStrength_cube strengths, rest.thinness_eq]
  have := card_waves_pos (waves := waves)
  have := (pow_pos height_pos 3).ne'
  field_simp

lemma meanDiagonal_eq :
    meanDiagonal (meanTable (tableAt reader point) (strengthAt reader point)) = depth ^ 3 := by
  rw [rest.meanTable_eq height_pos, meanDiagonal, Matrix.trace_smul, Matrix.trace_one, smul_eq_mul,
    Complex.re_ofReal_mul, Complex.natCast_re, mul_div_assoc, div_self, mul_one]
  rw [card_nonzero]
  norm_num

include depth_pos

lemma unevenness_eq :
    unevenness (meanTable (tableAt reader point) (strengthAt reader point)) = 0 := by
  rw [unevenness, rest.meanDiagonal_eq height_pos, rest.meanTable_eq height_pos, smul_smul,
    inv_mul_cancel₀, one_smul, sub_self]
  exact Complex.ofReal_ne_zero.mpr (pow_pos depth_pos 3).ne'

lemma levelAt_eq : levelAt reader point = depth := by
  rw [levelAt, rest.meanDiagonal_eq height_pos, ← Real.rpow_natCast,
    ← Real.rpow_mul depth_pos.le]
  norm_num

end SharedRest

variable [Fintype l]

/-- **Near a network at rest no weights have a smaller loss**, among those that leave the units of
the second layer without a wave empty. -/
theorem eventually_le_jointLoss [Nonempty waves] {depth height root decay : ℝ}
    (depth_pos : 0 < depth) (height_pos : 0 < height) (decay_pos : 0 < decay)
    (deep : 5 < 6 * depth ^ 3) (shallow : depth ^ 3 < 1)
    (root_eq : root ^ 6 = 97 * waves.card)
    (rests : decay * (√(864 * waves.card) * root) =
      9312 * waves.card * (3 * (depth ^ 2 * (1 - depth ^ 3))))
    (pace : decay * height = 9312 * (depth ^ 3 * (1 - depth ^ 3)))
    {point : AllWeights k l} (rest : SharedRest reader depth height point) :
    ∀ᶠ weights in 𝓝 point, (∀ u ∉ Set.range reader, ∀ index, weights (.inr (u, index)) = 0) →
      451632 + 9312 * waves.card * well 1 depth depth ≤ jointLoss decay weights := by
  have card_pos := card_waves_pos (waves := waves)
  have strengths := rest.strengthAt_pos height_pos
  have level_eq := rest.levelAt_eq depth_pos height_pos
  have diagonal_eq := rest.meanDiagonal_eq height_pos
  have diagonal_pos : 0 < meanDiagonal
      (meanTable (tableAt reader point) (strengthAt reader point)) := by
    rw [diagonal_eq]; exact pow_pos depth_pos 3
  have even_eq := rest.unevenness_eq depth_pos height_pos
  have diagonalContinuous := continuousAt_meanDiagonal strengths
  have levelContinuous : ContinuousAt (fun weights : AllWeights k l =>
      levelAt reader weights) point := diagonalContinuous.rpow_const (Or.inl diagonal_pos.ne')
  -- what is asked holds near the network at rest
  have asides : ∀ᶠ weights in 𝓝 point, ∀ (r : waves) (wave : AddChar (ZMod 97) ℂ),
      waveAt r ≠ wave → ‖∑ pair : Pair, conj (missed reader weights wave pair) *
        layerRead weights (reader r) pair‖ ≤ decay := by
    refine eventually_all.mpr fun r => eventually_all.mpr fun wave => ?_
    by_cases own : waveAt r = wave
    · exact Eventually.of_forall fun _ differs => absurd own differs
    · have h : Continuous fun weights : AllWeights k l => ‖∑ pair : Pair,
          conj (missed reader weights wave pair) * layerRead weights (reader r) pair‖ := by
        fun_prop
      refine ((h.tendsto point).eventually_lt_const ?_).mono fun _ less _ => less.le
      rw [rest.aside r wave own, norm_zero]
      exact decay_pos
  have nears : ∀ᶠ weights in 𝓝 point, 97 * frobeniusSq (1 - meanTable (tableAt reader weights)
      (strengthAt reader weights)) < decay * meanStrength (strengthAt reader weights) / 3 :=
    ((continuousAt_one_sub_meanTable strengths).const_mul 97).eventually_lt
      (((continuousAt_meanStrength strengths).const_mul decay).div_const 3) (by
      have card : (Fintype.card (ZMod 97)ˣ : ℝ) = 96 := by rw [card_nonzero]; norm_num
      rw [frobeniusSq_one_sub diagonal_pos.ne', even_eq, diagonal_eq,
        rest.meanStrength_eq height_pos, pace, card]
      simp only [frobeniusSq, Matrix.zero_apply, norm_zero, ne_eq, OfNat.ofNat_ne_zero,
        not_false_eq_true, zero_pow, sum_const_zero, mul_zero, add_zero]
      nlinarith [mul_pos (sub_pos.mpr shallow) (by linarith : 0 < depth ^ 3 - 3 * (1 - depth ^ 3))])
  have steeps : ∀ᶠ weights in 𝓝 point, decay * (√(864 * waves.card) * root *
      levelAt reader weights) * (5 / 576) <
        97 * waves.card / 2 * (levelAt reader weights ^ 3) ^ 2 := by
    refine ((continuousAt_const.mul (continuousAt_const.mul levelContinuous)).mul
      continuousAt_const).eventually_lt (continuousAt_const.mul
        ((levelContinuous.pow 3).pow 2)) ?_
    change decay * (√(864 * waves.card) * root * levelAt reader point) * (5 / 576) <
      97 * waves.card / 2 * (levelAt reader point ^ 3) ^ 2
    rw [level_eq, ← mul_assoc, rests]
    have := mul_pos (mul_pos card_pos (pow_pos depth_pos 3))
      (by linarith : 0 < depth ^ 3 - 5 * (1 - depth ^ 3))
    nlinarith
  have wells : ∀ᶠ weights in 𝓝 point, well 1 depth depth ≤ well 1 depth (levelAt reader weights) :=
    by
      have h : Tendsto (fun weights : AllWeights k l => levelAt reader weights) (𝓝 point)
          (𝓝 depth) := by
        have := levelContinuous.tendsto
        rwa [level_eq] at this
      exact h.eventually (eventually_well_le depth_pos (by linarith))
  filter_upwards [asides, nears, steeps, wells,
    eventually_all.mpr fun r => 
      (continuous_strengthAt reader r).continuousAt.eventually_const_lt (strengths r),
    eventually_all.mpr fun r => (continuousAt_evenShare strengths r).eventually_lt_const
      (show evenShare (strengthAt reader point) r < 2 by
        rw [rest.evenShare_eq height_pos]; norm_num),
    diagonalContinuous.eventually_const_lt diagonal_pos,
    (continuousAt_unevenness strengths diagonal_pos).eventually_lt_const (show frobeniusSq
      (unevenness (meanTable (tableAt reader point) (strengthAt reader point))) < 1 / 16 by
        rw [even_eq]; simp [frobeniusSq])] with
    weights aside near steep bottom strong shares diagonal even idle
  refine le_trans ?_ (le_jointLoss_of_near reader decay_pos.le root_eq rests idle aside strong
    (fun r => (shares r).le) diagonal even.le near.le steep.le)
  have : 0 ≤ 9312 * (waves.card : ℝ) := by positivity
  linarith [mul_le_mul_of_nonneg_left bottom this]

end Transformer.TwoBases.SelfFound
