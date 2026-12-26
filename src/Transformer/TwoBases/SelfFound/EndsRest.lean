module

public import Transformer.TwoBases.SelfFound.EndsTables
public import Transformer.TwoBases.SelfFound.JointQuiet

/-!
# The loss near weights with the same table at every wave

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `eventually_le_jointLoss`: near weights with the same table at every wave (`EvenTables`) the loss
  has an explicit lower bound, among the weights that leave the other units of the second layer
  empty.

The bound is a number, and that it is the loss of a network is another matter. It is the loss of
the network in `EndsNetwork` at the sizes of `exists_rest_scales`, and so this network is a local
minimum (`exists_sharedNetwork_minimum`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] {waves : Finset (ZMod 97)ˣ} (reader : waves ↪ l)

variable [Fintype l]

/-- **The loss near weights with the same table at every wave, from below.** Let the tables of
`point` be `depth ^ 3` times the identity and its readers have the strength `height`, where `rests`
and `pace` tie `depth` and `height` to the weight decay. Then near `point` no weights have a loss
below `451632 + 9312 * n * well 1 depth depth`, for `n` waves, among those that leave the units of
the second layer without a wave empty.

**What it does not say**: that `point` has this loss. It may lie higher, and then weights near it
can have a smaller loss than `point`. -/
theorem eventually_le_jointLoss [Nonempty waves] {depth height root decay : ℝ}
    (depth_pos : 0 < depth) (height_pos : 0 < height) (decay_pos : 0 < decay)
    (deep : 5 < 6 * depth ^ 3) (shallow : depth ^ 3 < 1)
    (root_eq : root ^ 6 = 97 * waves.card)
    (rests : decay * (√(864 * waves.card) * root) =
      9312 * waves.card * (3 * (depth ^ 2 * (1 - depth ^ 3))))
    (pace : decay * height = 9312 * (depth ^ 3 * (1 - depth ^ 3)))
    {point : AllWeights k l} (tables : EvenTables reader depth height point) :
    ∀ᶠ weights in 𝓝 point, (∀ u ∉ Set.range reader, ∀ index, weights (.inr (u, index)) = 0) →
      451632 + 9312 * waves.card * well 1 depth depth ≤ jointLoss decay weights := by
  have card_pos := card_waves_pos (waves := waves)
  have strengths := tables.strengthAt_pos height_pos
  have level_eq := tables.levelAt_eq depth_pos height_pos
  have diagonal_eq := tables.meanDiagonal_eq height_pos
  have diagonal_pos : 0 < meanDiagonal
      (meanTable (tableAt reader point) (strengthAt reader point)) := by
    rw [diagonal_eq]; exact pow_pos depth_pos 3
  have diagonalContinuous := continuousAt_meanDiagonal strengths
  have levelContinuous : ContinuousAt (fun weights : AllWeights k l =>
      levelAt reader weights) point := diagonalContinuous.rpow_const (Or.inl diagonal_pos.ne')
  -- what `le_jointLoss_of_near` asks for holds near the point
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
      rw [tables.aside r wave own, norm_zero]
      exact decay_pos
  have nears : ∀ᶠ weights in 𝓝 point, 97 * frobeniusSq (1 - meanTable (tableAt reader weights)
      (strengthAt reader weights)) < decay * meanStrength (strengthAt reader weights) / 3 :=
    ((continuousAt_one_sub_meanTable strengths).const_mul 97).eventually_lt
      (((continuousAt_meanStrength strengths).const_mul decay).div_const 3)
      (tables.near_lt depth_pos height_pos deep shallow pace)
  have steeps : ∀ᶠ weights in 𝓝 point, decay * (√(864 * waves.card) * root *
      levelAt reader weights) * (5 / 576) <
        97 * waves.card / 2 * (levelAt reader weights ^ 3) ^ 2 := by
    exact ((continuousAt_const.mul (continuousAt_const.mul levelContinuous)).mul
      continuousAt_const).eventually_lt (continuousAt_const.mul ((levelContinuous.pow 3).pow 2))
        (tables.steep_lt depth_pos height_pos deep rests)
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
        rw [tables.evenShare_eq height_pos]; norm_num),
    diagonalContinuous.eventually_const_lt diagonal_pos,
    (continuousAt_unevenness strengths diagonal_pos).eventually_lt_const (show frobeniusSq
      (unevenness (meanTable (tableAt reader point) (strengthAt reader point))) < 1 / 16 by
        rw [tables.unevenness_eq depth_pos height_pos]; simp [frobeniusSq])] with
    weights aside near steep bottom strong shares diagonal even idle
  refine le_trans ?_ (le_jointLoss_of_near reader decay_pos.le root_eq rests idle aside strong
    (fun r => (shares r).le) diagonal even.le near.le steep.le)
  have : 0 ≤ 9312 * (waves.card : ℝ) := by positivity
  linarith [mul_le_mul_of_nonneg_left bottom this]

end Transformer.TwoBases.SelfFound
