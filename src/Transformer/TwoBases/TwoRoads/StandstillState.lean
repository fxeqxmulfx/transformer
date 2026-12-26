module

public import Transformer.TwoBases.TwoRoads.SteepestUnit

/-!
# With a weight decay the standstill is a local minimum too

Source: `experiments/capri_milli_convergence/task.md`, hypothesis A: "The standstill is a saddle."
In the network of `Defs` the standstill is the state in which all weights of both roads are `0`.

* `standstill_loss_le`: as long as the mean size of the parts of each road is at most `3 / 2` of the
  weight decay over the road's gain, `√9312` or `√4656`, the loss is no lower than at the
  standstill.
* `standstill_minimum`: so with a positive weight decay the standstill is a local minimum.
* `standstill_not_minimum`: without a weight decay it is not one.

The reason is that of `common_unit_minimum` and `other_unit_minimum` in `SteepestUnit`: near `0` the
third power that a product of three parts wins is less than the second power that it pays. So those
two theorems do not set the states with one steepest unit apart from the standstill.

**What this does not say.** It is the plain weight decay in the loss of a network whose tables are
free weights. AdamW takes its decay apart from the slope, and the trained network has other layers.
And a local minimum need not be the least loss: at the decay `1` one Legendre unit of the size `4`
has a lower one (`Costs`, the last example).
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Filter InnerProductSpace Topology
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)
open Transformer.TwoBases.Standstill (partMean)

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] {decay : ℝ}

/-- **Near `0` nothing lowers the loss**: the mean size of the parts of each road is at most `3 / 2`
of the weight decay over the gain of the road. -/
theorem standstill_loss_le {common : CommonWeights k} {other : OtherWeights l}
    (small : √9312 * partMean 3 common ≤ 3 / 2 * decay)
    (small' : √4656 * partMean 3 other ≤ 3 / 2 * decay) :
    networkLoss decay (0 : CommonWeights k) (0 : OtherWeights l) ≤
      networkLoss decay common other := by
  have none : commonScores (0 : CommonWeights k) = 0 := by
    simpa [commonScores] using roadScores_smul commonCut 0 (0 : CommonWeights k)
  have none' : otherScores (0 : OtherWeights l) = 0 := by
    simpa [otherScores] using roadScores_smul otherCut 0 (0 : OtherWeights l)
  have square := norm_sub_sq_real (commonScores common + otherScores other) missedScores
  have held := inner_missedScores_commonScores_le common
  have held' := inner_missedScores_otherScores_le other
  have long : partMean 3 common ^ 2 = ‖common‖ ^ 2 / 3 := by
    rw [partMean, Real.sq_sqrt (by positivity)]
    norm_num
  have long' : partMean 3 other ^ 2 = ‖other‖ ^ 2 / 3 := by
    rw [partMean, Real.sq_sqrt (by positivity)]
    norm_num
  have cube := mul_le_mul_of_nonneg_right small (sq_nonneg (partMean 3 common))
  have cube' := mul_le_mul_of_nonneg_right small' (sq_nonneg (partMean 3 other))
  rw [long] at cube
  rw [long'] at cube'
  rw [real_inner_comm, inner_add_right] at square
  rw [networkLoss_eq, roadsLoss, roadsLoss, square, none, none', add_zero, zero_sub, norm_neg,
    norm_zero, norm_zero]
  rw [show √9312 * partMean 3 common ^ 3 =
    √9312 * partMean 3 common * partMean 3 common ^ 2 by ring, long] at held
  rw [show √4656 * partMean 3 other ^ 3 = √4656 * partMean 3 other * partMean 3 other ^ 2 by ring,
    long'] at held'
  linarith [sq_nonneg ‖commonScores common + otherScores other‖]

/-- Weights near `0` have small parts. -/
lemma eventually_partMean_le {Weight : Type*} [NormedAddCommGroup Weight] (gain : ℝ)
    (decay_pos : 0 < decay) : ∀ᶠ weight : Weight in 𝓝 0, gain * partMean 3 weight ≤
      3 / 2 * decay := by
  have steady : Continuous fun weight : Weight => gain * partMean 3 weight := by
    unfold partMean
    fun_prop
  have value : Tendsto (fun weight : Weight => gain * partMean 3 weight) (𝓝 0) (𝓝 0) :=
    steady.tendsto' 0 0 (by simp [partMean])
  exact (value.eventually (gt_mem_nhds (by positivity))).mono fun _ less => less.le

/-- **With a positive weight decay the standstill is a local minimum of the whole network.** -/
theorem standstill_minimum (decay_pos : 0 < decay) :
    IsLocalMin (fun place : CommonWeights k × OtherWeights l => networkLoss decay place.1 place.2)
      (0, 0) := by
  have one : ∀ᶠ place : CommonWeights k × OtherWeights l in 𝓝 (0, 0),
      √9312 * partMean 3 place.1 ≤ 3 / 2 * decay :=
    (continuous_fst.tendsto (0, 0)).eventually
      (p := fun weight : CommonWeights k => √9312 * partMean 3 weight ≤ 3 / 2 * decay)
      (eventually_partMean_le _ decay_pos)
  have two : ∀ᶠ place : CommonWeights k × OtherWeights l in 𝓝 (0, 0),
      √4656 * partMean 3 place.2 ≤ 3 / 2 * decay :=
    (continuous_snd.tendsto (0, 0)).eventually
      (p := fun weight : OtherWeights l => √4656 * partMean 3 weight ≤ 3 / 2 * decay)
      (eventually_partMean_le _ decay_pos)
  filter_upwards [one, two] with place small small'
  exact standstill_loss_le small small'

/-- **Without a weight decay the standstill is no local minimum**: a small sine in the other road
lowers the loss. -/
theorem standstill_not_minimum [Nonempty k] [Nonempty l] :
    ¬ IsLocalMin (fun place : CommonWeights k × OtherWeights l => networkLoss 0 place.1 place.2)
      (0, 0) := by
  classical
  have still := common_unit_not_minimum (k := k) (l := l) 0 (Classical.arbitrary k)
  rwa [zero_smul] at still

/-- Small weights at the decay `1`: a Legendre unit of the size `1 / 100` does not lower the
loss. -/
example : networkLoss 1 (0 : CommonWeights (Fin 2)) (0 : OtherWeights (Fin 3)) ≤
    networkLoss 1 ((1 / 100 : ℝ) • legendreWeights (0 : Fin 2)) (0 : OtherWeights (Fin 3)) := by
  have steep := sqrt_common_bounds.2
  norm_num at steep
  have square : ‖(1 / 100 : ℝ) • legendreWeights (0 : Fin 2)‖ ^ 2 = 3 * (1 / 100) ^ 2 := by
    rw [norm_smul, mul_pow, norm_sq_legendreWeights, Real.norm_of_nonneg (by norm_num)]
    ring
  have size : partMean 3 ((1 / 100 : ℝ) • legendreWeights (0 : Fin 2)) = 1 / 100 := by
    rw [partMean, square]
    push_cast
    rw [mul_div_cancel_left₀ _ (by norm_num), Real.sqrt_sq (by norm_num)]
  have none : partMean 3 (0 : OtherWeights (Fin 3)) = 0 := by
    rw [partMean, norm_zero, zero_pow two_ne_zero, zero_div, Real.sqrt_zero]
  refine standstill_loss_le ?_ ?_
  · rw [size]
    linarith
  · rw [none]
    norm_num

/-- One network of five units: with the decay `1` the standstill is a local minimum, without a decay
it is not. -/
example : IsLocalMin (fun place : CommonWeights (Fin 2) × OtherWeights (Fin 3) =>
      networkLoss 1 place.1 place.2) (0, 0) ∧
    ¬ IsLocalMin (fun place : CommonWeights (Fin 2) × OtherWeights (Fin 3) =>
      networkLoss 0 place.1 place.2) (0, 0) :=
  ⟨standstill_minimum one_pos, standstill_not_minimum⟩

end Transformer.TwoBases.TwoRoads
