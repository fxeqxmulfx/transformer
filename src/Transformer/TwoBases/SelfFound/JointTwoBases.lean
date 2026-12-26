module

public import Transformer.TwoBases.SelfFound.JointNetwork

/-!
# Both layers at once: runs that end with the two bases

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `joint_descent_can_end_least`: at any widths and any positive weight decay an open set of starts
  of positive volume ends in global minima of the loss.
* `joint_descent_keeps_two_bases`: with a small weight decay every run that starts, or arrives, at a
  loss close to the least one ends with all answers right and close to a network with one Dirichlet
  character in each unit of the first layer and one wave in each unit of the second.
* `joint_descent_can_end_in_two_bases`: from `97` units in each layer on, these two together.

So this end has an open set of starts, as the ends of `JointMain` have. In all cases the starts are
near the end, and none of these theorems says where a usual random start goes.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **From an open set of starts the run ends in a global minimum**, at any widths, any positive
weight decay and every small rate.

**What it does not say.** The starts are near a global minimum. How large their set is, and which
network the minimum is, is not said; for a large weight decay it may be the one without weights. -/
theorem joint_descent_can_end_least {decay : ℝ} (decay_pos : 0 < decay) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest →
      ∃ starts : Set (AllWeights k l), IsOpen starts ∧ 0 < MeasureTheory.volume starts ∧
        ∀ start ∈ starts, ∃ limit,
          Tendsto (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop (𝓝 limit) ∧
          ∀ other : AllWeights k l, jointLoss decay limit ≤ jointLoss decay other := by
  obtain ⟨network, least⟩ := exists_minimum_network (k := k) (l := l) (channel := ZMod 97) decay_pos
  have bottom (other : AllWeights k l) :
      jointLoss decay (weightsOf network) ≤ jointLoss decay other := by
    rw [jointLoss_eq_network, jointLoss_eq_network, functionsOf_weightsOf]
    linarith [least (functionsOf other)]
  obtain ⟨largest, largest_pos, keep⟩ := exists_tendsto_near_isLocalMin
    (analyticOnNhd_jointLoss (k := k) (l := l) decay) (isCompact_singleton (x := weightsOf network))
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨starts, inside, starts_open, member⟩ := _root_.eventually_nhds_iff.mp
    (keep rate rate_pos rate_lt _ (Set.mem_singleton _) (Eventually.of_forall bottom) 1 one_pos)
  refine ⟨starts, starts_open, starts_open.measure_pos MeasureTheory.volume ⟨_, member⟩,
    fun start starts_here => ?_⟩
  obtain ⟨limit, -, value, -, tends⟩ := inside start starts_here
  exact ⟨limit, tends, fun other => value.le.trans (bottom other)⟩

/-- Widths `97` and `97` and weight decay `1`. -/
example := joint_descent_can_end_least (k := Fin 97) (l := Fin 97) one_pos

/-- **From a loss close to the least one the run ends with the two bases.** For every `distance`
there is a bound `small` on the weight decay with this property. For every small rate, every run
that starts at a loss of at most `decay / 2 * (least + small)` converges to a critical point within
`distance` of the two bases, at which all `903264` answers are right. Here `least` is the least sum
of squares of a network that reproduces the labels. The start may be any moment of a longer run.

**What it does not say.** The start is near the two bases and answers right already, for at such a
loss there are no other networks. So this says that the two bases are kept, not how a run gets
there. The bound `small` has no formula. -/
theorem joint_descent_keeps_two_bases {distance : ℝ} (distance_pos : 0 < distance) :
    ∃ small > 0, ∀ decay > 0, decay < small → ∃ largest > 0, ∀ rate, 0 < rate → rate < largest →
      ∀ start : AllWeights k l,
        jointLoss decay start ≤ decay / 2 * (6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ) + small) →
        IsNearTwoBases distance start ∧ (∀ question, PicksFirst start question (answer question)) ∧
        ∃ limit, gradient (jointLoss decay) limit = 0 ∧
          jointLoss decay limit ≤ jointLoss decay start ∧
          Tendsto (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop (𝓝 limit) ∧
          IsNearTwoBases distance limit ∧
          ∀ question, PicksFirst limit question (answer question) := by
  obtain ⟨small, small_pos, close⟩ :=
    two_bases_of_low_loss (k := k) (l := l) (channel := ZMod 97) distance_pos
  refine ⟨min small (1 / 6000), lt_min small_pos (by norm_num), fun decay decay_pos decay_lt => ?_⟩
  obtain ⟨decay_small, decay_tiny⟩ := lt_min_iff.mp decay_lt
  set level := decay / 2 * (6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ) + min small (1 / 6000)) with hlevel
  have near (weights : AllWeights k l) (low : jointLoss decay weights ≤ level) :
      IsNearTwoBases distance weights := by
    obtain ⟨near, first, second, fits, characters, extra, waves, firstIdle, secondIdle,
      ⟨h₁, h₂, h₃⟩, h₄, h₅, h₆⟩ := close decay decay_pos decay_small (functionsOf weights) (by
        rw [jointLoss_eq_network] at low
        have := mul_le_mul_of_nonneg_left (min_le_left small (1 / 6000)) decay_pos.le
        linarith)
    refine ⟨near, first, second, fits, characters, extra, waves, firstIdle, secondIdle, ?_⟩
    rintro (⟨j, a | b | channel⟩ | ⟨u, channel | c | candidate⟩)
    exacts [h₁ j a, h₂ j b, h₃ j channel, h₄ u channel, h₅ u c, h₆ u candidate]
  have right (weights : AllWeights k l) (low : jointLoss decay weights ≤ level) :=
    picksFirst_of_jointLoss_lt decay_pos.le (low.trans_lt (by
      have := least_decay_lt
      have := min_le_right small (1 / 6000 : ℝ)
      nlinarith))
  obtain ⟨largest, largest_pos, converge⟩ := exists_tendsto_critical_le
    (analyticOnNhd_jointLoss (k := k) (l := l) decay) (isCompact_jointLoss_le decay_pos level)
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt start low =>
    ⟨near start low, right start low, ?_⟩⟩
  obtain ⟨limit, critical, below, tends⟩ := converge rate rate_pos rate_lt start low
  exact ⟨limit, critical, below, tends, near limit (below.trans low), right limit (below.trans low)⟩

/-- **Both layers at once can end with the two bases.** At any widths of at least `97` and `97`, for
every `distance`, every weight decay below a bound and every small rate, there is an open set of
starts of positive volume from which gradient descent on all weights of both layers converges to a
global minimum of the loss. It answers all `903264` questions right and is within `distance` of a
network with one Dirichlet character in each used unit of the first layer and one additive wave in
each used unit of the second.

**What it does not say.** As in `joint_descent_can_end_least`, the starts are near the end. So this
end and those of `JointMain` all have starts of positive volume, and which of them the usual random
starts go to is open. The bounds have no formula. -/
theorem joint_descent_can_end_in_two_bases (firstWidth : 97 ≤ Fintype.card k)
    (secondWidth : 97 ≤ Fintype.card l) {distance : ℝ} (distance_pos : 0 < distance) :
    ∃ small > 0, ∀ decay > 0, decay < small → ∃ largest > 0, ∀ rate, 0 < rate → rate < largest →
      ∃ starts : Set (AllWeights k l), IsOpen starts ∧ 0 < MeasureTheory.volume starts ∧
        ∀ start ∈ starts, ∃ limit,
          Tendsto (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop (𝓝 limit) ∧
          (∀ other : AllWeights k l, jointLoss decay limit ≤ jointLoss decay other) ∧
          IsNearTwoBases distance limit ∧
          ∀ question, PicksFirst limit question (answer question) := by
  obtain ⟨small, small_pos, keep⟩ := joint_descent_keeps_two_bases (k := k) (l := l) distance_pos
  refine ⟨small, small_pos, fun decay decay_pos decay_lt => ?_⟩
  obtain ⟨first, first_pos, kept⟩ := keep decay decay_pos decay_lt
  obtain ⟨second, second_pos, ends⟩ := joint_descent_can_end_least (k := k) (l := l) decay_pos
  refine ⟨min first second, lt_min first_pos second_pos, fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨starts, starts_open, positive, all⟩ :=
    ends rate rate_pos (rate_lt.trans_le (min_le_right _ _))
  refine ⟨starts, starts_open, positive, fun start member => ?_⟩
  obtain ⟨limit, tends, least⟩ := all start member
  obtain ⟨cheap, value⟩ := exists_cheapest_weights firstWidth secondWidth decay
  obtain ⟨near, right, -⟩ := kept rate rate_pos (rate_lt.trans_le (min_le_left _ _)) limit
    ((least cheap).trans (value.trans_le (by nlinarith)))
  exact ⟨limit, tends, least, near, right⟩

/-- Widths `97` and `97` as in `two_bases_found`, and every weight within `1 / 100`. -/
example := joint_descent_can_end_in_two_bases (k := Fin 97) (l := Fin 97) (by simp) (by simp)
  (distance := 1 / 100) (by norm_num)

/-- There are starts with a loss that low: at widths `97` and `97` the cheapest network with the two
bases is one. -/
example : ∃ decay > 0, ∃ rate > 0, ∃ start limit : AllWeights (Fin 97) (Fin 97),
    Tendsto (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop (𝓝 limit) ∧
      IsNearTwoBases (1 / 100) limit := by
  obtain ⟨small, small_pos, keep⟩ := joint_descent_keeps_two_bases (k := Fin 97) (l := Fin 97)
    (distance := 1 / 100) (by norm_num)
  obtain ⟨largest, largest_pos, kept⟩ := keep (small / 2) (by positivity) (by linarith)
  obtain ⟨cheap, value⟩ := exists_cheapest_weights (k := Fin 97) (l := Fin 97) (by simp) (by simp)
    (small / 2)
  obtain ⟨-, -, limit, -, -, tends, near, -⟩ := kept (largest / 2) (by positivity) (by linarith)
    cheap (value.trans_le (by nlinarith))
  exact ⟨small / 2, by positivity, largest / 2, by positivity, cheap, limit, tends, near⟩

end Transformer.TwoBases.SelfFound
