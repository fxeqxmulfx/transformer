module

public import Transformer.Landscape.SaddleAvoidance.SublevelConvergence
public import Transformer.TwoBases.SelfFound.Defs

/-!
# All units at once: what is known

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the model `twoLayerScores` of `Defs`. `TrainingTwoBases` trains the units one after
another. Here all weights of both layers are trained at the same time, by gradient descent with
weight decay on the squared error against the plain labels of all questions (`jointLoss`). Again no
character, wave or power is given.

* `joint_descent_converges`: below any level of the loss and for every small rate the run converges
  from every start to a critical point, and from almost every start to one that is not a strict
  saddle. The widths are free. How small the rate has to be is not said here. `JointRate` has a
  formula for the convergence to a critical point, but not for the second half about saddles.

**What is false.** With weight decay not almost every start finds the two bases: a ball of starts
around `0` ends in the network without weights (`joint_descent_empties` in `TrainingJointEmpty`).
Nor does every other limit that is not a strict saddle have the two bases, or answer every question:
from open sets of starts the run ends in local minima with a single wave, some with all answers
right and a table in place of the characters, some with a part of the denominators only
(`joint_descent_finds_right_answers` and `joint_descent_stops_at_a_part` in `JointMain`). Nor does a
loss far below that of a single wave ask for one character in each unit: some runs end with half of
the waves, half of the loss, all answers right and units that mix two characters evenly
(`joint_descent_ends_at_half_the_loss` in `EndsMain`).

**What is known of the two bases.** With small weight decay an open set of starts ends in a global
minimum close to them (`joint_descent_can_end_in_two_bases` in `JointTwoBases`), and every run that
comes close enough to the least loss stays there (`joint_descent_keeps_two_bases`). With the least
widths, labels reproduced exactly force the characters (`two_bases_forced` in `ForcedBases`).

**What is open.** All these starts lie near the ends. How many of the usual random starts find the
two bases, and what a run ends with that is below `228144`, which the runs with half of the waves
come near for a small weight decay, and not close to the least loss.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory Set
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

section Decay

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

/-- **Gradient descent with weight decay converges**, for every analytic error that is not
negative: below any level and for small rates, from every start to a critical point, and from
almost every start to one that is not a strict saddle. -/
theorem decayed_descent_converges (law : Measure E) [law.IsAddHaarMeasure] {error : E → ℝ}
    (analytic : AnalyticOnNhd ℝ error univ) (nonneg : ∀ weights, 0 ≤ error weights) {decay : ℝ}
    (decay_pos : 0 < decay) (level : ℝ) :
    let loss := fun weights => error weights + decay / 2 * ‖weights‖ ^ 2
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest →
      (∀ start, loss start ≤ level → ∃ limit, gradient loss limit = 0 ∧
        Tendsto (fun step => (gradientStep loss rate)^[step] start) atTop (𝓝 limit)) ∧
      ∀ᵐ start ∂law, loss start ≤ level → ∃ limit, gradient loss limit = 0 ∧
        ¬ IsStrictSaddle loss limit ∧
        Tendsto (fun step => (gradientStep loss rate)^[step] start) atTop (𝓝 limit) := by
  intro loss
  have square : AnalyticOnNhd ℝ (fun weights : E => ‖weights‖ ^ 2) univ := by
    have h := ((innerSL ℝ (E := E)).analyticOnNhd_bilinear univ).comp
      (analyticOnNhd_id.prod analyticOnNhd_id) (mapsTo_univ _ (univ : Set E))
    refine h.congr isOpen_univ fun weights _ => ?_
    exact real_inner_self_eq_norm_sq weights
  have lossAnalytic : AnalyticOnNhd ℝ loss univ := analytic.add (analyticOnNhd_const.mul square)
  have compact : IsCompact {weights | loss weights ≤ level} := by
    refine (isCompact_closedBall (0 : E) √(2 * level / decay)).of_isClosed_subset
      (isClosed_le (continuousOn_univ.mp lossAnalytic.continuousOn) continuous_const)
      fun weights h => ?_
    rw [mem_closedBall_zero_iff]
    refine Real.le_sqrt_of_sq_le ?_
    rw [le_div_iff₀ decay_pos]
    have h' : error weights + decay / 2 * ‖weights‖ ^ 2 ≤ level := h
    linarith [nonneg weights]
  obtain ⟨first, first_pos, avoid⟩ :=
    exists_pos_measure_sublevel_tendsto_strictSaddle_eq_zero law lossAnalytic.contDiff compact
  obtain ⟨second, second_pos, converge⟩ := exists_pos_tendsto_of_mapsTo lossAnalytic.contDiff
    compact fun weights _ _ => exists_isLojasiewiczAt_of_analyticOnNhd lossAnalytic weights
  refine ⟨min first second, lt_min first_pos second_pos, fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨maps, null⟩ := avoid rate rate_pos (rate_lt.trans_le (min_le_left _ _))
  have all (start : E) (h : loss start ≤ level) :=
    converge rate rate_pos (rate_lt.trans_le (min_le_right _ _)) maps start h
  refine ⟨fun start h => (all start h).imp fun limit hlimit => hlimit.2, ?_⟩
  filter_upwards [measure_eq_zero_iff_ae_notMem.mp null] with start hstart h
  obtain ⟨limit, -, critical, tends⟩ := all start h
  exact ⟨limit, critical, fun saddle => hstart ⟨h, limit, saddle, tends⟩, tends⟩

/-- The error `x ^ 4` on the line, with weight decay `1`. -/
example := decayed_descent_converges (volume : Measure ℝ) (error := fun x : ℝ => x ^ 4)
  (fun x _ => by fun_prop) (fun x => by positivity) one_pos 1

end Decay

section Network

variable {k l : Type*} [Fintype k] [Fintype l]

/-- All weights of the two layers: three functions for every unit of the first layer and three for
every unit of the second. -/
abbrev AllWeights (k l : Type*) := EuclideanSpace ℂ
  (k × (ZMod 97 ⊕ (ZMod 97)ˣ ⊕ ZMod 97) ⊕ l × (ZMod 97 ⊕ ZMod 97 ⊕ ZMod 97))

/-- The scores of the two layers as a function of all weights. -/
def jointScores (weights : AllWeights k l) (question : Question) (candidate : ZMod 97) : ℂ :=
  twoLayerScores (channel := ZMod 97) (fun j a => weights (.inl (j, .inl a)))
    (fun j b => weights (.inl (j, .inr (.inl b)))) (fun j i => weights (.inl (j, .inr (.inr i))))
    (fun unit i => weights (.inr (unit, .inl i)))
    (fun unit c => weights (.inr (unit, .inr (.inl c))))
    (fun unit q => weights (.inr (unit, .inr (.inr q)))) question candidate

/-- Half the squared error against the plain labels of all questions. -/
noncomputable def jointError (weights : AllWeights k l) : ℝ :=
  1 / 2 * ∑ question : Question, ∑ candidate : ZMod 97,
    ‖jointScores weights question candidate - if candidate = answer question then 1 else 0‖ ^ 2

/-- The loss of the network with weight decay. -/
noncomputable def jointLoss (decay : ℝ) (weights : AllWeights k l) : ℝ :=
  jointError weights + decay / 2 * ‖weights‖ ^ 2

lemma analyticOnNhd_jointError :
    AnalyticOnNhd ℝ (jointError : AllWeights k l → ℝ) univ := by
  have weight (place) : AnalyticOnNhd ℝ (fun weights : AllWeights k l => weights place) univ :=
    (PiLp.proj 2 (fun _ => ℂ) place : AllWeights k l →L[ℝ] ℂ).analyticOnNhd _
  have score (question : Question) (candidate : ZMod 97) : AnalyticOnNhd ℝ
      (fun weights : AllWeights k l => jointScores weights question candidate) univ := by
    unfold jointScores twoLayerScores
    beta_reduce
    refine Finset.analyticOnNhd_fun_sum _ fun unit _ => ?_
    have first (i : ZMod 97) : AnalyticOnNhd ℝ (fun weights : AllWeights k l =>
        ∑ j, weights (.inl (j, .inl question.1.1)) * weights (.inl (j, .inr (.inl question.1.2))) *
          weights (.inl (j, .inr (.inr i)))) univ :=
      Finset.analyticOnNhd_fun_sum _ fun j _ => ((weight (.inl (j, .inl question.1.1))).mul
        (weight (.inl (j, .inr (.inl question.1.2))))).mul (weight (.inl (j, .inr (.inr i))))
    have read := Finset.analyticOnNhd_fun_sum (univ : Finset (ZMod 97)) fun i _ =>
      (weight (.inr (unit, .inl i))).mul (first i)
    exact (read.mul (weight (.inr (unit, .inr (.inl question.2))))).mul
      (weight (.inr (unit, .inr (.inr candidate))))
  have square {function : AllWeights k l → ℂ} (analytic : AnalyticOnNhd ℝ function univ) :
      AnalyticOnNhd ℝ (fun weights => ‖function weights‖ ^ 2) univ := by
    simp only [Complex.sq_norm, Complex.normSq_apply]
    have real := (Complex.reCLM.analyticOnNhd univ).comp analytic (mapsTo_univ _ _)
    have imaginary := (Complex.imCLM.analyticOnNhd univ).comp analytic (mapsTo_univ _ _)
    exact (real.mul real).add (imaginary.mul imaginary)
  unfold jointError
  exact analyticOnNhd_const.mul (Finset.analyticOnNhd_fun_sum _ fun question _ =>
    Finset.analyticOnNhd_fun_sum _ fun candidate _ =>
      square ((score question candidate).sub analyticOnNhd_const))

/-- **All units at once, with weight decay: the run converges to a critical point**, from almost
every start to one that is not a strict saddle. The network without weights is such a limit
(`joint_descent_empties`). So are networks with the two bases (`JointTwoBases`), and local minima
with a single wave that need neither have the characters nor answer every question (`JointMain`). -/
theorem joint_descent_converges {decay : ℝ} (decay_pos : 0 < decay) (level : ℝ) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest →
      (∀ start : AllWeights k l, jointLoss decay start ≤ level →
        ∃ limit, gradient (jointLoss decay) limit = 0 ∧ Tendsto
          (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop (𝓝 limit)) ∧
      ∀ᵐ start : AllWeights k l, jointLoss decay start ≤ level →
        ∃ limit, gradient (jointLoss decay) limit = 0 ∧
          ¬ IsStrictSaddle (jointLoss decay) limit ∧ Tendsto
            (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop (𝓝 limit) :=
  decayed_descent_converges volume analyticOnNhd_jointError (fun weights => by
    unfold jointError; positivity) decay_pos level

/-- The widths of `two_bases_found` and weight decay `1`. -/
example := joint_descent_converges (k := Fin 97) (l := Fin 97) one_pos 1

end Network

end Transformer.TwoBases.SelfFound
