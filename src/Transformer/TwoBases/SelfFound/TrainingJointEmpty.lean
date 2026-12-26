module

public import Transformer.TwoBases.SelfFound.TrainingFlat
public import Transformer.TwoBases.SelfFound.TrainingJoint

/-!
# All units at once: small starts empty the network

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

A score is a sum of products of six weights, so near the network without weights the error is flat:
its derivative vanishes faster than the weights (`isFlatAtZero_jointError`). There weight decay wins
(`flat_descent_empties` of `TrainingFlat`).

* `joint_descent_empties`: with weight decay there is a ball of starts around `0` from which every
  run with a rate of at most `1 / decay` converges to `0`, the network whose scores are all `0`.

So with weight decay it is false that almost every start finds the two bases when all units are
trained at once: the starts that do not have positive measure. These are not the only ones:
`JointMain` has starts of positive measure whose runs end with a single wave, and `JointTwoBases`
has some that end with the two bases. What is open is where the usual random starts go. The
trainings of `TrainingTwoBases` do not empty the network, for each round sets the functions of a
unit to size `1`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter Topology MeasureTheory
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

lemma contDiff_weight (place) :
    ContDiff ℝ 1 fun weights : AllWeights k l => weights place :=
  (PiLp.proj 2 (fun _ => ℂ) place : AllWeights k l →L[ℝ] ℂ).contDiff

/-- What one unit of the second layer reads, as a function of all weights. -/
def jointRead (weights : AllWeights k l) (pair : Pair) (unit : l) : ℂ :=
  ∑ i, weights (.inr (unit, .inl i)) * ∑ j, weights (.inl (j, .inl pair.1)) *
    weights (.inl (j, .inr (.inl pair.2))) * weights (.inl (j, .inr (.inr i)))

lemma contDiff_jointRead (pair : Pair) (unit : l) :
    ContDiff ℝ 1 fun weights : AllWeights k l => jointRead weights pair unit := by
  unfold jointRead
  exact ContDiff.sum fun i _ => (contDiff_weight _).mul (ContDiff.sum fun j _ =>
    ((contDiff_weight _).mul (contDiff_weight _)).mul (contDiff_weight _))

lemma contDiff_jointScores (question : Question) (candidate : ZMod 97) :
    ContDiff ℝ 1 fun weights : AllWeights k l => jointScores weights question candidate :=
  ContDiff.sum fun unit _ => ((contDiff_jointRead question.1 unit).mul (contDiff_weight _)).mul
    (contDiff_weight _)

/-- Without weights every score is `0`. -/
lemma jointScores_zero (question : Question) (candidate : ZMod 97) :
    jointScores (0 : AllWeights k l) question candidate = 0 := by
  simp [jointScores, twoLayerScores]

lemma isFlatAtZero_jointScores (question : Question) (candidate : ZMod 97) :
    IsFlatAtZero fun weights : AllWeights k l => jointScores weights question candidate := by
  have unit_flat (unit : l) : IsFlatAtZero fun weights : AllWeights k l =>
      weights (.inr (unit, .inr (.inr candidate))) *
        (jointRead weights question.1 unit * weights (.inr (unit, .inr (.inl question.2)))) :=
    isFlatAtZero_mul (contDiff_weight _)
      ((contDiff_jointRead question.1 unit).mul (contDiff_weight _)) rfl (by simp)
      (fderiv_mul_zero (contDiff_jointRead question.1 unit) (contDiff_weight _)
        (by simp [jointRead]) rfl)
  have smooth (unit : l) : ContDiff ℝ 1 fun weights : AllWeights k l =>
      weights (.inr (unit, .inr (.inr candidate))) *
        (jointRead weights question.1 unit * weights (.inr (unit, .inr (.inl question.2)))) :=
    (contDiff_weight _).mul ((contDiff_jointRead question.1 unit).mul (contDiff_weight _))
  have total := isFlatAtZero_sum Finset.univ (fun unit => (smooth unit).differentiable one_ne_zero)
    unit_flat
  convert total using 2 with weights
  exact Finset.sum_congr rfl fun unit _ => mul_comm _ _

/-- The error of the network is flat at `0`. -/
lemma isFlatAtZero_jointError : IsFlatAtZero (jointError : AllWeights k l → ℝ) := by
  have smooth (question : Question) (candidate : ZMod 97) : Differentiable ℝ
      fun weights : AllWeights k l => jointScores weights question candidate :=
    (contDiff_jointScores question candidate).differentiable one_ne_zero
  have square (question : Question) (candidate : ZMod 97) : Differentiable ℝ
      fun weights : AllWeights k l => ‖jointScores weights question candidate -
        if candidate = answer question then 1 else 0‖ ^ 2 :=
    ((smooth question candidate).sub_const _).norm_sq ℝ
  refine isFlatAtZero_const_mul (1 / 2) (Differentiable.fun_sum fun question _ =>
    Differentiable.fun_sum fun candidate _ => square question candidate) ?_
  exact isFlatAtZero_sum _ (fun question => Differentiable.fun_sum fun candidate _ =>
    square question candidate) fun question => isFlatAtZero_sum _ (square question) fun candidate =>
      isFlatAtZero_norm_sub_sq (smooth question candidate)
        (isFlatAtZero_jointScores question candidate) _

/-- **With weight decay small starts empty the network.** There is a ball of starts around `0` from
which gradient descent on all weights at once, with any rate of at most `1 / decay`, converges to
`0`, where every score is `0`. So the starts that empty the network have positive measure, and it is
false that almost every start finds the two bases in this training. -/
theorem joint_descent_empties {decay : ℝ} (decay_pos : 0 < decay) :
    ∃ radius > 0, ∀ rate, 0 < rate → rate * decay ≤ 1 →
      (∀ start : AllWeights k l, ‖start‖ < radius → Tendsto
        (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop (𝓝 0)) ∧
      0 < volume {start : AllWeights k l | Tendsto
        (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop (𝓝 0)} := by
  have smooth : Differentiable ℝ (jointError : AllWeights k l → ℝ) := fun weights =>
    (analyticOnNhd_jointError weights (Set.mem_univ _)).differentiableAt
  obtain ⟨radius, radius_pos, empties⟩ :=
    flat_descent_empties smooth isFlatAtZero_jointError decay_pos
  refine ⟨radius, radius_pos, fun rate rate_pos rate_le => ⟨empties rate rate_pos rate_le,
    (Metric.measure_ball_pos volume 0 radius_pos).trans_le (measure_mono fun start hstart => ?_)⟩⟩
  exact empties rate rate_pos rate_le start (mem_ball_zero_iff.mp hstart)

/-- The widths of `two_bases_found` and weight decay `1`. -/
example := joint_descent_empties (k := Fin 97) (l := Fin 97) one_pos

end Transformer.TwoBases.SelfFound
