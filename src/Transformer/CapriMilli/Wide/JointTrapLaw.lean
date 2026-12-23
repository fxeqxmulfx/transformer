module

public import Transformer.CapriMilli.Wide.JointTrap
public import Transformer.Grokking.Protocol.AdamConvergence.RegionNetwork

/-!
# A much wider Capri-Milli, all weights trained together: the trap has positive probability

The program draws the table and the matrices from centered Gaussians and starts the offsets at `0`
and the gains at `1`. An open set of such starts, of positive probability, lies in the trap of
`JointTrap.lean` (`joint_training_fails_with_positive_probability`): from each of them gradient
descent on all weights with weight decay, at any rate up to `1 / decay`, converges to weights at
which every logit is `0` and no question is answered. This holds for every shape and so for every
width of the feed-forward layer.

So for joint training "with probability as close to `1` as one likes" cannot come from the width at
a fixed law of the start and a fixed decay by an argument that covers almost every start: a set of
positive probability has to be left out. The probability of the trap is not computed, and nothing
here says that it is not extremely small or that it is the reason of any failed run.

That joint training can also succeed with positive probability is known for the program's AdamW at
the trained shape: `CapriMilli.V3.ExistsTraining`.

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, which
`experiments/capri_milli_v3` shares, for the law of the start; plain gradient descent with decay on
the full table is chosen here.
-/

@[expose] public section

open Filter Topology MeasureTheory
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Landscape.SaddleAvoidance (gradientStep)

namespace Transformer.CapriMilli.Wide

/-- The start with the program's offsets and gains, and `0` everywhere else. -/
noncomputable def silentStart (shape : Shape) : EuclideanSpace ℝ (Coordinate shape) :=
  WithLp.toLp 2 fun coordinate => if decays coordinate then 0 else undecayedStart shape coordinate

theorem silent_silentStart (shape : Shape) : Silent (silentStart shape) :=
  fun _ decayed => ite_eq_left decayed

variable {shape : Shape}

/-- **Joint training fails with positive probability, at every width.** -/
theorem joint_training_fails_with_positive_probability (activationBound : ℝ) {decay : ℝ}
    (decay_pos : 0 < decay) {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) :
    ∃ starts : Set (Weights (divisionShape shape)), IsOpen starts ∧
      0 < initialLaw decays variance (undecayedStart (divisionShape shape)) starts ∧
      ∀ rate, 0 < rate → rate * decay ≤ 1 → ∀ start ∈ starts,
        ∃ limit : EuclideanSpace ℝ (Coordinate (divisionShape shape)),
          Tendsto (fun step => (gradientStep (jointLoss (shape := shape) activationBound decay)
            rate)^[step] (WithLp.toLp 2 start)) atTop (𝓝 limit) ∧
          ∀ question : Question,
            questionLogits activationBound (WithLp.ofLp limit) question = 0 ∧
            questionLoss activationBound (WithLp.ofLp limit) question = Real.log 97 ∧
            ¬ LargestLogit activationBound (WithLp.ofLp limit) question := by
  obtain ⟨radius, radius_pos, trapped⟩ := joint_trap (silent_silentStart (divisionShape shape))
    activationBound decay_pos one_pos
  have continuous : Continuous fun start : Weights (divisionShape shape) =>
      (WithLp.toLp 2 start : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :=
    PiLp.continuous_toLp 2 _
  refine ⟨(fun start => WithLp.toLp 2 start) ⁻¹' Metric.ball (silentStart (divisionShape shape))
    radius, Metric.isOpen_ball.preimage continuous, ?_, fun rate rate_pos small start member => ?_⟩
  · refine initialLaw_pos_of_mem_nhds decays variance_pos
      (witness := WithLp.ofLp (silentStart (divisionShape shape)))
      (fun coordinate free => ite_eq_right free) ?_
    exact continuous.continuousAt.preimage_mem_nhds (Metric.ball_mem_nhds _ radius_pos)
  · obtain ⟨-, limit, silent, converges⟩ := trapped rate rate_pos small _ member
    exact ⟨limit, converges, fun question => ⟨silent.questionLogits_eq activationBound question,
      questionLoss_of_table_eq_zero activationBound
        (fun token channel => silent (.table token channel) rfl) question,
      silent.not_largestLogit activationBound question⟩⟩

/-! The witness, at the trained shape, with the variance `1` and the decay `1 / 100` of the runs. -/

example := joint_training_fails_with_positive_probability (shape := trainedShape) 6
  (decay := 1 / 100) (by norm_num) (variance := 1) fun _ _ => one_pos

end Transformer.CapriMilli.Wide
