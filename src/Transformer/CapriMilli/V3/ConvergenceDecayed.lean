module

public import Transformer.CapriMilli.V3.AnalyticLoss
public import Transformer.CapriMilli.V3.Training
public import Transformer.Grokking.Protocol.AdamConvergence.PartialConvergence

/-!
# Convergence on the loss of Capri-Milli v3 when AdamW decays every number

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, for the network and its
loss; openai/grok, `training.py`, for the optimizer, `adamRun`, whose weight decay acts on every
number and which caps no gradient.

`adamRun_converges`: full-batch AdamW on the mean cross-entropy of the seen triples converges, for
every shape, from every start in the open box `decay · |x| < 1` and at every small constant rate
after the warmup. The limit balances the decay against the normalized gradient in every number.
There is no alternative as in `partialAdamRun_converges`: the decay keeps the offsets of LeRoPE and
the gains of SSMax in the box as well.

**This is not the program's update**, which leaves the offsets and the gains undecayed and divides
the gradient of the offsets by `max 1 ‖·‖`. What `Convergence` lists as not covered holds
here too: minibatches, the rate of the runs, floating point, the cooldown, and the answers of the
limit.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol (adamRun)
open Grokking.Protocol.AdamConvergence

variable {shape : Shape} {beta1 beta2 eps decay : ℝ} (activationBound : ℝ) (seen : Finset Question)

/-- **Convergence without an alternative when every number is decayed**: full-batch AdamW on the
loss of Capri-Milli v3, at every shape, with the decay on the offsets and the gains too and without
the cap of the offsets' gradient. From every start in the open box of the decay and for every small
rate all the numbers of the network converge. -/
theorem adamRun_converges (warmup : ℕ) (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (start : Weights (divisionShape shape)) (inside : ∀ i, decay * |start i| < 1) :
    let slope : Weights (divisionShape shape) → Weights (divisionShape shape) := fun point i =>
      gradient (meanLoss activationBound seen) (WithLp.toLp 2 point) i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∃ limit : Weights (divisionShape shape),
        Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ (fun _ => slope)
          start step).params) atTop (𝓝 limit) ∧
        ∀ i, decay * limit i = -(slope limit i / (|slope limit i| + eps)) :=
  adamW_converges_of_partialAdamW (analyticAt_meanLoss activationBound seen) warmup beta1_nonneg
    beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos start inside

/-- **The same at the shape and the constants of the recorded runs** (`trainedShape`,
`trainedHyper`): the box is `|x| < 100`, now for the offsets and the gains too. -/
theorem adamRun_converges_trained (start : Weights trainedShape) (inside : ∀ i, |start i| < 100) :
    let slope : Weights trainedShape → Weights trainedShape := fun point i =>
      gradient (meanLoss (shape := trainedShape) 6 seen) (WithLp.toLp 2 point) i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∃ limit : Weights trainedShape,
      Tendsto (fun step => (adamRun (trainedHyper rate) (fun _ => slope) start step).params) atTop
        (𝓝 limit) ∧
      ∀ i, 1 / 100 * limit i = -(slope limit i / (|slope limit i| + 1 / 10 ^ 8)) :=
  adamRun_converges (shape := trainedShape) 6 seen 1000 (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) start fun i => by linarith [inside i]

/-! The witnesses: a start as the program's, with the offsets `0`, the gains `1`, and a table and
matrices of any size below `100`, here `1 / 8`; for the first theorem at a small network of two
passes with the decay `1 / 2`. -/

example (seen : Finset Question) := adamRun_converges (shape := ⟨⟨2, 1, 1, 2, 3, some 5⟩, 2⟩)
  (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 2) 6 seen 10
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_half_pos
  (fun | .offset _ => 0 | .gain _ _ => 1 | _ => 1 / 8) fun i => by cases i <;> norm_num

example (seen : Finset Question) := adamRun_converges_trained seen
  (fun | .offset _ => 0 | .gain _ _ => 1 | _ => 1 / 8) fun i => by cases i <;> norm_num

end Transformer.CapriMilli.V3
