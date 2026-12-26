module

public import Transformer.CapriMilli.V3.ActivationTraining
public import Transformer.CapriMilli.V3.Cap
public import Transformer.CapriMilli.V3.Clock
public import Transformer.CapriMilli.V3.Convergence
public import Transformer.CapriMilli.V3.ConvergenceDecayed
public import Transformer.CapriMilli.V3.ExistsWitness
public import Transformer.CapriMilli.V3.OffsetFaces
public import Transformer.CapriMilli.V3.RightAnswers
public import Transformer.CapriMilli.V3.RightProgram
public import Transformer.CapriMilli.V3.Spread
public import Transformer.CapriMilli.V3.StaysLimit
public import Transformer.CapriMilli.V3.StaysSchedule

/-!
# Capri-Milli v3

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, with the layout and AdamW of
`experiments/capri_milli_v2/capri_milli_v2.cu`; `experiments/capri_milli_v3/README.md`. Everything
is in real arithmetic.

* `V3.Defs`: the shape, the parameters and the forward pass, as `struct Reference` computes it.
* `V3.Basic`: each write has mean square below `γ²`; the logits depend only on the prefix.
* `V3.Layout`: the number of parameters; the attention is Capri's LeRoPE attention with SSMax.
* `V3.Division`: the task `(a / b + c) mod 97` and its mean cross-entropy; the zero checkpoint has
  the loss `log 97`.
* `V3.Cap`: the coordinates that AdamW decays, and the cap of the offsets' gradient.
* `V3.Training`: the field of the full batch, the update and the run.
* `V3.Analytic`, `V3.AnalyticLoss`: the logits and the mean loss are analytic at every checkpoint.
* `V3.AnalyticDamping`: the cap, at the gradient of the mean loss, is a damping as T7 needs it.
* `V3.StaysEnergy`, `V3.StaysRun`, `V3.StaysBox`, `V3.StaysDescent`, `V3.StaysLyapunov`: the energy
  of a full-batch AdamW run does not increase, for any schedule of small rates.
* `V3.StaysWitness`, `V3.StaysRight`: once the energy is below `log 2 / N`, all `N` seen triples
  stay right while the offsets and the gains are at most a bound.
* `V3.StaysRuns`, `V3.StaysSchedule`, `V3.StaysLimit`: the same for the run of T7, for the program's
  warmup and its whole schedule with any number of updates, and at the limit.
* `V3.StaysRegion`, `V3.StaysEscape`: a region with a wall of the energy keeps a run, for any
  schedule of small rates.
* `V3.ConvergenceGradient`, `V3.ConvergenceSchedule`: AdamW with a changing rate converges, or an
  undecayed number reaches a bound, while the rate stays away from `0`.
* `V3.Convergence`: this for the network, for the run of T7 and for the program's warmup, and what
  it does not cover. `V3.ConvergenceDecayed`: convergence when AdamW decays every number.
* `V3.Clock`: at any weights either every question is right, or the clock of the scores has a gap of
  at most the spread of what it leaves, and the seen loss and that spread are not both small.
* `V3.Spread`, `V3.Spread*`: a right answer passes from a seen triple to another one with the same
  `a / b` and `c` when the rows that the readout sees are near enough.
* `V3.Exists`, `V3.Exists*`: hand-written weights that answer all triples right at the recorded
  shape, and starts with right answers that have positive probability.
* `V3.RightConditions`, `V3.RightClock`, `V3.RightRegion`, `V3.RightTable`, `V3.RightAnswers`: when
  training ends at right answers, what is known of the conditions and what is not.
  `V3.RightSchedule`, `V3.RightProgram`: the same for any schedule and for the program's.
* `V3.RightRoom`: a wall of the energy without holes is above a point of its region by at most what
  turning one band of LeRoPE less adds to the loss.
* `V3.OffsetTurns`, `V3.OffsetExchange`, `V3.OffsetEnergy`, `V3.OffsetFaces`: full turns of a band
  and an exchange of two bands change no logit, so the energy never confines the offsets, and for
  some bounds of the offsets a wall without holes contradicts the rest of its conditions.
* `V3.Activation`, `V3.ActivationTraining`: the network with any analytic activation, SiLU among
  them, and the theorems of `V3.Convergence` and `V3.StaysRight` for it.
-/
