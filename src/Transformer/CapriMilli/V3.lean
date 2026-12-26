module

public import Transformer.CapriMilli.V3.ActivationTraining
public import Transformer.CapriMilli.V3.BlindLossCurve
public import Transformer.CapriMilli.V3.Cap
public import Transformer.CapriMilli.V3.Clock
public import Transformer.CapriMilli.V3.Convergence
public import Transformer.CapriMilli.V3.ConvergenceDecayed
public import Transformer.CapriMilli.V3.ExistsSilu
public import Transformer.CapriMilli.V3.ExistsWitness
public import Transformer.CapriMilli.V3.OffsetFacesExchange
public import Transformer.CapriMilli.V3.RightAnswers
public import Transformer.CapriMilli.V3.RightProgram
public import Transformer.CapriMilli.V3.Spread
public import Transformer.CapriMilli.V3.StaysHalf
public import Transformer.CapriMilli.V3.StaysIdle
public import Transformer.CapriMilli.V3.StaysLimit
public import Transformer.CapriMilli.V3.StaysSchedule
public import Transformer.CapriMilli.V3.StaysSharp
public import Transformer.CapriMilli.V3.StaysStart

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
* `V3.StaysWrong`, `V3.StaysSeeds`: without a condition on the energy, a bound of the number of seen
  triples that a run answers wrong; the run with SiLU and the constants of the ten seeds.
  `V3.StaysLetters`, `V3.StaysZeros`: a case in which it keeps `9312` right answers.
* `V3.StaysMemory`, `V3.StaysWhile`: with SiLU all seen triples stay right while the penalty of the
  decay has not fallen too far since an update with a loss below `log 2 / N`. `V3.StaysSpeed`,
  `V3.StaysFall`, `V3.StaysRates`: so they do until the rates have added up to a number that the
  weights after that update tell. `V3.StaysHalf`: both for the seen half of the ten seeds, and which
  recorded weights meet the conditions. `V3.StaysIdle`: a case at the constants of the seeds.
  `V3.StaysStart`: a start that keeps all answers with a smaller decay.
* `V3.StaysTwin`, `V3.StaysSharp`: a loss just above `log 2 / N` with a wrong answer, for `9121`
  triples.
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
  `V3.ExistsSilu`, with `V3.ExistsHinge*`: such weights for SiLU, the activation of the ten seeds.
* `V3.RightConditions`, `V3.RightClock`, `V3.RightRegion`, `V3.RightTable`, `V3.RightAnswers`: when
  training ends at right answers, what is known of the conditions and what is not.
  `V3.RightSchedule`, `V3.RightProgram`: the same for any schedule and for the program's.
* `V3.RightRoom`: a wall of the energy without holes is above a point of its region by at most what
  turning one band of LeRoPE less adds to the loss.
* `V3.OffsetTurns`, `V3.OffsetExchange`, `V3.OffsetEnergy`, `V3.OffsetFaces`,
  `V3.OffsetFacesExchange`: full turns of a band and an exchange of two bands change no logit, so
  the energy never confines the offsets, and for the bounds of the offsets in some intervals a wall
  without holes contradicts the rest of its conditions.
* `V3.Activation`, `V3.ActivationTraining`: the network with any analytic activation, SiLU among
  them, and the theorems of `V3.Convergence` and `V3.StaysRight` for it.
* `V3.BlindLoss`, `V3.Blind*`: at a checkpoint whose attentions read of a number only whether it is
  `0`, the gradient of the loss over all questions is the gradient with labels drawn from the guess
  of the standstill, and at most 2/97 of the answers are right.
  `Transformer.TwoBases.Standstill` has the reasons.
* `V3.BlindGuess`, `V3.BlindGuessAnswers`: one such checkpoint, by hand, that answers 2/97 of the
  questions right and has nearly the least loss that goes without `a`, `b` and `c` together.
  `V3.BlindSecondOrder`, `V3.BlindLossCurve`: there the second derivative feels the right answers,
  and the training loss bends down.

**The statements beside the program.** A second reader compared the files with `struct Reference`
and `train_division` of v3 and with `Layout`, `wsd`, `finish_backward`, `adamw` and `initial` of v2,
term by term. These agree with the program, but for its arithmetic (FP32, BF16):

* the forward pass: the normalized rows of the table, for the lookup and for the readout; each norm
  `v / √(mean square + ε)`, with `ε = 10⁻⁵` for the rows and both writes and `2⁻²³` for each head of
  the queries and of the keys; the angle `t · 10000 ^ (-2 band / headWidth) · exp(offset band)`, and
  band `b` turned with `b + bands`; the factor `gain · ln(t + e) / √headWidth` and the causal
  softmax; `γ = 1 / √(2 L R)` at both writes; the loss at the position of `c` over 97 classes;
* the update: the decay by `1 - rate · decay` of the table and the matrices only; the gradient of
  the offsets, and nothing else, over `max 1` of its norm; both moments, their corrections, and `ε`
  outside of the root; the warmup `t / warmup`; the cooldown (`scheduleRate`);
* the law of the start: the variance `1 / width`, and `1 / units` for `Down`
  (`Wide.programVariance`), offsets `0` and gains `1`.

These differ, and a reader of a theorem has to look which one it has:

* *The activation.* The recorded runs of v3 have the bound `c = 6.07676355567`, the file has `6`
  now; the theorems take any `c`, or any `c > 0`. The ten seeds of
  `experiments/capri_milli_convergence/task.md` have SiLU, which is no `c`. For them there are, in
  this folder and in `Wide`, only `V3.ActivationTraining` with `V3.StaysWrong`, `V3.StaysSeeds` and
  the files from there to `V3.StaysStart` and `V3.StaysSharp`, `V3.ExistsSilu`, and
  `Wide.JointTrapSilu` with `Wide.JointUneven*`.
* *The warmup.* `V3.ExistsTraining`, `V3.StaysLimit`, `V3.RightRegion`, `V3.RightTable` and
  `V3.RightAnswers` have the rate `(t - 1) / warmup` of openai/grok, and no cooldown. The program's
  is in `V3.Convergence`, `V3.StaysRuns`, `V3.StaysSchedule` and `V3.RightProgram`.
* *The split and the batch.* `seen` is any set of triples, and every update sees all of it. The
  program has `451632` of `903264` and draws `2048` windows from them with replacement for an
  update. In v3 they are a random half. The ten seeds hide besides `500` of the `9409` pairs
  `(a / b, c)` whole: their seen triples of these pairs are exchanged for others (`Divide::hiding`).
  As the answer is `a / b + c`, no seen triple has one of `500` pairs of a `c` and an answer. In the
  full table each of the `9409` pairs of this kind occurs `96` times, and the traps of
  `Wide.JointTrap*` need that. An uneven set has no such ball for all small rates
  (`Wide.JointUnevenPairs`). The other
  theorems with `Finset.univ`, all of the rest of `Wide` among them, need the whole table too. What
  a theorem says of right answers it says of the triples of `seen`, unless it names all.
* *The rate.* Every bound of the rate here is positive and not computed; the runs had `0.003` or
  `0.01`. Those of `Stays*` are far below these rates, as the proofs give them (`V3.StaysLyapunov`,
  `V3.StaysMemory`). Only the theorems on failure (`Wide.JointTrapProgram`, `Wide.JointTrapSilu`)
  reach them, and their starts are as good as impossible (`Wide.JointTrapSize`).
* *The energy and the bound of the offsets and the gains.* `V3.StaysRight` and what follows from it
  ask for an energy below `log 2 / N`. The ten seeds, right on all seen triples in the end, do not
  have it at their `ε` and decay (`V3.ActivationTraining`). `V3.StaysWrong` and `V3.StaysWhile` ask
  for less, and three of the ten have that after their last update. In one recorded run with the
  decay `0.1` the condition of `V3.StaysWhile` holds between files, and answers are lost all the
  same (`V3.StaysHalf`). The gains reach `100` and the offsets `13`, so with the `bound = 2` of many
  examples here these runs are in the case of an escape.
* *A right answer* is here a strictly largest logit; the program takes the first of the largest. So
  what is right here is right there, and where all logits are equal, as at the limits of the trap in
  `Wide`, no triple is right here, and the `9312` of `903264` with the answer `0` are right there.

None of the theorems says that a run from a random start finds right answers. `Convergence` ends at
a critical point, which may answer nothing; `Stays*` keeps answers that are already right for the
seen triples; the starts of `Exists*` and `Right*` answer everything right before the first update.
-/
