module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSecondDerivative
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSeenWitness
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersUnits
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersWideFit
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersWitnessSaddle
public import Transformer.Grokking.Protocol.AdamConvergence.Descent
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchBudget
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchMilliRun
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchNotCritical
public import Transformer.Grokking.Protocol.AdamConvergence.PartialConvergence
public import Transformer.Grokking.Protocol.AdamConvergence.PartialEscape
public import Transformer.Grokking.Protocol.AdamConvergence.RateArrives
public import Transformer.Grokking.Protocol.AdamConvergence.RateExact
public import Transformer.Grokking.Protocol.AdamConvergence.RateNetwork
public import Transformer.Grokking.Protocol.AdamConvergence.RegionAnswers
public import Transformer.Grokking.Protocol.AdamConvergence.RegionEnergy
public import Transformer.Grokking.Protocol.AdamConvergence.RegionFaces
public import Transformer.Grokking.Protocol.AdamConvergence.RegionMinimum
public import Transformer.Grokking.Protocol.AdamConvergence.RegionNetwork
public import Transformer.Grokking.Protocol.AdamConvergence.RegionRoom

/-!
# Where a run of AdamW goes

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`; `adamw` and
`finish_backward` of `experiments/capri_milli_v2/capri_milli_v2.cu`, which
`experiments/capri_milli_v3` shares; `review/flat_spectrum.md`, items WD13 and WD17. The runs are in
real arithmetic with a constant rate after the warmup, unless a file says otherwise.

* `AdamConvergence.Descent`: with every number decayed, the Lyapunov function `loss + ε Σ h` falls
  up to a memory of the past steps.
* `AdamConvergence.PartialConvergence`: when only some numbers are decayed, as in Capri-Milli, the
  run on the full batch converges at every rate below a bound that depends on the start, or an
  undecayed number reaches a bound (`partialAdamW_converges`, "target T7" in other files).
  `AdamConvergence.PartialEscape`: the second case happens for some losses.
* `AdamConvergence.Region*`: a region of weights with a wall of the energy keeps the run, and with
  positive probability a run ends at right answers if the region has them; what happens when the
  wall has holes (`RegionFaces`), and how little a wall without holes can rise (`RegionRoom`).
* `AdamConvergence.Rate*`: from almost every state, a run at a given rate can converge only to
  points where the curvature is below a bound that the rate sets.
* `AdamConvergence.Minibatch*`: runs on changing batches. On independent draws at a constant rate,
  almost surely, all batches have one gradient at a limit of the run, and for Capri-Milli v3 such a
  limit has learned nothing.
* `AdamConvergence.Answers*`: with every number decayed, an analytic loss and the full batch, and at
  every rate below a bound, almost every start of a box has a run that ends at a point where
  `loss + ε Σ h` bends down nowhere by more than a margin chosen before the rate
  (`adamW_converges_to_second_order`, and `adamW_converges_to_second_derivative` with the second
  derivative written out). For a product of two matrices, the wave `ψ(a / b + c)` as the target and
  a very small decay such a point answers every question of `a / b + c` modulo `97`
  (`FlatSpectrum.DivisionSum.AdamAnswers`). `AnswersWide*`: in a model wider than `m + n` the decay
  need not be small against `ε` (`FlatSpectrum.DivisionSum.AdamWideSeen`, `AdamWideHidden`,
  `AdamWideZero`). `AnswersSpread` to `AnswersSeen`: for a table of phases `left i · right c` the
  seen cells are fitted when `V` has `count` vectors in its kernel, as every `V` has from the width
  `n + count` on, and `count` and `ε / decay` satisfy an inequality between real numbers
  (`exists_errors_le`; `FlatSpectrum.DivisionSum.AdamRecorded`).

**A second reading.** The statements listed here, and no others, were compared, term by term, with
the text of `CustomAdamW.step`, `_scheduler_lr`, `configure_optimizers`, `_step` and
`calculate_batchsize` of openai/grok, and of `adamw`, `finish_backward`, `wsd`, `Layout` and
`initial` of Capri-Milli.

* The updates: `Hyper.rateAt`, `Hyper.source`, `adamStep`, `adamRun`; `partialAdamStep`,
  `partialAdamRun`; `programRate`, `programStep`, `programRun`, `trainedHyper` and `programField` of
  `CapriMilli.V3.Training`.
* Convergence: `adamW_converges`, `partialAdamW_converges`; `adamW_converges_to_second_order`,
  `adamW_converges_to_second_derivative`, `hasDerivAt_deriv_penalizedLoss`; `adamRun_rescaled`,
  `adamRun_div_params`.
* Regions and rates: `exists_starts_run_mem`, `initialLaw_run_mem_pos`, the example of
  `RegionNetwork`; `programRun_add`, `ae_milli_window`, `ae_milli_trained`.
* Batches: `ae_questionSlopes_eq_of_tendsto`, `ae_logits_eq_zero_of_tendsto`,
  `ae_not_tendsto_of_loss_lt`; `tendsto_adamRun_linearFields`, `limit_not_critical`.
* `FlatSpectrum.DivisionSum`: the theorems of `AdamAnswers`, `AdamNearTable`, `AdamZeroStart`,
  `AdamMeanLoss`, `AdamConstants` and `AdamLargeDecay`.

The other theorems of the folder, among them most of `Descent*`, `Rate*` and `Region*` and the
budget of `MinibatchBudget`, were not compared in this way.

These agree, in real arithmetic, where the programs compute in FP32 and Capri-Milli also in BF16.

* The gradient is taken before the decay, the decay `x ← x (1 - rate · decay)` comes before the
  step, and it does not enter the moments. The form `to_zero` and no noise are the defaults of
  openai/grok.
* `m / (1 - β₁ᵗ)`, and `√v / √(1 - β₂ᵗ) + ε` with `ε` outside the root, with `t` counted from `1`.
* The rate `(t - 1) / warmup` of openai/grok, which gives the first update the rate `0`
  (`Hyper.rateAt`), and the constants `Hyper.source`.
* Which numbers decay: all of them in openai/grok, which has one parameter group (`Descent*`,
  `Main`, `Answers*`); the table and the matrices in Capri-Milli, which also caps the gradient of
  the offsets (`Partial*`, `Region*`, `Minibatch*`).

These differ, or were not said, the largest difference first.

* In `DivisionSum.Adam*` the target is the wave `ψ(a / b + c)` at one fixed frequency: one complex
  number for a question, with the squared distance as its error, and the answer is read off that
  wave as the nearest of its `97` values. The programs have the cross-entropy over `97` free logits.
  So these theorems show completion of a given wave from the seen questions, not that training
  chooses waves. `DivisionSum.FreeLogits` has two models with free logits. In a product of two real
  matrices with a row of the readout for each summand and residue, the seen questions are answered at a
  very small decay, if a question is seen or not according to `a / b` and `c`. For logits that are sums
  of products of a number for the pair, one for the summand and one for the residue, there are
  second-order limits with wrong answers at every width.
* `Partial*`, `Region*` and `Rate*` name Capri-Milli's program and have the warmup of openai/grok;
  the program has `t / warmup`. For the program's warmup these are proved: convergence
  (`CapriMilli.V3.scheduledAdamW_converges`), that right answers are kept
  (`CapriMilli.V3.exists_rateBound_right_schedule`), and, on the full table, failure with positive
  probability (`CapriMilli.Wide.program_fails_with_positive_probability`). That a run ends at right
  answers with positive probability (`Region*`, `CapriMilli.V3.ExistsTraining`) is not restated for
  it.
* The programs take the mean of the loss, openai/grok over the questions and the two tokens right of
  `=`, and `AdamAnswers` half the sum. The unit of the loss matters to AdamW, because it is the unit
  of `ε` (`AnswersUnits`); `DivisionSum.AdamMeanLoss` has the mean.
* `AdamAnswers` asks for a decay that is small against `ε` and does not say how small. With the sum
  as the loss none of the recorded decays `1`, `0.01` and `10⁻⁴` is at `ε = 10⁻⁸`, whatever the
  threshold. With the mean this is not known: the proved bounds on the threshold do not exclude
  `0.01` and `10⁻⁴`, and the threshold inside the proof excludes them by a reading that is not a
  theorem (`DivisionSum.AdamConstants`).
* In a model wider than `9409` that condition is not needed. At `ε = 10⁻⁸` and the mean over at
  least half of the questions AdamW then answers every seen question, with decay `10⁻⁴` at each such
  width and with `0.01` from the width `100000` on. For the unseen questions the width is not
  computed.
* At the complex width `128`, `ε = 10⁻⁸`, the same means and the decays `0.01` and `10⁻⁴` AdamW
  answers every seen question (`DivisionSum.AdamRecorded`), and for `10⁻⁴` from the width `98` on.
  At the decay `0.01` and a smaller width a run ends at such answers or at a `V` whose rank is above
  `width - 31`. Whether the answers can be wrong in the second case is open. So are the unseen
  questions at all these widths, and the decay `1` and the summed loss at `128`.
* The widths of `DivisionSum.Adam*` count complex numbers, and the programs have the width `128` in
  real numbers. For a product of two real matrices of that width there is `DivisionSum.RealFactors`:
  right answers to every seen question at the decay `10⁻⁴`, if a question is seen or not according to
  `a / b` and `c`. For the decay `0.01` this is open. At the real width `2` it is false for some of these
  sets, at both decays.
* No bound on the rate is computed. So all these theorems are about other runs than the recorded
  ones.
* "Almost every start" is for the Lebesgue measure on all coordinates. The programs start some
  numbers from fixed values, the gains `1` and the offsets or biases `0`; such starts are a null
  set.
* The loss is analytic: that of Capri-Milli's division network is, that of a network with ReLU, the
  default of openai/grok, is not. And by default openai/grok draws at most `512` questions an
  update.
* That the second-order form of the `Answers*` files is a second derivative was said and not proved
  (now `hasDerivAt_deriv_penalizedLoss`).
-/
