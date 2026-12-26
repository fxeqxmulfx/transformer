module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSecondDerivative
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersUnits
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
  run on the full batch converges at every small rate, or an undecayed number reaches a bound.
  `AdamConvergence.PartialEscape`: the second case happens for some losses.
* `AdamConvergence.Region*`: a region of weights with a wall of the energy keeps the run, and with
  positive probability a run ends at right answers if the region has them; what happens when the
  wall has holes (`RegionFaces`), and how little a wall without holes can rise (`RegionRoom`).
* `AdamConvergence.Rate*`: from almost every state, a run at a given rate can converge only to
  points where the curvature is below a bound that the rate sets.
* `AdamConvergence.Minibatch*`: runs on changing batches. On independent draws at a constant rate,
  almost surely, all batches have one gradient at a limit of the run, and for Capri-Milli v3 such a
  limit has learned nothing.
* `AdamConvergence.Answers*`: with every number decayed, on the full batch and at every small rate,
  almost every run ends at a point where `loss + ε Σ h` bends down nowhere by more than a margin
  chosen beforehand (`adamW_converges_to_second_order`, `AnswersSecondOrder`). For a product of two
  matrices and a very small decay such a point answers every question of `a / b + c` modulo `97`
  (`FlatSpectrum.DivisionSum.AdamAnswers`). These files are checked by Lean, but no second reader
  has compared their statements with the source of the optimizer yet.
-/
