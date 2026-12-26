# Track joint-certificate: which rate is safe when both layers are trained at once

## Question

For the network and the loss of [joint-layers](joint-layers.md), with both layers trained at once and with weight decay, the
first round proved that every rate below some bound makes the run converge, without a number for the bound. Three questions:
which rate is small enough, from what one knows of a run? From which loss on are all 903,264 answers right for ever? And how far
are such rates from those that a run takes?

## What is proved

In [`src/Transformer/TwoBases/SelfFound`](../../../src/Transformer/TwoBases/SelfFound.lean), with exact numbers and the gradient
of the loss on all questions, for any widths where none are named. `decay` is the weight decay.

| What is known | What then never raises the loss | Lean |
| --- | --- | --- |
| the loss at the start and `decay` | rates up to `largestRate = 2 / (6 m^5 + 5 √(2 loss) m^2 + decay)`, `m = loss / (3 decay)` | `loss_never_rises` |
| that the loss is at most `lossFloor + excess`, and below `rightLevel` | rates up to `lateRate decay excess` | `stays_right` |
| at each step the loss, the size of the gradient and six numbers of the tables | rates up to `seenRate`, for this step | `falls_at_seenRate`, `seen_run_stays_right` |
| at each step the same and the change of the weights | every change that is an `IsSafeStep`, in any direction | `falls_at_safe_step`, `safe_run_stays_right` |

- **The levels.** With `s = (97 · 96)^(1/6) = 4.587`, no network has a loss below `lossFloor = decay (291 s - decay / 8)`, for a
  decay of at most `3/4` (`lossFloor_le`). Below `rightLevel = 1/4 + decay (291 s - 9/25)` all answers are right, for a decay of
  at most `2/3` (`picksFirst_of_lt_rightLevel`).

  | Decay | `lossFloor` | `rightLevel` |
  | ---: | ---: | ---: |
  | 0.01 | 13.3475 | 13.5939 |
  | 0.001 | 1.33475 | 1.58439 |

  With at least 97 units in each layer some network has exactly the loss `lossFloor + decay² / 8` (`exists_near_lossFloor`), and
  at every decay up to `2/3` some network is below `rightLevel` (`exists_lt_rightLevel`). With fewer than 97 units in a layer
  none is (`rightLevel_le_of_few_units`), so the level says nothing there. The level `1/4` of the first round
  (`picksFirst_of_jointLoss_lt`) is below every loss from the decay `1/5300` on (`quarter_le_jointLoss`).
- **The formula in the loss cannot be much better.** For a decay of at most 1, at least 97 and 98 units in the two layers, and
  every loss from 451,632 on, the loss without weights, there is a start with this loss whose loss is raised by every rate from
  `4 · largestRate` to `1 / (256 decay)` (`largestRate_sharp`). It is not like a random start: it answers all questions with
  `a ≠ 0` exactly, and nearly all of its loss is the cost of five very large weights. For layers of any widths there are weaker
  statements (`largestRate_nearly_sharp`, a factor of 160 from the loss 903,264 on, and `exists_rise_at_usual_loss`).
- **Runs that follow the weights converge.** If every rate is between two fixed shares of `seenRate`, the larger one below 1,
  the run goes to a critical point. If its loss is at some step below `rightLevel` and the decay at most `2/3`, all answers of
  the limit are right (`seen_run_converges`). The same holds for safe steps in other directions that keep a margin and are not
  shorter than a share of the gradient, without the part on the answers (`safe_run_converges`).
- **A safe step is short**, whatever its direction. Its length times the bend of the loss on its way is at most twice the size
  of the gradient (`norm_le_of_isSafeStep`).

## What was measured

[`joint_layers/src/rates.rs`](../joint_layers/src/rates.rs) prints these rates beside those of a run.

```sh
cd experiments/capri_milli_convergence/joint_layers
cargo test --release
cargo run --release -- rates 97 128 128 0.01 0.8 30000 10 11 12 14 15
cargo run --release -- rates 97 128 128 0.01 0.8 30000 13
cargo run --release -- rates 97 194 194 0.01 0.8 30000 10 11 12
cargo run --release -- rates 97 194 194 0.001 0.8 16384 10 11 12
cargo run --release -- allowed 97 97 97 0.01 0.8 16384 10 11 12
```

The runs were made without predictions. *Stable* is `2` over the largest second derivative of the loss, the largest constant
rate that does not blow up near an end. *Taken* are the rates that the program found by trial since the row above it in the log,
which has more rows. Widths 194 and 194, decay 0.01, seed 10:

| Step | Loss | Answers right | `largestRate` | `lateRate` | `seenRate` | Stable | Taken |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 451,648.7 | 9,361 | 4.3e-37 | | 5.6e-5 | 0.31 | first 1.0e-3 |
| 32 | 451,591.1 | 13,829 | 4.3e-37 | | 5.7e-5 | 0.21 | 4.6e-3 to 1.9e-2 |
| 64 | 430,616.7 | 584,057 | 5.5e-37 | | 1.1e-6 | 1.9e-4 | 1.5e-4 to 3.7e-2 |
| 256 | 9,588.2 | 903,264 | 1.0e-28 | | 2.1e-5 | 1.7e-4 | 7.4e-5 to 4.2e-4 |
| 1,024 | 26.72 | 903,264 | 5.9e-16 | 7.2e-15 | 3.4e-5 | 1.7e-4 | 7.3e-5 to 7.1e-4 |
| 8,192 | 14.81 | 903,264 | 1.1e-14 | 8.4e-11 | 3.6e-5 | 1.7e-4 | 6.8e-5 to 6.4e-4 |
| 16,384 | 14.61 | 903,264 | 1.2e-14 | 1.4e-10 | 3.7e-5 | 1.7e-4 | 5.8e-5 to 6.9e-4 |
| 30,000 | 14.54 | 903,264 | 1.2e-14 | 1.8e-10 | 3.8e-5 | 1.7e-4 | 5.8e-5 to 6.9e-4 |

The bound behind `lateRate` is proved for losses up to 1,164 only (`bendsAtMost_lateBend`), so the rows above that are empty.

Over all twelve runs with `rates`:

| | `seenRate` | Stable | Stable over `seenRate` |
| --- | --- | --- | --- |
| Step 0 | 5.5e-5 to 8.8e-5 | 0.31 to 0.41 | 4,200 to 5,700 |
| Steps 64 to 512, when the loss falls most | 1.1e-6 to 3.3e-5 | 2.2e-5 to 3.9e-4 | 5 to 212 |
| Step 1,024 and later | 1.7e-5 to 3.8e-5 | 1.7e-4 to 1.8e-4 | 4.4 to 10 |

- **The formula in the loss is of no use for training.** It is `10^33` times or more below the first rate that a run takes, and
  still `10^9` times or more below the rates at the end. The reason is `m`: the loss allows weights far larger than a run has,
  and by `largestRate_sharp` a formula that sees no more than the loss has to reckon with them.
- **`seenRate` is near the right size at the end only.** In the last rows it is between a ninth and a quarter of the stable
  rate. While the loss falls most it is 5 to 212 times below the stable one. Three runs that took `seenRate` at every step
  (`allowed`, widths 97 and 97) were stopped by hand after the step 16,384. There they had the losses 440,608 to 446,712 and
  132,751 to 197,758 right answers. The runs by trial with 128 units are past this at step 512 at the latest. The loss never
  rose, up to the `10^-9` of its value that the program leaves to rounding, and none of the three came to all right answers in
  this time.
- **The steps of AdamW are far longer than safe ones.** At the start of the runs with 128 and with 194 units no change of the
  weights that is longer than 0.00095 to 0.0010 is an `IsSafeStep`, in any direction (`safe length` in the log). The first step
  of AdamW changes every real number among the weights by about its rate. There are 148,736 of them with 128 units and 225,428
  with 194, so at the rate 0.001 this step has a length of about 0.39 and 0.47, 380 to 480 times what the condition allows. This
  does not mean that such a step raises the loss: the first steps by trial, against the gradient, are 10 to 16 times too long
  for the condition and lower it.
- **`lateRate` is of use only very near `lossFloor`.** As the excess goes to 0 the formula goes to
  `2 / (6 s^5 + 5 decay s^2 + decay)`, for the decay 0.01 to 1.64e-4, beside a stable rate of 1.7e-4, and at the loss of the
  cheapest network with exact scores it is still 1.49e-4. But no run came near enough. At `rightLevel` and the decay 0.01 it is
  3.4e-8. At the end of the four runs with this decay that are not at the loss 4,670 it is 1.5e-10 to 4.5e-9.
- **Where the runs at the decay 0.01 end.** With 128 units five of six are after 30,000 steps at the losses 4,669.7 to 4,669.9,
  as when one wave is missing. The sixth, seed 13, left this level between the steps 2,048 and 4,096 and is at 13.824 at the
  end, 0.48 above `lossFloor` and 0.23 above `rightLevel`. With 194 units the three losses are after 30,000 steps 14.54, 14.54
  and 14.60, which is 0.94 to 1.00 above `rightLevel`. None of the nine was ever below it, though all answers are right in all
  of them.
- **At the decay 0.001 runs do get below `rightLevel`**: with 194 units the seeds 10, 11 and 12 at the steps 11,782, 11,548 and
  12,042. From there on a run with `seenRate` keeps all answers right, by the theorem.
- **The certificate comes late.** In the rows of the logs all answers are right at every loss up to 290,088, and first so at
  step 128 in ten of the twelve runs, at 256 and 1,024 in the others. That is far above `rightLevel`, and the theorems say
  nothing there.

## Limits

- The theorems are about steps with exact numbers against the gradient of the loss on all questions, or, for `IsSafeStep`, about
  steps that are compared with this gradient. The program rounds, and it finds the stretch of a table and the second derivative
  by the power method, which comes from below. So its `seenRate` and its stable rate can be a little too large.
- The network is that of the theorems, products of complex functions, and not the transformer of `capri_milli_mixed`, which is
  trained with AdamW on batches. Nothing here says which rate is safe there. For the network of the theorems `IsSafeStep` can be
  asked of such a step, but the first ones at usual rates are far too long for it. [optimizer-steps](optimizer-steps.md) asks it
  of whole runs of AdamW on batches.
- That a run gets below `rightLevel` is measured for three starts at one decay and not proved. Nor is it known which critical
  point a run goes to.
- `largestRate_sharp` is about the worst start with a given loss. A formula that uses a little more of a random start than its
  loss, such as the size of its largest weight, is not looked for here.
