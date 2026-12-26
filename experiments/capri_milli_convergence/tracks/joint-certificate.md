# Track joint-certificate: which rate is safe when both layers are trained at once

## Question

For the network and the loss of [joint-layers](joint-layers.md), with both layers trained at once and with weight decay, the
first round proved that every rate below some bound makes the run converge, without a number for the bound. Three questions:
which rate is small enough, from what one knows of a run? From which loss on are all 903,264 answers right for ever? And how
far are such rates from those that a run takes?

## What is proved

In [`src/Transformer/TwoBases/SelfFound`](../../../src/Transformer/TwoBases/SelfFound.lean), for gradient descent on all
questions with exact numbers and with any widths. `decay` is the weight decay.

| What is known | A rate with which the loss never rises | Lean |
| --- | --- | --- |
| the loss at the start and `decay` | `largestRate = 2 / (6 m^5 + 5 √(2 loss) m^2 + decay)`, `m = loss / (3 decay)` | `loss_never_rises` |
| how far the loss is above `leastLoss` | `lateRate` | `stays_right` |
| at each step the loss, the size of the gradient and six numbers of the tables | `seenRate`, for this step | `falls_at_seenRate`, `seen_run_stays_right` |

- **The levels.** With `s = (97 · 96)^(1/6) = 4.587`, no network has a loss below `leastLoss = decay (291 s - decay / 2)`, and
  below `rightLevel = 1/4 + decay (291 s - 2/3)` all answers are right, for a decay of at most `3/4` (`leastLoss_le`,
  `picksFirst_of_lt_rightLevel`). For the decay 0.01 these are 13.347 and 13.591, for 0.001 they are 1.3347 and 1.5841. The
  level `1/4` of the first round (`picksFirst_of_jointLoss_lt`) is below every loss from the decay `1/5300` on
  (`quarter_le_jointLoss`).
- **The formula in the loss cannot be much better.** From the loss 903,264 on there is, for each loss and decay, a start at
  which a rate 160 times `largestRate` or less raises the loss (`largestRate_nearly_sharp`). At the decay 0.01 and the loss
  451,640 of a random start there is one for which a rate below `2 · 10^-12` does (`exists_rise_at_usual_loss`). These starts
  have five large weights in a row and are not random ones.

## What was measured

[`joint_layers/src/rates.rs`](../joint_layers/src/rates.rs) prints these rates beside those of a run.

```sh
cd experiments/capri_milli_convergence/joint_layers
cargo test --release
cargo run --release -- rates 97 128 128 0.01 0.8 8192 10 11 12
cargo run --release -- rates 97 194 194 0.01 0.8 8192 10 11 12
cargo run --release -- rates 97 194 194 0.001 0.8 16384 10 11 12
cargo run --release -- allowed 97 97 97 0.01 0.8 16384 10 11 12
```

The runs were made without predictions. *Stable* is `2` over the largest second derivative of the loss, the largest constant
rate that does not blow up near an end. *Taken* are the rates that the program found by trial since the row above it in the
log, which has more rows. Widths 194 and 194, decay 0.01, seed 10:

| Step | Loss | Answers right | `largestRate` | `lateRate` | `seenRate` | Stable | Taken |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 451,648.7 | 9,361 | 4.3e-37 | 4.3e-37 | 5.6e-5 | 0.31 | first 1.0e-3 |
| 32 | 451,591.1 | 13,829 | 4.3e-37 | 4.3e-37 | 5.7e-5 | 0.21 | 4.6e-3 to 1.9e-2 |
| 64 | 430,616.7 | 584,057 | 5.5e-37 | 5.4e-37 | 1.1e-6 | 1.9e-4 | 1.5e-4 to 3.7e-2 |
| 256 | 9,588.2 | 903,264 | 1.0e-28 | 9.7e-29 | 2.1e-5 | 1.7e-4 | 7.4e-5 to 4.2e-4 |
| 1,024 | 26.72 | 903,264 | 5.9e-16 | 7.2e-15 | 3.4e-5 | 1.7e-4 | 7.3e-5 to 7.1e-4 |
| 8,192 | 14.81 | 903,264 | 1.1e-14 | 8.4e-11 | 3.6e-5 | 1.7e-4 | 6.8e-5 to 6.4e-4 |

Over all nine runs:

| | `seenRate` | Stable | Stable over `seenRate` |
| --- | --- | --- | --- |
| Step 0 | 5.5e-5 to 8.8e-5 | 0.31 to 0.41 | 4,200 to 5,700 |
| Steps 64 to 512, when the loss falls most | 1.1e-6 to 3.3e-5 | 2.2e-5 to 3.9e-4 | 5 to 212 |
| Step 1,024 and later | 1.8e-5 to 3.7e-5 | 1.7e-4 to 1.8e-4 | 4.6 to 9.5 |

- **The formula in the loss is of no use for training.** It is `10^33` times or more below the first rate that a run
  takes, and still `10^9` times or more below the rates at the end. The reason is `m`: the loss allows weights far larger
  than a run has.
- **`seenRate` is near the right size at the end only.** There it is a fifth to a seventh of the stable rate, and a little
  below the least rate that the program takes. While the loss falls most it is 5 to 212 times below the stable one. Three
  runs that took `seenRate` at every step (`allowed`, widths 97 and 97) had after 16,384 steps the losses 440,608 to 446,712
  and 132,751 to 197,758 right answers. The runs by trial with 128 units are past this at step 512 at the latest. The loss
  never rose, as the theorem says, and none of the three came to all right answers in this time.
- **`lateRate` is of use only very near the least loss.** There it goes to `2 / (6 s^5 + 5 decay s^2 + decay)`, for the decay
  0.01 to 1.64e-4, beside a stable rate of 1.7e-4. But no run came near enough: at the end those with the decay 0.01 and
  the widths 194 were 1.46 to 1.55 above the least loss, and those with 128 at the loss 4,670, as when one wave is missing.
- **Runs do get below `rightLevel`** at the decay 0.001 and the widths 194: seeds 10, 11 and 12 at the steps 11,799, 11,563 and
  12,065. From there on a run with `seenRate` keeps all answers right, by the theorem. At the decay 0.01 none did in
  8,192 steps.
- **The certificate comes late.** All answers were right in the first row in which a run is below the loss 170,000, at step 128
  in eight of the nine runs. That is far above `rightLevel`, and the theorems say nothing there.

## Limits

- The theorems are about steps with exact numbers against the gradient of the loss on all questions. The program rounds, and
  it finds the stretch of a table and the second derivative by the power method, which comes from below. So its `seenRate` and
  its stable rate can be a little too large.
- The network is that of the theorems, products of complex functions, and not the transformer of `capri_milli_mixed`, which is
  trained with AdamW on batches. Nothing here says which rate is safe there.
- That a run gets below `rightLevel` is measured for three starts and not proved. Nor is it proved that a run converges whose
  rate follows `seenRate`: `converges_right` is for one constant rate below `lateRate`.
- `exists_rise_at_usual_loss` leaves open which rates between `4 · 10^-37` and `2 · 10^-12` are safe for all starts with the
  loss of a random one.
