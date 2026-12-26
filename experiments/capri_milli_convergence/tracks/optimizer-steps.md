# Track optimizer-steps: batches and AdamW beside the certificate for both layers

## In short

The certificate for both layers at once can be carried over to drawn batches and to AdamW, but not at the rates of a training.
With drawn batches and rates below an explicit number the loss rises by no more than one chooses for some time, with a
probability near 1. Right answers stay right if the loss starts so far below `rightLevel`, which is 13.594 at the decay 0.01.
The rate is about `10^19` times below 0.01 even near the floor of the loss. At a constant rate, if its product with the decay
is below 2, no level of the loss below 451,631.5 holds for ever, so no certificate by `rightLevel` does. A step of AdamW is
safe when its moments are close enough to the gradient and its rate is small, and there are such runs of any length. In runs of
AdamW on batches at the rate 0.01 the moments are close enough in 95% to 97% of the steps, but only the last 2 or 3 steps of
4,096 are safe. So what the certificate lacks there is not the direction but the length of the steps. Nothing here is about the
transformer.

## Question

[joint-certificate](joint-certificate.md) has a condition under which a step in any direction does not raise the loss of the
network of [joint-layers](joint-layers.md) with both layers trained at once: `IsSafeStep`. It needs the gradient of the loss on
all 903,264 questions, and it was not tried on the steps that a real training takes. Three questions. When batches are drawn, how
far can the loss rise in a number of steps, and with which probability? When is a step of AdamW safe, and can one raise the loss
however small its rate is? And in how many steps of a run of AdamW on batches do these conditions hold?

## What is proved

In [`src/Transformer/TwoBases/SelfFound`](../../../src/Transformer/TwoBases/SelfFound.lean), with exact numbers, for the squared
error and the weight decay of `joint-layers` and any widths where none are named.

**Drawn batches.** Gradient descent whose every step draws `n` questions anew, with replacement, from all 903,264. `level` is any
loss at the start, `decay` the weight decay. The time of a run is the sum of its rates.

| Statement | Lean |
| --- | --- |
| With rates of at most `drawnRate n decay level rise`, for the time `drawnTime n decay level rise`, the loss is at every step at most `rise` above `level`, with probability at least `1 - exp(-n/2)`. These are `3,613,056 n²` steps or more. At most `4 (level + rise)` answers are wrong at these steps | `drawn_run_rises_little`, `sum_rates_le_drawnTime` |
| At a decay of at most 3/4 the loss does this for **every** sequence of batches while the rates add up to at most `4,516,320 drawnRate` | `drawn_run_rises_little_surely` |
| From a loss more than `rise` below `rightLevel` and `2 rise` below `lossFloor + excess`, with rates of at most `lateDrawnRate n decay excess rise` for the time `lateDrawnTime n decay excess`: all answers are right at every step, with the same probability | `drawn_run_right_for_a_time` |
| The probability from the sum of the squared rates, when every rate is small beside the bend and the room above the loss; for ever, if this sum is finite | `drawn_run_stays_right`, `drawn_run_stays_right_ever` |
| At a constant rate below `2 / decay` almost every sequence of batches brings the loss above every level below 451,631.5 again and again | `ae_drawn_run_returns` |

- **The rates**, for `n = 2,048` and the decay 0.01, computed by hand from the formulas. `drawnRate` is 3.7e-56 for the loss
  451,640 of a random start and `rise = 1`, and `drawnTime` is 1.6e-27, which is 4.4e28 such steps. `lateDrawnRate` is 1.0e-21 for
  the excess 0.2 and `rise = 0.09`, and `lateDrawnTime` is 223. With `10^-21` a run that starts within 0.01 of `lossFloor` has all
  answers right for `2 · 10^23` steps, with probability at least `1 - exp(-1000)` (`stays_right_with_batches_of_2048`), and for
  ever if step `t` has the rate `100 / (10^23 + t)`.
- **Where luck comes in.** At first the theorems were about `4 n²` steps. The second reader proved that nothing is left to luck
  in them for batches of up to 1,062 questions, at a decay of at most 3/4: a run cannot get far enough for the loss to rise by
  `rise`, whatever the batches are. The noise of a batch had been taken 903,264 times too large where the steps were counted.
  Now the theorems reach `3,613,056 n²` steps, and those of the proof by lengths are the first 4,516,320 of them. How soon luck
  is needed is not known.
- **A run near the floor does move.** A time of 200 is twice that in which the decay alone takes a weight down by the factor `e`.
  From a random start the bounds allow a way of at most 3 in all, for weights whose size is 22.
- **Why the rates are so small.** The slope at each question is bounded by the largest that the loss allows for a single one
  (`norm_questionSlope_sq_le`), times 903,264, and a rate times the square of this has to be below `rise`. The noise of a batch
  does go to 0 with the error (`expect_questionGap_sq_le`), but the bounds do not follow a run, they are for the worst network
  with its loss.
- **For ever is too much to ask at a constant rate**, for any level below 451,631.5. Sooner or later one question fills all windows
  of as many batches in a row as one likes, and the weight decay takes away what it does not read. This takes far longer than any
  training. It shows that no certificate by `rightLevel` holds for ever there, not that answers become wrong. Nothing is proved for
  higher levels, and the random starts of the runs below have more, 451,639.5 to 451,640.5. Nor is there anything for rates
  that fall while their squares have no finite sum.

**AdamW.** The moments and the decay of an update choose its direction before its rate comes in.

| Statement | Lean |
| --- | --- |
| If the loss falls to first order in this direction, the step is safe at every small enough rate; if it rises, every small enough rate raises the loss and none is safe | `adam_step_falls`, `adam_step_rises` |
| It falls if the moments are *fresh*: the first moment with the pull of the decay is not further from the gradient on all questions than 0 is, with the squares divided by the roots of the second moment. This is another way to write a lower bound of the speed | `HasFreshMoments`, `hasFreshMoments_iff` |
| With fresh moments the step is safe if the rate times the bend is at most the mean of what AdamW divides by, the root of the second moment plus `10^-8`, where every number counts with the square of its direction. A run with such steps does not raise its loss, and below `rightLevel` its answers stay right | `isSafeStep_adam`, `adam_run_stays_right` |
| On all questions, from a start whose slope is large beside the weight decay of the update, all this holds for as many updates as one likes, at small enough rates. For Adam without decay there is such a start below `rightLevel` | `adam_run_falls`, `adam_run_right` |
| Moments need not be fresh. For every first rate of at most 0.01 there is a network with six weights, from which the first update on all questions lowers the loss, and the second raises it at every rate of at most twice the first one | `second_update_raises` |
| No step raises the loss by more than `stepCost`, a number computed from the weights, the gradient and the step. Nothing is asked of the step | `jointLoss_add_le`, `paid_run_stays_right` |

In the example the first update moves the one weight that is 0 by nearly the rate, whatever its slope is. That is too far, the
slope changes its sign, and the first moment still holds the old one, which was five to six times as large. Moments, `10^-8` and
decay are those of the recorded runs. The network is chosen for the first rate: the smaller this is, the larger are its five
other weights, 2.6 at the first rate 0.01 and 14 at the first rate 2.3e-6 of a recorded run with its warmup.

## Design of the measurement

Written before the runs. The program is [`joint_layers/src/adam.rs`](../joint_layers/src/adam.rs). It trains the network of the
theorems with widths 128 and 128 from the random starts of `joint-layers` with the size 0.8, by AdamW with the constants of the
recorded runs: moments 0.9 and 0.98, `10^-8` in the denominator, weight decay 0.01, a rate that rises over the first hundredth
of the steps and falls as half a cosine over the last tenth. The loss that watches has the weight decay 0.01 as well. At every
step the program computes this loss and its gradient on all questions.

| Arm | Gradient of a step | Largest rate | Steps |
| --- | --- | ---: | ---: |
| `batches` | 2,048 questions, drawn from all with replacement | 0.01, as recorded | 4,096 |
| `slower` | the same | 0.001 | 4,096 |
| `whole` | all questions | 0.01 | 4,096 |
| `guarded` | 2,048 questions | 0.01, but never above the largest safe rate of the step | 1,024 |

Each arm has the seeds 10, 11 and 12. For every step the program notes whether

- it goes `down`: the loss falls in its direction to first order. If not, it is safe at no rate (`adam_step_rises`);
- its moments are `fresh` (`HasFreshMoments`), which is enough for `down` (`hasFreshMoments_iff`) and does not use the rate;
- it is `safe` (`IsSafeStep`), so that the theorem says that the loss does not rise;
- the loss `falls`.

`paid` adds up `stepCost`, the most that a step can raise the loss by `jointLoss_add_le`, over the steps where it is above 0.
`risen` adds up the rises that happened. `too long` is the rate over the largest safe rate in the same direction.

## Predictions

Made after runs with seed 3 of at most 4,096 steps, which are not used below. There, over a whole run, 4,078 and 4,086 of 4,096
steps went down in `batches` and `slower` and 2,022 of 2,048 in `whole`; 2, 6 and 1 were safe; the medians of `too long` were
160, 360 and 160; `paid` was 1.8e9, 2.1e7 and 2.7e9 and `risen` 4,660, 1,310 and 31,000; 912 of the first 1,024 steps of a run
of that length were fresh in `batches` and 2,018 of 2,048 in `whole`. A `guarded` run had the loss 451,640.05 after 1,024 steps.

1. In every run of `batches`, `slower` and `whole` at least 95% of the steps go down.
2. In each of these runs at most 1% of the steps are safe.
3. In each run of `batches` and `slower` at least 80% of the steps are fresh, and in each of `whole` at least 95%.
4. In each of the nine the median of `too long` is between 50 and 1,000.
5. In each of the nine `paid` is at least 1,000 times `risen`.
6. In each run of `batches` and `whole`, at the rate 0.01, at least a quarter of the steps raise the loss.
7. All answers are right at the end of each of the nine.
8. In `guarded` the loss never rises. After 1,024 steps it is still above 451,000, and fewer than 20,000 answers are right.

## A second measurement: the rate that the theorem on AdamW asks for

Written on 2026-12-26 after the first results below and before these runs. The second reader of this track found that the runs
count fresh and safe steps, but never the condition on the rate in `isSafeStep_adam`. The program now counts it in two forms.
A step is `slow` if the rate times the bend is at most the mean of what AdamW divides by, where every number counts with the
square of its direction. It is slow for `each` if that holds for every number that moves, which is how the theorem was stated
at first. A step that is fresh and slow is `certified`: the theorem says that it is safe. All four arms run again with the
same draws, so the other counts have to come out as before.

Known before: for the seed 11 of `batches` the second reader counted `each` at 0 of 4,096 steps, with a rate 320,000 times too
large in the median.

9. `each` holds at no step of the nine runs of `batches`, `slower` and `whole`.
10. In each of the nine at most 1% of the steps are slow. In each run of `batches` and `whole` at least one step is certified.
11. In each of the nine the rate is in the median between 100 and 2,000 times too large for `slow`.

## What came out

The runs of the design, with the seeds 10, 11 and 12. Counts are out of 4,096 steps, in `guarded` out of 1,024; three numbers are
the three seeds in this order.

| | `batches` | `slower` | `whole` | `guarded` |
| --- | --- | --- | --- | --- |
| Down | 4,077; 4,076; 4,077 | 4,096; 4,081; 4,073 | 3,973; 3,990; 4,019 | 1,024 each |
| Fresh | 3,990; 3,885; 3,892 | 1,038; 1,551; 1,445 | 3,963; 3,976; 4,001 | 0 each |
| Safe | 3; 2; 3 | 13; 5; 5 | 3; 2; 1 | 1,024 each |
| Slow | 2; 3; 3 | 26; 9; 11 | 2; 1; 1 | 1,024 each |
| Slow for `each` | 0; 0; 0 | 2; 1; 1 | 0; 0; 0 | 1,022 each |
| Certified | 2; 0; 0 | 0; 0; 0 | 1; 1; 0 | 0 each |
| The loss falls | 2,370; 2,276; 2,318 | 2,982; 3,076; 3,029 | 2,049; 2,072; 2,075 | 1,024 each |
| `too long`, median | 92; 400; 500 | 300; 520; 390 | 73; 64; 90 | 4,100; 4,200; 4,100 |
| `too fast`, median | 1,300; 2,800; 3,500 | 100; 410; 310 | 2,800; 2,200; 3,300 | 0.09 each |
| the same for `each` | 1.7e5; 3.2e5; 3.5e5 | 4,300; 7,500; 8,600 | 5.8e7; 3.8e7; 7.5e7 | 0.16; 0.16; 0.15 |
| `paid` | 1.0e9; 1.7e9; 2.0e9 | 2.1e7; 3.1e7; 2.1e7 | 3.0e9; 2.7e9; 3.2e9 | below 1e-6 |
| `risen` | 6,160; 16,900; 16,500 | 1,260; 1,210; 1,240 | 75,500; 75,800; 70,200 | 0 |
| Loss at the end | 13.587; 4,681.6; 4,681.1 | 13,997; 9,333; 9,331 | 4,669.9; 14.293; 4,669.9 | 451,639.0; 451,640.0; 451,639.8 |
| Answers right at the end | all | all | all | 9,482; 9,345; 9,314 |

| Prediction | |
| --- | --- |
| 1. At least 95% down | held: 97.0% to 100% |
| 2. At most 1% safe | held: at most 0.32% |
| 3. Fresh: 80% with batches, 95% in `whole` | **failed for `slower`**: 25%, 38% and 35%. Held for `batches`, 94.8% to 97.4%, and `whole`, 96.8% to 97.7% |
| 4. Median of `too long` between 50 and 1,000 | held: 64 to 520 |
| 5. `paid` at least 1,000 times `risen` | held: 16,000 times or more |
| 6. A quarter of the steps raise the loss at the rate 0.01 | held: 42% to 44% in `batches`, 49% to 50% in `whole` |
| 7. All answers right at the end | held |
| 8. `guarded` learns nothing | held |
| 9. `each` holds at no step of the nine runs | **failed for `slower`**: at 2, 1 and 1 steps. Held for `batches` and `whole` |
| 10. At most 1% slow; a certified step in each run at the rate 0.01 | the first half held: at most 0.63%. The second **failed**: 3 of the 6 runs have none |
| 11. Median of `too fast` between 100 and 2,000 | **failed**: 100 to 3,500. Five of the nine are above 2,000 |

- **The length of the steps is what fails.** At the rate 0.01 at most 3 of 4,096 steps meet the condition of the theorem, and
  nearly all of the others go down to first order. In the median they are 64 to 500 times too long for it. In `batches` the safe
  steps are the last two or three of the run, where the cooldown has taken the rate to almost 0. The second run of all four arms
  gave every number of the first again.
- **The theorem on fresh moments covers hardly any step.** `isSafeStep_adam` asks for fresh moments and a slow rate, and at most 2
  of 4,096 steps have both. Its condition on the rate is the harder one: at the rate 0.01 the rate is in the median 1,300 to 3,500
  times too large for it, beside 64 to 500 times for a safe step. In the form for every number, in which the theorem was stated
  at first, it holds at no step at the rate 0.01. In `guarded` it is the other way round. Every step is slow and safe, and none has
  fresh moments, for in the median they are 20 times as far from the gradient as 0 is, in squares. So the theorem says what
  is enough for AdamW, and `IsSafeStep` itself says much more about these runs.
- **What the others cost.** In a run at the rate 0.01 between 1,726 and 2,047 steps raise the loss, together by 6,000 to
  76,000. The theorem that asks nothing of a step, `jointLoss_add_le`, allows `10^9` or more for the run. In the last 2,048
  steps alone it allows 2.7e7 or more, beside a `rightLevel` of 13.594. So it says nothing about the answers over such a
  stretch, though from step 256 on all of them are right in every line of the logs of `batches` and `whole`.
- **Fresh moments are enough and not needed.** With batches at the rate 0.001 at least 99.4% of the steps go down and at most 38%
  have fresh moments. A guess at the reason, not tested: the condition counts all the noise of the batches in the moments, also
  what is at right angles to the gradient and does not change whether the loss falls.
- **Where steps do go up.** With batches at the rate 0.01, 19 or 20 of the 32 steps from 32 to 64 go up to first order in each of
  the three seeds, and the loss is 133 to 143 higher after them than before. On all questions, from the same starts, all of these
  steps go down, and the loss is at 172,610 to 185,716 by then. So here the batches are the cause. In `whole` it is later that 77 to
  123 steps go up.
- **Certainty has a price.** With the largest safe rate at every step the loss falls at every step, and after 1,024 of them it
  has fallen by 0.51 to 0.52. The runs at the rate 0.01 without this guard have all answers right after 256 steps, and those at
  0.001 after 1,024. Their losses are far above `rightLevel` then, 15,706 to 33,000 in `batches`, where the theorems only say
  that at most four times as many answers are wrong.
- `batches` has its seed 10 below `rightLevel` at the last step, with the loss 13.587. The errors at the end of the other runs but
  one are close to one, two or three times 4,656, which is what a missing wave costs ([joint-certificate](joint-certificate.md)).

## How to run it

```sh
cd experiments/capri_milli_convergence/joint_layers
cargo test --release
cargo run --release -- adam 97 128 128 0.01 0.8 4096 0.01 0.01 2048 10 11 12
cargo run --release -- adam 97 128 128 0.01 0.8 4096 0.001 0.01 2048 10 11 12
cargo run --release -- adam 97 128 128 0.01 0.8 4096 0.01 0.01 0 10 11 12
cargo run --release -- guarded 97 128 128 0.01 0.8 1024 0.01 0.01 2048 10 11 12
```

A run takes four threads. The program stops if a safe step raises the loss or a step costs more than `stepCost`, up to `10^-9`
of the loss, and neither happened.

## Limits

- Three seeds, one size of the network, one size of the batches, one weight decay. The loss that watches has the decay of AdamW;
  another choice changes which steps are down and safe.
- The theorems are about exact numbers, and the program rounds. It finds the stretch of a table by the power method, which comes
  from below, so a step that it calls safe can be a little too long for the theorem.
- The recorded runs of `capri_milli_mixed` draw from half of the questions and hide 500 pairs. Here the batches are drawn from all
  questions. For batches from a part of them the theorems would be about the loss on that part, which is not done.
- The theorems on batches are about gradient descent without moments. For AdamW on batches there is only the condition on each
  step, which needs the gradient on all questions, and no probability.
- The network is that of the theorems, products of complex functions. Nothing here is about the transformer of
  `capri_milli_mixed`, and nothing explains why its loss falls at the rates that it takes.
