# Track optimizer-steps: batches and AdamW beside the certificate for both layers

## Question

[joint-certificate](joint-certificate.md) has a condition under which a step in any direction does not raise the loss of the
network of [joint-layers](joint-layers.md) with both layers trained at once: `IsSafeStep`. It needs the gradient of the loss on
all 903,264 questions, and it was not tried on the steps that a real training takes. Three questions. When batches are drawn, how
far can the loss rise in a number of steps, and with which probability? When is a step of AdamW safe, and can one raise the loss
however small its rate is? And in how many steps of a run of AdamW on batches do these conditions hold?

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
- its moments are `fresh` (`HasFreshMoments`), which is enough for `down` (`speed_of_fresh`) and does not use the rate;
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
