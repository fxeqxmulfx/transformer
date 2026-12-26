# Track `warmup`: which warmups, rates, decays and lengths leave the standstill at all?

## Answer

**The warmup does not matter; the 500 hidden pairs do.** At rate 0.01 and decay 0.01 with 500 pairs `(x, c)` hidden, every run
leaves, whether the warmup takes 1, 1,000 or 4,410 updates (4 of 4, 5 of 5, 32 of 32), with SiLU or the bounded SiLU (4 of 4).
With no pair hidden 1 of 11 leaves within 45,000 to 60,000 updates, at either warmup. Hypothesis C is wrong.

A hidden pair `(x, c)` is a pair `(c, x + c)`: an answer that never follows this `c` in training. So hiding pairs tells the
network 0.054 nats of the answer from `c` alone, without `a` or `b`. Three standing networks of three left 8,000 to 12,000
updates after 500 pairs were taken from their training triples; the same weights with nothing taken stood for 40,000. As many
triples hidden by pairs `(a, c)`, which tell nothing of `q`, let 0 of 3 leave; by pairs `(a, q)`, which tell it from `a` alone,
3 of 3.

With 500 pairs hidden, runs leave up to a relative step `√(2 · rate · decay)` of 0.024 and stand from 0.042 on, whichever of the
two sets it. Without hidden pairs a lower rate ends the standing as well, but two networks of three then learned by rote.

So at decay 0.01 the recipe does not leave by the task alone. The holes made to test it help it out.

## Words

- *Leaves*: the first of two reports in a row (`--hold 0.1 1`) above 10% of the other held-out triples, where a guess gives
  2.06% (spread of a report 0.11 points). *Stands*: has not left when stopped, and its training loss is still near 4.53. Knowing
  `a = 0` alone gives 4.517. The latest of the 49 runs, here and in the cohort, that left from their own start at rate 0.01 and
  decay 0.01 did so at 38,250.
- *By rote*: the training triples are learned one by one while the loss on the held-out ones rises from 4.5 to 5 and more.
- *Shared part*: of the 97 normed rows of the table, the mean square of their mean row over the mean square of the rows; 0.01 at
  the start.
- *Relative step*: the rate over the root mean square of a matrix. Under a constant rate and decay the noise of AdamW's steps
  and the shrink balance at a size of about `√(rate / (2 · decay))`. Read at update 45,000 or later, the mean of Q, K, V, Out
  and Down against this rule: 0.59–0.65 for 0.71 at (0.01, 0.01), 0.19–0.20 for 0.22 at (0.01, 0.1), 0.12 for 0.12 at (0.003,
  0.1), 0.05 for 0.07 at (0.01, 1). The relative step is then `√(2 · rate · decay)`.

**The length needs no run.** The rate is constant from the warmup to the cooldown and the batches hang on the update alone, so a
run of 100,000 updates is bit for bit the first 90,000 of one of 441,047 with the same warmup
(`the_length_changes_nothing_before_the_cooldown`). It acts through its 1% of warmup and the cooldown only.

## From one recipe to the other, one thing at a time

Rate 0.01, decay 0.01. First 10% of the other held-out triples, thousands of updates; – stood to the end, 45,000 (60,000 for
`short` and `v3-bounded`). A seed has the same first weights and batches in every arm. The cohort is the recipe of
`capri_milli_mixed`, `v3-silu` and `v3-bounded` that of `capri_milli_v3`.

| Arm | Warmup | Hidden | Activation | 100 | 101 | 102 | 103 | 104 | Predicted | Came |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| cohort, not run here | 4,410 | 500 | SiLU | 32.75 | 28.25 | 17 | 14 | 11.75 | ≥ 9 of 10 | 32 of 32, 11.75–38.25 |
| `short` | 1,000 | 500 | SiLU | 12.75 | 16 | 29.25 | 27.25 | 21.75 | **≤ 3 of 10 (C)** | **5 of 5: failed** |
| `no-warmup` | 1 | 500 | SiLU | 15.25 | 22.25 | 25.5 | 19.75 | | ≥ 3 of 4 | 4 of 4 |
| `bounded-hidden` | 1,000 | 500 | bounded | 12.5 | 12 | 18.25 | 18 | | ≥ 3 of 4 | 4 of 4 |
| `none-hidden` | 4,410 | 0 | SiLU | – | – | – | – | | ≤ 1 of 4 | 0 of 4 |
| `v3-silu` | 1,000 | 0 | SiLU | – | – | – | | | ≤ 1 of 4 | 0 of 3 |
| `v3-bounded` | 1,000 | 0 | bounded | – | – | – | 13.25 | | ≤ 2 of 8 with `v3-silu` | 1 of 4 |
| `numerator`: pairs `(a, c)` | 1,000 | 500 | bounded | – | – | – | | | ≤ 1 of 3 | 0 of 3 |
| `numerator-answer`: pairs `(a, q)` | 1,000 | 500 | bounded | 34.5 | 23 | 27 | | | ≥ 2 of 3 | 3 of 3 |

I had also predicted that the hidden pairs would make no difference if C held; it did not hold, and they make all of it. With
pairs `(a, q)` hidden the runs leave 9 to 22 thousand updates later than with `(x, c)`, on each of the three seeds: the scores
at `c` must come to depend on `a` first.

What one input alone tells of the answer, in nats, counted on the triples trained on (`why warmup alone`; seeds 100–102 agree to
0.001):

| Hidden pairs `(x, c)` | 0 | 100 | 200 | 500 | 1,000 | 2,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| from `c` | 0.005 | 0.016 | 0.026 | 0.059 | 0.116 | 0.241 |
| from `a` | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 |

The 0.005 is the chance of a random half, `96² / (4 · 451,632)`. Pairs `(a, c)` leave both at 0.005; pairs `(a, q)` give 0.059
from `a` (a test counts all four).

## Interventions on three standing networks

Each starts from `v3-bounded` at update 60,000, seeds 100–102, with new moments, and changes one thing. Thousands of updates
after the change until the training loss of 250 updates is below 4.50, and until the run leaves; – never.

| Arm | Change | Loss below 4.50 | Leaves | Stopped | Predicted | Came |
| --- | --- | --- | --- | ---: | --- | --- |
| `continued` | none | –, –, – | –, –, – | 40 | ≤ 1 leaves | 0 |
| `switched` | 500 pairs `(x, c)` hidden | 2, 2.25, 2.25 | 10, 8.25, 11.75 | 40 | ≥ 2 leave | 3 |
| `hidden-100` | 100 pairs hidden | 11, 8.25, 10.5 | 19, 8.75, 17.5 | 40 | **≤ 1 leaves** | **3: failed** |
| `slower` | rate 0.003 | 3.75, 3.5, 3.25 | –, 19.75, – | 40 | **≥ 2 leave** | **1: failed**, two by rote |
| `apart` | the mean row taken from the table's rows | 11.5, 7.75, 7.25 | 16, –, 8 | 30 | **≤ 1 leaves** | **2: failed**, one by rote |
| `turned` | another direction in the mean row's place | 21.5, 22.25, – | –, 22.25, – | 30 | **≥ 2 stand on** | **1: failed** |

- **The hint frees the network** (cause): 3 of 3 against 0 of 3 from the same weights. At a relative step of 0.015 a hint of
  0.016 nats is enough and the 0.005 of chance is not.
- **So does a smaller step** (cause, for the standing alone): at rate 0.003 all three stop standing within 3,750 updates, and
  two learn by rote, 8% of the training triples at the end. This is a second way out, and probably why runs without decay, whose
  matrices grow, leave without hidden pairs, and why some runs of `capri_milli_v3` left in the cooldown.
- **Is it the likeness of the rows? Unclear.** Taken apart, they stay apart (shared part 0.02–0.04 after 5,000 updates; I
  expected 0.9) and all three networks stop standing. But `turned`, a larger blow that leaves the rows alike, also frees two of
  three. It takes at least 10,000 updates longer on each seed, so the likeness seems to hold the network back, but a blow alone
  can do it. By the rule written before the runs `apart` does not count as shown.
- `turned` at seed 100 had passed 4% at 89,500 and was at 8.9% when stopped. Standing is a long wait, not an end.

## What stands: the state of the weights (readings)

On 2,048 windows, a grid of 16 values of `a` by 16 of `b` by 8 of `c` (`why warmup state`).

| Runs | Seeds | Shared part at 5,000 | at 10,000 | later |
| --- | ---: | --- | --- | --- |
| 500 pairs `(x, c)` hidden: cohort, `short`, `no-warmup`, `bounded-hidden` | 12, 5, 4, 4 | 0.87–0.92 | 0.86–0.88 | falls until the run leaves |
| none hidden, standing: `v3-bounded`, `none-hidden`, `v3-silu` | 3, 4, 3 | 0.92–0.96 | 0.95–0.97 | 0.98 at 45,000 to 60,000 |
| none hidden, no decay (`runs/seeds`), all leave | 10 | not saved | 0.90–0.97 | 0.54–0.84 at 20,000 |

- The rows grow alike in every run within 5,000 updates. With pairs hidden it then stops, and without them it goes on. A guess
  at the reason: the rows are the readout too, and are normed, so nearly equal scores, the best answer while nothing is known,
  ask for nearly equal rows; and equal rows hide `a` and `b`. The start is where it can happen, as the matrices are small there
  and the steps large against them.
- In a standing network the stream after the last block at `c` differs between windows by 0.0005–0.0008 of a mean square of
  about 2, in the cohort at 10,000 by 0.004–0.008.
- In `switched` the shared part falls first: from 0.98 to 0.97 in 250 updates, 0.95 in 1,000, 0.90–0.92 in 5,000.
- **Not dead units**: 41–94% of the first block's units are off at `c` in every window where runs stand, 54–78% where they
  leave; on seed 102 all 128 are off or saturated both while it stands and 10,000 updates after `switched`. **Not the gains**:
  their mean size is 2.9–4.2 at 60,000 in the standing three and 2.9–4.4 in the first 5,000 updates of `switched`. **Not closed
  attention**: at `c` the first block looks at `c` alone (97% or more) at update 500 in the cohort, and the standing networks at
  60,000 look at `a` with 0.5–0.75.
- **The start**: the loss of 45 over the first 250 updates is the score of `c`'s own row for itself, 128 where the other rows
  score within some 11 of 0. By update 500 it is gone and in the cohort every matrix still has its first size. I found no trace
  of it later, and a warmup of 1 update, which meets it at the full rate, changes nothing.

## Rates and decays

SiLU. Recorded runs with warmup 4,410, counted here, and three arms of two seeds (100, 101; stopped at 50,000).

| Rate | Decay | `√(2 · rate · decay)` | Hidden | Leave before the cooldown | First 10% at, thousands |
| ---: | ---: | ---: | ---: | --- | --- |
| 0.01 | 0 | 0 | 0 | 10 of 10 | 11–54.75 |
| 0.01 | 0 | 0 | 500 | 5 of 10, five by rote | 16–37 |
| 0.003 | 0 | 0 | 500 | 1 of 5, four by rote | 17.25 |
| 0.01 | 0.01 | 0.014 | 500 | 10 of 10 | 12.75–33.25 |
| 0.003 | 0.1 | 0.024 | 500 | 10 of 10 | 21–61.5 |
| 0.03 | 0.01 | 0.024 | 500 | **2 of 2** (≥ 2 of 3 predicted) | 24.25, 29.25 |
| 0.01 | 0.03 | 0.024 | 500 | **2 of 2** (≥ 2 of 3 predicted) | 19.75, 27.25 |
| 0.03 | 0.03 | 0.042 | 500 | **0 of 2** (0 of 3 predicted) | |
| 0.01 | 0.1 | 0.045 | 500 | 0 of 5 in 390,000 updates | two pass it in the cooldown |
| 0.01 | 1 | 0.14 | 500 | 0 of 1 | |

The two arms at 0.024 are alike in more than the outcome: their matrices differ in size by 3, as the rule says, and their shared
parts agree to 0.01 at 5,000 and 10,000. Without hidden pairs at rate 0.003 and decay 0.01 (0.008), nine of nine runs of
`capri_milli_v3` left.

## Limits

- One modulus, width, depth and batch; all interventions at three seeds, picked because they stood, and the restarts are not
  independent of `v3-bounded`. If arms did not differ, 3 of 3 against 0 of 3 comes once in 20. All arms from their own start at
  rate 0.01 and decay 0.01 whose hidden pairs tell something of `q`: 48 of 48 leave; all others: 1 of 14.
- No run without hidden pairs was followed past 100,000 updates at rate 0.01, and no run here to right answers. Leaving is all
  that is counted.
- Whether the tied, normed readout is needed for the standing is not tested: a readout of its own would tell. Nor is a start
  from larger matrices.
- After seeing data: the arms with hidden pairs, after `short` and `v3-bounded`; seeds 105–109 of `short`, 103 of `v3-silu` and
  102 of the grid dropped; stops moved from 60,000 to 45,000 for `none-hidden`, `no-warmup` and `v3-silu`; `turned` run last, as
  the design had it.

## Commands

Designs were committed before their runs: 297d7ee86, f4bbce3d6, b386ab4b3, 2698abea7, 21f070322, 40ed37aae, ec6f2761c,
d79916549. The runs are in `runs/why/warmup/ARM/sSEED` with `command.txt` and `commit.txt`; 1,617,750 updates in all.
`warmup-1` and `warmup-2` in those files are copies of the program at e17a6e392 and 2698abea7, whose training is the same but for
`--hide-by`. The `shape.txt` of the two `numerator` arms does not say which pairs are hidden: `analyze` would take the wrong halves.

```sh
target/release/capri-milli-mixed recipe --trainer fused --layers 4 --batch 2048 --epochs 2000 --rate 1e-2 --decay 1e-2 --stop-at 45000 --hold 0.1 1 --seed 100 \
    [--warmup 1000] [--activation bounded-silu] [--hide-pairs 500 [--hide-by numerator|numerator-answer]] --save DIR --save-at 5000,10000
target/release/capri-milli-mixed why warmup rows OUT/weights-60000.f32 runs/why/warmup/v3-bounded/s100:60000 apart
target/release/capri-milli-mixed recipe ... --from OUT:60000 --stop-at 90000            # an intervention
target/release/capri-milli-mixed why warmup times LOG...
target/release/capri-milli-mixed why warmup state OUT.jsonl DIR:UPDATE...
target/release/capri-milli-mixed why warmup alone SEED PAIRS...
```

## After the review: the design of the last runs (written before them)

The review ran the plain recipe with a warmup of 60,000 updates: with 500 pairs hidden 0 of 2 leave by 40,000, with none 0 of 3 by 60,000,
and all five learn by rote. I have read its logs with `why warmup times` and get its numbers. So the sentence "the warmup does not matter"
falls. Three questions are left: where between 4,410 and 60,000 this begins, whether what decides is the state that the first 10,000 updates
leave or the steps after them, and whether learning by rote is an end.

*By rote* from here on is a mark that `times` sets: two reports in a row with a held-out loss above 4.8 and under 3% of the held-out triples
right. It is no verdict. Of the 1,895 logs of runs recorded so far, those that left after the mark had been as high as 5.00 before
(`small-model`'s decay 0.005, seed 102: 4.99 at 37,750, out at 42,000), the highest of the cohort had 4.81 (seed 115). The five long
warmups are at 5.03 to 5.08.

A reading before the design (`readings/long-warmup.jsonl`): in the long warmup the matrices grow with the rate, 0.12 at 10,000, 0.25 at 20,000
and 0.67 at 60,000, so the relative step from 10,000 on is 0.013 to 0.015, the 0.015 at which the plain recipe settles. What it lacks is
the start of the plain recipe, whose relative step is 0.038 at 2,000 and 0.030 at 5,000. In that start the rows grow alike and 50 to 60% of
the first block's units at `c` go off; in the long warmup no unit goes off by 60,000. So a low step *now* does not explain its rote,
and I expect the state at 10,000 to decide.

All arms: SiLU, rate and decay 0.01, `--hold 0.1 1`, seeds 100, 101, 102.

| Arm | From | Schedule | Limit | Predicted |
| --- | --- | --- | ---: | --- |
| `long-hidden`, seed 102 alone, as the review's 100 and 101 | the start, 500 hidden | warmup 60,000 | 20,000 | by rote by 20,000 |
| `long-in-full` | the long warmup at 10,000, 500 hidden, its matrices whose scale the scores do not see (table, Q, K, V, Out, Down) at the sizes of the cohort's | the cohort's from 10,000 on | 30,000 | by rote on ≥ 2 of 3, ≤ 1 leaves |
| `full-in-long` | the cohort at 10,000, those matrices at the sizes of the long warmup's | warmup 60,000 | 35,000 | ≥ 2 of 3 leave, ≤ 1 by rote |
| `warmup-20000` | the start, 500 hidden | warmup 20,000 | 40,000 | ≥ 2 of 3 leave |
| `long-in-full-none` | the long warmup at 10,000, none hidden, at the sizes of `none-hidden` | `none-hidden`'s | 25,000 | ≥ 2 of 3 go below a loss of 4.50, so do not stand |
| `rote-in-full` | the long warmup at 40,000, 500 hidden, seeds 100, 101, as it is | the cohort's | 70,000 | ≥ 1 of 2 leaves |

- If the schedule after 10,000 decides and not the state, the second and third come out the other way round. With the sizes taken over, the steps
  relative to these matrices are those of the run whose schedule it is. Up cannot be brought to another size without a change of
  the scores: in `long-in-full` it starts at 0.12 under the full rate, so its steps are large at first, and in `full-in-long`
  small. That pushes each arm toward its schedule's outcome. So the outcome of the state is evidence for the state; the other is not clean evidence for the
  schedule.
- Both arms restart with new moments, and the uncut runs are the controls: cohort 3 of 3 leave, long warmup 3 of 3 by rote if seed 102 is.
- The fifth asks the same of the standing: `none-hidden` stood on 3 of 3 of these seeds with rows alike and units off.
- Order: as in the table. A run is started only if its limit fits into what is left of 300,000 updates; so the last arms may have fewer seeds.

**One control more, written after the runs above and before its own.** `long-in-full-none` stood for 11,000 updates and then two of its three seeds ended it,
at 21,250 and 22,750, where the uncut runs of the same seeds, schedule and batches stood to 45,000. A restart alone could do that. `restarted-none`: `none-hidden` at 10,000,
as it is, with new moments on its own schedule, seeds 100 and 101 (the two that ended it), to 25,000. Predicted: 0 of 2 go below a loss of 4.50. With 266,500 of 300,000 updates used, these 30,000 are the last.
