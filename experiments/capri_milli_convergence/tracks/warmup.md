# Track `warmup`: which warmups, rates, decays and lengths leave the standstill at all?

Corrected on 2026-12-26 after a review with runs of its own (`runs/why/warmup/review/`); what it changed is the second section.

## Answer

**With 500 pairs `(x, c)` hidden, every warmup from 1 to 20,000 updates leaves; without hidden pairs, at warmups up to 4,410, a run seldom does.**
At rate and decay 0.01, 4 of 4 seeds leave at a warmup of 1, 5 of 5 at 1,000, 32 of 32 at 4,410 and 3 of 3 at 20,000. With no pair hidden 0 of 6 seeds leave
by 40,000 to 45,000 updates with SiLU, and 1 of 4 by 60,000 with the bounded SiLU. Hypothesis C, that a warmup of 1,000 keeps the network standing, is wrong.

**A warmup of 60,000 sends runs another way, with and without hidden pairs**: 6 of 6 first learn single triples *by rote*, and none had left when stopped (20,000 to 60,000).
That is no end: put on the plain schedule at 40,000, one of two left 14,000 updates later.

A hidden pair `(x, c)` is an answer that never follows this `c` in training, so 500 of them tell 0.054 nats of the answer from `c` alone. This hint, not the
missing triples, frees networks that stand: 3 of 3 with it, 0 of 3 with as many triples hidden by pairs `(a, c)`, which tell nothing, 0 of 3 with no change.

With the hint, runs leave up to `rate · decay` = 3e-4 and stand at 9e-4. The length of a run acts only through its 1% of warmup and the cooldown.

## What the review changed

1. *Withdrawn*: "the warmup does not matter". I had tried 1 to 4,410. The review's warmup of 60,000 learns by rote on 5 of 5 runs; I read its logs and added a sixth. New here: 20,000 updates still leave, 3 of 3.
2. *Withdrawn*: that `turned` is the larger blow and so a control for `apart`. It is larger as a distance only. The mean training loss of the 250 updates after it is 4.55 to 4.57, after `apart` 7.8 to 8.7 (4.53 while standing). `apart` also
   brings the first block's units that are off from 89, 87 and 57% to 0, which stood in my own readings and not on this page. The two arms differ in three things, and "the likeness seems to hold the network back" has no support.
3. *Withdrawn*: the guess that equal scores ask for equal rows. In the long warmup without hidden pairs the loss at 10,000 is that of a guess, 4.530 to 4.533, with a shared part of 0.17 to 0.23.
4. *Narrowed*: likeness of the rows does not tell a standing run from one that will leave. The pairs `(a, q)` arm, which leaves, has 0.91 to 0.97 at 10,000 and the one bounded run that leaves without a hint 0.93 at 5,000; I had left both out of the table.
   In the cohort it does not foretell the time (correlation with its logarithm 0.08 at 5,000 and 0.24 at 10,000, 32 seeds, my own readings).
5. *Narrowed*: the edge is one of `rate · decay`. That the relative step is the cause was an interpretation: my arms vary only the product. At (0.03, 0.03) the table has size 1.16, so a relative step of 0.026 and not the rule's 0.042.
6. *Corrected*: seeds are counted, not arms. "1 of 11", "48 of 48" and "1 of 14" pooled arms with the same first weights and batches.
7. *Corrected*: the `(a, c)` and `(a, q)` arms were run from fresh weights; the answer read as if from the standing networks. The review ran `(a, c)` from those: 0 of 3 in 15,000 updates. A restart rounds the weights to BF16, also in `continued`.
8. *Corrected*: seed 4 without decay leaves at 55,250, not 54,750. The nine runs of `capri_milli_v3` at rate 0.003 are of two seeds, and with 500 pairs hidden its seed 1 went by rote.
9. *Corrected, found here*: with the mark below, 3 of 3 networks of `slower` go by rote and one of them then leaves. I had written "one leaves, two by rote".
10. *Programs*: `times` counts two reports in a row and marks rote; `alone` counts `b` too; a run of `--hide-by` says so in `shape.txt`, and the programs that rebuild the halves refuse it (the review's `switched-numerator` still says 500 pairs `(x, c)`).

**Not accepted, by number.** (a) That with a long warmup a network "neither stands nor leaves, it learns by rote", as an outcome: of the runs marked by rote here, 4 have left, 4,000 to 7,250 updates after the mark or, from 40,000, 14,000 after the change of schedule. (b) That the rows grow
alike because of large steps *early on*: put on the plain schedule at 10,000, the rows of the long warmup go from 0.17–0.23 to 0.84–0.90 in 5,000 updates (`long-in-full-none`).

## Words

- *Leaves*: the first of two reports in a row above 10% of the other held-out triples, where a guess gives 2.06% (spread of a report 0.11 points).
- *Stands*: has not left and its training loss is still near 4.53. Knowing `a = 0` alone gives 4.517. *Ends the standing*: a training loss of 250 updates below 4.50. Where a hint is new this means less: the hint of 500 pairs alone brings the loss to about 4.46.
- *By rote*: two reports in a row with a held-out loss above 4.8 and under 3% of the held-out triples right. A mark, no verdict: of the 1,895 logs recorded before the last runs, those that left after it had been as high as 5.00. Of ten so marked without decay (`runs/hidden-pairs`, `runs/seeds`) nine never left in 441,000 updates.
- *Shared part*: of the 97 normed rows of the table, the mean square of their mean row over the mean square of the rows; 0.01 at the start. *Off*: a unit of the first block whose input at `c` is below −4 in every window.
- *Relative step*: the rate over the root mean square of a matrix. Under a constant rate and decay the size settles near `√(rate / (2 · decay))`.

**The length needs no run.** Rate and batches hang on the update and the warmup alone, so a run of 100,000 updates is bit for bit the first 90,000 of one of 441,047 with the same warmup
(`the_length_changes_nothing_before_the_cooldown`; the review compared the weights at 2,000 on the card).

## From one recipe to the other, one thing at a time

Rate 0.01, decay 0.01. When a run leaves, thousands of updates; – stood to the end, 45,000 (`v3-bounded` 60,000). A seed has the same first weights and batches in every arm, so rows are paired and not independent.
The cohort is the recipe of `capri_milli_mixed`, `v3-silu` and `v3-bounded` that of `capri_milli_v3`.

| Arm | Warmup | Hidden | Activation | 100 | 101 | 102 | 103 | 104 | Predicted | Came |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| cohort, not run here | 4,410 | 500 | SiLU | 32.75 | 28.25 | 17 | 14 | 11.75 | ≥ 9 of 10 | 32 of 32, 11.75–38.25 |
| `short` | 1,000 | 500 | SiLU | 12.75 | 16 | 29.25 | 27.25 | 21.75 | **≤ 3 of 10 (C)** | **5 of 5: failed** |
| `no-warmup` | 1 | 500 | SiLU | 15.25 | 22.25 | 25.5 | 19.75 | | ≥ 3 of 4 | 4 of 4 |
| `warmup-20000` | 20,000 | 500 | SiLU | 15.25 | 17.75 | 21.5 | | | ≥ 2 of 3 | 3 of 3 |
| `long-hidden`, 100 and 101 by the review | 60,000 | 500 | SiLU | rote | rote | rote | | | rote | 3 of 3, marked at 18.75–19.25 |
| `bounded-hidden` | 1,000 | 500 | bounded | 12.5 | 12 | 18.25 | 18 | | ≥ 3 of 4 | 4 of 4 |
| `none-hidden` | 4,410 | 0 | SiLU | – | – | – | – | | ≤ 1 of 4 | 0 of 4; seeds 3, 4 by the review: 0 of 2 by 40,000 |
| `v3-silu` | 1,000 | 0 | SiLU | – | – | – | | | ≤ 1 of 4 | 0 of 3 |
| `long-warmup`, by the review | 60,000 | 0 | SiLU | rote | rote | rote | | | ≥ 2 end the standing, **≥ 1 leaves** | 3 end it, **0 leave**; marked at 20.25–20.5 |
| `v3-bounded` | 1,000 | 0 | bounded | – | – | – | 13.25 | | ≤ 2 of 8 with `v3-silu` | 1 of 4 |
| `numerator`: pairs `(a, c)` | 1,000 | 500 | bounded | – | – | – | | | ≤ 1 of 3 | 0 of 3 |
| `numerator-answer`: pairs `(a, q)` | 1,000 | 500 | bounded | 34.5 | 23 | 27 | | | ≥ 2 of 3 | 3 of 3 |

- `long-hidden` was stopped at 40,000, 40,000 and 20,000, `long-warmup` at 60,000. So "none left" is a statement up to there.
- The hidden pairs are a cause at warmups of 1,000 and 4,410: on each of the six seeds 100–103, 3 and 4 the run with them leaves and the one without stands. Five of five at a warmup of 1,000 put the share that leaves above 0.55 (95%, one-sided), not at 1.
- I had also predicted that the hidden pairs would make no difference if C held; it did not hold, and they make all of it.

What one input alone tells of the answer, in nats, counted on the triples trained on (`why warmup alone`; the seeds agree to 0.001):

| Hidden pairs `(x, c)` | 0 | 100 | 200 | 500 | 1,000 | 2,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| from `c` | 0.005 | 0.016 | 0.026 | 0.059 | 0.116 | 0.241 |
| from `a` or from `b` | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 |

The 0.005 is the chance of a random half, `96² / (4 · 451,632)`. Pairs `(a, c)` leave all at 0.005; pairs `(a, q)` give 0.059 from `a`. A hint from `b` was not tried. The hint is not enough by itself: with a warmup of 60,000 and the same 0.059 the runs go by rote.

## Leaving or rote: the state after 10,000 updates, or the steps after it?

In the long warmup the matrices grow with the rate, so from 10,000 on the relative step is 0.013 to 0.015, where the plain recipe settles too. What is missing is the plain recipe's start: 0.038 at 2,000 and 0.030 at 5,000 against 0.009 or less. So I crossed the
two at 10,000: the weights of one, with the matrices whose scale the scores do not see brought to the sizes of the other, on the other's schedule. Seeds 100–102; the uncut runs are the controls. Thousands of updates.

| Weights at 10,000 from | Schedule from there | Hidden | Marked by rote | Leaves | Stopped | Predicted |
| --- | --- | ---: | --- | --- | ---: | --- |
| plain (cohort) | plain | 500 | –, –, – | 32.75, 28.25, 17 | 160 | |
| plain, `full-in-long` | warmup 60,000 | 500 | –, 30.25, – | 17.75, –, 24 | 35 | ≥ 2 leave, ≤ 1 rote: held |
| warmup 60,000 (`long-hidden`) | warmup 60,000 | 500 | 19.25, 18.75, 19.25 | –, –, – | 40, 40, 20 | |
| warmup 60,000, `long-in-full` | plain | 500 | 22.25, 21.5, 21 | –, –, 26 | 30 | ≥ 2 by rote, ≤ 1 leaves: held |
| plain (`none-hidden`) | plain | 0 | –, –, – | –, –, – | 45 | |
| plain, `restarted-none` | plain | 0 | –, – | –, – | 25 | 0 of 2 end the standing: held |
| warmup 60,000 (`long-warmup`) | warmup 60,000 | 0 | 20.5, 20.25, 20.25 | –, –, – | 60 | |
| warmup 60,000, `long-in-full-none` | plain | 0 | –, –, – | 23.25, –, – | 25 | ≥ 2 end the standing: held, by 2, but see below |

- **With the hint, the mark goes with the state** (cause, three seeds): 6 of 6 runs from the long warmup's weights get it and 1 of 6 from the plain ones; by schedule it is 3 of 6 and 4 of 6. On each seed the plain schedule gives rote from the one state and not from the other (three of
  three alike: chance 1 in 8). Leaving itself is not settled by it: 1 of 3 against 2 of 3.
- **Without the hint, the schedule decides** (cause, three seeds). The same weights that go by rote under the slow climb stand under the plain one: a loss of 4.53 from 12,500 on, rows alike again (0.84–0.90 at 15,000, 0.93–0.96 at 20,000), 41 to 65% of the units off
  at 15,000 where none was. So the standing needs no fast start; it is made anew. My prediction held by its letter and for the wrong reason: I expected these runs not to stand.
- They then ended the standing on 2 of 3 seeds, at 22,750 and 21,250; one left, the other was at a loss of 3.95 when stopped. The plain weights of these two seeds, restarted in the same way, did not by 25,000, nor uncut by 45,000. So something of the early weights is left, and
  none of my readings names it.
- Up could not be brought to the other size without a change of the scores. In `long-in-full` it starts at 0.12 for the plain 0.42 to 0.68 and catches up by 20,000. This pushes each arm toward the outcome of its schedule, so it speaks for the first bullet and leaves the second less clean.
- **Rote is no end** (cause for the schedule not shown, no control): the long warmup's networks at 40,000, 8.5% of the training triples known, went on with the plain schedule (`rote-in-full`; ≥ 1 of 2 predicted to leave). Seed 101 left at 54,000, seed 100 had a held-out loss of 5.07 at 70,000.

## Interventions on three standing networks

Each starts from `v3-bounded` at update 60,000, seeds 100–102, picked because they stood, with new moments, and changes one thing. Thousands of updates after the change; – never.

| Arm | Change | Ends the standing | Marked by rote | Leaves | Stopped | Predicted | Came |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| `continued` | none | –, –, – | – | –, –, – | 40 | ≤ 1 leaves | 0 |
| `switched` | 500 pairs `(x, c)` hidden | (a hint is new) | – | 10, 8.25, 11.75 | 40 | ≥ 2 leave | 3 |
| `switched-numerator`, by the review | 500 pairs `(a, c)` hidden | –, –, – | – | –, –, – | 15 | 0 end it | 0 |
| `hidden-100` | 100 pairs `(x, c)` hidden | (a hint is new) | – | 19, 8.75, 17.5 | 40 | **≤ 1 leaves** | **3: failed** |
| `slower` | rate 0.003 | 3.75, 3.5, 3.25 | 12.25, 12.5, 10.75 | –, 19.75, – | 40 | **≥ 2 leave** | **1: failed** |
| `apart` | the mean row taken from the table's rows | 11.5, 7.75, 7.25 | –, 15.25, – | 16, –, 8 | 30 | **≤ 1 leaves** | **2: failed** |
| `turned` | another direction in the mean row's place | 21.5, 22.25, – | – | –, 22.25, – | 30 | **≥ 2 stand on** | **1: failed** |

- **The hint frees the network** (cause): 3 of 3 against 0 of 3 with as many triples taken out without a hint, and 0 of 3 with nothing changed. If arms did not differ, 3 of 3 against 0 of 3 comes once in 20.
- **A smaller rate ends the standing too** (cause): 3 of 3 within 3,750 updates. All three then learn by rote, and one leaves 7,250 updates after the mark.
- **Whether likeness of the rows holds a network is unclear.** `apart` changes the likeness, shocks the network and revives its units at once, and `turned` does the first not at all, the second little, and the third for under 2,000 updates. A control would have to raise the loss as much and revive the same units with the rows alike. I also expected
  the rows to grow alike again within 5,000 updates (0.9); they stay at 0.02 to 0.04. `turned` uses one random direction for all seeds.

## The state of the weights (readings)

On 2,048 windows, a grid of 16 values of `a` by 16 of `b` by 8 of `c` (`why warmup state`).

| Runs | Seeds | Shared part at 5,000 | at 10,000 | later |
| --- | ---: | --- | --- | --- |
| cohort | 32 | 0.87–0.92 | 0.86–0.89 | falls until the run leaves |
| `short`, `no-warmup`, `bounded-hidden`: leave | 5, 4, 4 | 0.87–0.92 | 0.86–0.88 | the same |
| `warmup-20000`: leave | 3 | 0.13–0.17 | 0.72–0.75 | not saved |
| `numerator-answer`: leave | 3 | 0.94–0.95 | 0.91–0.97 | 0.84–0.87 at 20,000 |
| `v3-bounded` seed 103: leaves with no hint | 1 | 0.93 | 0.86 | 0.71 at 13,500 |
| no hint, standing: `v3-bounded`, `none-hidden`, `v3-silu` | 3, 4, 3 | 0.92–0.96 | 0.95–0.97 | 0.98 at 45,000 to 60,000 |
| warmup 60,000, no hint: rote | 3 | 0.03–0.04 | 0.17–0.23 | 0.60–0.64 at 60,000 |
| warmup 60,000, 500 hidden: rote | 3 | not saved | 0.10–0.13 | 0.45–0.48 at 40,000 (2 seeds) |
| no hint, no decay (`runs/seeds`), all leave | 10 | not saved | 0.90–0.97 | 0.54–0.84 at 20,000 |

- Networks that have stood for long have rows alike to 0.98. Runs that leave can have rows as alike at 5,000 to 10,000, or much less alike. So it is a reading that follows the arm.
- In a standing network the stream after the last block at `c` differs between windows by 0.0005–0.0008 of a mean square of about 2, in the cohort at 10,000 by 0.004–0.008.
- Units off do not tell them apart either: 41–94% where runs stand, 48–78% where they leave after a warmup up to 4,410, 2 to 5% in `warmup-20000`, which leaves, and none in the long warmup, which goes by rote.
- Nor the gains (mean size 2.9–4.2 in the standing three at 60,000, 2.9–4.4 in the first 5,000 updates of `switched`), nor closed attention: at `c` the first block looks at `c` alone (97% or more) at 500 in the cohort, and the standing networks look at `a` with 0.5–0.75. The review did not check these two.
- **The start**: the loss of 45 over the first 250 updates is the score of `c`'s own row for itself, 128 where the other rows score within some 11 of 0. By update 500 it is gone and in the cohort every matrix still has its first size. I found no trace
  of it later, and a warmup of 1 update, which meets it at the full rate, changes nothing.

## Rates and decays

SiLU, 2,048 windows. Recorded runs with warmup 4,410 counted here, three arms of two seeds (100, 101; stopped at 50,000), and runs of the track `small-model` (its warmup is 4,410 too; stopped at 60,000).

| Rate | Decay | Product | Hidden | Leave before the cooldown | At, thousands |
| ---: | ---: | ---: | ---: | --- | --- |
| 0.01 | 0 | 0 | 0 | 10 of 10 | 11–55.25 |
| 0.01 | 0 | 0 | 500 | 5 of 10, five by rote | 16–37 |
| 0.003 | 0 | 0 | 500 | 1 of 5, four by rote | 17.25 |
| 0.01 | 0.0025, `small-model` | 0.25e-4 | 500 | 1 of 4, three by rote | 20.75 |
| 0.01 | 0.005, `small-model` | 0.5e-4 | 500 | 4 of 4, one after the rote mark | 20.25–42 |
| 0.01 | 0.01 | 1e-4 | 500 | 10 of 10 | 12.75–33.25 |
| 0.01 | 0.02, `small-model` | 2e-4 | 500 | 4 of 4 | 17.75–43.25 |
| 0.003 | 0.1 | 3e-4 | 500 | 10 of 10 | 21–61.5 |
| 0.03 | 0.01 | 3e-4 | 500 | **2 of 2** (≥ 2 of 3 predicted) | 24.25, 29.25 |
| 0.01 | 0.03 | 3e-4 | 500 | **2 of 2** (≥ 2 of 3 predicted) | 19.75, 27.25 |
| 0.01 | 0.04, `small-model` | 4e-4 | 500 | 3 of 4 | 32–45 |
| 0.03 | 0.03 | 9e-4 | 500 | **0 of 2** (0 of 3 predicted) | |
| 0.01 | 0.1 | 1e-3 | 500 | 0 of 5 in 390,000 updates | two pass it in the cooldown |
| 0.01 | 1 | 1e-2 | 500 | 0 of 1 | |

So with the hint there is a window: too small a product goes by rote, too large a one stands. Every arm moves the product, so the relative step `√(2 · rate · decay)` cannot be told from the time `1 / (rate · decay)` in which the decay forgets; that needs the matrices rescaled at a fixed
rate and decay. The long warmup is by rote although its product passes 0.25e-4 at 15,000 and 1e-4 at 60,000: the product at one time is not all.

## Limits

- One modulus, width, depth and batch. Interventions and the cross are on three seeds. Runs without a useful hint are of 6 seeds with SiLU and 4 with the bounded one, three of them the same.
- No run without hidden pairs at decay 0.01 was followed to right answers, here or in the review. Leaving is all that is counted. Standing is a long wait: seed 100 stood to 80,000 in the track `data-size`.
- Not run: warmups between 20,000 and 60,000; a constant rate of 0.003 with the hint; the long warmup beyond 60,000 on its own schedule; a readout of its own; a hint from `b`.
- After seeing data: the arms with hidden pairs, after `short` and `v3-bounded`; seeds 105–109 of `short`, 103 of `v3-silu` and 102 of the grid dropped; stops moved from 60,000 to 45,000 for `none-hidden`, `no-warmup` and `v3-silu`; the review's
  `long-hidden` after its `long-warmup`; the mark of rote, set after the review's logs; `restarted-none`, after `long-in-full-none`, on the two seeds that had ended the standing.

## Commands

Designs were committed before their runs: 297d7ee86, f4bbce3d6, b386ab4b3, 2698abea7, 21f070322, 40ed37aae, ec6f2761c, d79916549, and after the review 3028387d2 and 37d1feb40. The runs are in `runs/why/warmup/ARM/sSEED` with
`command.txt` and `commit.txt`; 1,617,750 updates before the review and 298,500 after it. `warmup-1`, `warmup-2` and `warmup-3` in those files are copies of the program at e17a6e392, 2698abea7 and 72511e04b, whose training is the same but for `--hide-by`;
the review found the stored weights again bit for bit at 2,000 with the second, and the program of this page those of the cohort's seed 100.

```sh
target/release/capri-milli-mixed recipe --trainer fused --layers 4 --batch 2048 --epochs 2000 --rate 1e-2 --decay 1e-2 --stop-at 45000 --hold 0.1 1 --seed 100 \
    [--warmup 1000] [--activation bounded-silu] [--hide-pairs 500 [--hide-by numerator|numerator-answer]] --save DIR --save-at 5000,10000
target/release/capri-milli-mixed why warmup rows OUT/weights-60000.f32 runs/why/warmup/v3-bounded/s100:60000 apart
target/release/capri-milli-mixed why warmup graft OUT/weights-10000.f32 runs/why/warmup/review/long-warmup-hidden/s100:10000 runs/why/cohort/s100:10000 sizes unseen
target/release/capri-milli-mixed recipe ... --from OUT:60000 --stop-at 90000            # an intervention
target/release/capri-milli-mixed why warmup times LOG...
target/release/capri-milli-mixed why warmup state OUT.jsonl DIR:UPDATE...
target/release/capri-milli-mixed why warmup alone SEED PAIRS...
```
