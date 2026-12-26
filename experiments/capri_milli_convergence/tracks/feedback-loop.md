# Track `feedback-loop`: is the ripening a loop between the table and the clock?

**TL;DR.** In the form in which G was put, yes: hold the clock out of the scores at all frequencies, and the table stops ripening. Given back its clock, the network waits about as long as if
those updates had not been. Both arms of the loop are there. But the table needs only the clock's *presence*: held at a fixed size, so that nothing can feed on itself, the ripening goes on at about three
quarters of its pace. Six seeds with a table stage, one setting.

Hypothesis G of [`../task.md`](../task.md). The loop has two arms. *Arm 1:* a larger clock ripens the table. *Arm 2:* a riper table lets the clock grow. Arm 2 had been driven before: a model given the table of 18,000 updates later
has the later clock within 1,000 updates (`capri_milli_mixed/README.md`, *What ripens slowly*). Arm 1 had not been touched.

## The answer in numbers

*Ripening rate:* how much shorter the wait for the switch (10% of the hidden pairs right) gets with each update. Untouched training has 1 by definition, a table that stands still 0. Mean ± standard deviation over seeds.

| What was changed, everything else held | Rate | Seeds | Kind |
| --- | ---: | ---: | --- |
| no clock at any frequency, from 4,000 to 12,000 updates of it | **0.08 ± 0.21** | 5 | cause |
| the same wait, of the run's own models 10,000 updates apart, that aged with their clock | 1.09 ± 0.12 | 5 | its unit |
| the table alone, moved into the early model: aged 10,000 updates with the clock | **0.94 ± 0.04** | 3 | cause |
| the table alone, moved into the early model: aged 12,000 updates without a clock | **−0.03 ± 0.07** | 3 | cause |
| clock held at its size at the start, 12,000 updates | 0.73 ± 0.41 | 6 | cause |
| clock held at twice that size | 1.38 ± 0.33 | 6 | cause |
| control: the same spring puts numbers of the clock's size on shuffled candidates and holds them, the clock free | 0.74 ± 0.11 | 6 | control |

In each of the five seeds the rate without a clock is below the one with it, by 0.89 to 1.27, and in each of the six it is higher at twice the clock than at its own size, by 0.35 to 1.19. Two orders of the batches move a wait by 100 to 1,000 updates, so a rate by up to 0.1.

Arm 2 shows here too. In the first cut below the clock keeps its own push and only the *rest* of the scores is asked to do without it. Within 4,000 updates the clock at the 8 frequencies of that cut
falls to 9 to 26% of its size, from between 0.56 and 1.27 to between 0.09 and 0.20, in all six seeds. In the three with an untouched run beside it, it grows by 16 to 41% meanwhile.

## Every wait

Updates from the end of the cut to 10% of the hidden pairs right. `U` is where the cut starts, a saved update of the run. Spring 0.1, batches of order 1001.

| Seed, `U` | No cut: saved run; others | `held:0` 4,000 | `held:0` 12,000 | `held:0` 4,000 from `U + 10,000` | `held:1` 12,000 | `held:2` 12,000 | `heldbeside:1` 12,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8, 100,000 | 24,397; 25,424 | 33,094 | over 30,000 | no model saved | 19,303 | 4,986 | 14,185 |
| 106, 70,000 | 19,366; 19,878, 19,638 | 25,186 | 22,178 | 12,489 | 14,674 | 8,453 | 11,666 |
| 107, 120,000 | 15,547; 15,625 | 20,450 | 21,656 | 9,235 | 1,789 | −4,831 | 7,031 |
| 111, 50,000 | 16,362 | 20,408 | 19,048 | 9,777 | 7,767 | 2,222 | 8,665 |
| 112, 80,000 | 20,102 | 24,040 | 24,623 | 13,770 | 4,595 | 392 | 9,690 |
| 119, 50,000 | 17,583 | 19,239 | 18,860 | 9,592 | 13,778 | 3,608 | 9,790 |

A negative wait: the switch came during the cut. Seed 8 is left out of the rate without a clock, as its run ended first (its rate is below 0.39).

The table moved by hand, `cause refit DIR U OUT table OTHER:UPDATE`, then the plain wait:

| Seed | Its own table | The run's table at `U + 10,000` | The table after `held:0:12000` |
| ---: | ---: | ---: | ---: |
| 106 | 20,788 | **10,876** | 21,794 |
| 107 | 16,866 | **7,688** | 17,577 |
| 111 | 17,355 | **8,215** | 16,889 |

## Design

**The spring** (`held:κ`). Read each row of scores by the distance `d = q − s` of the candidate from the answer. The mean over a batch at each `d` is the batch's profile. Of its 48 frequencies the middle cosine is the background, a spike at the
answer that a table makes too; the clock is what stands above it, cosine and sine. The loss is the plain one and `λ/2` times the squared distance of the batch's clock from `κ` times the clock at `U`. Everything
else is the recipe's: rate, decay, batches. The moments start at 0 in every run, the uncut ones too. After the cut, plain training until half of the hidden pairs are right.

**The strength** was set by a rule before any wait was seen: the least `λ` of 0.01, 0.03, 0.1, 0.3 that holds every amplitude to 0.08 in seed 100 after 1,500 updates of `held:0` and `held:2`. It is 0.1. At the end of `held:0:12000` no amplitude is over 0.02 in any
seed, read in binary64, where the clocks at `U` have 0.5 to 0.9 at their largest.

**The control** (`heldbeside:1`). The same spring, on the scores by shuffled candidates, a Latin square, so that it touches no function of `d`. It forces numbers of the size of the clock at `U` into the scores.

**Seeds.** By a rule fixed first: 90% of the held-out triples right at `T₉₀`, 10% of the hidden pairs at `T₁₀ ≤ 160,000`, and a saved `U ≥ T₉₀` with `T₁₀ − U` from 14,000 to 25,000; the first six in the order they were made, seed 8 of `hidden-pairs` and
106, 107, 111, 112, 119 of the cohort. So these are seeds with a table stage. Of the first 20 seeds of the cohort these 5 pass.

## The first cut, and why it was replaced

`clock:κ` left the network's clock alone and showed another one to all the rest: the gradient by the scores was `shown + Π (own − shown)`, `own` of the scores as they are, `shown` of the scores with the clock's 8 strongest frequencies replaced
by `κ` times those at `U`, and `Π` the projection on them. In seed 106 it gave the rates 0.32, 0.73 and 1.04 for `κ` = 0, 1, 2, a rate of 0.66 between 4,000 and 12,000 updates of `clock:0`, and after 24,000 the wait of 8,002 that this foretells. By my rule that refuted G.

It was a leak. The weights at the end of `clock:0`, read at all 48 frequencies, held a *new* clock at frequencies outside the 8: 0.31 at frequency 38 after 12,000 updates and 0.86 at 27 after 24,000. All six seeds had one of 0.31 to 0.56 after 12,000. So the table still saw a clock. The spring on all
frequencies closes the hole, and the ripening stops. What follows from the first cut is arm 2 above, and that a clock of other frequencies does as well.

Its controls failed too. `shuffled:0` added numbers that grow with the clock, and clock and table ran away to 15 times their size. `beside:1`, a fixed burden that the clock's own push does not see, made the clock grow and the switch come 590 updates before its end (rate 1.68).

## Predictions and what came

| Written before the runs, in commit | Predicted | Came |
| --- | --- | --- |
| `25d546b4b`: `clock:0` | rate 0.2 | 0.20 ± 0.21 over six seeds, but by a cut that leaks |
| `25d546b4b`: a clock of the size at the start, and of twice that | 0.7 and 2, as the rate goes with its square | 0.73 and **1.38** with the spring (0.73 and 1.04 with the first cut): the second **failed**, the rate goes about with the size and not with its square |
| `25d546b4b`: the shuffled controls | 1 | **failed**: 1.71 with a runaway, and 1.14; seed 106 only |
| `babd9a934`: the rate within `clock:0`, and that G fails | 0.6 | 0.66 and 0.65 in seed 106; **the conclusion was wrong**, by the leak |
| `babd9a934`: wait after `clock:0:24000` | some 8,000 | 8,002 |
| `e7440fee3`: rate within `held:0`; G holds below 0.25 | 0.4, even odds | **0.08**: lower than I thought, G holds by the rule |
| `e7440fee3`: `heldbeside:1` | 0.7 to 1.2 | **failed by a little**: 0.74 on the mean, three of six at 0.64 to 0.66 |
| `b9ab98cc5`: with the clock, `ρ₁`; without, `ρ₀`; G holds if `ρ₀ / ρ₁` is below 0.35 | 0.8; 0.3; 0.4 | 1.09; 0.08; **0.07**: G holds |
| `882bcec60`: the later table shortens the wait | by 6,000 or more | by 9,912, 9,178 and 9,140 |
| `882bcec60`: the table aged without a clock | by less than a third of that | by −1,006, −711 and +466 |

Chosen after data: the spring in place of the first cut (after eight runs of it); the test from `U + 10,000` and the moved tables (after `held:0` was in, to rule out two other readings of it). Each had its rule before its own runs.

## Why the two extra tests were needed

- After `held:0` the clock grows again from nothing, and the wait counts that. So 0.08 needs the rate of a table that aged *with* its clock and then lost it for the same 4,000 updates. That is 1.09, and not less than 1.
- The spring empties the scores, but what makes the waves may live on in the lower blocks and die slowly, hiding a table that ripens. The moved tables rule that out: they carry the table's part of the scores into one and the same early model.

## What this says, and what it does not

- **Causes:** the presence of a clock in the scores is needed for the table to ripen; the table's age is carried by the table; asking the rest of the scores to do without the clock makes the clock shrink. So both arms are there, and G holds in this form: the loop is cut at
  the clock and the ripening stops. My first rule also asked for a rate over 1.5 at twice the clock. It is 1.38, so by that rule the answer is mixed: the table needs the clock, and gains less from a larger one than I had thought.
- **The loop need not turn for the table to ripen.** With the clock held at its size, which opens the loop, the rate is 0.73 ± 0.41 over these 12,000 updates, from 0.32 to 1.29. How much of the missing quarter is the clock's growth and how much the spring cannot be told: the control has
  the rate 0.74 with a free clock, but under its spring that clock grew only 1.2 times on the mean, where the untouched one grows 1.6 to 2.5 times.
- **More clock, faster ripening** is a cause for the wait and not yet for the table: after `held:2` the network also starts with twice the clock. By hand that was worth 1,500 updates before (README), which would leave 1.25 of the 1.38. Its table was not moved by itself.
- **Not shown:** the reason that G gives, that a larger clock leaves the table *less to do*. What changes in the table is still open, see the track `table-ripening`.
- **Side effects of the spring.** With `κ ≥ 1` or on shuffled candidates it lets the whole scale of the scores run off: what the rows have beside the clock and the spike, most of it the table, ends at a root mean square between 2.6 and 8.3 in `held:1`, from 4.1 to 5.7 at `U`. That may be the scatter. In `held:0` it stays between 3.4 and 4.3.
  A small table is no reason to stand still: seeds 107 and 112 ripened fastest under `held:1`, with the smallest, 2.6 and 3.4.
- One setting (rate and decay 0.01, 500 hidden pairs, 4 blocks of width 128), cuts of 4,000 to 12,000 updates, 14,000 to 25,000 before the switch, and only seeds with a table stage.
- Not run: the pilot on seed 100 but for the spring's strength, `held:0:24000` and `burden:1`, all announced in the commits above and dropped for the budget, which the track overran by 11%.

## Checks and commands

Programs: `capri-milli-mixed why feedback-loop` (`src/why/feedback_loop.rs` and its folder), no change in shared code. Known answers in the tests: a clock found beside a spike and a table; the softmax against binary64; the cut's gradient against the plain gradient of
scores changed by hand; the springs find what was put in and nothing beside it. On the card, 12,000 updates by this program's loss with nothing changed
(`own:0:12000`, run last) leave a wait of 7,379 in seed 106 and 3,934 in seed 111: rates 1.02 and 1.04, where plain training has 1.

```
B=target/release/capri-milli-mixed; R=runs/why/feedback-loop; C=runs/why/cohort
# KIND:SIZE:LENGTH[:SPRING], order 1001, at most 42,000 updates after U
$B why feedback-loop cut $C/s106 70000 $R/stage2/s106/held-0-12000/run.jsonl 1001 42000 save=end held:0:12000:0.1
$B why feedback-loop cut $C/s106 80000 $R/stage2/s106/later-held-0-4000/run.jsonl 1001 42000 save=end held:0:4000:0.1
$B cause refit $C/s106 70000 $R/refit/s106/later-table/model table $C/s106:80000
$B why feedback-loop cut $R/refit/s106/later-table/model 70000 $R/refit/s106/later-table/run.jsonl 1001 42000 own:0:0
$B why feedback-loop waves $R/stage2/s106/held-0-12000/end-held-0-12000:82000     # all 48 frequencies, no graphics card
$B why feedback-loop outcome $C/s106/train.log:70000 $R/stage2/*/*/run.jsonl      # the waits and the rates
```

Each run has its command, commit and log in its folder. In all 1,666,500 updates on the card, 90,000 of them refits.

## After the review: design and predictions, written before the runs

A reviewer ran the track again (`runs/why/feedback-loop/review/`, 390,750 updates). His main point stands: `held:0` takes the clock out of the network *and* out of what the loss sees, and G names only the second. He
split the two once. `lent:1`: the spring holds the network's own clock at 0, while the loss sees the clock of `U` added from outside. The waits were 21,317 (seed 106) and 18,677 (111), against 22,178 and 19,048 after `held:0`, where 10,500 and 8,000 would follow if the
relief in the loss were enough. The other half is `unseen:1`: the spring holds the network's clock at its size at `U`, while the loss sees the scores without any clock. That is G to the letter, "the clock's part taken out of the loss", and it was never run.

| | The loss sees a clock | The loss sees none |
| --- | --- | --- |
| **The network has one**, at its size at `U` | `held:1` (done, 6 seeds) | `unseen:1` (**new**) |
| **The network has none** | `lent:1` (2 seeds of the review, **3 new**) | `held:0` (done, 6 seeds) |

**Runs, in this order, 12,000 updates of each cut, spring 0.1, order 1001, ended at 10% of the hidden pairs, at most 300,000 updates in all.**

1. `unseen:1` in seeds 106, 107, 111, 112, 119, at most 36,000 updates each. Its wait starts with the clock at its size at `U`, as the uncut one does, so the rate is (uncut wait − wait) / 12,000. `held:1` has 0.41, 1.15, 0.72, 1.29 and 0.32 in these seeds, mean 0.78, and `held:0` −0.24 in the same unit.
2. `lent:1` in seeds 107, 112, 119. Its wait starts without a clock, as that after `held:0` does, so what the relief adds to the pace is (wait after `held:0` − wait) / 12,000.
3. The table after `unseen:1` moved into the model at `U` by `cause refit`, seeds 106 and 111, then the plain wait. Then, if the budget allows, `unseen:1` in seeds 106 and 111 on the batches of order 1002: the noise of a wait after a cut was not measured before.

**Rule for 1.** Mean rate at least 0.39, half of `held:1`: a clock in the network does without its relief in the loss, and with `lent:1` G's reason is refuted from both sides. At most 0.1: the table needs both, and the relief is a part of the cause. Between: not decided.

**Predictions.** 1: mean 0.45, and 60% that it is at least 0.39. 2: less than 0.25 in each of the three, mean over the five seeds 0.05. 3: the moved table is worth its rate times 12,000 to about 3,000 updates; the clock at the start within 10% of the control's. 4: waits within 1,500 of those of order 1001.

**A reading, announced here:** the track `table-ripening` finds that the clock's share of the scores 2,000 updates after a change tells the wait. I will look whether it does here, over all cuts of one seed.
