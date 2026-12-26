# Can the times be told from the weights before?

Track `foretelling` of [the study](../task.md). Program: `capri-milli-mixed why foretelling`,
`../../capri_milli_mixed/src/why/foretelling.rs` and `src/why/foretelling/`. The unit is the seed. Times are in thousands of updates.

## Answer

**The exit is written into the weights by 10,000 updates, some 8,000 before it comes, but nothing that we read off them tells it; only training on does.** Of the
variance of `ln` of the exit time over seeds, a checkpoint fixes none that we can measure at 0, 0.17 at 5,000, 0.61 at 7,500 and 0.86 to 0.91 at 10,000
updates; the rest is left to the batches. On 16 seeds kept out of every fit, at 10,000:

| Foreteller, on `s116` to `s131` | first character `C` | exit `E` |
| --- | --- | --- |
| the run repeated from the checkpoint on other batches | **0.79** [0.22, 0.93], chance −0.05 | **0.80** [0.68, 0.92], chance −0.23 |
| ridge on 17 readings of log and weights | 0.28 [−0.18, 0.59], chance 0.17 | −0.47 [−1.18, 0.05], chance 0.21 |
| ridge on the log alone | 0.30 [−0.27, 0.67], chance 0.18 | 0.03 [−0.02, 0.08], chance 0.05 |
| 1,000 updates imitated and the growing character carried on | 0.14 [−1.06, 0.50], chance 0.02 | −1.01 [−3.56, 0.42], chance −0.38 |

**The switch can be read, from 50,000 on.** There the law of the clock's share, a mechanism with nothing fitted to these seeds, explains 0.67
[0.25, 0.92] of the variance of `ln S` (chance 0.08) and puts 85% of the pairs of seeds in the right order. The ridge fitted to 17 readings
explains 0.60 [0.40, 0.76]: no more. At 30,000 neither tells anything. A
checkpoint at 50,000 fixes 0.98 [0.93, 0.99] of the variance among ten seeds that switch, and leaves a spread of 4% to the batches.

## Design

**Three times.** `E`, the exit: the first report, one every 250 updates, with 4% or more of the held-out triples right. `C`, the first
character: the first with a held-out loss below 4.2, or the exit if that is sooner. In 13 of the 32 seeds `C` comes 1,000 to 26,500 updates before `E`, and in all 13 the
leading character is that of order 2, number 48: `x` is known up to being a square or not, a loss of `ln (97 / 2) = 3.88` and 3% right. `S`, the switch: the first report with 50% of the
hidden pairs right. A seed that has not switched by 160,000, the end of the cohort, is given 160,000. `C` was added after ten fitting seeds.

**Seeds.** Fitting `s100` to `s115`, testing `s116` to `s131`; all rules and fits were committed before the testing seeds' weights were read. The recorded ten, of an
earlier build with weights every 50,000, are a second test of the switch. A seed counts at a reading time if its event is still to come.

**Score.** `R²` of `ln T` against the mean of the fitting seeds at risk; in brackets the middle 95% of 2,000 draws of the testing
seeds; *chance* is the 95th percentile with the foretold values dealt to the seeds at random. For `S`, cut off at 160,000 in many seeds, also the share of pairs of seeds
in the right order, 0.5 for no knowledge.

**Readings**, 17, fixed before any was made. *Log*: the losses on seen, held-out and hidden data, held-out less seen, and `ln E` for the switch. *Weights*:
the sizes of the table, of Up and of all; the mean SSMax gain; the largest share of the rows' power in one Dirichlet character and in one additive
wave; at `b` the share of the state that is a function of `x` and that function's largest character; of the scores their size, the shares that are functions of `(x, c)`
and of `x + c`, and `ln (clock / table)`, the *balance*. Fitted: the best single reading, and ridge on the log and on all, both chosen by leaving a fitting seed out.

**Mechanisms.** For `C` and `E`: 1,000 updates imitated on other batches; the Dirichlet character that grows in the table's rows is carried on at its rate to an excess share of
0.08, and with none growing the time told is 6,000 later (`growth.rs`). Beside it, how fast the 47 characters that are not their own mirror part. For `S`: `balance' = 0.63 · share` per
thousand updates, the number from seed 4 before this study; and an additive wave carried on in the same way (`switch.rs`).

**Left to the batches.** Runs from one checkpoint with another `--order`; *decided* is the share of the variance of `ln T` between the seeds and not between the repeats of
one (one-way analysis of variance). A wait without memory would give 0. A repeat starts with AdamW's moments at 0; repeats on the run's own batches show what that costs.

## What a checkpoint has decided

| From | Seeds | `C` | `E` |
| --- | --- | --- | --- |
| 0 | 10 | −0.14 [−0.61, 0.39] | 0.14 [−0.57, 0.67] |
| 5,000 | 10 | 0.25 [−0.56, 0.66] | 0.17 [−0.44, 0.65] |
| 7,500 | 10 | 0.58 [0.12, 0.74] | 0.61 [0.04, 0.85] |
| 10,000, fitting seeds, three repeats each | 10 | 0.87 [0.59, 0.96] | 0.86 [0.55, 0.95] |
| 10,000, testing seeds, one repeat each | 16 | 0.89 [0.67, 0.96] | 0.91 [0.82, 0.96] |
| 10,000, the run's own batches, moments lost | 10 | 0.98 [0.83, 0.99] | 0.93 [0.70, 0.99] |

At 10,000 one repeat lies 6 to 11% from the time of the checkpoint. The time is fixed and *which* character comes first is less so: in 37 of 60 pairs of runs from one
checkpoint at 10,000 it is the same one (testing seeds 11 of 16), from 7,500 and from 5,000 in 5 of 10, from 0 in 3 of 10. Character 48 leads in 14 of
the 32 seeds, so some of these agree by its favour alone.

From the last checkpoint before the exit, 250 to 2,500 updates ahead of it, one repeat of each of the 16 testing seeds: 10 come at the same report as
their run, 5 one report (250 updates) away and one three (750).

The switch, one repeat on other batches, run / repeat:

- From 50,000, 10 seeds that switched: `s100` 63.75 / 63.75, `s106` 91.75 / 101.5, `s107` 137.75 / 125.5, `s108` 76.25 / 80.5, `s118` 57.75 / 57.25,
  `s119` 69.75 / 69.75, `s126` 71.5 / 71.75, `s127` 89.25 / 98.25, `s130` 57.5 / 57.5, `s131` 78.5 / 78.5. Decided 0.98 [0.93, 0.99], one repeat 4% off.
- From 30,000, 4 seeds, chosen because they switched: `s100` 63.75 / 62.5, `s108` 76.25 / 79.25, `s111` 69 / 68, and `s106` 91.75 / not by 140. Decided 0.63 [−0.08, 0.97] with
  the last taken as 160: three are fixed already, and in one the batches still settle whether it switches in time. Too few for more than that.

## The exit told

`C` on the testing seeds, `R²`, chance in round brackets:

| Read at | at risk | best single of the log | ridge, log | best single of the weights | ridge, all | growth, 1,000 imitated |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 16 | – | – | −0.49 (0.17) | 0.02 (0.07) | – |
| 5,000 | 16 | −0.19 (0.14) | 0.00 (0.07) | −0.41 (0.16) | 0.04 (0.09) | – |
| 7,500 | 16 | 0.11 (0.18) | 0.01 (0.08) | −0.83 (−0.31) | 0.09 (0.15) | – |
| 10,000 | 16 | −0.14 (−0.02) | 0.30 (0.18) | 0.13 (0.14) | 0.28 (0.17) | 0.14 (0.02) |
| 12,500 | 14 | −0.21 (−0.26) | 0.30 (0.05) | −1.02 (0.03) | 0.29 (0.12) | 0.41 (0.22) |
| 15,000 | 10 | 0.08 (0.04) | 0.05 (0.06) | 0.34 (0.26) | 0.16 (0.33) | 0.85 (0.79), 5 seeds |

The growth rule counts the seeds whose `C` comes after the imitated updates, 15, 13 and 5. `E` is told by nothing at 10,000 or before: the best of 18 scores up to there is 0.22, chance 0.23.
Growth gives −1.01, 0.33 (chance −0.01) and −0.12 at the three times, the ridge on all −0.47, −0.02 and −0.45: where 48 leads, `E` waits for a second character.

- **The precursor** (a reading, fitting seeds): one Dirichlet character grows in the table's rows from the share at random, 0.02, to 0.08 to 0.10 at `C`. It
  stands out only some 2,500 to 5,000 updates ahead, so at 10,000 most seeds do not show it, although the time is fixed.
- **How fast all the characters part** did well on the seeds it was made from (0.35 and 0.46) and fails on the testing seeds: −0.40 for `C`, −1.12 for `E`.
- **The mean SSMax gain of block 0** was the best of some 90 further quantities on the 16 fitting seeds, correlation −0.68 at 10,000. On the testing seeds it is
  −0.12 and the line explains −0.70. The run with the gains changed by hand, designed for the case that it held, was withdrawn before it started, when the reading had failed on the first ten testing seeds: the updates went to the switch.
- **The loss on seen triples at 10,000**, named beforehand from ten seeds, has the rank correlation 0.57 with `C` on the fitting and 0.66 on the testing seeds,
  `R²` 0.49 [−0.41, 0.74]. On seeds 0 to 9 of the same recipe (logs of track `roads`) it is −0.09, `R²` −1.42. We do not count it as a foreteller.

## The switch told

On the testing seeds; 9 of the 14 at risk at 30,000 to 50,000 switch by 160,000.

| Read at | at risk | ridge, log | ridge, all | law of the share | wave carried on | pairs in order: law, wave, largest character (chance) |
| --- | --- | --- | --- | --- | --- | --- |
| just out | 15 | −0.37 (0.01) | 0.02 (0.04) | – | – | –, –, 0.69 |
| 30,000 | 14 | −0.54 (−0.07) | 0.11 (0.10) | −0.22 (−0.09) | −0.26 (−0.24) | 0.62, 0.67, 0.69 (0.67) |
| 40,000 | 14 | −0.20 (0.09) | 0.55 (0.27) | 0.19 (0.01) | 0.01 (−0.06) | 0.72, 0.68, 0.70 (0.67) |
| 50,000 | 14 | −0.09 (0.08) | 0.60 (0.09) | **0.67** (0.08) | 0.50 (−0.01) | **0.85**, 0.85, 0.75 (0.69) |
| 70,000 | 10 | 0.22 (0.35) | 0.59 (0.15) | 0.57 (0.27) | 0.29 (0.10) | 0.79, 0.74, 0.63 (0.74) |
| 100,000 | 7 | 0.10 (0.11) | 0.73 (0.72) | 0.79 (0.45) | 0.99 (0.55) | 0.91, 1.00, 0.82 (0.91) |

- Against the testing seeds' own mean the law explains 0.61 at 50,000. Its wait is off by a factor of 1.79 in the middle of the 9 that switched. On the recorded ten at 50,000 (5 at risk) it explains 0.79 (chance 0.65), orders 0.90 of the
  pairs, and is off by 1.28; the ridge explains 0.72 (0.67).
- The balance alone, fitted, does as well as either: 0.60 [0.41, 0.77], rank correlation 0.86. It was looked at by itself after the results were seen. It is
  the starting point of the law, so what the fit and the law read is the same thing: how far the clock has got against the table.
- The log tells nothing at any time. "The later out, the sooner the switch" ordered 0.80 of the pairs of the fitting seeds and 0.79 of the recorded ten, and 0.44 on the testing seeds.
- The rule of the crowded rows, no switch if one character holds 0.17 of the rows' power at 50,000, was right on 11 of 11 seeds it was made from, then on
  3 of 4, 10 of 14 and 3 of 5 new ones. Saying "it switches" every time gives 9 of the 14.

## Predictions, all committed before their tests

| Prediction | Outcome |
| --- | --- |
| No reading of the first weights tells `E` above 0.1; they fix less than 40% | **held**: −0.03 at most (`C` 0.02); 0.14 [−0.57, 0.67] |
| `E` at 10,000: fitted readings at most 0.3 | **held**: 0.03 at most (`C` 0.30) |
| `E` at 10,000: the checkpoint fixes about half | **failed**: 0.86 and 0.91 |
| A repeat from the last checkpoint before the exit comes within 750 updates of the run in 3 of 4 seeds | **held**: 16 of 16 |
| `S` just out: the log alone reaches 0.4 | **failed**: −0.37 |
| `S` at 50,000: the law is off by less than a factor of 2 and beats the fitted readings | first half **held**, 1.79; second **undecided**, 0.67 against 0.60 |
| `S` from 50,000: the checkpoint fixes 90% or more | **held**: 0.98 [0.93, 0.99], among seeds that switch |
| `C` at 10,000: a repeat explains 0.6 or more | **held**: 0.79 |
| `C` at 10,000: the loss on seen triples has a rank correlation of 0.5 | **held** on the testing seeds, 0.66; not on ten others, −0.09 |
| `C` at 10,000: the ridge on all explains 0.3 | **failed**, just: 0.28 |
| `C`: the growing character explains 0.3 at 10,000 and more later | first half **failed**, 0.14; later 0.41 and 0.85 |
| `C` at 5,000: nothing above 0.1 | **held**: 0.04 at most |
| `C`: the parting of the characters explains 0.3 | **failed**: −0.40 |
| Crowded rows right on 80% of the new cohort seeds and 7 of the recorded ten | **failed**: 13 of 18, and 3 of the 5 still at risk |
| `S` at 70,000: the carried wave orders 80% of the pairs, more than the law | **failed**: 0.74, the law 0.79 |
| `S` at 50,000: the law and the largest character each order 80% | the law **held**, 0.85; the character **failed**, 0.75 |
| `C` at 10,000: the gain of block 0, correlation −0.4 and 0.25 explained | **failed**: −0.12 and −0.70 |
| The gains of block 0 times 1.4 or 0.71 at 10,000 move `C` to 0.85 or 1.2 of its time | **not run**, see above |

## Limits

- The testing seeds are 16 and the intervals are wide. That a repeat tells more than any reading at 10,000 is safe for `E`; for `C` the intervals overlap.
- "Decided" says that something in the checkpoint fixes the time, not what. We did not find it in the 17 readings nor in some 90 quantities more; that is no proof that it cannot be read.
- `s116` to `s125` were scored once before the last six had come; no rule was changed after that. The logs of the exits of `s116` to `s124` had been seen when the gain of block 0 was chosen, on the fitting seeds alone. The loss on seen triples was chosen as the best of 45.
- All repeats start with the moments at 0. On the run's own batches that costs 4% (`C`) and 7% (`E`) of the time.
- Repeats of the switch were made only from seeds that switched before 160,000, so "decided" there is among those, and says nothing of whether a seed switches.
- The recorded ten switched in 9 of 10 seeds, the cohort in 19 of 32: the two are not one population, and `g` is from the first.
- Nothing here is a cause except what the batches change: repeats differ from their run in the order of the batches and the lost moments, and in nothing else.

## Checks and commands

A repeat of `s102` from 0 on its own order gives the run back bit for bit, 67 of 67 reports. The forward pass agrees with the reference; the clock's share of recorded seed 0 is that
of `analyze` at three updates to 0.0001. Tests on made-up data with known answers: `cargo test --release foretelling`, 15. Card: 1,480,250 updates, `--trainer fused`.

```sh
B=target/release/capri-milli-mixed; R=runs/why/cohort; F=runs/why/foretelling
$B why foretelling read $F/readings $R/s116 0 1000 2500 5000 7500 10000 12500   # ... each seed, each saved update; `flows` likewise
$B why foretelling times $R/s1*
$B why foretelling fit $F/readings $R character 100-115 116-131                 # or exit, switch
$B why foretelling single $F/readings $R character 10000 lossSeen 100-115 116-131
$B why foretelling repeat $F/repeats/testing-from-10000.jsonl exit 45000 1 -- $R/s116:10000    # on the card
$B why foretelling decided $R exit $F/repeats/testing-from-10000.jsonl
$B why foretelling winners $F/readings $R $F/repeats/exit-from-10000.jsonl
$B why foretelling imitate $R character $F/repeats/testing-from-10000.jsonl 1000 0.006 0.08 6000 16251   # exit: 19822
$B why foretelling part $R character 1000 $F/repeats/exit-from-10000.jsonl $F/repeats/testing-from-10000.jsonl
$B why foretelling switch $F/readings $R 116-131 30000 40000 50000 70000 100000
# The recorded ten: `both` holds links to the readings and the runs of `s100` to `s115` and of `s0` to `s9`, which are in runs/hidden-pairs/l4-w128-f128-b2048-lr1e-2-wd1e-2-hide500.
$B why foretelling switch $F/both/readings $F/both/runs 0-9 50000 100000
```

## Amendment after the review, written before the runs and readings that it names

**Known when this was written:** all of the above, the review's own numbers, and the readings of the cohort's rows at 7,500 to 15,000. Not looked at: the rows of the repeats at
10,000 and 12,500 against the repeats' own `C`, and every run below.

**R1, the leading character of the rows as a foreteller, on runs that it was not tried on.** The review found, after the results, that `ln` of the largest *excess* of a character of
the rows, its share less the share at random (1/96 for 48, 2/96 for the others), tells `C` at 12,500 on `s116` to `s131`. Here the line is fitted to the runs `s100` to
`s115` and asked of the repeats from 0 and from 5,000, whose times have next to nothing to do with those of their runs. *Foretold:* at 12,500, on the 16 repeats of `s116` to `s131` from 5,000 and
on the 10 of `s100` to `s109`, `R²` 0.3 or more and ranks 0.6 or more in each; at 10,000 ranks below 0.45 in each.

**R2, a cause: is the time in the leading character?** From the weights at 12,500, on the run's own batches, until `C`, with the part of the table's rows in their leading character *larger* (1.5 times), *smaller* (1/1.5) and with *noise*
as large as the first change in its place; rows keep their sizes. Seeds: those with a leading excess of 0.006 or more at 12,500 and a `C` of 14,500 to 18,500: `s102`, `s105`,
`s106`, `s109`, `s116`, `s117`, `s120`, `s124`, `s128`, `s129`, `s130`, `s131`. If all that grows were in the rows, smaller would come `4 ln 1.5 / λ` after larger, `λ` the rate at which the excess
grows in the arm with noise: some 1,600 to 2,700 updates. *Foretold:* smaller less larger 1,000 or more in the mean, the interval above 0, and at least half of what the rate says; the arm with
noise lies between the two and within 400 of the run in the mean. If the interval holds 0, the character in the rows is a sign of the time and not what sets it.

**R3, a cause: is the time already in the winner at 10,000, where no reading shows it?** From the weights at 10,000, on the run's own batches, until `C`, with the part of the rows in the *winner* (the leading character of the run at its first
saved update from `C` on, so chosen by hindsight) taken out, and as a control of the same size with the character taken out whose share is nearest to the winner's. Seeds: `s116`, `s117`, `s120`, `s123`, `s124`, `s125`, `s128` to `s131`,
the testing seeds with a `C` of 14,500 to 17,000, then `s102` and `s109` if the updates suffice. *Foretold:* without the winner `C` comes 1,000 or more later than without the other in the mean, the interval above 0, and another character leads in at least 4 of 10;
without the other the winner still leads in at least 7 of 10. If the two do not differ, the rows' own part in the winner is not what holds the time at 10,000.

At most 300,000 updates in all, R2 first. Scores: means over the seeds, the middle 95% of 2,000 draws of the seeds.
