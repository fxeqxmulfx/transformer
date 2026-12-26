# How much of the table must be seen?

Track `data-size` of [`task.md`](../task.md). Program: `capri-milli-mixed why data-size`,
[`data_size.rs`](../../capri_milli_mixed/src/why/data_size.rs). 2026-12-26, corrected after a review, see *What the review changed*. 42 runs and 1,552,000 updates, 24 runs and 298,500 after the review;
the review's own runs, 399,000, are counted in where named.

## Answer

No number of triples, of pairs or of triples a pair is a threshold by itself: **which** part of the table is seen decides, and it decides between two roads, not only between learning and rote.

- **At the same three numbers, two outcomes.** 100,600 triples of 2,207 pairs `(x, c)`, 46 a pair: as 24 whole columns (values of `c`) they lead to a clock by 3,250 updates, 3 seeds of 3; as 24 random values of `x` for each `c` they are learned by rote
  to 15,000, 3 of 3. With the earlier runs 8 seeds of 8 against 0 of 5, one of these followed to 100,000.
- **Scattered at random, 25% of the triples is too few and 50% enough**, with 500 pairs hidden: rote only on 5, 12.5 and 25% (1, 1 and 3 seeds, stopped at 45,000 to 80,000), one start of two on 37.5%, 32 of 32 on 50%.
- **Few columns do not teach the division.** They send the network down the rarer of the two roads of the track `roads`: a table of the pairs `(a, b)` and a clock for `c`. With 466 of the 9,312 pairs `(a, b)` left out, their triples are 0.6 to 1.4% right on 12 and
  24 columns, chance 1.0%, where held-out triples of the other `(a, b)` are 95 to 98% right (5 runs).
- **The fewer values, the surer that road.** On 12 or 24 values of `c`, or 24 of `x`, the clock comes at once in 14 runs of 14, on 48 or 72 in 6 of 9, on the usual data in 2 of 32. On 6 and 3 values none came within 15,000 updates, or 40,000 in one run.
- **The other values need not be absent, only very rare.** With 0.3% of the windows for them the clock comes at once, 3 of 3. With 3 or 9% there is only rote by 10,000, 0 of 6, with 23% the usual table, 0 of 3.
- **A start on 24 columns exchanges one table for the other.** After it 250 updates on the usual data bring 72 to 94% of the hidden pairs `(x, c)`, 7 seeds of 7, where the usual start has less than 10% of them at 40,000 in 29 runs of 32. But the left-out `(a, b)` are still 1.5 and 3.2% right at 40,000.
- **With no pair hidden the plain recipe does not start** within 45,000 updates, 4 seeds, one of them not within 80,000.

Why few columns bring the clock is open. Both of my explanations are refuted: that what one input tells must be the same function for all values, and that the other values must be absent.

## What the review changed

Each objection was checked on the logs and the weights with my own program first. The review's counts came out, and so did its readings, by another program: the clock with its spike to 0.005 in all models read by both.

| Claim before | Now |
| --- | --- |
| Whole columns teach the division and an additive clock | **Wrong.** They teach a table of `(a, b)`, and a phase for each `c` that occurs: values of `c` never seen are 1% right with 12 and 24 of them |
| Few values lead to the clock at once, 11 runs of 11, no table stage | Narrowed: 14 of 14 up to 24 values, 6 of 9 on 48 and 72. My 11 stood on three seeds. "No table" was wrong as well, it is a table of `(a, b)` |
| The clock comes of the absence of values, not of their being rare | **Wrong.** It had rested on one weighting. 0.3% of the windows for the others do no harm, 3% do |
| What tells must be one function for all values (a guess) | **Refuted** for functions in general: the diagonals and the sums below go by rote, 0 of 6 |
| A start on 24 values spares the table stage | The effect holds, 7 of 7, and is not due to the pause or the new moments: a scatter of as many triples first gives 0 of 2 by 40,000 (review). What it spares is the table of `(x, c)` |
| A quarter of the triples or fewer is learned by rote and nothing else | Narrowed to the updates run; the schedule has 441,047 |
| No hidden pairs: never starts, five runs | Four seeds, to 45,000 or 80,000: my run repeats one of the track `warmup` |
| More hidden pairs: no clock comes | **Withdrawn** for the clock: with 3 of 32 controls past 10% of the hidden pairs by 40,000, four runs without one have a chance of 0.67. That the table comes as usual stands |
| Rote against division is a race | **Withdrawn.** On 6 and 12 values rote is first, half of the seen triples at 2 to 22% of the held-out ones, and the rest comes all the same |
| With 48 values and more the set does not choose the waves | **Wrong**: the largest wave is among the set's first three in 4 of 7 runs (chance 0.0005) |

Also mended: `waves` ranked against the values of `c` where those of `x` were the few; the clock's shape counted what a function of `q − x` alone has, and on unevenly drawn data it was read over values of `c` that are hardly asked.

Not accepted, or not in full:

1. *That nothing says whether the plain recipe divides by rule.* The track `roads` has it: from the exit on, left-out divisions are as often right as the others on the common road (28, 19, 12% beside 28, 20, 13%), and 98.2% are after a switch. On its rarer road they are 1 to 2% right, as here.
2. *One shifted pattern of `q − x` against a random one, at one size of the hint.* `q − x` is `c`, so one pattern of it is a set of whole columns, and there is no other such set to compare. Other lines were run instead: `diagonals` and `sums`.
3. *The largest wave is among the set's first three on 24 values in every run*: in 9 of 10 with my run and the two with divisions left out; in `c24-divisions/s102` it has rank 14.

## The simple count

An answer is one of 97, `log2 97 = 6.60` bits. For `N` triples in `M` pairs `(x, c)`, `n = N / M` of the 96 of a pair each:

| Way | What it stores | Bits at the plain recipe, `N` = 451,632, `M` = 8,909 |
| --- | --- | ---: |
| by rote | each triple: `6.60 N` | 2,981,000 |
| two tables | `x` of 9,312 pairs `(a, b)`, `q` of `M` pairs `(x, c)`: `6.60 (9,312 + M)` | 120,000 |
| a table of divisions, a clock | `6.60 · 9,312` | 61,000 |
| division by rule, table of pairs | `6.60 M` | 59,000 |
| both by rule | nothing that grows with the data | — |

The recorded runs without decay that never generalize (loss 3.2 on their triples, `ln 97 = 4.57` for a guess) hold `(4.57 − 3.2) / ln 2 · 451,632 = 890,000` bits by
rote, 2.2 a weight. That is 135,000 triples, 15% of the table. So the count foretells rote below 15%, a rule or a table above, and no limit of
storage for either table, which never needs a tenth of what the weights hold.

**The count does not give the threshold.** At 25% the network holds a quarter of its triples by rote, 443,000 to 485,000 bits at the last reports, and does nothing else. On 12 and 24 values of `c` all triples would fit (350,000 and 699,000 bits), and it finds the two smaller parts all the same.
Nor does it tell the roads apart: a table of divisions and one of pairs `(x, c)` cost the same on the plain recipe, and on few columns the second is by far the cheaper, 1,103 or 2,207 entries, and is not taken.

## Design

Every run is the plain recipe (4 blocks, width 128, rate and decay 0.01, 2,048 windows an update, warmup 4,410 updates of a schedule of 441,047) with
other data. **The number of updates is fixed, not of epochs**: all runs are at the peak rate from 4,410 on. A seed draws the first weights, the order of
the triples and of the pairs, and the batches, as in the cohort `s100` to `s131`, the control. The triples of a smaller share are among those of a
larger one, and so are the hidden pairs. Seed 100 went through ten cells first. Everything after was chosen after seeing earlier runs, and its predictions
were committed before its own.

Every 250 updates a run scores up to 16,384 triples of each set: the seen ones, the others of the same pairs (*held-out*), those of the hidden pairs, those of
absent values, those of left-out `(a, b)`. From 4,096 triples it reads two shares of the scores: the clock's shape over the 96 wrong candidates, which a table does not have, and its spike at the
answer. Times are of the first report above a share. **The standstill is over** when the held-out share is four times that of a guess by `c` alone, `97 / M`, plus
the 1% of `a = 0`: 5.4% on the plain recipe, 17.5% with 7,057 hidden pairs. My first rule, 4% for all, is a guess's score there; I changed it before the first run was in.

**The clock comes at once** if its shape is half of the scores within 1,750 updates of the start. The mark is for that alone: late switches answer 99% of the hidden pairs long before it (`cohort/s100` from 66,750 on, with a share of 0.43 at 70,000 and one half at 120,000). With few values of `c`, what `x` alone tells, `q − x ∈ S`, counts as
a part of the clock. What the clock adds to all functions of one input (`parts`) is 0.39 to 0.44 of the scores on 12 values, 0.56 to 0.69 on 24 of `c`, 0.51 to 0.57 on 24 of `x`, 0.67 to 0.91 on 48 to 88, and 0.01 where the runs on 48 and 72 go the usual road.

## After the review: design and predictions

*Committed before the runs in `856d4aefd`, `24229e5f3` and `e2b155234`; here the text of parts 1 and 4 is shortened and the outcomes are added, the predictions are as they were.* What set it off: a reviewer hid 466 of the 9,312 pairs `(a, b)` on 12 and 24 values of `c`, and their triples are 1% right. So few values of `c` send
the network down the rarer of the two roads that the track `roads` found: a table of the pairs `(a, b)` and a rule for `c`. By that track's mark, the loss on the hidden pairs at the exit
(below 6 by a rule, above by rote; read off the logs before the design), the runs on 24 to 88 values of `c` part like the cohort's: 3.8 to 5.7 where the clock comes at once (one more, with divisions left out, 6.03), 9.2 to 10.0 where it does not. (On 12 values of `c` and 24 of `x` the mark fails: 9.5 to 11.7 and 6.7 to 8.5 with the clock at once.)

**1. Is it the few values, or that what a few inputs tell is one function?** That only 24 values `S` of `c` occur is the same as `q − x ∈ S`: one function of `q − x` for all `x`. The scatter
`h7057-t12` tells as much, `ln (97 / 24) = 1.4` nats, by another function for every `c`. Between them are sets of pairs with all 97 values of `c` and of `x`, each `c` with 24 of `x`:

| Cell | The pairs `(x, c)` that occur | What tells 1.4 nats of `q` | Seen, held-out, left-out `(a, b)` at the end | Clock |
| --- | --- | --- | --- | --- |
| `columns`, the control | `c ∈ S` | `x`, by one function of `q − x` | 97–99, 95–98, 0.8–1.4 | 2.75, 2.75, 3.25 |
| `diagonals`, `--tilt 96` | `c − x ∈ S` | `x`, by one of `q − 2x`, and `c`, by one of `q − 2c` | 79–80, 3.4–3.9, 2.1 | never, 3 seeds |
| `sums`, `--tilt 1` | `x + c ∈ S` | nothing need be read: `q ∈ S` | 79–85, 3.7–5.3, 2.5–3.9 | never, 3 |
| `scatter`, `--scatter 24` | 24 random values of `x` for each `c` | `c`, by a set of its own for each, and `x` so | 78–79, 3.3–3.4, 1.8–2.2 | never, 3 |

All have 24 · 97 pairs less 121 hidden ones and 105,936 triples, less those of 466 pairs `(a, b)` left out whole (100,583 to 100,680 stay), seeds 101 to 103, 15,000 updates. The control is the reviewer's two runs to 10,000 and one of mine. Where `q` is one of 24 for a given `c`, a guess has 4 to 5%.

- P1. `diagonals`: the clock at once in at least 2 of 3. (If it is one function that counts. If it is the few values, 0.) **Failed: 0 of 3.** Functions of `q − 2c` have 0.41 of the scores there and those of `q − 2x` 0.015 to 0.018: the network takes what `c` tells and never finds that `x` tells as much.
- P2. `scatter`: 0 of 3, less than 10% of the held-out triples at 15,000. Held.
- P3. `sums`: 0 of 3 start by 15,000, as once `q ∈ S` is known neither `x` nor `c` alone tells more. Held.
- P4. In every run with the clock at 10,000 or later, at most 3% of the triples of the left-out `(a, b)` are right (chance 1%). Held for `columns`; at 40,000 one of the two runs of P6 has 3.2%.

**2. Do the values choose the waves?** As a cause: 24 values of `c` that are 5, 11 or 23 apart (seeds 101, 102, 103), 5,000 updates. The strongest waves of such a set are 39, 44 and 38, each with 53% of its power.

- P5. The clock's largest wave is that one in 3 of 3 (chance 1 in 48 each). **Failed as worded**: the largest is the set's second, 19, 9 and 21, with 82 to 90% of the clock, and the first is the next, with 10 to 18%. So the two waves of each clock are the set's two strongest, in 3 of 3 (chance 1 in 1,128 each;
  a count made after seeing them). With random sets the two largest of the same seeds are 26 and 40, 37 and 43, 41 and 8. *Why the second (a guess):* `q − x ∈ S` alone gives 81% of the first wave's part of the clock and 41% of the second's, so the second has more to add.

**3. What do the 250 updates after a start on 24 values bring?** From the reviewer's models with 466 pairs `(a, b)` left out (seeds 101 and 102 at 10,000), the usual data less the same 466, to 40,000.

- P6. At least 80% of the hidden pairs `(x, c)` and at most 3% of the left-out `(a, b)` at 40,000, both seeds. **Half**: 98.3 and 96.8% of the hidden pairs, 1.5 and 3.2% of the left-out divisions, their loss 26 and 24. In seed 102 they creep up, 1.4% at 10,250, 2.6% at 20,000, 3.2% at 40,000; in seed 101 they do not.

**4. Must the other values be absent, or only rare?** Tenfold drawing of 24 values gave no clock, one weighting. Its share had been read over all values of `c`, where a clock on 24 of them hardly shows; read on the 24 alone (`of_often`) it is 0.2 to 3.4% as well.
Now 24 values drawn more often still, nothing of the table absent but 466 pairs `(a, b)`, seeds 101 to 103:

| Drawn | Windows of the other 73 values | What `x` alone tells | Updates | What came, 3 seeds each |
| --- | ---: | ---: | ---: | --- |
| 10 times (before the review) | 23% | 0.59 nats | 30,000 | start at 5,500 to 7,000, the usual table |
| 30 times | 9% | 0.99 | 10,000 | rote: of the frequent values 40 to 47% of the seen triples, 1.6 to 2.5% of the held-out |
| 100 times | 3% | 1.23 | 10,000 | rote: 42 to 50% and 1.7 to 2.5% |
| 1,000 times | 0.3% | 1.37 | 5,000 | the clock at 3,000, 3,250, 3,000; 79 to 90% of the held-out, 0.6 to 1.3% of the left-out `(a, b)` |
| alone (`columns`) | 0 | 1.40 | 10,000 | the clock at 2,750, 2,750, 3,250 |

- P7. A hundredfold: the clock at once, on the 24 values, in 3 of 3; thirtyfold in at least 2 of 3. (If absence is what counts: 0 of 6.) **Failed: 0 of 6.**
- P8, after that. As the factor grows these data become the 24 values alone, so either the turn comes above a hundredfold or the program is wrong. A thousandfold: the start by 3,500 and the clock at once on the 24 values, 3 of 3. Held for the clock; the start was logged on all values of `c`, where it means little.

So the size of what `x` tells does not set the road: 1.23 nats with 3% of other values give rote, 0.70 on 48 values the clock in 4 of 6. Why 61 windows of 2,048 undo it and 6 do not is open.

## Predictions of the first study and what came

As committed before the runs: `49a4a66e2` (1–5), `f231e5b79` (6–11), `b6823d00b` (12, 13), `26fda65c6` (14), `8583c52f3` (15–17), `02e335220` (18, 19). The outcomes are of these runs, without the review's.

| | Prediction | Outcome |
| --- | --- | --- |
| 1 | 5%: 90% of the seen by 40,000, never 10% of the held-out; 12.5%: rote too | held, one seed each |
| | 25%: 10% of the held-out by 60,000 | **failed**: rote |
| | 90%: the control's times within a factor of 1.5 | held for the start (26,750; control 26,500) and the table (67,500; 45,500); no switch by 80,000 (62,250) |
| 2 | rote goes by triples, not by triples a pair: 12.5% in a quarter of the pairs is rote too | held, but `c24` with the same numbers is not |
| 3 | at a quarter of the pairs the hidden ones never come; at half of them they do, later | first part held, second **failed** |
| 4 | 24 values of `c`: no switch | **failed**: the clock at once |
| 5 | no hidden pairs: starts within a factor of 1.5 of the control | **failed**: not by 80,000 |
| 6 | 24 values again: starts before 5,000, the clock half of the scores at 10,000 | held, both |
| 7 | 48 values start before 5,000, 72 before 10,000, 88 before 20,000 | **failed** for 48 and 72; one of two for 88 |
| | from 12 values on: a clock of half of the scores, half of the hidden pairs | **failed**: clock 9 of 10, pairs 7 of 10; with the review's seeds 48 and 72 values have the clock in 6 of 9 |
| 8 | 3 values: less than half of the hidden pairs | held |
| 9 | 24 values of `x`: later than 5,000 | **failed**: 3,500 and 4,000 |
| 10 | no hidden pairs: never within 50,000 | held on four seeds of track `warmup`, to 45,000; my own runs of it dropped as doubles |
| 11 | 24 values, then all: 90% of the hidden pairs within 10,000 | held: after 3,250 and 250 |
| 12 | 24 values drawn ten times as often, nothing left out: starts before 10,000 | held, three seeds |
| | and has the clock within 2,000 more, half of the hidden pairs | **failed**, three seeds |
| 13 | 94 values: the cohort's road, no clock at 40,000 | held, both |
| 14 | the clock's four largest waves rank below 16 on average among those of the set of values of `c` (chance 24.5) | held in 5 of 6, on 72 and 88 values by waves that hold almost nothing |
| 15, 16 | 12.5% in a quarter of the pairs, and 25%, again: rote | held, both seeds each |
| 17 | 37.5%: both start | **failed**: one of two |
| 18, 19 | 2,000 and 4,704 hidden pairs at half of the triples: all start, none has a clock at 40,000 | held, all four; for the clock that says nothing |

## Numbers

Thousands of updates; – is never. *Clock* is the first report with half of the scores in its shape. *End* gives the shares at the last update. Of the seeds in the order given; those in italics are the review's.

| Cell | `N` | `M` | `n` | Seeds | Limit | Start | 90% of held-out | Clock | End: seen, held-out, hidden pairs in % |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- | --- | --- |
| **share** `t5` | 45,163 | 8,858 | 5 | 100 | 50 | – | – | – | 97, 1.9, 0.9 |
| `t12` | 112,908 | 8,909 | 13 | 100 | 50 | – | – | – | 66, 1.7, 1.1 |
| `t25` | 225,816 | 8,909 | 25 | 100–102 | 80, 45, 45 | –, –, – | – | – | 23–26, 1.8–1.9, 0.9–1.2 |
| `t37` | 338,724 | 8,909 | 38 | 101, 102 | 40 | 12.25, – | – | – | 76, 71, 1.2; 12, 1.7, 0.8 |
| cohort | 451,632 | 8,909 | 51 | 100–131 | 160 | 11.5–37.5, median 18 | 20.5–124 | 2 of 32 at the start | 10% of the hidden pairs in 13 of 32 by 80, in 20 by 160 |
| `t90` | 812,937 | 8,909 | 91 | 100 | 80 | 26.75 | 67.5 | – | 88, 88, 1.2 |
| **hidden** 0 | 451,632 | 9,409 | 48 | 100 | 80 | – | – | – | 2.1, 2.0, none |
| 2,000 | 451,632 | 7,409 | 61 | 101, 102 | 40 | 13.75, 19.25 | –, 33.75 | – | 80, 79, 1.2; 96, 95, 0.8 |
| 4,704 | 451,584 | 4,705 | 96 | 101, 102 | 40 | 14, 16.5 | seen: 17.75, 23.75 | – | 98, –, 1.0; 99, –, 1.1 |
| 4,704 | 225,816 | 4,705 | 48 | 100 | 80 | – | – | – | 29, 2.3, 0.7 |
| 7,057 | 225,792 | 2,352 | 96 | 100 | 80 | 12.25 | seen: 26 | – | 98, –, 1.1 |
| 7,057 | 112,896 | 2,352 | 48 | 100–102, *104* | 50, 20, 20, 100 | –, –, –, – | – | – | 72–79, 3.0–3.7, 0.3–0.4 |
| **values of `c`** 3 | 13,248 | 276 | 48 | 101, 102 | 15 | 12.75, – (at the edge) | – | – | 99–100, 5–6, 0–0.2 |
| 6 | 26,496 | 552 | 48 | 101, 102, *104* | 15, 15, 40 | 3, 4, 3.25 | –, –, 35.25 | – | 100, 66–99, 0.1–0.2 |
| 12 | 52,944 | 1,103 | 48 | 101, 102, *104* | 15, 15, 10 | 2.75, 4.25, 3.5 | 5, 7.25, 5.75 | 3.5, 6, 4 | 99, 97, 68; 52; 53 |
| 24 | 105,936 | 2,207 | 48 | 100–102 | 80, 10, 10 | 2.5, 2.5, 3.25 | 5.75, 9.5, 4.75 | 2.75, 2.75, 3.5 | 95–99, 90–99, 90; 42; 90 |
| | | | | *104–107* | 10 | 2.75, 2.75, 2.75, 2.5 | 5.75, 7, 7.25, 8.75 | 2.75, 2.75, 3, 2.5 | 94–98, 90–97, 80; 59; 66; 45 |
| 48 | 211,872 | 4,414 | 48 | 101, 102 | 15 | 7.25, 6 | 12.5, – | 7.25, 6.25 | 82–96, 77–94, 77; 23 |
| | | | | *104–107* | 15, 10, 10, 10 | 7.5, 6.5, 6.25, 7 | 13.25, –, –, – | –, –, 6.5, 7 | 32–96, 20–94, 0.8; 1.3; 7.1; 0.7 |
| 72 | 317,808 | 6,621 | 48 | 101, 102, *104* | 25 | 18.75, 19.5, 11.25 | 20.75, 21.75, – | 18.75, 19.5, – | 39–96, 31–95, 87; 74; 0.9 |
| 88 | 388,416 | 8,092 | 48 | 101, 102 | 40 | –, 17.25 | –, 25.75 | –, 17.25 | 9, 1.7, 1.4; 93, 92, 86 |
| 94 | 414,912 | 8,644 | 48 | 101, 102 | 40 | 16, 13.75 | – | – | 31–78, 25–77, 0.7–1.2 |
| **values of `x`** 24 | 105,936 | 2,207 | 48 | 101, 102, *104* | 25, 25, 10 | 3.5, 4, 3.75 | 4.5, 4.5, 4 | 3.5, 4, 4 | 100, 99–100, 88; 97; 92 |
| 24 of `c` tenfold | 451,632 | 8,909 | 51 | 101–103 | 30 | 6, 5.5, 7 | 20, 28.25, – | – | 61–94, 54–94, 1.0–1.5 |
| 24 of `c`, then all | 451,632 | 8,909 | 51 | 101, 102 | 40 | | 11.5, 10.25 | 20 or before | 98–99, 98–99, 95; 99 |
| | | | | *100, 104–107* | 15 | | 10.25–10.75 | | 93–99, 92–98, 86–97 |

In the last two rows the whole data come at update 10,000. In every cell with fewer values 5.2% of the pairs that are left are hidden.

## What this changes, and how sure it is

**Causes**, as only the data differ. Which triples are seen decides between rote and the two roads at the same `N`, `M` and `n` (3 seeds a side at equal numbers, 8 against 5 with the earlier ones). Leaving columns out makes the rarer road the usual one: 24 or fewer 14 of 14, 48 and 72 6 of 9, against 2 of 32 (p = 0.0004 for 6 of 9). So does drawing them a thousandth as often.
A start on 24 columns sets the road of the whole task. The set of values chooses the clock's waves.

**The hypotheses.** *E* (with fewer values the table is cheaper and the switch does not come): right on 6 and 3 values. On 12 to 72 the clock comes sooner, not never, but not because it is cheaper than the table that it replaces: it comes with another table, of the divisions, in place of the usual rule. *D*
(the first weights decide the road): the data can decide it too, against the same first weights. *A* is touched in one point: where nothing about `q` can be had from fewer than three inputs, the plain recipe does not start, at this decay; `warmup` shows it by experiment. How much can be had does not set the time: 4,704 pairs hidden at random make `c` worth 0.7 nats and start at 14,000 and 16,500, no sooner than the cohort.

**Readings.** The clock's largest wave is among the first three of the set of values in 9 of 10 runs on 24 values of `c` and in 4 of 7 on 48 to 88 (ranks at the last model 36, 3, 2, 3; 36, 3; 5), on 24 of `x` it has rank 5, 1 and 1. A clock on few values is a phase looked up for each: `c` never seen is 1% right with 12 or 24
values, 3 to 8% with 48, 12 to 16% with 72, 39% with 88. With the others at 0.3% of the windows, some 12 to 20% of the hidden pairs at those rare values are right at 5,000 already, so there the clock begins to reach beyond what it is mostly asked.

## Limits

- Runs of several cells share seeds 101 to 103, so they are not that many independent draws. One to three seeds a cell but for 24 and 48 values and the scatter; the edges, at 37.5% of the triples, near 88 to 94 values and between 0.3 and 3% of rare windows, rest on two or three each.
- Limits of 5,000 to 100,000 updates of a schedule of 441,047. `t25`, the scatters and the uneven drawings in rote might leave it later; at 25% the loss on the seen triples still falls at 80,000.
- Few whole columns are also what gives `q − x` alone a meaning, one cannot be had without the other. `diagonals` differ from them in three ways at once: the line, the number of values of `c`, and that `c` tells too.
- At fixed `n` the number of values cannot vary alone: fewer of them also means fewer triples and pairs.
- `c24-then-all` was followed to 40,000 only. Whether the table of divisions ever becomes a rule was not seen; `roads` followed its own to 62,500 and saw none.

## Checks and commands

`cargo test --release why::data_size`: the sets of the plain choice are those of `Divide::hiding`, triple for triple; lines, progressions, scatters and left-out divisions have the pairs they should; the shares, the waves and what the clock adds come out of made-up scores as put in, a bare hint as 1 and 0.
Without options `train` is the recipe: seed 100 has the weights of `cohort/s100` at update 2,000, byte for byte, and its eight reports, before the correction and after it. `go-on` repeats `recipe --from` and `--divisions 466` the review's run, digit for digit. On `cohort/s100` at 40,000, 60,000, 70,000 and 100,000 the clock's shape and spike together are
0.087, 0.187, 0.590 and 0.660 from 2,048 triples and 0.087, 0.184, 0.590 and 0.659 by `spectral` on the whole table (this page called the sums the clock's share before); the spikes agree to 0.001.

```sh
cd experiments/capri_milli_mixed
target/release/capri-milli-mixed why data-size train runs/why/data-size/columns/s103 103 10000 --shifts 24 --hide 121 --triples 105936 --divisions 466
target/release/capri-milli-mixed why data-size train runs/why/data-size/scatter/s103 103 15000 --scatter 24 --hide 121 --triples 105936 --divisions 466
target/release/capri-milli-mixed why data-size train runs/why/data-size/often24-1000/s101 101 5000 --often 24 --times 1000 --divisions 466
target/release/capri-milli-mixed why data-size go-on runs/why/data-size/columns-then-all/s101 101 40000 runs/why/data-size/review/c24-divisions/s101 10000 --divisions 466
target/release/capri-milli-mixed why data-size times runs/why/data-size/*/s*/train.log runs/why/cohort/s*/train.log
target/release/capri-milli-mixed why data-size parts runs/why/data-size/c24/s101 10000 --shifts 24 --hide 121 --triples 105936
target/release/capri-milli-mixed why data-size waves runs/why/data-size/c24/s101 10000 --shifts 24 --hide 121 --triples 105936
```

Each run's own command is in its `command.txt`; `--quotients` leaves values of `x`, `--tilt` takes another line, `--step` a progression. The runs after the review were started by `runs/why/data-size/run-corrected.sh`, the review's are in `runs/why/data-size/review/`.
