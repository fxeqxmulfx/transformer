# How much of the table must be seen?

Track `data-size` of [`task.md`](../task.md). Program: `capri-milli-mixed why data-size`,
[`data_size.rs`](../../capri_milli_mixed/src/why/data_size.rs). 42 runs, 1,550,000 updates, 2026-12-26.

## Answer

No number of triples, of pairs or of triples a pair is a threshold by itself: **which** part of the table is seen decides more than how much of it.

- **Scattered at random, more than a quarter of the triples is needed.** With 500 pairs hidden, a run on 5, 12.5 or 25% of the triples learns them by rote and
  nothing else (5 runs of 5, three of them at 25%); at 37.5% one of two does, at 50% none of the 32 of the cohort.
- **In whole columns, a seventeenth is enough.** 52,944 triples (5.9%), all of 12 values of `c`, teach the division and a clock within 7,250 updates, 2 seeds of 2.
  With 24 values the triples, the pairs and the triples a pair are, to 6%, those of a scatter that goes by rote: 3 seeds of 3 on either side.
- **Few values of `c` or of `x` lead to the clock at once**, with no table stage: on 12, 24, 48 and 72 values of `c` and on 24 of `x`, half of the scores are the
  clock's shape at most 1,750 updates after the standstill, in 11 runs of 11, on three seeds; in the cohort in 2 of 32, none of those three. On 6 and on 3 values of `c` there is no such clock.
- **A start on 24 values of `c` spares the whole task its table stage.** After 10,000 updates on them, 250 on the usual data bring 72% and 94% of the hidden
  pairs; the same two seeds, started as usual, answer 1% of them at 160,000, which is chance.
- **With no pair hidden at all the network never starts** (80,000 updates, one seed; four seeds to 45,000 in track `warmup`). Hiding more pairs, 2,000 or 4,704 at the same half of the
  triples, does not keep it from the table, but none of these four runs has a clock at 40,000.

I explained this by the hint that a part of the table gives about `q` from fewer than three inputs. That foretold a part of when a run starts and
failed for where it goes. Why few values lead to the clock is open. (Track `warmup` came to the same hint on its own and tests it on the standstill.)

## The simple count

An answer is one of 97, `log2 97 = 6.60` bits. For `N` triples in `M` pairs `(x, c)`, `n = N / M` of the 96 of a pair each:

| Way | What it stores | Bits at the plain recipe, `N` = 451,632, `M` = 8,909 |
| --- | --- | ---: |
| by rote | each triple: `6.60 N` | 2,981,000 |
| two tables | `x` of 9,312 pairs `(a, b)`, `q` of `M` pairs `(x, c)`: `6.60 (9,312 + M)` | 120,000 |
| division by rule, table of pairs | `6.60 M` | 59,000 |
| both by rule | nothing that grows with the data | — |

The recorded runs without decay that never generalize (loss 3.2 on their triples, `ln 97 = 4.57` for a guess) hold `(4.57 − 3.2) / ln 2 · 451,632 = 890,000` bits by
rote, 2.2 a weight. That is 135,000 triples, 15% of the table. So the count foretells rote below 15%, division above, and no limit of
storage for the table of pairs, which never needs a tenth of what the weights hold.

**The count does not give the threshold.** At 25% the network holds a quarter of its triples by rote, 413,000 to 455,000 bits, and that is enough to keep it from
dividing. On 12 and 24 values of `c` all triples would fit (350,000 and 699,000 bits) and it divides all the same. The times look like a race (a reading): rote passes
10% of the seen triples at 1,000 updates with 5% of the triples, at 2,500 with 12.5%, at 9,250 to 9,500 with 25%; the division starts at 11,500 to 37,500 in the
cohort and at 2,500 to 4,250 on 12 and 24 values of `c`.

## Design

Every run is the plain recipe (4 blocks, width 128, rate and decay 0.01, 2,048 windows an update, warmup 4,410 updates of a schedule of 441,047) with
other data. **The number of updates is fixed, not of epochs**: all runs are at the peak rate from 4,410 on. A seed draws the first weights, the order of
the triples and of the pairs, and the batches, as in the cohort `s100` to `s131`, the control. The triples of a smaller share are among those of a
larger one, and so are the hidden pairs. Seed 100 went through ten cells first. Everything after was chosen after seeing earlier runs, and its predictions
were committed before its own.

Every 250 updates a run scores up to 16,384 triples of each set: the seen ones, the others of the same pairs (*held-out*), those of the hidden pairs, those of
absent values. From 4,096 triples it reads two shares of the scores: the clock's shape over the 96 wrong candidates, which a table does not have, and its spike at the
answer. Times are of the first report above a share. **The standstill is over** when the held-out share is four times that of a guess by `c` alone, `97 / M`, plus
the 1% of `a = 0`: 5.4% on the plain recipe, 17.5% with 7,057 hidden pairs. My first rule, 4% for all, is a guess's score there; I changed it before the first run was in.

## Predictions and what came

As committed before the runs: `49a4a66e2` (1–5), `f231e5b79` (6–11), `b6823d00b` (12, 13), `26fda65c6` (14), `8583c52f3` (15–17), `02e335220` (18, 19).

| | Prediction | Outcome |
| --- | --- | --- |
| 1 | 5%: 90% of the seen by 40,000, never 10% of the held-out; 12.5%: rote too | held, one seed each |
| | 25%: 10% of the held-out by 60,000 | **failed**: rote |
| | 90%: the control's times within a factor of 1.5 | held for the start (26,750; control 26,500) and the table (67,500; 45,500); no switch by 80,000 (62,250) |
| 2 | rote goes by triples, not by triples a pair: 12.5% in a quarter of the pairs is rote too | held, but `c24` with the same numbers is not |
| 3 | at a quarter of the pairs the hidden ones never come; at half of them they do, later | first part held, second **failed** |
| 4 | 24 values of `c`: no switch | **failed**: the clock at once |
| 5 | no hidden pairs: starts within a factor of 1.5 of the control | **failed**: never |
| 6 | 24 values again: starts before 5,000, the clock half of the scores at 10,000 | held, both |
| 7 | 48 values start before 5,000, 72 before 10,000, 88 before 20,000 | **failed** for 48 and 72; one of two for 88 |
| | from 12 values on: a clock of half of the scores, half of the hidden pairs | clock 9 of 10; pairs 7 of 10 |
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
| 18, 19 | 2,000 and 4,704 hidden pairs at half of the triples: all start, none has a clock at 40,000 | held, all four |

## Numbers

Thousands of updates; – is never. *Clock* is the first report with half of the scores in its shape. *End* gives the shares at the last update. Of the seeds in the order given.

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
| 7,057 | 112,896 | 2,352 | 48 | 100–102 | 50, 20, 20 | –, –, – | – | – | 72–78, 3.0–3.7, 0.3–0.4 |
| **values of `c`** 3 | 13,248 | 276 | 48 | 101, 102 | 15 | 12.75, – (at the edge) | – | – | 99–100, 5–6, 0–0.2 |
| 6 | 26,496 | 552 | 48 | 101, 102 | 15 | 3, 4 | – | – | 100, 66–83, 0.1–0.2 |
| 12 | 52,944 | 1,103 | 48 | 101, 102 | 15 | 2.75, 4.25 | 5, 7.25 | 3.5, 6 | 99, 97, 68; 99, 97, 52 |
| 24 | 105,936 | 2,207 | 48 | 100–102 | 80, 10, 10 | 2.5, 2.5, 3.25 | 5.75, 9.5, 4.75 | 2.75, 2.75, 3.5 | 95–99, 90–99, 90; 42; 90 |
| 48 | 211,872 | 4,414 | 48 | 101, 102 | 15 | 7.25, 6 | 12.5, – | 7.25, 6.25 | 82–96, 77–94, 77; 23 |
| 72 | 317,808 | 6,621 | 48 | 101, 102 | 25 | 18.75, 19.5 | 20.75, 21.75 | 18.75, 19.5 | 92–96, 90–95, 87; 74 |
| 88 | 388,416 | 8,092 | 48 | 101, 102 | 40 | –, 17.25 | –, 25.75 | –, 17.25 | 9, 1.7, 1.4; 93, 92, 86 |
| 94 | 414,912 | 8,644 | 48 | 101, 102 | 40 | 16, 13.75 | – | – | 31–78, 25–77, 0.7–1.2 |
| **values of `x`** 24 | 105,936 | 2,207 | 48 | 101, 102 | 25 | 3.5, 4 | 4.5 | 3.5, 4 | 100, 99–100, 88; 97 |
| 24 of `c` tenfold | 451,632 | 8,909 | 51 | 101–103 | 30 | 6, 5.5, 7 | 20, 28.25, – | – | 61–94, 54–94, 1.0–1.5 |
| 24 of `c`, then all | 451,632 | 8,909 | 51 | 101, 102 | 40 | | 11.5, 10.25 | 20 or before | 98–99, 98–99, 95; 99 |

In the last row the whole data come at update 10,000. In every cell with fewer values 5.2% of the pairs that are left are hidden.

## What this changes, and how sure it is

**Causes**, as only the data differ, with the seeds' spread above: which triples are seen decides between rote and division at the same `N`, `M` and `n`; columns or rows left out
bring the clock at once; a start on 24 values of `c` spares the table stage; values of `c` drawn unevenly start the network sooner, 5,500 to 7,000 against at least 11,500 in 32
controls, and leave the road as it was. So the clock comes of the absence of many values, not of their being rare; 3 absent ones do not bring it, and 9 did in one of two.

**Hypothesis E** has it the wrong way round for 12 to 72 values: fewer of them make the clock come sooner. Below, on 6 and 3, it is right that no clock comes, within 15,000 updates. **Hypothesis A** gains in one
point: where nothing can be had from fewer than three inputs, the network does not start at all, at this decay (without decay ten recorded seeds of ten do). The size of what can be had does not set the time. With 24 values of `c`, `(a, b)` alone is worth
1.4 nats, with 24 of `x` so is `c`, and both start within 4,000 updates; but 4,704 pairs hidden at random make `c` worth 0.7 nats and start at 14,000 and 16,500, no sooner than the cohort. In columns and rows
what there is to learn is one function, of `q − x` or of `q − c`; in a scatter it is another one for every `c`. That this is the difference is a guess.

**Readings.** When the hint is strong it chooses the waves: on 12 values the clock's four largest waves are the four largest of the set of values, on both seeds, and on 24 the largest one is
its first or second, on three. On 48 to 88 values it does not: there the largest wave has rank 36, 3, 36, 3 and 24 of 48. The clock reads values of `c` that it was never asked, through the table that `a`, `b` and `q` share, in
part: 39% right with 88 values, 13 and 15% with 72, 1% with 24.

## Limits

- The cells share seeds 100 to 103, so runs of several cells are not that many independent draws.
- One to three seeds a cell, limits of 10,000 to 80,000 updates: "no clock" in the cells of hidden pairs means none by then, when 13 of 32 controls have switched by 80,000 and 3 by 40,000.
- `t25` and the rest in rote might leave it later; the recorded ones without decay do not in 441,047 updates.
- `c24-then-all` also starts AdamW's moments anew at the change, which its controls do not.
- The hidden pairs in a cell of few values are few (15 to 474), so their share is coarse, and their cells have fewer triples too: at fixed `n` the number of values cannot vary alone.
- Whether the division in the cells of few values is a rule or a table of the 9,312 pairs `(a, b)` was not asked; every pair was seen there.

## Checks and commands

`cargo test --release why::data_size`: the sets of the plain choice are those of `Divide::hiding`, triple for triple; the shares and the waves of made-up scores come out as put in.
Without options `train` is the recipe: seed 100 has the weights of `cohort/s100` at update 2,000, byte for byte, and its eight reports. On `cohort/s100` at 40,000, 60,000, 70,000 and 100,000 the clock's share is
0.087, 0.187, 0.590 and 0.660 from 2,048 triples and 0.087, 0.184, 0.590 and 0.659 by `spectral` on the whole table; the spikes agree to 0.001.

```sh
cd experiments/capri_milli_mixed
target/release/capri-milli-mixed why data-size train runs/why/data-size/c24/s101 101 10000 --shifts 24 --hide 121 --triples 105936
target/release/capri-milli-mixed recipe --trainer fused --layers 4 --batch 2048 --epochs 2000 --rate 1e-2 --decay 1e-2 --hide-pairs 500 \
    --seed 101 --from runs/why/data-size/c24/s101:10000 --stop-at 40000 --save runs/why/data-size/c24-then-all/s101 --save-every 10000
target/release/capri-milli-mixed why data-size times runs/why/data-size/*/s*/train.log runs/why/cohort/s*/train.log
target/release/capri-milli-mixed why data-size waves runs/why/data-size/c24/s101 10000 --shifts 24 --hide 121 --triples 105936
```

Each run's own command is in its `command.txt`; `--quotients` leaves values of `x`, `--often 24 --times 10` draws unevenly.

## After the review: design and predictions

Written before any run of this section. What set it off: a reviewer hid 466 of the 9,312 pairs `(a, b)` on 12 and 24 values of `c`, and their triples are 1% right. So few values of `c` send
the network down the rarer of the two roads that the track `roads` found: a table of the pairs `(a, b)` and a rule for `c`. By that track's mark, the loss on the hidden pairs at the exit
(below 6 by a rule, above by rote; read off the logs before writing this), the runs on 24 to 88 values part like the cohort's: 3.8 to 5.7 where the clock comes at once, 9.2 to 10.0 where it does not.

**1. Is it the few values, or that what a few inputs tell is one function?** That only 24 values `S` of `c` occur is the same as `q − x ∈ S`: one function of `q − x` for all `x`. The scatter
`h7057-t12` tells as much, `ln (97 / 24) = 1.4` nats, by another function for every `c`. Between them are sets of pairs with all 97 values of `c` and of `x`, each `c` with 24 of `x`:

| Cell | The pairs `(x, c)` that occur | What tells 1.4 nats of `q` |
| --- | --- | --- |
| `columns`, the control | `c ∈ S` | `x`, by one function of `q − x` |
| `diagonals`, `--tilt 96` | `c − x ∈ S` | `x`, by one of `q − 2x`, and `c`, by one of `q − 2c` |
| `sums`, `--tilt 1` | `x + c ∈ S` | nothing need be read: `q ∈ S` |
| `scatter`, `--scatter 24` | 24 random values of `x` for each `c` | `c`, by a set of its own for each, and `x` so |

All have 24 · 97 pairs less 121 hidden ones and 105,936 triples, less those of 466 pairs `(a, b)` left out whole, seeds 101 to 103, 15,000 updates. The control is the reviewer's two runs to 10,000 and one of mine.
*The clock comes at once* if its shape is half of the scores within 1,750 updates of the start and it adds a quarter or more to the functions of one input at the last model.

- P1. `diagonals`: the clock at once in at least 2 of 3. (If it is one function that counts. If it is the few values, 0.)
- P2. `scatter`: 0 of 3, less than 10% of the held-out triples at 15,000.
- P3. `sums`: 0 of 3 start by 15,000, as once `q ∈ S` is known neither `x` nor `c` alone tells more.
- P4. In every run with the clock at 10,000 or later, at most 3% of the triples of the left-out `(a, b)` are right (chance 1%).

**2. Do the values choose the waves?** As a cause: 24 values of `c` that are 5, 11 or 23 apart (seeds 101, 102, 103), 5,000 updates. The strongest waves of such a set are 39, 44 and 38, each with 53% of its power.

- P5. The clock's largest wave is that one in 3 of 3 (chance 1 in 48 each).

**3. What do the 250 updates after a start on 24 values bring?** From the reviewer's models with 466 pairs `(a, b)` left out (seeds 101 and 102 at 10,000), the usual data less the same 466, to 40,000.

- P6. At least 80% of the hidden pairs `(x, c)` and at most 3% of the left-out `(a, b)` at 40,000, both seeds.

That is 10,000 + 135,000 + 15,000 + 60,000 = 220,000 updates of the 300,000 that are left; the rest is for what these leave open.

*Written after those runs, before the next.* P1 failed, 0 of 3; P2 and P3 held, all six by rote; P4 held in the control; P5 failed as worded, the largest wave is the set's second in 3 of 3 and its first the next; P6 held in one seed of two (left-out
divisions 1.5 and 3.2% at 40,000).

**4. Must the other values be absent, or only rare?** Tenfold drawing of 24 values gave no clock, one weighting. Its share had been read over all values of `c`, where a clock on 24 of them hardly shows; read on the 24 alone (`of_often`) it is 0.2 to 3.4% as well.
Now 24 values drawn 30 and 100 times as often as the others, nothing of the table absent but 466 pairs `(a, b)`, seeds 101 to 103, 10,000 updates: the others have 9 and 3% of the windows, and `x` alone tells 0.99 and 1.23 nats (tenfold 0.60, 24 values alone 1.40).

- P7. A hundredfold: the clock at once, on the 24 values, in 3 of 3; thirtyfold in at least 2 of 3. (If absence is what counts: 0 of 6.)

*Written after those runs, before the last.* P7 failed, 0 of 6: at 30 and 100 times nothing starts by 10,000, and the frequent triples go by rote. As the factor grows these data become the 24 values alone, where 11 runs of 11 have the clock by 3,500. So either the turn comes above a
hundredfold, or the program that draws unevenly is wrong. A thousandfold, where the other values have 0.3% of the windows, 6 of an update's 2,048, decides, seeds 101 to 103, 5,000 updates.

- P8. The start by 3,500 and the clock at once on the 24 values, 3 of 3.
