# What about the table changes with its age?

## Design, first part: reading (written before any table was read)

The table of the pairs is the part `pairs` of `spectral.rs`: the mean of the scores over `(a, b)` of one `x = a / b`, less every
function of two of `x`, `c`, `q`, their sums and their differences. On the waves `e^(2πi (j x + k c + l q) / 97)` it is all
those that are of none of the other terms. `why table-ripening read` reads of it, at one model:

- the share of its power at the five strongest frequencies of the clock's shape, along `x`, along `c` and along `q`, and the
  share by how many of the three are among the five (chance: 10.4% along each axis, 0.11% for all three);
- how many frequencies along each axis, how many characters of `x`, and how many directions of each of its three
  unfoldings share its power (`1 / Σ p²`);
- its size and its lift of the answer on the pairs trained on and on the hidden ones, and its cosine with the table 10,000 updates before.

Models: the cohort `runs/why/cohort/s100` to `s131`, every 10,000 updates from 40,000 to 160,000, as far as they are there. The age
of a table is counted back from the switch: the first report with 10% of the hidden pairs right.

**Predictions.** Between 40,000 and 5,000 updates before the switch, in the middle over the seeds:

1. The table gathers in the clock's frequencies along `x` and `c` too, not only along `q`: each share grows by a factor of 1.5 or more.
2. The part with all three among the five grows by a factor of 3 or more.
3. The rank of the unfolding by `x` falls, by 10% or more.
4. The cosine with the table 10,000 updates before does not rise by more than 0.05: the table is not freezing.

The candidate that the second part turns into a table by hand is the reading that (a) moves in one direction in at least 80% of
the seeds and (b) foretells the remaining wait best over the seeds, by the rank correlation at a fixed update, with the clock's own share as the
one to beat.

## Design, second part: does it hold in a new seed? (written before any refit)

The cohort's seed 107 switches at 135,750: early is its model of 110,000 (it waits 25,750 there), late that of 130,000 (5,750).
`refit` trains a model for 10,000 updates as `cause refit` does to give its own scores with another table in place of its own, and
`recipe --from` trains it on with the seed's own batches until half of the hidden pairs are right. The wait is the time to 10%.

**Predictions.** The early model refitted to its own scores waits 20,000 to 29,000; with the late table 5,000 to 11,000.
If the second waits more than 15,000, the finding of `s4` and `s3` does not carry over and everything below has to start there.

**What came:** 27,500 to its own scores and 8,500 with the late table (one order of the batches). It holds.

## Design, third part: the characters of `x` (after the reading of the seeds 0 to 9, 100, 102, 103 and 106 to 110)

What the reading shows is another thing than I foretold. Along `x` the table does not gather in the clock's frequencies at all (11% at
the five, chance is 10.4%, at any age). It lives in the characters of `x`, and with its age it spreads over more of them: `1 / Σ p²` in
seed 107 goes 23, 28, 30, 31 at 50,000, 90,000, 110,000, 130,000 of at most 48.6. A wave of `x` is an even sum of all characters (the Gauss sums are all of size
√97). So a guess: the clock has to make waves of `x` out of what the stream at `c` tells of `x`, a line on that stream tells 11% of the variance of a wave of `x` in the young model and
about 22% before the switch, and what ripens is how many characters of `x` the table keeps at `c`.

**A table by hand.** `forge … even STRENGTH 0` multiplies each character of `x` in the young table by its power to `−STRENGTH / 2`, with the
size of the table kept. Phases, `c` and `q` stay. Early model of seed 107, tables that stand by the cosine about 0.94 to the model's own:

| Table | Characters `1 / Σ p²` | Foretold wait if the guess holds | If not |
| --- | ---: | ---: | ---: |
| its own (`same`) | 29.5 | 27,500 (measured) | 27,500 |
| `even 1`: all characters alike | 47.7 | below 15,000 | 23,500 to 31,500 |
| `even -0.7`: the strong ones stronger | 13.7 | above 35,000 | 23,500 to 31,500 |
| `even 0.7` with the gains dealt to other characters | 10 to 24 | 23,500 or more | 23,500 to 31,500 |

I give the guess one chance in three: between 110,000 and 130,000 the number itself moves only from 29.5 to 31.

## Design, fourth part: which waves of the late table carry it?

The late table in the early model takes 19,000 of 27,500 updates off the wait. Now a part of it at a time, cut by the waves along one axis: those at the clock's five
frequencies (11, 28, 10, 46, 41) or the others. The two tables stand at one cosine, 0.46 to 0.56, in every block, so each part replaces the same
share of itself. If the ripeness is spread evenly over the table, a part takes off its share of the power (shares of the late table's below). The five frequencies along `x` mean nothing to
the table, so that part is a random tenth of it and the control. Waits foretold:

| Late waves in the early table | Share of the power | If spread evenly | If it is in the clock's waves there |
| --- | ---: | ---: | ---: |
| at the five along `q` | 28% | 22,200 | below 14,000 |
| all others along `q` | 72% | 13,800 | above 22,000 |
| at the five along `c` | 15% | 24,700 | below 14,000 |
| at the five along `x` | 11% | 25,400 | 25,400 |

I expect the first row between the two, near 18,000.

**What came of the third part: the guess is wrong.** Seed 107, order 107, waits to 10%:

| Table | Wait | Foretold by the guess |
| --- | ---: | ---: |
| its own | 27,500 | |
| `even 1`, all characters alike | 28,000 | below 15,000 |
| `even -0.7`, the strong ones stronger | 26,500 | above 35,000 |

**What came of the fourth part: no axis has it.**

| Late waves in the early table | Share of the power | If spread evenly | Came |
| --- | ---: | ---: | ---: |
| at the five along `q` | 28% | 22,200 | 24,750 |
| all others along `q` | 72% | 13,800 | 11,000 |
| at the five along `c` | 15% | 24,700 | 25,250 |
| at the five along `x` | 11% | 25,400 | 27,250 |

So the waves of the clock's own frequencies carry less of the age than their share, and most of the table carries most of it.

## Design, fifth part: the table, or what the same weights hold beside it?

Read inside, the eight refitted models differ in one thing that goes with their waits: how well a line on the stream at `c` before the last attention and the last FFN tells the
waves of `x` at the clock's five frequencies. It tells 22 to 23% of their variance in the six models that wait 24,750 or more, 26 to 27% with the other waves of the late table (11,000) and 28 to 29% with
the whole late table (8,500). (Chosen after seeing the waits, out of some 60 readings.) So another guess: the table is only the label of the state of the FFNs, and what ripens
beside it in the same weights is the waves of `x`, which the FFNs before the last make of characters. Four tests:

1. **What lasts.** A slow thing stays apart when training goes on. The models `same`, `late` and `q-others` are trained on for 8,000 updates and read after 1,000, 2,000, 4,000 and 8,000.
   If the guess holds, more than half of the lead of `late` over `same` in these waves is there after 4,000, and the readings that lose theirs are out.
2. **The late clock's shape** in the early model, table as it was. `s4` and `s3` waited nearly as long as with nothing. If it brings the waves of `x` to 28% and they are what ripens, it waits less than 15,000. I expect 24,000 or more.
3. **Waves of `x` by hand.** The early model is asked for its own scores and `cos (2π w (x − q) / 97)` at the five frequencies of the clock beside them, a function of
   `x` and `q` alone of root mean square 1; the control has five other frequencies of `x` (3, 17, 22, 35, 44) with the same ones of `q`. If the guess holds, the first waits less than 20,000 and the control 23,500 or more.
   I give it one chance in four.
4. **Where in the weights.** The early model with one group of weights of the late one put in, without a refit, and with the same group of the model of 90,000, which stands as far from it by the cosine (0.88 to
   0.92 against 0.87 to 0.90 in the FFNs) and is younger: the control of the shock. Foretold: the FFNs of layers 1 to 3 together wait less than 15,000 from the late model and more than 27,500 from the young one, no single
   group less than 17,000.
