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

## Design, sixth part: the rows of the numbers (after the first look over the seeds, before any run of it)

`foretell` ranks some 360 readings by their correlation with the wait over the seeds that have a table and no switch yet. With seven of them at 100,000 updates many tie by chance, but
the first ten are nearly one thing: how much of what the stream tells of `c`, and of the 97 rows themselves, is waves of the clock's five frequencies (rank correlation −0.95 to −0.99; the clock's share
of the scores −0.79). In seed 107 that share of the rows goes 10, 14, 15, 17, 19, 25, 41% at 50,000, 70,000, 90,000, 110,000, 120,000, 130,000, 140,000. The rows are read twice, as `c` and as the candidates, so
the table's gathering along `q` and `c` may be only the print of theirs.

That can be made by hand without a refit. `rows OUT MODEL FACTOR W,W...` multiplies the waves along the number at these frequencies in the rows. The early model with
the clock's five times 1.25 has 24.5% of its rows there, as the late one has by itself, still 97% of the seen pairs right, and a table with the late one's shares at the five along `q` (28%) and `c` (15%). The late one with
them times 0.8 has 19%. The controls do the same to five other frequencies (3, 17, 22, 35, 44).

| Model | Foretold if the rows ripen | If not |
| --- | ---: | ---: |
| early, untouched | 25,750 (the cohort's own) | the same |
| early, the clock's five in the rows × 1.25 | below 15,000 | 22,000 to 29,000 |
| early, five others × 1.25 | 22,000 to 29,000 | 22,000 to 29,000 |
| late, untouched | 5,750 | the same |
| late, the clock's five × 0.8 | above 14,000 | 4,000 to 9,000 |
| late, five others × 0.8 | 4,000 to 9,000 | 4,000 to 9,000 |

Against the guess stands `s4`: with the rows held from 118,000 on the switch came 4,000 later, not never. I give it two chances in five.

Two more, coarser: the late model with what its layers 1 and 2 write along the waves of `x` at the clock's five taken away (`sway`), and at the five others. Both know only 17 to 18% of the seen pairs at first, so only
the difference between the two counts: if the waves of `x` ripen, the first waits 8,000 longer or more.

**The same in four more seeds**, with the five frequencies strongest in the clock of the early model itself, times 1.25 in the rows, against five others and the model untouched: seed 112 from 70,000
(it switches 30,250 later), 8 from 100,000 (24,500), 106 from 70,000 (19,500), 111 from 40,000 (26,500). If the rows ripen, the wait with the clock's five is below 0.6 of the untouched one in at least four of the
five seeds and that with five others is not in any.

**With the rows held** from 110,000 on in seed 107 (`--freeze rows`, up to 170,000), untouched and with the clock's five times 1.25: if the rows are the slow thing, the untouched model does not switch within 50,000 updates, twice its wait,
and the changed one does as fast as with its rows free, within a quarter.

**What came of the sixth part, seed 107: the rows are not it either.** Waits to 10%:

| Model | Foretold if the rows ripen | Came |
| --- | ---: | ---: |
| early, untouched | 25,750 | 25,750 |
| early, the clock's five in the rows × 1.25 | below 15,000 | 25,750 |
| early, five others × 1.25 | 22,000 to 29,000 | 26,250 |
| late, untouched | 5,750 | 5,750 |
| late, the clock's five × 0.8 | above 14,000 | 5,750 |
| late, five others × 0.8 | 4,000 to 9,000 | 5,250 |

The best of 360 readings over seven seeds does nothing when it is changed by hand, in either direction.

**What came of test 1 of the fifth part: the waves of `x` last.** What a line on the stream at `c` tells of the waves of `x` at the clock's five, after the FFN of layer 2, in percent:

| Updates after the refit | 0 | 1,000 | 2,000 | 4,000 | 8,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `same` | 22.3 | 22.3 | 22.5 | 22.8 | 23.6 |
| `late` | 27.5 | 29.1 | 30.5 | 32.4 | 40.9 |
| `q-others` | 25.8 | 27.0 | 27.7 | 29.2 | 34.1 |

The lead of `late` never shrinks. That of the rows does the opposite of leading: 1.9 points right after the refit, 3.6, 4.6 and 6.2 after 1,000, 2,000 and 4,000, so the rows follow.

**The rows again.** In seed 112 from 70,000 the untouched model waits 31,500, the one with the clock's five × 1.25 29,750 and the one with five others 29,750. Two seeds of two without any effect: I stop there and leave out seeds 8, 106 and 111.
Held from 110,000 on in seed 107 the rows do keep the switch back: the untouched model has 5% of the hidden pairs at 170,000, 60,000 updates later, and the one with the clock's five × 1.25 waits 47,250. So the rows have to come along, and free they do so faster than what
sets the time. The first half of the prediction holds, the second does not.

**In the place of the two coarse models** (`sway`, which leave 17% of the seen pairs right) finer ones: `voice OUT MODEL 2 GAIN W,W...` changes Down of the FFN of layer 2 alone, so that it writes `GAIN` times more of the
waves `W` of `x` than it does, by the line on its units that tells them best. In the early model of seed 107 with the clock's five and gain 1 a line on the stream after that FFN tells 24.4% of these waves in place of 22.3%, with five others
22.1%, and 85 to 87% of the seen pairs stay right in both. In the late one with gain −1 it tells 26.3% in place of 29.9%, with five others 28.8%. **Foretold** if the waves of `x` ripen, by the waits of `q-others` and `late` against the same reading: early 15,000 to 20,000 with the
clock's five against 23,000 or more with five others; late 9,000 to 15,000 against 5,000 to 8,000.

**What came of the fifth part, tests 2 to 4** (seed 107, order 107; the untouched model waits 25,750, the one refitted to its own scores 27,500):

| Model | Waves of `x` told at first, after 2,000 | Wait | Foretold if the waves of `x` ripen |
| --- | ---: | ---: | ---: |
| refit, the late clock's shape | 22.6%, 23.0% | 25,250 | |
| refit, waves of `x` at the clock's five asked for | 25.4%, 23.4% | 26,750 | below 20,000 |
| refit, waves of `x` at five others | 22.6%, 22.5% | 27,250 | 23,500 or more |
| `voice`, the clock's five louder in FFN 2 | 24.4%, 22.8% | 25,250 | 15,000 to 20,000 |
| `voice`, five others louder | 22.1%, 22.8% | 25,750 | 23,000 or more |
| late, `voice`, the clock's five silent in FFN 2 | 26.3% | 5,250 | 9,000 to 15,000 |
| late, five others silent | 28.8% | 5,500 | 5,000 to 8,000 |
| FFNs 1 to 3 of the late model | 24.0%, 28.2% | **9,000** | |
| FFNs 1 to 3 of the younger model | 21.2%, 22.1% | 29,750 | |
| FFN 1, 2 or 3 alone of the late model | 22.3 to 23.4% | 20,000, 19,500, 17,500 | |

So the waves of `x` are not it: made larger or smaller they go back within 2,000 updates and the wait stays. They follow, as the clock's share, its fragility and the rows do. The groups of weights do what was foretold: the FFNs of layers 1 to 3 without a refit carry
16,750 of the 20,000 updates between the models, the younger ones cost 4,000, and no layer has it alone: 5,750, 6,250 and 8,250, which add up to 20,250.

## Design, seventh part: what is slow in the FFNs of layers 1 to 3?

Of all groups of weights only the rows and these three FFNs walk in one direction: the cosine of their move over 10,000 updates with that over the 10,000 before is +0.08 to +0.34 while there is a table, in seeds 103, 107 and 112, that of the
attention and of FFN 0 between −0.34 and +0.20, and it goes to 0 with the switch. So the age may be how far they have come on a road, and then it can be made longer by hand.

**A quick measure.** After 2,000 updates the followers stand where the state of the FFNs puts them. The clock's share then goes with the wait over ten models of seed 107: 4.5% for 29,750, 5.4 to 5.6% for 25,750 to 27,500, 6.5, 7.2 and 7.0% for 20,000, 19,500 and 17,500, 12.4%
for 11,000, 13.9% for 9,000, 16.5% for 8,500. The one that does not fit is the refit with a larger clock, 7.0% for 25,250. So models changed in the FFNs alone are read after 2,000 updates, and the ones that matter are run to the switch.

All of seed 107, FFNs 1 to 3 changed (`blend`), `E`, `L` the early and the late model, `W` the run's model at an update in thousands. Foretold shares, if the road is straight enough and everything on it counts alike:

| Change | Foretold | Change | Foretold |
| --- | --- | --- | --- |
| `E + t (L − E)`, `t` = 0.25, 0.5, 0.75 | 6.5, 8.5, 11 | Up alone from `L`; Down alone | 8 each |
| the same, `t` = 1.5, 2: past the late model | above 16, above 18 | one half of the units from `L`; the other | 8 each |
| `E + (E − W90)`: on by its own last steps | 6.5 to 8 | `E + (W90 − W70)`, `E − (W90 − W70)` | above 6, below 5 |

To the switch: the late model with the FFNs 1 to 3 of the early one, foretold above 15,000. And in seed 112 (early 70,000, late 90,000; the cohort's waits 30,250 and 10,250) the early model with the late FFNs, below 17,000, and the late one with the early FFNs,
above 22,000.

Also eight orders of the batches for 8,000 updates from `E`: the mean of their weights has the road and an eighth of the wandering, for the next part.

**What came of the seventh part.** The clock's share 2,000 updates after the change, seed 107; the untouched model has 5.5%:

| Change of the FFNs 1 to 3 | Foretold | Came | Change | Foretold | Came |
| --- | --- | ---: | --- | --- | ---: |
| a quarter, a half, three quarters of the way to `L` | 6.5, 8.5, 11 | 6.1, 7.8, 11.2 | Up alone; Down alone | 8 each | 7.9; 7.6 |
| all of it | 13.9 (known) | 13.9 | half of the units; the other half | 8 each | 7.4; 8.5 |
| one and a half times, twice the way | above 16, above 18 | 21.3, 27.6 | `E + (E − W90)`, `E + (W90 − W70)`, `E − (W90 − W70)` | 6.5 to 8, above 6, below 5 | 6.3, 5.7, 6.0 |

So there is a road from the early to the late model, no layer, no side and no half of the units has it alone, and it goes on past the late model. The run's own last steps do not point along it: they are mostly wandering.

To the switch: the late model with the early FFNs waits 9,250 (foretold above 15,000: wrong), in seed 112 the early one with the late FFNs 12,750 and the late one with the early FFNs 14,500 (below 17,000 and above 22,000: the second wrong). So

| FFNs 1 to 3, the rest | early, early | late, early | early, late | late, late |
| --- | ---: | ---: | ---: | ---: |
| seed 107 | 25,750 | 9,000 | 9,250 | 5,750 |
| seed 112 | 31,500 | 12,750 | 14,500 | 10,250 |

Either half of the network brings most of the age with it. The table's FFNs are not its only place.

## Design, eighth part: an older model by hand, and is the age in the table at all?

**A road without the late model.** Eight orders of the batches from `E` for 8,000 updates: the mean move of four of them has the cosine 0.84 to 0.87 with that of the other four in the three FFNs. `mean-on-f` is `E + f (mean − E)` in all weights, made of nothing
later than 118,000 updates. The control `mean-apart` has the difference of the two means of four, 3.8 times, a move as long as that of `mean-on-2` in the FFNs without the road. Foretold waits, if every 8,000 on the road are worth 8,000 updates: `mean-on-1` 17,750, `mean-on-2` 9,750, `mean-on-3` below 5,000;
`mean-apart` 22,000 or more. And `road-2`, twice the way to the late model in the FFNs alone, 3,000 to 6,000, and in all weights below 3,000.

**The table moved by a symmetry.** `(x, c, q) → (x, c + 31, q + 31)` keeps every clock, every character of `x` and the power of every wave, and makes another table: moved so, the late one has the cosine 0.14 with the early model's own and 0.08 with the late one's, and
the early one moved the same way 0.13 and 0.08. If the age is any property of the table by itself, the early model with the moved late table switches much sooner than with the moved early one: at most 0.6 of the wait. If it is only that the late table
draws the weights to those of the late model, the two wait alike, within a fifth. I cannot tell which.

**Three more seeds**, 123 (90,000 and 110,000, waits of the cohort 30,250 and 10,250), 128 (70,000 and 90,000; 28,500 and 8,500) and 129 (130,000 and 150,000; 26,250 and 6,250): the early model with the late FFNs 1 to 3 waits less than 0.6 of its own wait, the one with those of 20,000 updates before it more than 0.9, the late one
with the early FFNs between 1 and 2 times its own, and twice the way less than the late one.

**What came of the eighth part.** Waits to 10%, seed 107 first (untouched 25,750, refitted to its own scores 27,500, refitted with the late table 8,500):

| Model | Foretold | Came |
| --- | ---: | ---: |
| `mean-on-1`, the mean of eight orders after 8,000 updates | 17,750 | 17,750 |
| `mean-on-2`, twice as far | 9,750 | 14,750 |
| `mean-on-3` | below 5,000 | 12,000 |
| `mean-apart`, as long a move without the road | 22,000 or more | 18,500 |
| `road-2`, twice the way to the late model in the FFNs 1 to 3; in all weights | 3,000 to 6,000; below 3,000 | 4,500; 2,500 |
| refit, the late table moved by the symmetry | one of the two | 13,000 |
| refit, the early table moved by the symmetry | much later than the other, or as late | 13,500 |

| Seed | Early | FFNs 1 to 3 of the late one | of a younger one | twice the way | Late | Late with the early FFNs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 107 | 25,750 | 9,000 | 29,750 | 4,500 | 5,750 | 9,250 |
| 112 | 31,500 | 12,750 | | 8,000 | 10,250 | 14,500 |
| 123 | 30,250 | 10,000 | 28,750 | 4,000 | 10,250 | 12,750 |
| 128 | 28,500 | 11,500 | 32,500 | 6,750 | 8,500 | 12,750 |
| 129 | 26,250 | 8,750 | 32,250 | 3,250 | 6,250 | 10,750 |

The road is there in five seeds of five. But two controls did what I did not foretell. A long move without the road took 7,250 updates off the wait. And the moved early table, which has every property of the young table that the symmetry leaves, brought the switch as near as the moved late one: 13,500 and 13,000.

So the age is no property of the table by itself. What both controls share is that they tear the table: the refit to a moved table lacks 3.2 of the 3.9 that a table has and starts training with one of size 3.0, `mean-apart` starts with 2.8, and training writes the rest anew. After 1,000 updates the clock has 11.5 and 6.8% of the two, against
5.4%, and it keeps it: 13.3 and 8.3% after 4,000, against 6.0%. `s4` with its table asked for at half its size, the same pattern, lost all of its lead (`capri_milli_mixed/README.md`).

## Design, ninth part: does a table written anew switch sooner in other seeds?

The guess now: what ages is not what the table says but what is left of its old writing. A table written while the clock was small is stored in the FFNs in a way that leaves the clock small; what is written later is written beside a larger clock. Then a table torn and written anew at once
is worth many updates, whatever it says. Seeds 112 (from 70,000), 123 (90,000) and 128 (70,000), each refitted with its own early table moved by the same symmetry. **Foretold:** each waits at most 0.65 of its untouched model (31,500, 30,250, 28,500). In seed 128 also the refit to its own scores: within 0.9 and 1.15.
If one of the three waits more than 0.85, the finding of seed 107 is a matter of that seed.
