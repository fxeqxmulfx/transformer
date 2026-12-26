# How much of the table must be seen?

Track `data-size` of [`task.md`](../task.md). Program: `capri-milli-mixed why data-size`,
[`data_size.rs`](../../capri_milli_mixed/src/why/data_size.rs).

## The simple count, before any run

An answer is one of 97, `log2 97 = 6.60` bits. There are four ways to know the answers of `N` triples that lie in `M` pairs
`(x, c)`, `n = N / M` of the 96 triples of a pair each:

| Way | What it stores | Bits at the plain recipe, `N` = 451,632, `M` = 8,909 |
| --- | --- | ---: |
| by rote | each triple: `6.60 N` | 2,981,000 |
| two tables | `x` of 9,312 pairs `(a, b)` and `q` of `M` pairs `(x, c)`: `6.60 (9,312 + M)` | 120,000 |
| division by rule, table of pairs | `6.60 M` | 59,000 |
| both by rule | nothing that grows with the data | — |

The recorded runs without decay that never generalized (`runs/hidden-pairs/…wd0-hide500`, seeds 0, 1, 2, 6, 8) show what the
405,664 weights hold by rote: they answer their triples at a loss of 3.2 where a guess costs `ln 97 = 4.57`, so
`(4.57 − 3.2) / ln 2 · 451,632 = 890,000` bits, 2.2 a weight. That is the rote of 135,000 triples, 15% of the table.

So the count says: below some 15% of the triples the network can go by rote and has no need of `x`; above it, it must divide. That
threshold is one of **triples**. The table of the pairs never costs more than a tenth of what the weights hold, whatever `M` is. So
nothing in this count forbids the table to stay for ever, and a threshold of the switch to the clock, if there is one, would have to
be one of price or of time, and would go by **pairs**.

## Design

Every run is the plain recipe (4 blocks, width 128, rate and decay 0.01, 2,048 windows an update, warmup 4,410 updates of a schedule
of 441,047) with other data. **The number of updates is fixed, not the number of epochs**: all runs are at the peak rate from 4,410 on, and
the limit is 80,000 updates, 363 epochs of half of the table and 3,628 of a twentieth. A seed draws the first weights, the
order of the triples and of the pairs, and the batches, as in the cohort `s100` to `s131`, which is the control: same seed, same
updates, other data. The triples of a smaller share are among those of a larger one, and so are the hidden pairs.

| Cell | Triples `N` | Hidden pairs | Pairs seen `M` | `n = N / M` |
| --- | ---: | ---: | ---: | ---: |
| `t5` | 45,163 (5%) | 500 | 8,909 | 5.1 |
| `t12` | 112,908 (12.5%) | 500 | 8,909 | 12.7 |
| `t25` | 225,816 (25%) | 500 | 8,909 | 25.3 |
| control | 451,632 (50%) | 500 | 8,909 | 50.7 |
| `t90` | 812,937 (90%) | 500 | 8,909 | 91.2 |
| `h0` | 451,632 | 0 | 9,409 | 48 |
| `h4704-t25` | 225,816 | 4,704 | 4,705 | 48 |
| `h7057-t12` | 112,896 | 7,057 | 2,352 | 48 |
| `h7057-t25` | 225,792 | 7,057 | 2,352 | 96 |
| `c24` | 24 values of `c`, 105,936 | 121 of 2,328 | 2,207 | 48 |

What separates the three counts: `t12` and `h7057-t12` have the same triples and differ four times in `n`; the control, `h4704-t25` and
`h7057-t12` have the same `n` and differ in `N` and `M`; `t25`, `h4704-t25` and `h7057-t25` have the same `N`. `c24` has as many
pairs as `h7057-t12`, but whole columns in place of a scatter; the 73 other values of `c` are never asked and are scored apart, as `absent`.

Every 250 updates a run scores up to 16,384 triples of each set: seen, the others of the seen pairs (`held-out`), those of the hidden
pairs. It also reads the clock's share of the scores from 4,096 triples, in two parts, the shape over the 96 wrong candidates and the
spike at the answer; a table has a spike too, only a clock has a shape. Times are of the first report above a share. The standstill is over
at 4% of the held-out triples (chance 1%, the standstill 2%). A run whose hidden pairs are 99% right in 8 reports in a row stops; one
without hidden pairs, when the shape is half of the scores 8 times in a row.

First seed 100 goes through all cells. Then other seeds go to the cells on both sides of a threshold, which is a choice made after
seeing the first ones, so the claims about a threshold rest on the later seeds.

## Predictions, before the runs

1. **Rote below, `x` above, by triples.** `t5`: 90% of the seen triples by 40,000 updates, never 10% of the held-out ones. `t12`: at some
   report half of the seen triples and less than 10% of the held-out ones; the held-out ones below 10% to the end. `t25`: 10% of the
   held-out ones by 60,000 (control: 12,500 to 38,000). `t90`: the same times as the control within a factor of 1.5.
2. **It goes by the number of triples and not of triples a pair**: `h7057-t12` stays below 10% of the held-out triples, as `t12`. If it goes
   by `n`, `h7057-t12` learns them as the control does.
3. **The switch goes by pairs.** At a quarter of the pairs (`h7057-t25`) the hidden ones never pass 10%, with or without the table in place. At
   half of them (`h4704-t25`) they do, later than in the control of the same seed.
4. `c24`: no switch: less than 10% of its hidden pairs.
5. `h0`: leaves the standstill within a factor of 1.5 of the control. At decay 0 hiding made a difference: all ten recorded seeds without
   hidden pairs pass 4% (10,750 to 49,750), five of the ten with 500 hidden never do (Fisher's exact test, one-sided, 0.016). I expect that the
   decay removes that.

### Found in the recorded logs, before any run of this track had started

**Hidden pairs give a hint.** If the pair `(x, c)` is hidden, the answer `q = x + c` never occurs at that `c`. So with hidden pairs `q` depends on
`c` alone a little, and a table of `(c, q)` pays without any division. A guess that knows it has the loss `ln (M / 97)`: 4.52 with 500 hidden pairs,
3.88 with 4,704 and 3.19 with 7,057, where one without it has 4.57; and it is right for `97 / M`: 1.1%, 2.1% and 4.1%. (Of `a = 0`
it knows the answer besides, one triple in 97.) That is why the loss on the hidden pairs climbs to 8.5 while seed 100 stands still.

So 4% of the held-out triples is not the end of the standstill in the cells with many hidden pairs. I call the standstill over at **four times
`97 / M`** plus the 1% of `a = 0`: 5.4%, 9.2% and 17.5%. `c24` has whole columns taken away, so its hint is only that of its own 121 hidden pairs: 24 values of
`c` with all `x`. It and `h7057-t12` have the same triples, the same pairs and the same `n`, and differ in the hint and in the shape of the set.

## Second stage, written after `h4704-t25`, `h7057-t25`, `c24` and `h0` of seed 100, before any other run

What those four showed, one seed each: `c24` leaves the standstill at 2,500 updates, where the eleven seeds of the cohort done by then need 11,500 to 36,500, and its
clock's shape is half of the scores at 2,750: it never has a table stage. `h0` stands still for all of 80,000 updates. `h4704-t25` learns 29% of
its triples by rote and nothing else, `h7057-t25` a table of its 2,352 pairs. Predictions 4 and 5 have failed, and 3 for half of the pairs.

**The guess now: what a data set hints at.** On the whole table neither `(a, b)` nor `c` alone says anything about `q`: only the three
together do, which is a saddle without a first step. A data set with pairs missing breaks that.

- With `C` of the 97 values of `c`, `(a, b)` alone says that `q` is in `x + S`, `S` the values of `c`, worth `ln (97 / C)`: 1.40 for 24. To take it, the
  network must divide, and what it writes is a function of `q − x`, one for all `x`: the beginning of a clock.
- With `X` of the values of `x`, `c` alone says that `q` is in `c + X`. That is a function of `q − c`, but no hint to divide.
- With pairs hidden at random the hints are other functions for each `x` and each `c`: a table, and the beginning of one.

| Cell, 48 triples a pair, 5.2% of its pairs hidden | Limit | Seeds |
| --- | ---: | --- |
| `c3`, `c6`, `c12`: that many values of `c` | 15,000 | 101, 102 |
| `c24` again | 10,000 | 101, 102 |
| `c48` | 15,000 | 101, 102 |
| `c72` | 25,000 | 101, 102 |
| `c88` | 40,000 | 101, 102 |
| `x24`: 24 values of `x` | 25,000 | 101, 102 |
| `h0` again: no hidden pairs | 50,000 | 101, 102, 103 |
| `c24-then-all`: `c24` for 10,000 updates, then the plain recipe's data up to 40,000 | 40,000 | 101, 102 |

The controls of `c24-then-all` are `cohort/s101` and `s102`, which have not passed 10% of the hidden pairs by 160,000.

6. `c24` leaves before 5,000 updates and has half of its scores in the clock's shape at 10,000, on both seeds.
7. The time to leave grows with `C`: `c48` before 5,000, `c72` before 10,000, `c88` before 20,000. All of `C` ≥ 12 have a clock of more than
   half of the scores at the end and more than half of the hidden pairs.
8. `c3`: less than half of its hidden pairs. (Three permutations are a cheap table.) No expectation for `c6`.
9. `x24` leaves later than 5,000 updates, as nothing hints at the division.
10. `h0` never leaves in 50,000 updates, on all three seeds.
11. `c24-then-all` passes 90% of the hidden pairs within 10,000 updates of the change, on both seeds.

## Third stage, written after `c72`, `c88` and `t90`, before any other run

`c72` leaves at 18,750 and 19,500, so prediction 7 has failed for it: no sooner than the cohort. But at the very report at which it leaves, half of its scores
are the clock's shape, and so it is with one `c88`. The other `c88` goes by rote. So leaving out values of `c` need not shorten the
standstill; it seems to choose the **road**, straight to the clock.

If it is the hint and not the smaller table that does it, then nothing need be left out. `often24` trains on the plain recipe's triples, all 97 values of
`c`, 500 pairs hidden, but draws the 24 values of `c` that `c24` keeps ten times as often as the other 73. Then `(a, b)` alone is worth 0.59 nats, between
`c48` and `c72`. And `c94` leaves out 3 values, worth 0.03 nats, less than the 0.05 that the hidden pairs hint.

The limits of `t5`, `t12` and `h7057-t12` are lowered from 80,000 to 50,000 to pay for these runs, before any of the three has started: `h4704-t25` was as it stayed by 16,000.

| Cell | Limit | Seeds |
| --- | ---: | --- |
| `often24` | 30,000 | 101, 102, 103 |
| `c94` | 40,000 | 101, 102 |

12. `often24` leaves before 10,000 updates, with half of its scores in the clock's shape within 2,000 more, and answers more than half of the hidden pairs at
    30,000, on all three seeds. The cohort's `s101` to `s103` leave at 27,750, 16,750 and 13,500 and answer less than 10% of them at 160,000.
13. `c94` takes the road of the cohort: less than half of its scores in the shape at 40,000.

### A reading of the weights, foretold before it was made

If a run on fewer values of `c` begins its clock as the function `1_S(q − x)`, then the waves of the clock are those of the set `S`: wave `k` pays in proportion to
`|p̂(k)|²`, `p` the share of the windows with each `c`. `why data-size waves` compares the clock's power by wave with that. 14. In the runs on `c24`, `c72` and `c88` that
have a clock, the four largest waves of it at its first saved model have a mean rank below 16 among the 48 of `|p̂(k)|²`, where chance gives 24.5 ± 6.7.

## Fourth stage, written after `t5`, `t12`, `t25` and `h7057-t12` of seed 100

All four go by rote and stay there, `t25` too, against prediction 1. So the number of triples matters up to more than a quarter of the table.
But `h7057-t12` and `c24` have the same number of triples, of pairs and of triples a pair, and the one learns nothing but its triples while the other has a clock at
2,750. If that holds on more seeds, there is no threshold in any of the three numbers alone.

| Cell | Limit | Seeds |
| --- | ---: | --- |
| `h7057-t12` again | 20,000 | 101, 102 |
| `t25` again | 45,000 | 101, 102 |
| `t37`: 338,724 triples (37.5%), 500 hidden pairs | 40,000 | 101, 102 |

15. `h7057-t12`: less than 10% of the held-out triples on both, at least 60% of the seen ones.
16. `t25`: neither leaves; the seen triples end at 15 to 30%.
17. `t37`: both leave. I am not sure of this one.

15 and 16 held, both seeds each. `t37`: one leaves (12,250), one goes by rote, so 17 failed.

**A change to the second stage, before the runs it takes away had started.** The track `warmup` has run the plain recipe without hidden pairs on seeds
100 to 103 up to 45,000 updates (`runs/why/warmup/none-hidden`): none leaves, with the same training loss of 4.53 as `h0` here. That answers 10, and `h0` on seeds 101 to 103 is
dropped. Its updates go to more hidden pairs at the plain number of triples, where only their number changes:

| Cell | Triples | Hidden pairs | Pairs seen | Triples a pair | Limit | Seeds |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `h2000` | 451,632 | 2,000 | 7,409 | 61 | 40,000 | 101, 102 |
| `h4704-t50` | 451,584 | 4,704 | 4,705 | 96 | 40,000 | 101, 102 |

18. All four leave: half of the table is too much for the rote. (`h4704-t50` has no held-out triples of seen pairs; there more than 40% of the seen ones, 1.2 million bits, cannot be rote.)
19. None has a clock: less than 10% of the hidden pairs at 40,000. The hint of hidden pairs is a table, and a larger one makes for a table.
