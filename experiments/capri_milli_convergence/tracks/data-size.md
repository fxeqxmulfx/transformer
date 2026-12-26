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
