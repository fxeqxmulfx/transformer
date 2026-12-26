# Why does training on (a / b + c) mod 97 end at right answers?

## Question

The network of [`capri_milli_mixed`](../capri_milli_mixed) is told nothing but answers of `q = (a / b + c) mod 97` on half
of the 903,264 triples. In all ten recorded seeds of one recipe it ends with every answer right, also for pairs
`(a / b, c)` that it never met. It stands still first, then learns the seen pairs, and later changes to a rule. Why does it
get there, what sets the times, and when does it fail?

[`task.md`](task.md) has what was known, the guesses written before any run, and the tracks. The notes of a track are
`tracks/<track>.md`, its program `capri-milli-mixed why <track>`.

## Runs

| Runs, under `../capri_milli_mixed/runs/why/` | Seeds | What differs |
| --- | --- | --- |
| `cohort/s100` to `s131` | 100–131 | the seed alone; rate 0.01, decay 0.01, 500 hidden pairs, stopped at 160,000 of 441,047 updates |

## What it found

The tracks are under way.

- [`stays-right`](tracks/stays-right.md): the theorems that keep right answers right do not explain these runs. Three of the
  ten seeds meet their condition, after the last update. In the one run that meets it earlier, answers were lost afterwards.
- [`leads-by-decay`](tracks/leads-by-decay.md): is a clock the layer of least weight decay when it only has to lead at the seen
  pairs, as the cross-entropy asks? For one operation with `a / b` given. With complex weights and every pair seen it is, and this
  is proved. With real weights it need not be: modulo 7 with one pair hidden a layer is cheaper than every clock and wrong at that
  pair, and this is proved too. At the orders 11 to 23 and 31, with the share of hidden pairs
  of the runs, a search found only clocks as the cheapest, and at 97 nothing cheaper than a known clock.
