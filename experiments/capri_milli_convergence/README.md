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

- [`price-by-height`](tracks/price-by-height.md): what a layer of product units pays by how much of a clock it has. The price falls as
  the clock in it grows, with real weights as far as nine tenths and a half of the clock. With complex weights one wrong answer at a
  hidden pair already costs more than the clock. With real weights that is open; a search over all ten splits speaks for it. While most
  hidden pairs are wrong, some seen pair is wrong too, so bounds for a lead at every seen pair say nothing of the recorded networks. By
  the lifts alone a layer of product units that lifts the answers as they do is dearer than a clock in nine of ten files, by at least 0.2 to
  1.3 percent. But the network is no such layer.
- [`stays-right`](tracks/stays-right.md): the theorems that keep right answers right do not explain these runs. Three of the
  ten seeds meet their condition, after the last update. In the one run that meets it earlier, answers were lost afterwards.
