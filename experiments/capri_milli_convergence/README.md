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
- [`real-factors`](tracks/real-factors.md): for a product of two real matrices that is given the wave of the answer, almost every
  start with a small rate ends at right answers to the seen questions at the width 128 and the decay `10⁻⁴`, if whole pairs
  `(a / b, c)` are seen or hidden. At the width 2, which holds the table, an open set of starts ends at wrong ones. In sums of
  three-fold products wrong ends exist at every width. Nothing is proved at the decay 0.01 of the runs that hide pairs.
