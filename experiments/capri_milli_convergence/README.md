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
- [`cooldown`](tracks/cooldown.md): from the weights after 400,000 updates, 1,000 updates at a tenth of the rate leave 2.0 wrong
  answers on the mean, summed over the ten seeds with 41,058 seen triples each, and 1,281 at the unchanged one. A model of the
  noise near a minimum, with proofs, has this, and that a hundredth of the rate is slower, if all margins at the minimum are
  taken to be alike. The model then also has no wrong answer at the end, as is the case and was known before, but ends the wrong
  answers 5,000 to 22,500 updates too soon. Without this assumption the last number may be anything from 0 to nearly the one
  after 400,000 updates. With the margins of the file and the spreads of a linear theory the model has far too many wrong after
  400,000 updates.
