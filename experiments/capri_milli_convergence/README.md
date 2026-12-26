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

- [`units-and-waves`](tracks/units-and-waves.md): in a network that multiplies its inputs, a first-layer unit that serves its waves well holds mostly
  characters that agree at their ratios, with an explicit share. In 12 such networks with complex weights, trained from random starts, the bound that is read off the weights
  leaves at most 8% outside of one character with 20 or 97 units in the second layer, and says nothing in two of four with 8. For real weights it says nothing
  after 6,000 steps modulo 97, though the units do hold one character with its conjugate there. Most units of the
  recorded transformers are no such products, and the theorems do not speak of them. Still the characters at `b` go with the waves of the own clock a little more than with those of other
  networks, in 19 seeds and again in ten others, and already before the hidden pairs are right.
- [`stays-right`](tracks/stays-right.md): the theorems that keep right answers right do not explain these runs. Three of the
  ten seeds meet their condition, after the last update. In the one run that meets it earlier, answers were lost afterwards.
