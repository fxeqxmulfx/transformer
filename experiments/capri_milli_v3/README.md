# Capri-Milli v3: do more passes of the same blocks follow more hops?

## Question

A transformer of L blocks takes L steps in a row and no more. Run the same blocks R times and
it takes L R steps with the same parameters. N-Hop Lookup needs its steps in a row: the name that
one table gives is the key to the next. Does a looped Capri-Milli v2, trained at 1 to 5 passes,
follow longer chains when it runs more passes, also at 10, which it never trained at?

## The model

Capri-Milli v2 of [`capri_milli_v2`](../capri_milli_v2), whose blocks run in order, 1 to L, and then
again, R times in all:

```text
x ← x + γ(R) · RMSNorm(Out · attention(x))
x ← x + γ(R) · RMSNorm(Down · f(Up · x)),      γ(R) = 1/√(2 L R)
```

Every pass uses the same matrices, SSMax gains and LeRoPE offsets, so R adds no parameter. Every
write keeps its RMSNorm. The activation is

```text
f(x) = c · tanh(x/c) · σ(x),      c = 6.07676355567,
```

with σ the logistic function. Near 0 it is SiLU, x · σ(x), and it never reaches c. `--activation` names
another. At R = 1 and with SiLU this is v2.

The scale keeps the stream's size the same at every R. A normalized write has mean square 1, and
scaled it has γ(R)². A pass makes 2 L writes, R passes 2 L R. If the writes and the embedding point
in independent directions, the cross terms of the square vanish on average and the mean squares
add: the writes together add 2 L R · γ(R)² = 1 at any R. The normalized embedding starts the stream
at mean square 1, so under this model its RMS is √(1 + p/R) after pass p, and √2 at the end. The
real writes need not be independent, so the program logs the RMS after every pass beside that
number.

The classifier reads only the five rows of the tied table that belong to the letters A to E. The
model cannot output anything else, and it writes nothing before the letter: one forward pass, one
answer.

## The task

[N-Hop Lookup](../../stress_tests_for_gpt.md#n-hop-lookup) as Think Fast describes it
([§ D.25](https://arxiv.org/html/2606.07157v4)): N tables, a starting name, five lettered options.
A window with N = 2 reads

```text
Orrin C  Dorn E  Vesk A  Tarn D  Malk B
| Sage Orrin  Teal Vesk  Plum Dorn  Ecru Malk  Mauve Tarn
| Eve Plum  Tom Sage  Ivy Mauve  Zoe Ecru  Gus Teal
? Tom
```

and the answer, asked at the last name, is C: Tom, Sage, Orrin. Each name, letter and mark is one
token. The tables draw (N + 1) · 5 of 60 names, a new draw for every window. Table t maps five names
onto the five that table t + 1 looks up, by a random bijection, and prints its rows in random order.
The options are the whole last pool, rows and letters in random order, so nothing short of the
whole chain says more than 1/5.

What differs from the source:

- **The order of the parts.** The options and the last table stand first here, the starting name
  last. Attention is causal, so this lets every row of a table look up where it leads before the
  question is read. `--source-order` prints the tables from the first to the last and then the
  options, as the source does.
- The questions are generated, not Think Fast's own, which are available only from its authors.
- A table has 5 rows. The source's tables are longer, with keys that no chain reaches.
- There is no English prompt.

In training a window asks 10 questions about its tables, for 10 targets a window. In validation
and test it asks one, so every scored question has tables of its own, as in the source.

## The training

Every update draws R from 1 to 5, each as likely, and takes the loss after pass R only. A window has
0 to `bound` tables, each as likely. At 0 tables the starting name is itself among the options. The
bound starts at 0 and rises by one when the model, at 5 passes, answers 90% of 512 validation
questions of `bound` hops, asked every 250 updates.

A training question starts at any table of the window, 0 to N lookups from the options. Scoring always
starts at the first table, N lookups from them. `--first-starts` trains that way too.

## The activations

v3 takes `bounded-silu`, chosen after the runs below. On N-Hop Lookup it is level with SiLU, the function of v2,
and on the division at rate 0.003 it learns the rule sooner, on the one seed run. The runs do not
prove it better than SiLU.

The gated functions read two rows of `Up` for each unit, `g` and `u`, and
have fewer units to keep the parameters about equal.

| `--activation` | f | Units on N-Hop Lookup | Units on the division |
|---|---|---|---|
| `silu` | x · σ(x) | 512 | 128 |
| `squared` | 256 · max(0, tanh(x/16))² | 512 | 128 |
| `bounded-silu` | c · tanh(x/c) · σ(x), c = 6.07676355567 | 512 | 128 |
| `tied-swiglu` | x² · σ(x) | 512 | 128 |
| `capped-tied-swiglu` | (16 · tanh(x/16))² · σ(x) | 512 | 128 |
| `gated` | 256 · tanh(g/16) · tanh(u/16) · σ(g) | 341 | 85 |
| `gated-6` | 96 · tanh(g/6) · tanh(u/16) · σ(g) | 341 | 85 |

On the same seed the five functions of one input start from the same weights, and so do the two
gated ones.

### On N-Hop Lookup

```sh
build/capri_milli_v3 train --layers 2 --windows 64 --updates 30000 --rate 1e-3 --decay 0.01 \
    --seed 0 --save runs/cohort/v3-bounded-silu-decay0.01-seed0.f32 \
    | tee runs/cohort/v3-bounded-silu-decay0.01-seed0.log
```

The other functions are named by `--activation`, and the gated ones take `--feed-forward 341` too. The
runs of SiLU are `v3-decay0.01-seedS`, without its name. Each cell is the share of 40,960 fresh questions
answered at 5 passes / at 10 passes, 4,096 questions of each count of hops from 1 to 10. A guess
is right 1 time in 5. A model that follows up to 4 hops and guesses beyond answers
(4 + 6 · 1/5) / 10 = 52%.

| `--activation` | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|---|---|
| `silu` | 99.99 / 99.99 | 91.9 / 95.2 | 51.9 / 35.6 | 77.5 / 76.1 | 99.99 / 99.94 |
| `bounded-silu` | 99.98 / 99.97 | 92.1 / 98.9 | 99.97 / 99.99 | 91.3 / 92.8 | 52.3 / 49.1 |
| `gated-6` | 51.7 / 33.2 | 91.7 / 95.7 | 51.9 / 37.9 | 97.2 / 99.3 | 62.2 / 67.9 |
| `gated` | 52.1 / 53.7 | 51.9 / 74.1 | 52.3 / 42.6 | 99.99 / 99.98 | 90.9 / 93.4 |
| `squared` | 52.1 / 44.2 | 89.7 / 93.3 | 51.9 / 38.6 | 51.9 / 35.5 | 52.1 / 42.6 |
| `tied-swiglu` | not run | 80.9 / 79.2 | not run | not run | not run |
| `capped-tied-swiglu` | not run | 52.0 / 46.5 | not run | not run | not run |

**The seed decides much of the outcome.** Every one of the first five functions stands at 4 hops to the
end on some seed and gets past them on another: `silu` and `bounded-silu` stand there on one seed of
five, each on its own, `gated-6` on two, `gated` on three, `squared` on four. Five seeds do not tell
`silu` from `bounded-silu`.

**A rate three times as high does not free the stuck seed.** `bounded-silu` on seed 4 at rate 0.003 passes
4 hops at update 6,750 instead of 7,750 and stands there to the end, at 52.0 / 41.8.

**To stand at 4 hops is not to be lost.** `gated` on seed 4 stood there from update 3,250 to 17,750,
SiLU on seed 3 from 2,500 to 17,000, and both then learned more. The table says where 30,000
updates lead, not where the runs would end.

## The second task, (a / b + c) mod 97

`divide` trains the model at one pass on the task of
[`capri_milli_mixed`](../capri_milli_mixed): the 97 · 96 · 97 = 903,264 triples with a nonzero b,
shuffled by the seed and cut in two halves of 451,632, one to train on and one held out. Every run has
4 blocks, width 128, 4 heads, 2,048 windows an update, 100,000 updates and decay 0.01, on the
schedule of v2: 1% linear warmup, constant, 10% cosine cooldown.

```sh
build/capri_milli_v3 divide --layers 4 --feed-forward 128 --windows 2048 --updates 100000 \
    --rate 3e-3 --decay 1e-2 --seed 0 | tee runs/cohort/division/bounded-silu-rate0.003-seed0.log
build/capri_milli_v3 check-division     # triples, logits and gradient against those of v2
```

The gated functions take `--feed-forward 85`. The table gives the share of the whole held-out half
answered after the last update.

| `--activation` | Rate 0.01, seed 0 | Seed 1 | Seed 2 | Rate 0.003, seed 0 |
|---|---|---|---|---|
| `silu` | 100% | 15.9% | 1.7% | 90.3% |
| `bounded-silu` | 16.1% | 1.7% | 14.3% | 99.992% |
| `squared` | 1.7% | 18.1% | 10.9% | 99.70% |
| `gated` | 9.9% | 1.8% | 1.8% | 99.996% |
| `capped-tied-swiglu` | 2.5% | 1.8% | 1.8% | 99.14% |
| `gated-6` | 1.8% | 1.8% | 1.7% | 99.997% |
| `tied-swiglu` | 1.8% | 1.8% | 1.8% | 99.997% |

**At rate 0.01 the runs do not compare the functions.** One of the 21 solves the task. The other 20
stay near 2% until the cooldown. That is the score of a model that knows only that the answer is c
when a = 0, and guesses one of the 96 other answers elsewhere: 1/97 + 96/97 · 1/96 = 2/97 = 2.06%. Six of the
20 pass 4% in the cooldown, at update 95,000 to 97,000, and which functions they are changes with
the seed.

**At rate 0.003 all seven learn the rule on seed 0.** Six pass 99% of the held-out half; SiLU, the
one function that solved the seed at 0.01, is still climbing at the end. The updates at which the
first 16,384 held-out triples pass each share, read every 1,000 updates, and the wrong answers over all 451,632:

| `--activation` | 4% | 50% | 90% | 99% | Wrong at the end |
|---|---|---|---|---|---|
| `gated` | 15,000 | 33,000 | 40,000 | 47,000 | 19 |
| `tied-swiglu` | 17,000 | 27,000 | 44,000 | 94,000 | 16 |
| `gated-6` | 18,000 | 24,000 | 45,000 | 97,000 | 13 |
| `bounded-silu` | 12,000 | 24,000 | 56,000 | 96,000 | 38 |
| `capped-tied-swiglu` | 14,000 | 27,000 | 93,000 | 99,000 | 3,881 |
| `squared` | 23,000 | 78,000 | 94,000 | 98,000 | 1,352 |
| `silu` | 13,000 | 88,000 | 99,000 | never | 43,735 |

The initial weights are those of the runs at 0.01, so on this seed the rate alone makes the
difference. It is one seed: seed 0 at 0.01 says how little one seed tells of the order.

**The standstill of SiLU has no tested cause.** In `capri_milli_mixed`, ten seeds of ten pass 4% by
update 33,000 at the same peak rate and decay. Those runs last 441,047 updates, so their warmup takes 4,410
updates and not 1,000, and they hide 500 pairs (a / b, c) whole. A shorter warmup may be what stops
the runs here; no run has varied it alone.
