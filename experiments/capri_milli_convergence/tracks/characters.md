# Which characters of `x` win, in which order, and what chooses them?

Track `characters`. Program: `capri-milli-mixed why characters`, `../../capri_milli_mixed/src/why/characters.rs`. Runs: `runs/why/characters`, 1,765,000 updates (17% over the
budget of 1,500,000). The predictions were committed before the runs or readings they speak of; their first wording is in the history of this file (d9a5a7d85 and the commits after it). Failed ones are marked.

## Answer

1. **They win at `c` first, not at `b`** (reading, 32 seeds). When a fifth of the triples trained on are first answered, `x` has 0.87 of the variance at `c` in the median (0.5 or more in 29 of 32), and 0.008 at `b`
   (0 to 0.15). At `b` it grows later: 0.05 at update 50,000, 0.18 at 100,000, 0.23 at 160,000. One run, 115, has no character leading at `c`: `x` is in additive waves at `b` from its first good answers, and it has no table stage.
2. **Character 48, "is `x` a square", comes first in 18 of the 31 others**, where even chance gives 0.6. The next come in families: multiples of the first (28, 40 = 96 − 2·28, 12), or beside 48 two whose sum is
   48 (17 and 31, 19 and 29, 20 and 28; in 16 of 18 runs; for two drawn evenly, 1 in 46).
3. **In an untouched run the start, the half and the batches together do not fix the choice.** With all three kept, a push of one part in 10,000 on the rate changes winners, exit and score (cause, 5 seeds). The first table does not foretell the first leader (standing 0.52 ± 0.06, chance
   0.5). The choice falls between 10,000 and 5,000 updates before the leader shows: then the order of the batches still turns it, after that it does not (cause, 8 seeds).
4. **The first table chooses if a character is made strong enough in it** (cause). Times 2 wins in 5 of 5, times 3 in 5 of 5, times 1.5 in 0 of 5, noise of the same size in 0 of 5. And the standstill is gone: 0.36 to 0.42 of the triples
   trained on are answered at update 5,000, where the untouched and the noisy runs have 0.02 and no leader before 12,500 to 30,000.
5. **At update 10,000 the same planting fails**, 2 of 16. That is the age of the weights and not the rate, and it is in the table and in the rest alike (cause, 5 seeds an arm).
6. **The order of the character counts** (cause). Of two characters planted with equal strength in one table, order 2 beats order 96 in 6 of 6, order 3 in 6 of 6, order 4 in 4 of 6.

## Words

A *character* `k`, 1 to 48, is `exp(2πi · k · log₅ x / 96)` with its mirror `96 − k`; its order is `96 / gcd(k, 96)`. A state is read by its mean over the windows with one quotient `x ≠ 0`, and by the shares of the power of that
function in the 48 characters (an even spread gives each 0.021). A character *leads* with 0.20 or more, *winners* have 0.05 or more. At `b` the state before the last block is read; at `c` the one after the second block, at six fixed `c`, where
the function of `x` must also have 0.02 of the variance, twice what chance gives. `T` is the first saved reading with a leader at `c`. The *divisor* `g` is the greatest number that divides 96 and all winners: through them `x` and
`x · 5^(96/g)` look the same. *Standing* is the share of the other characters that one is stronger than in the table; 48, being real, has half the power of the others by chance and is counted twice.

Chosen after seeing data: the marks 0.20 and 0.05 (after runs 100 to 102), the reading at `c` and its place (after 100, 101, 102 and 104), the floor 0.02 and the factor for 48 (after 100 to 110).

## The 32 cohort runs (readings)

| First leader at `c` | 48 | multiples of 4: 4, 8, 12, 16, 20, 28 | multiples of 3: 27, 39, and of 6: 42 | divisor 1: 7, 11, 35, 43 | none |
| --- | ---: | ---: | ---: | ---: | ---: |
| runs | 18 | 6 | 3 | 4 | 1 |

`T` is 12,500 in 10 runs, 15,000 to 20,000 in 18, 25,000 to 27,500 in 3. Without 48, 6 of 13 are multiples of 4, where even chance gives 3.0: too few runs to say more.

| Standing of the first leader in the table | update 0 | `T − 10,000` | `T − 7,500` | `T − 5,000` | `T − 2,500` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 31 runs (21 at `T − 10,000`) | 0.52 ± 0.06 | 0.71 ± 0.07 | 0.67 ± 0.06 | 0.79 ± 0.04 | 0.98 ± 0.01 |

| The table's shares against those of update 0 | 1,000 | 2,000 | 5,000 | 7,500 | 10,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| correlation over characters 1 to 47, 32 runs | 0.92 | 0.77 | 0.22 ± 0.02 | 0.04 ± 0.03 | 0.01 ± 0.03 |

So the first table is forgotten when the warmup ends (4,410). In the same updates the rows of the numbers become alike: their mean has 0.01 of their power at 0, 0.12 to 0.17 at 2,000, 0.87 to 0.92 at 5,000, and less again as
characters come (0.09 to 0.68 at 100,000; 8 runs).

**The score climbs by divisors, in some runs plainly.** Run 101 has only multiples of 3 from 35,000 to 100,000 and answers 0.36 to 0.43 (1/3); run 102 only multiples of 4 from 20,000 to 60,000 and answers 0.27 to 0.32 (1/4). As a rule for
all readings it fails (R3): a new character counts for the score before it passes the mark of 0.05.

| Foretold for the runs not yet read | Came | |
| --- | --- | --- |
| R1. a leader at `b` in at least 24 of 29 (runs 103 to 131) | 27 | held |
| R1. at 160,000 a wave in its place in 6 to 15 of 29, as in 4 of the 10 recorded runs at their end | 2 (and 5 with neither) | **failed** |
| R2. the first is of order 8 or less in at least 10 of 29 (chance 3.6) | 18 at `c`, 16 at `b`; all but two are 48 | held |
| R3. first winners with `g > 1` in at least 60% | 22 of 28 | held |
| R3. at most `1/g + 0.12` answered in at least 85% of the readings with `g ≥ 2` | 155 of 347 at `c`, 143 of 190 at `b` | **failed** |
| R4. standing in the first table 0.5 ± 0.1, in the last before 0.7 or more | 0.51 ± 0.06, 0.98 ± 0.01 | held |
| R5. table against the first one: at least 0.5 at 2,000, at most 0.2 at 5,000, 0.1 at 10,000 | 0.77, 0.22, 0.01 | the second **failed**, narrowly |
| R6. a leader at `b` at 50,000 goes with a table stage, none with none, in at least 85% | 25 of 29 | held |
| R7. at 0.2 answered `x` is at `c` (0.5 or more) and not at `b` (0.02 or less) in at least 80% of runs 107 to 131 | 12 of 25 | **failed**: `b` often has 0.04 to 0.15 by then |
| R8. the two strongest at `T + 5,000` are twice or three times one another in at least 50% | 0.42 ± 0.10 (chance 0.09) | **failed** |
| R9. 48 first in at least 8 of runs 117 to 131 | 7 | **failed** by one |
| R9. two winners with sum 48 in at least 80% of those | 6 of 7 | held |

## The interventions (causes)

Seeds are taken as they come. A run counts as won by the planted character if that one leads first at `c`.

**C1, a tiny push:** the rate 0.010001, seeds 100 to 104 (cut from 8 before the start), to 30,000. Winning correlates with that of the untouched run by 0.07 ± 0.07 (−0.05 to 0.23), different seeds −0.01. First leaders 48, 18, 21, 32, 31 against 48, 48, 28, 27, 43.
At 30,000 run 100 answers 0.89 against 0.11, run 103 0.07 against 0.38. *Foretold:* 0.35 or less: held. By the rule set before, the arms `--start`, `--split` and `--order` from update 0 were not run: they could not agree more than this.

**C2, when is it chosen?** Seeds 100 to 107, trained on from saved weights with the moments at 0, to `T + 2,500`.

| Agreement of winning (pairs in which both have winners) | from `T − 10,000` | from `T − 5,000` | from `T − 2,500` |
| --- | ---: | ---: | ---: |
| another order against the untouched run | 0.01 ± 0.06 (6) | 0.50 ± 0.19 (6) | 0.89 ± 0.09 (8) |
| foretold | 0.2 | 0.4 | 0.6 |
| the run's own order against the untouched run (moments 0) | 0.44 ± 0.17 (5) | 0.46 ± 0.16 (8) | 0.84 ± 0.09 (8) |
| foretold | added later | 0.5 | 0.7 |
| the two orders against one another | 0.21 ± 0.12 (3) | 0.97 ± 0.03 (6) | 0.86 ± 0.09 (8) |

The same first leader from `T − 2,500`: 8 of 8 in both arms. So 5,000 updates before it shows the choice is in the weights, not in the batches to come; only the kick of the restart still turns half of the runs. At 10,000 before, most of it is open
(foretold for the two orders: 0.3 or less, held; only 3 pairs have winners, but the shares of the table agree by 0.34 ± 0.09).

**C3 and C4, planting.** One character's part of the table times 3 and the rows brought back to their length. The noise moves the rows as far.

| Start | Arm | share of the table's power (common part left out) | Planted one leads first | foretold |
| --- | --- | ---: | ---: | --- |
| 0 | times 3, divisor 1 | 0.14 to 0.17 | **5 of 5**, by 2,500 to 5,000 | at most 2: **failed** |
| 0 | noise | 0.02 | 0 of 5; others lead at 15,000 to 30,000 | 0: held |
| 0 | times 2 (C5) | 0.07 to 0.08 | 5 of 5, by 5,000 to 7,500 | at least 4: held |
| 0 | times 1.5 (C5) | 0.04 to 0.05 | 0 of 5 by 12,500 | at most 2: held |
| 10,000 | times 3, divisor 1 | 0.14 to 0.16 | 1 of 8 | at least 6: **failed** |
| 10,000 | times 3, divisor 3 or 4 | 0.13 to 0.19 | 1 of 8 | at least 6: **failed** |
| 10,000 | noise | 0.02 | 0 of 8 | at most 1: held |

Times 1.5 grows at first (0.07 to 0.14 at 2,500) and is gone by 7,500: there is a least size. At 10,000 a planted character falls to 0.020 to 0.028 within 2,500 updates in 14 of 16, and the runs mostly keep the leader that they have with noise (5 of 6 pairs with
divisor 1). The planted runs of C3 get no leader sooner than those with noise: **failed**. The score's part of C3 (0.6 with divisor 1, `1/g` otherwise) was not tested, as the planting did not take.

**C7 and C8, why not at 10,000?** Seeds 100 to 104, 5,000 updates, times 3 unless said. *Won*: the planted one leads first.

| Table | Other weights | Schedule | Won | foretold |
| --- | --- | --- | ---: | --- |
| fresh | fresh | warmup | 5 of 5 | (C4) |
| fresh | fresh | peak rate | 5 of 5 | at most 2: **failed** |
| aged | aged | peak rate | 0 of 5 | (C3) |
| aged | aged | warmup | 1 of 5 | at least 4: **failed** |
| aged, share 0.30 | aged | peak rate | 2 of 5 | at least 4: **failed** |
| fresh | aged | peak rate | 3 of 5 | at least 4: **failed** |
| aged | fresh | peak rate | 3 of 5 | at most 1: **failed** |

So it is the age and not the rate. My next guess was that the table alone ages, by the common part: 0.88 of the rows' power at 10,000, so that 0.16 of the rest is 0.02 of the whole. That is not enough either, as the aged table wins 3 of 5
with fresh weights around it. Each half that is aged costs some wins, both cost all. With 5 runs an arm only the corners differ surely.

**C6, races.** Two characters in one first table, each at a share of 0.10, seeds 100 to 105, 10,000 updates; the rival has divisor 1.

| | order 2 (48) | order 3 (32) | order 4 (24) |
| --- | ---: | ---: | ---: |
| leads first at `c` | 6 of 6 | 6 of 6 | 4 of 6 |
| foretold | at least 5: held | 2 to 4: **failed** | 2 to 4: held |
| seen triples answered at 10,000 | 0.41 to 0.58 | 0.39 to 0.92 | 0.44 to 0.94 |

I had expected that only being real counts, since the score wanted, `χ(q − c)`, is of one size for every `k`. Orders 3 and 4 together win 10 of 12 (0.04 by a coin, both sides). *Guess, untested:* the bends of the network make multiples of
a character, and those of a low order fall back on itself (`χ² = χ̄` for order 3, `χ³ = χ` for order 2, `χ³ = χ̄` for order 4). For 48 the race is not quite even: its share lies in one direction and not in two.

## What carries over from plain `a / b` (`capri_micro_v2/waves`)

| There, one block, 3,000 updates at the rate 0.001 | Here |
| --- | --- |
| the strength in the first table foretells the winners (0.84 of the pairs) | does not: 0.52 ± 0.06 |
| times 1.2 in the table: 56 of 64 win | times 1.5: 0 of 5; times 2: 5 of 5. A least size, and only at the start |
| the start decides half, the half together with it a quarter, the order 0.05 to 0.2 | all three kept, a push of 0.0001 of the rate still changes the winners |
| no taste among frequencies of one divisor | not tested between them; between divisors low order wins |
| winners keep others out | the first one brings its family: multiples, and `48 − k` beside `k` |

## Limits

- One recipe, one shape. The interventions have 5 to 8 seeds an arm, all from 100 to 107, which are not special: their first leaders are 48 in 5 of 8.
- `T` is known to 2,500 updates. The reading is a mean over the windows of a quotient at one place in the stream; a character used elsewhere is missed.
- The training half and the first weights were not varied apart from one another (rule of C1). That a push of the rate changes all says that no single one of them fixes the choice, not that they do not shift its odds.
- That 48 leads so often was found on the first runs; runs 117 to 131, foretold, have it in 7 of 15.
- Why an aged table and aged other weights resist a planted character is open; so is what carries the choice between `T − 10,000` and `T − 5,000`, when the table hardly shows it.

## Commands

```sh
P="target/release/capri-milli-mixed"; O=runs/why/characters; R="recipe --trainer fused --layers 4 --batch 2048 --epochs 2000 --decay 1e-2 --hide-pairs 500 --hold 2 1"
$P why characters read $O/at-both/cohort-s100.jsonl runs/why/cohort/s100        # each run; about 1.3 s a model on 6 threads
$P why characters census c $O/at-both cohort                                    # first leaders, standings; b for the position of b
$P why characters roads $O/at-both cohort runs/why/cohort                       # where x is, table stages
$P why characters story c $O/at-both/cohort-s101.jsonl                          # one run, all readings
$P why characters plant runs/why/cohort/s100:0 $O/planted/first-s100 3 1        # times 3; `noise 100` after it: the control; share:0.1 1,48: a race
$P $R --seed 100 --from $O/planted/first-s100:0 --stop-at 30000 --save-every 2500 --save $O/first-s100
$P $R --seed 100 --order 1100 --from runs/why/cohort/s100:10000 --stop-at 17500 --save $O/other5000-s100     # C2
$P why characters compare c last $O/at-both again5000 other5000                 # two arms, a seed against itself and others
cargo test --release why::characters
```

Each run's own command is in its `command.txt`. C7 and C8 start from files put together of the first 97 · 128 weights, the table, of one model and the rest of another, named by the update that the schedule should begin at. Checks: the
spectra on a pure character and a pure wave; the fast forward pass against `model::trace`; the spectra and shares of `x` against the recorded `analyze` of seed 0, equal to 6 digits; an untouched run of mine equal to the cohort's bit for bit at update 2,000.

## After the review: design and predictions, before the runs

The review's own numbers are known (planting at update 10,000 at 0.15 of all power 6 of 8 at `c`, 7 of 8 with seed 105 at `b`; at 0.08, 4 and 5 of 7; without the function of `x` at `b` less than half of the first good answers in 11 of 32
seeds, and in 7 of 8 at update 160,000; race32 and race24 on new seeds 5 of 6 each). At most 300,000 updates. From here on a run counts as won by the character that leads first at `any` place: at `c`, or at `b` with 0.02 of the variance there if none leads at `c`.

- **C9, planting at 10,000 by the share of the whole rows** (`plant ... whole:S`), seeds 108 to 112, characters 5, 19, 23, 37, 41, to 15,000; 50,000 updates. Foretold: 0.15 wins at least 4 of 5; 0.08 wins 3 to 5 of 5. With two or less at 0.08 age costs
  something at an equal share: at update 0 that share won 10 of 10.
- **C10, races of the middle orders** at 0.10 each in the first table, seeds 100 to 105 and rivals 1, 17, 31, 47, 13, 29 of order 96 as in C6, to 5,000; 90,000 updates. Order 8: 36, 12, 36, 12, 12, 36. Order 16: 18, 30, 42, 18, 6, 30. Order 32: 9, 15, 21, 27, 33, 3 (none twice or three
  times its rival, or a rival's multiple). Foretold: order 8 leads first in 4 to 6 of 6, orders 16 and 32 in 2 to 4 of 6 each. The guess on multiples that fall back asks for a fall with the order; five or more of six at all three would say that any common divisor helps.
- **C11, character 48 taken out of the first table** (factor 0), seeds 105 to 111, to 20,000, saved every 2,500; 140,000 updates. In 41 runs that start from a table with it (31 of the cohort, 5 pushed, 5 with noise) it leads first in 23. Foretold: here in 2 to 6 of 7. None of 7 (0.003 by
  0.56 a run) would say that the first table has to have it. The winners at 20,000 agree with those of the untouched run by 0.25 or less, the first leader in at most 4 of 7. With the 5 pushed runs and the 5 with noise these are 17 pairs of runs with one start, one half and one order
  of the batches: their agreement is what the three explain *together*, so that no one of them can explain more. That stands in for the arms `--start`, `--split` and `--order`.
- **R10, does an answer need `x` at `b`?** (`needs`), all 32 seeds, at the first good answers, at 50,000 and at 160,000. Foretold: the review's counts at the first (17, 4, 11) come out within 2; without the function of `x` at `b` less than half are kept in at least 14 of 32 at 50,000 and at least
  26 of 32 at 160,000.
- **C12, a check of the review's control with our own program:** times 3 at update 0 on a wave through a random order of the numbers (`shuffled`), seeds 108 and 109, characters 5 and 19, to 7,500; 15,000 updates. Foretold: no leader and at most 0.06 of the triples trained on answered in either.
