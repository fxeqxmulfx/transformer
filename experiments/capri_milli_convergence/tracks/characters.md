# Which characters of `x` win, in which order, and what chooses them?

Track `characters`, corrected after a review. Program: `capri-milli-mixed why characters`, `../../capri_milli_mixed/src/why/characters.rs`. Runs: `runs/why/characters`, 1,765,000 updates before the review (17% over the budget of
1,500,000) and 295,000 after it. The predictions were committed before the runs or readings they speak of; their first wording is in the history of this file (d9a5a7d85 and later; after the review 363c85b34 and c3c36ce79). Failed ones are marked.

## Answer

1. **Characters are found at `c` first in about half of the seeds, and in time the network comes to read them from `b`.** When a fifth of the triples trained on are first answered, 17 of 32 seeds keep 0.95 or more of their right answers without the function of `x` at `b`, and 11 keep less than half
   (an intervention on the saved model, with a control of the same size). At update 50,000 it is 16 that keep less than half, at 160,000 it is 27. In two seeds, 115 and 122, `x` is made at `b` from the start, in additive waves.
2. **Character 48, "is `x` a square", leads first in 18 of 31 seeds**, and in 8 of 17 runs begun again with a small change; even chance is 1 in 48, but 48 is also the only character of order 2. The next ones come in families: beside 48 a pair `k` and
   `48 − k` (14 of 16; chance 0.08), otherwise twice or three times the first (11 of 13; chance 0.09).
3. **In an untouched run no single thing that we set chooses the winners.** With start, half and batches all kept, a push of one part in 10,000 on the rate changes them (5 seeds), and the strength in the first table does not foretell the first leader (0.52 ± 0.06, chance 0.5). Yet the three together are not nothing: over
   12 seeds begun again with a small change the tables agree by 0.22 ± 0.11 (different seeds −0.01), and one seed found the same two winners again. Taking 48 out of the first table does not keep it from leading (3 of 7).
4. **A character made strong enough in the table wins, and ends the standstill** (cause). At update 0 with 0.07 or more of the power of the rows it wins in 15 of 15 runs, with 0.05 in 0 of 10. A wave as strong through the same numbers in a random order does nothing (0 of 7), nor does noise (0 of 5).
5. **The same holds at update 10,000**: with 0.15 of the power 12 of 13, with 0.08 9 of 12, with 0.02 2 of 16. We had said that planting fails there because the weights have aged. That was wrong: our dose was seven times smaller than we thought.
6. **Characters 48, 32 and 24, of orders 2, 3 and 4, beat characters of order 96 planted as strongly in 26 of 29 races** (cause). Orders 8, 16 and 32 do not: 9 of 18. So it is not low order in general, and in untouched runs only 48 shows the advantage.

## What the review changed

Every objection was checked with our own program first; the counts came out.

| Claim before | Now |
| --- | --- |
| At the first good answers the quotient is read at `c` and not at `b` | **Withdrawn.** It rested on shares of variance with unlike denominators: at `b` the number `b` itself fills 0.4 to 0.995 of it. Taking `x` out of the state shows that 11 of 32 seeds need it there |
| Two that add up to 48: chance 1 in 46 | Wrong: 24 passes by itself. It is 0.06 for a set of two others and 0.08 over the sets found |
| R8, twice or three times: 0.42, failed | Two kinds were pooled: 3 of 18 runs led by 48, 11 of 13 led by others. The split was made after the data; in 6 new runs led by others it holds in 4 |
| Between 10,000 and 5,000 updates before the leader shows, the order of the batches turns the choice, and later not | Narrowed: from 10,000 before, any small push does it, one of the rate as much as another order. From 5,000 before, another order does not, but moments set to 0 still do in 3 of 8 |
| At update 10,000 planting fails, because the table and the other weights have aged | **Withdrawn**, see 5 above. C7 and C8 joined a table and a body that had never met and say nothing of age |
| Low order wins | Narrowed to 48, 32 and 24: orders 8, 16 and 32 were raced and are even |
| Plateaus at 1/3 and 1/4: by the score alone | Kept as a reading, on better evidence: the kind of the wrong answers |
| A preference for low order is new here | The taste for 48 is not: `capri_micro_v2/waves/causes.md` has it |
| Hypothesis B: `x` at `c` and not at `b` in 31 of 32 seeds | Withdrawn with the first claim |

Not accepted, or not in full:

1. *That a character wins at 10,000 as at the start when it has the same share of the whole rows.* That explains C3, but it is not the whole measure: an aged table with 0.022 of its power in the character, in a fresh body, wins 3 of 5, where a fresh table with 0.04 to 0.05 wins 0 of 10.
   And 9 of 12 against 10 of 10 at 0.08 (Fisher 0.22) leaves room for a small price of age.
2. *That in 11 seeds the answers need `x` at `b`, seed 100 among them.* Taken out, 0.34 of its answers are left; with the function of another quotient in its place, 0.67. So much of its loss is that of a disturbed state. By the exchange it is 12 seeds with less than half: 117 (0.44) and 119 (0.48) for 100.
   Ten seeds are below half by both.
3. *That the effect of start, half and order is unmeasured.* One at a time it is. Together it is measured now, by the 17 runs of answer 3.

## Words

A *character* `k`, 1 to 48, is `exp(2πi · k · log₅ x / 96)` with its mirror `96 − k`; its order is `96 / gcd(k, 96)`. A state is read by its mean over the windows with one quotient `x ≠ 0`, and by the shares of the power of that
function in the 48 characters (an even spread gives each 0.021). A character *leads* with 0.20 or more, *winners* have 0.05 or more. At `b` the state before the last block is read; at `c` the one after the second block, at six fixed `c`, where
the function of `x` must also have 0.02 of the variance, twice what chance gives. `T` is the first saved reading with a leader at `c`, known to 2,500 updates. The *divisor* `g` is the greatest number that divides 96 and all winners: through them `x` and
`x · 5^(96/g)` look the same. *Standing* is the share of the other characters that one is stronger than in the table; 48, being real, has half the power of the others by chance and is counted twice.

The *dose* of a planted character is its share of all of the power of the 96 rows. The part common to all rows counts: it has 0.01 of the power at update 0 and 0.88 at 10,000. The first version left it out, and called 0.16 what is 0.02 of the rows that the network reads.

Chosen after seeing data: the marks 0.20 and 0.05 (after runs 100 to 102), the reading at `c` and its place (after 100, 101, 102 and 104), the floor 0.02 and the factor for 48 (after 100 to 110). After the review a planted character has also won if it leads first at `b`, with 0.02 of the variance there, while none leads at `c`:
that adds seed 105 twice, in the review's runs.

## Where the answers get `x`

The function of `x` is taken out of the states at `b` that `c` reads, in all blocks. *Beside*: the same function added in other channels, the control. *Another*: that of the quotient `x · 5^13` in its place. *`b` alone*: the states at `b` averaged over `a`. Shares of the right answers that are left, 32 seeds:

| | first with a fifth answered | 50,000 | 160,000 |
| --- | ---: | ---: | ---: |
| without: 0.95 or more, between, less than half (seeds) | 17, 4, 11 | 7, 9, 16 | 2, 3, 27 |
| foretold | 17, 4, 11 within 2: held | at least 14 below half: held | at least 26: held |
| another: less than half (seeds) | 12 | 19 | 26 |
| `b` alone: less than half (seeds) | 13 | 20 | 29 |
| beside: the least of any seed | 0.67 | 0.75 | 0.58 |

- In 115 and 122, 0.64 and 0.86 of the answers go over to the other quotient, and 0.94 and 1.00 are left when `c` cannot tell `a`: there `b` hands on the whole quotient. The leader 42 that seed 122 has at `c` does not carry its answers.
- *Shares of variance, a reading.* At the first good answers `x` has 0.87 of it at `c` in the median and 0.006 at `b`. Of the part that is no function of `a` alone or of `b` alone it has 0.94 and 0.08 (0.01 to 0.66). A small share at `b` does not mean that it is not used:
  in seed 125 it is 0.005 of the variance, and 0.19 of the answers are left without it.
- At `T` the strongest character at `b` is the leader at `c` in 28 of 31 seeds.

What sends a seed down one road or the other at the start is open.

## The 32 cohort runs (readings)

| First leader at `c` | 48 | multiples of 4: 4, 8, 12, 16, 20, 28 | multiples of 3: 27, 39, and of 6: 42 | divisor 1: 7, 11, 35, 43 | none |
| --- | ---: | ---: | ---: | ---: | ---: |
| runs | 18 | 6 | 3 | 4 | 1 |

`T` is 12,500 in 10 runs, 15,000 to 20,000 in 18, 25,000 to 27,500 in 3. Characters 24 and 32, which win planted races, lead first in 1 of the 21 runs here and in C1, C4 and C11 that 48 does not lead (even chance 0.9).

**Families.** Runs led by 48, the first set of winners with two others or more: two of them add up to 48 in 14 of 16; with the runs that 24 alone lets pass, 16 of 18. New runs led by 48: 4 of 4. Runs led by another: at `T + 5,000` the two strongest are twice or three times one another
in 11 of 13, in new runs 4 of 6. One rule may cover both, untested: `48 − k` is the product of `k` and 48, so new characters are products of those there.

| Standing of the first leader in the table | update 0 | `T − 10,000` | `T − 7,500` | `T − 5,000` | `T − 2,500` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 31 runs (21 at `T − 10,000`) | 0.52 ± 0.06 | 0.71 ± 0.07 | 0.67 ± 0.06 | 0.79 ± 0.04 | 0.98 ± 0.01 |

| The table's shares against those of update 0 | 1,000 | 2,000 | 5,000 | 7,500 | 10,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| correlation over characters 1 to 47, 32 runs | 0.92 | 0.77 | 0.22 ± 0.02 | 0.04 ± 0.03 | 0.01 ± 0.03 |

An untouched table is forgotten soon after the warmup ends (4,410). The error at update 0 still allows a standing of 0.64, a weak effect. The track [`foretelling`](foretelling.md) took the coming winner's part out of the table at 10,000: it then leads in 3 of 12 seeds, against 9 of 12 without another's part.

**Plateaus.** In run 101 (35,000 to 100,000) only multiples of 3 have won and 0.97 to 1.00 of the wrong answers are the right quotient times a cube root of one, where chance gives 0.02. In run 102 (20,000 to 60,000), with multiples of 4, 0.97 to 0.99 are off by a factor of an order that divides 4 (chance 0.03). At 50,000 the same holds for
108 and 118 (order 4: 0.97, 0.99), 106 and 127 (order 8: 1.00, 0.99; chance 0.07), 125 and 129 (order 2: 0.94, 0.94; chance 0.01). It is a statement on plateaus: over all readings with a divisor above 1 the score passes `1/g + 0.12` in 205 of 391.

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
| R7. at 0.2 answered `x` is at `c` (0.5 or more) and not at `b` (0.02 or less) in at least 80% of runs 107 to 131 | 12 of 25 | **failed**, and a poor question: see *Where* |
| R8. the two strongest at `T + 5,000` are twice or three times one another in at least 50% | 0.42 ± 0.10 (chance 0.09) | **failed** |
| R9. 48 first in at least 8 of runs 117 to 131 | 7 | **failed** by one |
| R9. two winners with sum 48 in at least 80% of those | 6 of 7 | held |

## The interventions (causes)

**C1 and C11, begun again with a small change**, everything else kept. C1: the rate 0.010001, seeds 100 to 104 (cut from 8 before the start). C4's noise moves the first rows by 0.25 to 0.27 of their length, same seeds. C11: character 48 taken out of the first table, seeds 105 to 111, the rows moved by 0.09 to 0.11.

| Against the untouched run | the push | the noise | without 48 |
| --- | ---: | ---: | ---: |
| 48 leads first | 1 of 5 | 4 of 5 | 3 of 7 (foretold 2 to 6: held) |
| the same first leader, pairs with one in both by 20,000 | 1 of 3 | 1 of 4 | 3 of 6 (foretold at most 4 of 7: held) |
| winning at 20,000 (different seeds) | 0.16 ± 0.20 (−0.04) | 0.22 ± 0.26 (0.16) | 0.48 ± 0.17 (0.19) (foretold at most 0.25: **failed**) |
| shares of the table at 20,000, characters 1 to 47 | −0.01 ± 0.02 | 0.14 ± 0.16 | 0.33 ± 0.17 |

At 30,000 the pushed runs agree in winning by 0.07 ± 0.07 (−0.05 to 0.23; foretold at most 0.35: held) and have the untouched run's first leader in 1 of 5; run 100 answers 0.89 there against 0.11. The agreement of the tables over all 17 runs is 0.17, a chance of 0.0006 when seeds are
matched at random. It lies in a few seeds: 1.00 in 109, which finds 35 and 26 both times, 0.85 in 105, 0.44 in 108, 0.1 or less in size in six of the 12. Noise and removal change the start as well, so the three together may hold somewhat more than the 0.22 a seed.

The arms `--start`, `--split` and `--order` were not run one at a time (a rule set before C1). `foretelling` has the last: other batches from update 0 leave an agreement of the leading character of 0.07 [−0.40, 0.53] beyond chance.

**C2, when is it chosen?** Seeds 100 to 107, trained on from saved weights with the moments at 0, to `T + 2,500`.

| Agreement of winning (pairs in which both have winners) | from `T − 10,000` | from `T − 5,000` | from `T − 2,500` |
| --- | ---: | ---: | ---: |
| another order against the untouched run | 0.01 ± 0.06 (6) | 0.50 ± 0.19 (6) | 0.89 ± 0.09 (8) |
| foretold | 0.2 | 0.4 | 0.6 |
| the run's own order against the untouched run (moments 0) | 0.44 ± 0.17 (5) | 0.46 ± 0.16 (8) | 0.84 ± 0.09 (8) |
| foretold | added later | 0.5 | 0.7 |
| the two orders against one another | 0.21 ± 0.12 (3) | 0.97 ± 0.03 (6) | 0.86 ± 0.09 (8) |

From `T − 10,000` on the review also pushed the rate by 1/10,000 with the run's own order (seeds 100, 101, 103, 104, 106): the table then agrees with the restarted run by 0.16 ± 0.07, for another order it is 0.29 ± 0.10 on the same seeds. So nothing is special about the batches there.
From `T − 5,000` on two orders give the same winners, while the restart alone gives another first leader in 3 of 8. The same first leader from `T − 2,500`: 8 of 8 in both arms.

**C3 to C5 and C9, planting.** One character's part of the table multiplied and the rows brought back to their length. Noise moves the rows as far. *Shuffled*: the same change with the numbers in a random order, a wave as large and as concentrated that is no character.

| Start | Dose | Planted one leads first | foretold |
| --- | ---: | ---: | --- |
| 0 | 0.14 to 0.17 (times 3) | **5 of 5**, by 2,500 to 5,000 | at most 2: **failed** |
| 0 | 0.07 to 0.08 (times 2) | 5 of 5, by 5,000 to 7,500; the review's seeds 108 to 112: 5 of 5 | at least 4: held |
| 0 | 0.04 to 0.05 (times 1.5) | 0 of 5 by 12,500; the review's 0 of 5 by 7,500 | at most 2: held |
| 0 | noise as large as times 3 | 0 of 5; others lead at 15,000 to 30,000 | 0: held |
| 0 | shuffled, times 3 | the review's 0 of 5; ours, seeds 108 and 109 (C12), 0 of 2, 0.021 answered at 7,500 | 0 of 2, at most 0.06: held |
| 10,000 | 0.02 (times 3), divisor 1; 3 or 4 | 1 of 8; 1 of 8 | at least 6 each: **failed** |
| 10,000 | 0.05 | 2 of 5 | at least 4: **failed** |
| 10,000 | 0.08 | the review's 5 of 7; ours, seeds 108 to 112, 4 of 5 | 3 to 5: held |
| 10,000 | 0.15 | the review's 7 of 8; ours, seeds 108 to 112, **5 of 5** | at least 4: held |
| 10,000 | noise as large as 0.02, as 0.15 | 0 of 8; the review's 0 of 5 | at most 1: held |

With times 3 at update 0, 0.36 to 0.42 of the triples trained on are answered at update 5,000, where the untouched and the noisy runs have 0.02 and no leader before 12,500 to 30,000. Planted at 10,000 with 0.15, 0.31 to 0.56 are answered at 15,000. In seed 109 with 0.08 its natural leader 35 comes first, and by 15,000 the planted
19 has its place. Of the review's wins seed 105 leads at `b`, once at each of the two doses. The score's part of C3 (0.6 with divisor 1, `1/g` otherwise) was not tested, as that dose did not take.

**C7 and C8**, seeds 100 to 104, 5,000 updates, the dose times 3. Fresh weights at the peak rate win 5 of 5 (foretold at most 2: **failed**), so the rate is not what stops a planted character. Aged weights at the warmup rate, dose 0.02: 1 of 5 (at least 4: **failed**). A fresh table in an aged body: 3 of 5
(at least 4: **failed**); an aged table in a fresh body, dose 0.022: 3 of 5 (at most 1: **failed**). The last two are models that no training made.

**C6 and C10, races.** Two characters in one first table, each with a dose of 0.10, seeds 100 to 105, to 10,000 (C6) and 5,000 (C10) updates; the rival has order 96, the same in all races of a seed.

| Order (characters) | 2 (48) | 3 (32) | 4 (24) | 8 (12, 36) | 16 (6, 18, 30, 42) | 32 (3, 9, 15, 21, 27, 33) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| leads first | 6 of 6 | 6 of 6 | 4 of 6 | 3 of 6 | 2 of 6 | 4 of 6 |
| foretold | at least 5: held | 2 to 4: **failed** | 2 to 4: held | at least 4: **failed** | 2 to 4: held | 2 to 4: held |
| the review, seeds 106 to 111, other rivals | | 5 of 6 | 5 of 5 (one without a leader) | | | |

Orders 2 to 4 win 26 of 29, orders 8 to 32 win 9 of 18 (Fisher 0.005; on our own seeds 16 and 9 of 18, 0.03). In the review's races of 48 with 0.05 against 0.10, equal strength for each direction, it still leads first in 6 of 6. It is about coming first and not about staying: in run 101 of those the
rival 17 is the stronger one by 5,000. Each of the orders 2, 3 and 4 has one character, so that here order and character cannot be told apart.

I had expected that only being real counts, since the score wanted, `χ(q − c)`, is of one size for every `k`; order 3 refutes that. *Guess, untested:* the bends of the network make multiples of a character, and those of order 2, 3 and 4 fall back on it at once (`χ² = χ̄` for order 3, `χ³ = χ` for order 2,
`χ³ = χ̄` for order 4). That order 8 has no advantage fits; the size of the multiples was not measured.

## What carries over from plain `a / b` (`capri_micro_v2/waves`)

| There, one block, 3,000 updates at the rate 0.001 | Here |
| --- | --- |
| the strength in the first table foretells the winners (0.84 of the pairs) | does not: 0.52 ± 0.06 |
| times 1.2 in the table: 56 of 64 win | times 1.5: 0 of 10; times 2: 10 of 10. A least size |
| the start decides half, the half together with it a quarter, the order 0.05 to 0.2 | the three together about a fifth (0.22 ± 0.11 of the table's shares, 12 seeds) |
| a rate larger by 1/1000 moves a share of the rows by 6.9e-4 | by 1/10,000 it changes the winners |
| 48 is "a taste common to all networks", the others are even | 48 again, more strongly; planted, 32 and 24 have an advantage too |
| winners keep others out | the first one brings its family: multiples, and `48 − k` beside `k` |

## Limits

- One recipe, one shape. The interventions have 5 to 13 seeds an arm, all from 100 to 112.
- The reading is a mean over the windows of a quotient at one place in the stream. *Where the answers get `x`* changes the states of a trained model; it says what that model uses, not how training came to it.
- The least size lies between 0.05 and 0.07 of the rows at update 0, with nothing else in the table as strong. What else besides the share decides, as in the aged table in a fresh body, is open.
- Open too: why orders 2, 3 and 4 win races; what carries the choice before the table shows it; whether which character wins sets the plateau, which planting one of divisor 3 or 4 at a dose of 0.10 would test.

## Commands

```sh
P="target/release/capri-milli-mixed"; O=runs/why/characters; R="recipe --trainer fused --layers 4 --batch 2048 --epochs 2000 --decay 1e-2 --hide-pairs 500 --hold 2 1"
$P why characters read $O/at-both/cohort-s100.jsonl runs/why/cohort/s100        # each run; about 1.3 s a model on 6 threads
$P why characters needs first runs/why/cohort/s1*                               # which answers need x at b, and the kind of the wrong ones; or an update; 10 s a model
$P why characters census c $O/at-both cohort                                    # first leaders, standings, families; b, or any place
$P why characters roads $O/at-both cohort runs/why/cohort                       # where x is, table stages
$P why characters story c $O/at-both/cohort-s101.jsonl                          # one run, all readings
$P why characters plant runs/why/cohort/s100:0 $O/planted/first-s100 3 1        # times 3; `noise 100` or `shuffled 1` after it: the controls
$P why characters plant runs/why/cohort/s108:10000 $O/planted/whole15-s108 whole:0.15 5        # a dose; share:0.1 1,48: a race; 0 48: taken out
$P $R --seed 100 --from $O/planted/first-s100:0 --stop-at 30000 --save-every 2500 --save $O/first-s100
$P $R --seed 100 --order 1100 --from runs/why/cohort/s100:10000 --stop-at 17500 --save $O/other5000-s100     # C2
$P why characters compare c 20000 $O/at-both cohort push,firstnoise,removed     # arms against one, a seed against itself and others
cargo test --release why::characters
```

Each run's own command is in its `command.txt`; `runs/why/characters/after-review.sh` made C9 to C12, `planted/plants*.txt` has the doses, and `review/` the review's runs, whose readings `census` takes from `review/lines`. C7 and C8 start from files put together of the first 97 · 128 weights, the table, of one model and the rest
of another, named by the update that the schedule should begin at. Checks: the spectra on a pure character and a pure wave; the fast forward pass against `model::trace`; the function of `x` and the parts of the variance on states made of known ones; the spectra and shares of `x` against the recorded `analyze` of seed 0, equal
to 6 digits; an untouched run of mine equal to the cohort's bit for bit at update 2,000; the planted tables of before the review made again bit for bit.
