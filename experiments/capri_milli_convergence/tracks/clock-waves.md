# Which waves does the clock end with, and what chooses them?

Track `clock-waves`. Program: `capri-milli-mixed why clock-waves`, `../../capri_milli_mixed/src/why/clock_waves.rs`.

Words: a *wave* `k` is a pair of frequencies `±k` of `Z/97`, 48 in all. It *wins* if it has 5% or more of the clock's power (an even share is 2.1%) in the last model read, at 441,047 for the
recorded seeds 0 to 9 and at 160,000 for the cohort 100 to 131. Of these 42 runs 29 have 90% of the hidden pairs right there, and only they have winners. A run *leaves by a rule* if 10% of the
hidden pairs come before 90% of the other held-out triples, else it *has a table stage*. ± is the standard error over seeds.

## Answer

- **How many, which.** 7.8 ± 0.3 waves win; 8.4 ± 0.3 in the 23 runs with a table stage, 5.7 ± 0.4 in the 6 that leave by a rule. No frequency is favoured that a second set of runs confirms. The task's symmetry says none can be.
- **When.** Slowly, in the table stage. How well the clock tells the later winners from the rest (0.5 by chance): 0.51 at the start, 0.66 when the run leaves the standstill, 0.87 at 90% of the held-out triples, 0.93 at the
  switch. Runs changed 9,500 to 15,750 updates before the switch keep 86% of the winners (chance 15%).
- **By what: not the first rows as they are drawn.** By update 10,000 the rows have forgotten how strong each wave was at first. **By the company at the switch:** with a table stage the leading waves stand in sums
  `k1 ± k2 ± k3 = 0` as often as chance has it until the switch, and after it in 13% as many. The waves that lose are the ones in sums, and sums are what the loss of a clock charges for. This is a reading.
- **Cause: planted waves can win, and they can take the table stage away.** Four random waves raised five times in the first rows still lead there at 30,000 in all six seeds (area 0.96 or more), and five of the six have 65 to 87% of the hidden pairs right by then. The same
  seeds untouched switch at 135,750 (one) or not by 160,000 (five).
- **What does that is not the waves but the few directions.** The same rows given to the numbers in a random order take the table stage from five of six too, with the hidden pairs some 13,000 updates later. The same power in 12 waves does it in one of six.
- **Late, neither the number nor the choice of waves moves the switch**: 12 runs with the rows' waves changed 9,500 to 15,750 updates before it switch within −750 and +1,250 updates of the untouched run.

## The task's symmetry (derived)

For `m ≠ 0` the map `(a, b, c, q) → (m a, b, m c, m q)` takes the table to itself and the wave `k` to `k / m`. The first rows are 97 independent draws of one law, and the halves, hidden pairs and batches are drawn evenly. So
the law of a run is the same after the map, and each frequency wins with one probability. Two things follow.

- An exact test for any link of the winners with something read earlier: multiply each run's winners by a random `m` and read again.
- *Which* characters of `x` there are at `b`, and how strong, cannot choose the waves: the map multiplies each character's part by a phase `χ(m)` and leaves its size, while the winners change. Only the phases against the table's rows can.

## Readings of the 42 runs

The clock is the mean score at each distance `q − s` over all 9,409 pairs `(x, c)`, from 4 of the 96 denominators of each. On the ten recorded last models its amplitudes are within 0.006 of
those that `analyze` gives over the whole table (they are 1.4 to 10). The rows' power is that of the normalized rows.

**Is a frequency favoured?** The chi-square of the 48 counts is 61.6 (47 degrees), and random multiples reach it with p = 0.010, so prediction 1 failed. It was 0.64 on the first ten runs and 0.13 to 0.21 on
the way. The two at the top, 4 and 41, won 11 times each where 4.7 are expected. Eight other runs (rate 0.003, decay 0.1, the seeds 0 to 9 that switch) are even (p = 0.58), and 4 and 41 win 1 and 2 there of 1.25 expected. I take it for chance.

**When** (area under the curve for the later winners; the last reading at or before each stage; in brackets the runs that have one, of the recorded seeds only every 50,000 updates):

| | update 0 (29) | 10,000 (19) | leaving the standstill (19) | 90% held out (21) | 10% of the hidden pairs (24) | 90% of them (26) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rows | 0.512 ± 0.018 | 0.490 ± 0.025 | 0.658 ± 0.031 | 0.849 ± 0.019 | 0.935 ± 0.012 | 0.962 ± 0.007 |
| clock | 0.513 ± 0.022 | 0.495 ± 0.024 | 0.659 ± 0.033 | 0.869 ± 0.020 | 0.932 ± 0.016 | 0.968 ± 0.006 |

The first rows have no say (random multiples reach 0.512 with p = 0.28). The rank correlation of the rows' powers with the first ones is 0.21 ± 0.03 at 5,000 and 0.02 ± 0.03 at 10,000, over 32 seeds; the first run leaves the standstill at 11,750.

**Sums.** `k1 ± k2 ± k3 = 0` and doublings `k2 = ± 2 k1` among the winners, against random sets of the same sizes (± is their spread):

| Runs | sums | by chance | doublings | by chance |
| --- | ---: | ---: | ---: | ---: |
| 23 with a table stage | **9** | 70.0 ± 6.6 | 21 | 30.9 ± 4.8 |
| 6 that leave by a rule | 4 | 4.7 ± 1.9 | **13** | 3.5 ± 1.7 |
| 8 at rate 0.003, decay 0.1 | **5** | 18.6 ± 3.4 | 4 | 8.8 ± 2.4 |

(Bold: p = 0.0005, the least that 2,000 draws can give. The split by road was made after the sums were seen.) The switch is where the sums go. Of 24 runs, as many leading waves as there are winners hold 2.2 ± 0.3 sums in the last model before the switch,
the winners 0.4 ± 0.1. Among the 12 leading waves there the later losers stand in more sums (p = 0.0001, frequencies drawn anew at the same amplitudes), and size alone tells the winners by 0.77 ± 0.04.

*Why the loss minds (derived).* A clock `F(d) = Σ A_k cos(2π k d / 97)` alone has the loss `ln Σ_d e^{F(d)} − F(0)`. Its expansion in cumulants has the term `mean(F³) / 6`, which is `A_i A_j A_k / 4` for each sum, `A_i² A_k / 8` for each doubling
and 0 without them. So a set with sums costs more at the same amplitudes. The winners' own clock has a lower loss than 94% of random frequencies with its amplitudes (rank 0.06 ± 0.03); the leading waves before the switch have rank 0.39 ± 0.07.

*A model of nothing but that* (`race`): each amplitude is a product of 3 weights in balance, pushed by the loss of the clock alone and shrunk by a decay `λ`, from the amplitudes before the switch with their frequencies drawn anew (96 starts).

| `λ` | waves left | sums, by chance | doublings, by chance |
| ---: | ---: | ---: | ---: |
| 0.003 | 6.1 ± 0.2 | 0.66 ± 0.10, 1.16 | 0.65 ± 0.07, 0.71 |
| 0.01 | 6.3 ± 0.1 | 0.22 ± 0.05, 1.16 | 0.48 ± 0.07, 0.74 |
| 0.03 | 6.4 ± 0.1 | 0.09 ± 0.03, 1.18 | 0.29 ± 0.05, 0.75 |

So the loss and the growth of a product are enough for a handful of waves with few sums and somewhat fewer doublings. With 4 factors 5.4 to 5.5 waves are left, with 2 factors 3.7. The model does not foretell *which* waves win better than their size does: of as many leading
waves 0.77 ± 0.04 win by the model and 0.74 ± 0.04 by size.

**Number and time.** The number of winners goes with the time of the switch by the rank correlation 0.36 over 29 runs. That is the road: within the 23 runs with a table stage it is −0.10, within the 6 others 0.15.

## Interventions

51 runs, 1,500,000 updates, `clock-waves-plans/runs.txt`. The rows of a saved model are changed, their total size kept, and the plain recipe goes on with the seed's own halves and batches. Waves are drawn at random, so
the untouched waves of a run are its control: the area of the raised over the untouched is 0.5 by chance, ± 0.05 or 0.06 in the mean of six runs.

**The first rows.** Seeds 102, 103, 104, 107, 109 and 110, which leave the standstill first of 100 to 110 (by 19,250). *By a rule* here: the mean loss of the hidden pairs is under 6 when 10% of the held-out triples are right (the early sign of track `roads`; it
rises from about 7 in a run that leaves by rote).

| Rows of update 0 | their power | leave at, median | by a rule | 10% of the hidden pairs by 30,000 | by 55,000 |
| --- | --- | ---: | ---: | ---: | ---: |
| untouched (cohort) | even | 16,375 | 0 of 6 | 0 | 0 |
| `start`: 8 waves × 2, 8 × 0 | 50% in 8 waves | 17,250 | 1 | 0 | |
| `start-twelve`: 12 waves × 2.61 | 69% in 12 waves | 19,500 | 1 | 0 | |
| **`start-strong`: 4 waves × 5** | 69% in 4 waves | 17,000 | **5** | **5**, at 19,250 to 27,000 | |
| **`start-shuffled`: the rows of `start-strong` given to the numbers by a random permutation** | 69% in 8 directions, no waves | 31,875 | **5** | 0 | **4**, at 33,250 to 42,500 |

- Four waves against twelve with the same share of power: 5 and 0 of 6 have the hidden pairs by 30,000, p = 0.015 (Fisher, two sides). Both arms with 8 directions against the three others: 10 of 12 and 2 of 18 leave by a rule, p = 0.0001; that grouping was made after the runs.
- So the road hangs on how few directions the first rows lie in. That these are additive waves decides the time: in 8 directions that are no waves the run stands still for 15,000 updates more, as waves no longer than an untouched one.
- `start-strong` keeps its waves: area 0.97 ± 0.01 in the rows and 0.88 ± 0.03 in the clock at 30,000. Three seeds went on to 60,000 with 95 to 96% of the hidden pairs right. Of the four raised waves 2, 3 and 2 win there, and 7 strangers.
  Six of those are doubles of a raised winner (8 = 2 · 4, 22 = 2 · 11, 26 = 2 · 13, 35 = −2 · 31, 31 = −2 · 33, 46 = 2 · 23) and one is a triple (12 = 3 · 4). This is what made me count doublings by road in the table above.
- `start` and `start-twelve` lose theirs: clock 0.56 ± 0.04 and 0.60 ± 0.05 at 30,000. The waves cut to 0 are back in the middle by 15,000 (0.50 ± 0.07 in the rows; clock 0.54 ± 0.06 at 30,000).
- The same `× 2, × 0` at update 10,000 (`later`) is gone in 2,500 updates, area 0.65 ± 0.06 in the rows, and leaves 0.49 ± 0.07 in the clock at 30,000. Planted at 0 it was still 0.98 ± 0.01 after 10,000.

**Before the switch.** Seeds 100, 106, 107 and 108 at 50,000, 80,000, 120,000 and 60,000; each goes on for 35,000 updates. Their rows moved by 0.14 to 0.22 of their size.

| Rows | 10% of the hidden pairs, against the cohort's 62,250, 89,500, 135,750 and 73,500 | winners that are the cohort's |
| --- | --- | ---: |
| `few`: the 4 leading waves × 1.5, the next 12 / 1.5 | +750, −500, −750, 0 | 23 of 28 |
| `company`: 3 weak waves × 2 with the most sums with two of the 8 leading | +250, 0, −250, +500 | 25 of 27 |
| `alone`: 3 weak waves × 2 with the fewest | −250, +250, −250, +1,250 | 23 of 28 |

Of the 24 weak waves raised here one wins (6, of `alone`, seed 100). At this point twice the size in the rows is not enough, so whether company decides was not tested by a change.

## Predictions and what came

Committed before what they speak of: 1 to 4 in `53e4a9965`, 6 to 12 in `eb3e24993`, 13 in `b266cac83`, 14 to 16 in `4403f5d06`, 17 in `32a7a4dab`. 5 was the derived line on the characters.

| | Prediction | Came |
| ---: | --- | --- |
| 1 | chi-square of the 48 counts within the 95% of random multiples | **failed**, p = 0.010; not repeated in 8 other runs |
| 2 | sums and doublings as often as chance, within 20% | **failed**: sums 0.18 of chance |
| 3 | rows of update 0: 0.50 to 0.55; leaving the standstill 0.65 by the rows; clock 0.85 at 50,000 and 0.95 at 10% of the pairs | held: 0.51, 0.66, 0.91, 0.93 |
| 4 | number of winners against the time within ±0.3 | **failed** as written, 0.36; −0.10 within a table stage |
| 6 | `start`: raised and cut at 0.50 ± 0.10 in the clock at 30,000 | held: 0.56, 0.54 |
| 7 | `start-strong`: under 0.65 | **failed**: 0.88 |
| 8 | `later`: raised over 0.70, cut under 0.35 | **failed**: 0.49, 0.44 |
| 9 | `few` and `many` move the switch by less than 4,000 | held for `few`; `many` not run |
| 10 | `few` ends with fewer winners than `many` | not run |
| 11 | the waves of `alone` win twice as often as those of `company` | undecided: 1 and 0 of 12 |
| 12 | 80% of the winners are the seed's own | held: 71 of 83, in the changed runs (`none` not run) |
| 13 | other batches from the exit on: 0.40 of the winners in common | not run |
| 14 | `start-shuffled`: at most 1 of 6 has 10% of the hidden pairs by 30,000 | held, but 30,000 was too short |
| 15 | `start-twelve`: at least 4 of 6 | **failed**: 0 |
| 16 | `strong-on`: 3 or more of the 4 raised win, among 5 to 7 | **failed**: 2, 3, 2 among 5, 5, 4 |
| 17 | shuffled, to 55,000: at most 3 of 6 | **failed**: 4, and a fifth left by a rule at 53,750 |

10 and 13 and the arms `none`, `noise` and `many` gave way to the last three rows after `start-strong` was seen, to stay in the budget.

## Limits

- Six seeds an arm, one draw of waves each, picked for an early exit; the four seeds before the switch are the first four that switched.
- At one share of the power, fewer directions are also stronger ones, 5 times against 2.61. The arms do not tell the two apart.
- That the winners avoid sums, and that the loss is why, is a reading with a model beside it. No run here gave a wave company and changed nothing else with an effect.
- Why rows in few directions leave no table stage is open. *Guess:* a table of 9,409 pairs needs the numbers told apart in many directions, and rows in 8 do not give them. Nothing here measured it.
- The natural first rows lie in no few directions, so this does not say why some untouched seeds leave by a rule.
- Not tested: whether the half chooses the waves.
- The cohort's winners are read at 160,000 and not at the end of the schedule: on the recorded seeds 0.89 ± 0.04 of the leading waves of 150,000 win at 441,047.

## Commands

From `experiments/capri_milli_mixed`; `P=target/release/capri-milli-mixed`, `W=runs/why/clock-waves`, `H=runs/hidden-pairs/l4-w128-f128-b2048-lr1e-2-wd1e-2-hide500`.

```sh
$P why clock-waves read $W/readings/recorded.jsonl $H/s{0..9}                        # 1.5 s a model on 6 threads, no graphics card
$P why clock-waves read $W/readings/cohort.jsonl runs/why/cohort/s{100..131}
$P why clock-waves census $W/readings/{cohort,recorded}.jsonl                        # winners, evenness, sums, number, when
$P why clock-waves company $W/readings/{cohort,recorded}.jsonl                       # losers and their sums, loss ranks
$P why clock-waves memory $W/readings/cohort.jsonl
$P why clock-waves race 3 0.01 $W/readings/{cohort,recorded}.jsonl
T=../capri_milli_convergence/tracks/clock-waves-plans
$T/starts.sh $P first; xargs -L 1 -P 6 $T/run.sh $P < $T/runs.txt                    # the runs that go on need `starts.sh $P goes-on` in between
$P why clock-waves outcome $W/starts READINGS.jsonl; $P why clock-waves forks $W/starts cohort READINGS.jsonl $W/readings/cohort.jsonl
```

## After the review: design and predictions

Written before the readings and runs they speak of. The review found a mistake in *The task's symmetry* and forks whose change did not last. Known when this was written: the review's numbers on the
cohort (some waves lead in disjoint sets of seeds) and on its own runs; nothing of what is foretold below.

**S. Which networks have the symmetry (derived).** One table names `a`, `b`, `c` and `q`. The rule `q = a / b + c` survives new names `(α a, β b, γ c, κ q)` only if `κ = γ = α / β`. One table asks `α = β = γ = κ`, so `κ = 1`: no symmetry. It is there as
soon as `b` alone, or `a` alone, has rows of its own (`α = γ = κ = m`, `β = 1`; or `β = γ = κ = m`, `α = m²`), and also with one table if the quotient enters the sum under a random name drawn anew for each seed, or is a random function of `(a, b)`. There
no frequency can be favoured; with the plain rule nothing forbids it.

- **S1 (no card).** The track `symmetry` has left such runs, one table each: *renamed*, *latin-quotient* and *random-quotient*, 6 seeds each. Read are the rows of their last state (every run there has 50% of the held-out triples or more). Mean rank of each frequency over the 18 runs against the same of the 32 cohort runs at 40,000:
  rank correlation within ±0.29 (two standard errors of chance), and their own unevenness with p > 0.05. The yardstick: 18 cohort runs drawn at random against the other 14, a mean correlation of at least +0.35.
- **S2 (no card).** *What favours a frequency? A guess.* At `c` the network first gets `x` from a sum over `a` and `b`, in which the two stand alike. Such a sum gives `Re χ(a) χ̄(b)`, and not the imaginary part, so what it knows of `x` is the same for `x` and `1 / x`. The wave `k` of
  `x`, cosine and sine together, has the share `(1 + S(k)) / 2` of its power in functions that are even under `x → 1 / x`, `S(k) = Σ_m cos(2π k (m − 1/m) / 97) / 96`. Foretold: rank correlation of `S(k)` with the clock's mean ranks in the cohort at 40,000 of +0.30 or more. I give it one chance in four.

**H. The number of the waves, held changed up to the switch (card, at most 170,000 updates).** From the cohort's models before the switch (100 at 50,000, 106 at 80,000, 107 at 120,000, 108 at 60,000), moments at 0. The rows are changed at the start and again after every 250 updates, the moments kept. The waves are chosen
once, by the clock at the start: *few* raises the 4 leading ones and lowers the next 12, by 1.5 at the start and 1.07 each time after (the review's readings say that such a change decays by a factor e in some 1,300 updates); *many* does the opposite. The control
is the review's run from the same models without a change, which has 10% of the hidden pairs at 62,500, 89,500, 135,750 and 73,250. A run ends at 50% of the hidden pairs, or 8,000 updates after the control's 10%. Check of the program: without a change it repeats the review's model at 52,500 bit for bit.

- **H1.** At 10,000 updates after the start the four waves of *few* have 1.8 times the power in the rows that they have in the cohort at that update, or more, and 1.2 times the amplitude in the clock, or more; in *many* 0.55 and 0.85, or less.
- **H2.** *few* has 10% of the hidden pairs more than 1,500 updates before the control in at least 3 of 4 seeds, *many* more than 1,500 after it in at least 3 of 4. If all eight lie within ±1,500, the concentration of the waves does not set the time.

**T. Few directions, or strong ones (card, at most 125,000 updates).** The 12 waves of `start-twelve` times 5 in place of 2.61: 89% of the rows' power in 24 directions. Seeds 102, 103, 104, 107, 109, 110, in this order, to the exit from the standstill. A run leaves by a rule if the hidden loss there is under 6.

- **T1.** By a rule in at most 2 of 6, as with 2.61 (1 of 6). Then the gain over the other waves is not what does it. With 5 or 6 it is, and "few directions" falls.

**No card:** every number of the review that the corrected page uses is counted again by this track's own program.

**What came of S, and what follows from it.** S1 held: the 18 runs whose rule treats all frequencies alike have an unevenness of 56.6 (p = 0.24) and go with the plain favourites by +0.12, where as many plain runs give +0.43 (95% within +0.24 and +0.61). S2 held far beyond its mark: the clock's
mean ranks at 40,000 go with `S(k)` by +0.67, a sum without a free number, and no other of the 48 multiples of `k` reaches that. The ten recorded seeds, read after, give +0.47 at 50,000. A single run goes with it by 0.21 ± 0.03, from update 15,000 on. So the guess behind it is worth a direct look and a change
of its cause. Written before either:

- **E1 (no card).** The mean state at `c` of each quotient `x ≠ 0`, after the second block, in the first saved model at or after 10% of the held-out triples: the share of its variance over `x` that is even under `x → 1 / x` is at least 0.75 in the median of the 32 cohort runs. Chance: 0.505.
- **E2 (card, 7 runs of 25,000 updates, seeds 100 to 106 of the cohort).** Every denominator is called by its inverse: the token at `b` is `1 / b`. The triples, answers, halves, hidden pairs, first weights and batches stay the seed's own. Now `x` is the product of the first two tokens, and a network that treats the
  two alike loses nothing. The same share is within 0.40 and 0.60 in the median.
- **E3 (the same runs).** The correlation of a run's clock with `S(k)` at 25,000, on the mean of the 7 runs, is under +0.10. Over 7 plain runs it lies within +0.10 and +0.31 in 95%, over 7 by chance within ±0.11.

The card's share for E2 and H together leaves nothing for T, which is given up: it asks for a detail of an artificial start, this for what favours a wave in every run.
