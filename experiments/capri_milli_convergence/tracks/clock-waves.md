# Which waves does the clock end with, and what chooses them?

Track `clock-waves`. Program: `capri-milli-mixed why clock-waves`, `../../capri_milli_mixed/src/why/clock_waves.rs` and `clock_waves/`. Corrected after a review, see *What the review changed*.

Words: a *wave* `k` is a pair of frequencies `±k` of `Z/97`, 48 in all. It *wins* if it has 5% or more of the clock's power (an even share is 2.1%) in the last model read, at 441,047 for the
recorded seeds 0 to 9 and at 160,000 for the cohort 100 to 131. Of these 42 runs 29 have 90% of the hidden pairs right there, and only they have winners. A run *leaves by a rule* if 10% of the
hidden pairs come before 90% of the other held-out triples, else it *has a table stage*. ± is the standard error over seeds. The *standing* of a wave is the share of the other 47 that it is above.

## Answer

- **How many.** 7.8 ± 0.3 waves win; 8.4 ± 0.3 in the 23 runs with a table stage, 5.7 ± 0.4 in the 6 that leave by a rule.
- **Which: some are favoured in every seed** (reading). From update 20,000 on the mean standings of the 48 waves over the 32 cohort runs are uneven (p = 0.0002 to 0.0012). 4, 7, 35, 25, 11 and 28 stand high, 2, 10, 1, 16, 37 and 27 low. The effect is moderate: the other runs tell a run's
  winners by 0.62 ± 0.02 (19 cohort runs, their clocks at 40,000), 0.5 by chance.
- **What favours them: at first the network mostly cannot tell `x` from `1 / x`.** At `c` the tokens `a` and `b` stand alike, and what it first knows of `x = a / b` there is the same for both: 0.97 of the variance over `x` (median of 32 runs, under 0.75 in 7), 0.505 by chance. Some waves fit such functions better
  than others, by a sum of the arithmetic of 97 without a free number. Its rank correlation with the clock's mean standings was foretold to be 0.30 or more, and is **0.67**. *Cause:* call every denominator by its inverse, with all else the seed's own, and `x` becomes a product. Then the share is 0.53, and a run's
  correlation with the sum is −0.05 ± 0.05, where the same 7 seeds have 0.24 ± 0.05. The sum is not all of it: a part of the favour is left that we cannot name.
- **When.** Slowly, in the table stage. How well the clock tells the later winners from the rest: 0.51 at the start, 0.66 when the run leaves the standstill, 0.87 at 90% of the held-out triples, 0.93 at the switch. The first rows, as they are drawn, have no say.
- **By the company at the switch** (reading). With a table stage the winners stand in 9 sums `k1 ± k2 ± k3 = 0` where chance gives 70. The leading waves have as many as chance until 20,000 updates before the switch, and a quarter fewer in the last model before it.
- **The choice can be turned, and the time hardly moves** (cause). A change of the rows' waves made once, some 13,000 updates before the switch, is nearly gone after 2,500 and leaves winners and time as they were. Repeated every 250 updates it decides which waves lead: the four leading ones win 16 of 16 times if
  raised and 3 of 16 if lowered. The switch comes up to 4,000 updates earlier in 7 of the 8 runs, in both arms alike, so that is no effect of the direction.
- **Strongly planted waves lead, and can take the table stage away** (cause). Four random waves raised fivefold in the first rows: 11 of 12 seeds leave by a rule, none of the same seeds untouched. Waves are not needed for that: the same rows in a random order do it in 5 of 6. Whether few directions do it, or strong ones, is open.

## Is there a symmetry? (derived)

One table names `a`, `b`, `c` and `q`. New names `(α a, β b, γ c, κ q)` keep `q = a / b + c` if and only if `κ = γ = α / β`. One table asks `α = β = γ = κ`, so `κ = 1`: **the network has no symmetry that moves a wave**, and an earlier version of this page was wrong to use one. There is a symmetry for every `κ`

- as soon as `b` has rows of its own (`α = γ = κ`, `β = 1`), or `a` has (`β = γ = κ`, `α = κ²`);
- with one table, if the quotient enters the sum under a random name or is a random function of `(a, b)`, drawn anew for every seed.

There no wave can be favoured, as the first weights, halves, hidden pairs and batches are drawn evenly. So what favours a wave needs both: numerators and denominators that share rows, and a rule that the arithmetic fixes. A test by random multiples of a run's waves is a test against "all waves alike", which may be false, and no exact one.

**Checked** on runs that the track `symmetry` left, 6 seeds each of its rules *renamed*, *latin-quotient* and *random-quotient*: rows of the last state against the plain favourites (cohort, rows at 40,000).

| | runs | unevenness (48 by chance) | with the plain favourites |
| --- | ---: | ---: | ---: |
| rules with the symmetry | 18 | 56.6, p = 0.24 | +0.12 |
| as many plain runs, against the other 14 | 18 | 88.0 (95%: 62 to 117) | +0.43 (95%: +0.24 to +0.61) |

## What favours a wave

**The guess.** The attention at `c` adds up what `a` and `b` give, by one matrix. Out of a sum `f(a) + f(b)` of characters with the angle `θ` the next layer can make `cos θ(a) cos θ(b) + sin θ(a) sin θ(b) = cos θ(a / b)`. But `sin θ(a / b) = sin θ(a) cos θ(b) − cos θ(a) sin θ(b)`
changes its sign when `a` and `b` change places. So a network that treats the two alike knows functions of `x` that are even under `x → 1 / x`. Of the wave `k` of `x`, cosine and sine together, the share `(1 + S(k)) / 2` of the power lies in even functions, with

`S(k) = Σ_m cos(2π k (m − 1/m) / 97) / 96`, `m` from 1 to 96,

a Kloosterman sum; it is 0.21 at most in size, so the even share runs from 0.4 to 0.6. (Unit test `the_sum_is_the_even_share`.) The guess, `S` and the mark 0.30 were committed before `S` was computed.

**Came** (rank correlations; chance ± 0.15 for mean standings; `S` at the 47 other multiples of `k` does not reach 0.67):

| Clock at update | 10,000 | 15,000 | 20,000 | 25,000 | 40,000 | 160,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mean standings of the 32 cohort runs with `S` | +0.06 | +0.65 | +0.76 | +0.71 | **+0.67** | +0.65 |
| one run with `S`, mean | 0.01 ± 0.03 | 0.13 ± 0.03 | 0.19 ± 0.03 | 0.21 ± 0.03 | 0.22 ± 0.03 | 0.17 ± 0.04 |

The ten recorded seeds, read after: +0.47 at 50,000, one run 0.17 ± 0.07. The ten runs at rate 0.003 and decay 0.1 have none of it at their end (−0.01).

**Is `x` known up to `1 / x`?** (`even`.) The mean state at `c` of each `x ≠ 0` after the second block, the share of its variance over `x` that is even under `x → 1 / x`, noise taken off:

| | cohort, 32 runs | by inverses, 7 runs |
| --- | ---: | ---: |
| first saved model after leaving the standstill, median (range) | **0.97** (0.33 to 1.00) | **0.53** (0.31 to 0.90) |
| the same without the character "is `x` a square", which is even in any case | 0.94 | 0.41 |
| update 40,000 | 0.86 | |
| update 160,000 | 0.68 | |

**The change.** 7 runs, seeds 100 to 106 of the cohort, to 25,000 updates: the token at `b` is `1 / b`. Triples, answers, halves, hidden pairs, first weights and batches stay the seed's own; only the names of the denominators differ. At 25,000 one run's clock goes with `S` by −0.05 ± 0.05; the same 7 seeds
untouched have 0.24 ± 0.05.

*Seen after, not foretold:*

- All 7 leave the standstill earlier than their twins: at 9,250 to 17,500 against 11,750 to 37,750 (10% of the held-out triples; sign test p = 0.016). That `a` and `b` stand alike seems to be one of the things that make the standstill long. Up to 25,000 all 7 add `c` by rote.
- **The sum is not all.** The mean standings of these 7 runs do not go with `S` (−0.07) but do with those of the 25 plain runs of other seeds, by +0.30 (p = 0.03), and by +0.44 with `S` taken out (p = 0.001 at 40,000, 0.009 at 25,000). So something else favours waves in both. The runs of rules with the symmetry have none of it (0.00).
- The character "is `x` a square" is its own mirror and needs no sine. That may be why it comes first in 18 of 31 plain runs (track `characters`); here, by its share after the second block, it comes first in 1 of 7.

## Readings of the 42 runs

The clock is the mean score at each distance `q − s` over all 9,409 pairs `(x, c)`, from 4 of the 96 denominators of each. On the ten recorded last models its amplitudes are within 0.006 of
those that `analyze` gives over the whole table (they are 1.4 to 10), and the review's own forward pass with other denominators agrees. The rows' power is that of the normalized rows.

**When** (area under the curve for the later winners; the last reading at or before each stage; in brackets the runs that have one, of the recorded seeds only every 50,000 updates):

| | update 0 (29) | 10,000 (19) | leaving the standstill (19) | 90% held out (21) | 10% of the hidden pairs (24) | 90% of them (26) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rows | 0.512 ± 0.018 | 0.490 ± 0.025 | 0.658 ± 0.031 | 0.849 ± 0.019 | 0.935 ± 0.012 | 0.962 ± 0.007 |
| clock | 0.513 ± 0.022 | 0.495 ± 0.024 | 0.659 ± 0.033 | 0.869 ± 0.020 | 0.932 ± 0.016 | 0.968 ± 0.006 |

The first rows tell a run's winners by 0.512 and the winners of other seeds by 0.511 (p = 0.47). The rank correlation of the rows' powers with the first ones is 0.21 ± 0.03 at 5,000 and 0.02 ± 0.03 at 10,000, over 32 seeds; the first run leaves the standstill at 11,750.

**Sums.** `k1 ± k2 ± k3 = 0` and doublings `k2 = ± 2 k1` among the winners, against random sets of the same sizes (± is their spread; bold: p of 0.0015 or less, 0.0005 being the least that 2,000 draws can give):

| Runs | sums | by chance | doublings | by chance |
| --- | ---: | ---: | ---: | ---: |
| 23 with a table stage: 6 recorded, 17 cohort | **5** + **4** | 22.1, 47.8 | 7 + 14 | 9.4, 21.6 |
| 6 that leave by a rule: 4 recorded, 2 cohort | 2 + 2 | 3.4, 1.3 | **8** + **5** | 2.4, 1.0 |
| 8 at rate 0.003, decay 0.1 | **5** | 18.6 | 4 | 8.8 |

The split by road was made after the sums were seen. When they go, for the 8 leading waves of the clock in runs with a table stage:

| Updates from the switch | −60,000 to −40,000 | −40,000 to −20,000 | −20,000 to −10,000 | −10,000 to 0 | 0 to 10,000 | 10,000 to 30,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sums, by chance (runs) | 46, 45 (19) | 48, 43 (18) | 35, 41 (17) | 35, 50 (21), p = 0.012 | **15**, 40 (17) | **7**, 43 (18) |

*Does the loss mind sums (derived)?* A clock `F(d) = Σ A_k cos(2π k d / 97)` alone has the loss `ln Σ_d e^{F(d)} − F(0)`, whose third cumulant is `A_i A_j A_k / 4` for each sum and `A_i² A_k / 8` for each doubling. **That is the size only for small waves** (`price`, 200,000 random sets):

| Waves, amplitude | one sum adds | by the cumulant | one doubling adds | by the cumulant |
| --- | ---: | ---: | ---: | ---: |
| 3 of 0.2 | 0.00195 | 0.0020 | 0.00098 | 0.0010 |
| 8 of 0.5 | 0.0088 | 0.031 | 0.0042 | 0.016 |
| 8 of 1 | 0.0030 ± 0.0003 | 0.25 | 0.0013 ± 0.0004 | 0.13 |
| 8 of 2 | −0.0001 | 2 | −0.0001 | 1 |

**That this is why the losers lose is not shown.** Among the 12 leading waves of the last model before the switch the later losers stand in more sums (p = 0.0001, frequencies drawn anew at the same amplitudes). But the loss's own pull, winners less losers, has p = 0.042 at the amplitudes there and 0.67 at
grown ones. Size alone tells the winners by 0.77 ± 0.04. A model with nothing but the loss of the clock and the growth of a product (`race`, 96 starts) leaves 3.7 waves with 2 factors, 6.1 to 6.4 with 3 and 5.4 to 5.5 with 4, fewer than the 8.4 of the network, and
at the decays 0.003, 0.01 and 0.03 it keeps 0.66, 0.22 and 0.09 sums of 1.2 by chance. It foretells the winners no better than size does (0.77 ± 0.04, 0.74 ± 0.04).

**Number and time.** The rank correlation of the number of winners with the time of the switch is 0.36 over 29 runs. That is the road: −0.10 within the 23 runs with a table stage, 0.15 within the 6 others. The number depends on the mark: 9.0 waves with 2% or more, 7.8 with 5%, 5.9 with 8%.

## Interventions on the rows

The rows of a saved model are changed, their total size kept, and the plain recipe goes on with the seed's own halves and batches. Waves are drawn at random, so the untouched waves of a run are its control: the area of the raised over the untouched is 0.5 by chance, ± 0.05 or 0.06 in the mean of six runs.

**The first rows.** Seeds 102, 103, 104, 107, 109 and 110, which leave the standstill first of 100 to 110. *By a rule* here: the mean loss of the hidden pairs is under 6 when 10% of the held-out triples are right. In brackets the review's runs, on 100, 101, 105, 106, 108 and 111 or longer.

| Rows of update 0 | their power | by a rule | 10% of the hidden pairs by 30,000 | by 55,000 |
| --- | --- | ---: | ---: | ---: |
| untouched (cohort) | even | 0 of 6 (0 of 6) | 0 (0) | 0 (0) |
| `start`: 8 waves × 2, 8 × 0 | 50% in 8 waves | 1 of 6 | 0 | |
| `start-twelve`: 12 waves × 2.61 | 69% in 12 waves | 1 of 6 | 0 | (1, at 34,500) |
| **`start-strong`: 4 waves × 5** | 69% in 4 waves | **5 of 6 (6 of 6)** | **5 (5)**, at 19,250 to 27,250 | |
| **`start-shuffled`: the rows of `start-strong` given to the numbers by a random permutation** | 69% in 8 directions, no waves | **5 of 6** | 0 | **4**, at 33,250 to 42,500 |

- Against the same seeds untouched, shuffled rows change the road with p = 0.015 (Fisher, two sides). Shuffled against twelve is 5 to 1 by the road, p = 0.08, and 4 to 1 by the hidden pairs, p = 0.24; four waves against twelve, all 12 seeds, 11 of 12 to 1 of 6, p = 0.004.
- `start-strong` keeps its waves: 0.97 ± 0.01 in the rows and 0.88 ± 0.03 in the clock at 30,000 (review: 0.97, 0.91). They lead as a group, and 1.8 of the 4 hold 5% of the clock there. In three seeds that went on to 60,000 2, 3 and 2 win, and 6 of the 7 strangers are doubles of a raised winner.
- `start` and `start-twelve` lose theirs: clock 0.56 ± 0.04 and 0.60 ± 0.05 at 30,000. The same `× 2, × 0` at update 10,000 fades to 0.65 ± 0.06 in the rows after 2,500 updates and 0.51 ± 0.05 after 10,000. Waves cut to 0 are back in the middle by 15,000.

**Before the switch, once.** Seeds 100, 106, 107 and 108 at 50,000, 80,000, 120,000 and 60,000. `few`: the 4 leading waves × 1.5, the next 12 / 1.5; `company` and `alone`: 3 weak waves × 2 with many or few sums with the leading ones. The 12 runs switch −750 to +1,500 updates from the control with the moments alone set
to 0, and 71 of 83 winners are the cohort's own (15 by chance, the winners of other seeds). But **the change does not last**: the raised waves of `few` have 2.2 times the control's power in the rows at the start, 1.10 to 1.15 times after 2,500 updates. So these runs say that the network restores its waves, not that they do not matter.

**Before the switch, held.** The same `few`, and `many`, its opposite (the 4 leading / 1.5, the next 12 × 1.5), changed again by 1.07 after every 250 updates, the moments kept, to half of the hidden pairs. Without a change the program repeats `recipe --from` bit for bit.

| | seed 100 | 106 | 107 | 108 |
| --- | ---: | ---: | ---: | ---: |
| control (the review's runs): 10% of the hidden pairs at | 62,500 | 89,500 | 135,750 | 73,250 |
| `few` | −750 | −1,750 | −4,000 | −1,750 |
| `many` | −2,000 | +250 | −2,500 | −2,000 |
| the 4 waves after 10,000 updates, `few`: power in the rows, amplitude in the clock, times the cohort's | 2.20, 1.64 | 1.99, 1.70 | 2.33, 1.81 | 2.32, 1.83 |
| the same, `many` | 0.51, 0.63 | 0.60, 0.76 | 0.51, 0.73 | 0.44, 0.55 |
| of the 4 win at the end: control, `few`, `many` | 1, 4, 0 | 3, 4, 2 | 4, 4, 1 | 4, 4, 0 |

- **Which waves win is open to the last** (cause): 16 of 16 against 3 of 16. The push goes on until the reading, so whether they would keep the lead without it is not known.
- **The time hardly hangs on it**: `few` −2,060 ± 700, `many` −1,560 ± 620. Two opposite changes bring the switch forward alike, 7 of 8 runs, so what little there is comes from being pushed, or from a trait the arms share.

## Predictions and what came

Committed before what they speak of: 1 to 4 in `53e4a9965`, 6 to 12 in `eb3e24993`, 13 in `b266cac83`, 14 to 16 in `4403f5d06`, 17 in `32a7a4dab`, S, H and T in `a35e87b9a`, E in `0961214d3`; their full wording is in the history of this page.

| | Prediction | Came |
| ---: | --- | --- |
| 1 | chi-square of the 48 counts of winners within the 95% of random multiples | **failed**, p = 0.010. I took it for chance, wrongly |
| 2 | sums and doublings as often as chance, within 20% | **failed**: sums 0.18 of chance |
| 3 | rows of update 0: 0.50 to 0.55; leaving the standstill 0.65; clock 0.85 at 50,000 and 0.95 at 10% of the pairs | held: 0.51, 0.66, 0.91, 0.93 |
| 4 | number of winners against the time within ±0.3 | **failed** as written, 0.36; −0.10 within a table stage |
| 5 | (derived) the characters at `b` cannot choose the waves | **withdrawn**: it rests on the false symmetry |
| 6 | `start`: raised and cut at 0.50 ± 0.10 in the clock at 30,000 | held: 0.56, 0.54 |
| 7 | `start-strong`: under 0.65 | **failed**: 0.88 |
| 8 | `later`: raised over 0.70, cut under 0.35 | **failed**: 0.49, 0.44 |
| 9 | `few` and `many`, once, move the switch by less than 4,000 | held for `few`; `many` not run |
| 11 | the waves of `alone` win twice as often as those of `company` | undecided: 1 and 0 of 12 |
| 12 | 80% of the winners are the seed's own | held: 71 of 83 |
| 10, 13 | `few` ends with fewer winners than `many`; other batches from the exit | not run |
| 14 | `start-shuffled`: at most 1 of 6 has 10% of the hidden pairs by 30,000 | held, but 30,000 was too short |
| 15 | `start-twelve`: at least 4 of 6 | **failed**: 0 |
| 16 | `strong-on`: 3 or more of the 4 raised win, among 5 to 7 | **failed**: 2, 3, 2 among 5, 5, 4 |
| 17 | shuffled, to 55,000: at most 3 of 6 | **failed**: 4 |
| S1 | rules with the symmetry: within ±0.29 of the plain favourites, p over 0.05; plain runs at least +0.35 | held: +0.12, 0.24; +0.43 |
| S2 | `S` with the clock's mean standings at 40,000: +0.30 or more (I gave it one chance in four) | held: +0.67 |
| E1 | even share at least 0.75 in the median of the cohort | held: 0.97 |
| E2 | by inverses within 0.40 and 0.60 | held: 0.53 |
| E3 | by inverses the correlation with `S` under +0.10 | held: −0.05 ± 0.05 |
| H1 | held `few`: 1.8 in the rows and 1.2 in the clock or more; `many` 0.55 and 0.85 or less | held, but 0.60 in the rows in one seed of `many` |
| H2 | `few` over 1,500 updates earlier in 3 of 4, `many` as much later in 3 of 4 | first half held, second **failed**: `many` is earlier too |
| T1 | 12 waves × 5 leave by a rule in at most 2 of 6 | not run: its updates went to E |

## What the review changed

Each objection was checked with this track's own program before it was taken.

| Claim before | Now |
| --- | --- |
| No frequency can be favoured, by the task's symmetry | **Wrong.** One table has no such symmetry, and some waves are favoured. The search for the reason gave the main result of this page |
| The characters at `b` cannot choose the waves | **Withdrawn.** How `x` is known at first does favour some |
| Changed waves before the switch move neither its time nor the winners | Too broad: the change was gone in 2,500 updates. Held, it decides the winners; the time moves little, and alike in opposite arms |
| That speaks against hypothesis G | **Withdrawn.** The rows were changed, not the clock, and not for long. The held runs do not decide it either: the two arms do not differ |
| Few directions, not waves, remove the table stage | Narrowed: waves are not needed; few or strong is open |
| Leading waves stand in sums as often as chance until the switch | Narrowed: until 20,000 updates before it |
| The loss charges `A³ / 4` for a sum, and the model gives a similar number of waves | Narrowed: right for small waves only; the model leaves 4 to 6 waves against 8.4. The two tests of the loss's pull, printed but not reported before, are in the text |
| `p = 0.28` for the first rows, 15% of winners in common by chance | Recounted against other seeds in place of random multiples |

Not accepted, or not in full:

1. *That the shared table as the reason is a guess, to be tested by a model with its own rows for `b`.* It is derived: with own rows for `b`, or for `a`, all waves are alike in law. What was a guess is how the shared table favours a wave, and for that the test is the denominators under other names.
2. *That a sum raises the loss of a clock at any amplitude.* With 8 waves of 1.5 a sum adds 0.0001 ± 0.0001, and with 8 of 2 −0.0001 ± 0.00004. At those sizes the sign cannot be told.

## Limits

- The program also prints the sum over `m + 1/m`, which no prediction named: +0.26. That the favour runs through the even functions is backed by a change that removed both, but the change also shortened the standstill and may do more than that.
- The runs by inverses end at 25,000. Whether they switch, and with which waves, was not looked at.
- The part of the favour that is not `S` was found after the fact.
- Six seeds an arm for the first rows, four before the switch. At one share of the power fewer directions are also stronger ones. The natural first rows lie in no few directions, so this does not say why some untouched seeds leave by a rule.
- That the winners avoid sums is a reading. Not tested: whether the half chooses the waves.
- The cohort's winners are read at 160,000 and not at the end: on the recorded seeds 0.89 ± 0.04 of the leading waves of 150,000 win at 441,047.
- 1,500,000 updates on the card before the review, 397,500 by it, 279,000 after it.

## Commands

From `experiments/capri_milli_mixed`; `P=target/release/capri-milli-mixed`, `W=runs/why/clock-waves`, `H=runs/hidden-pairs/l4-w128-f128-b2048-lr1e-2-wd1e-2-hide500`, `C=runs/why/cohort`, `Y=runs/why/symmetry`.

```sh
$P why clock-waves read $W/readings/recorded.jsonl $H/s{0..9}                        # 1.5 s a model on 6 threads, no graphics card
$P why clock-waves read $W/readings/cohort.jsonl $C/s{100..131}
$P why clock-waves census $W/readings/{cohort,recorded}.jsonl                        # winners, sums, number, when
$P why clock-waves company $W/readings/{cohort,recorded}.jsonl                       # sums by the time to the switch, losers and winners, the loss's pull
$P why clock-waves price; $P why clock-waves race 3 0.01 $W/readings/{cohort,recorded}.jsonl
$P why clock-waves favoured 40000 $W/readings/cohort.jsonl -- $Y/{renamed,latin-quotient,random-quotient}/s{100..105}
$P why clock-waves favoured 25000 $W/readings/cohort.jsonl -- $W/runs/inverse-s{100..106}
$P why clock-waves even $C/s{100..131}; $P why clock-waves even $W/runs/inverse-s{100..106}
T=../capri_milli_convergence/tracks/clock-waves-plans
$T/starts.sh $P first; xargs -L 1 -P 6 $T/run.sh $P < $T/runs.txt                    # the runs that go on need `starts.sh $P goes-on` in between
$T/after-review.sh $P                                                                # the held changes and the runs by inverses; needs the review's none-s100
$P why clock-waves outcome $W/starts READINGS.jsonl
$P why clock-waves forks $W/runs cohort HELD.jsonl $W/readings/cohort.jsonl          # `forks $W/starts cohort ...` for the changes made once
```
