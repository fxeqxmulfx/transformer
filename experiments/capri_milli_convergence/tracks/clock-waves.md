# Which waves does the clock end with, and what chooses them?

Track `clock-waves`. Program: `capri-milli-mixed why clock-waves`, `../../capri_milli_mixed/src/why/clock_waves.rs`.

## Design and predictions, before anything was read but the last models of seeds 0 to 9

Of those ten I had seen `analysis-441047.json`: 8 to 12 waves each, mostly of like size, the others near 0.

**The task has a symmetry.** For `m ≠ 0`, `(a, b, c, q) → (m a, b, m c, m q)` maps the table on itself and the wave `k` on
`k / m`. The rows at the start are 97 independent draws of one law, the halves and hidden pairs are drawn evenly. So the law
of the whole run is the same after the map, and each of the 48 frequencies wins with one probability. It also gives an exact test
for any link between the winners and something read earlier: multiply the winners' set by a random `m` and read again.

A wave **wins** if it has 5% or more of the clock's power (an even share is 2.1%) in the last model read: at 441,047 for the ten
recorded seeds, at 160,000 for the cohort, where only seeds with 90% or more of the hidden pairs right count.

**Readings.**

1. *No frequency is favoured.* Over all seeds the chi-square of the 48 counts lies inside the 95% of the random multiples.
2. *Sums.* The winners hold `k1 ± k2 ± k3 = 0` and `2 k1 ± k2 = 0` as often as random sets of their size, within 20%. (In
   `capri_micro_v2` it was 0.60 of chance.)
3. *When.* How well does the power of a wave in the rows, or its amplitude in the clock, at update `t` tell the winners from the
   rest (area under the curve, 0.5 by chance)? By the rows of update 0: 0.50 to 0.55, since the decay alone shrinks the
   first table by `e⁻¹` every 10,000 updates of a standstill of 12,500 to 33,000 while the steps write over it. At the end of the standstill 0.65 by
   the rows. At 50,000 0.85 by the clock. When 10% of the hidden pairs are right 0.95 by the clock.
4. *Number and time.* Over seeds the number of winners and the time of the switch go together with a rank correlation inside ±0.3.
5. *The characters at `b` cannot choose by themselves* (derived, not a prediction): the map multiplies each character's part by a phase `χ(m)` and leaves its size, so
   *which* characters there are, and how strong, is the same for a run and its image, whose winners are others. Only their phases against the table's can count.

## Interventions: design and predictions, committed before the runs

Written after the readings of seeds 0 to 9 and 100 to 110 (their outcomes are above), which say: by update 10,000 the powers of the waves in the rows have nothing
left of the first ones (rank correlation −0.02 ± 0.03 over 11 seeds); the clock of 50,000 tells the later winners by 0.91; sums of three are at chance in the
8 leading waves until the switch and a quarter of chance among the winners.

**A. The first rows.** Seeds 102, 103, 104, 107, 109 and 110, the six of 100 to 110 that leave the standstill first (by 19,250). All runs are the plain recipe with the seed's own halves
and batches, stopped at 30,000. The waves are drawn at random, so in each run the untouched waves are the control and the area of the raised over the untouched is
0.5 by chance, ± 0.12 in a run and ± 0.05 in the mean of six.

| Arm | At update | Waves raised, cut | 
| --- | ---: | --- |
| `start` | 0 | 8 times 2, 8 times 0 |
| `start-strong` | 0 | 4 times 5, which is 69% of the rows' power |
| `later` | 10,000 | 8 times 2, 8 times 0 |

6. `start`: the raised waves are at 0.50 ± 0.10 in the clock at 30,000, the cut ones too.
7. `start-strong`: below 0.65 in the clock at 30,000.
8. `later`: the raised ones above 0.70 in the clock at 30,000, the cut ones below 0.35: the choice is made by the rows that the run has when it leaves the standstill.

**B. The company, the number and the time.** The models of seeds 100, 106, 107 and 108 some 10,000 to 15,000 updates before their switch: 50,000, 80,000, 120,000 and 60,000, where 10% of
the hidden pairs came at 62,250, 89,500, 135,750 and 73,500. Each goes on for 35,000 updates.

| Arm | Rows changed |
| --- | --- |
| `none` | not at all; as `--from` sets the moments to 0, this is the control |
| `noise` | by noise that moves them as far as `few` does |
| `few` | the clock's 4 largest waves times 1.5, the next 12 over 1.5 |
| `many` | the 4 largest over 1.5, the next 12 times 1.5 |
| `company` | 3 weak waves times 2, those with the most sums with two of the 8 largest |
| `alone` | 3 weak waves times 2, those with the fewest |

9. `few` and `many` move the switch by less than 4,000 updates against `none`, and not in a fixed order: the table's state sets the time (`capri_milli_mixed/README.md`), and
   what is done to the clock goes back within 4,000 updates.
10. `few` ends with fewer winners than `many`, by 1 or more on average.
11. The three waves of `alone` win at least twice as often as those of `company`.
12. Of `none`'s winners at least 80% are the seed's own of the cohort at the same update, so that the choice is made at this point whatever the rounding does.

**C. Other batches from the exit on.** Written while A and B waited for the card, before any of their runs. Seeds 100, 113, 115 and 118, which switch soonest of 100 to 118, go on from the first
saved update after 10% of the held-out triples (35,000, 40,000, 30,000 and 27,500), with the batches of order 1001 in place of their own, until some 15,000 updates after their own switch.

13. `order`: 0.40 ± 0.15 of the winners are the seed's own at the same update, against 0.16 by chance: at the exit the choice is begun, not made.

**D. Why does `start-strong` do that?** Written after its six runs were in and before anything else ran. Prediction 7 failed: the four waves raised five times stand at 0.97 in the rows and
0.88 in the clock at 30,000, and five of the six runs have 65 to 87% of the hidden pairs right there, without a table stage, where the same seeds untouched have 1% and switch at
135,750 or not by 160,000. To stay inside the budget `many`, `noise` and C make room for three arms on the same six seeds:

| Arm | At update | Rows |
| --- | ---: | --- |
| `start-shuffled` | 0 | those of `start-strong`, given to the numbers by a random permutation: the same geometry, 69% of the power in 8 dimensions, but no additive waves |
| `start-twelve` | 0 | 12 waves times 2.61, which is 69% of the power too |
| `strong-on` | 30,000 | `start-strong` of seeds 102, 104 and 107 goes on to 60,000 |

14. `start-shuffled`: at most 1 of 6 has 10% of the hidden pairs right by 30,000. If 3 or more have, it is the few dimensions and not the waves.
15. `start-twelve`: at least 4 of 6 have: what counts is the share of the power in additive waves and not that they are few.
16. `strong-on`: at least 3 of the 4 raised waves win in each, among 5 to 7 winners.

**E. The control of D goes on.** Written after `start`, `later`, `start-shuffled` and `strong-on` were in, before `few`, `start-twelve` and this one. None of the six runs with shuffled rows has 10% of the hidden pairs
right by 30,000, but three have not left the standstill by then, and the two that left at 28,500 and 29,750 have a hidden pairs' loss of 3.6 and 4.4, as a run that leaves by a rule. So 30,000 updates were too short to
tell. `shuffled-on` takes all six to 55,000. `none` makes room for it: the cohort's own runs are the control of `few`.

17. At most 3 of the 6, seeds 103 and 109 among them, pass 10% of the hidden pairs by 55,000. With 5 or 6 the few dimensions are the cause in D and not the waves.
