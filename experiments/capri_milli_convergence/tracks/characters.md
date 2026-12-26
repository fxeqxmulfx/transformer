# Which characters of `x` win at `b`, in which order, and what chooses them?

Track `characters`. Program: `capri-milli-mixed why characters`, `../../capri_milli_mixed/src/why/characters.rs`.

## Words

A *character* `k`, 1 to 48, is `exp(2πi · k · log₅ x / 96)` with its mirror `96 − k`. What is read is the state at the position of `b`
before the last block, which the last attention at `c` can read: its mean over the windows with one quotient `x ≠ 0`, and the shares of the
power of that function in the 48 characters (an even spread gives each 0.021). A run *has characters* if one of them holds 0.20 or
more: it *leads*. Those with 0.05 or more are the *winners*. The *divisor* `g` of a set is the greatest number that divides 96 and all of the set. Through
such characters `x` and `x · 5^(96/g)` look the same, so a network that knows `x` by them alone answers at most 1 of `g`.

The marks 0.20 and 0.05 were chosen after three cohort runs were seen (below).

## Seen before the predictions

The ten recorded runs (seeds 0 to 9, updates 50,000 to 441,047) and the cohort runs 100, 101 and 102, all their updates. They gave the questions:

- At the end seeds 0, 3, 4, 6, 8 and 9 hold `x` at `b` in characters, and seeds 1, 2, 5 and 7 in additive waves with an even spread over the
  characters. Those four are the ones that `task.md` says have no table stage.
- In the cohort runs 100, 101 and 102 the spread is even for 10,000 to 25,000 updates; then one character has most of the power within 2,500 updates: 48, 48 (39 from
  30,000 on) and 28. The next are its multiples and sums: 28, 40 = 96 − 2·28, 12 = 96 − 3·28, 16. So first sets have a divisor above 1: 48 then 4 in run 100, 3 in 101, 4 in 102.
- The share answered stands near `1/g`: 0.36 to 0.43 in run 101 from 35,000 to 100,000 (1/3), 0.27 to 0.32 in run 102 from 20,000 to 60,000 (1/4), and goes up when a character
  with a smaller divisor comes (17 in run 101, 23 in run 102).
- The strongest characters of the first table are no longer the strongest at update 5,000.

## Predictions on readings: cohort runs 103 to 131, not looked at when this was written

- **R1.** A character leads in at least 24 of the 29 runs at some reading up to 160,000. At 160,000, 6 to 15 of the 29 have no leader and a wave with 0.10 or more in its place.
- **R2.** The first leader is one of 12, 16, 24, 32, 36, 48, the characters of order 8 or less, in at least 10 of 29 (6 of 48, so 3.6 of 29, by even chance).
- **R3.** The first winners have a divisor above 1 in at least 60% of the runs (even chance for one character: 32 of 48). In at least 85% of the readings with winners of divisor
  `g ≥ 2` the share answered of the triples trained on is at most `1/g + 0.12`.
- **R4.** The first table does not foretell the first leader: its mean rank there, as a share of the characters it is stronger than, is 0.5 ± 0.1. In the last
  reading before it leads the rank is 0.7 or more.
- **R5.** The shares of the table's power correlate with those of the first table by 0.5 or more at update 2,000, 0.2 or less at 5,000 and 0.1 or less at 10,000.
- **R6.** Runs with a leader at `b` at update 50,000 have a table stage (the held-out triples pass 90% before the hidden pairs pass 10%), and runs without
  have none, in at least 85% of the runs.

## Designs of the interventions, with predictions

All runs are the recipe with `--trainer fused --hold 2 1`, seeds 100 to 107 taken as they come, against the cohort run of the same seed. `T` is the update of the first saved
reading of the cohort run with a leader.

- **C1, a tiny push.** The rate 0.010001 in place of 0.01, to update 30,000, 8 runs. If the choice survives that, it is made by something one can name; if not,
  no change of the start, the half or the batches can show more than that they are changes. *Foretold:* the winning at 30,000 correlates with that of the untouched run by 0.35 or
  less, and at most 2 of 8 have the same first leader. *Rule:* if the correlation is 0.3 or more above that of different seeds, the arms `--order`, `--split` and `--start` follow on the same seeds.
- **C2, when is it chosen?** From the cohort's weights at `T − 10,000`, `T − 5,000` and `T − 2,500` with another order of the batches, to `T + 2,500`, 8 runs each (or from the last save before). As `--from` sets the moments to 0,
  the control is the same with the run's own order, from `T − 5,000` and `T − 2,500`. *Foretold* correlations of winning at `T + 2,500` with the untouched run: 0.2, 0.4 and 0.6; controls 0.5 and 0.7.
- **C3, planted in the standstill.** The table at update 10,000 with one character's part times 3 (a share of about 0.02 becomes 0.16), to update 30,000. Arms, 8 runs each: a character of
  divisor 1; one of divisor 3 or 4 in turn; and noise of the same size as the first. For seeds 100 to 107 they are 1, 17, 31, 47, 13, 29, 43, 11
  and 3, 4, 39, 20, 27, 28, 15, 44, by a rule that knows the seed alone. *Foretold:* the planted character leads first in at least 6 of 8 of
  either arm, and in at most 1 of 8 with noise. With divisor 1 the share answered at 30,000 is above 0.6 in at least 5 of 8; with divisor 3 or 4 it is at most `1/g + 0.12` in at least 5 of 8. The planted runs
  get a leader sooner than those with noise.
- **C4, planted in the first table.** The same characters as the first arm of C3, times 3, at update 0, to update 30,000, seeds 100 to 104, and noise of the same size. *Foretold:* forgotten,
  so the planted character leads first in at most 2 of 5, and in none with noise.

Cost: 240,000 + 320,000 + 480,000 + 300,000 = 1,340,000 updates.

## Amended before any run of mine was trained: the characters win at `c`, not at `b`

Read since: cohort runs 103 to 106 at `b`, and 100, 101, 102 and 104 at the position of `c`. In the table stage under 0.01 of the variance at `b` is a function of `x`. At `c`, with `c` held, it is
0.74 to 0.97 from the first good answers on. So `a` meets `b` at `c`. The reading at `c` is of the state after the second block (place 4), at six values of `c`, their powers added; the marks 0.20 and 0.05 and
the divisor are the same. There the winners come as a family: one character and its multiples (43 has 10 = 96 − 2·43 and 33 = 3·43 − 96 beside it; 28 has 40 and 12).

- **R1 to R6 and C1 to C4 are judged at both positions.** Their numbers stay. What they say of the choice I now expect to hold at `c`, and at `b` only once `x` is there.
- **R7**, runs 107 to 131. At the first reading with 0.2 or more of the seen triples answered, `x` has 0.5 or more of the variance at `c` and 0.02 or less at `b`, in at least 80% of the runs.
- **R8**, the same runs. 5,000 updates after a character first leads at `c`, or at the next save, the second strongest there is twice or three times the first (folded into 1 to 48), or the first is twice or three
  times the second, in at least 50% of the runs. Even chance is 4 of 47 at most, 0.09.

Two faults of the marks, found on the readings of runs 100 to 110 and mended before any other: at `c` a character can lead a function of `x` that is nothing, as 48 does in run 100 at update 2,000, so there the
function must have 0.02 of the variance, twice what chance gives. And character 48 is real, so that it has half the power of the others by chance: it is
counted twice where places in a table are compared, and left out of the correlations of tables.

## Added after the first arm of C4 and cohort runs 100 to 110 were read, before the runs that it speaks of

C4's first arm came first, and against the forecast: planted at 0.14 to 0.17 of the first table's power, the character leads in 5 of 5 by update 5,000 and has 0.36 to 0.42 of the seen triples answered then. There is no standstill.
In 7 of the 11 cohort runs 48 leads first, the one real character, and the next ones come in pairs with sum 48: 17 and 31, 19 and 29, 20 and 28.

- **C5, how much is enough?** The same characters and seeds as in C4, times 1.5 and times 2 at update 0 (a share of about 0.045 and 0.077), to update 12,500, 5 runs each. *Foretold:* times 2
  leads first in at least 4 of 5 by 12,500, times 1.5 in at most 2 of 5.
- **C6, races.** Two characters in one first table, each brought to a share of 0.10: the divisor-1 character of the seed (seeds 100 to 105) against 48, against 32 (order 3) and against 24 (order 4), to update 10,000, 6 runs each.
  Counted is who has the larger share at `c` in the first reading with a leader, and at 10,000. The loss is linear in no character more than in another at first: `χ(q − c)`, what the score of `q` has to be, is of one size for every `k`, as all Gauss sums
  are of one size. What differs is that 48 is real, one product `χ(a) χ(b)` in place of four of cosines and sines. *Foretold:* 48 beats the other in at least 5 of 6; 32 and 24 win 2 to 4 of 6, so the order is
  not what counts, only being real.

## Foretold for cohort runs 117 to 131 from runs 100 to 116, before the former were read

In 100 to 116 character 48 leads first at `c` in 11 of 16 runs, and one run, 115, has no leader at all: there `x` is in waves at `b` from the first good answers on.

- **R9.** 48 leads first in at least 8 of the 15. In at least 80% of the runs that it leads, the first reading at `c` with two other winners or more, or with 24 beside it, has two whose sum is 48 (24 counts as a pair with itself). For
  two others drawn evenly that happens in 1 of 46.

## Added after C2 was read

C2 has no two runs from `T − 10,000` that differ by the batches alone, as the others do with 0.97 at `T − 5,000`. So the arm with the run's own order goes from there too, 8 runs, 100,000 updates. *Foretold:* the two orders
from `T − 10,000` agree by 0.3 or less. To pay for it C1 is cut to seeds 100 to 104 before its start.

## Added after C3 was read: why does planting work at update 0 and not at 10,000?

Planted times 3 at 10,000 a character leads first in 2 of 16 runs and falls from 0.16 to about 0.025 of the table within 2,500 updates; at update 0 it wins in 10 of 10 (times 2 and 3). Two things differ: the other weights
are fresh or 10,000 updates old, and the rate is that of the warmup or the peak.

- **C7**, seeds 100 to 104, 5,000 updates each, by exchanging files: *fresh, peak*, the planted start of C4 trained as from update 10,000; *aged, warmup*, the planted model of C3 trained as from update 0; *aged, peak, strong*, the
  model of 10,000 with the character at a share of 0.30. The other two of the four corners are C4 (5 of 5) and C3 (0 of these 5). Counted: the character leads at `c` at the end, or has 0.20 of the table or more. *Foretold:* it is the rate. *Fresh, peak* at most 2 of 5; *aged, warmup* at least
  4 of 5; *strong* at least 4 of 5. This goes over the budget: 1,712,000 updates in all.

C7 went against the forecast: *fresh, peak* 5 of 5, *aged, warmup* 1 of 5, *strong* 2 of 5. It is the age. But of what? At 10,000 the numbers' rows have a common part with 0.88 of their power, so 0.16 of the rest is
only 0.02 of the whole, less than the 0.04 that is too little at update 0 (times 1.5), and the *strong* 0.30 is 0.05.

- **C8**, the last, seeds 100 to 104, from the schedule's update 10,000 to 15,000: the fresh planted table of C4 in the body of 10,000 updates; and the aged planted table of C3 in the fresh body. *Foretold:* the table is what ages, by
  its common part: the fresh table wins at least 4 of 5 in the aged body, the aged table at most 1 of 5 in the fresh body. If the body is what ages, the other way round. 1,762,000 updates in all.
