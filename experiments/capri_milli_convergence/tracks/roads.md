# Why have some seeds no table stage?

Track `roads`, hypothesis D. Program: `capri-milli-mixed why roads`, in `../../capri_milli_mixed/src/why/roads/`.

## Answer

Nothing yet.

## Words

A run stands still at 2% of the held-out triples for 12,000 to 33,000 updates. Its **exit** is the first report that answers
10% of the held-out triples of the pairs `(x, c)` that training sees. There the mean loss of the hidden pairs has either fallen
below 6.0, and the run left **by a rule**, one that holds for pairs it never saw, or it stands above, and the run left **by rote**.
This is the *early rule*. The *late rule* is the brief's: a run has no table stage if 10% of the hidden pairs come before 90% of
the other held-out triples.

## Where the early rule is from

From the ten recorded seeds of `runs/hidden-pairs/l4-w128-f128-b2048-lr1e-2-wd1e-2-hide500`, whose roads were known. This is a choice
made after seeing those ten, and before any run of the cohort was looked at.

| Seed | 1 | 2 | 5 | 7 | 0 | 3 | 4 | 6 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| exit, thousands of updates | 27.25 | 22 | 28.25 | 33.25 | 20 | 15.25 | 17.75 | 25.5 | 12.75 | 14.25 |
| hidden pairs' loss there | 4.36 | 4.09 | 3.83 | 4.06 | 8.40 | 9.34 | 8.03 | 9.37 | 8.80 | 7.91 |
| late rule | no table | no table | no table | no table | table | table | table | table | table | table |

In the standstill the hidden pairs' loss is about 7 in all ten. So the two kinds move it opposite ways at the exit, long before either
event of the late rule. A run can then be judged at its exit, for some 20,000 updates in place of 50,000 to 150,000.

## Stage 1, the cohort: design and predictions

Written before any log of `runs/why/cohort` was looked at. The 32 seeds 100 to 131 are classified by both rules
(`why roads classify`). Is it two roads or one scale? Three scales are asked: the hidden pairs' loss at the exit, the time of the
exit, and the log of the time to 10% of the hidden pairs over that to 90% of the others. Of each the best cut in two groups holds some
share of the variance; a uniform distribution, the flattest with one mode, gives 75% on average, and the chance that 32 draws of it
reach the share seen is the test.

1. 8 to 18 of the 32 leave by a rule (4 of the 10 recorded did).
2. The two rules agree in at least 30 of 32.
3. The hidden pairs' loss at the exit is of two groups: at most 2 of 32 seeds between 5.0 and 7.5, at least 90% of the variance between the
   groups, chance below 0.001.
4. The log of the delay is of one scale: less than 85% of its variance between the groups, chance above 0.05.
5. The exit by rote is the earlier one: of a rote and a rule exit drawn at random it comes first with a chance of at least 0.9.

## Stage 2, the crossed design: design and predictions

Written at the same time. The seeds that left by a rule, `A`, and by rote, `B`, are paired in the order of their numbers, the first
five of each: five blocks. In a block every choice of `A` or `B` for the first weights, the halves with their hidden pairs, and the
batches is run to its exit: eight runs. Two of them, all of `A` and all of `B`, are the cohort's own, and they were chosen by their
outcome; so their first weights are shaken, each times `1 + 10⁻⁴ g`, `g` a normal draw, which moves about 1% of the BF16 weights by
one unit in the last place. They are then new runs like the others, and say how often a road survives the smallest change.

The effect of a factor is the share that leave by a rule with `A`'s level less that with `B`'s, over the 20 pairs of runs that differ in
it alone. 1 is a factor that decides alone, 0 one that does nothing. The test flips the signs of the pairs' differences: if the factor
does nothing, the two runs of a pair could change places.

6. The shaken runs keep their road in at least 8 of 10.
7. The first weights have an effect of +0.4, the halves +0.3, the batches +0.1, each ± 0.2.
8. Hypothesis D holds if the first weights' effect is at least 0.5, with a chance below 0.05, and at least twice that of each other factor.
   After 7 I expect that it fails by the size.

## Stage 1b, the ten recorded seeds again: design and predictions

Written after the first seven seeds of the cohort were in, all of which left by rote (chance 0.6⁷ = 3% if 4 of 10 leave by a rule). The recorded
ten were trained by the recipe trainer of an earlier build, the cohort by the fused trainer. Both take the same first weights, halves and
batches of a seed and differ in rounding alone. So seeds 0 to 9 are trained to their exits by the fused trainer (`roads-plans/again.txt`).

9. If the first weights, the halves and the batches decide, at least 8 of the 10 keep their road. If rounding does, the roads of the two sets
   are no more alike than those of strangers. I expect 7 of 10, so something in between.

**Outcome of 1b.** 9 failed, and by far: all ten seeds left by rote, the four that had left by a rule among them (hidden pairs' loss
8.06 to 10.10 at exits from 13,500 to 30,500). So did the first eleven seeds of the cohort. The check of the program: `f100`, the cohort's seed
100 trained by `why roads train`, gives the reports of the cohort's own run bit for bit. So the first weights, the halves and the batches of
seeds 1, 2, 5 and 7 did not decide their road, and the crossed design of stage 2 has no `A` to cross: no run of the fused trainer has left
by a rule. 4 of 10 against 0 of 21 is more than chance would give (Fisher's exact test, one-sided, 0.7%).

## Stage 1c, the old build: design and predictions

What the recorded runs had and those of today have not is their build, commit `11606d69d`. It summed the gradients by atomics, in an order that
varies, so that two runs of a seed parted by themselves; other changes since then were meant to change speed alone. It is built again
from that commit (`git archive`, outside the repository) and runs seeds 0 to 9 once more, each to its exit.

10. The old build again leaves by a rule in 2 to 6 of 10. If in none, the four recorded were chance or something of that day.
11. If its roads are its seeds', they are seeds 1, 2, 5 and 7 again. I expect that they are not: at most 2 of the four again, and at least one
    of the other six.

If a run of 1c leaves by a rule, the old build does the ten seeds a second time, its weights saved every 1,000 updates: then there are pairs of
runs of one seed, one that left by a rule and one by rote, that differ by rounding alone.

## Stage 2a, twins: design and predictions

Written before any result of 1c. In place of the crossed design, which has no two roads to cross, the question before it: is anything about the
exit decided by the first weights, the halves and the batches together? The recorded runs and those of 1b say hardly: their exits of one seed
come at 12.75 and 30.5 (seed 8), 33.25 and 16.75 (seed 7), and the ranks of the ten correlate by about −0.1. But those are two builds. So each of the
cohort's seeds 100 to 109 gets a twin by today's trainer, with its first weights shaken by `10⁻⁴` as in stage 2 (`roads-plans/twins.txt`).

12. The twins' exits correlate by less than 0.4 in rank with the cohort's. All ten leave by rote.
13. If so, no crossed design of the three can explain the time of the exit, whatever it is in: an effect of any of them would be shared by twins.
