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
come at 12.75 and 30.5 (seed 8), 33.25 and 16.75 (seed 7), and the ranks of the ten correlate by 0.18. But those are two builds. So each of the
cohort's seeds 100 to 109 gets a twin by today's trainer, with its first weights shaken by `10⁻⁴` as in stage 2 (`roads-plans/twins.txt`).

12. The twins' exits correlate by less than 0.4 in rank with the cohort's. All ten leave by rote.
13. If so, no crossed design of the three can explain the time of the exit, whatever it is in: an effect of any of them would be shared by twins.

## What was seen next, and withdrawals

Written after 25 seeds of the cohort were in, and after a look at 50 repeats of track `foretelling` (`runs/why/foretelling/repeats`: from the first
weights, 5,000 and 10,000 updates of `s100` to `s109`, on batches of another order). All of this is choice after seeing data.

- **Leaving by a rule is there in today's build too**: `s115` and `s122` of the cohort, and one repeat, `s102` from 5,000 updates on with another order,
  whose original left by rote. So 1c has lost its point: the old build differs by how often, if at all. Its runs and the twins of 2a
  were taken off the queue before they had started, and predictions 10 to 13 are untested.
- **What the runs that leave by a rule share** is what they are before it. In all of them the loss on the held-out triples has climbed to 4.66 to 4.78, while that of the triples
  trained on has fallen to 4.25 to 4.37: they know a part of their triples **by rote**. The runs that leave by rote do so before that, at 4.4 to 4.6. (The
  names cross: a run that knows triples by rote leaves by a rule, one that does not learns a table of pairs. So below I say *memory* for the first.)
- So let the **memory** of a run be its held-out loss less its training loss, 500 updates before the first report that knows a character of `x` (held-out loss below 4.2, or 4% right).
  Over the 45 whole runs so far (25 of the cohort, 10 recorded, 10 of 1b) it is −0.01 to 0.23 in the 39 that left by rote and 0.28 to 0.51 in the six that left by
  a rule: no overlap. The time of the exit does worse: a rote exit is the earlier one with a chance of 0.87.
- At the exit by a rule the clock is there at once: its shape has 370 of the scores' mean square in `s115` at 30,000 (track `clock-waves`), 0.008 in `s101`, which left by rote, there.
- Track `data-size` has runs on 72 of the 97 values of `c`, whose memory grows faster: they leave by a rule at 18,750 and 19,500 with a memory of 0.65. Its run on 90% of
  the triples has no memory, and leaves by rote as late as 26,500.

## Stage 3, is it the memory? Design and predictions

**The guess.** The standstill is a race. If a character of `x` grows in the weights first, a table of pairs is built on it. If the memory of single triples comes first, what ends it is the
clock. Which wins is not laid down in the first weights, the halves or the batches; small pushes decide it, for some 15,000 updates. The recipe
is that of the cohort, the runs go on from its saved weights with AdamW's moments at 0, and the plans are in `roads-plans/`.

| Plan | Runs | What is changed | Control |
| --- | ---: | --- | --- |
| `twins` | 6 | three copies of `s115` and of `s122`, first weights shaken by `10⁻⁴` | the seeds themselves |
| `fewer` | 10 | `s100` to `s109` from 7,500 on, half of their training triples, so that the memory grows faster | the cohort's ten runs; the repeats from 5,000 and 10,000: 1 of 40 left by a rule |
| `all` | 10 | the same from 7,500 on, all triples of pairs not hidden, 1.86 times as many, so that no memory can grow | the same |
| `erase` | 16 | `s115` from 27,500 and 25,000, `s122` from 25,000 and 22,500: held-out triples in place of those trained on; two orders | the same triples, the same orders |
| `when` | 12 | `s115` and `s122` from 10,000, 15,000 and 20,000, two new orders each | |
| `parts` | 12 | the late model with its FFNs, attentions or rows of 10,000, and the model of 10,000 with those of the late one | each other |

14. `twins`: at most 2 of 6 leave by a rule. If the first weights, the halves and the batches decided, all 6 would.
15. A memory of 0.35 or more says a rule and less says rote, right in 90% of all runs of this stage that know a first character, and of the cohort's seeds 125 to 131.
16. `fewer`: at least 6 of 10 leave by 30,000, and at least 7 in 10 of those by a rule.
17. `all`: none by a rule, however late. If lateness did it, the runs that leave after 26,000 would.
18. `erase`: on the same triples at least 7 of 8 leave by a rule, on others at most 3 of 8. If more do, the memory has done its work before, and what it built stays.
19. `when`: from 10,000 at most 1 of 4 by a rule, from 20,000 at least 3 of 4.
20. `parts`: the memory is in the FFNs. The late model with early FFNs has less than half of its memory in the first reports and leaves by rote, with early
    attentions or rows by a rule; the early model with late FFNs leaves by a rule, with late attentions or rows by rote.

**Outcome of `fewer`: 16 failed.** None of the nine runs that fitted in the turn left at all by 30,000 (the tenth, seed 109, was left out). On a quarter of the table the memory runs away:
0.3 at 10,000, 0.54 at 11,000, 0.8 at 12,000 and 2.3 to 2.4 at 30,000, where 19% of the triples are right by rote and no character has come. So the
prediction was wrong about what so much memory does, but the ten seeds had all left by rote from the same weights on twice the triples, with their first character at 11,500 to 27,250.

## Stage 3b, a memory lent early: design and prediction

Written after `fewer` and the first eight runs of `erase` (from 27,500 and 25,000: four of four by a rule on the same triples, four of four by rote on others), before any other run of stage 3. `erase` takes a memory
away late; this gives one early. The runs of `fewer` again, but from 12,000 on with all of their triples (`roads-plans/loan.txt`): the memory of 0.8 on one half of them is one of
0.4 on the whole, as much as a run that leaves by a rule has at 27,000, on weights of 12,000 and at a time when most of the ten are about to leave by rote.

21. At least 6 of the 10 leave by 32,000, and at least 7 in 10 of those by a rule. The control is the cohort's ten, 0 by a rule, and the 40 repeats, 1.

**Outcome of `erase`: 18 held.** From the same weights, at the same update, by the same batches' draws: on the same triples 8 of 8 leave by a rule, on others 0 of 8 (table below). Two seeds, four checkpoints.

## Stage 3c, how much of the memory? Design and prediction

Written after `erase`, before any run of it. The same four checkpoints, with 25, 50 or 75% of the training triples replaced by held-out ones, or all of the
held-out ones added to them (`roads-plans/swap.txt`, 16 runs). What the memory is worth after that, held-out less training loss, is some 0.75, 0.5, 0.25 and 0.54 times the
0.4 to 0.5 of before.

22. By a rule: 4 of 4 at 25%, 2 of 4 at 50%, at most 1 of 4 at 75% and with all.

## Stage 3d, which half is by rote? Design and prediction

Written after `erase` and after a reading of `s115` at 30,000 (`analyze`, `why roads bases`), before any run of it. The reading: when `s115` leaves by a rule one additive wave, frequency 4, takes 40% of the
rows' power, which had 3% before; at `b` the third FFN writes `x = a / b` with 83% of it in that one wave, and the last attention adds it to `c`. No character of `a`, `b` or `x` stands out. But a wave
of `a / b` cannot be had from waves of `a` and `b` by any product: it needs a table of the 9,216 divisions. The runs that leave by rote have one character in the rows in place of the wave (9 to 28% of the power).

**The guess: both roads learn one half by a rule and the other by rote.** One divides by a rule, characters, and adds by rote, a table of pairs `(x, c)`: there the hidden pairs are wrong. The other divides by rote, a table of
pairs `(a, b)`, and adds by a rule, waves: there the hidden pairs come right. The memory of single triples would then be what the table of divisions is made from: it tells `(a, b)` apart.

**The test**: from shortly before their exit on, `s115` and `s122`, which leave by a rule, and `s101`, `s108` and `s127`, which leave by rote, no longer see any triple of 500 of the divisions
(`roads-plans/divisions.txt`). The reports score held-out triples of those apart.

23. Where the run leaves by a rule, the left-out divisions are at the last report right at most a quarter as often as the other held-out triples; where it leaves by rote, at least three quarters as often.

**Outcomes of the first turn** (`loan`, `swap`, `divisions` whole, seven of the ten of `all`). 21 failed by its second half: 7 of 10 left, 4 of the 7 by a rule and 3 by rote, where I said 7 in 10. 22
held at 25, 50 and 75% (4, 2 and 0 of 4), and failed with all of the others added (2 of 4). 23 held in all five. 17 holds in the seven. The numbers are in the tables below.

## Stage 3e, the same on four more seeds: design and prediction

Written after those. `erase` had two seeds. The four runs of `loan` that left by a rule are seeds that by themselves left by rote, `s101`, `s102`, `s105` and `s109`. They are trained again with their
weights saved some 2,250 updates before the exit (`lent`), and from there `erase` and `divisions` are done on them, one order each (`again-on-four`).

24. On the same triples 4 of 4 leave by a rule, on others at most 1 of 4.
25. With 500 divisions left out, these are right at most a quarter as often as the other held-out triples in each run that leaves by a rule.

The limits of `parts` are cut to 40,000 and 30,000 before any of its runs, for the budget.

**Outcomes of the second turn** (`lent`, `again-on-four`, `when`, four of the six of `twins`). 24 held: 4 of 4 and 0 of 4 (three by rote, `l109` on its way there by rote at the limit). 25 held in all four. 19 held at 20,000 (4 of 4) and failed at
10,000 (2 of 4, both `s122`); from 15,000 it is 4 of 4 already.

## Stage 3f, do the two roads meet? Design and prediction

Written after those. Both roads end with a clock. One of them gets there with the divisions in a table, the other with them done by characters. `onward` leaves 500 divisions out, as `divisions` does, and goes on: `s122`, by a rule, from
22,500 to 62,500; `s120`, by rote, whose hidden pairs come right as early as 27,000, from 12,500 to 42,500, through its switch to the clock.

26. In `s122` the left-out divisions are still right at most a quarter as often as the others at 62,500. In `s120` they are right at least three quarters as often, also when 90% of the hidden pairs are right.

**Outcomes of the third turn** (`onward`, `twins`, `all`, `parts`). 14 held (1 of 6), 17 held (0 of 10), 26 held in both. **20 failed**: not the FFNs but the attentions. The late model with early attentions leaves by rote in both seeds; with early
FFNs by a rule in `s115` and by rote in `s122`; with early rows by a rule in both. The model of 10,000 with the late attentions of `s115` leaves by a rule after 2,500 updates, with its FFNs or rows by rote.

## Stage 3g, the parts on four more seeds: design and prediction

Written after those. `parts-on-four`: the four runs of `lent` with their attentions or FFNs of 7,500, where they began, and the models of 7,500 with the late ones; 16 runs, the last for the budget.

27. The late model with early attentions leaves by rote in at least 3 of 4, with early FFNs in at most 2. The early model with late attentions leaves by a rule in at least 2 of 4, with late FFNs in at most 1.
