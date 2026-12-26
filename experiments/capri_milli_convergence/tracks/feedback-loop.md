# Track `feedback-loop`: is the ripening a loop between the table and the clock?

**TL;DR.** Not as G puts it. Take the clock out of all that the loss sees, but let the network keep it, and the table still ripens, at half its natural pace. Take the clock out of the *network* as well, and the ripening falls to about nothing. Lend the loss a clock
from outside then, and about a quarter of the pace comes back. So the table needs a clock beside it in the weights; that a clock leaves it less to do in the loss, G's reason, is the smaller part. Five seeds with a table stage, one setting.

Hypothesis G of [`../task.md`](../task.md): a larger clock leaves the table less to do, a table that does less leaves the clock more room, and *"with the clock's part taken out of the loss the table stops ripening"*. A first version of these notes said that this holds. Its cut had taken the clock
out of the network too; a reviewer saw it. What changed is told [below](#what-the-review-changed).

## The answer in numbers

*Pace:* by how much a cut of 12,000 updates shortens the wait for the switch (10% of the hidden pairs right), over 12,000. Untouched training has 1 by definition, a network that stands still 0, and one that is set back less than 0. Mean ± standard deviation over the same five seeds, 106, 107, 111, 112, 119.

| Pace | The loss sees a clock | The loss sees none |
| --- | ---: | ---: |
| **The network has a clock**, held at its size at the start | `held:1` 0.78 ± 0.43 | `unseen:1` **0.50 ± 0.20** |
| **The network has none** | `lent:1` −0.07 ± 0.19 | `held:0` −0.29 ± 0.16 |

- **G to the letter is `unseen:1`, and it fails.** The loss sees the scores without any clock, and the ripening goes on: 0.28, 0.63, 0.59, 0.70, 0.29. The 95% interval of the mean is 0.25 to 0.75.
- **The table itself ripens there.** Moved by hand into the early model it is worth 0.33 and 0.59 of the natural pace, where the wait said 0.28 and 0.59 (seeds 106, 111).
- **The relief in the loss is worth about a quarter of the pace.** Along each row of the table: 0.28 ± 0.25 with a clock in the network (`held:1` against `unseen:1`), 0.22 ± 0.15 without (`lent:1` against `held:0`), above 0 in all ten comparisons, though the two lowest, 0.03, are some 370 updates, within what another order of the batches can do. The mean of both, seed by seed, is 0.25 ± 0.17.
- **A clock in the network is worth more**, 0.78 ± 0.34 down the right column. That number also has the time in which a clock that was held at 0 grows back. Without that, the pace inside `held:0` from 4,000 to 12,000 updates is 0.04 ± 0.29 over eight seeds, 95% −0.20 to 0.28. The table alone, moved by hand, gains 0.18 ± 0.18 there (3 seeds).

`unseen:1` and `held:0` train the table by the same loss, one that sees no clock. They differ in whether the network has one. The scores act on training through the loss alone, so in `unseen:1` the clock can help the table only by the weights that the two share. That is derived. What it does to them is open.

Beside these, in the same unit:

| What was changed | Pace | Seeds |
| --- | ---: | ---: |
| clock held at its size at the start (`held:1`), with seed 8 | 0.73 ± 0.41 | 6 |
| clock held at twice that (`held:2`) | 1.38 ± 0.33 | 6 |
| control: the same spring puts numbers of the clock's size on shuffled candidates and holds them, the clock free (`heldbeside:1`) | 0.74 ± 0.11 | 6 |
| nothing, through this program's loss (`own`) | 1.02, 1.04 | 2 |

## Every wait

Updates from the end of the cut to 10% of the hidden pairs right. `U` is where the cut starts, a saved update of the run. Spring 0.1, batches of order 1001. Seeds 123, 124, 126 and `lent:1` in 106 and 111 were run by the reviewer.

| Seed, `U` | No cut | `held:0` 4,000 | `held:0` 12,000 | `lent:1` 12,000 | `unseen:1` 12,000 | `held:1` 12,000 | `held:2` 12,000 | `heldbeside:1` 12,000 | `held:0` 4,000 from `U + 10,000` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 106, 70,000 | 19,366; 19,878; 19,638 | 25,186 | 22,178 | 21,317 | 16,299 | 14,674 | 8,453 | 11,666 | 12,489 |
| 107, 120,000 | 15,547; 15,625 | 20,450 | 21,656 | 18,163 | 8,026 | 1,789 | −4,831 | 7,031 | 9,235 |
| 111, 50,000 | 16,362 | 20,408 | 19,048 | 18,677 | 9,271 | 7,767 | 2,222 | 8,665 | 9,777 |
| 112, 80,000 | 20,102 | 24,040 | 24,623 | 20,646 | 11,671 | 4,595 | 392 | 9,690 | 13,770 |
| 119, 50,000 | 17,583 | 19,239 | 18,860 | 14,538 | 14,160 | 13,778 | 3,608 | 9,790 | 9,592 |
| 8, 100,000 | 24,397; 25,424 | 33,094 | over 30,000 | | | 19,303 | 4,986 | 14,185 | |
| 123, 100,000 | 20,095 | 20,764 | 24,465 | | | | | | |
| 124, 30,000 | 21,108 | 29,875 | over 30,000 | | | | | | |
| 126, 50,000 | 19,262 | 20,328 | 16,830 | | | | | | |

A negative wait: the switch came during the cut. After `held:0` and `lent:1` the clock has to grow again from nothing, and the wait counts that. So their own unit is the last column: the same 4,000 updates of `held:0`, in a model that aged 10,000 updates with its clock before. That is
worth 1.27, 1.12, 1.06, 1.03, 0.96 an update, mean 1.09 ± 0.12: the lost clock hides no ripeness. What aged there is the whole model. The pace inside `held:0` leaves out seed 8, whose run ended first (its pace is below 0.39), and takes seed 124 at its bound of −0.02.

**The noise of a wait after a cut.** `unseen:1` on the batches of order 1002: 7,950 in seed 107 and 9,131 in 111, 76 and 140 updates from those above. Two orders of an uncut wait differ by 100 to 1,000. No wait after `held:0` or `lent:1` was repeated.

**The table moved by hand**, `cause refit DIR U OUT table OTHER:UPDATE`, then the plain wait. The refit asks the model at `U` for its own scores with the other model's table in them. It does not get all of that, and the clock moves along:

| The table of | Wait, seeds 106, 107, 111 | Clock at the start, times the control's | Lacking of the scores asked for (root mean square) |
| --- | --- | --- | --- |
| the model itself, the control | 20,788; 16,866; 17,355 | 1 | 0.14, 0.12, 0.18 |
| the run at `U + 10,000` | 10,876; 7,688; 8,215 | 1.25, 1.13, 1.14 | 1.65, 1.51, 1.72 |
| after `held:1` 12,000 | 15,261; –; 8,909 | 0.96, –, 1.03 | 1.72, –, 1.67 |
| after `unseen:1` 12,000 | 16,843; –; 10,220 | 0.95, –, 1.03 | 1.84, –, 1.65 |
| after `held:0` 4,000 | 24,286; 17,394; 18,959 | 0.61, 0.71, 0.62 | 1.39, 1.61, 1.62 |
| after `held:0` 12,000 | 21,794; 17,577; 16,889 | 0.62, 0.71, 0.63 | 1.64, 1.77, 1.84 |

The two tables are 2.7 to 4.1 apart, so a refit carries a good part of the other one and not all. The differing clocks do not make these waits: in `s4` a clock refitted to 0.82 and to 1.44 times its size moved the wait by 250 and by −1,500 updates (`capri_milli_mixed/README.md`), and these differ by up to 10,000. The table after `held:0` is first set back, by 3,498, 528 and 1,604
updates in the first 4,000, and from there to 12,000 it gains 0.31, −0.02 and 0.26 an update.

## What is a cause here, and what a reading

**Causes**, each by a change with the rest held:

- A clock in the network, held at a fixed size and hidden from the loss, lets the table ripen at 0.50 ± 0.20 of its pace (5 seeds; the table alone in 2).
- With the network's own clock held at 0 the ripening falls to 0.04 ± 0.29 of its pace (8 seeds).
- What the loss sees of a clock is worth 0.25 ± 0.17 of the pace, with or without one in the network (5 seeds).
- The clock's growth is not needed: at a fixed size the table ripens (`held:1`, 6 seeds by the wait, 2 by the table). So the loop need not turn. Whether growth adds something is not shown. The spring fixes the clock's size but not its share of the scores, which changed by factors of 0.63 to 1.97, and `held:1` was slow, 0.32 to 0.47, in
  the three seeds in which the share did not rise.
- Twice the clock brings the switch nearer, faster: 1.38 against 0.73, higher in six of six seeds by 0.35 to 1.19. This is about the wait. The network then also starts its plain training with twice the clock, and that table was not moved by itself.
- The other arm: ask all but the clock to do without the clock's 8 strongest frequencies (`clock:0`, the first cut), and within 4,000 updates the clock there falls to 9 to 26% of its size in six of six seeds, while it grows by 17 to 41% in the three with an untouched run beside it. The whole clock does not vanish: new ones grow at other frequencies, 0.31 to 0.56 after 12,000 updates.
  That it falls *because* less is left for it is a reading; the control for this cut ran away and there is one seed of it.

**Readings:**

- **All waits follow the clock's share of the scores 2,000 updates after they start.** The track `table-ripening` found this for models changed by hand. Here it orders cuts and refits alike: rank correlations of −0.95, −0.93, −0.94 (seeds 106, 107, 111, with 11, 11 and 12 waits; chance passes 0.62 one time in twenty), −0.93 and −0.89 (112 and 119, 7 waits each).
  So what a cut does to the ripeness shows as how fast the clock comes back afterwards, and "the table ripens" and "the table lets the clock grow" are one finding here. It fails at the bottom: after 4,000 updates of `held:0` the share is higher than after 12,000 and the wait is longer in three of five seeds.
- The table after `unseen:1` looks more like the run's own later table than that after `held:0` does: cosines 0.47, 0.53, 0.53 against 0.38, 0.41, 0.34 (seeds 106, 107, 111). That after `lent:1` does no better, 0.35, 0.34, 0.33.
- Which power of the clock's size the pace goes with is **not** told by these runs. Let the ripeness grow by (clock / clock of the untouched run at that ripeness)^power: over the 12 runs of `held:1`, `held:2` and `heldbeside:1` the switch is missed by 2,824 updates at the power 0.5, 1,941 at 1 and 1,516 at 2, over the 7 of `held:0` by 1,775, 2,126 and 2,406.

**Limits.**

- "No clock" is no function of `q − x − c` in the mean over the rows. The spring does not see a clock whose size or phase hangs on `x`. Functions of `x` and `q − c` keep a root mean square of 0.96 to 1.18 at the end of `held:0`, against 1.5 to 1.9 at `U` (seeds 106, 107, 111). The loss sees those in `unseen:1` too.
- No control takes from the *network* a part of the same size that is no clock. For the loss there is one, `unseen:1`: it loses the same relief as in `held:0`, and the ripening goes on.
- With `κ ≥ 1` the spring lets the whole scale of the scores run off: what the rows have beside the clock and the spike ends between 2.6 and 8.3 in `held:1` and between 3.5 and 8.3 in `unseen:1`, from 4.1 to 5.7 at `U`.
- One setting (rate and decay 0.01, 500 hidden pairs, 4 blocks of width 128), only seeds with a table stage, cuts of 4,000 to 12,000 updates, 14,000 to 25,000 before the switch.
- Announced and not run: the pilot on seed 100 but for the spring's strength, `held:0:24000`, `burden:1`, and the second order of `unseen:1` in seed 106.

## Design

**The springs.** Read each row of scores by the distance `d = q − s` of the candidate from the answer. The mean over a batch at each `d` is the batch's profile. Of its 48 frequencies the middle cosine is the background, a spike at the
answer that a table makes too; the clock is what stands above it, cosine and sine. A spring adds `λ/2` times the squared distance of the batch's clock from a wanted one to the loss. All else is the recipe's: rate, decay, batches. The moments start at 0 in every run, the uncut ones too. After the cut, plain training until the hidden pairs are right.

| Condition | The spring holds the network's clock at | The loss is that of |
| --- | --- | --- |
| `held:κ` | `κ` times the clock at `U` | the scores as they are |
| `unseen:1` | the clock at `U` | the scores less the batch's clock |
| `lent:1` | 0 | the scores and the clock at `U` added |
| `heldbeside:1` | (free) a second spring forces the numbers of the clock at `U` into the scores by shuffled candidates, a Latin square, so that it touches no function of `d` | the scores as they are |

**The strength** was set by a rule before any wait was seen: the least `λ` of 0.01, 0.03, 0.1, 0.3 that holds every amplitude to 0.08 in seed 100 after 1,500 updates of `held:0` and `held:2`. It is 0.1. No amplitude is off by more than 0.06 at the end of any `unseen:1` or `lent:1`, or over 0.02 at the end of `held:0:12000`, where the clocks at `U` have 0.5 to 0.9 at their largest.

**Seeds.** By a rule fixed first: 90% of the held-out triples right at `T₉₀`, 10% of the hidden pairs at `T₁₀ ≤ 160,000`, and a saved `U ≥ T₉₀` with `T₁₀ − U` from 14,000 to 25,000; the first six in the order they were made, seed 8 of `hidden-pairs` and
106, 107, 111, 112, 119 of the cohort; of the first 20 of the cohort these 5 pass. The reviewer took the next three from 120 on, 123, 124, 126.

**The first cut** left the network's clock alone and showed another one to all the rest, at its 8 strongest frequencies only. It leaked, as told above: in seed 106 the pace inside `clock:0` was still 0.66, with a new clock of 0.86 at frequency 27 after 24,000 updates. That the ripening goes on in this cut rests on that one seed. Its controls failed too: `shuffled:0` ran away to 15 times the size of clock and table, `beside:1` brought the switch during the cut (1.68).

## Predictions and what came

| Written before the runs, in commit | Predicted | Came |
| --- | --- | --- |
| `25d546b4b`: `clock:0` | rate 0.2 | 0.20 ± 0.21 over six seeds, but by a cut that leaks |
| `25d546b4b`: a clock of the size at the start, and of twice that | 0.7 and 2, as the rate goes with its square | 0.73 and **1.38** with the spring: the second **failed**. It says nothing against the square: I had worked out the 2 as if the untouched clock did not grow, and with its growth the square asks for 1.36 |
| `25d546b4b`: the shuffled controls | 1 | **failed**: 1.71 with a runaway, and 1.14; seed 106 only |
| `babd9a934`: the rate within `clock:0`, and that G fails | 0.6 | 0.66 and 0.65 in seed 106; the reason given was wrong, as the cut leaks |
| `babd9a934`: wait after `clock:0:24000` | some 8,000 | 8,002 |
| `e7440fee3`: rate within `held:0`; G holds below 0.25 | 0.4, even odds | **0.08**. By the rule G held, but the **rule was wrong**: this cut takes away more than G names |
| `e7440fee3`: `heldbeside:1` | 0.7 to 1.2 | **failed by a little**: 0.74 on the mean, three of six at 0.64 to 0.66 |
| `b9ab98cc5`: inside `held:0` with 10,000 updates of the clock before, and without | 0.8; 0.3 | 1.09; 0.08 |
| `882bcec60`: the later table shortens the wait; the one aged without a clock | by 6,000 or more; by less than a third of that | by 9,912, 9,178 and 9,140; by −1,006, −711 and +466 |
| `e52cee021`: `unseen:1`; G's reason refuted from both sides if the mean is at least 0.39, half of `held:1` | 0.45; 60% for that | **0.50**: by the rule the clock in the network does without its relief |
| `e52cee021`: what `lent:1` adds to `held:0` in seeds 107, 112, 119 | below 0.25 in each, 0.05 on the mean of five | **failed** in all three: 0.29, 0.33, 0.36, mean of five 0.22. So "refuted" is too strong a word for the reason: it is a smaller part |
| `e52cee021`: the table after `unseen:1`, moved | worth its rate times 12,000, to 3,000 updates; clock within 10% | to 620 and 40 updates; clock 0.95 and 1.03 |
| `e52cee021`: `unseen:1` on other batches | within 1,500 updates | 76 and 140 updates (seeds 107, 111) |

Chosen after data: the spring in place of the first cut, the test from `U + 10,000`, the moved tables, the split of the network's clock from the loss's (after the review), and which seeds got a second order (107 in place of 106, to stay within the budget).

## What the review changed

Taken over, after checking each on the stored runs with my own program:

1. The main claim. G holds "in the form in which it was put" is withdrawn: `held:0` is another cut than G's, and G's own fails.
2. "Stops" is a best estimate. The bound is some 0.3 of the pace, now from eight seeds.
3. "What fails to ripen is the table itself, not remains of the clock" is narrowed: the refits' misfit and their clocks were not told, and the table after 4,000 updates was missing. −0.03 ± 0.07 was a setback and a slow gain together.
4. "About three quarters of its pace" at a fixed clock is a mean of unlike seeds, and that growth adds nothing was never shown.
5. "And not with its square" is struck.
6. "The clock's size follows what the rest leaves it" is now the bare finding on 8 frequencies.
7. All paces stand in one unit. The clock 1,000 updates after the release is lower after 12,000 updates of `held:0` than after 4,000 in all six seeds (0.14 to 0.28 against 0.16 to 0.45), so those two waits do not start alike.

Not taken over, or not as put:

1. *"A clock that only the loss sees gives the table at most about 0.07 of its pace."* That was two seeds. In five it is 0.22 ± 0.15, and the three new ones have 0.29 to 0.36.
2. *The clock's share explains the pace of `held:1`* (correlation 0.94, found after the data). The number comes again. But in the control `heldbeside:1` the same correlation is −0.26: the share fell to 0.58 and 0.68 in seeds 107 and 112, and they ripened at 0.71 and 0.87. So it is told above as a limit and not as a reason.
3. *`held:0` in the unit of the uncut wait is −0.24 ± 0.18.* I get −0.29 ± 0.16 from the same waits. Nothing hangs on it.

## Checks and commands

Programs: `capri-milli-mixed why feedback-loop` (`src/why/feedback_loop.rs` and its folder), no change in shared code; `parts` and `pace` come after the reviewer's programs and give his numbers. Known answers in the tests, 20 of them: a clock found beside a spike and a table; the softmax against binary64; each cut's gradient against the plain gradient of
scores changed by hand; the springs find what was put in and nothing beside it; waves of known size go to their classes. On the card, 12,000 updates by this program's loss with nothing changed (`own:0:12000`) give the paces 1.02 and 1.04.

```
B=target/release/capri-milli-mixed; R=runs/why/feedback-loop; C=runs/why/cohort
# KIND:SIZE:LENGTH[:SPRING], order 1001, at most 36,000 updates after U, ended at 10% of the hidden pairs
$B why feedback-loop cut $C/s106 70000 $R/after-review/unseen-1-12000/s106/run.jsonl 1001 36000 save=end until=0.1 unseen:1:12000:0.1
$B cause refit $C/s106 70000 $R/refit/s106/later-table/model table $C/s106:80000
$B why feedback-loop cut $R/refit/s106/later-table/model 70000 $R/refit/s106/later-table/run.jsonl 1001 42000 own:0:0
# Without the graphics card: the waits, paces and shares; all 48 frequencies; the parts of the scores; the powers of the clock
$B why feedback-loop outcome $C/s106/train.log:70000 $R/stage2/*/*/run.jsonl $R/refit/*/*/run.jsonl $R/review/*/*/run.jsonl $R/after-review/*/*/run.jsonl
$B why feedback-loop waves $R/stage2/s106/held-0-12000/end-held-0-12000:82000
$B why feedback-loop parts U=$C/s106:70000 later=$C/s106:80000 held:0=$R/stage2/s106/held-0-12000/end-held-0-12000:82000
$B why feedback-loop pace $R/stage2/*/own*/run.jsonl $R/stage2/*/held*/run.jsonl
```

Each run has its command, commit and log in its folder. Updates on the card: 1,666,500 before the review, 390,750 by the reviewer, 298,500 after it.
