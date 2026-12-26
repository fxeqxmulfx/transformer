# What grows during the standstill, and what ends it?

Track `standstill` of [`../task.md`](../task.md). Program: `capri-milli-mixed why standstill` in
`../../capri_milli_mixed/src/why/standstill.rs`. Runs: `../../capri_milli_mixed/runs/why/standstill/`.

## Answer

**What the scores make of `a` and `b` together grows through the whole standstill, and it ends when one character of `x` grows out of it.**
*Lift* is how far the score of the right answer stands above its mean had `x` been another residue; it is the sum of 48 parts, one for each pair of characters of `x`.

- *What grows (reading).* The lift on the triples trained on, at first memory: 1.4e-4, 9.9e-4, 5.1e-3 and 2.0e-2 at updates 7,500, 10,000, 12,500 and 15,000, the mean of the seven seeds that
  leave after 17,500. That is e-fold every 1,300 updates, later every 1,800. Out of it the lift of one character on held-out triples leaves the level of chance 4,250 to 6,500 updates before the exit (3 seeds) and
  grows e-fold every 570 to 830.
- *Its size foretells the exit (reading, 32 seeds).* The largest held-out lift of a character and the exit have the rank correlation −0.60 at 7,500, −0.83 at 10,000 and −0.92 at 15,000; ten times the
  lift at 10,000 is an exit 2,700 updates sooner, with much spread (R² 0.37).
- *Enlarging it ends the standstill (cause, 6 seeds).* The smallest change of the weights that gives the quadratic character a lift of 0.001 at 7,500 brings the exit within 1,250 updates in 5 of 6. The same
  weights without it take 6,500 to 21,500, and after an equally large change for a scrambled answer 0 of 6 leave in the 1,500 updates watched. Made at 5,000 it brings the exit at 6,250 to 8,500 in 4 of 6; of 42
  recorded runs none left before 10,000.
- *A small one is lost (cause).* A lift of 0.0001 falls to a tenth or less within 500 updates in 6 of 6; 1 of 6 leaves within 5,000, and one more was on its way. So it is not a plain saddle, on which a tenth of the size would only cost a fixed time.
- *Noise can hold the standstill (cause).* A random walk added to the weights, 2 to 4 times the variance of the walk that training makes by itself, and 0 of 6 leave by 30,000, against 6 of 6 by 20,000 with the
  same restarts and no walk. Half of it makes the exit later in 6 of 6.
- *The spread of exits is largely the luck of the batches.* From the same weights at 7,500, other batches spread the exit by a standard deviation of 3,700 (three orders, two runs cut off) to 4,500 updates (with the recorded run);
  the 32 seeds of the cohort by 4,600. Another character wins under other batches in 6 of 6 seeds.

Hypothesis A is half right: something does grow by its own share all the time and its size does tell the time left, but noise decides whether a small one keeps growing.

## Words

- *Leaving*, the exit: the first report, every 250 updates, with a held-out loss under 4.3. Whoever knows `c`, the hidden pairs and whether `a` is 0 has 4.463. The accuracy of 4% of `task.md`
  comes later in runs whose first step is the quadratic character (index 48): it alone leaves `ln 48 = 3.87` and 2 to 3% right.
- *Seen* lift is over the triples trained on (memory and rule), *held-out* lift over the other triples of the same pairs (rule only). *Chance* is the root mean square of the parts that belong to two different characters.
  The largest of 48 parts is 2 to 3 times chance when there is nothing. The *lead* is the character with the largest held-out part.
- *Joint* part: the mean square of the scores that no sum of a function of `a, c` and one of `b, c` makes.
- *Wear*: the share of a lift that a random walk of the weights takes off per update.

## Readings

- The joint part dies first: 8e-4 at 500 and 6e-6 to 7e-6 at 4,000 to 5,000, the end of the warmup (3 seeds). Then it comes back: 8e-5, 5e-4, 3e-3, 1e-2 at 7,500 to 15,000 in the seven late seeds.
- Every 500 updates (E0; 102, 104, 107; the losses are those of the recorded runs to the last digit). The lead goes above 5 times chance and stays there from 6,500, 5,250 and 4,250 updates before the exit. In seed 107 the
  character 27 leads until 1,000 updates before the exit; then 48 overtakes it.
- Over the 32 seeds (E13), at each snapshot before the exit:

| Held-out lift of the lead | Readings | Updates left, mean | Spread | Range |
| --- | ---: | ---: | ---: | --- |
| under 1e-5 | 19 | 11,200 | 5,100 | 3,000–21,250 |
| 1e-5 to 1e-4 | 40 | 8,000 | 4,000 | 3,000–18,750 |
| 1e-4 to 1e-3 | 25 | 5,200 | 3,000 | 1,500–13,750 |
| 1e-3 to 1e-2 | 11 | 2,200 | 800 | 1,000–3,250 |
| over 1e-2 | 15 | 1,100 | 800 | 250–2,750 |

- One character's share of the table's rows is 2.5 to 3% by chance. Over 4.5% it warns 250 to 3,250 updates before the exit (21 readings); under 3.2% it says nothing (500 to 21,250). `foretelling` found this first.
- What does *not* foretell: the part of the rows that they do not share grows 0.10, 0.12, 0.14, 0.16, 0.19, 0.22 at 7,500 to 20,000, within 0.02 in every seed more than 2,500 updates before its exit (`warmup` found the collapse
  before it); its rank correlation with the exit is −0.14 at 7,500 and −0.11 at 10,000.
- The heads close within 500 updates, each looking only at its own position, and open again from 7,500 on. Opening or holding those of the first block by hand moved the exit no more than the same done to the last (E5, E6).
- Wear: 100 independent steps of the rate take 17 to 28% of the lead's lift (7 seeds), 25 steps 4 to 5%, 400 steps 50 to 65%: 0.0017 to 0.0034 an update. The table makes 0.0013 to 0.0016 of it, all other matrices
  0.0003 to 0.0008. The walk that training makes itself (E11) is 0.51 to 0.59 of such steps in the table, 0.60 to 0.69 in the median matrix, and takes 11 to 15% in 100 updates: 0.0011 to 0.0017 an update. The lead's net growth in the
  same 100 updates is 0.0004 to 0.0032. So wear and growth are of one size.
- The matrices grow from 0.089 to 0.70, as a walk of independent steps against the decay does: `√(rate / (2 · decay)) = 0.707`.

**A correction.** The first readings, on the processor, took 4 of the 97 values of `c`. The lift differs much between them: for seed 104 at 10,000 they gave 0.0028 for the character 43 and all 97 give 0.036, on the
processor and on the card alike. Notes written on them ("the size at 7,500 says nothing") were wrong. The shares of wear compare a model with itself on the same `c`, and E11 confirms them over all.

## Design

`exits` trains on from a snapshot with fresh moments, the recorded halves and the batches of an order, and stops at the exit or at 30,000. Seeds 101, 102, 105, 107, 108, 110, chosen because they leave after 16,000.
Arms start from the same weights at 7,500 and draw the same batches. The control is `half` with the recorded order.

| Experiment | What is changed |
| --- | --- |
| E0 | nothing: seeds 102, 104, 107 from 0, the lift every 500 updates |
| E1 | the order of the batches: the recorded one, 1 and 2 |
| E2 | `rate:0.5`; `scale:2`, `scale:0.5` multiply every matrix but Up: the same scores under half or twice the relative step |
| E3 | `edit character:48 to-…`: the least change of the weights that gives the character 48 a lift of 0.001, 0.01, 0.1. Sham: every matrix moved as far for the lift of a scrambled answer |
| E4 | `whole`: every triple of the pairs that are not hidden is trained on, so there is no memory apart from the rule |
| E5, E6 | `open:0`: queries and keys of the first block as at the start; `hold:0`: the same held there from update 0. Shams `open:3`, `hold:3` |
| E7 | `rows:11:0.08`: the character 11 given 8% of the table's rows' power |
| E8, E9 | `walk:1`, `walk:3`, `walk:0.5`: after every 250 updates each weight takes the random walk of so many times the variance of independent steps of the rate, and each matrix gets its size back. Control `walk:0`: the same restarts |
| E10 | `apart:0.22`: the differences between the table's rows made as large as they are at 20,000 |
| E11 | `twins`: pairs of runs on other batches for 100 updates; half their difference is the noise of training |
| E12 | 1,500 updates: the sham of 0.001; the joint part raised with no aim at the answer; the implant of 0.001 under `walk:0` and `walk:1`. 5,000 updates: implants of 0.0001; of 0.001 of the character 11; of 0.001 at update 5,000 |
| E13 | nothing: the 32 seeds of the cohort read over all `c` |

## Exits, in thousands of updates (– : none by the end of the run)

| Arm | 101 | 102 | 105 | 107 | 108 | 110 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| recorded run | 27.25 | 16.5 | 17.5 | 17.25 | 20.25 | 18 |
| **control**, recorded order | 14.5 | 22 | 29 | 24.25 | 16.75 | 14 |
| order 1 / order 2 | 18.25 / 19.25 | 16 / 21.75 | 22 / – | 17.5 / – | 17.5 / 14.25 | 17.5 / 15.75 |
| `rate:0.5` | 22.75 | 27.5 | – | – | 13.5 | – |
| `scale:2` / `scale:0.5` | 21.25 / 23.75 | 18.25 / 19.75 | 25.5 / 17.25 | – / 15.5 | 13.75 / 16.25 | 22.5 / 17.75 |
| `whole` | 18.5 | 20.75 | 25 | 16.25 | 16.5 | 23 |
| `open:0` / `open:3` | – / 14.5 | 13.75 / 24.25 | 25 / 15.5 | 15.5 / 16.25 | 13.75 / 16.25 | 20.75 / 15.25 |
| `hold:0` / `hold:3`, from 0 | 17 / 20 | 28.75 / 19.75 | 19 / 13 | 14.5 / 17.5 | 14.5 / 10.5 | 15.75 / 16.25 |
| `rows:11:0.08` (to 22.5) | 20.5 | 20.25 | 15 | 18.5 | 19.25 | 14.75 |
| `apart:0.22` (to 22.5) | 18.75 | 17.25 | 16 | 15.5 | 12 | – |
| **`walk:0`** | 17.5 | 15.25 | 19.25 | 17 | 16.5 | 20 |
| **`walk:0.5`** (to 40) | 20.5 | 21.5 | 21.5 | 22 | 19 | 21.75 |
| **`walk:1`**, **`walk:3`** | – – | – – | – – | – – | – – | – – |
| **implant 0.001** (to 9) | – | 8.5 | 8.5 | 8.75 | 8.75 | 8.75 |
| its sham (to 9) | – | – | – | – | – | – |
| implant, `walk:0` / `walk:1` (to 9) | – / – | 8.5 / – | 8.5 / 8.75 | 8.75 / – | 9 / 9 | 8.5 / 8.5 |
| implant 0.0001 (to 12.5) | – | – | – | – | 11.75 | – |
| implant 0.001 of character 11 (to 12.5) | – | – | 10.25 | – | 10.25 | 10.5 |
| implant 0.001 at 5,000 (to 10) | – | – | 7.25 | 8.5 | 7.5 | 6.25 |

The implanted character leads at every exit after an implant, also 11, which leads in 1 of the 76 exits without one. Every implant first shrinks, most of them 10 times or more. Where it fails its lift is under 6e-5 after 500 updates; but some that won had been as low (seed 105 at 5,000: 1.4e-5) and came back, so the size alone does not decide. Under `walk:1` the
implant's lift at 8,500 is smaller than under `walk:0` in 6 of 6. `walk:3` loses even what `c` tells (held-out loss 4.55); `walk:1` keeps it (4.50 to 4.53, as `walk:0` has at 12,500).
Three of the runs at half the rate remember single triples in place of the rule: at 30,000 the loss is 4.15 to 4.19 in training and 4.91 to 4.95 held out.

## Predictions, written before the runs they speak of, and their outcomes

1. E0: the character of the exit grows 100 times in the last 2,500 updates; none is above 5 times chance from 7,500 to 5,000 before it. **Failed**: about 50, 99 and 1,000 times; the second holds in 1 of 3. The growth is slower and starts sooner.
2. E1: the spread over orders is at least half of that over seeds. **Held**: 3,700 or more against 4,600.
3. E2: `rate:0.5` and `scale:2` sooner in at least 4 of 6, `scale:0.5` later in at least 5 of 6. **Failed**: 1, 3 and 2 of 6. Half the rate is *later* in 5 of 6.
4. E3: implants of 0.001 and 0.01 shrink in 4 of 6 or more, that of 0.1 grows and leaves within 2,500. **Failed**: that of 0.001 leaves in 5 of 6. The larger ones say nothing: one straight move cannot reach them (0.004 to 0.03 for
   0.1) and breaks the network (loss 5 to 95).
5. E4: `whole` later in at least 4 of 6. **Failed**: 2 of 6. Memory is not needed for the exit.
6. E5: `open:0` sooner in at least 5 of 6, the sham not. **Failed**: 4 of 6, and the sham 3 of 6.
7. E6: `hold:0` leaves before 10,000 in at least 4 of 6. **Failed**: 0 of 6.
8. E7: `rows:11:0.08` sooner in at least 5 of 6, 11 leading at the exit in at least 4. **Failed**: 3 and 0 of 6. A character in the table alone is not what grows.
9. E8: `walk:1` later than `walk:0`, or never, in at least 5 of 6, `walk:3` never in at least 5. **Held**: 6 and 6.
10. E9: `walk:0.5` leaves in at least 4, later than `walk:0` in at least 5 of 6, its wait at least 1.5 times as long in the median. **Held, held, failed**: 6, 6, and 1.29 times.
11. E10: `apart:0.22` sooner in at least 5 of 6. **Failed**: 4 of 6. (Its arms for the walk in the table and in the matrices alone never ran.)
12. E11: the walk of training is 0.5 to 1.3 steps of the rate in the median matrix and takes 10 to 35% of the lead's lift in 100 updates in at least 4 of 5 seeds. **Held**: 0.60 to 0.69, and 11 to 15% in 5 of 5. The same walk with
    its weights in another order takes 7 to 9%: the noise of training is aimed at what is there, by a factor up to 2.
13. E12, exits of 6: sham at most 1 (**held**, 0); `joint` at most 2 (0, but its edit broke the network in 5 of 6: no evidence); `walk:0` at least 4 (**held**, 5); `walk:1` at most 2 (**failed**, 3); 0.0001 at least 4
    (**failed**, 1); character 11 at least 4 (**failed**, 3); at 5,000 at least 4 (**held**, 4).
14. E13: a lead over 5 times chance leaves within 7,000 in at least 90% (**failed**, 58 of 66), one under it takes more than 4,000 in at least 90% (**held**, 42 of 44); rank correlation of the lead over chance with the exit at least as
    strong as −0.6 at 10,000 (**held**, −0.81) and weaker than −0.5 at 7,500 (**held**, −0.38); of the joint part at 7,500 at least −0.4 (**held**, −0.67; −0.51 over the 25 seeds not seen before).

Changed before the runs they touch, for the queue and the budget: E0 cut from eight seeds to three, E1 from four orders to three, E7 and E10 to 22,500 and without their shams, which were to follow only if the arms left sooner.
E8 to E13 were designed after seeing earlier results; which ones is in the history of this file.

## Limits

- Six seeds an arm, and exits from the same weights scatter by about 4,000: only effects such as those of the walks and the implants show. The nulls of E2, E4 to E7 and E10 rule out large effects alone.
- The sham moves each matrix as far as the implant, but raises the joint part less (1e-4 to 0.2 against 7e-3 to 6). A control that raises it as much and leaves the network whole is missing. That the implanted character, 11 too, is the one
  that wins speaks against the joint part doing it.
- An implant is not a natural lift: it ends the run in 1,000 updates, where a natural one of 0.001 to 0.01 takes 1,000 to 3,250. Nor did I shrink a natural one, or carry one over to another seed.
- The added walk moves every weight, also those that serve `c`, once in 250 updates. It shows that noise can hold the standstill, not that the noise of training alone does.
- The slope of the whole lift is 3.4% too large in the test of the gradients, cause unknown. The slopes of characters and of the joint part, which the edits went by, are right to 0.4%.

## Commands

Everything trains with the fused trainer; about 1,624,500 updates in all, 8% over the budget. Each folder of the runs has its `command.txt` and `commit.txt`; the scripts are `turn-*.sh` there.

```
capri-milli-mixed why standstill exits OUT.jsonl UNTIL EVERY AFTER SETTINGS DIR:UPDATE:ORDER,...
capri-milli-mixed why standstill edit DIR:UPDATE OUT character:48 to-0.001
capri-milli-mixed why standstill read OUT.jsonl DIR:UPDATE,...          # on the card; read-slowly SHIFTS on the processor
capri-milli-mixed why standstill twins OUT.jsonl UPDATES PAIRS DIR:UPDATE...
capri-milli-mixed why standstill blur OUT.jsonl UPDATES DRAWS SHIFTS all|rows|rest DIR:UPDATE...
cargo test --release why::standstill                                    # and with -- --ignored on the card
```
