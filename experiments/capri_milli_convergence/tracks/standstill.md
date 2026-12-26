# What grows during the standstill, and what ends it?

Track `standstill` of [`../task.md`](../task.md). Program: `capri-milli-mixed why standstill` in
`../../capri_milli_mixed/src/why/standstill.rs`. Runs: `../../capri_milli_mixed/runs/why/standstill/`.

Under way: the design and the predictions below were written before the runs that test them.

## What was read before any run of this track

On the snapshots of the cohort's seeds 100 to 107, on the processor. These seeds are the exploration: every number that the
predictions lean on was seen here first.

- *Leaving* is the first report whose held-out loss is under 4.3. Whoever knows `c`, which pairs are hidden and whether `a` is 0,
  and nothing more of `x`, has 4.463. The accuracy of 4% that `task.md` takes comes later in the runs whose first step is the
  quadratic character: knowing it alone leaves `ln 48 = 3.87` and 2 to 3% right.
- *Lift*: the mean score of the answer less its mean had `x` been another nonzero residue. It is the sum of 48 parts, one for
  each pair of characters `χ, χ̄` of `x`, and while the softmax is flat it is what `x` takes off the loss. Read on the held-out triples
  of the pairs trained on, it holds no memory of single triples; on the triples trained on it holds both.
- The scores' dependence on `a` and `b` jointly is not small and growing from the start. It dies first: of the state at `c` its share
  is 3% at the start, about 1e-6 at update 1,000 and 1e-11 (seed 101) to 1e-3 (seed 104) at update 5,000, the end of the warmup.
  Then it comes back, about three times as large every 2,500 updates.
- What comes back first is memory. In seed 101 the lift on the seen triples grows 1e-5, 1e-3, 4e-3, 1e-2, 3e-2, 7e-2 at 7,500 to
  20,000, evenly over all 48 characters, and the held-out lift stays within twice the spread of chance.
- The held-out lift of one character leaves the level of chance only 2,500 to 7,500 updates before the exit, and then grows
  by 20 to more than 3,000 times in 2,500 updates (seeds 100, 101, 104, 107).
- The heads close. At the start each head gives its own position half of its weight at `b` and a third at `c`. At update 500 all 16 heads, in
  all four seeds read there (100, 101, 104, 107), look at their own position alone, but for windows of `a = 0`: 1 to 2% of the weight at `b` goes to `a`, and `x` cannot be
  computed from what `b` holds. They stay so until 7,500 to 10,000, but for a head or two that look at `a` from both places whatever
  `b` is. Then the heads of the first block open again, one after another, to 20 to 50%, and after the exit two to four of them look at `a` alone
  from `b` (nine of the eleven seeds 100 to 110; in seeds 100 and 106 a head of the second block does part of it).
- A character of the table's rows: the largest share that one of the 48 pairs of characters has of the rows' power is 2.5 to 3%, what chance gives, from 7,500 until
  2,500 to 5,000 updates before the exit, and 5 to 19% at the exit (13 seeds, 100 to 112). The track `foretelling` found this first.
- One thing does grow all through the standstill, by nearly the same factor in every seed. The 97 rows of the table become alike in the warmup: the part of the
  normed rows' mean square that they do not share falls from 0.98 at update 1,000 to 0.09 at 5,000 (the track `warmup` found this first), and then rises, 0.10, 0.12, 0.14, 0.16, 0.19,
  0.22 at 7,500 to 20,000, within 0.02 over 31 seeds as long as they stand.
- Wear, measured: 100 independent steps of the rate on every weight take 17 to 28% of the lift of the leading character at the last snapshot before the exit (seven seeds), 25 steps 4 to 5%
  and 400 steps 50 to 65% (three seeds): an exponential decay by 0.0017 to 0.0034 an update. The table's rows alone make 0.0013 to 0.0016 of it, all the other matrices together 0.0003 to 0.0008 (four seeds).
- The matrices grow from 0.089 to 0.70 root mean square, as a walk of independent steps of the rate against the decay does:
  `√(rate / (2 · decay)) = 0.707`. So the drift that the loss gives a weight is small against the noise of the batches.

## The two pictures

**A saddle** (hypothesis A): the lift of a character grows by its own share from the start, `ds/dt = λ s` with `λ > 0`, and the standstill
is the logarithm of how small it starts. Then the lift's size foretells the exit, making it 10 times as large saves
`ln 10 / λ`, and half the rate makes the rest of the standstill twice as long.

**A plateau held by noise**: each update also turns every matrix by about `rate / size`, a random angle, which wears a product of
aligned features down at a rate that goes by its square. While `λ - wear < 0`, nothing of `x` can grow, however large it
starts, up to some size. The exit comes when the matrices have grown, or the path from `a` and `b` has opened, so that the sign
turns. Then half the rate, which halves the drift and quarters the wear, ends the standstill *sooner*.

## Design

`exits` trains on from a snapshot with fresh moments, the recorded halves and batches drawn by an order, and stops 500 updates after
leaving, at the latest at 30,000. Six seeds, chosen because they leave after 16,000 and have a long rest of the standstill at
update 7,500: 101, 102, 105, 107, 108, 110. All arms of a seed start from the same weights and draw the same batches, so an arm against the control is a
comparison of one change.

| Experiment | Runs |
| --- | --- |
| E0, reading | seeds 100 to 107 from update 0, the recorded run bit for bit, the lift read every 500 updates |
| E1, batches | from 7,500: the recorded order and 3 others |
| E2, steps | from 7,500, recorded order: `rate:0.5`; `scale:2` and `scale:0.5`, which multiply every matrix but Up, whose scales the scores do not see: the same scores under half or twice the relative step |
| E3, implants | from 7,500: the lift of the quadratic character set to 0.001, 0.01 and 0.1 by the least change of the weights; the sham moves every matrix as far for the lift of a scrambled answer, at 0.1 |
| E4, memory | from 7,500: `whole`, training on every triple of the pairs that are not hidden, so that there is nothing to remember that is not the rule |
| E5, doors opened | from 7,500: `open:0`, the queries and keys of the first block as they were before any update, at the size they have now, with gains of 1; `open:3`, the same of the last block, is the sham |
| E6, doors held | from update 0: `hold:0`, the queries and keys of the first block held as they start; `hold:3`, those of the last block, is the sham |
| E7, rows | from 7,500: `rows:11:0.08`, the part of the table's rows in the pair of characters 11 made so large that it has 8% of their power (2.1% is chance, 5 to 19% what the leading character has at the exit), with and without `open:0`; the sham `scrambled:11:0.08` is a function as large and as rough that is no character |
| E8, wear | from 7,500: `walk:1` and `walk:3` add to every weight, after each 250 updates, the random walk that so many times the variance of independent steps of the rate make, and scale each matrix back to its size: the gradients and the size of the steps stay, the wear is 2 and 4 times as much; `walk:0`, the same restarts with nothing added, is the control |
| E9, less of it | from 7,500 to 40,000: `walk:0.5`, half as much wear again |
| E10, where it wears | from 7,500: `apart:0.22`, the differences between the table's rows 1.5 times as large against what the rows share, as they are at 20,000; `turned`, what they share laid another way, is the sham. And `walk:rows:1`, `walk:rest:1`, the added wear of E8 in the table's rows alone and in the matrices alone, to 22,500 |
| E11, the noise that training has | `twins 100 3`: from the last snapshot before the exit of 104, 107, 102, 101 and 109, 250 updates together, then three pairs of runs on other batches for 100 updates. Half a pair's difference, times √2, is what one run walks at random; the start moved by it each way is read. The control is the same walk with the weights of each matrix in another order |
| E12, small implants | from 7,500 to 9,000: the sham of the implant of 0.001 of E3; `joint` raised to 1, the scores' joint part by its own slope, with no aim at the answer; the implant of 0.001 with `walk:0` and `walk:1`. To 12,500: an implant of 0.0001; one of 0.001 of character 11 in place of the quadratic one. And an implant of 0.001 of the quadratic one at 5,000, to 10,000 |

## Predictions

1. E0: in at least 7 of 8 seeds the held-out lift of the character that leads at the exit grows at least 100 times in the last 2,500
   updates before it, and from 7,500 to 5,000 updates before the exit no character stays above 5 times chance. The lift of the
   seen triples grows all through that time.
2. E1: the standard deviation of the exit over orders within a seed is at least half of that over the seeds of the cohort: the exit is not
   settled at 7,500.
3. E2: `rate:0.5` and `scale:2` each leave sooner than the control in at least 4 of 6 seeds, `scale:0.5` later, or not by
   30,000, in at least 5 of 6. A saddle says the reverse of the first.
4. E3: the implants of 0.001 and 0.01 shrink over the first 1,000 updates in at least 4 of 6 seeds and leave the exit within the spread of
   E1; the implant of 0.1 grows and leaves within 2,500 updates in at least 4 of 6; the sham does nothing.
5. E4: `whole` leaves later than the control in at least 4 of 6 seeds: memory is what opens the path from `a` and `b` again.
6. E5 (written after the readings of the heads, before any run of the track had come back): `open:0` leaves sooner than the control in at least 5 of 6
   seeds, by 3,000 updates in the median; `open:3` leaves within the spread of E1.
7. E6: `hold:0` leaves before update 10,000 in at least 4 of 6 seeds; `hold:3` as the recorded runs do.
8. E7 (written when the first two seeds of E4 to E6 had come back, which break prediction 6): `rows:11:0.08` leaves sooner than the control in at least 5 of 6 seeds, by
   3,000 updates in the median, and in at least 4 of 6 the largest part of the lift at the exit is that of character 11; the sham leaves within the spread of E1.
9. E8 (written when E4 to E6 were back and nothing else): `walk:1` leaves later than `walk:0`, or not by 30,000, in at least 5 of 6 seeds, and `walk:3` not by 30,000 in at
   least 5 of 6.
10. E9 (written when E8 had come back: `walk:0` left in 6 of 6, `walk:1` and `walk:3` in 0 of 6): `walk:0.5` leaves, in at least 4 of 6 seeds, and later than `walk:0` in at least 5 of 6:
   its wait from 7,500 is 1.5 times as long or more in the median.
11. E10 (written when E4 to E6, E8 and E9 had come back): `apart:0.22` leaves sooner than the recorded order's control in at least 5 of 6 seeds, its wait at most 0.7 times as
    long in the median; `turned` does not. `walk:rows:1` does not leave by 22,500 in at least 5 of 6, `walk:rest:1` does in at least 4 of 6.

12. E11 (written before its runs, after E4 to E6, E8 and E9): the walk of 100 updates is 0.5 to 1.3 times that of independent steps of the rate in the median matrix, and takes 10 to
    35% of the held-out lift of the leading character in at least 4 of 5 seeds, within a factor 2 of what its control takes.

13. E12 (written when all but E0, `push` and the walkers had come back; the implants of 0.001 of E3 had left within 1,250 updates in 5 of 6 seeds, against prediction 4): the sham leaves in at most
    1 of 6 by 9,000, and `joint` in at most 2 of 6; `walk:0` in at least 4 of 6 and `walk:1` in at most 2 of 6; the implant of 0.0001 by 12,500 in at least 4 of 6; character 11 by 12,500 in at
    least 4 of 6, itself the largest part of the lift at the exit; the implant at 5,000 by 10,000 in at least 4 of 6.

Changes made before the runs they touch: E0 on five seeds (100, 102, 103, 104, 107) and E1 on three orders (the recorded one, 1 and 2), as the queue for the card is long;
the runs from the implants of E3 to the exit and the arm `open:0` of E7 dropped, as E5 showed that opening the heads does nothing.

Two more, made when E1, E2, E8, E9 and E11 had come back and before any run of E7 and E10, to stay near the budget: E7 and the rows of E10 stop at 22,500 and run without their shams, which follow only
if the arms leave sooner than the control; the walkers of E10 run on the seeds 101, 102 and 105.

The walkers of E10 dropped for E12 before any of their runs.

E0 cut to the seeds 102, 104 and 107, and the readings of `push` dropped, before either ran: the budget is spent.

E13, foretelling over seeds (written when E0 had come back; it trains nothing). The readings before any run were made on 4 or 8 of the 97 values of `c`; E0 reads all of them and finds another picture: at update
10,000 of seed 104 the lift of the character 43 is 0.036 over all `c` (on the processor and on the card alike) and 0.0028 over the few. So the 32 seeds of the cohort are read again at 7,500, 10,000, 12,500 and 15,000 over
all `c`. Known so far of these: seeds 102, 104 and 107, and the joint part at 7,500 of 101, 105, 108 and 110.

14. Of the readings before the exit with the leading character's held-out lift over 5 times chance, at least 90% leave within 7,000 updates, and of those under it at least 90% take more than 4,000. The rank correlation of
    that lift with the exit over the seeds still standing is −0.6 or stronger at 10,000 and weaker than −0.5 at 7,500. That of the joint part of the scores at 7,500 is −0.4 or stronger.
