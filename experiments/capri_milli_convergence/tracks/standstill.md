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
