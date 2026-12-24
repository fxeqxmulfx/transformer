# Why about eight waves

Track `count` of S16. Question: a network of width 128 and hidden width 128 ends with 7 to 11 of the 48
frequencies. Why not 1, and why not 48? What moves the number?

## Answer (14:45)

1. **Not 1, because of the shape of the loss** (measured by intervention). With the linear loss, which no answer
   satisfies, the same eight networks go on to one or two waves (median effective number 1.8 at epoch 150, the clock's
   total amplitude 83 of the 90.5 that the norms allow). Under cross-entropy a few waves leave wrong answers where all of
   them nearly come round together, and the push goes to the waves that tell these apart. The arithmetic of `Z/96`
   puts the price of 2 or 3 waves at 25 to 138 of total amplitude for a loss of 0.1, and of 6 to 8 at 9.
2. **Not 48, because a wave ahead grows faster** (derived, then measured). The loss alone is content with 48. The clock's
   amplitude is a product of six factors, so its logarithm grows as its 2/3 power; measured 0.70. All waves grow
   level to about epoch 45 (effective number 40), then the field falls to 5.5 by epoch 150. The race run on from epoch 45
   with nothing fitted ends with 4.6 (forty networks); with exponent 1/3 with 23.
3. **Then the number rises again, slowly** (measured, not explained): 6.2 at epoch 300 (forty networks), 6.9 at
   500 and 7.8 at 1000 (ten others, `runs/bounded`), 8.0 at 2000 (the five of them still running).
   So "7 to 11" is two numbers added: 5 or 6 that win the race, and some 2 that come in later.
4. **It is not a capacity.** Sixteen times more units, or sixteen times more width, leave the number of waves above 5%
   between 4.5 and 6: 6 units a wave at H = 32, about 100 at H = 512.
5. **The model fails on what a softer or sharper loss does.** It foretold fewer waves for a softer loss and more for a
   sharper one. The opposite happened, in 8 of 8 networks for the softer one: 11.3 at T = 0.3, 6.2 at 1, 4.9 at 3. So "the
   race is cut short when the loss has fallen, at the total amplitude the arithmetic asks for" is **refuted** as the law of
   the final number. What stays: the exponent, the fall from 40 to 5 or 6, and the linear loss.

## Written before any network of this track was read (2026-12-24, 13:05)

Measures, fixed here. `S_k` is the amplitude of `cos(2πk(log a − log b − log q)/96)` in the logits, over all
cells. The first count is the **effective number** `N = (Σ S)² / Σ S²` of the 48 clock amplitudes: no
threshold, `m` for `m` equal waves, near 48 for an even spread. The second is the number of waves with 5% of
`Σ S`. `main` (units' strength, 5%) is kept for comparison; it cannot exceed 20.

What the arithmetic of `Z/96` gives (`count-theory`): `m` equal waves of random frequencies, median least
gap, and the sum of amplitudes `Σ S` needed for a loss of 0.1 and 0.01.

| m | least gap | Σ S for 0.1 | Σ S for 0.01 |
|---|---|---|---|
| 1 | 0.0000 | never | never |
| 2 | 0.021 | 138 | 248 |
| 3 | 0.123 | 25 | 43 |
| 4 | 0.250 | 13.3 | 21.6 |
| 5 | 0.361 | 10.4 | 15.9 |
| 6 | 0.406 | 9.4 | 14.3 |
| 8 | 0.488 | 8.5 | 12.4 |
| 12 | 0.611 | 7.6 | 10.7 |
| 16 | 0.672 | 7.3 | 10.1 |
| 24 | 0.773 | 7.0 | 9.5 |

So the loss forbids fewer than about 4 or 5 and is nearly indifferent among 8 and more: 24 waves in
place of 8 save 18% of the scale. 48 is the best in every norm that is symmetric among the waves, so whatever
stops at 8 is the dynamics, not the loss.

First model, `Race`, with no fitted constant: one number `y_k` for each frequency, `d ln y / dt = y^(2/3) ·
push`, from the spread of the random start. It foretells **43 waves** at W = H = 128 (29 at H = 32, 46 at H = 512).
It is known to be wrong before any run, since the answer is 7 to 11: the head starts of 48 sums over all
units are too even to thin the field so far before the loss has fallen. What the model lacks is that the phases of
the units are random at the start, so that the sums `Σ ABC cos` start at a tenth of what they would be in line, half
of them negative, and that each unit chooses for itself.

## The base networks, read next (12 seeds, 1001..1012, before any other size)

`count 128 1 128 OUT.csv FILES --bound 6`; means over the seeds.

| epoch | N of the clock | Σ S | loss of the clock alone |
|---|---|---|---|
| 0 | 16.2 (half of the amplitudes are negative) | 0.08 | 4.55 |
| 12 | 39.1 | 0.46 | 4.10 |
| 45 | 39.5 | 0.60 | 3.96 |
| 70 | 33.2 | 1.12 | 3.46 |
| 100 | 17.0 | 2.73 | 2.27 |
| 150 | 5.95 | 10.8 | 0.081 |
| 200 | 5.97 | 19.7 | 0.001 |
| 300 | 6.82 (5.5 to 8.9) | 28.6 | 3e-6 |

All 48 waves first grow together; then the field falls from 40 to 6 while `Σ S` goes from 0.6 to 10; and it
stops falling when the loss has fallen, at the `Σ S` of 8.5 to 12 that the first table asks for.

The race run on from the clocks of epoch 45 (`count-race`, twelve seeds, nothing fitted): with the exponent 2/3,
derived above for six factors, it ends with 6.0 waves at a loss of 0.1 over the first six seeds and 4.9 over all
twelve (measured at epoch 150: 5.97, median of the twelve). With 1/3 it ends with 24, and with 1 or 4/3 with fewer
than 2. The four exponents were tried together; 2/3 is the one derived before.

## Predictions for other networks, written before any of them was trained (13:14)

The race with its start and spread set at W = H = 128 (`Race::calibrated`: two numbers, 0.60 and 0.43), and
`start ∝ √(W H)`, `spread² ∝ 2.25/W + 1.06/H`, `B = g W`. `N` at a loss of 0.01, median of 51 draws. In
training this is to be read as the median `N` of eight seeds at epoch 300, and as a ratio to the base's 6.8.

| network | race, N | other idea it is set against |
|---|---|---|
| H = 32, 64, 128, 256, 512 (W = 128) | 2.8, 3.5, 5.1, 7.5, 11.1 | 16 units a wave: 2, 4, 8, 16, 32 |
| W = 32, 64, 128, 256, 512 (H = 128) | 2.9, 3.3, 5.1, 8.9, 16.6 | the fewest waves the loss needs falls with W |
| all start weights × 0.25, 0.5, 2, 4 | 2.5, 3.2, 9.9, 15 or more | no change |
| `Up` × 0.5, 2 | 3.2, 9.9 | no change |
| rate 0.0003, 0.003 (same rate × epochs) | no change, within 1 (a flow) | |
| decay 0, 0.1; decay 1 | no change, within 1; fewer by at least 1 | |
| cells 3500, 2600 of 4656 | no change, within 1, in networks that answer the held-out half | |

And the intervention that decides whether the falling loss is what stops the race: cross-entropy of `T` times the logits
(`:sharpness=T`; AdamW does not see the factor in the gradient). The table's symmetry, the start and the network stay the
same; only the scale at which the loss has fallen moves, by `1/T`.

| T | race, N | |
|---|---|---|
| 0 (linear loss, never satisfied) | 1 to 2 | the race alone, with nothing to stop it |
| 0.1 | 3, and the loss stays high | |
| 0.3 | 3.1 | |
| 1 | 4.9 | |
| 3 | 13 | |
| 10 | 25 or more | |

Added at 13:24, still before any of these networks was trained: the race run on from the twelve clocks of epoch 45 at
other sharpnesses gives, at a sharpened loss of 0.1 and 0.01, `T = 0.25`: 2.6 and 3.3 (8 and 5 races of 12 get
there), `0.5`: 2.9 and 3.0, `2`: 12.6 and 10.3, `4`: 25.8 and 21.1, `10`: 38.9 and 36.2. So the entries of the table for
`T = 3` and `T = 10`, which were guesses, become 17 and 36.

## What the race says at one size (13:45, on the shared seeds, before the other networks)

Forty networks, seeds 1001 to 1040. The first number of each triple is the 10% point, then the median, then 90%.

| | N at a loss of 0.1 | N at 0.01 |
|---|---|---|
| race, exponent 2/3, from the clocks of epoch 45 | 2.4 / 4.6 / 7.6 | 2.7 / 4.4 / 7.6 |
| race, 1/3 | 14.9 / 22.9 / 28.0 | 14.9 / 21.7 / 26.7 |
| race, 1 | 1.4 in the 27 that get there | 1.3 |
| race, 2/3, the same push on every wave | 17 of 40 get there, with 1 or 2 waves | |
| trained networks, epoch 150 (median loss of the clock 0.05) | 3.6 / 5.5 / 8.1 | |
| trained networks, epoch 200, 300 | | 4.6 / 5.8 / 6.8 and 5.3 / 6.2 / 7.6 |

Network by network the foretold count at 0.1 and the count at epoch 150 correlate at 0.55 (40 networks; the first twelve alone
gave less).

The exponent, measured apart from any count: over the frequencies of one network, the growth of `ln(drive)` from
epoch 70 to 100 fitted as `c · drive^θ`, `drive` at the middle of the two (geometric mean), forty other networks (1013 to 1052): median θ = 0.70,
quartiles 0.70 and 0.85. With the growths dealt at random among the waves: 0.00 (10% −0.20, 90% 0.25). From epoch 45 to 70 it is 0.20 (−0.05, 0.35):
the race proper begins at about epoch 70. The number leans on the reading: with the law integrated from one epoch to the other (`exponent_across`)
it is 0.70 (0.65, 0.75) and 0.05 (−0.20, 0.10), with the first `drive` in place of the middle one 0.90 and 0.05.

`count-standing`, the model's waves that can stand side by side for ever at a fixed `Σ S`, exponent 2/3, medians of 15
draws: 1.0 at Σ S = 2, 2.0 at 4, 3.0 at 6, 3.7 at 8, 3.8 at 10, 4.0 at 14, 4.8 at 20, 5.5 at 30.

## Results for the other networks (14:45)

Eight seeds (1001 to 1008) for the losses and H = 32, six (1001 to 1006) for the rest, but five for W = 512; 300 epochs unless
said. A seventh network of H = 512 and a sixth of W = 512 were cut off by the time limit; the first is counted at the fall.
`N` at the end is the reading fixed before. `N` at the fall, at the first saved epoch where the clock alone has a loss of 0.1
or less, was added after the end of W = 512 was seen, and the race's `N` at 0.1 stands beside it. Median (least to most).

| network | race, N at 0.01, and as a ratio of the base times 6.2 | N at the end | race, N at 0.1 | N at the fall | above 5% |
|---|---|---|---|---|---|
| base | 5.1, 6.2 | 6.2 (5.5 to 8.0) | 5.0 | 5.6 (4.7 to 7.1) | 6 |
| H = 32 | 2.8, 3.4 | 4.7 (3.1 to 9.6) | 2.5 | 5.2 (6 of 8 fell) | 5 |
| H = 64 | 3.5, 4.3 | 5.6 (5.0 to 6.9) | 3.4 | 5.8 (5.0 to 6.9) | 5.5 |
| H = 256 | 7.5, 9.1 | 6.1 (5.7 to 8.0) | 8.0 | 5.6 (5.3 to 7.7) | 6 |
| H = 512 | 11.1, 13.5 | 8.2 (6.9 to 8.8) | 13.9 | 13.6 (10.1 to 20.3) | 5.5 |
| W = 32, 450 epochs | 2.9, 3.5 | 4.2 (3.6 to 4.8) | 2.5 | 4.4 (2 of 6 fell) | 4.5 |
| W = 64 | 3.3, 4.0 | 5.9 (4.8 to 7.1) | 3.0 | 5.1 (3.4 to 6.0) | 6 |
| W = 256 | 8.9, 10.8 | 7.2 (6.0 to 8.8) | 10.1 | 7.5 (6.4 to 22.4) | 5 |
| W = 512 | 16.6, 20.2 | 8.4 (7.3 to 10.1) | 20.9 | 18.8 (7.2 to 33.7) | 6 |
| start × 0.25 | 2.5, 3.0 | 4.5 (3.7 to 5.5) | | 3.8 (3.0 to 4.7) | 4 |
| start × 0.5 | 3.2, 3.9 | 6.4 (5.2 to 7.4) | 3.2 | 5.5 (3.1 to 9.3) | 6 |
| start × 2 | 9.9, 12 | 8.4 (6.1 to 12.2), still falling | 11.7 | 1 of 6 fell | 4.5 |
| start × 4 | 15 or more | 38 (28 to 41), the race not run | | none fell | |
| rate 0.003, 100 epochs | as the base | 5.6 (4.5 to 8.3) | | 6.1 (4.4 to 9.8) | 5 |
| decay 1 | fewer by 1 or more | 4.7 (4.0 to 6.8), fewer in 6 of 6 | | 4.9 (4.0 to 6.5) | 5 |
| 3500 cells, 450 epochs | within 1 | 7.8 (6.7 to 9.3), more in 6 of 6 | | 8.2 (5.4 to 13.2) | 7 |
| 2600 cells, 450 epochs | (asked only of networks that answer) | 23 (6.9 to 31), 97 to 120 held-out right | | none fell | |

| loss | race | N at the end | N on the way |
|---|---|---|---|
| T = 0 | 1 to 2 | 2.6 (1.1 to 5.7) | 2.0, 1.8, 1.9 at epochs 100, 150, 200 (1.0 to 7.9) |
| T = 0.3 | 3.1 | **11.3 (9.8 to 12.7)**, more than the base in 8 of 8 | 5.5 at epoch 100, 7.2 at 150 |
| T = 1 | 4.9 | 6.2 (5.5 to 8.0) | |
| T = 3 | 17 | **4.9 (3.9 to 6.2)**, fewer in 5 of 8, level in one | 40.6 at epoch 45, 21.6 at 150 |
| T = 10 | 36 | 10.3, three networks, total amplitude 0.8: not finished | 39 at epoch 100 |

What held: T = 0 goes to one or two waves; the order of the sizes, as medians, for W and, less H = 256, for H; the rate; decay 1. What
failed: the size of the effect (16 times the hidden width gives 1.7 times the waves at the end, the race said 4); T = 0.3 and T = 3, in the wrong
direction; 3500 cells, more by 1.6 against the base's epoch 300 (the base at the same epoch 450 was not saved, and it gains
about 0.7 by epoch 500). "16 units a wave" (2, 4, 8, 16, 32) fails: 4.7, 5.6, 6.2, 6.1, 8.2. "The fewest waves
the loss needs falls with W" fails: the number rises. Not measured: decay 0 and 0.1 at 300 epochs (in the ten long
runs decay 0 and 0.01 give the same: 6.9 and 6.9 at epoch 500, 7.8 and 7.8 at 1000), rate 0.0003 (stopped by the clock), `Up` alone.

At the fall the large networks agree with the race (13.6 against 13.9 for H = 512, 18.8 against 20.9 for W = 512), the
small ones have twice as many as it says, H = 256 fewer (5.6 against 8.0). Large networks go on losing waves after their loss has fallen (18.8 to
8.4), small ones gain. So late training draws every size towards 5 to 9 effective waves: that, and not the end of the race, is why sizes
differ so little.

The race run on from each network's own clock at the last saved epoch with a clock loss of 3.5 or more (this rule was fixed before the
runs), against `N` at the fall, medians: W = 64 4.4 and 5.1, W = 256 10.7 and 7.5, H = 32 2.9 and 5.2, H = 64 3.4 and 5.8,
H = 256 6.4 and 5.6, start × 0.25 2.7 and 3.8, start × 0.5 5.0 and 5.5, decay 1 6.0 and 4.9, rate 7.0 and 6.1, 3500 cells 7.7 and 8.2. For the two
sizes of 512 the only such epoch is 0, where half of the amplitudes are negative and the race means nothing (2.0 against 13.6, 2.1 against
18.8). Network by network, the logarithms correlate at 0.49 (62 networks) without those, and at −0.05 (74) with them.

A guess, not tested: with T = 0.3 the loss stays alive longer at the same total amplitude, so the slow second stage, in
which the loss adds waves because it wants all 48, runs faster (7 to 11 waves between epochs 150 and 300, where T = 1 takes
1000 epochs from 6 to 8). With T = 3 the training cells are learned by heart while the clock is still small (4622 of 4656
trained cells right, 437 held out, seed 1008), and the second stage has no loss to run on.

## Commands

`B` is the binary, `F` are checkpoints; the outputs are in `runs/race/count`.

```text
B count-theory ; B count-standing
B count W 1 H OUT.csv F... --bound 6            # N, waves above 5%, Σ S, the loss of the clock alone
B count-race 128 1 128 T F... --bound 6         # the race run on from a checkpoint
B count-start 128 1 128 SEED 2 2 2 START.bin    # every start weight × 2, then: train ... SEED ... --start START.bin
B train 128 1 128 OUT 1001,...,1008 300 0.001:0.01:1e-8:sharpness=0.3 --bound 6 --save-at 0,20,45,70,100,150,200,300
B train W 1 H OUT SEEDS 300 0.001:0.01:1e-8 --bound 6 --save-at 0,20,45,70,100,150,200,300
```

## Limits

- 300 epochs. H = 512, W = 256, T = 3 and start × 2 answer few held-out cells by then (medians 835, 2056, 474 and 209 of 4656), so
  their numbers are of a clock inside a network that still answers by heart. No held-out accuracy was foretold.
- The checkpoints are 25 to 100 epochs apart, so `N` at the fall is read up to 100 epochs late.
- The spread between networks (5.5 to 8.0 at the base) is as large as most effects; six networks cannot resolve one wave.
- The race treats the units as one number for each frequency, holds the six factors balanced, and leaves out AdamW,
  the minibatches and memorization. Its start at one size (0.60, 0.43) is measured, not derived.
- Four exponents were tried on the clocks of epoch 45. 2/3 had been derived and committed before.

## Twins that part at a saved epoch: predictions (24 December, 21:50, before any of these arms was run)

Two sentences of the answer above rest on no intervention: "a wave ahead grows faster" (only the exponent across waves, 0.70, and the end
of the race) and "then some waves come late". `src/race_continue.rs` takes the whole state of a network at a saved epoch, Adam's moments
and the order of the minibatches included, changes one thing and trains on; the plain twin changes nothing. Networks: seeds 1101 to 1124,
read by nobody on this track.

**A. Does a wave ahead grow faster?** At epoch 45, and in another run at 70, a random half of the 48 waves of the number table is
multiplied by 1.1 and the other half by 1/1.1 (`raise`), and the other way round (`lower`). The clock's amplitude has the table three times in it, so the
raised waves are `6 ln 1.1 = 0.57` ahead of the same waves lowered, in `ln S`. For six factors `f_j` with `d ln f_j/dt ∝ y/f_j²`, a lead `δ` of
`ln y` in any one of the factors obeys `dδ/dt = (2/3) δ · d ln y/dt`, so the lead must grow as the amplitude to the power 2/3. If each
wave grew at its own speed whatever its size, the lead would stay at 0.57.

| what | foretold | if a lead brings nothing |
|---|---|---|
| lead at once | 0.57 | 0.57 |
| exponent `ln(lead/first lead) / ln(growth of the plain twin)`, 70 to 100 | 0.67, between 0.4 and 1.0 | 0 |
| the same, 45 to 70 (across waves it was 0.20) | between 0.3 and 0.7 | 0 |
| networks where the lead grows from 70 to 100 | at least 20 of 24 | 12 |
| winners at epoch 150 out of the raised half | 0.70 | 0.50 |

**B. Is it the loss that brings the late waves?** From epoch 150, when the race is over, on the loss at sharpness `T`, to epoch 500, 16 networks.

| from epoch 150 on | N at epoch 300 | |
|---|---|---|
| T = 1, plain | 5.5 at 150, 6.2 at 300, 6.9 at 500 | 1 or 2 newcomers above 5% by epoch 500 |
| T = 0, the linear loss, which wants no wave more than another | 3 or fewer: the race goes on | |
| T = 0.3 | 8 or more | |
| T = 3 | fewer than the plain twin, 5.6 (little trust) | |

Which of the losers come: the loss pushes the wave `k` with `Σ_Δ p(Δ) (1 − cos(2πkΔ/96))`, `p(Δ)` the probability that the network gives the wrong
answer `Δ` steps off. After the race the wrong answers left are those where the winners come round together, so the losers out of step there get
more push than the winners. Rank correlation, over the waves below 5% at epoch 150, of the amplitude at epoch 500 with the amplitude at 150: 0.4;
with the push at 150: 0.4; with `amplitude^(2/3) · push`: 0.6.

**C. Does the wrong answer that is left choose the late wave?** From epoch 150 the loss sees 6 added to the logits of the two wrong answers `±D` steps off,
`D` drawn for each network; the twin has another `D'`. The network and the cells are the same, only the price of these answers changes. Rank
correlation over the losers of the difference of the amplitudes with the difference of `1 − cos(2πkD/96)`: 0.3 at epoch 300, above 0 in 20 of 24;
with the offsets of other networks 0. Newcomers have a mean `1 − cos(2πkD/96)` of 1.3 or more at their own `D`, 1.0 at the twin's.

**D. Added at 21:59: is it the spread of the head starts that thins the field?** Written after A was read (its two runs, 24 networks each) and
before any network of D was trained; B and C still unread. `spread=F` at epoch 45 multiplies, through the number table alone, the spread of the 48 `ln S_k` by
`F`: 0 makes the waves level, 0.5 halves every head start, 2 doubles it. 16 networks (1101 to 1116). The race (exponent 2/3, nothing fitted) run on from
each network's own clock just after the change gives the first column; it does not know that waves also differ in their own speeds, nor
that a change put into the table alone partly wears off there, which A has shown, so for `F = 0` I expect far fewer than it says.

| at epoch 45 | N just after | race, N at a loss of 0.1 (10% to 90%) | expected at the fall |
|---|---|---|---|
| `spread=0` | 47.8 | 43 (41 to 44) | 15, at least twice the plain twin in 14 of 16 |
| `spread=0.5` | 45.0 | 9.6 (5.3 to 14.5) | 8 |
| plain | 39.9 | 5.2 (2.7 to 7.7) | 5.5 |
| `spread=2` | 24.4 | 3.1 (2.2 to 5.0) | 3.5, fewer than the plain twin in 13 of 16 |

Rank correlation of the race's number with the network's over all arms: 0.8. If head starts did not matter, the four arms would end alike.

**A again.** The exponent of A was fixed as `ln(mean lead ratio) / mean growth`. After reading A I read it wave by wave instead (`settled_table`), which gave 0.36
for 45 to 70, 0.54 for 70 to 100 and 0.62 for 100 to 150. That reading was chosen after the numbers were seen, so it is repeated on 16 networks not
read before (1125 to 1140), tilted at 45. Expected medians: below 0.45 for 45 to 70, 0.45 to 0.65 for 70 to 100, 0.5 to 0.75 for 100 to 150.

**E. Added at 22:06: what sets the pace of the late waves?** Written after B was read on 12 of its 16 networks (1101 to 1112); C and D unread. In B the softer loss brought
many late waves and the sharper one next to none. Under every `T` the loss wants more waves (each raises the least gap, first table), but
AdamW stops listening once the gradient is below its `epsilon` of 1e-8: the step is then the gradient over `epsilon`. The loss of the clock is
1.5e-6 at epoch 300, 1e-8 at 500 and 4e-10 at 1000, so I expect the late stage to be starved by `epsilon`, and the "about eight" of long runs
to be where that happens. `epsilon=E` from epoch 150 on, the loss as ever (T = 1), networks 1101 to 1112; the plain twin has N = 6.7 at epoch 300 and 7.5 at 500.

| epsilon | N at epoch 300 | N at 500 | |
|---|---|---|---|
| 1e-12 | 7.2 | 9, more than the plain twin in 10 of 12 | Σ S above the twin's 35 |
| 1e-6 | 6.0 | 6.3, fewer than the plain twin in 10 of 12 | Σ S below it |
