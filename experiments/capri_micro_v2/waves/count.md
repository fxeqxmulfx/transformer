# Why about eight waves

Track `count` of S16. Question: a network of width 128 and hidden width 128 ends with 7 to 11 of the 48
frequencies. Why not 1, and why not 48? What moves the number?

## Answer (24 December, 23:30, after the review; replaces the one of the evening)

Two counts are used, and they are not the same thing. `N = (Σ S)²/Σ S²` says how **evenly** the strength is shared. The other counts the waves with at least 5% of `Σ S`: the **winners**. Both were fixed before
any run; the evening's answer used the first and spoke of the second.

A network does not aim at a number. The number is where two stages stand when training is stopped: a race that leaves 4 or 5 winners by epoch 150, and a slow stage after it that brings waves back (6 winners at epoch 300, 7 at 500, 7.5 to 8 at 1000).
Starts made even or uneven at epoch 45 do not come together: at epoch 1000 `N` is still 9.7 against 7.7, 6 of 6 networks (the reviewer's run).

1. **Not 1, because of the shape of the loss** (intervention). The linear loss, which no answer satisfies, takes a network that has finished its race with `N = 5.5` down to 2.3 in 50 epochs and keeps it at 2.6 to 3.3 (16 of 16 networks below their
   plain twins). The arithmetic of `Z/96` forbids one wave (no amplitude brings the loss to 0.1) and makes two dear (total amplitude 107 as a median over all pairs, 35 for the best pair). It does not forbid a well-chosen three: they
   need 23 as a median and 13.6 at best, and networks have 20 at epoch 200.
2. **Not 48, because a wave ahead grows faster** (intervention). Waves raised by 1.1 in the table at epoch 45 or 70 pulled away from the same waves lowered in all 74 pairs of twins (50 networks), and so did a single wave raised alone (8 of 8, the reviewer's run). Of the winners at epoch 150
   0.83, 0.74, 0.83 and 0.82 came out of the raised half; had the first lead only been kept it would have been 0.58 to 0.59. How fast a lead grows is not one law: its exponent rises from 0.14 in the first three epochs through 0.33 to 0.37 (epochs 45 to 70) and 0.54 to 0.58
   (70 to 100) to 0.59 to 0.66 (100 to 150); a tilt made at 70 begins again at 0.29, so it is the time since the tilt that counts. The flow of six factors, with the shares measured in the networks, says 0.62, 0.61 and 0.59.
3. **How uneven the start of the race is sets how evenly the strength ends up shared, not how many waves win** (intervention through the table). Head starts doubled, left, halved, taken away at epoch 45: `N` at the fall of the loss 4.1, 5.5, 7.4, 8.1 and at epoch 300 5.9, 6.6, 7.2, 8.3. Winners at the
   fall: 4.2, 4.8, 5.1, 4.7, and at epoch 300 5.8, 6.1, 5.8, 5.9: no arm differs from the plain one by more than 0.4 ± 0.3 there.
4. **Waves differ in more than their amplitude** (measured). A network whose 48 amplitudes were made level through the table still raises the waves of its plain twin: correlation of `ln S` 0.71 at epoch 70 and 0.59 at 300, and 0.88 and 0.60 when what the twin's amplitudes and table powers at epoch 45 foretell is
   taken out (other networks: −0.05). So at epoch 45 a network already holds a speed for each wave that neither number shows. What it is, is the open question of this whole work: how the table fits the units. The wave 48, a wave of signs, leads on a level field in 16 of 16 networks.
5. **The late waves are called by the loss, but mostly from the front of the queue** (intervention for the first half). On logits times 0.3 the same networks go from 5 winners to 11 by epoch 500, on logits times 3 they stay at 5 (plain: 7). Which ones come: the strongest losers
   (rank correlation 0.83 of the amplitudes at 150 and 500). At equal amplitude, those that the loss pushes most, for a while: 0.39 by epoch 200, 0.26 by 300, 0.08 by 500. Two wrong answers made 400 times dearer shift the losers as the arithmetic says in 24 of 24 networks, but 60 of 75
   newcomers come whatever answers are dear.
6. **What sets the pace of the late stage is not found.** AdamW's `epsilon` does not at 1e-8 and below; at 1e-6 it slows the stage by half a wave.
7. **Size matters for evenness, hardly for winners.** From H = 32 to 512 `N` goes 5.2, 6.3, 7.9 and from W = 32 to 512 it goes 4.2, 6.3, 8.6, while the winners stay at 4.5 to 6.

### Withdrawn or corrected after the review

- "The more uneven the start, the fewer win", "3.9, 5.5, 7.4 and 8.1 waves are left". True of `N` only. The table of D left out the winners, which the program printed; it has them now. One trace remains: with the wave 48 left out (a choice made after its lead was seen) a level field has 1.4 ± 0.5 winners more than its plain twin at the
  fall, and 0.2 ± 0.3 at epoch 300.
- "0.5 by chance" for the winners from the raised half: the level to beat is 0.58 to 0.59.
- "Once settled a lead grows as the amplitude to the power 2/3, as derived", and "just after the change the power is lower because a change in the table alone wears off". The first is no law, see 2; 2/3 itself holds only for balanced factors, and the networks are not balanced: the table holds 0.57 to 0.72 of a wave's speed, `Down` 0.05 to 0.09. The second explains
  nothing: the flow has no force that would take a lead away, and in the networks the table's own lead does fall, from 0.19 to 0.155 in 15 epochs. Our next guess, that new material overwrites the old wave, fails too: 98% of a wave's power in the table at epoch 70 lies along the wave of epoch 45. What pulls the lead back is not known.
- "The push of the loss at epoch 150 does not order the late waves": wrong at equal amplitude, see 5.
- "The number is not a capacity of the units or the width": only of the winners, see 7.
- "Over all arms the number goes with the total amplitude": refuted. Within the plain arm the two correlate at −0.80, −0.40, 0.15, 0.33 at epochs 150, 200, 300, 500; the level arm has `N = 8.3` at a sum of 11.8 and the doubled one 4.1 at 13.1. Both grow with time, and that made the pattern.
- "138 for two waves": the median of 201 draws. Over all 1128 pairs it is 106.7.
- Of the reviewer's points one does not hold: that a lead put into `Down` grows with the exponent 0.66 "as derived", and is worth more than one in the table. See F: the change to `Down` cuts every amplitude to a third at once.
- Withdrawn earlier the same day: "the race is cut short when the loss has fallen, at the total amplitude the arithmetic asks for" as the law of the final number. It foretold fewer waves for a softer loss and more for a sharper one; the opposite happened, from the start (11.3, 6.2, 4.9 for T = 0.3, 1, 3)
  and from epoch 150 on. And the race model as a forecast for a level start: 43 against 8.1.

## Written before any network of this track was read (2026-12-24, 13:05)

(The table of this section was drawn again after the review: all 1128 pairs for two waves, 1001 sets for the other rows in place of 201, and the best set in brackets. It said 138 and 248 for two waves.)

Measures, fixed here. `S_k` is the amplitude of `cos(2πk(log a − log b − log q)/96)` in the logits, over all
cells. The first count is the **effective number** `N = (Σ S)² / Σ S²` of the 48 clock amplitudes: no
threshold, `m` for `m` equal waves, near 48 for an even spread. The second is the number of waves with 5% of
`Σ S`. `main` (units' strength, 5%) is kept for comparison; it cannot exceed 20.

What the arithmetic of `Z/96` gives (`count-theory`): `m` equal waves of random frequencies, median least
gap, and the sum of amplitudes `Σ S` needed for a loss of 0.1 and 0.01.

| m | least gap | Σ S for 0.1 | Σ S for 0.01 |
|---|---|---|---|
| 1 | 0.0000 | never | never |
| 2 | 0.028 | 107 (35) | 192 (56) |
| 3 | 0.136 | 22.7 (13.6) | 39 (20) |
| 4 | 0.246 | 13.4 (10.0) | 22.5 (14.4) |
| 5 | 0.350 | 10.7 (8.8) | 16.5 (12.5) |
| 6 | 0.404 | 9.5 (8.3) | 14.4 (11.6) |
| 8 | 0.500 | 8.4 (7.8) | 12.3 (10.9) |
| 12 | 0.610 | 7.6 (7.3) | 10.7 (10.0) |
| 16 | 0.675 | 7.3 (7.1) | 10.1 (9.8) |
| 24 | 0.774 | 7.0 (6.9) | 9.5 (9.4) |

So the loss makes fewer than about 4 or 5 dear, unless they are well chosen, and is nearly indifferent among 8 and more: 24 waves in
place of 8 save 17% of the scale. 48 is the best in every norm that is symmetric among the waves, so whatever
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

A guess of that time, tested since (E below) and refuted in its simplest form: with T = 0.3 the loss stays alive longer at the same total amplitude, so the slow second
stage runs faster. With T = 3 the training cells are learned by heart while the clock is still small (4622 of 4656 trained cells right, 437 held
out, seed 1008).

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

## Results of the twins

Commands at the end; the tables are printed by `count-arms`. Median (10% to 90%) over networks. The plain twins repeat the shared checkpoints: seed 1099 at epochs 45, 70 and 150 has
the same `N` and `Σ S` as in its own run.

**A, a head start.** Tilt 1.1 against 1/1.1, 24 networks at each epoch. The last column is the level that the one before it has to beat: the winners that the plain twin's amplitudes would have had, the first lead put on them and no more.

| tilted at, read at | lead in `ln S` | grew in | growth of the plain twin, mean `ln` | exponent as fixed before | winners from the raised half | if the first lead only stayed |
|---|---|---|---|---|---|---|
| 45, at once | 0.49 (0.48 to 0.50) | | | | 0.87 | 0.87 |
| 45, 70 | 0.60 (0.58 to 0.61) | 24 of 24 | 0.55 | 0.37 (0.33 to 0.39) | 0.85 | 0.78 |
| 45, 100 | 0.82 (0.78 to 0.85) | 24 of 24 | 1.05 | 0.50 (0.46 to 0.52) | 0.82 | 0.63 |
| 45, 150 | 1.33 (1.19 to 1.48) | 24 of 24 | 1.37 | 0.74 (0.66 to 0.79) | 0.83 | 0.59 |
| 70, at once | 0.49 (0.49 to 0.50) | | | | 0.79 | 0.78 |
| 70, 100 | 0.57 (0.56 to 0.59) | 24 of 24 | 0.50 | **0.30 (0.25 to 0.34)**, foretold 0.4 to 1.0 | 0.69 | 0.63 |
| 70, 150 | 0.94 (0.83 to 1.04) | 24 of 24 | 0.82 | 0.78 (0.65 to 0.86) | 0.74 | 0.59 |

With the halves of another seed the lead is 0.00 to −0.06. The lead at once is 0.49 and not 0.57. The forecast for 70 to 100 fails: the lead grows, but slower than the
2/3 law. Where it is lost (chosen after seeing this): a table's share of a wave has the lead `4 ln 1.1`, and three tables stand in `S`, which makes 0.57; 25 epochs later
the tables hold 0.46 (tilt at 45) or, 30 epochs later, 0.44 (tilt at 70), while the units have gone from −0.08 to 0.14. A change put into the table alone partly wears off there and is
taken over by the units. (The sentence that stood here made this the reason for the low exponent. It is not one: the six-factor flow has no force that takes a lead away. See F.) Read wave by wave from one epoch to the next (the lead of
each wave grown by its own plain growth, `settled_table`), the exponent is 0.36 and then 0.54, 0.62 for the tilt at 45, and 0.29 and then 0.66 for the tilt at 70.
On 16 networks not read before (1125 to 1140, tilt at 45), with the forecasts written first, that reading gives 0.36 (0.34 to 0.40), 0.56 (0.47 to 0.60) and 0.59
(0.46 to 0.69), all three medians where they were expected; the lead grew from 0.49 to 1.32 in 16 of 16.

Across the 48 waves of one plain network, with no intervention, the same law gives 0.40, 0.60 and 0.55 for the three intervals (10% to 90%: 0.30 to 0.50, 0.40 to 0.75, 0.35 to 0.65).

**B, another loss from epoch 150 on.** 16 networks.

| loss | N at 150 | 200 | 300 | 500 | Σ S at 500 | N above the plain twin's at 500 |
|---|---|---|---|---|---|---|
| T = 1, plain | 5.5 | 5.9 | 6.8 (5.3 to 7.5) | 7.5 (7.0 to 8.2) | 34 | |
| T = 0 | 5.5 | 2.3 | 2.6 (1.3 to 3.4) | 3.3 (2.1 to 4.4) | 87 | 0 of 16 |
| T = 0.3 | 5.5 | 7.2 | 10.1 (9.1 to 10.9) | 12.1 (11.5 to 12.9) | 47 | 16 of 16 |
| T = 3 | 5.5 | 5.5 | 5.3 (4.3 to 5.7) | 5.4 (4.6 to 6.1) | 19 | 1 of 16 |

In winners (at least 5% of `Σ S`), medians at epoch 500: 7, 4, 11 and 5 for T = 1, 0, 0.3 and 3, from 5 at epoch 150.

The softer loss answers better, too: trained at T = 0.3 from the start, the eight networks of the older table have 4635 to 4656 of 4656 held-out cells right at epoch 300, the same
eight at T = 1 3791 to 4599.

All three forecasts of the number hold (3 or fewer; 8 or more; fewer than the plain twin). The forecast of which losers come fails: with the plain loss the rank correlation of
the amplitude at 500 with the amplitude at 150 is 0.83 (foretold 0.4), with the push at 150 −0.14 (foretold 0.4), with `amplitude^(2/3) · push` 0.80 (foretold 0.6, but no better than the
amplitude alone). But the losers' amplitudes differ far more than the pushes do, and a raw correlation cannot see the push beside them. The correlation of the growth of `ln S` from epoch 150 with `ln push` at 150, `ln S` at 150 held fixed, is
0.39 ± 0.04 by epoch 200 (above 0 in 16 of 16), 0.26 ± 0.03 by 300 (15 of 16) and 0.08 ± 0.03 by 500 (11 of 16); with T = 3 it is still 0.32 ± 0.05 at 500 (15 of 16). Newcomers above 5% at epoch 500: 3 (1 to 4), 7 (6 to 8) with T = 0.3. In the order of `amplitude^(2/3) · push` they stood third of the losers at epoch 150, as a median.

**C, dear wrong answers.** 24 networks, 6 added in the loss to the logits `±D` steps off, `D` drawn twice for each network.

| | epoch 200 | epoch 300 | foretold at 300 |
|---|---|---|---|
| rank correlation, over the losers, of the difference of the amplitudes with that of `1 − cos(2πkD/96)` | 0.67 (0.36 to 0.80) | 0.50 (0.19 to 0.62) | 0.3 |
| above 0 | 24 of 24 | 24 of 24 | 20 of 24 |
| with the `D` of other networks | −0.01 (−0.20 to 0.17) | 0.00 (−0.19 to 0.18) | 0 |
| mean `1 − cos` of the newcomers at their own `D`, at the twin's | 1.44, 0.98 (43 newcomers) | 1.26, 1.11 (75) | 1.3 or more, 1.0 |
| newcomers that came in both arms, whatever `D` | 26 of 43 | 60 of 75 | |
| the others: `1 − cos` at their own `D`, at the twin's | 1.79, 0.62 (17) | 1.45, 0.67 (15) | |

Six added to a logit makes an answer 400 times likelier in the odds. So even a push as large as this shifts every network's losers in the foretold direction and yet changes only one newcomer in five by epoch 300: the state at epoch 150 fixes the rest.
So the push of the loss acts on the losers as the arithmetic says when it is large and one-sided. In an undisturbed network it is there but does not order the losers, whose amplitudes differ by far
more (B shows both halves of this). The number of waves did not change (6.4 and 6.1 at epoch 300).

**D, the spread of the head starts, set at epoch 45.** 16 networks.

| at epoch 45 | N just after | race, N at a loss of 0.1 | expected | N at the fall | without the wave 48 | the fall, epoch | N at 300 | against the plain twin at the fall |
|---|---|---|---|---|---|---|---|---|
| `spread=0` | 47.8 | 43.1 (41.2 to 43.8) | 15 | 8.1 (7.1 to 8.7) | 12.7 (6.9 to 17.1) | 200 | 7.9 (6.3 to 9.4) | more in 15 of 16, twice as many in 1 (foretold 14) |
| `spread=0.5` | 45.0 | 9.6 (5.3 to 14.5) | 8 | 7.4 (4.9 to 8.2) | 7.9 (3.9 to 10.4) | 175 | 6.8 (6.1 to 8.7) | more in 16 of 16 |
| plain | 39.9 | 5.2 (2.7 to 7.7) | 5.5 | 5.5 (4.2 to 6.8) | 4.6 (3.3 to 6.4) | 150 | 6.8 (5.3 to 7.5) | |
| `spread=2` | 24.4 | 3.1 (2.2 to 5.0) | 3.5 | 3.9 (3.4 to 5.0) | 3.6 (3.0 to 5.0) | 125 | 5.5 (5.0 to 7.1) | fewer in 16 of 16 (foretold 13) |

Those are the numbers of evenness. The second count fixed at the start of this track, the waves with 5% of `Σ S`, was printed and left out of the table when it was first written. Means ± standard error; the arm, and in brackets the arm less its plain twin.

| at epoch 45 | above 5% at the fall | above 5% at 300 | the same without the wave 48, at the fall | at 300 | N at the fall | N at 300 |
|---|---|---|---|---|---|---|
| `spread=0` | 4.7 (−0.1 ± 0.3) | 5.9 (−0.2 ± 0.3) | 5.9 (1.4 ± 0.5) | 5.7 (0.2 ± 0.3) | 8.1 (2.6 ± 0.3) | 8.3 (1.7 ± 0.3) |
| `spread=0.5` | 5.1 (0.3 ± 0.3) | 5.8 (−0.4 ± 0.3) | 5.1 (0.6 ± 0.3) | 5.2 (−0.3 ± 0.3) | 7.4 (1.9 ± 0.3) | 7.2 (0.6 ± 0.2) |
| plain | 4.8 | 6.1 | 4.5 | 5.5 | 5.5 | 6.6 |
| `spread=2` | 4.2 (−0.6 ± 0.3) | 5.8 (−0.4 ± 0.3) | 4.1 (−0.4 ± 0.4) | 5.4 (−0.1 ± 0.3) | 4.1 (−1.4 ± 0.2) | 5.9 (−0.7 ± 0.2) |

So the start sets how evenly the strength is shared and hardly how many waves win. On the level field at the fall the wave 48 holds about a third of the strength over a flat tail, which is what `N = 8.1` is. The fall comes at different epochs (131, 153, 177, 195 on average); at the same epoch 150 the level and
the plain networks have the same median `N` (5.4 and 5.5). The effect on `N` lasts: 6 new networks of the reviewer, trained on to epoch 1000, have 9.7 (level) and 7.7 (doubled), apart by 2.0 ± 0.25, 6 of 6, with 8.2 and 7.5 waves above 5% (0.7 ± 0.5).

The race's number and the network's, over the 64 runs: rank correlation 0.86 (foretold 0.8), most of it between the arms; within an arm 0.74, 0.60, 0.71 and −0.15 for doubled, plain, halved and level.
That the wave 48 has the largest amplitude at epoch 125 in 16 of 16 levelled networks (6 of 16 plain ones) is read from `spread.csv`; taking it out was decided after that was seen. It is above 5% in 22 of the forty base networks at epoch 300, the next wave in 9. Its values are signs, one real number for each
frequency where the others hold two, and the mean of `cos²` is 1 for it and 1/2 for the others: that is why equal amplitudes are not equal speeds for it (derived in part, its speed not measured here).
A gap in this test: the table alone was changed, so in the levelled networks the units still carry the old head starts, hidden behind a table that leans the other way, and A shows that such a lean partly
wears off. An attempt at a start level in table and units both is G below; it failed as an instrument.

**E, another epsilon from epoch 150 on.** 12 networks, against the plain twins of B.

| epsilon | N at 300 | N at 500 | above the plain twin's at 500 | Σ S at 500 |
|---|---|---|---|---|
| 1e-8, plain | 6.7 | 7.5 | | 35 |
| 1e-12 | 6.7, foretold 7.2 | **7.4**, foretold 9 | 2 of 12, foretold 10 | 33, foretold above 35 |
| 1e-6 | 6.7, foretold 6.0 | 7.0, foretold 6.3 | 1 of 12, foretold 2 or fewer | 32 |

Refuted: a smaller `epsilon` does not feed the late stage. A larger one slows it by half a wave.

Withdrawn: a pattern seen afterwards (over the arms the number goes with `Σ S`). It is the common growth of both in time. Within the plain arm they correlate at −0.80, −0.40, 0.15 and 0.33 at epochs 150, 200, 300, 500, and in D equal sums go with 8.3 and 4.1 waves. The pattern was: over the plain, softer, sharper and `epsilon` twins the number goes with the total amplitude `Σ S`, whatever the arm (5.3 to 5.5 waves at 12 to 19;
5.9 at 20; 6.8 at 29; 7.0 to 7.5 at 32 to 35; 7.8 to 8.0 at 37; 7.2 at 38; 10 at 45; 12 at 47). The linear loss breaks it (2 to 3 at 87).

## Correction after the review: predictions (24 December, 23:05, before these arms were run)

A reviewer recomputed the tables and ran 14 networks of his own (`runs/race/review-count`). His numbers are reproduced here; what they change is in "Withdrawn or
corrected". Two tests he named as missing are made now. Seen before writing this: his tables, and the slopes of two waves of one network (1101).

**F. The same lead in the table and in `Down`, in the same networks.** 12 networks nobody has read (1149 to 1160), parted at epoch 45. `raise=1.1`, `lower=1.1` as in A;
`raise-down=1.1`, `lower-down=1.1` multiply the same halves of the waves of `w` by `1.1³` and `1/1.1³` through `Down`. The derivation says more than 2/3. Write `y` for a wave's
amplitude, `s_T, s_U, s_D` for the shares of table, `Up` and `Down` in its speed `Σ (∂y/∂weight)²/√(second moment)`. Scaling the table's wave by `e^τ` multiplies `y` by `e^{3τ}`, the squared slopes for the table by
`e^{4τ}` and those for the units by `e^{6τ}`, whatever the phases of the units. So the exponent of a lead is `1 − 2 s_T/3` when it stands in the table and `1 − 2 s_D` when it stands in `Down`: 2/3 each only when all six factors are balanced (`s = 1/2, 1/3, 1/6`).

| | foretold | |
|---|---|---|
| lead at 150, table and `Down` | 1.33 and 1.9 | grown by a larger factor in `Down` in 10 of 12 networks |
| exponent wave by wave, table; `Down`, epochs 45 to 70 | 0.36; 0.54 | as in A and in the review |
| 70 to 100 | 0.55; 0.66 | |
| 100 to 150 | 0.60; 0.66 | |
| the flow with the shares read from the networks | from 70 on within 0.1 of the measured ones; 45 to 70 about 0.63 and 0.87, above the measured by 0.25 or more: a failure of the flow | |
| share of a wave's power at 70 that lies along the wave of 45 | table 0.80, `w` 0.42 (0.46/0.57 and 0.24/0.57, what is left there of a lead) | if the table keeps 0.95 or more, overwriting is not what wears a lead off |

**G. A start level in the table and in the answers.** `level` gives the 48 waves of the table one power and then sets `Down` so that their amplitudes are one, too; networks 1101 to 1116, against the plain and the `spread=0` twins of D. If the waves differ in
nothing but head starts that the table hides in the units, `level` should no longer resemble its plain twin: rank correlation of the strengths, over the waves 1 to 47, at most 0.15 at epoch 100 (`spread=0`: 0.63). I expect a speed of the
wave's own: 0.45 at epoch 100 and 0.40 at 300; with the plain twin's amplitudes at 45 held fixed 0.6 at epoch 100. N at the fall 8 to 9, 14 without the wave 48; the wave 48 largest at epoch 125 in at least 14 of 16;
waves above 5% at epoch 300: 5.9, as in every other arm.

Added at 23:18. The first run of `level` is void and was thrown away: the write is normalized, so gains common to all waves change no amplitude, and the search for the old level blew `w` up from 2.3 to 598 (AdamW's steps then no longer move `Down`).
Its numbers were seen (4.3 waves at epoch 300, no likeness to the plain twin). The gains now have the geometric mean 1, a test holds the size of `w`, and the predictions above stand unchanged for the second run.

### Results of F and G

**F.** Ten networks (1149 to 1158; two of the twelve were cut by the time limit), four of the readings in five of them only. Medians.

| | table | `Down` | foretold |
|---|---|---|---|
| lead at once, at 70, at 100, at 150 | 0.49, 0.60, 0.82, 1.33 | 0.57, 0.76, 1.07, 1.74 | 1.33 and 1.9 at 150 |
| grown by a larger factor in `Down` | | 10 of 10 (by 0.41 ± 0.05) | 10 of 12 |
| winners at 150 from the raised half; if the first lead only stayed | 0.82; 0.58 | 0.91; 0.59 | |
| exponent, 45 to 70; 70 to 100; 100 to 150 | 0.33; 0.57; 0.63 | 0.51; 0.63; 0.62 | 0.36, 0.55, 0.60; 0.54, 0.66, 0.66 |
| the same by the tilted arms' own growth | 0.33; 0.58; 0.72 | **0.24; 0.47; 0.83** | |
| `Σ S` over the plain twin's, at once, at 70, at 100, at 150 | 1.01, 1.02, 1.10, 1.10 | **0.32, 0.61, 0.88, 1.18** | not looked at before |
| exponent of the flow at 45, 70, 100 | 0.62, 0.61, 0.59 | 0.89, 0.65, 0.62 | 0.63 and 0.87 at 45 |
| the lead in the changed factor itself, at 45, 48, 51, 55, 70 | 0.19, 0.18, 0.17, 0.16, 0.15 | 0.57, 0.26, 0.16, 0.13, 0.10 | |
| share of a plain wave's power at 70 along the wave of 45 | 0.98 | 0.97 (`w`) | 0.80, 0.42 |

What stands and what does not:

1. **The change to `Down` is not the same change as the one to the table.** 97 rows nearly fill the 128 channels, and to move single waves of `w` even the least change of `Down` leans on directions that the rows hardly have. It triples the size of the write, the write is normalized, and so
   every wave, raised or lowered, falls to a third of its amplitude at once (0.32 here, 0.30 in the reviewer's own file). The tilted networks then grow faster than the plain twin because they catch up. An exponent taken by the plain twin's growth is not one for them. By their own growth a lead put into `Down` has 0.24, 0.47, 0.83, no
   faster than one in the table before epoch 100. So neither "0.66 as derived" nor "a lead is worth more in `Down`" follows from this experiment, his or ours. That a wave ahead pulls away does.
2. **The flow fails at first and is not refuted later.** The table holds 0.57 of a wave's speed at epoch 45, 0.59 at 70, 0.64 at 100 and 0.72 at 150, `Down` 0.05 to 0.09: not the balance (1/2 and 1/6) that gives 2/3. With these shares the flow says 0.62 where the first 25 epochs show 0.33 to 0.37 (0.14 in the first three).
   From 70 on it says 0.61 and 0.59, and the four sets of networks show 0.54, 0.56, 0.57 and then 0.62, 0.59, 0.63, 0.66 by the plain twin's growth, 0.55 to 0.58 and 0.71 to 0.75 by their own. The measured exponent climbs all the time and passes the derived one; that is no confirmation of a law.
3. **Something the flow lacks takes back part of a lead in the table**, from 0.19 to 0.155 in 15 epochs, in networks whose amplitudes the tilt has otherwise left alone. The reviewer is right about this. Overwriting, the guess under test, is refuted by the criterion written before: 98% of the wave stays. A force that evens out the
   row powers (the tax on the vote for `q = a`) remains a guess that nobody has tested.

**G.** 16 networks. The second run has `w` at its old size (2.6 against 2.3), but the amplitudes again add up to 0.24 of the plain twin's from the start, for the reason just given (`|Down|` 11.6 before, 33.9 after, network 1101). `level` is therefore a level start with a damaged `Down`, and it decides less than it was made for.

| | `spread=0`, table alone | `level` | foretold for `level` |
|---|---|---|---|
| N at the fall; without the wave 48 | 8.1; 13.0 | 5.5; 5.4 | 8 to 9; 14 |
| N at 300; above 5% at 300 | 8.3; 5.9 | 5.7; 4.8 (−1.3 ± 0.3 against the plain twin) | 5.9 above 5% |
| wave 48 largest at epoch 125 | 16 of 16 | 15 of 16 | 14 of 16 or more |
| rank correlation with the plain twin at 100, at 300, waves 1 to 47 | 0.63, 0.57 | **−0.05, 0.12** | 0.45, 0.40; at most 0.15 at 100 if there were only hidden head starts |
| correlation of `ln S` with the plain twin's, first amplitude and table power held, at 70, 100, 300 | 0.88, 0.86, 0.60 (± 0.02) | 0.33, 0.44, 0.29 (± 0.04) | 0.6 at 100 |
| the same with another network | −0.05, −0.04, −0.04 (± 0.05) | 0.03, 0.02, 0.01 (± 0.05) | |

By the letter of the criterion written before (at most 0.15 at epoch 100) the waves would differ in hidden head starts alone. We do not claim that, because the change to `Down` did more than level the start, and because with the first amplitude and the table power held 0.44 ± 0.04 is left. What G does show: the likeness of a
levelled network to its plain twin is not carried by the table alone, since a change of `Down` that keeps every direction of the table and all of `Up` takes most of it away. What `spread=0` shows without any damage: at epoch 45 the weights hold a speed for each wave that is seen neither in its amplitude nor in its row power (0.88 at epoch 70, where it has
moved `ln S` by 0.10, against 0.12 in all). The reviewer's candidate for that speed (the squared slopes, units out of phase included) correlates with the growth at 0.14 ± 0.03 only.

## Commands

`B` is the binary, `F` are checkpoints; the outputs are in `runs/race/count`.

```text
B count-theory ; B count-standing
B count W 1 H OUT.csv F... --bound 6            # N, waves above 5%, Σ S, the loss of the clock alone
B count-race 128 1 128 T F... --bound 6         # the race run on from a checkpoint
B count-start 128 1 128 SEED 2 2 2 START.bin    # every start weight × 2, then: train ... SEED ... --start START.bin
B train 128 1 128 OUT 1001,...,1008 300 0.001:0.01:1e-8:sharpness=0.3 --bound 6 --save-at 0,20,45,70,100,150,200,300
B train W 1 H OUT SEEDS 300 0.001:0.01:1e-8 --bound 6 --save-at 0,20,45,70,100,150,200,300
D=runs/race/seeds/ckpt ; H=0.001:0.01:1e-8     # twins of the shared networks; all outputs in runs/race/count/twins
B count-continue 128 1 128 lead-45.csv $D $H 1101,...,1124 45 45,70,100,150 plain raise=1.1 lower=1.1 --bound 6        # A; lead-70.csv: 70 70,100,150; lead-again.csv: 1125,...,1140
B count-continue 128 1 128 late.csv $D $H 1101,...,1116 150 150,200,300,500 plain sharpness=0 sharpness=0.3 sharpness=3 --bound 6   # B
B count-continue 128 1 128 offset.csv $D $H 1101,...,1124 150 150,200,300 offset=0:6 offset=1:6 --bound 6             # C
B count-continue 128 1 128 spread.csv $D $H 1101,...,1116 45 45,70,100,125,150,175,200,250,300 plain spread=0 spread=0.5 spread=2 --bound 6   # D
B count-continue 128 1 128 epsilon.csv $D $H 1101,...,1112 150 150,200,300,500 epsilon=1e-12 epsilon=1e-6 --bound 6   # E
B count-continue 128 1 128 where-1149.csv $D $H 1149,...,1153 45 45,46,48,51,55,60,70,85,100,125,150 plain raise=1.1 lower=1.1 raise-down=1.1 lower-down=1.1 --bound 6   # F; where-1154.csv: 1154,...,1158 45 45,48,70,100,150
B count-continue 128 1 128 level.csv $D $H 1101,...,1116 45 45,70,100,125,150,175,200,300 level --bound 6              # G, read together with spread.csv
B count-arms FILE.csv...                        # every table of the twins; two files with the same reading are refused
# The reviewer's runs (a single wave, `Down`, epoch 1000), binary and tables: runs/race/review-count
```

## Limits

- 300 epochs. H = 512, W = 256, T = 3 and start × 2 answer few held-out cells by then (medians 835, 2056, 474 and 209 of 4656), so
  their numbers are of a clock inside a network that still answers by heart. No held-out accuracy was foretold.
- The checkpoints are 25 to 100 epochs apart, so `N` at the fall is read up to 100 epochs late.
- The spread between networks (5.5 to 8.0 over the eight at the base, 4.4 to 8.9 over forty) is as large as most effects; six networks cannot resolve one wave.
- The race treats the units as one number for each frequency, holds the six factors balanced, and leaves out AdamW,
  the minibatches and memorization. Its start at one size (0.60, 0.43) is measured, not derived.
- Four exponents were tried on the clocks of epoch 45. 2/3 had been derived and committed before.
- The twins change the loss, the table or `epsilon` of W = H = 128 networks at one rate. The seeds 1101 to 1124 serve in A to D together, so the parts are not independent samples of networks.
- `T` moves everything that hangs on the scale of the logits, not only the late waves; that T = 0.3 brings more of them is a fact, why it does so is not shown.
- In A half of the waves go up while the other half goes down. A single wave raised alone was tried by the reviewer (8 networks, a wave of rank 10: its lead went from 0.49 to 2.34 by epoch 150, up in 8 of 8).
- No clean change of `Down` or `Up` was found: scaling a wave of what the units read or write moves their weights along directions that the rows hardly have. So a lead was put cleanly into the table only, and a start level in table and units both is still to be made.
- `N` and the winners above 5% disagree about D and about the sizes. The winners are a threshold count of 4 to 6 with a spread of 1 between networks: 16 networks do not see a difference below 0.6.
- The sizes were not varied by intervention, with 5 to 8 networks each and different lengths of training; at W = 32 only 2 of 6 clocks had a loss of 0.1 or less when read.
- The card's budget of the correction was overrun: about 11 minutes in the queue's lanes, which other jobs shared, in place of 5; about 7 of them went into the void run of `level` and the second one.
