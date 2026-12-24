# Can the winning waves be foretold from the first weights?

Track `prediction` of S16. Code: `src/race_prediction.rs`, command `race-prediction`. The expectations below
were committed before the results they speak of: 1 to 6 in `bcdc753bc`, 7 and 8 in `f3651390b`, 9 to 12 in
`bf35bbe3a`, 13 and 14 in `2d9b78d3e`.

## Question

A network ends with a few of the 48 frequencies. Which ones can be told from its weights at epoch 0, how early
is the race decided, and does the irregularity of the trained half add anything?

**Outcome.** The winners are the `main` frequencies at epoch 300 (5% of the units' strength): 6 of 48, 5 to 7.
Per network: the area under the curve (AUC, the chance that a winner scores above a loser; 0.5 by chance) and
the share of winners among the top 8 (0.13 by chance, 0.77 at most, as there are 6). Numbers are medians over
networks with the 10th and 90th percentile, or means ± the standard error.

## Answer

Yes. On 100 networks never used before, a score of the weights at epoch 0 puts a winner above a loser with
probability 0.895 [0.81, 0.95], in every one of the 100. Half of its top 8 win (0.496 ± 0.012 against 0.129). What
counts is the length of the frequency's wave in the random table; the drive, the clock already there by
accident, tells almost nothing (0.56).

## Why the length (derived)

1. *One form, 48 vectors.* Let `e_k ∈ C^128` be the wave of the normalized rows at frequency `k`. Unit `i` reads
   `u = ⟨Up_i, e_k⟩`, `v = ⟨Up_i, J e_k⟩` and writes `w = ⟨Down_i, e_k⟩`, so the drive is `D(e_k) = Re Σ_i u v̄ w̄ / 8`:
   the same cubic form for every `k`. On the whole table nothing but `e_k` tells two frequencies apart.
2. *Only its length counts to first order.* The Gaussian weights of the units favour no direction, except that
   `J` is singled out. A shift of the logarithm turns `e_k` by a phase, so `e·e` may enter only as `|e·e|²`; the
   inversion `x → 1/x` conjugates it, so `e* J e` enters only squared. Both are of second order in 1/√128.
   What is left is `|e_k|²`, the share of the table's power, which chance spreads by √(2/256) = 9%
   (measured 8.7%). The phases that the drive depends on are random at first and get aligned by training.
3. *Frequency 48 needs a doubling.* Its waves are signs, one real number where the others hold two, so its
   share is half of theirs. In orthonormal coordinates the aligned flow is `s' = s²` for all when its amplitudes
   are doubled. Even so 48 wins more often than its doubled share explains (in 52 of the 100 test networks; the
   fit adds 1.2 to its log odds). A guess: a sign has no phase to align.
4. *A head start of random sign.* At the start the logit of `q = a` is `⟨r_a, r_a⟩ = 128`, far above the
   rest, so the loss is the mean of `z_a − z_{a/b}`. Over the whole table the terms past the block touch the
   constant wave only. Of the block, `f ≈ h/2` leaves `(g/4s) C_k` with `C_k = Re Σ_i u_i w̄_i` (`self_copy`), its copy
   of `a` into its own logit. Descent pushes it down, and it is bilinear in `e_k`: each wave grows or shrinks at a
   rate set by its own `−C_k`.

The score `main` = 1.083 `wave_share` + 0.889 `unit_gain` + 1.235 [k = 48] + 0.835 `flow_share_whole`, each column a
logarithm or a signed value, standardized over the network's 48 frequencies. `unit_gain` is the length of the
gradient of `D(e_k)` by the units' weights, `flow_share_whole` the first step of the share down the gradient of the
loss of the whole table. `weights alone` has `self_copy` (weight −0.773) in place of that gradient.

## Method

    R=runs/race/seeds/ckpt; O=runs/race/prediction; E=0,1,2,3,5,8,12,20,30,45,70,100,150
    capri-micro-v2 race-prediction features 128 1 128 $O/start-60.csv $R 1001-1060 0 300 --bound 6
    capri-micro-v2 race-prediction fit $O/start-60.csv 1001-1060 0 COLUMN,... ...
    capri-micro-v2 race-prediction features 128 1 128 $O/test-100.csv $R 1101-1200 $E 300 --bound 6
    capri-micro-v2 race-prediction test $O/test-100.csv 1101-1200 $E
    capri-micro-v2 race-prediction judge $O/test-100.csv 1101-1200 0

About 50 columns and 60 fits were tried on the choosing networks (47 of them at first, then 60), by ten-fold
cross-validation. The scores were then frozen in the source (`FROZEN`), and nothing was changed after the test
networks were read. The single columns below are read on the test networks too; none was picked from them.

## Results on the 100 test networks

| Score at epoch 0 | AUC | among the top 8 |
|---|---|---|
| drive | 0.563 [0.36, 0.73] | 0.204 ± 0.014 |
| `table_share` as it is | 0.774 [0.66, 0.91] | 0.401 ± 0.013 |
| `self_copy`, the lowest first | 0.639 [0.48, 0.82] | |
| amplitudes of u / v / w | 0.778 / 0.742 / 0.800 | 0.354 / 0.305 / 0.366 |
| their product / size | 0.836 / 0.786 | 0.409 / 0.385 |
| length of the wave (48 doubled, nothing fitted) | 0.857 [0.74, 0.93] | 0.424 ± 0.014 |
| `unit_gain` | 0.858 [0.77, 0.94] | 0.443 ± 0.013 |
| weights alone (frozen) | 0.892 [0.81, 0.96] | 0.474 ± 0.013 |
| **`main` (frozen)** | **0.895 [0.81, 0.95]** | **0.496 ± 0.012** |
| `main`, the winners of the next seed instead | mean 0.532 ± 0.013 | |
| `main`, frequency 48 left out of the count | 0.890 [0.80, 0.96] | 0.465 ± 0.013 |

By rank of `main` the frequency wins in 77% of the networks (first), 70% (second), 55% (3–4), 35% (5–8), 16%
(9–16), 7% (17–24), 1.6% (25–48). Its logistic foretells 6.06 winners a network; there are 6.18. The control above
0.5 is frequency 48, which wins in about half of the networks; without it the control is 0.503.

**Long runs.** On the ten networks of `runs/bounded`, trained for 1340 to 9569 epochs, with 8.5 winners at the end,
`main` at epoch 0 has 0.866 [0.76, 0.92], and 0.525 ± 0.052 among 8 (chance 0.177).

**When it is decided**, the same frozen scores read later (AUC, medians, 100 networks):

| Epoch | 0 | 1 | 3 | 5 | 8 | 12 | 20 | 30 | 45 | 70 | 100 | 150 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights alone | 0.892 | 0.900 | 0.906 | 0.913 | 0.930 | 0.933 | 0.940 | 0.948 | 0.960 | 0.983 | 0.992 | 0.997 |
| among 8 (at most 0.77) | 0.47 | 0.49 | 0.51 | 0.53 | 0.54 | 0.55 | 0.56 | 0.58 | 0.61 | 0.66 | 0.72 | 0.74 |
| `main` | 0.895 | 0.905 | 0.916 | 0.920 | 0.928 | 0.929 | 0.930 | 0.927 | 0.937 | 0.969 | 0.992 | 0.996 |

There is no moment of decision: most of the order is there at epoch 0, it firms up slowly until epoch 45, and the
last places are given out between 45 and 100. On the choosing seeds (1001–1040) the spread of the shares over the
frequencies grows from 9% to 18% by epoch 45 and to 38% by epoch 100.

**The split.** Seen from epoch 0 it adds nothing: the gradient on the seed's own half in place of the whole table
changes the AUC by +0.002 ± 0.002, the character sums of the trained cells by −0.001 ± 0.001, and alone they give
means of 0.524 to 0.546, no more than a score that only names frequency 48 (0.536), whose sums are 1 by
definition. But the split matters. Twins of
ten networks (seeds 1001–1010, trained again from the same weights):

| The twin has the same | winners in common | by chance | correlation of the winners |
|---|---|---|---|
| weights | 0.515 ± 0.045 | 0.121 | 0.462 ± 0.049 |
| weights and split | 0.844 ± 0.040 | 0.129 | 0.825 ± 0.041 |

So the weights fix about 0.46 of the variance of winning, and the score catches 0.319 ± 0.015, two thirds of that.
On the same ten networks `main` orders the frequencies at least as well as training once more from the same weights on
another half does: 0.906 [0.87, 0.96] against 0.871 [0.73, 0.93] for the twin's strengths (these ten are among the
60 that the score was fitted on). The half fixes another 0.36, and the order of the batches the last 0.17. The half does
this together with the weights: its own sums foretell nothing, and track `causes` finds in its crossed runs that the
same half with other weights gives no common winners beyond chance. How it does so is not in the first step of
the gradient, and stays open here.

## Expectations and what came

| | Expected | Came | |
|---|---|---|---|
| 1 | best score 0.66, 0.32 among 8, through the drive | 0.895, 0.50, through the length | failed, far too low |
| 2 | `table_share` 0.58 | 0.774 | failed |
| 3 | the gradient on the half adds at most 0.03 to the weights | 0.007 on average | held |
| 4 | the split's sums alone 0.50 ± 0.02, added < 0.01 | medians 0.53 to 0.57 alone, through frequency 48; −0.001 added | partly |
| 5 | 0.75 by epoch 5, 0.90 by epoch 30 | 0.90 at epoch 1 | failed, it is decided earlier |
| 6 | twins: other half and order 0.78, same half 0.85 | 0.87 and 0.99 (AUC of the twin's strengths) | failed; other weights not run |
| 7 | `self_copy` against `flow_share_whole` below −0.8 | −0.94 [−0.96, −0.92], 60 networks | held |
| 8 | it does as well, within 0.01 | mean 0.888 against 0.895 | held |
| 9 | test 0.90 (0.88 to 0.92), 0.50 among 8, ≥ 97 of 100 above 0.5; weights 0.89, length 0.85, drive 0.56; without 48 −0.02 at most | 0.895, 0.496, 100 of 100; 0.892, 0.857, 0.563; −0.005 | held |
| 10 | the split changes less than 0.005 | +0.002, −0.001 | held |
| 11 | rank 1 wins in 70%, ranks 25–48 in 1.5% each | 77%, 1.6% | held |
| 12 | weights alone 0.93 / 0.95 / 0.97 / 0.99 at 5 / 20 / 45 / 100; `main` dips at 20 and 30 | 0.913 / 0.940 / 0.960 / 0.992; it stalls, no dip | partly |
| 13 | long runs 0.85 (0.78 to 0.90), 0.50 among 8 | 0.866, 0.525 | held |
| 14 | the weights fix 0.45, with the split 0.50, the score catches 0.32 | 0.46, 0.83, 0.319 | the split failed: it fixes far more |

Expectation 14 was written after the first line of the twins table was seen, before the second.

## Limits

- One recipe: width 128, hidden 128, bounded SiLU with c = 6, rate 0.001, decay 0.01, half of the table.
- The score was chosen on 60 networks, not on the 100 planned: the seeds 1061–1100 were trained later than the test
  seeds. The frozen scores were not changed after the test.
- The winners at epoch 300 are read from the units' strength at a threshold of 5%; long runs have 8.5 of them.
- The twins are ten networks, 20 runs; the planned forty did not get the GPU. The same weights with the same
  half and order are not repeated, so the 0.17 left to the order may hold some noise of the machine.
- Points 1 to 4 are a derivation to first order at the start, checked by the correlation −0.94 and by the scores. That
  the length *causes* the win is not shown here: that needs a wave made longer by hand (track `planting`).

## Second round: designs and expectations (after a review)

A reviewer recounted the tables above with code of his own, trained 28 more twins (starts 1061–1074) and 11 networks with exchanged tables, and
objected to the derivation, to "adds nothing" about the split and to "decided". Written before a number of this section was computed; I know the
reviewer's numbers, so 15, 19 and 20 are recounts and not forecasts.

- 15. *What the units add.* Fitted on 1001–1060, read on 1061–1200, frequency 48 left out: the length alone has a mean AUC of 0.845, with `unit_gain`,
  `self_copy`, the amplitudes of `u`, `v`, `w` and the drive 0.89. Over the frequencies the powers of `u`, `v`, `w` at equal length spread as much as the length, 9%.
- 16. *What the missing shift symmetry could let in.* One table serves `a`, `b` and `q`, so shifting the logarithm is not a symmetry of the
  network, and the real part of `e·e`, how much more of a wave is cosine than sine, may count to first order. The drive and the self copy do not
  contain it to that order. Its AUC on 200 networks: 0.50 ± 0.02.
- 17. *The split, start by start.* For one start and two halves, does the difference of the first steps of the share foretell the difference of
  the winners? Reviewer: correlation 0.12 ± 0.02 on 22 starts. On my own ten twins, whose halves he did not use: 0.12, between 0.04 and 0.20; the right half
  named in 0.62 of the cases.
- 18. *When it is settled.* The missing test: networks 1061–1072 are taken at epoch 20, 45, 70 or 100 with Adam's memory and trained to 300 on
  another half in another order, or on the same half in another order. Correlation of the winners with those of the untouched run, over the starts: other half
  0.62 / 0.72 / 0.82 / 0.90 (0.56 from epoch 0); same half 0.89 at 20 and 0.92 at 45 (0.88 from epoch 0). The same half and order must give the untouched run bit for bit.
- 19. *The first derivation against the real training.* `self_copy` against the change of the share: −0.79 after one epoch, −0.69 after eight.
- 20. A score fitted again at each epoch reads 0.96 at 20, 0.98 at 45, 0.99 at 70.
- 21. *Why all waves shrink together.* Past the block the loss touches the constant wave only (point 4) and pushes it up in proportion to
  itself; the rows have a fixed length, so every other wave loses the same fraction. If this is the reason, then over networks the mean relative first
  step of the 48 shares goes as minus the constant's share at the start: correlation −0.8 (−0.6 to −0.95) on 1001–1060.
