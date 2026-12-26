# Can the winning waves be foretold from the first weights?

Track `prediction` of S16, corrected after a review. Code: `src/race_prediction.rs` and `src/race_prediction/checks.rs`,
command `race-prediction`.

## Question

A network ends with a few of the 48 frequencies. Which ones can be told from its weights at epoch 0, when is the
choice settled, and does the irregularity of the trained half add anything?

**Outcome.** The winners are the `main` frequencies at epoch 300 (5% of the units' strength): 6 of 48, 5 to 7. Per
network: the area under the curve (AUC, the chance that a winner scores above a loser; 0.5 by chance) and the share
of winners among the top 8 (0.13 by chance, 0.77 at most). Numbers are medians over networks with the 10th and 90th
percentile, or means ± the standard error. Two networks from one start are compared by the correlation of their
winners (0 by chance, 1 for the same ones), and by that of the units' strengths, which has no threshold.

## Answer

- **To a good part, yes.** On 100 networks never used before, a frozen score of the weights at epoch 0 puts a winner above
  a loser with probability 0.895 [0.81, 0.95], in every one of the 100. Half of its top 8 win (0.496 ± 0.012).
- **What can be foretold is mostly the length** of the frequency's wave in the random table: it catches 0.23 of the variance
  of winning, the whole score 0.32. The clock already there by accident, the drive, tells almost nothing (0.56).
- **Much of the choice is not read.** The first weights fix 0.46 to 0.56 of the variance of winning, so about 40% of what they decide
  escapes every score here. The trained half adds 0.31 to 0.36, the order of the batches 0.13 to 0.2.
- **There is no moment of decision.** A new half given at epoch 20, 45, 70 or 100 leaves the winners correlated with the old
  ones by 0.65, 0.78, 0.82 and 0.88 (0.56 from epoch 0). Even at 100 it still changes one winner in ten.
- **The first gradient on the half says a little** about what that half will change: correlation 0.09 ± 0.03 within a start,
  about 1% of that variance. The half's character sums say nothing.

## Why the length (derived), and what the derivation leaves out

1. *One form, 48 vectors.* Let `e_k ∈ C^128` be the wave of the normalized rows at frequency `k`. Unit `i` reads
   `u = ⟨Up_i, e_k⟩`, `v = ⟨Up_i, J e_k⟩` and writes `w = ⟨Down_i, e_k⟩`, so the drive is `D(e_k) = Re Σ_i u v̄ w̄ / 8`:
   the same cubic form for every `k`. On the whole table nothing but `e_k` tells two frequencies apart.
2. *Averaged over the units, only its length counts to first order.* The Gaussian weights of the units favour no direction,
   except that `J` is singled out. The inversion `x → 1/x`, an exact symmetry, conjugates `e_k`, so `e* J e` enters only squared.
   What is left is `|e_k|²`, which chance spreads by √(2/256) = 9% (measured 8.8%), and `e·e`, see 3.
3. *Two things this average leaves out are of the same order.*
   - A network has one draw of 128 units. At equal length the powers of `u`, `v` and `w` differ between frequencies by 8.7%,
     8.6% and 8.7%, as much as the length does, and there is the bilinear `C_k` of point 5.
   - A shift of the logarithm, `x → 5x`, turns `e_k` by a phase but is no symmetry of this network, because one table serves `a`, `b`
     and the quotient: it takes ten trained networks from 95.6% right on the whole table to 1.0%, while `x → x^5` and `x → 1/x`
     move the loss by less than 1e-14. So `Re(e·e)/|e|²`, how much more of a wave is cosine than sine, may count too, and it does,
     slightly: AUC 0.541 ± 0.010 on 200 networks (`even_part`, 48 left out).
4. *Frequency 48 needs a doubling.* Its waves are signs, one real number where the others hold two, so its share of the table is half of
   theirs. In orthonormal coordinates the aligned flow is `s' = s²` for all when its amplitudes are doubled. This one frequency
   makes the step from 0.774 (`table_share`) to 0.857 (length). Even so 48 wins more often than its doubled
   share explains: in 104 of 200 networks, the others in 24 each (at most 36, no more uneven than chance: χ² = 37.6 on 46
   degrees); the fit adds 1.2 to its log odds. A guess: a sign has no phase to align.
5. *Which waves lose less at first.* At the start the logit of `q = a` is `⟨r_a, r_a⟩ = 128`, far above the rest, so the loss is the mean
   of `z_a − z_{a/b}`. Of the block, `f ≈ h/2` leaves `(g/4s) C_k` with `C_k = Re Σ_i u_i w̄_i` (`self_copy`), its copy of `a`
   into its own logit. Descent pushes it down, and it is bilinear in `e_k`. So `−C_k` *orders* the first steps of the shares.
6. *Why nearly all waves shrink together.* Past the block the same loss is, over the whole table, `(96/97)(128 − |m|²)`, `m` the mean of the 96
   rows: `a/b` runs through all of them once for each `a`, and `⟨Jm, m⟩ = 0`. Descent lengthens `m` in proportion to itself. The rows keep their
   length, so the power that the constant wave gains is lost by the others.

What the training does with 5 and 6 (`course`, `lengths`):

| | first step down the gradient, whole table | AdamW on the half, until epoch 1 | 8 | 20 | 45 |
|---|---|---|---|---|---|
| correlation of `self_copy` with the change of the share | −0.94 | −0.79 | −0.69 | −0.59 | −0.51 |
| shares that grow, of 47 | | 36% | 19% | 0 | 0 |
| mean relative change of a share | negative in 200 of 200 | −0.3% | −4% | −29% | −53% |
| the constant's share (0.010 at the start) | | 0.013 | 0.050 | 0.29 | 0.53 |

Medians of the 100 test networks, for the first column of 200. The last two rows say the same thing twice, as the power is fixed. Over
200 networks the mean relative first step goes with minus the constant's share at the start, correlation −0.76, and 0.95 of it is
proportional to that share, as 6 wants. That 6 is also the reason under AdamW is not shown by an intervention.

## The score

`main` = 1.083 `wave_share` + 0.889 `unit_gain` + 1.235 [k = 48] + 0.835 `flow_share_whole`, each column a logarithm or a signed
value, standardized over the network's 48 frequencies. `wave_share` is the length, `unit_gain` the length of the gradient of `D(e_k)`
by the units' weights, `flow_share_whole` the first step of the share down the gradient of the loss of the whole table.
`weights alone` has `self_copy` (weight −0.773) in place of that gradient. About 50 columns and 60 fits were tried on the choosing
networks 1001–1060, by ten-fold cross-validation. The scores were then frozen in the source (`FROZEN`), and nothing was changed after the
test networks 1101–1200 were read. The single columns below are read on the test networks too; none was picked from them.

| Score at epoch 0, 100 test networks | AUC | among the top 8 |
|---|---|---|
| drive | 0.563 [0.36, 0.73] | 0.204 ± 0.014 |
| `table_share` as it is | 0.774 [0.66, 0.91] | 0.401 ± 0.013 |
| `self_copy`, the lowest first | 0.639 [0.48, 0.82] | |
| amplitudes of u / v / w | 0.778 / 0.742 / 0.800 | 0.354 / 0.305 / 0.366 |
| length of the wave (48 doubled, nothing fitted) | 0.857 [0.74, 0.93] | 0.424 ± 0.014 |
| `unit_gain` | 0.858 [0.77, 0.94] | 0.443 ± 0.013 |
| weights alone (frozen) | 0.892 [0.81, 0.96] | 0.474 ± 0.013 |
| **`main` (frozen)** | **0.895 [0.81, 0.95]** | **0.496 ± 0.012** |
| `main`, frequency 48 left out | 0.890 [0.80, 0.96] | 0.465 ± 0.013 |
| `main`, the winners of the next seed instead | mean 0.532 ± 0.013, without 48 0.503 | |

On 1061–1200, 40 more networks that nothing was fitted on, `main` has 0.897 [0.81, 0.97], 140 of 140 above 0.5, and catches 0.316 ± 0.014 of the
variance of winning. The reviewer got the same numbers with code of his own, and with the winners read from the drive.

**What each part adds.** Fitted on 1001–1060, read on 1061–1200, frequency 48 left out (`compare`):

| Columns | mean AUC | less the length, network by network | variance of winning caught |
|---|---|---|---|
| length | 0.845 ± 0.007 | | 0.225 ± 0.013 |
| length, `unit_gain` | 0.852 | +0.008 ± 0.002 | 0.237 |
| length, `u`, `v`, `w` | 0.857 | +0.012 ± 0.002 | 0.245 |
| length, `self_copy` | 0.872 | +0.027 ± 0.004 | 0.264 |
| length, `unit_gain`, `self_copy`, `u`, `v`, `w`, drive | 0.890 | +0.045 ± 0.005 | 0.297 |
| the same and `even_part` | 0.890 | +0.045 | 0.303 |

`unit_gain` is no second finding beside the length: it grows with its cube. Of the terms of point 3 `self_copy` is the one that matters most;
`u`, `v` and `w` spread as much as the length and say much less.

By rank of `main` the frequency wins in 77% of the test networks (first), 70% (second), 55% (3–4), 35% (5–8), 16% (9–16), 7% (17–24), 1.6%
(25–48). On the ten **long runs** of `runs/bounded` (1340 to 9569 epochs, 8.5 winners) `main` at epoch 0 has 0.866 [0.76, 0.92], and 0.525
± 0.052 among 8 (chance 0.177). Most of those winners are there by epoch 250, so this is the same finding, not a second one.

## What the start, the half and the order fix

Correlation of the winners of two networks from the same first weights, and of their units' strengths:

| The second network has | starts | winners | strengths | winners in common (by chance) |
|---|---|---|---|---|
| another half and order | 1001–1010 | 0.462 ± 0.049 | 0.561 ± 0.055 | 0.515 ± 0.045 (0.12) |
| the same | 1061–1072 | 0.561 ± 0.054 | 0.625 ± 0.041 | 0.668 ± 0.057 (0.14) |
| the same half, another order | 1001–1010 | 0.825 ± 0.041 | 0.917 ± 0.017 | 0.844 ± 0.040 (0.13) |
| the same | 1061–1072 | 0.867 ± 0.018 | 0.913 ± 0.017 | 0.938 ± 0.029 (0.14) |

The reviewer's 14 starts, which hold the 12 above, give 0.555 and 0.875, the crossed runs of track `causes` (8 starts, his reading) 0.514 and 0.797.
The remainder is the order of the batches and no noise of the machine: the same start, half and order give the same network bit for bit
(two runs of mine taken up at epoch 45, one of his from the start).

Of the 0.46 to 0.56 that the start fixes, the length reads 0.23 and the whole score 0.32. The table alone, with the matrices of another start, carries
0.24 (track `swap`, 24 starts; reviewer 0.26 ± 0.07 on 11). So its length is about all that the table says by itself; what is not read lies in how the table and
the matrices fit together. That a longer wave *causes* the win is shown elsewhere, by making it longer (`planting`) and by shuffling the lengths.

**When the outcome is settled** (`fork`). Networks 1061–1072 were taken up at an epoch, with Adam's memory, and trained to 300 on another half in another
order, or on their own half in another order; compared with the untouched run.

| Taken up at epoch | 0 | 20 | 45 | 70 | 100 |
|---|---|---|---|---|---|
| another half: winners | 0.561 ± 0.054 | 0.647 ± 0.037 | 0.782 ± 0.041 | 0.815 ± 0.035 | 0.875 ± 0.025 |
| another half: strengths | 0.625 ± 0.041 | 0.777 ± 0.033 | 0.901 ± 0.023 | 0.940 ± 0.016 | 0.975 ± 0.007 |
| another half: winners in common (chance 0.12 to 0.14) | 0.668 | 0.678 | 0.800 | 0.828 | 0.906 |
| own half, another order: winners | 0.867 ± 0.018 | 0.945 ± 0.021 | 0.945 ± 0.014 | | |
| own half, another order: strengths | 0.913 ± 0.017 | 0.983 ± 0.004 | 0.991 ± 0.002 | | |
| *caught by a score fitted anew at that epoch* | 0.304 | 0.511 | 0.611 | 0.670 | 0.733 |
| *its AUC* | 0.900 | 0.957 | 0.976 | 0.988 | 0.993 |

The order of the batches stops counting by epoch 20. The half goes on counting past epoch 100. In the last two rows a logistic of the eight columns of
the weights is fitted at each epoch on 1001–1060 and read on 1101–1200: at every epoch the weights fix more than it reads. The scores
frozen at epoch 0, read later, go 0.892, 0.913, 0.940, 0.960, 0.983, 0.992, 0.997 at epochs 0, 5, 20, 45, 70, 100, 150 (`weights alone`). That is what
one can *read*, and it does not say when the outcome is settled.

**The half.** Over all frequencies it adds nothing that the AUC sees at epoch 0: the gradient on the seed's own half in place of the whole table changes the AUC of `main` by
+0.003 ± 0.002, the character sums of the trained cells by −0.001 ± 0.001 (1061–1200); alone the sums have 0.500 ± 0.009 without 48.
The sharper test holds the start fixed (`halves`): what the first step of the share on a half says, less its mean over the halves of that start,
against what the half makes win, less its mean.

| Starts | halves | correlation within a start | positive | halves exchanged at random, as high | the right half named (chance 0.5) |
|---|---|---|---|---|---|
| 1001–1010, my twins | 2 | 0.044 ± 0.070 | 5 of 10 | 2713 of 10000 | 0.533 ± 0.093 |
| 1061–1072, taken up at 0 | 2 | 0.097 ± 0.042 | 9 of 12 | 233 of 10000 | 0.649 ± 0.079 |
| 1001–1008, runs of `causes` | 4 | 0.134 ± 0.025 | 8 of 8 | 0 of 10000 | 0.633 ± 0.029 |
| all 30 | | 0.088 ± 0.029 | 22 of 30 | | 0.61 |

The second and third rows are networks that the reviewer read too (0.120 ± 0.024 on his 22 starts); only the first is new, and by itself it decides nothing.
The first step of the drive, the character sums and the drive over the trained cells name nothing (means between −0.02 and 0.06, none beyond 1.2 errors). Adam's
first step, by the signs of the gradient, gives −0.033 ± 0.059, 0.040 ± 0.028 and 0.118 ± 0.035. How the
half works together with the start stays open: this sign is about 1% of what the half changes.

## Withdrawn or changed after the review

| Said before | Now |
|---|---|
| "To first order only the length of a wave can tell two frequencies apart; the shift makes `e·e` count only squared." | True only averaged over the units, and the shift is no symmetry. The given units add terms of the same order (+0.045 in AUC), `Re(e·e)` a small one. |
| "What decides is mostly the length." | What can be *foretold* is mostly the length; it reads under half of what the start fixes. |
| `unit_gain` beside the length as a finding of its own | It adds 0.008 to the AUC. |
| "Each wave grows or shrinks at a rate set by its own `−C_k`." | `−C_k` orders the losses; nearly all waves shrink together, for the reason of point 6. Under AdamW the correlation is −0.79, not −0.94. |
| "The split adds nothing at epoch 0." | Its character sums add nothing; its first gradient holds a weak sign. |
| "Most of the order is decided at epoch 0, the last places are given out between 45 and 100." | That was what a score reads. New halves in the middle of training change winners at every epoch tried, 100 included. |
| "The score catches two thirds of what the weights fix; the 0.17 left to the order may be noise of the machine." | About 60% (0.32 of 0.46 to 0.56); a repeat is exact. |

One objection holds only in part: the review says that `u`, `v`, `w` at equal length matter as the length does, by order of size. They do spread as much, but add
0.012 to the AUC; most of the 0.045 is `self_copy`.

## Expectations and what came

Written before the results: 1 to 6 in `bcdc753bc`, 7 and 8 in `f3651390b`, 9 to 12 in `bf35bbe3a`, 13 and 14 in `2d9b78d3e` (14 after the first line of the
twins table was seen, before the second), 15 to 21 in `03f9aecb3`, after the review. Of these 15, 19 and 20 are recounts of numbers that the review
gives, and the 0.56 and 0.88 from epoch 0 in 18 as well; 16, the ten twins of 17, the later epochs of 18, and 21 were not known. The agent that wrote them was stopped after one run, the check
of 18 on two networks; another ran and read the rest.

| | Expected | Came | |
|---|---|---|---|
| 1 | best score 0.66, 0.32 among 8, through the drive | 0.895, 0.50, through the length | failed, far too low |
| 2 | `table_share` 0.58 | 0.774 | failed |
| 3 | the gradient on the half adds at most 0.03 to the weights | 0.007 on average | held |
| 4 | the split's sums alone 0.50 ± 0.02, added < 0.01 | medians 0.53 to 0.57, through 48; without it 0.500 ± 0.009 (all together); −0.001 added | partly: the medians only without 48 |
| 5 | 0.75 by epoch 5, 0.90 by epoch 30 | 0.90 at epoch 1 | failed |
| 6 | twins: other half and order 0.78, same half 0.85 | 0.87 and 0.99 (AUC of the twin's strengths) | failed; other weights not run |
| 7 | `self_copy` against `flow_share_whole` below −0.8 | −0.94, 60 networks and 200 | held |
| 8 | it does as well, within 0.01 | mean 0.888 against 0.895 | held |
| 9 | test 0.90 (0.88 to 0.92), 0.50 among 8, ≥ 97 of 100 above 0.5; weights 0.89, length 0.85, drive 0.56; without 48 −0.02 at most | 0.895, 0.496, 100 of 100; 0.892, 0.857, 0.563; −0.005 | held |
| 10 | the split changes the AUC by less than 0.005 | +0.002, −0.001 | held |
| 11 | rank 1 wins in 70%, ranks 25–48 in 1.5% each | 77%, 1.6% | held |
| 12 | weights alone 0.93 / 0.95 / 0.97 / 0.99 at 5 / 20 / 45 / 100; `main` dips at 20 and 30 | 0.913 / 0.940 / 0.960 / 0.992; it stalls, no dip | partly |
| 13 | long runs 0.85 (0.78 to 0.90), 0.50 among 8 | 0.866, 0.525 | held |
| 14 | the weights fix 0.45, with the split 0.50, the score catches 0.32 | 0.46, 0.83, 0.319 | the split failed: it fixes far more |
| 15 | length 0.845, with the units 0.89; `u`, `v`, `w` spread by 9% | 0.845, 0.890; 8.7%, 8.6%, 8.7% | held (a recount) |
| 16 | `even_part` 0.50 ± 0.02 on 200 networks | 0.541 ± 0.010; 0.540, 0.560, 0.535 on 1001–1060, 1061–1100, 1101–1200 | failed: a small term is there |
| 17 | within my ten twins 0.12 (0.04 to 0.20), the right half in 0.62 | 0.044 ± 0.070, 0.533 ± 0.093 | undecided: too few networks to tell 0.12 from 0 |
| 18 | other half at 20 / 45 / 70 / 100: 0.62 / 0.72 / 0.82 / 0.90 | 0.65 / 0.78 / 0.82 / 0.88 | held, within 1.5 errors |
| | own half, another order at 20 / 45: 0.89 / 0.92 | 0.945 / 0.945 | 20 failed: the order counts less |
| | same half and order: bit for bit | yes, 2 of 2 | held |
| 19 | `self_copy` with the change −0.79 after 1 epoch, −0.69 after 8 | −0.79, −0.69 | held (a recount) |
| 20 | a score fitted anew 0.96 / 0.98 / 0.99 at 20 / 45 / 70 | 0.957 / 0.976 / 0.988 | held (a recount) |
| 21 | the mean first step with minus the constant's share: −0.8 (−0.6 to −0.95) on 1001–1060 | −0.74; −0.76 on 200 | held |

## Commands

    R=runs/race/seeds/ckpt; O=runs/race/prediction; E=0,1,2,3,5,8,12,20,30,45,70,100,150; N=bounded-6-w128-d1-h128; A=0.001_0.01_1e-8
    capri-micro-v2 race-prediction features 128 1 128 $O/start-60.csv $R 1001-1060 0 300 --bound 6      # start-200.csv: 1001-1200
    capri-micro-v2 race-prediction features 128 1 128 $O/test-100.csv $R 1101-1200 $E 300 --bound 6     # course-60.csv: 1001-1060
    capri-micro-v2 race-prediction fit $O/start-60.csv 1001-1060 0 COLUMN,... ...
    capri-micro-v2 race-prediction test $O/test-100.csv 1101-1200 $E
    capri-micro-v2 race-prediction judge $O/test-100.csv 1101-1200 0
    # The second round.
    capri-micro-v2 race-prediction compare $O/start-200.csv 1001-1060 $O/start-200.csv 1061-1200 0 COLUMN,... ...
    capri-micro-v2 race-prediction compare $O/course-60.csv 1001-1060 $O/test-100.csv 1101-1200 EPOCH \
        wave_share,unit_gain,self_copy,numerator,divisor,candidate,drive,size
    capri-micro-v2 race-prediction single $O/start-200.csv 1001-1200 0 even_part,split_total
    capri-micro-v2 race-prediction lengths $O/start-200.csv 1001-1200
    capri-micro-v2 race-prediction course $O/test-100.csv 1101-1200 self_copy 1,8,20,45
    capri-micro-v2 race-prediction rename 128 1 128 $R 1001-1010 --bound 6
    capri-micro-v2 race-prediction fork 128 1 128 $R $O/fork 1061-1072 0,20,45,70,100 half --bound 6    # order: 0,20,45; same: 45
    capri-micro-v2 race-prediction twins 128 1 128 $R $O/fork/half-045 1061-1072 300 S --bound 6
    capri-micro-v2 race-prediction twins 128 1 128 $R $O/twin/ckpt 1001-1010 300 S-T-T --bound 6        # and S-S-T
    capri-micro-v2 race-prediction halves 128 1 128 "$R/$N-s{S}-$A/e00000.bin" 1001-1010 \
        "{S}=$R/$N-s{S}-$A/e00300.bin" "{T}=$O/twin/ckpt/$N-s{S}-{T}-{T}-$A/e00300.bin" --bound 6
    # For the runs of `causes` HALF=FILE is 101=runs/race/causes/runs/plain/{S}-{S}-{S}-101-201/e03000.bin and so on, halves 101 to 104, orders 201 and 202.

## Limits

- One recipe: width 128, hidden 128, bounded SiLU with c = 6, rate 0.001, decay 0.01, half of the table.
- The score was chosen on 60 networks, not on the 100 planned: the seeds 1061–1100 were trained later than the test seeds.
- The winners are read at a threshold of 5%. A frequency near it changes sides easily: from epoch 100 on another half moves the winners (0.88) more than
  the strengths (0.98).
- A new half in the middle of training is also a jolt: about half of its cells were never trained. What it changes may in part be the jolt and
  not the content of the half. Twelve networks, four epochs; whether a single network settles at once, at a time of its own, cannot be seen here.
- The correlation of the first gradient with what a half changes rests on 30 starts, 20 of them read by the reviewer first.
- Points 1 to 6 hold at the start, to first order, for descent on the whole table. The unread 40% of what the start fixes, and how the half acts with the start, stay open.
- The forks took ten minutes of the GPU, twice what was allowed for the missing test.
