# Planting: can we choose the waves?

**Answer.** Yes, by a nudge. Raise four frequencies, drawn at random, by 20% in the random number table, keep its total power, and
56 of 64 win (16 networks), where 7 of 64 win untouched; with 10% it is 30 of 64, with 10% less 1 of 24. The odds read off
untouched networks foretold 58.4, 35.6 and 0.1. So the start decides, and mostly through the amplitude of a wave in the table.
What `Up` and `Down` read of a wave counts too, about 3 to 4 times less for the same factor, and one fit on untouched networks
foretells both kinds of change. "The largest `A B C` wins" is wrong: with `A B C` held at its untouched value and only the table raised, 46 of 64 win.
The waves also compete: raising four pushes the others out more than three times further than their amplitudes foretell. And the task has a veto: a planted set that cannot
divide gets a wave of the missing kind, in 18 of 20 networks by epoch 300 and in the two others by epoch 450.

Everything is measured on trained networks but the lines marked *derived* and *guess*. A reviewer attacked the first version and trained 54
networks of his own; 61 more were trained after it. What changed is listed under *Corrected*. Predictions were committed before the runs they speak of; failed ones are marked.

## Results

`won`: 5% of the units' strength at epoch 300. Trials are frequencies; the unit of evidence is the network. *Foretold* is the fit on 182 untouched networks
(8554 frequencies, 1022 won) put on the changed starts: `Φ(-1.59 + 21.0 · advantage + 1.76 · luck + 1.75 · drive/size)`,
`advantage` = ln of a wave's amplitude in the rows over the network's mean, `luck` = ln of the units' own part of `Σ A B C`.

### What decides: the table, or what the units read of it?

Four frequencies drawn from 1..47 in each of 16 networks: 1101..1108 (`gain-1.20` from the first runs, the other arms the reviewer's) and 1109..1116 (new, all arms
foretold before they were trained). `read` leaves the rows alone and scales what `Up` and `Down` read of the four waves; `table-only` raises the rows and
divides the readings, so that `u`, `v`, `w` start as untouched. Up to 64 trials an arm.

| start of the four waves | in the rows | u, v, w | `A B C` | won, 1101..1108 (foretold) | won, 1109..1116 (foretold) | together |
|---|---|---|---|---|---|---|
| untouched | 1 | 1 | 1 | 5 | 2 | 7 = 0.11 |
| read-1.20 | 1 | 1.17 to 1.18 | 1.61 | 8 (9.9) | 10 (8.4) | 18 = 0.28 |
| read-1.50 | 1 | 1.39 to 1.45 | 2.81 | 20 (17.8) | 19 (16.4) | 39 = 0.61 |
| table-only | 1.18 | 0.99 to 1.00 | 0.99 | 22 (25.6) | 24 (24.5) | 46 = 0.72 |
| gain-1.20 | 1.18 | 1.18 | 1.64 | 30 (29.5) | 26 (28.8) | 56 = 0.88 |

If the size of the trilinear term decided, `table-only` would stay at 7 and `read-1.20` reach `gain-1.20`; if the units did not count, `read-1.50` would stay at 7.
Neither holds. `table-only` won more of the four than `read-1.20` in 15 of 16 networks and as many in the last (at least 7 of the new 8 foretold).

The same factor on a wave, in the rows or in all three readings, moves the score by

| | in the rows | in what the units read | ratio | rows with the readings held |
|---|---|---|---|---|
| 182 untouched networks | 21.0 [19.9, 22.2] per ln | 5.3 [4.0, 6.6] | 4.0 [3.2, 5.1] | 15.7 [14.1, 17.2] |
| 24 planted seeds, 86 networks (gains 0.90 to 1.20, the two `read` arms, `table-only`) | 17.5 [12.9, 24.6] | 5.4 [3.7, 7.9] | 3.3 [2.9, 3.7] | 12.1 [9.1, 17.0] |

The interval draws seeds again. So the odds of untouched networks are causes, on both axes. The first version compared a percent of the table with a percent of the *product* `A B C` and said 12; a wave
read 1% more strongly by all three raises the product by 3%. Naturally the units' luck varies little in its effect (spread 0.09, 0.16 of the score, against
0.92 for the table's), so in an untouched network the table's amplitude is what tells.

### Dose

| rows' amplitude | networks | foretold | won | in one network, of 4 | others won (foretold) |
|---|---|---|---|---|---|
| × 0.90 | 6 | 0.1 | 1/24 = 0.04 | 0 to 1 | 34 of 258 (38.0) |
| noise of 0.058 of the rows' norm, as much as × 1.20 changes | 6 | 3.3 | 4/24 = 0.17 | 0 to 2 | 29 of 258 (31.3) |
| × 1.10 | 16 (8 the reviewer's) | 35.6 | 30/64 = 0.47 | 0 to 4 | 57 of 688 (64.7) |
| × 1.20 | 16 | 58.4 | 56/64 = 0.88 | 2 to 4 | 15 of 688 (48.9) |

**Competition.** At × 1.20 the other waves win 15 times where 48.9 are foretold; it is no artefact of the mark, a share: their drives sum to 6.1 a network
against 24.9 untouched. `read-1.50` does it as well, with the others' part of the rows unchanged: 41 of 688, foretold 67.0, untouched 88. At × 1.10 it is not shown.

### The showpiece: seven waves, doubled

3, 5, 9, 14, 15, 26, 35, or sets drawn for each network:

| set, gain | networks | already marked `won` at epoch 0 | strongest seven by size / by drive at 0 | by drive at 100 and 300 | strangers that won | exactly the seven won (foretold) |
|---|---|---|---|---|---|---|
| chosen, 2 | 8 | 56 of 56 | 8 / 0 networks | 8 | 0 | 3 (7): **failed** |
| drawn, 2 | 12 (4 the reviewer's) | 83 of 84 | 12 / 0 | 12 | 0 | 6 of 12 (7 of 8): **failed** |
| chosen, 1.5 | 6 | 41 of 42 | 6 / 0 | 6 | 0 | 0 (3): **failed** |
| noise of the same size, 0.29 | 4 | 1 of 28 | 0 / 0 | 0 | 16 | 0 |

This is a head start kept and amplified, not a choice out of nothing: the doubled waves hold 58% of all `A B C` and 40% of the table's
power (an even share is 15%) before the first update. What training adds is the order of the phases (by drive the seven lead in no network at epoch 0, in all 26 at 100) and
the end of the rest: the others' drives sum to 0.01 a network at gain 2, against 25 untouched. The chance level of the first version, 1 in 74 million,
was that of a blind guess and is withdrawn. What fails in "exactly the seven" is a planted wave under the mark, never a stranger.
Two networks that missed one member, 1021 and 1023, have exactly the seven at epochs 600 and 1000; at 1500 both also have frequency 10 (**failed**: exactly seven was foretold).
The odds of untouched networks overshoot here: 42.0 foretold and 34 won at gain 1.5, 140 and 129 at gain 2.

**They generalize sooner.** At epoch 100 the 20 networks with seven doubled waves answer 4033 to 4515 of the 4656 held-out cells, the six at gain 1.5 1683 to
3726, and 200 untouched ones 78 to 148 (median 103); those reach 4000 at a median epoch of 257, 162 of them by 300. Not foretold.

### What the task needs

*Derived:* on even frequencies `x` and `-x = 5^48 x` have the same waves, on multiples of 3 `x` and `5^32 x`, so such a set alone cannot answer. The other waves are weak at the start, not absent.

| planted at gain 2 | networks | with a winner of the missing kind at 300 | held out right at 300 |
|---|---|---|---|
| seven even | 13 (8 the reviewer's, sets drawn) | 11 | 1671 to 4560 |
| seven multiples of 3 | 7 (4 the reviewer's, sets drawn) | 7 | 1366 to 2648 |
| the 26 fair sets above | 26 | 0 | 4505 to 4655 |

The two exceptions, 1159 and 1162, were trained on: both have an odd winner at epoch 450 (7 and 11; foretold by 600) and answer 4655 and 4652 at 900.
So "always at epoch 300", as the first version had it, is wrong; "sooner or later" holds in 20 of 20.
Which stranger comes is again mostly the start's choice: 18 of 23 at epoch 300 had won in the same network untouched, where 3.1 are expected by chance (7 of 9 noticed
in the first networks, 11 of 14 in the reviewer's, who tested it).

### Removal and flip, against noise of the same size

| start | change / rows' norm | networks | the wave itself won | others that won before → after | other winners kept |
|---|---|---|---|---|---|
| a winner cut out of the rows | 0.15 | 6 | 0 | 31 → 32 | 0.76 |
| noise | 0.15 | 6, the same | 6 | 31 → 27 (foretold 29 to 35: **failed**) | 0.70 |
| a winner times -1 | 0.30 | 12 | 5 (foretold 1 to 3 of the last 7, 4 came: **failed**) | 60 → 62 | 0.76 |
| noise | 0.29 | 12, the same (5 the reviewer's) | 10 | 60 → 54 | 0.61 |

- A wave cut from the table stays out. That its place is refilled is **not shown**: 32 others after the cut, 31 untouched, 27 under noise, in six networks. The newcomers are
  runners-up in the untouched network (median rank 5 of about 41), but so are they under mere noise (3 at 0.15, 7 at 0.29).
- The sign counts, and probably by itself: flipped, a winner is left with what its amplitude foretells (5 of 12, foretold 3.8), under noise of the same size it stays (10 of 12). By the drive the flipped
  wave ends weaker than under noise in 10 of 12 (sign test 0.04, a comparison made after the marks were read). Why the sign matters is open: `drive/size` at the start, which it turns round, moves the score by 0.16.

### Swap: 4 pairs of networks

| start of A with | A's winners kept (range) | B's winners got (range) |
|---|---|---|
| rows of B | 0.08 | 0.43 (0.29 to 0.57) |
| units of B | 0.35 (0.29 to 0.50) | 0.18 |
| data of B | 0.35 (0.17 to 0.57) | 0.07 |
| only B's power profile, a change of 0.06 of the rows' norm | 0.31 | 0.25 (0.14 to 0.38) |
| noise of 0.058 (6 networks, no B) | 0.91 | - |

By chance 0.12 to 0.20. B's rows bring B's winners more than its units or data do; nothing carries them alone. With 4 pairs only this order is supported, not the shares.
The last two rows are the best control here: two changes of the table of the same size, and only the one that rewrites the amplitudes redraws the winners. Two forecasts
failed: that `data` keeps 0.65 of A's winners, and the derived `units` 0.8 to 0.9.

*Guess, without a test of its own:* 45% of the variance of the fit's score is the table's amplitude (0.85 of 1.90), and the rest hangs on finer details of the units, the data and a wave's
sign. It is no pure redraw: noise of 0.29 keeps 0.61 of the other winners, and the units' readings shift the odds by degrees.

## Corrected after the review

1. *"The size of the units' term hardly counts, 12 times less"* → 3 to 4 times less like for like, and it does count: 39 of 64 at × 1.5. This was a correlation; now both sides were moved.
2. *"1 in 74 million"* → withdrawn, see the showpiece.
3. *"Always gets a stranger"* → 18 of 20 by epoch 300, 20 of 20 by 450.
4. *"Runners-up take its place"* → the place is not shown to be refilled.
5. *"53% at 10% more"* → 47% over 16 networks, *"94% at 20%"* → 88%.
6. The interval of the planted slope drew the arms of one network as if they were networks. Drawn by seed, that of the first 22 is [11.5, 43.6], not [11.7, 34.2].
7. The gain in held-out answers is told at epoch 100, where it is about 4300 cells, not at 300, where it is 100 to 200.

One objection holds only in part: that the loss after a flip "belongs to that wave" rested on 5 networks (1 against 5); seven more gave 4 against 5. It leans that way, 5 against 10 of 12.

## Limits

- One shape (W128, H128, one block), one recipe, one table. `won` at epoch 300; latecomers join later (untouched networks: 5 to 8 winners at epoch 250, 8 to 10 at the end).
- 16 networks for the main arms, 4 to 12 for the others. Four planted waves share a network, so trials within one are not independent.
- `read` scales the span of the four waves in `Up` (with the turned rows) and in `Down` and keeps their power; measured at epoch 0 it leaves the rows, and the others' `u`, `v`, `w` within 0.2%.
- Near the mark a win can hang on rounding: `read` written anew gives on 1101 the reviewer's winners in two arms, and in the third one more, 48 (**failed**: the same in all three).
- The fit that foretells was made on 182 untouched networks, the untouched twins of the planted ones among them (16 for the main arms).
- Why the table's amplitude counts more than the readings of it is not explained here. A guess: the updates rewrite `Up` and `Down` along
  the waves of the table, so a unit forgets its start and the table does not.
- GPU time: 14 minutes for the first 99 networks (two above the 12 asked for), 5.5 for the 61 after the review.

## Commands

    waves/planting/plans.sh WAVES.csv                                       the plans (WAVES.csv: `waves` on seeds 1001..1012, epoch 300)
    waves/planting/queue.sh BINARY OUTDIR GPU_SLOT                          the first runs, OUTDIR/piece-1.csv to piece-7.csv
    waves/planting/queue-review.sh BINARY OUTDIR GPU_SLOT                   the runs after the review, OUTDIR/review-1.csv to review-4.csv
    BINARY waves 128 1 128 natural.csv .../e00000.bin .../e00100.bin .../e00300.bin ... --bound 6      the untouched networks
    BINARY planting-odds natural.csv 300 natural                            the odds of untouched networks and the ratio
    BINARY planting-odds piece-2.csv,review-1.csv,reviewer-a.csv,reviewer-b.csv,reviewer-d.csv 300 planted gain-0.90 gain-1.10 gain-1.20 read-1.20 read-1.50 table-only      the same for planted ones
    BINARY planting-causes natural.csv CURVES.csv[,...] FILE.csv[,...]      every arm against the same networks untouched: start, head start, wins, foretold, held out
    BINARY planting-sets FILE.csv 300 natural.csv -1.542 20.53              network by network; foretold from the rows alone

Outputs: `runs/race/planting/` (ignored by git). `reviewer-a.csv` to `reviewer-f.csv` are the reviewer's, with their plans (`.plan`); `planting` reads those plans.
CURVES.csv are the shared `curves.csv` of `runs/race/seeds` and `seeds-down`. A network trained here untouched repeats the shared run in every printed digit (8 seeds).

---

# The predictions as they were written

## The question

Does the random start decide which frequencies a network ends with, and which part of the start? If so, a start changed on
purpose must give the waves we choose. Everything here trains networks; nothing is read off untouched ones but the first fit.

`won` means: 5% of the units' strength at epoch 300 (`main` of `waves`). Frequency 48 is left out of the odds: it is a
single sign, not a wave with a phase, and wins in 22 of 40 networks where another wins in 5.

## Before any planted run: the natural lottery

40 untouched networks of `runs/race/seeds` (1001..1040), 1880 frequencies `1..47`, 223 of which won (11.9%).
`advantage = ln(amplitude of k in the rows at the start / the network's root-mean-square amplitude)`; its spread is 0.045.

    P(won) = Φ(-1.57 + 21.4 · advantage)        slope 21.4 [19.3, 24.0], networks drawn again

| advantage | networks' frequencies | won | the fit |
|---|---|---|---|
| -0.077 | 133 | 0 | 0.001 |
| -0.044 | 326 | 0.006 | 0.006 |
| -0.014 | 491 | 0.039 | 0.030 |
| +0.014 | 463 | 0.114 | 0.102 |
| +0.043 | 295 | 0.207 | 0.261 |
| +0.074 | 135 | 0.570 | 0.505 |
| +0.118 | 13 | 0.846 | 0.829 |

This is a correlation. The predictions take it for a cause.

## Predictions, written before the first planted network was trained

A gain `g` on a frequency of a random start adds `ln g`, and its own luck stays, so
`P = Φ((-1.57 + 21.4 ln g) / √(1 + (21.4 · 0.045)²))`.

1. **Dose.** Four frequencies drawn from 1..47 in each of 12 networks (1101..1112, not among the 40), 48 trials a dose:

   | gain | 0.90 | 1.05 | 1.10 | 1.15 | 1.20 | 1.30 |
   |---|---|---|---|---|---|---|
   | wins foretold | 0.00 | 0.35 | 0.63 | 0.84 | 0.95 | 1.00 |

   Without a gain 0.12. The probit slope fitted to the planted frequencies alone is within 25% of 21.4. The sham (noise with
   the norm of the change of gain 1.20, on all frequencies) leaves the four at 0.12 ± 0.10 and keeps at least 60% of the
   untouched network's winners.
2. **Removal.** A winner taken out of the rows wins in at most 1 of 12 networks; blinding `Up` and `Down` to it as well
   changes nothing, since units read nothing of a wave that is not in the rows. Of the other winners at least 70% stay.
   The newcomers are the runners-up: their median rank by the drive at epoch 100 in the untouched network, among those that lost
   there, is at most 8 of about 41 (by chance 21). Taking out a loser leaves at least 70% of the winners.
3. **Flip.** A winner's part of the rows times -1 has the same power and turns the sign of its drive (all three of `u`, `v`, `w`
   change sign). At the start the drive hardly tells winners (its mean over the size is +0.015 for winners, -0.002 for
   losers, spread 0.09). So a flipped winner still wins in at least 60% of the networks.
4. **Swap.** 8 pairs A, B; the share of A's winners and of B's among the winners of the mixed network (by chance 0.13):
   rows of B: B's 0.45, A's 0.15; units of B: A's 0.45; data of B: A's 0.65; only the power profile of B's rows: B's 0.35 and
   A's 0.25. The table's amplitudes are half of the lottery: (21.4 · 0.045)² = 0.93 against 1.
5. **The showpiece.** 3, 5, 9, 14, 15, 26, 35, chosen before any run, rows' power kept. Networks (of 8) that end at epoch 300
   with exactly these: gain 1.25: 0; 1.5: 4; 2: 7; 3: 8. Sets drawn anew for each network at gain 2: 7 of 8. Chance: a given
   set of 7 is one of 74 million.
   In four networks followed to epoch 1500 the seven stay in all four, and latecomers join in two.
6. **What the task needs.** Seven even frequencies cannot tell `q` from `-q`, seven multiples of 3 cannot tell `q` from
   `5^32 q`. Planted at gain 2 they win, and in 8 of 8 networks another one, odd (or no multiple of 3), wins beside them.

Plans: `planting/*.plan`, written by `planting/plans.sh`. Commands:

    planting 128 1 128 OUT.csv PLAN 300 0,100,300 4 0.001:0.01:1e-8 --bound 6
    planting-odds WAVES.csv 300 natural        planting-odds OUT.csv 300 planted ARM...

## Swap, derived (written after the plans were queued, before any planted network was read)

On 122 untouched networks the fit is Φ(-1.54 + 20.5 · advantage). So everything but the table's amplitudes is a luck of
spread 1/20.5 = 4.9% of an amplitude, and the amplitudes themselves spread by 4.5%. The summed `A B C` of a frequency is
cubic in the table's amplitude and linear in the root sums over the units of `Up`'s readings of `u` and `v` and `Down`'s of
`w`, each with 256 independent Gaussians, a spread of 1/√512 = 4.4%: together √3 · 4.4% = 7.7%, as units differ 9.1% (the coefficient of variation
of a product of three Rayleigh variables, √((4/π)³ - 1) = 1.03, over √128). Divided by the cube, 3.0% of the table's amplitude. What is
left for the data, √(4.9² - 3.0²) = 3.9%. So the shares of the lottery are 46% table, 21% units, 33% data. Two networks that
share parts of total weight ρ then share the winners `P(Z₂ > t | Z₁ > t)` of a Gaussian pair of correlation ρ, t = 1.18:

| start | ρ with A | A's winners | ρ with B | B's winners |
|---|---|---|---|---|
| rows of B | 0.54 | 0.37 | 0.46 | 0.32 |
| units of B | 0.79 | 0.57 | 0.21 | 0.20 |
| data of B | 0.67 | 0.47 | 0.33 | 0.26 |
| profile of B | 0.54 | 0.37 | 0.46 | 0.32 |

If the amplitudes are all that matters in the rows, `rows` and `profile` come out alike.

## Cut for time, before any result

The GPU is shared, so only the first networks of each arm are trained (`planting/queue.sh`): 8 for the doses 1.05 to 1.20 and the sham,
6 for 0.90, none for 1.30; 8 for `cut` and `flip`, 4 for the two others; 6 pairs a swap; 8 for the chosen seven at gain 2 and
for the sets drawn, 6 at gain 1.5, 4 at 1.25 and at 3, 6 for each set that cannot divide; 3 long runs.

Check: 8 untouched networks trained here have, at epoch 300, the drives of the shared runs in every printed digit (384 rows).

## The units' luck in the untouched networks (written before the fit)

If the start decides through the trilinear size `Σ A B C`, a factor on it counts the same wherever it comes from. Then the
probit slope on the units' part, `ln size - 3 · advantage` against its network's mean, is a third of the table's: 20.5 / 3 = 6.8.
The phases' part, drive over size, has a small slope: a spread of it (0.09) moves the score by at most 0.2.

**That prediction failed.** 182 untouched networks, 8554 frequencies, 1022 won, all three causes in one fit:

| at the start | slope (halves of the networks) | spread | moves the score by |
|---|---|---|---|
| ln of the amplitude in the rows | 21.0 (20.8, 21.3) | 0.044 | 0.92 |
| ln of the units' own part of the size | 1.8 (1.4, 2.1), foretold 6.8 | 0.090 | 0.16 |
| drive / size | 1.8 (1.9, 1.6) | 0.090 | 0.16 |

(Corrected above: like for like the ratio is 4, since a wave read more strongly by `u`, `v` and `w` raises the size three times.) So the size of the trilinear term
at the start is not what decides; the table is. The derivation of the swap above took 21% of the lottery for the units and is
wrong with it. Read again, still before any planted network: the table 0.85 / 1.90 = 45%, the units' size and phases 3%, 52% unknown to this
fit. If the unknown half is the data, a network with B's units keeps 0.8 to 0.9 of A's winners and one with B's data 0.35; if it is
finer detail of the units, the other way round.

## After the first piece (22 planted networks), before the others

The GPU is slower than foretold (8 s a network), so the rest is cut again: sham 6; `cut` 6, `flip` 5, `cut-loser` 2, no
`cut-blind`, no gain 1.05 or 1.15; 4 pairs a swap; even 5, threes 3; no gain 1.25 or 3; long runs of 1021 and 1023.
Those two miss one of the chosen seven at epoch 300 (26 and 14, below the 5% mark). Foretold: by epoch 1500 both hold exactly the chosen seven,
since the missing one is already far above every frequency that was not chosen.

## After the review, before its runs were repeated and extended

The reviewer moved the units by themselves (`read:FACTOR:K`: `Up` and `Down` read a wave more strongly, the rows stay) on 1101..1108: 8 of 32
won with the reading × 1.20, 20 with × 1.50, 22 with the rows × 1.20 and the reading / 1.2 (`table-only`), 30 with the rows × 1.20, 5 untouched.
Now 1109..1116, networks nobody has planted (`queue-review.sh`, `planting-causes`). Foretold from the start alone by the
fit on untouched networks, Φ(-1.59 + 21.0 · advantage + 1.76 · units' luck + 1.75 · drive/size); the wins below are of 32, the command prints the exact ones:

| arm | this fit | if the trilinear size decided | if the units did not count |
|---|---|---|---|
| read-1.20 | 9 to 10 | 30 | as untouched, 5 |
| read-1.50 | 18 to 19 | 32 | 5 |
| table-only | 24 to 25 | 5 | 30 |
| gain-1.20 | 29 to 30 | 30 | 30 |

- Each arm ends within 5 wins of this fit; if one errs by more it is `table-only`, downwards, since four strong waves compete.
  In at least 7 of 8 networks `table-only` wins at least as many of the four as `read-1.20`.
- Noise of the cut's size (0.15) on 1001..1006: the wave that was cut stays a winner in at least 5 of 6; the other winners number
  29 to 35 (untouched 31, after the cut 32); newcomers have a median rank of at most 8. So the newcomers after the cut are no refilling.
- Noise of the size of the chosen seven (0.292) on 1021..1024: the seven win 0 to 5 of 28 (untouched 2), and are the strongest seven in no network.
- Flip against noise of its size on 1006..1012: the flipped winner stays in 1 to 3 of 7, what its amplitude alone foretells; under the noise in at least 5 of 7.
- 1159 and 1162, planted with even frequencies and without an odd winner at epoch 300, both have one at epoch 600.
- `read` written anew here gives on 1101 the reviewer's winners in all three arms.

**Outcome.** Wins of 32: read-1.20 10 (8.4 by the exact starts), read-1.50 19 (16.4), table-only 24 (24.5), gain-1.20 26 (28.8): all within 5; `table-only` at least level with
`read-1.20` in 8 of 8. Noise 0.15: the wave stays in 6 of 6, newcomers' median rank 3, but 27 other winners, below the 29 to 35 foretold (**failed**). Noise 0.292: the seven win 5 of 28 and
lead nowhere. Flip 4 of 7 (**failed**, 1 to 3 foretold), noise 5 of 7. 1159 and 1162 had their odd winner by 450. The reviewer's winners on 1101 came again in two arms of three (**failed**).
