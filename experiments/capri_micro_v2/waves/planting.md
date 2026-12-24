# Planting: can we choose the waves?

## Question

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

A percent more of a wave in the table counts twelve times as much as a percent more in the units. So the size of the trilinear term
at the start is not what decides; the table is. The derivation of the swap above took 21% of the lottery for the units and is
wrong with it. Read again, still before any planted network: the table 0.85 / 1.90 = 45%, the units' size and phases 3%, 52% unknown to this
fit. If the unknown half is the data, a network with B's units keeps 0.8 to 0.9 of A's winners and one with B's data 0.35; if it is
finer detail of the units, the other way round.

## After the first piece (22 planted networks), before the others

The GPU is slower than foretold (8 s a network), so the rest is cut again: sham 6; `cut` 6, `flip` 5, `cut-loser` 2, no
`cut-blind`, no gain 1.05 or 1.15; 4 pairs a swap; even 5, threes 3; no gain 1.25 or 3; long runs of 1021 and 1023.
Those two miss one of the chosen seven at epoch 300 (26 and 14, below the 5% mark). Foretold: by epoch 1500 both hold exactly the chosen seven,
since the missing one is already far above every frequency that was not chosen.
