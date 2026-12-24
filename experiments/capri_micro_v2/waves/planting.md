# Planting: can we choose the waves?

**Answer.** Yes. Double seven frequencies of our choice in the random number table, keep its total power, and in all 16 networks these
seven are the seven strongest at epoch 300, each at least 167 times stronger than any other (with a gain of 1.5 in all 6 networks, at
least 5 times). The amplitude of a wave in the table at the start decides, steeply: 10% more wins in 53% of the cases, 20% more in 94%,
10% less in 4%, untouched in 16%. The odds read off untouched networks foretold these numbers, so in them too the natural spread of 4.4%
works as a cause. It is not the whole lottery: at equal amplitudes the rest seems to be drawn anew by any change of the units, the data or the sign of a wave. And the task has a veto:
a planted set that cannot divide always gets a stranger, mostly one the untouched network would have grown.

Everything is measured on trained networks but the lines marked *derived* and *guess*. The predictions below were committed before
the runs they speak of; failed ones are marked.

## Results

`won`: 5% of the units' strength at epoch 300. Trials are frequencies; the unit of evidence is the network.

### Dose: four frequencies drawn from 1..47 in each network

| rows' amplitude | networks | foretold | won | in one network, of 4 | others won (foretold from their amplitudes) |
|---|---|---|---|---|---|
| × 0.90 | 6 | 0.00 | 1/24 = 0.04 | 0 to 1 | 34 of 258 (38.5) |
| sham of the size of × 1.20 | 6 | 0.12 ± 0.10 | 4/24 = 0.17 | 0 to 2 | 29 of 258 (31.6) |
| × 1.10 | 8 | 0.63 | 17/32 = 0.53 | 0 to 4 | 26 of 344 (33.1) |
| × 1.20 | 8 | 0.95 | 30/32 = 0.94 | 3 to 4 | 6 of 344 (25.3) |

The same frequencies in the same networks, untouched: 0.16. The probit slope of the planted trials is 16.2 [11.7, 34.2], of the untouched
networks 20.5 [19.4, 21.8]: within the 25% foretold, but the interval is wide. The sham keeps 91% of the untouched winners (foretold: at least 60%).
Four waves raised by 20% push the others out four times more than their amplitudes alone foretell (6 against 25.3): the waves
compete, they do not only race side by side.

### The showpiece: 3, 5, 9, 14, 15, 26, 35, and sets drawn for each network

| set, gain | networks | change / rows' norm | the seven are the strongest seven | strangers that won | exactly the seven won (foretold) |
|---|---|---|---|---|---|
| chosen, 2 | 8 | 0.30 | 8 | 0 | 3 (7): **failed** |
| drawn, 2 | 8 | 0.30 | 8 | 0 | 5 (7): **failed** |
| chosen, 1.5 | 6 | 0.16 | 6 | 0 | 0 (3): **failed** |

What fails is not a stranger but a planted wave still below the 5% mark: every winner in all 22 networks is a planted one, 5 to 7 of
the seven (an untouched network has 4 to 11 winners at this epoch, median 6, and 0 to 3 of these seven, over 182 networks). That the seven are the strongest seven was read after the marks had failed; it has
no threshold, and by chance it is one in 74 million a network. Two networks that missed one member, 1021 and 1023, were trained on: at epochs 600 and 1000
both have exactly the seven; at 1500 both also have frequency 10 (**failed**: exactly seven at 1500 was foretold). In both, 10 was the
strongest loser at epoch 100 of the untouched network; that it is the same number in both may be chance or a need of the set, not tested.

All 22 answer more held-out cells at epoch 300 than the same network untouched (median +124 to +212 of 4656); with the sham 1 of 6
does, with gain 1.20 on four waves 2 of 8. Not foretold.

### What the task needs

| planted at gain 2 | networks | strangers of the missing kind | held out right at 300 |
|---|---|---|---|
| 2, 10, 14, 22, 26, 34, 38 | 5 | in 5 (7; 25; 19; 41; 7) | 2007 to 3101 |
| 3, 9, 15, 21, 27, 33, 39 | 3 | in 3 (17; 25 and 46; 31) | 1366 to 2648 |
| the 22 fair sets above | 22 | no stranger in any | 4505 to 4655 |

*Derived:* on even frequencies `x` and `-x = 5^48 x` have the same waves, on multiples of 3 `x` and `5^32 x`, so the set alone cannot answer. As foretold,
8 of 8 (against 0 of 22: 1.7e-7, Fisher). Which stranger comes is again the start's choice: 7 of the 9 had won in the same network untouched, where
1.4 are expected by chance. Read afterwards, not foretold.

### Removal, flip, swap

| start | networks | the wave itself won | the other winners kept |
|---|---|---|---|
| a winner cut out of the rows | 6 | 0 (foretold at most 1 of 12) | 0.76 (at least 0.70) |
| a loser cut out | 2 | 0 | 0.62 (at least 0.70): **failed**, two networks |
| a winner times -1 | 5 | 1 (at least 60%): **failed** | 0.71 |

The 10 newcomers after a cut have median rank 5 among the 41 or so losers of the untouched network by drive at epoch 100
(foretold at most 8, chance 21). The arm that also blinds `Up` and `Down` was not run; units read nothing of a wave that is not in the rows.

| start of A with | networks | A's winners kept (range) | B's winners got (range) | foretold A, B: first | then derived |
|---|---|---|---|---|---|
| rows of B | 4 | 0.08 | 0.43 (0.29 to 0.57) | 0.15, 0.45 | 0.37, 0.32 |
| units of B | 4 | 0.35 (0.29 to 0.50) | 0.18 | 0.45, - | 0.57, 0.20; then 0.8 to 0.9: **failed** |
| data of B | 4 | 0.35 (0.17 to 0.57) | 0.07 | 0.65, -: **failed** | 0.47, 0.26; then 0.35 |
| only B's power profile | 4 | 0.31 | 0.25 (0.14 to 0.38) | 0.25, 0.35 | 0.37, 0.32 |

By chance 0.12 to 0.20. The rows carry the winners more than anything else, but no part carries them alone.

*Guess, made after these results:* the amplitudes in the table are 45% of the lottery (0.85 of 1.90 in the fit below) and all the rest is one draw that hangs on
every detail at once, so changing the units, the data or the sign of a wave draws it anew, while a change of 6% of the table (the sham) does not.
Then any such swap leaves P(Z₂ > 1.18 | Z₁ > 1.18) at correlation 0.45, that is 0.32. Seen: 9/26, 9/26, 12/28, 7/28 for the four swaps, 37/108 = 0.34 together,
and 1/5 for the flip. The parts do not add up as separate shares of luck, which is what the derivation below assumed.

## Limits

- Few networks an arm (2 to 8). The swaps have 4 pairs; only the pooled number means much. The arms were cut for the GPU's time, before their
  results except where said: after the first piece the sham, the doses, removal, swaps and the unfair sets were cut further, blind to their own results.
- One shape (W128, H128, one block), one recipe, one table. `won` at epoch 300; latecomers join later (untouched networks: 5 to 8 winners at epoch 250, 8 to 10 at the end).
- Four planted waves share a network, so trials within one are not independent; the interval of the slope draws networks again.
- A gain of 2 is far outside the natural spread. Gains of 1.1 and 1.2 are 2 and 4 of its deviations.
- Why the table's amplitude counts twelve times more than the units' is not explained here. A guess: the updates rewrite `Up` and `Down` along
  the waves of the table, so a unit forgets its start and the table does not.
- GPU time 14 minutes for 99 networks (10 of them checks), two above the 12 asked for, with other programs on the GPU.

## Commands

    waves/planting/plans.sh WAVES.csv                                       the plans (WAVES.csv: `waves` on seeds 1001..1012, epoch 300)
    waves/planting/queue.sh BINARY OUTDIR GPU_SLOT                          the runs, OUTDIR/piece-1.csv to piece-7.csv
    BINARY waves 128 1 128 natural.csv .../e00000.bin .../e00100.bin .../e00300.bin ... --bound 6      the untouched networks
    BINARY planting-odds natural.csv 300 natural                            the odds
    BINARY planting-odds piece-2.csv 300 planted                            the slope of the planted trials
    BINARY planting-sets piece-N.csv 300 natural.csv -1.542 20.53           every table above, network by network

Outputs: `runs/race/planting/` (ignored by git). A network trained here untouched repeats the shared run in every printed digit (8 seeds).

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
