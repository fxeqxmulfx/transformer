# The timeline of the race

When do the winning frequencies grow, by what law, and what happens to the others? Track `timeline` of
S16 (`task.md`). Code: `src/race_timeline.rs`.

## TL;DR

A wave of the number table pays a tax and earns interest. The logits hold the vote `⟨r_a, r_q⟩` for the wrong answer `q = a`; every wave of the table feeds it
in proportion to its power, so training takes power from every wave alike (derived −251 per unit of share, measured −253). A wave earns only by the clock, in
proportion to `D/S`, its drive over its share, which rises as its phases line up and its amplitude grows. Until about epoch 45 all waves shrink; then those above the
break-even point grow and the others are taxed away into a constant that votes for nobody. The constant takes `1 − g²` of the table, `g` the gain of the block:
derived 0.75, 0.50, 0.25 and measured 0.74, 0.50, 0.26. Growth is exponential, then straight; it is not faster than exponential. Winners part from losers
at epochs 45 to 100, in 116 of 120 networks before a tenth of the held-out cells is right; they arrive one by one between epochs 70 and 300. Losers shrink because of the tax, not because the
winners push them out: without the vote for `a` the winners grow as strongly, the losers stay, and half of the held-out cells
are right about 380 epochs later (three networks).

## What is read

At a checkpoint, for each frequency `k = 1..48` of the discrete logarithm:

- `raw`: the amplitude of `k` in the table `E` before its rows are normalized (root mean square over the
  96 units and the channels), `share`: its share of the power of the normalized rows;
- `u`, `v`, `w`: the root of the summed squares over the units of the amplitudes of what a unit reads of
  `a` and of `b` and of what it writes; divided by the amplitude of `k` in the normalized rows they are the
  *gains* of `Up` (for `a`, for `b`) and of `Down`: all three gains are 1 on average at the start;
- `size = Σ ABC/8`, `drive = Σ ABC cos(φ_u − φ_v − φ_w)/8`, *alignment* `= drive/size`;
- `pull`: how much the training loss still asks for `k`:
  the mean over the training cells with `a ≠ 0` of `Σ_q (label_q − p_q) cos(2πk(log a − log b − log q)/96)`,
  `p` the network's probabilities. It is minus the derivative of the loss by the clock's amplitude at `k`.

*Winners* of a network: the main frequencies (5% of the units' strength) of its last checkpoint, epoch 300.
This is read from the end, so every statement "winners were larger at epoch t" is compared with the same
statistic with the winners' names dealt at random inside the network.

## Derived before the runs

On one unit the clock's amplitude at `k` gets `ABC cos(Δ)/8`, `Δ = φ_u − φ_v − φ_w`. With the pull `F_k`
the force on `A` is `F BC cos Δ/8`, and so on in turn, and on `Δ` it is
`−F ABC sin Δ/8 (1/A² + 1/B² + 1/C²)`. Adam divides the gradient of a weight by its own recent size, and
one weight of `Up` serves all frequencies, so the division is common to them: it changes the clock on the
wall, not the comparison between frequencies. So at one moment, across the frequencies of one network:

1. if `A = B = C` and the table stood still, `dD/dt ∝ D^{4/3}`; if the three table factors and the three
   gains grow alike, `D` is a product of six factors and `dD/dt ∝ D^{5/3}`. Exponential growth is the
   exponent 1, Adam's equal steps the exponent 0.
2. For small waves `Δ` turns at a rate `3F A cos…/8` per unit amplitude, the same order as `d log A/dt`:
   phases line up not later than the amplitudes grow.
3. The pull is `1 − ⟨cos kθ⟩_p` averaged over the cells. While the network answers nothing it is 1 for all
   frequencies; when the training cells are answered it is 0 for all. A loser is therefore not refused by
   the loss: it is late.

## Predictions, written before any wave was looked at

Medians over networks unless said otherwise.

1. **Law.** Within a network, over the winners in the epochs in which they grow, the slope `p` of
   `log(ΔD/Δt)` on `log D` is between 1.2 and 1.7: faster than exponential, in at least 90% of the networks
   above 1.
2. **Separation.** The chance that a winner's table share is larger than a loser's: 0.60 at epoch 0 (chance
   0.50), 0.9 at epoch 45, 1 at epoch 100 (every winner above every loser in half of the networks).
3. **Losers.** They do shrink, and not only through the normalization: from epoch 12 to epoch 300 the power
   share of the median loser falls at least 5-fold; the growth of the rows' norm makes between 25% and 60%
   of the fall of its logarithm, a real fall of the wave in `E` the rest.
4. **Arrivals.** A winner arrives when its share is halfway (in the logarithm) between epoch 0 and epoch 300.
   The winners of one network arrive within a factor of 3 in epochs of each other, as a crowd: the largest gap
   between arrivals in a row is no larger than for as many arrivals dealt from the pool of all networks.
5. **Order.** For a winner: alignment past 0.5 first (epoch 12 to 20), then the gains of `Up` and `Down` at
   half of their rise, the table's share last.
6. **Training.** The loss is under `ln 97 = 4.57` by epoch 12. Half of the training cells are answered at
   epoch 45, half of the held-out cells at epoch 120. In at least 90% of the networks the winners are set
   (nine tenths of the winner–loser pairs in their final order) before 10% of the held-out cells are answered.
7. **Late winners.** At epoch 100 the strongest `n` shares of a network, `n` its number of winners, hold all
   but at most one of them.
8. **Pull.** Until epoch 30 the median pull on the winners is within 10% of the median pull on the losers;
   at epoch 300 both are below 0.1.

## Predictions of the second round, written after the first tables of 94 shared networks

The first tables (below, *Results*) broke predictions 1, 2 (its pace), 3 (its split) and 5. They suggest another
law. The path past the block gives the candidate `q = a` the vote `⟨r_a, r_a⟩ = 128` on every cell, wrong unless
`b = 1`. Wave `k` of the table takes part in this vote with `128 S_k cos k(log a − log q)`, `S_k` its share. So
each wave pays a *tax*, proportional to its power, whatever its phases do; and it earns by the clock, `3 (g/s) F_k D_k`,
which grows faster than its power. Let `P_k` be minus the derivative of the training loss by the logarithm of
the amplitude of wave `k` in the normalized table, all three roles together. The *fitness* `P_k/S_k` then
decides: under gradient descent `d ln S_k/dt` is proportional to `P_k/S_k − Σ_j P_j`. The part of `P_k` that comes
past the block is the tax, the rest is what the block earns.

9. **Tax.** Up to epoch 100 the part past the block is negative for at least 95% of the frequencies, and
   `tax/S_k` is the same for all: its standard deviation over the frequencies of a network is under 25% of its mean.
10. **Threshold.** The fitness of the median loser is below the mean `Σ_j P_j` at every epoch from 12 on. That
    of the median winner goes above it between epochs 45 and 100. At epoch 70 the chance that a winner's fitness is
    above a loser's is over 0.9.
11. **It is the force that moves them.** Between epochs 45 → 70, 70 → 100, 100 → 150 the rank correlation, over
    the 48 frequencies of a network, of the fitness at the start with the change of `ln S_k` is at least 0.7.
12. **Without the tax.** A network trained with the path past the block taken out of the logits (`z = ⟨g·RMSNorm(Down f), r_q⟩`)
    has no reason to put half of its table into a constant: at epoch 300 the constant holds under 10%, and the median loser
    keeps at least half of its table amplitude, where it now keeps 0.40.

13. **How much of the table the constant takes.** Derived after the first tables, in which the loss crossed
    `ln 97` at the median epoch 30.0 with the constant at a median share of 0.498; so the value 1/2 is no test, the other gains are.
    A constant part `c` of the rows' power votes for no candidate, so the vote for `q = a` is `128 (1 − c)`. The block writes a vector
    of length `g √128`, and over the rows' other part, of length `√(128 (1 − c))`, it can take away at most
    `128 g √(1 − c)`. It cancels the vote only if `√(1 − c) ≤ g`, that is `c ≥ 1 − g²`: 1/2 at `g = 1/√2`. So with the
    gain `g` set by hand, the constant's share at the epoch at which the loss crosses `ln 97` is 0.75 ± 0.05 at
    `g = 1/2`, 0.25 ± 0.08 at `g = √3/2`, and under 0.15 at `g = 1`.

## Method

    capri-micro-v2 timeline read 128 1 128 runs/race/timeline/forces FOLDER... --bound 6      # 120 shared networks, 15 checkpoints each
    capri-micro-v2 timeline watch 128 1 128 runs/race/timeline/fine 3001,...,3012 40 300 0.001:0.01:1e-8 --bound 6
    capri-micro-v2 timeline report runs/race/timeline/forces      # and .../fine: all tables below
    capri-micro-v2 timeline switches 128 1 128 runs/race/timeline/processor-gain-0.5 1001,...,1006 300 0.001:0.01:1e-8 1 0.5 --bound 6      # PAST GAIN; without the vote: 0 0.70710678

`fine` are 12 networks of their own, read after every update for 40 epochs and after every epoch to 300. The first
tables came from 94 of the shared networks; the tables here are from 120 (seeds 1001 on and 1200 down, those that were
ready), which contain them. Every cell is a median over networks with the 5th and 95th percentile. The names
of the winners are read at epoch 300; `dealt` gives them to as many frequencies at random.

## Results

### The time table (120 networks; epochs of ten updates)

| epoch | training loss | training right % | held-out right % | constant's share % | winner's / loser's share % | alignment, winner / loser | drive, winner / loser | pull, winner / loser | winner above loser by share | dealt |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 125 | 2.1 | 2.0 | 1.1 | 2.27 / 2.05 | 0.02 / 0.00 | 0.001 / 0.000 | 1.00 / 1.00 | 0.77 [0.64, 0.94] | 0.48 [0.30, 0.70] |
| 12 | 34.5 | 2.2 | 2.1 | 10.2 | 2.20 / 1.84 | 0.22 / 0.13 | 0.033 / 0.016 | 1.00 / 1.00 | 0.82 [0.70, 0.96] | 0.49 |
| 30 | 4.52 | 8.2 | 1.9 | 49.8 [48.9, 50.6] | 1.29 / 1.01 | 0.40 / 0.26 | 0.025 / 0.011 | 0.96 / 0.97 | 0.85 [0.72, 0.98] | 0.51 |
| 45 | 3.66 | 13.7 | 2.0 | 52.9 | 1.24 / 0.95 | 0.53 / 0.35 | 0.035 / 0.015 | 0.94 / 0.95 | 0.86 [0.75, 0.98] | 0.48 |
| 70 | 3.01 | 24.1 | 2.0 | 55.0 | 1.27 / 0.88 | 0.68 / 0.48 | 0.066 / 0.022 | 0.88 / 0.90 | 0.94 [0.79, 1.00] | 0.51 |
| 100 | 2.02 | 45.9 | 2.2 | 57.1 | 1.41 / 0.78 | 0.84 / 0.59 | 0.16 / 0.026 | 0.73 / 0.77 | 0.98 [0.84, 1.00] | 0.49 |
| 150 | 0.10 | 99.9 | 9.8 [5.0, 19.6] | 59.8 | 2.11 / 0.52 | 0.95 / 0.65 | 0.88 / 0.018 | 0.076 / 0.098 | 1.00 [0.97, 1.00] | 0.52 |
| 200 | 0.0015 | 100 | 47.9 [27.7, 68.6] | 60.4 | 2.78 / 0.39 | 0.96 / 0.63 | 1.95 / 0.010 | 0.001 / 0.002 | 1.00 [0.98, 1.00] | 0.53 |
| 300 | 3e-5 | 100 | 94.4 [79.1, 99.2] | 60.3 | 3.90 / 0.27 | 0.97 / 0.55 | 4.28 / 0.004 | 2e-5 / 3e-5 | 1.00 | 0.49 |

Four periods.

1. **0 to 30: the vote for `a` is put out.** Every wave of the table loses, winners and losers alike; what grows is
   the constant. No held-out cell is learnt and few training cells.
2. **30 to 100: the choice.** The loss goes from `ln 97` to 2 by learning single training cells; the held-out half stays at
   chance. Phases line up, the winners' waves stop shrinking at about epoch 45 and part from the others.
3. **100 to 150: the training half is answered**, loss 2 → 0.1, the winners' drive grows 5-fold.
4. **150 on: growth without demand.** The pull is down to 1e-3 and then 1e-5 of what it was, and the winners' drive still
   grows 5-fold, the losers' waves still fall by half. Adam divides by the size of the gradient, so the steps stay. The held-out half is
   answered here, 100 epochs after the choice.

At epoch 300 the race is decided but not finished: 6 [5, 8] frequencies hold 5% of the units' strength, and in the ten long
runs of `runs/bounded` 8 to 10 do at the end; there the constant holds 0.63 of the table, the winners 0.26 to 0.32.

### Prediction by prediction

1. **Law: failed.** The exponent `p` of `ΔD/Δt ∝ D^p` over the winners of one network is 0.93 [0.76, 1.18] (`fine`, above 1 in
   4 of 12), of the size 1.09 [0.83, 1.44]: exponential, not faster. In time: a winner's drive doubles in 25, 21, 18, 23 epochs
   from 1/64 of its largest value to 1/4, then slower, 33 and more: exponential and then nearly a straight line. (The shared
   checkpoints lie too far apart for this and give 0.68 [0.16, 1.18].) The *table* is where the rich get richer: the growth rate of
   a share rises with its logarithm in 12 of 12 and in 98% of the 120 networks, by 0.008 to 0.011 per epoch and unit of `ln S`.
2. **Separation: the pace failed, earlier and slower.** By share 0.77 at epoch 0 (I said 0.60), 0.86 at 45 (0.90), 0.98 at 100 (1.00);
   every winner above every loser at epoch 100 in 18% of the networks (half), at 200 in 72%. The drive says little at the start,
   0.57 [0.33, 0.76]: the head start is in the table's amplitude, not in the phases.
3. **Losers: they shrink, and the normalization has little part in it: failed as split.** From epoch 12 to 300 the median loser's share falls 6.7-fold
   [5.6, 8.1] (at least 5: held). Its own amplitude in the table before the norm falls to 0.42 and the rows' norm grows
   by 6% only, which makes 7% [5, 8] of the fall of the logarithm, not 25% to 60%. So the
   winners do not squeeze the losers out by the norm; the losers are taken down. The power they lose (0.60 of the table's
   first power) goes to the constant (0.59), the winners get 0.14.
4. **Arrivals: held.** By the share halfway: last over first 2.1 [1.6, 3.2]; dealt from the pool of all networks 2.0 [1.3, 3.3]; the largest gap
   as dealt too (0.34 and 0.34 in the logarithm). By the drive passing 0.5 in `fine`: the first at epoch 68 to 115, then one by one to 164 to 294, no steps. Arrivals
   look like independent draws; no order was found by the start (rank correlation of the time with the smallness of the first share −0.04 [−0.6, 0.7]).
5. **Order: failed.** `Up` for the numerator is at half its rise at epoch 5.5, before any phase: that rise is the first period's work and is the
   same for losers. Alignment passes 0.5 at epoch 42 (I said 12 to 20) and 0.8 at 94; `Down` is halfway at 82, `Up` for the
   divisor at 169, the table's share last, at 190 (that part held).
6. **Training: the order held, the times failed.** The loss passes `ln 97` at epoch 30 (I said 12), half of the training cells are right at 104 (45), half
   of the held-out at 205 (120). Nine tenths of the pairs are in their final order before 10% of the held-out cells are right in 116 of 120 networks, and 12 of 12.
7. **Late winners: held.** Of the 6 winners, 1 [0, 2] is not among the 6 largest shares at epoch 100; 3 at epoch 12.
8. **Pull: held.** The pull is the same for winners and losers within 3% until epoch 70 (0.88 and 0.90), a little *smaller* for winners later. The loss
   never prefers a winner: it asks for all frequencies alike and the winners are those that answer.

### The tax and the interest (second round)

9. **Tax: held to epoch 30, then loosens.** The part of the force past the block is negative for every frequency of every network
   at every checkpoint. `tax/S_k` is the same for all: its deviation is 1.2% of its mean to epoch 8, 2.4% at 20; then 20% at 30, 48% at 45,
   41% at 70, 31% at 100 (I said under 25% up to 100).
10. **Threshold: held.** In units of the loss, whole fitness of the median winner / the median loser / the mean of the table:
    epoch 12: −4.45 / −4.56 / −4.09; 45: −0.51 / −0.85 / −0.44; 70: −0.10 / −0.91 / −0.40; 100: +0.72 / −1.81 / −0.52; 150: +5.7 / −9.9 / −1.2.
    The winner crosses between 45 and 70, the loser never. At 70 a winner's fitness is above a loser's with chance 0.93 [0.80, 1.00].
    Above the mean are 80% of the winners and 10% of the losers at epoch 70, 86% and 7% at 100.
11. **The force moves them: held after 70, just missed before.** Rank correlation of fitness with the next change of `ln S`: 0.63 [0.39, 0.77] for 45 → 70, 0.72 for 70 → 100,
    0.74 for 100 → 150; at the start it is 0.87 to 0.94 (epochs 0 to 12).

**The size of the tax is derived, not fitted.** While all of the probability lies on `q = a`, the force past the block on wave `k` is
`−2 · 128 · S_k · (share of the cells whose answer is not a)`. The vote `⟨r_a, r_q⟩` is quadratic in the wave, hence the 2. That is
`P_k/S_k = −256 · 0.98 = −251` for every `k`. Measured at epoch 0, mean over the frequencies and 120 networks: −253; at epoch 12 −236,
at 20 −185, at 30 −18, at 45 −6. The tax is highest exactly when the waves pay nothing back. By epoch 30 half of the table has
moved into the constant, which votes for nobody and pays no tax (its own fitness stays within 0.3 of the loss of zero at every epoch), and the block
has cancelled the rest of the vote.

**One line for all frequencies.** Over the 47 frequencies of a network (48 left out: its drive counts four times over) and an interval between two checkpoints,

    d ln(power of the wave in the table)/dt = interest · D/S − tax

`D/S`, drive over share, is by the derivation the part of the block's fitness that the clock earns. Fitted in each of 120 networks after the
first tables had been seen (so this is a description of these networks, not a prediction):

| epochs | interest per epoch | tax per epoch | explained | D/S, winner / loser | winners with interest above tax | losers |
|---|---|---|---|---|---|---|
| 8 → 12 | 0.0014 [−0.0002, 0.0031] | 0.013 [0.011, 0.016] | 0.05 | 1.1 / 0.6 | 0 | 0 |
| 12 → 20 | 0.0010 [0.0001, 0.0020] | 0.029 [0.026, 0.032] | 0.07 | 1.5 / 0.9 | 0 | 0 |
| 20 → 30 | 0.0012 [0.0003, 0.0020] | 0.033 [0.030, 0.036] | 0.14 | 1.8 / 1.0 | 0 | 0 |
| 30 → 45 | 0.0014 [0.0010, 0.0019] | 0.006 [0.005, 0.007] | 0.39 | 2.0 / 1.1 | 0 [0, 0.14] | 0 |
| 45 → 70 | 0.0018 [0.0013, 0.0023] | 0.005 [0.004, 0.006] | 0.62 | 2.9 / 1.5 | 0.67 [0.17, 1] | 0.07 [0.02, 0.14] |
| 70 → 100 | 0.0020 [0.0016, 0.0024] | 0.008 [0.006, 0.010] | 0.82 [0.66, 0.90] | 5.4 / 2.4 | 0.83 [0.50, 1] | 0.09 [0.02, 0.17] |
| 100 → 150 | 0.0012 [0.0004, 0.0019] | 0.010 [0.006, 0.013] | 0.77 [0.41, 0.88] | 11 / 3.4 | 0.71 [0.25, 1] | 0.02 [0, 0.12] |
| 200 → 300 | 0.00007 | 0.003 | 0.50 | 70 / 2.6 | 0.67 | 0 |

The interest stays between 0.0010 and 0.0020 while the loss falls from 48 to 2; the tax falls 6-fold when the vote for `a` is out. The break-even `D/S = tax/interest` then
drops to about 3, and only the frequencies above it grow. It rises again to 4 and 9 as the winners set the pace, which leaves the late ones behind.

## The third round: the path past the block taken away

At epoch 300 the networks without `⟨x₀, r_q⟩` answered 9.5% of the held-out half, those with it 91% (below). Written before the longer runs:

14. **A delay, not a wall.** Seeds 1001, 1002 and 1003 without the path past the block, to epoch 1500: they pass half of the
    held-out half, but not before epoch 500 (with the path: about 205), and the losers' share of the table at that moment is under 0.5 (0.66 at epoch 300).

15. **More tax, earlier answers.** Written after the run at gain 1/2 (held-out right at epoch 300: 99.9%, against 91% at `1/√2`) and before the runs at `√3/2`
    and 1 were looked at: held-out at epoch 300 falls with the gain, to between 40% and 85% at `√3/2` and lower still, under 60%, at 1; the losers'
    amplitude left in the table rises with it, 0.21 at 1/2, 0.40 at `1/√2`, above 0.45 at `√3/2`, above 0.55 at 1.

### Results of the switches (predictions 12 to 15)

12. **Without the tax: held, with a surprise.** Nine networks (seeds 1001 to 1009, the same starts, halves and batches), trained on the processor by `timeline switches`,
    whose plain runs match the shared ones to six digits at epoch 30.

    | at epoch 300 | with `⟨x₀, r_q⟩` | without |
    |---|---|---|
    | the constant's share % | 60.0 [59.4, 61.3] | 2.9 [2.7, 3.1] |
    | the median loser's own amplitude in the table over its first | 0.40 [0.37, 0.43] | 0.90 [0.85, 0.91] |
    | winners | 6 [5, 7] | 5 [4, 8] |
    | drive of the median winner | 4.25 | 4.36 |
    | tax per epoch, highest over the intervals | 0.033 (120 networks) | 0.005 |
    | interest per epoch, 30 to 50 | 0.0014 | 0.0011 to 0.0016 |
    | training cells right % | 100 | 100 |
    | held-out cells right % | 91 [83, 98.5] | 9.5 [7.4, 21] |

    So waves are found without the vote for `a`, at the same interest and to the same strength; what the vote does is to collect the tax, and the
    tax clears the table of the losers. Without it they stay (66% of the table), the network answers its training cells all the same,
    and the held-out half waits. I had not foreseen that. From the same start the two trainings choose partly the same
    frequencies: 26 winners in common over the nine networks, 6.8 expected by chance, more than chance in each of the nine.
13. **How much the constant takes: held at all three gains.** Six networks each (seeds 1001 to 1006), the constant's share at the epoch at which the loss first passes `ln 97`;
    and what else the gain does, at epoch 300:

    | gain `g` | derived `1 − g²` | measured | epoch | losers' amplitude left | winners | held-out right % at 150 / 200 / 300 | winners in common with `g = 1/√2` (chance) |
    |---|---|---|---|---|---|---|---|
    | 1/2 | 0.75 | 0.74 [0.73, 0.74] | 31.1 | 0.21 [0.19, 0.23] | 8.5 [6.5, 9.8] | 48 / 98 / 99.9 [99.7, 100] | 33 (6.8) |
    | 1/√2, the model | 0.50 | 0.50 [0.49, 0.50] | 29.9 | 0.40 [0.37, 0.41] | 6.5 [6, 7] | 7 / 35 / 90 [83, 98] | |
    | √3/2 | 0.25 | 0.26 [0.25, 0.27] | 28.8 | 0.64 [0.58, 0.65] | 5.5 [4, 6.8] | 3 / 9 / 31 [25, 51] | 29 (4.4) |
    | 1 | 0 | 0.10 [0.08, 0.11] | 29.5 | 0.79 [0.75, 0.81] | 5.5 [4.3, 7.5] | 3 / 5 / 17 [12, 19] | 27 (4.6) |
    | no `⟨x₀, r_q⟩` (nine networks) | no vote, no need | 0.03 | 10.3 | 0.90 | 5 [4, 8] | 2 / 4 / 9.5 [7, 21] | 26 of nine (6.8) |

    The training half is answered between epochs 150 and 200 in every row.
15. **More tax, earlier answers: the order held, one number failed.** Held-out right at epoch 300: 99.9, 90, 31, 17, 9.5% as the tax falls. At `√3/2` it is 31%, not 40% to 85%.
    The losers' amplitudes held.
14. **A delay, not a wall: half held.** Without `⟨x₀, r_q⟩` seeds 1001, 1002, 1003 pass half of the held-out half at epochs 590, 630, 550; with it at 213, 234, 191. The
    losers' share was then 0.51, 0.59, 0.58, not under 0.5. And at epoch 1500 they stand at 80%, 89%, 84%, nearly still: the training loss is exactly 0 in FP32 from
    about epoch 800, nothing is left to clear the remaining losers (45% to 54% of the table). So the tax has to be collected while there is a loss.

## The fourth round: after the review

A reviewer took the winners' waves away and saw losers win in their place (six networks, seeds 1121 to 1126). That contradicts "the winners do not push the losers out".
The predictions below were written before any run of this round was looked at, but after the reviewer's numbers were known. They use other networks, seeds 1001 to 1012, and add
the controls that were missing.

16. **How firm is a choice.** The same twelve seeds on the processor with every initial weight changed by one part in a thousand: at least 90% of the winners stay. The rounding of the processor
    against that of the graphics card: at least 95%. So the losses of names without the vote (30 of 56) are real changes.
17. **Winners taken away at epoch 45** (held at zero in the table from then on): 5 to 7 losers of the plain run win in the median network and at least 90% of the held-out cells are right at epoch 300.
    *Control*, as many of the strongest losers taken away instead: at least 85% of the winners stay, at most one new one in the median network, and the other losers fall as in the plain run,
    within 10%. *Half of the winners* taken away: about as many new ones as were taken, within one.
18. **Tax and winners apart.** Without the vote `⟨x₀, r_q⟩` *and* with the winners of that training taken away at 45, as many losers win as with the vote, and the others keep at least 0.85 of their amplitude.
    So with the vote on or off the number of places is the same, and only with the vote do those without a place leave the table.
19. **Which vote.** Without `⟨r_a, r_q⟩` alone the constant holds under 5%; without `⟨J r_b, r_q⟩` alone 55% to 65%.
20. **The gain without the vote.** At `g = 1/2` and no vote, held-out right at epoch 300 is between 20% and 70% (99.9% with the vote).
21. **At once.** On the shared networks, the forces on the losers with the winners' waves silenced in the normalized rows, nothing put in their place and nothing trained. At epoch 100 the training loss goes above 3 and
    the median loser's force, less the mean over the table, comes at least halfway to zero; silencing as many of the strongest losers changes it by less than 10%. At epoch 45 neither
    changes it by more than 10%. The mean over the table is negative up to epoch 150 in at least 95% of the networks: then the normalization hands power back to every wave, and the winners
    cannot take the losers down through it, only through the loss.

Written after the tables of `timeline contest` on the 12 networks of `fine` and before 24 fresh ones (seeds 3013 to 3036, read after every epoch) were trained:

22. **The law along a winner's own time.** On `fine`, from 1/64 to 1/8 of its top, the exponent `p` is 1.18 [1.07, 1.29] (over 1 in 12 of 12), as the reviewer found. But a steady background in the drive
    gives this for an exponential too. The growth rate of `D'` itself, which no steady background changes, is 1.17 [0.81, 1.35] times as large in the later half of the rise as in the earlier (over 1 in 8 of 12).
    On the fresh networks: `p` between 1.13 and 1.23 and over 1 in at least 22 of 24; the ratio between 1.05 and 1.25, over 1 in 14 to 20 of 24. From 1/8 to 3/4: `p` under 0.4 and the ratio under 1 in at least 22.
23. **Steps.** On `fine` the largest gap between arrivals is 0.51 of their range, dealt sets give 0.43 [0.37, 0.50]: on the edge, and with 12 networks two crowds in half of the networks would be seen with
    chance 0.55 only. On the fresh networks the gap lies inside the dealt band.

Written before any run with waves taken away was looked at:

24. **Who moves up.** The losers that win when the winners are taken away are those next in line at epoch 45: the chance that a new winner's share is then above that of a loser that stays one is
    between 0.80 and 0.92, as for the winners of the plain runs (0.86).



## What this says about the question


- *Why few waves.* **Measured, and tested by switches:** the block would keep all waves; the vote for `a` removes those that do not pay. The less it takes, the more of the table the losers keep
  (amplitude left 0.21, 0.40, 0.64, 0.79, 0.90) and the later the held-out half is answered.
- *Why these waves.* The loss asks for all frequencies alike (pull 0.88 and 0.90 at epoch 70). What differs is the start: the amplitude in the table (0.77 of the winner–loser pairs already in order, chance 0.5)
  more than the drive (0.57). The choice survives a change of the gain or of the vote (27 to 33 common winners of six networks, 4 to 7 by chance), so it
  is mostly made by what these runs share: the start, the training half and the order of the batches.
- *A guess, not tested here:* the head start in `S` counts early because the turning of the phases, and so the interest, grows with the size `Σ ABC/8` of a wave, before its drive says anything.

## Limits

- One width, rate, decay and activation. The winners are read at epoch 300, where 6 frequencies pass 5%; the long runs end with 8 to 10, so the last winners come after these tables.
- The law `interest · D/S − tax` was fitted after its first form had been seen on 94 of the same networks. It explains 62% to 82% of the differences between frequencies at epochs 45 to 150,
  5% to 14% before epoch 30, when nearly all of the change is common to all waves.
- The break-even point was not derived from the optimizer: the forces are those of gradient descent, and that Adam keeps their order was measured (rank correlation 0.6 to 0.94), not proved.
- `1 − g²` bounds what the block can cancel if its whole write points against the rows' common part of the vote. That the constant stops at the bound is measured. At `g = 1` the bound is 0 and 0.10 was found.
- The switches were run on 9, 6 and 3 networks, on the seeds of the shared runs.
- The processor trainer agrees with the shared runs on the seeds and epochs compared (three seeds, to epoch 30, six digits); after that it was not compared step by step.
