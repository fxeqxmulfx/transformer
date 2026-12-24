# The timeline of the race

When do the winning frequencies grow, by what law, and what happens to the others? Track `timeline` of
S16 (`task.md`). Code: `src/race_timeline.rs`.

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
