# The equations of the race

Question: which closed equations do the 48 frequencies of the number table obey in training, how fast does a
small one grow, how do they act on one another, and where do they end?

## Derivation (by hand, before any fit)

Rows of the units over `t = log x`: `r_t = c + Re Σ_k e_k ω^{kt}`, `e_k` a complex vector of 128 channels.
Unit `i` has `û_ik = U_i·e_k`, `v̂_ik = U_i·J e_k`, `ŵ_ik = D_i·e_k`. With `f(h) = h/2 + h²/4` the part of the
logits that depends on `log a − log b − log q` alone is `(g/s) Σ_k S_k cos k(α − β − γ)`, with the drive

    S_k = (1/8) Re Σ_i û_ik conj(v̂_ik ŵ_ik).                                                       (1)

The shifts of the table make the pull of the loss on it diagonal, `Σ_k q_k ∇S_k`, with
`q_k = (g/s) ⟨1 − cos k(γ − γ*)⟩` over the network's own answers `γ`. So

    û_ik' = q_k |e_k|²/2 · v̂ŵ/8,  v̂_ik' = q_k |e_k|²/2 · û ŵ*/8,  ŵ_ik' = q_k |e_k|²/2 · û v̂*/8     (2)
    (|e_k|²)' = 6 q_k S_k, then all rows are scaled back to `Σ_k |e_k|²/2 + |c|² = 128`.              (3)

AdamW divides each weight's pull by the root mean square of its minibatch gradient, `√(pull² + noise²)`: rate
`η = 0.001` for each weight at most, `10` updates an epoch.
Consequences:

- **a. Drift.** With random phases `S_k' ∝ |e_k|²(...) > 0` for every `k`: all frequencies first gain at one
  pace, whatever `S_k` is. The start enters by `S_k(0)` (deviation 0.0084 from `1/8 √(64 · (4/97)³)`) and by
  the row powers (relative deviation `√(2/256)` = 9%, cubed in the pace).
- **b. The race proper.** Aligned phases, units shared by many frequencies, noise in the root: `S` is of
  degree 6 in the weights (3 in the rows), so `S' = |∇S|² ∝ S^{10/6}`: `S'/S ∝ S^{2/3}`, faster than
  exponential; `S^{4/3}` if the rows' power stays.
- **c. The freeze.** Once a unit is given to one frequency its own pull fills the root, and each weight moves
  at `η` whatever the frequency's size: `A' = const`, `S ∝ A³`, so `S'/S = 3η/A ∝ S^{-1/3}`: the small ones
  now catch up. The ones that hold units by then stay; the ones without units stay out.

## Predictions, written before any seed but 1001 was read (seed 1001: only the table of the sums)

The slope `b` of `ln S_k(e₂)` on `ln S_k(e₁)` over the frequencies of one network: `b > 1` the race widens,
`b < 1` it closes. To avoid regression dilution the slope is also taken with `ln S_k(e₀)` of the checkpoint
before as the instrument.

1. Drift: the sum of the drives grows in every network from epoch 0 to 8, and at least 40 of 48 frequencies
   have `S_k > 0` at epoch 45 (median).
2. Widening: over 70→100 and 100→150 the instrumented slope is above 1 in at least 80% of the networks, median
   1.2 to 2.
3. Freeze: over 200→300, among the frequencies with at least 5% of the summed drive at epoch 200, the slope is
   below 1 in at least 80% of the networks, median 0.5 to 0.9.
4. A unit's speed does not depend on its strength once it is given: over 200→300 the slope of the log of the
   displacement of `Up_i` on the log of the unit's strength is within ±0.15 of 0 (gradient flow: 2/3 or more).
5. The pull is diagonal: the true gradient of the training loss, along `∇S_k`, is `q_k|∇S_k|²` with one `q`
   for all frequencies to within 30% at epochs 45 to 100.
6. The equations (1)–(3) with AdamW's root, run from the weights of epoch 70 without batches, table halves or
   fitted constants, foretell at epoch 300: rank correlation with the real `S_k` at least 0.8 (median), at
   least 70% of the winners (the real winners: the `n` strongest drives, `n` their number with 5% of the
   units' strength; chance `n/48`, about 15%), and better than the order of `S_k` at epoch 70 itself.
7. From the first weights alone, `S_k(0)` and the row powers foretell little: at most 35% of the winners at 300
   (chance 15%), since by epoch 45 the noise of the batches has moved each weight by more than its first size.

## After the first reading (seeds 1001–1015 for the pull, 120 seeds for the sizes), before the closed run

Prediction 5 failed, and usefully so: along `∇S_k` the training loss pulls with 0.02 to 0.1 of `|∇S_k|²`, not
with `q ≈ 0.8`. The clock's pull is met by the path past the block (`⟨r_a, r_a⟩ = 128` answers `a`, so every wave
of the rows is a cost) and by the block's norm. What is left has a threshold: at epoch 100 it is negative for
drives below 0.03 and positive above. So (1)–(3) lack a cost per unit of `S`:

    S_k' = β(t) q_k |∇S_k|² − Λ(t) S_k,    |∇S_k|² = m(P_k) + κ S_k^{5/3}.                             (4)

The closed run (`equations run`) puts this back in the network's own variables. It moves the weights of a
checkpoint by the clock's pull alone, `Σ_k q_k ∇S_k`, and keeps the budget of the rows. It takes from seeds
1001–1050 only means over networks and frequencies, functions of time: the mean pull `q`, the share of it that
survives in `f` (`χ`, foretold by Gaussian sums as `2 E f''(h)`), the inverse root of AdamW by layer, the size of
the raw rows and the share of their constant. How the pull is shared among the frequencies is not measured but
computed from the run's own drives by the softmax, `q_k ∝ 1 − ⟨cos kγ⟩`. Nothing is tuned to the outcome.

8. From epoch 70 of seeds 1051 and up: median rank correlation with the real drives at 300 at least 0.75 and
   at least 60% of the winners (chance about 15%); from epoch 100, 0.85 and 75%.
9. The median over the networks of the summed drive of the run is within a factor 1.5 of the real one at 150
   and at 300.
10. The run beats the order at its start (drives of epoch 70, of 100) by at least 0.02 in rank correlation. This is
   the one that I doubt.
11. With the budget of the rows alone switched off (every row free to grow) the losers no longer shrink.
12. Of the clock's exponents: over the frequencies with `S_k > 0.1` at epoch 100, `ln|∇S_k|²` has a slope of
   1.4 to 1.7 on `ln S_k`.

## Written before the twins (same first weights, another half and batches; `runs/race/prediction/twin`) were read

Found on the way, with 119 networks: the *power of the rows at epoch 0* foretells the winners at 300 (hits 43%,
chance 12%), the drive at epoch 0 hardly (20%). It is what (a) says: the pace of the drift goes as the cube
of the row power.

13. So the twins, which share only the first weights, agree on 45% to 65% of their winners at 300 (chance 12–15%), not
   much more than the row power at epoch 0 alone foretells: at least two thirds of what the start decides is in
   the 48 row powers.
14. The closed run from the weights of epoch 0 hits at least as many winners as the row powers at epoch 0.

## Written before the scalar law was run

The closed run of the whole network keeps the size of the drives from epoch 0 to 100 and from 70 to 100, then
diverges: from 100 on the real pull is the small difference of the clock's and the cost. So the late race is tried
in its scalar form, one number for each frequency,

    S_k' = β q̄_k S_k^{5/3} − Λ S_k,   q̄_k = (1 − ⟨cos kγ⟩) / mean, the softmax of the network's own drives,    (5)

with two numbers `β, Λ` for each interval between checkpoints, fitted to seeds 1001–1050, tested on the others.

15. From epoch 70: the median summed drive within a factor 1.3 of the real one at every checkpoint to 300; rank
   correlation and hits within 0.03 of those of the order at epoch 70 (the law keeps the order but for `q̄`).
16. With the exponent 1 in place of 5/3 (each frequency at one exponential pace, no threshold) the error of `ln S`
   at 300 is at least 20% larger; with `q̄ = 1` the strongest are too strong: the summed drive is too large by a
   factor of 1.5 or more.

## After the review, written before the runs and readings below

A reviewer rebuilt the readings and the trainer and changed starts by hand (starts 1161–1184). Its main objections: the twins do
not show that the row powers hold nearly all that the start decides (a twin is itself one noisy outcome); a drive's growth does not follow its size alone;
a straight line in `ln S` does as well as the scalar law; the first pace has a table part that goes as the square. I repeat its
interventions with this track's code on starts that neither of us has used for this, 1121–1140, with the frequency 48 left out of
every number (it wins in half of all networks, whatever the start), and add one that it did not make.

Arms, all with half and batches `s + 4000`, 300 epochs: `untouched`; `equal` (the 47 row powers made equal in the table);
`shuffled` (the 47 powers shuffled among the frequencies); `copies` (equal powers, and the 47 *copies*
`C_k = Re Σ_i û_ik conj ŵ_ik` shuffled by the least change of `Down`). Why the copies: with random phases the even part of `f`
pushes each drive by `|∇S_k|²`, but the odd part `f ≈ h/2` adds `(g/4s) C_k` to the logit of `a`, which is the wrong answer that every
cell starts with (`⟨r_a, r_a⟩ = 128`), so the first gradient moves the wave `k` by `−C_k` times itself (derived in `prediction.md` of the track
"prediction", where `−C_k` is the third column of its score). These equations left it out. It is a candidate for the part of the start that is not in the powers.

17. `untouched` agrees with the original at rank 0.65 ± 0.07, `equal` at 0.35 (0.25 to 0.45); `shuffled` follows its new powers at
   0.5 and the old ones at 0 ± 0.07. The row powers hold 0.35 to 0.5 of what the start decides (`r²/r₁₂`: `r` the correlation of the powers with one
   network, `r₁₂` that of two networks of one start).
18. In the `equal` networks the order at 300 correlates with `−C_k` at 0.15 to 0.35 and with the first pace `|∇S_k|²` at 0.15 to 0.35; the drive at 0
   below 0.15.
19. In `copies` the order follows the new copies at 0.15 or more and the old ones at 0 ± 0.07.
20. The exchange of the sizes of the drives in places 3 (A) and 14 (B) at epoch 100, starts 1121–1144: over 25 epochs A grows faster than B though smaller
   in at least 75%; after 100 epochs B is above A in at least 70%; the part of the gap that follows size is 1.5 to 2.5 times the first gap.
21. The weights know it: the true pull on the exchanged start, `Σ_layer root ⟨pull, ∇S⟩ / S` with no fit, puts A's growth above B's in at least 75%. And
   over 100→150 this pull explains more of the growth of `ln S` within a network than the size does. If not, the gradient of the moment is not the state either.

# Results

## In short

1. **The race starts as a race of the row powers.** While phases are random every drive is pushed up at the pace
   `∝ P_k³` (`P_k`: the share of frequency `k` in the power of the rows; one factor for each of `û`, `v̂`, `ŵ`).
   Derived, no constant: elasticity 3, memory of the first drive 1. Measured: 2.9 to 3.3, and 0.95 to 0.76. The Gaussian
   table gives the `P_k` a spread of 9%, and that spread alone picks 43% of the winners at 300 (chance 12%).
2. **Then a threshold.** The clock pulls `S_k` by `q_k|∇S_k|² ∝ S^{5/3}`; the path past the block and the block's
   norm take a part `Λ S_k` that does not depend on size. Above the threshold a drive grows faster than
   exponentially, below it dies. The rows' budget pays the winners from the losers.
3. **Then a freeze.** AdamW evens the speeds out: a unit that has its frequency moves as far as any other, whatever its
   strength. The small ones above the threshold catch up, and the loss dies.
4. The equations give the sizes, without a fit, up to the take-off (epoch 100). They do **not** give the sizes
   after it, and they do not name the winners better than the plain order of the row powers (from epoch 0) or
   of the drives (from epoch 70).

## 1. Drift (119 networks)

Within each network `S_k(e) / mean − 1` is regressed on `P_k(0) / mean − 1` and `S_k(0) / mean S(e)`. Medians, tenth and
ninetieth percentile.

| epoch | elasticity to `P(0)` (derived 3) | memory of `S(0)` (derived 1) |
|---|---|---|
| 3 | 2.91 [0.09, 6.68], pooled 2.94 | 0.96 [0.74, 1.12] |
| 5 | 3.12 [0.51, 5.80], pooled 3.06 | 0.89 [0.60, 1.12] |
| 8 | 3.36 [1.07, 5.32], pooled 3.31 | 0.77 [0.38, 1.03] |
| 20 | 3.94 [2.21, 4.92] | 0.33 [0.05, 0.56] |
| 45 | 4.33 [3.18, 5.51] | 0.20 [0.00, 0.42] |
| 100 | 8.06 [5.26, 13.64] | 1.1 [−1.3, 4.9] |

What foretells the drives at 300 (hits: share of the real winners among the `n` strongest; the real number with 5% of the units' strength, 4 to 9):

| read | networks | rank correlation | hits | chance |
|---|---|---|---|---|
| drive at 0 | 159 | 0.09 [−0.10, 0.27] | 0.20 [0.00, 0.43] | 0.12 |
| row power at 0 | 159 | 0.54 [0.36, 0.65] | 0.43 [0.20, 0.67] | 0.12 |
| twin: same weights, other half and batches | 10 | 0.65 [0.62, 0.75] | 0.43, mean 0.48 | 0.12 |
| twin: same weights and half, other batches | 10 | 0.93 [0.89, 0.95] | 0.83, mean 0.81 | 0.12 |
| row power at 0, on those 10 networks | 10 | 0.54 [0.34, 0.68] | 0.57, mean 0.51 | 0.12 |

(Brackets of the twins are the least and the greatest.) So the 48 row powers hold nearly all that the first weights decide;
the rest is the half of the table, and a little the batches. These equations know nothing of the half.

## 2. The threshold

Split of the true pull along `∇S_k` by path, per unit of drive, epoch 100, 15 networks × 47 frequencies in bins of `S`:

| mean `S` | clock (even part of `f`) | past: `a`, `b` | odd part | norm `s` | sum |
|---|---|---|---|---|---|
| 0.012 | 0.16 | −0.12, −0.03 | 0.12 | −0.17 | −0.05 |
| 0.041 | 0.22 | −0.13, −0.04 | 0.16 | −0.19 | 0.02 |
| 0.138 | 0.39 | −0.17, −0.01 | 0.15 | −0.23 | 0.12 |
| 0.777 | 0.60 | −0.16, −0.02 | 0.21 | −0.35 | 0.30 |

The clock's column grows with size, the others add up to −0.20 to −0.32 at every size. The slope of `ln|∇S|²` on
`ln S` for `S > 0.1`: 1.58 at 100, 1.55 at 150 (derived 5/3 when the rows grow along, 4/3 when they do not).
Growth of all frequencies by size (119 networks), and the size at which it changes sign (159 networks):

| epochs | lowest quarter | middle | 90–95% | 95–98% | top 2% | sign changes at `S` |
|---|---|---|---|---|---|---|
| 70→100 | ×1.16 | ×1.20–1.38 | ×2.22 | ×3.05 | ×4.73 | never |
| 100→150 | ×0.59 | ×0.68–0.98 | ×5.41 | ×7.66 | ×5.74 | 0.047 |
| 150→200 | ×0.53 | ×0.58–0.75 | ×2.17 | ×2.24 | ×1.35 | 0.073 |
| 200→300 | ×0.38 | ×0.42–0.58 | ×2.15 | ×1.48 | ×1.12 | 0.135 |

Losers go down with the rows: over 100→150 their row share falls ×0.66, and `0.66^{3/2} = 0.54` against the ×0.59 of
their drives; their `|û|²/P` stays (×0.96). The winners' rows gain ×1.8 of the same budget.

**Through the loss.** `q_k ∝ 1 − ⟨cos kγ⟩` over the softmax of the run's own drives, no constant, against the measured
`q_k`: correlation over the frequencies 0.95 [0.91, 0.98] at 100, 0.98 [0.96, 0.99] at 150, 0.97 [0.87, 1.00] at 200 (20
networks, least and greatest). But `q_k` differs between frequencies by 2% at 100, 9% at 150, 17% at 200: the
frequencies feel each other through the loss only after the winners are chosen.

## 3. The freeze

Slope of `ln S(e₂)` on `ln S(e₁)` in a network, with the checkpoint before as the instrument:

| epochs | all, 119 networks | above 1 | drives above 5% of the sum | above 1 |
|---|---|---|---|---|
| 70→100 | 1.27 [1.19, 1.37] | 100% | (28 networks: too few) | |
| 100→150 | 1.61 [1.50, 1.73] | 100% | 1.29 [0.23, 2.45] | 68% |
| 150→200 | 1.24 [1.19, 1.30] | 100% | 0.71 [0.26, 1.21] | 19% |
| 200→300 | 1.23 [1.17, 1.31] | 100% | 0.44 [0.13, 0.79] | 2% |

How far `Up_i` moves over 200→300 against the unit's strength (50 networks): slope −0.006 [−0.050, 0.049]. The clock's pull
on it, by which gradient flow would move it, has slope 1.44 [1.39, 1.52]. The mean speed is 1.4% of the rate by
then: the loss is gone.

## 4. The closed equations against the networks

Seeds 1051–1090, order parameters from 1001–1020, no cells. `sum`: summed drive over the real one.

| run | from → to | sum | rank (baseline) | hits (baseline) |
|---|---|---|---|---|
| clock and budget | 0 → 45 | 1.33 [1.19, 1.40] | 0.57 (row power, to 300: 0.53) | 0.33 |
| | 0 → 70 | 1.28 [1.06, 1.37] | 0.58 | 0.40 |
| | 0 → 100 | 1.39 [0.89, 2.36] | 0.53 | 0.40 (0.40) |
| | 0 → 150 | 346: diverges | | |
| with the cost `Λ` | 0 → 100 | 0.11: dies out | 0.57 | 0.43 (0.40) |
| | 0 → 300 | 0.002 | 0.49 | 0.43 (0.40) |
| | 70 → 100 | 0.91 [0.67, 4.6] | 0.97 (0.97) | 0.89 (0.86) |
| | 70 → 150 | 13 [0.1, 372]: diverges | 0.57 (0.90) | 0.50 (0.83) |
| without `Λ` | 70 → 100 | 4.4 [2.1, 9.0] | 0.95 (0.97) | 0.88 (0.86) |
| without the softmax | 70 → 100 | 1.5 [0.7, 2300] | 0.95 (0.97) | 0.83 (0.86) |

So the drift needs no cost and the take-off does. Taken as `Λ S` from epoch 0 the cost is wrong: over the random phases the sum of the
drives that it is divided by is near 0. After 100 the net pull is a tenth of the clock's (true pull over `q|∇S|²`:
0.09, 0.01 to 0.23), and the run does not hold the difference.

The scalar law (5), two numbers for each interval fitted on 1001–1050, tested on 109 others from epoch 70:

| to | error of `ln S`, 5/3 | exponent 1 | 5/3, `q̄ = 1` | sum over real, 5/3 | rank (order at 70) | hits (order at 70) |
|---|---|---|---|---|---|---|
| 100 | 0.24 | 0.36 | 0.27 | 0.89 | 0.97 (0.97) | 0.83 (0.83) |
| 150 | 0.79 | 1.13 | 0.97 | 0.68 | 0.91 (0.91) | 0.80 (0.80) |
| 300 | 1.62 | 2.12 | 1.99 | 0.31 | 0.85 (0.85) | 0.75 (0.80) |

The fit puts the threshold of 100→150 at 0.050; the crossing read above is 0.047. An exponent of 1 has no threshold and is worse
in every interval. Later than 150 the law runs behind: it has no freeze.

## Predictions

| | held | |
|---|---|---|
| 1 drift | yes | the sum grew in 119 of 119; 48 of 48 positive at 45 (46 to 48) |
| 2 widening | yes | above 1 in all 119; medians 1.27 and 1.61 |
| 3 freeze | partly | below 1 in 98%, but the median 0.44 is under my 0.5–0.9 |
| 4 speed | yes | −0.006 |
| 5 diagonal pull equals the true one | **no** | the true pull is about a tenth: the cost was missing |
| 6 closed run, 70 → 300 | **no** | diverges after 100 |
| 7 the start foretells at most 35% | **no** | row power alone 43%; I had overlooked my own cube |
| 8, 9 | **no** | right to 100 only |
| 10 beats the order at the start | **no** | equal to it at best |
| 11 without the budget | untested | the run diverges first |
| 12 exponent | yes | 1.58 |
| 13 twins | partly | 43% median, 48% mean; the row powers give 86% of the twins' excess over chance |
| 14 closed run from 0 ≥ row powers | partly | equal at 100 (0.40); with the cost 0.43 against 0.40 at 300, no real gain |
| 15 scalar law | partly | order yes, sum 0.68 at 150 and 0.31 at 300: no |
| 16 | partly | exponent 1: 31% worse; `q̄ = 1`: error 23% worse, but the sum too small, not too large |

## Changed after a result was seen

The first closed run left out the pull's own part of AdamW's root and the cost, both in the text above, and took the
mean of `1/√v̂`, which the row of 0 dominates (now the median over the rows of the units). It was 9 times too large at 100
from epoch 70. The orders come from seeds 1001–1020 and not to 1050, to save processor time. The table of growth by size
and the elasticities were read after the row powers had been seen to foretell the winners; the cube stood in the text before.

## Limits

One shape, one recipe, one group. "Winners" are read at epoch 300, when 95% of the held-out cells are right (85% to 99%), not at
the end of training. `Λ` is measured, not derived. What the trained half adds (twins: about half of the choice) is
outside these equations. That the row powers *cause* the choice is not shown here: it is the derived cube, its size and
the twins. The planting track changes them by hand.

## Commands

    BINARY waves 128 1 128 raw.csv CHECKPOINTS --bound 6           # then the seed in place of the run's name: real.csv
    BINARY equations pull 128 1 128 pull.csv CHECKPOINTS --bound 6           # the pull by path; seeds 1001–1015
    BINARY equations order 128 1 128 orders.csv CHECKPOINTS --bound 6        # q, χ, roots, Λ; seeds 1001–1020
    BINARY equations run:orders.csv[:budget|:softmax|:cost] 128 1 128 run.csv CHECKPOINTS --bound 6
    BINARY equations scalar:5/3:shared:70 128 1 128 run.csv orders.csv real.csv
    BINARY equations judge 128 1 128 judge.csv run.csv real.csv
    BINARY equations speeds 128 1 128 speeds.csv e00200.bin e00300.bin ... --bound 6
    BINARY equations early 128 1 128 early.txt real.csv            # elasticities, slopes, growth by size, what foretells the winners

Outputs in `runs/race/equations`. The twins were compared with a throwaway awk script on `waves` of their epoch 300,
as were the sizes at which the growth changes sign.
