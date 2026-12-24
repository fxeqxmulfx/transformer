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
