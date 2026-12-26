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

These are the results after the review. The first version (commit `b952b0966`) claimed more; what was taken back is
listed under "Withdrawn". Predictions 1–16 were committed before their results. Predictions 17–21 were committed after
the review (`70fc7dc0b`, 14:47) and before every run and reading they are about (three agents worked on this correction
one after the other; the logs of the first show no outcome read before that commit): `untouched` was trained by 15:00,
`shuffled`, `equal` and `copies` between 21:16 and 21:37, the exchange by 21:55, the gap being a shutdown. 17 and 20
repeat on other starts what the reviewer had already found; 18, 19 and 21 were new.

## In short

1. **The race starts with the row powers, and they cause a part of the choice.** While phases are random the pace of a
   drive rises with its row power `P_k` with the elasticity 2.71 (derived: the paths through `Up` and `Down` go as `P³`
   and are 71% of the pace, the path through the table goes as `P²`). Shuffle the 47 powers in the table and the winners
   follow the new powers (rank correlation 0.56 ± 0.03) and not the old ones (0.01 ± 0.03).
2. **They hold about half of what the start decides, not nearly all of it**: 0.48 ± 0.03, counted between trainings on
   different halves. With all powers made equal a network still agrees with its original at 0.41 ± 0.03, against 0.68 ±
   0.02 for the untouched start.
3. **A second cause, which these equations had left out: the copies** `C_k`, how far the units write a wave of the
   dividend back into its own answer. The first gradient unlearns the answer `a` and so feeds the waves with a negative
   `C_k`. With the powers equal, shuffle the copies and the winners follow the new ones (0.36 ± 0.03) and not the old
   (−0.05 ± 0.03). It is the smaller cause: about a tenth of the start's say (0.10 ± 0.02). With powers equal *and*
   copies shuffled a network still agrees with its original at 0.32 ± 0.03: 0.39 ± 0.04 of what the start decides has no
   name here.
4. **Later, size makes growth more than in proportion, but size is not the state.** A drive's past growth foretells its
   next growth better than its size does, and a drive cut down to the "threshold" at epoch 100 does not die: it grows
   4.3 times in 50 epochs, where a frequency that came to that size by itself stays as it is (24 networks).
5. **The late evening-out** of the large drives is measured; that AdamW causes it is a reading, not shown.
6. The closed equations give the summed drive up to the take-off (epoch 100) and then diverge. They do **not** name the
   winners better than the order of the row powers (from 0) or of the drives (from 70), and no law in `S` alone was
   shown to beat a straight line in `ln S`.

## 1. The drift

**The exponent, derived.** `∂S_k/∂U_i` and `∂S_k/∂D_i` are `e_k` times two amplitudes, each amplitude in proportion to
`|e_k| ∝ √P_k`: their squares go as `P_k³`. `∂S_k/∂e_k` is a row of `U` or `D` times two amplitudes: its square goes as
`P_k²`. AdamW weighs the three parts by its first roots (table 5.85, `Up` 13.9, `Down` 14.2). The exact `|∇S_k|²` of the
first weights, 200 networks, 47 frequencies (48 has half the degrees of freedom and is left out):

| part | elasticity to `P_k` | share of the pace | variance over `k` that `P_k` explains |
|---|---|---|---|
| table | 2.01 ± 0.02 | 0.29 | 0.59 |
| `Up` | 3.00 ± 0.02 | 0.46 | 0.80 |
| `Down` | 3.02 ± 0.02 | 0.24 | 0.73 |
| whole, AdamW | **2.71 ± 0.02** | 1 | 0.79 |
| whole, gradient flow | 2.51 ± 0.02 | 1 | 0.75 |

**Measured.** In each network `S_k(e)/mean − 1` on `P_k(0)/mean − 1` and `S_k(0)/mean S(e)`; 200 networks:

| epoch | elasticity to `P(0)`, mean (foretold 2.7) | memory of `S(0)`, median (foretold 1) | variance of the gain that `P(0)` explains, median | summed drive, median |
|---|---|---|---|---|
| 1 | 6.6 ± 2.5 (median 2.3) | 1.00 | 0.03 | 0.10 |
| 2 | 2.98 ± 0.29 | 0.99 | 0.03 | 0.18 |
| 3 | 2.93 ± 0.21 | 0.97 | 0.03 | 0.26 |
| 5 | 3.07 ± 0.16 | 0.89 | 0.05 | 0.43 |
| 8 | 3.31 ± 0.12 | 0.78 | 0.08 | 0.69 |
| 12 | 3.50 ± 0.10 | 0.62 | 0.12 | 0.89 |
| 20 | 3.75 ± 0.08 | 0.34 | 0.17 | 0.85 |
| 30 | 3.98 ± 0.07 | 0.19 | 0.19 | 0.67 |
| 45 | 4.37 ± 0.07 | 0.19 | 0.28 | 0.89 |
| 70 | 5.60 ± 0.11 | 0.31 | 0.34 | 1.48 |

- The elasticity agrees with 2.7 up to epoch 5 (within 2.3 errors) and then rises steadily. There is no plateau at 3;
  the first version took the crossing of 3 for one.
- It is a tendency of the mean. `P(0)` explains 3 to 8% of which drive gains in the first 8 epochs: single drives are
  moved mostly by something else. The exact pace at epoch 0 does no better (4 to 9%, the reviewer's number), so it is
  not the scatter of `|∇S_k|²` at equal power either.
- Between epochs 12 and 30 the summed drive *falls* by a quarter, and from 45 to 70 the drives do not spread (slope of
  `ln S` on `ln S` 1.00 [0.90, 1.10]). Between the drift and the take-off there is a stall, which the three stages of
  the first version left out.

## 2. What the start decides, by intervention

Starts 1121–1140, each trained again on another half with other batches (seeds `s + 4000`), 300 epochs. The order of the
47 drives at 300 (the frequency 48 left out), mean over 20 starts ± error; hits: the share of the winners of the network
named first. Control: the same number with the next start in place of the own one.

| compared | rank correlation | hits | control: rank, hits |
|---|---|---|---|
| original and `untouched` | 0.680 ± 0.018 | 0.57 | −0.01, 0.15 |
| original and `equal` (all powers equal) | 0.410 ± 0.033 | 0.38 | −0.01, 0.11 |
| original and `shuffled` (powers shuffled) | 0.316 ± 0.022 | 0.29 | 0.02, 0.15 |
| original and `copies` (powers equal, copies shuffled) | 0.324 ± 0.032 | 0.23 | 0.00, 0.12 |
| powers of the start: with the original | 0.566 ± 0.019 | 0.51 | −0.05, 0.15 |
| powers of the start: with `untouched` | 0.579 ± 0.027 | 0.55 | −0.06, 0.12 |
| new powers: with `shuffled` | 0.555 ± 0.029 | 0.42 | −0.03, 0.10 |
| old powers: with `shuffled` | 0.007 ± 0.032 | 0.18 | −0.04, 0.11 |

**The part of the powers.** A twin is one noisy outcome, so its agreement with the original is not a ceiling. If the
place of a frequency is a part due to the start plus a part due to the half and the batches, two trainings of one start
correlate as `r₁₂ =` the variance due to the start, and the powers hold `r r'/r₁₂` of it, `r` and `r'` their
correlations with the two: `0.566 · 0.579 / 0.680 = 0.48 ± 0.03` (each start left out in turn). The reviewer found 0.43
(0.30 to 0.60 over the starts) in the crossed design of the track "causes" (8 starts), and on 20 other starts an
agreement of 0.38 for equal powers against 0.67 for untouched ones.

*Does the count hold together?* (Arithmetic on the same runs, done after they were read.) If the parts add up, the
powers are `a = r r' = 0.33` of the variance and the rest of the start `0.68 − 0.33 = 0.35`. Then `equal` must agree
with the original at `0.35/√(1 − 0.33) = 0.43` and `shuffled` at 0.35. Measured: 0.41 and 0.32, lower by 0.02 ± 0.03 and
0.04 ± 0.02. So between halves the sum is a fair picture. Within one half it is not: `untouched` and `shuffled` share
the half, the batches and all but the powers and should agree at `1 − 0.33 = 0.67`, but agree at 0.49 ± 0.03. What a
half does depends on the powers it meets, so its part is no separate summand.

**The copies.** With random phases every cell first answers `a`, for `⟨r_a, r_a⟩ = 128` stands against ±11 of the
others. The odd part of `f`, `h/2`, adds `(g/2s) Σ_i (U_i·r_a)(D_i·r_a)` to that logit, `(g/4s) Σ_k C_k` in the mean
over `a`, `C_k = Re Σ_i û_ik conj ŵ_ik`. The first gradient lowers it, so `(|e_k|²)' = −(g/4s) · 2 e_k·∂C_k/∂e_k =
−(g/s) C_k` (`C_k` is of degree 2 in `e_k`): the waves that the units happen to copy with a minus sign gain. The formula
is that of the track "prediction". Checked here after the runs, without a prediction: over the 47 frequencies the gain
of `P_k` since epoch 0 correlates with `−C_k(0)` at 0.79, 0.81, 0.76, 0.69 by epochs 1, 3, 5, 8 (means of 200 networks;
tenth and ninetieth percentile at 3: 0.74, 0.87). The first moves of the row powers are the unlearning of the copy.
Equation (3) has only the drive in this place and misses it.

| reading of the first weights, for the order at 300 | `untouched` | `equal` | `copies` |
|---|---|---|---|
| row power | 0.579 ± 0.027 | (equal) | (equal) |
| `−C_k`, of its own start | 0.183 ± 0.035 | 0.268 ± 0.030 | **0.359 ± 0.030** |
| `−C_k`, before the shuffle | | | **−0.049 ± 0.033** |
| first pace `Σ root · |∇S_k|²` | 0.558 ± 0.028 | 0.148 ± 0.029 | 0.156 ± 0.024 |
| drive | 0.048 ± 0.036 | 0.106 ± 0.031 | 0.077 ± 0.029 |
| all of them, variance of the places explained | 0.39 | 0.10 | 0.16 |

(Controls with another start's readings: −0.06 to 0.08.) With equal powers all the readings together explain 10% of the
variance of the places, while by the sum above the start decides about half of it (`0.35/0.67`). In the sum above the
copies are 0.10 ± 0.02 of the start's say (agreement 0.41 with them, 0.32 without) and 0.39 ± 0.04 is left when both
powers and copies are gone. Shuffling the copies moves `Down` by 5 to 9% of its size (equal powers move the table by 3
to 6%, shuffled ones by 4 to 8%). I did not run a random move of `Down` of that size, so a part of the 0.10 may be the
move itself; but that the winners follow the *new* copies such a move would not bring about.

What foretells the order at 300 from epoch 0 in all 200 networks: row power, rank 0.55 [0.37, 0.65], hits 0.43 [0.20,
0.67]; drive, 0.09 [−0.11, 0.27], hits 0.20; chance 0.125. The half is the other large cause; the batches matter little
(same half, other batches: rank 0.93, hits 0.81, 10 networks).

## 3. The pull after the drift

The true pull along `∇S_k` by path, per unit of drive, 15 networks × 47 frequencies in bins of `S` (cut at 25, 50, 75,
90 and 97%; some of the six are shown, all are printed by `equations paths`):

| epoch | mean `S` | clock (even part of `f`) | past: `a`, `b` | odd part | norm `s` | these four | sum |
|---|---|---|---|---|---|---|---|
| 100 | 0.012 | 0.157 | −0.122, −0.028 | 0.118 | −0.172 | −0.20 | −0.05 |
| | 0.041 | 0.216 | −0.129, −0.037 | 0.160 | −0.191 | −0.20 | 0.02 |
| | 0.156 | 0.420 | −0.165, −0.022 | 0.145 | −0.231 | −0.27 | 0.15 |
| | 0.623 | 0.605 | −0.152, −0.018 | 0.196 | −0.336 | −0.31 | 0.30 |
| 150 | 0.007 | 0.018 | −0.033, −0.003 | 0.067 | −0.082 | −0.05 | −0.03 |
| | 0.040 | 0.052 | −0.058, −0.006 | 0.095 | −0.106 | −0.07 | −0.02 |
| | 0.183 | 0.122 | −0.065, −0.005 | 0.115 | −0.130 | −0.09 | 0.04 |
| | 0.855 | 0.164 | −0.062, −0.001 | 0.125 | −0.187 | −0.13 | 0.04 |
| | 4.09 | 0.138 | −0.040, −0.001 | 0.099 | −0.170 | −0.11 | 0.03 |

At 100 the cost per unit grows by half while the clock's pull grows four times; at 150 it grows 2.4 times. "Independent
of size" was the table of epoch 100 only. The cost comes from the path past the block (the dividend's term) and the
block's norm; the odd part is a gain. The net pull changes sign near `S = 0.03` at 100 and between 0.04 and 0.18 at 150.

**Through the loss.** `q_k ∝ 1 − ⟨cos kγ⟩` over the softmax of the network's own drives, no constant, against the
measured `q_k` (20 networks): 0.95 [0.91, 0.98] at 100, 0.98 at 150, 0.97 at 200, 0.92 [0.70, 0.98] at 300. At 100 the
plain size does as well (−0.94 [−0.97, −0.61], 15 networks), so the formula is singled out from 150 on (size: −0.71).
`q_k` differs between frequencies by 2% at 100, 9% at 150, 17% at 200.

## 4. Is the size of a drive its state?

Growth in the cross-section, 200 networks, median by size; it changes sign (running median of 301 neighbours) at `S` =
0.048 for 100→150, 0.073 for 150→200, 0.097 for 200→300, and the thirds of the networks by summed drive give the same
within 0.008.

| epochs | lowest quarter | 25–50% | 50–75% | 75–90% | 90–95% | 95–98% | top 2% |
|---|---|---|---|---|---|---|---|
| 70→100 | ×1.15 | ×1.20 | ×1.38 | ×1.71 | ×2.19 | ×3.03 | ×5.06 |
| 100→150 | ×0.60 | ×0.69 | ×0.99 | ×2.39 | ×5.24 | ×8.05 | ×5.14 |
| 150→200 | ×0.53 | ×0.58 | ×0.78 | ×1.91 | ×2.24 | ×2.22 | ×1.32 |
| 200→300 | ×0.38 | ×0.42 | ×0.59 | ×1.81 | ×2.17 | ×1.47 | ×1.13 |

This crossing is an average over frequencies and not a threshold that decides a drive's fate:

- **Single drives do not speed up.** The five largest at 300 grow at 0.033 an epoch in `ln S` over 70→100 and at 0.033
  over 100→150; the two largest at 70 at 0.041 and 0.036. "Faster than exponential" holds across frequencies, not along
  one.
- **The past says more than the size.** Growth over 100→150 on `ln S(100)` alone: slope 0.68, explains 69%. With the
  growth over 70→100 beside it: 0.24 for the size and 1.58 ± 0.04 for the growth (a constant pace of each frequency
  would give 50/30 = 1.67), 80%. From 150 on the size adds nothing (−0.02).
- **The gradient of the moment is no better a state.** The true pull at 100, by layer over AdamW's roots, explains 23%
  of the growth over 100→150 in 20 networks, the size 69%, the growth before 76%; 25%, 58%, 70% for 150→200; 37%, 60%,
  77% for 200→300.
- **By intervention.** At epoch 100 the drives in places 3 (A, median 0.180) and 14 (B, 0.051) changed sizes by scaling
  their two waves in the table; `Up` and `Down` stayed. Both arms start with fresh moments and the first batches; the
  control still ends as the stored networks (`ln S` at 200: correlation 0.999 over 1128 drives). Growth of `ln S` since
  the exchange, mean ± error, 24 networks:

  | epochs on | A large (control) | B small (control) | A made small | B made large | A grows faster though smaller | B above A |
  |---|---|---|---|---|---|---|
  | 25 | 0.98 ± 0.06 | 0.06 ± 0.04 | 1.03 ± 0.09 | 0.52 ± 0.07 | 23 of 24 | 23 of 24 |
  | 50 | 1.65 ± 0.09 | 0.02 ± 0.08 | 1.46 ± 0.13 | 1.25 ± 0.12 | 13 | 22 |
  | 100 | 2.27 ± 0.16 | −0.08 ± 0.15 | 1.85 ± 0.19 | 2.22 ± 0.15 | 12 | 23 |

  If size were the state, A made small would do as B small does. For 25 epochs it grows as if nothing had happened, and
  in 100 it loses 0.42 ± 0.18 (paired) of the 2.27. And size does act: B, which stood still, grows 9 times in 100 epochs once it
  is made large. The exchanged gap widens 2.13 ± 0.14 times. Of the gap at the end 2.82 ± 0.17 follows the size and 0.99
  ± 0.21 the frequency, 74% and 26% (the reviewer: about 2/3 and 1/3 on other starts). What the frequency keeps includes
  the strength and the phases of its units, which the exchange did not touch: `S` is a product of the table's wave and
  of what the units hold, and the race has at least these two sizes for each frequency.
- **The pull on the start knows the order but not the pace.** Read from the weights at the exchange, without a fit, it
  puts A made small above B made large in 24 of 24. In the control its sizes are right (A 0.037 ± 0.007 an epoch against
  0.039 measured over 25 epochs, B 0.007 against 0.002); after the exchange they are not (A 0.173 against 0.041, B
  −0.010 against 0.021).

**The rival of the scalar law.** (5) beat an exponent of 1, but that rival can only shift all `ln S` alike: the fit sets
its pull to 0. A straight line `ln S(e₂) = c + b ln S(e₁)` has no law in it and as many constants (two for each
interval). Both fitted on 1001–1050. On one interval, from the real drives at its beginning, the errors of `ln S` on
those 50 are 0.295, 0.570, 0.380, 0.495 for the law and 0.320, 0.544, 0.359, 0.505 for the line. Carried from epoch 70
on 150 other networks:

| to | error of `ln S`: (5) | straight line | exponent 1 | summed drive over real: (5) | straight line | exponent 1 | rank, all three (order at 70) | hits: (5), line, exponent 1 |
|---|---|---|---|---|---|---|---|---|
| 100 | 0.241 | 0.285 | 0.360 | 0.90 | 0.84 | 0.69 | 0.97 (0.97) | 0.86, 0.86, 0.86 |
| 150 | 0.788 | 0.811 | 1.12 | 0.70 | 0.44 | 0.18 | 0.91 (0.91) | 0.80, 0.80, 0.80 |
| 200 | 1.18 | 1.14 | 1.61 | 0.56 | 0.34 | 0.08 | 0.87 (0.87) | 0.80, 0.80, 0.80 |
| 300 | 1.67 | 1.53 | 2.14 | 0.29 | 0.27 | 0.03 | 0.84 (0.84) | 0.75, 0.80, 0.80 |

Drive by drive the two are equal. The summed drive, which the few largest make, the law keeps better at 150 and 200,
though by 300 it too has lost seven tenths of it.

The law's fitted thresholds are 0.0005, 0.050, 0.25 and 0.58 for the four intervals; growth changes sign at 0.005 (only
the smallest few per cent shrink), 0.048, 0.073 and 0.097. Only the second agrees, and the first version reported only
that one. So the scalar law is a description, not evidence for the exponent 5/3 or for a threshold. (`|∇S|²` itself does
have the slope 1.58 on `ln S` for `S > 0.1` at epoch 100, 1.55 at 150.)

## 5. The late evening-out

| epochs | slope of `ln S(e₂)` on `ln S(e₁)`, all (instrument) | drives above 5% of the sum: plain slope | below 1 | how far `Up_i` moves against its strength | the clock's pull on it |
|---|---|---|---|---|---|
| 3→8 | | | | −0.03 [−0.07, −0.01] | 0.72 |
| 45→70 | 1.00 [0.90, 1.10] | | | 0.10 [−0.03, 0.21] | 0.85 |
| 70→100 | 1.28 [1.19, 1.38] | 2.00 [1.12, 2.80] | 3 of 40 | 0.34 [0.20, 0.48] | 1.05 |
| 100→150 | 1.61 [1.49, 1.75] | 1.41 [0.48, 2.66] | 32 of 109 | 0.36 [0.23, 0.45] | 1.47 |
| 150→200 | 1.24 [1.18, 1.31] | 0.87 [0.56, 1.33] | 97 of 146 | 0.16 [0.06, 0.26] | 1.57 |
| 200→300 | 1.23 [1.17, 1.31] | 0.63 [0.26, 1.00] | 152 of 169 | −0.01 [−0.05, 0.05] | 1.44 |

(200 networks; the last two columns 50. A network counts in the third and fourth columns if it has four such drives.)
Late, the large drives even out and units move equally far whatever their strength. But equal moves are no mark of a
freeze: units move equally at 3→8, when nothing freezes, and during the race itself strong units do move farther. In
favour of AdamW as the cause: the clock's pull, which would move the units under gradient flow, has the slope 1.44, and
the scalar law with the softmax and without AdamW does not even the large drives out (plain slope 1.25 [0.94, 1.33] over
200→300, 27 networks). No run changed the optimizer, so the cause is not shown.

## 6. The closed equations against the networks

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

The reviewer ran the same code at epochs that were not examined here (20 networks): sum 1.16, 1.12, 1.06, 1.17, 1.32,
1.37 at 3, 5, 8, 12, 20, 30, so it follows the fall of the summed drive between 12 and 30. Two reservations. The course
in time is partly given to the run: about eight order parameters are measured epoch by epoch on other networks. And
drive by drive it is weak: correlation 0.70 at 3, 0.43 at 8, 0.56 at 45, 0.33 at 100 (his numbers). After 100 the net
pull is a tenth of the clock's (true pull over `q|∇S|²`: 0.09, 0.01 to 0.23) and the run does not hold the difference.

## Withdrawn

| claim of the first version | why it does not stand | what is left |
|---|---|---|
| the pace goes as the cube of the row power, exponent 3 derived and measured | the path through the table goes as the square and is 29% of the pace; the measured value passes through 3 while rising | 2.7 derived; 2.9 to 3.1 at epochs 2 to 5, 4.4 at 45 |
| the 48 row powers hold nearly all that the first weights decide | a twin was taken for a ceiling; its hits (0.48) were also low by chance: 0.57 on 20 starts here, 0.63 on the reviewer's 20 | 0.48 ± 0.03 of it |
| the cost per unit of drive does not depend on the drive | true at 100 to within half; at 150 it grows 2.4 times | a cost that grows slowly with the drive |
| above a threshold a drive grows faster than exponentially, below it dies | an average over frequencies; single drives grow at a constant pace, and the exchange moves a drive through the threshold without killing it | size causes growth, more than in proportion, beside something else that the frequency keeps |
| growth changes sign at 0.135 over 200→300 | an earlier awk script with coarser bins | 0.097 |
| the scalar law beats the law without a threshold | a rival that could not win; a straight line does as well | a description |
| AdamW's equal moves are the freeze | units move equally at 3→8 too, and unequally in the race | the evening-out is measured, its cause open |
| that is why only a few waves survive | neither the number of survivors nor the budget (prediction 11) was derived or tested | nothing |

## Where the review was not taken over as it stood

The numbers of nine verdicts were computed again with this track's code; of the eighth (the closed run) only the medians
were, and its numbers at other epochs are his. The refutation and the five "overstated" hold. Differences:

- "A straight line does equally well, and better from 200 on": in the error of `ln S`, yes. In the summed drive the law
  does better at 150 (0.70 against 0.44) and 200 (0.56 against 0.34). This is no evidence for 5/3 either.
- "The cost per unit grows 2.7 times at 150": 2.4 times in the bins used here, the same finding.
- "Growth over 70→100 changes sign nowhere": the smallest few per cent, below 0.005, do shrink. The fitted 0.0005 is
  still ten times off.
- "The twin's hits are 0.63, not 0.48": 0.57 on the 20 starts here. The three agree within the scatter of 10 to 20
  starts; 0.48 was the lowest.

## Predictions

| | held | |
|---|---|---|
| 1 drift | yes | the sum grew in 119 of 119; 48 of 48 positive at 45 (46 to 48) |
| 2 widening | yes | above 1 in all networks; medians 1.28 and 1.61 |
| 3 freeze | partly | below 1 in 98%, but the median 0.47 is under my 0.5–0.9 (plain slope: 0.63, below 1 in 90%) |
| 4 speed | yes | −0.006; not a mark of the freeze, see 5 |
| 5 diagonal pull equals the true one | **no** | the true pull is about a tenth: the cost was missing |
| 6 closed run, 70 → 300 | **no** | diverges after 100 |
| 7 the start foretells at most 35% | **no** | row power alone 43% |
| 8, 9 | **no** | right to 100 only |
| 10 beats the order at the start | **no** | equal to it at best |
| 11 without the budget | untested | the run diverges first |
| 12 exponent of `|∇S|²` | yes | 1.58 |
| 13 twins | partly | they agree on 48% of the winners (10 starts; 57% on the 20 of the arms), as foretold; but the row powers hold 0.48 of what the start decides, not two thirds |
| 14 closed run from 0 ≥ row powers | partly | equal at 100 (0.40); with the cost 0.43 against 0.40 at 300, no real gain |
| 15 scalar law | partly | order yes, sum 0.70 at 150 and 0.29 at 300: no |
| 16 | partly | exponent 1: 28% worse; `q̄ = 1`: error 23% worse (109 networks), but the sum too small, not too large |
| 17 untouched, equal, shuffled | yes | 0.68; 0.41; 0.56 and 0.01; the powers hold 0.48 |
| 18 what foretells the `equal` networks | partly | `−C_k` 0.27 and drive 0.11 as foretold; the first pace 0.148, just under 0.15 |
| 19 the copies shuffled | yes | new 0.36, old −0.05 |
| 20 the exchange | yes | 23 of 24 (96%) after 25 epochs; B above A in 23 of 24 after 100; the part by size 2.13 times the first gap |
| 21 the pull knows it | partly | A above B in 24 of 24; but over 100→150 the pull explains 23% of the growth within a network, the size 69%: **no** |

## Changed after a result was seen

The first closed run left out the pull's own part of AdamW's root and the cost, both in the text above, and took the
mean of `1/√v̂`, which the row of 0 dominates (now the median over the rows of the units). It was 9 times too large at
100 from epoch 70. The orders come from seeds 1001–1020 and not to 1050, to save processor time. The table of growth by
size and the elasticities were read after the row powers had been seen to foretell the winners; the cube stood in the
text before. After the review: the elasticity 2.7 was computed by the reviewer before it was computed here; the
persistence and the straight line repeat his readings on the same 200 networks; the interventions are on starts that he
did not use. A test failed on the hand that sets the powers (a common factor of all waves died out by 1% a step and left
the powers off by 2e-5): corrected before any changed start was trained. The correlation of the early gains of `P_k`
with `−C_k` was looked at without a prediction, and so was the check of the sum in section 2.

## Limits

One shape, one recipe, one group. The outcome is read at epoch 300, when 95% of the held-out cells are right (85% to
99%), not at the end of training. `Λ` and the order parameters are measured, not derived. The equations are diagonal:
they contain neither the half (which leaks one wave into another) nor the copies, and nothing of how many waves stay.
The shares 0.48, 0.10 and 0.39 take the parts to add up in the places of the order, which holds between halves and not
within one. The 0.39 has no name here: how the table's waves lie to the units beyond powers and copies is the candidate,
and it was not tested on this track. The exchange was made at one epoch, on one pair of places, through the table only.

## Commands

    BINARY waves 128 1 128 all.csv CHECKPOINTS --bound 6           # with the seed in place of the run's name; seeds 1001–1200
    BINARY equations pull 128 1 128 pull.csv CHECKPOINTS --bound 6           # the pull by path; seeds 1001–1015
    BINARY equations paths 128 1 128 paths.txt pull.csv            # the same in bins of the drive
    BINARY equations order 128 1 128 orders.csv CHECKPOINTS --bound 6        # q, χ, roots, Λ; seeds 1001–1020
    BINARY equations run:orders.csv[:budget|:softmax|:cost] 128 1 128 run.csv CHECKPOINTS --bound 6
    BINARY equations scalar:5/3:shared:70 128 1 128 run.csv orders.csv all.csv
    BINARY equations straight:70 128 1 128 run.csv all.csv         # the rival without a law
    BINARY equations judge 128 1 128 judge.csv run.csv all.csv
    BINARY equations speeds 128 1 128 speeds.csv e00200.bin e00300.bin ... --bound 6
    BINARY equations early 128 1 128 early.txt all.csv             # elasticities, slopes, growth by size, what foretells the winners
    BINARY equations persistence 128 1 128 persistence.txt all.csv           # where growth changes sign, size against past growth
    BINARY equations states 128 1 128 states.txt pull-late.csv orders.csv all.csv      # size, past growth and pull; pull of 1121–1140
    # the starts changed by hand, KIND = equal, shuffled, copies; seeds 1121–1140, e00000.bin
    BINARY equations first 128 1 128 first.csv CHECKPOINTS --bound 6         # row power, drive, copy, |∇S|² by layer
    BINARY equations paces:orders.csv@1 128 1 128 paces.txt first.csv        # the exponent by layer
    BINARY equations start:KIND 128 1 128 KIND.csv CHECKPOINTS --bound 6     # writes KIND/KIND-sSEED/e00000.bin
    BINARY train 128 1 128 runs/KIND S/S+4000/S+4000 300 0.001:0.01:1e-8 --bound 6 --save-at 300 --start KIND/KIND-sS/e00000.bin
    BINARY equations agree:orders.csv@1 128 1 128 agree.txt original=all.csv,first.csv untouched=WAVES.csv,FIRST.csv ...
    # two drives exchanged; seeds 1121–1144, e00100.bin
    BINARY equations exchange 128 1 128 exchange.csv CHECKPOINTS --bound 6   # writes exchange/control-sSEED, exchange/exchanged-sSEED
    BINARY train 128 1 128 runs/ARM S 100 0.001:0.01:1e-8 --bound 6 --save-at 25,50,100 --start exchange/ARM-sS/e00100.bin
    BINARY equations fates:orders.csv@100 128 1 128 fates.txt exchange.csv control.csv exchanged.csv pull-control.csv pull-exchanged.csv
    # pull-control.csv, pull-exchanged.csv: `equations pull` on exchange/control-s*/e00100.bin and exchange/exchanged-s*/e00100.bin

Outputs in `runs/race/equations`. Read by throwaway awk scripts, not committed: the twins of the track "prediction", the
pace of single drives, the correlations of `q_k` with the size and of the early gains of `P_k` with `−C_k`, the plain
slope of the scalar law's large drives, and the straight line's error on one interval.