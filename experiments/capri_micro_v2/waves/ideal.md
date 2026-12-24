# The ideal race

**Question.** What is the simplest model in which the race of the waves can be solved by hand, and at which
step back towards the real network does the solution stop telling who wins?

## 1. The ideal model, solved by hand (derived, before any run)

Unit `i` holds three free functions on the logarithms `Z/N`, `N = 96`: `u_i(a)`, `v_i(b)`, `w_i(q)`, and the
logit is `z_q(a,b) = c Σ_i u_i(a) v_i(b) w_i(q)`. (With `(u + v)^2` in place of `u v` the squares `u^2`, `v^2`
drop out below, because each is constant in one of the two inputs, and `c` doubles.) The loss is the mean
cross-entropy over the whole table. While the logits are small the loss is `ln N − F + O(z^2)`,

    F = mean_{a,b} ( z_{a−b}(a,b) − mean_q z_q(a,b) ) = c Σ_i Σ_{k≠0} û_ik conj(v̂_ik) conj(ŵ_ik),

`û_k = (1/N) Σ_a u(a) e^{−2πi k a/N}`. So gradient flow `u' = ∂F/∂u(a)` and so on is, for each unit and each
frequency by itself, the three-wave system

    û' = (c/N) v̂ ŵ,    v̂' = (c/N) û conj(ŵ),    ŵ' = (c/N) û conj(v̂).                       (1)

No unit feels another unit and no wave another wave: 128 × 48 separate races.

- **Conserved:** `|û|² − |v̂|²`, `|û|² − |ŵ|²`, and `I = Im(û conj(v̂) conj(ŵ))`, since the derivative of the
  product `û conj(v̂) conj(ŵ)` is `(c/N)(|v̂ŵ|² + |ûŵ|² + |ûv̂|²)`, a real number.
- **One equation:** with `x = |û|²`, `|v̂|² = x − p`, `|ŵ|² = x − r`: `x' = (2c/N) Re(û conj(v̂) conj(ŵ))`, so
  `(x')² = (2c/N)² Q(x)`, `Q(x) = x (x − p)(x − r) − I²`. This is Weierstrass's equation: `x` is an elliptic
  function of the time.
- **Blow-up time:** with `x_t` the largest real root of `Q` and `e_1, e_2, e_3` its roots,

      T = (N / 2c) ( ∫_{x_t}^∞ dx/√Q ∓ ∫_{x_t}^{x(0)} dx/√Q ),   ∫_x^∞ dx/√Q = 2 R_F(x − e_1, x − e_2, x − e_3),

  `−` if the real part of the product starts positive, `+` if it starts negative (the wave first shrinks to
  `x_t`). `R_F` is Carlson's integral. With equal amplitudes `A` and matched phases this is `T = N / (c A)`.
- **Who wins:** in unit `i` the wave of least `T_ik`. The phase of the winner needs no search: `I` stays and the
  real part goes to infinity, so `φ_u − φ_v − φ_w → 0`.
- **The number of waves:** the 128 units choose apart, so 128 draws of 48 leave `48 (1 − (47/48)^128) = 44.8`
  waves with a unit. The ideal model does not find *few* waves.

## 2. Predictions (written before the code was run)

1. The closed form agrees with a numerical solution of (1) on the 96 values to 0.1%.
2. Full cross-entropy, 128 units, start of deviation 0.05 per cell: at least 90% of the units end on the wave of
   least `T_ik` (chance: 1 of 48, 2%).
3. That network keeps at least 40 of the 48 waves, and at most 3 of them pass the 5% bar for a *main* wave.
4. At the size of the real start (deviation 1) fewer than half of the units end where `T` says.
5. Tied rows (`u = Up r`, `v = Up J r`, `w = Down r`), nothing else changed: the units no longer choose apart. At
   most 20 waves hold a unit. The small-logit race integrated from the first weights ranks winners above
   losers with probability (AUC) at least 0.9; the closed form, unit by unit, with less than 0.75.
6. The real networks (200 seeds of `runs/race/seeds`): the same race from their first weights gives an AUC of
   0.65 to 0.8 for the main waves at epoch 300, the drive alone or the power in the rows about 0.6.
7. One ingredient taken out of the real network at a time, same first weights: none keeps more than 70% of the
   main waves (chance: about 20%). Most change: the optimizer and the tied rows; then half against full table;
   least: decay and the order of the batches.

## 3. What tying the rows does to the equation (derived after the first numbers for prediction 6 were seen)

Seen first: over the 200 shared networks the power `|R_k|²` of a wave in the first rows (`R_k`, a complex
vector of 128 channels, is the table's Fourier coefficient) ranks winners above losers with AUC 0.853, the
drive with 0.567, the race of small logits with 0.720. Row power was expected at 0.6. The reason proposed:

`u_i(a) = Up_i · r_a`, so `û_ik = Up_i · R_k`, and the flow moves `Up_i` and `Down_i`, not `û`. From
`Down_i' = c Σ_l 2 Re( R_l conj(û_il conj(v̂_il)) )` and `R_l · R_k ≈ 0`, `R_l · conj(R_k) ≈ 0` for `l ≠ k`
(random vectors of 128 channels; also `R_k · R_k ≈ 0` and `R_k · J conj(R_k) ≈ 0`, each up to about `1/√128` of
`|R_k|²`), while the rows stand still,

    ŵ_ik' = c |R_k|² û_ik conj(v̂_ik),   and likewise for û and v̂:                                 (2)

system (1) again, with the rate `c/N` replaced by `c |R_k|²`. So `T_ik → T_ik(1) / |R_k|²`. As `û`, `v̂`, `ŵ` are
themselves `|R_k|` times fixed Gaussian numbers, the speed of wave `k` is `|R_k|³` times a number of the unit:
the power enters all 128 races of a wave at once, the phases enter each unit by chance and average out.

8. On the 200 networks the count of units whose least corrected time `T_ik / |R_k|²` falls on `k` ranks the
   winners better than the uncorrected count (0.780), at 0.85 or more.
9. Same table with `Up` and `Down` of another seed: at least 45% of the main waves stay. Same `Up` and `Down`
   with the table of another seed: at most 25% (chance about 14%).
10. All 48 powers made equal in the first rows, nothing else changed: the network still ends with 5 to 8 main waves,
    fewer than 35% of them those it had, and no score of the first weights ranks them with more than 0.65.

## 4. The speed of the drive (derived after predictions 9 and 10 were seen to fail)

Seen first (12 networks): the table alone keeps 31% of the winners, not 45%; with all row powers made equal 54%
of the winners stay, not fewer than 35%. So the power of the rows is a proxy. By (2) the drive
`D_k = Re Σ_i û_ik conj(v̂_ik) conj(ŵ_ik)` starts as a sum of 128 terms of random phase, but its speed is a sum of
128 positive terms,

    D_k' = c |R_k|² Σ_i ( |v̂_ik ŵ_ik|² + |û_ik ŵ_ik|² + |û_ik v̂_ik|² ) =: c S_k,                             (3)

which holds the row power and also how much the units happen to look along `R_k`. (The rows' own motion adds
a like positive sum, left out here.)

11. `S_k`, read from the first weights with nothing fitted, ranks the winners of the 200 networks with AUC 0.88
    or more, better than the row power (0.853).
12. On the 12 networks that start with equal powers, scored from their own first weights: `S_k` at least 0.70,
    the drive at most 0.65.

## 5. Method

`src/race_ideal.rs`, on the CPU: the closed form (`ThreeWaves`), a network whose ingredients are switches
(`Recipe`), and the race of small logits integrated from given weights (`small_race`). Tests: the closed form against Runge
and Kutta, the loss against `model.rs`, every recipe's gradient against differences of its loss, the race of small
logits against the full cross-entropy. With all switches on, the CPU copy given the split and batches of
12 shared runs ends (3000 updates) with exactly the main waves of the GPU runs at epoch 300, 12 of 12.

    BINARY ideal check 1001..1003 0.05 1500                                 # sections 1 and 2, predictions 2 to 4
    BINARY ideal shared runs/race/seeds/ckpt 1001..1200 300 > shared.csv    # shares of the shared runs
    BINARY ideal ladder "1 ideal,2 tied" 1001..1012 2000 > ladder.csv       # names: `recipes()`
    BINARY ideal judge "shared e200" shared-200.csv ladder.csv              # the tables below

Main waves are those with 5% of the units' strength, as in `explain`. AUC: the chance that a winner scores above a loser,
0.5 by chance; for one network it scatters by about 0.13, so a median of 12 networks by about 0.05 and one of
200 by about 0.01. **Differences of less than about 0.1 between rungs say nothing.** Kept: the share of the real network's
main waves, same first weights, that are main in the changed one; by chance the number of its main waves over 48.

**Corrected on the way.** The first flow took steps of 1% of the weights' length whatever the loss did; without the norms
it blew up (loss 42 to 148), so its runs were thrown away. Now the stride falls when the average loss rises. Free
functions under Adam first ran 11 times too slowly, their entries being `√128` times larger; their rate is now `√128` times
0.001. The 5% bar and the 100 steps of the race of small logits were fixed beforehand; the corrected count and `S_k` were
added after results were seen, each with its prediction committed first; 2000 updates were chosen once the shared runs showed
their winners settled by epoch 200 (AUC 1.000 against epoch 300, median).

## 6. Results

**The ideal model does what its solution says.** Range over networks; 3 networks a line, 6 at 0.05.

| start, deviation per cell | units that end on the wave of least `T` (chance 0.02) | first quarter / last quarter by `T` | time to tenfold power over the foretold, first quarter |
|---|---|---|---|
| 0.01 | 0.86 to 0.93 | 0.88 to 1.00 / 0.75 to 0.88 | 1.04 |
| 0.05 | 0.88 (0.85 to 0.96) | 0.84 to 1.00 / 0.75 to 1.00 | 1.04 to 1.05 |
| 1, the real size | 0.72 to 0.78 | 0.78 to 0.97 / 0.59 to 0.69 | 3.4 to 4.6 |

At 0.01 the loss had only come down to 1.1 to 2.7 when the run ended. The 4% are the same at 0.01 and 0.05, so they are not
the size of the logits; the steps of 3% are the likely cause (a guess). 41 to 46 of the 48 waves hold a unit at the end. Yet 3 to
10 of them pass the 5% bar, so **"about 6 main waves" is no sign of few waves**: the bar gives that number
even where 128 units choose apart.

**The first weights against the winners of the 200 shared networks** (epoch 300, median 6 main waves):

| score from the first weights | AUC, median (range) | winners among as many top scores (chance 0.13) | winners by eights of the ranking |
|---|---|---|---|
| power of the wave in the rows `|R_k|²` | 0.853 (0.58 to 1.00) | 0.50 | .42 .17 .09 .05 .03 .01 |
| units by `T`, as in the ideal model | 0.780 (0.45 to 0.99) | 0.40 | .35 .16 .10 .08 .06 .02 |
| units by `T/|R_k|²`, equation (2) | 0.851 (0.56 to 0.98) | 0.50 | .43 .16 .09 .06 .02 .01 |
| speed of the drive `S_k`, equation (3) | 0.846 (0.57 to 0.98) | 0.50 | .42 .17 .09 .05 .03 .01 |
| race of small logits, 100 steps of flow | 0.720 (0.37 to 0.99) | 0.33 | .29 .16 .13 .09 .05 .05 |
| the same, rows normalized, Adam | 0.808 (0.53 to 1.00) | 0.43 | .38 .18 .10 .07 .03 .02 |
| drive | 0.567 (0.21 to 0.93) | 0.20 | .21 .11 .11 .09 .11 .12 |

Equation (2) mends the closed form (0.780 to 0.851) with nothing fitted, but only up to what the row power says alone.

**The ladder** (12 networks a rung, 2000 updates, AUC against the rung's own winners):

| rung, each adds one thing | loss at the end | main waves | units by `T/|R|²` | row power | drive |
|---|---|---|---|---|---|
| 1 ideal, small start, batches | 0 | 6 | 0.861 (by `T`: 0.888) | 0.767 | 0.752 |
| 2 tied rows, small start | 0.05 to 3.9 | 1 | 0.947 (race: 1.000) | 0.925 | 0.823 |
| 3 real size | 0 | 6 | 0.850 | 0.851 | 0.753 |
| 4 rows normalized | 0 | 6.5 | 0.853 | 0.867 | 0.764 |
| 5 write normalized | 0 | 6 | 0.904 | 0.841 | 0.725 |
| 6 path past the block | stuck | 1 | - | - | - |
| 7 bounded SiLU | stuck | 3 | - | - | - |
| 8 Adam (with decay 0.01) | 0 | 5.5 | 0.877 | 0.844 | 0.589 |
| 9 half of the table = the real network | 0 | 6 | 0.883 | 0.868 | 0.534 |

**One ingredient changed in the real network** (12 networks, same first weights unless said; chance about 0.12):

| change | winners kept | its shares rank the real winners | waves with 0.1% of the strength (real: 22.5) |
|---|---|---|---|
| no decay | 1.00 | 1.000 | 22.5 |
| other order of batches | 0.85 (0.57 to 1.00) | 0.987 | 21.5 |
| write not normalized | 0.67 (0.29 to 0.86) | 0.935 | 31 |
| rows not normalized | 0.65 (0.43 to 1.00) | 0.895 | 16 |
| other half of the table | 0.63 (0.40 to 1.00) | 0.907 | 21.5 |
| whole table | 0.62 (0.40 to 1.00) | 0.936 | 15.5 |
| 48 row powers made equal at the start | 0.54 (0.17 to 0.80) | 0.805 | 28.5 |
| `u v / 2` for bounded SiLU | 0.50 (0.17 to 0.80) | 0.814 | 18 |
| no path past the block | 0.42 (0.17 to 0.80) | 0.812 | 28.5 |
| flow for Adam | 0.40 (0.17 to 0.67) | 0.724 | 7.5 |
| a table each for `a`, `b`, `q`, equal at the start | 0.35 (0.14 to 0.67) | 0.879 | 41 |
| same table, other `Up` and `Down` | 0.31 (0.14 to 0.67) | 0.730 | 20.5 |
| free functions, no rows | 0.23 (0.14 to 0.50) | 0.810 | 43 |
| same `Up` and `Down`, other table | 0.07 (0.00 to 0.38) | 0.479 | 22 |

**With the row powers equal** the networks still end with 6 (5 to 8) main waves, and nothing read from their own first weights
tells which: drive 0.563, `S_k` 0.624, units by `T` 0.612, the Adam race 0.657. The powers they would have had score 0.548; that is the
control, since a Gaussian table's powers are independent of its directions.

**Rungs 6 and 7 cannot be judged.** Under flow on the whole table the path past the block, which starts by
answering `a` (`⟨r_a, r_a⟩ = 128`, first loss about 126), holds 10 of 12 and 7 of 12 networks at a loss of about 4.7, just
above `ln 97 = 4.57`, for the whole run. It is not the stride rule: with a floor of 0.1% under the stride 23 of these 24 runs
come out the same to the last digit. Flow on half of the table gets through (12 of 12), and so does Adam on the whole
table (12 of 12). Whether the solution would name the winners there is not known.

**The drive forgets.** The drive at the start ranks the winners with 0.72 to 0.76 in rungs 1, 3, 4 and 5, but with 0.53 in the real
network. It comes back when the path past the block is taken out (0.756) or when `u v / 2` replaces SiLU (0.728). A likely
reading (a guess, not tested): the odd half of SiLU and the path first have to cancel, and meanwhile the first phases are
lost, while the powers are not.

## 7. The predictions

| | foretold | seen | held |
|---|---|---|---|
| 1 | closed form right to 0.1% | under 0.1% on 40 random starts | yes |
| 2 | 90% of units on the least `T` at 0.05 | 0.88 (0.85 to 0.96), under 0.90 in 4 of 6 networks | no |
| 3 | 40 waves held, at most 3 main | 42 to 46 held, 4 to 10 main | partly |
| 4 | under half at the real size | 0.72 to 0.78 | no |
| 5 | tied, small: at most 20 waves, race 0.90, closed form under 0.75 | 1 to 3 waves, race 1.000, closed form 0.90 | partly |
| 6 | race 0.65 to 0.80, drive and row power about 0.6 | 0.720, 0.567, **0.853** | partly |
| 7 | no single change keeps over 0.70; optimizer and tied rows matter most | decay 1.00, batches 0.85; optimizer 0.40, rows apart 0.35 | partly |
| 8 | corrected count at least 0.85 | 0.851 | yes, but no better than row power |
| 9 | table alone 0.45, units alone at most 0.25 | 0.31, 0.07 | partly |
| 10 | even powers: 5 to 8 main, under 0.35 kept, no score over 0.65 | 6, 0.54, best 0.657 | partly |
| 11 | `S_k` at least 0.88 | 0.846 | no |
| 12 | even powers: `S_k` 0.70, drive at most 0.65 | 0.624, 0.563 | partly |

## 8. What it says

- *Derived.* While the logits are small, waves are the only things that grow, each in each unit by itself, and every wave blows up in a finite
  time given by an elliptic integral. The earliest wins its unit, and its phases line up by themselves.
- *Derived.* Without shared rows each unit picks its own wave, so nearly all 48 stay (44.8 expected). Tying the rows gives a wave one
  rate in all units, `c |R_k|²`.
- *Measured.* What makes a network's waves its own is the first table read by the first `Up` and `Down` together. Neither decides alone: the table by itself keeps
  0.31 of the winners, the units by themselves none beyond chance. Of what can be read off, the row power says nearly everything,
  half of the winners by name. With it evened out, half of the winners still stay, and no formula here
  says which.
- *Measured.* Of the ingredients, Adam changes the winners most (its flow ranks the real winners with 0.724, the least of all); decay does nothing and the order of the batches little. Rows without
  their norm still end with 6 main waves and with fewer small ones, so the norm of the rows is not what makes the waves few.

## 9. Limits

Twelve networks a rung, three or six for the ideal's own check; one width, one modulus, one rate, 200 epochs. Flow here is minibatch
steps along an averaged gradient, not flow in continuous time; only `check` uses the whole table each step. In rung 2 only 3 of 12
networks came under a loss of 0.3, so its winners are the first one to three waves, not the final set. "Free functions" and "flow" change
the speed of learning too, so part of their effect may be the clock. Equation (2) holds rows still and drops overlaps of about 9%.

## 10. Second round, after a review: expectations written before its runs

The review showed that every score with `|R_k|` in it ranks winners by the row power whatever the solution says. What the
solution itself knows is `T_ik |R_k|`, the blow-up time with the length of `R_k` divided out of the three waves. The review's
own code gives it an AUC of 0.60 in the real network, 0.69 to 0.70 without the path or without SiLU. The numbers it
reports are to be reproduced here with this track's code; they are no predictions. New ones:

*Why the first phases should be lost (derived; the term was found by the track fit-learned).* The path answers `a` in every
cell of the first updates, so the loss is about `z_a − z_{a/b}`. The odd half of the activation is `h/2` to first order and adds
`(g/2s) Σ_i (u_i(a) + v_i(b)) w_i(a)` to `z_a`, in the mean over the cells `(g/2s) Σ_k 2 C_k`, `C_k = Re Σ_i û_ik conj(ŵ_ik)`, the *self copy*. So the flow holds

    ŵ_ik' ∋ −κ û_ik,    û_ik' ∋ −κ ŵ_ik,                                                          (4)

a push of first order in the waves, where the race (1) is of second order: `ŵ` is drawn to `−û` whatever its first phase was, and (1)
starts from there. Three things must be there together: the answer `a` (the path), the odd half, one table for `a` and `q`. Without
the path, or without the odd half, (4) is gone.

13. `−C_k/|R_k|²` at the first weights ranks the winners of the real network with a mean AUC of 0.60 to 0.66, and those of the networks
    without the path, with `u v / 2`, or with the even half of SiLU alone with 0.45 to 0.55.
14. New recipe, the even half of SiLU alone (`3 tanh(h/6) tanh(h/2)`), the path kept: `T |R|` has 0.66 or more and the drive 0.65 or more,
    as with `u v / 2`. If not, it is not the odd half that matters.
15. After 100 updates, correlation over all units and waves: `ŵ` with its own first value 0.5 (0.3 to 0.7) in the real network and 0.8 or more
    in the three others; `ŵ` with `−û` 0.5 or more in the real network, under 0.15 in the others.
16. *The sign of the table.* `r → −r` for all 97 rows leaves every power, every amplitude `|û|, |v̂|, |ŵ|`, the path, the odd half and all copies as they
    are, to the last bit, and turns the sign of the even half, so of every drive. If the first phases of the race are forgotten, the winners stay.
    Correlation of the final strengths with those of the unturned network: real 0.45 ± 0.1, the three others 0.2 ± 0.1 (what the row
    power alone would leave: about 0.46² = 0.2).
17. In the real network `T |R|`, read from the weights of a later update, tells the winners of epoch 300 as well as it does from the first weights without
    the path (0.70) by epoch 12 to 30.
18. A random change of the table as large as the one that evens the powers, with every power kept, leaves 0.9 or more of the winners and a correlation of at
    least 0.97 (12 seeds used by neither round).

*Written after the shared runs were read (`ideal later`, `ideal slope`) and before anything of the other runs was.* In the 200 shared runs `ŵ` against `−û`
goes from 0.00 to 0.73 in 50 updates and 0.83 in 120, and `û` and `ŵ` level off at a correlation of 0.69 and 0.71 with their first values. Equation (4) says
why: its two modes are `û − ŵ`, which grows, and `û + ŵ`, which dies. What is left is `û = −ŵ = (û₀ − ŵ₀)/2 · growth`, which correlates with
`û₀` and with `−ŵ₀` at `1/√2 = 0.707`. So the race (1) starts not from `(û₀, v̂₀, ŵ₀)` but, up to the size, from

    û* = (û₀ − ŵ₀)/√2,    v̂* = v̂₀,    ŵ* = −û*,                                                 (5)

still a formula of the first weights with nothing fitted. It holds the self copy: `Σ|û*|² = Σ(|û₀|² + |ŵ₀|²)/2 − C_k`.

19. Read from (5), with the row power divided out, in the 200 real networks: `S` at least 0.66 (plain 0.566), blow-up times at least 0.65 (plain 0.596). With
    the tied rate, blow-up times from (5) beat the row power by at least 0.02 in AUC (the plain ones by 0.002).
20. In the networks without the path, with `u v / 2` and with the even half alone (5) is the wrong start: blow-up times without row power from (5) at most 0.62 and
    at least 0.05 below the plain ones.
21. In the networks with equal powers `S` from (5) has at least 0.66; the best score known to these notes there was the Adam race, 0.657.

*Written after 13 to 21 had been read, before any network of the two new recipes was trained.* An intervention for equation (5). `u_i(a) = Up_i · r_a` and `w_i(q) = Down_i · r_q` read
the same rows, so `û ∓ ŵ` belong to `(Up_i ∓ Down_i)/√2`, two independent Gaussian matrices of one size. Either can be drawn anew (that of the seed 5000 higher)
with the other kept: *kept difference* and *kept sum*. Both are Gaussian starts like any other, both change `Up` and `Down` by the same amount
(each correlates with its first self at 0.707), the table stays.

22. In the real network the kept difference keeps the outcome and the kept sum does not: correlation of the final strengths with the original's 0.60 (0.50 to 0.70)
    against 0.35 (0.25 to 0.45; the table alone gave 0.29), paired difference at least 0.15.
23. Without the path the two are alike: paired difference 0 ± 0.1.
