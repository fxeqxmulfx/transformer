# The ideal race

**Question.** What is the simplest model in which the race of the waves can be solved by hand, and at which
step back towards the real network does the solution stop telling who wins?

**Answer** (corrected after a review; what was withdrawn stands in section 9).

- *The simplest model* is a sum of products `u_i(a) v_i(b) w_i(q)` of free functions. While its logits are small, every wave of every unit runs a race of
  its own with a blow-up time in closed form, and 0.85 to 0.96 of the units end on the wave of least time (chance 0.02).
- *Where it stops.* With the row power divided out, the solution names the winners with AUC 0.83 in the ideal and 0.70 to 0.76 with tied, normalized
  rows, but with 0.60 in the real network (0.5 is chance). It stops where the path past the block and SiLU are both there; without either it is back at 0.70.
- *Why.* With both there, the first updates run another process first: every cell answers `a`, and the odd half of SiLU gives the flow a cheap way to unlearn
  it, `ŵ → −û`. In 50 updates `ŵ` goes from no relation with `−û` to a correlation of 0.73. In networks without the path, or without the odd half, it stays at 0.00.
  Draw `Up + Down` anew and keep `Up − Down`, and the final strengths still correlate at 0.67 with the original's; the other way round 0.35. Without the path both give 0.41.
- *Mended.* The race then starts from `û* = (û₀ − ŵ₀)/√2 = −ŵ*`, `v̂* = v̂₀`. Read from there, with nothing fitted, the solution names the winners of the 200 real networks
  with AUC 0.68 without the row power and 0.875 with it (`S_k`, section 7), against 0.837 for the row power alone. With all row powers made equal it reaches 0.73, where these notes had no score above 0.66.
- *Not explained:* the rest, about how few waves stay (the ideal does not have it: 13 effective waves against 7.6, and 25 to 31 at the real size of the start) and most of the order when the powers are equal.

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
  [*Corrected:* most of the 45 are weak at a small start, see the effective number in section 7.]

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

[*Corrected:* (2) is the mean of the slope, not the slope. Each overlap is small, but some 95 of them add up to the size of the signal, and the rows do not stand still: their own motion adds
`(W/N) |Up_i|² ≈ 4/3` to the rate, as much as `|R_k|²`, whose mean is `W/N` too. Section 7 has the numbers.]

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

## 5. Second round, after a review: expectations written before its runs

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

## 6. Method

`src/race_ideal.rs`, on the CPU: the closed form (`ThreeWaves`), a network whose ingredients are switches (`Recipe`), and the race of small logits integrated
from given weights (`small_race`). `src/race_ideal/judge.rs`: the readings of the first weights and their scores. `src/race_ideal/early.rs`: equation (2) against the exact slopes, and
what the first updates do to the first waves. Tests: the closed form against Runge and Kutta, the loss against `model.rs`, every recipe's gradient against differences of its
loss, the race of small logits against the full cross-entropy, the exact slopes against differences along the flow, and that each change of the first weights leaves what it should. Build with `RUSTFLAGS="-C target-cpu=native"`: without it
`mul_add` is a library call and a network takes 330 s in place of 12, with the same bits.

    BINARY ideal check 1001..1003 0.05 1500 0.03                            # the ideal against its solution: seeds, size of the start, steps, largest step
    BINARY ideal shared runs/race/seeds/ckpt 1001..1200 300 > shared.csv    # shares of the shared runs
    BINARY ideal ladder "1 ideal,2 tied" 1001..1012 2000 > ladder.csv       # names: `recipes()`
    BINARY ideal judge "shared e200" shared-200.csv ladder.csv              # the tables below; --races adds the three slow scores
    BINARY ideal slope 1001..1012                                           # equation (2) against the exact slopes
    BINARY ideal later runs/race/seeds/ckpt 1001..1200 0,1,2,3,5,8,12,20,30,45 shared.csv        # memory and scores at later epochs
    BINARY ideal early "9 half,product,no path,even half" 1001..1012 0,10,20,50,100,200,300,450 shared-200.csv ladder.csv

*The CPU copy.* Given the split and batches of 12 shared runs it ends (3000 updates) with the main waves of the GPU runs in 11 of 12; in seed 1006 wave 15 has a share of 0.051 in one and 0.048 in the
other, at the 5% bar. No share differs by more than 0.031.

*Measures.* Main waves are those with 5% of the units' strength, as in `explain`. The *effective number* of waves is `1/Σ share²` and has no bar. AUC: the chance that a winner scores above a loser,
0.5 by chance. *Correlation*: of the 48 final strengths of two networks, or of a score with them. *Without row power*: the length of `R_k` divided out of all three waves. *Other matrices*: the same table scored with
`Up` and `Down` of three other seeds, what a score owes to the table alone. All `±` are standard errors of a mean over networks; medians have ranges.
The networks: seeds 1001 to 1012 for the ladder; 1025 to 1036 beside them where 24 are given; 1037 to 1048 for the control of the powers.

*Corrected on the way in the first round.* The first flow took steps of 1% of the weights' length whatever the loss did; without the norms
it blew up (loss 42 to 148), so its runs were thrown away. Now the stride falls when the average loss rises. Free
functions under Adam first ran 11 times too slowly, their entries being `√128` times larger; their rate is now `√128` times
0.001. The 5% bar and the 100 steps of the race of small logits were fixed beforehand; the corrected count and `S_k` were
added after results were seen, each with its prediction committed first; 2000 updates were chosen once the shared runs showed
their winners settled by epoch 200 (AUC 1.000 against epoch 300, median).

## 7. Results

### The ideal model does what its solution says

| start, deviation per cell | networks | units that end on the wave of least `T` | on that of the largest `|ûv̂ŵ|` / largest real part / largest `|û|` | units that at least doubled in strength | effective waves | waves with 0.1% of the strength |
|---|---|---|---|---|---|---|
| 0.01 | 3 | 0.86 to 0.93 | - | - | - | - |
| 0.05 | 6 | 0.85 to 0.96 | 0.40 to 0.49 / 0.57 to 0.69 / 0.11 to 0.16 (3) | 128 of 128 (3) | 5 to 18 (3) | 14 to 21 (3) |
| 1, the real size | 6 | 0.72 to 0.79 | 0.37 to 0.46 / 0.49 to 0.63 / 0.12 to 0.20 | 11 to 15 of 128 | 25 to 31 | 43 to 45 |

So the formula is needed: products of the first amplitudes do much worse. At the real size nine units in ten never double before the loss is gone, so there "the earliest wins its unit" is a tilt towards the foretold wave,
not a blow-up. Time to tenfold power of the earliest quarter over the foretold: 1.04 with steps of 3% and 1.012 to 1.015 with steps of 1% (3 networks), so the 4% of the first round were the steps, as guessed; the units' ends do not change (0.85 to 0.88).

*How many waves.* 41 to 46 of the 48 waves hold a unit at the end, but at a small start most are weak. The 5% count says 6 in the ideal rung and 6 in the real network; so does the 0.1% bar (22 and 21.5). The effective number tells them apart: 12.8 ± 1.0
in the ideal rung, 7.6 ± 0.2 in 36 real networks, 25 to 31 in the ideal at the real size.

### Equation (2) is only the mean of the slope

Exact slopes of `û`, `v̂`, `ŵ` at the first weights of 12 networks, under flow of small logits, against (2):

| | correlation with (2) | fitted factor | size over (2) |
|---|---|---|---|
| from `Up` and `Down`, rows held still | 0.674 ± 0.001 | 0.999 ± 0.002 | 1.483 ± 0.005 |
| with the rows' own motion | 0.699 ± 0.001 | 1.988 ± 0.005 | 2.844 ± 0.006 |

(2) explains 45% of the variance of what it is about; the rows' motion doubles the rate, as `|R_k|² + 4/3` says. A count with that rate ranks no better (0.829 against 0.839).

### The first weights against the winners of the 200 shared networks (epoch 300)

| score from the first weights | AUC, mean | median (range) | other matrices | against the row power, paired | correlation with the strengths |
|---|---|---|---|---|---|
| row power `|R_k|²` | 0.837 ± 0.006 | 0.853 (0.58 to 1.00) | 0.837 | 0 | 0.457 ± 0.008 |
| units by `T` | 0.764 ± 0.007 | 0.780 (0.45 to 0.99) | 0.706 ± 0.006 | −0.073 ± 0.008 | 0.344 ± 0.010 |
| units by `T`, tied rate (2) | 0.839 ± 0.006 | 0.851 (0.56 to 0.98) | 0.808 ± 0.006 | 0.002 ± 0.004 | 0.509 ± 0.011 |
| `S_k`, equation (3) | 0.835 ± 0.006 | 0.846 (0.57 to 0.98) | 0.809 ± 0.006 | −0.001 ± 0.003 | 0.483 ± 0.009 |
| **units by `T` from (5), tied rate** | 0.867 ± 0.005 | 0.876 (0.64 to 1.00) | 0.800 ± 0.006 | **0.030 ± 0.004** | 0.550 ± 0.010 |
| **`S_k` from (5)** | 0.875 ± 0.005 | 0.884 (0.61 to 1.00) | 0.800 ± 0.006 | **0.038 ± 0.004** | 0.541 ± 0.008 |
| *without row power:* units by `T` | 0.596 ± 0.009 | 0.615 (0.25 to 0.92) | 0.523 ± 0.006 | | 0.099 ± 0.011 |
| `S_k` | 0.566 ± 0.008 | 0.572 (0.22 to 0.87) | 0.502 ± 0.005 | | 0.096 ± 0.010 |
| minus self copy `−C_k/|R_k|²` | 0.645 ± 0.009 | 0.649 (0.35 to 0.95) | 0.503 ± 0.006 | | 0.191 ± 0.010 |
| units by `T` from (5) | 0.658 ± 0.009 | 0.666 (0.33 to 0.96) | 0.526 ± 0.006 | | 0.181 ± 0.011 |
| `S_k` from (5) | 0.675 ± 0.008 | 0.679 (0.35 to 0.95) | 0.524 ± 0.006 | | 0.225 ± 0.010 |
| drive | 0.562 ± 0.010 | 0.567 (0.21 to 0.93) | 0.494 ± 0.006 | | 0.092 ± 0.012 |

The race of small logits, integrated for 100 steps, had medians of 0.720 (flow) and 0.808 (rows normalized, Adam). The tied rate (2) lifts the count to the row power and not beyond: with foreign matrices, whose phases and
amplitudes have nothing to do with the network, it still scores 0.808. From (5) the solution adds something of its own.
`Σ|û*|²` holds the self copy, which alone gives 0.645 of the 0.675.

### Where the solution stops

AUC without row power, mean over networks (12 a rung, 24 or 36 where given). *(5) less plain* is paired. In the upper part of the table the path or the odd half of SiLU is missing, in the lower part both are there.

| network | `T` from the first weights | `T` from (5) | (5) less plain | minus self copy | drive | row power |
|---|---|---|---|---|---|---|
| 1 ideal, small start, batches | 0.834 ± 0.024 | 0.691 | −0.143 ± 0.033 | 0.478 ± 0.022 | 0.696 ± 0.051 | 0.743 |
| 3 tied rows, real size | 0.721 ± 0.027 | 0.630 | −0.090 ± 0.032 | 0.505 ± 0.035 | 0.755 ± 0.031 | 0.828 |
| 4 rows normalized | 0.702 ± 0.039 | 0.626 | −0.076 ± 0.027 | 0.518 ± 0.025 | 0.754 ± 0.042 | 0.839 |
| 5 write normalized | 0.756 ± 0.032 | 0.610 | −0.145 ± 0.037 | 0.490 ± 0.031 | 0.691 ± 0.036 | 0.840 |
| real, no path past the block (24) | 0.703 ± 0.026 | 0.652 | −0.051 ± 0.019 | 0.508 ± 0.023 | 0.691 ± 0.030 | 0.862 |
| real, `u v / 2` for SiLU (24) | 0.693 ± 0.020 | 0.653 | −0.040 ± 0.023 | 0.488 ± 0.022 | 0.697 ± 0.032 | 0.852 |
| real, even half of SiLU alone (24) | 0.626 ± 0.026 | 0.605 | −0.020 ± 0.018 | 0.473 ± 0.021 | 0.616 ± 0.030 | 0.839 |
| 9 real (36) | 0.605 ± 0.020 | 0.698 ± 0.016 | **0.093 ± 0.021** | 0.665 ± 0.019 | 0.553 ± 0.021 | 0.852 |
| flow for Adam | 0.632 ± 0.034 | 0.714 | 0.082 ± 0.033 | 0.674 ± 0.040 | 0.566 ± 0.048 | 0.770 |
| whole table | 0.605 ± 0.049 | 0.691 | 0.087 ± 0.029 | 0.647 ± 0.033 | 0.605 ± 0.038 | 0.836 |
| other half | 0.543 ± 0.050 | 0.657 | 0.114 ± 0.036 | 0.606 ± 0.028 | 0.601 ± 0.042 | 0.864 |
| write not normalized | 0.621 ± 0.028 | 0.698 | 0.077 ± 0.026 | 0.699 ± 0.020 | 0.594 ± 0.028 | 0.856 |
| rows not normalized | 0.594 ± 0.031 | 0.699 | 0.105 ± 0.040 | 0.579 ± 0.043 | 0.642 ± 0.043 | 0.859 |
| equal row powers (24) | 0.562 ± 0.018 | **0.706 ± 0.021** | 0.143 ± 0.024 | 0.710 ± 0.024 | 0.538 ± 0.021 | 0.507 |

Paired with the real network of the same seed, `T` gains 0.102 ± 0.027 when the path is taken out and 0.093 ± 0.030 with `u v / 2` (24 networks each). The even half alone gains nothing that can be told from 0
(0.026 ± 0.037): against my prediction 14, the odd half is not all that spoils the first waves. With the path there, the squares `u²` and `v²` of the even half must cancel `a` instead; that this is what mixes the waves is a guess.
Rung 2 (one winner), rungs 6 and 7 (stuck, below) are not judged; free functions without any path or table show no difference between the two starts (0.835 and 0.842).
With equal powers `S_k` from (5) has 0.728 ± 0.018. The track fit-learned read 0.76 at epoch 300 from 206 fitted quantities on other networks.

### What the first updates do

200 shared runs (epochs of ten updates), errors under 0.002; then 12 networks each, errors under 0.03.

| after updates | 0 | 10 | 20 | 50 | 120 | 200 | 300 |
|---|---|---|---|---|---|---|---|
| `ŵ` with `−û` | 0.00 | 0.25 | 0.44 | 0.73 | 0.83 | 0.84 | 0.84 |
| `û` / `ŵ` with its own first value | 1 / 1 | 0.99 / 0.99 | 0.96 / 0.96 | 0.86 / 0.86 | 0.74 / 0.76 | 0.69 / 0.71 | 0.66 / 0.68 |
| `v̂` with its own first value | 1 | 1.00 | 0.99 | 0.93 | 0.80 | 0.70 | 0.61 |
| mean cosine of the turn of `φ_u − φ_v − φ_w` | 1 | 0.91 | 0.77 | 0.42 | 0.19 | 0.13 | 0.09 |
| AUC without row power, `T` read at that moment (± 0.008) | 0.596 | 0.646 | 0.683 | 0.740 | 0.740 | 0.751 | 0.772 |

| `ŵ` with `−û` after updates | 10 | 50 | 100 | 450 | phases kept after 50 / 100 |
|---|---|---|---|---|---|
| real | 0.25 | 0.74 | 0.82 | 0.83 | 0.42 / 0.22 |
| no path past the block | 0.00 | 0.00 | 0.00 | 0.00 | 0.75 / 0.63 |
| `u v / 2` for SiLU | 0.00 | 0.00 | 0.00 | 0.00 | 0.72 / 0.38 |
| even half of SiLU alone | 0.00 | 0.00 | 0.00 | −0.01 | 0.59 / 0.34 |

The push (4) is there exactly when both of its ingredients are. The plateau at 0.69 and 0.71 is the `1/√2` of (5) and was explained after it had been seen. In the other networks the phases move too, more slowly: there the race itself lines them up.
In the real network the fit becomes readable within some 30 updates: `T` read from the weights of update 30 already has 0.704 without row power, what the networks without the path have at the start.

**Two interventions on the first phases** (24 networks each).

*The sign of the table.* `r → −r` turns the sign of all 48 drives and leaves the powers, the amplitudes, the path and the self copies alone. Correlation of the final strengths with those of the network that was not turned: real 0.502 ± 0.043, `u v / 2` 0.341 ± 0.041,
no path 0.278 ± 0.052, even half 0.277 ± 0.044. The real network keeps more, paired by 0.161 ± 0.051, 0.224 ± 0.054 and 0.225 ± 0.058. So its first phases count for less, but not for nothing: half of the outcome goes with the sign. (5) says which phase is left, that of `v̂`.

*The sum or the difference of `Up` and `Down`.* `û ∓ ŵ` belong to two independent Gaussian matrices, `(Up_i ∓ Down_i)/√2`. One was drawn anew, the other and the table kept; both changes have one size, and both starts are as Gaussian as any.

| correlation of the final strengths with the original's (winners kept) | real | no path past the block |
|---|---|---|
| difference kept, the part that (5) says survives | **0.668 ± 0.035** (0.60 ± 0.03) | 0.400 ± 0.055 (0.39 ± 0.04) |
| sum kept | 0.352 ± 0.034 (0.41 ± 0.04) | 0.418 ± 0.041 (0.36 ± 0.03) |
| paired difference | **0.316 ± 0.042** (0.18 ± 0.04) | −0.017 ± 0.054 (0.04 ± 0.05) |

So in the real network what `Up` and `Down` say goes through their difference: with the sum kept little more is left than the table alone gives (0.29 ± 0.06). Without the path neither half is preferred, as the symmetry of the ideal race asks. This is how the table fits `Up` and `Down`,
to first order: a wave is strong where a unit reads it and writes it with opposite signs.

### One ingredient changed in the real network

Same first weights unless said. Kept and correlation are against the real network of the same seed; 12 networks, 24 where given. By chance 0.03 to 0.14 of the winners are kept, 0.12 where the network ends with six.

| change | winners kept | correlation of the strengths | its shares rank the real winners (AUC) | effective waves (real: 7.6 ± 0.2) |
|---|---|---|---|---|
| no decay | 1.00 ± 0.00 | 0.999 ± 0.000 | 1.000 | 8.1 ± 0.3 |
| table changed as much as by evening, powers kept | 0.946 ± 0.024 | 0.988 ± 0.002 | 0.999 | 7.5 ± 0.4 |
| other order of batches | 0.848 ± 0.041 | 0.924 ± 0.017 | 0.986 | 8.0 ± 0.3 |
| whole table | 0.676 ± 0.057 | 0.731 ± 0.050 | 0.907 | 5.9 ± 0.2 |
| other half of the table | 0.657 ± 0.055 | 0.711 ± 0.056 | 0.921 | 7.5 ± 0.2 |
| rows not normalized | 0.658 ± 0.041 | 0.682 ± 0.052 | 0.903 | 6.6 ± 0.2 |
| write not normalized | 0.617 ± 0.057 | 0.681 ± 0.041 | 0.909 | 12.8 ± 1.0 |
| a table each for `a`, `b`, `q`, equal at the start | 0.378 ± 0.046 | 0.588 ± 0.034 | 0.861 | 26.4 ± 1.0 |
| 48 row powers made equal at the start (24) | 0.546 ± 0.037 | 0.510 ± 0.035 | 0.828 | 10.1 ± 0.3 |
| flow for Adam | 0.403 ± 0.044 | 0.490 ± 0.068 | 0.712 | 4.2 ± 0.2 |
| no path past the block (24) | 0.402 ± 0.039 | 0.481 ± 0.044 | 0.783 | 10.0 ± 0.7 |
| `u v / 2` for bounded SiLU (24) | 0.464 ± 0.034 | 0.449 ± 0.036 | 0.798 | 6.9 ± 0.2 |
| even half of SiLU alone (24) | 0.423 ± 0.035 | 0.423 ± 0.048 | 0.751 | 8.1 ± 0.3 |
| free functions, no rows, no path | 0.260 ± 0.033 | 0.410 ± 0.045 | 0.781 | 30.2 ± 0.8 |
| same table, other `Up` and `Down` | 0.328 ± 0.051 | 0.290 ± 0.058 | 0.722 | 7.4 ± 0.3 |
| same `Up` and `Down`, other table | 0.115 ± 0.040 | −0.022 ± 0.051 | 0.456 | 7.8 ± 0.5 |

Decay does nothing and the order of the batches little. Flow, no path, `u v / 2`, the even half and free functions each change the strengths by about the same large amount (0.41 to 0.49, errors 0.04 to 0.07); these networks do not order them.

*Row powers.* Evening them moves the unit rows by about 4.5% of their length (the review's count) and replaces half of the winners; a random change of the same size that keeps the powers replaces one in twenty. So it is the powers. On the card the review had the same two numbers with 24 other seeds: 0.516 ± 0.039 and 0.946 ± 0.023.

*Few waves.* A table each for `a`, `b` and `q` leaves 26 effective waves and free functions 30, the shared table 7.6, so the shared table is what thins them. The norm of the rows is not: without it 6.6 are left. The size of the start matters as much and has to be the same in such a comparison:
free functions end with 12.8 from the small start and 25 to 31 from the real one, tied rows with 1.2 and 6.5.

*Rungs 6 and 7 cannot be judged.* Under flow on the whole table the path past the block, which starts by
answering `a` (`⟨r_a, r_a⟩ = 128`, first loss about 126), holds 10 of 12 and 7 of 12 networks at a loss of about 4.7, just
above `ln 97 = 4.57`, for the whole run. It is not the stride rule: with a floor of 0.1% under the stride 23 of these 24 runs
come out the same to the last digit. Flow on half of the table gets through (12 of 12), and so does Adam on the whole
table (12 of 12).

## 8. The predictions

| | foretold | seen | held |
|---|---|---|---|
| 1 | closed form right to 0.1% | under 0.1% on 40 random starts | yes |
| 2 | 90% of units on the least `T` at 0.05 | 0.88 (0.85 to 0.96), under 0.90 in 4 of 6 networks | no |
| 3 | 40 waves held, at most 3 main | 42 to 46 held, 4 to 10 main | partly |
| 4 | under half at the real size | 0.72 to 0.79 | no |
| 5 | tied, small: at most 20 waves, race 0.90, closed form under 0.75 | 1 to 3 waves, race 1.000, closed form 0.90 | partly |
| 6 | race 0.65 to 0.80, drive and row power about 0.6 | 0.720, 0.567, **0.853** | partly |
| 7 | no single change keeps over 0.70; optimizer and tied rows matter most | decay 1.00, batches 0.85; the large changes are not told apart | partly |
| 8 | corrected count at least 0.85 | median 0.851 | as a number; it is the row power's (0.853) |
| 9 | table alone 0.45, units alone at most 0.25 | 0.33, 0.12 | partly |
| 10 | even powers: 5 to 8 main, under 0.35 kept, no score over 0.65 | 6, 0.55; 0.66 the Adam race, 0.73 `S_k` from (5) | no |
| 11 | `S_k` at least 0.88 | 0.846 | no |
| 12 | even powers: `S_k` 0.70, drive at most 0.65 | 0.58, 0.54 (24) | partly |
| 13 | self copy 0.60 to 0.66 in the real network, 0.45 to 0.55 in the three others | 0.645 (200); 0.508, 0.488, 0.473 | yes |
| 14 | even half alone: `T` without row power 0.66, drive 0.65 | 0.626, 0.616 | **no** |
| 15 | after 100 updates `ŵ` with itself 0.3 to 0.7 in the real network, 0.8 in the others; with `−û` 0.5, under 0.15 | 0.77 and 0.81 to 0.91; 0.82 and 0.00 | partly: it forgets less than I thought |
| 16 | negated table: real 0.45 ± 0.1, others 0.2 ± 0.1 | 0.50; 0.34, 0.28, 0.28 | yes, but for `u v / 2` |
| 17 | the fit at 0.70 by epoch 12 to 30 | by epoch 3 | sooner |
| 18 | powers kept: 0.9 of the winners, correlation 0.97 | 0.946, 0.988 | yes |
| 19 | from (5): `S` 0.66, `T` 0.65, tied `T` 0.02 above the row power | 0.675, 0.658, 0.030 ± 0.004 | yes |
| 20 | without the path or the odd half `T` from (5) at most 0.62 and 0.05 below the plain one | 0.65, 0.65, 0.61; below by 0.05, 0.04, 0.02 | partly: the sign holds, the size does not |
| 21 | equal powers: `S` from (5) 0.66 | 0.728 ± 0.018 | yes |
| 22 | difference kept 0.60 (0.50 to 0.70), sum kept 0.35 (0.25 to 0.45), paired at least 0.15 | 0.668, 0.352, 0.316 ± 0.042 | yes |
| 23 | without the path no difference, 0 ± 0.1 | −0.017 ± 0.054 | yes |

## 9. Withdrawn after the review

- *"The corrected solution ranks the winners about equally well on every rung, up to the real network"*, and that no step is shown at which it stops. Every such score has `|R_k|` in it and got its 0.85 from the row power.
  With the row power divided out it falls from 0.83 to 0.60, and the step is the path past the block together with SiLU.
- *"Equation (2) mends the closed form."* It lifts the count from 0.764 to the 0.837 of the row power, and foreign matrices get 0.808 of it. It follows the final strengths a little better than the row power does (0.052 ± 0.007 in correlation, not in AUC).
- *"Overlaps of about 9%" as the error of (2).* They add up: (2) holds 45% of the variance of the slopes, and the rows' motion, left out, is as large as what was kept.
- *"41 to 46 waves survive"* against 22.5 in the real network. The first count had no bar, the second one of 0.1%. By the same bar both have 22; by the effective number it is 12.8 against 7.6.
- *The order of the ingredients, "Adam changes the winners most".* Three measures disagree and 12 networks do not order the five large changes.
- *"With the powers equal nothing read from the first weights tells which waves win."* `T` had 0.56 to 0.60 (the review: 0.605 ± 0.023 on 24 others), and (5) has 0.73.
- *"Exactly the main waves of the GPU runs, 12 of 12."* 11 of 12.
- *The guess that the first phases are lost while the path and the odd half cancel.* Now half measured, half refuted: the push `ŵ → −û` is real, needs both, and reading the race after it is better. But the first phases are not all lost
  (the sign of the table matters, 0.50), and without the odd half alone they are no more readable than with it (0.626 against 0.605).

*Where the review is corrected in turn.* It says that removing SiLU brings the solution back. That holds for `u v / 2` in its place, not for its even half: of SiLU both the odd half and the squares `u²`, `v²` are in the way. And that the solution "nearly stops" in the real network holds for the solution read from the first weights as they are;
read from (5) it goes on, at 0.66 to 0.70.

## 10. What it says

- *Derived.* While the logits are small, waves are the only things that grow, each in each unit by itself, in a finite time given by an elliptic integral. Without shared rows each unit picks its own wave.
- *Derived, and shown by intervention.* In the real network a process of first order comes before this race of second order: the path answers `a`, the odd half of SiLU makes `ŵ → −û` the quickest way to unlearn it. What is left to race with is `û₀ − ŵ₀` and `v̂₀`: keep the difference of `Up` and `Down` and the final strengths still correlate at 0.67 with the original's, keep the sum and they do at 0.35.
- *Measured.* The first table and the first `Up` and `Down` decide together: the table alone keeps a correlation of 0.29 with the final strengths, the units alone none. The powers of the rows are a cause: evening them out costs half of the winners, an equal change that keeps them one in twenty.
- *Measured.* With both, `S_k` from (5) orders winners above losers in 87.5% of the pairs on 200 networks and gives a correlation of 0.54 with the final strengths. The self copy, found by the track fit-learned, is most of what (5) adds to the row power.
- *Guess.* What the squares `u²`, `v²` do, and that the rest of the order lies between the waves, which (1) to (5) treat apart; fit-learned has evidence for the second.

## 11. Limits

Twelve networks a rung, 24 or 36 for the comparisons that carry the answer, 200 for the scores of the real network; three or six for the ideal's own check; one width, one modulus, one rate, 200 epochs. Flow here is minibatch
steps along an averaged gradient, not flow in continuous time; only `check` uses the whole table each step. In rung 2 only 3 of 12
networks came under a loss of 0.3, so its winners are the first one to three waves, not the final set. "Free functions" and "flow" change
the speed of learning too, so part of their effect may be the clock. (5) was thought of after the table of the first updates had been read on the same 200 networks, though before any score of it on any network; the two kinds of starts that keep the sum or the difference were foretold and trained after it.
(4) is derived for flow, the networks use Adam. The size of `û*` against `v̂*` in (5) is set to 1 by hand and was not tuned. The self copy and (5) hold for a network with one table for `a`, `b` and `q`.
