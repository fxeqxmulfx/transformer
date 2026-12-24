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
