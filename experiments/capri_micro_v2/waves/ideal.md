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
