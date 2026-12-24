# Why not a list

The network could learn the trained cells of `a / b` one by one. Why do the waves win?
Code: `src/race_memory.rs`, command `memory`. Outputs: `runs/race/memory/` (ignored by git).

## The argument, before any run

One unit of the block adds `u(a) v(b) w(q) / 2` to the logits to second order. On the trained cells it is
paid `Σ u(a) v(b) w(a/b)`, the sum of what it adds to the right answers (a constant in `q` is worth nothing).
Give each of `u, v, w` the norm 1 and ask what the best unit is paid. With `n = 96` numbers and `N` trained cells:

- **A unit for one cell** (`u, v, w` each one number) is paid 1, whatever `N` is.
- **A wave** with matched phases has `u, v, w = √(2/n) cos(...)`; over all `n²` cells it is paid
  `n² (2/n)^{3/2} / 4 = √(n/2) = √48 = 6.93`, and on a random part of `N` cells `N √48 / n² = N / 1330`.
  Every trained cell pays the same wave, so its pay grows with `N`.
- No unit is paid more than `√n` by the whole table (Parseval over the characters), and only a single
  character reaches it: that is why it is a wave and not another function of the group.
- **A shared list**: a unit that serves many cells by chance. On a random table of the same density the best
  one is paid like the norm of a random tensor, `c √(N / n²)` with `c` near 3, never below 1.

So the price of a wave falls under the price of a list near `N = 1330` to `1700`. Below that number a list is
the cheaper answer and nothing pushes the network to the waves.

At the first step the kernel of the network is nearly diagonal in the cells: with random `u, v, w`,
`Σ_i v_i(b) v_i(b') w_i(q) w_i(q')` is `H` on the diagonal and `√H` off it. So the first updates write a list.
A wave appears only when `u`, `v` and `w` of the same unit have moved together: under Adam, whose steps have a fixed
length, the list grows like `t` and the wave like `t³`.

## Predictions, set 1 (written before running `memory prices` and before any curve below `N = 4656` was seen)

1. `prices`, ascent from random units, 5 splits: the best shuffled unit is paid 1.0 for `N ≤ 900` and about 2
   (1.7 to 2.4) at `N = 4656`. The best wave is paid `N / 1330` plus at most 30%.
2. The share of random starts that end as waves is 0 at `N = 466`, half between `N = 1400` and `2000`, and
   above 0.9 at `N = 4656`.
