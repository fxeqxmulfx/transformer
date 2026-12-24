# Groups: give the network another table, and see whether it finds that table's waves

## Question

A network trained on half of `a / b mod 97` stores each number as a few multiplicative characters. If the
cause is the symmetry of the table, then on the table `q = a b⁻¹` of any other group of order 96 the same
network must find that group's own waves (matrix-valued ones when the group does not commute), and on a table
without symmetry none.

## Derived before any run

A unit reads `u(a) + v(b)` and writes `w(q)`. To second order it meets the table in
`T(u, v, w) = Σ_{a,b} u(a) v(b) w(a b⁻¹)`. Put `a = q b`: `T = wᵀ U v` with `U(q, b) = u(q b)`.

1. `|T| ≤ ‖U‖_op ‖v‖ ‖w‖`, and `‖U‖_F² = Σ_{q,b} u(q b)² = 96 ‖u‖²`.
2. `U` commutes with the shifts of `G`, so by Schur it is block-diagonal over the real irreducible
   representations, and in the block of one of real degree `D` every singular value comes `D` times. Hence
   `D ‖U‖_op² ≤ 96 ‖u‖²` for `u` in one block.
3. So the *gain* `T / (‖u‖‖v‖‖w‖)` is at most `√(96 / D)`; it is reached only by `u`, `v`, `w` in one block and by
   a `u` whose matrix there has rank one. Mixing blocks only averages their gains.

`D = 1` (a sign): 9.80. `D = 2` (a cosine wave; a 2 × 2 real matrix): 6.93. `D = 3`: 5.66. `D = 4`: 4.90.
`D = 6`: 4.00. The test `the_gain_of_a_block_is_bounded_by_its_degree` checks the bound, that it is reached and that rank one reaches
it, on every block of five groups. This is why a wave: it is the single unit that a table with symmetry pays best.

It also says when the choice of waves is free. Blocks of the same degree are tied exactly, and only the random start
can break a tie. Blocks of different degree are not tied. So *different waves in each network* should be a property of
the cyclic table, which has 47 tied blocks, and not of training as such.

## Predictions, round one: single units without a network (`groups gains`)

Fit one unit to `T` alone, from Gaussian `u, v, w`, on all cells and on a training half (5 splits × 64 starts).

- G1. On all cells every start ends in one block, share 1.000, with gain `√(96/D)`.
- G2. The random Latin square: its best unit has gain between 3 and 5 on all cells, below the 6.93 of a wave.
- G3. On the training half the best unit of a random Latin square has a gain on the hidden cells that is not above 0.3;
  on the groups the best unit is a wave with a share above 0.8 in one block and at least 80% of its bound on the hidden cells.
- G4. With a share `s` of the answers scrambled a wave keeps the gain `(1 − s)` times its own.
