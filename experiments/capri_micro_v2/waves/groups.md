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

## Result of round one (single units, no network; 3 splits × 32 starts for each table)

`groups gains runs/race/groups/gains.csv 1,2,3 32 NAME...`. I had seen a trial of 6 starts on three tables, after the predictions were committed.

| table | gain of a wave, all cells | half: starts that end in a wave | half: gain fitted | half: gain on the hidden cells | flow, half: hidden |
| --- | --- | --- | --- | --- | --- |
| elementary | 9.80 / 6.93 | 96 of 96 | 8.98 | 8.18 | 3.66 |
| dihedral | 9.80 / 6.93 | 96 | 7.61 | 6.38 | 2.22 |
| division | 9.80 / 6.93 | 96 | 7.36 | 6.21 | 2.04 |
| isotope | 9.80 / 6.93 | 96 | 7.44 | 6.31 | 1.87 |
| two-cyclic | 9.80 / 6.93 | 96 | 7.50 | 6.35 | 1.65 |
| matrices | 9.80 to 4.90 | 96 | 6.62 | 4.98 | 1.40 |
| scrambled-10 | 8.87 / 6.33 | 96 | 6.73 | 5.52 | 1.18 |
| triples | 9.80 to 4.00 | 96 | 5.66 | 3.57 | 0.84 |
| scrambled-20 | 7.89 / 5.70 | 96 | 6.15 | 4.77 | 0.56 |
| scrambled-40 | 5.97 / 4.46 | 93 | 4.98 | 3.11 | 0.12 |
| scrambled-60 | 4.13 / 3.33 | 0 | 4.30 | 0.04 | 0.02 |
| latin | best 2.64 | none to end in | 3.83 | 0.04 | 0.03 |

G1 holds. G2 fails in number, in favour of the waves: the best unit of the random square has 2.65 to 2.70, not 3 to
5. G3 holds for the best unit of each split; over all units the blocks of degree 6 keep only 61% on the hidden
cells, not 80%. G4 holds at 10% and 20% (0.913, 0.823 of a cosine's gain) and drifts up by the fit to the noise at 40% and 60%.

So the choice between a wave and memory is a comparison of two numbers: `(1 − s) √(96/D)` for the wave and about 3.8, the
gain of a unit fitted to a random half, for memory. They cross near `s = 0.45`.

## Predictions, round two: the networks (written before any network on these tables was read)

12 tables × 4 seeds × 500 epochs. Held-out accuracy is over the hidden cells with `a ≠ 0`, for the scrambled tables over those
whose answer was not scrambled. *Filled* is the number of dimensions, of 95, over which the rows' power is spread, counted by blocks
(`Basis::filled`); its control is the same basis under 20 random namings.

- N1. Held-out at 500 epochs, medians: renamed, two-cyclic, elementary, dihedral, matrices ≥ 90%; triples 50–95%;
  isotope 30–90% (its rows must carry three namings at once); scrambled-10 ≥ 85%, scrambled-20 40–90%, scrambled-40 < 20%, scrambled-60 < 4%;
  latin < 5% (chance about 1–4%).
- N2. Rows: filled 12–30 in the group's own waves; ≥ 85 under other namings and in the characters of 97. Latin:
  ≥ 85 in the characters, and a participation ratio ≥ 40 against ≤ 25 for the learned groups.
- N3. Units: ≥ 85% of a unit's power in one own block on commutative groups, ≥ 75% on the others, ≤ 20% in the control;
  the three roles share the block in ≥ 90% of the strength.
- N4. Alignment ≥ 0.95. Rank ≤ 1.15 on triples (a Gaussian matrix has about 1.6 at degree 3 and more at 6).
- N5. The gain ranks the blocks. On elementary the 31 signs take ≥ 50% of the strength (33% of the dimensions; 64% of the free units).
  On triples the blocks of degree 6 take ≤ 30% (76% of the dimensions, 60% of the free units), those of degree 3 ≥ 50%.
- N6. Which waves: on triples each of the two blocks of degree 3 is main in ≥ 80% of the networks, whereas on renamed a frequency is main in
  about 8 of 48 = 17%, and two networks share no more than chance.
- N7. The last column of the table above orders the tables by held-out accuracy: rank correlation ≥ 0.8 over the 12 (isotope is the likely exception).

Added before any network was read (all N1–N7 stand as written). The blocks below the largest degree cannot tell all elements apart:
on triples they are trivial on a normal subgroup of 4 elements, on matrices on one of 2, on elementary (the signs alone)
on one of 3 (test `the_blocks_of_small_degree_see_a_quotient`). Those blocks have the larger gains, so:

- N8. The coset of the answer comes before the answer. At the first saved epoch at which at least half of the hidden cells get the
  right coset, the share of those that are also fully right is ≤ 0.6 on triples, ≤ 0.7 on matrices, ≤ 0.6 on elementary
  (chance 0.25, 0.5, 0.33). On triples this makes N5's 30% for degree 6 a doubtful number: without degree 6 no answer is complete.

Written after the last lines of the training logs were seen (held-out counts at 500 epochs: triples 10–13%, isotope 13–24%, matrices
31–61%), before any waves on those tables were read:

- L1. Longer runs on new seeds: matrices reaches ≥ 95% by 1500 epochs, isotope ≥ 60% by 1500, and triples passes 50% by 2000 epochs,
  because the wave of degree 6 still beats memory on half of the table (4.95 against 3.83 for one unit), if by less.
