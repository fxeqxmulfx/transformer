# Groups: give the network another table, and see whether it finds that table's waves

## Question

A network trained on half of `a / b mod 97` stores each number as a few multiplicative characters. If the
cause is the symmetry of the table, then on the table `q = a b⁻¹` of any other group of order 96 the same
network must find that group's own waves (matrix-valued ones when the group does not commute), and on a table
without symmetry none.

*Corrected after a review. The answer is in the section "What this says about the question", the withdrawn claims in "Withdrawn". The predictions stand as they were committed.*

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
it, on every block of five groups.

What this says and what it does not. The coupling splits into the blocks, and in each one the best units have rank one. It does not say that the best-paid unit wins:
on `ℤ/96` that is the sign, and a network is made of cosines. Single units grown on `T` end in one block and at its bound (round one, 100%): *waves are the places where a unit's growth can end.*

Blocks of the same degree are tied exactly on the whole table. On the half that a network sees they are not: the best unit inside a cosine's block has 7.09
[6.96, 7.23] over the 47 cosines and 3 splits (`groups ties 1,2,3 4 renamed`), a spread of 4%, and the sign 9.80 on every half.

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

The first version said here that a wave gives way to memory where `(1 − s) √(96/D)` falls to 3.8, near `s = 0.45`. That is withdrawn: see round three, where the shares in between were run.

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

## Results of round two (3 networks a table, 4 for triples and isotope; 500 epochs; medians, ranges in brackets)

Commands: `groups tables DIR`; `train 128 1 128 runs/race/groups/NAME SEEDS 500 0.001:0.01:1e-8 --bound 6 --save-at 0,50,100,200,300,500 --table DIR/NAME.txt`;
`groups read READ.csv BLOCKS.csv FILE... --bound 6`; `groups summary 500 READ.csv BLOCKS.csv`. *Share*: of a unit's power in its best block, by strength.
*Other*: the same blocks under 20 random namings. *Characters*: the multiplicative characters of 97. At epoch 0 every table reads as its control.

| table | held-out right | rows fill, own | other | characters | unit share, own | other | one block in 3 roles (other) | alignment |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| elementary | 1.000 [1.000, 1.000] | 23.4 [23.2, 24.6] | 90.9 | 92.1 | 0.85 | 0.09 | 0.93 (0.32) | 0.98 |
| two-cyclic | 0.996 [0.991, 0.999] | 23.4 [22.6, 23.5] | 91.8 | 91.8 | 0.83 | 0.09 | 0.92 (0.15) | 0.98 |
| renamed | 0.987 [0.982, 0.999] | 24.8 [23.9, 24.8] | 92.2 | 92.3 | 0.82 | 0.09 | 0.92 (0.08) | 0.97 |
| dihedral | 0.957 [0.949, 0.961] | 35.2 [33.5, 37.6] | 93.8 | 92.5 | 0.77 | 0.12 | 0.91 (0.16) | 0.95 |
| matrices | 0.566 [0.301, 0.611] | 44.4 [37.0, 59.8] | 94.5 | 92.9 | 0.73 | 0.21 | 0.90 (0.24) | 0.86 |
| scrambled-10 | 0.514 [0.433, 0.572] | 38.1 [35.8, 42.0] | 93.0 | own | 0.57 | 0.09 | 0.79 (0.05) | 0.95 |
| isotope | 0.203 [0.120, 0.233] | 81.7 [79.5, 82.1] a naming | 93.6 | 93.7 | 0.48 | 0.09 | 0.70 (0.00) | 0.95 |
| scrambled-20 | 0.169 [0.153, 0.191] | 47.7 [47.3, 51.3] | 93.5 | own | 0.44 | 0.09 | 0.63 (0.03) | 0.94 |
| triples | 0.114 [0.088, 0.120] | 61.3 [55.6, 61.8] | 94.8 | 93.6 | 0.65 | 0.38 | 0.89 (0.84) | 0.72 |
| scrambled-40 | 0.013 [0.012, 0.018] | 86.3 [84.4, 86.9] | 94.0 | own | 0.16 | 0.09 | 0.30 (0.01) | 0.87 |
| scrambled-60 | 0.013 [0.011, 0.013] | 93.1 [93.0, 93.8] | 93.9 | own | 0.10 | 0.09 | 0.06 (0.00) | 0.69 |
| latin | 0.002 [0.002, 0.003] | no group | 93.9 | 94.1 | no group | 0.09 | | |

The control in the column *one block in 3 roles* was wrong in the first version: it cubed the shares of the blocks, but a unit that holds one sign has the same function in all three roles under
any naming, and a large block is the largest by its size. It is now the same units under the 20 random namings (every other number of the re-read files is unchanged). So 0.89 on triples is no evidence,
and 0.93 on elementary is weaker than it looked.

Every network answers its training half (at least 4638 of 4656). The random square is learned by heart: its units have gain 1.85 on the trained cells and
0.01 on the hidden ones, against 5.50 and 5.31 on renamed. That it does not generalize says nothing by itself: no short rule gives the hidden cells of a random square (a row and a column still allow about 24 answers in each).

**Which degrees win.** Share of the strength by degree, against the share of *free units* that end there (`groups gains … 100`, 300 starts a table, no network and
no parameter to fit), against the share of the dimensions, and against the *copies*: dimension over degree, how often the representation comes among the functions on the group. Means over the networks.

| table | degree | dimensions | copies | free units, half | networks |
| --- | --- | --- | --- | --- | --- |
| elementary | 1 | 0.33 | 0.49 | 0.66 | 0.54 [0.47, 0.59] |
| two-cyclic | 1 | 0.03 | 0.06 | 0.10 | 0.17 [0.14, 0.19] |
| dihedral | 1 | 0.03 | 0.06 | 0.09 | 0.13 [0.08, 0.16] |
| renamed | 1 | 0.01 | 0.02 | 0.02 | 0.02 [0.00, 0.07] |
| matrices | 1 / 2 / 3 / 4 | 0.03 / 0.08 / 0.38 / 0.51 | 0.10 / 0.13 / 0.39 / 0.39 | 0.09 / 0.16 / 0.43 / 0.32 | 0.08 / 0.22 / 0.37 / 0.33 |
| triples | 1 / 2 / 3 / 6 | 0.01 / 0.04 / 0.19 / 0.76 | 0.05 / 0.10 / 0.29 / 0.57 | 0.04 / 0.10 / 0.28 / 0.58 | 0.07 / 0.13 / 0.23 / 0.57 |

Mean absolute error over the 16 entries, of which 10 are independent: 0.045 for the free units, 0.047 for the copies, 0.105 for the dimensions. So a plain count does as well as the simulation, and both lie outside
the range of the networks on two-cyclic (0.17 against 0.10 and 0.06); on elementary the count lies inside it and the simulation above it. The comparison was thought of after the results of N5.

**Matrix waves.** Effective rank of the units' matrices, epoch 0 → 500: dihedral 1.24 → 1.03, matrices 1.95 → 1.16, triples 2.93 → 1.57. It falls
in every one of the 10 networks. Rank one is what the bound asks for.

**Coset first.** Hidden cells with the right coset of the kernel of the smaller blocks, then with the right answer: triples at 500
epochs 0.53 and 0.11 (4 networks: 0.50/0.09, 0.53/0.11, 0.63/0.12, 0.27/0.09; chance 0.042 and 0.010); elementary at 100 epochs 0.45/0.08, 0.38/0.05, 0.24/0.05
(chance 0.031, 0.010); dihedral at 100 epochs 0.55/0.02, 0.25/0.01, 0.65/0.02 (chance 0.25, 0.010); matrices at 500 epochs 0.78/0.61, 0.69/0.57, 0.50/0.30.

### Predictions against results

| | held | what came out |
| --- | --- | --- |
| N1 | partly | the four fast tables and the four that fail as said; matrices 57%, triples 11%, isotope 20%, scrambled-10 51%, scrambled-20 17% are all lower than predicted at 500 epochs |
| N2 | partly | controls 91–95 and latin as said (participation 45); own waves fill 23–25 on the commutative groups, but 35, 44 and 61 on the others |
| N3 | partly | shares 0.82–0.85 (said ≥ 0.85) and 0.65–0.77 (≥ 0.75); one block in all roles 0.89–0.93 (≥ 0.90); the control is 0.09, but 0.38 on triples, whose blocks are large |
| N4 | partly | alignment 0.97–0.98 on commutative groups, 0.95, 0.86, 0.72 on the others; rank 1.57 on triples, not 1.15 |
| N5 | half | signs take 0.54 on elementary as said; degree 6 takes 0.57 on triples, not ≤ 0.30: the free units had said 0.60 |
| N6 | nearly | a block of degree 3 on triples is main in 75% of the networks (said ≥ 80%), a frequency on renamed in 13% (said 17%); shared main blocks 0.03 against 0.06 [0.00, 0.17] by chance |
| N7 | as worded | rank correlation 0.89 over 12 tables, but five of them are scrambled or random and come last by any measure of noise; over the seven clean group tables 0.68, which seven tables cannot tell from chance. Isotope is fourth by gain and has 0.20 |
| N8 | on triples only | 0.18, 0.22, 0.14 at the first epoch with half of the cosets; matrices 0.78, 0.83; on elementary the saved epochs are too far apart (0.99, 0.49, 0.99) |

### The longer runs (one new network each, seed 12, after the text above was written)

| table | epochs 500 → 1000 → end | rows fill, own | unit share | one block in 3 roles | rank | alignment | gain, hidden cells |
| --- | --- | --- | --- | --- | --- | --- | --- |
| matrices | 0.703 → 0.985 → 0.999 (1500) | 37.1 | 0.90 | 0.98 | 1.07 | 0.91 | 4.65 |
| isotope | 0.208 → 0.818 → 0.988 (1500) | 69.4 a naming | 0.70 | 0.84 | 1 | 0.94 | 4.01 |
| triples | 0.119 → 0.269 → 0.466 (2000) | 61.6 | 0.82 | 0.96 | 1.19 | 0.83 | 2.92 |

L1 holds for matrices (said ≥ 95%) and isotope (≥ 60%) and fails narrowly for triples (said > 50%), which was still rising. So the network does learn
division in a group that does not commute, with matrices of rank one, and it learns a table whose rows, columns and answers are named
by three unrelated permutations, by keeping three sets of waves in one table of numbers. The reviewer trained one more network on each table (seed 21): matrices 0.985 and isotope 0.861 at 1500 epochs, triples 0.858 at 3000.
So triples is learned too, later, and at 1500 epochs isotope has 0.86 to 0.99. This triples network gives the sign and the block of
degree 2 no strength and puts 0.59 on degree 3 at 500 epochs (the four others 0.19–0.31): the shares by degree are averages, not laws for one network.

## Round three: after the review

The reviewer's objections are checked one by one below. The one missing test it names: *a table with a rule but no group*. Without it, "waves come from
the symmetry" is not separated from "waves come when there is a rule to learn". An earlier session wrote the code of `src/race_groups/rules.rs` and was cut off
before any run; it left no prediction. Three tables of the same size and the same kind of rule, each number being a pair:

- `cycles`: `q = (x_a − x_b mod 8, y_a − y_b mod 12)`, the group `ℤ/8 × ℤ/12`: all of the symmetry.
- `twisted`: `q = (x_a − x_b + c(s_a, s_b) mod 16, L(s_a, s_b))`, `c` a random table and `L` a random Latin square of order 6: only the turns of `ℤ/16` are left.
- `squares`: `q = (F(x_a, x_b), G(y_a, y_b))`, `F` and `G` random Latin squares of orders 8 and 12 that no triple of renamings maps to themselves. The hidden cells
  follow from the trained ones as they do on `cycles`, and no symmetry is left.

*Derived.* `T` of a product of two tables is the product of their `T`s. A unit that looks at `x` alone gets `√12 g(F)`, at `y` alone `√8 g(G)`, at both `g(F) g(G)`, `g` being
the gain on the small square. On a group a wave reaches `g(F) = √8`, `g(G) = √12` (signs) or both over `√2`, and looking at both parts costs nothing. On a square
without symmetry `g` stays below the root of the order, so one part alone always pays more than both. On `twisted` the turns still commute with `T`, so by Schur the best
units turn at one frequency along the cycle; how they go over the six values of `s` no symmetry says.

So the claim to test is wider than the first one: *a unit ends where its coupling to the table has a maximum; symmetry makes those maxima waves.*

### Predictions for single units (written before `groups gains` was run on these tables)

- R1. `squares`, all cells: every free unit ends at a unit of `F` alone, of `G` alone, or at a product of both; at least 50% of them see one part alone, against at most
  35% on `cycles` (19% of the dimensions on both).
- R2. `twisted`, all cells: every free unit turns at one frequency (share ≥ 0.99 in one block); the largest gain is between 4.5 and 6.5, below the 6.93 of a wave.
- R3. On a training half the best unit of each split keeps a gain of at least 4 on the hidden cells of `squares` and at least 3 on those of `twisted`.
- R4. Scrambled shares of 45, 50 and 55% on my own tables, after the reviewer's 78, 58 and 21 of 90 were known: 70–95%, 45–80% and 10–40% of the free units end in a wave.

### Results for single units (3 splits × 32 starts a table), and predictions for networks, written before any network was trained on these tables

R1: every end on `squares` is a unit of `F` alone, of `G` alone or a product, as said, but only 40 of 96 (42%) see one part alone, not half. The largest gains: 7.39 and 6.42 for one part, 4.84
for both. R2: every unit on `twisted` turns at one frequency (share above 0.99 in 96 of 96), but the largest gain is 7.46, above my range: at half a turn a step the phases are signs, and a unit that ignores
the cycle has 7.30; the other seven frequencies have 5.6 to 6.0. R3: 6.64 to 6.70 on `squares`, 6.81 to 6.86 on `twisted`. R4: 84, 53 and 31 of 96 at 45, 50 and 55%.

The hidden gain after the growth on a half is 1.58 on `cycles`, 0.64 on `twisted` and 0.17 on `squares`; by the table of round one the last two should learn slowly. So they get 1500 epochs.
3 networks a table.

- W1. Held-out: `cycles` ≥ 95% at 500 epochs; `twisted` 10–60% at 500 and ≥ 80% at 1500; `squares` 2–40% at 500 and ≥ 70% at 1500.
- W2. What the units are, at the last epoch. `cycles`: share ≥ 0.80 in one wave of the group. `twisted`: ≥ 0.75 at one turning frequency, against about 0.2 under random namings. `squares`: ≥ 0.60 of the
  power in functions of one part alone, against ≤ 0.35 on `cycles` and 0.19 by chance, and ≥ 0.50 of the power on one of the 24 best units of `F` and `G`, against ≤ 0.35 when their points are renamed.
- W3. If "a rule" were enough for waves, `squares` would be learned with functions of both parts as `cycles` is; if "symmetry" were needed to learn, it would not be learned. I expect neither.
- W4. Which ones: on `squares` the ends are few and not tied, so two networks share more of them than sets drawn anew do, by at least 0.1; on `cycles` they share what chance gives.
- W5. `scrambled-50`, 3 networks at 500 epochs: units with one block in all roles hold 0.10–0.25 of the strength (the reviewer's three have 0.15 to 0.20), against ≤ 0.02 under random namings.

### Results for the networks (3 a table; medians, ranges in brackets)

Commands: `groups rules`; `groups gains gains-rules.csv 1,2,3 32 cycles twisted squares scrambled-45 scrambled-50 scrambled-55`; `groups ties 1,2,3 24 twisted squares`;
`train 128 1 128 runs/race/groups/NAME 1,2,3 EPOCHS 0.001:0.01:1e-8 --bound 6 --save-at 0,100,200,300,500,1000,1500 --table runs/race/groups/tables/NAME.txt`;
`groups rules-read EPOCH OUT.csv runs/race/groups/NAME/ckpt/*/e*.bin`, and `groups read`, `groups summary` for `cycles` and `scrambled-50`; each with `--bound 6`.

| table | symmetry | held-out, 500 epochs | held-out, last | gain, hidden | what a unit is made of | under random namings |
| --- | --- | --- | --- | --- | --- | --- |
| cycles | all | 1.000 [0.979, 1.000] | the same (500) | 5.57 | 0.84 [0.81, 0.86] of its power in one wave of the group | 0.09 |
| twisted | the turns of `ℤ/16` | 0.15 [0.05, 0.33] | 0.68 [0.41, 0.92] (1500) | 3.12 | 0.81 [0.72, 0.85] at one turning frequency, the same in all roles for 0.95 | 0.21; 0.05 |
| squares | none | 0.03 [0.01, 0.39] | 0.94 [0.78, 1.00] (1500) | 3.65 | 0.90 [0.86, 0.97] in functions of one part alone (`cycles`: 0.26) | 0.19 |

**A rule without symmetry is learned, and without waves.** `squares` has as short a rule as `cycles`, and no renaming but the trivial one maps it to itself. Two of three networks answer 94% or more of its hidden cells and the third 78%, still
rising. What the units are follows the derivation: with one part alone paid best, 0.90 of their power sees one part alone; on `cycles`, where both parts cost nothing, 0.26. On `twisted` the units are waves along the
cycle, the one direction in which the table is symmetric.

**Without symmetry a unit is not one pure thing.** I expected the units of `squares` to sit at the 24 best units of `F` and `G`; they hold only 0.41 [0.38, 0.43] of a unit's power, against 0.24 when the points of `F` and `G` are renamed.
On a group a unit has 0.8 or more in one block. The 24 ends lie close in gain (2.13 to 1.94 and 2.27 to 1.98) and are not orthogonal, 8 of them in 7 dimensions and 16 in 11, while on a group no two blocks meet in `T`. I take that
for the reason, but did not test it.

| | held | what came out |
| --- | --- | --- |
| R1 | partly | every end is of one part or a product; one part alone in 42% (said ≥ 50%), 26% on `cycles` (said ≤ 35%) |
| R2 | partly | one frequency in 96 of 96; largest gain 7.46, not 4.5 to 6.5 |
| R3 | yes | 6.64 to 6.70 and 6.81 to 6.86 |
| R4 | yes | 88, 55 and 32% |
| W1 | partly | `cycles` as said; `twisted` 0.92, 0.68, 0.41 at 1500 epochs (said ≥ 0.80) and at 500 one of three below 0.10; `squares` as said at 1500, one of three below 0.02 at 500 |
| W2 | partly | the shares on all three tables as said (one network of `twisted` at 0.72); the best units of `F` and `G` hold 0.41, not ≥ 0.50 |
| W3 | yes | neither: learned, but not as `cycles` is |
| W4 | no | on `squares` two networks share 0.31 of their main units, dealt anew 0.25 [0.18, 0.40]; the correlation of the strengths is 0.42 against 0.18 [0.00, 0.40], just outside. On `cycles` 0.12 against 0.09 [0.03, 0.20], as said |
| W5 | yes | 0.145 [0.143, 0.174] at 50% scrambled, 0.00 under random namings |

### The scrambled tables again

One table for each share; free units on a training half, 96 a table, and networks at 500 epochs. A free unit is a wave with more than half of its power in one block.

| scrambled | free units that are waves | gain fitted: waves | the others | networks: one block in all roles | random namings |
| --- | --- | --- | --- | --- | --- |
| 40% | 93 of 96 | 4.99 | 4.41 | 0.30 [0.29, 0.36] | 0.01 |
| 45% | 84 | 4.75 | 4.29 | 0.28, 0.28 (the reviewer's two networks) | 0.00 |
| 50% | 53 | 4.50 | 4.32 | 0.15 [0.14, 0.17]; the reviewer's three 0.15 to 0.20 | 0.00 |
| 55% | 31 | 4.34 | 4.35 | not run | |
| 60% | 5 | 4.16 | 4.31 | 0.06 [0.05, 0.08] | 0.00 |

Waves fade; there is no step. Free units cross one half between 50 and 55%, and a network at 60% still holds faint waves. The formula `(1 − s) · 6.93` against 3.8 errs on both sides: on the half a wave also fits the noise
(4.99 at 40%, not 4.16), and a unit that memorizes a scrambled table gets 4.3, not the 3.8 of the random square. The measured gains do meet, at 55%. That comparison was made after the results.

## What this says about the question

*Why waves.* Because the table has symmetry, and not because there is a rule to learn, nor because of the numbers or of 97. On seven groups the network finds that group's functions, with unrelated names too, and the characters of 97 are at
the level of chance. With part of the symmetry, waves come along that part. With a rule and no symmetry the network learns the rule, from functions that are not waves of any group and that no unit holds in pure form. The table is
the only thing that was changed (`cycles` had 500 epochs, the others 1500), so the symmetry of the table is the cause of the waves.

What symmetry does (derived): it splits the coupling into blocks that do not meet, and within a block the best units have rank one. So a unit's growth ends in one wave (measured on free units: always, on every group). "The best-paid unit" is not the
reason: the sign of `ℤ/96` is paid 9.80 against 6.93, and it holds 0.00 to 0.07 of the strength.

*Why different ones.* The 47 cosines are tied on the whole table and within 4% on a half, so the table does not choose. What does is seen in other tracks, not here: the start alone settles about half of the
choice, the start and the half together most of it (overlap 0.53 and 0.81), and the half alone nothing. So those 4% do not pick the waves by themselves; the half acts through the start. The sign is not tied, and it is main in 52% of the 200 networks of the shared census at
epoch 300, against 9 to 13% for a cosine of any order (`waves` on seeds 1001 to 1200). Over the groups, the strength by degree goes roughly as the copies of each representation.
On `squares`, where nothing is tied, the three networks agree a little more than chance and no more: exact ties are not needed for networks to differ.

## Withdrawn

- *A wave is the unit that the table pays best.* The sign is paid better and is not what networks are made of. What stands: waves are where a unit's growth ends.
- *Blocks of equal degree are tied, so the start must choose.* The tie is exact only on the whole table, and the half plays a part, through the start. This track varied neither alone.
- *Waves disappear near 45% scrambled, by `(1 − s) · 6.93 ≈ 3.8`; at 60% they are gone.* Free units cross at 50 to 55%, networks fade without a step, and faint waves are left at 60%.
- *Free units predict the kinds of representation better than a count.* Better than dimensions, not better than copies.
- *The hidden gain of free units orders the tables by how well networks generalize, 0.90.* Mostly noise against no noise; 0.68 over the seven clean group tables.
- *Without symmetry the network learns by heart.* True of a square without a rule. With a rule it generalizes.
- The control 0.00 to 0.12 for "one block in three roles", and with it 0.89 on triples as evidence.

The reviewer's numbers were checked on my own tables or by my own code, except the longer runs of seed 21 and the two networks at 45%, which I take from the reviewer's logs, and the overlaps 0.53 and 0.81, which come from other tracks. Nothing in the review was found wrong; in one place it is
milder here: on elementary the count of copies lies inside the range of the networks.

## Limits

- 3 or 4 networks a table; where matrices, triples and isotope end rests on two networks each. With so few, the overlap of the main blocks cannot tell *tied* from *any*.
- `twisted` and `squares` are one table each. Two of the three networks on `twisted` were far from finished at 1500 epochs, and what its units do over the six values of `s` was not looked at.
- `squares` and `cycles` differ in symmetry, and with it in every gain: one part alone pays 7.4 and 6.4 there, 6.9 for a cosine here. The slower learning on `squares` cannot be laid to one of the two.
- The gain is second order and for one unit alone. It says nothing about how many waves are kept, and the free units ignore AdamW, the shared rows and the competition through the loss.
- Blocks of 18 and 36 dimensions hold 38% of any function by chance; on triples read the rank and the alignment, not the share. The fall of the rank on dihedral, 1.24 to 1.03, starts close to 1 and is weak evidence.
- One scrambled table for each share. The best gain on a random square is the best of the starts tried, not a proven maximum.
