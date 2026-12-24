# Does a wave's strength in the number table choose the winners?

## The question

The tracks of S16 seem to contradict each other. The power of a wave in the random table names 43% of the winners
(`equations`, chance 12%), and a wave made 10% stronger there wins 53% of the time (`planting`). But a table put into a
network with another start's `Up` and `Down` keeps an overlap of only 0.14 with its own network (`causes`, 8 networks,
-0.16 to 0.43), and that track concludes that the choice does not lie in a wave that the table holds larger.

## Why there may be no contradiction (derived)

Let y be 1 if a frequency wins and 0 if not, T the table and M the matrices, independent. Two networks that share T
alone have the covariance Var E[y | T]. For any score s of the table, Var E[y | T] ≥ corr(y, s)² Var y. The overlap is a
correlation, so it is at least the *square* of the correlation of the score with the winners. 43% named against 12% by
chance is a correlation of (0.43 - 0.12) / 0.88 = 0.35, and its square is 0.12. So 0.14 is what the strengths
alone give, with next to nothing left for the rest of the table. (The correlations are taken within a network and
averaged, so this holds about, not exactly.)

## Design

`swap`: 24 starts, 1001 to 1024, each table with its own matrices and with those of the next start; trained on half 101
and on the whole table, where the choice of the cells cannot interfere; batches 201, 300 epochs; 96 networks. Seeds 1001 to 1008 on the half
repeat runs of `causes`, so 16 of the 24 are new there. *Foretold* picks the longest waves of the table, 48 counted
twice, as many as there are winners, and is their correlation with the winners.

## Predictions, written before any of these networks was trained

1. On the half: foretold 0.35 to 0.45, and the overlap of runs that share the table alone 0.10 to 0.25; it is within two standard
   errors of the square of foretold, or above.
2. On the whole table the start alone gives 0.84 (`causes`) in place of 0.53. If the leaks of the half only add noise, the table's part grows
   as much: overlap 0.15 to 0.35, foretold 0.40 to 0.55. If instead the strengths decide once nothing interferes, it is 0.6 or more.
   I expect the first.
3. The matrices alone: -0.05 to 0.08 on both.
4. In the mixed networks the lengths of the table that is in them foretell the winners as well as in plain ones, within 0.07;
   those of the start that gave the matrices do not (0 ± 0.07).

If 1 holds and 2's first branch too, both tracks are right: the strengths matter most of all that can be named, and most of the choice
still lies in how the table and the matrices fit together.

## Results

All 96 networks answer the trained cells (4656 of 4656, or one cell short in the mean of the mixed ones). On the half 4257 of 4656 held-out cells are right in the plain
networks and 4103 in the mixed. The 8 plain runs on the half that repeat `causes` have the same winners. Means over the 24 starts, with the
standard error; *other starts* is the same number for runs that share no start; chance by 10,000 permutations.

| cells | compared | value | least and most | other starts | chance |
|---|---|---|---|---|---|
| half | overlap, the table alone shared | 0.240 ± 0.051 | -0.16 to 0.83 | 0.049 | 0.0001 |
| half | overlap, the matrices alone shared | 0.053 ± 0.030 | -0.17 to 0.43 | 0.057 | 0.53 |
| half | foretold by the lengths, plain | 0.368 ± 0.036, squared 0.136 | 0.00 to 0.62 | | |
| half | foretold, mixed, by the table that is in it | 0.375 ± 0.040, squared 0.141 | -0.09 to 0.67 | | |
| half | foretold, mixed, by the matrices' start's table | -0.006 ± 0.028 | -0.20 to 0.43 | | |
| whole table | overlap, the table alone shared | 0.246 ± 0.041 | -0.12 to 0.81 | 0.024 | 0.0001 |
| whole table | overlap, the matrices alone shared | -0.004 ± 0.031 | -0.19 to 0.38 | 0.035 | 0.90 |
| whole table | foretold by the lengths, plain | 0.455 ± 0.034, squared 0.207 | 0.16 to 0.81 | | |
| whole table | foretold, mixed, by the table that is in it | 0.364 ± 0.037, squared 0.132 | 0.05 to 0.81 | | |
| whole table | foretold, mixed, by the matrices' start's table | -0.033 ± 0.029 | -0.17 to 0.24 | | |

| prediction | held |
|---|---|
| 1, half: foretold 0.35 to 0.45, overlap 0.10 to 0.25, not below the square | yes: 0.37, 0.24 against 0.14 |
| 2, whole table: overlap 0.15 to 0.35 and foretold 0.40 to 0.55, not 0.6 or more | yes: 0.25 and 0.46. But the reason given, that the table's part grows with the start's, is not seen: 0.24 and 0.25 |
| 3, the matrices alone -0.05 to 0.08 | yes: 0.05 and 0.00 |
| 4, foretold in mixed networks as in plain ones, within 0.07; not by the other start | on the half yes; on the whole table 0.36 against 0.46, no; the second part yes |

So the tracks do not contradict each other. A number table carries about a quarter of the choice into another network, and the strengths of its
waves are at least half of that quarter. Naming 43% of the winners and handing on a seventh of the choice are the same fact. The conclusion of `causes`, that
the choice is not in a wave that the table holds larger, is too strong: that is the one cause that can be named, and planting shows that it
acts. Its other half stands: on the whole table the start decides 0.84 (`causes`), the table alone 0.25 and the matrices alone 0. About 0.6 is
in how the table and the matrices fit together, and no track names what it is there.

## Limits

One half, one batch order, 300 epochs, one shape. Neighbours in the ring share a start, so the 24 pairs are not fully independent. The 0.84 comes from 8
starts and two batch orders, the 0.25 from one batch order. The square is a lower bound for the one score that was tried; that 0.24 lies above
0.14 is two standard errors. Overlaps contain the taste of all networks for 48, 0.02 to 0.06.

## Commands

    B causes train swap runs/race/swap/runs          # 96 networks, 11 minutes beside other work
    B causes read runs/race/swap/all.csv runs/race/swap/runs
    B causes swap runs/race/swap/all.csv

## After the review: the second design, and what I expect of it

A reviewer found that the 48 row powers are nearly all that a table hands on (on halves, 28 networks: powers alone 0.24 ± 0.04, the whole table
0.29 ± 0.04, the directions alone 0.03 ± 0.03), and that "0.6 in the fit" sets 8 starts against 24. Both can be settled on the whole table, where the start decides most.

Take the first weights apart into three independent parts: the *powers* p of the waves in the table, their *directions* d, and the *matrices* M.
What two networks have in common that share a set of parts is the part of the choice that this set decides (its closed variance), so the seven sets give a full account that adds up
to the start: p, d, M, p×d, p×M, d×M, p×d×M. `swap-powers` trains what is missing, all on the whole table in the second batch order (202), 24 starts:
`all-order` the plain start (16 new, 8 from `causes`); `all-powers` the powers of S, the directions of S + 100, the matrices of the next start; `all-fit` the
directions and the matrices of S, the powers of S + 100. 64 networks. Every comparison below shares no batch order.

Measures: winners; winners without 48 (48 wins in half of all networks whatever the start); the units' strength at 1 to 47 without a threshold. Written before training,
"without 48":

1. The start alone over 24 starts: 0.80 ± 0.05 (0.85 on the first 8, which I expect to be lucky); strengths 0.90.
2. The powers alone: 0.21, between 0.13 and 0.29, and within two standard errors of the table alone (0.23). Below 0.10 the reviewer's result does not carry over.
3. The directions alone, and the matrices alone: 0 ± 0.06.
4. Directions and matrices together, with foreign powers: 0.45 to 0.65, that is the start less the powers. Above 0.65 the powers would hardly matter where they
   were changed; below 0.35 the choice would need all three at once.
5. Powers and matrices without the directions: no more than the powers alone, within 0.08.
6. So one interaction holds the rest: d×M is 0.45 to 0.65 and the three others are each below 0.12 in size.
7. A rule from a wave's power to its winning, fitted on 148 other networks, leaves less than 0.08 of what the table hands on over 52 tables.

## A third design, written after the second was read and before its own networks were trained

Prediction 4 failed: directions and matrices under foreign powers keep 0.23, not 0.45 to 0.65. Made up after seeing this: the parts add not in the overlap but in a hidden score.
Wave k wins when p_k + f_k + noise passes a cut (`src/race_causes/score.rs`). On the whole table the shares of the score's variance are then 0.49 (powers), 0.46 (fit) and 0.98 (start), which add up.
A model made after the fact needs a test. `swap-half`: directions and matrices of S, powers of S + 100, half 101, batches 202, 24 networks,
against the networks S of `runs/race/seeds`, which share neither half nor batches. Forecast for the overlap without 48:

- hidden score: 0.18 ± 0.03 (start less table on the half; 0.20 with the powers' share taken from the line);
- overlaps that add up: 0.545 - 0.225 = 0.32.

The measured value will have an error of about 0.04. Below 0.25 is for the hidden score, above for adding overlaps; below 0.10 or above 0.40 is against both. The powers of the stranger
should show as 0.21 ± 0.05.
From the same model, for networks whose 48 powers were made equal, with half and batches kept: overlap 0.49 with the untouched network (`equations` has such networks; I know only that they
"keep about half of their winners", which is this number, so it is a weak test).
