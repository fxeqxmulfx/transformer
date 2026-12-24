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
