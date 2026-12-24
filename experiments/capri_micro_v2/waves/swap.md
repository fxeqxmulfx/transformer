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
