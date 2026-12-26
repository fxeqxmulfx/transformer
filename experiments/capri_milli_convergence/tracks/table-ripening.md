# What about the table changes with its age?

## Design, first part: reading (written before any table was read)

The table of the pairs is the part `pairs` of `spectral.rs`: the mean of the scores over `(a, b)` of one `x = a / b`, less every
function of two of `x`, `c`, `q`, their sums and their differences. On the waves `e^(2πi (j x + k c + l q) / 97)` it is all
those that are of none of the other terms. `why table-ripening read` reads of it, at one model:

- the share of its power at the five strongest frequencies of the clock's shape, along `x`, along `c` and along `q`, and the
  share by how many of the three are among the five (chance: 10.4% along each axis, 0.11% for all three);
- how many frequencies along each axis, how many characters of `x`, and how many directions of each of its three
  unfoldings share its power (`1 / Σ p²`);
- its size and its lift of the answer on the pairs trained on and on the hidden ones, and its cosine with the table 10,000 updates before.

Models: the cohort `runs/why/cohort/s100` to `s131`, every 10,000 updates from 40,000 to 160,000, as far as they are there. The age
of a table is counted back from the switch: the first report with 10% of the hidden pairs right.

**Predictions.** Between 40,000 and 5,000 updates before the switch, in the middle over the seeds:

1. The table gathers in the clock's frequencies along `x` and `c` too, not only along `q`: each share grows by a factor of 1.5 or more.
2. The part with all three among the five grows by a factor of 3 or more.
3. The rank of the unfolding by `x` falls, by 10% or more.
4. The cosine with the table 10,000 updates before does not rise by more than 0.05: the table is not freezing.

The candidate that the second part turns into a table by hand is the reading that (a) moves in one direction in at least 80% of
the seeds and (b) foretells the remaining wait best over the seeds, by the rank correlation at a fixed update, with the clock's own share as the
one to beat.

## Design, second part: does it hold in a new seed? (written before any refit)

The cohort's seed 107 switches at 135,750: early is its model of 110,000 (it waits 25,750 there), late that of 130,000 (5,750).
`refit` trains a model for 10,000 updates as `cause refit` does to give its own scores with another table in place of its own, and
`recipe --from` trains it on with the seed's own batches until half of the hidden pairs are right. The wait is the time to 10%.

**Predictions.** The early model refitted to its own scores waits 20,000 to 29,000; with the late table 5,000 to 11,000.
If the second waits more than 15,000, the finding of `s4` and `s3` does not carry over and everything below has to start there.
