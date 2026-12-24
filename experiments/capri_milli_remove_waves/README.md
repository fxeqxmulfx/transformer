# Take the waves out: does the network still add?

## Question

[`capri_milli_bases`](../capri_milli_bases) read the stream of networks trained on `q = (a / b + c) mod 97`. At the
position of `b` the quotient `x = a / b` stands in Dirichlet characters, `χ(x) = exp(2πi k log x / 96)`; at the position
of `c`, in the three long runs, it ends in additive waves, `ψ(x) = exp(2πi k x / 97)`. Those are shares of the stream's
variance. A component can be large and never be read.

So take the components out and let the rest of the network run on what is left. Does the answer break? And if they are
not taken out but turned, so that they say `x + d` in the place of `x`, does the network answer `q + d`?

Nothing is trained here. Each run below is one seed.

## What is done to the stream

**The function.** At the position of `b`, after a given write, the mean of the rows over all pairs with the same `x` is a
function of `x`. At the position of `c` the mean over the 96 triples with the same `(x, c)` is, at each `c`, a function
of `x`. The change of a row depends on this mean alone, and the rest of the row stays as it is.

**The components.** Every function of `x` with mean 0 is a sum of 48 waves, or of 48 characters and one more function,
the contrast of its value at 0 with the mean of the others: a character is 0 at 0 and cannot say that `x` is 0. *The
chosen components* are the largest at that place that together hold 90% of the function.

- **Remove**: the chosen components are subtracted.
- **Keep**: all others are subtracted; with characters the contrast at 0 stays.
- **Turn**: each chosen character is multiplied by `χ(u)`, or each wave by `ψ(d)`. For these components this is the
  function at `u x`, or at `x + d`. A network that reads its answer from them answers `u x + c`, or `q + d`. The shifts
  are `u = 5, 23, 60` and `d = 1, 17, 40`.

**The places.** Two writes a block, attention and feed-forward. `b2`, `b4`, `b6`: at `b` after blocks 1, 2 and 3; what
block 4 leaves there is read by nobody. `c6`: at `c` after block 3. `c7`, `c8`: after the attention and after the
feed-forward of block 4; the scores are read off `c8`. `s6`: the function of the other summand `c` at `c` after block 3.

**The controls.**

1. As many components of the other basis, its largest.
2. Random directions in the 96-dimensional space of the functions of `x`, as many as the chosen components have.
3. Random directions that hold as much variance as the chosen: by taking more of them (*same variance*), and by leaning
   as many towards the function's largest principal directions (*same number and variance*). The second lies close to the
   chosen space wherever the chosen components are the principal directions, and then it is no control; *overlap* is the
   share of it that lies in the chosen space, on the mean over the draws.
4. The same removal with every row scaled back to its old size.
5. The weights before training.
6. For turns: a random phase for each component, and a random rotation of the space that the chosen components span.

Each random control is drawn 20 times and run on a fixed sample of 8 of the 97 values of `c`, 74,496 triples; at `b2` and
`b4`, where a run is longer, of 4. So are the turns of the other basis, of all components, and the sweeps over their
number. All else is over all 903,264 triples.

**The backups.** A place is changed once, so later writes can bring the components back. In *every later write* the same
components are removed again after each later write at that position, from the function as the changed network then has
it. For the places at `b` a further line also removes them at `c` after each of its first six writes.

## Predictions

Written and committed before any change was run on trained weights. The untouched networks were read first, and the
numbers here come from them.

**What counts as use.** I will say that a network *uses* the chosen components at a place only if removing them leaves
at least 10 points fewer right than the worst of the 20 draws of the same number *and* fewer than the same number of the other
basis; or if turning them puts more than half of the answers on the shifted answer, while neither the other basis, turned
in the same number, nor a random rotation does. **Against use** counts: a removal within the range of its random controls;
answers that stay right when the chosen components are turned; the same shift when as many components of the other basis
are turned. Turning *all* components of either basis only renames `x`. That shows that the place is read, and nothing
about the basis.

**The clock's forecast.** The clock is the mean score at each distance `t = q − (x + c)` of a class from the right answer.
The scores are linear in the last row, so removing the wave `k` of `x` there takes the wave `k` out of the clock. That
gives a lead, the clock at 0 less its largest value elsewhere, before the network is run. If each triple's own lead falls
by as much as the clock's, a share of the triples stays right:

| At `c8`, waves removed, largest first | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 16 | only 4 kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s4`, 441,047: the clock's lead | 14.61 | 7.67 | 3.77 | 2.37 | 0.34 | 0.00 | 0.00 | 0.00 | 2.16 |
| triples right, % | 100 | 100 | 100 | 99.94 | 15 | 1.5 | 1.5 | 1.5 | 99.85 |
| `s3`, 441,047: the clock's lead | 15.27 | 7.43 | 5.18 | 1.19 | 0.23 | 0.03 | 0.02 | 0.02 | 4.11 |
| triples right, % | 100 | 99.99 | 99.99 | 46 | 3.9 | 1.8 | 1.7 | 1.7 | 99.97 |
| `v3`, 441,000: the clock's lead | 14.95 | 8.46 | 5.46 | 3.74 | 1.74 | 0.76 | 0.23 | 0.02 | 1.85 |
| triples right, % | 100 | 100 | 100 | 99.95 | 82 | 17 | 1.9 | 0.6 | 86 |

The long runs are `s4`, `s3` and `v3` at their ends; the short runs are the two of `v3` without hidden pairs, seeds 0 and
1, at 100,000 updates. In brackets, how many components are the chosen ones.

1. **`c8`, long runs: the sweep over the number of removed waves follows the table**, within 10 points where the
   forecast is above 95% or below 5%, within 25 points between. Removing the chosen waves (9, 11, 13) leaves at most 5%
   right; keeping only them leaves at least 99.9%.
2. **Its controls**: as many characters removed leave at least 99% right (forecast 100%), as many random directions
   at least 95%.
3. **Turning the chosen waves at `c8` by `d` puts at least 95% of the answers on `q + d`**, among seen, held-out and
   hidden triples alike, with a lead of the target of 10 or more (forecast 12 to 15). A random rotation puts fewer than
   5% there. Random phases are another matter: they leave the scores a function of `q − x − c`, so most answers should go to
   one common distance, but not to the target, and with a smaller lead. As many characters turned leave at least 95%
   right.
4. **`c7`**: in `s4` and `v3`, whose waves already take over there (30 of them for 90%, against 41 characters; 22 against
   38), removing the 8 largest waves does more harm than the 8 largest characters. In `s3` (40 waves, 33 characters)
   the characters do more.
5. **`c6`, long runs**: in `s4` and `s3`, whose `x` is in characters there (22 and 12), removing them leaves less than 50%
   right, and as many waves more than 80%. In `v3` (28 waves, 37 characters) turning the chosen waves moves more than
   80% to `q + d`.
6. **`b6`**: in `s4` and `s3` (23 and 15 characters, half of the stream's variance) removing the chosen characters leaves
   less than 50% right and as many waves more than 80%. Turning them moves between 20% and 80% to `u x + c`, because `c6` has a copy
   of its own that is not turned. In `v3` and the short runs (7, 3 and 3 characters, 5% to 19% of the variance, while `c6` has
   46% to 74%) at least 90% stay right and fewer than 10% move.
7. **Backups**: at `b2` one removal leaves at least 90% right in all five runs, because blocks 2 and 3 write `x` again.
   The chosen characters of `b6` removed there and from all of the first six writes at `c` leave at most 10% right in the long
   runs and at most 50% in the short ones.
8. **The other summand, `s6`**: turning its chosen waves by `d` puts at least 90% on `q + d` in `s4` and `v3` (10 and 14 waves).
   Removing them leaves at most 10% right, and as many characters at least 80%. In the short runs, where neither basis is
   narrow (40 waves, 43 characters), 40 of either do the same harm within 10 points.
9. **Short runs, `c8`**: `x` leans to characters there (32 and 34 against 41 waves), and the clock has 19% and 21% of the scores.
   Removing the 16 largest characters leaves less than half right, the 16 largest waves more than half. The clock's
   forecast says the opposite, 99% and 97% against 8% and 5%; it takes every triple's own part of the scores for untouched, and
   here that part is four fifths of them. Turning the chosen characters moves more than half to `u x + c`, turning as many
   waves less than half to `q + d`.
10. **Around the switch**, with 9, 11 and 13 components as at the end: turning so many waves at `c8` moves fewer than 5% of the seen
    triples before the hidden pairs come right (`s4` at 120,000, `s3` at 300,000, `v3` at 172,000) and at least 50% after (127,250,
    307,000, 207,000). Removing them after leaves at most 5% of the hidden triples right but at least 20% of the seen
    ones, which still have their part of a table.
11. **Size restored**: within 2 points of the plain removal in the long runs from `b6` and `c6` on, where 92% to 99% of a
    row's mean square is one and the same row for all triples, so that no removal changes its size much; within 10 points in the short runs.
12. **Before training** (`s4` at 0) every change of the function of `x` leaves 0.7% to 1.4% right and moves the mean lead,
    −127 there, by less than 1%. This one is no forecast: these weights are untrained, and the program was tried out on
    them at `b6` and `c8`.

### Later predictions

Written after the runs at `c8`, `c7`, `c6`, `s6`, `b6`, `b4` and `b2` were in, and committed before their own runs. The runs
showed two things nobody had asked for. In `s4` and `s3` removing even all of the function of `x` at `b6` alone, or at `c6`
alone, leaves 42% to 79% right: each looks like the other's backup. And in `v3` turning the four characters of `b2` moves the
answers together, but to a wrong multiple of `x`: to `12 x + c` for `u = 5`, `50 x + c` for 23 and `47 x + c` for 60 (as
read off the logarithms, 42, 36 and 84). These are the multiples of 6 whose characters 28 and 42 come nearest to those of
`u`, as if `log x` modulo 6 were read from somewhere else.

13. **Both copies at once** (`d6`, the same change at `b6` and at `c6`; `s4` and `s3`): turning the chosen characters puts at least
    90% on `u x + c`, and removing them leaves at most 20% right.
14. **`v3` at `b2` with factors whose logarithms are multiples of 6** (`u = 8, 27, 79`, logarithms 6, 18, 30): turning the
    chosen characters puts at least 40% on `u x + c`, where 5, 23 and 60 put 0.3%.
15. **`c4` in the short runs**, where 7 and 3 characters hold `x`: removing them leaves at most 20% right, and turning them
    moves more than half to `u x + c`.
16. **`c8` in the short runs, 16 components with their own random controls**: the 16 largest waves kept leave more right than
    every one of 20 draws of as many random directions, and the 16 largest characters do not.
