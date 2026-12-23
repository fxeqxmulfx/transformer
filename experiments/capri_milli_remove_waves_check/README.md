# Which waves and characters do the networks use? An independent check

## Question

[`capri_milli_bases`](../capri_milli_bases) measured where networks trained on `q = (a / b + c) mod 97` keep the
quotient `x = a / b`. At the position of `b` it stands in few multiplicative waves (Dirichlet characters
`exp(2πi k log x / 96)`), at the position of `c`, after the last block, in few additive waves (`exp(2πi k x / 97)`) in
three long runs, and in neither narrowly in two shorter runs that hid no pairs `(x, c)`. Those are shares of variance.
A share does not say that the network reads its answer from there.

Take these components out of the row of a trained network, or keep them alone, or turn them, let the rest of the
network run on the changed row, and see what it answers.

This folder is the second of two experiments on the question, written from the CUDA sources without the first one's
code or numbers. Nothing is trained.

## Method

**Networks.** `s4` and `s3` (`capri_milli_mixed`, seeds 4 and 3) and `v3` (`capri_milli_v3`, seed 0), each after 441,047
updates with 500 pairs `(x, c)` hidden; and as the contrast `path0` and `path1`, seeds 0 and 1 of `capri_milli_v3` after
100,000 updates with no pair hidden. One run a seed. All five answer all 903,264 triples right.

**Places.** `b2`, `b3`: the row at `b` after block 2 or 3, which `c` reads in blocks 3 and 4, or in block 4 alone. `c4`:
the row at `c` after the last block, from which the scores are read by one matrix. `c3`: the row at `c` after block 3,
before the last block.

**The function of `x`.** At `b` the mean of the row over the 96 pairs with the same `x`; at `c` the mean over the 96
triples with the same `x` and `c`; both less the mean over `x` (at `c`: at each `c`). It is a function on 97 numbers
with mean 0, so it lies in a space of 96 dimensions. The 48 waves (a frequency and its mirror counted as one) are a
basis of it, 2 dimensions each. The 48 characters have 95, for the one of `k = 48` is real; the 96th tells `x = 0`,
where every character is 0, from the rest.

**Changes.** The *chosen* components are the largest ones that together hold 90% of what their basis has of the
function; the other basis gets as many. A change adds to each row the change of its function of `x`, and leaves the
rest of the row.

- *Remove*: the chosen components go. *Keep*: all of the function but the chosen ones goes.
- *Turn*: each chosen component is multiplied by the phase that `x → 5^37 x` (characters) or `x → x + 37` (waves) gives
  it. A network that reads `x` there must then answer `5^37 x + c`, or `q + 37`. The triples with `x = 0` are not
  counted for characters.
- *Again*: at `b2`, the change is made after the two later writes too, to the function of `x` as it is then.

**Controls.** As many components of the other basis; as many random directions in the space of functions of `x`; random
directions, one after another, until they hold as much of the function; the row scaled back to its old length after the
change; the weights before training. For the turn: 20 random shifts, random phases, and random rotations of the span of
the chosen components, the last two scored on a shift named by lot beforehand. Every random control is drawn 20
times.

**Read-out.** The share answered right among the trained triples, the held-out ones and those of hidden pairs, and
together; the mean loss; the lead of the right score over the best other one; the margin of the largest score over the
next, whichever they are; and the largest share of answers that is off by one and the same sum, or is `c` plus one and
the same multiple of `x`. The rows with the chosen components are over all 903,264 triples. The doses (1 to 48
components) and the random controls are over a fixed sample of 4,096 triples of each part, weighted by the sizes of
the parts: a standard error of at most 0.6 points on the whole.

## Before any removal

The predictions below were written and committed before any change was made to trained weights. They rest on the
README of `capri_milli_bases` and on `untouched.sh`, which reads the untouched networks:

| | `s4` | `s3` | `v3` | `path0` | `path1` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `b2`: share of the stream that is the function of `x`, % | 6.4 | 11.2 | 3.2 | 4.5 | 19.3 |
| characters / waves for 90% of it | 5 / 41 | 2 / 38 | 6 / 40 | 3 / 37 | 2 / 36 |
| `b3`: share, % | 50.5 | 44.5 | 4.6 | 7.6 | 19.4 |
| characters / waves for 90% | 23 / 42 | 15 / 42 | 7 / 41 | 3 / 40 | 3 / 37 |
| `c4`: share, % | 94.0 | 78.4 | 90.4 | 85.0 | 87.8 |
| characters / waves for 90% | 43 / 9 | 42 / 11 | 42 / 13 | 32 / 41 | 34 / 41 |
| attention that `c` pays to `b` in block 3, by head, % | 31, 42, 0, 46 | 50, 0, 50, 18 | 9, 18, 31, 10 | 3, 14, 1, 1 | 5, 91, 3, 3 |
| in block 4 | 26, 28, 43, 38 | 12, 32, 33, 34 | 3, 15, 6, 7 | 7, 7, 6, 7 | 9, 5, 5, 5 |
| the clock's share of the scores' mean square, % | 96.9 | 92.4 | 91.1 | 18.8 | 20.7 |
| root mean square of the clock / of the rest | 4.51 / 0.81 | 4.66 / 1.34 | 4.05 / 1.26 | 2.99 / 6.23 | 3.27 / 6.40 |
| the clock's waves above 0.1 | 11 | 11 | 14 | most of 48 | most of 48 |

The clock is the mean score of a class by its distance from the answer. All its waves peak at the answer, so without
the rest any one wave would do: the modulus is prime, and a single cosine is largest at distance 0 alone. The rest is
what makes a small lead fail. For a first estimate at `c4` take the clock, change it as the row is changed, and add
independent normal noise of the size of the rest to every score. In % right:

| Estimate from the clock at `c4` | `s4` (9) | `s3` (11) | `v3` (13) | `path0` (32) | `path1` (34) |
| --- | ---: | ---: | ---: | ---: | ---: |
| the 4 largest waves removed | 99.9 | 98.7 | 99.7 | 69 | 68 |
| the 8 largest removed | 26 | 24 | 51 | 46 | 45 |
| the chosen number of waves removed | 8.5 | 0.9 | 2.5 | 3 | 3 |
| as many characters removed | 100 | 99.7 | 100 | 14 | 14 |
| the chosen number of waves kept alone | 100 | 100 | 100 | 75 | 77 |
| as many characters kept alone | 26 | 27 | 33 | 50 | 53 |
| the chosen number of waves turned: on `q + 37` | 100 | 100 | 100 | 79 | 78 |

(In the contrast the chosen ones are characters, 32 and 34; the last two columns are read at 32. The estimate gives the
untouched contrast networks 88% and 90% where they have 100%, so there the rest is no noise.)

### Predictions

*Right* is over all triples, chance is 1.03%.

1. **`c4`, long runs, remove.** Without the chosen 9, 11, 13 waves at most 15% right; without the 4 largest at least
   97%; without as many characters or as many random directions as the chosen waves at least 97%.
2. **`c4`, long runs, keep.** The chosen waves alone: at least 99% right. As many characters alone: at most 50%, as many
   random directions alone: at most 50% in the median.
3. **`c4`, long runs, turn.** At least 99% land on `q + 37`, with the margin of the untouched network to within 10%.
   Random phases still give one sum for most triples, for they turn a function of the distance into another function
   of the distance; but its margin is less than half, and a shift named by lot gets under 5% in the median.
4. **`c4`, contrast.** Neither basis is narrow, so none of it hangs on few components: with 32 or 34 characters kept at
   least 90% right, with as many waves kept at least 70%, and turning lands at least 90% on `5^37 x + c` and at least 70%
   on `q + 37`. The largest 8 characters matter more than the largest 8 waves, against the clock's estimate, because the
   rest of the scores carries the answer.
5. **`b2`, remove.** Without the chosen 2 to 6 characters at most 10% right in `s4`, `s3` and `path1`, at most 50% in `v3`
   and `path0`. As many waves or random directions leave at least 80%.
6. **`b3`, remove.** At most 30% right in `s4` and `s3`, where `c` still attends to `b` in block 4; at least 80% in `v3`,
   `path0` and `path1`, where `c` has read `x` before. As many waves or random directions break less than the
   characters wherever the characters break anything.
7. **`b2` and `b3`, keep.** The chosen characters alone: at least 80% right everywhere. As many waves or random
   directions alone, at `b2`: at most 30% in `s4`, `s3` and `path1`.
8. **`b2`, turn.** At least 50% land on `5^37 x + c` in `s4`, `s3` and `path1`. **`b3`, turn:** at least 50% in `s4` and
   `s3`, at most 20% in the other three. A shift named by lot gets under 5% in the median after random phases or
   rotations.
9. **`b2`, again.** Block 3 at `b` writes the characters anew from what is left of `a` and `b`. If one removal leaves 15%
   right or more, removing them after every later write takes at least 10 points more.
10. **`c3`.** In `s4` and `s3` removing the chosen components at `c3` leaves more right than at `b3`. In `v3`, `path0` and
    `path1` it leaves at most 20%.
11. **Length.** Scaling the row back changes the share right by at most 5 points after any removal at `b`. At `c4` it
    cannot change an answer, only the loss.
12. **Random directions of the same size.** At the chosen dose they take 80 dimensions or more of the 96 and leave what
    removing all of `x` leaves, within 10 points. So a removal of 90% alone cannot tell which basis is read; the same
    number of dimensions, keeping and turning can.
13. **Before training** no change moves the share right by more than 0.5 points, and no turn lands more than 2%.

**When we say "uses".** A network *uses* the chosen components at a place if (a) a turn moves at least half of the
answers to where the shift asks, and more than any of the 20 random phases and the 20 random rotations move to a shift
named by lot; (b) their removal leaves fewer right answers than each of 20 removals of as many random directions; and
(c) keeping them alone leaves more than each of 20 such keeps. If the turn lands under 10%, or the removal leaves more
than 90% right, or random directions do as much, that counts against it, however large the components are. It uses the
*basis* only if as many components of the other one do less in all three.
