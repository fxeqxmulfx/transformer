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
code or numbers. Nothing is trained. The two were compared afterwards, line by line, and the answer of both together
stands in [`capri_milli_remove_waves`](../capri_milli_remove_waves#two-programs).

## In short

- **Additive waves at `c`: used, in the three long runs.** After the last block the answer stands in the 9, 11 and 13
  waves that hold 90% of the function of `x`. Fewer are enough: the 4 largest alone leave 96% to 99.9% right.
  Without them 0.5% to 1.5% of the triples are right, with them alone all are, and turned by `x → x + 37` they move
  every answer to `q + 37`. As many characters do none of the three. In `v3` 28 waves do it one block earlier.
- **Characters before the last block: used, in the other four runs, but not in one row.** In `s4` and `s3` the last
  block reads `x` at `b` and at `c`, and either row covers for the other. Turning the characters that hold 99% of `x`
  in both moves 99.8% of the answers or more to `5^k x + c` in the median of 20 shifts. This test was not planned. In
  `s3`, `path0` and `path1` as many waves do much less; in `s4` they do about as much, so there the basis is not shown.
- **A narrow share does not mean use.** After block 3 the function of `x` at `b` stands in 3 to 7 characters in `v3`,
  `path0` and `path1`, and with all of it gone 100.00% of the answers stay right. After block 2 it is 99.99% in `path0`
  and 97.8% in `v3`.
- **In the two runs without hidden pairs** the last row holds 89% of its function of `x` in 32 or 34 characters and 75%
  or 79% in as many waves, and yet the waves carry more of the answer.

Five networks, one run a seed. Of thirteen predictions fixed beforehand three held in full.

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

## What it found

Percent of all triples answered right after a removal and a keep; after a turn, percent that land on the answer the
turn asks for (`5^37 x + c` for characters, `q + 37` for waves). *Lot* is the median of 20 random draws with the least
and the most of them: as many random directions as the chosen components have dimensions, for the turn random phases
scored on a shift named by lot. *Other* is as many components of the other basis. Every untouched network has 100.

| Place | Run | Chosen | Removed | lot | other | Kept alone | lot | other | Turned | lot | other |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c4` | `s4` | 9 waves | 1.5 | 100 [100, 100] | 100 | 100 | 27 [23, 34] | 28 | 100 | 0 [0, 88] | 0 |
| | `s3` | 11 waves | 0.5 | 100 [99.7, 100] | 100 | 100 | 35 [29, 40] | 28 | 100 | 0 [0, 1.0] | 0.1 |
| | `v3` | 13 waves | 1.1 | 100 [99.0, 100] | 100 | 100 | 52 [42, 60] | 38 | 100 | 0 [0, 0.2] | 2.1 |
| | `path0` | 32 characters | 16 | 35 [33, 36] | 5.1 | 98 | 85 [83, 87] | 99.5 | 87 | 0.7 [0.1, 4.6] | 95 |
| | `path1` | 34 characters | 16 | 28 [27, 31] | 3.9 | 99 | 92 [91, 93] | 99.9 | 94 | 1.0 [0.1, 6.8] | 96 |
| `c3` | `s4` | 22 characters | 89 | 99 [98, 99.9] | 94 | 100 | 98 [96, 99.5] | 99.9 | 11 | 0.2 [0, 10] | 6.3 |
| | `s3` | 12 characters | 63 | 96 [91, 98] | 92 | 97 | 63 [57, 72] | 71 | 6.2 | 0.6 [0, 10] | 1.9 |
| | `v3` | 28 waves | 5.7 | 81 [75, 85] | 82 | 100 | 98 [94, 99] | 93 | 100 | 0 [0, 0.1] | 68 |
| | `path0` | 18 characters | 3.4 | 34 [30, 39] | 18 | 80 | 9.7 [8.9, 12] | 16 | 52 | 0.9 [0.3, 2.3] | 8.0 |
| | `path1` | 16 characters | 4.4 | 36 [29, 43] | 21 | 74 | 8.0 [5.9, 9.6] | 12 | 34 | 0.9 [0.4, 5.2] | 4.8 |
| `b3` | `s4` | 23 characters | 89 | 99.7 [98.9, 99.9] | 96 | 100 | 99 [97, 99.9] | 99.9 | 23 | 0.3 [0, 2.6] | 26 |
| | `s3` | 15 characters | 76 | 97 [95, 99] | 95 | 99.9 | 79 [75, 88] | 82 | 6.7 | 0.1 [0, 7.6] | 0.3 |
| | `v3`, `path0`, `path1` | 7, 3, 3 characters | 100 | 100 [100, 100] | 100 | 100 | 100 [100, 100] | 100 | 0 | 0 [0, 0] | 0 |
| `b2` | `s4` | 5 characters | 9.4 | 99 [96, 100] | 95 | 100 | 12 [9.2, 17] | 10 | 46 | 0.3 [0, 2.8] | 0.1 |
| | `s3` | 2 characters | 9.1 | 75 [63, 89] | 62 | 39 | 7.9 [5.6, 9.5] | 7.8 | 0.1 | 0.4 [0, 4.2] | 1.0 |
| | `v3` | 6 characters | 99.4 | 100 [99.8, 100] | 99 | 100 | 98 [97, 99.7] | 100 | 0 | 0 [0, 0] | 0 |
| | `path0` | 3 characters | 100 | 100 [100, 100] | 100 | 100 | 100 [100, 100] | 100 | 0 | 0 [0, 0] | 0 |
| | `path1` | 2 characters | 11 | 90 [68, 99.6] | 65 | 73 | 12 [7.8, 18] | 8.7 | 1.3 | 0.2 [0, 1.3] | 0.6 |

The turn is that by 37. Of 20 random shifts the median lands 100, 100, 100, 91 and 92 at `c4`, 9.4, 7.2, 100, 50 and 45
at `c3`, 22 and 6.7 at `b3` in `s4` and `s3`, and 56, 2.2, 0, 0 and 1.9 at `b2`. Random rotations of the chosen
components land 3.7% at most on a shift named by lot, except 10.0% in one draw at `c3` in `s3`.

The removal of the chosen components by part of the table, with the mean loss and lead of all triples:

| Place, run | Trained on | Held out | Hidden pairs | Loss | Lead |
| --- | ---: | ---: | ---: | ---: | ---: |
| `c4` `s4` / `s3` / `v3` | 1.59 / 0.50 / 1.09 | 1.57 / 0.52 / 1.08 | 0.82 / 0.58 / 0.76 | 3.73 / 5.33 / 4.67 | −1.13 / −3.48 / −2.78 |
| `c4` `path0` / `path1` | 15.97 / 15.93 | 15.58 / 15.24 | – | 3.86 / 4.06 | −2.51 / −2.73 |
| `c3` `s4` / `s3` / `v3` | 89.04 / 63.46 / 5.68 | 88.99 / 63.50 / 5.68 | 89.34 / 60.04 / 5.16 | 0.49 / 2.24 / 5.57 | 6.17 / 1.48 / −3.60 |
| `c3` `path0` / `path1` | 3.40 / 4.43 | 3.36 / 4.43 | – | 14.43 / 13.00 | −13.84 / −12.30 |
| `b3` `s4` / `s3` / `v3` | 89.02 / 76.35 / 100 | 89.02 / 76.30 / 100 | 88.17 / 74.87 / 100 | 0.40 / 1.00 / 0.00 | 4.64 / 3.32 / 13.45 |
| `b2` `s4` / `s3` / `v3` | 9.51 / 8.96 / 99.41 | 9.60 / 8.99 / 99.43 | 7.55 / 11.41 / 98.94 | 6.32 / 8.07 / 0.02 | −5.23 / −7.11 / 12.69 |
| `b2` `path0` / `path1` | 100 / 11.37 | 100 / 11.30 | – | 0.00 / 14.30 | 11.45 / −13.31 |

No part breaks alone: the hidden pairs go with the rest. The untouched leads are 13.9, 14.0, 13.7, 11.5 and 12.3.

**After the last block (`c4`).** By the rule above the three long runs use their 9, 11 and 13 waves, and the basis with
them: as many characters do nothing of the kind. Four waves can go and at least 99.9% stay right, with eight gone 21%,
20% and 62% do; the clock with its noise had said 26%, 24% and 51%. Without the chosen waves 50%, 74%
and 80% of all answers are `c` itself, as if `x` were 0, and the rest scatter: no one sum takes more than 5.9%. (This
text first said that all of them scatter. The program had left out the answer `c`, as the comparison with the first one
showed.) Turned, the network is nearly as sure of the wrong answer as it was of the right one: a margin of 12.7, 13.4
and 12.0. With random phases most answers still agree on one sum, 76% to 89% in the median, but the margin is 1.2 to
1.8. In `path0` and `path1` the chosen characters pass the
three tests of the rule, and as many waves do better in all three. So these runs do not use the *characters* there,
though those hold more of the variance. The largest 8 waves, too, matter more than the largest 8 characters: 80% and
77% right without them, against 92% and 93%.

**After block 3 at `c` (`c3`).** `v3` uses 28 waves here, before its last block. `path0` uses characters: all three
tests, just, and as many waves do much less. In `path1` the turn lands 34%, 45% in the median of 20 shifts, which is
short of the rule.

**After block 3 at `b` (`b3`).** In `v3`, `path0` and `path1` nothing of `x` is read here: without *all* of its
function 100.00% of the answers stay right. In `s4` and `s3` all of it can go and 72% and 57% stay right.

**After block 2 at `b` (`b2`).** `s4`, `s3` and `path1` read `x` here: without it 7% to 10% stay right. In `s4` the
turn lands 46%, 56% in the median of 20 shifts, just short of the rule and just past it. In `s3` and `path1` it does
not land, so it is not shown that the two characters that hold 90% are what is read. They are not all of it: kept alone
they leave 39% and 73%, while in `s3` four characters, 99.5% of the characters' part, leave 99.9%. The wrong answers
say how the two are read. In `s3` they are the characters 23 and 46, and with them alone 26% of the answers are
`13 x + c`. Now `13 = 5^25` and `23 · 25 = 6 · 96 − 1`, so the two characters hardly tell `13 x` from `x`. `v3` and
`path0` do not use this place.

**Again.** Removing the chosen characters after the later writes at `b` too changes at most 0.1 points. Block 3 writes
no copy of them at `b` that `c` could use; the backup is elsewhere, see below. It does write other characters that are
read: kept alone after the later writes too, the chosen ones leave 86% in `s4` and 27% in `s3`, not 100% and 39%.

**Length.** Scaling the row back moves no share by more than 2.3 points. **Before training** no change moves a single
answer: such a network answers `c` whatever `a` and `b` are.

### Outcome of the predictions

| | Held | Failed |
| --- | --- | --- |
| 1 | all | |
| 2 | the waves alone 100%, as many characters 28%, 28%, 38%, random ones 27%, 35% | random ones 52% in `v3`, not 50% |
| 3 | 100% land; random phases | the margin in `v3` is 12.5% down, not 10% |
| 4 | kept alone; the turn of the waves; the turn of the characters in `path1` | 87% land in `path0`, not 90%; the largest 8 waves matter more than 8 characters |
| 5 | `s4`, `s3` | 11.3% in `path1`, not 10%; `v3` and `path0` do not need them at all; as many waves break `s3` and `path1` too, random ones `s3` |
| 6 | `v3`, `path0`, `path1`; controls | 89% and 76% in `s4` and `s3`, not 30% |
| 7 | all of `b3`; the controls | 39% in `s3` and 73% in `path1` at `b2`, not 80% |
| 8 | the last three at `b3`; the lots | 46%, 0.1% and 1.3% at `b2`, 23% and 6.7% at `b3`, not 50% |
| 9 | | in the two runs it applies to, `v3` and `path0`, nothing more breaks |
| 10 | `v3`, `path0`, `path1` | in `s4` the two are level (89.0%), in `s3` `c3` leaves less |
| 11 | all | |
| 12 | 11 of 15 cases that break at all | 11 to 12 points at `b3` in `s4` and `s3` and at `c3` in `s3` and `v3`; the number of directions was not printed |
| 13 | all | |

What failed most is the picture behind 5 to 9, that `c` reads the quotient from `b` in blocks 3 and 4.

### Not planned: both rows at once

At `b3` and `c3` either row covers for the other, so they were changed together, and the chosen characters taken to
hold 90% or 99% in each (`reads.sh`; on the sample). All numbers in percent.

| | `s4` | `s3` | `v3` | `path0` | `path1` |
| --- | ---: | ---: | ---: | ---: | ---: |
| all of `x` removed from both: right | 4.1 | 1.3 | 3.4 | 0.7 | 1.3 |
| characters for 90%, at `b3` / `c3` | 23 / 22 | 15 / 12 | 7 / 37 | 3 / 18 | 3 / 16 |
| turned: land, median of 20 shifts | 99.6 | 72 | 99.9 | 50 | 47 |
| as many waves turned by 37 | 83 | 5.2 | 100 | 8.0 | 5.6 |
| characters for 99% | 40 / 39 | 29 / 24 | 18 / 47 | 8 / 39 | 19 / 40 |
| kept alone: right | 100 | 99 | 100 | 99 | 99 |
| as many random directions kept alone | 100 [99, 100] | 55 [48, 61] | 100 [100, 100] | 66 [59, 71] | 68 [58, 78] |
| turned: land, median and range of 20 shifts | 100 [100, 100] | 100 [99.9, 100] | 100 [100, 100] | 99.9 [98.9, 100] | 99.8 [99.4, 100] |
| as many waves turned by 37 | 99 | 30 | 100 | 68 | 66 |
| random phases, on a shift named by lot | 0.1 [0, 3.3] | 0.8 [0, 5.1] | 0.5 [0, 6.4] | 0.6 [0.3, 2.1] | 0.8 [0.4, 3.8] |

So the last block finds `x` in these two rows, and the rule, applied afterwards, is met: with the characters for 90% in
`s4`, `s3` and `path0`, with those for 99% in `path1`. In `s3`, `path0` and `path1` the characters are the better basis
by far. In `s4` that is not shown: 40 of 48 is hardly a choice, and of the smaller sets the 23 and 22 waves break more
when they go, 26% right against 36%. In `v3` the waves are the better basis, 28 of them at `c`; 47 characters are
nearly all there are.

**The backup.** The rows of `b` that `c` reads in blocks 2, 3 and 4 were also changed at every read, with `b` itself
left alone. Without all of `x` there 3% to 14% stay right: `c` needs `b` for the quotient. In `v3`, where `b2` and `b3`
hardly matter, that is the reading in block 2, of a function of `x` that is 0.5% of the stream: without the characters
for 90%, 4 after block 1, 4% stay right, with them alone 95%, against 99.7% and 6% for as many random directions. But
of the turns by 20 shifts only some land. With the characters for 99% turned, in `v3` the 10 shifts by an even power of
5 land 98% to 99.6% and the 10 by an odd one under 3%; in `path1` 5^32 and 5^64 land 93% and 92%, the other 18 under
8%; in `s3` 5^25 and 5^71 land 97% and 94%, the others under 25%; in `path0` the best is 76%, in `s4` all land 55% to
79%. These are the shifts that leave one large character as it is or nearly so: 48, the sign that tells squares from
the rest, in `v3`, 18 in `path1`, 23 in `s3`. So this character of `x` reaches `c` by another road too, not as a
function of `x` at `b`. From where was not measured. It was noticed after looking. The first program,
which turns the row after block 1 alone, found the same for `v3` when asked: even powers of 5 land, odd ones do not.

## Checks

- The forward pass repeats the accuracies in the README of `capri_milli_bases` to the last digit at `s4` 0, 123,000 and
  441,047, `s3` 396,000 and 441,047, `v3` 40,000 and the end, `path0` and `path1` 30,000 and 100,000, trained, held-out
  and hidden triples apart (`accuracies.sh`). It and the split were written from the CUDA sources. The files of `s4`
  and `s3` have the gains before the offsets, which is taken from `model.rs` of `capri_milli_mixed`.
- Tests compare it, untouched and with a changed row at `b`, at `c` and at both, with an FP64 model written index by
  index. Other tests: all waves and all characters with the function that tells `x = 0` are the same space; keeping
  all, turning by nothing and mixing by the identity change nothing; turning all is a shift of `x`; random spaces take
  the size asked for.
- `capri_milli_v3` did not keep its initial weights. They were drawn again from the seed as its program does. Those of
  seed 0 correlate 0.972 with the run's weights after 1,000 updates, those of seed 1 −0.002.

```sh
cargo test --release      # 1 to 2 minutes
cargo build --release
./accuracies.sh           # arguments of all five: the folders of runs of capri_milli_mixed and capri_milli_v3
./untouched.sh
./changes.sh              # an hour on 3 busy threads, 0.6 GB; a file of runs/ for each network and place
./reads.sh
./compared.sh             # the runs made for the comparison with the first program, 25 minutes
```

The files of `runs/` also hold the doses of 1 to 48 components and all controls at 1 and 4 components.

## What it cannot show

- **More than five runs.** Each network is one run of one seed, and `path0` and `v3` start from the same weights.
- **The scores are one matrix away from `c4`.** There a removal takes the components out of the scores and nothing
  else. That the answer stands in waves is what a clock in the scores means, and the turn follows from the keep.
  The comparison with as many characters is the part that could have gone the other way.
- **What a component does alone.** A changed row is one the network never saw. That an answer breaks shows that the row
  is read, not how. The turn is the stronger test, for it asks for one answer among 97.
- **The rest of the row.** Only functions of `x` (at `c`: at each `c`) were changed. What a row holds of `a` and `b`
  beyond `x` was left in, and part of the quotient does come that way.
- **How the waves are made of the characters.** Before the last block `x` is read in characters in three runs, perhaps
  in `s4` too, and in `s4` and `s3` the answer stands in waves after it. Which weights turn the one into the other was not looked at.
