# Take the waves out: does the network still add?

## Question

[`capri_milli_bases`](../capri_milli_bases) read the stream of networks trained on `q = (a / b + c) mod 97`. At the
position of `b` the quotient `x = a / b` stands in Dirichlet characters, `χ(x) = exp(2πi k log x / 96)`; at the
position of `c`, in the three long runs, it ends in additive waves, `ψ(x) = exp(2πi k x / 97)`. Those are shares of
the stream's variance. A component can be large and never be read.

So take the components out and let the rest of the network run on what is left. Does the answer break? And if they are
not taken out but turned, so that they say `x + d` in the place of `x`, does the network answer `q + d`?

Nothing is trained here. Each run below is one seed.

## What is done to the stream

**The function.** At the position of `b`, after a given write, the mean of the rows over all pairs with the same `x`
is a function of `x`. At the position of `c` the mean over the 96 triples with the same `(x, c)` is, at each `c`, a
function of `x`. The change of a row depends on this mean alone, and the rest of the row stays as it is.

**The components.** Every function of `x` with mean 0 is a sum of 48 waves, or of 48 characters and one more function,
the contrast of its value at 0 with the mean of the others: a character is 0 at 0 and cannot say that `x` is 0. *The
chosen components* are the largest at that place that together hold 90% of the function.

- **Remove**: the chosen components are subtracted.
- **Keep**: all others are subtracted; with characters the contrast at 0 stays.
- **Turn**: each chosen character is multiplied by `χ(u)`, or each wave by `ψ(d)`. For these components this is the
  function at `u x`, or at `x + d`. A network that reads its answer from them answers `u x + c`, or `q + d`. The
  shifts are `u = 5, 23, 60` and `d = 1, 17, 40`.

**The places.** Two writes a block, attention and feed-forward. `b2`, `b4`, `b6`: at `b` after blocks 1, 2 and 3; what
block 4 leaves there is read by nobody. `c6`: at `c` after block 3. `c7`, `c8`: after the attention and after the
feed-forward of block 4; the scores are read off `c8`. `s6`: the function of the other summand `c` at `c` after block
3.

**The controls.**

1. As many components of the other basis, its largest.
2. Random directions in the 96-dimensional space of the functions of `x`, as many as the chosen components have.
3. Random directions that hold as much variance as the chosen: by taking more of them (*same variance*), and by
   leaning as many towards the function's largest principal directions (*same number and variance*). The second lies
   close to the chosen space wherever the chosen components are the principal directions, and then it is no control;
   *overlap* is the share of it that lies in the chosen space, on the mean over the draws.
4. The same removal with every row scaled back to its old size.
5. The weights before training.
6. For turns: a random phase for each component, and a random rotation of the space that the chosen components span.

Each random control is drawn 20 times and run on a fixed sample of 8 of the 97 values of `c`, 74,496 triples; at `b2`
and `b4`, where a run is longer, of 4. So are the turns of the other basis, of all components, and the sweeps over
their number. All else is over all 903,264 triples.

**The backups.** A place is changed once, so later writes can bring the components back. In *every later write* the
same components are removed again after each later write at that position, from the function as the changed network
then has it. For the places at `b` a further line also removes them at `c` after each of its first six writes. `d6`,
added later, is `b6` and `c6` with the same change at once.

## What it found

`s4` and `s3` are seeds 4 and 3 of `capri_milli_mixed` at 441,047 updates, `v3` is seed 0 of `capri_milli_v3` at
441,000, all three with 500 pairs `(x, c)` hidden: the long runs. `path0` and `path1` are seeds 0 and 1 of
`capri_milli_v3` at 100,000 updates, none hidden: the short runs. Untouched, all five answer every triple.

- **The last block of the three long runs uses additive waves.** Take 9, 11 or 13 of the 48 out of the last row and
  1.6%, 0.5%, 1.1% of the held-out triples stay right; take out as many characters, or as many random directions, and
  at least 99.5% do. Turn those few waves by `d` and every answer, seen, held-out and hidden, becomes `q + d`.
- **A place can hold `x` in characters and not be read.** At `b` after block 3, characters stand out in all five runs.
  In `v3` and the short runs all 48 of them can go and 100.0% stay right.
- **Characters are used on the way, in every run**, though each time at another place. The clearest cases are five of
  them at `b` after block 2 in `s4` and four at `b` after block 1 in `v3`: turning them moves 63% and 90% of the
  answers to `u x + c`, as many turned waves at most 0.4%. (In `v3` only by some factors `u`, see below.)
- **The short runs end in waves too, by use if not by share.** Characters hold more of the variance of their last row,
  yet 16 waves kept leave 89% and 88% right, 16 characters 53% and 55%.

### Main table

Percent of the triples answered right. *Chosen*: the place, the number of components and their share of the function's
variance, over all 97 values of `x`. *Removed*: seen / held-out / hidden; every other cell is of the held-out triples.
*Same number*, *same number and variance*: random directions, the median of 20 draws (least–most), then the overlap
with the chosen space. *Turned*: the share of the answers that land on the shifted one, over three shifts. In the last
column, by the rule fixed before the runs: `R`, use by removal; `T`, use by turning; `r`, use by removal, but the
removal does no more harm than some draw of the same number *and* variance; `–`, neither.

| Run | Chosen | Removed | Other basis removed | Random, same number removed | Random, same number and variance removed | Kept | Random, same number kept | Turned | Other basis turned | Random rotation | Use |
| --- | --- | --- | ---: | --- | --- | ---: | --- | --- | --- | --- | --- |
| `s4` | `c8`, 9 waves, 91% | 1.6 / 1.6 / 0.8 | 100 | 100 (100–100) | 5.9 (5–7), 0.99 | 100 | 27.3 (21–37) | 100 (100–100) | 0.0 (0–1) | 0.9 (0–3) | RT |
| `s3` | `c8`, 11 waves, 90% | 0.5 / 0.5 / 0.6 | 100 | 100 (99.5–100) | 2.5 (2–5), 0.92 | 100 | 33.5 (24–41) | 100 (100–100) | 0.0 (0–1) | 1.4 (0–5) | RT |
| `v3` | `c8`, 13 waves, 92% | 1.1 / 1.1 / 0.8 | 100 | 100 (99.7–100) | 2.9 (2–4), 0.90 | 100 | 50.5 (44–59) | 100 (100–100) | 2.6 (0–11) | 0.8 (0–4) | RT |
| `s4` | `c7`, 30 waves, 90% | 12.1 / 12.1 / 12.3 | 66.0 | 70.4 (61–76) | 16.1 (14–20), 0.69 | 100 | 96.3 (93–98) | 100 (100–100) | 80.3 (60–81) | 1.1 (0–3) | R |
| `s3` | `c7`, 40 waves, 90% | 4.1 / 4.1 / 3.7 | 24.2 | 24.4 (21–29) | 14.1 (10–17), 0.84 | 100 | 100 (99.7–100) | 100 (100–100) | 100 (98–100) | 0.9 (0–2) | R |
| `v3` | `c7`, 22 waves, 90% | 4.2 / 4.2 / 3.4 | 97.1 | 95.6 (91–97) | 13.6 (12–16), 0.73 | 100 | 88.9 (84–94) | 100 (100–100) | 31.4 (29–38) | 0.9 (0–3) | RT |
| `v3` | `c6`, 28 waves, 90% | 5.7 / 5.7 / 5.2 | 82.6 | 81.3 (78–85) | 14.7 (13–18), 0.70 | 100 | 97.3 (96–99) | 100 (100–100) | 66.7 (62–68) | 1.0 (0–3) | R |
| `s4` | `c6`, 22 characters, 88% | 89.0 / 89.0 / 89.3 | 94.0 | 99.3 (97–100) | 86.1 (84–90), 0.66 | 100 | 98.1 (97–99.5) | 14.0 (10–15) | 5.7 (3–6) | 0.1 (0–2) | r |
| `s3` | `c6`, 12 characters, 84% | 63.5 / 63.5 / 60.0 | 91.7 | 95.5 (88–99) | 59.7 (57–65), 0.64 | 97.7 | 62.0 (58–68) | 9.2 (6–9) | 1.6 (1–3) | 0.3 (0–2) | r |
| `s4` | `d6`, 24 characters, 89% | 36.5 / 36.6 / 37.8 | 23.2 | 79.6 (71–82) | 20.4 (15–23), 0.75 | 100 | 78.9 (75–83) | 98.6 (98–99) | 77.5 (77–82) | 0.5 (0–2) | – |
| `s3` | `d6`, 14 characters, 85% | 22.6 / 22.6 / 20.5 | 76.3 | 79.7 (76–86) | 24.2 (21–33), 0.73 | 89.5 | 19.7 (16–30) | 67.4 (64–85) | 5.3 (1–6) | 0.6 (0–2) | rT |
| `s4` | `b4`, 5 characters, 98% | 9.5 / 9.6 / 7.5 | 94.7 | 98.6 (97–99.8) | 8.8 (7–11), 0.79 | 100 | 13.4 (11–18) | 62.6 (47–68) | 0.1 (0–0) | 0.7 (0–2) | rT |
| `s3` | `b4`, 2 characters, 84% | 9.0 / 9.0 / 11.4 | 62.1 | 74.5 (61–87) | 8.4 (4–13), 0.55 | 38.3 | 7.1 (5–13) | 0.3 (0–1) | 0.6 (1–1) | 0.3 (0–2) | r |
| `v3` | `b2`, 4 characters, 92% | 4.4 / 4.5 / 4.0 | 99.8 | 99.8 (99–100) | 6.0 (5–8), 0.80 | 93.8 | 7.0 (3–9) | 0.3 (0–0) | 0.0 (0–0) | 0.0 (0–0) | R |
| `s4` | `s6`, 10 waves, 91% | 14.9 / 14.8 / 12.9 | 100 | 100 (100–100) | 13.2 (7–16), 0.97 | 100 | 34.4 (6–66) | 100 (99.9–100) | 0.0 (0–0) | 0.2 (0–4) | rT |
| `s3` | `s6`, 28 waves, 90% | 2.1 / 2.2 / 2.8 | 72.0 | 77.7 (59–90) | 8.7 (1–21), 0.64 | 100 | 95.2 (76–99.8) | 99.9 (99.9–100) | 44.4 (43–50) | 0.5 (0–3) | rT |
| `v3` | `s6`, 14 waves, 92% | 60.3 / 60.2 / 58.0 | 100 | 100 (99.6–100) | 69.2 (63–74), 0.92 | 100 | 96.2 (74–98) | 86.2 (58–99.7) | 0.0 (0–0) | 0.0 (0–6) | RT |
| `path0` | `c8`, 16 waves, 44% | 28.9 / 28.2 / – | 64.2 | 86.7 (82–89) | 77.1 (75–80), 0.35 | 89.3 | 32.8 (31–37) | 49.3 (45–55) | 23.3 (20–28) | 1.2 (0–2) | RT |
| `path0` | `c8`, 16 characters, 70% | 64.9 / 64.2 / – | 28.2 | 87.8 (86–90) | 52.7 (51–55), 0.62 | 53.1 | 33.2 (30–36) | 22.6 (22–28) | 50.5 (44–58) | 0.8 (0–1) | – |
| `path0` | `c7`, 23 characters, 88% | 3.6 / 3.6 / – | 11.1 | 28.1 (25–33) | 3.1 (3–4), 0.72 | 91.1 | 22.2 (18–27) | 70.2 (70–71) | 16.1 (14–21) | 1.1 (1–2) | rT |
| `path0` | `c6`, 18 characters, 88% | 3.4 / 3.4 / – | 18.3 | 34.7 (30–40) | 3.1 (3–4), 0.66 | 80.0 | 10.8 (9–12) | 48.4 (48–49) | 8.1 (6–8) | 0.8 (0–2) | r |
| `path0` | `c4`, 7 characters, 89% | 2.6 / 2.6 / – | 27.7 | 44.6 (34–62) | 2.1 (2–3), 0.52 | 63.0 | 2.3 (2–3) | 29.1 (29–31) | 1.2 (1–2) | 0.9 (0–3) | r |
| `path0` | `s6`, 40 waves, 90% | 70.4 / 69.9 / – | 74.2 | 73.0 (71–76) | 70.5 (68–73), 0.85 | 100 | 99.8 (99–99.9) | 1.2 (1–1) | 0.6 (1–1) | 0.5 (0–1) | – |
| `path1` | `c8`, 16 waves, 45% | 34.8 / 33.7 / – | 67.9 | 86.8 (83–90) | 77.4 (74–80), 0.36 | 88.2 | 34.1 (30–38) | 44.7 (39–50) | 23.9 (23–24) | 0.8 (0–1) | R |
| `path1` | `c8`, 16 characters, 68% | 69.0 / 67.9 / – | 33.7 | 87.3 (83–90) | 53.5 (50–57), 0.54 | 55.2 | 35.0 (32–39) | 22.3 (21–24) | 43.8 (40–51) | 0.8 (0–1) | – |
| `path1` | `c7`, 24 characters, 88% | 4.2 / 4.1 / – | 11.1 | 21.8 (17–26) | 3.0 (2–4), 0.66 | 90.3 | 22.5 (17–26) | 65.6 (63–67) | 12.4 (11–13) | 1.0 (0–2) | rT |
| `path1` | `c6`, 16 characters, 88% | 4.4 / 4.4 / – | 20.9 | 35.1 (29–39) | 2.9 (2–3), 0.60 | 74.2 | 8.0 (6–11) | 45.0 (43–47) | 6.8 (4–7) | 0.8 (0–2) | r |
| `path1` | `c4`, 3 characters, 95% | 7.9 / 7.9 / – | 74.2 | 89.3 (73–97) | 9.0 (8–11), 0.66 | 99.5 | 9.6 (7–15) | 5.6 (6–8) | 0.2 (0–0) | 0.8 (0–2) | r |
| `path1` | `s6`, 40 waves, 91% | 68.5 / 68.0 / – | 72.0 | 72.3 (68–75) | 69.2 (67–71), 0.85 | 100 | 99.4 (98–99.9) | 1.8 (1–2) | 1.4 (1–2) | 0.6 (0–1) | – |

The rows of `d6` and `c4` and those with 16 components were added after the first results, see the later predictions.
A capital `R` or a `T` speaks for the basis. A small `r` says that the function is read there; that it is read in this
basis it does not show.

### Few waves or few characters

The same numbers of both bases side by side, held-out triples of the sample, percent right with the 4 / 8 / 16
largest.

| Run | Place | Waves kept | Characters kept | Waves removed | Characters removed |
| --- | --- | --- | --- | --- | --- |
| `s4` | `c6` | 94 / 97 / 99 | 99 / 100 / 100 | 100 / 99 / 97 | 98 / 96 / 92 |
| `s4` | `d6` | 71 / 95 / 98 | 18 / 56 / 97 | 99.7 / 92 / 52 | 99.9 / 94 / 63 |
| `s4` | `c7` | 100 / 100 / 100 | 14 / 31 / 60 | 95 / 38 / 17 | 100 / 100 / 100 |
| `s4` | `c8` | 99.8 / 100 / 100 | 4 / 25 / 64 | 100 / 22 / 1 | 100 / 100 / 100 |
| `s3` | `c6` | 57 / 65 / 80 | 63 / 90 / 99.7 | 99.5 / 96 / 87 | 88 / 73 / 64 |
| `s3` | `d6` | 12 / 19 / 43 | 12 / 48 / 98 | 98 / 91 / 68 | 77 / 54 / 23 |
| `s3` | `c7` | 95 / 100 / 100 | 8 / 20 / 61 | 90 / 45 / 9 | 100 / 100 / 99 |
| `s3` | `c8` | 99.8 / 100 / 100 | 7 / 12 / 59 | 99.9 / 20 / 0 | 100 / 100 / 99.8 |
| `v3` | `c6` | 87 / 100 / 100 | 12 / 31 / 73 | 100 / 91 / 9 | 100 / 100 / 99 |
| `v3` | `c7` | 90 / 100 / 100 | 10 / 26 / 48 | 100 / 90 / 5 | 100 / 100 / 99.9 |
| `v3` | `c8` | 95 / 100 / 100 | 7 / 19 / 67 | 100 / 62 / 1 | 100 / 100 / 99.9 |
| `path0` | `c6` | 2 / 5 / 12 | 8 / 23 / 71 | 84 / 62 / 26 | 30 / 11 / 4 |
| `path0` | `c7` | 3 / 7 / 19 | 7 / 21 / 64 | 91 / 66 / 29 | 48 / 21 / 6 |
| `path0` | `c8` | 17 / 54 / 89 | 9 / 20 / 53 | 99 / 80 / 29 | 99 / 93 / 64 |
| `path1` | `c6` | 2 / 4 / 13 | 16 / 34 / 76 | 80 / 50 / 19 | 13 / 8 / 4 |
| `path1` | `c7` | 3 / 4 / 15 | 11 / 26 / 63 | 88 / 65 / 25 | 29 / 15 / 7 |
| `path1` | `c8` | 24 / 61 / 89 | 9 / 22 / 56 | 98 / 76 / 34 | 99 / 92 / 69 |

**In which block does the used basis change?**

- `s4` and `s3`: the attention of block 4 brings `x` over in waves. After it 4 waves of 48 are enough for 100% and
  95%, 4 characters for 14% and 8%. In `s3` this is so although the characters hold more there (33 of them make 90%,
  against 40 waves): the shares put the change one write too late. Before it `s3` reads characters (`d6`); in `s4` the
  characters are sure at `b4` and no longer at `d6`, see the backups.
- `v3`: by block 3. After it (`c6`) 4 waves are enough for 87%, 4 characters for 12%. Before it (`c4`) 19 characters
  taken out do more harm than 19 waves (24% right against 38%), but turned waves move the answers almost as well (72%
  against 83%).
- `path0` and `path1`: in the feed-forward of block 4. Before it 16 characters leave 64% and 63% right and 16 waves
  19% and 15%, after it 53% and 55% against 89% and 88%.

**What the short runs show about shares.** In their last row the 16 largest characters hold 70% and 68% of the
function of `x`, the 16 largest waves 44% and 45%. Removing the waves leaves 28% and 34% right. No draw of as many
random directions is that harmful (82% at the least), and none with the waves' number and variance (74%). Removing the
characters leaves 64% and 68%, *more* than every draw with their number and variance (57% at the most): much of their
variance seems to go into scores that do not decide the answer. `capri_milli_bases` concluded from the shares that the
waves do not take over in these runs. For the last row that is wrong in use, though not complete: with 16 waves kept a
tenth of the answers is lost.

### The road of `x`

At `b` and `c`, characters. A cell reads: the number chosen: right after removing them (after removing as many random
directions), right after removing all 48, share of the answers that a turn puts on `u x + c`.

| Run | `b2` | `b4` | `b6` | `c4` | `c6` |
| --- | --- | --- | --- | --- | --- |
| `s4` | 1: 71.2 (100), 71.3, 0.4 | 5: 9.6 (98.6), 8.2, 62.6 | 23: 89.0 (99.6), 71.7, 21.6 | 2: 93.3 (100), 90.6, 0.1 | 22: 89.0 (99.3), 78.9, 14.0 |
| `s3` | 1: 100 (100), 100, 0.0 | 2: 9.0 (74.5), 6.4, 0.3 | 15: 76.3 (97.2), 57.4, 4.0 | 2: 28.1 (81.8), 25.7, 2.5 | 12: 63.5 (95.5), 42.2, 9.2 |
| `v3` | 4: 4.5 (99.8), 3.5, 0.3 | 6: 99.4 (100), 98.0, 0.0 | 7: 100 (100), 100, 0.0 | 19: 24.3 (89.8), 2.2, 83.0 | 37: 39.1 (45.1), 3.9, 97.7 |
| `path0` | 3: 13.3 (72.0), 14.3, 0.3 | 3: 100 (100), 100, 0.0 | 3: 100 (100), 100, 0.0 | 7: 2.6 (44.6), 2.0, 29.1 | 18: 3.4 (34.7), 0.7, 48.4 |
| `path1` | 2: 36.5 (99.5), 30.0, 0.2 | 2: 11.3 (85.8), 11.3, 2.0 | 3: 100 (100), 100, 0.0 | 3: 7.9 (89.3), 6.3, 5.6 | 16: 4.4 (35.1), 1.1, 45.0 |

`x` leaves the position of `b` after block 1 in `v3` and `path0`, after blocks 1 and 2 in `path1` and after blocks 2
and 3 in `s4` and `s3` (in `s4` a little earlier too). What stands at `b` later is not read for `x`: in `v3` 7
characters hold 81% of that function at `b6`, 4.6% of the stream, and it is a leftover.

**Backups.** In `s4` and `s3` `x` is there twice after block 3, at `b` and at `c`. Without either copy the other keeps
42% to 79% of the answers right, even if all 48 characters go. Without both, 4% and 2% stay right. Turned at one
place, the chosen characters move 4% to 22% of the answers, turned at both 99% and 67%. In `s4` that is no evidence
for characters: 24 waves turned at both places move 77%, and 4 waves kept at both leave 71% right, 4 characters 18%.
In `s3` it is: 14 waves turned move 5%. Whether the components are taken out at `c7` alone or again after the last
write makes a difference of 2 points at most; at `c6` the last block rebuilds some of what was removed (`s4` 89% with
one removal, 70% with two more; `s3` 63% and 57%). Removed at `b6` and from the first six writes at `c`, the chosen
characters leave 16% right in `s4` and 4% or less in the other four runs.

**A turn that goes astray.** In `v3` at `b2`, 58% of the answers went to `12 x + c` when four characters were turned
by `u = 5`, and 0.3% to `5 x + c`. The logarithms are 42 and 1. The four, 28, 42, 16 and 47, differ between the two by
15 to 60 degrees only, but 12 is a square and its logarithm a multiple of 6. So `log x` modulo 6 seemed to reach the
answer by another way, one that the turn left as it was. Factors whose logarithm is a multiple of 6 do not ask it to
change. With them (8, 27, 79) the same turn puts 90% of the answers on `u x + c`, as many waves turned 0% and a random
rotation 1%. This explanation came after the fact, the run with the new factors was then foretold and committed first.
The other places at `b` do not yield to it: at `b2` in `path0`, `path1` and `s4` and at `b4` in `path1` and `s3`,
tried afterwards and without a prediction, these factors put at most 24% on `u x + c`, the median 0% to 3%. There the
removals show that the function of `x` is read, but not that it is read in characters: random directions with as much
variance do as much harm.

### Around the switch

The 9, 11 or 13 largest waves of the last row, as many as at the end, percent of the seen / hidden triples.

| Run, update | Untouched | Removed | Only these waves kept | Turned: on `q + d` |
| --- | --- | --- | --- | --- |
| `s4`, 120000 | 98.0 / 2.8 | 26.6 / 0.4 | 72.4 / 18.8 | 31.9 / 29.1 |
| `s4`, 124000 | 99.4 / 58.8 | 4.4 / 0.6 | 98.8 / 92.8 | 84.3 / 82.6 |
| `s4`, 127250 | 99.8 / 99.2 | 1.7 / 0.6 | 99.9 / 99.7 | 99.7 / 99.6 |
| `s3`, 300000 | 98.5 / 9.8 | 13.8 / 0.9 | 91.2 / 48.9 | 53.9 / 45.8 |
| `s3`, 304000 | 96.2 / 65.7 | 2.6 / 0.4 | 97.3 / 93.2 | 88.7 / 87.2 |
| `s3`, 307000 | 98.7 / 97.8 | 1.4 / 0.8 | 99.4 / 99.3 | 99.5 / 99.5 |
| `v3`, 172000 | 99.8 / 11.9 | 21.2 / 0.9 | 90.3 / 35.8 | 50.6 / 52.1 |
| `v3`, 181000 | 99.8 / 52.1 | 10.0 / 0.9 | 97.5 / 75.9 | 74.4 / 76.3 |
| `v3`, 207000 | 99.9 / 99.1 | 7.3 / 2.2 | 99.8 / 99.5 | 98.0 / 98.2 |

The waves are used before the hidden pairs come right: at 120,000, 300,000 and 172,000 updates turning them already
moves 32% to 54% of the seen triples. And they already carry hidden pairs that the network gets wrong. **Take
everything else out of the function of `x` and the hidden pairs rise from 3% to 19%, from 10% to 49% and from 12% to
36%**, while the seen ones fall. None of the controls does this: as many characters kept leave 0.8% to 2.4%, random
directions at most 6.8%. So a part of the sum is there before the answers show it, and something else in the last row
outvotes it. I had not foretold this; it was seen in the tables, as was the row between the switch's two ends
(124,000, 304,000, 181,000).

After the switch what is left without the waves does not answer the seen triples either: 1.4% to 7.3% of them stay
right.

### Where the wrong answers go

Without its waves the last row of the long runs answers `c` itself, as if `x` were 0, in 50%, 74% and 80% of the
triples. After the other removals `c` is the commonest wrong answer too in the short runs (16% to 34% at `c6` to
`c8`), and otherwise they scatter: no single distance from the right answer gets more than 7% of the answers, no
multiple of `x` more than 14% after a removal at `c6`, `s6` or at `b`, but for `c` itself after one at `c7` or `c8` in
`v3` and `s3` (18% to 28%).

### The other summand

In the long runs `c` is used in waves after block 3. Turning 10, 28 and 14 of them (`s4`, `s3`, `v3`) moves 100%,
99.9% and 86% of the answers to `q + d`, as many characters 0%, 44% and 0%. In `v3` the function of `c` can go
altogether and 61% stay right: what is left of `c` stands with `x`. In the short runs too 65% and 63% stay right
without any of it, and by the rule neither basis of it is used.

## Predictions

Written and committed before any change was run on trained weights. The untouched networks were read first, and the
numbers here come from them.

**What counts as use.** I will say that a network *uses* the chosen components at a place only if removing them leaves
at least 10 points fewer right than the worst of the 20 draws of the same number *and* fewer than the same number of
the other basis; or if turning them puts more than half of the answers on the shifted answer, while neither the other
basis, turned in the same number, nor a random rotation does. **Against use** counts: a removal within the range of
its random controls; answers that stay right when the chosen components are turned; the same shift when as many
components of the other basis are turned. Turning *all* components of either basis only renames `x`. That shows that
the place is read, and nothing about the basis.

**The clock's forecast.** The clock is the mean score at each distance `t = q − (x + c)` of a class from the right
answer. The scores are linear in the last row, so removing the wave `k` of `x` there takes the wave `k` out of the
clock. That gives a lead, the clock at 0 less its largest value elsewhere, before the network is run. If each triple's
own lead falls by as much as the clock's, a share of the triples stays right:

| At `c8`, waves removed, largest first | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 16 | only 4 kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s4`, 441,047: the clock's lead | 14.61 | 7.67 | 3.77 | 2.37 | 0.34 | 0.00 | 0.00 | 0.00 | 2.16 |
| triples right, % | 100 | 100 | 100 | 99.94 | 15 | 1.5 | 1.5 | 1.5 | 99.85 |
| `s3`, 441,047: the clock's lead | 15.27 | 7.43 | 5.18 | 1.19 | 0.23 | 0.03 | 0.02 | 0.02 | 4.11 |
| triples right, % | 100 | 99.99 | 99.99 | 46 | 3.9 | 1.8 | 1.7 | 1.7 | 99.97 |
| `v3`, 441,000: the clock's lead | 14.95 | 8.46 | 5.46 | 3.74 | 1.74 | 0.76 | 0.23 | 0.02 | 1.85 |
| triples right, % | 100 | 100 | 100 | 99.95 | 82 | 17 | 1.9 | 0.6 | 86 |

The long runs are `s4`, `s3` and `v3` at their ends; the short runs are the two of `v3` without hidden pairs, seeds 0
and 1, at 100,000 updates. In brackets, how many components are the chosen ones.

1. **`c8`, long runs: the sweep over the number of removed waves follows the table**, within 10 points where the
   forecast is above 95% or below 5%, within 25 points between. Removing the chosen waves (9, 11, 13) leaves at most
   5% right; keeping only them leaves at least 99.9%.

   *Outcome.* **Held but for one point.** Measured with 4 / 8 / 16 removed: 100 / 22 / 1.1 in `s4`, 99.9 / 20 / 0.4 in
   `s3`, 100 / 62 / 1.1 in `v3`. `s3` at 8 is 16 points above its forecast of 3.9, where 10 were allowed. Without the
   chosen waves 1.6%, 0.5% and 1.1% are right, with them alone 100%.

2. **Its controls**: as many characters removed leave at least 99% right (forecast 100%), as many random directions at
   least 95%.

   *Outcome.* **Held.** 100% with as many characters removed; 99.5% or more in every draw of random directions.

3. **Turning the chosen waves at `c8` by `d` puts at least 95% of the answers on `q + d`**, among seen, held-out and
   hidden triples alike, with a lead of the target of 10 or more (forecast 12 to 15). A random rotation puts fewer
   than 5% there. Random phases are another matter: they leave the scores a function of `q − x − c`, so most answers
   should go to one common distance, but not to the target, and with a smaller lead. As many characters turned leave
   at least 95% right.

   *Outcome.* **Held, but for the characters in `v3`.** Every answer of the three parts lands on `q + d`, with a mean
   lead of 12.0, 13.4 and 13.0; every random rotation leaves less than 5% of the seen and held-out ones there (up to
   8% of the few hidden triples of the sample). Random phases put 80%, 62% and 75% on one common distance in the
   median draw and 0% on the target, but 28% there in one draw of `s3`. As many characters turned leave 98.8%, 99.0%
   and only 88% right.

4. **`c7`**: in `s4` and `v3`, whose waves already take over there (30 of them for 90%, against 41 characters; 22
   against 38), removing the 8 largest waves does more harm than the 8 largest characters. In `s3` (40 waves, 33
   characters) the characters do more.

   *Outcome.* **Held in `s4` and `v3`, failed in `s3`.** 8 waves removed leave 38%, 90% and in `s3` 45% right, 8
   characters 100% in all three.

5. **`c6`, long runs**: in `s4` and `s3`, whose `x` is in characters there (22 and 12), removing them leaves less than
   50% right, and as many waves more than 80%. In `v3` (28 waves, 37 characters) turning the chosen waves moves more
   than 80% to `q + d`.

   *Outcome.* **Failed in `s4` and `s3`, held in `v3`.** Without the characters 89% and 63% stay right, without as
   many waves 94% and 92%. `v3`: 100% move.

6. **`b6`**: in `s4` and `s3` (23 and 15 characters, half of the stream's variance) removing the chosen characters
   leaves less than 50% right and as many waves more than 80%. Turning them moves between 20% and 80% to `u x + c`,
   because `c6` has a copy of its own that is not turned. In `v3` and the short runs (7, 3 and 3 characters, 5% to 19%
   of the variance, while `c6` has 46% to 74%) at least 90% stay right and fewer than 10% move.

   *Outcome.* **Failed in `s4` and `s3`, held elsewhere.** Without the characters 89% and 76% stay right (as many
   waves: 96% and 95%). Turning them moves 22% in `s4`, as foreseen, and 4% in `s3`. In `v3` and the short runs 100%
   stay right and nothing moves.

7. **Backups**: at `b2` one removal leaves at least 90% right in all five runs, because blocks 2 and 3 write `x`
   again. The chosen characters of `b6` removed there and from all of the first six writes at `c` leave at most 10%
   right in the long runs and at most 50% in the short ones.

   *Outcome.* **The first half failed, the second held but for `s4`.** One removal at `b2` leaves 71%, 100% and 4%
   right in `s4`, `s3` and `v3`, 13% and 36% in the short runs: later blocks do not write what they lost. Removed at
   `b6` and in the first six writes at `c`: 16% in `s4`, 4% and 4% in the other long runs, 3% and 2% in the short
   ones.

8. **The other summand, `s6`**: turning its chosen waves by `d` puts at least 90% on `q + d` in `s4` and `v3` (10 and
   14 waves). Removing them leaves at most 10% right, and as many characters at least 80%. In the short runs, where
   neither basis is narrow (40 waves, 43 characters), 40 of either do the same harm within 10 points.

   *Outcome.* **Mostly failed.** The turn moves 100% in `s4` but 86% in `v3` (58%, 86% and 99.7% for the three steps).
   The removal leaves 15% and 60%; as many characters leave 100%. The short runs held: 70% against 74%, 68% against
   72%.

9. **Short runs, `c8`**: `x` leans to characters there (32 and 34 against 41 waves), and the clock has 19% and 21% of
   the scores. Removing the 16 largest characters leaves less than half right, the 16 largest waves more than half.
   The clock's forecast says the opposite, 99% and 97% against 8% and 5%; it takes every triple's own part of the
   scores for untouched, and here that part is four fifths of them. Turning the chosen characters moves more than half
   to `u x + c`, turning as many waves less than half to `q + d`.

   *Outcome.* **The first and the third part failed, and the clock's forecast was right about the order.** Removing 16
   characters leaves 64% and 68%, 16 waves 28% and 34%. Turning the chosen 32 and 34 characters moves 90% and 92%, but
   as many waves 90% and 94%.

10. **Around the switch**, with 9, 11 and 13 components as at the end: turning so many waves at `c8` moves fewer than
    5% of the seen triples before the hidden pairs come right (`s4` at 120,000, `s3` at 300,000, `v3` at 172,000) and
    at least 50% after (127,250, 307,000, 207,000). Removing them after leaves at most 5% of the hidden triples right
    but at least 20% of the seen ones, which still have their part of a table.

    *Outcome.* **Half of it failed.** Before the switch the waves move 32%, 54% and 51% of the seen triples, not 5%;
    after it 99.7%, 99.5% and 98%. Without them 0.6%, 0.8% and 2.2% of the hidden triples stay right, but of the seen
    ones also only 1.7%, 1.4% and 7.3%.

11. **Size restored**: within 2 points of the plain removal in the long runs from `b6` and `c6` on, where 92% to 99%
    of a row's mean square is one and the same row for all triples, so that no removal changes its size much; within
    10 points in the short runs.

    *Outcome.* **Held.** The largest difference is 0.8 points in the long runs from `b6` and `c6` on, 0.7 in the short
    ones.

12. **Before training** (`s4` at 0) every change of the function of `x` leaves 0.7% to 1.4% right and moves the mean
    lead, −127 there, by less than 1%. This one is no forecast: these weights are untrained, and the program was tried
    out on them at `b6` and `c8`.

    *Outcome.* **Held.** At `b6`, `c6` and `c8` the three shares stay as they are and the lead moves by less than 0.1.
    (Changes of the function of `c`, not covered here, do move the lead, and the answers stay at chance.)

### Later predictions

Written after the runs at `c8`, `c7`, `c6`, `s6`, `b6`, `b4` and `b2` were in, and committed before their own runs.
The runs showed two things nobody had asked for. In `s4` and `s3` removing even all of the function of `x` at `b6`
alone, or at `c6` alone, leaves 42% to 79% right: each looks like the other's backup. And in `v3` turning the four
characters of `b2` moves the answers together, but to a wrong multiple of `x`: to `12 x + c` for `u = 5`, `50 x + c`
for 23 and `47 x + c` for 60 (as read off the logarithms, 42, 36 and 84). These are the multiples of 6 whose
characters 28 and 42 come nearest to those of `u`, as if `log x` modulo 6 were read from somewhere else.

13. **Both copies at once** (`d6`, the same change at `b6` and at `c6`; `s4` and `s3`): turning the chosen characters
    puts at least 90% on `u x + c`, and removing them leaves at most 20% right.

    *Outcome.* **The turn held in `s4` alone, the removal in neither.** 99% and 67% move; 37% and 23% stay right.

14. **`v3` at `b2` with factors whose logarithms are multiples of 6** (`u = 8, 27, 79`, logarithms 6, 18, 30): turning
    the chosen characters puts at least 40% on `u x + c`, where 5, 23 and 60 put 0.3%.

    *Outcome.* **Held.** 90% (88% to 94% for the three factors).

15. **`c4` in the short runs**, where 7 and 3 characters hold `x`: removing them leaves at most 20% right, and turning
    them moves more than half to `u x + c`.

    *Outcome.* **The removal held, the turn failed.** 2.6% and 7.9% stay right; 29% and 6% move.

16. **`c8` in the short runs, 16 components with their own random controls**: the 16 largest waves kept leave more
    right than every one of 20 draws of as many random directions, and the 16 largest characters do not.

    *Outcome.* **The waves held, the characters did not.** 16 waves kept leave 89% and 88% right, 16 characters 53%
    and 55%, random directions at most 39%: the characters too beat every draw.

### Predictions made when the two programs were compared

Written after both programs had finished and committed before their own runs. They are not blind: each says that this
program will find what the check's outputs already show, and one of them contradicts an explanation given here.

17. **`v3` at `b2`: is it `log x` modulo 6, or only whether `log x` is even, that reaches the answer by another way?**
    The explanation given with prediction 14 says modulo 6. The check, which turned the same four characters at every
    read of `b`, lands 87% to 98% for ten even logarithms, seven of them no multiples of 6, and under 1% for all odd
    ones. If the check is right, factors with the logarithms 2, 4 and 10 (`u = 25, 43, 53`) put at least 80% of the
    answers on `u x + c` here too; if the explanation is right, at most 20%.

18. **Both copies after block 3 (`d6`), all five runs**, now with as many characters as hold 99% of the two functions
    together: turning them puts at least 99% on `u x + c`. As many waves turned put at most 75% on `q + d` in `s3`,
    `path0` and `path1`, and more than 90% in `s4` and `v3`.

## Checks

- On synthetic rows: all components of both bases, with the contrast at 0 for the characters, take out the same;
  keeping all and turning by nothing change nothing; what a change does not name stays; removing twice removes nothing
  more. A turn of all components is the shift itself. The random controls hold the number and the variance they
  should.
- The forward pass is tested against the FP64 model of `capri_milli_bases`, every row at `b` and `c` after every write
  and the lead of the right answer. On the 15 untouched files read here it gives the shares right that
  `capri_milli_bases` reports for the same files, to its 0.01%, and where I compared them the same shares of variance
  and numbers of components.
- A change by nothing at any of the 18 places gives the untouched answers; a change at `b` after block 4 too, since
  nobody reads it.

```sh
cargo test --release && cargo build --release
./collect.sh untouched s4 441047                         # the untouched network and its clock's forecast, half a minute
./collect.sh last s4 441047 --places c8                  # one place in both bases, a minute and a half
./collect_all.sh                                         # every run, about two hours on 3 threads of a busy machine, 0.6 GB
./table.sh                                               # the tables above
```

`WEIGHTS` names the folder with the runs of `capri_milli_mixed` and `capri_milli_v3` if it is not `..`. `runs/` has
more than the tables: loss, lead, the commonest wrong answers, every sweep and the range of every control, for the
seen, held-out and hidden triples.

## What the numbers cannot show

- **Other seeds.** Every run here is one seed of one recipe. The random draws and the shifts are repeated, the
  networks are not.
- **Which operation reads a component.** A turn that moves the answer shows that something later reads the turned
  components as they are. It does not say which head or unit does.
- **That a place without effect is without `x`.** Only the mean over the triples with the same `x` (and `c`) is
  changed. What a row says about `x` together with `b` stays, and after all 48 waves are gone from `c7` 4% to 11% are
  still right in the long runs.
- **Variance against basis.** Where the chosen components are the function's principal directions, a control with the
  same number and the same variance is nearly the same space (overlap 0.9 and more at `c8` in the long runs), and only
  the turns and the other basis can tell. Where a removal is marked `r`, the harm is that of the variance.
- **Rows that no network makes.** A changed row is one that training never saw. That it breaks an answer is weaker
  evidence than that it moves it to a foretold place.
- **The rule's thresholds**, 10 points and one half, are choices. `c6` in the short runs misses the second with 48%
  and 45%, against 8% and 7% for the other basis.
