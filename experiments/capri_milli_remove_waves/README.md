# Take the waves out: does the network still add?

## Question

[`capri_milli_bases`](../capri_milli_bases) read the stream of networks trained on `q = (a / b + c) mod 97`. At the
position of `b` the quotient `x = a / b` stands in Dirichlet characters, `χ(x) = exp(2πi k log x / 96)`; at the
position of `c`, in the three long runs, it ends in additive waves, `ψ(x) = exp(2πi k x / 97)`. Those are shares of the
stream's variance. A component can be large and never be read.

So take the components out and let the rest of the network run on what is left. Does the answer break? And if they are
not taken out but turned, so that they say `x + d` in the place of `x`, does the network answer `q + d`?

Nothing is trained here. Each run below is one seed. `s4` and `s3` are seeds 4 and 3 of `capri_milli_mixed` at 441,047
updates, `v3` is seed 0 of `capri_milli_v3` at 441,000, all three with 500 pairs `(x, c)` hidden: *the long runs*.
`path0` and `path1` are seeds 0 and 1 of `capri_milli_v3` at 100,000 updates with none hidden: *the short runs*.
Untouched, all five answer every one of the 903,264 triples right.

## The answer

**The three long runs read the answer from additive waves in the last row at `c`.** There 9, 11 and 13 of the 48 waves
hold 90% of the function of `x`. Without them about one answer in a hundred is right, as by guessing, and it does not
matter whether the triple was seen in training, held out or of a hidden pair. Without as many characters, or as many
random directions, all stay right. With these waves alone, the rest of the function of `x` gone, all stay right too.
Turned by the phase of `x → x + d`, they move every answer to `q + d`.

**But none of these waves is needed by itself, and neither is their full number.** The answer is there twice over: in
each network the chosen waves can be split into two parts, either of which alone leaves at least 97.7% right. Without
any three of them at least 99.6% stay right, and with the best four alone 100%, 99.9% and 99.7%. So 9, 11 and 13 say how
many waves hold the variance, not how many the answer needs. It breaks when most of them are gone, see
[how many waves are enough](#how-many-waves-are-enough).

**What sets the waves apart is how few of them do it.** As many characters or random directions hold only 19% to 34% of
the function in the last row, against 90% to 92% for the waves, so that they break nothing is also a matter of size. At
the same size a removal does not tell the bases apart: 87 or 88 random directions that hold as much as the waves leave 6%
to 9% right, and the 43, 42 and 42 characters that hold 90% leave 12%, 17% and 14%. Neither does a turn: these
characters turned put 100% of the answers on `u x + c`. But 4 waves alone keep 95% to 99.9% right and 4 characters 5% to
8%, and 9 to 13 waves turned move every answer, as many characters 3% at most.

| Run | Place | Taken out, or turned | Right without it: seen / held-out / hidden | Without as many of the other basis | Without as many random directions | Turned: on the shifted answer | As many of the other basis turned | Read there |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | --- |
| `s4` | last row at `c` | 9 waves: 36, 39, 38, 42, 27, 44, 18, 48, 29 | 1.6 / 1.6 / 0.8 | 100 | 100 (100–100) | 100 | 0.0 | waves |
| `s3` | last row at `c` | 11 waves: 3, 48, 36, 8, 27, 43, 17, 23, 34, 42, 4 | 0.5 / 0.5 / 0.6 | 100 | 100 (99.5–100) | 100 | 0.0 | waves |
| `v3` | last row at `c` | 13 waves: 8, 22, 48, 9, 42, 37, 32, 2, 21, 13, 18, 39, 17 | 1.1 / 1.1 / 0.8 | 100 | 100 (99.7–100) | 100 | 2.6 | waves |
| `v3` | at `c` after block 3 | 28 waves, 8, 48, 9, 22 and 42 the largest | 5.7 / 5.7 / 5.2 | 82.6 | 81.3 (78–85) | 100 | 66.7 | waves |
| `s4` | at `b` after block 2 | 5 characters: 17, 42, 34, 8, 4 | 9.5 / 9.6 / 7.5 | 94.7 | 98.6 (97–99.8) | 62.6; 31 to 85 by the shift | 0.1 | characters |
| `v3` | at `b` after block 1 | 4 characters: 28, 42, 16, 47 | 4.4 / 4.5 / 4.0 | 99.8 | 99.8 (99–100) | 80 to 95 if `log u` is even, 0.3 if odd | 0.0 | characters |
| `s4` | `b` and `c` after block 3 | 41 characters of 48 | 6.1 / 6.1 / 6.0 | 4.8 | 18.1 (14–23) | 100 | 98.9 | `x`, basis open |
| `s3` | `b` and `c` after block 3 | 26 characters | 5.6 / 5.6 / 5.1 | 26.3 | 47.1 (39–62) | 100 | 29.9 | characters |
| `v3` | `b` and `c` after block 3 | 46 characters of 48 | 5.8 / 5.9 / 5.6 | 3.4 | 7.7 (5–9) | 100 | 100 | `x`, basis open |
| `path0` | `b` and `c` after block 3 | 36 characters | 1.8 / 1.8 / – | 2.3 | 5.1 (4–6) | 99.6 (99.5–99.6) | 38.2 | characters |
| `path1` | `b` and `c` after block 3 | 37 characters | 2.3 / 2.2 / – | 2.8 | 4.6 (4–5) | 99.2 (98.4–99.5) | 44.0 | characters |

Percent. The removals are over all triples. The random directions (the median of 20 draws, in brackets the least and
the most) and the turns of the other basis are over a sample, and from the fifth column on the numbers are of held-out
triples. Waves and characters are named by their frequencies `k`, the largest first. Their number is that which holds
90% of the function there, in the last five lines 99%, and not the least that would do. A second program, written without
this one's code, finds the same in every line, see [below](#two-programs); the random directions of the last five are its
draws.

**What breaks when they go.** Everything at once. At the end of training no part of the table has a way of its own
around the waves: seen, held-out and hidden triples fall together, to within 3 points of each other in every row above.
What the long runs answer without their waves is mostly `c` itself, as if `x` were 0: 50%, 74% and 80% of all answers.
Only around the update at which the hidden pairs come right do the parts differ. Before it 14% to 27% of the seen
triples survive without the waves and under 1% of the hidden ones; and with *only* the waves kept, more hidden triples
come right than in the untouched network, 19%, 49% and 36% instead of 3%, 10% and 12%.

**Does a turn move the answer as predicted?** In the last row, yes: 100% of the seen, the held-out and the hidden
triples, for every shift tried, and nearly as sure as before (the lead of the shifted answer is 12.0, 13.4 and 13.0,
that of the right one was 13.9, 14.0 and 13.7). Earlier on the way, mostly not as predicted: characters turned at one
place alone moved fewer answers than foretold, or none. In `s4` and `s3` after block 3 that is because `x` stands at
`b` and at `c`, and either row covers for the other. In `v3` after block 1 it is because whether `x` is a square
reaches the answer by a second road. In `s3` and `path1` after block 2 and in `path0` after block 1 the function of `x`
is read, a turn does not land, and the removals do not tell which basis is read. Turned in *both* rows after block 3,
the characters that hold 99% of `x` there put 99% to 100% of the answers on `u x + c` in all five networks. In `s3`,
`path0` and `path1` as many turned waves put only 30%, 38% and 44% on `q + d`, so what the last block reads there is
characters. In `s4` and `v3` the waves do it as well, and nothing is shown for either basis. The 99% are a second
choice. The method fixes the characters that hold 90%, and with those the turn fails in the short runs: 15 and 10
characters put 33% and 19% on `u x + c`, more than as many waves (3.5% and 2.4%) but short of one half. In `s4`, `s3`
and `v3` they put 99%, 67% and 93% there.

**What do the short runs read instead?** Characters, for longer, and then many waves in the place of a few. Up to the
attention of block 4 they read `x` in characters: at `c` after block 3 the 18 and 16 largest taken out leave 3.4% and
4.4% right, as many waves 18% and 21%, and after that attention the 23 and 24 largest turned put 70% and 66% on
`u x + c`, as many waves 16% and 12% on `q + d` (this last step is measured by one program only). In the last row the
answer hangs more on waves, though characters hold more of the variance there: the 16 largest waves alone keep 89% and
88% right, the 16 largest characters 53% and 55%. But no small set carries it: without 16 waves no long run answers more
than 1.1%, the short ones still answer 28% and 34%, and it takes 32 and 34 waves of 48 to bring them down to 5% and 4%.

**That is not shown to be the work of the hidden pairs.** The short runs hide none, but they also stop at 100,000
updates and the long ones at 441,000. `v3` itself at 100,000 updates, with its hidden pairs, is like the short runs and
not like its own end: in its last row, too, no small set of waves carries the answer (the 16 largest alone keep 51%
right, and without them 52% stay right), and before the last block it, too, leans on characters
([the numbers](#a-long-run-at-the-length-of-the-short-ones)). Its few waves came later than that. Whether the short
runs would come down to a few with more training, no run here can say.

**A place can hold `x` in few characters and not be read.** At `b` after block 3 `v3` and the short runs hold it in 7,
3 and 3 characters, and without any function of `x` there 100.0% of the answers stay right. This is why shares of
variance alone could not answer the question.

**What this cannot show**, in short: anything about other seeds, since each network is one run; what hiding pairs does,
since the runs without them are shorter too; which head or unit reads a component; and, where random directions of the
same number *and* variance do as much harm as the characters (at nearly every place where characters were removed), that
the harm is about characters at all. There only the turns speak for the basis. The last section has the rest.

## What is done to the stream

**The function.** At the position of `b`, after a given write, the mean of the rows over all pairs with the same `x`
is a function of `x`. At the position of `c` the mean over the 96 triples with the same `(x, c)` is, at each `c`, a
function of `x`. The change of a row depends on this mean alone, and the rest of the row stays as it is.

**The components.** Every function of `x` with mean 0 is a sum of 48 waves, or of 48 characters and one more function,
the contrast of its value at 0 with the mean of the others: a character is 0 at 0 and cannot say that `x` is 0. *The
chosen components* are the largest at that place that together hold 90% of the function.
For characters the 90%, and the 99% of the table, are of the function over `x ≠ 0`, as in `capri_milli_bases`. Of the
whole function they hold less where the contrast at 0 is large. That is so in `path0`: its 15 and 36 characters in both
rows after block 3 hold 65% and 71%, and its 3 characters at `b` after block 3 hold 44%.

- **Remove**: the chosen components are subtracted.
- **Keep**: all others are subtracted; with characters the contrast at 0 stays.
- **Turn**: each chosen character is multiplied by `χ(u)`, or each wave by `ψ(d)`. For these components this is the
  function at `u x`, or at `x + d`. A network that reads its answer from them answers `u x + c`, or `q + d`. The
  shifts are `u = 5, 23, 60` and `d = 1, 17, 40`, fixed before any run; others are named where they are used.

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
and `b4`, where a run is longer, of 4. So are the turns of the other basis and of all components. All else is over all
903,264 triples. The sample has few hidden pairs, about 40 of the 500, so a share of its hidden triples can be 18
points off; what is said of hidden triples below is of all of them, unless it says otherwise.

**The backups.** A place is changed once, so later writes can bring the components back. In *every later write* the
same components are removed again after each later write at that position, from the function as the changed network
then has it. For the places at `b` a further line also removes them at `c` after each of its first six writes. `d6`,
added later, is `b6` and `c6` with the same change at once, in the components that are largest in both together.

## The numbers in detail

### Main table

Percent of the triples answered right. *Chosen*: the place, the number of components and their share of the function's
variance, over all 97 values of `x`. *Removed*: seen / held-out / hidden, all triples, as are the other basis removed,
*Kept* and *Turned*; the random directions, and what is turned beside the chosen, are of the sample. Every cell but
*Removed* is of the held-out triples.
*Same number*, *same number and variance*: random directions, the median of 20 draws (least–most), then the overlap
with the chosen space. *Turned*: the share of the answers that land on the shifted one, over three shifts. In the last
column, by the rule fixed before the runs: `R`, use by removal; `T`, use by turning; `r`, use by removal, but the
removal does no more harm than some draw of the same number *and* variance; `–`, neither. The removals are compared on
the sample, where the random directions were run; for `T` the turn over all triples counts. (An earlier version took the
sample there too and gave `path0` a `T` for its 16 waves at `c8`: 50.5% on the sample, 49.3% on all triples.)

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
| `v3` | `d6`, 32 characters, 84% | 63.5 / 63.4 / 60.6 | 4.5 | 66.9 (64–73) | 24.7 (21–30), 0.71 | 99.7 | 99.1 (98–100) | 92.9 (92–93) | 100 (100–100) | 0.4 (0–3) | – |
| `s4` | `b4`, 5 characters, 98% | 9.5 / 9.6 / 7.5 | 94.7 | 98.6 (97–99.8) | 8.8 (7–11), 0.79 | 100 | 13.4 (11–18) | 62.6 (47–68) | 0.1 (0–0) | 0.7 (0–2) | rT |
| `s3` | `b4`, 2 characters, 84% | 9.0 / 9.0 / 11.4 | 62.1 | 74.5 (61–87) | 8.4 (4–13), 0.55 | 38.3 | 7.1 (5–13) | 0.3 (0–1) | 0.6 (1–1) | 0.3 (0–2) | r |
| `v3` | `b2`, 4 characters, 92% | 4.4 / 4.5 / 4.0 | 99.8 | 99.8 (99–100) | 6.0 (5–8), 0.80 | 93.8 | 7.0 (3–9) | 0.3 (0–0) | 0.0 (0–0) | 0.0 (0–0) | R |
| `s4` | `s6`, 10 waves, 91% | 14.9 / 14.8 / 12.9 | 100 | 100 (100–100) | 13.2 (7–16), 0.97 | 100 | 34.4 (6–66) | 100 (99.9–100) | 0.0 (0–0) | 0.2 (0–4) | rT |
| `s3` | `s6`, 28 waves, 90% | 2.1 / 2.2 / 2.8 | 72.0 | 77.7 (59–90) | 8.7 (1–21), 0.64 | 100 | 95.2 (76–99.8) | 99.9 (99.9–100) | 44.4 (43–50) | 0.5 (0–3) | rT |
| `v3` | `s6`, 14 waves, 92% | 60.3 / 60.2 / 58.0 | 100 | 100 (99.6–100) | 69.2 (63–74), 0.92 | 100 | 96.2 (74–98) | 86.2 (58–99.7) | 0.0 (0–0) | 0.0 (0–6) | RT |
| `path0` | `c8`, 16 waves, 44% | 28.9 / 28.2 / – | 64.2 | 86.7 (82–89) | 77.1 (75–80), 0.35 | 89.3 | 32.8 (31–37) | 49.3 (45–55) | 23.3 (20–28) | 1.2 (0–2) | R |
| `path0` | `c8`, 16 characters, 70% | 64.9 / 64.2 / – | 28.2 | 87.8 (86–90) | 52.7 (51–55), 0.62 | 53.1 | 33.2 (30–36) | 22.6 (22–28) | 50.5 (44–58) | 0.8 (0–1) | – |
| `path0` | `c7`, 23 characters, 88% | 3.6 / 3.6 / – | 11.1 | 28.1 (25–33) | 3.1 (3–4), 0.72 | 91.1 | 22.2 (18–27) | 70.2 (70–71) | 16.1 (14–21) | 1.1 (1–2) | rT |
| `path0` | `d6`, 15 characters, 65% | 4.6 / 4.6 / – | 31.9 | 44.8 (40–52) | 12.2 (9–14), 0.51 | 64.3 | 7.0 (6–9) | 33.2 (28–45) | 3.5 (3–5) | 0.9 (0–2) | R |
| `path0` | `c6`, 18 characters, 88% | 3.4 / 3.4 / – | 18.3 | 34.7 (30–40) | 3.1 (3–4), 0.66 | 80.0 | 10.8 (9–12) | 48.4 (48–49) | 8.1 (6–8) | 0.8 (0–2) | r |
| `path0` | `c4`, 7 characters, 89% | 2.6 / 2.6 / – | 27.7 | 44.6 (34–62) | 2.1 (2–3), 0.52 | 63.0 | 2.3 (2–3) | 29.1 (29–31) | 1.2 (1–2) | 0.9 (0–3) | r |
| `path0` | `s6`, 40 waves, 90% | 70.4 / 69.9 / – | 74.2 | 73.0 (71–76) | 70.5 (68–73), 0.85 | 100 | 99.8 (99–99.9) | 1.2 (1–1) | 0.6 (1–1) | 0.5 (0–1) | – |
| `path1` | `c8`, 16 waves, 45% | 34.8 / 33.7 / – | 67.9 | 86.8 (83–90) | 77.4 (74–80), 0.36 | 88.2 | 34.1 (30–38) | 44.7 (39–50) | 23.9 (23–24) | 0.8 (0–1) | R |
| `path1` | `c8`, 16 characters, 68% | 69.0 / 67.9 / – | 33.7 | 87.3 (83–90) | 53.5 (50–57), 0.54 | 55.2 | 35.0 (32–39) | 22.3 (21–24) | 43.8 (40–51) | 0.8 (0–1) | – |
| `path1` | `c7`, 24 characters, 88% | 4.2 / 4.1 / – | 11.1 | 21.8 (17–26) | 3.0 (2–4), 0.66 | 90.3 | 22.5 (17–26) | 65.6 (63–67) | 12.4 (11–13) | 1.0 (0–2) | rT |
| `path1` | `d6`, 10 characters, 87% | 7.7 / 7.5 / – | 45.4 | 55.8 (51–64) | 5.0 (4–6), 0.61 | 44.1 | 4.0 (3–5) | 19.1 (17–27) | 2.4 (2–4) | 0.9 (0–3) | r |
| `path1` | `c6`, 16 characters, 88% | 4.4 / 4.4 / – | 20.9 | 35.1 (29–39) | 2.9 (2–3), 0.60 | 74.2 | 8.0 (6–11) | 45.0 (43–47) | 6.8 (4–7) | 0.8 (0–2) | r |
| `path1` | `c4`, 3 characters, 95% | 7.9 / 7.9 / – | 74.2 | 89.3 (73–97) | 9.0 (8–11), 0.66 | 99.5 | 9.6 (7–15) | 5.6 (6–8) | 0.2 (0–0) | 0.8 (0–2) | r |
| `path1` | `s6`, 40 waves, 91% | 68.5 / 68.0 / – | 72.0 | 72.3 (68–75) | 69.2 (67–71), 0.85 | 100 | 99.4 (98–99.9) | 1.8 (1–2) | 1.4 (1–2) | 0.6 (0–1) | – |

The rows of `d6` and `c4` and those with 16 components were added after the first results, see the later predictions,
and `d6` in `v3` and the short runs when the two programs were compared. A capital `R` or a `T` speaks for the basis. A
small `r` says that the function is read there; that it is read in this basis it does not show.

### How many waves are enough

The chosen waves of the last row of the long runs, in every set of them: 510 sets in `s4`, 2,046 in `s3`, 8,190 in `v3`.
Each was kept alone, with the other of the 48 waves gone, and each was removed, with all others left. Percent of the
held-out triples of the sample answered right: the worst / the median / the best set of a size.

| Waves in the set | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `s4`, kept alone | 3 / 4 / 5 | 10 / 25 / 36 | 27 / 78 / 98 | 57 / 99.6 / 100 | 91 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | |
| `s4`, removed | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 99.9 / 100 / 100 | 93 / 100 / 100 | 60 / 99 / 100 | 32 / 79 / 95 | 13 / 28 / 37 | |
| `s3`, kept alone | 1 / 2 / 4 | 6 / 15 / 28 | 21 / 50 / 86 | 35 / 87 / 99.8 | 55 / 99 / 100 | 80 / 100 / 100 | 99 / 100 / 100 | 99.8 / 100 / 100 | 100 / 100 / 100 |
| `s3`, removed | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 98 / 100 / 100 | 81 / 100 / 100 | 52 / 98 / 100 | 31 / 81 / 99.6 | 16 / 39 / 85 | 4 / 9 / 18 |
| `v3`, kept alone | 1 / 2 / 3 | 1 / 9 / 26 | 3 / 38 / 84 | 13 / 74 / 99.7 | 44 / 96 / 100 | 55 / 99.8 / 100 | 77 / 100 / 100 | 97 / 100 / 100 | 99.9 / 100 / 100 |
| `v3`, removed | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 99 / 100 / 100 | 94 / 100 / 100 | 78 / 99.8 / 100 | 61 / 97 / 100 | 27 / 83 / 99.9 |

**Enough to answer.** The best set of four leaves 100%, 99.9% and 99.7% of all held-out triples right (`36, 39, 38, 27`
in `s4`, `3, 48, 36, 8` in `s3`, `8, 22, 42, 37` in `v3`), the best of three 98%, 86% and 85%, the best of two at most
36%. The worst set of four leaves 58%, 35% and 14%, so it matters which. From 6, 8 and 9 waves on every set leaves at
least 99.8%, whichever waves are in it. Nor does it take the largest wave, or any other: split into
`39, 42, 44, 48` and `36, 38, 27, 18, 29`, the waves of `s4` leave 99.9% and 98% right by either part alone, those of
`s3` (`48, 8, 43, 23, 42` and `3, 36, 27, 17, 34, 4`) 99.9% and 100%, those of `v3` (`22, 9, 37, 2, 13, 39` and
`8, 48, 42, 32, 21, 18, 17`) 99.9% and 99.9%.

**Enough to break it.** No single wave: each of the 33 removed alone leaves 100.00% right, and so does each of the 169
pairs. Of the sets of four the worst leaves 99.9%, 98% and 100%. To bring the answers below one half it takes 7 of the
9 waves in `s4`, 7 of the 11 in `s3` and 9 of the 13 in `v3`, and then only the most harmful sets do it (1 of 36, 14 of
330, 29 of 715). Every set does from 8, 9 and 11 on. So a few waves are enough, and none of them has to be there.

This count was made for the last row of the long runs alone. Elsewhere only the largest were tried, in their order, in
the sweeps below, and there too fewer than the chosen can do: at `c` after block 3 in `v3` 8 waves alone leave 100%
right, where 28 hold 90%. The characters at `b` have less to spare. In `v3` after block 1 the largest of the four
removed alone leaves 66% right, and in `s4` after block 2 the four largest of the five alone leave 88% (on the sample).

### Few waves or few characters

The same numbers of both bases side by side, all held-out triples, percent right with the 4 / 8 / 16 largest.

| Run | Place | Waves kept | Characters kept | Waves removed | Characters removed |
| --- | --- | --- | --- | --- | --- |
| `s4` | `c6` | 94 / 97 / 99.5 | 99 / 100 / 100 | 100 / 99 / 97 | 98 / 97 / 93 |
| `s4` | `d6` | 70 / 96 / 98 | 17 / 55 / 97 | 99.8 / 92 / 52 | 99.9 / 95 / 62 |
| `s4` | `c7` | 100 / 100 / 100 | 14 / 30 / 60 | 95 / 39 / 17 | 100 / 100 / 100 |
| `s4` | `c8` | 99.8 / 100 / 100 | 5 / 24 / 64 | 100 / 22 / 1 | 100 / 100 / 100 |
| `s3` | `c6` | 56 / 64 / 81 | 63 / 90 / 99.7 | 99 / 96 / 87 | 89 / 73 / 63 |
| `s3` | `d6` | 12 / 19 / 43 | 12 / 48 / 98 | 98 / 91 / 68 | 76 / 55 / 23 |
| `s3` | `c7` | 96 / 100 / 100 | 9 / 20 / 61 | 89 / 46 / 10 | 100 / 100 / 99 |
| `s3` | `c8` | 99.9 / 100 / 100 | 8 / 12 / 59 | 100 / 20 / 1 | 100 / 100 / 99.9 |
| `v3` | `c6` | 87 / 100 / 100 | 12 / 30 / 74 | 100 / 91 / 9 | 100 / 100 / 99 |
| `v3` | `d6` | 88 / 100 / 100 | 9 / 26 / 75 | 100 / 88 / 9 | 100 / 99.8 / 99 |
| `v3` | `c7` | 90 / 100 / 100 | 10 / 25 / 48 | 100 / 89 / 5 | 100 / 100 / 99.9 |
| `v3` | `c8` | 95 / 100 / 100 | 7 / 18 / 67 | 100 / 62 / 1 | 100 / 100 / 99.9 |
| `path0` | `c6` | 2 / 5 / 12 | 8 / 24 / 70 | 84 / 59 / 25 | 29 / 11 / 4 |
| `path0` | `d6` | 2 / 4 / 11 | 8 / 23 / 70 | 90 / 65 / 30 | 29 / 12 / 4 |
| `path0` | `c7` | 3 / 7 / 19 | 7 / 21 / 64 | 89 / 64 / 27 | 45 / 20 / 7 |
| `path0` | `c8` | 17 / 51 / 89 | 9 / 20 / 53 | 99 / 80 / 28 | 99 / 92 / 64 |
| `path1` | `c6` | 2 / 4 / 12 | 16 / 34 / 74 | 80 / 50 / 21 | 14 / 9 / 4 |
| `path1` | `d6` | 2 / 4 / 12 | 16 / 34 / 75 | 78 / 54 / 25 | 14 / 9 / 4 |
| `path1` | `c7` | 3 / 5 / 17 | 11 / 25 / 64 | 89 / 63 / 28 | 29 / 17 / 8 |
| `path1` | `c8` | 23 / 62 / 88 | 9 / 22 / 55 | 98 / 76 / 34 | 99 / 92 / 68 |

**In which block does the used basis change?**

What follows about `c7`, half way through block 4, comes from this program alone.

- `s4` and `s3`: the attention of block 4 brings `x` over in waves. After it 4 waves of 48 are enough for 100% and
  96%, 4 characters for 14% and 9%. In `s3` this is so although the characters hold more there (33 of them make 90%,
  against 40 waves): the shares put the change one write too late. Before it `s3` reads characters (`d6`); in `s4` the
  characters are sure at `b4` and no longer at `d6`, see the backups.
- `v3`: by block 3. After it (`c6`) 4 waves are enough for 87%, 4 characters for 12%. Before it (`c4`) 19 characters
  taken out do more harm than 19 waves (24% right against 38%), but turned waves move the answers almost as well (72%
  against 83%).
- `path0` and `path1`: in the feed-forward of block 4. Before it 16 characters are enough for 64% in both and 16
  waves for 19% and 17%, after it 53% and 55% against 89% and 88%.

**What the short runs show about shares.** In their last row the 16 largest characters hold 70% and 68% of the
function of `x`, the 16 largest waves 44% and 45%. Removing the waves leaves 28% and 34% right. No draw of as many
random directions is that harmful (82% at the least), and none with the waves' number and variance (74%). Removing the
characters leaves 64% and 68%, *more* than every draw with their number and variance (57% at the most): much of their
variance seems to go into scores that do not decide the answer. `capri_milli_bases` concluded from the shares that the
waves do not take over in these runs. For the last row that is wrong in use, though not complete: with 16 waves kept a
tenth of the answers is lost.

### A long run at the length of the short ones

`v3` at 100,000 updates has the initial weights of `path0` and as many updates, but 500 hidden pairs. It answers 99.7% of
the seen triples right, 99.6% of the held-out and 1.0% of the hidden ones. One more thing differs: every run lowers its
learning rate to 0 over its last tenth, so the short runs have that behind them at 100,000 and `v3` has not. The files
of 90,000 and 396,000, just before, are therefore here too; those were looked at afterwards, without a prediction. All
held-out triples, percent right with the 4 / 8 / 16 largest:

| Run, update | Place | Waves kept | Characters kept | Waves removed | Characters removed |
| --- | --- | --- | --- | --- | --- |
| `v3`, 100,000 | `c6` | 4 / 7 / 20 | 11 / 27 / 51 | 89 / 71 / 37 | 47 / 24 / 12 |
| `v3`, 100,000 | `d6` | 2 / 4 / 17 | 5 / 23 / 46 | 96 / 81 / 44 | 75 / 29 / 16 |
| `v3`, 100,000 | `c7` | 4 / 9 / 24 | 9 / 23 / 45 | 91 / 74 / 41 | 62 / 35 / 17 |
| `v3`, 100,000 | `c8` | 6 / 18 / 51 | 8 / 20 / 43 | 96 / 85 / 52 | 93 / 80 / 54 |
| `path0`, 90,000 | `c6` | 2 / 4 / 11 | 7 / 21 / 58 | 74 / 49 / 21 | 24 / 9 / 4 |
| `path0`, 90,000 | `c8` | 10 / 34 / 71 | 7 / 16 / 41 | 86 / 56 / 19 | 88 / 72 / 41 |
| `path1`, 90,000 | `c6` | 2 / 4 / 11 | 15 / 29 / 64 | 65 / 43 / 20 | 11 / 8 / 4 |
| `path1`, 90,000 | `c8` | 13 / 40 / 68 | 8 / 17 / 41 | 84 / 53 / 23 | 87 / 72 / 45 |
| `v3`, 396,000 | `c6` | 46 / 98 / 100 | 11 / 26 / 61 | 95 / 55 / 8 | 99.9 / 99 / 90 |
| `v3`, 396,000 | `c8` | 51 / 99 / 100 | 3 / 10 / 43 | 91 / 29 / 1 | 100 / 99.7 / 93 |

*In the last row* `v3` answers 95% with 4 waves alone at its end, and 1% without 16. At 100,000 it answers 6% and 52%,
further from that end than the short runs, be it at theirs (17% and 28%, 23% and 34%) or before their rate goes down
(10% and 19%, 13% and 23%). At 396,000, before its own rate goes down, 8 waves alone already leave 99% right and 4
leave 51%. So its few waves came between 100,000 and 396,000 updates, and while the rate fell they became fewer still.

*After block 3*, at `c6`, removing characters does more harm than removing waves at 100,000, as in the short runs and
unlike at its end: 12% right against 37% without 16. With both rows after block 3 changed, 36 characters turned put 81%
of the answers on `u x + c`, 36 waves 46% on `q + d`. A turn of all 48 gives no more than 94%: one target in 19 is the
answer to a hidden pair, and those are still wrong.

### The road of `x`

At `b` and `c`, characters. A cell reads: the number chosen: right after removing them (after removing as many random
directions), right after removing all 48, share of the answers that a turn puts on `u x + c`. The numbers in the middle
and in brackets are of the sample.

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
for characters: 24 waves turned at both places move 77%, and 4 waves kept at both leave 70% right, 4 characters 17%.
In `s3` it is: 14 waves turned move 5%. The check, and then this program, took as many characters as hold 99% in both
rows and found the same in all five networks: turned, 41, 26, 46, 36 and 37 characters (`s4`, `s3`, `v3`, `path0`,
`path1`) move 100%, 100%, 100%, 99.6% and 99.2%, kept alone they leave at least 99.9% right. As many waves turned move
99%, 30%, 100%, 38% and 44%. Whether the components are taken out at `c7` alone or again after the last
write makes a difference of 2 points at most; at `c6` the last block rebuilds some of what was removed (`s4` 89% with
one removal, 70% with two more; `s3` 63% and 57%). Removed at `b6` and from the first six writes at `c`, the chosen
characters leave 16% right in `s4` and 4% or less in the other four runs.

**A turn that goes astray.** In `v3` at `b2`, 58% of the answers went to `12 x + c` when four characters were turned by
`u = 5`, and 0.3% to `5 x + c`. The logarithms are 42 and 1. This README first explained it so: 12 is a square and its
logarithm a multiple of 6, so `log x` modulo 6 reaches the answer by another way, one that the turn leaves as it was.
With factors that do not ask it to change (8, 27, 79) the same turn puts 90% of the answers on `u x + c`; that run was
foretold (prediction 14). *Only half of the explanation is right.* The check turned the characters by 20 random
factors, and the answers landed for every even logarithm, multiple of 6 or not. The two readings foretell different
things for the logarithms 2, 4 and 10 (`u = 25, 43, 53`), so this program ran them on the same file: 80% to 95% land.
With the 7 characters that hold 99% it is 93% to 95%, and still 2% to 3% for odd logarithms, even if all 48 are turned.
So what comes by another way is one bit, whether `x` is a square: the character 48, `±1`, which is 5% of the function
here. For an odd factor the network then answers as if turned by one of the even factors whose phases come nearest to
those asked for; for `u = 5`, by 12, 15 to 60 degrees off in the four characters. From where the bit comes neither
program has measured.

Factors with an even logarithm do not help everywhere. At `b2` in `path0`, `path1` and `s4` and at `b4` in `path1` and
`s3`, tried with 8, 27 and 79 afterwards and without a prediction, at most 24% land, the median 0% to 3%. There the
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
36%**, while the seen ones fall. None of the controls does this: as many characters kept leave 0.8% to 2.4%. On the
sample, where the waves alone leave 18%, 45% and 39% of the hidden triples right and the untouched networks 5.8%, 11.0%
and 13.3%, no draw of random directions made to match the waves gets above the untouched network: at most 6.8% are right
with the waves' number, 9.5% with their variance and 9.3% with both. (Draws that hold as much as the 11 characters, 58%
of the function against the waves' 38%, reach 15% in `s3`.) So a part of the sum is there before the answers show it,
and something else in the last row outvotes it. I had not foretold this; it was seen in the tables, as was the row
between the switch's two ends (124,000, 304,000, 181,000). The check gives the same numbers for all nine files.

After the switch what is left without the waves does not answer the seen triples either: 1.4% to 7.3% of them stay
right.

### Where the wrong answers go

Without its waves the last row of the long runs answers `c` itself, as if `x` were 0, in 50%, 74% and 80% of the
triples. After the other removals of chosen components `c` is the commonest wrong multiple of `x` in the short runs
too, in `path0` with 21% to 34% at `c6` to `c8`, in `path1` with 16% and 30% at `c8` but 7% to 8% at `c6` and `c7`. (An
earlier version of this text gave 16% to 34% for both.) Otherwise the answers scatter: no single distance from the
right answer gets more than 7% of the answers, no multiple of `x` more than 15% after a removal at `c6`, `s6` or at
`b`, but for `c` itself after one at `c7` or `c8` in `v3` and `s3` (18% to 28%).

### The other summand

This part has no independent check. In the long runs `c` is used in waves after block 3. Turning 10, 28 and 14 of them
(`s4`, `s3`, `v3`) moves 100%, 99.9% and 86% of the answers to `q + d`, as many characters 0%, 44% and 0%. In `v3` the
function of `c` can go altogether and 61% stay right: what is left of `c` stands with `x`. In the short runs too 65%
and 63% stay right without any of it, and by the rule neither basis of it is used.

## Two programs

[`capri_milli_remove_waves_check`](../capri_milli_remove_waves_check) asks the same of the same networks. Another agent
wrote it from the CUDA sources, without this folder's code or numbers, with its own forward pass, bases, controls and
predictions. `compare.sh` joins the outputs of the two wherever they made the same change. Its names for the places
count blocks: `c4` is `c8` here, `c3` is `c6`, `c2` is `c4`, and `b1`, `b2`, `b3` are `b2`, `b4`, `b6`.

**Where nothing is drawn by lot they agree to the last digit printed.** 185 changes on all 903,264 triples, at six
places of the five networks and in the nine files around the switch: every removal, with the size restored or not, once
or after every later write, and every keep of waves gives the same percent right among seen, held-out and hidden
triples to 0.01, the same loss and the same lead. So do the shares of variance, the numbers of components for 90%, the
clock's shares and the commonest wrong answers. (`v3` was read from the file of update 441,000 here and in part from
that of 441,047 there. At this precision it makes no difference.)

**What is drawn by lot differs from draw to draw.** `./compare.sh random` sets 272 medians of 20 draws against each
other: as many random directions and those of the same variance, removed and kept, seen and held-out triples, every place
that both programs changed. 246 of this program lie within the range of the check's 20 draws. Of the 26 others 24 are of
characters kept, the first line of the table below. Every place where that happened was drawn again with the check's
definition, and 50 of the 52 medians there now lie within its range. The other two are at `b` after block 1 in `s4`,
with two random directions kept: 71% here, 69% and 70% there. That is what either sample leaves right without any
function of `x` at all, 71% here and 69% and 70% there, against 70.5% of all triples; it is a difference of the samples.
The last 2 of the 26, of characters removed at `c8` in the short runs, are outside by 0.05 and 0.2 points. (An earlier
version counted 240 medians by a script that was not kept, and laid all the kept ones to the definition.)

**Where they differed by more than the sampling error**, the cause was looked for by running both on the same file. No
number was averaged.

| Difference | Cause | What was done |
| --- | --- | --- |
| Characters kept: up to 1.6 points more right here (`s3` at `c8`, 11 kept: 29.7% against 28.1%), and up to 22 more with random directions of the same variance kept (`s3` at `c4`) | Two definitions. Here the contrast at 0, which no character can hold, stays; there it goes. With `--contrast-goes` this program gives the check's numbers to 0.01, and the random keeps lie within its ranges but at one place, where the two samples differ | Both stand, each with its definition. No conclusion depends on it |
| Sweeps over the number of components: up to 4.6 points on seen and held-out triples (`path0` at `c6`), up to 18 on hidden ones (`v3` at `c8`, 8 waves removed) | This program's sample: 8 whole values of `c` out of 97, with some 40 of the 500 hidden pairs. On all triples it lies within 3.1 standard errors of the check's sample, which is drawn triple by triple, in all 210 comparisons | **Corrected here**: the sweeps are on all triples now. The random controls stay on the sample |
| Turned characters: `s4` at `b4` 62.6% here, 46.4% there; `path1` at `c6` 45.0% and 34.1% | Other shifts. By the same one, `u = 5^37 = 56`, both give the same share to 0.01. How many land depends on the shift: over 20 of them 31% to 85% in `s4` at `b4` | The range is given with the median, not three shifts alone |
| Both rows after block 3: turned characters 67% here, 72% there in `s3`, turned waves 78% and 83% in `s4` | One choice of components for both rows here, one for each row there. With one choice for both rows the check gives this program's numbers within 3 standard errors, in all five networks | Both stand |
| Wrong answers without the waves: here half to four fifths are `c`, there they "scatter" | The check left out the case that the answer is `c` itself. Counted, it is 49.51%, 73.53% and 80.17% in both programs | **Corrected there** |
| The stray turn in `v3`: `log x` modulo 6 here, only its parity there | The explanation here was wrong, see "A turn that goes astray" and prediction 17 | **Corrected here** |

**What only one program has.** The following numbers have no independent check: everything at `c7`, that is between the
attention and the feed-forward of block 4, and with it the statement in which half of the block the basis changes; the
function of the other summand, `s6`; the removals from many writes at once; random directions with the same number
*and* variance; the sets of waves that are not the largest, and the files of 90,000, 100,000 and 396,000 updates in runs
that go further. On the other side, the check alone changed `x` at every read of `b` by `c`.

**Two rules for "uses".** Here a removal or a turn that beats its controls is enough. There the turn by one shift,
named beforehand, has to move half of the answers, and removal and keep have to beat theirs as well. By that rule the
five characters of `s4` at `b4` fall just short, with 46%; by this one they pass.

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

   *Outcome.* **Held but for one point.** Measured with 4 / 8 / 16 removed: 100 / 22 / 1.1 in `s4`, 100 / 20 / 0.6 in
   `s3`, 100 / 62 / 1.0 in `v3`. `s3` at 8 is 16 points above its forecast of 3.9, where 10 were allowed. Without the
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

   *Outcome.* **Held in `s4` and `v3`, failed in `s3`.** 8 waves removed leave 39%, 89% and in `s3` 46% right, 8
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

    *Outcome.* **Held.** 90% (88% to 94% for the three factors). The explanation behind it is wrong all the same: any
    even logarithm does, see 17.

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

    *Outcome.* **The check is right, though one factor of three falls short of the 80%.** 79.7%, 82.6% and 94.8% land
    for the three factors, and with 7 characters 93% to 95%. Odd logarithms with 7 characters: 2.5%.

18. **Both copies after block 3 (`d6`), all five runs**, now with as many characters as hold 99% of the two functions
    together: turning them puts at least 99% on `u x + c`. As many waves turned put at most 75% on `q + d` in `s3`,
    `path0` and `path1`, and more than 90% in `s4` and `v3`.

    *Outcome.* **Held, but for one factor in `path1`.** 100%, 100%, 100%, 99.6% and 99.2% in the median, 98.4% for one
    of the three factors in `path1`. The waves put 30%, 38% and 44% there (60% at the most), and 99% and 100% in `s4`
    and `v3`.

### Predictions made after a review

A reviewer of this README objected to the sentence that the long runs *need* 9, 11 and 13 waves. These are the waves
that hold 90% of the function of `x`; the sweeps above already show that 4 of them alone keep 95% to 99.9% right. They
split each set in two and found either half enough. So 19 is not blind; 20 and 21 are written from the clock's forecast
for every subset of the chosen waves (`--foretell`, which runs no changed network). They also noted that the runs without
hidden pairs differ from the long ones in length too, 100,000 updates against 441,000. For 22 only the untouched file
was read, but the table around the switch had shown what the last row of `v3` is like at 172,000. All four were
committed before their own runs.

19. **Either half of the chosen waves is enough** (last row, all triples). Kept alone, `39, 42, 44, 48` and
    `36, 38, 27, 18, 29` in `s4`, `48, 8, 43, 23, 42` and `3, 36, 27, 17, 34, 4` in `s3`, `22, 9, 37, 2, 13, 39` and
    `8, 48, 42, 32, 21, 18, 17` in `v3` each leave at least 95% right, and each half removed at least 99%.

    *Outcome.* **Held but for one half.** Kept alone 99.9% and 98.0%, 99.9% and 100%, 99.9% and 99.9%. Removed 100% and
    100%, 100% and 98.5%, 100% and 100%: without `3, 36, 27, 17, 34, 4` `s3` falls short of the 99%.
20. **No wave is needed, and no two are.** Each of the 33 chosen waves removed by itself leaves at least 99.9% right,
    and so does every pair of them, 169 in all; every three at least 99.5%.

    *Outcome.* **Held.** Every one, every pair and every three leave 100.00% of the held-out triples of the sample.
21. **How many are enough.** Of all sets of a size kept alone, the best one first leaves 99% right at 3, 4 and 4 waves
    (`s4`, `s3`, `v3`), and every one does from 6, 8 and 9 waves on, each number to within one. If it took nearly all of
    the 9, 11 and 13 before every set did, the word *need* would have been right.

    *Outcome.* **Held.** The best set does it from 4, 4 and 4 on (the best three leave 98% in `s4`), every set from 6, 8
    and 9 on. For the worst sets the forecast was too low, by up to 48 points (six waves in `v3`): with few waves the
    network does better than its clock alone.

    The forecast, percent of all triples right for the worst / the median / the best set of a size:

    | Waves in the set | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | `s4`, kept alone | 2 / 2 / 2 | 2 / 7 / 22 | 4 / 78 / 99.7 | 23 / 99.9 / 100 | 88 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | |
    | `s3`, kept alone | 2 / 2 / 2 | 2 / 3 / 9 | 2 / 24 / 92 | 4 / 82 / 100 | 14 / 99.8 / 100 | 51 / 100 / 100 | 98 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
    | `v3`, kept alone | 1 / 1 / 1 | 1 / 1 / 4 | 1 / 9 / 84 | 1 / 56 / 99.9 | 3 / 94 / 100 | 7 / 99.8 / 100 | 31 / 100 / 100 | 88 / 100 / 100 | 99.7 / 100 / 100 |
    | `s4`, removed | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 99.7 / 100 / 100 | 89 / 100 / 100 | 32 / 99.8 / 100 | 14 / 86 / 99 | 3 / 22 / 50 | |
    | `s3`, removed | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 98 / 100 / 100 | 53 / 100 / 100 | 15 / 99.8 / 100 | 4 / 84 / 100 | 2 / 26 / 92 | 2 / 4 / 10 |
    | `v3`, removed | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 98 / 100 / 100 | 86 / 100 / 100 | 56 / 100 / 100 | 35 / 99 / 100 | 6 / 89 / 100 |
22. **`v3` at 100,000 updates**, with its hidden pairs, the length of the short runs and the initial weights of `path0`:
    is it like them or like its own end? If the length makes the difference, then at `c8` 16 waves removed leave 15% to
    50% of the held-out triples right (28% and 34% in the short runs, 1.0% at its end), 16 waves kept at least 60% (89%
    and 88%; 100%), 4 waves kept at most 40% (17% and 23%; 95%), and at `c6` 16 characters removed at most 15% (4% and
    4%; 99%). With both rows after block 3 changed at once, 36 characters turned put at least 90% on `u x + c` and 36
    waves at most 60% on `q + d` (`path0`: 99.6% and 38%). If it is the hidden pairs, at most 5% are right without 16
    waves at `c8`, and at least 80% without 16 characters at `c6`.

    *Outcome.* **It is not like its own end, but three of the six numbers failed.** At `c8` 52% are right without 16
    waves and 51% with them alone, 2 points above and 9 below what was asked: it leans on waves less than the short runs
    do. 4 waves alone leave 6%, which held. At `c6` 12% are right without 16 characters, held. In both rows the 36
    characters move 81%, not 90%, and the waves 46%, held. Neither sign of the other reading is there.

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
./collect_all.sh                                         # every run, 3 hours on 3 threads of a busy machine, 0.6 GB
./table.sh                                               # the tables above
./compare.sh                                             # the comparison with the outputs of the check
./compare.sh random                                      # the same for what is drawn by lot
```

`WEIGHTS` names the folder with the runs of `capri_milli_mixed` and `capri_milli_v3` if it is not `..`. `runs/` has
more than the tables: loss, lead, the commonest wrong answers, every sweep and the range of every control, for the
seen, held-out and hidden triples.

## What the numbers cannot show

- **Other seeds.** Every run here is one seed of one recipe, and `v3` and `path0` start from the same weights. The
  random draws and the shifts are repeated, the networks are not.
- **What hiding pairs does.** The long runs hide 500 pairs and have 441,000 updates, the short ones hide none and have
  100,000. Only one side of the comparison exists: `v3` at 100,000 updates was read here, a run without hidden pairs at
  441,000 was never trained.
- **How few components are enough, but for the last row of the long runs.** A number of components in the tables is
  that which holds 90% or 99% of a function. All sets were tried only there, on the sample; elsewhere only the largest,
  in their order.
- **Which operation reads a component.** A turn that moves the answer shows that something later reads the turned
  components as they are. It does not say which head or unit does.
- **That a place without effect is without `x`.** Only the mean over the triples with the same `x` (and `c`) is
  changed. What a row says about `x` together with `b` stays, and after all 48 waves are gone from `c7` 4% to 11% are
  still right in the long runs.
- **Variance against basis.** Where the chosen components are the function's principal directions, a control with the
  same number and the same variance is nearly the same space (overlap 0.9 and more at `c8` in the long runs), and only
  the turns and the other basis can tell. Where a removal is marked `r`, as at most places where characters were
  removed, the harm may be that of the variance: there the turns alone speak for the basis, and where they do not land,
  nothing does. In the last row of the long runs even the turns do not tell, since 42 or 43 characters turned move every
  answer as well: there the small number of waves that is enough speaks for them.
- **Much more at `c8` than the comparison of the bases.** The scores are one matrix away from that row. A removal there
  takes the components out of the scores and does nothing else, and that a turn lands follows from what a keep shows.
  The comparison with as many characters is the part that could have gone the other way.
- **Rows that no network makes.** A changed row is one that training never saw. That it breaks an answer is weaker
  evidence than that it moves it to a foretold place.
- **The rule's thresholds**, 10 points and one half, are choices. `c6` in the short runs misses the second with 48% and
  45%, against 8% and 7% for the other basis.
