# Do trained networks hold a / b in characters and add in waves?

## Question

`q = (a / b + c) mod 97` takes two steps, and each is simple in a basis of its own. Write `x = a / b`. The Dirichlet
characters are the waves of the logarithm, `χ(v) = exp(2πi k log v / 96)`, and turn the division into a product: `χ(x)
= χ(a) χ̄(b)`. The additive waves `ψ(v) = exp(2πi k v / 97)` do that for the sum: `ψ(x + c) = ψ(x) ψ(c)`. Nothing in
the training of [`capri_milli_v3`](../capri_milli_v3) or [`capri_milli_mixed`](../capri_milli_mixed) names either
basis: the networks are trained on the answers alone. `capri_milli_mixed` names both in its README and in the programs
that analyze its networks, `src/analysis.rs` among them. Its training, `recipe`, does not use them.

Do the trained networks hold `x` in characters and the sum in waves? In which block does the basis change? And does
the change come together with the right answers on pairs `(x, c)` that were never trained on?

Nothing is trained here. The program reads 51 weight files that five runs kept, and one draw of initial weights.

## What is measured

The network reads `a, b, c` and has four blocks, each an attention and a feed-forward, and each of the two adds a
write to the stream. The answer is read at `c`. The stream is measured nine times at `b` and at `c`: on the table's
row and after each of the eight writes, over all 903,264 triples (at `b`, over all 9,312 pairs).

- **The function of `x`** is the mean of the stream over all triples with the same `x`. Its variance over that of the
  stream is its share. In the same way for `c` and for `x + c`.
- **`x` at each `c`** is wider: the mean over the triples with the same `(x, c)`, less its mean over `x` at each `c`.
  It is everything in the stream at `c` that depends on `x` through the quotient, alone or together with `c`. A
  product `ψ(x) ψ(c)` is in it as a wave of `x`, a product `χ(x) f(c)` as a character. The function of `x + c` is a
  part of it.
- **In characters, in waves.** Each function is written in both bases, with a frequency `k` and its mirror counted
  as one: 48 characters, 48 waves. Two numbers sum up each basis: the largest share that one of them has of the
  function, and the smallest number of them that together hold 90%.
- **At 0.** A character says nothing at 0, so the shares of the characters are of the values at `x ≠ 0`, and those of
  the waves of all 97. How much of the function the characters leave out, its *part at 0*, stands beside them.
- **The clock** is the mean score of a class by its distance from the answer. Its share is of the scores' mean square,
  each triple's mean taken off.

The definitions are those of `analyze` and `spectral` in `capri_milli_mixed`, so the numbers can be compared with its
README; `x` at each `c` and the nulls below are new.

### What nothing looks like

Spread evenly, a function has 2.1% in each of the 48, and 43 or 44 of them hold 90%. That is also what a pure
character looks like in waves, and a pure wave in characters (22 if only its cosine is there, which is even).

A function of few entries is uneven by chance. So each is also read 100 times with its values *dealt out* to the
numbers at random. That is not enough. The mean over all pairs `(a, b)` with one quotient is itself an operation of
the group: of a product `u(a) v(b)` it is `Σ u(x b) v(b)`, summed over `b`, whose spectrum in characters is the
product of the spectra of `u` and `v`. Two uneven spectra multiplied are more uneven, so `x` leans to characters even
if `u` and `v` are random. Networks that know nothing pass this first null: at the three initial weights read here,
the largest character lies above all 100 dealings in 6 of 24 readings of `x` at `b`, and in 18 of 24 of `x` at each
`c`. No wave does. The function of `x + c` leans to waves for the same reason.

The second null leans as the network does. *Rename* the numbers: before the table is read, the tokens 1 to 96 are
exchanged by a random permutation, as if 17 were called 62. The network makes the same rows as before, each at another
triple, and what it has learned about multiplying and adding the numbers is lost. The rows of an initial table are
independent draws, so an initial network and its renamings are alike in distribution.

**By chance**, below, means the largest share in any of the 100 dealings and 100 renamings. In 13 initial networks,
ten of them drawn for this, 533 functions were read, and one character and one wave were above chance. Of the readings
of `x` at `b` and at each `c`, 104 each, the largest character was above all dealings in 34 and in 76.

For `x + c` there is a third question, whether the network adds at all. If the summands alone are renamed, all that it
makes of `x` and of `c` stays and only the sum is lost. After block 4, `x + c` then has between 0% and 1.8% of the
stream in every file. That is how much the function has when nothing is added.

## What it found

Three runs hide 500 of the 9,409 pairs `(x, c)` whole and train for 441,047 updates: `s4` and `s3`, seeds 4 and 3 of
`capri_milli_mixed`, and `v3`, seed 0 of `capri_milli_v3`. Two shorter runs of `capri_milli_v3` hide none.

*Right* is in percent: triples trained on / the other held-out ones / those of the hidden pairs. A cell of the last
five columns reads share of the stream (part at 0): largest character / characters for 90%, largest wave / waves for
90%, shares in percent. **Bold** is above chance. So `58.8 (1): **28.1** / 16, 3.8 / 40` says that 58.8% of the stream
is this function and 1% of the function is its value at 0. Of the rest the largest character holds 28.1%, more than by
chance, and 16 of them hold 90%. The largest wave has 3.8% of the whole function, no more than by chance, and it takes
40 waves for 90%. For `c` and `x + c` the part at 0 is at most 3% and left out.

The table has 35 of the 52 readings. Left out, and in `runs/`, are `s4` at 20,000 and 150,000; `s3` at 0, 304,000 and
330,000; `v3` at 300,000 and the draw of its initial weights; and the runs without hidden pairs at 10,000, 25,000,
60,000, 90,000 and 96,000.

| Run | Update | Right | Clock, % | `x` at `b` after block 3 | `x` at each `c`, at `c` after block 3 | `x` at each `c`, at `c` after block 4 | `c` at `c` after block 3 | `x + c` at `c` after block 4 |
| --- | ---: | --- | ---: | --- | --- | --- | --- | --- |
| `s4` | 0 | 1.05 / 1.06 / 0.60 | 0.0 | 0.2 (62): 2.9 / 42, 2.5 / 43 | 0.1 (77): 3.1 / 43, 2.2 / 43 | 0.2 (77): 3.0 / 43, 2.2 / 43 | 80.5: 2.7 / 43, 2.6 / 43 | 0.0: 2.8 / 42, 2.9 / 42 |
|  | 50,000 | 88.82 / 87.92 / 0.60 | 7.8 | 51.0 (0): **35.0** / 11, 4.5 / 39 | 69.5 (3): **40.2** / 6, 2.6 / 42 | 81.9 (2): **20.9** / 23, 2.7 / 43 | 26.4: **4.3** / 42, **3.0** / 43 | 6.8: 2.7 / 42, **4.0** / 40 |
|  | 100,000 | 98.43 / 98.16 / 0.73 | 14.0 | 58.8 (1): **28.1** / 16, 3.8 / 40 | 70.0 (1): **28.5** / 22, 2.7 / 42 | 81.4 (1): **14.7** / 35, 3.5 / 42 | 24.4: **4.7** / 42, **5.4** / 41 | 11.4: **4.1** / 41, **8.6** / 36 |
|  | 120,000 | 98.02 / 97.80 / 2.82 | 25.5 | 58.2 (1): **26.0** / 16, 3.8 / 40 | 67.6 (2): **25.5** / 25, 2.9 / 42 | 79.2 (2): **12.8** / 36, **5.2** / 42 | 26.4: **4.4** / 42, **8.9** / 38 | 13.3: 3.1 / 42, **15.3** / 23 |
|  | 123,000 | 98.77 / 98.67 / 20.86 | 42.2 | 58.4 (1): **24.7** / 18, 3.8 / 40 | 65.0 (2): **22.6** / 28, 3.2 / 42 | 77.8 (2): **10.5** / 38, **7.2** / 40 | 28.6: **4.2** / 43, **11.2** / 33 | 17.3: 2.6 / 43, **17.7** / 10 |
|  | 124,000 | 99.40 / 99.36 / 58.75 | 53.8 | 58.5 (1): **22.2** / 19, 4.2 / 41 | 64.1 (2): **21.3** / 29, 3.3 / 42 | 78.2 (2): **8.8** / 39, **8.5** / 39 | 29.4: **4.0** / 43, **11.7** / 29 | 21.3: 2.3 / 43, **18.6** / 8 |
|  | 125,000 | 99.37 / 99.31 / 91.12 | 63.3 | 58.9 (1): **22.2** / 18, 3.8 / 41 | 63.8 (2): **18.9** / 30, 3.3 / 42 | 78.3 (2): **7.3** / 39, **10.8** / 37 | 28.7: **4.3** / 42, **11.3** / 26 | 25.5: 2.3 / 43, **19.7** / 8 |
|  | 127,250 | 99.84 / 99.80 / 99.24 | 71.9 | 60.0 (1): **17.6** / 17, 3.6 / 41 | 63.3 (2): **16.5** / 29, 3.5 / 42 | 79.6 (2): **5.7** / 41, **11.3** / 33 | 27.3: **4.5** / 42, **10.4** / 24 | 29.7: 2.2 / 43, **16.9** / 8 |
|  | 396,000 | 99.89 / 99.88 / 99.83 | 72.6 | 60.1 (1): **13.7** / 23, 3.4 / 42 | 57.0 (1): **16.1** / 25, 3.8 / 42 | 80.4 (1): 3.2 / 42, **10.7** / 23 | 33.7: **3.4** / 43, **11.4** / 26 | 31.0: 2.2 / 43, **13.3** / 10 |
|  | 441,047 | 100 / 100 / 100 | 96.9 | 50.5 (0): **10.0** / 23, 3.2 / 42 | 21.4 (3): **17.2** / 22, **4.5** / 42 | 94.0 (1): 2.4 / 43, **12.3** / 9 | 76.6: 2.7 / 43, **12.0** / 10 | 87.6: 2.2 / 43, **12.5** / 9 |
| `s3` | 50,000 | 88.39 / 87.73 / 1.00 | 7.9 | 18.0 (5): **52.7** / 2, 3.2 / 41 | 62.2 (4): **26.4** / 10, 2.8 / 42 | 79.9 (3): **14.8** / 17, 2.7 / 43 | 30.8: **5.9** / 43, **2.9** / 42 | 7.2: 3.4 / 42, **3.9** / 41 |
|  | 200,000 | 92.49 / 92.28 / 1.02 | 10.0 | 39.9 (2): **36.5** / 6, 3.4 / 42 | 65.8 (3): **19.4** / 14, 2.6 / 43 | 79.7 (2): **10.2** / 24, 2.9 / 43 | 28.4: **10.2** / 42, **3.5** / 42 | 9.4: 3.2 / 42, **6.2** / 38 |
|  | 290,000 | 99.21 / 99.05 / 1.84 | 19.9 | 55.4 (1): **28.3** / 7, 3.0 / 41 | 68.4 (4): **16.5** / 16, 2.7 / 43 | 83.3 (3): **8.6** / 29, **4.6** / 42 | 27.0: **9.2** / 42, **7.9** / 39 | 13.1: 3.0 / 42, **14.2** / 32 |
|  | 300,000 | 98.45 / 98.25 / 9.81 | 30.2 | 57.7 (1): **25.7** / 8, 2.9 / 42 | 67.0 (4): **15.1** / 16, 2.9 / 43 | 81.6 (3): **8.2** / 30, **6.3** / 42 | 27.9: **8.5** / 42, **10.2** / 36 | 14.8: 2.7 / 43, **18.3** / 22 |
|  | 303,000 | 99.30 / 99.28 / 49.44 | 46.0 | 60.0 (1): **22.9** / 9, 2.7 / 42 | 66.3 (4): **12.5** / 17, 3.1 / 42 | 81.4 (3): **6.6** / 34, **7.4** / 40 | 28.6: **8.0** / 42, **10.7** / 32 | 19.3: 2.3 / 43, **16.6** / 10 |
|  | 305,000 | 98.07 / 98.05 / 91.57 | 61.8 | 60.8 (1): **20.9** / 10, 2.7 / 42 | 63.9 (5): 10.3 / 18, 3.1 / 42 | 79.8 (3): 5.2 / 37, **8.6** / 37 | 29.7: **9.7** / 42, **12.6** / 25 | 27.0: 2.2 / 43, **15.0** / 8 |
|  | 307,000 | 98.67 / 98.63 / 97.78 | 69.9 | 63.3 (1): **20.4** / 12, 2.9 / 42 | 63.2 (6): 10.0 / 19, 3.1 / 42 | 81.2 (3): 4.5 / 38, **10.3** / 33 | 30.8: **13.2** / 42, **12.5** / 26 | 35.9: 2.2 / 43, **16.0** / 8 |
|  | 396,000 | 96.79 / 96.73 / 95.69 | 68.9 | 54.0 (1): **11.7** / 19, 3.3 / 43 | 44.8 (6): **11.2** / 19, 3.3 / 42 | 78.2 (3): 4.1 / 38, **9.7** / 26 | 44.1: **29.0** / 40, **8.9** / 36 | 38.5: 2.2 / 43, **12.2** / 10 |
|  | 441,047 | 100 / 100 / 100 | 92.4 | 44.5 (6): **27.3** / 15, 2.9 / 42 | 20.9 (7): **36.4** / 12, 2.9 / 42 | 78.4 (2): **7.1** / 42, **11.7** / 11 | 59.6: **22.3** / 41, **9.7** / 28 | 64.8: 2.2 / 43, **13.1** / 10 |
| `v3` | 20,000 | 8.37 / 5.01 / 1.00 | 1.9 | 3.4 (79): **64.8** / 3, 2.6 / 43 | 63.5 (5): **72.3** / 3, 2.8 / 43 | 74.1 (3): **71.3** / 3, 2.9 / 42 | 26.8: 2.7 / 43, **3.0** / 43 | 1.8: 2.5 / 42, 4.4 / 40 |
|  | 40,000 | 92.54 / 90.23 / 1.00 | 9.0 | 7.4 (25): **83.7** / 3, 4.0 / 40 | 64.2 (3): **20.9** / 23, 3.4 / 42 | 77.3 (2): **14.6** / 30, 3.1 / 42 | 30.4: 2.8 / 43, **3.2** / 42 | 7.9: **3.4** / 43, **6.2** / 38 |
|  | 100,000 | 99.69 / 99.62 / 1.04 | 12.4 | 11.0 (28): **42.4** / 10, 5.4 / 40 | 65.3 (3): **14.4** / 31, 3.0 / 42 | 80.6 (2): **9.9** / 37, 3.0 / 42 | 31.0: **2.9** / 43, **3.5** / 42 | 11.7: **4.3** / 42, **5.6** / 38 |
|  | 160,000 | 99.92 / 99.89 / 2.73 | 20.6 | 8.4 (25): **30.7** / 12, 7.2 / 39 | 63.4 (2): **12.1** / 33, 3.4 / 42 | 80.7 (1): **9.1** / 37, **5.0** / 41 | 33.5: **3.1** / 43, **7.1** / 40 | 14.9: 3.4 / 42, **12.9** / 28 |
|  | 172,000 | 99.85 / 99.83 / 11.88 | 27.9 | 8.6 (19): **29.0** / 12, 7.9 / 39 | 61.3 (2): **11.2** / 34, 4.0 / 42 | 79.5 (1): **8.4** / 38, **6.3** / 40 | 35.3: 2.9 / 43, **8.4** / 38 | 17.2: 2.6 / 42, **16.7** / 20 |
|  | 181,000 | 99.83 / 99.79 / 52.14 | 39.6 | 9.3 (14): **27.4** / 12, 8.1 / 38 | 59.1 (2): **11.2** / 35, **5.1** / 41 | 77.7 (1): **8.0** / 38, **8.0** / 38 | 36.5: 2.8 / 43, **8.8** / 35 | 21.4: 2.5 / 42, **18.6** / 14 |
|  | 189,000 | 99.87 / 99.86 / 90.62 | 49.6 | 12.8 (11): **26.3** / 12, 8.0 / 39 | 57.8 (2): **10.0** / 36, **5.5** / 40 | 76.3 (1): **6.3** / 39, **9.6** / 36 | 36.4: 2.5 / 42, **8.9** / 33 | 24.9: 2.3 / 43, **15.8** / 13 |
|  | 207,000 | 99.94 / 99.93 / 99.08 | 56.1 | 16.0 (7): **21.5** / 13, 7.5 / 39 | 56.7 (2): **10.2** / 37, **5.5** / 39 | 76.2 (1): **5.3** / 40, **10.0** / 33 | 35.0: 3.0 / 42, **8.6** / 33 | 27.3: 2.2 / 43, **12.7** / 12 |
|  | 396,000 | 99.98 / 99.97 / 99.91 | 65.6 | 33.6 (3): **19.7** / 8, 3.5 / 41 | 58.0 (1): 6.7 / 39, **6.1** / 37 | 78.7 (1): 3.7 / 42, **8.1** / 31 | 29.5: **4.5** / 42, **8.9** / 34 | 25.4: 2.3 / 43, **10.8** / 11 |
|  | 441,000 | 100 / 100 / 100 | 91.1 | 4.6 (11): **33.5** / 7, 3.6 / 41 | 45.9 (1): 5.1 / 37, **11.3** / 28 | 90.4 (1): 3.0 / 42, **11.9** / 13 | 52.9: 2.4 / 43, **12.8** / 14 | 75.9: 2.2 / 43, **13.6** / 11 |
| `v3`, no pair hidden, seed 0 | 20,000 | 5.55 / 3.21 / – | 1.4 | 3.6 (74): **85.3** / 3, 2.3 / 43 | 50.5 (7): **94.2** / 1, 2.4 / 43 | 79.5 (4): **95.2** / 1, 2.2 / 43 | 40.9: 2.5 / 42, **3.6** / 37 | 1.3: 2.6 / 42, 3.7 / 42 |
|  | 30,000 | 85.12 / 83.24 / – | 11.8 | 4.2 (62): **37.2** / 4, 3.4 / 41 | 66.0 (4): **24.2** / 12, 3.5 / 40 | 84.1 (2): **13.7** / 22, 4.1 / 41 | 32.3: **2.9** / 43, **3.5** / 40 | 8.5: 2.8 / 43, **9.9** / 30 |
|  | 100,000 | 100 / 100 / – | 18.8 | 7.6 (54): **62.1** / 3, 3.8 / 40 | 68.2 (2): **17.6** / 18, 3.3 / 42 | 85.0 (1): **10.5** / 32, 3.6 / 41 | 26.5: **3.1** / 43, **4.1** / 40 | 15.4: **5.7** / 42, **7.2** / 33 |
| the same, seed 1 | 20,000 | 32.10 / 27.96 / – | 6.5 | 8.6 (28): **75.9** / 2, 4.3 / 37 | 63.4 (4): **58.8** / 4, 3.9 / 39 | 86.8 (2): **35.8** / 6, 3.2 / 40 | 34.8: **3.4** / 42, **4.2** / 37 | 5.3: 2.7 / 42, 5.0 / 36 |
|  | 30,000 | 96.64 / 95.85 / – | 13.2 | 11.2 (10): **70.0** / 3, 4.9 / 36 | 69.5 (2): **43.7** / 14, 3.6 / 40 | 85.5 (2): **20.2** / 32, 4.1 / 41 | 28.8: **3.4** / 42, **4.6** / 39 | 10.3: **3.8** / 42, **12.6** / 33 |
|  | 100,000 | 100 / 100 / – | 20.7 | 19.3 (6): **57.6** / 3, 4.7 / 37 | 74.3 (2): **41.1** / 16, 3.7 / 41 | 87.8 (2): **16.0** / 34, **4.2** / 41 | 24.5: **3.2** / 42, **4.7** / 40 | 16.7: **6.6** / 41, **10.9** / 32 |

**Run by run.**

- `s4`, one run of one seed. At the end `a / b` stands in characters at `b` and the sum in waves at `c`; the basis
  changes in block 4. The characters are many: after block 3, 23 of the 48 hold 90%, and the largest has 10.0% against
  7.3% by chance. Waves of `x + c` are there while the hidden pairs are still guessed. In the updates in which
  these come right, the waves overtake the characters.
- `s3`, one run of one seed: the same, but `c` stands in both bases to the end.
- `v3`, one run of one seed: the same as `s4`, but the basis changes over blocks 3 and 4, and in the last file `x` is
  at most 4.6% of the stream at `b`.
- `v3` with no pair hidden, two runs, seeds 0 and 1. `a / b` stands in characters at `b`. At `c` a part of the sum
  stands in waves, but in the 100,000 updates of these runs the waves do not overtake the characters. Every held-out
  triple is answered right.

**Characters at `b`.** The 49 files with trained weights give 392 readings, eight writes each. The largest character
of `x` is above chance in 382. 98 of the readings are after the two writes of block 4, and nothing that reaches the
answer reads those, for the answer is read at `c`. Over the six writes that a later block can read the count is 286 of
294. The ten readings not above chance are early: all eight of seed 1 without hidden pairs at 10,000, where 98.8% or
more of the function is its value at 0 and 2% of the triples are right, and the two of block 1 in `s4` at 20,000. The
largest wave is above chance in one reading, by 0.2 points, and it never takes fewer than 29 waves to hold 90%. It is
not one character but several: 23, 15 and 7 hold 90% after block 3 at the end of `s4`, `s3` and `v3`.

Two things temper this. The characters speak of `x ≠ 0` only, and the value at 0 is more than half of the function in
60 of the 392 readings and more than a quarter in 95. In the last file of seed 0 without hidden pairs it is 54% after
block 3, so the largest character, 62.1% of the rest, is 29% of the whole. And `x` need not be much of the stream at
`b`: at the end of the long runs it has its largest share after block 3, 50.5% in `s4` and 44.5% in `s3`, but 4.6% in
`v3`. With the numbers renamed it would be 1.1%, 3.4% and 0.7% at most.

**Waves at `c`, at the end of the long runs.** After the last write 9, 11 and 13 waves hold 90% of all that depends on
`x` at `c`, and it takes 43, 42 and 42 characters. Most of the stream is then a function of the answer, 88%, 65% and
76%, and 9 to 11 waves hold 90% of it. In `s4` and `v3` the other summand is there in waves too: 10 and 14 of them
hold 90% of the function of `c` after block 3, and no character is above chance. In `s3` it is in both bases. The
character 23 has 22.3% of that function, more than twice the largest wave (9.7%), as it has 22.7% of the table's rows
against 11.4%. It also keeps 7.1% of `x` at each `c` after block 4, where 4.3% is chance.

In `s4` and `s3` the four largest waves of the table's rows and of `x + c` are the same four, 36, 38, 39, 42 and 3, 8,
36, 48, and they are among the six largest of the clock. In `v3` they differ: 22, 32, 37, 42 in the table's rows and
8, 9, 22, 48 in `x + c`, all but 9 among the six largest of the clock.

**In which block does the basis change?** The characters / waves for 90% of `x` at each `c`, write by write (attention,
then feed-forward) in the last files:

- `s4`: 1/44, 1/35 · 1/36, 2/42 · 11/42, 22/42 · 41/30, **43/9**. In block 4. Its attention brings `x` over partly in
  waves, its feed-forward finishes. After block 3 the function of `x + c` has 0.1% of the stream, after block 4 88%.
- `s3`: 1/44, 1/44 · 1/33, 2/42 · 4/40, 12/42 · 33/40, **42/11**. In block 4 too; `x + c` goes from 0.0% to 65%.
- `v3`: 1/43, 1/43 · 5/43, 19/41 · 30/40, 37/28 · 38/22, **42/13**. Over blocks 3 and 4. The feed-forward of block 3
  leaves 18% of the stream a function of `x + c`, that of block 4 76%.

**Does the change come with the right answers on hidden pairs?** The waves do not: they are there long before. What
falls in the updates in which the hidden pairs come right is a change of rank, in all three long runs.

- *Before.* A guess is right in 1.03%. In the function of `x + c` after block 4 the waves stand clearly above chance
  in `s4` at 100,000, where the largest has 8.6% against 4.0% by chance, in `s3` at 200,000, 6.2% against 3.9%, and in
  `v3` at 40,000, 6.2% against 4.1%. The function itself has 11.4%, 9.4% and 7.9% of the stream there, more than ten
  times what it would have without adding. Yet 0.73%, 1.02% and 1.00% of the hidden pairs are right. In `s4` and `s3`
  the largest wave is just above chance already at 50,000. In `x` at each `c` these waves are thinned out, as `x + c`
  is only 11 of its 81 points in `s4` at 100,000. There they rise above chance later, at 120,000, 290,000 and 160,000.
  `capri_milli_mixed` found the same in the scores of `s4`: "The clock is there long before the switch, and the table
  outvotes it." With the table's term taken out, the model of 100,000 answers 95.6% of the hidden pairs right.
- *During.* In `x` at each `c` the largest wave overtakes the largest character while the hidden pairs go from 59% to
  91% right in `s4` and from 10% to 49% in `s3`. In `v3` the two are level, 8.0%, at 52%.
- *After.* With 97.8% to 99.2% of the hidden pairs right it still takes 33 waves in each. At 396,000, in the last
  files read before the learning rate is lowered to 0, it takes 23, 26 and 31, and the clock has 73%, 69% and 66% of
  the scores. Only the last tenth of training brings the 9, 11 and 13 waves and a clock of 97%, 92% and 91%, some
  90,000 updates or more after the hidden pairs came right.

**With no pair hidden the characters stay ahead, and the held-out half is right all the same.** At the end of these
two runs the function of `x + c` has 15.4% and 16.7% of the stream after block 4, and at most 0.8% without adding. Its
largest wave has 7.2% and 10.9% of it, against 3.9% and 4.1% by chance, and has been above chance since 25,000. So a
part of the sum stands in waves here too. But of all that depends on `x`, characters hold more: the largest has 10.5%
and 16.0%, the largest wave 3.6% and 4.2%, about what chance gives (4.1% and 4.0%). The clock has 19% and 21% of the
scores. So right answers on the held-out half come without the change of rank. Whether they need the waves that are
there was not measured. Every pair `(x, c)` was trained on in these runs, so they do not say what the networks would
answer on a new one.

## Checks

- Tests on known functions: a pure wave, a pure character, the value at 0 alone, random values, a stream put together of
  a character of `x`, waves of `c` and of `x + c` and a part of `b`, a stream of noise, and scores that are a clock.
- Tests of the nulls. Renaming the rows that a network left in the stream gives the same functions as running the
  network on a table with its rows exchanged. In 100 streams of random products `u(a) v(b)` the largest character of
  `x` is above every dealing in 45 and above every renaming in none. In 100 of random products `u(x) v(c)` the largest
  wave of `x + c` is above every dealing in 55, and the function's share above every renaming of `c` in none.
- The forward pass was taken from the experiment `capri_milli_conditions` (commit `beee7c6e0`, not on `main` when this
  was written). A test here compares every state at both positions and the scores with an FP64 model written index by
  index, for both programs' activations and file layouts.
- `analyze` of `capri_milli_mixed`, an FP64 program of its own, was run on `s4` at 123,000. All 33 shares of `x`, `c`
  and `x + c` and the four largest characters and waves of each, 264 numbers, agree to the last digit printed, 0.1%.
- The clock's two parts agree within 0.1 points with the recorded `spectral` output at the 17 updates that both read.
- The run's logs score 16,384 triples of each part in BF16; this program in FP32 is within 0.0026 of their shares.

```sh
cargo test --release
cargo build --release
# 62 readings into runs/, 40 minutes on 6 threads of a busy machine; the arguments are the two folders of runs:
./collect.sh
# one file, 22 to 97 s and 1.1 GB:
target/release/capri-milli-bases --program capri_milli_v3 --seed 0 --hide-pairs 500 WEIGHTS
```

`runs/` has every function after every write with its nulls, its share with the numbers renamed (for `x + c` also with
the summands alone renamed) and its four largest characters and waves, and as the last line of each file its row of
the table above. `x` at each `c` in the scores has the first null alone.

## What the numbers cannot show

- **That a network uses a basis.** These are shares of the stream's variance. No character or wave was taken out to see
  what breaks. The clock and the hidden pairs are also tied by algebra: every part of the scores that is no clock lifts
  the answers by 0 on the mean over all pairs (`sum_lift_nonClock` in `src/Transformer/TwoBases/Roads.lean`), so that
  they rise together is no separate evidence.
- **That a function of `x + c` was added up.** A network that looks each pair up and writes down the row of its answer
  has one too, in the basis in which the answers' rows stand. The measurement of the stream alone does not tell the two
  apart; for `s4` the scores do, in the README of `capri_milli_mixed`.
- **What sits in small directions.** A share weighs a direction by its variance, and the next block need not. The
  waves that block 4's attention brings to `c` may be read out of directions at `b` that hold too little to show here.
  A wave is a sum of characters with the Gauss sums as weights, so a linear map can take it from a stream that
  holds many characters. The last files say where a function that is narrow in characters is replaced by one that is
  narrow in waves, not which operation computes it.
- **Cause or exact time.** The files around the switch are 1,000 to 12,000 updates apart, others up to 246,000. That the
  largest wave overtakes the largest character when about half of the hidden pairs are right was noticed after looking.
- **A level of significance.** "Above chance" compares with the largest of 200 relabellings, reading by reading. The
  readings of one file, and of neighbouring files, are not independent.
- **Other seeds.** `v3` is one run of one seed. `s3` and `s4` are one run each of two seeds of the other program, and
  the runs without hidden pairs one run each of seeds 0 and 1. The change over two blocks was seen in `v3` alone.
