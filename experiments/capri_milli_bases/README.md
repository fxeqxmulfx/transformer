# Do trained networks hold a / b in characters and add in waves?

## Question

`q = (a / b + c) mod 97` takes two steps, and each is simple in a basis of its own. Write `x = a / b`. The Dirichlet
characters are the waves of the logarithm, `χ(v) = exp(2πi k log v / 96)`, and turn the division into a product:
`χ(x) = χ(a) χ̄(b)`. The additive waves `ψ(v) = exp(2πi k v / 97)` do that for the sum: `ψ(x + c) = ψ(x) ψ(c)`. Nothing in
[`capri_milli_v3`](../capri_milli_v3) or [`capri_milli_mixed`](../capri_milli_mixed) names either basis: the networks
are trained on the answers alone.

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
  product `ψ(x) ψ(c)` is in it as a wave of `x`, a product `χ(x) f(c)` as a character.
- **In characters, in waves.** Each function is written in both bases, with a frequency `k` and its mirror counted
  as one: 48 characters, 48 waves. Two numbers sum up each basis: the largest share that one of them has of the
  function, and the smallest number of them that together hold 90%.
- **The clock** is the mean score of a class by its distance from the answer. Its share is of the scores' mean square,
  each triple's mean taken off.

The definitions are those of `analyze` and `spectral` in `capri_milli_mixed`, so the numbers can be compared with its
README; `x` at each `c` is new. A character says nothing at 0, so its shares are of the values at `x ≠ 0`. The program
prints how much of each function that leaves out.

**What nothing looks like.** Spread evenly, a function has 2.1% in each of the 48, and 43 or 44 of them hold 90%.
That is also what a pure character looks like in waves, and a pure wave in characters (22 if only its cosine is
there, which is even). A function of few entries is uneven by chance. So each function is also read 100 times with its
values dealt out to the numbers at random: *by chance*, below, means the largest share in any of those 100. The
initial weights are the other null.

## What it found

Three runs hide 500 of the 9,409 pairs `(x, c)` whole and train for 441,047 updates: `s4` and `s3`, seeds 4 and 3 of
`capri_milli_mixed`, and `v3`, seed 0 of `capri_milli_v3`. Two shorter runs of `capri_milli_v3` hide none.

*Right* is in percent: triples trained on / the other held-out ones / those of the hidden pairs. A cell
of the last five columns reads share of the stream: largest character / characters for 90%, largest wave / waves for
90%, shares in percent. So `58.8: 28.1 / 16, 3.8 / 40` says that 58.8% of the stream is this function, that its largest
character holds 28.1% of it and 16 characters hold 90%, but its largest wave only 3.8%, and it takes 40 waves.

| Run | Update | Right | Clock, % | `x` at `b` after block 3 | `x` at each `c`, at `c` after block 3 | `x` at each `c`, at `c` after block 4 | `c` at `c` after block 3 | `x + c` at `c` after block 4 |
| --- | ---: | --- | ---: | --- | --- | --- | --- | --- |
| `s4` | 0 | 1.05 / 1.06 / 0.60 | 0.0 | 0.2: 2.9 / 42, 2.5 / 43 | 0.1: 3.1 / 43, 2.2 / 43 | 0.2: 3.0 / 43, 2.2 / 43 | 80.5: 2.7 / 43, 2.6 / 43 | 0.0: 2.8 / 42, 2.9 / 42 |
|  | 50,000 | 88.82 / 87.92 / 0.60 | 7.8 | 51.0: 35.0 / 11, 4.5 / 39 | 69.5: 40.2 / 6, 2.6 / 42 | 81.9: 20.9 / 23, 2.7 / 43 | 26.4: 4.3 / 42, 3.0 / 43 | 6.8: 2.7 / 42, 4.0 / 40 |
|  | 100,000 | 98.43 / 98.16 / 0.73 | 14.0 | 58.8: 28.1 / 16, 3.8 / 40 | 70.0: 28.5 / 22, 2.7 / 42 | 81.4: 14.7 / 35, 3.5 / 42 | 24.4: 4.7 / 42, 5.4 / 41 | 11.4: 4.1 / 41, 8.6 / 36 |
|  | 120,000 | 98.02 / 97.80 / 2.82 | 25.5 | 58.2: 26.0 / 16, 3.8 / 40 | 67.6: 25.5 / 25, 2.9 / 42 | 79.2: 12.8 / 36, 5.2 / 42 | 26.4: 4.4 / 42, 8.9 / 38 | 13.3: 3.1 / 42, 15.3 / 23 |
|  | 123,000 | 98.77 / 98.67 / 20.86 | 42.2 | 58.4: 24.7 / 18, 3.8 / 40 | 65.0: 22.6 / 28, 3.2 / 42 | 77.8: 10.5 / 38, 7.2 / 40 | 28.6: 4.2 / 43, 11.2 / 33 | 17.3: 2.6 / 43, 17.7 / 10 |
|  | 124,000 | 99.40 / 99.36 / 58.75 | 53.8 | 58.5: 22.2 / 19, 4.2 / 41 | 64.1: 21.3 / 29, 3.3 / 42 | 78.2: 8.8 / 39, 8.5 / 39 | 29.4: 4.0 / 43, 11.7 / 29 | 21.3: 2.3 / 43, 18.6 / 8 |
|  | 125,000 | 99.37 / 99.31 / 91.12 | 63.3 | 58.9: 22.2 / 18, 3.8 / 41 | 63.8: 18.9 / 30, 3.3 / 42 | 78.3: 7.3 / 39, 10.8 / 37 | 28.7: 4.3 / 42, 11.3 / 26 | 25.5: 2.3 / 43, 19.7 / 8 |
|  | 127,250 | 99.84 / 99.80 / 99.24 | 71.9 | 60.0: 17.6 / 17, 3.6 / 41 | 63.3: 16.5 / 29, 3.5 / 42 | 79.6: 5.7 / 41, 11.3 / 33 | 27.3: 4.5 / 42, 10.4 / 24 | 29.7: 2.2 / 43, 16.9 / 8 |
|  | 396,000 | 99.89 / 99.88 / 99.83 | 72.6 | 60.1: 13.7 / 23, 3.4 / 42 | 57.0: 16.1 / 25, 3.8 / 42 | 80.4: 3.2 / 42, 10.7 / 23 | 33.7: 3.4 / 43, 11.4 / 26 | 31.0: 2.2 / 43, 13.3 / 10 |
|  | 441,047 | 100 / 100 / 100 | 96.9 | 50.5: 10.0 / 23, 3.2 / 42 | 21.4: 17.2 / 22, 4.5 / 42 | 94.0: 2.4 / 43, 12.3 / 9 | 76.6: 2.7 / 43, 12.0 / 10 | 87.6: 2.2 / 43, 12.5 / 9 |
| `s3` | 50,000 | 88.39 / 87.73 / 1.00 | 7.9 | 18.0: 52.7 / 2, 3.2 / 41 | 62.2: 26.4 / 10, 2.8 / 42 | 79.9: 14.8 / 17, 2.7 / 43 | 30.8: 5.9 / 43, 2.9 / 42 | 7.2: 3.4 / 42, 3.9 / 41 |
|  | 200,000 | 92.49 / 92.28 / 1.02 | 10.0 | 39.9: 36.5 / 6, 3.4 / 42 | 65.8: 19.4 / 14, 2.6 / 43 | 79.7: 10.2 / 24, 2.9 / 43 | 28.4: 10.2 / 42, 3.5 / 42 | 9.4: 3.2 / 42, 6.2 / 38 |
|  | 290,000 | 99.21 / 99.05 / 1.84 | 19.9 | 55.4: 28.3 / 7, 3.0 / 41 | 68.4: 16.5 / 16, 2.7 / 43 | 83.3: 8.6 / 29, 4.6 / 42 | 27.0: 9.2 / 42, 7.9 / 39 | 13.1: 3.0 / 42, 14.2 / 32 |
|  | 300,000 | 98.45 / 98.25 / 9.81 | 30.2 | 57.7: 25.7 / 8, 2.9 / 42 | 67.0: 15.1 / 16, 2.9 / 43 | 81.6: 8.2 / 30, 6.3 / 42 | 27.9: 8.5 / 42, 10.2 / 36 | 14.8: 2.7 / 43, 18.3 / 22 |
|  | 303,000 | 99.30 / 99.28 / 49.44 | 46.0 | 60.0: 22.9 / 9, 2.7 / 42 | 66.3: 12.5 / 17, 3.1 / 42 | 81.4: 6.6 / 34, 7.4 / 40 | 28.6: 8.0 / 42, 10.7 / 32 | 19.3: 2.3 / 43, 16.6 / 10 |
|  | 305,000 | 98.07 / 98.05 / 91.57 | 61.8 | 60.8: 20.9 / 10, 2.7 / 42 | 63.9: 10.3 / 18, 3.1 / 42 | 79.8: 5.2 / 37, 8.6 / 37 | 29.7: 9.7 / 42, 12.6 / 25 | 27.0: 2.2 / 43, 15.0 / 8 |
|  | 307,000 | 98.67 / 98.63 / 97.78 | 69.9 | 63.3: 20.4 / 12, 2.9 / 42 | 63.2: 10.0 / 19, 3.1 / 42 | 81.2: 4.5 / 38, 10.3 / 33 | 30.8: 13.2 / 42, 12.5 / 26 | 35.9: 2.2 / 43, 16.0 / 8 |
|  | 396,000 | 96.79 / 96.73 / 95.69 | 68.9 | 54.0: 11.7 / 19, 3.3 / 43 | 44.8: 11.2 / 19, 3.3 / 42 | 78.2: 4.1 / 38, 9.7 / 26 | 44.1: 29.0 / 40, 8.9 / 36 | 38.5: 2.2 / 43, 12.2 / 10 |
|  | 441,047 | 100 / 100 / 100 | 92.4 | 44.5: 27.3 / 15, 2.9 / 42 | 20.9: 36.4 / 12, 2.9 / 42 | 78.4: 7.1 / 42, 11.7 / 11 | 59.6: 22.3 / 41, 9.7 / 28 | 64.8: 2.2 / 43, 13.1 / 10 |
| `v3` | 20,000 | 8.37 / 5.01 / 1.00 | 1.9 | 3.4: 64.8 / 3, 2.6 / 43 | 63.5: 72.3 / 3, 2.8 / 43 | 74.1: 71.3 / 3, 2.9 / 42 | 26.8: 2.7 / 43, 3.0 / 43 | 1.8: 2.5 / 42, 4.4 / 40 |
|  | 40,000 | 92.54 / 90.23 / 1.00 | 9.0 | 7.4: 83.7 / 3, 4.0 / 40 | 64.2: 20.9 / 23, 3.4 / 42 | 77.3: 14.6 / 30, 3.1 / 42 | 30.4: 2.8 / 43, 3.2 / 42 | 7.9: 3.4 / 43, 6.2 / 38 |
|  | 100,000 | 99.69 / 99.62 / 1.04 | 12.4 | 11.0: 42.4 / 10, 5.4 / 40 | 65.3: 14.4 / 31, 3.0 / 42 | 80.6: 9.9 / 37, 3.0 / 42 | 31.0: 2.9 / 43, 3.5 / 42 | 11.7: 4.3 / 42, 5.6 / 38 |
|  | 160,000 | 99.92 / 99.89 / 2.73 | 20.6 | 8.4: 30.7 / 12, 7.2 / 39 | 63.4: 12.1 / 33, 3.4 / 42 | 80.7: 9.1 / 37, 5.0 / 41 | 33.5: 3.1 / 43, 7.1 / 40 | 14.9: 3.4 / 42, 12.9 / 28 |
|  | 172,000 | 99.85 / 99.83 / 11.88 | 27.9 | 8.6: 29.0 / 12, 7.9 / 39 | 61.3: 11.2 / 34, 4.0 / 42 | 79.5: 8.4 / 38, 6.3 / 40 | 35.3: 2.9 / 43, 8.4 / 38 | 17.2: 2.6 / 42, 16.7 / 20 |
|  | 181,000 | 99.83 / 99.79 / 52.14 | 39.6 | 9.3: 27.4 / 12, 8.1 / 38 | 59.1: 11.2 / 35, 5.1 / 41 | 77.7: 8.0 / 38, 8.0 / 38 | 36.5: 2.8 / 43, 8.8 / 35 | 21.4: 2.5 / 42, 18.6 / 14 |
|  | 189,000 | 99.87 / 99.86 / 90.62 | 49.6 | 12.8: 26.3 / 12, 8.0 / 39 | 57.8: 10.0 / 36, 5.5 / 40 | 76.3: 6.3 / 39, 9.6 / 36 | 36.4: 2.5 / 42, 8.9 / 33 | 24.9: 2.3 / 43, 15.8 / 13 |
|  | 207,000 | 99.94 / 99.93 / 99.08 | 56.1 | 16.0: 21.5 / 13, 7.5 / 39 | 56.7: 10.2 / 37, 5.5 / 39 | 76.2: 5.3 / 40, 10.0 / 33 | 35.0: 3.0 / 42, 8.6 / 33 | 27.3: 2.2 / 43, 12.7 / 12 |
|  | 396,000 | 99.98 / 99.97 / 99.91 | 65.6 | 33.6: 19.7 / 8, 3.5 / 41 | 58.0: 6.7 / 39, 6.1 / 37 | 78.7: 3.7 / 42, 8.1 / 31 | 29.5: 4.5 / 42, 8.9 / 34 | 25.4: 2.3 / 43, 10.8 / 11 |
|  | 441,000 | 100 / 100 / 100 | 91.1 | 4.6: 33.5 / 7, 3.6 / 41 | 45.9: 5.1 / 37, 11.3 / 28 | 90.4: 3.0 / 42, 11.9 / 13 | 52.9: 2.4 / 43, 12.8 / 14 | 75.9: 2.2 / 43, 13.6 / 11 |
| `v3`, no pair hidden, seed 0 | 30,000 | 85.12 / 83.24 / – | 11.8 | 4.2: 37.2 / 4, 3.4 / 41 | 66.0: 24.2 / 12, 3.5 / 40 | 84.1: 13.7 / 22, 4.1 / 41 | 32.3: 2.9 / 43, 3.5 / 40 | 8.5: 2.8 / 43, 9.9 / 30 |
|  | 100,000 | 100 / 100 / – | 18.8 | 7.6: 62.1 / 3, 3.8 / 40 | 68.2: 17.6 / 18, 3.3 / 42 | 85.0: 10.5 / 32, 3.6 / 41 | 26.5: 3.1 / 43, 4.1 / 40 | 15.4: 5.7 / 42, 7.2 / 33 |
| the same, seed 1 | 30,000 | 96.64 / 95.85 / – | 13.2 | 11.2: 70.0 / 3, 4.9 / 36 | 69.5: 43.7 / 14, 3.6 / 40 | 85.5: 20.2 / 32, 4.1 / 41 | 28.8: 3.4 / 42, 4.6 / 39 | 10.3: 3.8 / 42, 12.6 / 33 |
|  | 100,000 | 100 / 100 / – | 20.7 | 19.3: 57.6 / 3, 4.7 / 37 | 74.3: 41.1 / 16, 3.7 / 41 | 87.8: 16.0 / 34, 4.2 / 41 | 24.5: 3.2 / 42, 4.7 / 40 | 16.7: 6.6 / 41, 10.9 / 32 |


**Run by run.**

- `s4`, one run of one seed: yes to both. `a / b` stands in characters at `b`, the sum in waves at `c`. The basis changes
  in block 4, and in the same stretch of updates in which the hidden pairs come right.
- `s3`, one run of one seed: the same.
- `v3`, one run of one seed: the same, but the basis changes over blocks 3 and 4.
- `v3` with no pair hidden, two runs, seeds 0 and 1: only the first half. `a / b` stands in characters at `b`. At `c` the
  waves do not take over in the 100,000 updates of these runs, and yet every held-out triple is answered right.

**Characters at `b`.** After each of the eight writes, in all 49 files with trained weights, the largest character of `x`
is above chance. The largest wave is above it in one of these 392 readings, by 0.2 points, and it never takes fewer
than 29 waves to hold 90%. It is not one character but several: 23, 15 and 7 hold 90% after block 3 at the end of `s4`,
`s3` and `v3`.

**Waves at `c`, at the end of the long runs.** After the last write 9, 11 and 13 waves hold 90% of all that depends on
`x` at `c`, and 43, 42 and 42 characters, about what an even spread gives. Most of the stream is then a function of the
answer, 88%, 65% and 76%, and 9 to 11 waves hold 90% of it. The other summand is there in waves too: 10, 28 and 14 of
them hold 90% of the function of `c` after block 3. In `s4` and `s3` the four largest waves of the table's rows and of
`x + c` are the same four, 36, 38, 39, 42 and 3, 8, 36, 48, and they are among the six largest of the clock. In `v3` they
differ: 22, 32, 37, 42 in the table's rows and 8, 9, 22, 48 in `x + c`, all but 9 among the six largest of the clock.

**In which block does the basis change?** The characters / waves for 90% of `x` at each `c`, write by write (attention,
then feed-forward) in the last files:

- `s4`: 1/44, 1/35 · 1/36, 2/42 · 11/42, 22/42 · 41/30, **43/9**. In block 4. Its attention brings `x` over partly in
  waves, its feed-forward finishes. After block 3 the function of `x + c` has 0.1% of the stream, after block 4 88%.
- `s3`: 1/44, 1/44 · 1/33, 2/42 · 4/40, 12/42 · 33/40, **42/11**. In block 4 too; `x + c` goes from 0.0% to 65%.
- `v3`: 1/43, 1/43 · 5/43, 19/41 · 30/40, 37/28 · 38/22, **42/13**. Over blocks 3 and 4. The feed-forward of block 3
  leaves 18% of the stream a function of `x + c`, that of block 4 76%.

**Does the change come with the right answers on hidden pairs? It falls in the same stretch of updates in all three
long runs, but it begins earlier and ends much later.**

- *Before.* After block 4 the largest wave of `x` rises above chance at 120,000 in `s4`, 290,000 in `s3` and 160,000 in
  `v3`, with 2.8%, 1.8% and 2.7% of the hidden pairs right. The file read before it is not above chance in any of the three.
- *During.* There the largest wave overtakes the largest character while the hidden pairs go from 59% to 91% right
  in `s4` and from 10% to 49% in `s3`. In `v3` the two are level, 8.0%, at 52%.
- *After.* With 97.8% to 99.2% of the hidden pairs right it still takes 33 waves in each. At 396,000, in the last files
  read before the learning rate is lowered to 0, it takes 23, 26 and 31, and the clock has 73%, 69% and 66% of the scores.
  Only the last tenth of training brings the 9, 11 and 13 waves and a clock of 97%, 92% and 91%, some 90,000 updates or
  more after the hidden pairs came right.

**Right answers on the held-out half need no such change.** The two runs without hidden pairs end with every triple
right. There `x` at `c` leans to characters even after block 4: the largest has 10.5% and 16.0%, and 32 and 34 of them
hold 90%, but 41 waves. The largest wave is about at chance (3.6% against 4.1%, 4.2% against 4.0%), and the clock has
19% and 21% of the scores. Every pair `(x, c)` was trained on in these runs, so they do not say what the networks would
answer on a new one.

The initial weights show neither basis (the first row; those of `s3` and a draw for `v3` are alike). The function of `x`
has at most 0.2% of the stream, no character or wave in the table's five columns has more than 3.5% of its function, and
at least 42 of either hold 90%.

## Checks

- Tests on known functions: a pure wave, a pure character, the value at 0 alone, random values, a stream put together of
  a character of `x`, waves of `c` and of `x + c` and a part of `b`, a stream of noise, and scores that are a clock.
- The forward pass is that of the experiment `capri_milli_conditions` (branch `cr-measure`). A test compares every state at
  both positions and the scores with an FP64 model written index by index, for both programs' activations and file
  layouts.
- `analyze` of `capri_milli_mixed`, an FP64 program of its own, was run on `s4` at 123,000. All 33 shares of `x`, `c`
  and `x + c` and the four largest characters and waves of each, 264 numbers, agree to the last digit printed, 0.1%.
- The clock's two parts agree within 0.1 points with the recorded `spectral` output at the 17 updates that both read.
- The run's logs score 16,384 triples of each part in BF16; this program in FP32 is within 0.0026 of their shares.

```sh
cargo test --release
cargo build --release
./collect.sh          # 52 readings into runs/, about 7 minutes on 6 threads and 0.25 GB; arguments: the two folders of runs
target/release/capri-milli-bases --program capri_milli_v3 --seed 0 --hide-pairs 500 WEIGHTS   # one file, 7 to 12 s
```

`runs/` has every function after every write with its nulls and its four largest characters and waves, and as the last
line of each file its row of the table above.

## What the numbers cannot show

- **That a network uses a basis.** These are shares of the stream's variance. No character or wave was taken out to see
  what breaks. The clock and the hidden pairs are also tied by algebra: every part of the scores that is no clock lifts
  the answers by 0 on the mean over all pairs (`sum_lift_nonClock` in `src/Transformer/TwoBases/Roads.lean`), so that
  they rise together is no separate evidence.
- **What sits in small directions.** A share weighs a direction by its variance, and the next block need not. The
  waves that block 4's attention brings to `c` may be read out of directions at `b` that hold too little to show here.
  A wave is a sum of characters with the Gauss sums as weights, so a linear map can take it from a stream that
  holds many characters. The last files say where a function that is narrow in characters is replaced by one that is
  narrow in waves, not which operation computes it.
- **Cause or exact time.** The files around the switch are 1,000 to 12,000 updates apart, others up to 246,000. That the
  largest wave overtakes the largest character when about half of the hidden pairs are right was noticed after looking.
- **Other seeds.** `v3` is one run of one seed. `s3` and `s4` are one run each of two seeds of the other program, and the
  runs without hidden pairs one run each of seeds 0 and 1. The change over two blocks was seen in `v3` alone.
