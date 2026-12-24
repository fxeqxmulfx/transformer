# When do two conditions for right answers hold in trained Capri-Milli v3?

## Question

[`capri_milli_v3`](../capri_milli_v3) answers `q = (a / b + c) mod 97` after some runs and not after others.
Two conditions on its weights are enough for a right answer, each by a line of algebra given below. Do the
trained networks satisfy them? From which update on? And do the failed runs fail them?

Nothing is trained here. The program reads 229 weight files that 13 recorded runs kept. Eight of the runs
kept only their last weights. The other five kept a file every 1,000 updates, and of these the program reads
**all files of the last tenth of the updates and a sample before it**: every 5,000 updates in the long run,
and the updates listed in `collect.sh` in the four short ones. What is said below of a range of updates is
said of the files measured in it. The networks change from one file to the next, in the last tenth too, so
the files between two measured ones may differ from both.

**SPREAD.** A cell is a pair `(a / b, c)`. Its 96 triples have one answer, and about 48 of them are trained
on, the *seen* ones. Write `h` for the row of the stream that the readout sees and `e_q` for the row of the
table that stands for `q`, so that `h · e_q` is the score of `q`. Take a seen triple of the cell, with row
`h'`. It *certifies* another one, with row `h`, if at every wrong `q` its margin `h' · (e_answer − e_q)` is
larger than

- `|(h − h') · (e_answer − e_q)|`, the exact form, or
- `|h − h'| |e_answer − e_q|`, the norm form, which implies the exact one by Cauchy and Schwarz.

The margin of the second triple is that of the first plus `(h − h') · (e_answer − e_q)`, so it stays
positive: a certified triple is answered right. The norm form has a picture. The least
`margin / |e_answer − e_q|` of the seen triple is the distance from `h'` to the nearest row that is answered wrong, its *radius*
below, and `h` must be nearer than that.

**CLOCK.** Read the scores of a triple from its answer on, and take the mean over all 903,264 triples:

`score(triple, answer + d) = clock(d) + rest(triple, d)`.

The *gap* is `clock(0)` minus the largest `clock(d)` at `d ≠ 0`. A triple is answered right if the gap is
above its largest `rest(d) − rest(0)`, so also if it is above something larger. Three forms, each implied by
the one before:

1. `2 max |rest(d)|`, the one of the theorem `Transformer.TwoBases.right_of_two_mul_lt`;
2. `max rest(d) − min rest(d)`, which does not change when a constant is added to all scores of a triple, as
   the answer does not;
3. `max (rest(d) − rest(0))` over `d ≠ 0`.

The uniform condition is that the gap is above the largest of these over all triples at once.

## Method

`model.rs` runs the network in FP32 on every triple: positions `a` and `b` do not see `c`, so 97 rows and
9,312 rows serve all 903,264 windows. `split.rs` repeats `shuffled_triples` and `hide_pairs` of the program
for the seed of the run. One weight file takes 6 to 9 seconds on 6 free threads and 0.4 GB.

Three checks. A test compares the scores with an FP64 model written index by index: they agree to
0.0002, and to 10⁻¹¹ when `model.rs` runs in FP64 (`--features double`). Another checks that a split
has every triple once and trains on no hidden pair. And the program prints the shares and losses of the run's
own log beside its own, for the same triples:

| Scored by the log | Files | Largest difference of a share | of a loss |
| --- | ---: | ---: | ---: |
| whole halves, after the last update | 9 | 0.0007 | 0.0015 |
| the first 16,384 triples of each part | 220 | 0.0026 | 0.0089 |

The recorded program computes in BF16, this one in FP32. Rounding the weights and the stream to BF16 in a
copy of this program moved its shares and losses by as much, so the differences are of the size that this
rounding makes. The copy did not repeat the program's order of rounding, nor its numbers digit for digit.

```sh
cargo test --release
cargo build --release
./collect.sh                  # 229 weight files into runs/, about 40 minutes; the argument is the folder of the runs
target/release/capri-milli-conditions --seed 0 --hide-pairs 500 WEIGHTS   # one file
cargo run --release --features double --target-dir target/double -- --lower-offset 15 WEIGHTS
```

## What it found

Shares are of whole parts: *seen* / *held-out*, triples not trained on whose cell was / *hidden*, the 48,000
triples of 500 cells with no triple in training. A dash says that the run hid no pair, and "−n" that all but
`n` triples. SPREAD is the share of held-out triples that some seen one certifies; beside it are the
medians, over the held-out triples, of the distance to the nearest seen triple of the cell and of the
largest radius of one. CLOCK is in its third form: the gap, the largest value over all triples, and the
share of the triples whose own value is below the gap.

| Run | Update | Right, % | SPREAD exact, % | norm, % | Distance, radius | Gap | Largest | Below the gap, % |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| rate 0.003, seed 0 | 1,000 | 2.07 / 2.04 / – | 2.03 | 1.19 | 0.02, 0.00 | 0.2 | 3.2 | 2.04 / 2.01 / – |
| | 20,000 | 5.55 / 3.21 / – | 2.74 | 0.88 | 0.67, 0.00 | 2.2 | 17.6 | 4.51 / 2.62 / – |
| | 26,000 | 61.9 / 58.1 / – | 57.8 | 0.71 | 0.62, 0.19 | 8.0 | 21.2 | 22.2 / 20.0 / – |
| | 30,000 | 85.1 / 83.2 / – | 83.2 | 2.5 | 0.64, 0.37 | 10.7 | 26.5 | 50.2 / 47.8 / – |
| | 60,000 | 99.02 / 98.88 / – | 98.88 | 5.2 | 0.97, 0.65 | 15.3 | 37.5 | 90.9 / 90.1 / – |
| | 90,000 | 99.03 / 98.92 / – | 98.92 | 4.7 | 1.03, 0.70 | 16.1 | 44.0 | 92.3 / 91.7 / – |
| | 98,000 | 100 / 100 / – | 100 | 39.0 | 0.83, 0.86 | 19.0 | 24.8 | −244 / −387 / – |
| | 100,000 | 100 / 100 / – | 100 | 59.9 | 0.76, 0.93 | 20.3 | 24.5 | 100 / −40 / – |
| the same again | 100,000 | 100 / −36 / – | −36 | 36.4 | 0.67, 0.71 | 18.0 | 23.5 | 100 / −161 / – |
| rate 0.003, seed 1 | 100,000 | 100 / 100 / – | 100 | 75.6 | 0.66, 0.98 | 22.4 | 25.2 | −2 / −17 / – |
| 500 pairs hidden, long, seed 0 | 40,000 | 92.5 / 90.2 / 1.0 | 90.2 | 0.44 | 1.19, 0.55 | 12.4 | 47.0 | 85.8 / 83.0 / 1.0 |
| | 100,000 | 99.69 / 99.62 / 1.0 | 99.62 | 3.0 | 1.27, 0.87 | 17.6 | 58.2 | 99.0 / 98.8 / 1.0 |
| | 180,000 | 99.73 / 99.71 / 44.3 | 99.71 | 5.4 | 1.33, 1.01 | 16.6 | 66.0 | 92.0 / 91.8 / 11.8 |
| | 200,000 | 99.90 / 99.88 / 96.8 | 99.88 | 1.9 | 1.56, 1.08 | 16.2 | 64.3 | 98.5 / 98.4 / 81.0 |
| | 300,000 | −266 / −265 / 99.65 | −265 | 1.6 | 1.91, 1.23 | 16.3 | 51.7 | 99.5 / 99.5 / 97.4 |
| | 396,000 | −92 / −112 / −41 | −113 | 3.4 | 2.02, 1.33 | 17.7 | 35.0 | 99.6 / 99.5 / 97.4 |
| | 411,000 | 100 / 100 / 100 | 100 | 20.5 | 1.81, 1.61 | 20.1 | 28.7 | −1 / −6 / 99.86 |
| | 412,000 | −55 / −51 / −6 | −51 | 7.1 | 1.96, 1.47 | 18.8 | 71.5 | 99.7 / 99.7 / 98.5 |
| | 428,000 | 100 / 100 / −38 | 100 | 82.3 | 1.15, 1.60 | 16.6 | 24.1 | 100 / −4 / 99.8 |
| | 435,000 | 100 / 100 / 100 | 100 | −1 | 0.51, 1.99 | 15.1 | 18.0 | 100 / −1 / 100 |
| | 436,000 | 100 / 100 / 100 | 100 | −1 | 0.48, 2.01 | 15.0 | **14.1** | **100 / 100 / 100** |
| | 437,000 | 100 / 100 / 100 | 100 | −1 | 0.47, 2.05 | 15.0 | **11.7** | **100 / 100 / 100** |
| | 438,000 | 100 / 100 / 100 | 100 | −1 | 0.46, 2.05 | 15.0 | 15.8 | 100 / 100 / −1 |
| | 439,000 | 100 / 100 / 100 | 100 | −1 | 0.45, 2.06 | 15.0 | **14.8** | **100 / 100 / 100** |
| | 440,000 | 100 / 100 / 100 | 100 | −1 | 0.45, 2.07 | 15.0 | **13.7** | **100 / 100 / 100** |
| | 441,000 | 100 / 100 / 100 | 100 | −1 | 0.45, 2.07 | 15.0 | **13.9** | **100 / 100 / 100** |
| 500 pairs hidden, short, seed 0 | 100,000 | 100 / −29 / 1.0 | −29 | 17.2 | 1.00, 0.89 | 17.8 | 58.1 | 100 / −122 / 1.0 |
| the same, seed 1, failed | 100,000 | 23.3 / 1.84 / 0.4 | 1.58 | 0.75 | 2.54, 0.27 | 1.4 | 31.5 | 22.4 / 1.7 / 0.4 |
| rate 0.01, seed 0, failed | 100,000 | 19.3 / 16.2 / – | 15.0 | 1.03 | 0.54, 0.04 | 3.4 | 10.4 | 1.8 / 1.6 / – |
| rate 0.01, seed 1, failed | 100,000 | 3.17 / 1.73 / – | 1.29 | 1.03 | 0.82, 0.00 | 0.2 | 5.2 | 3.0 / 1.7 / – |
| rate 0.01, seed 2, failed | 100,000 | 18.6 / 14.3 / – | 12.9 | 0.84 | 0.51, 0.05 | 5.0 | 17.5 | 3.0 / 2.3 / – |
| SiLU, rate 0.01, seed 0 | 100,000 | 100 / 100 / – | 100 | −15 | 0.32, 1.81 | 14.3 | 21.9 | −48 / −47 / – |
| SiLU, rate 0.01, seed 1, failed | 100,000 | 18.9 / 15.9 / – | 14.4 | 0.87 | 0.75, 0.05 | 3.2 | 13.0 | 5.5 / 4.6 / – |
| SiLU, rate 0.01, seed 2, failed | 100,000 | 3.49 / 1.69 / – | 1.20 | 0.77 | 1.09, 0.00 | 0.2 | 7.7 | 3.3 / 1.6 / – |
| SiLU, rate 0.003, seed 0 | 100,000 | 98.0 / 90.4 / – | 90.3 | 0.56 | 1.42, 0.56 | 12.0 | 40.3 | 63.6 / 53.2 / – |

In all 229 files no certified triple and no triple below the gap is answered wrong. It could not be
otherwise, so this checks the program and not the network.

**Both conditions come after the right answers, not before them.** In the long run the network
answers 99.6% of the held-out half at update 100,000. In the 60 files measured from there to 395,000 the norm
form certifies 0.4% to 8.3% of that half, and in the 24 files from 396,000 to 419,000 2.1% to 20.5%. Then it
climbs: 47% at 424,000, 82% at 428,000, all but one triple from 435,000 on. All 903,264 answers are right at
411,000, not in the 14 files after it, again at 426,000 and 431,000, and in every file from 433,000 on. The
clock covers all triples for the first time at 436,000, 25,000 updates after the answers were first all right
and 3,000 after they stayed so. In both runs of 100,000 updates without hidden pairs that kept their weights,
every answer is right from 98,000 on, and neither condition holds for all triples in any measured file.

**Both arrive with the end of training.** The last tenth of the updates lowers the rate to 0. In the long
run that begins at 396,942. Until then the triples of a cell do not draw together: the median distance to
the nearest seen one grows from 1.3 at 100,000 to 2.0, more than the radius, which grows too. In the last
tenth it stays between 1.8 and 2.1 up to 421,000 and then falls to 0.45, while the radius rises to 2.07. No
run was trained as long without the cooldown, so whether the rate or the time does this is not known.

**The exact form of SPREAD says little more than that the answers are right.** A margin `m` of the second
triple and `m'` of the first pass it exactly when `0 < m < 2 m'`. So it asks for the right answer itself,
and adds that a seen neighbour has at least half of each margin. In every file above 95% of the held-out
half it misses fewer than 40 of the triples that are answered right. In failed runs the gap is wider: 1.2 to
1.5 points at the end of three of the six.

**The norm form loses almost everything to directions that do not matter.** At update 300,000 it certifies
1.6% of the triples and the exact form all right ones. The rows of a cell then lie further apart than the
radius, but not in the directions that separate the answers. A theorem that bounds `|h − h'|` alone will not
reach these networks before the cooldown.

**SPREAD cannot speak of hidden pairs.** Their cells have no seen triple. The long run answers all 48,000 of
them.

**CLOCK holds in one form and at the end of one run.** The third form holds for all 903,264 triples, hidden
pairs included, in six files of the long run: after update 436,000, 437,000, 439,000, 440,000 and 441,000 and
after the last one, 441,047. The gap is 15.0 in all of them, and the largest value is 14.1, 11.7, 14.8, 13.7
and twice 13.9.

**The clock condition is reached, lost and reached again.** At 438,000, between the second and the third of
these files, one hidden triple has 15.8 against a gap of 15.0. It is answered right all the same. So the
condition at one update does not carry over to the next file, and nothing here shows that it would last if
the run went on.

The second form holds in the first of the six files by 0.05 and fails in the others, for one or two triples
each. The first form holds in none of the 229 files. It comes nearest in the last one, 41.6 against 15.0. It is
so far off because it counts a constant in a triple's scores, which has no say in the answer: without it 41.6
becomes 15.7. A theorem for these networks should bound `rest(d) − rest(0)` and not `|rest|`.

**The clock on the seen triples does not carry over to hidden pairs.** The short run with hidden pairs has
every seen triple below the gap, all but 122 of the held-out ones, and 1.0% right on the hidden pairs. The
rest there is as large as 58. So the condition has to be asked of the hidden triples themselves, and that
takes their answers.

**The share below the gap follows the switch, later.** While the long run learns the hidden pairs, the gap
alone answers for 12% of them at 180,000, where 44% are right, 81% at 200,000, where 97% are, and 97% at
300,000. The gap does not grow in that time. It stays between 15.7 and 18.1 in every measured file up to
396,000; it is the rest that shrinks.

**The failed runs fail both**, by far. At most 1.1% of the held-out half is certified in the norm form and
at most 4.6% lies below the gap. The gap itself is at most 5.0, against 12.0 or more in every run that
passes 90%.

## What a wall without holes would need

The theorems in `RightAnswers.lean` say that a run stays right if a wall of the energy, the mean loss plus
the penalties, surrounds its start. AdamW does not decay the offsets of LeRoPE, so the penalties do not see
them. `RightRoom.lean` proves what follows: a wall without holes is above the start by at most what lowering
the offset of any one band adds to the mean loss. The last band, 15, turns by less than 0.0004 radian at the
three positions when its offset is at most 0, and lowering the offset only brings this nearer to 0. How much
can that add? Three files, in FP64 (`--features double`), with the mean loss over all triples:

| Weights | Loss with the offset at 0 | Change with the offset at −50 |
| --- | ---: | ---: |
| 500 pairs hidden, long, seed 0, 441,047 | 7.4 · 10⁻⁶ | 1.8 · 10⁻¹² |
| rate 0.003, seed 0, 100,000 | 4.2 · 10⁻⁵ | 2.1 · 10⁻¹⁰ |
| rate 0.003, seed 1, 100,000 | 1.9 · 10⁻⁵ | −2.4 · 10⁻¹² |

At the offsets −0.5, −1, −2 and −4 the change has the same sign and is smaller. So a wall without holes around
one of the first two networks, with this offset put to 0, could be above it by no more than this, and around the
third there is none at all, in both cases unless the loss rises between the offsets tried. These are not starts that the
theorems speak of: their other offsets and gains are trained, and their losses are 10 to 55 times
`log 2 / 903264`. That the room is as small at such a start is a guess from these three.

## Which one to use

CLOCK in its third form is the useful one. It separates the failed runs from the others, which the norm
form of SPREAD does not: SiLU at rate 0.003 has 90.4% right and 0.56% certified. It says something of pairs
never seen, and one trained network satisfies it for every triple. The norm form of SPREAD is satisfied as late
and says less. The exact form of SPREAD and the first form of CLOCK are of no use here, the one because it
repeats the answer, the other because it never holds.

## What it does not say

- **Hidden pairs answered, the clock for all triples, and the norm form for all but one are each one run of
  one seed.** Nothing says that another seed ends there. Five runs were followed, two of them without
  hidden pairs and on seeds 0 and 1; the other rows are last files.
- **Before the last tenth the files are a sample.** That neither condition holds there for all triples is
  known of the measured files only.
- The third form means something only because the clock is the mean. If any function may be the clock, take
  `G` at 0 and 0 elsewhere: then `rest(d) − rest(0)` is `G` minus the margin, below `G` exactly when the
  triple is right.
- To check either condition takes the scores of all triples, so it costs no less than looking at the
  answers. What it can give is a reason, or an aim for a proof about training. No theorem here says that
  training gets there.
- The numbers are FP32 on a CPU. That `13.9 < 15.0` is a measurement and not a proof.
