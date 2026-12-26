# Track `depth`: which parts of the network does convergence need?

Program: `capri-milli-mixed why depth`, `src/why/depth.rs` and `src/why/depth/`. Runs: `runs/why/depth/`, not in git.
A block is attention `A` and then a feed-forward layer `F`; `A2` is the attention of block 2. `x = a / b`, `s = x + c`.

## Answer

- **Units can stand in for depth.** The smallest depth at which most seeds converge here is two blocks with 512 units: 4 of 5 have 10% of the hidden pairs by 70,000 updates (40,000 plain and 30,000 heated, see
  *Design*) and 93 to 99% at the end. Of the whole network, four blocks with 128 units, 2 of 5 do in the same updates, and 20 of 32 by 160,000 plain ones. Both have 405,660 weights, give or take 4, so no network with
  clearly fewer weights was found that converges in most seeds, and whether it is the units that count or the weights these runs cannot say.
- **Two blocks with 128 units rarely reach the switch within the tested schedules.** From random weights 2 of 5 leave the standstill by 40,000 updates, where all 32 whole ones do, and none has 10% of the hidden pairs by 70,000. In the follow-up at the higher rate and decay, 1 of 5 reaches 10% by 106,000.
  Cut out of converged four-block networks and trained on, 4 of 5 such two-block networks return to 99% of the hidden pairs after 6,500 to 26,000 updates.
- **The small ones fail at the division** (a reading), in the standstill or with half a table: the share of held-out triples that a network has right goes with how often `x` can be read from its stream. They do not get as far as the question of the hidden pairs.
- **One block** never left the standstill, 0 of 5, nor got back in 10,000 updates after a cut: 0 of 10 with 10% of the hidden pairs, at most 11% of the held-out triples. I know no solution for it, which proves nothing.
- Three blocks (1 of 5) cannot be told from four by five seeds. Four blocks of width 64 leave in 4 of 5, with 13 to 36% of the held-out triples then; I did not follow them to the switch.
- **By hand**, right on all 903,264 triples in binary64: 2 blocks with 192 and 100 units, or 3 blocks with 71, 97 and 70. What they contain: attention that brings `a` to `b`, units that divide, attention that brings `x` to `c`, units that add.
  Training gets by with less than my hand: in the cuts with 32 units a layer in four blocks (3 of 5), and with attention in block 1 alone, where all is done at `c` (2 of 5).

## Design

The whole network is slow by the trainer of today: of the first ten seeds of the cohort, seen before the design, four have 10% of the hidden pairs by 160,000. At 160,000
updates a run the budget is nine runs. So:

1. *Heat.* 40,000 updates of the plain recipe, then 30,000 without decay at twice the rate against the size of the weights (`--then-decay relative:2`, moments from 0), worth 120,000
   if the switch goes by the square of the steps. The whole network gets the same, from the cohort's weights at 40,000.
2. *Cuts.* Parts taken out of converged networks (recorded seeds 0 to 9 of `runs/hidden-pairs`, update 350,000, peak rate), and training goes on. If a smaller network gets back to 99%, its shape holds a
   solution, whatever training from random weights does.

A part is taken out by weights of 0. A layer, an attention, units or heads at 0 get no gradient and stay there exactly, so nothing in the trainer changes, and `train` checks it at the end of each run.
`drop:K` makes a network one block shorter, with the `γ` of its new depth. Seeds 100 to 104 from random weights, with the halves and batches of the cohort; 0 to 4 in the cuts with training, 0 to 9 in those without.

**Stages** are first reports, every 250 updates, on 16,384 triples of a kind: *left* 4% of the held-out triples, *table* 90% of them, *switch* 10% of the hidden pairs, *over* 99%. A run stops when it is over.

## Networks trained from random weights

| Label | Network | Weights | Left by 40,000 | Held-out right at 40,000 | At 70,000, heated: held-out, hidden pairs |
| --- | --- | ---: | --- | --- | --- |
| cohort | 4 blocks, width 128, 128 units | 405,664 | 32 of 32 | 11 to 100%, median 70% | |
| `whole` | the same, seeds 100–104 | | 5 of 5 | 55, 33, 24, 87, 70% | 99.6 (at 52,500), 33, 47, 99, 66%; pairs 99, 1, 2, 94, 1% |
| `three` | 3 blocks | 307,356 | 4 of 5 | 48, 2, 31, 44, 69% | 99, 43, 32, 54, 63%; pairs 97, 1, 1, 6, 1% |
| `two` | 2 blocks | 209,048 | 2 of 5 | 29, 3, 2, 26, 2% | 37, 17, 7, 51, 7%; pairs 1, 1, 1, 4, 1% |
| `one` | 1 block | 110,740 | 0 of 5 | 2% each | not run |
| `two-wide` | 2 blocks, 512 units | 405,656 | 4 of 5 | 2, 99, 23, 33, 93% | 99.9, 99.9 (at 64,500), 99, 34, 99%; pairs 98, 99, 93, 1, 96% |
| `narrow` | 4 blocks, width 64 in 2 heads, 128 units | 137,304 | 4 of 5 | 13, 26, 2, 13, 36% | not run |

Chance is 2.1% for the held-out triples (`q = c` for `a = 0`, a guess elsewhere) and 1% for the hidden pairs. Against the cohort's 32 of 32, 2 of 5 or fewer that leave by 40,000 come by chance with
probability 0.001 (Fisher, one-sided), 0 of 5 with 2 · 10⁻⁶, 4 of 5 with 0.14. With heat all five of `two` leave in the end, by 40,250 to 69,750.

The switch, by 70,000: 4 of 5 `two-wide` (at 40,250, 42,250, 52,500 and 63,500), 2 of 5 `whole` (49,250 and 66,250), 1 of 5 `three` (58,000), 0 of 5 `two`. The units are a cause: `two-wide` differs from `two` in them alone, on the same halves
and batches, and 4 of 5 against 0 of 5 comes by chance with 0.024. The other gaps are too small for five seeds: 4 against 2 has 0.26, 2 against 0 has 0.22.

The heat is no clean clock: it brings seed 100 from a switch at 62,250 to one at 49,250, 2.4 times as fast and not 4, and seed 103 from none by 160,000 to one at 66,250, at least 4.5 times.

## Cuts of converged networks

**Without any training after**, hidden pairs right, in percent, seeds 0 to 9 (a cause; before the cut they are at 98% or more):

| Without | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` | 1.7 | 1.3 | 1.1 | 1.1 | 1.0 | 3.4 | 3.6 | 1.4 | 6.5 | 1.2 |
| `A2` | 2.3 | 45.0 | 39.7 | 3.0 | 1.5 | 27.4 | 7.8 | 15.0 | 3.1 | 1.9 |
| `A3` | 38.5 | 54.1 | 49.3 | 29.2 | 29.0 | 26.1 | 13.1 | 20.6 | 10.9 | 37.6 |
| `A4` | 69.4 | 0.6 | 0.4 | 39.5 | 63.2 | 0.9 | 57.9 | 1.5 | 18.2 | 79.7 |
| `F1` | 5.9 | 25.7 | 32.9 | 1.8 | 45.0 | 28.1 | 10.5 | 25.1 | 22.9 | 1.7 |
| `F2` | 11.1 | 14.3 | 24.8 | 22.4 | 1.2 | 19.7 | 9.1 | 10.9 | 3.7 | 49.7 |
| `F3` | 35.8 | 4.7 | 15.4 | 55.8 | 18.1 | 4.0 | 32.7 | 2.8 | 7.2 | 29.3 |
| `F4` | 1.0 | 0.4 | 1.4 | 1.0 | 0.6 | 2.3 | 1.4 | 3.4 | 1.4 | 0.4 |

Only the first attention and the last feed-forward layer are needed in every seed. The rest hangs on where the seed brings `x` to `c`. `why depth probe` asks after each write how often `x` is found from the stream
by the nearest of 97 means (chance 1%). In seeds 1, 2, 5 and 7 it is found at `c` in at most 3.4% before `A4` and at least 97% after it, and these are the four that the cut of `A4` ruins. In the other six it is found in at least
72% before.

**With training after**, at most 10,000 updates at the peak rate:

| What is taken out | Back at 99% of the hidden pairs | The others at the end |
| --- | --- | --- |
| nothing; `F1`; all but 64 units a layer | 5 of 5 each | |
| block 2; block 3; `F4` | 4 of 5 each | 98; 97; 97% |
| all but 32 units a layer | 3 of 5 | 95, 96% |
| `A2`, `A3` and `A4` | 2 of 5 | 0.4, 1.5, 1.0% |
| all but one head a block | 2 of 5 | 25, 1.4, 5.1% |
| blocks 2 and 3 | 1 of 5; by 26,000 updates 4 of 5 | 88% |
| blocks 2 and 3, all but 64 units, 20,000 updates | 0 of 5 | 5, 61, 11, 82, 0.6% |
| blocks 2 and 3, `A4`, 20,000 updates | 0 of 5 | 75, 0.4, 2.9, 1.1, 0.5% |
| blocks 1 to 3; blocks 2 to 4 | 0 of 5 each | at most 1.4% |

A shape that gets back holds a solution; of one that does not, nothing follows. With attention in block 1 alone all is done at `c`: in both seeds that got back `x` is first found there after `F2` (99.8 and 99.9%).
In the two-block networks of seeds 0 and 1 block 1 divides at `b` (67 and 97% found after `F1`), with 128 units where my hand takes 192.

## Where the small ones fail (readings)

At 40,000 `x` is not found at `b` in 19 of 20 networks from random weights, seeds 100 to 104 of the cohort, `three`, `two` and `two-wide`: at most 3.8%. It is found at `c`, and after the last write the share of right answers follows it, in percent:

| Seed | 100 | 101 | 102 | 103 | 104 |
| --- | --- | --- | --- | --- | --- |
| whole: `x` found, held-out right | 73, 55 | 27, 33 | 21, 24 | 94, 87 | 79, 70 |
| `three` | 44, 48 | 2, 2 | 28, 31 | 44, 44 | 94, 69 |
| `two` | 39, 29 | 2, 3 | 2, 2 | 20, 26 | 2, 2 |
| `two-wide` | 2, 2 | 100, 99 | 20, 23 | 27, 33 | 85, 93 |

So most start to divide where the loss is, at `c`. The one exception, seed 101 of `two-wide`, has `x` at `b` after `F1` in 89%, and it had its table first of all, at 30,000. The two-block solutions that I probed divide at `b`, too.
That 128 units are too few to divide and add at `c` in two layers, and that training does not find the way over `b`, would explain `two`. It is a guess that I did not test.

**A prediction that failed by half.** Of six seeds of the cohort at 160,000 the switched ones had `x` at `b` and the others not. For the other 26, unread, I wrote: with a bound of 5% on the best read at `b`, at least 80% on the
right side of each kind. Switched: 15 of 16. Not switched: 3 of 10. In seed 100, which switches at 62,250, it is found at `b` in 1.7% at 60,000 and 18% at 70,000. So the switch does not wait for the division at `b`; if anything it comes first.
Above 50% are 15 of the 20 switched and 1 of the 12 others, a bound chosen after the fact.

## By hand

Any function of `x` is a function of `t = log a − log b`, one of 191 whole numbers, and a unit for each corner and one for the constant write any function of `t`: 192 units. The remainders of `t` by 3 and by 32 take 5 and 63 units, 3 more say
that `a = 0`, and which `x` they make takes 97 units in the next layer. The sum of two waves takes 5 units a frequency. `why depth hand two|three` builds both networks, with two kinds of heads, and asks every triple: all 903,264
right, least margin 12.3 for 2 blocks and 4.8 for 3. That is in binary64; the trainer's BF16 was not asked. They are enough, and nothing here says that they are the least.

## Predictions and what came

| Written before the runs | Came |
| --- | --- |
| Heat: at least 3 of 5 `whole` at 10% of the hidden pairs, seed 100 before 50,000 | **failed**: 2 of 5; seed 100 at 49,250 |
| `three` at least 3 of 5; after `whole`, at most 2 of 5 | first **failed**, second held: 1 of 5 |
| `two` leaves in at least 4 of 5, at most 1 at 10%; after `whole`, none | by 40,000 **failed**, 2 of 5; with heat 5 of 5; 0 of 5 at 10% |
| `two-wide` at least 3 of 5 at 10%, as units stand in for a block | held: 4 of 5; before its heated half I expected 2 at least, 101 and 104 among them, which held too |
| `one` never has 10% of the held-out triples | held, to 40,000 |
| `narrow` leaves in at least 4 of 5; at most 2 at 10% | 4 of 5; the second not tested |
| Without `A1`, `F1`, `A4` or `F4` below 10% in at least 9 of 10 seeds | held for `A1` and `F4`, 10 each; **failed** for `F1`, 3, and `A4`, 4 |
| Without `A2`, `A3`, `F2` or `F3` the median seed above 10% | **failed** for `A2`, 5%; held for the others, 29, 13 and 17% |
| Back at 99%: without block 2, block 3, with 64 units at least 4 of 5; without `F1` or `F4` at least 3 | held |
| At most 1 of 5: blocks 2 and 3; attention in block 1 alone; 32 units | held; **failed**, 2; **failed**, 3 |
| `blocks-2-3-longer` at least 3 of 4; one block none; two blocks with one attention at most 1 | held |
| Two blocks with 64 units at least 1 of 5 | **failed**, 0 |

## Limits

- Five seeds each, one recipe. The result line of `two/plain/s101` was written from its log, as a fault in my check of the cuts, mended since, stopped the program after the run. The depths from random weights were compared at 40,000 updates plain and 70,000 with heat; what two blocks do in 441,047 is open.
- The cuts come from networks by the trainer of an earlier day, whose ten seeds all switched by 153,000, where 20 of 32 did by 160,000 by today's.
- A cut network starts from good rows and a good last layer. It shows that the shape can hold a solution, not that training could find it.
- The nearest mean finds `x` only where it is a large part of the stream. An `x` in a few small channels at `b` it may miss.
- Not run: 5 and 6 blocks, width 256, other numbers of units (two blocks with 192 or 256 are the next to try), a missing layer or attention from random weights, bounded SiLU (the track `warmup` has it), the switch of `narrow`.
- Budget: 2,156,000 updates, of smaller networks for the most part: in card time some 1.5 to 1.6 million of the whole one, as an update of 1, 2 and 3 blocks takes 0.47, 0.64 and 0.82 of its time by the seconds of the first runs.

## Commands

```sh
cargo build --release && cargo test --release why::depth
P=../capri_milli_convergence/tracks/depth-plans    # from experiments/capri_milli_mixed; the plans are first to seventh
target/release/capri-milli-mixed why depth batch $P/first.txt 220    # until it says "left: 0"
target/release/capri-milli-mixed why depth stages runs/why/cohort/s*/train.log
target/release/capri-milli-mixed why depth probe runs/why/cohort/s100 40000
target/release/capri-milli-mixed why depth hand two
```

Checks: `stages` gives the table of the ten recorded seeds in `task.md`; the reports of `train` are those of `recipe` to the last digit over 2,000 updates, plain from the start and heated from 40,000 (`check/`); the tests cover the cuts, the stages, the probe on a known stream and on noise, and the two networks by hand.

## After the review: what decides, and what I expect of it

Written before the runs of `depth-plans/eighth.txt`, after the review and after the logs and weights of the runs up to 70,000.

The review shows that seed 103 of `two` does switch if its heated half goes on: at 92,750. So "fail" may be "are slower", and the track stopped too early to tell. What decides is where
all five seeds of `two` and the whole networks of the same seeds are at one later end.

**The heat runs down**, which neither the track nor the review had seen. It holds the steps at twice their ratio to the weights, and without decay the weights then grow by the same factor every 1,000 updates. The gradients fall
as the weights grow, and AdamW's `ε = 10⁻⁸` does not. The logarithm of the weights' size in the review's run of seed 103 grows by 2.83, 2.75 and 2.54 in the three times 10,000 updates up to 70,000, and then by 1.70, 0.88, 0.62 and 0.23.
By the law of `capri_milli_mixed/README.md`, *How long the switch takes without the decay*, plain training is worth a growth of `rate · decay = 10⁻⁴` an update. So the 30,000 heated updates were worth
77,000 to 83,000 plain ones for `two`, 85,000 to 90,000 for `whole` and 68,000 to 90,000 for `two-wide`, not 120,000, and the 40,000 of the review after them only 34,000.

So the runs go on from the weights at 70,000 in a steady way: at the rate and the decay 0.02, twice each, which hold the size and are worth four plain updates each. The weights are then taken as numbers of a unit, how many times they
had grown since 40,000: the steps are larger by the unit and `ε` smaller by it (`--unit-of`), and a test holds weights 1,024 times as large to the same training. Eight runs of 36,000 updates, 288,000 in all: seeds 100 to 104 of `two`,
and of the whole networks 101, 102 and 104, as 100 and 103 have switched. All end at 106,000 updates, worth 260,000 to 270,000 plain ones by the law. The units are ReLU by now, in both shapes, as Up has grown 1,000 times and more.

Predictions:

1. The size of the weights stays within 20% of that at 70,000 in all eight runs. If not, the account of the unit is wrong.
2. Seed 103 of `two` switches between 74,000 and 84,000. The review's run had grown by 2.7 when it switched, 27,000 plain updates' worth, which is 6,800 of these.
3. At least 3 of 5 `two` have 10% of the hidden pairs by 106,000: 103, 100 and one more. If at most 2, "converges in most seeds" is not shown for two blocks with 128 units.
4. Of the three whole networks at least 2 switch, 102 the first, so 4 of 5 or more by then.
5. At most one of `two`'s seeds 102 and 104, which left the standstill last, at 68,000 and later, is among the switched.

And of the reading of `x` before the last feed-forward layer, triple by triple, at 40,000, over the 20 networks from random weights (I know the review's shares of `x` found, not this): of the triples answered wrong by a network, `x` is
found in less than a quarter where the network has less than 40% right, in most such networks, and in more than a quarter in most of those with 40 to 90%. So the first lack `x`, and the second have it and do not add it.

## What the continuations showed

All eight planned continuations reached update 106,000. The table gives the first periodic report at or above 10%
on hidden pairs and the accuracy of the final evaluation. The logs are under `runs/why/depth/{two,whole}/on/`
and the commands are in [the eighth plan](depth-plans/eighth.txt).

| Network | Seed | First report at 10% | Final hidden-pair accuracy |
| --- | ---: | ---: | ---: |
| Two blocks | 100 | None | 1.20% |
| Two blocks | 101 | 100,250 | 73.76% |
| Two blocks | 102 | None | 0.80% |
| Two blocks | 103 | None | 6.45% |
| Two blocks | 104 | None | 0.80% |
| Four blocks | 101 | None | 1.21% |
| Four blocks | 102 | None | 5.62% |
| Four blocks | 104 | None | 0.88% |

The final root-mean-square size of the decayed weights, divided by the size at update 70,000, fell to 0.775
in two-block seed 102 and to 0.699 in seed 104. The size prediction therefore fails even at the final checkpoint.
Seed 103 missed the predicted switch window and never crossed 10% in this continuation. One of five two-block
runs crossed the threshold, with neither of the two late-exit seeds crossing. None of the three additional
four-block runs crossed it. Including seeds 100 and 103, which crossed before the continuation, this gives two of
five for the four-block network. These counts concern the schedules and stopping times tested here.

For the 20 readings at update 40,000, take the state at `c` after the last attention and before the last feed-forward
layer. Among the 12 networks with accuracy below 40%, the nearest-mean probe found the quotient on fewer than
a quarter of wrong-answer triples in 10. Among the six networks with accuracy from 40% to 90%, it found the
quotient on more than a quarter of their wrong-answer triples in all six. This is a readout of those states.
