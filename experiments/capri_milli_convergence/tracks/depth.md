# Track `depth`: which parts of the network does convergence need?

Program: `capri-milli-mixed why depth`, `src/why/depth.rs` and `src/why/depth/`. Runs: `runs/why/depth/`, not in git.
A block is attention `A` and then a feed-forward layer `F`; `A2` is the attention of block 2. `x = a / b`, `s = x + c`.

## Design, before any run

**What is known.** Without decay and hidden pairs, 2 blocks got 76% of the held-out triples and 3 blocks 99.3%, one seed each
(`capri_milli_mixed/README.md`). In the recorded networks `x` stands at `b` in characters after `F1` and the last feed-forward layer writes the waves
of `s`. The whole network by the trainer of today is slow: of the first ten seeds of the cohort, 100 to 109, all leave the standstill
(11,500 to 27,500) and only four have 10% of the hidden pairs by 160,000. These ten were looked at before this design was made.

**The trouble with the budget.** At 160,000 updates a run, 1.5 million updates are nine runs. Two ways out:

1. *Heat.* The switch goes by the square of the steps against the weights (README, *How the decay does it*). So: 40,000 updates of the plain
   recipe, then 30,000 more without decay at twice the rate against the size of the weights (`--then-decay relative:2`, moments from 0), which are worth
   120,000 if the law holds from there on. Every network gets the same 70,000 updates, the whole one too. What fails under this may still
   converge in the plain recipe, and the reverse.
2. *Cuts.* Take parts out of networks that have converged (recorded seeds 0 to 9 at update 350,000, at the peak rate), and go on training. If the
   smaller network gets back to 99% of the hidden pairs, its shape holds a solution, whatever training from the start does.

Smaller networks take less of the card for an update, so the budget is counted in card time, as updates of the whole network; both numbers are given.

A part is taken out by first weights of 0: a feed-forward layer, an attention, units or heads at 0 get no gradient and stay there exactly.
So nothing in the trainer changes; `train` checks it at the end of each run. `drop:K` makes a network one block shorter, with the `γ` of its new depth.

**Stages** are first reports, every 250 updates, on 16,384 triples of a kind: *left* 4% of the held-out triples, *table* 90% of them, *switch* 10% of
the hidden pairs, *over* 99%. A run stops when it is over.

**By hand.** Any function of `x` is a function of `t = log a − log b`, one of 191 whole numbers. A feed-forward layer that sees `log a` and `log b`
writes any function of `t` with a unit for each corner, 191, and one for the constant. One of 128 units cannot do it this way, but two can: the remainders of
`t` by 3 and by 32 take 5 and 63 units, and which `x` they are 97 more. The sum of two waves takes 5 units a frequency. So by hand:

- 2 blocks and 192 units, or 3 blocks and 128 units, or 4 blocks with attention in block 1 alone (then all is done at `c`), hold a solution;
- for 2 blocks with 128 units and for 1 block I know none, which is no proof that there is none.

`why depth hand two|three` is to build the first two in binary64 and ask them all 903,264 triples.

**The runs.** Seeds 100 to 104, halves and batches those of the cohort's.

| Label | Network | Weights |
| --- | --- | ---: |
| `whole` | 4 blocks, width 128, 128 units; from the cohort's weights at 40,000 | 405,664 |
| `three` | 3 blocks | 307,356 |
| `two` | 2 blocks | 209,048 |
| `one` | 1 block | 110,740 |
| `two-wide` | 2 blocks, 512 units | 405,656 |
| `narrow` | 4 blocks, width 64 in 2 heads, 128 units | 137,304 |

Cuts with no update after them, all ten seeds: each of `A1` to `A4` and `F1` to `F4`. Cuts with up to 10,000 updates after them at the peak rate, seeds 0 to 4: nothing;
`F1`; `F4`; block 2; block 3; blocks 2 and 3; `A2`, `A3` and `A4`; 64 units; 32 units; one head.

**Predictions.**

1. Heat: at least 3 of 5 `whole` have 10% of the hidden pairs by 70,000, seed 100 among them before 50,000.
2. `three` at least 3 of 5; `two-wide` at least 3 of 5: units stand in for a block.
3. `two` leaves the standstill in at least 4 of 5 and has 10% of the hidden pairs in at most 1.
4. `one` has never 10% of the held-out triples, in any seed.
5. `narrow` leaves in at least 4 of 5, and at most 2 have 10% of the hidden pairs.
6. Cuts without training: without `A1`, `F1`, `A4` or `F4` below 10% on the hidden pairs in at least 9 of 10 seeds. Without `A2`, `A3`, `F2` or `F3` the median seed
   keeps more than 10%.
7. Cuts with training: back to 99% in at least 4 of 5 without block 2, without block 3 and with 64 units; in at most 1 of 5 without blocks 2 and 3, with attention
   in block 1 alone, and with 32 units. Without `F1` at least 3 of 5, as `F2` can take its place; without `F4` at least 3 of 5, by `F3`.

What would change my mind on "depth is needed for the base change, not for the table": `two` going through the switch, or `two-wide` failing it.

## Second design, after `whole` and the first cuts

**What came first** (predictions 1, 6 and 7 above). Heat brings 2 of 5 whole networks past 10% of the hidden pairs, not 3: seed 100 at
49,250 and seed 103 at 66,250. The others hang before that, with 33 to 66% of the held-out triples. The cut networks do far better than I thought: without
blocks 2 and 3, with attention in block 1 alone, with 32 units and even with one head, some seeds are back at 99% of the hidden pairs within 10,000 updates.

So how small can a network be and still hold a solution? Five more cuts of the same converged networks, at the peak rate:

| Label under `retrain/` | What is left | Updates at most | I expect |
| --- | --- | ---: | --- |
| `blocks-2-3-longer`, seeds 1–4 | blocks 1 and 4, going on | 20,000 more | at least 3 of 4 at 99% |
| `block-4-alone` | block 4 | 10,000 | no seed at 10% of the hidden pairs |
| `block-1-alone` | block 1 | 10,000 | no seed at 10% |
| `two-units-64` | blocks 1 and 4, 64 units each | 20,000 | at least 1 of 5 at 99% |
| `two-attention-1` | blocks 1 and 4, the attention of block 1 alone | 20,000 | at most 1 of 5 at 99% |

**What came of the five cuts**, before any network was trained from the start. Three of four two-block networks go on to 99%, by 367,250, 372,000 and 376,000, so with the first cut
4 of 5 do, as I expected. No network of one block has 10% of the hidden pairs, in ten; the best has 11% of the held-out triples. With two blocks and 64 units no seed
gets to 99%, where I expected one: the best has 82%. With two blocks and one attention none does, as expected; the best has 75%.

**What is left of the budget**, counted in card time, goes to the runs from the start. The 40,000 plain updates of all five smaller networks, as designed, and the
30,000 heated ones of `two` and `three` alone; `one`, `two-wide` and `narrow` are judged by what they are at 40,000 against the cohort there. After `whole` I expect less
than at first: of the heated, 10% of the hidden pairs in 0 of 5 for `two` and in at most 2 of 5 for `three`. The first predictions stand beside it.

**Where the quotient is**, seen while the runs waited. `why depth probe` asks after each write how often `x` is found from the stream by the nearest of 97 means (chance 1%).
In the ten recorded networks at 350,000 it splits the seeds as the cut of `A4` does. In seeds 1, 2, 5 and 7 `x` is found at `c` in at most 3.4% before `A4` and at least 97% after it, and
without `A4` at most 1.5% of the hidden pairs are right; in the other six it is found in at least 72% before `A4`, and at least 18% are right without it.

At 40,000 none of the cohort's seeds 100 to 104 has `x` at `b` (at most 2.4%); it is at `c` alone. At 160,000 the best read at `b` over the writes is 57, 94, 6 and 95% in the seeds 100, 106, 107 and 108, which have
switched, and 1.3 and 4.5% in the seeds 101 and 104, which have not. **A prediction from these six, before the other 26 are read:** with the bound at 5%, at least 80% of
the switched seeds are above it and at least 80% of the others below. If so, a network that divides at `c` alone keeps its table, and one that divides at `b` first switches.

**One more set, decided after its first half was seen.** At 40,000 `two-wide` has left in 4 of 5 seeds, where `two` has in 2, and has 2, 99, 23, 33 and 93% of the held-out triples; seed 104 has 18% of the hidden pairs already.
So its heated half, which I had dropped, is what can say whether units stand in for blocks. I expect 10% of the hidden pairs by 70,000 in at least 2 of 5 seeds, 101 and 104 among them.
