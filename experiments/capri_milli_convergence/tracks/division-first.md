# Track `division-first`: does it divide before it can add, and is the division what holds it up?

Hypotheses A and B of [`task.md`](../task.md). The program is `capri-milli-mixed why division-first`, in
[`src/why/division_first`](../../capri_milli_mixed/src/why/division_first). `x = a / b`. Predictions were committed before the runs that test them
(`4184e7cee`, `cea497811`, `173c058a9`, `d2dbfca38`); the wording of each is below with its outcome.

## Answer

**The division holds it up, but what is missing is not the quotient. It is the logarithms of the numbers, as multiplicative characters in the rows of
the table.**

- **Causes.** Shown `x` in the clear, the network has no standstill: 500 updates, where the plain runs of the same 8 seeds take 17,000 (A holds in its stated form). Asked for `x` at `b` for 5,000
  updates and then trained plainly, it leaves 1,000 updates later. But so it does after a *wrong* quotient, `a / b²`, and not after a table of `(a, b)` without a rule.
  Keeping only the 97 rows of the table from that first phase is nearly enough; keeping all but them does nothing. A table that starts with four characters in its rows leaves at 5,000, the
  same rows dealt to the numbers in another order at 22,600.
- **Reading.** B is wrong for `b`. In the last model before the exit `x` is readable at `b` in 0 of 28 seeds. It forms at `c`, in 6 of 8 seeds followed closely 150 to 850 updates before the loss moves, made there out
  of `a` and `b`. In most seeds one character of the table has grown before that. In 4 of the 28 seeds `c` does take
  the quotient mostly from `b` right after the exit: in two of them `b` holds it in characters, in two as an additive wave of `x`.

## Words

- **Exit**: the first report, one every 250 updates, whose held-out loss (16,384 triples of seen pairs `(x, c)`) is below 4.45. Knowing that `q = c` for `a = 0`
  and nothing else gives 96/97 · ln 96 = 4.517, and learning triples by rote only raises it. The accuracy hides some exits: in the recorded seeds 3 and 6 it passes 4% some 5,000 updates after the loss has left.
- **Readable**: a linear readout of the state, fitted on half of the 9,216 pairs of nonzero `a` and `b` and asked the other half, gives a character or an additive wave of `x` with
  `1 − error / power` of at least 0.4; chance is −0.03. At `b` the best of the states after blocks 1, 2 and 3 counts, all that `c` can see of `b`; at `c` the state before the last FFN.
- **F**, the route: `c` sees `b` only by its keys and values. Take those from another pair of the same quotient (`same`) or of another one (`other`), and leave those of `a`.
  `F = (loss other − loss same) / (loss other − loss intact)`: 1 if `c` takes the quotient from `b` and nothing else, 0 if the quotient at `b` is of no use to it.

## The order of events

Seeds 100 to 103 were looked at first and gave the predictions; 104 to 131 test them. The exits of the 28 lie between 10,500 and 28,750, median 15,250.

| Predicted for the 28 seeds | Found | |
| --- | --- | --- |
| last model before the exit (up to 2,500 updates): `x` readable at `b` in at most 3 | 0 | held |
| the same, at `c` in at most 3 | 4 | **failed** by one: `x` is at `c` a little before the score moves |
| first model after it: readable at `c` in at least 25 | 26 | held |
| at `c` better than at `b` in at least 25 | 27 | held |
| `F` below 0.2 in at least 25 | 21 | **failed**: above 0.5 in 4 seeds (113, 115, 122, 131), between in 3 |

A model every 50 updates around the exit, seeds 104 to 111:

| Seed | 104 | 105 | 106 | 107 | 108 | 109 | 110 | 111 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a character leads the table (1.3 times its best wave) from | ≤ 8,750 | ≤ 15,250 | 12,100 | 16,300 | 19,900 | ≤ 12,500 | 17,650 | ≤ 14,500 |
| `x` readable at `c` from | 11,100 | 17,250 | – | 17,000 | 19,850 | 14,250 | 17,650 | 16,850 |
| loss of random triples below 4.45 from | 11,250 | 17,500 | – | 17,200 | 20,100 | 15,100 | 17,850 | 16,800 |
| `x` readable at `b` from | – | 17,250 | – | – | – | 15,000 | – | – |

(– is not within 750 updates after the exit; ≤ is before the first model kept.) Predicted: at `c` within 300 updates of the exit in 7 of 8. Found in 4, **failed**: in 3 it comes 350 to 500 before, and in 106 later than the last model. At `b` later than at
`c` in 6 of 8: held, 6.

- In seed 105 `b` does get the quotient, 0.59 at 17,350, and loses most of it as `c` gets its own: 0.16 at 17,500 and never above 0.34 after. `F` stays below 0.14 from 17,300 on.
- Three weight files a run after 60,000 (80,000, 120,000, 160,000; seeds 100 to 110): `F` ends at 0.02 to 0.22 in seven, 0.39 in 109, and 0.87, 0.72 and 0.56 in 100, 106 and 108. All eleven answer
  92 to 100% of the held-out triples there, so most of them do it without the quotient of `b`, even where it can be read. A state from which `x` can be read is no sign that `x` is used.
- **The table.** Predicted for the 23 seeds whose table I had not seen: in the last model before the exit the strongest character has 1.3 times the share of the strongest additive wave in 3 of 4. Found in
  16 of 23, 70%: **failed**, narrowly. It is slow in some seeds: the character 39 of seed 101 goes from 2.8% of the rows' power at 17,500 to 4.3% at 25,000, exit at 26,750. Rows without any order give each character 2.1%, the strongest 2.4 to 2.6%.
- **The other road.** In seeds 115 and 122 `b` holds an additive wave of `x` right after the exit (readout 0.91 and 0.88), the table's rows go into the same wave (2.8% to 40% within 2,500 updates in seed 115) and `F = 1`.
  In seed 115, read every 50 updates, the quotient at `b`, its use and the score come within 100 updates of one another. My first readout asked for characters only and missed it; all counts above are with waves.

## What was given, withheld or wrong

Each run has the first weights, halves, triples drawn and schedule of the plain run of its seed, and stops 1,000 updates after the exit or at 40,000. `plain` is the recipe bit for bit (weights of update 1,000 compared). Exits
in updates, median and range over the seeds 104 to 111 (or to 107 where 4), and the median and range of their ratio to the plain run's exit.

| Arm | Windows | Predicted ratio | Exit | Ratio | |
| --- | --- | --- | --- | --- | --- |
| `clear-first`, `clear-second` | `x` in the place of `a`, of `b` | < 0.2 in all | 500 in all 16 | 0.03, 0.02–0.05 | held |
| `wrong-first`, 4 seeds | `a / b²` in the place of `a` | 0.7–1.4 | 10,125, 8,750–11,500 | 0.67, 0.59–0.91 | **failed**, a little shorter |
| `alone` | asked `x` at `c`, not `q` | < 0.25 in all | 1,750, 1,500–2,500 | 0.12, 0.09–0.14 | held |
| `beside-quotient` | plain, and asked `x` at `b` | < 0.35 in all | 3,875, 3,250–4,250 | 0.23, 0.21–0.36 | **failed** by 0.01 in seed 104 |
| `beside-wrong` | plain, and asked `a / b²` at `b` | 0.2–0.6 | 4,125, 3,000–4,500 | 0.25, 0.18–0.39 | held |
| `beside-some` | as `beside-quotient`, one triple in 64 | < 0.6 | 16,500, 11,000–27,000 | 0.96, 0.54–1.82 | **failed** |
| `order-shift-second` | `a, c, b`: `x` cannot form before the last position | 0.6–1.6 | 17,375, 12,250–20,250 | 1.16, 0.60–1.59 | held |

5,000 updates of one task, then the plain windows; the updates from the change to the exit:

| Arm | First task | Predicted ratio | Exit after the change | Ratio | |
| --- | --- | --- | --- | --- | --- |
| `then-quotient` | `x` at `b` | < 0.15 in all | 1,000, 500–1,500 | 0.06, 0.03–0.12 | held |
| `then-wrong` | `a / b²` at `b` | < 0.15 in all | 875, 750–1,250 | 0.06, 0.04–0.10 | held |
| `then-random`, 4 seeds | a table of `(a, b)` without a rule at `b` | > 0.7 | 16,625, 11,250–26,250 | 1.01, 0.91–2.02 | held |
| `then-sum` | `a, x, c` asked `q` | 0.3–1 | 11,625, 7,000–16,000 | 0.78, 0.35–1.02 | held, but see the limits |
| `then-wrong-all`, 4 seeds | `a / b²`, moments back to 0 | 500–1,500 updates | 875, 750–1,250 | 0.06, 0.04–0.10 | held |
| `then-wrong-table`, 4 seeds | the same, only the table kept | < 0.3 in all | 1,750, 750–2,000 | 0.12, 0.04–0.18 | held |
| `then-wrong-rest`, 4 seeds | the same, all but the table kept | median > 0.6 | 13,250, 7,250–25,750 | 0.99, 0.41–1.98 | held |

Plain windows from the start, with half of the power of the 96 nonzero rows of the first table replaced:

| Arm | Put into the rows | Predicted ratio | Exit | Ratio | |
| --- | --- | --- | --- | --- | --- |
| `table-characters` | 4 characters of the number, drawn by the seed | < 0.3 in all | 5,000, 2,750–6,250 | 0.29, 0.21–0.50 | **failed** in 4 of 8, as "in all" |
| `table-shuffled` | the same rows, dealt in another order | median 0.7–1.4 | 22,625, 14,000 to never in 40,000 | 1.36, 0.86–2.98 | held |
| `table-waves`, 4 seeds | 4 additive waves of the number | median 0.7–1.4 | 15,875, 13,250–19,750 | 1.00, 0.86–1.80 | held |

What follows from them:

1. **Neither half is slow alone.** The sum takes 500 updates and the division 1,750, each when it is asked for. Together they take 17,000.
2. **The gift of the first phase is not the quotient.** 250 updates after the change the network answers 1% of the `x` it was taught (99% before), and at the end `F` is −0.02 to 0.04 in `then-quotient` and −0.01 to 0.10 in `then-wrong`:
   `c` makes its own quotient. The table without a rule was learned just as fast (96% at 1,000 updates) and gave nothing.
3. **It is in the table's rows, in their order.** Three comparisons, each without overlap between the arms: `then-wrong-table` against `then-wrong-rest`, `table-characters` against
   `table-shuffled` (8 seeds of 8, 1/256 by chance), and `then-wrong` against `then-random`.
4. So a plain run waits for a character to grow in the table, which only pays once `c` multiplies the character of `a` by that of `b`. This last sentence joins the causes above to the reading of the table; it was not tested by itself.

## Fourth stage, after the review: design and predictions (written before its runs)

Checked first, on the review's own logs and weights and on those of the tracks `symmetry`, `characters` and `standstill`. What bears on the design:

- With a table of `(a, b)` without a rule in the place of `a / b` in the answer (`symmetry`, *random-quotient*, seeds 100 to 105) the exit comes at 8,250 to 9,250, 0.35 to 0.77 of the plain run's. So part of the
  standstill is there without any division.
- With the table held at its first rows 2 of 6 seeds leave (review). Holding the rows also keeps them from everything else they do: in a plain run the 97 rows become alike in the warmup, the part of their mean square that is not common to all falls from 0.99
  to 0.08 at update 5,000 (seeds 112 to 115), and grows again slowly.
- A character planted *during* the standstill does not end it. In `characters` one was brought to 16 to 19% of the rows' centered power at update 10,000: exits 1,000 to 14,500 updates later, against 1,250 to 18,750 with noise of the same size,
  6 seeds. In seed 101 its share is back at 2.6% after 2,500 updates. In `standstill` 8% at 7,500 does as little. The same 16% in the *first* table gives an exit at 3,250 to 3,500. My claim that the characters are what a plain run lacks does not follow from the second without the
  first. But 16% of the power of rows that are alike is 2% of their mean square, and of the first table's it is 16%, so the doses differ too.

**G. The learned table in a plain run.** Seeds 112 to 115. At update 5,000 the weights of the plain run (cohort), its table replaced by the one that the review's `then-wrong` had learned by then, moments 0, plain windows, to 12,000. The control has the same rows dealt to the numbers in another order.
The same tables with all other weights at their first values are the review's `kept-table` (1,250 to 2,250 updates to the exit) and `kept-dealt` (none within 7,000), so the four arms are a table of two by two: rows in order or not, the rest at its start or in the standstill.

- *Foretold:* in order, the exit comes within 5,000 updates in at least 3 of 4; dealt, within 7,000 in at most 1 of 4. Then the characters are enough whatever the rest is, if they are large enough, and what the standstill lacks is them.
- If rows in order need more than 5,000 in at least 3 of 4, the gift works on a network at its start only, and the headline falls.

**H. Characters kept small.** The plain recipe from the cohort's weights at 7,500, moments 0. Every 50 updates each of the 48 characters that has more than 2.6% of the centered power of the 96 nonzero rows (48 itself: 1.3%), the most that rows without order give, is brought back to that. Everything else in the table may move.
The control of the same seed loses the very same parts at the same updates, each from the row of another number. Seeds: all eight of the cohort whose plain exit lies between 12,500 and 14,750 (100, 103, 106, 109, 112, 116, 126, 130), chosen by the plain runs alone so that the runs are short. To 22,500, or 500 updates after the exit.

- *Foretold:* the control leaves in 8 of 8, 4,000 to 9,000 updates after 7,500 in the median. The capped run waits longer than its control in at least 7 of 8 (by chance 9 in 256), and at least 4 of 8 have not left by 22,500.
- Of the capped runs that leave, at least 3 in 4 do it by the square class of `x` alone or by an additive wave from `b`, read 500 updates after the exit.
- If the characters in the table only follow what `c` does, the ratio of the waits is between 0.8 and 1.25 in the median.

**I. Additive waves in the first table, again.** In 3 of the 4 runs of `table-waves` `x` came to `c` from `b` as an additive wave, against 2 of 28 plain runs. That comparison was chosen after the data were seen. Four fresh seeds, 112, 113, 114 and 118, to 20,000, if the budget of
300,000 updates leaves room. *Foretold:* an additive wave from `b` (`F` ≥ 0.5 and a wave the best readout at `b`) in at least 3 of 4.

**What G and H gave, and J (written after them and before its runs).** G as foretold: in order 1,250 to 2,250 updates to the exit, dealt none within 7,000. H against the forecast: all eight capped runs left, 4,250 to 7,500 updates after 7,500, their controls 4,000 to 8,500, and the capped one waited longer
in 5 of 8 only. So no plain run needs a character above chance in its table to leave. But 500 updates after the exit the control had the lower loss in 7 of 8 (3.92 against 4.30 in the median), which I saw only then: the characters may be needed for what comes next, the quotient beyond its first bit.

**J. Characters kept small after the exit.** From the last weights of each capped run of H, 500 updates after its exit, moments 0, 8,500 updates: once with the cap still on, once without it, losing the same parts from the rows of other numbers. Both start from the same model. Read is the first report with 10% of the held-out triples right
and the loss at the end. In the 32 cohort runs 10% comes 250 to 27,750 updates after the exit, later than 7,500 in 8 of the 13 that leave with the square class alone and in 2 of the other 19.

- *Foretold:* without the cap 10% is reached in at least 5 of 8, with it in at most 2 of 8; the loss at the end is lower without it in at least 7 of 8.
- If the losses at the end are lower without the cap in 5 of 8 or fewer, the characters of the table are not shown to be needed for anything in the first 8,500 updates.

I (additive waves again) is not run: J takes its budget.

## Mistakes on the way

- `product-first`, `a b` in the place of `a`, was to be the control of `clear-first` and left at 2,000 (4 seeds, 1,750 to 2,250). `a b` is a square modulo 97 exactly when `a / b` is, so it shows one bit of the quotient in
  the clear. A function of `a b^m` shares with `a / b` the characters `j` with `(m + 1) j = 0` modulo 96, for `m = −2` only the trivial one: hence `a / b²`.
- The mark 4.45 can be passed by drift. A network that is asked something at `b` answers a few windows more, `c = 0` say, and stands still at 4.44 to 4.51. Two runs of `beside-wrong` (108, 110) passed the mark
  so; run on, they passed 4.35 at 5,500 and 6,000 (ratios 0.27 and 0.33). A second mark at 4.35, set after seeing this, moves the median exit of no arm by more than 375 updates.
- Planned and not run, to pay for the second and third stage: a random table asked beside, the order `c, a, b`, and a table without a rule in the place of `x` in the answer.

## Limits

- **Sufficient, not shown necessary.** Characters in the table end the standstill early. That a plain run cannot leave without them was not tested; the runs of seeds 115 and 122 leave by waves. The
  test would be the recipe with the table held at its start.
- The made tables have half of their power in 4 characters. The plain runs have 2.6 to 10.7% of it in the strongest one, in the last model before the exit.
- `then-sum` does not say what a network that knows the sum would do: the sum was forgotten within 250 updates of the change (1.9% right). A's "no part has a slope while the others are missing" is tested from the side of the division alone.
- `beside-some` never learned the quotient it was asked for (at most 4% right in any report, 9% in seed 105), so it is not a small dose of `beside-quotient`.
- The same seed's exit moves by a factor of 0.4 to 3 under changes that do nothing on average. A single ratio means little; the arms with 4 seeds can only show large effects.
- One recipe, one schedule (a warmup of 4,410 updates). The 5,000 updates of a first phase cover the warmup, so the ratios of the phased arms compare with one another better than with the plain runs.
- `F` and "readable" are of nonzero `a`; `F` patches the memory of `b` at all four blocks at once.

## Commands

In `experiments/capri_milli_mixed`; runs under `runs/why/division-first/ARM/sSEED`, each with `command.txt` and `commit.txt`. 1,475,500 updates in 136 runs, 1.1 GB.

```sh
cargo test --release division_first
target/release/capri-milli-mixed why division-first train ARM 104,105,106,107,108,109,110,111 --tail 1000
target/release/capri-milli-mixed why division-first train plain 104,105,106,107,108,109,110,111,115 --tail 750 --around 2000:50 --label plain-fine
target/release/capri-milli-mixed why division-first train plain 104,105,106,107,108,109,110,111 --tail 1000 --table characters --label table-characters
target/release/capri-milli-mixed why division-first train then-wrong 104,105,106,107 --tail 1000 --keep table --label then-wrong-table
target/release/capri-milli-mixed why division-first read 6 runs/why/division-first/cohort-2.jsonl runs/why/cohort/s104 runs/why/cohort/s105
target/release/capri-milli-mixed why division-first order runs/why/division-first/cohort-2.jsonl runs/why/cohort/s104 runs/why/cohort/s105
target/release/capri-milli-mixed why division-first exits runs/why/cohort runs/why/division-first then-quotient then-wrong
target/release/capri-milli-mixed why division-first letters runs/why/cohort/s101:17500,25000
```
