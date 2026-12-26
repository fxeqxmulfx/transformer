# Track `division-first`: does it divide before it can add, and is the division what holds it up?

Hypotheses A and B of [`task.md`](../task.md). The program is `capri-milli-mixed why division-first`, in
[`src/why/division_first`](../../capri_milli_mixed/src/why/division_first). `x = a / b`. Predictions were committed before the runs that test them (`4184e7cee`, `cea497811`, `173c058a9`,
`d2dbfca38`, and after the review `fb85388ac`, `200af57c1`); each stands below with its outcome. A review with runs of its own (382,500 updates) changed the answer, and the runs made after it changed it again.

## Answer

**The division makes the standstill longer, but does not make it. What stands still is learning an answer that hangs on three numbers together. Large logarithms (multiplicative characters) in the table end it at once, but a plain run does not wait for them.**

- **Two numbers are quick, three are slow (cause).** Shown `x` in the clear the network leaves after 500 updates, plain runs of the same 8 seeds after 17,000. Asked for `x` alone, it has it on pairs `(a, b)` never asked after about 3,000 (4 seeds). With a table of `(a, b)` *without a rule* in the place of `a / b` the
  whole task still stands still, for 8,250 to 9,250 updates against 11,000 to 26,750 (6 seeds, track `symmetry`).
- **Characters in the table are enough (cause).** The table that 5,000 updates on a division leave behind, even on the wrong one `a / b²`, put into a plain run in the middle of its standstill, ends it within 1,250 to 2,250 updates; the same rows dealt to other numbers do not in 7,000 (4 seeds each).
- **They are not what a plain run waits for (cause).** With every character of the table held at the size that chance gives, 8 of 8 runs leave all the same, after 6,750 updates in the median against 5,250 of the controls. My sentence "the network waits for a character to grow in the table" is withdrawn.
- **B is wrong for `b` (reading).** At the mark 0.4 no seed of 28 has `x` readable at `b` before the exit. Around it some function of `x` becomes readable at `c`, made there out of `a` and `b`. In 13 of 32 seeds that function is one bit, whether `x` is a square, and most of those then stand still a second time.

What ends the standstill of a plain run is open.

## Words

- **Exit**: the first report, one every 250 updates, whose held-out loss (16,384 triples of seen pairs `(x, c)`) is below 4.45. Knowing that `q = c` for `a = 0`, and for the rest which of the 97 pairs `(x, c)` of this `c` are hidden, 5.2 in the mean, gives
  96/97 · ln 90.8 = 4.463 with nothing known of `x`: the mark is only 0.013 below that. (I had 4.517, which leaves the hidden pairs out.) A stricter mark, 4.35, moves the median of no arm by more than 500 updates.
- **Readable**: a linear readout of the state, fitted on half of the 9,216 pairs of nonzero `a` and `b` and asked the other half, gives one of the 48 characters or 48 additive waves of `x` with `1 − error / power` of at least 0.4, and none of the decoys, the same functions times a character of `b`, passes too. A state that knows nothing of `x` gives
  −0.03. It does *not* mean that all of `x` is there: character 48 alone, 1 for a square and −1 for the others, is 1 bit of 6.6. *Classes* is how many values of `x` the passing characters tell apart.
  At `b` the best of the states after blocks 1, 2 and 3 counts; at `c` the state before the last FFN, for one value of `c`. *Across `c`* is fitted at 8 values of `c` and asked at 4 others.
- **F**, the route: `c` sees `b` only by its keys and values. Take those from another pair of the same quotient (`same`) or of another one (`other`), and leave those of `a`.
  `F = (loss other − loss same) / (loss other − loss intact)`: 1 if `c` takes the quotient from `b` and nothing else, 0 if the quotient at `b` is of no use to it.
- **Share of a character**: of the centered power of the 96 nonzero rows. Rows without order give each about 2.1%, the strongest 2.4 to 2.6%, and 48 half as much. **Apart**: how much of the rows' mean square is that centered power. It is 0.99 in the first table and 0.08 to 0.10 at update 5,000 of a plain run, so the same share is
  ten times less there.

## The order of events

Seeds 100 to 103 were looked at first and gave the predictions; 104 to 131 test them. Their exits lie between 10,500 and 28,750, median 15,250.

| Predicted for the 28 seeds | Found | |
| --- | --- | --- |
| last model before the exit (up to 2,500 updates): `x` readable at `b` in at most 3 | 0 | held |
| the same, at `c` in at most 3 | 4 | **failed** by one |
| first model after it: readable at `c` in at least 25 | 26 (25 with the decoy) | held |
| at `c` better than at `b` in at least 25 | 27 | held |
| `F` below 0.2 in at least 25 | 21 | **failed**: above 0.5 in 4 seeds (113, 115, 122, 131), between in 3 |

- **It hangs on the mark.** Before the exit at 0.1, 0.4 and 0.8: at `b` 5, 0, 0 of 28, at `c` 3, 4, 3. After it at `b` 18, 15, 10, at `c` 14, 25, 22 (at 0.1 the decoy often passes too). Which place has the first trace of `x` is not settled.
- **It is tied to `c`.** After the exit `x` is readable across `c` in 12 of 28 at 0.4 and in 3 at 0.8, against 25 and 22 at one value.
- **One bit first.** In 11 of 28 seeds (13 of all 32) the first model after the exit tells only squares from the others. These 13 reach 10% right answers 8,000 updates after the exit in the median (1,500 to 27,750), the other 19 after 750 (250 to 24,750). A reading, and partly by selection: a run that has moved on by the time of that model counts among the others.
- **Around the exit**, a model every 50 updates, seeds 104 to 111, against the loss of the same models on the triples of the reports: `x` is readable at `c` 150 to 450 updates before that loss passes 4.45 in 5 seeds, 150 and 200 after it in two, and not within 750 in 106. Predicted within 300 of the exit in 7 of 8:
  **failed**, 4 by the reports and 6 by the finer loss. (My first figure, 150 to 850 before, was against the loss of triples with nonzero `a`, a stricter test.) At `b` not before `c` in 8 of 8 at 0.4; at 0.1 `b` comes first in 105, 106 and 107.
- **The table.** In the last model before the exit the strongest character has 1.3 times the share of the strongest additive wave in 25 of 32 seeds; predicted 3 of 4 on fresh seeds, 70% found, **failed** narrowly. The review found such a lead in 5 of 32 models 2,500 to 5,000 updates before the exit and in 4 of 223 other early ones: it comes late.
  It is not needed, see H.
- **Later.** At 160,000 `F` is 0.02 to 0.22 in seven of the seeds 100 to 110, 0.39 in 109, and 0.87, 0.72 and 0.56 in 100, 106 and 108; all answer 92 to 100% of the held-out triples. A state from which `x` can be read is no sign that `x` is used.

**Three ways out**, by the first model after the exit: `c` makes the quotient from `a` and `b` (F < 0.5; 28 of 32 cohort seeds); it takes it from `b` as a character (113, 131); it takes it from `b` as an additive wave, and the table's rows go into the same wave (115, 122; 2.8% to 40% within 2,500 updates in 115).
Additive waves put into the first table do not change the median wait, but 3 of those 4 runs left by the wave from `b`, against 2 of 32 plain ones (chosen after seeing the data, and not tested on fresh seeds). So did 2 of 7 `table-shuffled`, 1 of 4 `then-random`, 1 of 4 `then-wrong-rest` and 1 of 8 `beside-some`.

## What was given, withheld or wrong

Each run has the first weights, halves, triples drawn and schedule of the plain run of its seed, and stops 500 to 2,000 updates after the exit or at a cap. `plain` is the recipe bit for bit. Exits
in updates, median and range, and the ratio to the plain run's exit; seeds 104 to 111 (to 107 where 4).

| Arm | Windows | Predicted ratio | Exit | Ratio | |
| --- | --- | --- | --- | --- | --- |
| `clear-first`, `clear-second` | `x` in the place of `a`, of `b` | < 0.2 in all | 500 in all 16 | 0.03, 0.02–0.05 | held |
| `wrong-first`, 4 seeds | `a / b²` in the place of `a` | 0.7–1.4 | 10,125, 8,750–11,500 | 0.67, 0.59–0.91 | **failed**, a little shorter |
| `alone` | asked `x` at `c`, not `q` | < 0.25 in all | 1,750, 1,500–2,500 | 0.12, 0.09–0.14 | held |
| `alone-random`, 4 seeds, review | asked a table of `(a, b)` without a rule at `c` | – | 1,000 in all | 0.07 | |
| `alone-half`, 4 seeds, review | asked `x` at `c` for half of the pairs `(a, b)`, scored on the others | – | 3,000, 2,750–3,250; half right at 2,750–3,500 | 0.20, 0.16–0.30 | |
| `beside-quotient` | plain, and asked `x` at `b` | < 0.35 in all | 3,875, 3,250–4,250 | 0.23, 0.21–0.36 | **failed** by 0.01 in 104 |
| `beside-wrong` | plain, and asked `a / b²` at `b` | 0.2–0.6 | 4,125, 3,000–4,500 | 0.25, 0.18–0.39 | held |
| `beside-some` | as `beside-quotient`, one triple in 64 | < 0.6 | 16,500, 11,000–27,000 | 0.96, 0.54–1.82 | **failed** |
| `order-shift-second` | `a, c, b`: `x` cannot form before the last position | 0.6–1.6 | 17,375, 12,250–20,250 | 1.16, 0.60–1.59 | held |

5,000 updates of one task, then the plain windows; updates from the change to the exit:

| Arm | First task | Predicted ratio | Exit after the change | Ratio | |
| --- | --- | --- | --- | --- | --- |
| `then-quotient` | `x` at `b` | < 0.15 in all | 1,000, 500–1,500 | 0.06, 0.03–0.12 | held |
| `then-wrong` | `a / b²` at `b` | < 0.15 in all | 875, 750–1,250; fresh seeds 112–115, review: 1,000 in all | 0.06, 0.03–0.10 | held |
| `then-renamed`, 4 seeds, review | a division under random names of the numbers, at `b` | – | none in 7,000 | > 0.40 | |
| `then-added`, 4 seeds, review | `a + b` at `b` | – | 1,750, 5,500, none twice in 7,000 | | |
| `then-random`, 4 seeds | a table without a rule at `b` | > 0.7 | 16,625, 11,250–26,250 | 1.01, 0.91–2.02 | held |
| `then-sum` | `a, x, c` asked `q` | 0.3–1 | 11,625, 7,000–16,000 | 0.78, 0.35–1.02 | held, but see the limits |
| `then-wrong-all`, 4 seeds | `a / b²`, moments back to 0 | 500–1,500 updates | 875, 750–1,250 | 0.06, 0.04–0.10 | held |
| `then-wrong-rest`, 4 seeds | the same, all but the table kept | median > 0.6 | 13,250, 7,250–25,750 | 0.99, 0.41–1.98 | held |
| `then-wrong-table`, 4 seeds | the same, only the table kept | < 0.3 in all | 1,750, 750–2,000; fresh 1,250–2,250 | 0.12, 0.04–0.19 | held |
| the same, 112–115, review | the kept row of `n` given to `n⁵`, which takes characters to characters | – | 1,000–2,250 | | |
| the same, 112–115, review | the kept rows dealt to the numbers in another order | – | none in 7,000 | | |

Plain windows from the start, with half of the power of the 96 nonzero rows of the first table replaced:

| Arm | Put into the rows | Predicted ratio | Exit | Ratio | |
| --- | --- | --- | --- | --- | --- |
| `table-characters` | 4 characters of the number, drawn by the seed | < 0.3 in all | 5,000, 2,750–6,250; fresh 3,000–4,250 | 0.29, 0.21–0.50; 0.13–0.40 | **failed** in 4 of 8, as "in all" |
| `table-shuffled` | the same rows, dealt in another order | median 0.7–1.4 | 22,625, 14,000 to never in 40,000 | 1.36, 0.86–2.98 | held |
| `table-waves`, 4 seeds | 4 additive waves of the number | median 0.7–1.4 | 15,875, 13,250–19,750 | 1.00, 0.86–1.80 | held, by another road |

What follows:

1. **A function of two numbers has no standstill**, whichever two: `x` and `c` (500), `a` and `b` with a rule (`alone-half`, about 3,000 on pairs never asked) or without one (1,000 by rote). `clear-first` shows no more than this: its hidden pairs `(x, c)` are 0.4 to 3.0% right at the end, so it has learned the seen ones by rote.
2. **The gift of a first phase is not the quotient.** 250 updates after the change the network answers 1% of the `x` it was taught, and `F` is near 0 at the end. A wrong quotient by the true logarithms gives as much, a right division by other names nothing.
3. **It is in the table's rows, in their order**: rows kept in order leave, the same rows dealt do not, and rows moved so that characters stay characters do.

## Fourth stage, after the review: is it the characters that a plain run lacks?

**G. The learned table in a plain run.** Seeds 112 to 115. At update 5,000 the table of the plain run (cohort) was replaced by the one `then-wrong` had learned by then, moments 0, plain windows. Updates to the exit, the right column from the review:

| | the other weights of the plain run at 5,000 | the other weights at their start |
| --- | --- | --- |
| rows in order | 2,000, 2,250, 2,250, 1,250 | 1,500, 1,750, 2,250, 1,250 |
| the same rows dealt | none in 7,000, 4 runs | none in 7,000, 4 runs |

*Foretold:* in order within 5,000 in at least 3 of 4, dealt within 7,000 in at most 1 of 4. Held. The rest of a standing network lacks nothing that it needs to leave. The learned rows have 13 to 16% of their power in the strongest character, and they are apart: 0.985 where the plain run's are at 0.08 to 0.10. A small dose does not do it: the tracks `characters`
(13 to 19% of the *centered* power at update 10,000, which is 2 to 3% of the rows' mean square; the wait is 0.8 of that with noise of the same size in the median, 0.40 to 1.06, 6 seeds, and in seed 101 the character is back at chance 2,500 updates later) and `standstill` (8% at 7,500) found next to nothing. In the first table one character at 14 to 17% gives an exit at 3,250 to 3,500, and at 7 to 8% at 4,750 to 8,000 (`characters`, 5 seeds each).

**H. Characters kept small.** The plain recipe from the cohort's weights at 7,500, moments 0. Every 50 updates each character with more than 2.6% of the centered power of the 96 nonzero rows (48: 1.3%) was brought back to that; everything else in the table may move. The control of the same seed lost the very same parts at the same
updates, each from the row of another number. The eight cohort seeds with plain exits between 12,500 and 14,750, chosen by the plain runs alone.

| Updates from 7,500 to the exit | 100 | 103 | 106 | 109 | 112 | 116 | 126 | 130 | median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| characters capped | 7,500 | 7,500 | 4,250 | 6,250 | 7,000 | 6,250 | 7,500 | 6,500 | 6,750 |
| control | 5,250 | 8,000 | 4,000 | 7,000 | 8,500 | 5,000 | 5,250 | 4,500 | 5,250 |

- *Foretold:* the control leaves in 8 of 8, 4,000 to 9,000 updates after 7,500 in the median. Held. The capped run waits longer in at least 7 of 8: **failed**, 5. At least 4 of 8 capped runs have not left by 22,500: **failed**, none. At least 3 in 4 leave by the square class alone or a wave from `b`: **failed**, 5 of 8, the controls 2 of 8.
- The median ratio of the waits is 1.16 (0.82 to 1.44), inside the 0.8 to 1.25 that was to mean "the characters in the table only follow what `c` does". A delay by a quarter is not excluded with 8 seeds.
- The cap held: no report of a capped run shows a character above 2.7%, and those of the controls have 5.7 to 11.4% 500 updates after the exit.
- The review held the *whole* table at its first rows, and 4 of 6 runs did not leave in 18,000 to 30,000 updates; two did, one by the square class at 15,750, the other at 10,000, where the square class was readable 6,000 updates later and the loss still 4.22. So something of the table must move in most seeds, and by H it is not its characters.

**J. The same after the exit.** 500 updates after the exit the control had the lower loss in 7 of 8 pairs, which I saw after H. So the last model of each capped run was trained 8,500 updates more, with the cap and with the control's changes, from the same weights, moments 0.

| | 100 | 103 | 106 | 109 | 112 | 116 | 126 | 130 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10% right after, capped | 7,500 | 2,000 | – | 2,500 | – | 6,250 | 4,250 | – |
| 10% right after, control | 7,250 | 500 | – | 750 | 4,000 | 6,750 | – | – |
| last loss, capped | 2.80 | 2.48 | 4.04 | 2.46 | 3.22 | 1.17 | 2.04 | 2.86 |
| last loss, control | 2.34 | 1.84 | 4.04 | 1.57 | 1.04 | 1.34 | 3.40 | 2.80 |

*Foretold:* 10% in at least 5 of 8 without the cap: held, 5. In at most 2 of 8 with it: **failed**, 5. The loss at the end lower without it in at least 7 of 8: **failed**, 6, two of them by less than 0.06 (6 of 8 or more comes by chance in 37 of 256). Unclear: the characters may help here, and they are not needed.
Capped run 116 has 58% of the held-out triples right and tells all 96 quotients apart with no character above 2.7% in its table.

Planned and not run, as J took its budget: `table-waves` on four fresh seeds, foretold to leave by a wave from `b` in 3 of 4.

## What the review changed

Checked before it was accepted: its counts and exits on its own logs with this program, and four of its runs (`alone-half` and `alone-random` 104, the powered rows 114, the held table 104 for 750 updates), which come out line by line. Its arms are arms of this program now.

- Withdrawn: "the missing thing is the logarithms in the table" and "a plain run waits for a character". Narrowed: `clear-first`, `alone`, the order of events, and what "readable" means. Corrected: the floor of the mark, the lead of the readout over the loss, the decoy, which I had taken out of the counts in `9ef44f6ae` without saying so, and the count of the seeds in the table reading.
- Kept as they were: the first-phase arms, the table against the rest, characters against shuffled rows, the order `a, c, b`, the route `F`. I add to that of the review that it was made on the rows of a network at its start; G is the test in a standing one.

What I do not accept as it stands:

1. *"Project the characters out of the 96 rows."* The 95 characters and the constant span all functions of the 96 nonzero numbers, so rows without characters are 96 equal rows. H caps each at what chance gives instead.
2. *"A table that can move is needed in most seeds and a character planted in it is sufficient"* is right, but 4 of 6 with the whole table held says nothing of the characters: with only them held 0 of 8 fail to leave.
3. *A decoy of 0.52 as the chance level.* The readouts are asked on 4,608 pairs they were not fitted on, so 0.63 at `b` in seed 116 is not chance; the decoy says that the state holds as much of other products of `a` and `b`. Leaving out all models whose decoy passes changes 16 to 15 at `b` and 26 to 25 at `c`.
4. *The square class alone in 12 of 28*: by this program 11. In seed 108 a second character passes when the readout has 9,216 pairs in place of 3,072.

## Mistakes on the way

- `product-first`, `a b` in the place of `a`, was to be the control of `clear-first` and left at 2,000 (4 seeds, 1,750 to 2,250). `a b` is a square modulo 97 exactly when `a / b` is, so it shows one bit of the quotient in
  the clear. A function of `a b^m` shares with `a / b` the characters `j` with `(m + 1) j = 0` modulo 96, for `m = −2` only the trivial one: hence `a / b²`.
- The mark 4.45 can be passed by drift, by a network that is asked something at `b` and answers a few windows more. Two runs of `beside-wrong` (108, 110) passed it so; run on, they passed 4.35 at 5,500 and 6,000 (ratios 0.27 and 0.33).
- I took what is enough for what is missing, and did not run the test of need that my own limits named.

## Limits

- What a plain run waits for is open. It is not the quotient at `b`, and not a large character in the table.
- H and J start at 7,500 or later with moments of 0. A cap at chance leaves a character its 2.6%, and the network can read a small character by larger matrices: "not needed" is of characters above chance.
- `random-quotient` also takes away the row `a = 0`, whose answer `q = c` the plain rule teaches first.
- `then-sum` forgot the sum within 250 updates of the change (1.9% right), so A's "no part has a slope while the others are missing" is tested from the side of the division alone. `beside-some` never learned the quotient it was asked for (at most 4% right in any report, 9% in seed 105).
- The same seed's exit moves by a factor of 0.4 to 3 under changes that do nothing on average, so arms with 4 seeds show large effects only. One recipe, one warmup; the first phases of 5,000 updates cover the warmup.
- `F` and "readable" are of nonzero `a`; `F` patches the memory of `b` at all four blocks at once.

## Commands

In `experiments/capri_milli_mixed`; runs under `runs/why/division-first/ARM/sSEED`, each with `command.txt` and `commit.txt`; the review's under `review/`. 1,475,500 updates before the review, 292,250 after it, 1.3 GB.

```sh
cargo test --release division_first
target/release/capri-milli-mixed why division-first train ARM 104,105,106,107,108,109,110,111 --tail 1000
target/release/capri-milli-mixed why division-first train plain 104,105,106,107,108,109,110,111,115 --tail 750 --around 2000:50 --label plain-fine
target/release/capri-milli-mixed why division-first train plain 104,105,106,107,108,109,110,111 --tail 1000 --table characters --label table-characters
target/release/capri-milli-mixed why division-first train then-wrong 104,105,106,107 --tail 1000 --keep table --label then-wrong-table
# G, with --keep dealt for its control
target/release/capri-milli-mixed why division-first train then-wrong 112,113,114,115 --tail 500 --cap 12000 --from runs/why/division-first/review/then-wrong:5000 --keep table --rest runs/why/cohort --label late-table
# H, which makes capped and capped-control; J, seed by seed from the last weights of capped
target/release/capri-milli-mixed why division-first train plain 100,103,106,109,112,116,126,130 --tail 500 --cap 22500 --from runs/why/cohort:7500 --cap-characters 0.026 --label capped
target/release/capri-milli-mixed why division-first train plain 100 --tail 8500 --cap 24000 --from runs/why/division-first/capped:15500 --cap-characters 0.026 --label still-capped
target/release/capri-milli-mixed why division-first read 6 runs/why/division-first/cohort-3.jsonl runs/why/cohort/s104:10000,12500
target/release/capri-milli-mixed why division-first order runs/why/division-first/cohort-3.jsonl runs/why/cohort/s104
target/release/capri-milli-mixed why division-first roads runs/why/division-first/cohort-3.jsonl runs/why/cohort/s104
target/release/capri-milli-mixed why division-first exits runs/why/cohort runs/why/division-first then-quotient then-wrong
target/release/capri-milli-mixed why division-first exits runs/why/cohort runs/why/symmetry random-quotient
target/release/capri-milli-mixed why division-first letters runs/why/cohort/s101:17500,25000
```
