# Track `division-first`: does it divide before it can add, and is the division what holds it up?

Hypotheses A and B of [`task.md`](../task.md). The program is `capri-milli-mixed why division-first`, in
[`src/why/division_first`](../../capri_milli_mixed/src/why/division_first).

## Words

- **Exit**: the first report, one every 250 updates, whose held-out loss (16,384 triples of seen pairs `(x, c)`) is below 4.45. Knowing that
  `q = c` for `a = 0` and nothing else gives 96/97 · ln 96 = 4.517; rote learning of triples only raises the held-out loss. In the ten recorded
  seeds the exit is the report where the accuracy passes 4%, or the one before it, in eight; in seeds 3 and 6 the loss leaves 4,500 and 5,500 updates earlier
  and stops again at 3.9, so the accuracy hides the first exit there.
- **Readable**, at `b` or `c`: a linear readout of the state, fitted on half of the 9,216 pairs `(a, b)` of nonzero numbers and asked the
  other half, gives a character of `x = a / b` with `1 − error / power` of at least 0.4. A cosine without its sine gives at most 0.5. At `b` the best
  of the states after blocks 1, 2 and 3 counts, as that is what `c` can see of `b`; at `c` the state before the last FFN. The chance level is the best of the
  same characters times another character of `b`, in the same state, near −0.03.
- **Route**: `c` sees `b` by the keys and values of `b` alone. Give it those of another pair of the same quotient (`same`), or of another quotient (`other`), and leave
  those of `a`. `F = (loss other − loss same) / (loss other − loss intact)`: 1 if `c` takes from `b` its quotient and nothing else, 0 if the quotient at `b` is of no
  use to it.

## What was seen before the predictions (exploration, seeds 100 to 103 of the cohort)

Every model of these four up to update 60,000 was read, 15 each. Until the exit nothing at `b` or `c` prefers the quotient: 1.0 to 1.7% of the interaction of
`a` and `b` is a function of it, against 1.05% by chance and 1.1 to 1.2% for the best of 48 twists; only the last model before the exit shows a trace in some. Right after the exit `x` is
at `c` (0.49 to 1.00) and at `b` at most in part (0.02 to 0.91), and `F` is 0 within 0.05: `c` makes the quotient out of `a` and `b`, not out of `b`.
So against B I expect that the quotient first forms at `c`, at the exit and not before it.

## Predictions, committed before the runs that test them

Order of events, on the cohort's seeds 104 to 131, whose weights I have not read (I have seen the exits of 104 to 111 in the logs):

1. In the last model saved before the exit (every 2,500 updates) `x` is readable at `b` in at most 3 of the 28 seeds, and at `c` in at most 3.
2. In the first model saved after the exit it is readable at `c` in at least 25 of 28, and at `c` better than at `b` in at least 25. `F` is below 0.2 in at least 25.
3. Seeds 104 to 111 run again with a model every 50 updates around the exit: `x` is readable at `c` within 300 updates of the exit, before or after, in at least 7 of 8, and at `b`
   later than at `c` in at least 6.

Runs with other windows, each of the first weights, halves, draws and schedule of the plain run of its seed, seeds 104 to 111 unless said, stopped 1,000 updates after the exit or at 40,000. The number is the
exit over the exit of the plain run of the same seed. All predictions are for the median, and "all" for every seed.

| Arm | Windows | Prediction |
| --- | --- | --- |
| `clear-first` | `x, b, c` asked `q`: the quotient in the place of `a` | below 0.2 in all |
| `clear-second` | `a, x, c`: the quotient in the place of `b` | below 0.2 in all |
| `product-first`, 4 seeds | `a b, b, c`: another number in the place of `a`, so the control of the two above | 0.7 to 1.4 |
| `alone` | `a, b, c` asked `x` at `c` in place of `q`: division and nothing else | below 0.25 in all |
| `beside-quotient` | plain, and `x` asked at `b` as well | below 0.35 in all |
| `beside-some` | the same for one triple in 64 | below 0.6 |
| `beside-product` | plain, and `a b` asked at `b`: a wrong quotient, made of the same characters of `a` and `b` | 0.4 to 1 |
| `beside-random` | plain, and a table of `(a, b)` without a rule asked at `b` | above 0.8 |
| `order-shift-second` | `a, c, b`: no position before the last has both `a` and `b` | 0.6 to 1.6 |
| `order-shift-first`, 4 seeds | `c, a, b`: the same | 0.6 to 1.6 |
| `no-rule`, 4 seeds, to 30,000 | the table without a rule in the place of `x` in the answer | no exit |

And in two phases: 5,000 updates of one task, then the plain windows. The number is the updates from the change to the exit, over the plain run's exit:

| Arm | First 5,000 updates | Prediction |
| --- | --- | --- |
| `then-quotient` | `x` asked at `b`, nothing at `c` | below 0.15 in all |
| `then-product` | `a b` asked at `b` | 0.2 to 0.8 |
| `then-random`, 4 seeds | the table without a rule asked at `b` | above 0.7 |
| `then-sum` | `a, x, c` asked `q`: the sum without the division | 0.3 to 1 |

**What decides.** A says that no part has a slope while the others are missing. Then giving either part, `then-quotient` or `then-sum`, shortens the wait, and
each part alone, `alone` and `clear`, is learned fast. If only the quotient shortens it, the division is the bottleneck. If `alone` takes as long as the whole, the division is slow by itself, and the
standstill has nothing to do with the sum. If `beside-product` does as much as `beside-quotient`, what is scarce is the characters of `a` and `b` and not
their quotient. B is refuted if predictions 1 and 2 hold.
