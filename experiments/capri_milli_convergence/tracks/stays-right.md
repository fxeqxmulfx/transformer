# Track stays-right: do the seen triples stay right?

## Question

[`V3/StaysWhile`](../../../src/Transformer/CapriMilli/V3/StaysWhile.lean) proves for the network, the constants and the
schedule of the ten seeds: from any update of a run on, all `N` seen triples stay right for as long as the penalty of the
decay has not fallen too far,

`N loss(first) + N ε (Σ h(first) − Σ h(later)) < log 2`,

or an offset or a gain passes a bound. Here `h(x) = −|x| − log(1 − decay |x|) / decay`, `ε = 10⁻⁸` and `N = 451,632`. The
theorem is for rates below a bound that is not computed, and for updates that see all seen triples. Over which stretches of
the recorded runs does the condition hold? And do their answers stay right?

The bound of the rates that the proof gives is small. It is at most `ε (1 − √0.98) / 8 = 1.26 · 10⁻¹¹`, some `8 · 10⁸` times
below the rate 0.01 (`V3/StaysMemory`). At such rates the 441,047 updates of a training add up to `5.5 · 10⁻⁶`, and no number
of the network moves by more than `1.5 · 10⁻⁵`. So the proof does not reach the recorded runs. What can be asked of them is
whether the inequality holds in them too.

[`stays_right`](../stays_right) reads the weight files in binary64 on the processor and computes the loss over all seen
triples, which it makes from the seed as `Divide::hiding` does. Nothing is trained.

```sh
cd experiments/capri_milli_convergence/stays_right
cargo test --release
cargo run --release -- THREADS EVERY RUN_DIRECTORY...
```

All sums below are in units of `log 2`, the least that a wrong triple costs. So *loss* is `N loss / log 2` and *penalty* is
`N ε Σ h / log 2`, and the condition is `loss(first) + penalty(first) − penalty(later) < 1`. One unit of the penalty is
`Σ h = 153.5`.

## What the files say

**The ten seeds** (`runs/hidden-pairs/l4-w128-f128-b2048-lr1e-2-wd1e-2-hide500`, all triples read). The files are after
every 50,000 updates and after the last one, 441,047; the cooldown begins after 396,942. The last column is how far `Σ h` may
fall from the end of the training on before the condition fails.

| Seed | Wrong after 400,000 | Loss at the end | Penalty at the end | Wrong at the end | `Σ h` at the end | May fall by |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 111 | 4.916 | 1.52 | 0 | 234 | loss too large |
| 1 | 305 | 4.911 | 1.49 | 0 | 229 | loss too large |
| 2 | 1,536 | 0.528 | 2.16 | 0 | 332 | 72.5 |
| 3 | 5 | 4.602 | 1.74 | 0 | 268 | loss too large |
| 4 | 661 | 4.782 | 1.61 | 0 | 247 | loss too large |
| 5 | 6,164 | 0.107 | 2.50 | 0 | 383 | 137.0 |
| 6 | 168 | 4.753 | 1.50 | 0 | 230 | loss too large |
| 7 | 4,711 | 0.413 | 2.55 | 0 | 391 | 90.1 |
| 8 | 354 | 4.544 | 2.13 | 0 | 326 | loss too large |
| 9 | 338 | 4.654 | 1.82 | 0 | 280 | loss too large |

- **The condition holds over no stretch between two files.** The loss is below one triple in 3 of the 100 files, each the last
  of its run, and nothing is recorded after it. For these three the theorem speaks of a training that would go on from there.
- **How long the theorem would reach from there.** Σ h falls by at most `seedPenaltySpeed` for each unit of the summed rates
  (`V3/StaysRates`). For the seeds 2, 5 and 7 this speed is 2,092, 2,256 and 2,281 at the end. So all seen triples stay right,
  at small rates on the whole half, until the rates have added up to 0.034, 0.060 and 0.039. The rates of a whole training add
  up to 4,168. The bound has every number shrink as fast as AdamW can make it, so the true time may be longer.
- **Before the end the answers do not stay right.** In all 80 files after 50,000 to 400,000 updates some seen triples are
  wrong, 5 to 346,950 of them. Only the last of these files is from the cooldown, 3,058 updates into it.

**The runs `s100` to `s131`** (`runs/why/cohort`, 992 files, up to 160,000 updates, all at the full rate after the warmup).
Here every eighth numerator was read (`EVERY = 8`), which gives lower bounds, and the files that this left open were read
whole. The loss is above one triple in all 992. Three files have all seen triples right, and the next file of the same run,
10,000 updates later, has not:

| Seed | All right after | Loss | Penalty | 10,000 updates later: wrong | Loss | Penalty | The theorem allows, at small rates |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 108 | 130,000 | 9.49 | 4.30 | 378 | 3,210.7 | 4.41 | 9 |
| 113 | 140,000 | 14.48 | 4.06 | 1,757 | 19,713.2 | 3.54 | 14 |
| 130 | 110,000 | 4.81 | 4.10 | 533 | 3,533.8 | 4.45 | 4 |

- **So the recipe, as it was trained, is no case of the theorem.** `seedRun_wrong_le_from` allows at most
  `loss(first) + penalty(first) − penalty(later)` wrong triples, up to any margin, at small enough rates on the whole half.
  The runs have 42 to 133 times as many. Loss and penalty together also rose in 22 of the 80 steps from one file of the ten seeds
  to the next, by 268 to 45,882. The theorem has a smaller rate, all seen triples in each update and real arithmetic; which of
  the three makes the difference was not tested.
- Seed 130 had after 110,000 updates about the loss that seven of the ten seeds have at their end, and lost answers within 750
  updates: 0.23% of the 16,384 seen triples of its report were wrong after 110,750. So a loss of this size alone does not keep
  the answers at the rate 0.01.
- In the reports of the ten seeds, on 16,384 seen triples, the last wrong answer is after 427,250 to 433,250 updates. The rate
  is then between 0.0022 and 0.0008, and falls to 0. That the falling rate keeps the answers is a guess that fits this.
- The largest gain is 99.96, the largest offset 13.49, the largest number of the table and the matrices 26.9. So with
  `bound = 128` and starts below 50 no file of the recipe is in the case of an escape.

**Rate 0.003 and decay 0.1** (`runs/hidden-pairs/l4-w128-f128-b2048-lr3e-3-wd1e-1-hide500`, ten seeds, all triples read; the
theorem for them is `activationRun_right_while_penalty`). One of the 100 files has a loss below one triple, that of seed 9
after 300,000 updates. This is the only place in all files read where the condition holds between two files of a run:

| Seed 9 after | Loss | Penalty | Wrong |
| ---: | ---: | ---: | ---: |
| 300,000 | 0.059 | 0.917 | 0 |
| 350,000 | 730.309 | 1.521 | 77 |
| 400,000 | 2,196.106 | 1.045 | 299 |
| 441,047 | 4.817 | 0.241 | 0 |

- **There the condition holds and the answers are lost.** The penalty rose, so the theorem would allow no wrong triple after
  350,000 and 400,000 updates. The gains and offsets of the files of this run are below 6, so there is no sign of an escape. No
  theorem is contradicted: this training has the rate 0.003, drawn batches and rounded arithmetic. But it shows that the
  theorem does not carry over to the training as it was run.
- Loss and penalty together are 0.976 after 300,000 updates, below one triple. So a new run from this file, with empty
  moments, would meet the stricter condition of `activationRun_keeps_right`. Whether the recorded run met it there cannot be
  read: that energy has the memory of the past steps besides, which is in no weight file.
- Nine of the ten seeds have all seen triples right at the end; seed 5 has 3,084 wrong. The nine have losses of 1.70 to
  109.6 there, above one triple.

**The other runs of `runs/hidden-pairs`** (no decay at the rates 0.01 and 0.003, and decay 0.1 and 1 at the rate 0.01: 21
runs, 189 files after the start, `EVERY = 8`). In none is the loss below one triple; the least partial loss is 1,992.
Without decay the penalty is 0 and the theorems, which ask for a positive decay, do not speak of the run.

## What this does not say

- The weight files are 10,000 or 50,000 updates apart. Between them the condition was not read, and of the cooldown, updates
  396,942 to 441,047, only the state after 400,000 and the last one are there. So the stretch in which the ten seeds come to
  keep their answers cannot be read.
- For the three seeds that meet the condition at their end, the theorem speaks of a new run from these weights: moments that
  begin at 0, the whole seen half in each update, real arithmetic and rates that are `10⁸` times smaller.
- That weights with the seeds' decay can meet the condition for 451,632 triples is known from these measurements alone. In
  Lean there is a case with 9,312 triples (`V3/StaysIdle`), and one with all triples and a decay below a bound that is not
  computed (`V3/StaysStart`).
- The rows are measurements in binary64 of weights that were trained in FP32 and BF16. They are not proved in Lean.
- Seven seeds end at a loss of 4.5 to 4.9 triples, and the theorems do not cover them, although all their answers are right.
  Whether some other argument from the loss alone could, is open. For a set of 9,121 triples it could not:
  `exists_wrong_near_threshold` has weights with a loss within a fiftieth of `log 2 / N` there and one wrong answer, a tie of
  two classes. Nothing of this kind is proved for the seen half of a seed.
