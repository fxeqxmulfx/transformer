# Why does training on (a / b + c) mod 97 end at right answers? The task

The user, 2026-12-26: go on with the question why `a / b + c` converges, with as many agents as possible. This page was
written before any run of it. The outcome goes to `README.md`, the notes of a track to `tracks/<track>.md`.

## What is known

Network of [`capri_milli_mixed`](../capri_milli_mixed): 4 blocks, width 128, 4 heads, FFN 128, 405,664 weights, AdamW, 2,048
windows an update. At rate 0.01 and decay 0.01 with 500 of the 9,409 pairs `(x, c)`, `x = a / b`, hidden whole, all ten seeds
recorded end with every answer right, hidden pairs included. First report above the accuracy, in thousands of updates:

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| held-out triples 4% | 19.75 | 27 | 21.75 | 14.25 | 17.75 | 28 | 20.25 | 33 | 12.5 | 14.25 |
| held-out triples 90% | 48 | 34.75 | 34.25 | 64.25 | 21.25 | 29.5 | 82 | 46.25 | 33 | 45.75 |
| hidden pairs 10% | 59.25 | 32.5 | 30.5 | 153 | 44.75 | 28.5 | 106.5 | 40.25 | 124.5 | 100.75 |
| hidden pairs 99% | 67.75 | 177.75 | 135 | 160.5 | 49.5 | 175 | 114.5 | 355.75 | 136.75 | 114.75 |

So a run has up to three stages:

1. **The standstill.** The score stays near 2/97, which is what `q = c` for `a = 0` and a guess elsewhere gives, for 12,500
   to 33,000 updates. Of 21 runs of `capri_milli_v3` at the rate 0.01, with a warmup of 1,000 updates, 20 never leave it
   before the cooldown.
2. **The table.** The seen pairs `(x, c)` come right one by one and the hidden ones stay wrong. Seeds 1, 2, 5 and 7 pass
   10% of the hidden pairs before 90% of the other held-out triples: they seem to have no such stage, or a short one.
3. **The switch to the clock.** A function of `q - x - c`, in additive waves, takes the place of the table. What sets its
   time is the state of the table on the pairs trained on; what about the table ripens is open
   (`capri_milli_mixed/README.md`, *What ripens slowly*).

Open in Lean: no theorem says that the recorded training finds right answers from its own random start
(`src/Transformer/CapriMilli/V3/RightAnswers.lean`, `src/Transformer/CapriMilli/Wide/Joint.lean`,
`src/Transformer/TwoBases/SelfFound.lean`).

## The hypotheses to break

Guesses, written first so that they can be wrong.

- **A.** The standstill is a saddle. The answer hangs on `a`, `b` and `c` together, so near the start no single one of the
  network's parts has a slope to follow. Told `x` in place of `a` and `b`, the network has no standstill, or one at most a fifth as long.
- **B.** The network learns to divide first. When the score leaves 2/97, `x` is already readable at `b`, in characters.
- **C.** The warmup alone explains the runs that never start: with 4,410 updates of it in place of 1,000, at least 8 of 10 seeds
  leave the standstill in a run of 100,000 updates at the rate 0.01, and with 1,000 at most 3.
- **D.** Whether a run has a table stage is decided by the first weights more than by the half or the batches.
- **E.** The clock wins because it is cheaper: at the same size of the weights it gives every pair a larger margin than a table of
  9,409 entries can. With fewer values of `c` or `x` the table is cheaper and the switch does not come.
- **F.** Without the symmetry there is no clock: with a random Latin square in the place of `+`, the seen pairs are learned and the
  hidden ones never.
- **G.** The ripening is a loop: a larger clock leaves the table less to do, and a table that does less leaves the clock more
  room. With the clock's part taken out of the loss the table stops ripening.

## The tracks

Sixteen of runs and measurements, `capri-milli-mixed why <track>` in `../capri_milli_mixed/src/why/<track>.rs`:

| Track | Question |
| --- | --- |
| `standstill` | What grows during the standstill, and what ends it? (A) |
| `warmup` | Which warmups, rates, decays and lengths leave it at all? (C) |
| `division-first` | Is `x` there before the score moves, and what if it is given or withheld? (A, B) |
| `characters` | Which characters of `x` win at `b`, and what chooses them? |
| `table-ripening` | What about the table changes with its age? |
| `feedback-loop` | Is it a loop between the table and the clock? (G) |
| `roads` | Why have some seeds no table stage? (D) |
| `clock-waves` | Which waves does the clock end with, and what chooses them? |
| `basis-change` | Which part turns characters into waves, and how? |
| `symmetry` | What of the task does it need? Other groups, Latin squares, random functions. (F) |
| `data-size` | How much of the table must be seen, in triples and in pairs? |
| `solution-price` | Is the clock the cheaper solution, by the size of the weights? (E) |
| `batch-noise` | Does it need the noise of the batches? |
| `depth` | Which parts of the network does it need? |
| `small-model` | Is there a small model with the same three stages that can be solved? |
| `foretelling` | Can the times be told from the weights before? |

Eight in Lean, whose statements go to `src/`: `joint-layers`, `rates`, `hidden-questions`, `standstill-saddle`, `table-price`,
`self-fed-drift`, `second-reader-optimizer` and `second-reader-network`.

## Rules

- A design and its predictions, with numbers, are committed before the runs that test them. A prediction that fails stays on the page.
- A *cause* was changed on purpose with everything else held; the rest is a *reading*. Every number has its spread over seeds.
- Each track is attacked by a reviewer with runs of its own, then corrected.
- Shared runs: `runs/why/cohort/s100` to `s131` of `capri_milli_mixed`, 32 seeds of the recipe above stopped at 160,000 of 441,047 updates, a
  weight file every 10,000 updates and at 14 updates more, up to 35,000.
