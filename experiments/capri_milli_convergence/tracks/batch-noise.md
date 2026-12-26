# Batch noise: does the convergence need it?

Track `batch-noise` of [`task.md`](../task.md). Program: `capri-milli-mixed why batch-noise`
(`../../capri_milli_mixed/src/why/batch_noise.rs`). Runs: `../../capri_milli_mixed/runs/why/batch-noise/`. Corrected on 2026-12-26 after a review with runs of its own (`review/` there).

## Answer

**Whether the last stage needs the noise is open.** What the runs show, stage by stage:

- **Standstill: noise lengthens it, and too little noise sends the runs another way.** With 1,024 windows an update in place of 2,048 it lasts about 1.5 times as long, with 512 five seeds of six still stand at 60,000 updates.
  With 8,192, at the same rate and decay, 4 of 4 learn training triples *by rote* and are still at chance on the held-out ones at 40,000. Four times the decay undoes that: 4 of 4 leave at 4,250 to 5,250.
- **Table: noise slows the filling, not the right answers.** From one model, 8,192 windows reach 90% of the held-out triples in 0.36 of the updates (6 seeds of 6 sooner). With 512 it takes about 3 times as long, yet the hidden pairs come
  after 0.84, 0.99 and 0.56 of the shared run's updates.
- **Switch: more noise, somewhat sooner.** The wait is 0.53 of the control's with 128 windows, 0.77 with 512, 1.10 with 8,192: a factor of 2 for 64 times the windows. The same batches in the same order for ever change nothing.
- **With 32,768 windows the steps run low, and the switch did not come within the limits.** With every step held at one size it does come, after 1.50 and 1.32 of the updates of 2,048 windows held alike. So the steps have to be kept up, and the noise is one way to do that.
  But even there the draw of the batches fills 0.55 and 0.66 of AdamW's denominator squared. No run here switched with a small share of noise, and my attempt at a run with none failed at its control.

A whole run from the start to right answers was made with no batch but the recipe's.

## Design

An update steps along the mean gradient of some windows drawn at random out of 451,632 triples; how far that is from the whole gradient is the noise. At one model its variance
goes as `1 / windows`. The number of updates, the warmup of 4,410, the rate 0.01 and the decay 0.01 are the recipe's unless said.

| Name | Changed |
| --- | --- |
| `2048` | nothing: the control |
| `128`, `512`, `1024`, `8192`, `32768` | the windows of an update |
| `cycle` | 2,048 windows, but the same 221 batches, which cover the training half once, in the same order for ever |
| `epochs` | the list shuffled anew before each pass: the noise sums to 0 over a pass too, but there are new draws |
| `faster-` | no decay, steps at twice their size against the weights |
| `held-` | no decay, every update's move of the table and the matrices set to 0.0056 of their size, in AdamW's direction |
| `only-N-` | held, and trained on `N` triples of the training half alone |

| Stage | Starts from | Ends at the first report with | Given up after |
| --- | --- | --- | ---: |
| standstill | update 0 | 4% of the other held-out triples | 60,000; 8,192 windows 40,000 |
| table | the last saved model of the shared run 8,000 or more updates before its 90% | 90% of the other held-out triples | 25,000 |
| switch | its last model saved at a multiple of 10,000, 10,000 or more before its 10% of the hidden pairs | 10% of the hidden pairs | 40,000 |

**Seeds.** Standstill: 100 to 105, with 8,192 windows 100 to 103; the control is the shared run of the seed. Table and switch: 100, 106, 107, the first three shared runs with both stages, a rule made when 100 to 102 were known;
the review added 108, 111, 112 by the same rule, with the shared run as control. The control of 100, 106 and 107 starts from the same model with its moments at 0, like the others.

The design and the predictions S to O were committed before any run (`431ec4313`), H after S2 and `path` (`7f7bb2927`), K (`c7b861ef7`) and N (`39cd3b3f6`) after the review, each before its own runs.

## Predictions and what came

Ratios are of the updates to the end of the stage over the control's of the same seed, median, in brackets the range that I would call right.

| | Asked | Expected | Came |
| --- | --- | --- | --- |
| S1 | standstill, 8,192 windows | 0.7 (0.5 to 0.9) | **failed**: 0 of 4 leave; by rote instead |
| S2 | standstill, 512; 128 | 1.5 (1.2 to 2.2); 2.5 (1.7 to 4) | **failed**: 0 of 6 by 60,000; 0 of 2 |
| S3 | standstill, `cycle` | 1.0 (0.8 to 1.25) | **failed**: 0 of 3 by 60,000 |
| T1 | table, 8,192 | 0.8 (0.6 to 1.0) | **failed**, faster: 0.38, 0.38, 0.51; the review's seeds 0.36, 0.15, 0.52 |
| T2 | table, 512; 128 | 1.3 (1.0 to 1.8); never | **failed**: above 2.4, 2.9, 3.1; 128 not run |
| T3 | table, `cycle` | 1.0 (0.8 to 1.25) | not run |
| W1 | switch, 8,192 | 1.15 (0.95 to 1.4) | held: 1.17, 1.06, 1.08 |
| W2 | switch, 512; 128 | 0.77 (0.6 to 0.95); 0.4 (0.25 to 0.6) | held: 0.77, 0.85, 0.81, the review's 0.72, 0.74, 0.76; held by the review's runs: median 0.54 |
| W3 | switch, `cycle` | 1.0 (0.8 to 1.25) | held: 1.02, 0.98, 0.98 |
| W4 | `faster`, 32,768 over 2,048 | 1.2 (0.9 to 1.6) | **failed**: 0 of 2 by 8,000, with 2,048 at 3,750 and 5,750 |
| O1 | the draw's share of AdamW's denominator squared, 512, 2,048, 8,192, 32,768 windows | 0.96, 0.88, 0.67, 0.35, each to 0.1 | **failed** for two: 0.88, 0.74, 0.78, 0.21 |
| O2 | the rest is swing; what stays is below 0.05; with 32,768 it turns its sign within 5 updates | | held |
| O3 | steps against the weights at rest alike within 1.3 times, 512 to 32,768 windows | | **failed** for 32,768: 0.0019 against 0.0031 |
| H1 | standstill, 1,024 windows, heat 2 | 4 of 6 leave, 1.3 times the wait or more | held: 6 of 6, median 1.67 |
| H2 | 2,048 windows, decay 0.04, heat 4 | at most 1 of 4 by 40,000 | **failed**: 2 of 4, at 31,750 and 34,500 |
| H3 | 8,192 windows, decay 0.04, heat 1 | 3 of 4 leave, before the control | held: 4 of 4, 0.24 |
| H4 | 512 windows, decay 0.0025, heat 1 | 2 of 3 leave, 2 times the wait or more | held: 3 of 3, 2.3, 6.6, 4.2 |
| H5 | 512 windows in a `cycle` | 4 of 6 leave | **failed**: 0 of 6 by 60,000 |
| K1 | 2,048 held, over `faster` 2,048 | 1.0 (0.85 to 1.15) | **failed** on one: 1.00, 1.18, 1.04 |
| K2 | the draw's share, 2,048 held; 32,768 held | 0.75 (0.6 to 0.9); 0.25 (0.1 to 0.4) | held: 0.72, 0.88, 0.82; **failed**: 0.55, 0.66 |
| K3 | 32,768 held, over 2,048 held | 1.2 (0.8 to 1.5); above 2 if noise moves the weights along the road | at the edge: 1.50, 1.32; says little, as K2 failed |
| K4 | training loss, 32,768 held over 2,048 held | 0.6 (0.3 to 1.0) | **failed**: 0.17, 0.05 |
| N1 | 2,048 windows held, on 8,192 triples alone | the switch comes on both seeds | **failed**: 0 of 2 by twice the wait; with 16,384 triples 0 of 1 |
| N3 | no noise at all, over N1 | 1.5 (0.8 to 2.0) | not run, as N1 failed (nor N2, a check of its reading) |

`epochs`: expected to leave on 3 of 3 by 25,000; 2 did, at 22,250 and 17,500. Seed 103 has a held-out loss under 4.3 from 16,250, so has left by the measure of the track `standstill`, and is at 2.8% at 25,000.

The first design set a wait of 4 times for 8,192 windows as the mark of a switch driven by noise. That was no test: AdamW divides the noise by its own size, and the drift of the
README's model (*Where the square comes from*) does not depend on the noise that makes it. That the wait hardly moves speaks neither for the noise nor against it.

## The standstill

| Windows, decay | Leave by the held-out triples | At, thousands | The median in units of rate · decay, the recipe's 1 | Heat |
| --- | --- | --- | ---: | ---: |
| 8,192, 0.01 | 0 of 4, rote | not by 40 | – | 1/4 |
| 2,048, 0.01 | 32 of 32 | 11.5 to 37.3, median 17.9 | 18 | 1 |
| 8,192, 0.04 | 4 of 4 | 4.8, 5.3, 5.3, 4.3 | 20 | 1 |
| 512, 0.0025 | 3 of 3 | 39, 89.5, 48 | 12 | 1 |
| 1,024, 0.01 | 6 of 6 | 26 to 34.3, median 27.1 | 27 | 2 |
| 2,048, 0.1, rate 0.003 (`hidden-pairs`) | 10 of 10 | 20.8 to 49.8, median 32.8 | 98 | 3 |
| 2,048, 0.04 | 2 of 4 | 31.8, 34.5, not by 40 | above 149 | 4 |
| 512, 0.01 | 0 of 6 | not by 60 | above 60 | 4 |
| 128, 0.01 | 0 of 2 | not by 60 | above 60 | 16 |

- *Cause.* Fewer windows lengthen it. Of the 32 shared runs 4 leave at 26,000 or later, with 1,024 windows 6 of 6 (chance 1 in 13,000). The ratio by seeds, 1.67, leans on three fast controls; the medians give 1.5. With 512, seed 101 has a held-out
  loss under 4.3 from 44,750, so has left by that measure. That the others would stay for ever was not tried: 60,000 is a seventh of a run.
- *Cause.* With 8,192 windows 4 of 4 go by rote, 0 of 32 with 2,048 (chance 1 in 58,905; on the same four seeds alone 1 in 70). At 40,000 the training half is 15 to 16% right, the held-out triples 1.7 to 2.0%, the held-out loss 5.5 to 5.6. The shared runs memorize a little too before they leave, up to 4.8
  points more on the training half, against 14 to 15 here: two things race, and the noise moves the odds. Whether these runs come out later is open; nine recorded runs without decay that went by rote were still there at 441,000.
- *Cause.* Windows and decay can be traded: 8,192 windows leave with 4 times the decay, 512 with a quarter of it.
- *Reading, fitted.* One number, the heat `rate · decay / windows`, orders these waits, if time is counted in units of `rate · decay`; the raw waits are not in its order. The reason I gave for it: a feature grows if its gradient over the noise beats what the random turning of the
  weights wears off, and at one heat the speed goes as `rate · decay`. I chose it after S2, its edge, put at 3 to 4, is no edge, and the row of `hidden-pairs`, which the review found and which I had not used, falls in its place. It does not say which way a run leaves: at heat 0, without decay and with 2,048 windows, 5 of 10 recorded runs go by rote and 5 do not.
- *Guess.* That a lower bar lets single triples grow is why few draws end in rote. No run tests it.
- *Cause.* One order of batches repeated for ever delays leaving beyond 60,000 on 3 of 3 seeds, where the shared runs of the seeds leave by 16,750, and the sum of 0 over a pass is not why, as `epochs` has it too. Three things are left and not told apart: the batches' fixed membership, their fixed order and the lack of new draws.
  It is not the control's standstill either: at the end the training half has the loss 4.53 and the triples of the next batches 4.42 to 4.44, the held-out ones 4.63; with 512 fresh windows all are within 4.50 to 4.52. A batch's draw correlates by 0.45 with that of the same batch a pass later (one seed), so the reading is that the network learns the order.

## The table

Updates to 90% of the held-out triples; to 10% of the hidden pairs from the same model.

| Seed | 100 | 106 | 107 | 108 | 111 | 112 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 90%, the shared run | 10,500 | 9,000 | 9,500 | 11,000 | 9,750 | 8,250 |
| 90%, 2,048 | 10,500 | 10,000 | 10,250 | | | |
| 90%, 8,192 | 4,000 | 3,750 | 5,250 | 4,000 | 1,500 | 4,250 |
| 90%, 512 | not by 25,000 | 28,500 | 31,500 | | | |
| hidden pairs, the shared run | 27,250 | 29,500 | 95,750 | | | |
| hidden pairs, 512 | 23,000 | 29,250 | 53,750 | | | |

*Cause.* 8,192 windows fill the table sooner on 6 of 6 seeds, geometric mean 0.36 (one sign on six seeds by chance: 1 in 32). 512 fill it later on 3 of 3. But the table is not what counts: with 512 the hidden pairs come no later on 3 of 3, in seed 100 with 58% of the held-out triples right.
Whether 8,192 windows bring the *hidden pairs* sooner from here was not run.

## The switch

| Batches | To 10%: seeds 100, 106, 107 | Seeds 108, 111, 112 | Over the control | Road, seeds 100, 106, 107 |
| --- | --- | --- | ---: | --- |
| 2,048 | 12,000, 20,250, 15,750 | 13,500, 16,500, 10,250 (shared runs) | 1 | 0.117, 0.200, 0.169 |
| 128 | 6,250, 12,750, 8,500 | 8,000, 6,500, 5,500 | 0.53 | 0.067, 0.136, 0.098 |
| 512 | 9,250, 17,250, 12,750 | 9,750, 12,250, 7,750 | 0.77 | 0.090, 0.177, 0.138 |
| 8,192 | 14,000, 21,500, 17,000 | | 1.10 | 0.131, 0.208, 0.167 |
| 32,768 | not by 16,000, –, – | | | 0.059 at the end |
| `cycle` | 12,250, 19,750, 15,500 | | 0.99 | 0.114, 0.194, 0.167 |
| `faster`, 2,048 | 3,750, 5,750, 4,250 | | 0.29 | 0.110, 0.180, 0.140 |
| `faster`, 32,768 | not by 8,000, not by 8,000, – | | | 0.064, 0.070 at the end |
| `held`, 2,048 | 3,750, 6,000, 5,000 | | | 0.118, 0.188, 0.157 |
| `held`, 32,768 | 5,625, –, 6,625 | | | 0.176, –, 0.208 |

The *road* is the updates times the mean square of a step against the weights, read off the last update before each report. By the README's model the switch has a road to go and not a time. It is a reading, taken up after the review; for `held` it is exact.

- *Cause.* More noise, sooner, on 6 of 6 seeds with 512 and with 128. The spread by seeds is a factor 1.06 and 1.18, and another draw of the batches moves the control by up to 5% (on the three seeds with both). With 128 the held-out triples first fall to between 23 and 74% right, so those runs are not at rest.
- *Cause.* Short steps kept the switch away with 32,768 windows: on seed 100, without decay, the same batches do not switch in 8,000 updates with free steps, and do after 5,625 with held ones. A second seed switches with held steps too; its free run was not made.
- *Open.* What a switch without noise does. With held steps the loss falls to 0.061 and 0.005 (0.366 and 0.095 with 2,048), hangs on few triples, and so keeps a large draw. The wait is 1.31 and 1.33 times as long if the speed goes by the draw's share (0.72 over 0.55, 0.88 over 0.66) and 1 if only the
  steps' size counts; 1.50 and 1.32 came. That comparison was made after the runs. Two seeds do not decide it, and the share of seed 100 is itself unsure: 0.22 over the first half of its reports, 0.60 over the second.
- *The run without any noise* was to take the whole gradient of 8,192 fixed triples. Its control, 2,048 windows drawn from the same triples, does not switch by twice the wait on seeds 100 and 107, nor with 16,384 triples on seed 100: the network forgets the other triples (held-out accuracy 6, 11 and 17% at the end). So it was
  not run. It needs a larger part of the half, of 65,536 triples or more, which costs 32 of the recipe's updates each.

**What fills the denominator,** `path`: the gradient over 65,536 fixed triples beside the batch's own at each of 150 updates after 1,000 to settle, seed 100 at 50,000, as shares of AdamW's denominator squared (`shares`):

| Windows | The draw | Gradient of the loss | Its products 1, 2, 4 updates apart | What stays | Loss |
| ---: | ---: | ---: | --- | ---: | ---: |
| 512 | 0.88 | 0.12 | 0.10, 0.04, 0.04 | 0.002 | 0.95 |
| 2,048 | 0.74 | 0.26 | 0.13, 0.03, 0.04 | 0.002 | 0.24 |
| 8,192 | 0.78 | 0.22 | 0.26, 0.21, 0.12 | 0.035 | 0.009 |
| 32,768 | 0.21 | 0.81 | 0.30, 0.01, −0.08 | −0.003 | 0.17 |

The first two columns are without the fixed triples' own draw, `D · windows / 65,536` for a share `D` of the draw; the products still hold up to as much of it (0.10 in the last two rows). It is one spell of 150 updates of one seed. The row of 32,768 is a burst and not the usual state: its loss is 0.17, which only
4 of 64 reports of the long run reach (median 0.064). In that spell the gradient of the loss, turning round within 2 to 4 updates, filled the denominator; it does not follow that the switch can do without the noise.

## What the review changed

Withdrawn: that noise drives none of the stages, that the switch is indifferent to it, and that `path` shows why the switch needs no noise. Narrowed: the standstill with fewer windows, `cycle`, the table, the heat (a reading now), the row of 32,768 of `path`. Put back: the predictions for 128 windows, and
the hidden pairs of the runs with 512 from the table's start, which I had listed as failures to reach 90%. In the programs: `path` gives the shares without the fixed triples' draw, `compare` counts the control's wait from the update that a run starts from.

Not accepted, or in part:

1. *That the switch leans to needing the noise, by seed 100 with 32,768 windows.* The run was stopped at half the control's road, 0.059 against 0.117, or 0.78 of it if one goes by how far the weights moved between reports (0.085 of their size against 0.111). It shows short steps, not a switch that failed at equal road.
2. *That its steps died.* They were low at 57 of 64 reports, but the training loss has the mean 0.064, against 0.109 in the control, and 40 of 64 reports have it at 0.01 or more: it stands still and bursts, and the reports mostly meet it standing.
3. *That noise of the size of 2,048 windows should be added to 32,768.* Windows are drawn one by one with replacement, so the mean gradient of a batch is that of the loss for any number of windows. With a draw of the same covariance added the arm is the control, up to the draw's higher moments. For the same reason
   "seeing four times as many triples per update" is no rival to the bar as the reason for the rote runs: the mean gradient is the same, and only the draw differs. The guess stays a guess, as the growth of single triples was not watched.

## Limits

- One setting of the network, 1 to 6 seeds an arm. A run "by rote" or "standing" is so up to where it was stopped.
- The next runs to make: a whole run with 8,192 windows and decay 0.04; the switch without noise on 65,536 triples or more; the 221 batches of `cycle` in a new order each pass.
- The heat's reason takes weights at rest; the warmup was still on when 8,192 windows with decay 0.04 left. `--hold` holds the table and the matrices, not the few gains and offsets.
- Cost: the first part 2.12 million updates and about 1,740 s of the card, twice what it was given; the review 209,250 updates. The amendment took 52,500 updates, worth 236,000 of 2,048 windows, but held the card for 302 s, as much as 507,000 of them: holding a step reads and
  writes the weights through the processor, 2.7 ms an update.

## Commands

`command.txt` beside each log has the run's own. With `A=target/release/capri-milli-mixed`, `R=runs/why/batch-noise`, `C=runs/why/cohort`:

```sh
$A why batch-noise train --seed 100 --windows 8192 --decay 0.04 --stop-at 40000 --until held:0.04 --out $R/standstill/8192-decay0.04/s100
$A why batch-noise train --seed 100 --draws cycle --stop-at 60000 --until held:0.04 --out $R/standstill/cycle/s100
$A why batch-noise train --seed 100 --from $C/s100:50000 --windows 512 --order 1 --stop-at 90000 --until pairs:0.5 --out $R/switch/512/s100
$A why batch-noise train --seed 100 --from $C/s100:50000 --hold 0.0056 --windows 32768 --order 1 --every 125 --stop-at 57500 --until pairs:0.1 --out $R/switch/held-32768/s100
$A why batch-noise train --seed 100 --from $C/s100:50000 --only 8192 --hold 0.0056 --order 1 --every 125 --stop-at 57500 --until pairs:0.1 --out $R/switch/only-8192-drawn/s100
$A why batch-noise compare held:0.04 $C $R/standstill/*                                  # and held:0.9 of table/
$A why batch-noise compare pairs:0.1 $R/switch/2048-order1 $R/switch/*                   # held-32768 against held-2048
$A why batch-noise compare pairs:0.1 $C $R/review/switch/* $R/review/table/512 $R/table/512
$A why batch-noise path $R/path/path.jsonl 2048 1 fresh 1000 150 32 $C/s100:50000 $C/s100:10000
$A why batch-noise shares $R/path/path.jsonl
cargo test --release batch_noise -- --include-ignored                                    # two of them need the card
```

**Checks.** `train` with fresh draws of 2,048 windows gives the shared run's reports digit for digit, over 1,500 updates and, with the present program, over 500. Four passes of 512 windows give the gradient of one pass of the same 2,048 to 3 · 10⁻⁷, and one pass the recipe's
update bit for bit. A held update has the size asked for to 10⁻⁶ and AdamW's direction, and weights written back as they were change nothing. `path` tells swing, slope and draw apart on a made-up path whose shares are known, with and without the fixed triples' draw, and so does the reading of `--hold` on made-up batches.
