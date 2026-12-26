# Batch noise: does the convergence need it?

Track `batch-noise` of [`task.md`](../task.md). Program: `capri-milli-mixed why batch-noise`
(`../../capri_milli_mixed/src/why/batch_noise.rs`). Runs: `../../capri_milli_mixed/runs/why/batch-noise/`.

## Answer

The three stages answer differently.

- **The standstill is held by the noise, and too little noise ends it the wrong way.** With 2,048 windows an update all 32 shared runs leave it, at
  11,500 to 37,250 updates. With 512 none of 6 gets to 4% of the held-out triples in 60,000, with 128 none of 2. With 8,192, at the same rate and decay, 4 of 4 learn their
  training triples *by rote* from update 4,750 on, and the held-out ones stay at chance to the end at 40,000. Noise and decay can be traded: 8,192
  windows with 4 times the decay leave at 4,250 to 5,250, sooner than any shared run, and 512 with a quarter of it leave too, later.
  One number, the heat `rate · decay / windows`, orders all of these runs.
- **The table stage does not need it.** From one model, 8,192 windows come to 90% of the held-out triples in 0.38, 0.38 and 0.51 of the updates of 2,048. With 512
  windows three seeds of three are at 50 to 64% after 2.4 to 2.5 times the control's updates.
- **The switch hardly sees it.** From one model, the hidden pairs come right after 0.81 of the control's updates with 512 windows, 1.10 with 8,192 and 0.99
  with one order of batches repeated for ever: 16 times the variance, 1.36 times the speed. What fills the steps does not matter there as long as there are steps:
  with 32,768 windows and no decay the loss runs out, and so does the switch.

So the noise is no motor of any stage. It is a bar: at the start it decides what can grow against it, nothing, the quotient, or single triples too.

## Design

An update steps along the mean gradient of some windows drawn at random out of 451,632 triples; how far that is from the whole gradient is the noise. Its variance
goes as `1 / windows` at one model. The number of updates, the warmup of 4,410, the rate 0.01 and the decay 0.01 are the recipe's unless said.

| Name | Changed |
| --- | --- |
| `2048` | nothing: the control |
| `128`, `512`, `1024`, `8192`, `32768` | the windows of an update |
| `cycle` | 2,048 windows, but the same 221 batches, which cover the training half once, in the same order for ever; nothing is random any more |
| `epochs` | the same, the list shuffled anew before each pass: the noise sums to 0 over a pass too, but nothing comes again |

| Stage | Starts from | Ends at the first report with | Given up after |
| --- | --- | --- | ---: |
| standstill | update 0 | 4% of the other held-out triples | 60,000; 8,192 windows 40,000 |
| table | the last saved model of the shared run 8,000 or more updates before its 90% | 90% of the other held-out triples | 25,000 |
| switch | its last model saved at a multiple of 10,000, 10,000 or more before its 10% of the hidden pairs | 10% of the hidden pairs, 50% | 40,000 |

**Seeds.** The standstill: 100 to 105, with 8,192 windows 100 to 103; the control is the shared run of the seed, with the same first weights and halves. Table and switch: 100, 106 and 107, the first
three shared runs with both stages, a rule made when 100 to 102 were known. They start at 35,000, 60,000, 40,000 and at 50,000, 70,000, 120,000. The control starts from
the same model with its moments at 0, like the others.

The design and the predictions S to O were committed before any run (`431ec4313`), H when S2 with 512 windows and `path` were in (`7f7bb2927`), `epochs` before its
run. Cut for the budget, before their results: 128 windows and `cycle` in the table stage, 128 in the switch, 32,768 on seed 107, `cycle` in the standstill but on seeds 102 to 104, and the limits of the table stage (from 40,000) and of 32,768 windows (from 12,000 to 8,000).

## Predictions and what came

Ratios are of the updates to the end of the stage over the control's of the same seed, median, in brackets the range that I would call right. 10 of 17 rows failed in whole or in part.

| | Asked | Expected | Came |
| --- | --- | --- | --- |
| S1 | standstill, 8,192 windows | 0.7 (0.5 to 0.9) | **failed**: 0 of 4 leave; by rote instead |
| S2 | standstill, 512; 128 | 1.5 (1.2 to 2.2); 2.5 (1.7 to 4) | **failed**: 0 of 6 by 60,000; 0 of 2 |
| S3 | standstill, `cycle` | 1.0 (0.8 to 1.25) | **failed**: 0 of 3 by 60,000 |
| T1 | table, 8,192 | 0.8 (0.6 to 1.0) | **failed**, faster: 0.38, 0.38, 0.51 |
| T2 | table, 512 | 1.3 (1.0 to 1.8) | **failed**: above 2.3 on 3 of 3 |
| W1 | switch, 8,192 | 1.15 (0.95 to 1.4); 4 if noise drives it | held: 1.17, 1.06, 1.08 |
| W2 | switch, 512 | 0.77 (0.6 to 0.95); 0.25 if noise drives it | held: 0.77, 0.85, 0.81 |
| W3 | switch, `cycle` | 1.0 (0.8 to 1.25); above 1.5 if it needs a random walk | held: 1.02, 0.98, 0.98 |
| W4 | switch without decay at twice the steps, 32,768 over 2,048 | 1.2 (0.9 to 1.6) | **failed**: 0 of 2 by 8,000, with 2,048 at 3,750 and 5,750 |
| O1 | share of the draw in AdamW's denominator, 512, 2,048, 8,192, 32,768 windows | 0.96, 0.88, 0.67, 0.35, each to 0.1 | **failed** for two: 0.88, 0.74, 0.78, 0.21 |
| O2 | the rest is swing; what stays is below 0.05; with 32,768 it turns its sign within 5 updates | | held |
| O3 | steps against the weights at rest alike within 1.3 times, 512 to 32,768 windows | | in part: 0.0031 and 0.0032 with 512 and 8,192 in the standstill; 1.35 times apart in the switch of seed 100; 32,768 never at rest |
| H1 | standstill, 1,024 windows, heat 2 | 4 of 6 leave, 1.3 times the wait or more | held: 6 of 6, median 1.67 |
| H2 | 2,048 windows, decay 0.04, heat 4 | at most 1 of 4 by 40,000 | **failed**: 2 of 4, at 31,750 and 34,500 |
| H3 | 8,192 windows, decay 0.04, heat 1 | 3 of 4 leave, before the control | held: 4 of 4, 0.24 |
| H4 | 512 windows, decay 0.0025, heat 1 | 2 of 3 leave, 2 times the wait or more | held: 3 of 3, 2.3, 6.6, 4.2 |
| H5 | 512 windows in a `cycle` | 4 of 6 leave | **failed**: 0 of 6 by 60,000 |

`epochs`: expected to leave on 3 of 3 by 25,000; 2 did, at 22,250 and 17,500. Seed 103 has a held-out loss under 4.3 from 16,250, so has left by the measure of the track `standstill`, and is at 2.8% at 25,000.

## The standstill: one number

A feature of size `s` that would help has a gradient `h s`. AdamW divides it by the root mean square `N` of the weight's gradient, nearly all noise, so the feature
grows by `ρ h / N` of itself an update, `ρ = √(2 · rate · decay)` the step against the weights at rest. The steps are mostly random and turn the weights, which wears it down by `k ρ²` of itself.
It grows if `N ρ < h / k`. With `N` as `1 / √windows` the sign hangs on `heat = rate · decay / windows`, and at one heat the speed goes as `rate · decay`. The guess was made after S2 and tested by H.

| Heat, the recipe's 1 | Windows, decay | Leave by the held-out triples | At, thousands |
| ---: | --- | --- | --- |
| 1/4 | 8,192, 0.01 | 0 of 4, rote | – |
| 1 | 2,048, 0.01 | 32 of 32 | 11.5 to 37.3, median 17.9 |
| 1 | 8,192, 0.04 | 4 of 4 | 4.8, 5.3, 5.3, 4.3 |
| 1 | 512, 0.0025 | 3 of 3 | 39, 89.5, 48 |
| 2 | 1,024, 0.01 | 6 of 6 | 26 to 34.3 |
| 4 | 2,048, 0.04 | 2 of 4 | 31.8, 34.5, not by 40 |
| 4 | 512, 0.01 | 0 of 6 | not by 60 |
| 16 | 128, 0.01 | 0 of 2 | not by 60 |

- *Cause.* Each row differs from another in the windows or in the decay alone, from the same first weights and halves. At the decay 0.04 the steps are alike (0.0061 to 0.0064 and 0.0064 to 0.0067 of the weights),
  and the windows alone make 4,250 to 5,250 updates out of 31,750 and more. If fate did not hang on the windows, 4 of 4 by rote against 0 of 32 would have the
  chance 1 in 58,905, and 0 of 6 leaving against 32 of 32 less than 1 in 2 million.
- *Heat 4 is slow, not barred.* Two of 4 leave with 2,048 windows, where the guess has things go 4 times as fast as with 512; and seed 101 with 512 has its held-out loss under 4.3 from 44,750 and 2.9% at 60,000. So the edge I put at 3 to 4 is no edge.
- *A saddle alone does not say this.* Half the signal in the noise would then make the wait twice as long (S2), and four of the six seeds stood more than 3 times theirs. It agrees with what the track `standstill` finds with a random walk added to the weights.
- *Rote.* With 8,192 windows the training half goes from 3 to 4% right at 4,000 to 15 to 16% at 40,000, the held-out loss from 4.6 to 5.5. The reading: a bar 4 times lower lets single triples grow too. In
  `capri_milli_mixed` 5 of 10 runs without decay went the same way with 2,048 windows, so low heat does it from either side. Whether these runs would come out of it later was not tried.
- *The slope under the noise,* a reading: in seed 100 at 10,000 the part of the gradient that lasts through 150 updates is 0.0026, 0.013, 0.047 and 0.16 of AdamW's denominator squared with 512, 2,048, 8,192 and 32,768 windows.

**A repeated order holds the standstill, and the lack of chance is not why.** `cycle` stands on 3 of 3 and `epochs` leaves on 3 of 3 by the loss, though the noise of both sums to 0 over a pass. In `cycle`
a batch's draw correlates by 0.45 with that of the same batch a pass later (seed 100 at 10,000; 0.13 at 50,000), and the training loss at 60,000 is 4.41 to 4.45 where
triples of the training half asked at the report's model give 4.50 to 4.51; with fresh draws of 512 windows the two are alike. The
reading: the network learns the order, each batch at its turn. That is also why H5 says nothing of the walk: with 512 windows the weights in the cycle are as large (0.67 to 0.70) as with fresh draws (0.68), so the walk went on.

## The table and the switch

Updates to the end of the stage; in the control's row the shared run from the same model, with its moments and other batches, says how much the draw alone moves it.

| Batches | Table, to 90%: seeds 100, 106, 107 | Switch, to 10% | Switch, to 50% | Loss on the way of the switch |
| --- | --- | --- | --- | --- |
| 2,048, the shared run | 10,500, 9,000, 9,500 | 12,250, 19,500, 15,750 | 13,750, 21,750, 17,750 | |
| 2,048 | 10,500, 10,000, 10,250 | 12,000, 20,250, 15,750 | 13,500, 22,750, 17,750 | 0.100, 0.075, 0.027 |
| 512 | not by 25,000 (64, 61, 50%) | 9,250, 17,250, 12,750 | 10,500, 19,000, 15,000 | 0.435, 0.346, 0.127 |
| 8,192 | 4,000, 3,750, 5,250 | 14,000, 21,500, 17,000 | 15,000, 23,750, 19,500 | 0.051, 0.019, 0.006 |
| `cycle` | | 12,250, 19,750, 15,500 | 13,750, 22,000, 18,000 | 0.098, 0.077, 0.027 |
| 2,048, twice the steps, no decay | | 3,750, 5,750, 4,250 | 4,250, 6,500, 4,750 | 0.361, 0.311, 0.113 |
| 32,768, twice the steps, no decay | | not by 8,000 (seeds 100, 106: 3.7%, 0.6%) | | 0.173, 0.056 |

- The draw alone moves the switch by 5% at most and the table's end by 10%. The changes with 512 and 8,192 windows have the same sign on all three seeds, but three seeds alone give that by chance 1 time in 4.
- The switch's speed goes as the windows to the power −0.11 from 512 to 8,192, by the geometric means 0.81 and 1.10. A drift made by the noise's variance would have −1, one made by its size −0.5. This is what `Valley.lean` says of a road
  between walls, whatever the noise (`drift_atRest`), up to the rest of 0.11, now on three seeds and in both directions. Twice the steps switch in 0.27 to 0.31 of the time, near the 0.25 of the square.
- With 32,768 windows and no decay the loss is near 0.001 most of the time from some 3,500 updates on and the steps are mostly 0.0001 to 0.0004 of the weights in place of 0.0055: the loss has run out, as in the long run of `capri_milli_mixed`. So this
  is no test of the switch without noise, only of what keeps the steps alive: the noise or the decay has to. With the decay on, 8,192 windows have low spells too (0.0004, seed 100) and come out of them.

**Noise or swing?** `path` reads the gradient of the loss over 65,536 fixed triples at each of 150 updates after 1,000 to settle, beside the batch's own, seed 100 at 50,000. All as shares of AdamW's denominator squared:

| Windows | The draw | Gradient of the loss | The same, 1, 2, 4 updates apart | What stays | Loss |
| ---: | ---: | ---: | --- | ---: | ---: |
| 512 | 0.88 | 0.13 | 0.09, 0.04, 0.04 | 0.002 | 0.95 |
| 2,048 | 0.74 | 0.28 | 0.13, 0.03, 0.04 | 0.002 | 0.24 |
| 8,192 | 0.78 | 0.32 | 0.26, 0.21, 0.12 | 0.035 | 0.009 |
| 32,768 | 0.21 | 0.92 | 0.30, 0.01, −0.08 | −0.003 | 0.17 |

(The draw is corrected for the fixed triples' own, by `1 + windows / 65,536`.) So with 32,768 windows the denominator is full too, of the weights' own swing across steep directions, which forgets itself in 2 updates and then turns
its sign. That is why the switch needs no noise to have its steps. It is one window of 150 updates of one seed; the one of 8,192 fell in a spell of falling loss.

## After the review: the design of the switch with little noise

Written on 2026-12-26 after the review of this page and before the runs it describes.

The review ran seed 100 from 50,000 with 32,768 windows and the decay on: no switch in 16,000 updates, where the control takes 12,000. It reads that as a lean towards "the switch needs
the noise". The run cannot say so. Its steps were small most of the time, and the README's model of a valley has the speed go by the *square* of the step. Let the *road* of a run be the sum
over its updates of the squared step against the weights, estimated from the last update before each report. The control's switch comes at 0.117, 0.200, 0.169 (seeds 100, 106, 107), with twice the steps at
0.110, 0.180, 0.140, with 8,192 windows at 0.131, 0.208, 0.167. The runs with 32,768 windows were stopped at 0.059 (the review's), 0.064 and 0.070: about half way. So little noise and
short steps came together in all three, and only the steps have been seen to matter.

**The run that parts them.** `--hold 0.0056`: no decay, and every update moves the table and the matrices by 0.0056 of their size, the root mean square step of the switch at twice the steps (0.0054 to 0.0057),
in the direction that AdamW gives. Two arms, 2,048 and 32,768 windows, from the models of the switch: seeds 100, 107 and 106 at 50,000, 120,000 and 70,000, a report every 125 updates, to 10%
of the hidden pairs. The arms differ in the windows alone, and have the same road at the same update. At each report two fresh batches give the draw's share of AdamW's denominator squared.

The arm that the review asks for beside it, 32,768 windows with noise of the size of 2,048 added, is not run. Windows are drawn one by one with replacement, so the mean gradient of a batch is that of
the loss for any number of windows, and what sets batches apart is the distribution of the draw alone. With a draw of the same covariance added that arm is the control up to the draw's higher moments.

| | Asked | Expected |
| --- | --- | --- |
| K1 | 2,048 windows held, over 2,048 at twice the steps (3,750, 4,250, 5,750) | 1.0 (0.85 to 1.15) |
| K2 | the draw's share with 2,048 windows held; with 32,768 | 0.75 (0.6 to 0.9); 0.25 (0.1 to 0.4). Above 0.5 the test says nothing about little noise |
| K3 | wait with 32,768 held, over 2,048 held | 1.2 (0.8 to 1.5) if the noise is needed only for the size of the steps; above 2 if it is what moves the weights along the road |
| K4 | training loss on the way, 32,768 held over 2,048 held | 0.6 (0.3 to 1.0): the swing alone keeps a loss up |

Limits: 2.0 times the seed's wait with 2,048 held. One update with 32,768 windows costs 16 of the control's, so all together are held to 175 s of the card, 294,000 updates' worth. Seed 106 comes last and is run if at least 1.3 times its
wait fits in what is left, else not at all. Between 1.5 and 2, or with the seeds on both sides, the answer is "in part".

**What came.** The waits with 2,048 windows held were 3,750, 5,000 and 6,000 updates (seeds 100, 107, 106), with 32,768 held 5,625 and 6,625 (seeds 100, 107), 1.50 and 1.32 times as long; seed 106 did not fit any more.
K1 failed on one seed of three (1.00, 1.18, 1.04), K2 held for 2,048 windows (0.72, 0.88, 0.82) and *failed* for 32,768: the draw fills 0.55 and 0.66, not 0.25. The loss falls with the noise, to 0.061 and 0.005, and then
hangs on few triples, so its draw stays large beside its gradient. By the rule above the test says that short steps were what kept the switch away, and nothing about a switch with little noise. K3 is at the edge of its range, K4 failed: 0.17 and 0.05.

**A second design, written after these runs and before its own.** A gradient without any noise at a price that can be paid: `--only 8192` takes 8,192 triples of the training half, drawn once by the seed, and
`--windows 8192 --draws cycle` asks all of them at every update, so the step is along the whole gradient of the loss that is trained and nothing is random. Its control draws 2,048 windows an update out of the same 8,192 triples. Both start from the same
models as above (seeds 100 and 107, weights that were trained on the whole half), with steps held at 0.0056. The triples ask 60% of the seen pairs `(x, c)`, so this is not the recipe's data, and the control says what that does.

| | Asked | Expected |
| --- | --- | --- |
| N1 | the control on 8,192 triples, over 2,048 windows held on all triples (3,750 and 5,000) | the switch comes on both seeds, 1.0 (0.6 to 2.0) |
| N2 | the draw's share in the arm without noise | 0 but for rounding, below 10⁻⁶: a check of the reading |
| N3 | the wait without noise, over the control on the same triples | 1.5 (0.8 to 2.0). Not by 2.0 times on both seeds: the switch needs the draw, or is less than half as fast without it |

Limits: twice the wait of the arm before it. If a control does not switch, its seed says nothing about N3; if neither does, the same is tried once with 16,384 triples on seed 100. All arms of this page's amendment together stay below the
worth of 300,000 updates of 2,048 windows (211,000 are used).

## Limits

- The whole road was not run with any batch but the control's: that 8,192 windows with decay 0.04 end at right answers is not shown. It is the run to make next.
- Nor was a switch with nearly no noise and the decay on. The least noise that a switch was seen with is half the control's size.
- `cycle` is without chance but not without noise. No run had the gradient of the whole training half; `--passes 8 --windows 56454` gives it, at some 0.1 s an update.
- Heat was moved by windows and decay only, and the warmup was still on when 8,192 windows with decay 0.04 left. The derivation takes weights at rest.
- A run "by rote" or "standing" is so up to where it was stopped. One setting, 2 to 6 seeds an arm.
- The track took 2.12 million updates, 1,680 s in `train` and about 60 s in `path`: twice the card time of the 1,500,000 updates of 2,048 windows that it was given. The runs with 8,192 windows and those that stood to their limit cost more than planned.

## Commands

`command.txt` beside each log has the run's own. (The first `path` had no `DRAWS` yet.) With `A=target/release/capri-milli-mixed`, `R=runs/why/batch-noise`, `C=runs/why/cohort`:

```sh
$A why batch-noise train --seed 100 --windows 8192 --decay 0.04 --stop-at 40000 --until held:0.04 --out $R/standstill/8192-decay0.04/s100
$A why batch-noise train --seed 100 --draws cycle --stop-at 60000 --until held:0.04 --out $R/standstill/cycle/s100
$A why batch-noise train --seed 100 --from $C/s100:50000 --windows 512 --order 1 --stop-at 90000 --until pairs:0.5 --out $R/switch/512/s100
$A why batch-noise train --seed 100 --from $C/s100:50000 --faster 2 --windows 32768 --order 1 --every 50 --stop-at 58000 --until pairs:0.5 --out $R/switch/faster-32768/s100
$A why batch-noise compare held:0.04 $C $R/standstill/*          # and held:0.9 of table/, pairs:0.1 of switch/, against 2048-order1
$A why batch-noise path $R/path/path.jsonl 2048 1 fresh 1000 150 32 $C/s100:50000 $C/s100:10000
$A why batch-noise path $R/path/again.jsonl 2048 1 cycle 1000 300 32 $C/s100:50000 $C/s100:10000
cargo test --release batch_noise -- --include-ignored            # the ignored one needs the card
```

**Checks.** `train` with fresh draws of 2,048 windows gives the shared run's reports digit for digit over 1,500 updates. Four passes of 512 windows give the gradient of one pass of the same 2,048 to 3 · 10⁻⁷, and one pass the recipe's
update bit for bit. `path` tells swing, slope and draw apart on a made-up path whose shares are known, and the draws, the logs' reader and `epochs` have tests of their own.
