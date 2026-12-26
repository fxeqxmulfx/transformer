# Batch noise: does the convergence need it?

Track `batch-noise` of [`task.md`](../task.md). Program: `capri-milli-mixed why batch-noise`
(`../../capri_milli_mixed/src/why/batch_noise.rs`). This page was started before any run of the track.

## Design

An update steps along the mean gradient of 2,048 triples drawn at random out of 451,632. How far that is from the gradient of
the whole loss is the *noise*. Four things are changed, each by itself:

| Name | What is changed | Noise of one step, by the rule for one model | Sum of the noise over 221 updates |
| --- | --- | ---: | --- |
| `2048` | nothing: the control | 1 | a random walk's |
| `128`, `512` | fewer windows an update | 4, 2 | a random walk's |
| `8192`, `32768` | more windows an update | 1/2, 1/4 | a random walk's |
| `cycle` | 2,048 windows, but the same 221 batches, which cover the training half once, in the same order for ever | 1 | 0, but for the 976 triples in two batches |

`cycle` parts two things that a smaller noise confuses. It leaves the noise of a step and so AdamW's denominator as they are, and
takes away the noise's random walk over more than a pass. Of what lasts longer than 221 updates nothing is random: the
whole run is a fixed map.

The number of updates, the warmup of 4,410, the peak rate 0.01 and the decay 0.01 are the same in all.

The three stages are asked apart, so that a longer standstill is not taken for a slower switch:

| Stage | Starts from | Ends at the first report with | Given up after |
| --- | --- | --- | ---: |
| standstill | update 0 | 4% of the other held-out triples | 60,000 updates, 100,000 with 128 windows, 40,000 with 8,192 |
| table | the control's last saved model that is 8,000 updates or more before its 90% | 90% of the other held-out triples | 40,000 |
| switch | the control's last model saved at a multiple of 10,000 that is 10,000 updates or more before its 10% of the hidden pairs | 10%, 50% of the hidden pairs | 40,000 |

**Seeds.** Standstill: 100 to 105 with 128, 512 and `cycle`, 100 to 103 with 8,192. The control is the shared run of the same seed, which
has the same first weights, halves and hidden pairs and other batches; the spread of all the shared runs is beside it. Table and
switch: the first three of the shared runs that have both stages, that is 90% of the other held-out triples 10,000 updates or
more before 10% of the hidden pairs, and the latter before 160,000. The rule was made when seeds 100 to 102 were known; it gave 100, 106 and 107,
which start at 35,000, 60,000 and 40,000 for the table and at 50,000, 70,000 and 120,000 for the switch. The table's start was put
as late as this after the shared runs showed that the road from 4% to 90% is a row of standstills, up to 77,000 updates
long: from its beginning it would cost more than the track has. The control starts from the same model with its moments
at 0 like the others, twice, with the batches of order 1 and of order 2, so that the two say how much the draw alone moves a time.
The others take order 1.

**With nearly no noise.** An update of 32,768 windows takes 14 times as long as one of 2,048 (7.7 ms against 0.54), one of 8,192 three times. The switch goes by the square of the steps
against the weights (`capri_milli_mixed/README.md`), so with twice the steps and no decay (`--faster 2`) it takes a quarter of the
updates. It is asked there with 2,048 and with 32,768 windows.

**The swing.** `path` trains on from a model of the table stage and one of the standstill, with 512, 2,048, 8,192 and 32,768 windows, 1,000 updates to
settle and 150 to read, and has at each of these the gradient of the loss over one fixed set of 65,536 triples beside the batch's own.
It says how much of a weight's mean square gradient, AdamW's denominator, is the draw, how much is a gradient that turns round
within some updates, the swing across a steep direction, and how much stays.

**What each answer would look like.** If training needs the noise, the runs with 8,192 and 32,768 windows wait longer, by the noise's
square: 4 times with 8,192 windows, 16 times with 32,768. If it needs the random walk, `cycle` waits longer, or for ever. If it needs only steps of a
given size, whatever fills them, all are alike: with decay the steps' size against the weights is `√(2 · rate · decay)` at rest for any
noise, as the weights shrink or grow until it is (`capri_milli_mixed/README.md`, *How long the switch takes without the
decay*). If the noise is in the way, because AdamW divides the gradient by it, more windows make it faster, at most by
the root of their number.

## Predictions, before any run

Ratios are of the updates that the stage takes to those of the control of the same seed; the median over the seeds, and in
brackets the range in which I call the prediction right.

| | Asked | Expected | If noise is needed |
| --- | --- | --- | --- |
| S1 | standstill, 8,192 windows | 0.7 (0.5 to 0.9): the first slope is small under the noise, and AdamW divides by the noise | above 1.3 |
| S2 | standstill, 512 windows; 128 | 1.5 (1.2 to 2.2); 2.5 (1.7 to 4) | below 0.8 |
| S3 | standstill, `cycle` | 1.0 (0.8 to 1.25) | above 1.5 |
| T1 | table, 8,192 windows | 0.8 (0.6 to 1.0) | above 1.3 |
| T2 | table, 512; 128 | 1.3 (1.0 to 1.8); with 128 no run gets to 90% | below 0.8 |
| T3 | table, `cycle` | 1.0 (0.8 to 1.25) | above 1.5 |
| W1 | switch to 10%, 8,192 windows | 1.15 (0.95 to 1.4) | 4 |
| W2 | switch, 512; 128 | 0.77 (0.6 to 0.95); 0.4 (0.25 to 0.6), as `s4`'s were | 0.25; 0.06 |
| W3 | switch, `cycle` | 1.0 (0.8 to 1.25) | above 1.5 |
| W4 | switch, 32,768 against 2,048 windows, both with twice the steps | 1.2 (0.9 to 1.6) | 16, so not within the limit |
| O1 | share of the draw in the mean square gradient, table stage: 512, 2,048, 8,192, 32,768 windows | 0.96, 0.88, 0.67, 0.35, each to 0.1 | |
| O2 | the rest there is swing: what stays is below 0.05 with every batch, and with 32,768 windows the product of the gradients of two updates 1 to 5 apart is below 0 for some distance | | |
| O3 | the size of a step against the weights at rest differs by less than 1.3 times between 512 and 32,768 windows | | |

So I expect that the answer is no at every stage: the standstill is longer for the noise, the switch a little shorter for it.

## Second design, after the standstill with 512 windows

Written when two results were in: none of the six seeds with 512 windows leaves the standstill within 60,000 updates (S2 fails: I had 1.5 times
the wait), and the readings of `path`. Also known by then, from other tracks: `standstill` finds that a random walk added to the
weights, as much again as independent steps make, keeps six seeds of six in the standstill; `warmup` lists the recorded runs by rate and decay.

**The guess.** A small feature of size `s` that would help has a gradient `h s`. AdamW divides it by the root mean square `N` of the
weight's gradient, nearly all noise here, so the feature grows by `ρ h / N` of itself an update, where `ρ = √(2 · rate · decay)` is the size of a step against the
weights at rest. The steps are random too and turn the weights, which wears the feature down by `k ρ²` of itself. What is left is

`ρ (h / N − k ρ)`, above 0 only if `N ρ < h / k`.

With `N` as `1 / √windows` the sign hangs on one number, the *heat* `rate · decay / windows`, and at one heat the speed goes as `rate · decay`. In
units of the recipe's heat: 512 windows are at 4 and stand. In the recorded runs of `warmup` rate 0.003 with decay 0.1, at 3, leaves 10 times of 10 and
late, and rate 0.01 with decay 0.1, at 10, stands. So the edge would be between 3 and 4.

| | Asked, the standstill again | Expected | If the guess is wrong |
| --- | --- | --- | --- |
| H1 | 1,024 windows, seeds 100 to 105, up to 60,000: heat 2 | at least 4 of 6 leave, with a wait of 1.3 times the control's or more | none leaves, or as the control |
| H2 | 2,048 windows, decay 0.04, seeds 100 to 103, up to 40,000: heat 4 | at most 1 of 4 leaves | |
| H3 | 8,192 windows, decay 0.04, the same: heat 1 at 4 times the speed | at least 3 of 4 leave, before the control in the median | they stand as with 2,048: the decay alone does it |
| H4 | 512 windows, decay 0.0025, seeds 102 to 104 (the control's quickest, as this one is slow), up to 120,000: heat 1 at a quarter of the speed | at least 2 of 3 leave, at 2 times the control's wait or later | they stand as with decay 0.01: the noise alone does it |
| H5 | 512 windows in a `cycle` of 883 batches, seeds 100 to 105, up to 60,000: `N` stays, the random walk ends after a pass | at least 4 of 6 leave, if the walk is what wears | at most 1 of 6: the noise acts by the denominator alone |

By the same guess `cycle` with 2,048 windows should leave sooner than the control, against S3, which stays as it was written.
Of 128 windows two seeds only are run, up to 60,000, as 512 already stand.

**Cut for the budget**, written when the second design's runs and the switch with 8,192 windows were in and nothing else: `cycle` is run on seeds 102 to
104 alone in the standstill, and not in the table stage; 128 windows are not run in the later stages; the runs of the table stage are given up after 25,000 updates,
32,768 windows after 8,000 and on seeds 100 and 106 alone. In place of the control's second order stands the shared run itself from the same model, which
has the batches of its seed and its moments.

**One control more**, written when all but it was in: `cycle` with 2,048 windows does not leave the standstill on seeds 102 to 104 in 60,000 updates, where the shared
runs leave by 16,750. Is it that the noise sums to 0 over a pass, or that the same batch comes again at the same place? `epochs` shuffles the list
anew before each pass, so that its noise sums to 0 too and nothing comes again. Seeds 102 to 104, up to 25,000. Expected: all three leave by then, as the shared runs do. If
none does, it is the sum. The track has spent more of the card than it was given by now (1,590 s, where 1,500,000 updates of 2,048 windows are 890 s), so this is its last run.
