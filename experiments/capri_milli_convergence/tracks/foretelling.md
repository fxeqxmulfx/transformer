# Can the times be told from the weights before?

Track `foretelling` of [the study](../task.md). Program: `capri-milli-mixed why foretelling`,
`../../capri_milli_mixed/src/why/foretelling.rs`.

## Design, committed before any reading of the cohort's weights

What was seen before this was written: the logs of the ten recorded seeds 0 to 9, and the log of `s100`.

**The two times.** `E`, the exit: the first report, one every 250 updates, with 4% or more of the held-out triples right. `S`, the
switch: the first report with 50% or more of the hidden pairs right. (50% and not the 10% of the task, as the seeds without
a table stage pass 10% on their way out of the standstill.) A seed whose switch has not come by 160,000, where the cohort ends, is
given 160,000. All fits are of `ln E` and `ln S`.

**The seeds.** Fitting: `s100` to `s115`. Testing: `s116` to `s131`, whose files are opened after the fits and the mechanistic
rules are committed. The recorded ten have weights every 50,000 updates only: a second test for the switch, read at 50,000. A seed counts
at a reading time only if its event is still to come (*at risk*).

**The score.** `R² = 1 − Σ (ln T − foretold)² / Σ (ln T − mean of the fitting seeds at risk)²` over the testing seeds at risk, and
Spearman's rank correlation. No knowledge gives 0 or less. The interval is the middle 95% of 2,000 draws of the testing seeds with
replacement; the chance level is the 95th percentile of `R²` when the foretold values are dealt to the testing seeds at random.

**When it is read.** For `E` after 0, 1,000, 5,000, 10,000, 12,500, 15,000, 17,500 and 20,000 updates. For `S` after 0, 10,000, 20,000,
30,000, 40,000, 50,000 and 70,000, and *just out*: at the first saved update that is 2,500 or more after `E`.

**The features**, fixed here, 17 in two groups.

- *Log*, no weights needed, means over the last four reports: the loss on seen triples, on held-out ones and on hidden pairs, held-out less
  seen; and for `S` `ln E`, or `ln` of the reading time if the seed is not out.
- *Weights*: `ln` of the root mean square of the table, of Up, and of all matrices; the mean SSMax gain; the largest share of the power of the
  table's rows in one Dirichlet character, and in one additive wave; at `b` after the last write the share of the state's variance that is a
  function of `x = a / b`, and the largest share of that function in one character; of the scores at `c` `ln` of their root mean square, the
  shares that are a function of `(x, c)` and of `x + c`, and `ln (A² / T²)`, `A` the clock's shape and `T` the table of the pairs as in `spectral`.

**The fitted foretellers.** (1) The best single feature of each group, chosen by leaving one fitting seed out; (2) ridge
regression on the log group and (3) on all, features in units of their spread over the fitting seeds, the penalty out of 0.3, 1, 3, 10,
30 and 100 by leaving one out. Nothing else is tried without being named as an afterthought.

**The mechanistic foretellers** are worked out on the fitting seeds and committed before the testing seeds are opened. For `S`: the law of
the clock's share, `balance' = g · share`, with `g = 0.63` a thousand updates as read off seed 4 before this study, nothing fitted. For `E`: a
growing part of the weights, its rate read off a few hundred imitated updates.

**What is left to the batches.** Runs from one checkpoint with another `--order`. With `T` and `T'` the times of the run and its
repeat, the share of the variance that the checkpoint fixes is `1 − Σ (ln T − ln T')² / (2 n · variance of ln T)`: no reading of the
checkpoint can do better on average. A repeat from a checkpoint also loses AdamW's moments, so some repeats keep the order of the original:
if they come as far apart as those with another order, it is not the batches as such but any small push that counts.

**Predictions.**

1. `E` from the first weights: no reading above `R² = 0.1`, and the first weights with the half fix less than 40% of the variance.
2. `E` after 10,000 updates: the fitted readings reach `R² = 0.3` at most, and the checkpoint fixes about half.
3. A repeat from the last checkpoint before the exit, up to 2,500 updates before it, exits within 750 updates of the original in 3 of 4
   seeds. If the exit is a chance event without memory instead, the waits spread as widely as their mean, some 7,000 updates.
4. `S` just out: the log group alone reaches `R² = 0.4`, most of it by the loss on the hidden pairs and `E`; the weights add less than 0.1.
5. `S` after 50,000: the law of the share with nothing fitted has a median error of the wait below a factor of 2, and beats the fitted readings.
6. `S` from 50,000 with another order: the checkpoint fixes 90% or more.

## Amendment, committed before any testing seed is read

Written after `s100` to `s110` were read and ten of them repeated. The testing seeds have not been looked at.

- **The exit is two events.** In some seeds (`s100`, `s106`) the first character that `x` is learned in is the one of order 2, whether a number is a
  square. It halves the candidates: the loss falls to `ln (97 / 2) = 3.88` and the held-out accuracy to 3%, below the 4% that dates `E`.
  So a second time is told beside `E`: `C`, the *first character*, the first report with a held-out loss below 4.2 or with 4% right.
- **Repeats so far**, ten fitting seeds: from 10,000 updates the run and a repeat on other batches agree, 87% of the variance of `ln C` lies between
  the seeds; from 5,000 it is 25% with an interval that has 0 in it, from 0 it is −14%. So prediction 1 holds so far and prediction 2 is wrong about
  the checkpoint.
- **The mechanistic foreteller of `C` and `E`.** While the loss stands still one Dirichlet character grows in the rows of the table, by itself, and the exit
  comes when its share of the rows' power is about 0.08 above the share at random, 2/96. From a checkpoint the run is imitated for 1,000 updates on one
  other order of the batches, and the rows are read every 250. A character counts as growing when its share is 0.006 above random and
  rising; its excess is carried on at its exponential rate to 0.08. The time told is that of the first to get there. With none growing, the time
  told is 6,000 updates after the end of the imitation, the middle wait of the fitting seeds, and never later than that. All four numbers are from the fitting seeds.
- **A guess among the readings.** At 10,000 the loss on the seen triples has the correlation 0.78 with the mean `ln C` of the run and its repeats, over
  ten seeds, the largest of some 45 quantities tried. Of 45 by chance the largest would be about 0.7. The testing seeds decide.
- **The shared runs are late.** The testing seeds and `s112` to `s115` are therefore made here to their exit by the command of the cohort, in
  `runs/why/foretelling/seeds`; the trainer repeats a run bit for bit, so they are the cohort's own. The switch is told on the seeds of the cohort there are.

**Predictions for the 16 testing seeds**, of `C` after 10,000 updates: a repeat on other batches explains `R² ≥ 0.6`; the loss on the seen triples has a rank
correlation of 0.5 or more with `C`; the ridge on all features explains 0.3; the mechanistic foreteller explains 0.3 at 10,000 and more later. After 5,000: nothing above 0.1.

**The switch, second amendment**, committed before the weights of the recorded ten or of any testing seed are read. Eleven fitting seeds have run to 160,000; four
have switched by then, `s100`, `s106`, `s107` and `s108`, and seven have not. (Nine of the recorded ten had. Those were trained by an earlier build.)

- At 50,000 the largest share of the rows' power in one Dirichlet character is 0.06 to 0.14 in the four and 0.19 to 0.42 in the seven. So **the rule of the
  crowded rows**: a run with 0.17 or more there at 50,000 does not switch by 160,000, and one with less does.
- In the four an additive wave grows in the rows before the switch, as a character did before the exit; in the seven it stands still. So **the mechanistic foreteller
  of `S`** is that of `C` with waves in the place of characters: from the readings at the update and 10,000 and 20,000 before it, the largest excess of a wave
  over its share at random, 2/97, counts from 0.006 on and is carried on at its exponential rate to 0.075; no later than 160,000, and 160,000 if none grows.
- Beside it stands the law of the share with `g = 0.63` from the design. As most times are cut off at 160,000, the score is the share of the pairs of
  seeds with different times that a foreteller puts in the right order, 0.5 for one that knows nothing, with `R²` beside it.
- The tests: the cohort's seeds from `s111` on, as many as have come, and the recorded ten at 50,000 for the first rule.

**Predictions.** The rule of the crowded rows is right on 80% of the new cohort seeds and on 7 of the recorded ten. The carried wave orders 80% of the pairs right at 70,000,
more than the law of the share.

**Third amendment**, committed before the logs, the weights or the repeats of `s116` to `s131` are read.

- The shared runs got a turn on the card of their own, so the testing seeds are the cohort's own files after all.
- The guess about the loss on the seen triples is in doubt already: over ten runs of track `roads` (seeds 0 to 9 of the same recipe, logs alone) the rank correlation of that
  loss at 10,000 with `C` is about 0.
- **A second mechanistic foreteller of `C` and `E`.** Which character wins hangs on the batches: in the repeats from 10,000 the winner was another one in most seeds, and the time was
  much the same. So it is not the one leading character that carries the time but how fast all of them part. From the first 1,000 (and, beside it, 2,500) imitated
  updates: the slope of `ln` of the standard deviation of the rows' shares in the 47 characters that are not their own mirror. The time is told by a line in that slope,
  fitted to the 30 repeats of the ten fitting seeds. There it has `R²` 0.35 for `C` and 0.46 for `E` (1,000), 0.23 and 0.51 (2,500), on the seeds that it was fitted to.
- For the switch the largest character of the rows is told as a reading by itself, at 30,000, 50,000 and just out, beside the rule of 0.17.

**Predictions.** On the testing seeds the parting of the characters explains 0.3 of `ln C` after 1,000 updates and the growth of one character 0.2; no fitted reading of the weights at
10,000 explains more than 0.3, although a repeat does 0.6. For the switch at 50,000 the law of the share orders 80% of the pairs, the largest character 80%.

**Fourth amendment: a second look for what the weights hold at 10,000**, committed before the weights of the testing seeds are read. (The exits of `s116` to `s124` and of their
repeats have been seen by now; the repeats agree with the runs as in the fitting seeds.)

A repeat tells `C` well and none of the 17 readings does. So `why foretelling flows` read some 90 more quantities at 5,000 to 12,500 updates on the 16 fitting seeds: what the
states at `b` and `c` know of each operand and of their pairs, every gain and every offset. One stands out at all four times, the **mean SSMax gain of block 0**, which sets
how sharply its attention tells apart what it looks at: the correlation of its logarithm with `ln C` is −0.65, −0.61, −0.68 and −0.65, the slope at 10,000 is −1.55. It
grows from 2.4 at 5,000 to 4.0 at 12,500 in the mean. The largest of 90 correlations over 16 seeds is about 0.6 by chance, so this needs its test:

- *Reading*: over the testing seeds the correlation at 10,000 is −0.4 or stronger, and the line `ln C = 2.86 − 1.55 (ln gain − ln 3.52)` of the fitting seeds explains 0.25 or more.
- *Cause*: the gains of block 0 times 1.4, or divided by it, in the models of `s100` to `s109` at 10,000, then trained as the repeats of order 1, which are the control. If the
  gain carries the time, the slope says that `C` comes at 0.6 of its time (so within 2,000 updates or so of the change) or at 1.7 times. **I predict** the same signs and less than
  half of the size, a median of 0.85 and 1.2, as a gain that was changed by hand will go back. If both medians are within 0.95 and 1.05 the gain only goes along with the cause.
