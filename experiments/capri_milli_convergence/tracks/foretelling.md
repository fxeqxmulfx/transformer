# Can the times be told from the weights before?

Track `foretelling` of [the study](../task.md), corrected after its review. Program: `capri-milli-mixed why foretelling`,
`../../capri_milli_mixed/src/why/foretelling.rs` and `src/why/foretelling/`. The unit is the seed. Times are in thousands of updates unless a row says otherwise.

## Answer

**The exit.** Between 5,000 and 10,000 updates its time becomes fixed: a run and its repeat on other batches share 0.11 [−0.28, 0.44] of the variance of `ln E` from
5,000 and 0.89 [0.78, 0.96] from 10,000 (26 seeds each). No reading of the log or the weights that we tried tells the exit at 10,000.

**The first character of `x`**, which begins the way out, can be read off the table's rows from 12,500 on, 1,000 to 14,000 updates ahead: the larger the leading character is there,
the sooner it comes. Rank correlation 0.92 on 14 unused seeds, 0.83 and 0.90 on 24 repeats that the rule had not been tried on. At 10,000, where the time is fixed already, the weights tell little of it.

**The size of that character in the rows is mostly a sign of the time, and hardly its cause.** Given 2.25 times the power by hand, against 2.25 times less, it moves the event by 396 [125, 688] updates, 0.13 of what its growth
rate asks for, and two thirds of the change are gone after 250 updates. Taken out of the rows at 10,000, the later winner mostly loses its place (it leads in 3 of 12 seeds, against 9 of 12 when
another character is taken out), and no shift of the time is resolved: 438 [−646, 1,625] updates. So the rows seem to hold *which* character comes first (7 seeds against 1, `p = 0.07`). What holds *when* is still not found.

**The switch** can be told at 50,000 in this sense: the balance of clock and table puts 0.83 of the pairs of seeds in order (29 seeds, chance 0.63) and separates soon from not by
160,000. Among the seeds that switch, the time is told no better than by their mean.

## What the review changed

Each objection was checked with our own program first.

- **Accepted, claims narrowed.** 5,000 rests on 26 seeds now, and 7,500 (0.61, where names dealt at random reach 0.52) decides nothing. What is left open does not go to the batches alone: lost moments and a shake
  of the weights by 10⁻⁴ do much the same. "Only training on tells" is withdrawn, for the first character can be read at 12,500. The parting of `C` and `E` under character 48
  is mostly arithmetic. "The time is fixed more firmly than the character" did not follow from the counts; what now speaks for it is the test by hand. The law of the share is a reading, and its 0.67 came from the better half of the seeds.
- **Accepted, faults mended.** `s129` switches at 160,000 itself: 20 of 32 seeds switched, not 19. *Decided* has a chance level, the runs on their own batches are kept apart from the others, and the ridge has 16 readings for `C` and `E`, 17 for `S`.
- **Not accepted, 1:** that 2,000 to 2,500 imitated updates put the seeds in the order of their *exit* (ranks 0.56 and 0.69 on `s116` to `s131`). On `s100` to `s109`, with three repeats each, they are 0.27 and 0.22 (chance 0.59). For
  the first character it does hold on both: 0.81 and 0.83 there, 0.85 and 0.84 here.
- **Not accepted, 2:** that the fault at 12,500 was the share at random. The old reading `rowsCharacter` by itself has ranks 0.92 and explains 0.41 there, 0.51 with the share taken off. The fault was ours: the choice by leaving a fitting seed out took the mean gain instead.
- **Not accepted, 3:** that the growing character *carries* the time from 12,500 on. The test that the review proposed says that it does not (below).
- **Weaker than the review says:** its positive control gives the ridge 0.64 in the middle on a time that the readings tell to nine tenths. Ours gives 0.43, and one draw in ten falls as low as the −0.47 of the exit. Sixteen seeds cannot rule out a linear reading.

## Design

**Three times.** `E`, the exit: the first report, one every 250 updates, with 4% or more of the held-out triples right. `C`, the first character: the first with a held-out loss below 4.2, or the exit if that
is sooner. `S`, the switch: the first report with 50% of the hidden pairs right. A seed that has not switched by 160,000, the end of the cohort, is given 160,000. `C` was added after ten fitting seeds.

`C` and `E` part by 1,000 to 26,500 updates in 13 of 32 seeds, and in all 13 the leading character is number 48, whether `x` is a square. Only that one can hold a run under 4% for long: who knows a character of order `n` and
nothing else is right on `1/97 + (96/97) · n/96` of the triples, 3.1% for order 2, 4.1% for order 3 and 5.2% for order 4. What is found is that 48 leads first in 14 of 32 seeds, and how long those then wait for a second character.

**Seeds.** Fitting `s100` to `s115`, testing `s116` to `s131`; rules and fits were committed before the testing seeds' weights were read. The recorded ten, of an earlier build with weights every 50,000, are a second test of the
switch. A seed counts at a reading time if its event is still to come.

**Score.** `R²` of `ln T` against the mean of the fitting seeds at risk; in square brackets the middle 95% of 2,000 draws of the seeds asked; *chance*, in round ones, is the 95th percentile with what is told dealt to the seeds at random. Beside it ranks, or for `S`,
cut off at 160,000 in many seeds, the share of pairs of seeds in the right order.

**Readings**, fixed before any was made. *Log*: the losses on seen, held-out and hidden data, held-out less seen, and `ln E` for the switch. *Weights*: the sizes of the table, of Up and of all; the mean SSMax gain; the largest share of the rows'
power in one Dirichlet character and in one additive wave; at `b` the share of the state that is a function of `x` and that function's largest character; of the scores their size, the shares that are functions of `(x, c)` and of `x + c`, and
`ln (clock / table)`, the *balance*. Fitted: the best single reading, and ridge on the log and on all, chosen by leaving a fitting seed out. Added by the review: the *excess* of the leading character of the rows, its share less that at random, 1/96 for 48 and 2/96 for the others.

**Carried on.** For `C` and `E`: some updates imitated on other batches; the character that grows in the rows is carried on at its rate to an excess of 0.08, and with none growing the time told is 6,000 later (`growth.rs`). For `S`: the law `balance' = 0.63 · share` per thousand
updates, the number from seed 4 before this study, and an additive wave carried on in the same way (`switch.rs`). The law is a reading: `capri_milli_mixed/README.md` (*What makes the clock grow by its share*) set the share by hand from 5.2% to 13.8%,
and the switches foretold from 111,300 to 132,000 came between 121,750 and 124,000. The share goes along with something slower.

**Left open by a checkpoint.** Runs from one checkpoint with another `--order`; *decided* is the share of the variance of `ln T` between the seeds and not between the run and its repeat (one-way analysis of variance). A repeat starts with AdamW's moments at 0; repeats on
the run's own batches show what that costs.

**By hand.** The part of the table's rows, as the network reads them, in one character is multiplied, each row keeping its size, and the run goes on with its own batches until `C` (`push.rs`).

## What a checkpoint has decided

| From | Batches | Seeds | `C` | `E` | names dealt at random, `E` | one run off by, `E` |
| --- | --- | --- | --- | --- | ---: | ---: |
| 0 | other | 10 | −0.14 [−0.61, 0.39] | 0.14 [−0.57, 0.67] | 0.60 | 24% |
| 5,000 | other | 26 | 0.34 [0.00, 0.64] | 0.11 [−0.28, 0.44] | 0.33 | 23% |
| 5,000 | its own, moments lost | 10 | 0.62 [−0.08, 0.87] | 0.66 [0.10, 0.85] | 0.51 | 16% |
| 7,500 | other | 10 | 0.58 [0.12, 0.74] | 0.61 [0.04, 0.85] | 0.52 | 22% |
| 10,000 | other | 26 | 0.88 [0.72, 0.95] | 0.89 [0.78, 0.96] | 0.34 | 8% |
| 10,000 | its own, moments lost | 10 | 0.98 [0.83, 0.99] | 0.93 [0.70, 0.99] | 0.58 | 7% |

- From 5,000 to 10,000 the share goes up by 0.79 [0.44, 1.17] for `E` and by 0.54 [0.22, 0.86] for `C`, on the same 26 seeds. On the 16 testing seeds alone, which the review ran from 5,000: 0.07 and 0.91.
- **What the rest goes to.** From 5,000 the own batches decide more than others by 0.49 [0.09, 0.81] for `E`, so the batches count there; but the lost moments alone put a run off by 16%. From 10,000 the difference is 0.04 [−0.07, 0.27] for `E`, not resolved, and 0.11
  [0.01, 0.35] for `C`. And from update 0 the same batches with the first weights shaken by 10⁻⁴ (track `roads`) give exits of 18.75, 25 and 14.75 for `s115`, whose own is 29, and 11.25, 17.25 and 24.75 for `s122`, whose own is 26.5: as wide as other batches make it. Any small push will do.
- **Which character.** From 10,000 the run and its repeat have the same leading character in 11 of 16 testing seeds and 7 of 10 fitting ones, where runs of different seeds agree in 0.15 and 0.22 of the pairs; beyond chance that is 0.63 [0.34, 0.85] and
  0.61 [0.23, 0.87]. From 0 it is 0.07 [−0.40, 0.53]. Set beside the 0.89 of the time these counts settle nothing.
- **From the last checkpoint before the exit**, 250 to 2,500 updates ahead, one repeat of each testing seed: 10 come at the same report as their run, 5 one report (250 updates) away and one three. In 6 of the 16 the first character was behind them.

The switch, one repeat on other batches, run / repeat:

- From 50,000, 10 seeds picked for having switched: `s100` 63.75 / 63.75, `s106` 91.75 / 101.5, `s107` 137.75 / 125.5, `s108` 76.25 / 80.5, `s118` 57.75 / 57.25, `s119` 69.75 / 69.75, `s126` 71.5 / 71.75, `s127` 89.25 / 98.25, `s130` 57.5 / 57.5,
  `s131` 78.5 / 78.5. Decided 0.98 [0.93, 0.99] (dealt 0.60), one run off by 4% of the time and 8% of the wait. Seven more that switched, and all that did not, were not repeated.
- From 30,000, 4 such seeds: `s100` 63.75 / 62.5, `s108` 76.25 / 79.25, `s111` 69 / 68, `s106` 91.75 / not by 140. Decided 0.63, no more than names dealt at random reach (0.61).

## The first character and the exit told

At 10,000, on `s116` to `s131`:

| Foreteller | `C` | `E` |
| --- | --- | --- |
| the run repeated on other batches, which costs the whole wait | **0.79** [0.22, 0.93] (−0.05) | **0.80** [0.68, 0.92] (−0.23) |
| ridge on 16 readings | 0.28 [−0.18, 0.59] (0.17) | −0.47 [−1.18, 0.05] (0.21) |
| the same, halves of the seeds exchanged; in the middle of 300 random halves | 0.19; 0.17 | −0.02; −0.12 |
| ridge on the log alone | 0.30 [−0.27, 0.67] (0.18) | 0.03 [−0.02, 0.08] (0.05) |
| excess of the leading character | 0.19 [−0.65, 0.57] (0.12) | 0.00 [−0.03, 0.03] (0.02) |
| 1,000 updates imitated, the character carried on | 0.14 [−1.06, 0.50] (0.02) | −1.01 [−3.56, 0.42] (−0.38) |

**The leading character read, `C`.** A line from `ln` of its excess, fitted on `s100` to `s115`:

| Read at | `s116` to `s131`, runs | repeats from 5,000 of `s100` to `s109` | repeats from 5,000 of `s116` to `s131` | repeats from 0 |
| --- | --- | --- | --- | --- |
| 10,000 | 0.19 (0.12), ranks 0.30, 16 | 0.13 (0.13), ranks 0.44, 10 | 0.09 (0.16), ranks 0.13, 16 | 0.04 (0.09), ranks 0.44, 10 |
| 12,500 | 0.51 [−0.02, 0.73] (0.16), ranks **0.92**, 14 | 0.49 [0.29, 0.80] (0.32), ranks **0.83**, 10 | 0.67 [0.54, 0.86] (0.13), ranks **0.90**, 14 | 0.30 (0.30), ranks 0.62, 8 |
| 15,000 | 0.73 [0.55, 0.92] (0.39), ranks 0.86, 10 | – | 0.61 (0.40), ranks 0.88, 8 | 0.72 (0.55), ranks 1.00, 5 |

The first column was seen before the rule was named, the others were foretold. The exit it tells less well, ranks 0.37 at 12,500 and 0.75 at 15,000: where 48 leads, `E` waits for a second character.

**Imitated from 10,000, `C`.** The growth rule after 1,000, 1,500, 2,000, 2,500 and 3,000 updates has ranks 0.54, 0.71, 0.85, 0.84 and 0.46 on the testing seeds and 0.83, 0.80, 0.81, 0.83 and 0.78 on ten fitting seeds with three repeats each (chance 0.45 and 0.58). `R²` never passes
0.23 on the testing seeds: the order is told and the scale is not. The lengths were compared after the results. For `E` see above, objection 1.

**What failed on unused seeds.** How fast all the characters part: −0.40 for `C`, −1.12 for `E`. The mean SSMax gain of block 0, the best of some 90 further quantities on the fitting seeds: correlation −0.70 there, −0.12 on the testing seeds. The loss on seen triples at 10,000, the best of 45:
ranks 0.57 and 0.66 on the two halves, −0.09 on seeds 0 to 9 of the same recipe.

## The leading character changed by hand

**At 12,500**, 12 seeds with a leading excess of 0.006 or more and a `C` of 14,500 to 18,500. `C` with that character's amplitude 1.5 times, 1/1.5 times, and with noise as large as the first change:

| Seed, character | run | larger | smaller | noise | | Seed, character | run | larger | smaller | noise |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `s102`, 28 | 16.5 | 15.25 | 17 | 16.25 | | `s120`, 38 | 15 | 15.25 | 15 | 15 |
| `s105`, 3 | 17.75 | 17.25 | 17.75 | 18 | | `s124`, 7 | 15.25 | 15 | 15.5 | 15.25 |
| `s106`, 48 | 16.25 | 14.5 | 15 | 14.5 | | `s128`, 39 | 15.75 | 15.25 | 15 | 15.25 |
| `s109`, 35 | 15.25 | 14.75 | 15.5 | 15 | | `s129`, 14 | 16.5 | 15.75 | 15.75 | 17.25 |
| `s116`, 48 | 15 | 14.25 | 14.75 | 15.25 | | `s130`, 12 | 14.75 | 14 | 14.25 | 14.5 |
| `s117`, 11 | 15.75 | 15.5 | 15.5 | 15.75 | | `s131`, 20 | 16 | 16.25 | 16.75 | 17 |

Smaller less larger is 396 [125, 688] updates, noise less larger 500 [229, 771], smaller less noise −104 [−438, 188]. If all that grows were in the rows, smaller would come `4 ln 1.5 / λ` later than larger, with `λ` the growth rate of the excess in the arm with noise, 0.42 to 0.83 a thousand: 2,988 [2,670, 3,278]
in the ten seeds where it grows. Found there: 375, or 0.13 of it. (In `s106` and `s116` character 48 has stopped growing, a cut at 0.2 a thousand made after the runs.) The share goes back by itself: larger over smaller is `e^1.54` when changed, `e^0.57` after 250 updates, `e^0.36` after 1,000 and `e^0.28` after 2,000.
What is left after 1,000 would still ask for 1,213 [881, 1,514], three times what is found. So the character's size in the rows is quick and follows something slower, as the clock's share does later.

**At 10,000**, 12 seeds with a `C` of 14,500 to 17,000. The *winner* is the leading character of the run at its first saved update from `C` on, so chosen by hindsight; the control takes out the character whose share is nearest to the winner's.

| Seed, winner | run | without it, who leads | without another, who leads | | Seed, winner | run | without it, who leads | without another, who leads |
| --- | ---: | --- | --- | --- | --- | ---: | --- | --- |
| `s102`, 28 | 16.5 | 16.5, 40 | 15.25, 28 | | `s124`, 7 | 15.25 | 15, 45 | 15, 45 |
| `s109`, 35 | 15.25 | 14.25, 48 | 14, 35 | | `s125`, 48 | 16 | 18.25, 48 | 20.75, 5 |
| `s116`, 48 | 15 | 14.75, 48 | 13.25, 48 | | `s128`, 2 | 15.75 | 14.75, 39 | 14.5, 39 |
| `s117`, 11 | 15.75 | 14.75, 48 | 14.75, 11 | | `s129`, 14 | 16.5 | 15.75, 48 | 18.5, 14 |
| `s120`, 38 | 15 | 14.75, 34 | 15, 38 | | `s130`, 12 | 14.75 | 14.75, 23 | 15, 12 |
| `s123`, 48 | 16.5 | 21, 48 | 16, 48 | | `s131`, 20 | 16 | 20.25, 45 | 17.5, 20 |

- **Who.** The winner leads in 3 of 12 seeds without its part and in 9 of 12 without another's. In 7 seeds only the first loses it, in one (`s125`) only the second: two-sided `p = 0.07` by the signs. All three that keep it are led by 48. Its share at 10,000 is 0.022 to 0.028 for the others, where chance gives 0.021, yet
  it stands at place 42 of 48 in the mean over the 12 (a reading, chosen by hindsight; 24.5 is chance).
- **When.** `C` comes 438 [−646, 1,625] updates later without the winner than without another, later in 6 seeds and sooner in 4. In the 8 seeds where the two arms are led by different characters: −188 [−1,406, 1,031]. Another character takes the place at about the same time. A shift below some 1,600 updates is not excluded.

## The switch told

At 50,000. In order are the pairs of seeds; the last column is over the seeds that switched alone, against their own mean.

| Foreteller, seeds at risk | `R²` | pairs in order (chance) | those that switched |
| --- | --- | --- | --- |
| law of the share, `s116` to `s131`, 14 | 0.67 [0.25, 0.92] (0.08) | 0.85 (0.69) | 0.16 [−1.97, 0.83], 10 seeds |
| law of the share, `s100` to `s115`, 15 | 0.49 [−0.13, 0.85] (0.05) | 0.79 (0.69) | −0.44 [−6.33, 0.85], 7 |
| **law of the share, both, 29** | **0.59** [0.24, 0.83] (−0.19) | **0.83** (0.63) | −0.02 [−1.80, 0.66], 17 |
| largest character of the rows, both, 29 | – | 0.81 (0.62) | – |
| wave carried on, both, 29 | 0.37 [−0.12, 0.72] (−0.31) | 0.79 (0.62) | −0.87 [−3.74, 0.31], 17 |
| ridge on 17 readings, `s116` to `s131` | 0.60 [0.40, 0.76] (0.09) | – | −0.37 (review) |
| the same, halves exchanged; random halves | 0.54; 0.43 in the middle | – | – |
| the same without the balance | 0.51 [0.29, 0.70] (0.10) | – | – |
| law of the share, recorded ten, 5 | 0.79 (0.65) | 0.90 (0.80) | all 5 switched |

- At one update the law is a rising function of the balance, so its order tests the balance and nothing of the law. Its pace is not tested either: 0.45, 0.63, 0.8 and 1.04 a thousand give 0.47, 0.59, 0.64 and 0.59.
- That fit and law read one and the same thing is withdrawn. Without the balance the ridge still explains 0.51, and the largest character of the rows orders the seeds as well as the balance does while the two hardly go together (ranks −0.30 over 29 seeds).
- At 30,000 the law explains −0.11 (30 seeds, chance −0.41) and orders 0.61 of the pairs (0.61), at 40,000 0.28 (−0.19) and 0.73 (0.62), at 70,000 0.58 (−0.13) and 0.76 (0.66). The ridge at 30,000 has 0.11 (0.10), at 40,000 0.55 (0.27) and 0.40 exchanged.
- The log tells nothing dependable. "The later out, the sooner the switch" ordered 0.80 of the pairs of the fitting seeds, 0.79 of the recorded ten and 0.44 of the testing seeds.
- The rule of the crowded rows, no switch if one character holds 0.17 of the rows' power at 50,000, was right on the 11 seeds that it was made from, then on 12 of 18 new ones, where "it switches" is right on 13, and on 3 of 5 of the recorded ten, where that is right on all 5.

## Predictions, all committed before their tests

| Prediction | Outcome |
| --- | --- |
| No reading of the first weights tells `E` above 0.1; they fix less than 40% | **held**: −0.03 at most (`C` 0.02); 0.14 [−0.57, 0.67] |
| `E` at 10,000: fitted readings at most 0.3 | **held**: 0.03 at most |
| `E` at 10,000: the checkpoint fixes about half | **failed**: 0.89 |
| A repeat from the last checkpoint before the exit comes within 750 updates in 3 of 4 seeds | **held**: 16 of 16 |
| `S` just out: the log alone reaches 0.4 | **failed**: −0.37 |
| `S` at 50,000: the law is off by less than a factor of 2 and beats the fitted readings | first half **held**, 1.79 (1.50 over all 17); second **undecided**, 0.67 against 0.60 |
| `S` from 50,000: the checkpoint fixes 90% or more | **held**: 0.98, among seeds picked for having switched |
| `C` at 10,000: a repeat explains 0.6 or more | **held**: 0.79 |
| `C` at 10,000: the loss on seen triples has a rank correlation of 0.5 | **held** on the testing seeds, 0.66; not on ten others, −0.09 |
| `C` at 10,000: the ridge on all explains 0.3 | **failed**, just: 0.28 |
| `C`: the growing character explains 0.3 at 10,000 (later amended to 0.2) and more later | first half **failed**, 0.14; later 0.41 and 0.85 |
| `C` at 5,000: nothing above 0.1 | **held**: 0.04 at most |
| `C`: the parting of the characters explains 0.3 | **failed**: −0.40 |
| Crowded rows right on 80% of the new cohort seeds and 7 of the recorded ten | **failed**: 12 of 18, and 3 of the 5 still at risk |
| `S` at 70,000: the carried wave orders 80% of the pairs, more than the law | **failed**: 0.74, the law 0.79 |
| `S` at 50,000: the law and the largest character each order 80% | the law **held**, 0.85; the character **failed**, 0.75 |
| `C` at 10,000: the gain of block 0, correlation −0.4 and 0.25 explained | **failed**: −0.12 and −0.70 |
| The gains of block 0 times 1.4 or 0.71 at 10,000 move `C` | **not run**, withdrawn when the reading had failed; the option is gone from the code |
| *After the review.* The excess at 12,500 on repeats from 5,000: `R²` 0.3 and ranks 0.6 or more in both sets; at 10,000 ranks below 0.45 | **held**: 0.49 and 0.67, ranks 0.83 and 0.90; 0.44 and 0.13 |
| The leading character at 12,500: smaller comes 1,000 or more after larger, interval above 0 | **failed**: 396, though the interval is above 0 |
| ... and by at least half of what the growth rate says | **failed**: 0.13 |
| ... and noise lies between the two, within 400 of the run | first half **failed**, it is the latest of the three; second **held**, −62 [−458, 292] |
| Without the winner at 10,000 `C` comes 1,000 or more later than without another, interval above 0 | **failed**: 438 [−646, 1,625] |
| ... another character leads then in 4 of 10 or more | **held**: 7 of those 10, 9 of 12 |
| ... without another the winner leads in 7 of 10 or more | **held**: 7 of those 10, 9 of 12 |

## Limits

- The intervals are wide. For `C` at 10,000 those of the repeat and of the ridge overlap. In 1 of 10 draws the ridge would miss even a time that its readings tell to nine tenths.
- "Decided" says that something in the checkpoint fixes the time, not what. It is not the leading character of the rows, as far as these tests reach: they change the rows and nothing else, so a character held in other weights as well is not excluded.
- The seeds of the tests by hand were chosen by their `C` in the untouched run, for the cost, so they are neither the earliest nor the latest.
- `s116` to `s125` were scored once before the last six had come; no rule was changed after that. The excess at 12,500 was picked by the review after the results, which is why it was asked of the repeats.
- Repeats of the switch were made only from seeds that switched before 160,000. Whether a seed switches at all may still hang on the batches.
- The recorded ten switched in 9 of 10 seeds, the cohort in 20 of 32: the two may not be one population, and the pace of the law is from the first.

## Checks and commands

A repeat of `s102` from 0 on its own order gives the run back bit for bit, 67 of 67 reports. The forward pass agrees with the reference; the clock's share of recorded seed 0 is that of `analyze` at three updates to 0.0001. Tests on made-up data with known answers: `cargo test --release foretelling`, 24.
Card: 1,734,250 updates of the track, 254,000 of them after the review, and 328,500 of the review, `--trainer fused`. `V` holds the review's runs.

```sh
B=target/release/capri-milli-mixed; R=runs/why/cohort; F=runs/why/foretelling; V=$F/review; P=$F/pushed
$B why foretelling read $F/readings $R/s116 0 1000 2500 5000 7500 10000 12500   # ... each seed, each saved update; `flows` likewise
$B why foretelling times $R/s1*
$B why foretelling fit $F/readings $R character 100-115 116-131                 # or exit, switch
$B why foretelling halves $F/readings $R switch 50000 without balance
$B why foretelling single $F/readings $R character 12500 rowsExcess 100-115 116-131
$B why foretelling carried $F/readings $R 12500 100-115 $F/repeats/exit-from-5000.jsonl $V/testing-from-5000.jsonl $F/repeats/exit-from-0.jsonl
$B why foretelling repeat $F/repeats/testing-from-10000.jsonl exit 45000 1 -- $R/s116:10000    # on the card
$B why foretelling decided $R exit $F/repeats/exit-from-5000.jsonl $V/testing-from-5000.jsonl $V/own-from-5000.jsonl $F/repeats/exit-from-10000.jsonl $F/repeats/testing-from-10000.jsonl
$B why foretelling winners $F/readings $R $F/repeats/testing-from-10000.jsonl
$B why foretelling imitate $R character $F/repeats/testing-from-10000.jsonl 1000 0.006 0.08 6000 16251   # exit: 19822
$B why foretelling part $R character 1000 $F/repeats/exit-from-10000.jsonl $F/repeats/testing-from-10000.jsonl
$B why foretelling switch $F/readings $R 100-131 30000 40000 50000 70000 100000
# The leading character changed by hand: every arm is in $P/arms.sh, for example
$B why foretelling repeat $P/larger.jsonl character 30000 rows leading 1.5 own -- $R/s116:12500          # smaller: 0.6666666666666666; noise: noise leading 1.5
$B why foretelling repeat $P/without.jsonl character 30000 rows winner 0 own -- $R/s116:10000            # the control: rows other 0
$B why foretelling pushed $R $P/larger.jsonl $P/smaller.jsonl $P/noise.jsonl                             # and the four files without*
# The recorded ten: `both` holds links to the readings and the runs of `s100` to `s115` and of `s0` to `s9`, which are in runs/hidden-pairs/l4-w128-f128-b2048-lr1e-2-wd1e-2-hide500.
$B why foretelling switch $F/both/readings $F/both/runs 0-9 50000 100000
```
