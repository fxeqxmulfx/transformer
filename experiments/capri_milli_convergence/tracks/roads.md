# Why have some seeds no table stage?

Track `roads`, hypothesis D. Program: `capri-milli-mixed why roads`, in `../../capri_milli_mixed/src/why/roads/`; plans of the runs in `roads-plans/`. Corrected after a review, see *What the review changed*.

## Answer

**There are two roads out of the standstill, not one scale.** Each learns one half of `(a / b) + c` by a rule and the other half by rote:

| | The common road, 30 of the cohort's 32 seeds | The other, 2 of 32 |
| --- | --- | --- |
| the rows of the numbers take on | one Dirichlet character | one additive wave |
| divides | by a rule | **by rote: a table of the pairs `(a, b)`** |
| adds `c` | by rote, until the switch: a table of the pairs `(x, c)` | by a rule, the clock |
| hidden pairs `(x, c)` | wrong until the switch | right soon |
| divisions `a / b` left out of training | right, as the others are | wrong, 1 to 2% |

So a seed "without a table stage" has a table too, of divisions, and the hidden pairs do not show it.

**Most seeds are not bound to a road by their start.** The plain recipe takes the other road in 2 of 52 whole runs. We found two things that change that, by experiment:

- **Single triples known by rote.** The network learns some while the score stands still. With others in their place from 1,500 to 4,250 updates before an exit by a rule, 0 of 12 runs go by a rule; on the same triples 12 of 12 do, and also after a shock
  of the same size that leaves the triples in place. More of that memory early on gives 10 of 16 seeds by a rule, against 2 of 16 without it. From the exit on the triples can be exchanged at no cost.
- **Additive waves in the first rows.** Four planted ones give 5 of 6 seeds by a rule, against 0 of 6 (track `clock-waves`). From update 15,000 on such runs need no memory: 4 of 4 go by a rule on data where none can grow. From 10,000 on, on the same data, 0 of 6 do,
  where the half gives 5 of 6.

We read this as a race between a wave and a character in which the triples known by rote help the wave off the ground: they are needed before it has taken hold, not after. How they help, nothing here shows. **Hypothesis D** is not supported for ordinary starts, but a large enough
change of the first weights does set the road.

## What the review changed

Every objection was checked on the logs and weights first. Its counts came out, and 64 new runs answer what was open (291,250 updates).
That there are two roads, in two bases, each with a table of its own, stands as it was.

| Claim before | Now |
| --- | --- |
| The delay has no two groups: 86%, chance 0.05, "of the 32 seeds" | It was of 20: 12 had no 10% of the hidden pairs by 160,000. With those put at 160,000: 82%, chance 0.10. The conclusion stands |
| First weights, half and batches do not decide | Narrowed: the twins only show that two seeds do not keep the rare road, 1 of 6, no more than the base rate (Fisher 0.41). `s122` did have odds of its own by 5,000, and planted waves set the road |
| The memory is *what* decides | Narrowed: it is needed until the wave stands. The missing control, a shock without the loss of the triples, is `shock`: 12 of 12 by a rule |
| A lent memory: 4 of 10 against 2 of 50, 0.5% | Wrong control: `foretelling`'s ten repeats with the same start give 2 of 10, so that comparison has 31%. With matched batches it is 10 of 16 against 2 of 16, 0.5% |
| Without a memory no run takes the rare road, however late | **Withdrawn.** 0 of 10 says nothing against that 2 of 10 (0.24), and planted runs do take it without one, from 15,000 on |
| Settled between 10,000 and 15,000 in `s115` and `s122` | **Withdrawn.** The 2 of 4 from 10,000 are both `s122` |
| The attentions carry the road; the late ones bring their wave, 1 in 48 by chance | Narrowed: needed in 6 of 6, enough in 3 of 6. The 1 in 48 was wrong. At equal size it is the values and outputs, not surely |
| Moments: "both arms of each comparison have lost them" | False for `loan`, `all` and `fewer` against the cohort's own runs |

Not accepted, or not in full:

1. *That a wave already in the weights sets the road without any memory* (the review's "missed"). The runs it cites do not show it, as they had a memory of 0.05 to 0.22; I predicted twice that it is false, and it is true from 15,000 on. It is not true from 10,000 on, though the waves
   stand in the rows as high there (in the four that still stand at 15,000 the largest has 28 to 37% of the power at 10,000 and 24 to 39% at 15,000).
2. *That the same rows shuffled over the numbers do nothing*, as none of those six runs has 10% of the hidden pairs by 30,000. Only three of them had left by then, two of those by a rule (hidden loss 4.90 and 3.94), with a memory of 0.39 and 0.59. That control is open until it is followed further.

## Words

- The **exit**: the first report that answers 10% of the held-out triples of the pairs `(x, c)` that training sees; the standstill has 2%.
- **By rote / by a rule**, the *early rule*: at the exit the hidden pairs' mean loss is above or below 6.0. It says how the run **adds**. In the standstill the loss is about 7, and the exit moves it up or down.
- The *late rule*, the brief's: no table stage if 10% of the hidden pairs come before 90% of the other held-out triples.
- The **memory**: held-out less training loss, 500 updates before the first character or wave (held-out loss below 4.2, or 4% right).
- **Told** by rote: a character is known and the hidden loss has passed 7.5. No run by a rule had more than 6.3 there. The runs after the review stop at that point.

The early rule was fixed on the ten recorded seeds, where the loss is 3.83 to 4.36 (seeds 1, 2, 5, 7) or 7.91 to 9.37, and committed before the cohort was read. The memory, its cut of 0.35 and *told* were chosen after runs had been seen.
`foretelling`'s repeats end at 4% right; there a hidden loss of 6.4 parts the roads in all 233 runs that have both readings, but the gap is thin, 6.26 to 6.52.

## One scale or two roads

The 32 seeds of the cohort, `why roads classify`:

| | By rote, 30 seeds | By a rule, 2 (`s115`, `s122`) |
| --- | --- | --- |
| exit, thousands of updates | 21.4 ± 7.1 (11.75 to 38.25) | 29, 26.75 |
| hidden pairs' loss there | 7.73 to 9.94 | 4.04, 3.38 |
| memory | −0.02 to 0.28 | 0.51, 0.41 |
| late rule | a table stage in all | none in both |

- The best cut of the hidden loss holds 87% of the variance (a uniform distribution: chance 0.004), but the second group is two seeds. The gap is the stronger sign: of 233 exits from a standstill, those of the review and of `clock-waves`
  included and many of one seed, none has a hidden loss between 5.77 and 7.53.
- The rows agree (`why roads bases`): in the 99 exits by a rule whose weights were saved there one wave has 11 to 53% of the rows' power and no character over 6.3%; in the 65 by rote a character leads with 4.5 to 23%, and no wave has over 5%. Random rows have at most 2.7%. One model is a repeatable
  case in between, the late one of `l109` with early FFNs: hidden loss 7.82 and 7.53, 12% in a wave. `s120`, read amid its switch, is another. The finished models of both roads are in waves, so this is a difference of the exit and the stage after it.
- On the log of the hidden pairs' delay there are no two groups to see (above), nor in the time of the exit (73%, chance 0.78).
- The recorded runs were of an earlier build, and 4 of 10 left by a rule; today's trainer gives those ten seeds 0 of 10, and 2 of 52 in all (Fisher, one-sided, 0.5%). Why is open.

## The first weights, the halves, the batches

| All three the same, what differs | Runs | Went the seed's road |
| --- | ---: | --- |
| the build (recorded and today, seeds 0–9) | 10 | 6; all four of the other road changed. Exits correlate by 0.18 in rank |
| first weights times `1 + 10⁻⁴ g` (`twins`, `s115`, `s122`) | 6 | 1 |

So where the odds of the rare road are small, any push decides. Whether seeds differ in their odds was not tested over seeds, but one does: from its weights of 5,000 and 10,000 `s122` goes by a rule under 4 of 4 new orders of the batches, the other 26 seeds in 4 of 92
(`foretelling`, `when`; chance below 0.001, `s122` chosen as it had gone that way). `s115` does so in 0 of 2 from 10,000, 2 of 2 from 15,000 and 2 of 2 from 20,000. When a road is settled would take six orders or more at each of several updates.

## Waves and memory

Runs go on from saved weights with AdamW's moments at 0. "Others" are held-out triples that the reports do not score. *By rote* counts the told ones.

| Plan | Trained on | Seeds | By a rule | By rote | Neither at the limit |
| --- | --- | ---: | ---: | ---: | ---: |
| `erase`, `again-on-four`: 1,500 to 4,250 before an exit by a rule | the same triples | 6 | **12** | 0 | 0 |
| the same weights and draws | others in their place | 6 | **0** | 12 | 0 |
| `shock`: the same weights times `1 + 0.25 g`, two draws | the same triples | 6 | **12** | 0 | 0 |
| `after`: from the exit on, 4,000 updates | others in their place | 6 | **6** go on | 0 | 0 |
| `swap`, from four checkpoints of `s115`, `s122` | 25, 50, 75% others | 2 | 4, 2, 0 of 4 | 0, 2, 4 | 0 |
| | the same and all others added | 2 | 2 (`s115`) | 2 (`s122`) | 0 |
| the loan, seeds 100–109 and 110–114, 116 from 7,500, by the review | half of the triples to 12,000, then all | 16 | **10** | 4 | 2 |
| the same starts and batches (`foretelling`; `loan-control`) | all along | 16 | **2** | 14 | 0 |
| `loan`, seeds 100–109, their own batches | as the loan | 10 | 4 | 3 | 3 |
| `all`, the same from 7,500 | 1.86 times as many | 10 | 0 | 10 | 0 |
| `fewer`, nine of them from 7,500 | half of the triples to the end | 9 | 0 | 0 | 9 by 30,000 |
| `planted-half`: four waves planted at 0, from 10,000 | the half | 6 | **5** | 1 | 0 |
| `planted`: the same weights and draws | 1.86 times as many | 6 | **0** | 3 | 3 by 26,000 |
| `planted-known`, from 15,000, four still standing | the same triples | 4 | **4** | 0 | 0 |
| `planted-others` | others in their place | 4 | **3** | 0 | 1, on the way by a rule |
| `planted-again` | 1.86 times as many | 4 | **4** | 0 | 0 |

**The triples are needed until the wave stands.** In 6 of 6 seeds the swap takes the road away (sign test, one-sided, 1.6%). It is not the jump of the loss: the swap raises that of the trained triples by 0.30 to 0.61 at once, the shock by 0.35 to 0.72, and after it all twelve
runs leave by a rule, with the wave they have without it in 11. What the swap does is to undo the memory: 250 updates later the known triples are forgotten (`s115`: loss 4.28 → 4.51) and the held-out loss is *lower* (4.80 → 4.52), the plain standstill again.
From the exit on nothing is lost: `s115` has 25.3% right and a hidden loss of 3.22 after 4,000 updates on others, 23.0% and 3.51 on its own; `s122` 92.4% and 0.57 against 92.2% and 0.58.

**More of it early moves seeds over.** Pair by pair, same start and batches from 12,000 on, 8 of 16 seeds change to a rule and none back (0.4%). That is about half of the seeds, not all.

**A wave that has taken hold does without.** From 15,000 the four planted runs that still stand go by a rule on the triples they know, on others and on 1.86 times as many, where the memory stays at 0.02 or less: at 15,750 to 20,750, 16,250 to 23,500 (one of the four was stopped on its way at 24,000) and 15,750 to 23,000. From 10,000 on
1.86 times as many none of the six does (against 4 of 4: Fisher 0.5%), and on the half five do. The rows hold the waves as high at both times, so what is added between 10,000 and 15,000 is elsewhere, and training on the half adds it where more triples do not. Without planted
waves this comes later: 1,500 updates before the exit the swap still takes the road away.

(In `s107` and `s110` the exit came 8,500 to 9,000 updates after the swap, just as the memory of the *new* triples had grown to 0.27 and 0.18. I took that for the reason and it is not: on all triples, with no memory, they leave no later.)

**As a reading** the size of the memory is a tendency and no rule: of the exits with 0.35 or more 52 are by a rule and 1 by rote, of those with less 59 and 110. Unaided exits by a rule came at 0.22 and 0.24, inside the range of those by rote (up to 0.36).

## Which half is by rote

From shortly before the exit on, no triple of 500 of the 9,216 divisions with `a, b ≠ 0` is trained on, and held-out triples of theirs are scored apart (`divisions`, `again-on-four`, `onward`; the last line by the review).

| Run | Road | Updates | Other held-out triples | Hidden pairs | Left-out divisions |
| --- | --- | --- | ---: | ---: | ---: |
| `s115` | rule | 25,000 → 36,000 | 28.4% | 1.9% | **1.6%** |
| `s122` | rule | 22,500 → 62,500 | 97.6% | 90.7% | **1.2%**, loss 20 |
| `l101`, `l102`, `l105`, `l109` | rule, after a loan | 8,000 on | 57, 92, 91, 31% | 11, 77, 73, 1.5% | **0.6, 1.5, 0.7, 1.3%** |
| `s101`, `s108`, `s127` | rote | 10,500 to 11,500 on | 28, 20, 13% | 1.2, 1.7, 0.9% | 28, 19, 12% |
| `s120`, through its switch | rote | 12,500 → 42,500 | 99.7% | 98.0% | 98.2% |
| `s105`, `s107`, other batches, no loan | rule | 8,000 on | 22.5, 23.0%, left-out ones included | 1.3, 0.8% | **1.0, 1.8%** |

So it holds in 8 of 8 seeds by a rule, four of them without a loan, up to some 10,000 updates after the exit and in `s122` to 62,500. **Hidden pairs `(x, c)` alone do not show that a network does the whole task by a rule.** The scores and states say the same
(`analyze`): in `s115` at 30,000 the clock has 97% of the scores, and at `b` the third FFN writes `x` with 83% of it in wave 4; in `s101` the clock has 4%, and `x` at `b` is in characters.

That the table of divisions is made from the memory of triples stays a **guess**, and it need not be: with a random table in the place of `a / b` (track `symmetry`) 6 of 6 seeds leave by the early rule at 9,000 to 10,000 updates with a memory of −0.01 to 0.08. There `a` alone can say something about `x`.
And at the exit the table is already one of pairs, as other triples of the same pairs do as well (`after`).

## Which weights

The late model of a run by a rule with one part of its early self: `s115` and `s122`, 27,500 or 25,000 against 10,000; `l101` to `l109`, the checkpoint of `lent` against 7,500 (`parts`, `parts-on-four`, `rows`, `halves`). The attentions and the FFNs were done
twice, by the review with other batches, with the same roads in all twelve.

| Early part in the late model | Weights | By a rule | By rote | Neither | The wave of the run |
| --- | ---: | --- | --- | --- | --- |
| all attentions | 262,144 | **none** | 115, 122, 105, 109 | 101, 102 | |
| their values and outputs | 131,072 | 115, 101 | 122, 102, 109 | 105 | 0 of 2: 34 for 4, 39 for 13 |
| the FFNs | 131,072 | 115, 101, 105 | 122, 102, 109 | | 3 of 3 |
| the queries and keys | 131,072 | 115, 101, 102, 105, 109 | 122 | | 5 of 5 |
| the rows | 12,416 | **all six** | | | 6 of 6 |

- The late attentions are needed in 6 of 6 seeds. Put into the early model they are enough in 3 of 6 (115, 101, 105, under two orders of the batches), within 2,500 to 5,500 updates; in the other three the FFNs are needed too. Late FFNs alone give 1 of 6, `s122`, which goes that way anyway.
- At equal size the values and outputs weigh most, but 2 against 5 of 6 with the queries and keys is no more than 3 seeds to 0 (chance 1 in 8).
- **The coming wave is not in the rows but in the attentions, in what they read out.** The rows have 3% in their largest wave 1,500 to 2,500 updates before the exit, and with early rows the same wave comes in 6 of 6. The late attentions bring theirs into the early model in 3 of 3 (4, 13, 40, both
  orders); lent runs from the same weights of 7,500 on other batches have another in 4 of 4 pairs (chance 1 in 35; 13 and 40 come second there, so not 1 in 48). With early values and outputs another wave comes in 2 of 2, but `s115` takes that one, 34, on other batches too: a reading.

## Predictions and what came of them

| | Prediction, committed before its runs | Outcome |
| --- | --- | --- |
| 1 | 8 to 18 of 32 leave by a rule | **failed**: 2 |
| 2 | the two rules agree in 30 of 32 | held: 32 |
| 3 | hidden loss at the exit: at most 2 seeds from 5.0 to 7.5, 90% of the variance between two groups, chance below 0.001 | **failed** in part: 0 seeds, 87%, 0.004 |
| 4 | the log of the delay is one scale: below 85%, chance above 0.05 | **failed** by a hair in part: 85.9%, 0.051 on 20 seeds; 82.1%, 0.096 with the 12 others |
| 5 | a rote exit is the earlier one with chance 0.9 | **failed**: 0.85 |
| 6–8 | the crossed design: the first weights 0.4 of the road, the halves 0.3, the batches 0.1 | not run |
| 9 | 7 of the recorded 10 keep their road today | **failed**: 6, and 0 of the 4 by a rule |
| 10–13 | the old build again; twins of ten seeds | withdrawn before a run, once `s115` had come |
| 14 | `twins`: at most 2 of 6 by a rule | held: 1 |
| 15 | the memory names the road, cut 0.35, in 90% of all later runs | **failed**: 77 of 95. 48 of 52 on the whole half or more, mostly repeats of a few seeds; 29 of 43 with triples or weights exchanged |
| 16 | `fewer`: 6 of 10 leave by 30,000, 7 in 10 of them by a rule | **failed**: none leaves |
| 17 | `all`: none by a rule | held: 0 of 10 |
| 18 | `erase`: 7 of 8 by a rule on the same triples, at most 3 of 8 on others | held: 8 and 0 |
| 19 | `when`: at most 1 of 4 by a rule from 10,000, at least 3 of 4 from 20,000 | **failed** at 10,000: 2, both `s122`; held at 20,000: 4 |
| 20 | `parts`: the FFNs carry it, the attentions and rows do not | **failed**: the attentions do |
| 21 | `loan`: 6 of 10 leave, 7 in 10 of them by a rule | **failed** in part: 7 leave, 4 by a rule |
| 22 | `swap`: 4, 2, at most 1 of 4 by a rule at 25, 50, 75%, at most 1 with all | held; **failed** with all: 2 |
| 23, 25 | left-out divisions: at most a quarter as often right as others by a rule, three quarters by rote | held in all nine |
| 24 | `erase` on four more seeds: 4 of 4, at most 1 of 4 | held: 4 and 0 |
| 26 | the same as 23 to 62,500 in `s122`, and in `s120` through the switch | held |
| 27 | early attentions: rote in 3 of 4, early FFNs in at most 2; late attentions: a rule in 2 of 4, late FFNs in at most 1 | held but for the first: 2 by rote, 2 not out, none by a rule; then 2, 2, 0 |
| | *After the review* | |
| 28 | `shock`: 10 of 12 by a rule, 5 of 6 seeds in both draws | held: 12, 6 |
| 29 | `planted`, on 1.86 times as many triples: 4 of 6 by a rule | **failed**: 0 |
| 30 | `loan-control`: at most 1 of 6 by a rule | held: 0 |
| 31 | `after`: six of six go on by the rule, hidden loss below that at the swap and below 4.5 | held: 0.57 to 3.42 |
| 32 | `rows`: 4 of 4 by a rule, 3 with the run's wave | held: 4 and 4 |
| 33 | `halves`: early values and outputs at most 2 of 6 by a rule, early queries and keys 4 of 6 | held: 2 and 5 |
| 34 | `planted-half`: 4 of 6 by a rule | held: 5 |
| 35 | planted, from 15,000: 4 of 4 on the known triples, at most 1 of 4 on others | held; **failed** on others: 3, and the fourth on its way (8.5% right, hidden loss 4.61) |
| 36 | the same on 1.86 times as many triples, `s107`, `s110`: neither by a rule at 27,000 | **failed**: both, at 20,750 and 23,000 |
| 37 | `s102`, `s104` too: both by a rule | held |

## Limits

- By itself the other road was taken by two seeds of today's trainer in the cohort. Four of the six seeds of `erase`, `shock`, `after` and of the parts had been brought to it by `loan`. One recipe: rate and decay 0.01, 500 hidden pairs.
- More triples and no memory are one thing in `all`, `planted` and `planted-again`: no run separates them. In `erase` the number of triples stays the same.
- The planted runs are six seeds with one draw of the waves and one order of the batches each; what a planted wave needs by 15,000 need not be what an ordinary one needs later.
- A resumed run has lost AdamW's moments. Both arms have in `erase`, `shock`, the review's loan and all plans after it, not in `loan`, `all` and `fewer` against the cohort's own runs. The reset itself may help: with other batches from 5,000 and 7,500, 5 of 36 go by a rule, against 2 of 52
  whole runs (0.10).
- `s120` was chosen for its early switch. `s122` was followed to 62,500, not to the end, and the ten recorded final models were trained on every division, so what they do is not known.
- The exchanged models differ in age as well as in memory. Halves and rows have one order of the batches a run.

## Open

- What the memory of single triples does for a wave, and what of it stands in the attentions once the wave does without.
- Do the finished models divide by rote? In the last weights of all ten recorded seeds one wave has 12 to 25% of the rows' power and no character over 4.8%. To know takes a whole run with divisions left out from the start.
- Whether it is the waves in `clock-waves`' planted rows or only their few directions; and why the build of the recorded runs left by a rule more often.

## Commands

```sh
target/release/capri-milli-mixed why roads classify $(ls -v runs/why/cohort/s*/train.log)
target/release/capri-milli-mixed why roads repeats runs/why/foretelling/repeats/exit-from-7500.jsonl
target/release/capri-milli-mixed why roads losses 115 runs/why/cohort/s115@27500 runs/why/cohort/s115@27500~0.25:1
target/release/capri-milli-mixed why roads train ../capri_milli_convergence/tracks/roads-plans/PLAN.txt runs/why/roads/PLAN 240
target/release/capri-milli-mixed why roads bases DIR@UPDATE...
target/release/capri-milli-mixed why roads chance 10/16 2/16      # Fisher's exact test, one-sided; `chance 8 0` is the sign test
target/release/capri-milli-mixed analyze runs/why/cohort/s115 30000 runs/why/roads/analysis/s115-30000.json
cargo test --release why::roads
```

`train` repeats the cohort's seed 100 bit for bit, and `recipe --from` too (`again`, `check`). `lent` comes before `again-on-four`, `parts-on-four`, `shock`, `rows` and `halves`; `erase` and `again-on-four` before `after`; `clock-waves`' `start-strong` runs before the `planted` plans.
The review's plans and logs are in `runs/why/roads/review/`. Updates on the card: 1,474,750 before the review, 291,250 after it, 385,500 by the review itself. The design of every stage as it was committed before its runs is in this file's history, `c099bba36` to `2c77095bd` and `da18bdf0b` to `e3068425b`.
