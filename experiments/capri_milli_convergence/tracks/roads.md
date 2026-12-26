# Why have some seeds no table stage?

Track `roads`, hypothesis D. Program: `capri-milli-mixed why roads`, in `../../capri_milli_mixed/src/why/roads/`; plans of the runs in `roads-plans/`.

## Answer

**They are two roads, not the ends of one scale, and nothing at the start decides between them.** Each road learns one half of `(a / b) + c` by a
rule and the other half by rote:

| | The common road, 30 of the cohort's 32 seeds | The other, 2 of 32 |
| --- | --- | --- |
| the rows of the numbers take on | one Dirichlet character | one additive wave |
| divides | by a rule | **by rote: a table of the pairs `(a, b)`** |
| adds `c` | by rote: a table of the pairs `(x, c)` | by a rule, the clock |
| hidden pairs `(x, c)` | wrong until the switch | right soon |
| divisions `a / b` left out of training | right, as the others are | wrong, 1% |

So a seed "without a table stage" has a table too, of divisions, and the hidden pairs do not show it.

**What decides is a race.** While the score stands still the network learns single training triples by rote. If a character of `x` comes before
much of that, the run takes the common road; if the memory comes first, the other. Take the memory's use away shortly before the exit, by other triples in place of those known, and
the runs of all six seeds tried no longer take the other road, where they do so in 12 of 12 runs on the same triples. Lend a memory early, and 4 of 10 seeds change to the other. **Hypothesis D is
refuted**: the same first weights, halves and batches, shaken by a ten-thousandth, went the seeds' own road in 1 of 6 runs.

## Words

- The **exit**: the first report that answers 10% of the held-out triples of the pairs `(x, c)` that training sees; the standstill has 2%.
- **By rote / by a rule**, the *early rule*: at the exit the hidden pairs' mean loss is above or below 6.0. It says how the run **adds**. In the standstill the loss is about 7, and the exit moves it up or down.
- The *late rule*, the brief's: no table stage if 10% of the hidden pairs come before 90% of the other held-out triples.
- The **memory**: held-out less training loss, 500 updates before the first character or wave (held-out loss below 4.2, or 4% right).

The early rule was fixed on the ten recorded seeds, where the loss is 3.83 to 4.36 (seeds 1, 2, 5, 7) or 7.91 to 9.37, and committed before the cohort was read. The memory and its cut, 0.35, were
chosen after 85 runs had been seen.

## One scale or two roads

The 32 seeds of the cohort, `why roads classify`:

| | By rote, 30 seeds | By a rule, 2 (`s115`, `s122`) |
| --- | --- | --- |
| exit, thousands of updates | 21.4 ± 7.1 (11.75 to 38.25) | 29, 26.75 |
| hidden pairs' loss there | 7.73 to 9.94 | 4.04, 3.38 |
| memory | −0.02 to 0.28 | 0.51, 0.41 |
| late rule | a table stage in all | none in both |

- The rules agree on 32 of 32, and on the ten recorded. Of all 149 exits read in this track, many of them of one seed, none has a hidden loss between 5.05 and 7.73.
- The rows agree too (`why roads bases`, the first weights saved at or after the exit, 138 of those runs): in all 53 by a rule one wave has 13 to 49% of the rows' power and no character over 6.3%; in the 85 by rote one character
  has 4.5 to 28% and no wave over 4.4%, but for `s120`, read amid its switch, and one run of `parts-on-four`, with 12% in a wave and a hidden loss of 7.82. Random rows have at most 2.7% in either.
- On the brief's own scale, the log of the hidden pairs' delay, there are no two groups to see: the best cut holds 86% of the variance, and a uniform distribution gives as much with chance 0.05. The time of
  the exit does not part them either (73%, chance 0.78).
- The recorded runs were of an earlier build, and 4 of 10 left by a rule; today's trainer gives the same ten seeds 0 of 10. Over 42 seeds it is 2 (Fisher's exact test, one-sided, 0.9%). Why is open. The build differs in
  the order of its sums; it was not run again.

## The first weights, the halves, the batches?

None of them, nor all together. The crossed design was withdrawn before a run, when it turned out that a seed does not keep its road:

| All three the same, what differs | Runs | Went the seed's road |
| --- | ---: | --- |
| the build (recorded and today, seeds 0–9) | 10 | 6; all four of the other road changed. Exits correlate by 0.18 in rank |
| first weights times `1 + 10⁻⁴ g` (`twins`, `s115`, `s122`) | 6 | 1 |

**When.** `s115` and `s122`, resumed from saved weights with new orders of the batches (`when`, `erase`, `half` arm), left by a rule in 2 of 4 from update 10,000, 4 of 4 from 15,000, 4 of 4 from 20,000 and 8 of 8 from 22,500 to 27,500. Track
`foretelling`'s 40 repeats from 5,000 and 10,000 of ten seeds of the common road: 1 by a rule for certain, one more likely. So in these two seeds it was settled between 10,000 and 15,000, some 12,000 updates before it showed.

## It is the memory

All runs go on from saved weights with AdamW's moments at 0; what is not named is held. "Others" are held-out triples that the reports do not score.

| Plan | Trained on | Seeds | By a rule | By rote | No exit |
| --- | --- | ---: | ---: | ---: | ---: |
| `erase`, `again-on-four`: from 1,500 to 4,250 before an exit by a rule | the same triples | 6 | **12** | 0 | 0 |
| the same weights and draws | others in their place | 6 | **0** | 11 | 1, 9% right, hidden loss 9.3 |
| `swap`, from the four checkpoints of `s115`, `s122` | 25% others | 2 | 4 | 0 | 0 |
| | 50% others | 2 | 2 (`s115`) | 2 (`s122`) | 0 |
| | 75% others | 2 | 0 | 4 | 0 |
| | the same and all others added | 2 | 2 (`s115`) | 2 (`s122`) | 0 |
| `loan`, seeds 100–109 from 7,500 | half of the triples to 12,000, then all | 10 | **4** | 3 | 3 by 32,000 |
| the cohort's own runs of those seeds | all | 10 | 0 | 10 | 0 |
| `all`, the same from 7,500 | 1.86 times as many | 10 | 0 | 8 | 2 by 30,000, a character known |
| `fewer`, nine of them from 7,500 | half of the triples to the end | 9 | 0 | 0 | 9 by 30,000 |

- By seeds: in 6 of 6 the same weights go by a rule on the triples they know and by rote, or not at all, on others (sign test, one-sided, 1.6%). The dose runs from all to none between 25 and 75%.
- Lateness is not it: `l109` left by a rule at 17,750, and with no memory, on `all`, five runs left by rote at 23,000 to 25,500.
- `loan` against the cohort's ten and `foretelling`'s 40: 4 of 10 against at most 2 of 50 (Fisher, one-sided, 0.5%; the 50 are of the same ten seeds).
- More is not better: on a quarter of the table the memory runs off to 2.3, 19% of the triples are right by rote, and no exit comes.
- As a reading the memory names the road in 48 of the 52 later runs that end on the whole half or more (0.35 or more a rule, less rote): 23 above it all by a rule; below, 25 by rote and 4 by a rule at 0.30 to 0.34. After a swap it does not (5 of 11).

## Which half is by rote

From shortly before the exit on, no triple of 500 of the 9,216 divisions with `a, b ≠ 0` is trained on, and held-out triples of theirs are scored apart (`divisions`, `again-on-four`, `onward`).

| Run | Road | Updates | Other held-out triples | Hidden pairs | Left-out divisions |
| --- | --- | --- | ---: | ---: | ---: |
| `s115` | rule | 25,000 → 36,000 | 28.4% | 1.9% | **1.6%** |
| `s122` | rule | 22,500 → 62,500 | 97.6% | 90.7% | **1.2%**, loss 20 |
| `l101`, `l102`, `l105`, `l109` | rule | 8,000 on | 57, 92, 91, 31% | 11, 77, 73, 1.5% | **0.6, 1.5, 0.7, 1.3%** |
| `s101`, `s108`, `s127` | rote | 10,500 to 11,500 on | 28, 20, 13% | 1.2, 1.7, 0.9% | 28, 19, 12% |
| `s120`, through its switch | rote | 12,500 → 42,500 | 99.7% | 98.0% | 98.2% |

(The reports' held-out sample has 5.4% of left-out divisions in it; they are taken out here.) So by 62,500 the two roads had not met. The common road ends at a network that does both halves by a rule. The other one has the clock, answers the
hidden pairs, and still knows its divisions one by one. **Hidden pairs `(x, c)` alone do not show that a network does the whole task by a rule.**

The scores and states say the same (`analyze`): in `s115` at 30,000 the clock has 97% of the scores, and at `b` the third FFN writes `x` with 83% of it in wave 4, no character over 3%. In `s101` at 30,000 the clock has 4%, and `x` at `b` is in characters
39 and 48. A character of `a / b` is a product of one of `a` and one of `b`; a wave of it is not, it is a sum over all 96 characters with weights of one size, and the left-out divisions say that the network has a table instead. That the memory of triples `(a, b, c)` is what this table is made of fits all of this and is a
**guess**: nothing here has looked inside the memory.

## Which weights

The late model of a run by a rule with one part of its early self, and the early model with the late part. `s115` and `s122`: 27,500 or 25,000 against 10,000 (`parts`). `l101` to `l109`: the checkpoint of `lent` against 7,500 (`parts-on-four`).

| Model, part exchanged | Seeds | By a rule | By rote | Not out at the limit |
| --- | ---: | --- | --- | --- |
| late, with its **attentions** of the early one | 6 | **none** | 115, 122, 105, 109 | 101, 102 |
| late, with its FFNs of the early one | 6 | 115, 101, 105 | 122, 102, 109 | |
| late, with its rows of the early one | 2 | 115, 122 | | |
| early, with the late **attentions** | 6 | **115, 101, 105** | 122, 102 | 109, a character known |
| early, with the late FFNs | 6 | 122 | 115, 105, 109 | 101; 102, a character known |
| early, with the late rows | 2 | | 115, 122 | |

The road is in the attentions more than in the FFNs, against what I expected, and not in the rows, where the wave shows later. Without the late attentions no run goes by a rule; put into the early model they are enough in 3 of 6 seeds, within 2,500 to 5,000
updates, at 11,750 to 12,500. There the wave is the one of the run that they came from in 3 of 3: 4, 13 and 40, where chance gives 1 in 48 each. So they have the seed of that very wave 1,500 to 2,500 updates before the exit, when the rows have 3% in
their largest. (`s122`'s model of 10,000 goes by a rule on its own, 2 of 2, so its row for the FFNs says little.)

## Predictions and what came of them

| | Prediction, committed before its runs | Outcome |
| --- | --- | --- |
| 1 | 8 to 18 of 32 leave by a rule | **failed**: 2 |
| 2 | the two rules agree in 30 of 32 | held: 32 |
| 3 | hidden loss at the exit: at most 2 seeds from 5.0 to 7.5, 90% of the variance between two groups, chance below 0.001 | **failed** in part: 0 seeds, 87%, 0.004 |
| 4 | the log of the delay is one scale: below 85%, chance above 0.05 | **failed** by a hair in part: 85.9%, 0.051 |
| 5 | a rote exit is the earlier one with chance 0.9 | **failed**: 0.85 |
| 6–8 | the crossed design: the first weights 0.4 of the road, the halves 0.3, the batches 0.1 | not run |
| 9 | 7 of the recorded 10 keep their road today | **failed**: 6, and 0 of the 4 by a rule |
| 10–13 | the old build again; twins of ten seeds | withdrawn before a run, once `s115` had come |
| 14 | `twins`: at most 2 of 6 by a rule | held: 1 |
| 15 | the memory names the road, cut 0.35, in 90% of all later runs | **failed**: 77 of 95. 48 of 52 on the whole half or more, 29 of 43 with triples or weights exchanged |
| 16 | `fewer`: 6 of 10 leave by 30,000, 7 in 10 of them by a rule | **failed**: none leaves |
| 17 | `all`: none by a rule | held: 0 of 10 |
| 18 | `erase`: 7 of 8 by a rule on the same triples, at most 3 of 8 on others | held: 8 and 0 |
| 19 | `when`: at most 1 of 4 by a rule from 10,000, at least 3 of 4 from 20,000 | **failed** at 10,000: 2; held at 20,000: 4 |
| 20 | `parts`: the FFNs carry it, the attentions and rows do not | **failed**: the attentions do |
| 21 | `loan`: 6 of 10 leave, 7 in 10 of them by a rule | **failed** in part: 7 leave, 4 by a rule |
| 22 | `swap`: 4, 2, at most 1 of 4 by a rule at 25, 50, 75%, at most 1 with all | held; **failed** with all: 2 |
| 23, 25 | left-out divisions: at most a quarter as often right as others by a rule, three quarters by rote | held in all nine |
| 24 | `erase` on four more seeds: 4 of 4, at most 1 of 4 | held: 4 and 0 |
| 26 | the same as 23 to 62,500 in `s122`, and in `s120` through the switch | held |
| 27 | early attentions: rote in 3 of 4, early FFNs in at most 2; late attentions: a rule in 2 of 4, late FFNs in at most 1 | held but for the first: 2 by rote, 2 not out, none by a rule; then 2, 2, 0 |

## Limits

- By itself the other road was taken by two seeds of today's trainer. Four of the six seeds of `erase` were brought to it by `loan`. One recipe: rate and decay 0.01, 500 hidden pairs.
- Swapping triples takes the memory's use away and raises the loss from 4.3 to 4.8 at once. The doses and `loan`, which works from the other side, speak against the shock as the cause, but no run had the shock without the loss of memory.
- A resumed run has lost AdamW's moments; both arms of each comparison have.
- `s120` was chosen for its early switch. `s122` was followed to 62,500, not to the end: a later change of its divisions to a rule is not excluded, and the ten recorded final models were trained on every division, so what they do is not known.
- The exchange of parts has one order of the batches a run, and two models that differ in age as well as in memory.

## Open

- Do the finished models divide by rote? In the last weights of all ten recorded seeds one wave has 12 to 25% of the rows' power and no character over 4.8%. To know takes a whole run with divisions left out from the start.
- Why the build of the recorded runs left by a rule more often, and what in the memory the waves grow from.

## Commands

```sh
target/release/capri-milli-mixed why roads classify $(ls -v runs/why/cohort/s*/train.log)
target/release/capri-milli-mixed why roads train ../capri_milli_convergence/tracks/roads-plans/PLAN.txt runs/why/roads/PLAN 240
target/release/capri-milli-mixed why roads bases DIR@UPDATE...
target/release/capri-milli-mixed analyze runs/why/cohort/s115 30000 runs/why/roads/analysis/s115-30000.json
cargo test --release why::roads
```

`train` repeats the cohort's seed 100 bit for bit, and `recipe --from` too (`again`, `check`). `lent` comes before `again-on-four` and `parts-on-four`. 1,474,750 updates on the card. The design of every stage as it was committed before its
runs, with the words of each prediction, is in this file's history, `c099bba36` to `2c77095bd`.

## After the review: design and predictions, before the runs

The review reran and reread the track. What I checked myself first, on the processor: its counts, losses, waves and exact tests come out (`classify`, `repeats`, `chance`, `bases`). Three things were found on the way:

- `foretelling`'s repeats end at 4% right, before the exit of this track. On all 193 runs that have both readings the hidden pairs' loss there names the road too: 6.26 at most in the 78 by a rule, 6.52 at least in the 115 by rote. By the cut
  6.4 the repeats of a cohort seed with other batches go by a rule in 3 of 26 from 5,000, 2 of 10 from 7,500 and 1 of 46 from 10,000 (ten of these 46 with their own batches), those from 5,000 with their own in 0 of 10, and those from 0 in 0 of 10.
- The swap of the triples does not leave a lasting shock behind. Within 250 updates the *known* triples are forgotten (`s115`: their loss goes from 4.28 to 4.51, 6% right to 2%) and the held-out loss falls from 4.80 to 4.52: the network is
  back in the plain standstill.
- With the early rows put into it, the late model gets the *same* wave again: 4 in `s115`, 46 in `s122`.

Runs, at most 300,000 updates in all. A run ends at its exit, or where a rote road is told before it: a character known and a hidden loss of 7.5, which none of those 78 passed (6.22 at most).

| Plan | Runs | What it decides |
| --- | ---: | --- |
| `shock` | 12 | the shock without the loss of the triples: every weight of the six late models times `1 + 0.25 g`, two draws. That raises the loss on the known triples by 0.35 to 0.72, the swap by 0.30 to 0.61 (`losses`); they stay in training |
| `planted` | 6 | waves without a memory: `clock-waves`' runs with four waves planted in the first rows, from their 10,000 on 1.86 times as many triples |
| `loan-control` | 6 | the review's loans on six new seeds, 3 of 6 by a rule, had no control with the same reset and batches |
| `after` | 6 | whether the memory is still needed once the wave stands: others in place of the known triples from the exit on, 4,000 updates |
| `rows` | 4 | the late model with early rows in the four seeds that had not had it |
| `halves` | 12 | parts of equal size, 131,072 weights: early queries and keys, or early values and outputs, in the late model; the FFNs have as many |

28. `shock`: by a rule in 10 of 12 or more, and in both draws in 5 of 6 seeds or more. If 4 seeds or more go by rote the shock explains the swap.
29. `planted`: 4 of 6 or more by a rule, with a memory below 0.03. At 1 or none the planted waves need the memory too. At 2 or 3 it takes the same six on the half as a control.
30. `loan-control`: at most 1 of 6 by a rule.
31. `after`: all six go on by the rule: 4,000 updates later the hidden pairs' loss is lower than at the swap, and below 4.5.
32. `rows`: 4 of 4 by a rule, 3 or more with the wave that the run has without the exchange (13, 18, 40, 7).
33. `halves`: with early values and outputs at most 2 of 6 by a rule, with early queries and keys 4 of 6 or more. If both leave 3 or more, the attentions carried the road only by being twice as many weights.

### The second turn

Written after the 46 runs above (204,250 updates): 28, 30, 31, 32 and 33 held. **29 failed:** on 1.86 times as many triples none of the six runs with planted waves leaves by a rule (3 told by rote, 3 not out by 26,000), where the same
six runs left alone have 5. So the waves alone do not do it either. Two things besides the memory differ between those arms, AdamW's moments and the number of triples. `planted-control` takes them out, at most 90,000 updates:

34. `planted-half`, from the same weights of 10,000 with the moments at 0, on the half: 4 of 6 or more by a rule.
35. From 15,000, where `s102`, `s104`, `s107` and `s110` still stand (`s103` has left): on the triples that they know 4 of 4 by a rule, on as many others at most 1 of 4.

### The last runs

Written after `planted-control` (71,500 updates): 34 held, 5 of 6 by a rule. **35 failed** on the others: `s102`, `s104` and `s110` leave by a rule and `s107` is on that road at 24,000 (8.5% right, hidden loss 4.61). In `s102` and `s104` the exit had begun
within 250 updates of the swap. `s107` and `s110` went back to the plain standstill and left 8,500 to 9,000 updates later, when the memory of the *new* triples had grown to 0.27 and 0.18. Is it that memory, or only the time? `planted-again`, 24,000 updates:

36. The same two from the same weights of 15,000 on all triples, where no memory grows: neither has left by a rule at 27,000.

**36 failed:** both leave by a rule, `s107` at 20,750 and `s110` at 23,000, with no memory of anything. So the memory of the new triples was not what the runs on the others waited for, and from 15,000 on planted waves do without one, where from 10,000 on the same
data none of six did. The other two seeds that still stood at 15,000 make the set whole, at most 10,000 updates:

37. `s102` and `s104` from 15,000 on all triples: both by a rule.
