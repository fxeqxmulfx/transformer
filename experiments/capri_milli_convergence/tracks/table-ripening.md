# What about the table changes with its age?

## The answer

**Nothing that I could name in the table and then change made it older or younger.** With age the table of the pairs trained on
gathers slowly in the clock's own frequencies along `q` (×1.38 in the middle of nine seeds, over the last 20,000 to 50,000 updates before the switch)
and along `c` (×1.12), and not at all along `x`. Neither this, brought about by hand, nor the characters of `x`, the rows of the numbers, the waves of `x` or the clock's shape
moved the wait by more than 2,750 of 25,750 to 27,500 updates.

**The age is in the weights, and spread out.** The feed-forward layers 1 to 3 of a model 20,000 updates older, put into the younger one of the same
seed without any refit, cut its wait from 25,750–31,500 to 8,750–12,750 updates, in five seeds of five. Layers 20,000 updates younger instead leave it at
0.95 to 1.23 of itself, in four of four. But no part of them has it: each of the three layers alone does a third to a half of
the work, and Up, Down or either half of the units counts like half of the way. And the claim that these layers are *the* place of the age is too strong: the older model with the three layers of the younger one waits only 9,250–14,500.

What the slow thing is stays open. This is a negative answer for the table, and a cause at the level of whole groups of weights only.

**A correction.** The commit `d025c138a` said here that a table moved by a symmetry shows that the age is no property of the table by itself. That does not
follow: training threw the moved table out within 2,000 updates (part 5).

## Words

*Switch*: the first report with 10% of the 500 hidden pairs right. *Wait*: updates from a model to its switch. *Table*: the part `pairs` of `spectral.rs`. *The clock's five*:
the strongest frequencies of the clock's shape, 11, 28, 10, 46, 41 in seed 107. *Clock's share*: `shape² / (shape² + table²)`. *`E`, `L`, `Y`*: the early model, the late one 20,000 updates
after it, the young one 20,000 before it. All runs are of the cohort `runs/why/cohort` (4 blocks, width 128, rate and decay 0.01, 2,048 windows, 500 of 9,409 pairs hidden).

| Seed | `E` | Wait of `E` | Wait of `L` |
| ---: | ---: | ---: | ---: |
| 107 | 110,000 | 25,750 | 5,750 |
| 112 | 70,000 | 31,500 (30,250 in the cohort) | 10,250 |
| 123 | 90,000 | 30,250 | 10,250 |
| 128 | 70,000 | 28,500 | 8,500 |
| 129 | 130,000 | 26,250 | 6,250 |

Each wait below is one run with one order of the batches. Two orders of one model differed by at most 500 in `capri_milli_mixed/README.md` (seed 4); I did not measure that spread here.
Every design below was committed before its runs, and what came before it had been seen.

## 1. Reading the table

Foretold, between 40,000 and 5,000 updates before the switch, in the middle over the seeds. Nine seeds know their table for 20,000 updates or more before they switch
(107, 111, 112, 119, 123, 128, 129, 131 and the recorded seed 8), read 20,000 to 50,000 apart:

| Foretold | Came: median (lowest to highest) | |
| --- | --- | --- |
| the share of the power at the clock's five grows ×1.5 along `x` and `c` | `x` 1.02 (1.00–1.06), stays at chance, 10.4%; `c` 1.12 (1.10–1.18) | **failed** |
| that with all three among the five grows ×3 | 1.77 (0.97–2.29), from 0.1–0.2% | **failed** |
| the rank of the unfolding by `x` falls by 10% | 1.06 (0.97–1.42): it rises | **failed** |
| the cosine with the table 10,000 before rises by no more than 0.05 | −0.09 (−0.20 to −0.00), in the five seeds where both can be read | holds |

The first reading is 26,500 to 74,500 before the switch, the last 5,750 to 24,500. Along `q` the share grows ×1.38 (1.13–1.57). The characters of `x` that share the power, `1 / Σ p²`, grow ×1.08 (1.00–1.18), the size goes ×0.98 (0.85–1.15). Tables of seed 107 10,000 apart correlate by 0.61–0.71, 20,000 apart by 0.51–0.59, 40,000 apart
by 0.36, alike in every block of waves. Nothing is smooth along `x + c`: moved along with the answer the table correlates with itself by less than 0.024 (seeds 103, 107, 112). In seed 107 the last FFN writes 63–68% of it, over 113–123 of its 128 units.

**Which reading foretells the wait?** Rank correlation over the seeds with a table and no switch yet, the many that never switch by 160,000 tied for last:

| At update | Seeds | Clock's share | Best of 361 readings |
| ---: | ---: | ---: | --- |
| 50,000 | 22 | −0.89 | −0.92, units and waves tuned to the clock before the head |
| 70,000 | 17 | −0.69 | −0.85, the same |
| 90,000 | 15 | −0.56 | −0.80, the share of functions of `x + c` alone in the last stream |
| 100,000 | 18 | −0.79 | −0.89, the table's share at the clock's five along `c` |

For 361 independent readings chance alone gives a best of about 0.65 with 22 seeds. They are not independent, and the best are too close to rank. No reading of the table is clearly better than the clock.

## 2. Features made by hand

Seed 107 from 110,000. A *refit* trains 10,000 updates to give the model's own scores with one part changed, as `cause refit` does. The other changes are made in the weights.

| Change to the early model | Foretold if it is the age | Wait |
| --- | ---: | ---: |
| none; refit to its own scores | 20,000–29,000 | 25,750; 27,500 |
| refit, the late table (as in seeds 3 and 4) | 5,000–11,000: holds | **8,500** |
| refit, all characters of `x` made alike in power | below 15,000 | 28,000 |
| refit, the strong characters stronger | above 35,000 | 26,500 |
| refit, late waves at the clock's five along `q` (28% of the power) | below 14,000 | 24,750 |
| refit, all other late waves along `q` (72%) | above 22,000 | **11,000** |
| refit, late waves at the clock's five along `c` (15%) | below 14,000 | 25,250 |
| refit, late waves at the clock's five along `x` (11%), the control | 25,400 | 27,250 |
| rows of the 97 numbers, the clock's five ×1.25; five others ×1.25 | below 15,000; 22,000–29,000 | 25,750; 26,250 |
| refit, the late clock's shape | 24,000 or more expected: holds | 25,250 |
| refit, waves of `x` at the clock's five asked for; at five others | below 20,000; 23,500 or more | 26,750; 27,250 |
| waves of `x` louder in FFN 2, the clock's five; five others | 15,000–20,000; 23,000 or more | 25,250; 25,750 |

And the late model, which waits 5,750: rows at the clock's five ×0.8, 5,750 (foretold above 14,000), at five others 5,250; waves of `x` silent in FFN 2, 5,250 (foretold 9,000–15,000), at five others 5,500.
In seed 112 the rows ×1.25 give 29,750 with the clock's five and with five others, against 31,500. So all five guesses, characters, frequencies, rows, waves of `x` in two ways, **failed**, also those
chosen because they foretold the wait best. (The rows were the best of 360 readings over seven seeds.) The late table's age is in the bulk of its waves, by about their share of the power.

**They all go back.** Percent of the variance of the waves of `x` at the clock's five that a line on the stream at `c` tells after FFN 2:

| Updates after the refit | 0 | 1,000 | 2,000 | 4,000 | 8,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| own scores | 22.3 | 22.3 | 22.5 | 22.8 | 23.6 |
| late table | 27.5 | 29.1 | 30.5 | 32.4 | 40.9 |
| waves of `x` asked for | 25.4 | 23.9 | 23.4 | 23.5 | |

The late clock's shape goes 1.28, 1.10, 1.09, 1.08 in the same 4,000. A larger clock did not feed itself.

**The rows held still** from 110,000 on: no switch by 170,000 (5.5% of the hidden pairs), foretold none by 160,000: holds. With the clock's five ×1.25 and held, 47,250, foretold within a quarter of 25,750: **failed**. The rows have to come along, but do not set the time.

## 3. Groups of weights

Waits of the early model with groups of another model of its seed put in, no refit:

| Seed | `E` | with FFNs 1–3 of `L` | with FFNs 1–3 of `Y` | with twice the way to `L` in them | `L` | `L` with FFNs 1–3 of `E` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 107 | 25,750 | **9,000** | 29,750 | 4,500 | 5,750 | 9,250 |
| 112 | 31,500 | **12,750** | not run | 8,000 | 10,250 | 14,500 |
| 123 | 30,250 | **10,000** | 28,750 | 4,000 | 10,250 | 12,750 |
| 128 | 28,500 | **11,500** | 32,500 | 6,750 | 8,500 | 12,750 |
| 129 | 26,250 | **8,750** | 32,250 | 3,250 | 6,250 | 10,750 |

`Y` is the control for the shock: its FFNs stand as far from `E` by the cosine as those of `L` do (0.88–0.92 against 0.87–0.90 in seed 107).

| Foretold | Outcome |
| --- | --- |
| seed 107: late FFNs below 15,000, young ones above 27,500, no single layer below 17,000 | holds; the layers alone 20,000, 19,500, 17,500 |
| seed 107: `L` with the early FFNs above 15,000; seed 112: above 22,000 | **failed**, both |
| seed 112: late FFNs below 17,000 | holds |
| seeds 123, 128, 129: late FFNs below 0.6 of the wait of `E`, young ones above 0.9 | holds: 0.33, 0.40, 0.33; 0.95, 1.14, 1.23 |
| the same: `L` with early FFNs at 1 to 2 times the wait of `L`; twice the way below `L` | holds: 1.24, 1.50, 1.72; all three |
| seed 107: twice the way 3,000–6,000 in the FFNs, below 3,000 in all weights | holds: 4,500; 2,500 |

So the late FFNs carry 84 to 101% of what 20,000 updates do, and by the last column the late rest carries 78 to 88%. The two do not add up. The rest had no control of the same size.

**Inside the FFNs**, seed 107, by the clock's share 2,000 updates after the change (untouched 5.5%, all of the late FFNs 13.9%). In ten models of this seed a larger share went with a shorter wait but for the refitted clock; seed 123 below
shows that it is no safe measure in others.

| Change | Foretold | Came | Change | Foretold | Came |
| --- | --- | ---: | --- | --- | ---: |
| ¼, ½, ¾ of the way to `L` | 6.5, 8.5, 11 | 6.1, 7.8, 11.2 | Up alone; Down alone | 8 each | 7.9; 7.6 |
| 1½ times, twice the way | above 16, above 18 | 21.3, 27.6 | half of the units; the other | 8 each | 7.4; 8.5 |
| `E` + its last 20,000 updates' move | 6.5–8 | 6.3, **below** | `E` ± the move of 70,000 to 90,000 | above 6; below 5 | 5.7; 6.0, **failed** |

The run's own past steps do not point along the road. They are mostly wandering: the cosine of a move over 10,000 updates with the next one is +0.08 to +0.34 in FFNs 1–3 (seeds 103, 107, 112, with a table and before the switch) and −0.34 to +0.20 in attention and FFN 0.
The steady part lies in no kind of directions of the stream: about as steady where the stream holds `x`, `c` at the clock's five, other `c` or none of these (`roads`, seeds 103 and 107).

## 4. An older model without the late one: not reached

Eight orders of the batches from `E` of seed 107 for 8,000 updates. Their mean move is the road and little wandering: that of four has the cosine 0.84–0.87 with that of the other four.

| Model | Foretold | Wait |
| --- | ---: | ---: |
| the mean | 17,750 | 17,750: holds |
| `E` + twice the mean move; three times | 9,750; below 5,000 | 14,750; 12,000: **failed**, both |
| `E` + a move as long as the double one, the difference of two means of four | 22,000 or more | 18,500: **failed** |

The control took 7,250 updates off by itself. So the double move beats a senseless one by 3,750 in one run, which is no proof that a road can be walked by hand. The gain of "twice the way to `L`" may hold some of the same shock.

## 5. The table moved by a symmetry

`(x, c, q) → (x, c + 31, q + 31)` keeps every clock, every character of `x` and the power of every wave, and makes another table (cosine 0.12–0.13 with the first). Seed 107, the early model refitted with its own table so moved, or the late one: foretold "alike" if
only the pull to the late weights counts, the late one at most 0.6 of the other if the age is in what the symmetry keeps. **They waited alike, 13,500 and 13,000**, and both half of the 27,500 of the refit to its own scores.

It does not decide the question. The refit took the table badly (3.2 lacking of a size of 3.9) and training did not keep it: the cosine with the moved table goes 0.74, 0.19 in 2,000 updates, that with the *old* table comes back from 0.27 to 0.53. The late table of
part 2 stays at 0.75. So the test asked about a table that was gone. What is left is that this shock shortens the wait. My next guess, that a table torn and written anew is worth many updates whatever it says, had the rule: at most 0.65 of the untouched wait in each
of three seeds, and above 0.85 in any one means it was a matter of seed 107.

| Seed | Untouched | Refit, own table moved | Ratio | Clock's share untouched, and 2,000 after the refit |
| ---: | ---: | ---: | ---: | ---: |
| 112 | 31,500 | 12,500 | 0.40 | 4.8%, 11.8% |
| 123 | 30,250 | 33,750 | 1.12 | 2.3%, 5.1% |
| 128 | 28,500 (28,750 refitted to its own scores: holds) | 17,750 | 0.62 | 9.2%, 17.0% |

**Failed**, by seed 123. Three seeds of four were hastened, one was not, and there the clock's share doubled too without an earlier switch.

## Limits

- One order of the batches a wait, one seed for parts 2 and 4 (the rows two), five seeds for the grafts. `E` and `L` were taken from runs known to switch, so nothing here speaks of the 12 cohort seeds that do not by 160,000.
- A graft says that weights of that age bring the switch, not which property of them does. A refit to a table asks for the weights that make it.
- A feature that went back within 4,000 updates was not held there. For these the test says that a push does nothing, not that a lasting change would do nothing.
- For hypothesis G, the loop: the late clock's shape did not grow or shorten the wait by much, which speaks against its simplest form. The clock was not taken out of the loss here.
- The card did 1,521,750 updates, 21,750 over the budget: the length of the last runs was not known before.
- Drawn up but not run: rows of seeds 8, 106 and 111, characters dealt anew, the waves of `x` taken from the late stream, attention and rows alone as grafts.

## Commands

In `experiments/capri_milli_mixed`, runs in `runs/why/table-ripening/sSEED/LABEL` with `command.txt`, `commit.txt` and logs. All but `refit` and `recipe` run on the processor.

```
P="target/release/capri-milli-mixed"; C=runs/why/cohort/s107; F=ffn1,ffn2,ffn3; T=runs/why/table-ripening/tables
$P why table-ripening read $C OUT.jsonl 8 50000 110000 130000          # part 1; `foretell` ranks what it wrote
$P why table-ripening forge $T/NEW.f32 11,28,10,46,41 $T/OWN.f32 even 1 0   # or take, times, clock, quotient, shift 31@$C TABLE
$P why table-ripening refit $C 110000 OUT $T/OWN.f32 $T/NEW.f32        # part 2; without tables the control
$P why table-ripening blend OUT $C:110000 1 $C:130000 $C:110000 $F     # part 3; 2 for twice the way; up1, half0-ffn1, ...
$P why table-ripening average OUT DIR:UPDATE...                        # part 4; `rows`, `voice`, `weights`, `roads`, `compare` as in the source
$P recipe --trainer fused --layers 4 --batch 2048 --epochs 2000 --rate 1e-2 --decay 1e-2 --seed 107 --hide-pairs 500 --from OUT:110000 --order 107 --stop-at 150000
```

`cargo test --release table_ripening`: 17 tests, each measuring program on a case with a known answer.

## 6. After the review: older layers in seeds that stand still

Eleven of the 32 cohort seeds keep a table to the end of their log at 160,000 and do not switch, and in these the table hardly gathers and the clock hardly grows (`course`). The seeds of part 3 were all
taken because they switch. So "older" and "nearer to the switch" were one thing there. They come apart in the seeds that stand.

**Design, written before the runs.** Of the twelve seeds without a switch in their log the ten that know 80% of the pairs trained on at 100,000: 102, 103, 105, 109, 110, 114, 116, 117, 121, 125 (103 switches at 160,250, by the review's
run). `E` is 100,000 and gets the feed-forward layers 1 to 3 of `L`, 150,000: 50,000 updates older, where 20,000 brought the switch near in seven seeds of seven. Each is trained on for 10,000 updates on the run's own batches. The control
is the cohort's own model of 110,000, which had the same batches and no graft. Read is the clock's share `s` as `ln (s / (1 − s))`: the *gain* is that of the grafted model less that of the control, and the clock's *own progress* the model of 160,000 less
that of 110,000. The own progress is known: 0.18 (117), 0.31 (110), 0.38 (114), 0.40 (105), 0.66 (102), 0.84 (121), 0.90 (109), 0.94 (125), 1.04 (116), 1.99 (103). One order of the batches against another moves the reading by 0.02 to 0.07 (the
review's siblings, 10,000 updates, four seeds).

| | If the layers hold how far the clock has come | If they hold their age, or the shock acts |
| --- | --- | --- |
| slope of the gain on the own progress | 0.5 to 1, my guess 0.7 | near 0 |
| gain in 117, 110, 114 and 105 | below 0.45 in each | as in the others, 0.6 or more |
| rank correlation of the two, ten seeds (chance: 0.56 in one of twenty) | 0.7 or more | within chance |

Seeds 117, 121 and 110 go on to 120,000. I expect no switch there, against 8,750 to 15,250 updates in the seven seeds before. This alone would decide little: the model of 150,000 has no switch in its next 10,000 either, and its wait is not known.

**The control of the same length in more seeds.** The review has it in seeds 107 and 103: layers of a sibling, a run from 10,000 updates before `E` with batch order 2001, moved from `E` along the sibling's difference as far as `L` stands. They are as old as
`E` and wait 1.00 and 1.01 times as long. Seeds 112 and 128 are those that a shock hastened (part 5), so the claim is weakest there. Foretold: 0.8 to 1.25 in both; below 0.65 in either would mean that much of the effect of the late layers there is shock. If the
updates last, the same for the rest of the network in 112, and for the layers in 123, where `L` stands farthest off.

**The pace of the clock's share, a reading found after the data had been seen.** The law of `capri_milli_mixed/README.md` lets `ln (s / (1 − s))` grow by `g s` a thousand updates, with `g` = 0.63 from seed 4. Solved for `g` between two readings it gives each seed
a pace of its own that does not grow with its age: `course`, from a share of 0.03 on. Seed 129 has 0.36 in the first half of 80,000 updates and 0.33 in the second, 128 has 0.35 and 0.31, 112 0.66 and 0.65, 107 0.84 and 0.77, 110 0.17 and 0.13. Over the seeds it goes from 0.14 to 1.53.

**Forward test, foretold before the run.** Seed 109 stands at 160,000 with a share of 0.084 and a pace of 0.28, so by the law it reaches a half in 44,000 updates. In the slow seeds 103, 128 and 129 the last such forecasts came 5,000 to 7,000 updates late. So I expect 10% of the hidden pairs
38,000 updates after 160,000, and count 30,000 to 50,000 as a hit. The common pace of 0.63 says 19,500. The run goes on for at most 50,000. It takes the updates of the control for the rest of the network in 112, which is dropped.

**It failed.** Seed 109 switches 18,000 updates after 160,000. The pace of the seed said 38,000 to 44,000, the common pace 19,500. So the pace of a seed did not hold forward in the first case where it was asked to, and what it told of runs that had ended before is not enough.

**Two more, foretold before their runs**, with the updates that are left: seeds 102 and 110, which stand at 160,000 with shares of 0.077 and 0.069 and the paces 0.25 and 0.14, go on for 25,000 updates each. Now the pace itself is read, from the shares at 160,000 and at the end. If the pace belongs to the seed it is within a factor of 1.5 of the old one in both
(0.17 to 0.38, and 0.09 to 0.21), no switch comes, and the shares end near 0.13 and 0.09. By the common pace both switch, after some 21,000 and 24,000 updates. If either switches or goes at more than 0.42, "a pace of its own that does not rise with age" is withdrawn. After seed 109 I give it even odds.
