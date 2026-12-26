# What about the table changes with its age?

## The answer

**Nothing that goes with age alone brings the switch. "Ripe" means how far the clock has come.** Eleven of 32 seeds keep a table to the end of their log and do not switch, and there it hardly changes: over 20,000 updates its power gathers at the clock's own frequencies
along `q` by ×1.08 in the middle, against ×1.35 in the ten seeds before their switch, and along `c` by ×1.01 against ×1.11. The gathering goes with the growth of the clock's share, not with time. With time alone the rank along `x` rises, and those seeds stand all the same.

**The feed-forward layers 1 to 3 are enough for nearly all of it, but they do not hold it alone (a cause).** Those of a model 20,000 updates nearer to its switch cut the wait of a younger one from 26,000–33,000 to 9,000–15,000 updates in seven
seeds of seven, 80 to 101% of the way. Layers moved as far but no older leave it at 0.91 to 1.01 of itself, in five seeds. In ten seeds without a switch by 160,000, layers 50,000 updates older moved the clock's share as far as the clock itself had come in those 50,000
updates and no farther: 0.89 of it, whether that was a factor of 1.2 or of 7. No single layer is enough (one seed), and the older rest of the network with the younger layers goes 71 to 88% of the way as well.

**Seeds differ in pace (a reading, found after seeing the data).** The clock grows in proportion to its own share, and the rate, 0.14 to 2.35 over 17 seeds, stays about the same in a seed for tens of thousands of updates. With it the clock's share 2,000 updates
after any change that we made by hand tells the wait within a quarter in 39 of 43 changed models, with the common rate of the README in 19. But it is no law to tell a switch ahead: of three seeds foretold one went as said, one slower, and one switched after 18,000 updates in place of 38,000.
What sets the pace, and what in the weights holds the clock's share where it settles, is open.

## Words

*Switch*: the first report with 10% of the 500 hidden pairs right. *Wait*: updates from a model to its switch. *Table*: the part `pairs` of `spectral.rs`. *The clock's five*:
the strongest frequencies of the clock's shape, 11, 28, 10, 46, 41 in seed 107. *Clock's share*: `s = shape² / (shape² + table²)`. *`E`, `L`, `Y`*: the early model, the late one 20,000 updates
after it, the young one 20,000 before it. All runs are of the cohort `runs/why/cohort` (4 blocks, width 128, rate and decay 0.01, 2,048 windows, 500 of 9,409 pairs hidden).

| Seed | `E` | Wait of `E` | Wait of `L` | Pace |
| ---: | ---: | ---: | ---: | ---: |
| 103 | 130,000 | 30,250 | 10,250 | 0.28 |
| 107 | 110,000 | 25,750 | 5,750 | 0.79 |
| 112 | 70,000 | 31,500 (30,250 in the cohort) | 10,250 | 0.66 |
| 123 | 90,000 | 30,250 | 10,250 | 1.53 |
| 128 | 70,000 | 28,500 | 8,500 | 0.33 |
| 129 | 130,000 | 26,250 | 6,250 | 0.35 |
| 131 | 40,000 | 32,750 | 12,750 | 0.80 |

Each wait is one run with one order of the batches. Two orders gave 25,750 and 25,500 in seed 107 (review), and at most 500 apart in seed 4 (`capri_milli_mixed/README.md`). Every design was committed before its runs, and what came before it had been seen.

## 1. Reading the table

**Which stretch.** `course`: of each cohort seed the readings with at least 80% of the pairs trained on right and at least 5,000 updates before the switch; the last two of them 20,000 apart. Ten seeds switch (103 at 160,250, in a run on from the cohort) and have such a stretch, eleven keep a table to 160,000
without a switch: 101, 102, 104, 105, 109, 110, 114, 116, 117, 121, 125. The other eleven switch too soon after their table.

| Over the last 20,000 updates, median (lowest to highest) | Ten seeds that switch | Eleven that stand |
| --- | --- | --- |
| share of the power at the clock's five along `q` | ×1.35 (1.14–1.48) | ×1.08 (0.92–1.17) |
| along `c` | ×1.11 (1.07–1.17) | ×1.01 (0.99–1.06) |
| along `x`, at chance, 10.4% | ×1.02 (0.97–1.04) | ×1.01 (0.99–1.04) |
| rank of the unfolding by `x` | ×1.06 (0.98–1.43) | ×1.04 (0.95–1.07) |
| size | ×0.98 (0.94–1.20) | ×1.00 (0.95–1.02) |
| cosine with the table 10,000 before | −0.05 (−0.15 to 0.13) | −0.01 (−0.05 to 0.02) |
| clock's share | ×2.43 (1.80–5.71) | ×1.19 (1.06–1.56) |

Over the 21 seeds the gathering goes with the growth of the clock's share, rank correlation +0.85 along `q` and +0.80 along `c` (chance: beyond ±0.43 in one of twenty), and nothing else does: +0.35 for the rank, +0.10 along `x`, +0.09 for the size. With time alone the rank along `x` rises: ×1.3 to ×1.6 from 50,000 or 60,000 to 160,000 in seeds 105, 110, 114, 117 and 121.
The weights do not stand still in the eleven: their layers 1 to 3 go 0.32 to 0.79 of their own size in 20,000 updates (from 100,000), those of the six seeds of part 3 with `L` at hand 0.43 to 0.79.

What was foretold of the table before the switch, over nine seeds picked because they switch: ×1.5 along `x` and `c` (came 1.02 and 1.12), ×3 with all three frequencies among the five (1.77), a rank lower by 10% (6% higher), **failed**; a cosine with the table 10,000 before that rises by no more than 0.05 (−0.09), holds.
Tables of seed 107 10,000 apart correlate by 0.61–0.71, 20,000 apart by 0.51–0.59, 40,000 apart by 0.36, alike in every block of waves. Moved along with the answer the table correlates with itself by less than 0.024 (seeds 103, 107, 112). In seed 107 the last FFN writes 63–68% of it, over 113–123 of its 128 units.

**Which reading foretells the wait?** Rank correlation over the seeds with a table and no switch yet, those that never switch tied for last. Chance: the best of all readings with the waits dealt to the seeds at random, 2,000 draws, its median and what one draw in twenty exceeds.

| At update | Seeds, of them never | Clock's share | Best of 361 readings | Chance |
| ---: | ---: | ---: | --- | --- |
| 50,000 | 22, 7 | −0.89 | −0.92, units and waves tuned to the clock before the head | 0.60, 0.72 |
| 70,000 | 17, 9 | −0.69 | −0.85, the same | 0.68, 0.81 |
| 90,000 | 15, 10 | −0.56 | −0.80, functions of `x + c` alone in the last stream | 0.72, 0.81 |
| 100,000 | 18, 10 | −0.79 | −0.89, the table's share at the clock's five along `c` | 0.66, 0.79 |

No reading of the table is clearly better than the clock, the best at 90,000 is within chance, and at 90,000 and 100,000 the ranking mostly tells the seeds that switch from those that do not.

## 2. The pace of the clock's share

The law of `capri_milli_mixed/README.md`: `ln (s / (1 − s))` grows by `g s` a thousand updates, so that the share is at a half after `(1/s − 2 + ln ((1 − s) / s)) / g`. Solved for `g` between two readings, from a share of 0.03 on (`course`):

| Seed | From, to (thousands) | Whole | First half, second | Seed | From, to | Whole | First half, second |
| ---: | --- | ---: | --- | ---: | --- | ---: | --- |
| 110, stands | 50, 160 | 0.14 | 0.17, 0.13 | 112 | 60, 90 | 0.66 | 0.66, 0.65 |
| 102, stands | 100, 160 | 0.25 | 0.32, 0.19 | 107 | 100, 130 | 0.79 | 0.84, 0.77 |
| 103 | 60, 150 | 0.28 | 0.32, 0.25 | 131 | 30, 60 | 0.80 | 1.40, 0.50 |
| 109, stands | 90, 160 | 0.28 | 0.25, 0.29 | 111 | 40, 60 | 0.99 | 1.06, 0.92 |
| 128 | 30, 90 | 0.33 | 0.35, 0.31 | 119 | 40, 60 | 0.99 | 1.19, 0.80 |
| 129 | 70, 150 | 0.35 | 0.36, 0.33 | 123 | 100, 110 | 1.53 | |
| 116, stands | 130, 160 | 0.47 | 0.56, 0.42 | 126 | 50, 60 | 1.79 | |
| 124 | 20, 40 | 0.59 | 0.54, 0.63 | 106 | 70, 80 | 2.35 | |
| 125, stands | 150, 160 | 0.59 | | | | | |

The second half has 0.87 (0.36–1.17) of the pace of the first over 13 seeds, and the two rank the seeds alike, +0.88. So over these stretches the pace belongs to the seed and does not rise with age. The other six seeds that stand are below a share of 0.03 to the end. A seed stands
because its clock is small, or its pace low, or both; it is no other kind of seed. The third reading of each run, with the pace until then, tells the rest of the wait within a factor of 1.11 in the middle of nine seeds (1.01–1.91), the common pace of 0.63 within 1.43 (1.01–1.94). In slow seeds the law comes 5,000 to 7,000
updates late, as the pace doubles from a share of 0.2 on.

**The changed models of parts 3 to 6 follow the same law** (`settled`). Pace and lateness are taken from the untouched run of the seed alone; then the clock's share 2,000 updates after the change tells the wait:

| Seed | Changed models | Their waits | Foretold over true, median (range) | Rank correlation, share and wait |
| ---: | ---: | --- | --- | ---: |
| 107 | 24 | 2,500–29,750 | 1.07 (0.83–1.24) | −0.98 |
| 112 | 4 | 8,000–14,500 | 1.08 (0.95–1.12) | −1.00 |
| 123 | 5 | 4,000–33,750 | 0.86 (0.48–1.28) | −0.90 |
| 128 | 6 | 6,750–32,500 | 1.02 (0.74–1.10) | −0.94 |
| 129 | 4 | 3,250–32,250 | 1.06 (0.65–1.18) | −1.00 |

Off by more than a quarter are twice the way to `L` in 123 and 129 and the table moved by a symmetry in 123 and 128. So the changes made by hand moved the place on the road and hardly the pace. This agrees with the README, where a clock made larger by hand goes back within 4,000 updates: it is the share after that which counts.
It does not say what in the weights holds the share where it settles.

**Asked forward, the pace held in one seed of three.** Three seeds that stand at 160,000 went on, each foretold before its run:

| Seed, share, pace | Foretold by the pace of the seed | By the common pace | Came |
| --- | --- | --- | --- |
| 109, 0.084, 0.28 | 10% of the hidden pairs after 38,000 updates, 30,000 to 50,000 a hit | after 19,500 | after 18,000: **failed** |
| 110, 0.069, 0.14 | pace 0.09 to 0.21, no switch in 25,000, share near 0.09 | after 24,000 | 0.14, none, 0.089: holds |
| 102, 0.077, 0.25 | pace 0.17 to 0.38, no switch in 25,000, share near 0.13 | after 21,000 | 0.155, none, 0.105: **failed**, slower |

"A pace of its own" was to be withdrawn if 102 or 110 switched or went at more than 0.42; neither did. In 109 the pace must have more than doubled on the way. So the differences between the seeds last, and the time of a switch cannot be read off them.

## 3. Features made by hand

Seed 107 from 110,000. A *refit* trains 10,000 updates to give the model's own scores with one part changed, as `cause refit` does. The other changes are made in the weights. *Taken*: how much of the change asked for the refitted table has (`taken`).

| Change to the early model | Foretold if it is the age | Taken | Wait |
| --- | ---: | ---: | ---: |
| none; refit to its own scores | 20,000–29,000 | | 25,750; 27,500 |
| refit, the late table | 5,000–11,000: holds | 0.90 | **8,500** |
| refit, the table of 90,000 (review) | 22,000 or more: holds | 0.90 | 33,250 |
| refit, the five along `q` gathered beyond the late table, along `c` nearly as far (review) | below 14,000 | 0.64 | 27,250 |
| refit, all characters of `x` made alike in power; the strong ones stronger | below 15,000; above 35,000 | 0.47; 0.65 | 28,000; 26,500 |
| refit, late waves at the clock's five along `q` (28% of the power) | below 14,000 | 0.47 | 24,750 |
| refit, all other late waves along `q` (72%) | above 22,000 | 0.79 | **11,000** |
| refit, late waves at the clock's five along `c` (15%) | below 14,000 | 0.42 | 25,250 |
| refit, late waves at the clock's five along `x` (11%), the control | 25,400 | 0.32 | 27,250 |
| rows of the 97 numbers, the clock's five ×1.25; five others ×1.25 | below 15,000; 22,000–29,000 | | 25,750; 26,250 |
| refit, the late clock's shape | 24,000 or more expected: holds | | 25,250 |
| refit, waves of `x` at the clock's five asked for; at five others | below 20,000; 23,500 or more | | 26,750; 27,250 |
| waves of `x` louder in FFN 2, the clock's five; five others | 15,000–20,000; 23,000 or more | | 25,250; 25,750 |

**The gathering.** The two refits for the late waves at the clock's five do not test it. They left the share of the power there *below* that of the untouched model: 0.184 along `q` (untouched 0.199, asked 0.253, late 0.285) and 0.110 along `c` (0.127, 0.141, 0.151). The review's refit did gather the model's own table, to 0.322 along `q` and
0.143 along `c`, and it waits 27,250, as the refit to its own scores does. After 2,000 updates the share along `q` was back at 0.209. In seed 4 the README had the same answer for `q`.

**Which waves of the late table?** The parts were taken in unlike doses, so they cannot be set against each other. If each counts by its power times what was taken of it, 24,700 is due for the five along `q` and 15,500 for the others, and 24,750 and 11,000 came. That is too loose to say that the five carry less than their share.

The late model, which waits 5,750: rows at the clock's five ×0.8, 5,750 (foretold above 14,000), at five others 5,250; waves of `x` silent in FFN 2, 5,250 (foretold 9,000–15,000), at five others 5,500.
In seed 112 the rows ×1.25 give 29,750 with the clock's five and with five others, against 31,500. So all five guesses, characters, frequencies, rows, waves of `x` in two ways, **failed**, by at most 2,750 updates in seed 107.

**They all go back.** Percent of the variance of the waves of `x` at the clock's five that a line on the stream at `c` tells after FFN 2, at 0, 1,000, 2,000, 4,000 and 8,000 updates after the refit: own scores 22.3, 22.3, 22.5, 22.8, 23.6; late table 27.5, 29.1, 30.5, 32.4, 40.9; waves of `x` asked for 25.4, 23.9, 23.4, 23.5.
The late clock's shape goes 1.28, 1.10, 1.09, 1.08 in the first 4,000. So these were pushes. A lasting change was not tested. A refit also makes the weights larger, ×1.07 to ×1.21 for the model's own scores and ×1.12 to ×1.35 for the late table by group, which slows the steps.

**The rows held still** from 110,000 on: no switch by 170,000 (5.5% of the hidden pairs), foretold none by 160,000: holds. With the clock's five ×1.25 and held, 47,250, foretold within a quarter of 25,750: **failed**. The rows have to come along, but do not set the time.

## 4. Groups of weights

Waits of the early model with groups of another model of its seed put in, no refit. *Sibling*: a run from 10,000 updates before `E` with batch order 2001, and from `E` along its difference as far as `L` stands: as old as `E`.

| Seed | `E` | with FFNs 1–3 of `L` | of the sibling, as far | of `Y` | twice the way to `L` | `L` | `L` with FFNs 1–3 of `E` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 103 | 30,250 | **14,250** | 30,500 | | | 10,250 | 16,000 |
| 107 | 25,750 | **9,000** | 25,750 | 29,750 | 4,500 | 5,750 | 9,250 |
| 112 | 31,500 | **12,750** | 28,750 | | 8,000 | 10,250 | 14,500 |
| 123 | 30,250 | **10,000** | 28,000 | 28,750 | 4,000 | 10,250 | 12,750 |
| 128 | 28,500 | **11,500** | 26,750 | 32,500 | 6,750 | 8,500 | 12,750 |
| 129 | 26,250 | **8,750** | | 32,250 | 3,250 | 6,250 | 10,750 |
| 131 | 32,750 | **15,250** | | | | 12,750 | |

(Seeds 103 and 131, and the siblings of 103 and 107, are the review's. Late layers from a run with batch order 2001 give 8,750 in seed 107.) The ways are 0.43 to 0.55 of the weights' size, in seed 123 0.71 to 0.79.

- **Layers 1 to 3, a cause.** They carry 80 to 101% of what 20,000 updates do, seven seeds. The control of the same length waits 1.01, 1.00, 0.91, 0.93 and 0.94 of `E`, five seeds, foretold 0.8 to 1.25: holds. The layers of `Y` mix the shock with a real loss of progress and are no clean control.
- **The rest of the network, a cause.** By the last column it carries 71 to 88%, six seeds, so the two do not add up. The rest moved as far as that of `L` but no older waits 25,750, as untouched, in seed 107 (review). A second seed was planned and dropped.
- **Twice the way** beats a move of the same length without progress by 15,000 and 9,250 updates: that one waits 19,500 in seed 107 and 17,250 in 112 (review), so length alone takes off 6,250 and 14,250. That twice the way goes *past* `L` is therefore not shown.

What was foretold: late FFNs below 15,000 (107) and 17,000 (112), below 0.6 of `E` in 123, 128 and 129, young ones above 27,500 and 0.9: hold. No single layer below 17,000 in seed 107: holds, 20,000, 19,500, 17,500. `L` with the early FFNs above 15,000 (107) and 22,000 (112): **failed**, both; at 1 to 2 times `L` in the three others: holds. Twice the way 3,000–6,000 in 107, in all weights below 3,000: hold, 4,500 and 2,500.

**Inside the FFNs**, seed 107 only, by the clock's share 2,000 updates after the change (untouched 5.5%, all of the late FFNs 13.9%):

| Change | Foretold | Came | Change | Foretold | Came |
| --- | --- | ---: | --- | --- | ---: |
| ¼, ½, ¾ of the way to `L` | 6.5, 8.5, 11 | 6.1, 7.8, 11.2 | Up alone; Down alone | 8 each | 7.9; 7.6 |
| 1½ times, twice the way | above 16, above 18 | 21.3, 27.6 | half of the units; the other | 8 each | 7.4; 8.5 |
| `E` + its last 20,000 updates' move | 6.5–8 | 6.3, **below** | `E` ± the move of 70,000 to 90,000 | above 6; below 5 | 5.7; 6.0, **failed** |

**A steady drift is no candidate for the slow thing.** The cosine of a move over 10,000 updates with the next one in layers 1 to 3 is +0.08 to +0.34 in seeds 103, 107 and 112, but −0.01 to +0.03 in 106 and −0.14 to +0.09 in 123 from 80,000 on, whose late layers work all the same. Seed 117, whose clock does not move, drifts as steadily (+0.10 to +0.32, moves of 20,000 updates). The rows are as steady or steadier (+0.11 to +0.25 in 107, +0.29 to +0.37 in 112).
Nor does it lie in one kind of directions of the stream (`roads`, seeds 103 and 107).

**A model made without `L`.** Eight orders of the batches from `E` of seed 107 for 8,000 updates; the mean moves of four and four have the cosine 0.84–0.87. The mean waits 17,750 (foretold 17,750), `E` with twice the mean move 14,750 and three times 12,000 (foretold 9,750 and below 5,000, **failed**), a move as long without the
common part 18,500 (foretold 22,000 or more, **failed**). The double move beats the senseless one by 3,750 in one run, which is no proof that a road can be walked by hand.

## 5. Older layers in seeds that stand still

The design and what it foretells were written before the runs, when the own progress was known. Of the twelve cohort seeds without a switch in their log the ten that know 80% of the pairs trained on at 100,000. `E` is 100,000 and gets the FFNs 1 to 3 of 150,000. After 10,000 updates `s` is read as `ln (s / (1 − s))`: the *gain* is over the cohort's own
model of 110,000, on the same batches, and the *own progress* is from 110,000 to 160,000. Two orders of the batches differ by 0.02 to 0.07 in it (review's siblings, four seeds).

| Seed | Share at 110,000 | with the older layers | at 160,000 | Own progress | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 117 | 0.0039 | 0.0050 | 0.0047 | 0.18 | 0.24 |
| 110 | 0.0515 | 0.0729 | 0.0690 | 0.31 | 0.37 |
| 114 | 0.0142 | 0.0185 | 0.0205 | 0.38 | 0.27 |
| 105 | 0.0175 | 0.0277 | 0.0258 | 0.40 | 0.47 |
| 102 | 0.0410 | 0.0685 | 0.0767 | 0.66 | 0.54 |
| 121 | 0.0028 | 0.0056 | 0.0065 | 0.84 | 0.69 |
| 109 | 0.0360 | 0.0907 | 0.0840 | 0.90 | 0.98 |
| 125 | 0.0187 | 0.0407 | 0.0465 | 0.94 | 0.80 |
| 116 | 0.0252 | 0.0596 | 0.0679 | 1.04 | 0.90 |
| 103 | 0.0611 | 0.2933 | 0.3222 | 1.99 | 1.85 |

| Foretold if the layers hold how far the clock has come | Came |
| --- | --- |
| slope of the gain on the own progress 0.5 to 1 | 0.89, and 0.81 without 103; at no progress 0.03 and 0.08 |
| rank correlation 0.7 or more (chance: above 0.56 in one of twenty) | 0.95 |
| gain below 0.45 in each of 117, 110, 114 and 105 | 0.24, 0.37, 0.27, 0.47: **failed**, by 105 |
| no switch in 117, 121 and 110 within 20,000 | none; at most 1% of the hidden pairs right |

All ten moves are 50,000 updates long and 0.57 to 0.88 of the weights' size, so neither the time nor the length of the move gives the gain. "Older" was the wrong word for these layers. What this cannot tell is the table from the clock: the layers carry both.

## 6. The table moved by a symmetry

`(x, c, q) → (x, c + 31, q + 31)` keeps every clock, every character of `x` and the power of every wave, and makes another table (cosine 0.12–0.13 with the first). Seed 107, the early model refitted with its own table so moved, or the late one: foretold "alike" if
only the pull to the late weights counts, the late one at most 0.6 of the other if the age is in what the symmetry keeps. **They waited alike, 13,500 and 13,000**, and both half of the 27,500 of the refit to its own scores.

It does not decide the question. The refit took 0.71 and 0.72 of the change and did not keep the power of the waves: the share at the clock's five along `q` came out at 0.239 with the early table (asked 0.199) and at 0.313 with the late one (asked 0.271). And training did not keep the table: the cosine with the moved one goes 0.74, 0.19 in 2,000 updates, that with the *old* one comes back from 0.27 to 0.53.
What is left is that this shock shortens the wait. My next guess, that a table torn and written anew is worth many updates whatever it says, had the rule: at most 0.65 of the untouched wait in each of three seeds, and above 0.85 in any one means it was a matter of seed 107.

| Seed | Untouched | Refit, own table moved | Ratio | Clock's share untouched, and 2,000 after the refit |
| ---: | ---: | ---: | ---: | ---: |
| 112 | 31,500 | 12,500 | 0.40 | 4.8%, 11.8% |
| 123 | 30,250 | 33,750 | 1.12 | 2.3%, 5.1% |
| 128 | 28,500 (28,750 refitted to its own scores: holds) | 17,750 | 0.62 | 9.2%, 17.0% |

**Failed**, by seed 123. Any foreign table is not enough either: that of 90,000 in seed 107 puts the switch off (part 3).

## What the review changed

Every objection was checked with the track's own program, which now has `course`, `taken`, `settled`, the chance level in `foretell` and the way in `weights`. All were found right.

- **Withdrawn:** "with age the table gathers". The nine seeds had been picked because they switch. The seeds that stand do not gather (part 1). Also "the slow thing is a steady drift", and that the rewriting does not slow.
- **Withdrawn:** that two of the refits tested the gathering, and that the clock's five carry less than the bulk of the waves. What a refit took had not been checked (part 3).
- **Narrowed:** the late layers are now set against layers moved as far, not against younger ones; the first half of "past the late model" stays, the second does not (part 4).
- **Added:** older layers in ten seeds that stand still, the control of the same length in seeds 112, 123 and 128, the pace, the chance level of every row of the ranking.
- **Put otherwise than by the review:** its decisive test was to see whether the switch comes nearer in a seed that stands. That cannot be seen, as the wait of the older model itself is unknown there; the clock's share can, and it says how much nearer. And the seeds that stand are not another kind: by their share and their pace they are slow ones, and 109 switched soon after its log ended (part 2).
- **The budget:** the card did 1,545,750 updates for the first version, not 1,521,750, so 45,750 over. The correction took 297,250 of 300,000.

## Limits

- One order of the batches a wait; one seed for the features and the inside of the layers. Seven seeds for the late layers, five for the control of the same length, one for that of the rest.
- The pace was found after the data had been seen, failed in two of its three forward tests, and 24 of the 43 changed models that follow it are of seed 107. The law is that of the README, only its number is now one of the seed.
- A graft says that these weights carry the clock's progress, not which property of them does. A refit to a table asks for the weights that make it.
- For hypothesis G, the loop: growth in proportion to the clock's own share is what a loop gives, and so is a table that changes only where the clock grows. But a clock's shape put in by hand did not stay, and the clock was not taken out of the loss here. That is the track `feedback-loop`.
- Drawn up but not run: rows of seeds 8, 106 and 111, characters dealt anew, the waves of `x` taken from the late stream, attention and rows alone as grafts, the control for the rest of the network in 112, whose updates went to the forward tests.

## Commands

In `experiments/capri_milli_mixed`, runs in `runs/why/table-ripening/sSEED/LABEL` with `command.txt`, `commit.txt` and logs, the review's in `review/`, all readings in `readings/`. All but `refit` and `recipe` run on the processor.

```
P="target/release/capri-milli-mixed"; C=runs/why/cohort/s107; F=ffn1,ffn2,ffn3; R=runs/why/table-ripening; T=$R/tables
$P why table-ripening read $C $R/readings/s107.jsonl 8 20000 30000 ...   # every 10,000 to 160,000, all 32 seeds; the recorded seeds 0 to 9 at 50,000, 100,000 and 150,000
$P why table-ripening course 20000 $R/readings/s107.jsonl $C/train.log ...  # parts 1 and 2, a pair for each seed; 103 with its log and that of review/s103-early behind it
$P why table-ripening foretell 50000 0.8 $R/readings/s107.jsonl $C/train.log ...
$P why table-ripening settled $R/readings/s107.jsonl $C/train.log 110000 $R/readings/after-107-late-2000.jsonl $R/s107/late/run-107.log 110000 ...
$P why table-ripening forge $T/NEW.f32 11,28,10,46,41 $T/OWN.f32 even 1 0   # or take, times, clock, quotient, shift 31@$C TABLE
$P why table-ripening refit $C 110000 OUT $T/OWN.f32 $T/NEW.f32        # part 3; without tables the control
$P why table-ripening taken 11,28,10,46,41 $T/OWN.f32 $T/NEW.f32 OUT:110000
$P why table-ripening blend OUT $C:110000 1 $C:130000 $C:110000 $F     # part 4; 2 for twice the way; up1, half0-ffn1, ...
$P why table-ripening average OUT DIR:UPDATE...                        # `rows`, `voice`, `weights`, `roads`, `compare` as in the source
$P recipe --trainer fused --layers 4 --batch 2048 --epochs 2000 --rate 1e-2 --decay 1e-2 --seed 107 --hide-pairs 500 --from OUT:110000 --order 107 --stop-at 150000
```

`cargo test --release table_ripening`: 21 tests, each measuring program on a case with a known answer.
