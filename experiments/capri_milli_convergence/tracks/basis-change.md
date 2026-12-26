# Which part turns characters of x into waves of x + c, and how? The track `basis-change`

`x = a / b`. A *wave* is `ψ_j(v) = exp(2πi j v / 97)`, a *character* `χ_k(v) = exp(2πi k log v / 96)`, 48 pairs of each. Finals: seeds 0 to 9 at update 441,047. Cohort: fresh seeds at 160,000.

## Answer

**No part turns one basis into the other: the network goes through the values of `x`.**

1. **Two nonlinear parts at `c` make the waves of `x`, together**: the SiLU of feed-forward 3 and the softmax of attention 4. Both made linear leave 15 to 33% of the waves in six finals (in seed 1 the SiLU of
   feed-forward 3 at `b` does most of it). A unit there answers to 5 to 17 of the 97 values; a wave or a character would be 65. Its column of Down holds the waves of those values. In seed 1 every value has a unit
   of its own, and exchanging the columns of two units exchanges the answers of the two values (90%; all other values stay 100% right).
2. **It works from any names.** A new block 4 behind the finished blocks 1 to 3 gets half of the hidden pairs after 450 updates (median of ten; 350 to 1,100), and with the 97 values of `x` renamed at random after 975, of `c` after
   1,000; with the answer renamed 7 of 10 networks get there. So what stands in front of it is `x` and `c` by value, and the block finds waves by itself, whatever the names.
3. **Three of ten finals never held `x` in few characters.** They lean to three waves at `b` from the first two blocks on. Characters are one road to `x`, not a step that the waves need.
4. **Formula.** The last units read one wave of `x` and the same one of `c` and bend their sum: `S(q) = Σ_j Re[G_j e^{iω_j (q − x − c)}]`, `G_j = Σ_u s_u A_uj B_uj D_uj e^{i(δ − φ − θ)} / (2ρ)`, from the weights with
   nothing fitted to the scores. It gives **85% of the scores [79 to 95]** in the seven code networks, 48% [35 to 52] in the three wave networks, 68% [47 to 76] in twelve of the cohort, and all pairs right in all.
5. **Why it is late.** At the table stage a new block 4 gets at most 1.4% of the hidden pairs (0 of 10 networks). With the front's own table taken out of the state at `c` it gets 67 to 94% (10 of 10), and
   with other pairs' table dealt at random in its place 8 to 41%. Put into a finished front the table leaves 54% where the dealt one leaves 89% (lower in 9 of 9). The front's table, not a missing `x`, keeps
   such a block from the clock.

## Design

- **Parts, on the processor in FP32**, exact means over all 903,264 triples, changed networks on 6 drawn `b` for each `x` and all `c`. One thing is changed at a time. *Softmax held*: its means, 12 numbers. *SiLU by lines*, *by
  parabolas*: each unit's least-squares fit. Control of the same size, *dealt*: each triple gets the variation of another one.
- *Used waves*: the fewest with 90% of the wave power of the last units' functions of `x` and `c`, each unit by its part in the scores. *Waves*: how much of the used waves of `x` a change upstream leaves, 100 = untouched.
- *Values in use* of a unit: `97 (Σf²)² / (97 Σf⁴)` of its function of `x`: 1 for one value, 32 for random numbers, 65 for a wave or a character. *A unit of its own*: one that has half its power at that value.
- *Share of the scores*: `1 − |S − F|² / |S|²`, `S` the scores less each triple's mean.
- **A new last block**: the table's rows, blocks 1 to 3 and all offsets held, block 4 drawn anew and trained alone, rate 0.01, 5,000 updates, the seed's own half. Targets: the task; `5x + c`; `π(x) + c`; `x + π(c)`; `π(x + c)`,
  `π` a random permutation. Control: everything before block 4 untrained. Some runs on the card, some on the processor with the same batches (same crossings, 800 and 1,200, in the pair of runs done on both).
- **The front's table**: the state at `c` before block 4, in the mean over `b`, is `m + f(x) + g(c) + i(x, c)`. *Additive*: `i` taken away. *Dealt*: `i` of a random pair for each triple.
- **Written when.** Predictions 1 to 9 before any program; 10 to 15 after looking at seeds 0 and 1, for seeds 2 to 9; 16 to 19 after the finals; 20 to 27 one after another, each before its runs. The split into two kinds,
  the measures *values in use* and *waves*, and the experiments on the front were chosen after seeing data. Seeds 0 and 1 are in all ranges.
- **Known answers** (15 tests): the pass against the reference in binary64; a wave is flat over characters; a character is one character; units that square give the closed form exactly; the processor's gradient against
  slopes of the reference loss. A measure "share of the used waves given back" failed its own test and was dropped.

## Numbers

**Finals.** Code networks 0, 1, 3, 4, 6, 8, 9; wave networks 2, 5, 7.

| | 0 | 1 | 3 | 4 | 6 | 8 | 9 | 2 | 5 | 7 |
|---|---|---|---|---|---|---|---|---|---|---|
| waves used | 8 | 8 | 8 | 9 | 9 | 13 | 9 | 3 | 3 | 3 |
| fewest characters for 90% of `x`, any state at `b` | 1 | 1 | 2 | 4 | 2 | 2 | 2 | 18 | 38 | 27 |
| used waves of `x` at `c` written by feed-forward 3, % | 43 | 0 | 48 | 46 | 37 | 25 | 69 | 0 | 0 | 0 |
| the same by attention 4, % | 40 | 95 | 20 | 39 | 42 | 60 | 7 | 100 | 100 | 98 |
| waves left: softmax 4 held | 57 | 103 | 77 | 55 | 53 | 31 | 77 | 84 | 106 | 104 |
| waves left: SiLU 3 at `c` by lines | 46 | 99 | 51 | 40 | 38 | 46 | 24 | 100 | 101 | 100 |
| waves left: both | 20 | 101 | 33 | 18 | 17 | 15 | 17 | 84 | 107 | 104 |
| waves left: both, and SiLU 3 at `b` by lines | 15 | 30 | 32 | 14 | 17 | 12 | 17 | 54 | 34 | 39 |
| right: softmax 4 held / SiLU 3 at `c` by lines | 98/93 | 100/100 | 100/91 | 98/82 | 87/74 | 41/78 | 100/56 | 93/100 | 95/100 | 99/100 |
| right: both, and both dealt | 41/16 | 100/96 | 67/23 | 35/12 | 23/12 | 12/9 | 29/4 | 93/85 | 95/73 | 99/77 |
| values in use, units of feed-forward 3 at `c` (seed 1 and the wave networks: at `b`) | 9 | 1.3 | 17 | 7 | 13 | 15 | 5 | 26 | 25 | 11 |
| share of the scores: a function of `q − x − c` alone, the best clock | 97 | 98 | 96 | 97 | 95 | 94 | 96 | 96 | 93 | 86 |
| share of the scores: the closed form | 94 | 79 | 95 | 85 | 88 | 84 | 81 | 48 | 52 | 35 |

- The dealt parts leave the same waves as the linear ones (15 to 33): what makes waves is that the bend depends on `x`. In the wave networks no single part does: linear blocks 2 and 3 at `b` leave 4 to 11 of 100, right 3%.
- Softmax 4 is a switch: the weight on `b` moves by up to 0.48, and in most heads 98 to 99.9% of that is a function of `x` alone, near no single wave (4 to 47%) and no single character (4 to 75%).
- What the units of feed-forward 3 read at `c` is a function of `x` alone for 68 to 92%, of `c` alone for 7 to 32%, and of neither for at most 2.3% (code networks). Each fires at a third to a half of the values of `x`.
- How many units: 62 to 97 units write 90% of what feed-forward 3 says of `x` at `c` (six code networks), 71 to 107 of 128 for 90% of the waves. Of the last units the best 75 to 120 keep 99% right; as many drawn at
  random keep 55 to 99.7%. So the change is spread over most of the block; there is no small circuit.
- The last units: 99.6% of their input is a function of `(x, c)`, 97.6% one of `x` plus one of `c`; reading only that, or only the used waves, or one wave each, leaves 100% right in the code networks (73 to 99% in the wave
  networks). By lines 0.1 to 4% right (dealt 1 to 2%), by parabolas 100% in the code networks: they square.
- The columns of Down exchanged, 12 pairs of values: seed 1, 90% of the answers go to the other value, 6% stay. Networks where units answer to more values: seed 3 16% and 66%, cohort 100, 108, 124, 106, 119, 112, 118:
  28, 17, 29, 6, 1, 0, 0% and 33, 37, 47, 83, 78, 96, 98%. Everywhere at least 99.8% of the other values stay right. So a table with one row for each value was shown in one network; elsewhere the units share values.

**Cohort**, 14 networks. Code: 100, 106, 107, 108, 111, 112, 113, 118, 119, 120, 123, 124: waves used 6 to 11; both parts linear leave 13 to 62 of 100 (median 23), right 12 to 54%; closed form 47 to 76%, best clock 62 to 78%. Wave:
115, 122 (97 and 98% of the hidden pairs): 4 waves, closed form 36 and 45%.

**A new last block, hidden pairs.** First report with half of them right, and their share at the end, median [range].

| front | target | code networks (7) | wave networks (3) |
|---|---|---|---|
| finished | `x + c` | 500 [350, 1,100]; 100% [92, 100] | 450 [400, 450]; 99.9% [98.7, 100] |
| finished | `5x + c` | 650 [500, 1,350]; 99% [78, 100] | 1,700 [1,200, 3,400]; 94% [71, 99] |
| finished | `π(x) + c` | 650 [600, 1,300]; 99.7% [87, 100] | 1,750 [1,150, 2,150]; 85% [81, 96] |
| finished | `x + π(c)` | 1,200 [750, 3,650]; 85% [51, 99] | 1,000 [950, 1,000]; 94% [91, 98] |
| finished | `π(x + c)` | half in 4 of 7; 49% [15, 96] | 1,150 [850, 1,450]; 96% [93, 98] |
| untrained | `x + c` | never; best of any report 1.4% | never; 1.4% |

| front, ten networks of the table stage | seen | other held-out | hidden |
|---|---|---|---|
| as it is | 97% [69, 99] | 95% [65, 99] | 1.2% [0.5, 1.4] |
| additive | 99% [97, 100] | 98% [96, 99.7] | **83% [67, 94]** |
| dealt | 58% [29, 74] | 55% [27, 71] | 21% [8, 41] |

- The state at `c` before block 4 names `x` (nearest mean of the 97) for at least 97.6% of all pairs `(a, b)` in 8 of these 10 networks (56% and 7% in the others): `x` is there. `i(x, c)` holds 34 to 58%
  of its variance over `(x, c)`, in five finals 1 to 6%.
- The table of the table stage put into the finished front of the same run, at half of the variance: the new block 4 ends with 54% [31, 87] of the hidden pairs, against 89% [55, 99] with the dealt one,
  below it in 9 of 9; of the other held-out triples it has 99.8% [84, 99.9] against 92% [63, 99].
- **What must change for the switch**, six networks 9,000 to 25,000 updates before it, trained on for 35,000 with a part held. Nothing held: 6 of 6 pass half. The table's rows held: 3 of 6, later. Blocks 1 to 3 held: 0 of 6, at most 2.1%. Block 4
  held: 0 of 6, at most 4.0%.

## Predictions and what came

Shortened here; the full wording of each is in this file's history, in a commit before its runs. Blind (1 to 9, for finals 0 to 9):

1. *Waves need fewer than characters to hold 90% of `x` at `c` first after a write of block 4 in at least 7 of 10; attention 4 brings at least 60% of the wave part (median).* **Half**: 10 of 10; median 51%.
2. *Softmax 4 held: at least 95% right in 8 of 10. Norm held: at least 99% in all. So attention 4 is a linear map.* **Failed**: 6 of 10 (41% in seed 8); norm 9 of 10 (seed 7: 86%). It is a switch.
3. *Last units by lines at most 5% right in all; by parabolas at least 95% in 8 of 10; `m + f(x) + g(c)` at least 99% in 8 of 10; its used waves alone at least 99% in 8 of 10.* **Held**: 10, 8, 10 and 8 of 10.
4. *The median unit has at least 85% of its function of `x` in one wave; at least 80% of the units have the largest wave of `c` at the same one.* **Held** in the median: 90% [74, 96] and, by weight, 99% [88, 100].
5. *99% right takes 40 to 100 of the 128 last units; as many at random leave at most 50%.* **Half**: 8 of 10 (110 and 120 in seeds 8 and 9); random ones leave 75% [25, 99.7].
6. *With characters taken out in front of block 4, the formula of a linear lookup gives the share right within 10 points in three quarters of the cases; the 24 weakest cost at least half as much as the 24 strongest; without
   the used waves at most 5% right, without all others at least 95%.* **Failed**: 29 of 60 cases; the weakest cost nothing in most (97% right against 36%); 52% [6, 87] right without the used waves, 99.6% [66, 100]
   without the others. The softmax remakes the waves: with attention 4 linear 7% [2, 25] are right without them.
7. *Block 4 anew: (i) 99% of the hidden pairs within 30,000 updates in 7 of 8; (ii) renamed `x` in at most twice the updates (median); (iii) never with everything before it untrained.* **Not
   decided** for (i): 7 of 10 within 5,000 updates, and no run was longer. (ii) **failed**: only 5 of 10 had 99% by then. (iii) **held**.
8. *The scores through SiLU and Down from the used waves: at least 90% (median); a sum of clocks over them at least 80%.* **Half**: 73% [42, 85]; 89% [35, 97], in the wave networks 35 to 60%.
9. *Feed-forward 3 linear at `b` leaves at most 50% right in 6 of 10; all three at most 5% in all.* **Failed** by one: 5 of 10; all three were run in seed 0 alone (5.2%), blocks 2 and 3 in all: 3 to 100% right.

After seeds 0 and 1, for seeds 2 to 9 and in the same words for the cohort (the count there is of the twelve code networks):

10. *The used waves first have twice their share by chance after feed-forward 3 or attention 4, in 7 of 8.* **Failed**: 4 of 8; cohort 11 of 12.
11. *Units of feed-forward 3, at the position with the fewer: at most 15 values in use, in 7 of 8; of feed-forward 1 at `b` at least 40.* **Half**: 7 of 8 as worded, but
    only 5 of 8 at the position that carries the waves; 3 of 8; cohort 10 and 7 of 12.
12. *SiLU 3 by lines at `b` and `c` with softmax 4 held leaves at most 40 of 100 waves, in 7 of 8; softmax 4 held alone at least 90% right in 7 of 8.* **Half**: 7 of 8 and 6 of 8; cohort 10 and 7 of 12.
13. *Where 48 values have a unit of their own, exchanged columns put at least 70% of the answers on each other's, and 98% of the others stay right.* **Failed**: no such final among 2 to 9; five in the cohort, 0 to 29%; the
    others stayed right in all.
14. *Last units: parabolas at least 99%, used waves at least 99%, lines at most 5% right; the fewest for 99% between 60 and 100; in all.* **Failed** by the wave networks and by seeds 8 and 9; cohort 12, 12, 10 and 9 of 12.
15. *The closed form gives at least 70% of the scores in 7 of 8, 85% up to one factor.* **Failed**: 5 and 4 of 8; cohort 4 and 0 of 12.

After all finals:

16. *Block 4 anew, 90% of the hidden pairs: the task within 2,000 updates in all ten; renamed and `5x + c` in the code networks within twice that time (medians), in the wave networks three times as long or never; untrained
    front never above 5%.* **Half**: 9 of 10 (seed 8: 3,950); the rest held: 600 for the task, 750 and 950; waves 2,300, never, never and 1,800, never, 3,700 against 500, 600, 550; at most 1.4%.
17. *Blocks 3 and 4 anew, seven code networks, 20,000 updates: the task in 5 of 7; renamed `x` within twice the time.* **Held**: 7 of 7, median 600; renamed 7 of 7, median 650.
18. *At the table stage the new block 4 gets half of the hidden pairs in half of the networks; the whole network trained on stays under 5%.* **Failed**: 0 of 10, at most 1.4%; the second part held (at most 1.8%).
19. *Cohort networks with a table stage: at least 6 waves used, and 1 to 9 characters for `x` somewhere at `b`.* **Held**: 10 of 10.
20. *With `c` renamed the new block 4 gets at most 10% of the hidden pairs in all ten.* **Failed**: at least 51% in all ten.
21. *From the table stage on, half of the hidden pairs within 35,000 updates: nothing held at least 5 of 6; the rows held at most 1; block 4 held at most 2; blocks 1 to 3 held at least 4.* **Half**: 6, 3, 0 and 0 of 6.
22. *With the answer renamed at most 10% of the hidden pairs in 8 of 10.* **Failed**: at least 15% in all ten, at least half in 7.
23. *The two kinds are the two roads: of 115, 120, 122, without a table stage, at least 2 are wave networks; 119, 123, 124, with one, are code networks.* **Held**: 115 and 122; all three. Of the finals 2, 5 and 7, not 1.
24. **Void**: it took the hidden pairs for pairs `(a, b)`; they are pairs `(x, c)`.
25. *The front of the table stage made additive: half of the hidden pairs in at least 7 of 10; dealt, in at least 5 of 10.* **Half**: 10 of 10; dealt 0 of 10 (8 to 41%), as it costs the other held-out triples as much.
26. *The table put into the finished front: at most 10% of the hidden pairs in 7 of 9; dealt, at least half in 6 of 9.* **Half**: 3 of 9, 7 of 9. The table held 67 to 80% of the variance in the finals and 18 to 28% in the cohort.
27. *The same at half of the variance: less than half as many hidden pairs as with the dealt table, in 7 of 9.* **Failed**: 1 of 9; the share is 0.44 to 0.88 of the dealt one's (median 0.61).

## Limits

- *Cause*: what a held, linear, exchanged, added or removed part does, against its dealt control. *Reading*: values in use, waves by part, the kinds. The closed form is derived; its share is measured.
- Down as a table with one row for each value is shown by exchange in one network of ten. Elsewhere it rests on the units' few values and on the renamed targets, and the exchange moves few answers.
- In the wave networks the change of basis has no place: it is spread over the units at `b` of blocks 1 to 3, and half of the scores or more is outside the closed form, much of it
  in harmonics of the three waves.
- The front was changed in front of a *new* block 4. That the table in it also delays the old block 4 is not shown; that both must change is (21).
- A dealt table is noise and costs held-out triples too; compare hidden with other held-out triples in each row.
- One recipe, `p = 97`, 500 hidden pairs. Runs on the processor hold weights in FP32, those on the card compute in BF16. Seed 9's run on the task was cut at 2,750 of 5,000 updates, all pairs right.

## Commands

From `experiments/capri_milli_mixed`, runs in `runs/why/basis-change/` with their commands and commits. `F` is a final's directory. About 1,168,500 updates on the card, 5,000 of them by mistake outside its queue.

    why basis-change parts F 441047 --out FILE.json              # one network taken apart, 2 minutes on 6 threads
    why basis-change table FILE.json...                          # median [range] and each network's number
    why basis-change named F 441047                              # does the state name x, after each write
    why basis-change relearn F 441047 --redraw from-4 --hold before-4 --target task|multiplied|renamed|renamed-shift|renamed-answer --updates 5000 --report 50
    ... --processor 6 [--front additive|dealt|with-table|with-dealt --table 50000 --table-share 0.5]
    why basis-change relearn F 100000 --redraw nothing --hold rows|under-4|block-4 --updates 35000

## After the review: design and predictions, written before the runs

A reviewer took the track apart (`runs/why/basis-change/review/`). What decides between the old answer and its objections, each with my
guess. Code networks: finals 0, 3, 4, 6, 8, 9 and the cohort's 126, 127, 128, 130, 131, which the first study never opened (eleven; seed 1 apart).
Wave networks: 2, 5, 7, 115, 122.

- **What a unit reads** (`why basis-change features`). The units of feed-forward 3 at `c` read `m + F(x) + g(c)`, `F` in place of the unit's own function `f`
  of `x`: nothing; its `K` best characters (1, 3, 6); all but those three; its three best waves; three characters drawn for each unit, and six random directions,
  both brought to the power of the three best characters. The value at `x = 0`, where a character is 0, is kept in all. *Gain*: the used waves of `x` in the last units'
  inputs, 0 with `F = 0`, 100 with `F = f`. The same for the softmax of attention 4, by its log-odds against `c`.
28. Three best characters: gain at least 50 (median of eleven) and at least 40 in 8 of 11; drawn characters and random directions at most 15 (median); three best waves at most 40.
29. Softmax 4 reading three best characters of each log-odds: gain at least 50 (median).
30. In the twelve code networks of the cohort the pair one block earlier (softmax 3 held, SiLU 2 at `c` by lines) leaves fewer waves than the pair the study named in at most 5 of 12.
31. Characters taken out of `x` at `b`, the four best, after the write where `x` needs the fewest: at most 20% right in 9 of 11 code networks, at least 60% in 4 of 5 wave networks; there after
    attention 1 at least 80% in 4 of 5. Control: what is taken, of another value of `x`.
- **What a new block finds by itself.** *Fair control*: the trained rows kept, blocks 1 to 3 drawn anew and held, for the five finals that the reviewer did not run. *All renamed*: `ρ(π(x) + σ(c))`, three
  permutations, so that the waves in the held rows serve neither `x`, `c` nor the answer.
32. Fair control: at most 2% of the hidden pairs and 5% of the other held-out triples in 5 of 5.
33. All renamed: half of the hidden pairs within 5,000 updates in at most 2 of 10.
- **The table in the front and the old block 4**, front held, 5,000 updates, on the ten networks of the table stage.
34. As it is at most 3% of the hidden pairs in all ten; additive at least half in 8 of 10; dealt less than half in 8 of 10.
- **The same in ordinary training**: every weight trains, and what block 4 reads at `c` has the front's own `i(x, c)` taken out, worked out anew every 100 updates from all triples; the gradient passes as if nothing were
  added. *Dealt*: `i` of a random pair in its place. The six networks of prediction 21, 10,000 updates, where with nothing changed half of the hidden pairs came after 12,000 to 28,000. Asked with the change and without it.
  Known answers: with a table of zeros the run is the old one bit for bit; with the front held it does what the processor did.
35. Additive: half of the hidden pairs within 5,000 updates in 5 of 6, asked with the change; without it, at 10,000, half in 4 of 6. Dealt: none by 10,000 in 4 of 6, and later than additive in 6 of 6.
36. If the card's budget lasts: `i` added once more, networks 0, 100, 108: half of the hidden pairs later than 1.25 times the time with nothing changed, in 3 of 3; not so with `i` of random pairs added.
- **When the front's table goes** (a reading): the share of `i` in the variance of the state at `c` before block 4, every 250 updates in two runs with nothing changed, and at the saved updates of ten networks of the cohort.
37. When half of the hidden pairs are right, `i` still has at least 60% of the share it began with, in 2 of 2: the front's table goes after the switch and not before it.
38. Feed-forward 3 writes at least half of `i` at the table stage in 8 of 10.
39. *Written after the first four runs of 35*, where network 0 passed half after 1,500 updates with its table taken out and after 1,000 with a dealt one: both arms take the
    table away, so the dealt one is no control. The control of the same size is the table added once more, `+i` against `−i`: it disturbs block 4 as much and leaves it all of its table. For networks 106, 107 and 8 too, 10,000
    updates: half of the hidden pairs in none of the six by the time the additive arm has it in all, and in none of these three by 10,000.
40. The own table kept and that of a random pair added (networks 0, 100, 108, 10,000 updates): half of the hidden pairs later than in the additive arm and earlier than with nothing changed, in 3 of 3: noise on the table makes it worth less.
41. *Written after the first runs of 36, 39 and 40* (network 0 with its table twice: 2.6% of the hidden pairs at 15,000; with a dealt one added to its own: half after 2,500). Taking the table out, or dealing one
    over it, also throws the network back (54% of the seen triples right at 250 updates), the table twice does not. So the harm alone might bring the clock. Control: more harm and the table left in the front, block 4
    drawn anew and every weight trained, 6,000 updates, six networks: half of the hidden pairs in none by the time the additive arm has it, and in at most 1 of 6 by 6,000. To stay in the budget the dealt arm of 35 runs
    5,000 updates in networks 107, 108 and 8.
