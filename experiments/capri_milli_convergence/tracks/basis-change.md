# Which part turns characters of x into waves of x + c, and how? The track `basis-change`

`x = a / b`. A *wave* is `ψ_j(v) = exp(2πi j v / 97)`, a *character* `χ_k(v) = exp(2πi k log v / 96)`, 48 pairs of each. Finals: seeds 0 to 9 at update 441,047. Cohort: fresh seeds at 160,000. This page is as corrected after a
review; what the review changed stands in a section of its own.

## Answer

1. **No single part does it. Bends at `c` do, and what they bend is a mix of a few characters** (23 code networks: 6 finals, 17 of the cohort). Each unit of feed-forward 3 reads some six characters of `x` [3 to 27 for 90%] and a
   function of `c`. SiLU spreads that over 22 characters [6 to 35], and Down adds up 87 units [41 to 97] so that only the few used waves are left. A unit left with its six best characters still makes 82% [0 to 99] of the waves that its
   reading of `x` makes, with its three best 38%, without those three 8%; three drawn characters, six random directions or its three best waves give nothing (−1, 2, 0). The softmax of attention 4 bends too, but reads `x` more broadly
   (23 characters; six best 59%, drawn ones 20%).
2. **These two are the last links of a chain, not the place.** Both made linear leave 20% [10 to 62] of the waves while the state still names `x` (99.7% of pairs, median). The same pair one block earlier leaves fewer in 12 of the 23.
3. **It is not in general a lookup by the value of `x`.** That holds for seed 1 alone: each value has a unit of its own, and exchanging two columns of Down exchanges the answers (97%, all values tried). In twelve other networks the
   exchange moves 0 to 28% of them.
4. **Not every network goes by characters.** In finals 2, 5, 7 and cohort 115, 122 `x` at `b` needs 20 or more characters wherever it holds 1% of the state, in the 24 code networks at most 8.
5. **Formula.** The last units add one wave of `x` and the same one of `c` and square the sum: `S(q) = Σ_j Re[G_j e^{iω_j (q − x − c)}]`, `G_j = Σ_u s_u A_uj B_uj D_uj e^{i(δ − φ − θ)} / (2ρ)`. `A, B, φ, θ, ρ` are
   means over all triples of what the network computes, `s` fits of its units, `D, δ` weights; nothing is fitted to the scores. **It gives 85% of the scores [79 to 95] in the seven code finals**, 68% [47 to 76] at 160,000, 48% [35 to
   52] in the three wave finals, where the formula is not what the scores are. "The right answer above all others, those equal" gives 11 to 22%.
6. **What holds the clock back is the network's own table over `(x, c)` in the state at `c`.** With that table taken out of what block 4 reads while *every* weight trains, half of the hidden pairs come after **1,000 to 1,750 updates in
   place of 12,000 to 28,000** (6 of 6 networks). With the table there twice they do not come in 1.25 times the usual time (3 of 3). Block 4 drawn anew with the table left in place: 1 of 6 within 6,000 updates.

## What the review changed

- **Withdrawn**: "the network goes through the values of `x`" (now seed 1 alone); "a new block finds waves by itself, whatever the names"; "both blocks 1 to 3 and block 4 have to change".
- *The pair of parts*: it is not singled out (point 2), and neither part is replaceable alone: SiLU 3 by lines leaves 54% right [31 to 99], softmax 4 held 93% [41 to 100]. That its dealt control leaves the same waves was no evidence:
  dealt errors average out.
- *Few values in use*: that is what SiLU does to any input. The same units give 6.5 values [3.0 to 24] for random numbers of the same variance, 8.7 [2.1 to 30] for `m + f(x) + g(c)`. What tells them apart is what they read.
- *A new block 4*: the waves were in the held rows. With `x`, `c` and the answer all renamed no network gets half of the hidden pairs in 5,000 updates (at most 8.5%; 11 to 55% of the other held-out triples). The old control "untrained"
  was void, its loss ends at 38 to 41 where guessing gives 4.6; a fair one, trained rows and fresh blocks 1 to 3, gives at most 1.6% (five seeds here, five of the reviewer's, 1.4%).
- *Block 4 held*: my runs of 35,000 updates were too short. The reviewer's go on: half of the hidden pairs after 43,500 and 55,750 (2 of 2). Holding any one block delays the switch.
- *Found on the way*: "fewest characters at any state at `b`" had counted states of which `x` was a trace, down to 0.0003% of the variance. Counted where it holds 1%, the two kinds stand.
- **Not accepted**, two points. (1) *Three best characters would decide*: they give 38% and six 82%, so "a few" is about six. (2) *The void control "could not have answered any task"*: by the reviewer's own count block 4 could have
  turned 48 and 50% of the triples; the loss shows that it did not, and this is why the control is void.

## Design

- **Parts, on the processor in FP32**, exact means over all 903,264 triples, changed networks on 6 drawn `b` for each `x` and all `c`. One thing is changed at a time. *Softmax held*: its means, 12 numbers. *SiLU by lines*, *by
  parabolas*: each unit's least-squares fit. Control of the same size, *dealt*: each triple gets the variation of another one; it tells about the share right alone.
- *Used waves*: the fewest with 90% of the wave power of the last units' functions of `x` and `c`, each unit by its part in the scores. *Waves*: how much of the used waves of `x` a change upstream leaves, 100 = untouched.
- *What a part reads* (`bends`): the units of feed-forward 3 at `c` read `m + F(x) + g(c)`, `F` in the place of the unit's own function `f`: nothing, its best characters or waves, all but three characters, three drawn characters or six
  random directions at the power of the three best. The value at `x = 0`, where a character is 0, is kept. *Gain*: the waves left, 0 with `F = 0`, 100 with `F = f`. The same for the log-odds of softmax 4.
- *Values in use* of a unit: `97 (Σf²)² / (97 Σf⁴)` of its function of `x`: 1 for one value, 32 for random numbers. Of what a SiLU gives, the level by chance is the same unit on random numbers of the variance of `f`. *A unit of
  its own*: one that has half its power at that value.
- *Share of the scores*: `1 − |S − F|² / |S|²`, `S` the scores less each triple's mean.
- **A new last block**: the table's rows, blocks 1 to 3 and all offsets held, block 4 drawn anew and trained alone, rate 0.01, 5,000 updates, the seed's own half. Targets: the task; `5x + c`; `π(x) + c`; `x + π(c)`; `π(x + c)`; all
  renamed, `ρ(π(x) + σ(c))`. Control: the trained rows kept, blocks 1 to 3 drawn anew.
- **The front's table**: the state at `c` before block 4, in the mean over `b`, is `m + f(x) + g(c) + i(x, c)`. *Additive*: `i` taken away. *Dealt*: `i` of a random pair in its place.
- **The same while every weight trains** (`--between`, on the card): `i` is worked out anew every 100 updates from all triples (what had changed by then held at most 10.4% of its power, up to update 1,500), and the gradient passes as
  if nothing were added. *Twice*: `i` once more, a change of the same size with the opposite sign. *Table and noise*: `i` of a random pair on top of its own. *Harm*: no change, but block 4 drawn anew at the start. Hidden pairs are
  asked with the change and without it.
- **Written when.** Predictions 1 to 9 before any program; 10 to 15 after looking at seeds 0 and 1, for seeds 2 to 9; 16 to 19 after the finals; 20 to 27 one after another, 28 to 38 after the review, 39 to 41 after the first runs of
  35, 36 and 40, each before its own runs. The split into two kinds, *values in use*, *waves*, the bound of 1% of the state and the experiments on the front were chosen after seeing data. Seeds 0 and 1 are in all ranges.
- **Known answers** (18 tests): the pass against the reference in binary64; a wave is flat over characters; a function of three characters is its three best; units that square give the closed form; the processor's gradient against
  slopes of the reference loss; a table taken out, dealt and doubled. On the card a table of zeros leaves the run as it was, line by line (networks 100 and 108), and with the front held the additive front gives the crossings of the
  processor (1,500 and 2,750).

## Numbers

**Finals.** Code networks 0, 1, 3, 4, 6, 8, 9; wave networks 2, 5, 7.

| | 0 | 1 | 3 | 4 | 6 | 8 | 9 | 2 | 5 | 7 |
|---|---|---|---|---|---|---|---|---|---|---|
| waves used | 8 | 8 | 8 | 9 | 9 | 13 | 9 | 3 | 3 | 3 |
| fewest characters for 90% of `x` at `b`, where `x` is 1% of the state or more | 2 | 8 | 3 | 4 | 2 | 2 | 2 | 20 | 41 | 27 |
| used waves of `x` at `c` written by feed-forward 3, % | 43 | 0 | 48 | 46 | 37 | 25 | 69 | 0 | 0 | 0 |
| the same by attention 4, % | 40 | 95 | 20 | 39 | 42 | 60 | 7 | 100 | 100 | 98 |
| waves left: softmax 4 held | 57 | 103 | 77 | 55 | 53 | 31 | 77 | 84 | 106 | 104 |
| waves left: SiLU 3 at `c` by lines | 46 | 99 | 51 | 40 | 38 | 46 | 24 | 100 | 101 | 100 |
| waves left: both | 20 | 101 | 33 | 18 | 17 | 15 | 17 | 84 | 107 | 104 |
| waves left: softmax 3 held and SiLU 2 at `c` by lines | 35 | 98 | 26 | 11 | 33 | 10 | 13 | 100 | 102 | 98 |
| waves left: SiLU 3 / 2 / 1 at `b` by lines | 75/29/15 | 33/1/90 | 96/45/12 | 83/28/100 | 100/28/18 | 40/89/99 | 100/99/6 | 67/59/74 | 32/75/80 | 40/79/87 |
| right: softmax 4 held / SiLU 3 at `c` by lines | 98/93 | 100/100 | 100/91 | 98/82 | 87/74 | 41/78 | 100/56 | 93/100 | 95/100 | 99/100 |
| right: both, and both dealt | 41/16 | 100/96 | 67/23 | 35/12 | 23/12 | 12/9 | 29/4 | 93/85 | 95/73 | 99/77 |
| values in use, feed-forward 3 at `c`: `m + f(x) + g(c)` / random numbers in the place of `f` | 12/18 | 1.1/32 | 16/19 | 12/15 | 13/16 | 17/24 | 11/14 | 2/34 | 2/32 | 2/34 |
| share of the scores: a function of `q − x − c` alone, the best clock | 97 | 98 | 96 | 97 | 95 | 94 | 96 | 96 | 93 | 86 |
| share of the scores: the closed form | 94 | 79 | 95 | 85 | 88 | 84 | 81 | 48 | 52 | 35 |
| share of the scores: the right answer above all others equal | 18 | 16 | 16 | 20 | 20 | 20 | 22 | 11 | 11 | 11 |

**What feed-forward 3 at `c` and softmax 4 read of `x`**, median [range]. *Six*: finals 0, 3, 4, 6, 8, 9. *Five*: 126, 127, 128, 130, 131, not opened before the prediction. *Twelve*: the cohort's of the first study.

| gain, % | feed-forward 3: six | five | twelve | softmax 4: all 23 |
|---|---|---|---|---|
| its best character | 4 [0, 7] | 1 [−1, 29] | 2 [−4, 50] | 27 [5, 62] |
| its 3 best characters | 32 [12, 38] | 68 [33, 85] | 53 [−10, 89] | 48 [28, 75] |
| its 6 best characters | 72 [33, 82] | 94 [78, 99] | 89 [0, 97] | 59 [42, 82] |
| all but its 3 best | 9 [−3, 31] | −2 [−8, 16] | 8 [−17, 55] | 77 [37, 91] |
| its 3 best waves | 3 [−1, 7] | −4 [−17, 5] | 0 [−39, 4] | 33 [18, 60] |
| 3 drawn characters | 3 [−1, 4] | 4 [−46, 12] | −2 [−9, 6] | 20 [6, 35] |
| 6 random directions | 4 [1, 8] | 4 [−17, 5] | 1 [−8, 10] | 21 [9, 38] |

- Where SiLU 3 makes few of the waves (106, 131) the gain divides by little and its extremes are theirs. Share right: units that read nothing of `x` 40%, three best 93%, six best 99.7%, three drawn 35% (medians of 23).
- One unit's best wave holds 8% [4 to 50] of what it gives: no unit is a wave. What the units read at `c` is a function of `x` alone for 94% [68 to 98], of `c` alone for 5% [1 to 32], of neither for at most 2.3%.
- Softmax 4 is a switch: the weight on `b` moves by up to 0.48, and in most heads 98 to 99.9% of that is a function of `x` alone.
- *Characters taken out of `x` at `b`*, the four best after each write, the worst of six places: code networks 14% right [3 to 85] against 55% [9 to 95] with those of another value taken; wave networks 80% [76 to 95] against 86% [81 to
  98].
- Of the last units the best 75 to 120 keep 99% right; as many drawn at random 55 to 99.7%. There is no small circuit.
- The last units: 99.6% of their input is a function of `(x, c)`, 97.6% one of `x` plus one of `c`; reading only that, or only the used waves, or one wave each, leaves 100% right in the code networks (73 to 99% in the wave networks).
  By lines 0.1 to 4% right (dealt 1 to 2%), by parabolas 100% in the code networks: they square.
- *Columns of Down exchanged*, all values with a unit of their own, four pairings: seed 1, 192 exchanges, 97% of the answers go to the other value and 3% stay; seed 3 and eleven of the cohort 10% [0 to 28].

**A new last block, hidden pairs.** First report with half of them right, and their share at the end, median [range].

| front | target | code networks (7) | wave networks (3) |
|---|---|---|---|
| finished | `x + c` | 500 [350, 1,100]; 100% [92, 100] | 450 [400, 450]; 99.9% [98.7, 100] |
| finished | `5x + c` | 650 [500, 1,350]; 99% [78, 100] | 1,700 [1,200, 3,400]; 94% [71, 99] |
| finished | `π(x) + c` | 650 [600, 1,300]; 99.7% [87, 100] | 1,750 [1,150, 2,150]; 85% [81, 96] |
| finished | `x + π(c)` | 1,200 [750, 3,650]; 85% [51, 99] | 1,000 [950, 1,000]; 94% [91, 98] |
| finished | `π(x + c)` | half in 4 of 7; 49% [15, 96] | 1,150 [850, 1,450]; 96% [93, 98] |
| finished | `ρ(π(x) + σ(c))` | never; 0.9% [0.6, 8.5] | never; 0.1% [0.0, 0.1] |
| rows kept, blocks 1 to 3 drawn anew | `x + c` | never; at most 1.6% (loss 4.6 to 4.8) | never; at most 1.4% (loss still 26 to 31) |

So the finished front gives each `x` and each `c` a state of its own, and a block can add under a random renaming of one of them as long as the rows' own waves serve the others.

**The front's table, front held**, ten networks of the table stage, hidden pairs after 5,000 updates.

| what block 4 reads at `c` | block 4 drawn anew | the network's own block 4 |
|---|---|---|
| as it is | 1.2% [0.5, 1.4] | 1.0% [0.4, 1.5] |
| additive | **83% [67, 94]** | **58% [31, 87]** |
| dealt | 21% [8, 41] | 13% [1, 28] |

**The front's table, every weight trained**, first report with half of the hidden pairs right, in updates.

| | 0 | 100 | 106 | 107 | 108 | 8 |
|---|---|---|---|---|---|---|
| nothing changed | 12,000 | 14,500 | 22,500 | 18,500 | 16,250 | 28,000 |
| table taken out | **1,500** | **1,500** | **1,500** | **1,000** | **1,500** | **1,750** |
| the same network asked without the change | 2,500 | 2,250 | 2,250 | 1,750 | 2,250 | 3,250 |
| dealt in its place | 1,000 | 1,500 | 1,250 | 750 | 1,500 | 1,250 |
| table twice | not by 15,000 | not by 18,250 | not by 10,000 | not by 10,000 | not by 20,500 | not by 10,000 |
| table and noise | 2,500 | 3,500 | | | 3,750 | |
| harm: block 4 drawn anew, table left | not by 6,000 | not by 6,000 | not by 6,000 | 5,000 | not by 6,000 | not by 6,000 |

- The harm is of like size: of the seen triples 23 to 54% are right at the least with the table taken out, 19 to 72% with block 4 drawn anew. The table twice does little harm (93 to 99%).
- With the table out, `i` first *grows* in the front (33 to 52% of the state's variance, up to 41 to 62% by 600 updates) and then goes by itself, to 2 to 5% at 10,000, where 98.3 to 99.8% of the hidden pairs are right without the
  change.
- *With nothing changed* (a reading) the share of `i` sinks slowly while the hidden pairs are still wrong and fast with them: networks 100 and 108 begin with 45 and 46%, have 31 and 28% when 10% of the hidden pairs are right and 20 and
  18% at half. Ten networks of the cohort: 30 to 54% at the table stage, 0.9 to 9% at 160,000. Feed-forward 3 writes 50 to 84% of it.
- Put into a *finished* front at half of the variance, the table slows a new block 4 and does not stop it: 54% [31, 87] of the hidden pairs after 5,000 updates against 89% [55, 99] with a dealt one.
- *Blocks held from the table stage on*, 35,000 updates, six networks: nothing held 6 of 6 pass half; the rows held 3, later; blocks 1 to 3 held none (at most 2.1%; the reviewer's one run of 60,000 1.2%). Block 4 held: none by 35,000,
  but 2 of 2 later (43,500; 55,750).

**Cohort**, closed form 47 to 76% of the scores in the first twelve code networks, best clock 62 to 78%; the reviewer's own program gives 67 to 74% in the other five. Wave networks 115 and 122: 36 and 45%.

## Predictions and what came

Shortened here; the full wording of each is in this file's history, in a commit before its runs. Blind (1 to 9, for finals 0 to 9):

1. *Waves need fewer than characters to hold 90% of `x` at `c` first after a write of block 4 in at least 7 of 10; attention 4 brings at least 60% of the wave part (median).* **Half**: 10 of 10; median 51%.
2. *Softmax 4 held: at least 95% right in 8 of 10. Norm held: at least 99% in all. So attention 4 is a linear map.* **Failed**: 6 of 10 (41% in seed 8); norm 9 of 10 (seed 7: 86%). It is a switch.
3. *Last units by lines at most 5% right in all; by parabolas at least 95% in 8 of 10; `m + f(x) + g(c)` at least 99% in 8 of 10; its used waves alone at least 99% in 8 of 10.* **Held**: 10, 8, 10 and 8 of 10.
4. *The median unit has at least 85% of its function of `x` in one wave; at least 80% of the units have the largest wave of `c` at the same one.* **Held** in the median: 90% [74, 96] and, by weight, 99% [88, 100].
5. *99% right takes 40 to 100 of the 128 last units; as many at random leave at most 50%.* **Half**: 8 of 10 (110 and 120 in seeds 8 and 9); random ones leave 75% [25, 99.7].
6. *With characters taken out in front of block 4, the formula of a linear lookup gives the share right within 10 points in three quarters of the cases; the 24 weakest cost at least half as much as the 24 strongest; without the used
   waves at most 5% right, without all others at least 95%.* **Failed**: 29 of 60 cases; the weakest cost nothing in most (97% right against 36%); 52% [6, 87] right without the used waves, 99.6% [66, 100] without the others. The
   softmax remakes the waves: with attention 4 linear 7% [2, 25] are right without them.
7. *Block 4 anew: (i) 99% of the hidden pairs within 30,000 updates in 7 of 8; (ii) renamed `x` in at most twice the updates (median); (iii) never with everything before it untrained.* **Not decided** for (i): 7 of 10 within 5,000
   updates, and no run was longer. (ii) **failed**: only 5 of 10 had 99% by then. (iii) **void**: the control never trained (loss 38 to 41).
8. *The scores through SiLU and Down from the used waves: at least 90% (median); a sum of clocks over them at least 80%.* **Half**: 73% [42, 85]; 89% [35, 97], in the wave networks 35 to 60%.
9. *Feed-forward 3 linear at `b` leaves at most 50% right in 6 of 10; all three at most 5% in all.* **Failed** by one: 5 of 10; all three were run in seed 0 alone (5.2%), blocks 2 and 3 in all: 3 to 100% right.

After seeds 0 and 1, for seeds 2 to 9 and in the same words for the cohort (the count there is of the twelve code networks):

10. *The used waves first have twice their share by chance after feed-forward 3 or attention 4, in 7 of 8.* **Failed**: 4 of 8; cohort 11 of 12.
11. *Units of feed-forward 3, at the position with the fewer: at most 15 values in use, in 7 of 8; of feed-forward 1 at `b` at least 40.* **Half**: 7 of 8 as worded, but only 5 of 8 at the position that carries the waves; 3 of 8;
    cohort 10 and 7 of 12.
12. *SiLU 3 by lines at `b` and `c` with softmax 4 held leaves at most 40 of 100 waves, in 7 of 8; softmax 4 held alone at least 90% right in 7 of 8.* **Half**: 7 of 8 and 6 of 8; cohort 10 and 7 of 12.
13. *Where 48 values have a unit of their own, exchanged columns put at least 70% of the answers on each other's, and 98% of the others stay right.* **Failed**: no such final among 2 to 9; five in the cohort, 0 to 29%; the others
    stayed right in all.
14. *Last units: parabolas at least 99%, used waves at least 99%, lines at most 5% right; the fewest for 99% between 60 and 100; in all.* **Failed** by the wave networks and by seeds 8 and 9; cohort 12, 12, 10 and 9 of 12.
15. *The closed form gives at least 70% of the scores in 7 of 8, 85% up to one factor.* **Failed**: 5 and 4 of 8; cohort 4 and 0 of 12.

After all finals:

16. *Block 4 anew, 90% of the hidden pairs: the task within 2,000 updates in all ten; renamed and `5x + c` in the code networks within twice that time (medians), in the wave networks three times as long or never; untrained front never
    above 5%.* **Half**: 9 of 10 (seed 8: 3,950); the rest held: 600 for the task, 750 and 950; waves 2,300, never, never and 1,800, never, 3,700 against 500, 600, 550; the untrained front is void as a control.
17. *Blocks 3 and 4 anew, seven code networks, 20,000 updates: the task in 5 of 7; renamed `x` within twice the time.* **Held**: 7 of 7, median 600; renamed 7 of 7, median 650.
18. *At the table stage the new block 4 gets half of the hidden pairs in half of the networks; the whole network trained on stays under 5%.* **Failed**: 0 of 10, at most 1.4%; the second part held (at most 1.8%).
19. *Cohort networks with a table stage: at least 6 waves used, and 1 to 9 characters for `x` somewhere at `b`.* **Held**: 10 of 10.
20. *With `c` renamed the new block 4 gets at most 10% of the hidden pairs in all ten.* **Failed**: at least 51% in all ten.
21. *From the table stage on, half of the hidden pairs within 35,000 updates: nothing held at least 5 of 6; the rows held at most 1; block 4 held at most 2; blocks 1 to 3 held at least 4.* **Half**: 6, 3, 0 and 0 of 6; with block 4
    held the switch comes after the 35,000.
22. *With the answer renamed at most 10% of the hidden pairs in 8 of 10.* **Failed**: at least 15% in all ten, at least half in 7.
23. *The two kinds are the two roads: of 115, 120, 122, without a table stage, at least 2 are wave networks; 119, 123, 124, with one, are code networks.* **Held**: 115 and 122; all three. Of the finals 2, 5 and 7, not 1.
24. **Void**: it took the hidden pairs for pairs `(a, b)`; they are pairs `(x, c)`.
25. *The front of the table stage made additive: half of the hidden pairs in at least 7 of 10; dealt, in at least 5 of 10.* **Half**: 10 of 10; dealt 0 of 10 (8 to 41%), as it costs the other held-out triples as much.
26. *The table put into the finished front: at most 10% of the hidden pairs in 7 of 9; dealt, at least half in 6 of 9.* **Half**: 3 of 9, 7 of 9. The table held 67 to 80% of the variance in the finals and 18 to 28% in the cohort.
27. *The same at half of the variance: less than half as many hidden pairs as with the dealt table, in 7 of 9.* **Failed**: 1 of 9; the share is 0.44 to 0.88 of the dealt one's (median 0.61).

After the review, code networks being the finals 0, 3, 4, 6, 8, 9 and 126, 127, 128, 130, 131:

28. *Units of feed-forward 3 that read their three best characters: gain at least 50 (median of eleven), at least 40 in 8 of 11; drawn characters and random directions at most 15; three best waves at most 40.* **Half**: 38, and 4 of 11
    (six characters: 79); 3, 4 and 0.
29. *Softmax 4 reading three best characters: gain at least 50 (median).* **Failed**: 40, where drawn ones give 20.
30. *In the twelve code networks of the first study the pair one block earlier leaves fewer waves than the pair named in at most 5.* **Failed**: in 7.
31. *Four best characters taken out of `x` at `b` where `x` needs the fewest: at most 20% right in 9 of 11 code networks, at least 60% in 4 of 5 wave networks; there after attention 1 at least 80% in 4 of 5.* **Half**: 3 of 11; 5 and 5
    of 5. The place was ill chosen: `x` needs the fewest where it is a trace. The numbers over all six places, above, were chosen after this.
32. *Fair control: at most 2% of the hidden pairs and 5% of the other held-out triples in 5 of 5.* **Held**: 1.6 and 2.1%.
33. *All renamed: half of the hidden pairs in at most 2 of 10.* **Held**: 0 of 10.
34. *The network's own block 4, front held: as it is at most 3% in all ten; additive at least half in 8 of 10; dealt less than half in 8 of 10.* **Half**: 1.5%; 7 of 10; 10 of 10.
35. *While every weight trains, table taken out: half of the hidden pairs within 5,000 updates in 5 of 6; asked without the change, at 10,000, in 4 of 6; dealt: none by 10,000 in 4 of 6 and later than additive in all.* **Half**: 6 and
    6 of 6; dealt has it by 1,500 in all six. Dealing takes the table away as well, so it was no control.
36. *Table twice, networks 0, 100, 108: later than 1.25 times the time with nothing changed, in 3 of 3; not so with the table and noise.* **Held**: not by 15,000, 18,250 and 20,500; with noise 2,500 to 3,750.
37. *At half of the hidden pairs `i` still has 60% of the share it began with, in 2 of 2.* **Failed**: 45 and 38%.
38. *Feed-forward 3 writes at least half of `i` at the table stage in 8 of 10.* **Held**: 10 of 10.
39. *Table twice, the control of the same size: half in none of the six by the time the additive arm has it, and by 10,000 in none of 106, 107, 8.* **Held**.
40. *Table and noise: later than the additive arm and earlier than with nothing changed, in 3 of 3.* **Held**.
41. *Harm with the table left: half in none by the time the additive arm has it, and in at most 1 of 6 by 6,000.* **Held**: 1 of 6.

## Limits

- *Cause*: what a held, linear, exchanged, added, removed or replaced part does, against its control. *Reading*: how narrow a function is, waves by part, the two kinds, the course of `i` in time. The closed form is derived; its share
  is measured.
- "Six characters" is a median with a wide range: 106 needs 27 and 118 19, and there six give 0 and 21% of the waves. The gain tells what the units need of `x`, not why training chose these characters.
- The table taken out is a table of the mean over `b`, up to 100 updates old. What depends on `b` besides stays in. Block 4 is then left with the sum of a function of `x` and one of `c`, so the arm says that the table delays the clock,
  not that nothing else does: noise on the table brings the switch forward as well, and harm alone did in network 107.
- "Not by N updates" is no "never": block 4 held looked like that at 35,000 and was not. The same holds for blocks 1 to 3 held (six runs of 35,000, one of 60,000) and for the table twice.
- In the wave networks the change of basis has no place: it is spread over the units at `b` of blocks 1 to 3, and half of the scores or more is outside the closed form.
- A right share for a function of `q − x − c` is all or nothing, one bit for each network; it is no measure of the formula.
- One recipe, `p = 97`, 500 hidden pairs. Runs on the processor hold weights in FP32, those on the card compute in BF16. Seed 9's run on the task was cut at 2,750 of 5,000 updates, all pairs right.

## Commands

From `experiments/capri_milli_mixed`, runs in `runs/why/basis-change/` with their commands and commits; those after the review in `corrected/`, the reviewer's in `review/`. `F` is the directory of a run. On the card 1,168,500
updates before the review (5,000 of them by mistake outside its queue) and 294,500 after it.

    why basis-change parts F 441047 --out FILE.json              # one network taken apart, 2 minutes on 6 threads
    why basis-change bends F 441047 --out FILE.json              # what the last bends read of x, pairs of parts at every depth, characters taken out
    why basis-change table FILE.json...                          # median [range] and each network's number
    why basis-change tables F 50000 60000 70000                  # the front's table through training
    why basis-change named F 441047                              # does the state name x, after each write
    why basis-change relearn F 441047 --redraw from-4 --hold before-4 --target task|multiplied|renamed|renamed-shift|renamed-answer|renamed-all --updates 5000 --report 50
    ... --processor 6 [--front additive|dealt|with-table|with-dealt --table 50000 --table-share 0.5]
    why basis-change relearn F 441047 --redraw from-1 --hold before-4 --updates 5000                           # the fair control
    why basis-change relearn F 100000 --redraw nothing --hold rows|under-4|block-4 --updates 35000
    why basis-change relearn F 100000 --redraw nothing --hold nothing --between watched|additive|dealt|doubled|doubled-dealt --every 100 --updates 10000
