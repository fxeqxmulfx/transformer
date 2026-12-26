# Symmetry: what of the rule does convergence need?

Program: `../../capri_milli_mixed/src/why/symmetry.rs` and `symmetry/`. Hypothesis F of [`task.md`](../task.md). Corrected after a review, see *What the review changed*.

## Answer

The same network and recipe on eleven other rules `q = answer(x, c)`, `x = quotient(a, b)`; six seeds a rule, but three of *average* and two of *quadratic*. The standstill ends in every run. What hangs on the rule is when it ends, and whether and by which road the hidden pairs come.

- **The hidden pairs need a second step in which seen pairs settle hidden ones.** With a sum or a dihedral group there they come; with a random Latin square in its place the network learns the pairs it sees and never gets more than 0.6% of the hidden ones right (12 of 12 runs, stopped at 60,000 or 40,000
  updates). The table itself need not be a group's: `⌊(x + c) / 2⌋` gives 70 to 81% (3 of 3), but it is still a function of a sum. A quadratic form, structure without a sum, gives 3% (2 runs of 35,000). No rule that we tried has its hidden pairs learned without a group's product behind it.
- **The group of `a / b` is not needed for the hidden pairs, but it is what ends the standstill early.** With a random Latin square of `(a, b)` in its place, everything else held, the standstill is 2.4 times as long (31,250 to 45,000 updates against 11,500 to 27,000, later in 6 of 6 seeds). The hidden pairs come all the same: 73 to 91% as the highest report
  by 65,000 in 5 of 6, and 10% in the one that had left last. One such run, put through the recipe's cooldown early, ends with 100% of the triples trained on, 99.3% of the other held-out ones and 99.0% of the hidden pairs.
- **It is also what sends most runs through a table of the pairs `(x, c)` first.** At the exit from the standstill 36 of 42 plain runs add `c` by rote. With `+ c` behind a first step without a group none does, 18 of 18, and none does if only the names of the quotient change so that a character of `a / b` is nearly a wave of `x` (`log x + c`, 6 of 6). With random names all do, 6 of 6.

So the plain rule converges because its second step is the product of a group, which carries over from seen pairs to hidden ones. Its first step, another group, gives the network a handle early on, and most runs then take a detour. Earlier this page said "it is slow because its first step is another one". **That is withdrawn:** the lead of the random function of `(a, b)` was mostly a shorter standstill, for
reasons that have nothing to do with the group, and all fast rules had been stopped at 90% of the hidden pairs. In the plain rule the runs that have those 90% early need far longer from there to 99% than the others.

## What the review changed

Each objection was checked on the logs and weights first, with our own program. Its counts came out, and 290,250 updates more answer what was open (first run 1,602,250, review 399,750).

| Claim before | Now |
| --- | --- |
| The hidden pairs need a group in the second step | Narrowed. We had compared two groups with a square of no structure at all. *average* is no group's table and is learned to 70–81% |
| With the group of `a / b` gone 90% of the hidden pairs come sooner, so the group slows them | **Wrong.** *random-quotient* took away three things. One at a time: the group shortens the standstill (36,400 without it, 15,100 with it, medians); what one token alone tells of `x` shortens it (12,100 against 36,400); the row of the numerator 0 lengthens it (12,100 against 9,000) |
| No table stage in 8 of 42 plain runs, 2 of 6 with random names | 6 of 42 and 0 of 6 by the mark of the track `roads`. The effect of the logarithm is clearer by it, not weaker |
| Random names fare like the plain ones | Narrowed: the hidden pairs can come (90, 90 and 84% in 3 of 6 by 60,000), so the field's tie is not necessary. Six seeds cannot tell whether it changes how often |
| `a / b` brings `x` to the last block in characters | **Withdrawn** as a statement about the division. It was read on six seeds that all add by rote. In all 42 plain runs the basis goes with the road: characters by rote, waves by a rule |
| Among the symbols left the Latin runs are right in 85–89%, a guess in 86–90% | Diluted by pairs with one symbol left. With two or more: 38 to 56%, mean 49%, against 48% for a guess (12 runs). Still a guess, known to about 0.1 a run |
| "With a group all 500 hidden pairs are fixed" | Holds, and is now computed: quadrangles of seen pairs give all 500 answers right in every rule with a group, the dihedral one too, when nothing is known but that it is a group. Elimination alone fixes 479 to 493 there; our program had counted some wrong fills, which is mended |
| It is slow because `x` comes in characters | **Withdrawn**, see above |

Not accepted, or not in full:

1. *That* average *shows a rule without a group being learned.* Its table is no group's, but its answer is a function of the whole-number sum `x + c`, 193 sums for 9,409 pairs, and the network holds `x` before the last block as it does for a sum: six additive waves with 0.61 to 0.69 of the power, where 0.125 is chance. What is refuted is
   that the *table* must be a group's.
2. *That zero-kept would leave the standstill before 12,000, as random-quotient does* (the review's expectation, which it could not run, and ours). It leaves at 10,000 to 14,500, later than all six random-quotient runs. Both the zero row and what one token tells count.
3. *That "fast" and "slow" may turn round at the end.* True at the peak rate, within the plain rule: from 90 to 99% of the hidden pairs the six runs by a rule take 94,250 to 301,000 updates (one had not done it by 160,000), those by rote 1,250 to 17,000 once they have switched. But the recipe ends in a cooldown, and that closes the gap: four
   copies of fast runs, cooled over 20,000 updates from where they had been stopped, end with 99.96, 99.98, 99.2 and 99.0% of the hidden pairs.

## The rules

The network, the recipe, the 903,264 triples `(a, b, c)`, their halves, the 500 hidden pairs `(x, c)` and the batches stay as in the
recipe of `task.md`; the answers change. A run of seed `S` has the first weights, the triples and the order of the
batches of the shared run `sS`, its control. (Where the quotient is not `a / b` the hidden pairs are of its own `x`, so some triples trade places.) Every
rule is drawn anew for every seed. The first eight were committed before any run on another rule, `5fefff954`, random-dihedral and random-latin after the first stage, `2637ab07f`; the last four are the review's.

| Rule | `x` | `q` | What it takes away |
| --- | --- | --- | --- |
| plain | `a / b` | `x + c` | nothing |
| renamed | `a / b` | `name(x) + c`, a random permutation | the tie between multiplying and adding in the field. Both groups stay. |
| logarithm | `a / b` | `log x + c`, `log 0 = 96` | the change of basis: a character of `a / b` is nearly a wave of `log x` |
| latin | `a / b` | a random Latin square of `x` and `c` (Jacobson and Matthews) | the group of the second step |
| random-function | `a / b` | random, 97 pairs `(x, c)` a value | even the Latin square |
| latin-quotient | 0 for `a = 0`, else a random Latin square of order 96 of `(a, b)` | `x + c` | of the first step only the group |
| zero-kept | 0 for `a = 0`, else random, 96 pairs `(a, b)` a value | `x + c` | the group of the first step, and that neither `a` nor `b` alone tells anything of `x` |
| random-quotient | random, 96 pairs `(a, b)` a value | `x + c` | both, and the row of the numerator 0 |
| random-dihedral | as random-quotient | the product in the dihedral group of order 96, both sides under random names; 0 if `x` or `c` is 0 | that the second group commutes |
| random-latin | as random-quotient | a random Latin square | both groups |
| average | as random-quotient | `⌊(x + c) / 2⌋` of whole numbers | that the second step is a Latin square; it stays a function of a sum |
| quadratic | as random-quotient | `x² + x c + c²` | the Latin square and the sum |

97 is prime, so a group of order 97 is a renamed sum. Another one needs 96 values, those that are not 0. The dihedral group was first planned after `a / b`; the
first stage showed that the controls themselves are too slow there to tell anything, and it went behind the random quotient.

**What one token tells of `x`:** the chi-square of `x` against `a`, and against `b`, per degree of freedom, the numerator 0 left out. It is 0 for `a / b` and the Latin square, and 0.96 to 1.03 for every random quotient.

**Are the hidden answers fixed by the seen ones?** (`why symmetry rules 100 … 105`, every rule and seed.) Every pair `(a, b)` has at least 27 triples trained on, every row and column of the 97 × 97 pairs at least 83 of its 97 cells. If two rows agree with two others in three of the four places of a quadrangle, in a group's table they agree in
the fourth, whatever the names. Of the 500 hidden pairs all 500 have a quadrangle whose other seven places are seen, in every rule. The answer it gives is right in

- 500 of 500 for each of the eight rules with a group in the second step (plain, renamed, logarithm, dihedral, latin-quotient, zero-kept, random-quotient, random-dihedral), 6 seeds each;
- 69 to 74% for average, 1 to 3% for quadratic, where a guess has 2%, and 0 to 2% for the Latin squares and the random function.

In this order the hidden pairs are learned or not. That was seen after the runs, so it is a reading. Of a random Latin square only "no symbol twice in a row or a column" is left, and even that fixes 369 to 400 of the 500 at once and all 500 when each found one is filled in: the failure there is no lack of information. The network does not use that kind.

**A number from the rules alone.** Let one unit be a product `u(a) v(b) w(c) z(q)` of unit vectors, `u` and `z` of mean 0. Near a start that knows nothing the loss falls with its
size at the slope `T = Σ u v w z` over the triples. For the plain rule `T = Σ ûₖ v̂ₖ G(k, j) ŵⱼ ẑⱼ`, `G(k, j)` the Gauss sum of the
character `k` with the wave `j`, all of size `√97`, so `T ≤ √97 = 9.85` by Cauchy and Schwarz. For any names of the quotient, the real character 48 of `x`
has `Σⱼ |G|² = 97 · 96` over the 96 waves `j ≠ 0`, so one of them has `|G| ≥ √97`: the field's own names couple the least of all names. If the
standstill were left along the best product, they would make it as long as names can. But `Σ |G|²` is the same for all names: if the network feels all products at once, names do not matter.

**Runs.** Seeds 100 to 105, 441,047 updates in the schedule, stopped at the first report with 90% of the hidden pairs or at 60,000 updates; random-latin, random-function 40,000, latin-quotient 65,000, average 30,000, quadratic 35,000, zero-kept at its exit. `S` is the first report above 4% of the other held-out triples, `H` above 90% of them; `P10` and
`P90` are those above 10% and 90% of the hidden pairs. `L`, the first report with a training loss below 4.2, was chosen after seeing the first logs: several runs first learn which half the answer is in (loss near `ln 97 − ln 2 = 3.88`, 2 to 4% right), so that `S` comes late.

**How a run adds.** The *exit* is the first report with 10% of the other held-out triples right. If the loss on the hidden pairs is below 6.0 there the run adds *by a rule*, else *by rote*: the mark of the track `roads`, set there on the ten recorded seeds and committed before any other run was read by it. It parts all runs here widely: 2.2 to 4.9 or 6.8 to 9.9.

## Numbers

Medians of six seeds and their range, in thousands of updates; a dash is a run that did not get there.

| Rule | `T` | `L` | exit | adds by a rule; hidden loss at the exit | `H` | `P10` | `P90` | Hidden pairs, highest report |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| plain, seeds 100 to 105, to 160 | 9.85 | 15.1 (11.5–27) | 18.3 (11.8–32.8) | 0 of 6; 8.2–9.6 | 62.6 (40.8–124) | 62.3, 5 dashes | 65, 5 dashes | 100% once, else 1.0 to 7.8% |
| plain, 42 seeds | 9.85 | 16 (10–33) | 19.4 (11.8–38.3) | **6 of 42**; 3.4–4.4, the others 7.7–9.9 | 45.9 (20.5–124) | 12 of 42 by 60 | 10 of 42 by 60, 29 by 160 | |
| renamed | 20.6–25.0 | 15.8 (14.8–21.3) | 18.5 (15–23.8) | **0 of 6**; 7.2–9.2 | 42.1 (31–60) | 27.5, 28.5, 34, 3 dashes | 36.8, 38.8, 4 dashes | 90, 92, 84%, else 0.5 to 1.3% |
| logarithm | 61.75 | 11 (10–12.5) | 11 (10.5–12.8) | **6 of 6**; 2.2–3.3 | 19.4 (12.8–31.8) | 11.5 (10.8–14) | 20.5 (14–49.3) | 90% in all |
| latin | 18.5–19.3 | 15.4 (10.8–35.5) | 25.8 (18.5–39.5) | 0 of 6; 8.5–9.5 | 39.6 (35.5–58.5) | none | none | 0.26 to 0.56% |
| random-function | 14.4–19.7 | 1.4, from `c` alone | 25.1 (19.3–38.8) | 0 of 6; 6.8–8.0 | 28.5, 29.3, 31.3, 3 dashes | none | none | 1.5 to 2.3% |
| **latin-quotient** | 14.1–14.5 | **36.4 (31.3–45)** | 36.9 (31.5–49.3) | **6 of 6**; 3.9–4.3 | 43.3, 44.3, 52.8, 57, 2 dashes | 43.3 (38.3–65) | 56, 58.5, 4 dashes | 91, 91, 88, 86, 73, 10% |
| **zero-kept** | 14.1–14.3 | **12.1 (10–14.5)** | 12.4 (10.5–15) | 6 of 6; 4.0–4.9 | not followed | | | |
| random-quotient | 14.2–14.5 | 9 (8.8–9.5) | 9.8 (9–10) | 6 of 6; 3.8–4.1 | 19.5 (12.5–23.5) | 12.3 (9.8–22) | 27.4 (13.8–29.5) | 90% in all |
| random-dihedral | 18.7–19.7 | 7.4 (6.8–8.8) | 8.5 (8–9.5) | 6 of 6; 4.2–4.4 | 18.9 (13.3–23.5) | 13.9 (9.3–20.8) | 21.6 (18.5–29.8) | 90% in all |
| random-latin | 5.9 | 13.1 (12–16.8) | 14.9 (13.3–19.3) | 0 of 6; 7.9–8.7 | 34.3, 5 dashes | none | none | 0.16 to 0.37% |
| average, 3 seeds | 17.6–17.7 | 1.3 | 2.5 | 3 of 3; 3.0–3.3 | 25.3, 29, 1 dash | 4.3 (3.8–4.3) | none | 78, 82, 70% |
| quadratic, 2 seeds | 7.2–7.5 | 1.3 | 9.8, 10.8 | loss 4.7, a guess has 4.6: the mark says nothing here | none | none | none | 6.2, 7.0%; 3% at the end |

Chance on the hidden pairs is 1.03%, for average and quadratic 2% from `c` alone. On all 48,000 hidden triples the Latin squares have 0.00 to 0.26% at the end, average 70 to 81%, random-function 0.7 to 1.1%.

**The three changes of the first step** (causes: one thing changed, same seeds). Every pair below is parted completely in `L`, 6 of 6 against 6 of 6, one-sided p = 0.001.

| From | To | What changes | `L`, medians |
| --- | --- | --- | --- |
| plain | latin-quotient | the group goes | 15.1 → 36.4 |
| latin-quotient | zero-kept | `a` alone and `b` alone tell something of `x` | 36.4 → 12.1 |
| zero-kept | random-quotient | the row `x = 0` at `a = 0` goes | 12.1 → 9.0 |

Of the 42 plain runs one stands longer than the shortest latin-quotient run. The names, which change with the group, are not the reason: renamed has 15.8. `T` is the same for latin-quotient, zero-kept and random-quotient, whose standstills differ fourfold, so it does not set them.

**The road** (a cause for each change against plain). By a rule at the exit: logarithm 6 of 6 against 6 of 42 plain (p = 0.0001) and 0 of 6 renamed (p = 0.001); latin-quotient 6 of 6 against 6 of 42 (p = 0.0001). Two different changes end the detour by a table of `(x, c)`: names in which characters of `a / b` are nearly waves, and no characters at all. That
the mismatch of the two is the reason is a reading, and it favours the table without forcing it. In `roads` the rule for `c` goes with a table of the pairs `(a, b)` for the division; with a random quotient or a Latin one nothing else is possible.

**From the standstill to 90%.** `P90 − S` is 4,250 to 20,250 updates with the random quotient, 16,250 and 24,250 in the two latin-quotient runs that have it, and 4,750 to 31,500 in the six plain runs by a rule. So once a run is on this road the first step hardly matters, and the lead of random-quotient over them is mostly its shorter standstill.

**The end** (copies cooled over 20,000 updates in place of the recipe's 44,105; right on the whole table, in %).

| Run | Updates | Trained on | Other held-out | Hidden pairs, before → after |
| --- | --- | ---: | ---: | ---: |
| random-quotient 100 | 28,500 + 20,000 | 100.00 | 99.98 | 91.8 → 99.96 |
| random-quotient 101 | 13,750 + 20,000 | 100.00 | 99.99 | 90.2 → 99.98 |
| logarithm 100 | 20,250 + 20,000 | 100.00 | 100.00 | 96.0 → 99.15 |
| latin-quotient 100 | 65,000 + 20,000 | 100.00 | 99.31 | 87.4 → 98.99 |

The ten recorded plain runs end at 99.9 to 100% of the hidden pairs after the whole schedule. Whether these four would end so too in 441,047 updates was not run.

**Which basis `x` comes in** (a reading, `why symmetry read`). The state at `b` before the last block as a function of `x`: the share of its power in the six strongest waves of the rule's names, and in the six strongest characters. A function without structure has a little above 6/48 = 0.125 in either.

| Rule | six waves | six characters |
| --- | --- | --- |
| plain, the 36 runs by rote, at 150,000 or 160,000 | 0.15 to 0.49 | 0.52 to 1.00 |
| plain, the 6 by a rule (seeds 115, 122, 1, 2, 5, 7) | 0.73 to 0.97 | 0.16 to 0.37 |
| latin-quotient, last states | 0.90 to 0.97 | 0.14 to 0.18 |
| random-quotient | 0.74 to 0.90, and 0.55 to 0.90 at update 10,000 | 0.16 to 0.23 |
| average | 0.61 to 0.69 | 0.17 to 0.20 |
| logarithm | 0.66 to 0.98 | 0.95 to 1.00 |
| renamed, seeds 100 to 103 | 0.21 to 0.36 | 0.56 to 0.94 |
| renamed, seeds 104, 105 | 0.55, 0.66 | 0.56, 0.45 |
| latin | 0.15 to 0.23 | 0.73 to 1.00 |
| random-latin | 0.23 to 0.34 | 0.22 to 0.36 |
| random-function | 0.14 to 0.31 | 0.70 to 0.99, and 0.34, 0.45 (seeds 104, 105) |

Within the plain rule the basis goes with the road in 42 of 42 runs. Which comes first was not tested. The two renamed runs with half their power in waves add by rote at the exit like the others, but with the lowest hidden loss there (7.2, 7.4) and at 25% of the held-out triples (6.0, 6.5), where no plain run lies: they lose the table early.

The shape of the clock over the wrong candidates, in the names of the rule's own group, holds 0.45 to 0.92 of the mean square of the scores for logarithm, 0.74 to 0.85 for random-quotient, 0.69 to 0.81 for latin-quotient, 0.35 to 0.43 for random-dihedral and
0.41 to 0.69 for the renamed runs that got the hidden pairs. Under foreign names it is 0.002 at most for the Latin squares and 0.003 to 0.012 elsewhere.

## Predictions and what came

1. *logarithm*: `S` ≤ 5,000 in all six: **failed**, 10,000 to 12,500. `P10` at most 1,000 after `H` in at least 5 of 6: held, 6. `P90` by 60,000 in all: held.
2. *renamed*: `S` before the control's in at least 5 of 6, ratio of the medians 0.2 to 0.7: **failed**, 3 of 6 and 0.96. `P10` by 60,000 in 2 to 5 of 6: held, 3. By 120,000 in
   at least 4: not run.
3. *latin*: `S` before the control's in at least 5 of 6, ratio 0.2 to 0.8: **failed**, 2 of 6 and 1.27. `H` by 60,000 in at least 4: held, 6. Hidden pairs never above 3%: held. No better than a guess
   among the symbols left, within 0.1: held, within 0.02.
4. *random-quotient*: `S` in 10,000 to 40,000: **failed**, all six are earlier. `H` by 60,000 in at most 2 of 6: **failed**, 6. No table stage: held, 6. I had taken a random table of
   9,312 pairs for the harder first step.
5. *dihedral* after `a / b`: not run.
6. *random-function*: `H` in at least 3 of 6, hidden pairs never above 3%: held, 3 by 40,000 already, and 2.3% (once, of 16,384 triples).
7. Medians of `S` in the order logarithm, then renamed and latin, then plain: **failed**. The other way out, that all products count at once and renamed, latin and plain are within 20%: true of `L` (15.8, 15.4,
   15.1), not of `S`. Over the seven rules run to the end `T` and the median `L` have a rank correlation of 0, where −1 was foretold.
8. Clock's shape at least 0.3 for renamed runs with the hidden pairs, at most 0.02 under foreign names, at most 0.01 for latin: held. Six characters at least 0.6 at `b` for latin: held; for
   renamed: **failed** in the two runs without a table stage. Six waves at least 0.5 for random-quotient: held.
9. *random-dihedral*: `P90` by 60,000 in at least 5 of 6, median below 55,000: held, 6 and 21,600.
10. *random-latin*: `L` by 40,000 in at least 4 of 6, hidden pairs never above 3%: held, 6 and 0.37%.

**Of the runs after the review:**

11. *zero-kept*: `L` ≤ 11,000 in 6 of 6: **failed**, 2 of 6. Before the plain control in at least 5 of 6: held, 5. The other way out, `L` > 12,000 in at least 4: failed too, 3; both effects are there. By a rule: held, 6. `L` ≤ 16,000 in the four that went on: held.
12. *latin-quotient*: 90% of the hidden pairs by 65,000 in at least 5 of 6: **failed**, 2. 4,000 to 21,000 updates after `S`: 16,250 and 24,250, **failed** in one. The sixth leaves by a rule: held.
13. The cooldown: at least 99% of the hidden pairs in every copy of a fast rule, 99.9% in all but one: held, 99.96, 99.98 and 99.15. *latin-quotient* at least 97%: held, 98.99.
14. No 99% by 60,000 for random-quotient 101 at the peak rate: not run.
15. The basis: six waves at least 0.7 in the 6 plain runs by a rule, at most 0.5 in at least 33 of the other 36: held, 0.73 or more and 36 of 36.

## Design of the runs after the review (committed before them, `433ce2ed5`)

The review of `b9397a29d` ran three rules of its own, and its main objections hold on our own count of its logs: *latin-quotient* (`x = 0` for `a = 0`, else a random Latin square of order 96 of `(a, b)`; then `+ c`: of the division only the group
is gone) stands about twice as long as plain, where *random-quotient* stands half as long, so the random quotient's lead is no effect of the missing group; and *average* (`⌊(x + c) / 2⌋`) gets 70 to 82% of the hidden pairs without being a group's table.

**Two marks, fixed elsewhere before.** `exit` is the first report with 10% of the other held-out triples right; a run adds *by a rule* if the loss on the hidden pairs is below 6.0 there, else *by rote*. The track `roads` set this mark on the ten recorded seeds and committed
it before it read the cohort; none of the rules here had been read by it. It replaces "`P10` at most 1,000 updates after `H`". Applied to the logs that are there, before any new run: by a rule are 6 of 42 plain runs, 6 of 6 logarithm, 0 of 6 renamed, 6 of 6 random-quotient, 6 of 6
random-dihedral, 5 of the 5 latin-quotient runs that have an exit, 3 of 3 average, 0 of 12 with a Latin square in the second step.

At most 300,000 updates, in this order; a later stage gets what the earlier ones leave.

1. **zero-kept**, seeds 100 to 105: `x = 0` for `a = 0`, else random and balanced over 1 to 96, then `+ c`. Up to the exit or 12,000 updates (at most 72,000). It differs from random-quotient only in the row of the numerator 0, and from latin-quotient only in that
   `a` alone and `b` alone tell something of `x` (chi-square of `x` against either 1 per degree of freedom, against 0).
   *Prediction:* what one token tells is what shortens the standstill: `L` ≤ 11,000 in 6 of 6 and before the plain control in at least 5 of 6; all with an exit go by a rule. If it is the row of 0, `L` > 12,000 in at least 4 of 6.
2. **latin-quotient** 100 to 105 on from the 40,000 updates of the review's runs, to 90% of the hidden pairs or 65,000 updates (at most 150,000, some 65,000 expected).
   *Prediction:* 90% of the hidden pairs in at least 5 of 6, 4,000 to 21,000 updates after `S`, as with a random quotient; the sixth run, which has not left yet, leaves by a rule. If at most 3 of 6 have 90%, "the group of the first step is not needed" stays unshown.
3. **The end of the training.** All runs of the fast rules were stopped at 90% of the hidden pairs, and 90% is not the end: at the peak rate the six plain runs that add by a rule need 94,250 to 301,000 updates more for 99% (one had not got there), those by rote, once
   they switch, 1,250 to 17,000. All ten recorded runs come to 99.9 to 100% in the cooldown at the latest. So copies of random-quotient 100, logarithm 100, random-quotient 101, logarithm 101, random-quotient 102, logarithm 102, in this order, go on from their 90%
   with the recipe's cooldown, a half cosine to rate 0, begun at once and 20,000 updates long in place of 44,105.
   *Prediction:* on the whole table at least 99% of the hidden triples right in every one, at least 99.9% in all but one. This asks whether such a network ends at right answers when the rate falls, not what 441,047 updates would do.
4. **Is fast still fast at 99%?** With what is left random-quotient 101, the earliest at 90%, goes on at the peak rate. *Prediction:* no 99% by 60,000 updates.

On the processor, no training: the basis of `x` at `b` in all 42 plain runs at 150,000 or 160,000 (*prediction, from the review's 13 readings:* six waves hold at least 0.7 in the 6 that add by a rule and at most 0.5 in at least 33 of the other 36); the scores of the Latin runs only on hidden
pairs with two symbols left or more; whether quadrangles of seen pairs fix the hidden answers of every rule with a group behind it, the dihedral one too, when nothing is known but that it is a group.

**Added after stage 1 was seen** (69,750 updates; stage 2 not yet seen). Prediction 1 failed: `L` is 10,000, 11,000 and 11,750 in three runs, and three stand at 12,000 with a loss of 4.32 to 4.39. All six are later than all six random-quotient runs (8,750 to 9,500), so the row of 0 does cost
time, by at least 1,000 to 3,000 updates. Whether the rest of the gap to latin-quotient (31,250 and more) is what one token tells needs the end of the standstill: 100, 101, 103 and 104 go on to their exit or 20,000 (at most 32,000 updates, some 8,000 expected).
*Prediction:* all four have `L` ≤ 16,000 and exit by a rule.

**Changed after stage 2 was seen** (134,500 updates; 204,250 in all). Prediction 2 failed: 2 of 6 latin-quotient runs have 90% of the hidden pairs by 65,000; the others have 88, 86, 73 and 10% as their highest. All six add by a rule at the exit. By the line drawn above, that such a rule *ends* at right answers is not shown. The cooldown can show
it, so latin-quotient 100, the first seed and not one of the two with 90%, takes a place in stage 3, which has room for three or four copies: random-quotient 100, logarithm 100, latin-quotient 100, then random-quotient 101. Stage 4 is given up.
*Prediction:* latin-quotient 100 ends with at least 97% of the hidden triples right on the whole table; for the others as above.

## Limits

- One shape, one recipe, one share of hidden pairs; six seeds a rule, three and two for average and quadratic. Those two came from the review and were not run on.
- "Never" for the Latin squares means 60,000 and 40,000 updates of 441,047. After `a / b` that alone is weak, as 30 of 42 plain runs have not begun by 60,000 either; the
  weight is on the random quotient, where every run with a group is through by 30,000. There the Latin runs know only half to 90% of their other held-out triples at the end.
- That the training *ends* at right answers without the group of `a / b` rests on three runs, two with a random quotient and one with a Latin one, with a cooldown begun early and shorter than the recipe's. In the last the hidden pairs were at 87% before it.
- Four of six latin-quotient runs had not reached 90% of the hidden pairs at 65,000. By the line drawn before those runs, at most 3 of 6 with 90%, they do not show that the group of `a / b` is unneeded. That claim rests on a weaker mark, 73% or more in 5 of 6 where
  chance is 1%, and on the cooled run, both chosen after that prediction had failed.
- Why a run without the group leaves the standstill at all, and why the row of 0 delays it, is open. So is what one token tells: that it gives the loss a slope without `a` and `b` together is the likely reason, not tested.
- Of the renamed runs three have no hidden pairs at 60,000. That they get them later, as the plain ones do, was not run.
- One group besides the sum was tried, behind a random quotient alone, and only to 90% of the hidden pairs.
- That closing quadrangles order the rules was seen afterwards, on rules that lie at 1, at 0.7 or near 0.

## Commands

```sh
cd experiments/capri_milli_mixed; cargo build --release; cargo test --release symmetry
cargo test --release a_run_is_the_recipe -- --ignored      # on the card: the plain rule is the recipe line by line, a run goes on bit for bit
target/release/capri-milli-mixed why symmetry rules 100 101 102 103 104 105
target/release/capri-milli-mixed why symmetry train --minutes 4.5 --cap 60000 RULE:SEED...    # again until all are done
target/release/capri-milli-mixed why symmetry train --cap 12000 --stop-held 0.1 zero-kept:100 ... zero-kept:105      # then --cap 20000
target/release/capri-milli-mixed why symmetry train --cap 40000 latin-quotient:100 ... latin-quotient:105    # then --cap 65000
target/release/capri-milli-mixed why symmetry train --cap 1000000 --stop-hidden 2 --into cooled --cool 20000 random-quotient:100 ...
target/release/capri-milli-mixed why symmetry times RULE:SEED... LOG...
target/release/capri-milli-mixed why symmetry read RULE:SEED... RULE:SEED=WEIGHTS...
```

Runs in `runs/why/symmetry/RULE/sSEED`, the cooled copies in `cooled` under them; the first 40,000 updates of latin-quotient and all of average and quadratic are the review's runs, copied from `review/`. The digests in the tests hold the rules to those of the recorded runs. Shared code: `Recipe::resume` in
`src/recipe.rs`, a new method that nothing else calls.
