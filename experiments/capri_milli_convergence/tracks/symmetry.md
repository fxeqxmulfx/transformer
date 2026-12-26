# Symmetry: what of the rule does convergence need?

Program: `../../capri_milli_mixed/src/why/symmetry.rs` and `symmetry/`. Hypothesis F of [`task.md`](../task.md).

## Answer

The same network and recipe on seven other rules `q = answer(x, c)`, `x = quotient(a, b)`, six seeds a rule. The standstill ends in every run, and the
seen pairs are learned with structure or without, though with no group at all only half to 90% of them by the end of the runs. What hangs on the rule is whether the hidden pairs come, and when.

- **The hidden pairs need a group in the second step.** With a random Latin square in the place of `+` the network learns the pairs it sees and
  never gets more than 0.6% of the hidden ones right, in 12 of 12 runs. With a random quotient in front, where the comparison is clean, a group gives 90% of
  the hidden pairs by 30,000 updates in 12 of 12 runs, the Latin square none by 40,000 in 6. The group need not be the sum: the dihedral group, which
  is not cyclic and does not commute, does as well.
- **They do not need the division.** With a random function of `(a, b)` in the place of `a / b` 90% of the hidden pairs are right after 13,750 to 29,500
  updates. The plain rule has that by 60,000 in 10 of 42 runs and by 160,000 in 29.
- **The table stage comes from the mismatch of the two steps.** Change nothing but the names of the quotient, so that a character of `a / b` is nearly a wave
  (`log x + c`), and the hidden pairs come along with the others in 6 of 6 runs. Of the plain rule 8 of 42 do that, of random names 2 of 6.
- **They do not need the field's own tie of `+` and `·`.** Random names of the quotient fare like the plain ones.

So the plain rule converges because its second step is a group, and it is slow because its first step is another one. In the weights read, `a / b` brings the
quotient to the last block in characters, a random function brings it in waves (a reading). F holds, and the symmetry it needs is that of `+` alone.

**What failed:** a number from the rules alone, the largest first-order coupling `T` below, was to foretell the length of the standstill. It does not.

## Design (committed before any run on another rule, `5fefff954`; random-dihedral and random-latin added after the first stage, `2637ab07f`)

The network, the recipe, the 903,264 triples `(a, b, c)`, their halves, the 500 hidden pairs `(x, c)` and the batches stay as in the
recipe of `task.md`; the answers change. A run of seed `S` has the first weights, the triples and the order of the
batches of the shared run `sS`, its control. (With a random quotient the hidden pairs are of its own `x`, so some triples trade places.) Every
rule is drawn anew for every seed.

| Rule | `x` | `q` | What it takes away |
| --- | --- | --- | --- |
| plain | `a / b` | `x + c` | nothing |
| renamed | `a / b` | `name(x) + c`, a random permutation | the tie between multiplying and adding in the field. Both groups stay. |
| logarithm | `a / b` | `log x + c`, `log 0 = 96` | the change of basis: a character of `a / b` is nearly a wave of `log x` |
| latin | `a / b` | a random Latin square of `x` and `c` (Jacobson and Matthews) | the group of the second step |
| random-quotient | random, 96 pairs `(a, b)` a value | `x + c` | the group of the first step |
| random-dihedral | random | the product in the dihedral group of order 96, both sides under random names; 0 if `x` or `c` is 0 | the first group, and of the second that it commutes |
| random-latin | random | a random Latin square | both groups |
| random-function | `a / b` | random, 97 pairs `(x, c)` a value | even the Latin square |

97 is prime, so a group of order 97 is a renamed sum. Another one needs 96 values, those that are not 0. The dihedral group was first planned after `a / b`; the
first stage showed that the controls themselves are too slow there to tell anything, and it went behind the random quotient.

**Are the hidden answers fixed by the seen ones?** (`why symmetry rules 100 … 105`, every rule and seed.) Every pair `(a, b)` has at least 27 triples
trained on, every row and column of the 97 × 97 pairs at least 83 of its 97 cells. Told the group and nothing of the names, one seen
cell fixes a row, so with a group all 500 are fixed. Of a random Latin square
only "no symbol twice in a row or a column" is left, and even that fixes 369 to 400 of the 500 at once and all 500 when each found one
is filled in. So the failure on the Latin square is no lack of information. The network does not use that kind of it: among the symbols that row and
column leave open its best is right in 85 to 89% of the hidden triples, a guess in 86 to 90% (12 runs, all within 0.024 of the guess). Of the random function nothing fixes them, and 1/97 is expected of any learner.

**A number from the rules alone.** Let one unit be a product `u(a) v(b) w(c) z(q)` of unit vectors, `u` and `z` of mean 0. Near a start that knows nothing the loss falls with its
size at the slope `T = Σ u v w z` over the triples. For the plain rule `T = Σ ûₖ v̂ₖ G(k, j) ŵⱼ ẑⱼ`, `G(k, j)` the Gauss sum of the
character `k` with the wave `j`, all of size `√97`, so `T ≤ √97 = 9.85` by Cauchy and Schwarz. For any names of the quotient, the real character 48 of `x`
has `Σⱼ |G|² = 97 · 96` over the 96 waves `j ≠ 0`, so one of them has `|G| ≥ √97`: the field's own names couple the least of all names. If the
standstill were left along the best product, they would make it as long as names can. But `Σ |G|²` is the same for all names: if the network feels all products at once, names do not matter.

**Runs.** Seeds 100 to 105, 441,047 updates in the schedule, stopped at 60,000 (random-latin and random-function 40,000) or at the first report with 90% of the hidden
pairs. `S`, the end of the standstill, is the first report above 4% of the other held-out triples, `H` above 90% of them; `P10` and `P90` are those above 10% and 90% of
the hidden pairs. `L`, the first report with a training loss below 4.2, was chosen after seeing the logs: several runs first learn which half the answer
is in (loss near `ln 97 − ln 2 = 3.88`, 2 to 4% right), so that `S` comes late.

## Numbers

Medians of six seeds and their range, in thousands of updates; a dash is a run that did not get there. 1,602,250
updates on the card.

| Rule | `T` | `L` | `S` | `H` | `P10` | `P90` | Hidden pairs, highest report |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| plain, seeds 100 to 105, to 160 | 9.85 | 15.1 (11.5–27) | 17.8 (11.5–27.5) | 62.6 (40.8–124) | 62.3, 5 dashes | 65, 5 dashes | 100% once, else 1.0 to 7.8% |
| plain, 42 seeds | 9.85 | 16 (10–33) | 18 (11.5–37.3) | 45.9 (20.5–124) | 12 of 42 by 60 | 10 of 42 by 60, 29 by 160 | |
| renamed | 20.6–25.0 | 15.8 (14.8–21.3) | 17 (14.8–22) | 42.1 (31–60) | 27.5, 28.5, 34, 3 dashes | 36.8, 38.8, 4 dashes | 90%, 90%, 84%, else 0.5 to 1.3% |
| logarithm | 61.75 | 11 (10–12.5) | 10.9 (10–12.5) | 19.4 (12.8–31.8) | 11.5 (10.8–14) | 20.5 (14–49.3) | 90% in all |
| latin | 18.5–19.3 | 15.4 (10.8–35.5) | 22.6 (15.5–39) | 39.6 (35.5–58.5) | none | none | 0.26 to 0.56% |
| random-quotient | 14.2–14.5 | 9 (8.8–9.5) | 9 (8.8–9.5) | 19.5 (12.5–23.5) | 12.3 (9.8–22) | 27.4 (13.8–29.5) | 90% in all |
| random-dihedral | 18.7–19.7 | 7.4 (6.8–8.8) | 6.5 (6.5–8.3) | 18.9 (13.3–23.5) | 13.9 (9.3–20.8) | 21.6 (18.5–29.8) | 90% in all |
| random-latin | 5.9 | 13.1 (12–16.8) | 13.9 (12.3–17.8) | 34.3, 5 dashes by 40 | none | none | 0.16 to 0.37% |
| random-function | 14.4–19.7 | 1.4, from `c` alone | 1, from `c` alone; 10% at 25.1 (19.3–38.8) | 28.5, 29.3, 31.3, 3 dashes by 40 | none | none | 1.5 to 2.3% |

At the end latin has 95 to 98% of the other held-out triples, random-latin 50 to 90%, random-function 85 to 98% and once 20%. (With the dihedral group 2% of the answers are 0 whatever `a` and `b`, so its `S` comes
early.) Chance on the hidden pairs is 1.03%. On all 48,000 hidden triples random-function has 0.7 to 1.1% at the end, the Latin squares 0.00 to 0.26%. A likely reason: the answer of a hidden pair is
the symbol that its row and its column have never shown. "No table stage" is `P10` at most 1,000 updates after `H`: logarithm 6 of 6, random-quotient 6 of 6, random-dihedral 6 of 6, renamed 2 of 6, plain 8 of 42.
Exact tests, one-sided: `P90` by 60,000 in 6 of 6 against 10 of 42, p = 0.0007; no table stage in 6 of 6 against 8 of 42, p = 0.0002, and against 2 of 6 renamed runs, p = 0.03.

**Readings of the last states** (`why symmetry read`; the scores on all triples, shares of their mean square; checked against `analyze` and the shares of seed 4 in the README of `capri_milli_mixed`).
The shape of the clock over the wrong candidates, in the names of the rule's own group, is 0.45 to 0.92 for logarithm, 0.74 to 0.85 for random-quotient, 0.35 to 0.43 for random-dihedral and
0.41 to 0.69 for the renamed runs that got the hidden pairs. Under foreign names it is 0.002 at most for the Latin squares and 0.003 to 0.012 elsewhere.

Before the last block, the state at `b` as a function of `x`: the share of its power in the six strongest waves of the rule's names, and in the six strongest characters. A
function without structure has a little above 6/48 = 0.125 in either.

| Rule | six waves | six characters |
| --- | --- | --- |
| plain, at 160,000 | 0.16 to 0.49 | 0.74 to 1.00 |
| latin | 0.15 to 0.23 | 0.73 to 1.00 |
| renamed, with a table stage | 0.21 to 0.36 | 0.56 to 0.94 |
| renamed, without one (seeds 104, 105) | 0.55, 0.66 | 0.56, 0.45 |
| logarithm | 0.66 to 0.98 | 0.95 to 1.00 |
| random-quotient | 0.74 to 0.90, and 0.55 to 0.90 at update 10,000, 500 to 1,250 updates after `L` | 0.16 to 0.23 |
| random-latin | 0.23 to 0.34 | 0.22 to 0.36 |
| random-function | 0.14 to 0.31 | 0.70 to 0.99, and 0.34, 0.45 (seeds 104, 105) |

So with a random quotient the waves are there from the first moment on, and the clock's shape has 0.45 to 0.85 of the scores at update 10,000, while 15 to 51% of the
held-out triples are right. That fits the story that characters are what the table is built on. It is a reading: which basis `x` comes in was not changed by itself, only the rules.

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

## Limits

- One shape, one recipe, one share of hidden pairs; six seeds a rule. A run is stopped at 90% of the hidden pairs, and nothing says that these rules keep them.
- "Never" for the Latin squares means 60,000 and 40,000 updates of 441,047. After `a / b` that alone is weak, as 30 of 42 plain runs have not begun by 60,000 either; the
  weight is on the random quotient, where every run with a group is through by 30,000. There the Latin runs know only half to 90% of their other held-out triples at the end.
- A random quotient also takes away the numerator 0, whose answer `q = c` the plain rule teaches first. That this row makes the difference was not excluded for it; for the logarithm it stays and the table stage goes all the same.
- Of the renamed runs three have no hidden pairs at 60,000. That they get them later, as the plain ones do, was not run.
- One group besides the sum was tried.
- `T` weighs one product at a time. What does order the standstills is open; the shortest are those with a random quotient and a group.

## Commands

```sh
cd experiments/capri_milli_mixed; cargo build --release; cargo test --release symmetry
cargo test --release a_run_is_the_recipe -- --ignored      # on the card: the plain rule is the recipe line by line, a run goes on bit for bit
target/release/capri-milli-mixed why symmetry rules 100 101 102 103 104 105
target/release/capri-milli-mixed why symmetry train --minutes 4.5 --cap 60000 RULE:SEED...    # again until all are done
target/release/capri-milli-mixed why symmetry times RULE:SEED... LOG...
target/release/capri-milli-mixed why symmetry read RULE:SEED... RULE:SEED=WEIGHTS...
```

Runs in `runs/why/symmetry/RULE/sSEED`, readings and the times of the plain runs beside them. Shared code: `Recipe::resume` in `src/recipe.rs`, a new method that nothing else calls.

## Design after the review (written before its runs)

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
