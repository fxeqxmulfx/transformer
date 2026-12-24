# With equal row powers, what in the first weights still tells the winners?

Track *fit-learned* of S16. Code: `src/race_fit.rs`, `src/race_fit/quantities.rs`, `src/race_fit/learn.rs`, command `fit`.

## Answer

With the 48 row powers made equal, what the start decides can be read far better than was thought, up to a wall, and the wall has a place.

- **How much is decided.** On the whole table two networks from one even start end with wave sizes that correlate at 0.977: the start is nearly everything. With two different halves they agree at 0.670.
- **How much is read.** A linear sum of 206 quantities of low order, fitted to 200 starts and frozen, foretells the sizes on 100 new starts with 0.62 on halves and 0.66 on the whole table, and puts the six largest above the others in 82 to 85% of
  the pairs. That is 57% of what the start decides whatever the half, and 44% on the whole table. The best score known had 66% of the pairs at epoch 300; there this one has 76%. With natural powers 74% of what the start decides about the
  sizes is read at epoch 100 and 65% at 300, where the row power alone reads 48% and 41%.
- **What it is.** First the *self copy* `C_k = Re Σ_i u_i w̄_i`, how much of the wave `Up` and `Down` together hand through (−0.40). At the first weights every cell answers `a`; the odd half of the activation adds `(g/4s) C_k` to that wrong answer, and the
  loss pushes the wave down in proportion. It is a cause: shuffle the copies and the winners go with them. After it, each worth 0.1 to 0.2: the pace `Σ (|uv|² + |uw|² + |vw|²)`, more cosine than sine, the overlaps with the other waves.
- **Where the rest sits.** In phases, and not in one wave at a time. Turn 23 waves and the 24 *left alone*, with every quantity of their own unchanged, keep only 0.62 of the variance of their order (whole table; of 0.98). So no score that looks at each wave
  by itself can pass 0.79 there, however clever. Of the 0.98, 0.43 is read, at most 0.19 is a wave's own and unread, and at least 0.36 belongs to how the phases
  of the waves sit together.
- **Since when.** There is no moment. The copy tells first, the row power within ten updates, the pace by update 30, the drives last (an order in time; the steps between them were not tested by intervention). Relations between waves do their part in the first 100 updates, the origin of the logarithm after them, through the drives.

## Question

The power of a wave in the first number table orders winners above losers, but networks whose 48 powers are made equal keep about half of
their winners, and no score of the first weights says which. Is it carried by some quantity of low order that nobody has written down? If
so, a regression over many networks finds it. If not, following the winners back in time says when the choice becomes readable and out of
what.

## Design

- Starts 3001 to 3300, used by nobody before. The table of each is changed so that the 47 waves have equal powers in the normalized rows, to
  1 in 10,000 (48 has half, as a wave with one pattern); the constant, the row of 0, the raw length of each row, `Up` and `Down` stay.
- Three networks a start, 1000 updates (100 epochs): `first` (the half and batches of its seed), `second` (another half and order), `whole`
  (the whole table in minibatches, as many updates). `first` and `second` share the start alone, so their correlation is the ceiling: a
  score of the start that explains everything the start decides has with one network the correlation √r₁₂.
- The outcome is graded: `ln size` of the wave (`Σ A B C / 8` over the units) at epoch 100, standardized over the 47 frequencies of the network. 48 is
  left out everywhere. Beside it: the area under the curve (AUC) for the six largest. Some starts go on to epoch 300 to check that epoch 100
  tells the winners there.
- 42 quantities of each wave (`quantities.rs`), all of them unchanged by a renumbering of the units and by `x → 1/x`. Choice on the starts
  3001 to 3200, test on 3201 to 3300, the choice committed before the test is read.

## Predictions, written before any network of this design was read

1. The order at epoch 100 against the winners at 300: AUC 0.97 or more.
2. Two networks of one even start agree at r₁₂ = 0.45 (0.35 to 0.55); `whole` with one half at 0.55. Networks of different starts at 0 ± 0.02.
   (From the crossed runs, 0.65 with natural powers, and row power at 0.54: (0.65 − 0.29) / (1 − 0.29) = 0.5.)
3. All 42 quantities together at epoch 0, linear, on the test starts: correlation 0.30 (0.2 to 0.4) with one network, that is a fifth of
   what the start decides (0.09 of 0.45). AUC 0.68.
4. The best single quantity is the self copy `Re Σ u w̄`, with −0.20; then the pace, +0.18. The drive at most 0.08.
5. The unusual ones (ellipticity, the doubled and mirrored planes, doublings, the row of 0) each at most 0.04, not told from 0.
6. Row power, equal at epoch 0, tells by itself 0.2 at epoch 3, 0.4 at epoch 8, 0.6 at 20, 0.75 at 45. The drive tells less than the row
   power until epoch 45.
7. What the row power at epoch 8 is made of can be read at epoch 0 to R² = 0.5 (self copy and pace), but the rest of the chain is lost to the
   half and the batches.

Added while the first networks were training, before any was read. The first loss is about 126 because every cell answers `a`; once that is
cancelled, the logits `⟨r_a + J r_b, r_q⟩` of the other classes are still random numbers of size 16 and the loss wants all of them small. The row waves
that overlap with other waves make more of these numbers, so they should be pushed down more. So 20 columns more, 62 in all: *crowding*, the power of the
overlaps of `e_k`, of `J e_k`, and of what the units make of them, with the 46 other waves; and `Σ_i |u|²` and so on weighted by the unit's
whole content.

8. Crowding of the rows at epoch 0: −0.10 (both columns); of the units, up to −0.10. If they are 0, the second push is common to all waves.

### What was seen, and the second round of expectations

Read first: 60 starts of the choosing part (3001 to 3060), arms `first` and `whole`. Two things came out larger than foretold. The networks of one even
start agree far better (first and second 0.66 on 6 starts, first and whole 0.77), and the quantities at epoch 0 foretell far more: 0.56 (five folds) with the
network on the whole table. The self copy alone gives −0.41, and next to it stands a quantity that I had called unusual: the *cosine excess* `Re(e·e)`, +0.16.

*Why the self copy (derived).* In the first updates the loss is `mean(z_a − z_{a/b})`, and the odd half of the activation puts
`(g/4s) C_k`, `C_k = Re Σ_i u_i w̄_i = Re e_k* Upᵀ… Down e_k`, on the logit of `a`. The rows' own gradient of that is along `e_k` itself: the wave
shrinks where it copies itself and grows where the random matrices happen to write it with the wrong sign.

*Why the cosine excess (derived, a mechanism to be tested).* Every wave is pushed to `w = −κ u` in every unit, to cancel the answer `a`. Then
`Re u v̄ w̄ = −κ |u|² Re v`: the drive no longer asks for matched phases of three waves but for a *real* `v = U_i · J e_k`, negative. The real part of `v`
reads the cosine part of the wave alone, so a wave with more cosine than sine gets the larger drive. The absolute phase counts because one table serves
`a`, `b` and `q`, and `x = 1` is the origin of the logarithm.

Expected, written before the runs (starts 3001 to 3060, half and batches of `first`):

9. The first update pulls the rows by the copies: `pull_rows` against `copy_uw` below −0.9 at epoch 0, and `pull_rows` or `step_rows` foretells the winners
   better than the copy, by 0.02 to 0.05.
10. `copies` (the 47 self copies shuffled among the waves by the least change of `Down`): the outcome follows the new copies at −0.38 ± 0.05 and
    the old ones at 0 ± 0.04.
11. `turned` (each wave turned as a whole, 23 to sines and 24 to cosines; no length, copy or overlap changes): correlation of the outcome
    with being a cosine +0.20 (0.12 to 0.28); by chance 0 ± 0.02.
12. `planted` (six random waves get the six lowest copies and are turned to cosines): 0.45 of them end among the six largest, against 0.13.
13. In the networks at epoch 20 to 45 `v` is real: `Re Σ v² / Σ |v|²` is well above 0 in the winners. In the first round nobody looked, because
    the drive depends only on the three phases together.

### Third round of expectations, after the work was taken up again

Read before these were written: on the 60 starts the regressions with the pulls (all 78 quantities 0.62 against the mean of `first` and `whole`), and the arms `copies`
(60 networks) and `turned` (60): the outcome follows the new copies at −0.38 and the old ones at 0.00; a wave turned to a cosine gains +0.14. But the turned networks agree
with the untouched ones at only 0.52, though powers, copies and overlaps are the same, and the copies' shuffle leaves 0.79. So the absolute phases carry about half of the
outcome, far more than "more cosine than sine" (0.14² = 0.02). Is a wave's phase its own affair, or one of all waves together (the square of the activation makes
the wave `k` out of `j` and `k − j`)? Three things are added:

- arm `partly`: 23 waves drawn at random are turned by random angles, the 24 others are left alone, the copies put back. Is the order among those left alone kept?
- arm `again`: the whole table in another order: the agreement of `whole` and `again` is what the start decides if no half leaks.
- 14 columns: the first pushes on `Up` and `Down` are `−G Downᵀ` and `−Upᵀ G` with `G` the Gram matrix of the rows (from the loss `z_a − z_{a/b}` and the odd half of the
  activation), and `G e_k` is not along `e_k`. So the copies through `G`, the powers of these pushes and what they add to the drive; and sums over single units (`aligned` and so on).

14. `partly`: agreement among the waves left alone 0.80 (0.70 to 0.90), among the turned 0.45 (0.35 to 0.55).
15. `whole` against `again`: 0.93 (0.88 to 0.97).
16. The columns through `G` raise the correlation over five folds at epoch 0 by 0.03 (0.01 to 0.05).
17. All columns on 200 starts at epoch 0: 0.63 over five folds against the mean of `first` and `whole`; on the test starts 0.57 with `first`, 0.60 with `whole`.
18. All products of two columns beside the columns add 0.02 or less: what is missing is not a low power of these quantities.

A sweep without a choice of mine: every monomial of degree 1 to 4 in the six numbers `Re u, Im u, Re v, Im v, Re w, Im w` of a unit that `x → 1/x` leaves alone, summed over
the 128 units (108 sums). If the start decides a wave's fate through a low power of what single units read and write of *that wave*, these hold it.

19. The sums alone at epoch 0: 0.50 (0.45 to 0.55) over five folds; beside the listed columns they add 0.01 or less.

Seen since (choosing starts only): on the whole table two orders of the batches agree at 0.977 (60 starts), so there the start decides nearly everything; the listed quantities read
0.605 of that at epoch 0, 0.70 at 3, 0.78 at 8. All sums over the units add 0.01, products of quantities nothing. And 14 failed: turning 23 waves lowers the agreement among the 24
*left alone* to 0.55 (turned: 0.38). A wave's fate is not its own. Which joint property of all phases is it? Two more arms and six columns.

- `shifted`: the rows are renamed `x → 5^τ x`, `τ` at random. Every wave turns, by `2πkτ/96`. This is exact: no row is normalized again, all copies, overlaps, the Gram matrix *and* the
  relations of three waves `j + l = k` (`u_j u_l w̄_k`) stay. What changes is where the origin `x = 1` lies, that is the drive (by the phase `−kτ`) and the real parts.
- `shaken`: turning disturbs the lengths of the rows, and normalizing them moves the waves left alone by a little. This control gives all waves as much noise without turning any.
- `triad_*`: the square of the activation pushes `w` along `−(u²)_k` and `u` along `−(u w)_k`, sums over all `j + l = k`.

20. `shaken`: 0.95 or more. If it is below 0.85, `partly` says little.
21. `shifted` agrees with the untouched network at 0.70 (0.60 to 0.80), above `turned` (0.52): half of what turning destroys is in the relations of three waves, the other half in the
    origin.
22. The triads raise the correlation at epoch 0 by 0.01 to 0.03.

### The choice, frozen before the test starts were read

On the choosing starts 3001 to 3200 (five folds, against the mean of `first` and `whole`): one quantity 0.42 (`copy_uw`) or 0.455 (`pull_rows`); six (`copy_uw`, `pace`, `cosine_excess`, `crowd_turned`, `crowd_rows`,
`ellipticity`) 0.53; the 98 listed 0.637; these and the 108 sums over the units 0.648. The triads added 0.006 (22 failed: 0.01 to 0.03 expected). Frozen: ridge regressions fitted to 3001 to 3200
with these five lists at epoch 0, and with the 98 at epochs 1, 3, 8, 20 and 45, by the commands `fit learn joint triads-one.csv,triads-two.csv,test.csv first 0 LISTS first+whole test`. For the shared
networks with natural powers: the same lists with `row_power`, fitted to 1001 to 1130, tested on 1131 to 1200.

23. Test, 3201 to 3300, epoch 0: the 98 and the sums together 0.60 with `first`, 0.60 with `second`, 0.62 with `whole` (each ± 0.03); AUC for the six largest 0.82; starts one further on 0.00 ± 0.02.
24. `first` and `second` agree at 0.66 (0.62 to 0.70) on the test starts. So the forecast reads 0.36 of 0.66: 55% of what the start decides whatever the half, and on the whole table 0.38 of 0.98.
25. Natural powers: `row_power` alone 0.50, with `copy_uw` 0.60, all 0.70 (AUC 0.90).

Read on the test: the natural networks foretell to 0.789 ± 0.006 at epoch 100 (AUC 0.902), better than expected (25 failed on the good side; `row_power` alone 0.648, expected 0.50). To know what part of the start's
decision this is, 30 of these test starts (1131 to 1160) are trained on another half in another order (`twin`) up to epoch 300.

26. `natural` and `twin` agree at 0.75 (0.70 to 0.82) at epoch 100 and at 0.65 (0.58 to 0.72) at 300; the frozen score has 0.76 with `twin` at 100. So at epoch 100 about 0.8 of what the start decides is read.
27. A regression fitted to the outcome at 300 of 1001 to 1130 has 0.68 (0.64 to 0.72) on the test, AUC 0.89.

### After the interventions on the phases were read

`shaken` 0.988 (20 networks): the noise of normalizing again is nothing. 21 failed: `shifted` agrees with the untouched network at 0.51, no better than `turned` (0.52); with the untouched network on the *whole* table 0.54
against 0.48, where the untouched one on the half has 0.77. So nearly all that turning destroys lies in the origin `x = 1`, that is in the phase of each wave against the clock, and the relations of three waves carry little.
Yet waves left alone, whose own phases stay, lose their order when others turn. So what a wave's phase gives it depends on what the others' phases give them. When do the left alone part? `partly` and `shifted`
again for 30 starts, saved on the way (`fit parting`).

28. Among the waves left alone the sizes agree at 0.98 at epoch 3, 0.95 at 8, 0.85 at 20, 0.75 at 45, 0.55 at 100: a slow parting that the race then multiplies. Their drives part first: 0.9 at 3, 0.7 at 8.
29. `shifted`: sizes 0.95 at 3, 0.85 at 8, 0.75 at 20, 0.65 at 45; the drives from about 0 at the start to 0.3 at 8 and 0.5 at 45: a drive grows anew in the units whose amplitudes are large, whatever the phases.

A test of the regression by intervention: fitted anew to the starts 3061 to 3200, which nobody changed, and read at the *changed* starts 3001 to 3060 (`fit learn foretell`).

30. It foretells the changed networks as well as untouched ones (0.55 to 0.60 on the half), the score of the old start foretells them worse (0.35 to 0.50), and the change of the score goes with the
    change of the outcome: 0.55 for `copies` (whose cause it reads), 0.25 for `turned`, `partly` and `shifted` (whose cause it reads badly).

The waves left alone in `partly` keep every quantity of their own, so no score made of a wave's own quantities can have more of the variance than the agreement among them. On the half that bound (0.55) contains what
the half does. On the whole table it does not; so 40 starts again there (`partly-whole`, `shifted-whole`, compared with `whole`, same batches).

31. Among the waves left alone 0.62 (0.55 to 0.70), among the turned 0.42; `shifted-whole` 0.58.

Added with it: 24 of the untouched even networks (3001 to 3024) went on to epoch 300. The same regression, fitted to 3061 to 3200, read there:

32. At epoch 300: correlation 0.52 (0.46 to 0.58), AUC 0.80 (0.76 to 0.84); the best score known before had 0.66.

### After the review: what is measured again, expectations

A reviewer repeated the numbers with his own reader and found four mistakes of reasoning; they are taken up in *What the review changed*. The deciding one: a shifted table on the *half* meets other cells, so
`shifted` against `turned` there compared nothing. Everything about phases is now measured on the whole table, on starts 3241 to 3270 that neither of us had changed (24 each, 12 for the last two), with the batches of `whole`:

- `all-turned-whole`: all 47 waves turned by random angles, copies put back; `shifted-whole`: as before, now saved on the way;
- `signs-whole`: 24 waves drawn at random change their sign; `reversed-whole`: the rows renamed `x → −x`, a shift by 48, which changes the sign of the 24 odd waves and keeps every relation between waves. Both are the
  reviewer's arms (20 starts), repeated;
- `negated-whole`, new: all rows change their sign, `r → −r`. *Derived:* the numbers `h` that the units read change their sign, and with `f = o + e` (odd and even half) the network from `−r` is, at every update, the network from `r` with `o − e`
  in place of `o + e`. So this start changes nothing but the sign of the even half. In the language of waves: every product of an even number of waves stays (copies, powers, the relations of four waves that the
  cube in `o` makes), every product of three changes its sign (`j + l = k`, and the drive).

If the early relations are those of three waves, a random choice of signs breaks half of them and leaves the other half, and the reversal of all must cost about twice what random signs cost. Write the outcome as `S + T`, `T` odd in the
signs, of variance `t`: random signs lose `t`, the reversal loses `2t`. From the reviewer's numbers, all waves, epochs 3 / 8 / 20 / 100: random signs lose 0.08 / 0.24 / 0.38 / 0.47, of which 0.01 / 0.04 / 0.13 / 0.37 by the change against `x = 1` that `x → −x` makes too.

33. `negated-whole`, agreement of `ln size`: 0.85 / 0.53 / 0.26 / 0.15 at epochs 3 / 8 / 20 / 100 (± 0.08), far below `all-turned-whole`. If the relations were of four waves it would be 0.93 or more at epoch 8.
34. `all-turned-whole` 0.92 / 0.78 / 0.61 / 0.42 (± 0.04); `shifted-whole` 0.99 / 0.96 / 0.84 / 0.60.
35. Among the waves whose own sign stays: `signs-whole` 0.93 / 0.80 / 0.68 / 0.64, `reversed-whole` 0.99 / 0.99 / 0.97 / 0.88.
36. On the processor (12 starts, 3271 to 3282, 20 epochs), waves whose sign stays under random signs, epoch 8, by the share of the even half that is kept: 1 → 0.82, 0 → 0.95, and one half → 0.92, for the loss of
    three-wave relations is of second order in their strength (0.05 + 0.13/4). With one variance of AdamW for each matrix 0.82.
37. The columns again, by what they see. 19 of the 98 see the phases of other waves (8 pulls and steps, triples 2, doublings 3, triads 6); the reviewer counts 24, but the five others (`turn_square`,
    `constant_along_square`, the three `side` copies) hold nothing of other waves and move only by the noise of normalizing: `shaken` moves them as much.
    On the test, whole table: columns blind to every phase 0.55, those a shift keeps 0.56, those blind to the other waves' phases 0.62, all 0.65.
38. Two even networks on different halves at epoch 300: 0.54 (24 starts, 16 of them the reviewer's networks); the frozen score 0.46 with one, 0.49 with the other: 40% to 42% read.

Seen since: `negated-whole` 0.88 / 0.66 / 0.47 / 0.32 (33 fails after epoch 3: the reversal costs less than foretold, though 1.7 times what random turns cost at epoch 8). The last thing the reviewer proposes is a score that follows
the products of three waves over the first updates. The shortest such score is the network itself, imitated for 80 or 200 updates with *other* batches: whatever it holds is a function of the start. `fit imitate` does this
for starts 3001 to 3100 (fit) and 3201 to 3300 (test), once with the whole activation and once without its even half; the same 98 columns are read off the imitation and a regression foretells `whole` at epoch 100.

39. Read off the start itself 0.65. Imitated with the whole activation 0.77 after 80 updates, 0.87 after 200. Without the even half 0.66 and 0.68: running on adds next to nothing, so what the columns of the start miss comes in through the even half.

## Results

All numbers are means over networks with standard errors. "Test": the regressions were frozen in commit `1f38806fa`, before any test start was read.

**What the start decides.** Correlation of `ln size` at epoch 100, 47 waves:

| two networks with | networks | correlation | of another start |
|---|---|---|---|
| the same even start, another half, another order | 100 (test) | 0.670 ± 0.010 | 0.03 |
| the same even start, half against whole table | 100 (test) | 0.771, 0.767 ± 0.007 | 0.02 |
| the same even start, whole table, another order | 60 | 0.977 ± 0.001 | |
| the same start with natural powers, another half, another order | 30 (test) | 0.836 ± 0.009; at epoch 300 0.723 ± 0.015 | 0.00 |

**What the first weights foretell, equal powers.** Ridge regressions fitted to 3001 to 3200:

| quantities at epoch 0 | five folds | test, `first` | `second` | `whole` | AUC, `first` / `second` / `whole` |
|---|---|---|---|---|---|
| the self copy `Re Σ u w̄` alone (sign −) | 0.421 | 0.402 ± 0.013 | 0.398 | 0.424 | 0.72 / 0.71 / 0.72 |
| the first pull of the loss on the rows alone | 0.455 | 0.443 ± 0.012 | 0.438 | 0.464 | 0.74 / 0.72 / 0.74 |
| copy, pace, cosine excess, crowding (2), ellipticity | 0.528 | 0.493 ± 0.011 | 0.496 | 0.532 | 0.77 / 0.76 / 0.78 |
| the 98 listed | 0.637 | 0.614 ± 0.008 | 0.608 | 0.650 | 0.83 / 0.81 / 0.85 |
| **and the 108 sums over the units** | 0.648 | **0.619 ± 0.009** | **0.614** | **0.657** | **0.84 / 0.82 / 0.85** |

With starts one further on every score has 0.00 to 0.03. A score that read all that the start decides whatever the half would have √0.670 = 0.82. So the last line reads `0.617² / 0.670` = 57% of it, and on the whole table
`0.657² / 0.977` = 44%. At epoch 300 (24 even networks, outside the fit) the correlation is 0.460 ± 0.023 and the AUC 0.763 ± 0.019; the best score known had 0.66.

Of the parts, over five folds: the quantities that do not change when waves are turned 0.55, those that do 0.31, the exact pulls 0.46, all 0.63. The columns through the Gram matrix add 0.001, the triads 0.006, the 108 sums 0.011,
the 465 products of 30 columns −0.008. The ends of the list are reached: **no further sum of low order over the units, about one wave, helps.**

Single quantities at the start against `whole` (200 starts, each ± 0.01): pull on the rows +0.44, self copy −0.41, copies through the Gram matrix −0.37, `|ŵ|²` weighted by the unit's content +0.19, pace +0.17, `Σ max(Re u v̄ w̄, 0)` +0.16,
cosine excess `Re e·e` +0.16, size +0.14, crowding of the rows +0.14 and of their quarter turn −0.11, ellipticity `|e·e|²` +0.12, drive +0.12. Nothing (within ± 0.02): `e* J e`, participation over the channels, the constant row and the row of 0 along the wave,
the planes of `2k` and `48 − k`, the copies `u v̄` and `v w̄`, the doublings.

**With natural powers** (shared networks, fitted to 1001 to 1130, tested on 1131 to 1200):

| quantities at epoch 0 | epoch 100 | AUC | epoch 300 | AUC |
|---|---|---|---|---|
| row power | 0.648 ± 0.009 | 0.839 | 0.547 ± 0.011 | 0.819 |
| row power and self copy | 0.700 ± 0.008 | 0.862 | | |
| the 98 listed | 0.779 ± 0.006 | 0.899 | 0.659 ± 0.009 | 0.882 |
| and the 108 sums | 0.789 ± 0.006 | 0.902 | 0.679 ± 0.010 | 0.879 |

The same scores read the twins, which share the start alone, as well: 0.787 ± 0.012 at 100 and 0.686 ± 0.014 at 300 (30 starts; row power alone 0.631 and 0.546). So of what the start decides about the *sizes* the row power reads `0.631² / 0.836` = 48% at epoch 100
and `0.546² / 0.723` = 41% at 300, all quantities together 74% and 65%. In naming the winners it is no better than the frozen score of `prediction` (AUC 0.890 without 48, another definition of winning).

### What the interventions say

60 even starts (3001 to 3060), the same half and batches as the untouched network. `fit kept` lists what each leaves of the 98 quantities.

| changed in the start | left as it was | agreement with the untouched network | with the untouched one on the whole table (untouched itself: 0.773) |
|---|---|---|---|
| noise as much as normalizing again makes | all | 0.988 ± 0.001 (20) | |
| the 47 self copies shuffled | all but copies and pulls | 0.794 ± 0.009 | 0.585 ± 0.016 |
| all waves turned, to cosines or sines | what no turn sees (0.96 to 1.00) | 0.517 ± 0.016 | 0.476 ± 0.021 |
| 23 waves turned at random | the same, and all that is the other 24 waves' own | 0.465 ± 0.021 | 0.478 ± 0.023 |
| ... among the turned | | 0.384 ± 0.029 | |
| ... among the 24 left alone | | **0.554 ± 0.023** | |
| the rows renamed `x → 5^τ x` | that and every relation of three waves, exactly | 0.513 ± 0.016 | 0.543 ± 0.017 |

1. **The self copy is a cause.** The outcome follows the new copies at −0.379 ± 0.017 and the old ones at 0.002 ± 0.018. The regression, fitted to other starts, foretells the *change* of every wave's size with 0.905 ± 0.003.
2. **More of a cosine is a cause, a small one:** +0.142 ± 0.016. Six random waves given both advantages take 0.361 ± 0.021 of the six first places (the same six in the untouched network 0.153 ± 0.017, by chance 0.128).
3. **The phases against the origin `x = 1` hold a third to a half of the choice.** Renaming the rows turns every wave by a multiple of its number and leaves all else to the last digit; it costs as much as turning all waves at random. One table serves
   `a`, `b` and `a / b`, so the clock's drive `Re Σ u v̄ w̄` sees the phase of a single wave.
4. **A wave's fate is not its own.** The waves left alone keep every quantity of their own. Whatever function of a wave's own readings one may write down, it gives them the same value in both networks, so its correlation with the outcome is at most
   `√0.554` = 0.74 on these cells (derived: the covariance of two outcomes that share the readings is the variance of what the shared part foretells). 45% of the variance is what the *other* waves' phases do.
5. The regression reads the change that a turn makes badly: 0.35 ± 0.02 (`turned`), 0.34 (`partly`), 0.32 (`shifted`), 40 starts each, against 0.905 for the copies. So this is where the unread part sits.

### Followed back in time

Correlation (five folds, 200 starts) with which all 98 quantities at one epoch foretell the outcome at 100, and the *forecasts* of later epochs:

| read at epoch | 0 | 1 | 3 | 8 | 20 | 45 | 70 |
|---|---|---|---|---|---|---|---|
| outcome, whole table | 0.605 | 0.641 | 0.700 | 0.778 | 0.876 | 0.960 | 0.988 |
| only what no turn changes | 0.55* | | 0.643 | 0.728 | 0.831 | 0.940 | |
| only what a turn changes | 0.31* | | 0.528 | 0.672 | 0.839 | 0.950 | |
| forecast of epoch 8 | 0.82 | 0.87 | 0.95 | | | | |
| forecast of epoch 45 | 0.65 | 0.69 | 0.75 | 0.84 | 0.95 | | |

(* against the mean of `first` and `whole`, where all have 0.637.)

Single quantities, against `whole` at 100:

| | 0 | 1 | 3 | 8 | 20 | 45 |
|---|---|---|---|---|---|---|
| self copy | −0.41 | −0.48 | −0.53 | −0.58 | −0.63 | −0.69 |
| row power (equal at 0) | 0.01 | 0.39 | 0.48 | 0.55 | 0.59 | 0.66 |
| pace | 0.17 | 0.34 | 0.50 | 0.62 | 0.69 | 0.75 |
| `Σ max(Re u v̄ w̄, 0)` | 0.16 | 0.27 | 0.41 | 0.52 | 0.60 | 0.72 |
| drive | 0.12 | 0.17 | 0.23 | 0.32 | 0.47 | 0.69 |
| `|Σ u v̄ w̄|²` | 0.03 | 0.10 | 0.20 | 0.32 | 0.48 | 0.69 |

The order is this. At epoch 0 the copy is there. Its pull is one on the rows (derived), and after ten updates the row power, equal at the start, already tells 0.39. The pace of the wave follows (0.50 at epoch 3), and the drive comes last (0.47 at 20). Each of these is foretold well from
the start: row power at 8 by 0.91, `|û|²` 0.90, copy 0.92, size 0.86; the drive, which is the phases' part, least, 0.83 at 8 and 0.73 at 20. There is no epoch at which the choice falls. The knowledge that a list of low order can hold comes in evenly with the
logarithm of the time, 0.06 to 0.10 for each factor of 2 to 3, and what the start could foretell fades at the same pace.

**When the changed networks part from the untouched ones** (30 starts, same cells, correlation of the sizes at the same epoch, here not of their logarithms; errors 0.01 to 0.02 up to epoch 20, 0.05 at 100):

| epoch | 1 | 3 | 5 | 8 | 12 | 20 | 45 | 70 | 100 |
|---|---|---|---|---|---|---|---|---|---|
| 23 waves turned: the 24 left alone | 0.98 | 0.94 | 0.90 | 0.82 | 0.75 | 0.69 | 0.62 | 0.56 | 0.46 |
| the turned ones | 0.97 | 0.92 | 0.86 | 0.78 | 0.68 | 0.60 | 0.50 | 0.42 | 0.35 |
| logarithm shifted, all waves | 0.99 | 0.97 | 0.95 | 0.91 | 0.84 | 0.75 | 0.64 | 0.54 | 0.44 |
| its drives | 0.02 | 0.02 | 0.03 | 0.05 | 0.07 | 0.15 | 0.36 | 0.44 | 0.41 |

So the phases act twice. *First, in some 100 updates, through the relations between waves*: at epoch 8 a random turn has cost the waves left alone 0.18 and the turned ones 0.22, the shift, which keeps those relations, 0.09.
*Then, from epoch 10 to 100, through the origin*: the shifted network holds to the old order while no wave has a drive to speak of, and leaves it as the drives grow, which start from other values and come only half of the way to the old ones.

(The largest waves weigh more here: on the same 30 starts the logarithms of the waves left alone agree at 0.519 at epoch 100. These networks were trained on the processor and compared with ones of the card; control: 12 untouched starts trained on both agree at 1.00 at every epoch.)

## The predictions

| | foretold | seen | held |
|---|---|---|---|
| 1 | order at 100 names the winners at 300, AUC 0.97 | 0.977 ± 0.004 (24) | yes |
| 2 | one even start: 0.45, `whole` 0.55 | 0.670, 0.77 | no, much more |
| 3 | all at epoch 0: 0.30, AUC 0.68 | 0.61 to 0.66, AUC 0.82 to 0.85 | no, much more |
| 4 | best: self copy −0.20, then pace +0.18; drive at most 0.08 | −0.41 (the pull made of it +0.44), +0.17, 0.12 | the order yes, the size no |
| 5 | the unusual ones 0 | cosine excess 0.16, ellipticity 0.12; all others 0 | partly |
| 6 | row power 0.2 at 3, 0.4 at 8, 0.6 at 20, 0.75 at 45; drive below it until 45 | 0.48, 0.55, 0.59, 0.66; yes | partly: it comes earlier |
| 7 | row power at 8 from epoch 0: R² 0.5 | 0.91² = 0.83 | no, much more |
| 8 | crowding of the rows −0.10 in both | +0.14 and −0.11 | half; the sign of the first is wrong and unexplained |
| 9 | pull and copy below −0.9; pull better by 0.02 to 0.05 | −0.93; by 0.03 | yes |
| 10 | new copies −0.38, old 0 | −0.379, 0.002 | yes |
| 11 | cosine +0.20 (0.12 to 0.28) | 0.142 ± 0.016 | yes |
| 12 | planted 0.45 | 0.361 ± 0.021 | no, less |
| 13 | `v` real in the winners at 20 to 45 | `Re Σv²/Σ|v|²` 0.05 at 20, 0.13 at 45, 0.31 at 100 in the six largest; others 0.02, 0.05, 0.12 | from 45 on |
| 14 | left alone 0.80, turned 0.45 | 0.554, 0.384 | **no: a wave's fate is not its own** |
| 15 | whole, two orders: 0.93 (to 0.97) | 0.977 | a little more |
| 16 | columns through `G` +0.03 | +0.001 | no |
| 17 | 0.63; test 0.57, 0.60 | 0.631; 0.614, 0.650 | yes, test a little better |
| 18 | products add at most 0.02 | −0.008 | yes |
| 19 | sums alone 0.50, add at most 0.01 | 0.574, 0.011 | nearly |
| 20 | noise 0.95 or more | 0.988 | yes |
| 21 | shifted 0.70, above turned | 0.513, as turned | **no** |
| 22 | triads +0.01 to 0.03 | +0.006 | no |
| 23 | test 0.60, 0.60, 0.62; AUC 0.82 | 0.619, 0.614, 0.657; 0.84, 0.82, 0.85 | yes |
| 24 | `first` with `second` 0.66; 55% read | 0.670; 57% | yes |
| 25 | natural: 0.50, 0.60, 0.70 | 0.648, 0.700, 0.779 | no, more |
| 27 | at 300: 0.68, AUC 0.89 | 0.679, 0.879 | yes |
| 28 | left alone 0.98 at 3, 0.95 at 8, 0.85 at 20, 0.75 at 45; drives first | 0.94, 0.82, 0.69, 0.62; drives not first | no: they part in the first 100 updates |
| 29 | shifted 0.95 at 3, 0.85 at 8, 0.75 at 20, 0.65 at 45; drives 0.3 at 8, 0.5 at 45 | 0.97, 0.91, 0.75, 0.64; 0.05, 0.36 | sizes yes, drives later |
| 30 | own score 0.55 to 0.60, old 0.35 to 0.50, change 0.55 for copies, 0.25 for the others | 0.59, 0.33 to 0.50, 0.905, 0.32 to 0.35 | yes, the change more |
| 32 | at 300: 0.52, AUC 0.80 (0.76 to 0.84) | 0.460 ± 0.023, 0.763 ± 0.019 | at the lower edge |
| 31 | whole table: left alone 0.62, turned 0.42, shifted 0.58 | 0.616 ± 0.025, 0.473 ± 0.035 (40), 0.598 ± 0.023 (30) | yes |
| 26 | natural twins 0.75 at 100, 0.65 at 300; the score on them 0.76, 0.8 of what the start decides read | 0.836, 0.723; 0.787; 74% | the twins agree more, the score as foretold |

**On the whole table** the same two interventions (compared with `whole`, same batches, ceiling 0.977 for another order): waves left alone 0.616 ± 0.025, turned waves 0.473 ± 0.035 (40 starts), logarithm shifted 0.598 ± 0.023 (30).
The frozen score has `0.657² = 0.43`, that is 70% of what any function of a wave's own quantities could have (0.616), and nothing of the 0.36 that is left.

## Derived, measured, guessed

- *Derived:* why the copy pushes a wave down (first gradient, above); the bound from the waves left alone; that a renaming `x → 5^τ x` keeps every quantity that a joint turn keeps.
- *Measured:* all numbers. *By intervention:* the copy, the cosine excess, the phases against the origin, the phases of the other waves.
- *Guessed:* that the early relations are those of three waves `j + l = k`, which the square of the activation makes. For it: a shift, which keeps them, costs half as much at epoch 8 as a turn, which breaks them. Against it: the six `triad` columns foretell next to
  nothing (0.09 together). Adam, which moves each weight by the sign of the sum of all waves' pulls, joins the waves too, and was not taken out here.

## Limits

One shape, one recipe, equal powers but for the natural networks. The outcome is the size at epoch 100, not the winners at 300; between the two the AUC is 0.977, but the correlation of all sizes 0.875. 48 is left out everywhere. "Order at most 4" holds for sums over the units of
one wave's readings; sums over pairs of units, and of three waves outside the listed triads, were not tried. A regression says what foretells, not what acts: only the four interventions do. Most of the test networks were trained on the processor and the choosing ones on the card, which makes no difference (control: 12 starts on both, 1.00).
The share "57% of what the start decides" takes the correlation of two networks for the variance that the start explains, which holds for standardized outcomes on the mean over the waves.
In naming the winners with natural powers nothing is gained over the score of `prediction`.

## Withdrawn

"With all row powers equal no score of the first weights says who wins." It does, in 82 to 85% of the pairs at epoch 100 and 76% at 300.

## Commands

    B=target/release/capri-micro-v2; R=runs/race/fit-learned/runs
    B fit train R first 3001 300            # also second, whole, again, copies, turned, partly, shifted, shaken, partly-whole, shifted-whole; `host` for the processor
    B fit read R choose.csv 3001 200        # every quantity at every epoch saved; test.csv: 3201 100
    B fit learn joint choose.csv,test.csv first 0 copy_uw,pull_rows,all,all+sums first+whole test
    B fit learn trace choose.csv whole whole
    B fit effects R 3001 60 ; B fit kept 3001 6 ; B fit parting R partly 3001 30
    B fit learn foretell choose.csv R 3001 60
