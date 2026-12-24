# With equal row powers, what in the first weights still tells the winners?

Track *fit-learned* of S16. Code: `src/race_fit.rs`, `src/race_fit/quantities.rs`, `src/race_fit/learn.rs`, command `fit`.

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
