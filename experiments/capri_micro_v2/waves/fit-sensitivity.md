# How a wave's strength depends on the first weights: the training in reverse

Track `fit-sensitivity` of S16. Code: `src/race_sensitivity.rs`, command `sensitivity`.

## Question

The powers of the 48 waves in the first number table order the winners above the losers in 85% of the pairs, but hold only 40 to 45% of what the
start decides. With all powers made equal about half of the winners stay, and no known score of the first weights tells which (0.66 of the pairs
at best). The outcome is a smooth function of the start for some 1500 updates. So what is its derivative, and of which formula is it
the derivative?

## Measures

- *Strength* of frequency `k`: `F_k = ln Σ_i |û_ik v̂_ik ŵ_ik|`, the logarithm of `size` of `waves.rs`. `û`, `v̂`, `ŵ`: the waves of a unit over the
  numerator, the divisor and the candidate. Over the frequencies 1 to 47 of one network, `F_k` after 450 / 700 / 1000 updates correlates with that after
  3000 by 0.79 / 0.85 / 0.90 (200 shared networks, read before anything else here; at the first weights 0.50, the table's power 0.54).
- 48 is left out of all numbers: it wins in half of the networks whatever the start.
- *Slopes*: `∂F_k(T)/∂(first weights)`, 45,184 numbers for each `k`, less their mean over `k`, because only what sets a wave apart from the others chooses.

## Method

- `reverse.rs` goes back through all updates of AdamW, with the exact Hessian of each minibatch times a vector.
- `graph.rs` gives the slopes of a formula of the first weights; `forms.rs` fits the slopes of formulas to the true ones: about 45,184 × 47 equations a
  network for a handful of weights, common to all networks and frequencies. The formula found this way has not seen any outcome.
- `sensitivity train` trains changed starts. A Gaussian start turned by an angle, `cos · start + sin · another start`, is again a Gaussian start; if `F`
  is a sum of forms of degree `d` in the turned part, the correlation of the outcomes is `Σ W_d cos^d`, `W_d` the share of degree `d`. A sign
  flip of a part leaves the even degrees and turns the odd ones: the correlation is `W_even − W_odd`.

## Expectations, written before any slope was computed and any network of this track was trained

1. The slopes agree with differences of real runs of 450 updates: along the slope of one frequency within 10%; along random directions
   correlation over the frequencies above 0.95. Where a step is a sign (the first updates) a small part is missed: under 5%.
2. Shares of the square of the slopes at 450 updates, plain starts: the table's own wave along itself 25%, the rest of its own wave 15%, the other waves of the
   table 15%, `Up` 25%, `Down` 20%. In `Up` and `Down` at least half lies in the planes of the own wave (chance 3% and 2%).
3. With equal powers the own planes of the units hold most of what is left, and the formula is `ln|û|² + ln|v̂|² + ln|ŵ|² − c · Re Σ û conj ŵ`: together these
   catch 60% of the square of the slopes.
4. As a score on networks not used, this formula orders winners above losers in 0.72 of the pairs with equal powers (known best 0.66), 0.90 with
   plain starts.
5. Sign flips with equal powers, strengths at 1000 updates against those of the unflipped start on the same cells: `Up` 0.35, `Down` 0.35, both 0.7. (The amplitudes are even in
   `Up` and in `Down`; the copy `û conj ŵ` is odd in each, even in both.)
6. Turned starts with equal powers: at cosine 0.9 of the table 0.7, of `Up` 0.8, of `Down` 0.8; at 0.5 the table 0.2, `Up` 0.35, `Down` 0.4.
7. The linear reach: along a turn towards another start the first-order formula foretells the change of the outcome with a correlation of 0.9 up to an angle of
   0.1, and 0.5 at 0.5.

Written after one network's slopes had been read (start 1001 with equal powers, 450 updates: own wave of the table 0.37 of the square, other waves 0.27, `Up` and `Down` in the
planes of the own wave 0.14, outside them 0.22), before the slopes of any other:

8. Half of the square of the slopes is outside the wave's own planes. The candidate: the Gram matrix `G = Σ_t r_t r_tᵀ` of the rows. The first pushes on `Up` and `Down` are `−G Downᵀ` and
   `−Upᵀ G` (they lower the wrong answer `q = a`), and `G e_k` is not along `e_k`: 96 random rows in 128 channels mix the waves by `|e_j·e_k|`, 95 terms of 1/11 each, about as much as the own
   term. So the formulas with `G` in them (`⟨Upᵀ G e, Down e⟩` and the like) should raise what is caught by at least 0.05 beyond all formulas without.
9. The rest is what the half of the cells leaks between the waves. On the whole table (`equal+whole`) the share outside the own planes falls from 0.49 to 0.30.

Written before any network of the recipe `others` was trained:

10. A causal form of the same question. With equal powers keep the start's `Up`, `Down` and 24 of its 47 waves and take the other 23 from another start (`others:500`), same cells. If a wave's strength
    is its own affair with the units, the order among the 24 kept waves stays (correlation 0.8 or more after 1000 updates); if it is an affair among the waves it goes. From the shares of the slopes: 0.6
    after 450 updates and 0.45 after 1000 on the half; on the whole table 0.1 more. The 23 new waves against the old ones: 0 ± 0.1.

Written before the operator and the reach were read:

11. *One operator for all waves.* If early training acts on a wave as a linear map `e_k → M e_k` that is the same for the 47 waves (they are small guests in a network that all others make),
    the slope of `F_k` in its own wave is `2 M e_k/⟨e_k, M e_k⟩`, and `M` learned from 46 waves foretells the slope at the 47th. With 92 examples in 128 channels at most 72% can be caught; expected 0.35 of
    the part at right angles to the wave, control 0 or below.

### After the work was taken up again

Read before these were written: the turned and flipped starts of 7 networks (seeds 1001 to 1007), the shares of the slopes of 1001 to 1003 with equal powers.

*What a slope says about the degree (derived).* The first weights are independent Gaussian numbers of variance `1/128`. Write the outcome `F_k`, less its mean over `k`, as a sum of
Hermite parts `F^(d)` of degree `d` in a part of the weights, with shares `W_d` of the variance. Then `E⟨∇F^(d), ∇F^(e)⟩ = 0` for `d ≠ e` and `E|∇F^(d)|² / 128 = d W_d Var F`, so

    D := E|∇F|² / (128 Var F) = Σ_d d W_d :   the mean degree.

A start turned by an angle keeps the correlation `ρ(c) = Σ W_d c^d` at cosine `c`, so `ρ(c) ≥ c^D` (Jensen), and `1 − ρ ≈ D (1 − c)` near 1. The slopes of one kind of run thus foretell another
kind of run with nothing fitted. A formula of degree 2 catches at most `2 W_2 / D` of the square of the slopes. With equal powers this holds for `Up` and for `Down`; for the table only about.

*What the sign flips say (derived).* Three flips and the whole split the variance into four classes: even in both `Up` and `Down` (with what depends on the table alone), odd in both, odd in one only.

12. From the slopes read so far (`|∇F|²` = 69, 0.21 of it in `Up`, 0.15 in `Down`; variance of `F` 0.047): mean degree 2.4 in `Up`, 1.7 in `Down`, about 5 in the table at right angles to the powers. The turned
    starts seen (0.71 and 0.73 at cosine 0.8) lie above the bound (0.58, 0.68), as they must, but nearer to degree 1.5: a small part of high degree must hold much of the slope.
13. The mean degree grows with the time: over all weights 4 to 5 after 100 updates, 9 to 12 after 450, 20 or more after 1000 updates. (The race multiplies: what grows as a power of itself gains degree.)
14. The whole start turned (`reach`): correlation of old and new outcome after 450 updates 0.95 at 0.1, 0.80 at 0.2, 0.40 at 0.4, 0 from 0.8 on. The slope foretells the *change* with a correlation of
    0.95 at 0.03, 0.8 at 0.1, 0.5 at 0.2, 0.2 at 0.4.
15. The formula whose weights were fitted to the slopes of 1001 and 1002 (`forms-two.txt`, 12 terms), as a score with equal powers: correlation with the strengths after 450 updates 0.6, after 1000 updates 0.45,
    winner above loser at 3000 in 0.70 of the pairs.
16. *Whose waves* (`relations`): the slope of `F_k` in the wave `j ≠ k` of the table points to the planes of the waves `k`, `j − k`, `j + k` more than to the others: 3 times the chance (0.031) for `k`,
    1.5 times for the sums and differences, 1 for all others.
17. *Steering* (`steer`): a wave drawn at random is pushed by moving the start along its slope by 0.3 (the start has length 19: 1.6% of it). It wins at 3000 updates in 0.8 of the networks (chance 0.13); along the
    slope of the formula by the same length in 0.4; a random direction of the same length changes nothing (0.13), and all winners but one stay.

*The first push (derived).* At the first weights every cell answers `a` (`⟨r_a, r_a⟩ = 128`), so the loss is about `z_a − z_{a/b}`. The odd half of the activation, `h/2`, gives `z_a` the term `⟨r_a, M r_a⟩/2`,
`M = Up · Down`; summed over the cells it is the trace of `G M / 2`, `G = Σ_t r_t r_tᵀ`. Its gradient is `G Downᵀ` in `Up`, `Upᵀ G` in `Down`, `r (M + Mᵀ)` in the row `r`. While a gradient keeps its sign, Adam moves every
weight by the rate, whatever the gradient's size: 0.001 against a deviation of `1/√128 = 0.088`, one deviation in 88 updates. So after some 90 updates every start has been moved by a way that can be written
down from the start alone (`push.rs`), with one number, its length `τ`, and that is about 1. The formulas with `self-copy` and `gram` are the first terms of this in `τ`: `|ŵ − τ û'|² = |ŵ|² − 2τ Re⟨û', ŵ⟩ + τ² |û'|²`.
The score that has no fitted weight: `size` (the strength itself) read at the pushed start.

18. With equal powers `size` at the pushed start correlates with the strengths after 450 updates by 0.55 at `τ` = 1 (0.28 at `τ` = 0), more than any quantity of the first weights alone (0.48), with a flat top between 0.7 and 1.5; and the drive, worthless
    at the start (0.05), gives 0.25 at the pushed start. Two waves of a network differ in the pushed drive because the drives have the classes odd in `Up` alone and odd in `Down` alone.
19. On the 40 new networks (1008 to 1047) the formula fitted to slopes gives 0.62 at 450 updates, 0.50 at 1000, and 0.70 of the pairs at 3000.

Written after the pushed scores of 7 networks were read (best at `τ` = 0.25, not 1), before the way of real networks was:

20. Real networks stop early: along the push `Up` and `Down` have gone 0.2 to 0.35 of a deviation by update 30 and no further than 0.4 by update 120, because by then the answer `a` has been taken back and the gradient turns to
    the task. (An unbroken push would be 0.34 at update 30 and 1.4 at update 120.)

Written after the way of real networks was read (0.27 in `Up`, 0.32 in `Down`, 0.18 in the rows, reached by update 80 to 120), before these two:

21. The end of the push follows from the start: the loss over the whole table falls along the push and is least at a length of 0.3 to 0.4 (`valley`).
22. The formulas read at the pushed start (`forms ... 0.25`) catch more of the square of the slopes after 450 updates than at the start: 0.45 against 0.34, and few of them are needed (three give 0.40).

Written after the pushed formulas had been fitted to the slopes of equal starts (0.35 caught, no more than before: 22 failed), before any judging on more than the first 7 networks:

23. Weights fitted to slopes at the pushed start (`self-copy=-0.1586,power=1.5901,drive=0.0392`, three terms) order as well as the twelve terms at the raw start: 0.62 at 450 updates on the 40 new networks.
24. Plain starts: weights fitted to the slopes of 1001 to 1003 at 450 updates and tested on 1101 to 1200: correlation 0.78 with the strengths after 450 updates (power alone 0.54), 0.70 after 1000, and 0.89 of the pairs winner above loser at 3000.

Written after the formulas had been judged (plain: correlation 0.845 at 450 updates on 1101 to 1200) and before any whole start had been turned:

*Two kinds of dependence.* On plain starts the slopes add up to a mean degree of 5.36 and the formula catches 0.354 of their square, 1.90, and `0.845² = 0.71` of the variance. If what it catches of the slopes belongs to
what it catches of the outcome, the caught part has the mean degree `1.90/0.71 = 2.7` and the rest, 0.29 of the variance, `3.46/0.29 = 12`: no formula of low degree can hold it.

25. So the plain start turned by an angle towards another one keeps `0.71 c^2.7 + 0.29 c^12` of the outcome after 450 updates, `c` the cosine: 0.97 at 0.1, 0.90 at 0.2, 0.68 at 0.4, 0.28 at 0.8, 0.05 at 1.2
    (one component of degree 5.36: 0.97, 0.90, 0.64, 0.14, 0.004). Nothing is fitted to turned starts. Each value within 0.06.

Written after `steer` had been read (along the formula 18 of 18 win) and before this arm was trained. The formula also lengthens the wave in the table, which is known to work (`planting`). The part that is new is in `Up` and `Down`:

26. Steering in `Up` and `Down` alone, the table untouched to the last bit, by a way of length 0.1 (0.5% of the start's length, 1/3 of the step above): the strength after 450 updates grows by 0.35 (1.6 deviations of a network's
    waves), and of the waves that lost before half win at 3000 updates (chance 0.12).
27. (After 26 was read: 0.22 and 5 of 15.) The same with the step of the other arms, 0.3: the strength grows by 0.65 and 0.8 of the losers win.

### After the review

Written after the reviewer's files had been read (the answer `a` out of the softmax, the copy alone, the turned starts, the coupling of three waves), before any of the code below was run.

*The even half of the first push (derived).* The activation is `f(h) = 3 tanh(h/6) (1 + tanh(h/2))`: an odd half, about `h/2`, and an even half, about `h²/4`. The first push above follows the odd one alone. With `h = u(a) + v(b)`, the mean over `b` leaves of the
even half `(u(a)² + const)/4`, so the same first loss `z_a` has a second term, `Σ_i Σ_a u_i(a)² w_i(a) / 4`. On the waves this is `Re Σ_i û_j û_l conj ŵ_k` for `k = j + l` and `k = l − j`, and its descent takes it from `ŵ_k` as it takes `û_k`: a wave whose `ŵ_k` lies
along `û_j û_l` comes out shorter. `u(a) v(b) w(a)` and `v(b)² w(a)` have no such mean (`Σ_b v(b) = 0`, `Σ_a w(a) = 0`). So of the four couplings `u u w`, `v v w`, `u v w`, `v u w` the slopes must show the first alone, with a minus. The reviewer has seen this for three of them; `v v w` was not read.

28. `first`: the cosine of the derived push with the sign of the true gradient over the whole table rises, when the even half is put in, from 0.73 / 0.81 / 0.63 (`Up`, `Down`, rows, the reviewer's) to 0.90 / 0.92 / 0.80.
29. `couplings`: `v v w` shows nothing (0.000 ± 0.003 at 100 and 450 updates); `u u w` as the reviewer read it, −0.075 and −0.047.

*What else punishes a copy (derived in part).* With `q = a` out of the softmax the answer goes to the wrong class whose row overlaps most with `r_a + J r_b`. So the gradient still takes `r_a` back, through its overlaps `⟨r_a, r_q⟩`, and it asks less of each weight; but Adam goes
by the sign, not by the size. If this is all, the copy loses its say when the whole vote of `r_a` leaves the softmax: `z_q − ⟨r_a, r_q⟩` for every `q`, the vote taken as a constant (`vote-a`). The control takes away the vote of the other number, `⟨J r_b, r_q⟩` (`vote-b`).

30. 12 networks with equal powers (1008 to 1019), strengths after 450 updates: minus the self copy correlates by 0.05 under `vote-a` (below 0.15; untouched 0.47, `q = a` out 0.35) and by 0.45 under `vote-b` (above 0.38). The twelve terms fall from 0.65 to 0.35 under `vote-a`.
31. The cause itself: `Up` and `Down` moved by 0.3 against the copy alone (18 waves of 1001 to 1009, table untouched) raise the strength after 450 updates, less that of the other waves, by 0.52 in the untouched loss (the reviewer's), by 0.35 with `q = a` out and by 0.05 (within 0.12) under `vote-a`,
    where the way towards the copy does the same as the way against it.

Written after 28 to 31 had been read (30 and 31 failed: without the whole vote of `a` minus the copy still correlates by 0.37, and the way against the copy still gives +0.45, the way towards it −0.43), before the two below:

*One sum of two votes (a guess, to be tested).* On the wave `k` the table itself votes for `q = a` through `⟨r_a, r_q⟩` with `|e_k|² cos k(q − a)`, and the block's self copy adds `c_k cos k(q − a)`, `c_k` in proportion to `Re Σ û conj ŵ`. The errors of the softmax act on the sum. `vote-a` took the table's vote away as a constant, but
its gradient still reached the rows: where the block copies a wave, the classes near `a` on this wave get too much, and the rows answer by giving up `|e_k|²`; where the block writes the wave with a minus, the rows are asked for more of it. This has a sign. What is left without this path is the square of the copy, which has none.

32. `cut-a`: `vote-a` with the gradient through `⟨r_a, r_q⟩` cut as well (the block and `J r_b` alone vote). The half difference between the way against the copy and the way towards it falls from 0.44 to below 0.10 (9 networks, 18 waves), and minus the copy correlates below 0.12 with the strengths of 12 networks.
33. In the runs of `vote-a` that are there already, the logarithm of the wave's share of the table changes by at least +0.15 along the way against the copy and by −0.15 along the way towards it (`F` holds the wave three times, so the table then makes half of the change or more).

Written after 32 and 33 had been read (both hold: −0.013 against the copy, −0.057 towards it, 0.02 ± 0.03 on 12 networks), before this control:

34. Cutting the path must not kill every head start, or 32 says nothing about the copy. The way `size` (longer `û` and `ŵ`, the copy held), which gives +0.32 in the untouched loss, still gives at least +0.15 under `cut-a`.

## Results

Numbers are means over networks ± the standard error. "Pairs": the chance that a winner scores above a loser at 3000 updates (0.5 by chance). 48 is left out everywhere.

### In short

1. **The largest part of the fit between the table and the units that has a name is one number for each wave, its self copy `Re Σ û conj ŵ`.** A wave that `Up` and `Down` write with a minus gains, one that copies itself loses. Alone it holds about 0.29 of what a start with equal powers decides after 450 updates (`0.484²/0.797`), the twelve terms 0.55. With the table untouched and the sizes of `û`, `v̂`, `ŵ` held, moving `Up` and `Down`
   against the copy alone makes 11 of 15 losing waves win.
2. **Why the sign counts: the table and the block vote for `q = a` together.** On the wave `k` the table votes for `q = a` with `|e_k|² cos k(q − a)` and the block adds its copy to it; training holds the sum down, and it can do so in the rows. So a wave with a negative copy keeps more power in the table, one
   with a positive copy gives power up. Tested without the vote itself: with the vote of `a` taken out of the softmax the way against the copy still gives +0.45 and the way towards it −0.43; with the gradient from this vote to the rows cut as well, −0.01 and −0.06, while a head start in the sizes still gives +0.21.
   The cut was made in the loss without the vote; that the same path does it in the untouched loss is likely and not tested.
3. **The slopes of the training name the formula without seeing an outcome.** Six terms, their weights fitted to the slopes of three networks: correlation 0.845 ± 0.004 with the log strengths after 450 updates on 100 networks that no fit has used (1101 to 1200), 0.890 ± 0.007
   of the pairs winner above loser (the best score fitted to outcomes: 0.895; row power 0.847). Two terms fitted in the same way, `2.57 ln|e|² − 0.21 self-copy`, give 0.874 ± 0.007. Twelve terms from two networks of equal powers: 0.660 ± 0.012 and 0.785 ± 0.013 on 40 new ones (best known there: 0.66 of the pairs).
4. **How much of the start's decision this is.** At 3000 updates two networks of one plain start agree by 0.723 ± 0.015 (30 starts). The six terms hold about 0.55 of what the start decides, row power about 0.40.
5. **What is left is mostly of high degree.** The slopes give the mean degree of the outcome in the Gaussian start: 5.4 after 450 updates. The part that the formula holds behaves like degree 2.7, tested on turned starts; the rest is a mixture with mean degree about 12, mostly high, with a small part of low degree.
6. **Waves do meet by arithmetic, weakly.** The slopes have a coupling of three waves, `û_j û_l conj ŵ_k` with `k = j + l` or `k = l − j`, with a minus sign: about 0.6% of the square of a slope in another wave. The even half of the activation in the first loss gives this coupling, its sign, and the absence of the other three.

### The first push

*How far real networks go* (`pushes`, 10 plain networks, errors below 0.005): way along the push in first deviations, and the cosine between the whole way and the push.

| updates | `Up` | `Down` | rows |
|---|---|---|---|
| 10 | 0.06, 0.75 | 0.06, 0.79 | 0.03, 0.58 |
| 30 | 0.15, 0.73 | 0.16, 0.75 | 0.09, 0.60 |
| 50 | 0.20, 0.69 | 0.22, 0.71 | 0.13, 0.56 |
| 120 | 0.25, 0.55 | 0.31, 0.60 | 0.18, 0.41 |
| 450 | 0.28, 0.46 | 0.33, 0.51 | 0.17, 0.19 |
| 1000 | 0.27, 0.40 | 0.32, 0.45 | 0.15, 0.16 |

The rows stop near 0.17, the matrices near 0.3.

*How much of the true first gradient this is* (`first`, 6 plain networks, cosine with the sign of the true gradient at the first weights; the first line agrees with the reviewer's own computation):

| | `Up` | `Down` | rows |
|---|---|---|---|
| odd half of the activation, whole table | 0.729 ± 0.004 | 0.806 ± 0.003 | 0.633 ± 0.006 |
| both halves, whole table | **0.875 ± 0.002** | **0.902 ± 0.002** | **0.745 ± 0.009** |
| odd half, one minibatch | 0.510 | 0.539 | 0.262 |
| both halves, one minibatch | 0.564 | 0.566 | 0.292 |

So the push used everywhere in these notes, `G Downᵀ`, `Upᵀ G`, `r (M + Mᵀ)`, is the leading term and not the whole. With the even half (`mean f′ = 0.475`, `mean f″ = 0.257` over `h` of variance 2) the cosine is about 0.9 in the matrices: this much of the first gradient follows from `z_a` alone.

*Scores read at the pushed start*, nothing fitted but the length: 40 networks with equal powers (1008 to 1047), 100 plain ones (1101 to 1200).

| length | equal: power, 450 | equal: `pace`, 450 | equal: power, pairs | plain: power, 450 | plain: power, pairs |
|---|---|---|---|---|---|
| 0 | 0.04 ± 0.02 | 0.23 ± 0.02 | 0.489 ± 0.022 | 0.726 ± 0.007 | 0.847 ± 0.008 |
| 0.25 | 0.54 ± 0.02 | 0.54 ± 0.01 | 0.732 ± 0.015 | 0.802 ± 0.005 | 0.880 ± 0.007 |
| 0.5 | 0.54 ± 0.02 | 0.50 ± 0.02 | 0.726 ± 0.017 | | |
| 0.75 | 0.49 ± 0.02 | 0.41 ± 0.02 | 0.695 ± 0.017 | | |
| 1 | 0.44 ± 0.02 | 0.34 ± 0.02 | 0.669 ± 0.017 | | |

The length 0.25 was picked on the outcomes of 1001 to 1007 with equal powers and then kept. That real networks stop at 0.27 to 0.32 was read later and from no outcome. Why they stop there is **not** derived: the loss still falls along the
push at 1.5 (`valley`: 125, 90, 66, 62 at 0, 0.25, 1, 1.5), so it is not the least loss that ends the push.

*The gain is the self copy.* The push takes `ŵ` to `ŵ − τ û'` and `û` to `û − τ ŵ'`, so to first order it changes a wave by its self copy. Read at the untouched start, minus the copy alone orders 0.715 ± 0.015 of the pairs with equal powers, against 0.732 ± 0.015 for the power after the push; and on plain starts power and copy together,
with the weights that the slopes give them (`power=2.5728,self-copy=-0.2102`, 0.280 ± 0.001 of the square of the slopes), order 0.874 ± 0.007 and correlate by 0.794 / 0.702 / 0.591 at 450 / 1000 / 3000 updates, against 0.880 for the pushed power. The push adds next to nothing to its first term.

### Why a copy is punished

The first account was: every cell answers `a`, and the network takes this back. The reviewer took the answer `a` out of the softmax wherever it is wrong: the copy keeps three quarters of its correlation (0.348 ± 0.034 of 0.467 ± 0.025). His candidate, and the one tried first here, was the overlap of `r_a` with the other wrong classes. It fails too:
with the whole vote `⟨r_a, r_q⟩` out of the softmax for every `q` the copy has lost little. What decides is the way from this vote to the rows.

*The derivation, in part.* The errors `d = p − 1[q = a/b]` reach the logits of a wave through `D_k = Σ d_q cos k(q − a)`, which is positive when the classes near `a` on this wave get too much. The table's own vote on the wave is `|e_k|² cos k(q − a)`, so its descent changes `ln|e_k|²` in proportion to `−D_k`; the block adds
`c_k cos k(q − a)` to the same logits, `c_k ∝ Re Σ û conj ŵ`, so `D_k` grows with `c_k`. Hence `ln|e_k|²` moves against the copy, with its sign. The other terms move with `c_k²` and have no sign. The size was not derived.

*The test* (`losses`, equal powers, 450 updates; correlations: 12 networks, 1008 to 1019; ways of length 0.3 in `Up` and `Down` alone: 18 waves of 9 networks, 1001 to 1009, change of the strength of the moved wave less that of the other waves):

| loss | minus the copy, correlation | twelve terms | agreement with the untouched | way against the copy | way towards it | longer `û`, `ŵ`, copy held |
|---|---|---|---|---|---|---|
| untouched | 0.467 ± 0.025 | 0.650 ± 0.026 | 1 | +0.520 ± 0.014 (review) | | +0.323 ± 0.009 (review) |
| `answer-a`: `q = a` out | 0.348 ± 0.034 (review) | 0.491 ± 0.027 (review) | 0.503 ± 0.025 (review) | +0.376 ± 0.008 | | |
| `vote-b`: less `⟨J r_b, r_q⟩` | 0.420 ± 0.025 | 0.543 ± 0.027 | 0.868 ± 0.009 | | | |
| `vote-a`: less `⟨r_a, r_q⟩` | 0.366 ± 0.029 | 0.353 ± 0.030 | 0.302 ± 0.036 | +0.449 ± 0.011 | −0.433 ± 0.010 | |
| `cut-a`: and its gradient to the rows cut | **0.021 ± 0.031** | 0.259 ± 0.037 | 0.212 ± 0.048 | **−0.013 ± 0.006** | **−0.057 ± 0.008** | +0.214 ± 0.008 |

The logarithm of the wave's share of the table goes the same way: +0.222 ± 0.004 against the copy and −0.229 ± 0.004 towards it under `vote-a`; −0.016 and −0.013 under `cut-a`. The strength holds the wave three times, so the table makes about three quarters of the ±0.44 directly. The networks grow their waves as much with
the cut (mean log strength −2.31) as under `vote-a` (−2.37), and the last column shows that a head start still counts there. So the cut takes away what the *sign* of the copy does and not every advantage. What is left of it is a half difference of 0.022 of the 0.441 before.

Limits of this test: the cut was made in the loss without the vote of `a`, not in the untouched one, where the same path is open and the share of the table changes by +0.26 along the way against the copy (2 waves); and it was read at 450 updates, not at the winners.

### The slopes

*Against real runs* (450 updates, 1001 with equal powers, central differences): along the slope of a wave 1 to 2% off at steps of 0.003 and 0.03, 9% at 0.3; along random directions correlation over the waves 0.996 to 0.997 and size 2 to 5% off at 0.3,
but 0.82 to 0.97 and 3 to 11% off at smaller steps. There the signs of the first updates jump, which the reverse run leaves out; rounding may have a part too, this was not taken apart.

*Shares of the square of the slopes*, equal powers (plain starts at 450 agree within 0.02):

| | after 100 (9 networks) | after 450 (9) |
|---|---|---|
| table, own wave along itself | 0.315 | 0.193 |
| table, own wave, the rest | 0.219 | 0.171 |
| table, other waves | 0.150 | 0.268 |
| `Up`, planes of the own wave (chance 3% of `Up`) / the rest | 0.112 / 0.069 | 0.076 / 0.126 |
| `Down`, plane of the own wave (chance 2%) / the rest | 0.077 / 0.055 | 0.058 / 0.098 |

*Relations* (`relations`, 4 networks, share of the square in the 4 dimensions of a wave's plane, chance 0.031): the slope of `F_k` in the wave `j` lies in the plane of `k` with 0.181 (100 updates) and 0.147 (450), of `j` 0.080 and 0.054. In `Up` and `Down`: `k` 0.60 and 0.37, others 0.038 and 0.041.
The same reading gives `j ± k` no more than any other wave (0.035 and 0.033 against 0.034 and 0.033), but it is nearly blind to such a coupling: a slope made of nothing but `û_j û_l conj ŵ_k` lies along `Up (û_l conj ŵ_k)`, and that has only 0.045 of its square in the plane of `l`.

*Three waves* (`couplings`, the cosine of the slope with the direction that a coupling would give it, over all pairs `j ≠ k` of 9 networks; the reviewer found it, this is a second program):

| coupling | after 100: `l = k − j`, `l = k + j` | after 450 | any other `l` |
|---|---|---|---|
| `u u w` | **−0.076 ± 0.002, −0.076 ± 0.001** | **−0.046 ± 0.001, −0.048 ± 0.001** | 0.000 ± 0.001 |
| `v v w` | 0.000 ± 0.001, 0.001 ± 0.001 | 0.000 ± 0.001, 0.000 ± 0.001 | 0.000 ± 0.001 |
| `u v w` | −0.001 ± 0.001, 0.000 ± 0.001 | 0.000 ± 0.001, 0.000 ± 0.001 | −0.001 ± 0.001 |
| `v u w` | 0.000 ± 0.001, 0.000 ± 0.001 | 0.000 ± 0.001, 0.001 ± 0.001 | 0.001 ± 0.001 |

It is what the even half of the first push gives (expectations after the review): `Σ_a u(a)² w(a)` and nothing else has a mean over the cells. It is systematic and small: 0.6% of the square of the slope in `j` for each relation after 100 updates, 0.2% after 450 (above the 0.55% that any direction gets).

*One operator for all waves* (3 networks, best ridge): 0.25 of the part at right angles to the wave after 100 updates, 0.16 after 450; control −0.14.

*Formulas* (weights common to all networks and waves, share of the square in a network left out of the fit): after 100 updates 0.594 ± 0.007 all together; `pace` alone 0.353 at the start and **0.506 at the pushed start**, which says the same as
the scores. After 450 updates 0.354 ± 0.004, at the pushed start 0.350 ± 0.009. The weights are the same from plain and from equal starts: `gram` 0.112 and 0.113, `self-copy` −0.209 and −0.209.

    F_k ≈ 0.085 gram − 0.210 self-copy + 0.574 ln|ŵ|² + 0.466 ln|û|² + 0.043 drive − 0.055 gram-turned        (plain, 1001 to 1003)

`self-copy = Re Σ û conj ŵ / 32`, `drive = Re Σ û conj v̂ conj ŵ / 32`, `gram = e G e* / 4096`, `gram-turned` the same with `J e`.

| score, frozen before the networks were read | 450 | 1000 | 3000 | pairs |
|---|---|---|---|---|
| plain, 100 networks: power | 0.726 | 0.649 | 0.551 | 0.847 ± 0.008 |
| the six terms | **0.845 ± 0.004** | 0.749 ± 0.007 | 0.631 ± 0.009 | **0.890 ± 0.007** |
| three terms at the pushed start | 0.820 | 0.723 | 0.607 | 0.883 ± 0.006 |
| equal powers, 40 networks: best single quantity (−`self-copy`) | 0.484 | 0.407 | 0.347 | 0.715 ± 0.015 |
| twelve terms from the slopes of 1001 and 1002 | **0.660 ± 0.012** | 0.543 ± 0.015 | 0.445 ± 0.015 | **0.785 ± 0.013** |
| three terms at the pushed start | 0.602 | 0.493 | 0.404 | 0.753 ± 0.015 |
| the six terms from plain starts | 0.642 | 0.527 | 0.426 | 0.774 ± 0.013 |

*Of what the start decides.* The ceiling is the agreement of two networks that share the start alone (another half, another order).

| | ceiling | six (twelve) terms | their share | power | its share |
|---|---|---|---|---|---|
| plain, 3000 updates, strengths | 0.723 ± 0.015 (30 starts, 1131 to 1160, twins of the track `fit-learned`) | 0.628 ± 0.011 | **0.55** | 0.541 ± 0.011 | **0.40** |
| plain, 450 updates, table shares | 0.94 (8 starts, `causes`; not checked again) | 0.888 | 0.84 | 0.764 | 0.62 |
| equal powers, 1000 updates, strengths | 0.670 ± 0.010 (100 starts, `fit-learned`) | 0.543 ± 0.015 | 0.44 | | |
| equal powers, 450 updates, strengths | 0.797 (7 starts) | 0.660 ± 0.012 | 0.55 | | |

The first line is of the same 30 starts throughout (each score is read on both networks of a start, `raw`, `compare`, `judge`); in the others the ceiling and the score come from different networks.

### Flips and turns: which degrees there are

Correlation of the strengths with those of the unchanged start, equal powers, same cells, 7 networks (6 for the whole table):

| change | 450 | 1000 |
|---|---|---|
| sign of `Up` / of `Down` | 0.07 ± 0.05 / 0.06 ± 0.07 | 0.06 ± 0.06 / 0.12 ± 0.04 |
| sign of both | 0.48 ± 0.05 | 0.37 ± 0.06 |
| `Up` turned, cosine 0.8 / 0.4 | 0.71 ± 0.04 / 0.47 ± 0.04 | 0.63 / 0.37 |
| `Down` turned, 0.8 / 0.4 | 0.73 ± 0.03 / 0.43 ± 0.06 | 0.65 / 0.34 |
| table turned, 0.8 / 0.4 | 0.49 ± 0.02 / 0.08 ± 0.05 | 0.35 / 0.08 |
| another half and order | 0.80 ± 0.02 | 0.65 ± 0.03 |
| the whole table for the half | 0.85 ± 0.01 | 0.73 ± 0.02 |
| another start | −0.02 ± 0.07 | −0.03 ± 0.05 |

*Classes* (450, then 1000): even in both `Up` and `Down` 0.40 ± 0.03, 0.39; **odd in both, the class of the copy, 0.34 ± 0.03, 0.30**; odd in `Up` alone 0.13, 0.17; odd in `Down` alone, the class of the drive, 0.13, 0.14. So turning the sign of one matrix alone loses all. The class holds every term of its parity, so a third is an upper bound for the copy.

*Mean degree* `|∇F|²/(128 Var F)`: equal powers after 100 updates 3.3 in the table (at right angles to the powers), 1.63 ± 0.05 in `Up`, 1.19 ± 0.02 in `Down`; after 450: 5.0, 2.25 ± 0.06, 1.73 ± 0.04. Plain starts after 450: 3.44 + 1.07 + 0.84 = 5.36 (3 networks; with the
variance of 200 networks, 0.103 for 0.097, it is 5.0).

*A whole plain start turned towards another one* (3 networks, 450 updates):

| angle | outcome kept: foretold `0.71 c^2.7 + 0.29 c^12` | one degree `c^5.36` | seen | the change foretold by the slope | by the six terms |
|---|---|---|---|---|---|
| 0.03 | 1.00 | 1.00 | 0.997 | 0.991 ± 0.002 | 0.66 ± 0.04 |
| 0.1 | 0.97 | 0.97 | 0.972 ± 0.003 | 0.953 ± 0.009 | 0.66 ± 0.04 |
| 0.2 | 0.90 | 0.90 | 0.907 ± 0.008 | 0.833 ± 0.039 | 0.66 ± 0.05 |
| 0.4 | 0.68 | 0.64 | 0.739 ± 0.017 | 0.587 ± 0.078 | 0.71 ± 0.03 |
| 0.8 | 0.28 | 0.14 | 0.41 ± 0.09 | 0.31 ± 0.07 | 0.77 ± 0.03 |
| 1.2 | 0.05 | 0.00 | 0.20 ± 0.13 | 0.11 ± 0.09 | 0.85 ± 0.03 |
| π/2, another start | 0 | 0 | 0.06 ± 0.13 | −0.10 ± 0.06 | **0.84 ± 0.01** |

*On more networks* (the reviewer's runs on other plain starts, 1101 to 1118: 18 at 0.4 and 0.8, 6 at 0.2 and 1.2; read again here with `compare`):

| angle | outcome kept, foretold | seen | the six terms kept | the rest kept | a rest of degree 12 |
|---|---|---|---|---|---|
| 0.2 | 0.90 | 0.910 ± 0.012 | 0.950 | 0.813 ± 0.024 | 0.79 |
| 0.4 | 0.68 | 0.694 ± 0.015 | 0.796 | 0.462 ± 0.028 | 0.37 |
| 0.8 | 0.28 | 0.314 ± 0.031 | 0.406 | 0.105 ± 0.034 | 0.01 |
| 1.2 | 0.05 | 0.103 ± 0.059 | 0.143 | 0.035 ± 0.065 | 0.00 |

The forecast holds at every angle; the misses at 0.8 and 1.2 above were noise of 3 networks. The caught part is kept as degree 2.7 says (0.95, 0.80, 0.38, 0.06). The rest is not one degree: it falls like degree 10 at 0.2, 9 at 0.4 and 6 at 0.8, so it is a mixture, mostly high, with a small part of low degree. If that part
had degree 3 it would be a quarter or a third of the rest, 0.06 to 0.09 of the variance, with a large error: a better simple formula could gain a little.

So the slope says everything up to an angle of 0.1, half at 0.5, nothing between two networks; the formula says less nearby and correlates by 0.84 with the difference of two networks (its score of 0.845 read once more on differences, not a second piece of evidence). The two meet near 0.3. For nearby starts the part of degree 12 changes first, which is why the formula is worse there.

### Steering

One of the 47 waves is drawn at random (2 a network, 9 networks with equal powers, 18 pushes; 3 of the 18 waves win anyway). The start has length 19.

| moved along | by | change of `F` at 450 | wins at 3000 | of those that lost before | the other 46 strengths at 3000 |
|---|---|---|---|---|---|
| the slope of the wave | 0.3 | +2.59 ± 0.07 | 18 of 18 | 15 of 15 | 0.79 ± 0.02 |
| the slope of the twelve terms | 0.3 | +1.77 ± 0.06 | 18 of 18 | 15 of 15 | 0.85 ± 0.01 |
| a random direction | 0.3 | 0.00 ± 0.00 | 3 of 18 | 0 of 15 | 0.994 ± 0.001 |
| the twelve terms in `Up` and `Down` alone | 0.1 | +0.22 ± 0.01 | 8 of 18 | 5 of 15 | 0.994 ± 0.002 |
| the same | 0.3 | +0.68 ± 0.02 | 14 of 17 | **11 of 14** | 0.955 ± 0.008 |

The second row lengthens the wave in the table too, which was known to work. The last two rows leave the table as it is to the last bit: the fit of `Up` and `Down` to a wave is a cause by itself. (One of the 18 runs of the last row was cut off by the clock.) The two waves of a network share its start, so the 18 are not fully independent.

*The dose.* 1.6% of the start's length sounds small and is not. In deviations of the formula over the 47 waves of its network the step 0.3 in `Up` and `Down` moves the wave by 4.8 ± 0.1 and puts it first of all 47 in 18 of 18; the step 0.1 moves it by 1.5. In 40 untouched networks 3 of 1880 waves stand above 3 deviations, and all three win; the share of winners is
5% from −1 to 0 deviations, 14% from 0 to 1, 30% from 1 to 2, 60% from 2 to 3. So 5 of 15 at 1.5 deviations and 11 of 14 at 4.8 are about what the untouched networks foretell.

*The copy by itself* (the reviewer's arms: `Up` and `Down` alone, step 0.3, the same 18 waves; the ways and doses computed again here by `dose`, the outcomes read from his files):

| moved along | self copy, deviations | sizes of `û`, `ŵ` | formula | change of `F` at 450, less that of the others | of those that lost before |
|---|---|---|---|---|---|
| against the copy, sizes held | −4.7 | +0.4 | +3.8 | +0.520 ± 0.014 | **11 of 15** |
| sizes, copy held | 0.0 | +4.8 | +2.0 | +0.323 ± 0.009 | 5 of 15 |
| random inside the wave's own planes | −0.1 | +0.5 | +0.3 | +0.041 ± 0.007 | 1 of 13 |
| the twelve terms backwards, 9 waves that win | | | | −0.674 ± 0.017 | 9 of 9 lose |

The random direction of the whole start in the first table is a weak control, since almost none of it touches the wave; the third row here is the fair one.

### Predictions

| | foretold | seen | held |
|---|---|---|---|
| 1 | slopes within 10%, random directions above 0.95 | 1 to 9%; 0.996 at step 0.3, down to 0.82 at small steps | partly |
| 2 | table along 0.25, own rest 0.15, others 0.15, `Up` 0.25, `Down` 0.20; half of the matrices' in own planes | 0.19, 0.18, 0.26, 0.20, 0.16; 0.38 | partly |
| 3 | formula catches 0.60 with equal powers | 0.35 | no |
| 4 | pairs 0.72 with equal powers, 0.90 plain | 0.785 and 0.774, 0.890 | yes |
| 5 | flips at 1000: 0.35, 0.35, 0.7 | 0.06, 0.12, 0.37 | no |
| 6 | turned at 1000: table 0.2 at 0.5, `Up` 0.35, `Down` 0.4 | at 0.4: 0.08, 0.37, 0.34 (other cosines were run) | partly |
| 7 | slope foretells the change by 0.9 at 0.1, 0.5 at 0.5 | 0.95; 0.59 at 0.4, 0.31 at 0.8 | yes |
| 8 | formulas with `G` add 0.05 | 0.318 to 0.348: 0.03 | no |
| 9, 10 | the whole table's slopes; exchanged waves | not run | untested |
| 11 | one operator 0.35 | 0.16 (0.25 after 100 updates), control −0.14 | no |
| 12 | mean degrees 2.4, 1.7, 5 (from 3 networks) | 2.25, 1.73, 5.0 (9) | yes |
| 13 | all weights: 4 to 5 at 100, 9 to 12 at 450, 20 at 1000 | 6.2, 9.0, not run | partly |
| 14 | turned: 0.95, 0.80, 0.40, 0 at 0.1, 0.2, 0.4, 0.8 (equal powers) | plain only: 0.97, 0.91, 0.74, 0.41 | no, every start reaches further |
| 15 | twelve terms on 7 networks 0.6, 0.45, pairs 0.70 | 0.65, 0.53; pairs 0.785 on 40 | yes, too low |
| 16 | plane of `k` 3 times chance, `j ± k` 1.5 times | 5 to 6 times, 1.0, but the reading is blind to a coupling | `k` yes, the sums not tested by it |
| 17 | steering 0.8, formula 0.4, random 0.13 | 1.0, 1.0, 0.17 (as before) | yes, too low |
| 18 | best length 1, flat from 0.7 to 1.5; pushed drive 0.25 | best at 0.25 to 0.5; drive 0.18 at most | no |
| 19 | 40 new networks: 0.62, 0.50, pairs 0.70 | 0.66, 0.54, 0.785 | yes, too low |
| 20 | way 0.2 to 0.35 by update 30, under 0.4 at 120 | 0.15; 0.25 to 0.31 | partly |
| 21 | least loss at 0.3 to 0.4 | none up to 1.5 | no |
| 22 | pushed formulas catch 0.45 | 0.35 | no |
| 23 | three pushed terms 0.62 at 450 | 0.60 | yes |
| 24 | plain 0.78, 0.70, pairs 0.89 | 0.845, 0.749, 0.890 | yes |
| 25 | turned plain start within 0.06 of 0.97, 0.90, 0.68, 0.28, 0.05 | 3 networks: 0.97, 0.91, 0.74, 0.41 ± 0.09, 0.20 ± 0.13; 18 others: 0.91, 0.69, 0.31, 0.10 | yes on the larger set |
| 26 | `Up` and `Down` alone, 0.1: +0.35, half of the losers | +0.22, 5 of 15 | partly |
| 27 | the same, 0.3: +0.65, 0.8 of the losers | +0.675 ± 0.023, 11 of 14 | yes |
| 28 | cosine with the true gradient, both halves: 0.90, 0.92, 0.80 | 0.875, 0.902, 0.745 | about, each too high |
| 29 | `v v w` 0; `u u w` −0.075, −0.047 | 0.000; −0.076, −0.047 | yes |
| 30 | copy 0.05 under `vote-a`, 0.45 under `vote-b`; twelve terms 0.35 | **0.37**, 0.42; 0.35 | **no** for the copy, which was the point |
| 31 | against the copy: +0.35 with `q = a` out, 0.05 under `vote-a`, either way | +0.38; **+0.45 and −0.43** | the first; the second **no** |
| 32 | `cut-a`: half difference below 0.10, correlation below 0.12 | 0.02; 0.02 ± 0.03 | yes |
| 33 | table share ±0.15 or more under `vote-a` | +0.22, −0.23 | yes |
| 34 | `size` at least +0.15 under `cut-a` | +0.214 ± 0.008 | yes |

### Withdrawn after the review

- *"Waves do not meet by arithmetic."* Wrong. The measure was nearly blind; read along the right direction the author's own slopes show the coupling `û_j û_l conj ŵ_k` with a minus in all networks. With it goes the remark that the slopes give no support to the leak picture of `causes.md`: they say nothing about it, since the leaks of a
  half need no relation between `k1`, `k2` and `k`.
- *"A wave is as good as it stands after the first move", "much of the fit is one common first move, the taking back of the answer `a`."* Too much. The gain of the pushed score is the self copy, which can be read at the untouched start, and the copy counts nearly as much when neither the answer `a` nor the whole vote of `a` is in the
  softmax. What it needs is the gradient from this vote to the rows.
- *The formula holds 0.61 of what a plain start decides at 3000 updates, row power 0.46.* The ceiling came from 8 starts and was too low: 0.55 and 0.40.
- *"What is left has no simple formula", degree 12.* 12 is the mean of a mixture that has a small part of low degree.
- *"A start moved by 1.6% of its length."* True, but it hides a step of 4.8 deviations of the formula; and the random direction of the whole start was a weak control.

## Limits

- One recipe, one shape. Slopes after 1000 updates were not finished (a run of 1000 updates in reverse takes some four minutes for one network), so what is read of late training is read from outcomes only.
- 34 formulas were written down by hand before the fit; another list could catch more. The self copy had been named by the track `prediction`. The formulas' *weights* have seen no outcome; the length 0.25 has seen those of 7 networks.
- The split into degrees assumes that what the formula catches of the slopes belongs to what it catches of the outcome. That is exact when both are cut at a degree, and here a guess, which the turned starts support (25).
- Why the way of the push ends near 0.3 in the matrices and 0.17 in the rows is not derived. The size of the copy's effect, 0.44 for 4.7 deviations, is not either.
- With equal powers the table is not Gaussian, so its mean degree is only about right; `Up` and `Down` are.
- "Best known 0.66 of the pairs" is from 12 networks read at 2000 updates (`ideal`). The track `fit-learned` fitted many quantities to outcomes at the same time as this; of its numbers only the ceilings and the twins are used here.
- Everything concerns who wins. How many win, and why the half acts as it does, is not touched.

## Commands

`B` the binary, `O` = `runs/race/fit-sensitivity`, `F` a formula `NAME=WEIGHT,...` (the twelve terms are in `O/formula-two.txt`).

    B sensitivity gradient O/slopes 450 1001..1009 equal          # a minute or two a network; also 100, and plain 1001..1003
    B sensitivity check O/slopes 450 1001 equal 0.003,0.03,0.3
    B sensitivity shares|relations|operator|degree O/slopes 450 1001..1009 equal
    B sensitivity forms O/slopes 450 1001..1003 plain NAME,... [0.25]
    B sensitivity score O/scores-plain.csv 1101..1200 plain [0.25];  B sensitivity judge O/scores-plain.csv O/shared.csv F
    B sensitivity host O/ends-equal.csv 450,1000,3000 1008..1047 equal;  B sensitivity judge O/pushed-0.csv O/ends-equal.csv F
    B sensitivity pushes 1001..1010 'CHECKPOINT-OF-{S}' ...;  B sensitivity valley 1001..1010 plain
    B sensitivity compare O/turns.csv equal;  B sensitivity classes O/turns.csv equal equal+flip-up equal+flip-down equal+flip-units
    B sensitivity reach O/slopes 450 1001..1003 plain F
    B sensitivity steer O/steered.csv O/slopes 450 1001..1009 equal 0.3 2 F slope,formula,random      # and 0.1, 0.3 with units
    B sensitivity first 1001..1006 plain;  B sensitivity couplings O/slopes 100 1001..1009 equal      # and 450
    B sensitivity losses O/losses-many.csv 30,450 1008..1019 equal vote-a,vote-b,cut-a base 0
    B sensitivity losses O/losses-steered.csv 450 1001..1009 equal answer-a|vote-a|cut-a base,against-copy,with-copy,size 0.3
    B sensitivity lost O/losses-steered.csv O/pushed-0.csv F;  B sensitivity dose 1001..1009 equal against-copy,with-copy,size,own 0.3 F
    B sensitivity raw O/twins.csv 3000 half 1131..1160 'runs/race/fit-learned/runs/twin/s{S}-e300.weights'      # then `compare`, `judge`
    B sensitivity train O/bases.csv 450,3000 1001..1009 equal;  B sensitivity steered O/bases.csv equal O/steered.csv

The reviewer's program and files are in `runs/race/review-fit-sensitivity` (`V`): `V/binary-2 sensitivity review read-steer V/steer-copy.txt` (also `steer-size.txt`, `steer-against.txt`), `read-turn V/turn-all.txt`, `read-mask V/mask.txt`, `natural`, `dose`. For the untouched row of the test the runs `equal/1008` to `equal/1019` of `O/ends-equal.csv` were put beside those of `O/losses-many.csv` under the name `as-is:base`; `O/check` has this file and the reviewer's outcomes as files of `waves`. The runs after the review used 5.2 minutes of the graphics card.
