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

1. **Before any wave is learned every network makes the same move, and a wave is as good as it stands after that move.** The first loss (125) says that every cell answers `a`. Its gradient can be written down from the first weights:
   `G Downᵀ` in `Up`, `Upᵀ G` in `Down`, `r (M + Mᵀ)` in the rows. Real networks go along it with a cosine of 0.75 for 30 updates and stop at about 0.3 of a first deviation. The bare power of a wave, read after this move, puts winners above losers in 0.880 of the
   pairs of 100 networks that no fit has used (0.847 before it), and with equal powers in 0.73 (0.49 before it, by construction).
2. **The slopes of the training name the formula without seeing an outcome.** Six terms, their weights fitted to the slopes of three networks: correlation 0.845 ± 0.004 with the log strengths after 450 updates on 100 networks that no fit has used (1101 to 1200), 0.890 ± 0.007
   of the pairs (the best score fitted to outcomes: 0.895). Twelve terms from two networks of equal powers: 0.660 ± 0.012 and 0.785 ± 0.013 on 40 new ones (best known there: 0.66 of the pairs).
3. **It is a cause.** A start moved by 1.6% of its length along the formula of a wave drawn at random makes this wave win in 18 of 18 pushes (9 networks); a random move of the same length changes nothing. With the table untouched and the same way gone in `Up` and `Down` alone, 11 of the 14 that had lost win.
4. **What is left has no simple formula.** The slopes give the mean degree of the outcome in the Gaussian start: 5.4 after 450 updates. The part that the formula holds has degree 2.7, the rest degree 12.
5. **Waves do not meet by arithmetic.** The slope of `F_k` in another wave `j` points to the plane of `k` (5 to 6 times chance), and to `j ± k` no more than to any wave (1.0 times).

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

*Why the copy counts, and with a minus.* The push takes `ŵ` to `ŵ − τ û'` and `û` to `û − τ ŵ'`: a wave whose `Up` and `Down` happen to write it with the wrong sign comes out of it longer, one that copies itself comes out shorter. And the
rows, `r − τ r (M + Mᵀ)`, do the same to the wave's power. So with equal powers the first push itself makes the powers unequal.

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

*Relations* (`relations`, 4 networks, share of the square in the 4 dimensions of a wave's plane, chance 0.031): the slope of `F_k` in the wave `j` lies in the plane of `k` with 0.181 (100 updates) and 0.147 (450), of `j` 0.080 and 0.054, of each of `j ± k` 0.035 and
0.033, of every other wave 0.034 and 0.033. In `Up` and `Down`: `k` 0.60 and 0.37, `2k` 0.038 and 0.040, others 0.038 and 0.041.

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

*Of what the start decides.* Runs that share the start alone agree in the table's shares by 0.94 (450) and 0.65 (3000) (`causes`, 8 plain starts). With the correlations of the six terms with these shares, 0.888 and 0.629, they hold `0.888²/0.94 = 0.84` and `0.629²/0.65 = 0.61`;
the power alone 0.62 and 0.46. With equal powers two halves agree by 0.80 at 450 and 0.65 at 1000 (7 networks), and the twelve terms hold `0.660²/0.797 = 0.55` and `0.543²/0.652 = 0.45`. (Ratios of means from different networks: about.)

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

*Classes* (450, then 1000): even in both `Up` and `Down` 0.40 ± 0.03, 0.39; **odd in both, the class of the copy, 0.34 ± 0.03, 0.30**; odd in `Up` alone 0.13, 0.17; odd in `Down` alone, the class of the drive, 0.13, 0.14. So turning the sign of one matrix alone loses all.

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

So the slope says everything up to an angle of 0.1, half at 0.5, nothing between two networks; the formula says less nearby and five sixths of the difference of two networks. The two meet near 0.3. For nearby starts the part of degree 12 changes first, which is why the formula is worse there.

### Steering

One of the 47 waves is drawn at random (2 a network, 9 networks with equal powers, 18 pushes; 3 of the 18 waves win anyway). The start has length 19.

| moved along | by | change of `F` at 450 | wins at 3000 | of those that lost before | the other 46 strengths at 3000 |
|---|---|---|---|---|---|
| the slope of the wave | 0.3 | +2.59 ± 0.07 | 18 of 18 | 15 of 15 | 0.79 ± 0.02 |
| the slope of the twelve terms | 0.3 | +1.77 ± 0.06 | 18 of 18 | 15 of 15 | 0.85 ± 0.01 |
| a random direction | 0.3 | 0.00 ± 0.00 | 3 of 18 | 0 of 15 | 0.994 ± 0.001 |
| the twelve terms in `Up` and `Down` alone | 0.1 | +0.22 ± 0.01 | 8 of 18 | 5 of 15 | 0.994 ± 0.002 |
| the same | 0.3 | +0.68 ± 0.02 | 14 of 17 | **11 of 14** | 0.955 ± 0.008 |

The second row lengthens the wave in the table too, which was known to work. The last two leave the table as it is to the last bit: the fit of `Up` and `Down` to a wave is a cause by itself. (One of the 18 runs of the last row was cut off by the clock.) The two waves of a network share its start, so the 18 are not fully independent.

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
| 16 | plane of `k` 3 times chance, `j ± k` 1.5 times | 5 to 6 times, 1.0 | the sums no |
| 17 | steering 0.8, formula 0.4, random 0.13 | 1.0, 1.0, 0.17 (as before) | yes, too low |
| 18 | best length 1, flat from 0.7 to 1.5; pushed drive 0.25 | best at 0.25 to 0.5; drive 0.18 at most | no |
| 19 | 40 new networks: 0.62, 0.50, pairs 0.70 | 0.66, 0.54, 0.785 | yes, too low |
| 20 | way 0.2 to 0.35 by update 30, under 0.4 at 120 | 0.15; 0.25 to 0.31 | partly |
| 21 | least loss at 0.3 to 0.4 | none up to 1.5 | no |
| 22 | pushed formulas catch 0.45 | 0.35 | no |
| 23 | three pushed terms 0.62 at 450 | 0.60 | yes |
| 24 | plain 0.78, 0.70, pairs 0.89 | 0.845, 0.749, 0.890 | yes |
| 25 | turned plain start within 0.06 of 0.97, 0.90, 0.68, 0.28, 0.05 | 0.97, 0.91, 0.74, 0.41 ± 0.09, 0.20 ± 0.13 | the first three |
| 26 | `Up` and `Down` alone, 0.1: +0.35, half of the losers | +0.22, 5 of 15 | partly |
| 27 | the same, 0.3: +0.65, 0.8 of the losers | +0.675 ± 0.023, 11 of 14 | yes |

## Limits

- One recipe, one shape. Slopes after 1000 updates were not finished (a run of 1000 updates in reverse takes some four minutes for one network), so what is read of late training is read from outcomes only.
- 34 formulas were written down by hand before the fit; another list could catch more. The self copy had been named by the track `prediction`. The formulas' *weights* have seen no outcome; the length 0.25 has seen those of 7 networks.
- The two degrees in point 4 assume that what the formula catches of the slopes belongs to what it catches of the outcome. That is exact when both are cut at a degree, and here a guess; the test (25) favours it over one degree at 0.4 and 0.8 but has 3 networks.
- With equal powers the table is not Gaussian, so its mean degree is only about right; `Up` and `Down` are.
- "Best known 0.66 of the pairs" is from 12 networks read at 2000 updates (`ideal`). The track `fit-learned` fitted many quantities to outcomes at the same time as this; its numbers are not compared here.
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
    B sensitivity train O/bases.csv 450,3000 1001..1009 equal;  B sensitivity steered O/bases.csv equal O/steered.csv
