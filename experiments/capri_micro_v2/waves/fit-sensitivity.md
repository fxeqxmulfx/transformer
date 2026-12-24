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
