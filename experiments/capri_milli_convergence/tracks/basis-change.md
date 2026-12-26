# Which part turns characters of x into waves of x + c, and how? The track `basis-change`

## Design (written before any program or run of this track)

`x = a / b`. `ψ_j(v) = exp(2πi j v / 97)`, `j = 1..48` with its mirror, is a *wave*; `χ_k(v) = exp(2πi k log v / 96)`, `k = 1..48` with
its mirror, a *character*. Position `c` is where the answer is read. Block 4 is an attention (its softmax, V and Out, an RMSNorm)
and a feed-forward (Up, SiLU, Down, an RMSNorm).

**What a linear map can do.** On `x ≠ 0` a wave has 1/96² of its power in the constant and 97/96² in each of the other 95 characters
(the Gauss sums all have size √97), so each of the 48 pairs holds 2.1% of it. A linear map of a stream that holds `x` in few characters makes no
wave. One that holds all 48, however weakly, gives any function of `x`, and then the map is a lookup of the 97 values. Take a set of characters
away in front of such a map and the wave `ψ_j(x)` becomes `Σ_u K(u) ψ_j(u x)`, `K(u) = (1/96) Σ χ_k(u)` over the characters kept: every wave at once gets the
share `K(1)`, kept over all, and the echoes `u x` with `K(u)`. This holds whatever variance the characters had.

**Networks.** The ten finished runs of the plain recipe, seeds 0 to 9, `runs/hidden-pairs/l4-w128-f128-b2048-lr1e-2-wd1e-2-hide500`, update
441,047, all right on hidden pairs. Later the shared cohort as fresh seeds, with predictions of their own.

**The program** `why basis-change` runs the network in FP32 on the processor, exact means over all 903,264 triples, changed networks on
12 drawn `b` for each `x`, all 97 `c` (112,908 triples, every hidden pair among them). A change is made in one part at a time:

- *softmax held*: the attention weights at `c` are their means over the table, 12 numbers. Control of the same size: *dealt*, each triple takes the
  weights of another triple drawn at random. *Norm held*: the write is divided by the mean root mean square.
- *SiLU by a line, by a parabola*: each unit's best least-squares fit over the table. Control: the line plus the fit's error dealt among the triples.
- *Units' input by parts*: the mean over the triples of a pair `(x, c)`; `m + α(x) + β(c)`; the used waves of `α` and `β` alone; one wave a unit.
- *Units left out*: replaced by their means, the least useful first, against random ones.
- *Characters taken out of `x`* in both rows in front of block 4: the 24 with the most variance, the 24 with the least, 24 drawn, 48 random directions of
  the 96; and the waves used, and all the others.
- *The feed-forwards at `b`* made linear, one block at a time: whether they make the many characters that a lookup needs.

*Used waves*: the fewest that hold 90% of the wave power of `α` and `β` over the units, each unit weighted by its part in the scores.
*Share of the scores*: `1 − |S − F|² / |S|²`, `S` the scores less each triple's mean, `F` a formula with nothing fitted to `S`.

**Relearning (runs).** The table and blocks 1 to 3 of a finished network are held, block 4 is drawn anew and trained alone on the same half at rate 0.01.
(i) On the task itself. (ii) On `π(a / b) + c`, `π` a random permutation of the 97 values: a lookup does not care, a road from characters to waves would.
(iii) On the task with the table and blocks 1 to 3 untrained: the control.

## Predictions, made blind

1. **Place.** For `x` at each `c`, waves need fewer than characters to hold 90% first after a write of block 4 in at least 7 of 10 seeds. Of the
   wave part of the last units' inputs, attention 4 brings at least 60% (median seed).
2. **Softmax.** Held: at least 95% right in 8 of 10 seeds. Norm held: at least 99% in all. So attention 4 is a linear map.
3. **SiLU.** By lines: at most 5% right in every seed. By parabolas: at least 95% in 8 of 10. `m + α(x) + β(c)`: at least 99% in 8 of 10; its used waves
   alone: at least 99% in 8 of 10.
4. **One wave a unit.** The median unit has at least 85% of `α` in one wave, and at least 80% of the units have `β`'s largest at the same one.
5. **Units.** 99% right takes between 40 and 100 of the 128, best first; as many drawn at random leave at most 50%.
6. **Lookup.** The formula `α → Σ_u K(u) α(u x)`, put into the units, gives the share right after each removal of characters within 10 points in
   at least three quarters of the cases (seed × removal), and the 24 weakest characters, with less than 10% of the variance, cost at least
   half as much as the 24 strongest. Without the used waves at most 5% right, without all others at least 95%.
7. **Relearning.** (i) 99% of hidden pairs within 30,000 updates in 7 of 8 seeds; (ii) in at most twice the updates of (i) in the median seed; (iii) never.
8. **Formula.** The scores through SiLU and Down with the units' inputs in the used waves: at least 90% of the scores in the median seed. A sum of
   clocks `Σ_j G_j cos(2π j (q − x − c) / 97)` over the used waves: at least 80%.
9. **At `b`.** Block 3's feed-forward made linear at `b` leaves at most 50% right in 6 of 10 seeds, all three at most 5% in all.

## Second design, after a look at seeds 0 and 1

Seeds 0 and 1 were read first and the program was changed after them. What they showed, and why the first design falls short:

- Attention 4 is no linear map in seed 0 (prediction 2 is not what matters). Its softmax is a switch, a weight on `b` with a deviation of 0.42 to 0.48, that is a
  function of `x` alone, and it makes 43% of the used waves. SiLU 3 at `c` makes another 54%. Either gone, 98% and 93% stay right; both gone, 41%.
- In seed 1 the waves are born in the feed-forward 3 at `b`, and attention 4 carries them over. Its units answer to 1.2 of the 97 values each (median).
- In seed 0 the units of feed-forward 3 at `c` answer to 7 values each. So the change of basis goes through the values of `x`: a code of them,
  written by the SiLU's threshold, and a table of waves in Down. This is now the hypothesis to break.

**New measures.** *Waves*: the used waves of `x` that the last units read, each unit by its part in the scores, 100 in the untouched network; a change of a part
upstream takes some away. *Values in use*: `97 (Σ f²)² / (97 Σ f⁴)` of a unit's function of `x` of mean 0: 1 for one value, 32 for random numbers, 65 for a wave
or a character; the mean over a block's units by the power of what they write about `x`. *A unit of its own*: a value of `x` at which some unit
has at least half of its power. *Columns exchanged*: the units of two such values write each other's columns of Down, scaled to the size of the other's; 12 drawn pairs of values. If
Down is a table by values, the network answers `x' + c` for `x` and `x + c` for `x'`, and all other values stay right.

**Predictions for seeds 2 to 9**, and, in the same words, for the shared cohort's networks that have 99% of the hidden pairs right at 160,000 updates (before the
rate comes down), committed before any of them was read:

10. The used waves first have more than twice their share by chance in the function of `x`, at `b` or at `c`, after feed-forward 3 or attention 4, in 7 of 8 finals.
11. Units of feed-forward 3, at the position with the fewer: at most 15 values in use, in 7 of 8. Units of feed-forward 1 at `b`: at least 40.
12. SiLU 3 by lines at `b` and `c` with the softmax 4 held leaves at most 40 of 100 of the waves, in 7 of 8; the softmax 4 alone held leaves at least 90% right in 7 of 8.
13. Where at least 48 values have a unit of their own in feed-forward 3, exchanged columns put at least 70% of the answers of the two values on each other's, and at least 98% of the
    other values stay right.
14. Last units: by parabolas at least 99% right, reading the used waves alone at least 99%, by lines at most 5%; the fewest for 99% right between 60 and 100.
15. The closed form gives at least 70% of the scores in 7 of 8, and at least 85% up to one factor.

## Third design, after all ten finals

There are two kinds of finished networks. In seeds 0, 1, 3, 4, 6, 8 and 9 (*code seeds*) `x` stands in 1 to 9 characters somewhere at `b` and the last units add in 8 to
13 waves. In seeds 2, 5 and 7 (*wave seeds*) `x` never stands in few characters, at `b` it leans to waves from feed-forward 1 or attention 2 on, and three waves are used. This was
not foreseen; predictions 10, 14 and 15 fail through it.

**Relearning, as designed first but for the hold of blocks 1 and 2 too.** Of a finished network the blocks from `n` on are drawn anew and trained, all before them, their gains and all rotary
offsets held, rate 0.01, warmup 1,000. Targets: the task; `5 (a / b) + c` (*multiplied*: the same characters, other waves); `π(a / b) + c` (*renamed*, `π` a random permutation).
A pilot on seed 0, seen before this was written: block 4 alone has 90% of the hidden pairs after 1,000 updates on the task and after 750 on the renamed one.
The number is the first report, one every 50 updates, above 90% of the hidden pairs.

16. *Block 4 alone, 5,000 updates.* Task: within 2,000 updates in all ten. Renamed and multiplied: in the code seeds within twice the task's time (medians); in the three wave seeds at least
    three times as long or never, for a stream that holds `x` in a few waves has no other function of `x` to give. Everything before block 4 untrained: never above 5%.
17. *Blocks 3 and 4, 20,000 updates, the seven code seeds.* Task: 5 of 7 get there. Renamed: within twice the time (median).

**The same at the table stage.** Networks saved while the seen pairs are right and the hidden ones are not (under 2%), 10,000 updates or more before the hidden ones pass 10%.
Block 4 drawn anew and trained alone for 5,000 updates, against the network trained on whole, from the same file, with new batches and moments at 0 in both.

18. The new block 4 gets 50% of the hidden pairs within 5,000 updates in at least half of the networks, and the whole network trained on stays under 5% in all. Then what stands in the way of the
    clock at the table stage is the old last block and not the lack of `x` in front of it.

**The cohort, read by `parts` where 99% of the hidden pairs were right by 160,000**, in addition to 10 to 15:

19. All networks that had 90% of the other held-out triples before 10% of the hidden pairs are of the first kind: at least 6 waves used, and 1 to 9 characters for 90% of `x` after some write
    at `b`.

## Fourth design, after prediction 18 had failed

In all ten networks of the table stage the new block 4 learned the seen pairs (up to 99.5%) and no hidden ones (at most 1.4%) in 5,000 updates. So the front of that stage lacks something that the finished front has.
What it lacks may be a code of `x`, or the waves of `c` and of the candidates in the table's rows.

20. **The other summand renamed.** Finished networks, block 4 drawn anew, 5,000 updates, target `a / b + τ(c)`, `τ` a random permutation. If `x` is looked up by value and `c` and the
    candidates come in waves from the rows, this fails where the renamed `x` succeeds: at most 10% of the hidden pairs in all ten.
21. **What must change for the switch.** Six networks of the table stage 9,000 to 25,000 updates before the hidden pairs pass 10%: seeds 0 (50,000), 8 (100,000) and
    100 (50,000), 106 (70,000), 107 (120,000), 108 (60,000) of the cohort. Trained on for 35,000 updates with a part held: nothing, the table's rows, blocks 1 to 3, block 4. Passing half of the
    hidden pairs: nothing held, at least 5 of 6; the rows held, at most 1; block 4 held, at most 2; blocks 1 to 3 held, at least 4, in at most twice the time.

**Prediction 20 failed too**: with `c` renamed the new block 4 passes half of the hidden pairs after 750 to 3,650 updates in all ten. `c` is looked up by value as well, although its rows hold it in few
waves. Left are the candidates, whose rows stand behind block 4, where the scores are linear in them.

22. **The answer renamed**, `σ(a / b + c)`, the rest as in 20: at most 10% of the hidden pairs in at least 8 of 10.

**Seven more networks of the cohort**, 115, 118, 119, 120, 122, 123 and 124 at 160,000 updates (120 has 99.9% of the hidden pairs, 115 and 122 have 97% and 98%), named here before any of them was read:

23. **The two kinds are the two roads.** Three of the four finals without a table stage (hidden pairs at 10% no later than the held-out triples at 90%) are wave networks. So 115, 120 and 122, which had
    none, are wave networks in at least 2 of 3: at most 5 waves used and at least 18 characters for 90% of `x` after every write at `b`. 119, 123 and 124, with a stage of over 30,000 updates, are all of
    the first kind, as in 19. 118, with a stage of 1,250 updates, counts on neither side.

**Prediction 22 failed**, as eight of ten runs showed when this was written: the renamed answer comes too, half of the hidden pairs in six of nine. What the finished front gives a new last block is `x` and `c` by
value; the block makes the waves, whatever the names. Then the front of the table stage must lack `x` itself on the hidden pairs.

24. **Is `x` named before block 4?** Each pair `(a, b)` is given the value of `x` whose mean state over the seen pairs is nearest, at `b`, and at `c` in the mean over all `c`. Table stage, ten networks: at
    least 90% of the seen pairs get their own `x` at one of the two, at most 10% of the hidden pairs at either. Finals: at least 99% of the hidden pairs, at one of the two, in all ten.

**Prediction 24 is void.** Its premise is a mistake of mine: the hidden pairs are pairs `(x, c)`, and every pair `(a, b)` is seen with half of the `c`. At the table stage `x` is known for all pairs `(a, b)` (the
other held-out triples are right), so the front does not lack it there; the program `named` found this out at its first run. What the table-stage front has and the finished one has not is a table: 97% of the
last units' input is a function of `(x, c)`, but only 48% is one of `x` plus one of `c`.

25. **Is it the table in the front that keeps a new last block from the clock?** The ten table-stage networks of 18, block 4 drawn anew and trained alone for 5,000 updates (on the processor, `--processor`,
    which gave the card's crossings 800, 1,200, never, never on renamed `c`, seed 0). The state at `c` before block 4, in the mean over `b`, is `m + f(x) + g(c) + i(x, c)`. *Additive*: `i(x, c)` taken away. *Dealt*, the
    control of the same size: `i` of a pair drawn at random for each triple in its place. As it is, no network passed 1.4% of the hidden pairs. Additive: at least half of the hidden pairs in at
    least 7 of 10. Dealt: in at least 5 of 10.

Three additive networks of 25 were done when this was written: 94%, 74% and at least 80% of the hidden pairs, against 1% with the front as it is. So the other way round:

26. **A table put into the finished front.** Nine networks that have a saved table stage and are right on hidden pairs later: finals 0, 3, 6, 8, 9 (tables of updates 50,000, 100,000, 100,000, 100,000,
    50,000) and the cohort's 100, 106, 107, 108 at 160,000 (tables of 50,000, 70,000, 100,000, 60,000). To the state at `c` before block 4 of the finished network is added `i(x, c)` of the same run's
    network at its table stage. Block 4 drawn anew, 5,000 updates, the task. With the table: at most 10% of the hidden pairs at the end, in at least 7 of 9. *Dealt* (another pair's `i` for each triple):
    at least half of the hidden pairs in at least 6 of 9.

**Prediction 26 failed**, and shows why. In the five finals the added table held 67 to 80% of the variance over `(x, c)`, and the new block ended with 59, 28, 5, 6 and 5% of the hidden pairs, with the dealt one 95, 83,
18, 58 and 36%. In the four cohort networks it held 18 to 28%, and the block got 96 to 100% with either. A front of the table stage has 34 to 58%.

27. **The same dose for all.** The nine networks of 26, the added table scaled to hold half of the variance over `(x, c)`: the new block ends with less than half as many hidden pairs right as with the
    dealt one, in at least 7 of 9.
