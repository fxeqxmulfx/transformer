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
