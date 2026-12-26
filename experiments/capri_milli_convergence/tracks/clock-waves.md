# Which waves does the clock end with, and what chooses them?

Track `clock-waves`. Program: `capri-milli-mixed why clock-waves`, `../../capri_milli_mixed/src/why/clock_waves.rs`.

## Design and predictions, before anything was read but the last models of seeds 0 to 9

Of those ten I had seen `analysis-441047.json`: 8 to 12 waves each, mostly of like size, the others near 0.

**The task has a symmetry.** For `m ≠ 0`, `(a, b, c, q) → (m a, b, m c, m q)` maps the table on itself and the wave `k` on
`k / m`. The rows at the start are 97 independent draws of one law, the halves and hidden pairs are drawn evenly. So the law
of the whole run is the same after the map, and each of the 48 frequencies wins with one probability. It also gives an exact test
for any link between the winners and something read earlier: multiply the winners' set by a random `m` and read again.

A wave **wins** if it has 5% or more of the clock's power (an even share is 2.1%) in the last model read: at 441,047 for the ten
recorded seeds, at 160,000 for the cohort, where only seeds with 90% or more of the hidden pairs right count.

**Readings.**

1. *No frequency is favoured.* Over all seeds the chi-square of the 48 counts lies inside the 95% of the random multiples.
2. *Sums.* The winners hold `k1 ± k2 ± k3 = 0` and `2 k1 ± k2 = 0` as often as random sets of their size, within 20%. (In
   `capri_micro_v2` it was 0.60 of chance.)
3. *When.* How well does the power of a wave in the rows, or its amplitude in the clock, at update `t` tell the winners from the
   rest (area under the curve, 0.5 by chance)? By the rows of update 0: 0.50 to 0.55, since the decay alone shrinks the
   first table by `e⁻¹` every 10,000 updates of a standstill of 12,500 to 33,000 while the steps write over it. At the end of the standstill 0.65 by
   the rows. At 50,000 0.85 by the clock. When 10% of the hidden pairs are right 0.95 by the clock.
4. *Number and time.* Over seeds the number of winners and the time of the switch go together with a rank correlation inside ±0.3.
5. *The characters at `b` cannot choose by themselves* (derived, not a prediction): the map multiplies each character's part by a phase `χ(m)` and leaves its size, so
   *which* characters there are, and how strong, is the same for a run and its image, whose winners are others. Only their phases against the table's can count.
