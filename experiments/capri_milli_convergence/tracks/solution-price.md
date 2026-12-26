# solution-price: is the clock the cheaper solution?

Hypothesis E of [`task.md`](../task.md). The program is `capri-milli-mixed why solution-price`
(`../../capri_milli_mixed/src/why/solution_price.rs`), the runs `../../capri_milli_mixed/runs/why/solution-price/`.

## Design, written before any run of this track

**What can the price be?** Not the norm of all weights: the scores do not see the scale of the table, Q, K, V, Out and Down
(`src/Transformer/TwoBases/HiddenScale.lean`), and the switch comes as well when no weight is shrunk at all, so long as the steps keep
their size against the weights (`capri_milli_mixed/README.md`, *How the decay does it*). What the decay and the rate do set is how far
a step moves the weights against their size. So a solution pays by what the blur of the steps costs it. Four readings, defined here
before they are taken:

1. **Rest price** `R`: the mean training loss at the constant rate 0.01 and decay 0.01 while the solution stands. This is the price
   that training itself pays. A table stands while the hidden pairs are under 10% right and the triples trained on at least 95%, a clock while the
   hidden pairs are at least 95% right.
2. **Blur price** `B(σ)`: the model is first cooled, 2,000 updates with the rate falling to 0 on a line, so that it lies on the floor. Then
   every weight of the table and the matrices moves by a normal draw of `σ` times the root mean square of its matrix; `B(σ)` is the mean loss
   on the triples trained on. `σ*` is where it reaches 0.1.
3. **Margin at one size of the scores**: the 1% quantile and the middle of the seen margins over the root mean square of the scores, and
   the loss with the scores scaled to a root mean square of 4.
4. **The weights whose scale is seen**: the root mean square of each Up, and the gains.

**Whose price?** (a) The table stage and the clock stage of one seed: `U`, the last weights saved with the hidden pairs under 5% and the
other held-out triples at least 95% right, and `V`, the first saved at least 20,000 updates after the hidden pairs pass 99%. The rule is
fixed here; it takes seeds 3, 6 and 9 of `runs/hidden-pairs` and those of the cohort that have both, in the order of their numbers.
(b) Networks refitted from the weights of `U` for 10,000 updates by `cause refit`: the **pure table**, its own scores without the clock's shape
(`shape 0`), and the **pure clock**, the scores of `V` without all parts but the clock (`table 0 simple 0 operands 0 to V`). Each is then
rescaled to the matrices' sizes at `U` (`cause rescale`), so that a step goes as far against the weights in both.

**The number of pairs.** `K` values of `c`, the first `K` of the 97 shuffled by the seed, so that the sets are nested; all `x`; the seed's hidden pairs
among them, some 5%. A batch is 2,048 triples as ever. From the pure table and from the pure clock of one seed training goes on at each
`K`. The two rest prices at one `K` say which solution is cheaper there; whether the network leaves its start says where training goes. Hypothesis E
says that the two agree. A network that has only a table can still guess: with `K` values of `c` a hidden pair is right by chance in 1/97 to
`1/K` of the cases.

### Predictions

Seen before they were written: the logs of the ten recorded seeds and of cohort seeds 100 to 102, whose training loss is 0.04 to 0.13 late in the
table stage and 0.004 to 0.009 after the switch. So prediction 1 is one only for seeds from 103 on.

1. `R` of the table is at least 3 times that of the clock in every seed that has both stages.
2. After cooling, at `σ` = 0.03 the table stage loses at least twice what the clock stage does, in at least 4 of 5 seeds, and `σ*` is at least 1.3 times
   as large for the clock. One and the same `σ` turns the blur price into the rest price in both stages, to a factor of 1.5.
3. At one size of the scores the clock's 1% margin is at least 1.2 times the table's.
4. Up's size differs by less than 20% between the stages, so it is not where the price is paid.
5. At `K` = 97 every pure table leaves within 60,000 updates (hidden pairs above 50%), and every pure clock stays for 20,000 (hidden pairs at least 99% right).
6. The table's rest price goes in proportion to the pairs, to a factor of 2, and the clock's changes by less than 2 from `K` = 97 down to 6. So the order
   turns near `K` = 97 · 0.005 / 0.05, about 10, and between 6 and 24.
7. Training turns there too: at `K` = 24 and above the clock stays and the table leaves, and at `K` = 3 and 6 the table stays and the clock is left, its hidden pairs
   falling under 80% within 20,000 updates.
8. From first weights at `K` = 6 the hidden pairs never come right, and at 24 they do.

I give 7 and 8 no more than even odds: that a network leaves a clock that answers everything, for a loss that is a little lower, has not been
seen in any run so far.

**What would break E.** A table that is dearer at rest and is not left, or a clock that is dearer and is not left, over a time in which the
other move is seen; or an order of the prices that turns at one `K` and a choice of training that turns at another.

### A second design, written after seed 6 of the first and before any run of this one

Seen: from the refits of seed 6 the pure clock is lost at `K` = 6 and 3 (hidden pairs 3% right after 6,000 updates), half lost at 12, and
kept at 24 and 97; the pure table leaves at 97 only. The training loss of the two starts falls together at small `K`: 0.0137 and 0.0138 at
update 2,000 of `K` = 6. So the table is not seen to be cheaper there, and the refitted clock is not at rest when it is lost: at `K` = 97 its
loss still falls from 0.045 to 0.007 over 8,000 updates. Two guesses now stand against each other:

- **The price turns** (E): at small `K` the clock pays more, and training goes down to the table.
- **The hold is lost**: at small `K` the two pay the same, and the steps wander over all networks that are right on the seen pairs, of
  which few are clocks. The hidden pairs are then forgotten because nothing seen asks for them.

The clock of training itself, `V`, is at rest from the first update, so its price can be read before it goes. Runs from `V` with `K` = 24, 12, 6
and 3 for 10,000 updates, and from `U` with `K` = 6 for as long, of seeds 3, 6, 9 and 100. At `K` = 6 the clock's price is the mean training loss of
the reports up to the last at which its hidden pairs are at least 80% right, at least two of them, the table's that of the same updates and
of the updates 6,000 to 20,000 of the first design's runs from the pure table. Predictions:

9. `V` loses the hidden pairs at `K` = 6 and 3 in all four seeds (under 50% within 10,000 updates) and keeps 90% at 24.
10. The hold is lost and the price does not turn: at `K` = 6 the clock's price is at most 1.25 times the table's at rest, in at least 3 of 4 seeds.
11. Under the blur too: at `K` = 6, both cooled, `B(0.03)` of the clock is within a factor of 1.5 of that of the table that has trained 20,000 updates on
    those pairs.
12. From the pure table at `K` = 24 the hidden pairs do come right if given 80,000 updates and not 20,000, in 2 of 2 seeds.

**A floor**, written before its runs. In seed 6 every rest price ends at 0.004 to 0.006, that of the table at `K` = 3 and of the clock at 97 alike. Both have to
divide, 9,312 pairs `(a, b)`, whatever `K` is. With one value of `c` nothing is left but the division and one permutation of `x`.

13. From `V` at `K` = 1 the price at rest is 0.003 to 0.006 in 4 of 4 seeds, and that of the clock at 97 is at most 1.5 times as much. Then the clock costs
    next to nothing beyond the division, and it is the table alone whose price goes with `K`.

**One rest or two?** Written after the 80,000 updates of seed 6 at `K` = 24. There the pure table went to the clock step by step, hidden pairs from 3% to 88%, and from
update 28,000 on at a training loss that no longer fell; the pure clock had come down to 92 to 97%. At `K` = 12 the pure clock stood at 44 to 52% from update 4,000 to 20,000 and
the table at 4%. If a `K` has one state of rest that is reached from both sides, the hidden pairs' accuracy at rest is a function of `K` alone, and neither
solution wins or loses.

14. At `K` = 12, seed 6, 80,000 updates from each start: the two come within 15 points of one another on the hidden pairs, by the mean of the last 10,000 updates.

To stay in the budget, seeds 3, 9 and 100 leave out `K` = 3 and take 10,000 updates in place of 20,000 where seed 6 was done by then; the pure table at `K` = 24 gets its 80,000
updates in seed 3 (prediction 12).

**The order at 12 and at 24.** Written after the long runs of seed 6, before any run of seeds 3, 9 and 100. Prediction 14 failed: at `K` = 12 the table stays at 4% and the clock at 40%
after 80,000 updates each. Their prices at rest, updates 40,000 to 80,000: 0.0034 to 0.0037 from the table and 0.0043 to 0.0047 from the clock. So in this seed the table is
the cheaper at 12, by a fifth, and at 24 the network left it at a price of 0.0050 for one of 0.0043. The rest of the budget goes to whether that is so in other seeds:
from the pure table and the pure clock of seeds 3, 9 and 100, 50,000 updates at `K` = 24 and at 12. This takes the place of their runs at
`K` = 3 and 6, of the 80,000 updates of prediction 12, and of `V` at 24 and 3 in prediction 9; the runs from first weights are 120,000 updates at `K` = 24 and 60,000 at 6, of seed 100.

15. By the mean loss of updates 30,000 to 50,000: at `K` = 12 the table start is cheaper than the clock start in at least 2 of the 3 seeds, by at least twice the standard error of the difference, and in
    no seed does its hidden accuracy pass 10%.
16. At `K` = 24 the table start passes 20% on the hidden pairs in at least 2 of 3 within 50,000 updates, and the clock start stays above 85% in 3 of 3.

**The two halves of a price.** Written before any reading of the blur price was in; seeds 3, 6 and 100 of the long runs were. The loss at rest differs by 3 times between seeds at the same `K` and
the same solution (0.0115 in seed 3 and 0.0035 in seed 6, tables at 12), so part of it is not of the adding. The blur price now splits: `added(σ)` is the loss of the scores averaged over all 96
triples `(a, b)` of a pair `(x, c)`, for 64 pairs trained on, where the division's own errors cancel.

17. At `K` = 97, `σ` = 0.03, the adding takes at least half of the table stage's blur price and at most a fifth of the clock stage's.
18. At `K` = 12 the table's `added(0.03)`, at the end of the long runs, is below that of the clock start in at least 3 of 4 seeds; at 24 above it in at least 3 of 4.
