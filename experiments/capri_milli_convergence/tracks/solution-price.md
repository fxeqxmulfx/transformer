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
