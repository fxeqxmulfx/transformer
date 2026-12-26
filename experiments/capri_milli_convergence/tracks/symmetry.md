# Symmetry: what of the rule does convergence need?

Program: `../../capri_milli_mixed/src/why/symmetry.rs` and `symmetry/`. Hypothesis F of [`task.md`](../task.md).

## Design (committed before any run on another rule)

The network, the recipe, the 903,264 triples `(a, b, c)`, their halves, the 500 hidden pairs `(x, c)` and the batches stay as in the
recipe of `task.md`; the answers change. So a run of seed `S` on another rule has the first weights, the triples and the order of the
batches of the shared run `sS`, its control. Every rule has the form `q = answer(x, c)`, `x = quotient(a, b)`, and is drawn anew for
every seed:

| Rule | `x` | `q` | What it takes away |
| --- | --- | --- | --- |
| plain | `a / b` | `x + c` | nothing |
| renamed | `a / b` | `name(x) + c`, a random permutation | the tie between multiplying and adding in the field. Both groups stay. |
| logarithm | `a / b` | `log x + c`, `log 0 = 96` | the change of basis: a character of `a / b` is nearly a wave of `log x` |
| dihedral | `a / b` | the product in the dihedral group of order 96, both sides under random names; 0 if `x` or `c` is 0 | the cyclic group. 97 is prime, so every group of order 97 is a renamed sum; other groups need 96 values, those that are not 0. |
| latin | `a / b` | a random Latin square of `x` and `c` (Jacobson and Matthews) | the group of the second step |
| random-quotient | random, 96 pairs `(a, b)` a value | `x + c` | the group of the first step |
| random-function | `a / b` | random, 97 pairs `(x, c)` a value | even the Latin square |

**Are the hidden answers fixed by the seen ones?** (`why symmetry rules 100 … 105`; every rule and seed.) Every pair `(a, b)` has at least 27 triples
trained on and every row and column of the 97 × 97 pairs at least 83 of its 97 cells. Told the group and nothing of the names, one seen
cell of a row fixes the row, so all 500 are fixed for plain, renamed, logarithm, dihedral and random-quotient. Of a random Latin square
nothing but "no symbol twice in a row or a column" is left, and even that fixes 369 to 400 of the 500 at once and all 500 when each found one
is filled in. So a failure on the Latin square's hidden pairs is no lack of information; it says that the network does not use that kind of it. Of the random
function they are not fixed at all: whatever the network does, 1/97 is expected.

**A number from the rules alone.** Let one unit be a product `u(a) v(b) w(c) z(q)` of unit vectors. Near a start that knows nothing the loss falls with its
size at the slope `T = Σ u v w z` over the triples. The largest `T`, found by climbing from 200 starts (`symmetry/coupling.rs`):

| Rule | largest `T`, six seeds |
| --- | ---: |
| plain | 9.85 in each of the 1,200 climbs |
| random-quotient | 14.2 to 14.5 |
| latin | 18.5 to 19.3 |
| random-function | 14.4 to 19.7 |
| renamed | 20.6 to 25.0 |
| dihedral | 22.8 to 24.5 |
| logarithm | 61.75 |

The plain rule has the least of all names of the quotient. For it `T = Σ ûₖ v̂ₖ G(k, j) ŵⱼ ẑⱼ`, `G(k, j)` the Gauss sum of the
character `k` with the wave `j`, all of size `√97`, so `T ≤ √97 = 9.85` by Cauchy and Schwarz. For any names, the real character 48 of `x`
has `Σⱼ |G|² = 97 · 96` over the 96 waves `j ≠ 0`, so one of them has `|G| ≥ √97`. If the standstill is a saddle left along the
best such product (hypothesis A), the field's own names make it as long as names can. But the sum of squares `Σ |G|²` is the same for all names: if
the network feels all products at once, names do not matter.

**Runs.** Seeds 100 to 105, to 60,000 updates of the schedule of 441,047, stopped at the first report with 90% of the hidden pairs right. `S` is the
first report above 4% of the other held-out triples, the end of the standstill; `H` that above 90% of them; `P10` and `P90` those above 10% and 90%
of the hidden pairs. Known of the plain rule when this was written (seeds 0 to 9 and 100 to 103): `S` 12,500 to 33,000, median 20,000; `H` by 60,000 in 9 of
14; `P10` by 60,000 in 7 of 14. First stage: logarithm, renamed, latin, random-quotient; a random-quotient run that still stands at 40,000 ends there. Second
stage, with what is left of 1.5 million updates: dihedral, then renamed and latin on to 120,000, then random-function to `H`.

## Predictions

1. *logarithm*: `S` ≤ 5,000 in all six; no table stage, `P10` at most 1,000 updates after `H` in at least 5 of 6; `P90` by 60,000 in all six.
2. *renamed*: `S` before the control's in at least 5 of 6, ratio of the medians 0.2 to 0.7. The hidden pairs fare as in the plain rule: `P10` by
   60,000 in 2 to 5 of 6, by 120,000 in at least 4.
3. *latin*: `S` before the control's in at least 5 of 6, ratio of the medians 0.2 to 0.8; `H` by 60,000 in at least 4 of 6; the hidden pairs never above
   3% in a report; among the symbols that row and column leave, right no more often than a guess, within 0.1.
4. *random-quotient*: the one I am least sure of. `S` in 10,000 to 40,000 where it comes; `H` by 60,000 in at most 2 of 6; no table stage: where the held-out
   triples pass 10%, the hidden pairs have at least half of their accuracy in the last report. A table of `(a, b)` can hold the quotient in waves as easily as in any
   other way, so nothing calls for a table of `(x, c)`.
5. *dihedral*: as renamed, `S` before the control's in at least 5 of 6, `P10` by 60,000 in at least 2 of 6.
6. *random-function*: `H` by 60,000 in at least 3 of 6, the hidden pairs never above 3%.
7. The medians of `S` are in the order logarithm, then dihedral, renamed and latin, then plain. If all products count at once instead, renamed, latin and
   plain have medians within 20% of each other.
8. In the scores of the last state, the shape of the clock over the wrong candidates is at least 0.3 of the mean square for the renamed runs that got the hidden
   pairs, in the rule's own names, and at most 0.02 under foreign ones; at most 0.01 for latin. Before the last block, at `b`, six characters
   hold at least 0.6 of the function of `x` for renamed and latin, and six waves at least 0.5 for random-quotient.

## Second stage: changed after most of the first was seen

Seen by now, of seeds 100 to 104: random-quotient and logarithm get the hidden pairs in every run, by 13,750 to 30,000 and by 14,000 to 49,250. Of the renamed
runs one does by 60,000 and three do not, and of the controls one of six does by 160,000. Latin has all but a few of the seen pairs and none of the hidden ones.

So with `a / b` in place the second step is hard to judge: most controls would need more than 160,000 updates too. The dihedral group after `a / b` would leave
the same doubt. With a random quotient the sum is learned whole within 30,000 updates every time, which makes it the better place to change the second step. So the dihedral
rule is not run; in its place come two rules with the quotient of random-quotient (the same draw for every seed is not kept, the law is):

9. *random-dihedral*, `x` random, then the dihedral group. If any group will do, `P90` by 60,000 in at least 5 of 6 and the median of `P90` below 55,000,
   twice that of random-quotient so far.
10. *random-latin*, `x` random, then a random Latin square, to 40,000 updates, past the `P90` of every random-quotient run. The training loss falls below 4.2 in at least 4 of 6; the
   hidden pairs are never above 3%.

Then random-function to 40,000, and latin on to 120,000 for seeds 100 and 101 if updates are left. A second mark of the standstill, chosen after seeing the logs: `L`, the first report
with a training loss below 4.2. Several runs first learn half of the answer and stand again at a loss near `ln 97 − ln 2 = 3.88` with 2 to 4% right, so that `S` comes late.
