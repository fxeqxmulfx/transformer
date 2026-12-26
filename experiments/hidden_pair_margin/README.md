# Does the largest margin answer pairs it never saw?

## Question

Capri-Milli answers `(a / b + c) mod 97` on pairs `(x, c)`, `x = a / b`, that it never saw, once a clock
has outgrown its table of the seen pairs
([`capri_milli_mixed`](../capri_milli_mixed), § *The switch to the clock*). A
network that minimizes the cross-entropy with a vanishing penalty on its norm has the largest margin that its
norm allows (Wei et al., 2019, as Morwani et al. below use it). Is the clock what the largest
margin over the *seen* pairs asks for? And if it is, is a network close to the largest margin right on the
hidden pairs too?

Morwani et al. (arXiv 2311.07568, § 4) answer the first question when every pair is seen, for a
smaller network: one hidden layer, the square as activation, the scores
`f(x, c)[q] = Σᵢ (uᵢ(x) + vᵢ(c))² wᵢ(q)` of `(x + c) mod p`, and the norm
`(Σᵢ ‖(uᵢ, vᵢ, wᵢ)‖³)^(1/3) ≤ 1`. The largest margin is then

`γ* = √(2/27) / (√p (p − 1))`,

and only clock neurons reach it, whose `u`, `v` and `w` are waves of one frequency. Their proof weighs
all `p²` pairs alike, so it says nothing once a pair is hidden. Here pairs are hidden and the same
question is put to a computer.

## Method

A neuron scaled by `t` counts `t³` times, in the scores and in the cube of the norm alike. So a network of
norm at most 1 is a mixture of neurons of norm 1 with weights that add up to at most 1, and both questions
are linear programs with a variable for each of the infinitely many neurons:

- the largest margin: the most that every seen margin can reach;
- the worst hidden margin: the least mean margin over chosen hidden cells `(x, c, candidate)` of any
  network whose seen margins are all at least `1 − loss` of the largest.

`margin.rs` solves them by column generation. The program over the neurons at hand
(`linear_program.rs`, a dense interior-point method) weighs the margins. The search (`neuron.rs`) climbs
from 150 random neurons and the 40 heaviest to the neuron that those weights like best. It joins, and so
on until the two bounds meet. `task.rs` merges the margins that the symmetries
`x ↦ a x + i, c ↦ a c + j` and the exchange of `x` and `c` move onto one another.

The two bounds are not equally sure. One is the margin of a network at hand, so "more than γ*" needs only
the floating-point arithmetic of that network. The other is the value of the best neuron found, so "no
more than γ*" trusts the search to have found the best one. Nothing here is proved.

The tests check the linear program on one solved by hand, the search against γ* with every pair seen and
on random weights, the symmetries' orbits, and the whole method against γ* at `p` = 5, 7 and 11.

```sh
cargo test --release
target/release/hidden-pair-margin 7 random:1:1 0.0001 0.001 0.01   # p, 1 hidden pair by seed 1, losses
target/release/hidden-pair-margin 7 0,0:1,2                         # these two pairs hidden
target/release/hidden-pair-margin 11 row:11                         # the whole row x = 0
```

## What it found

Every margin below is in units of γ*, so 1 is what the best clock network gives every pair, and a hidden margin
below 0 is a wrong answer.

### The exact largest margin

| `p` | Hidden | Largest margin: reached, bound | The least hidden margin of that network |
| ---: | --- | --- | ---: |
| 5 | 1 pair | 1.0252, 1.0253 | 0.002 |
| 7 | 1 | 1.0000, 1.0001 | 1.00 |
| 7 | 2, by their places, below | 1.0000 to 1.0064 | −0.04 to 1.00 |
| 7 | 3 random | 1.0071, 1.0072 | −0.10 |
| 7 | 5 random | 1.0272, 1.0273 | 0.05 |
| 7 | 8 random | 1.0646, 1.0647 | −0.20 |
| 7 | the row `x = 0` | 1.0950, 1.0951 | −2.59 |
| 11 | 1 | 1.0000, 1.0001 | 1.00 |
| 11 | 2, 3 and 4 random by seed 1, 4 by seed 2 | 1.0000, 1.0001 | 1.00 |
| 11 | 2 of one row, or of one answer | 1.0000, 1.0001 | 1.00 |
| 11 | 6 random by seed 1 | 1.0002, 1.0002 | 0.89 |
| 11 | 6 random by seed 2 | 1.0000, 1.0001 | 1.00 |
| 11 | the row `x = 0` | 1.0538, 1.0539 | −0.50 |
| 13, 17, 19 | 1 | 1.0000, 1.0001 | 1.00 |
| 13 | 5 and 8 random | 1.0000, 1.0001 | 1.00 |

With few pairs hidden, then, hiding them changes nothing: the largest margin over the seen pairs is
still γ*, clock neurons still reach it, and the hidden pairs get γ* as well. With more hidden, something
other than a clock does better on the seen ones, and it may be wrong on the hidden. The number that may be
hidden grows with `p`: none at 5, one at 7, four in both draws at 11 and six in one of two, eight in the one
draw at 13, which is 4.7% of the pairs. Capri-Milli has 5.3% hidden.

At `p` = 7 the symmetries leave a second hidden pair beside `(0, 0)` few kinds. In the same row, in the
same column or of the same answer the largest margin is 1.0063 to 1.0064; `(1, 1)`, `(1, 3)` and `(1, 5)`
give 1.0006; `(1, 2)` and `(1, 4)` give 1.0000. Pairs on a line hurt most, and a whole row is out of
reach: nothing then says what `u(0)` is. The two draws of six at `p` = 11 fit this: the one that fails has
two pairs in a row, two in a column and two of an answer, the other only two of an answer.

### Near the largest margin

The least mean margin of one hidden pair over its `p − 1` wrong candidates, for networks that lose a
share `ε` of the largest margin on the seen pairs:

| `ε` | `p` = 7 | 11 | 13 | 17 | 19 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0001 | 0.847 | 0.824 | 0.812 | 0.784 to 0.792 | 0.766 to 0.795 |
| 0.001 | 0.534 | 0.463 | 0.426 | | |
| 0.01 | −0.358 | | | | |
| 0.03 | −1.398 | | | | |

It falls as `1 − C √ε`, not as `1 − C ε`: at `p` = 7, `C` is 15.3, 14.7, 13.6 and 13.8 down the
column. `C` grows with `p`, 15.3, 17.6, 18.8, about 21 and 20 to 23 at `ε` = 0.0001, which is close to `5 √p`. The two ranges
are of programs that stopped at 200 rounds. With several pairs hidden this was not measured: at `p` = 11 with
three the program did not end in 25 minutes.

The root has a reason. At the largest margin the clock neurons are at the top of a smooth hill, so a
neuron moved by `δ` off the clock loses about `δ²` of the margin on the seen pairs, and the hidden margin
moves by `δ`. And `√p` has one too. A clock neuron's weights are of size about `1/√p`, so its margin at a
pair is about `p^(−3/2)` and the margin's slope in the pair's own weights about `1/p`, which is `√p` times
the margin.

So a network a thousandth short of the largest margin can give a hidden pair half the margin of the seen
ones, and one a hundredth short, at `p` = 7, can be wrong on it. At `p` = 97 the rule `5 √p`, far outside
the range where it was read off, would let a network that loses 0.04% be wrong on one pair.

## The theorem to aim at

The exact statement first. *For `p ≥ 7` and one hidden pair, the largest margin over the other pairs is
γ\*, and every network that reaches it gives the hidden pair the margin γ\*.* For more pairs: *there are
`δ > 0` and `p₀` such that the same holds for every prime `p ≥ p₀` and every hidden set with at most `δ p`
pairs in each row, each column and each answer.* The runs agree with the first and do not refute the
second. They show that `p` = 7 is too small for two pairs in a row, and that a whole row is too much.

Then the one with room for error, which a trained network needs: *the mean margin over a hidden pair is
at least `1 − C √(p ε)` when the seen margins are at least `1 − ε`.* The table
speaks against a bound without the root, and against a constant in place of `C √p`.

A way to prove the exact one is the dual program. One needs weights of the seen margins that add up to 1
and that no neuron of norm 1 values above γ*. Uniform weights over all pairs do this in Morwani et al.;
the correction that moves the hidden pairs' weight onto the seen ones must vanish at every clock neuron
together with its slope there. That is at most about `10 p²` linear conditions on about `p³` weights, which
leaves room once `p` is past 10 or so, in line with the table. Whether the corrected weights stay positive, and
whether no neuron far from the clocks gains from them, is the work to be done. This is a plan and not a
proof.

For another network this is done, in Lean: `src/Transformer/TwoBases/HiddenPairs`. Its units multiply three
complex numbers, one of each input and one of the candidate, in place of the square of a real sum, and
its norm is the sum over the units of the product of the three sizes. The weights are found as above, by
a correction with one number for each row, column and answer. For these units the second statement holds
with `δ = 1/10` and no `p₀`, for the largest margin (`lead_eq_of_few_hidden`) and for the least norm
(`fitsLabels_of_few_hidden`), and the 500 pairs that each of the seeds 0 to 9 of `capri_milli_mixed` hides
are covered (`Recorded`).

How many pairs of one line, a row, a column or the pairs of one answer, have to be seen? If every pair off
the line is seen, `s` pairs on it are enough when `s² ≥ 6 p` (`HiddenLine`), which is 25 of 97 at `p` = 97. In
the other direction, when some line has fewer than `√p` seen pairs, at most 9 at `p` = 97, some network fits
the seen pairs at a smaller norm than the clock (`FewSeen`). This was proved for the least norm and not for the
largest margin, and it does not mean wrong answers: the network of the proof still ranks the right answer
first at every hidden pair as long as one pair of the line is seen (`FewSeenRight`). Whether the network of
least norm does so too is open. With no pair of the line seen it gives every candidate the score 0 on a
hidden row or column (`SilentLine`).

That norm is not the weight decay of a trained network, which counts the squares of all weights. For the
squares the result for the least norm holds on the same sets: with at most `p/10` hidden pairs on each
line, or the 500 of each of the seeds 0 to 9, no network of these units that fits the seen pairs has less weight
decay than the clock, `3 p^(4/3)`, and one with no more gives every hidden pair its label (`DecayLeastSets`). An
exact fit is not needed. At `p` = 97, with at least 97 units and a positive coefficient of at most 1/700000, every
global minimum of half the squared errors of the seen pairs plus that coefficient times the squares of all weights
answers all pairs right (`DecayObjectiveSets`). The weights are complex. With real ones every network of these
units that fits the seen pairs has more weight decay than `3 p^(4/3)` for odd `p`, and which has the least is not
known (`DecayReal`).

This is for scores that are the labels, `1` and `0`, and not for the largest margin at a given weight decay. A lead
of 1 costs much less than the labels. At `p` = 97 a clock of eight waves gives every pair this lead with 689.6 or
less, where the clock of the labels has 1337. A clock that gives it needs at least 288.9
(`TablePrice.le_decay_of_isClock`). With every pair seen and complex weights some clock has the largest margin at a
given weight decay (`LeadsByDecay.exists_least_clock`). With hidden pairs this is open. With real weights it is
false in a small case: at `p` = 7 with the one pair (0, 0) hidden a network of six units leads by 1 at the other 48
pairs with the weight decay 49.55, where every clock with real weights needs at least 49.66, and it is wrong at
(0, 0) (`LeadsByDecay.real_clock_beaten`). At `p` = 97, with less weight decay than the clock of the labels has, a
network can lead by 1 at all the pairs that one of the seeds 0 to 9 sees and be wrong at 100 of the 500 hidden ones
(`DecayLeadsRecorded`). It does not have the least, for the eight waves alone need less.

These are statements about networks of small norm, and none says that training reaches one. The ten seeds of
`capri_milli_mixed` were also trained at the rate 0.01 without any weight decay, on the same seen pairs, and
end with 0.4% to 1.4% of the hidden pairs right. With the decay 0.01 all ten end with at least 99.92%.

For the square and real weights the two statements above stay open.

## What it does not say

The network here is not Capri-Milli: one hidden layer, the square, no attention, no residual stream, no
quotient. Its norm is the one for which clocks are known to be best with every pair seen. And a trained
network is at some distance from the largest margin, which by the second table matters a great deal.
