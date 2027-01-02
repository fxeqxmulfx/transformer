# Can a single loss cutoff tell us whether every answer is correct?

At epoch 100,000 with rate 1, seed 41 has all 4,705 held-out answers
correct. Its mean held-out cross-entropy is about 0.00026516. The
usual sufficient cutoff is only $\log(2)/4705\approx0.00014732$.
How much of the difference comes from uncertain predictions that
are nevertheless right?

## 1. What can one error cost?

For any nonempty finite table with $n$ rows and at least two classes,
let $z_{ic}$ denote the score of class $c$ on input $i$. Use natural
logarithms. For labels $y$ write

$$
\ell_i(c)=\log\sum_j e^{z_{ij}}-z_{ic},\qquad
T(y)=\sum_i\ell_i(y_i),\qquad L(y)=T(y)/n. \tag{1}
$$

Every loss is nonnegative since the sum includes $e^{z_{ic}}$.
If a rival scores at least $z_{iy_i}$, two terms already give at
least $2e^{z_{iy_i}}$. Taking the logarithm and subtracting $z_{iy_i}$
gives $\ell_i(y_i)\ge\log 2$. Consequently

$$
T(y)<\log 2\quad\Longrightarrow\quad
z_{iy_i}>z_{ic}\quad\text{for every }i,\ c\ne y_i. \tag{2}
$$

The sufficient **mean** cutoffs for the three choices of table are

| Table | Rows | Mean cutoff |
| --- | ---: | ---: |
| Training | 4,704 | 0.000147352717 |
| Held out | 4,705 | 0.000147321399 |
| Both | 9,409 | 0.000073668528 |

The comparisons are strict and use $\log(2)/n$ before rounding.
Training loss alone in (2) controls the training rows.

## 2. How much uncertainty is unavoidable with these scores?

Choose any maximizer $p_i$ on each row, breaking ties arbitrarily.
The predictions themselves would incur mean loss $B=T(p)/n$ if
they were the labels. This is the least possible loss over all
labelings of this fixed table of scores. Indeed the two log partition
sums cancel row by row,

$$
E=T(y)-T(p)=\sum_i\left(z_{ip_i}-z_{iy_i}\right)\ge0. \tag{3}
$$

The summands vanish on correct rows. To make one answer wrong,
the smallest extra loss is the smallest lead over a runner-up,

$$
\delta=\min_i\min_{c\ne p_i}(z_{ip_i}-z_{ic}). \tag{4}
$$

Both $B$ and $\delta$ are available before reading any labels.
If $y$ differs from $p$ somewhere, (3) includes at least one term
of size $\delta$. If there is a tie for first, $\delta=0$ and the
strict comparison below fails for every labeling. Conversely if all
answers are strictly correct, $E=0$ and the finite minimum of the
positive leads is positive. Thus

$$
\text{all answers strictly correct}\quad\Longleftrightarrow\quad
E<\delta\quad\Longleftrightarrow\quad L(y)<B+\delta/n. \tag{5}
$$

Choose a row and rival attaining (4). Change the label of just that
row from the selected maximizer to the rival. That labeling has a
failure, and its total loss is exactly $T(p)+\delta$. It follows
both that the threshold is sharp over all labelings of these scores
and, by (2), that

$$
\log 2\le T(p)+\delta. \tag{6}
$$

[Lean checks (1)–(6) in total-loss units](../../src/Transformer/Rotate90/CapriNanoVersionTwo/LossThreshold.lean).
Dividing by $n>0$ preserves strict inequalities. The extremizing
labeling in this argument need not itself be an addition table.

## 3. What is left for gradient descent?

To use (5) along a trajectory it suffices to control the excess
and the smallest lead. For example, if $E_t\to0$ and
$\liminf_t\delta_t>0$, choose a positive number smaller than that
limit inferior. Eventually $E_t$ stays below this number while
$\delta_t$ stays above it. This gives eventual strict correctness
without a convergence hypothesis on the weights. A tie can also
approach in the limit of a trajectory with all finite predictions
correct, so the lower bound on the lead is only sufficient.

A more quantitative view of (3) is available at any state where
the maximizing labels are unique. By continuity they are locally
constant, so the derivative of $E$ is the sum over the wrong rows
of the derivatives of their leading scores minus those of their
correct scores. This connects the scalar threshold to the
[one-step margin decomposition](README.md#which-training-updates-repair-a-held-out-margin).
A change of winner requires a new comparison. The threshold by
itself supplies no control of a future step or of the held-out
loss from training loss alone.
