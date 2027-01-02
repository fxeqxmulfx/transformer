# Does one interval of constant steps work for every seed?

Yes, for stationarity. The proof uses every training pair at every
update. It allows every ordered list of 4,704 pairs, so there is no
test for admitting or excluding a seed. The bound holds for all real
initial parameters, including the original initialization. The loss
and the gradient here are those of the [actual tied network](global_smoothness.md#4-does-the-actual-tied-addition-objective-qualify).

## 1. How much can one step cost?

Fix a training list and write $F$ for its mean cross-entropy. Write
$g(w)=\nabla F(w)$. With a single fixed $\eta>0$ the iterates are

$$
w_{t+1}=w_t-\eta g(w_t),\qquad g_t=g(w_t). \tag{1}
$$

If $y$ is the answer on a row, the sum of the class masses includes
$\exp z_y$. Every mass is positive. The logarithm is increasing, so

$$
\log\sum_c\exp z_c-z_y\ge\log\exp z_y-z_y=0,\qquad F(w)\ge0. \tag{2}
$$

The [uniform smoothness proof](global_smoothness.md) gives a finite
$L\ge0$ for all training lists at once. Choose any motion $v$. Along
$w+sv$ the derivative of $F$ is $\langle g(w+sv),v\rangle$. Subtract
$\langle g(w),v\rangle$ and bound the difference, for $0\le s\le1$,

$$
\langle g(w+sv)-g(w),v\rangle
\le\|g(w+sv)-g(w)\|\|v\|
\le Ls\|v\|^2.
$$

At zero the curve and its quadratic upper bound agree. The derivative
comparison over the unit interval yields

$$
F(w+v)\le F(w)+\langle g(w),v\rangle+\frac L2\|v\|^2. \tag{3}
$$

Set $v=-\eta g(w)$. For $0<\eta\le1/(L+1)$ we have $\eta L\le1$.
The two terms subtracted from the original loss combine to give

$$
F(w)-F(w-\eta g(w))
\ge\eta(1-\eta L/2)\|g(w)\|^2
\ge\frac{\eta}{2}\|g(w)\|^2. \tag{4}
$$

## 2. What does that settle for an infinite run?

The mean loss is nonincreasing by (4) and bounded below by (2).
It therefore has a finite limit equal to its infimum over the trajectory.
Summing (4) cancels the intermediate losses. By (2), for every $n$,

$$
\sum_{t=0}^{n-1}\|g_t\|^2\le
\frac{F(w_0)-F(w_n)}{\eta/2}\le\frac{F(w_0)}{\eta/2},
\quad
\sum_{t=0}^{\infty}\|g_t\|^2<\infty,\qquad
g_t\longrightarrow0. \tag{5}
$$

The last two conclusions follow because the partial sums increase and
are bounded, so their successive differences tend to zero.
[Lean checks (1)–(5)](../../src/Transformer/Rotate90/CapriNanoVersionTwo/FixedRate.lean)
using the common $L$ before choosing the training set or initial point.
The proof needs no boundedness or convergence of the raw iterates.

The Lean theorem gives an existential interval. The [explicit bounds](global_bounds.md)
give $L<10^{28}$ for each seeded split and $L<1.9\cdot10^{28}$ even
with repeated pairs. For (4) we only need $\eta L\le1$. Thus
$0<\eta\le10^{-28}$ suffices on the seeded splits and
$0<\eta\le5\cdot10^{-29}$ works on every list.

The lower bound $L>2\cdot10^{27}$ on each split forces
$2/L<10^{-27}$. The global descent argument cannot justify any of the
tested rates 0.1, 0.5, 1 and 2. A trajectory can still satisfy a
better descent estimate. Stationarity alone also leaves the
answers undetermined. At the [tied stationary family](convergence.md#a-stationary-family-with-all-logits-tied)
all classifications fail to be strict.
