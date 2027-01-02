# Can an arbitrarily small improvement suffice?

Suppose at a moving state the next loss is higher and the one after
that is lower by only $10^{-20}$. Is there any way to use such a small
decrease? The answer depends on where the states can accumulate.

The [Lean theorem](../../src/Transformer/Rotate90/CapriNanoVersionTwo/CompactDescent.lean)
allows a strict improvement of **any size** within a fixed number of
updates. It yields stationarity on a compact state space even if the
amount of progress divided by the squared gradient has no positive lower
bound available. A second theorem gives a conditional deadline. To apply
them to Nano we still need to prove the improvement and deadline bounds
on a suitable region for the original seeds.

## Where is the compact space?

A raw parameter group $w$ can grow without bound. In the notation of
[the convergence note](convergence.md#what-does-normalization-control-for-the-whole-trajectory),
let $a=32\epsilon$ for a table row and $a=\epsilon$ for a column. Put
$r=\sqrt{\|w\|^2+a}$, $u=w/r$, $s=1-\|u\|^2=a/r^2$ and $P_u=I-uu^\top$.
For finite weights $s>0$ and $w=\sqrt{a/s}\,u$. Write $B$ for the loss
as a function of all 225 vectors $u$ and $h$ for the derivative with
respect to this group, including every tied use of the table. The
factor $\sqrt{32}$ for the table is inside $B$.

Take the product of the **closed** unit balls in 32 dimensions.
All internal normalizations have positive epsilon, so $B$ and $h$ are
continuous there. The raw gradient $g$ and the image of this group
under one unit GD step are

$$
g=\sqrt{s/a}\,P_u h,\quad
v=u-\frac{s}{a}P_u h,\quad
T(u)=\frac{v}{\sqrt{s+\|v\|^2}}. \tag{1}
$$

For the first identity differentiate $u$ with respect to $w$ to get
$P_u/r$. For the other two, divide $w-g$ and its normalization
denominator by the old radius $r$. The ratio $(w-g)/r$ equals $v$
and the new squared radius divided by $r^2$ equals $s+\|v\|^2$.
All groups use the old state on the right side.

When $s=0$, (1) sets the raw gradient of this group to zero and keeps
its direction unchanged. The denominator is one there and positive
in the interior. Thus $T$ and the full raw gradient $G$ are continuous
on the compact product. In the interior of each ball the change of
coordinates has the stated inverse, so a fixed group has $g=0$. Conversely
$g=0$ implies $v=u$ and the denominator is one. Thus $T(x)=x$ if and
only if $G(x)=0$, including on every face. Here $x$ denotes the joint
state. This is the original GD map at all finite epochs. The added
faces describe possible limits.

The general theorem also applies to any compact forward-invariant subset
of this product. One can start at a later epoch $t_0$ and use an inclusive
deadline of $100000-t_0$ without changing the updates.

## Sliding the window

Choose an integer $K\ge1$ and a ceiling $C$. Assume a continuous loss
$B$, a continuous update $T$, and the following **finite** condition on
the compact set.

$$
B(x)\le C,\quad T(x)\ne x
\quad\Longrightarrow\quad
\exists i\in\{1,\dots,K\},\quad B(T^i x)<B(x). \tag{2}
$$

Here $T^i$ means $i$ applications of $T$. The horizon is common to the
states. The improving index and the size of the decrease may both vary.
For a trajectory starting below or at $C$, define

$$
W(x)=\min_{0\le j<K} B(T^j x).
$$

This finite minimum is continuous. If $W(x)\le C$, then
$W(Tx)\le W(x)$. Indeed, any minimizing index $j>0$ survives the shift.
If only $j=0$ minimizes, either the state is fixed or (2) supplies a
better loss among the next $K$. Induction keeps the window minimum
below the ceiling even when **individual losses exceed it**.

The key equality case is

$$
W(x)\le C,\quad W(T^K x)=W(x)
\quad\Longrightarrow\quad T^{K-1}x\text{ is fixed}. \tag{3}
$$

Take a minimizing $0\le j<K$. If $T^j x$ moves, (2) gives
$W(T^{j+1}x)<B(T^j x)=W(x)$. Since $j+1\le K$, monotonicity then gives
$W(T^Kx)<W(x)$, a contradiction. Hence $T^j x$ is fixed and every
subsequent iterate agrees with it. Lean proves these facts in
[DescentWindow](../../src/Transformer/Rotate90/CapriNanoVersionTwo/DescentWindow.lean)
using $K=\texttt{lag}+1$.

There is also a single-step Lyapunov function. With
$V(x)=\sum_{i=0}^{K-1}W(T^i x)$ the middle terms cancel,

$$
V(x)-V(Tx)=W(x)-W(T^K x)\ge0 .
$$

By (3) the inequality is strict whenever $T^{K-1}x$ is still moving.

## Why does the gradient vanish?

Write $x_n=T^n x_0$. The nonincreasing $W(x_n)$ converges to some
number $w_*$ because it is bounded below on a compact space. Assume a
continuous output $G$ vanishes at all fixed points. For Nano this is
the raw gradient from (1).

If $\|G(x_n)\|$ fails to tend to zero, there is an $\varepsilon>0$
with arbitrarily late $\|G(x_{n+K-1})\|\ge\varepsilon$. Select these
indices $n$ and pass to a convergent subsequence of the **earlier**
states $x_n$, with limit $x_*$. Continuity gives
$W(x_*)=W(T^Kx_*)=w_*\le C$ since both sequences have the same limit.
By (3), $T^{K-1}x_*$ is fixed. But continuity of the output would
give $\|G(T^{K-1}x_*)\|\ge\varepsilon$. This contradiction proves the
limit at all epochs, including the states skipped in locating a decrease.
The conclusion is convergence to zero. The argument does not bound the
sum of squared gradients.

The first result of
[CompactDescent](../../src/Transformer/Rotate90/CapriNanoVersionTwo/CompactDescent.lean)
is this limit argument for a general continuous energy. The second
applies it to the sliding minimum. The proof assumes first countability
for subsequences, which holds on the finite-dimensional compact product.

## How can a deadline enter?

For Nano let $m$ be the smallest correct logit gap on all 9,409 rows.
It is continuous as a finite minimum of continuous score differences.
Consider the closed set

$$
E=\{x:W(x)\le C,\ m(T^{K-1}x)\le0\}.
$$

Suppose every fixed point with loss at most $C$ solves the task
strictly. On $E$, the continuous function
$\Delta(x)=W(x)-W(T^Kx)$ is strictly positive. Otherwise (3) gives a
fixed point $y=T^{K-1}x$ and $B(y)=W(y)\le C$, contradicting the failed
margin there. Compactness gives a strictly positive minimum $\delta$
if $E$ is nonempty. If it is empty, any positive $\delta$ works.

For an actual deadline one needs a **size** for the gain. It suffices
to establish $\Delta(x)\ge\delta$ on $E$ directly, without a separate
statement about fixed points. Suppose $B\ge L$, and choose an integer
$M$ with

$$
MK\le N+1,\qquad M\delta>W(x_0)-L. \tag{4}
$$

If every epoch through $N$ failed, so would $K-1,2K-1,\ldots,MK-1$.
Apply the cost bound to $x_0,x_K,\ldots,x_{(M-1)K}$ and add. The result
is $M\delta\le W(x_0)-W(x_{MK})\le W(x_0)-L$, contrary to (4).
Scoring the state after the deadline is unnecessary. The map itself
is defined for arbitrarily late times.

[WindowDeadline](../../src/Transformer/Rotate90/CapriNanoVersionTwo/WindowDeadline.lean)
proves the uniform gap and the joint conclusion with the explicit budget.
In the checked three-state example the losses are $1,2,0,0,\ldots$,
the update advances to the next state and stops at state two, and
only that state has positive margin. With $K=2$ and $C=1$ the window
minima are $1,0,0,\ldots$. The only window ending in failure begins
at state zero and costs one. Taking $L=0$, $M=2$ and $N=3$ gives
$MK=4=N+1$ and $M\delta=2>1$. The first hit occurs at epoch two.

## Why do the regional hypotheses matter?

There are two different obstructions to checking (2) and (4) on the
whole compact product.

1. For **any** ceiling strictly above $\log 97$, the
   [stationary family](convergence.md#why-the-same-family-precludes-uniform-quadratic-progress)
   contains a stationary point $\theta_*$ at loss $\log97$ with an
   eigenvalue $\lambda>2$ of its raw Hessian. Let $v$ be a corresponding
   unit eigenvector. At unit step the derivative of the update in this
   direction is $(1-\lambda)v$. For each fixed $i\ge1$, Taylor expansion
   at the stationary point gives
   $$
   F(T^i(\theta_*+t v))-F(\theta_*+t v)=
   \tfrac12\lambda\big((1-\lambda)^{2i}-1\big)t^2+O(t^3).
   $$
   Indeed the first-order displacement after $i$ updates is
   $(1-\lambda)^i t v$, the linear term of the loss vanishes, and the
   second-order displacement changes its quadratic term only by $O(t^3)$.
   The displayed coefficient is positive. For any proposed finite $K$,
   sufficiently small nonzero $t$ makes the initial loss below the
   ceiling and **all** of the next $K$ losses strictly higher. Thus (2)
   on a global sublevel cannot apply from such a ceiling. This is an
   obstruction for a region, independent of what any seed reaches.
2. If all 225 groups lie on the boundary, (1) fixes them regardless
   of the predictions. Such points need no improvement in (2). Any
   one of them below the ceiling with a nonpositive margin would
   invalidate a strictly positive failure cost on that region. This is
   why a compactification alone cannot transfer the gradient conclusion
   to classification.

The missing step for the original seeds is control of the relevant
states, including possible limits, with a usable horizon and cost.
A finite successful prefix by itself provides neither. Lean covers the
abstract implications. Equation (1) and the Taylor argument are the
analytical connection to this architecture.

## Can a bad fixed point have small training loss?

Take the [terminal weights of seed 839559434](README.md#which-seed-missed-the-deadline)
as a tuple of nonzero vectors $w_i$. Multiply all groups by a common
positive number $c$. The effective coordinates satisfy

$$
u_i(c)=\frac{w_i}{\sqrt{\|w_i\|^2+a_i/c^2}}\longrightarrow
q_i=\frac{w_i}{\|w_i\|}.
$$

All hidden activations retain the original epsilon. In the product of
closed balls every group of $q$ has $s_i=0$. By (1), $Tq=q$ and $G(q)=0$.
The [integer gap check](src/smoothness/enclosure/gaps.rs) with
`boundary=true` bounds the loss there between 0.00014809595 and
0.00014809596. It resolves all 9,409 winners. The three errors are the
same as at $c=1$, with the worst margin strictly below $-1.3236$.
The least nonzero-offset mean training gap exceeds 12.298. The integer
calculations agree with and without release overflow checks.

This excludes a uniform positive failure cost on the full sublevel
with ceiling 0.000149, for **every** choice of window size. Indeed
$W(q)=B(q)=W(T^K q)$ while the last state of the first window is $q$
and has negative margin. The same obstruction persists on the finite
part of that sublevel. Given any finite horizon $N$ and tolerance
$\delta>0$, for every $j=0,\ldots,N$ we have

$$
T^j u(c)\to q,\quad B(T^j u(c))\to B(q),\quad
m(T^j u(c))\to m(q),\quad G(T^j u(c))\to0.
$$

These follow from continuity and $T^j q=q$. There are finitely many
indices, so choose $c$ larger than the largest of their individual
thresholds. Then at every such epoch the loss is below 0.000149, the
margin is below $-1.3236$ and the gradient norm is below $\delta$.
Taking $N=2K-1$ and also requiring the losses to lie within
$\delta/3$ of $B(q)$ makes the difference between the minima of the
two consecutive windows less than $\delta$ in absolute value.

These scaled starting weights are a test of a proposed regional proof.
They are outside the original initialization rule. The limit point
also has a nonzero derivative in angular directions. The reported
`derivative_squared` for `boundary=true` differentiates
$w\mapsto B((w_i/\|w_i\|)_i)$ at the supplied representatives.
Its square root exceeds $3.19\cdot10^{-5}$. The derivative of the
direction map is $(I-q_iq_i^\top)/\|w_i\|$, so some
$(I-q_iq_i^\top)h_i(q)$ is nonzero. This is consistent with the
vanishing **raw** gradient in (1), which has a factor $\sqrt{s_i/a_i}$.
The [necessary limit condition](normalized_limit.md) therefore rules
out this point as the limit of any real GD trajectory starting with
finite weights on this split. The obstruction to a uniform deadline
on the full sublevel still applies.
