# How much can the full gradient turn inside one update?

Take the stored weights $x$ of one original run, with training mean
cross-entropy $F$. Recompute $g=\nabla F(x)$ in real arithmetic. For
the unit step, write $S=\|g\|^2$ and set

$$
p(t)=x-tg,\qquad h(t)=\nabla F(p(t)),\qquad A(t)=\nabla^2 F(p(t))g,
\qquad 0\le t\le 1 .
$$

All 4,704 training pairs contribute to $g$ and to each $h(t)$.
Finiteness of the derivatives follows from positive epsilons in every
normalization and the smooth activation and softmax. Assume $S>0$.
The point at $t=1$ is the next real GD state from $x$. At positive
checkpoint epochs we make no assertion about reaching $x$ from the
exact real initialization.

## What constant do we want?

For $0\le s<t\le1$, the distance between the parameters is
$(t-s)\sqrt S$. Since $h'=-A$, integrating between those times gives

$$
\frac{\|h(t)-h(s)\|}{\|p(t)-p(s)\|}
 \le \sqrt{\frac{U}{S}},\qquad U=\max_{0\le z\le1}\|A(z)\|^2. \tag{1}
$$

At a maximizer, take one-sided secants tending to that point. The
ratio tends to $\sqrt{U/S}$ by differentiability. Thus (1) gives
the least Lipschitz constant **on this segment**. Only the Hessian
in the direction $g$ matters. Its operator norm, comparisons between
different steps, and bounds on future steps are separate questions.

## When does loss decrease?

The scalar function $f(t)=F(p(t))$ has $f'(0)=-S$ and
$f''(t)=\langle g,A(t)\rangle$. Integrating twice gives

$$
F(x-g)=F(x)-S+\tfrac12 W,\qquad
W=2\int_0^1 (1-t)\langle g,A(t)\rangle\,dt. \tag{2}
$$

Writing $C=\max_{0\le t\le1}\langle g,A(t)\rangle$, the integral
of the nonnegative weight is one, hence
$W\le C\le\sqrt{SU}$. Each of $U\le S$, $C\le S$, $W\le S$
therefore suffices for a loss drop of at least $S/2$.
The last condition is also necessary by (2). A strict drop is
equivalent to $W<2S$. The signed integral can be small even if the
gradient turns sharply. An independent calculation of the two losses
in (2) checks $W$ but cannot upper-bound $U$.

## How can finitely many operations cover the segment?

Use $N$ equal subintervals. For $j=0,\ldots,N-1$ let
$v=g/(2N)$ and use the local coordinate $-1\le u\le1$ in

$$
p(t)=x-(2j+1)v+uv,\qquad t=\frac{2j+1-u}{2N}.
$$

The [interval network](src/smoothness/enclosure/network.rs) evaluates
the same forward pass and reverse pass as in the [real step
check](real_steps.md). The [derivative
calculation](src/smoothness/enclosure/network/segment.rs) carries
enclosures for each scalar's value at $u=0$ and its derivative
throughout the subinterval. If the absolute derivative is bounded by
$b$, integrating from zero encloses all values by enlarging the
center interval by $b$ on each side. This gives the ranges for the
product rule and chain rule. For $y=z^{-1/2}$, $y'=-z'y^3/2$.

The activation is $\phi(z)=6b\,s$ with $b=2\sigma(z/3)-1$,
$s=\sigma(z)$, and $\sigma$ the logistic sigmoid. With primes here
denoting derivatives in $z$,

$$
(6b)'=1-b^2,\quad(6b)''=-b(1-b^2)/3,\quad
s'=s(1-s),\quad s''=s'(1-2s).
$$

The product rule yields both $\phi'$ for the forward derivative
and $\phi''$ for differentiating the adjoint. For softmax
probabilities $q_i$ and logits $z_i$, let
$d_i=dz_i/du-dz_y/du$ with $y$ the correct class. Differentiating
the common denominator gives
$dq_i/du=q_i(d_i-\sum_k q_kd_k)$. The correct class contribution
$q_y-1$ and its derivative equal the negative sums of their rivals.
Both uses of each embedding row contribute to the same gradient.

At the output the derivative is $A(t)/(2N)$. After multiplying
by $2N$, [the report](src/smoothness/enclosure/curvature.rs) forms
squared lengths and inner products. The largest lower and largest
upper endpoint over the subintervals give valid bounds on each
maximum. For $W$ the integral of $2(1-t)$ over interval $j$ is
$(2N-2j-1)/N^2$. Multiply that interval's quadratic enclosure by
its nonnegative weight and sum. All comparisons use the outward
integer endpoints with common denominator $2^{96}$. The decimal
values in the [experiment report](README.md#how-much-does-the-gradient-turn-inside-a-step)
are rounded outwards. A failed range check or an inconclusive
comparison gives no certificate.

## Why keep the next two derivatives?

At seed 421's saved epoch 100,000, one mean-value interval gives
$L\le 1.513$. The exact change in loss in (2) suggests very little
curvature along that particular step. Could the upper bound be loose?

The [third-order calculation](src/smoothness/enclosure/network/taylor.rs)
carries four intervals for every scalar $z$ in the same forward and
reverse passes. They enclose
$z_0=z(0)$, $z_1=z'(0)$, $z_2=z''(0)/2$, and
$Z_3\supseteq\{z'''(u)/6:|u|\le1\}$. Taylor's theorem applied
separately to the value, derivative and half-second derivative gives

$$
\begin{aligned}
z(u)&\in z_0+uz_1+u^2z_2+u^3 Z_3,\\
z'(u)&\in z_1+2uz_2+3u^2 Z_3,\\
z''(u)/2&\in z_2+3u Z_3.
\end{aligned}
$$

Use $[-1,1]$ for odd powers and $[0,1]$ for $u^2$. The unknown points
in the three Taylor remainders can differ. Keeping the signed first
two derivatives at the center lets them cancel when we sum rows.
Only the last coefficient needs bounds throughout the interval.

To check the propagation, write $Z_0,Z_1,Z_2$ for the three ranges
above, and use $Y_i$ for another scalar. The third divided derivative
of the product is enclosed by $\sum_{i=0}^3 Z_iY_{3-i}$. For a
composition $f(z)$ the corresponding expression is

$$
 f'(Z_0)Z_3+f''(Z_0)Z_1Z_2+f'''(Z_0)Z_1^3/6.
$$

For inverse square root, factor out $Z_0^{-1/2}$ and use the
coefficients $-1/2,3/8,-5/16$ of $(1+v)^{-1/2}$ through order three
with $v_i=Z_i/Z_0$. The logistic function has
$s'''=s'((1-2s)^2-2s')$. Form the activation and its derivative from
these sigmoid quantities by products. The code also checks that
the denominator for each normalization is resolved as positive.

For softmax, let $q_{i,k}$ denote the $k$th derivative divided by
$k!$ at a common point. Expand $d_i$ and $\mu=\sum_i q_i d_i$
in the same convention. From $q'_i=q_i(d_i-\mu)$, for $k=0,1,2$,

$$
\mu_k=\sum_i\sum_{j=0}^k q_{i,j}d_{i,k-j},\qquad
q_{i,k+1}=\frac{1}{k+1}\sum_{j=0}^k q_{i,j}(d_{i,k-j}-\mu_{k-j}).
$$

Apply this recurrence at the center through order two and over
the interval through order three. The answer logit cancels itself
exactly in $d_y=0$. Finally use the derivative range from the second
Taylor line as the enclosed slope in (1). This gives
$0.000013695\le L\le0.000013716$ on the example above without
subdividing the step. A much larger early step may need subdivisions
even to resolve every denominator.

## What if a few segments are steep?

Suppose $L_t$ bounds (1) for the update starting at epoch $t$.
Let $F_t$ be the loss and $S_t=\|g_t\|^2$. On a stationary step
the segment is a point and one can take $L_t=0$. On each step (2)
and Cauchy–Schwarz imply

$$
(1-L_t/2)S_t\le F_t-F_{t+1}. \tag{3}
$$

The [Lean proof](../../src/Transformer/Rotate90/CapriNanoVersionTwo/SegmentCurvature.lean)
also gives a first-derivative argument. Fix one step. At local time
$s\in[0,1]$ the derivative of the loss is
$-\langle g_t,h(s)\rangle$. Subtract its initial value $-S_t$.
By (1) the difference is at most
$\|g_t\|\|g_t-h(s)\|\le L_t S_t s$.
The quadratic $F_t-s S_t+L_t S_t s^2/2$ starts at the same value
and its derivative dominates the loss derivative throughout. Compare
at $s=1$ for (3).

Take any $\gamma>0$. A sufficient condition for stationarity is
a single real $B$ such that

$$
Q_n=\sum_{t<n}(L_t/2+\gamma-1)S_t\le B
\qquad\text{for all }n. \tag{4}
$$

In fact, $V_n=F_n-Q_n$ satisfies
$V_n-V_{n+1}\ge\gamma S_n$ by (3). If $F_n\ge m$, then
$V_n\ge m-B$. Summing gives
$\sum_{t<n}S_t\le (F_0-m+B)/\gamma$ for every $n$. Thus
$\sum_t S_t<\infty$ and $g_t\to0$. Mean cross-entropy permits $m=0$.
The Lean example takes the scalar loss $x^2/2$ starting at one.
The first update goes to zero, $L_t=1$ suffices throughout, and
$\gamma=1/2$ makes every term in (4) zero.

Condition (4) permits arbitrarily steep individual steps. For example,
if the $S_t$-weighted average of the $L_t$ is at most $2-2\gamma$
for all sufficiently long prefixes with positive total weight, then
all those $Q_n$ are nonpositive. A maximum over the finitely many
earlier prefixes and zero supplies $B$. Proving an estimate like
this for the original real trajectories remains open. The finite
segment computations do not give a uniform tail bound.
