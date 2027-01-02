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
