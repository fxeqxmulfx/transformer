# How much curvature can two endpoints force?

A unit GD step may start and finish with similar gradients. The loss
also records information about the gradients **between** those points.
Take a path with parameter $p(t)=x-td$, $0\le t\le1$, and write
$h(t)=\nabla F(p(t))$ and $f(t)=F(p(t))$. Thus
$f'(t)=-\langle d,h(t)\rangle$. We use this for $d=h(0)$ in GD.
The formulas hold for any nonzero displacement, including a fraction
of a step.

With $q=h(0)-h(1)$, set

$$
\begin{aligned}
S&=\|d\|^2, & A&=\langle d,q\rangle/S, & B&=\|q\|^2/S,\\
D&=\big(2(f(1)-f(0))+\langle d,h(0)+h(1)\rangle\big)/S .
\end{aligned}
$$

Here $D$ measures the difference between the average slope and
the two endpoint slopes. It vanishes for a quadratic. For a unit
step, the [weighted curvature](segment_curvature.md) satisfies
$W/S=A+D$. Let $L$ be the least gradient Lipschitz constant
restricted to this segment. The endpoint secant gives $L\ge\sqrt B$.

## What if the gradient turns and comes back?

Consider the scalar component
$r(t)=\langle d,h(0)-h(t)\rangle/S$. Its Lipschitz constant is at
most $L$ by Cauchy–Schwarz. We have $r(0)=0$, $r(1)=A$ and
$2\int_0^1 r(t)\,dt=A+D$ by the fundamental theorem of calculus.
Consequently

$$
r(t)\le \min\{Lt,A+L(1-t)\}.
$$

If $L=0$ then $A=D=0$. Otherwise the two lines meet at
$s=(1+A/L)/2\in[0,1]$ since $|A|\le L$. Integrating up to and
after $s$ gives

$$
 A+D\le Ls^2+2A(1-s)+L(1-s)^2
      = A+(L^2-A^2)/(2L).
$$

Use the same calculation on $-r$ to replace $D$ by $-D$. Thus
$L^2-2L|D|-A^2\ge0$, which gives the first bound

$$
 L\ge |D|+\sqrt{D^2+A^2}. \tag{1}
$$

For instance, $r(t)=\min(t,1-t)$ has $A=0$, $D=1/2$, and
attains equality at $L=1$. The two endpoint gradients in this
one-dimensional example agree exactly.

## Can the perpendicular component help?

Write $v(t)=-h'(t)$. The network is smooth, and
$\|v(t)\|^2\le L^2 S$. Its integral is $q$. Integration by parts
against $1-2t$ gives
$\int_0^1(1-2t)\langle d,v(t)\rangle\,dt=DS$.
For any scalar $c$, set $P(t)=q+c(1-2t)d$. Integrate the inequality
$2\langle P,v\rangle\le\|P\|^2+\|v\|^2$, which follows by expanding
$\|P-v\|^2\ge0$. The mean of $1-2t$ is zero, and its mean square
is $1/3$, so

$$
2\|q\|^2+2cDS\le\|q\|^2+c^2 S/3+L^2 S .
$$

Take $c=3D$ and divide by $S$ to obtain

$$
 L\ge \sqrt{B+3D^2}. \tag{2}
$$

Bounds (1) and (2) are both necessary. Neither dominates in every
case. For the tent example (1) is larger. If $D=A=0$ but $q$ is
nonzero and perpendicular to $d$, only (2) detects the change.

The [Lean proof](../../src/Transformer/Rotate90/CapriNanoVersionTwo/EndpointMoment.lean)
checks (2) using first derivatives. For $w(t)=1-2t$ the auxiliary
function is

$$
V(t)=-2\langle P(t),h(t)\rangle +4c f(t)
  +\tfrac12 c\langle q,d\rangle w(t)^2+\tfrac16 c^2 S w(t)^3.
$$

Since $P'=-2cd$, the derivative of the first term contributes
$4c\langle d,h\rangle$, which cancels $4cf'$. The other terms give

$$
V'=2\langle P,v\rangle-2c\langle q,d\rangle w-c^2 S w^2
  \le \|q\|^2+\|v\|^2 .
$$

Use any common upper bound $U$ on $\|v\|^2$ and compare $V(1)-V(0)$
with $\|q\|^2+U$ by the mean value theorem. The difference is
$2\|q\|^2+2cDS-c^2 S/3$ by substitution. This gives the previous
inequality with $U=L^2 S$. The example in Lean takes $d=1$,
$h(t)=1-t^2$ and $f(t)=t^3/3-t$. Thus $D=-1/3$ and $c=-1$.

## What would a bound on the full parameter space require?

Suppose the gradient is $K$-Lipschitz everywhere. Integrating
along the line from any point $w$ to $z$ gives

$$
|F(z)-F(w)-\langle \nabla F(w),z-w\rangle|
\le K\|z-w\|^2/2.
$$

Apply this with $w=x$ and $w=x-d$. Put $z=x-d/2+u$. By subtracting
the tangent planes, we get
$|DS/2-\langle q,u\rangle|\le K(S/4+\|u\|^2)$.
If $K=0$, the gradient is constant so $B=D=0$. Otherwise take
$u=-q/(2K)$ when $D\ge0$ and $u=q/(2K)$ when $D<0$.
This gives $K^2-2K|D|-B\ge0$ and hence

$$
 K\ge |D|+\sqrt{D^2+B}. \tag{3}
$$

The last comparison can require points outside the step. It does
not supply a lower bound for the constant restricted to the step.
The [endpoint calculation](src/smoothness/enclosure/endpoint_bounds.rs)
reports enclosures for the **right sides** of these three inequalities.
An upper endpoint in this report bounds the corresponding expression
only. Upper bounds on the segment constant itself require a separate
argument, such as the [continuous check](segment_curvature.md).

## Where inside a step should we look?

Suppose the gradient changes rapidly and then returns close to its
initial value. The endpoints of the whole step can miss the rapid
change. Every shorter chord has a Lipschitz constant at most that of
the whole segment, so a **lower** bound on any one suffices.

For a step with initial gradient $g$, take adjacent grid points
$i/n$ and $(i+1)/n$ in the original parameterization. Restart the
formulas at $x-ig/n$ with $d=g/n$. The gradient at this left
endpoint is generally different from $g$. In particular the term
in the numerator of $A+D$ is

$$
2\big(F(x-(i+1)g/n)-F(x-ig/n)+\langle g/n,\nabla F(x-ig/n)\rangle\big).
$$

The [search](src/smoothness/enclosure/endpoint_bounds/chords.rs)
compares the certified lower endpoints of (1) and (2) on each
initial part. It bisects the part with the largest value, evaluates
one new midpoint, compares the two children and repeats. The
strongest certificate can occur before the last refinement because
interval error matters more as the displacement shrinks. We keep
every row. Each row uses the original step's weights and gradient.
Only the endpoint at $t=1$ advances the real trajectory. The
search can miss the steepest part, so no upper bound follows from
this procedure.
