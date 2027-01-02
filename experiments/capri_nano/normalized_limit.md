# Which fixed points can GD approach?

Scale every weight of the [missed deadline](README.md#which-seed-missed-the-deadline)
by the same large number. The resulting [limiting directions](compact_descent.md#can-a-bad-fixed-point-have-small-training-loss)
are fixed under the continuous extension of GD. But could **one ordinary
trajectory from finite weights** actually converge to those directions?

No. In a converging trajectory the gradient tangent to the sphere must
vanish. At those specific directions the interval check gives a strictly
nonzero tangential derivative. There is a second restriction on the sign
of the radial derivative. Together they imply the first-order conditions
for minimizing the training loss on the product of closed balls.

This radial sign result assumes convergence of the effective weights.
A [second proof for all accumulation points](angular_stationarity.md)
removes that assumption for the tangential conclusion under sufficient
descent, including all sufficiently small constant steps. Both
arguments use real arithmetic.

## What does one group tell us?

Use the [effective coordinates](compact_descent.md#where-is-the-compact-space).
One raw group is $w=r u$ where $r^2=\|w\|^2+a$, with $a=32\epsilon$ for a
table row and $a=\epsilon$ for a projection column. Thus $r>0$ and
$r^2(1-\|u\|^2)=a$. Write $h$ for the derivative of the effective loss
with respect to this $u$, including every use of the group. Set

$$
\lambda=\langle u,h\rangle,\quad p=h-\lambda u,\quad
r^2 u-rr' u'=p. \tag{1}
$$

Here a prime denotes the next epoch. The last equation is the original
unit GD step $r'u'=ru-p/r$ multiplied by $r$. The raw gradient is
$g=p/r$. For a group with $r\to\infty$, the raw gradient goes to zero
even if $p$ does not. We will need the stronger conclusion $p\to0$.

Square both sides of $rr'u'=r^2u-p$. On the left,
$r^2(r')^2\|u'\|^2=r^2((r')^2-a)$. On the right, the leading term is
$r^4\|u\|^2=r^2(r^2-a)$ and the mixed term is
$-2r^2\langle u,p\rangle=-2r^2(1-\|u\|^2)\lambda=-2a\lambda$.
Cancel the common term $-ar^2$ to get

$$
r^2((r')^2-r^2)=A,\qquad A=\|p\|^2-2a\lambda. \tag{2}
$$

## Could the radius grow fast enough to hide a nonzero force?

Suppose the effective parameters of the entire network converge. For
this group let $u_t\to q$ and $h_t\to h_*$. The second limit follows
by continuity on the product of closed unit balls. Consequently $p_t$,
$\lambda_t$ and $A_t$ converge to $p_*,\lambda_*,A_*$.

We will use one observation several times. For a vector or scalar
sequence $z_t$, the average of the first $n$ increments telescopes to
$(z_n-z_0)/n$. If the increments converge, their average has the same
limit. Since $z_0/n\to0$,

$$
z_{t+1}-z_t\to b\quad\Longrightarrow\quad z_n/n\to b. \tag{3}
$$

Write $R=r^2$. In the interior $\|q\|<1$, the quantity
$R=a/(1-\|u\|^2)$ converges to a finite number, so $R'-R\to0$.
At the boundary $\|q\|=1$, equation (2) gives
$R'-R=A(1-\|u\|^2)/a\to0$ as well. In both cases $R_n/n\to0$ by (3).
Using (2) again,

$$
(R')^2-R^2=2R(R'-R)+(R'-R)^2=2A+(R'-R)^2\to2A_*.
$$

It follows from (3) and nonnegativity that

$$
\frac{r_n^4}{n}\to 2A_*,\qquad A_*\ge0. \tag{4}
$$

Now multiply the **raw weight** by the radius. The resulting vector is
$z=R u$. Its increment has a particularly useful form by (1),

$$
z'-z=r'(r'-r)u'-p. \tag{5}
$$

Since $r'|r'-r|\le(r'+r)|r'-r|=|R'-R|$, the first term goes to zero.
Thus $z'-z\to-p_*$, and (3) gives $z_n/n\to-p_*$. Yet
$z_n/n=(R_n/n)u_n\to0$. The two limits agree only if **$p_*=0$**.

## What conditions does that impose?

The definition of $p$ gives $h_*=\lambda_*q$. Taking the inner product
with $q$ yields $\lambda_*=\lambda_*\|q\|^2$. Equation (4) now reads
$A_*=-2a\lambda_*\ge0$, hence $\lambda_*\le0$. Together,

$$
\|q\|\le1,\qquad h_*=\lambda_* q,\qquad \lambda_*\le0,\qquad
(1-\|q\|^2)\lambda_*=0,\qquad
\frac{r_n^4}{n}\longrightarrow-4a\lambda_* . \tag{6}
$$

In the interior this forces $h_*=0$. On the boundary the gradient must
be a nonpositive multiple of the outward normal. For any feasible $v$,
$\langle q,v-q\rangle\le\|q\|\|v\|-1\le0$ there, so
$\langle h_*,v-q\rangle\ge0$. This is precisely first-order stationarity
on the closed ball. In raw coordinates $\|g_t\|\le\|p_t\|/\sqrt a\to0$.
There are finitely many groups, so the full gradient vanishes.

If $\lambda_*<0$, equation (6) gives $r_n/n^{1/4}\to(-4a\lambda_*)^{1/4}$.
If $\lambda_*=0$, it only gives $r_n=o(n^{1/4})$. This allows slower
divergence. No assumption on monotonicity of the loss entered the proof.

The [Cesàro and drift lemmas](../../src/Transformer/Rotate90/CapriNanoVersionTwo/RadiusDrift.lean)
and [group theorem](../../src/Transformer/Rotate90/CapriNanoVersionTwo/NormalizedLimit.lean)
formalize (2)–(6). The group theorem takes (1), the normalization
identities and the two limits as hypotheses. The use of the chain rule
to obtain (1) and the numerical test at the bad boundary point are
separate from the Lean proof.
