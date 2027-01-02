# Can a growing radius hide the wrong limiting direction?

The raw gradient of a normalized group contains a factor $1/r$. It
can be tiny even if a rotation would still noticeably lower the loss.
The [earlier limit argument](normalized_limit.md) rules out this
possibility when the effective weights converge. What happens if
the trajectory keeps moving between different solutions?

For the real, tied, four-block addition network, take **any** training
list and finite initial weights. At every sufficiently small fixed
positive step, the gradient multiplied by the radius of each of its
groups goes to zero, simultaneously. Every accumulation point in the
product of closed balls passes this test. The proof also gives the
loss-gap rate $O(t^{-1/2})$. The limiting loss can be positive.

All three estimates below concern one trajectory. Their constants can
depend on the split, initialization and step. The stepsize interval
in the [descent theorem](fixed_rate.md) works uniformly.

## 1. How quickly can a group hide its gradient?

Use $i=1,\ldots,225$, one group for each table row or projection
column. Use $a_i=32\cdot10^{-5}$ for a table row and $10^{-5}$ for
a column. Write $B$ for the training loss in effective coordinates,
including the table multiplier $\sqrt{32}$, and $F(w)=B(U(w))$.
The full gradient includes both uses of the table. Put

$$
r_i^2=a_i+\|w_i\|^2,\quad u_i=w_i/r_i,\quad
h_i=\nabla_{u_i} B,\quad \lambda_i=\langle u_i,h_i\rangle,\quad
p_i=h_i-\lambda_i u_i,\quad g_i=\nabla_{w_i} F=p_i/r_i. \tag{1}
$$

The last equality follows from $D u_i=(I-u_i u_i^\top)/r_i$.
Concatenate all the $p_i$ into $p$. The function $B$ is analytic on
a neighborhood of the closed product $K=\prod_i\{\|u_i\|\le1\}$.
Indeed every internal square root sees a strictly positive argument,
the sigmoid and bounded activation are real analytic, and the
partition sum inside the logarithm is positive. Thus $p$ and
$\lambda_i$ are bounded on $K$. On its interior $p_i=0$ implies
$h_i=0$. On the sphere $p_i$ is the tangential gradient.

Use $w'=w-\eta g$. From
$\langle w_i,g_i\rangle=\langle u_i,p_i\rangle
=(1-\|u_i\|^2)\lambda_i=a_i\lambda_i/r_i^2$ we get

$$
(r_i')^2-r_i^2
=\frac{\eta^2\|p_i\|^2-2\eta a_i\lambda_i}{r_i^2}
\le C_i/r_i^2,\qquad
(r_i')^4\le r_i^4+2C_i+C_i^2/a_i^2. \tag{2}
$$

Take $C_i\ge0$ bounding the numerator above, square the upper bound
on $(r_i')^2$ and use $r_i^2\ge a_i$. Summing (2) and taking a maximum
over the finite set of groups gives a constant $A>0$ such that

$$
\max_i r_{i,t}^2\le A\sqrt{t+1},\qquad
\|p(U_t)\|^2=\sum_i r_{i,t}^2\|g_{i,t}\|^2
\le A\sqrt{t+1}\,\|g_t\|^2. \tag{3}
$$

Square summability of $g_t$ alone does not control the right side at
every epoch. We will also need the rate at which the remaining loss
can be spent.

## 2. An analytic inequality up to the boundary

Fix **any** level $b\in\mathbb R$. There exist $C,\varepsilon>0$
such that for every $U\in K$,

$$
0<|B(U)-b|<\varepsilon
\quad\Longrightarrow\quad
|B(U)-b|\le C\|p(U)\|. \tag{4}
$$

The exponent one matters here. On a single interval with $B(u)=1-u$
and $b=0$, $|p|=1-u^2$. No power $|B-b|^\alpha$ with $\alpha<1$
can be controlled by a constant times $|p|$ near $u=1$.

We use two facts recalled by K. Kurdyka, *On gradients of functions
definable in o-minimal structures*, Ann. Inst. Fourier 48 (1998),
[doi:10.5802/aif.1638](https://doi.org/10.5802/aif.1638), §1,
Proposition 1 and §2, pp. 775–776. A point in the closure of a
globally subanalytic set can be approached within it by a definable
curve. A nonzero one-variable globally subanalytic germ has a convergent
Puiseux expansion on a sufficiently short positive interval. The first
nonzero term of such an expansion has the form $c\tau^\alpha$ with
rational $\alpha$. In particular for a positive germ $f$ vanishing
at zero, $\tau f'/f\to\alpha>0$. For any bounded germ,
$\tau f'\to0$. These statements follow by substituting a common
fractional power into a convergent power series and differentiating.

Here restricted analytic functions suffice. On a compact box containing
$K$, the loss and its first derivatives restrict analytic functions.
Their graphs, $K$, the norms and the quotient below on its nonzero
domain are globally subanalytic. The presence of exponentials in
the formula for $B$ presents no difficulty on this fixed box.

If (4) fails, take a sequence with $0<|B-b|\to0$ and
$\|p\|/|B-b|\to0$. Compactness supplies a limit $U_*$ along a
subsequence. Apply curve selection to the graph of
$U\mapsto\|p(U)\|/|B(U)-b|$ on $K\cap\{B\ne b\}$ at $(U_*,0)$.
Along the selected curve $U(\tau)$, set $e=B(U(\tau))-b$ and
$s_i=1-\|u_i\|^2$. After shortening the interval, $e$ has constant
nonzero sign, and each $s_i$ is either identically zero or positive.
The latter statement follows from the finite union of points and
intervals property on the line.

The chain rule and (1) give

$$
e'=\sum_i\left(\langle p_i,u_i'\rangle-
                         \tfrac12\lambda_i s_i'\right).
$$

If $s_i=0$ identically, its derivative vanishes. Otherwise
$\lambda_i s_i=\langle p_i,u_i\rangle$ and
$\tau |s_i'|/s_i$ stays bounded by the one-variable expansion.
Also $\tau\|u_i'\|$ stays bounded, coordinate by coordinate.
Cauchy–Schwarz and $\|u_i\|\le1$ now give a finite constant $D$
along the curve with

$$
\tau |e'|\le
\sum_i\|p_i\|\left(\tau\|u_i'\|+
       \tfrac12\tau|s_i'|/s_i\right)\le D\|p\|, \tag{5}
$$

where the quotient term is omitted for identically zero $s_i$.
Dividing by $|e|$ makes the right side tend to zero. The left
side tends to the strictly positive leading exponent of $|e|$.
This contradiction proves (4). The curve is an auxiliary test of an
inequality on the entire compact set. The training trajectory never
needs to be a definable curve.

There are consequently only finitely many values of $B$ on $\{p=0\}$.
Otherwise a convergent subsequence of distinct such values would
violate (4) at its limit, since $B$ is bounded on $K$.

## 3. How much loss remains at time $t$?

Let $\eta>0$ be fixed. First suppose the ordinary sufficient decrease
holds at all sufficiently late steps with one $d>0$,

$$
F_t-F_{t+1}\ge d\|g_t\|^2. \tag{6}
$$

The [fixed-rate theorem](fixed_rate.md) proves (6) with $d=\eta/2$
at every step for $0<\eta\le 1/(L+1)$, where $L$ is the global
gradient Lipschitz bound. Because $F_t\ge0$ the decreasing tail
has a limit $b$. Write $E_t=F_t-b$. If any late $E_t=0$, all
subsequent gradients vanish by (6), and (1) gives $p=0$ at those
times. Otherwise $E_t>0$ there. Use (4) at this level $b$. For
all $t$ beyond some $N$, equations (3), (4) and (6) give

$$
E_t-E_{t+1}
\ge \frac{d}{A\sqrt{t+1}}\|p(U_t)\|^2
\ge \frac{d}{AC^2\sqrt{t+1}} E_t^2. \tag{7}
$$

Divide by $E_tE_{t+1}\le E_t^2$. The left side becomes the increment
of $1/E_t$. Through time $n-1$ every factor $1/\sqrt{t+1}$ is at
least $1/\sqrt n$, so

$$
\frac1{E_n}\ge \frac1{E_N}+
 \frac{d}{AC^2}\frac{n-N}{\sqrt n}.
$$

For $n\ge\max(1,2N)$ this gives $E_n\le 2AC^2/(d\sqrt n)$.
Summing (6) from $n$ onwards now yields

$$
E_n=O(n^{-1/2}),\qquad
\sum_{t\ge n}\|g_t\|^2\le E_n/d=O(n^{-1/2}),\qquad
\sum_{t=n}^{2n}\|p(U_t)\|^2=O(1). \tag{8}
$$

The last bound multiplies the middle one by $A\sqrt{2n+1}$ using (3).
It controls the sum over a growing interval without averaging.

## 4. Could isolated large angular gradients survive?

Write $p_t=p(U_t)$. The derivative of each $w_i\mapsto u_i$ has
operator norm at most $1/\sqrt{a_i}$ by (1). The map $p$ on the
compact convex product has a bounded derivative. Hence for a finite
$J$, $\|p_{t+1}-p_t\|\le J\|g_t\|$ by the GD update, with $\eta$
included in $J$. For $0\le j<k\le n$, Cauchy–Schwarz gives

$$
\|p_{n+j}-p_n\|^2
\le J^2 j\sum_{t=n}^{n+j-1}\|g_t\|^2
\le J^2 k E_n/d.
$$

Apply $\|p_n\|^2\le2\|p_{n+j}\|^2+2\|p_{n+j}-p_n\|^2$ and average
over $j=0,\ldots,k-1$. By (8),

$$
\|p_n\|^2\le \frac2k\sum_{t=n}^{2n}\|p_t\|^2+
               2J^2 k E_n/d
          =O(1/k+k/\sqrt n). \tag{9}
$$

Taking $k=\lfloor n^{1/4}\rfloor$ proves
$\|p_n\|=O(n^{-1/8})$. Each factor $r_{i,n}g_{i,n}$ therefore
vanishes. A path may accumulate at many points, but continuity now
forces **every one** of them into the compact set

$$
\mathcal A_b=\{U\in K:B(U)=b,\quad
           h_i(U)=\langle u_i,h_i(U)\rangle u_i\ \text{for every }i\}.
\tag{10}
$$

If the distance of $U_t$ to this set stayed above some positive
number along a subsequence, compactness would give an accumulation
point outside it. Thus the distance tends to zero.

These are tangential conditions. They require no sign for $\lambda_i$
at a boundary accumulation point. The [radial sign proof](normalized_limit.md)
requires convergence of the effective directions. The estimates above
leave this distinction intact.

## 5. What changes if descent takes several steps?

Replace (6) by an increasing unbounded sequence of integer boundaries
$t_j$, with $1\le t_{j+1}-t_j\le H$ for one finite $H$, and

$$
F_{t_j}-F_{t_{j+1}}\ge
    d\sum_{t=t_j}^{t_{j+1}-1}\|g_t\|^2. \tag{11}
$$

These hypotheses are needed only on the tail. Loss can rise inside
a block. The boundary values decrease to some $b$ and their excesses
satisfy (7) at $t_j$, with $E_{t_{j+1}}$ on the left. Indeed the sum
in (11) includes its first gradient. For $j$ after a fixed index $J$,
the reciprocal excess thus grows by at least
$d(j-J)/(AC^2\sqrt{t_j+1})$ in total. Because $t_j\le t_0+Hj$,
this gives $E_{t_j}=O(1/\sqrt{t_j+1})$. Zero excess at a boundary
again forces all future gradients to vanish.

For arbitrary $n$ choose $t_j\le n<t_{j+1}$. Summing (11) bounds
the entire squared-gradient tail from $n$ by $E_{t_j}/d$.
The time difference $n-t_j<H$ is bounded, so the last two estimates
of (8) still hold. For the loss, integrate the Lipschitz-gradient
bound along one step to get
$|F_{t+1}-F_t|\le(\eta+L\eta^2/2)\|g_t\|^2$. Summing from $t_j$
to $n$ bounds $|F_n-b|$ by
$[1+(\eta+L\eta^2/2)/d]E_{t_j}$. In (9) use the squared-gradient
tail directly. This recovers (9) and (10) with the same exponents.
The observed finite [descent blocks](README.md#how-long-do-the-blocks-need-to-be-at-rate-one)
at step one have yet to be extended to such an infinite sequence.

## 6. What is left for correct answers?

Let $m(U)$ be the smallest correct-versus-rival margin. It is
continuous as a finite minimum. If all points of $\mathcal A_b$
satisfy $m>0$, compactness gives a positive uniform minimum on that
set. Equation (10) and compactness then imply a sustained positive
margin on the original trajectory. A weaker test suffices. The
accumulation set is connected. Otherwise it splits into two disjoint
nonempty compact sets at positive distance. The trajectory eventually
stays in their disjoint neighborhoods of radius one third of that
distance, since all accumulation points lie in the union. Its steps
in $U$ tend to zero by (8) and the Lipschitz bound on the normalization,
so it cannot visit both neighborhoods infinitely often. This
contradicts their containing accumulation points.

Thus it is enough to control the connected component of $\mathcal A_b$
containing the accumulation set. For example, the [scaled incorrect
boundary table](compact_descent.md#can-a-bad-fixed-point-have-small-training-loss)
has a nonzero angular derivative. It cannot even be a subsequential
limit under (6) or (11). The stationary family with all logits tied
satisfies (10) at level $\log 97$, so a characterization using (10)
alone cannot certify arbitrary initializations. Determining which
components are reached from the original discrete seeds and proving
strict correctness on them remain open.
