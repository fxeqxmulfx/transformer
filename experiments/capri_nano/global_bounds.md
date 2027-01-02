# How large is the global Lipschitz constant of CAPRI Nano v2?

A change of size $10^{-15}$ in the first raw projection can make the
two opposite changes in mean loss add up to more than $0.002$. Why
does that matter for a step of gradient descent?

## 1. What can three loss values tell us?

Fix the [tied addition model](global_smoothness.md#4-does-the-actual-tied-addition-objective-qualify)
with 32 channels, four blocks, $\epsilon=10^{-5}$ in both kinds of
normalization and a training list of 4,704 pairs. Write $F$ for its
mean cross-entropy in real arithmetic. Let $G,L$ be the **least**
constants satisfying, for all raw weights $x,y\in\mathbb R^{7200}$,

$$
|F(x)-F(y)|\le G\|x-y\|_2,\qquad
\|\nabla F(x)-\nabla F(y)\|_2\le L\|x-y\|_2. \tag{1}
$$

These are the suprema of the corresponding ratios for $x\ne y$.
[Lean proves](../../src/Transformer/Rotate90/CapriNanoVersionTwo/GlobalLipschitz.lean)
that finite bounds exist uniformly over training lists. Here are
quantitative bounds for **each** list.

| Training pairs | Loss constant $G$ | Gradient constant $L$ |
| --- | --- | --- |
| Distinct, including every seeded split | $3.3\cdot10^{13}<G<1.84\cdot10^{14}$ | $2\cdot10^{27}<L<10^{28}$ |
| Repetitions allowed | $3.3\cdot10^{13}<G<2.53\cdot10^{14}$ | $2\cdot10^{27}<L<1.9\cdot10^{28}$ |

To see where the lower bounds come from, add the loss changes at $w+v$
and $w-v$. The first inequality in (1) bounds each by $G\|v\|$.
The [quadratic upper model](fixed_rate.md#1-how-much-can-one-step-cost)
bounds them by $\pm\langle\nabla F(w),v\rangle+L\|v\|^2/2$.
The linear terms cancel. Thus for $t=\|v\|$,

$$
D=F(w+v)+F(w-v)-2F(w)\le 2Gt,\qquad D\le Lt^2. \tag{2}
$$

Lean checks (2) for any valid constants in
`additionSymmetricDifferenceBounds`. The numerical bounds in the table
use the arguments below and [Rust arithmetic checks](src/smoothness/enclosure/global_smoothness.rs).
Their verification is separate from the Lean proof.

## 2. Where can such a sharp change occur?

Take three sign vectors of length 32 by repeating the patterns in the
table. Each has squared length 32. Within every eight entries the
products of two different vectors have four signs of each kind, so
they are orthogonal.

| Vector | Repeating pattern |
| --- | --- |
| $R$ | $+,+,-,-$ |
| $S=JR$ | $-,+,+,-$ |
| $V$ | $+,+,+,+,-,-,-,-$ |

Here $J$ is the input quarter turn. Count each token in the two
operand slots of the whole list. Give the three least frequent tokens
the raw row $-0.82R+1.1522S$ and give the other 94 the raw row $R+S$.
Call these 94 tokens common. The average count of the three least
frequent tokens is at most the overall average $2\cdot4704/97$.
Each pair containing any of them uses at least one occurrence.
Thus at least $1-6/97=91/97$ of the pairs have two common operands.
This works even if a pair occurs many times.

Use the following **raw** projection matrices in order, acting on
column vectors. Only the first depends on the displacement $t$.

$$
W_0(t)=tVS^\top/32,\qquad W_1=RV^\top,\qquad W_2=W_3=RR^\top. \tag{3}
$$

All $32^2$ entries in $W_0'(t)$ have magnitude $1/32$, hence the
whole raw direction has unit norm. Every input is in the span of
$R,S$ since $JS=-R$. At zero displacement the first projection is
zero, and the second kills that span. For two common operands the
input is $\sqrt2 S/\sqrt{2+\epsilon}$, because
$(R+S)+J(R+S)=2S$. The last two matrices also kill this input.
Every branch on these pairs is therefore evaluated at zero.

What happens to a small displacement? Write $r=R/\sqrt{32}$,
$s=S/\sqrt{32}$, $u=V/\sqrt{32}$. The first normalized matrix has
derivative $us^\top/\sqrt\epsilon$ at zero. The derivative of a
half-weighted branch at zero preactivation is
$I/(4\sqrt\epsilon)$, from $\phi'(0)=1/2$ and the normalization
divisor $\sqrt\epsilon$. The first change points along $u$.
The second block writes along $r$, and the last two amplify that
component. Each of the last three raw matrices has columns of length
$\sqrt{32}$, so its effective singular value is $32/\sqrt{32+\epsilon}$.
For a common pair the final speed along $r$ is therefore

$$
\frac{\|h_0\|}{4\epsilon}\,a(1+a)^2,\qquad
a=\frac{32}{4\sqrt{32+\epsilon}\sqrt\epsilon}\approx447.21.
$$

The two types of classifier row have components of opposite signs
along $r$. Why choose $1.1522$? At the center, $h_4=h_0$ points along
$s$. The common and rare rows project onto $s$ with lengths
$x=\sqrt{32/(2+\epsilon)}$ and
$y=1.1522\sqrt{32/(0.82^2+1.1522^2+\epsilon)}$. The ratio of total
rare to common softmax mass is
$3\exp((y-x)\|h_0\|)/94\approx0.99942$. Nearly equal mass makes
the two opposite score changes count together in the variance in §5.
The interval test uses the rational weights directly.

### Checking both sides of the displacement

There are two possible left rows, two right rows and two target rows.
Permuting token names preserves the partition sum since the class
counts stay 94 and 3. Hence eight cases suffice, even allowing either
target type independently of the operands. For each case the test
evaluates the [interval forward pass](src/smoothness/enclosure/network.rs)
at $-t,0,t$ in units of $2^{-96}$. With $m$ the largest upper endpoint
of any score, it evaluates the loss as
$m+\log\sum_c\exp(-(m-z_c))-z_y$. Subtracting $m$ keeps all the
exponential arguments nonpositive.

The test takes the lower endpoint of the difference in (2) on each
case. Write $C$ for the minimum over the two common-operand cases
and $B$ for the minimum over the other six. Since the common fraction
is at least $91/97$, the mean is at least
$(91C+6\min(B,C))/97$. The columns below are rounded down separately.

| $t$ | $C$ at least | $B$ at least | Mean $D$ greater than |
| --- | ---: | ---: | ---: |
| $10^{-15}$ | $0.00213814$ | $-10^{-16}$ | $0.0020058$ |
| $10^{-13}$ | $7.05663$ | $-10^{-12}$ | $6.6201$ |

Equation (2) gives $L>0.002/10^{-30}=2\cdot10^{27}$ from the first
row and $G>6.6/(2\cdot10^{-13})=3.3\cdot10^{13}$ from the second.
No limiting finite difference approximation is needed.

A separate binary64 check uses the full reverse pass. It projects the
difference of the gradients at $\pm10^{-15}$ on the unit direction
in (3) and divides by $2\cdot10^{-15}$. The ratios were
$2.02557\cdot10^{27}$ and $2.02784\cdot10^{27}$ on the splits of
seeds 421 and 571. These are constructed weights for each split.
The [recorded GD states](README.md#gradient-lipschitz-constant-on-the-recorded-states)
sample a different part of parameter space.

## 3. What limits the amplification in one branch?

For a denominator using a sum ($m=1$) or a mean ($m=32$), set
$N_m(x)=x/r$, $r^2=\epsilon+\|x\|^2/m$ and $b=x/(\sqrt m\,r)$.
Then $\|b\|\le1$. For a unit direction $u$ let $a=\langle b,u\rangle$.
Differentiating gives $r'=a/\sqrt m$ and
$b'=(u-ab)/(\sqrt m\,r)$. Consequently

$$
DN_m[u]=(u-ab)/r,\qquad
D^2N_m[u,u]=-\frac{2au+(1-3a^2)b}{\sqrt m\,r^2}.
$$

The first numerator has squared norm
$1-2a^2+a^2\|b\|^2\le1$. The second has squared norm at most
$4a^2+4a^2(1-3a^2)+(1-3a^2)^2=4/3-3(a^2-1/3)^2$.
Scaling the direction therefore gives

$$
\|DN_m[v]\|\le\|v\|/r,\qquad
\|D^2N_m[v,v]\|\le\frac{2\|v\|^2}{\sqrt{3m}\,r^2}. \tag{4}
$$

The residual write is $H(z)=N_{32}(\phi(z))/2$. Why keep $r$ in
(4)? The largest normalization gain occurs at zero, where the
activation slope is only $1/2$.

Write $f(x)=6\tanh(x/6)$, $s(x)=1/(1+\exp(-x))$ and $\phi=fs$.
Then $0\le f'\le1$, $|f''|\le1/3$ by differentiating the hyperbolic
tangent. Also $s'=s(1-s)\le1/4$ and $|s''|=|s'(1-2s)|\le1/4$.
The product rule gives
$|\phi''|\le1/3+2/4+6/4=7/3$. For the first derivative,

$$
\phi'=f's+\phi(1-s),\qquad |\phi'|\le1/2+|\phi|.
$$

For $x\le0$ use $s\le1/2$ in the first term. For $x\ge0$,
$s-1/2=\tanh(x/2)/2\le3\tanh(x/6)/2\le\phi/2$ by concavity of
$\tanh$ on the positive half-line and $s\ge1/2$. The second term
is then at most $\phi/2$.

Put $q=\|\phi(z)\|$. The componentwise derivative has operator norm
at most $1/2+q$. The second directional derivative on a unit vector
has norm at most $7/3$ since $\sum_i u_i^4\le(\sum_i u_i^2)^2$.
By Cauchy–Schwarz applied to $(1/(2\sqrt\epsilon),\sqrt{32})$ and
$(\sqrt\epsilon,q/\sqrt{32})$,

$$
\frac{(1/2+q)^2}{\epsilon+q^2/32}\le\frac1{4\epsilon}+32=25032.
$$

Combining the two terms of the second derivative chain rule with
(4) gives, for any $v$,

$$
\begin{aligned}
\|DH[v]\|&\le\tfrac12\sqrt{25032}\,\|v\|\le79.11\|v\|,\\
\|D^2H[v,v]\|&\le\tfrac12\left(
\frac{2\cdot25032}{\sqrt{96}}+317\cdot\frac73\right)\|v\|^2
\le3000\|v\|^2.
\end{aligned} \tag{5}
$$

Here $1/\sqrt\epsilon<317$. The same divisor occurs in the two
derivatives, so estimating the activation and normalization together
keeps the four successive bounds small enough to measure the scale of $L$.

## 4. What does averaging over a split buy us?

Move along an arbitrary line of unit speed in raw weight space. Use
dots for derivatives along it. Call the speed in the table $b$ and
the raw Frobenius speeds of the four projections $c_0,\ldots,c_3$.
Their squared sum is one. For effective rows $e_i$ and an effective
projection $P$ with raw speed $c$, (4) gives

$$
\begin{array}{lll}
\|e_i\|\le\sqrt{32},&
(\sum_i\|\dot e_i\|^2)^{1/2}\le317 b,&
\|\ddot e_i\|\le76000 b^2,\\
\|P\|_F\le\sqrt{32},&
\|\dot P\|_F\le317c,&
\|\ddot P\|_F\le300000c^2 .
\end{array} \tag{6}
$$

Each column has norm at most one. To combine second derivatives
across columns, the square root of the sum of fourth powers of
column speeds is bounded by the sum of their squares.

Let $\mathbb E$ denote the training mean. We propagate a bound on
the root mean square speed and one on the mean acceleration,

$$
(\mathbb E\|\dot h\|^2)^{1/2}\le U d,\qquad
\mathbb E\|\ddot h\|\le A,
$$

where $d^2$ sums the squared raw speeds used up to this state. At
$h_0=(e_i+Je_j)/\sqrt2$, $d=b$. We can use $A=76000$ because
$\|\ddot h_0\|^2\le\|\ddot e_i\|^2+\|\ddot e_j\|^2$ for distinct
operands, with each row's bound in (4) using its own raw speed.
For $i=j$, $(I+J)/\sqrt2$ is orthogonal. The same reasoning gives
$U=317$ for any list. With distinct pairs a token occurs at most
97 times in each slot, hence

$$
\mathbb E\|\dot h_0\|^2
\le\frac{194}{4704}\sum_i\|\dot e_i\|^2
\le(65b)^2.
$$

The first projection needs one more bound. For a matrix $M$ shared
by the rows we want
$(\mathbb E\|Mh_0\|^2)^{1/2}\le T\|M\|_F$.
Any list permits $T=8$ by $\|h_0\|\le\sqrt{2\cdot32}$. For a split
without repetitions, we can use **seven**.

To see why, fix a unit vector $u$ and take $Z=\langle u,h_0\rangle$.
Write $X_i=\langle u,e_i\rangle$, $Y_i=\langle-Ju,e_i\rangle$.
Then $Z=(X_i+Y_j)/\sqrt2$ and $X_i^2+Y_i^2\le32$ because $u,-Ju$
are orthonormal. Over the full table the two operand indices are
independent. With bars denoting token means and
$\mu=(\bar X+\bar Y)/\sqrt2$,

$$
\mathbb E_{\rm all} Z^2
=\tfrac12\overline{X^2+Y^2}+\bar X\bar Y
\le16+\mu^2/2.
$$

Let $p=4704/9409$, $m=\mathbb E Z$ and $Q=\mathbb E Z^2$.
The complementary mean is $(\mu-pm)/(1-p)$. Its square bounds the
complementary second moment from below. Completing the square gives

$$
\begin{aligned}
pQ&\le16+\mu^2/2-(\mu-pm)^2/(1-p)\\
&=16+\frac{p^2m^2}{1+p}
-\frac{1+p}{2(1-p)}\left(\mu-\frac{2pm}{1+p}\right)^2
\le16+\frac{p^2Q}{1+p}.
\end{aligned}
$$

Thus $Q\le16(1+p)/p<49$. Scale $u$ to each row of $M$ and
sum the squares to obtain $T=7$. For later layers $T=20$ suffices
in both cases, since each write has norm at most $\sqrt{32}/2$ and
$8+4\sqrt{32}/2<20$.

## 5. How do four blocks and the tied classifier combine?

For $z=Ph$ we have
$\dot z=P\dot h+\dot P h$ and
$\ddot z=P\ddot h+2\dot P\dot h+\ddot P h$.
By (6), the root mean square of $\dot z$ is at most
$5.66Ud+317Tc$. Since $d^2+c^2\le1$, Cauchy–Schwarz bounds it by

$$
Z=\sqrt{(5.66U)^2+(317T)^2}.
$$

For $h_{\rm next}=h+H(z)$ apply (5) and the triangle inequality in
root mean square. Its speed is at most
$(1+79.11\cdot5.66)Ud+79.11\cdot317Tc
\le449Ud+25100Tc$.
Apply Cauchy–Schwarz again, retaining $\sqrt{d^2+c^2}$ for the next
layer. For the acceleration, use $c,d\le1$, $\|h\|\le20$ and
$\mathbb E\|\dot h\|\le Ud$. This gives
$\mathbb E\|\ddot z\|\le5.66 A+634 U+300000\cdot20$.
The new mean acceleration is at most
$A+79.11\mathbb E\|\ddot z\|+3000Z^2$.
The following recurrence rounds the coefficients up.

$$
\begin{aligned}
U_{\rm next}&=\sqrt{(449U)^2+(25100T)^2},\\
A_{\rm next}&=449 A+51000U+500000000+3000 Z^2.
\end{aligned} \tag{7}
$$

Start with $A=76000$. Round up $5.66U$ before computing $Z$, then
round up each square root. The integer check after each write gives

| Writes | $U$ for distinct pairs | $A$ for distinct pairs | $U$ with repetitions | $A$ with repetitions |
| --- | ---: | ---: | ---: | ---: |
| 0 | 65 | 76000 | 317 | 76000 |
| 1 | 178108 | 15724939000 | 246129 | 29510638000 |
| 2 | 79972068 | 3055939494751000 | 110513062 | 5835496310749000 |
| 3 | 35907458536 | 616026206114157175000 | 49620364841 | 1176385650322574335000 |
| 4 | 16122448882665 | 124191473415071659104586000 | 22279543813610 | 237160496319196365163318000 |

The classifier reuses $e_i$. The product rule on each score
$z_i=\langle e_i,h_4\rangle$ gives the pointwise bounds
$|\dot z_i|\le5.66\|\dot h_4\|+317\cdot20$ and
$|\ddot z_i|\le5.66\|\ddot h_4\|+634\|\dot h_4\|+76000\cdot20$.
These right sides work simultaneously for every class. Hence

$$
\begin{aligned}
(\mathbb E\max_i|\dot z_i|^2)^{1/2}&\le B=5.66U_4+317\cdot20,\\
\mathbb E\max_i|\ddot z_i|&\le C=5.66A_4+634U_4+76000\cdot20.
\end{aligned}
$$

Let $p_i$ be the softmax probabilities on one pair and $y$ its
answer. Differentiating $\ell=\log\sum_i e^{z_i}-z_y$ gives
$\dot\ell=\sum_i p_i\dot z_i-\dot z_y$. Substituting
$\dot p_i=p_i(\dot z_i-\sum_j p_j\dot z_j)$ gives

$$
\ddot\ell=\sum_i p_i\ddot z_i-\ddot z_y+
\sum_i p_i\dot z_i^2-\left(\sum_i p_i\dot z_i\right)^2.
$$

The last two terms form a variance between zero and
$\max_i|\dot z_i|^2$. Thus $|\dot F|\le2B$ and
$|\ddot F|\le2C+B^2$. These bounds hold at every point along every
unit direction. For a real symmetric Hessian the largest absolute
quadratic form on unit vectors is its operator norm, by expansion in
an orthonormal eigenbasis. Integrating the derivatives of $F$ and
$\nabla F$ on straight segments yields (1) with $G\le2B$ and
$L\le2C+B^2$. Rounding $B,C$ up to integers first gives

| Training pairs | $2\lceil B\rceil$ | $2\lceil C\rceil+\lceil B\rceil^2$ |
| --- | ---: | ---: |
| Distinct | 182506121364448 | 9732968562952710122559758916 |
| Repetitions allowed | 252204435982746 | 18586426200705309645909882369 |

The second row also covers a list consisting of one pair repeated
4,704 times. For this list the root mean square of the maximum score
speed is the maximum itself. Thus every individual logit, on every
input pair, is globally Lipschitz in the raw weights with constant at
most $252204435982746/2=126102217991373$.

Run the interval certificate, reverse-pass comparison and integer
recurrence from `experiments/capri_nano/` with

```sh
cargo test --release --locked --offline global_smoothness -- --nocapture --test-threads=1
```

## 6. Which steps does this certify?

For exact full-batch GD, the [descent estimate](fixed_rate.md) gives
$F(w)-F(w-\eta\nabla F(w))\ge\eta(1-\eta L/2)\|\nabla F(w)\|^2$.
For any fixed $0<\eta\le10^{-28}$ on a seeded split, the factor in
parentheses is at least $1/2$. For arbitrary lists use
$0<\eta\le5\cdot10^{-29}$. Summing the decreases and using $F\ge0$
then gives $\sum_t\|\nabla F(w_t)\|^2\le2F(w_0)/\eta$, hence the
gradient tends to zero from every real initialization.

Conversely $L>2\cdot10^{27}$ forces $2/L<10^{-27}$. Even the optimal
global constant cannot certify the tested rates $0.1,0.5,1,2$ via
this descent estimate. The lower bound concerns a specially chosen
first projection. A [particular step](segment_curvature.md) can have
much smaller curvature. Neither estimate implies eventual correctness
on all 9,409 sums.
