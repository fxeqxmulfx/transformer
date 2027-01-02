# Can one Fourier pair solve addition inside the actual residual network?

For every nonzero frequency modulo 97 there are finite weights of
**the tied width-32 four-block Nano v2** with correct logit margin above
0.029 on all 9,409 ordered pairs. The construction uses the original
normalizations, activation, quarter turn and residual factor $1/2$.

This is an expressivity result. The [numerical test](src/additive_spectrum/construction.rs)
only evaluates a specified point in parameter space. No optimizer runs
from this point. The seeded experiments still use their original weights.

## Which two numbers would be enough?

Fix $1\le k\le96$ and put
$e(t)=(\cos(2\pi kt/97),\sin(2\pi kt/97))$. For inputs $a,b$ let
$x=e(a)$, $y=e(b)$ and $s=e(a+b)$. The addition formulas say

$$
s=(x_0y_0-x_1y_1,\;x_0y_1+x_1y_0).
$$

Let $\epsilon=10^{-5}$ and $r=\sqrt{1-\epsilon}$. In the embedding row
of token $t$ put $4r e(t)_i$ and $-4r e(t)_i$ in channels $4i$ and
$4i+2$ for $i=0,1$. All other entries are zero. Its squared norm is
$32r^2$, so its RMS denominator is exactly one. The same row is used
for output. Write
$P_i h=(h_{4i}-h_{4i+2})/\sqrt2$ and $H=Ph_4/4$ for the rescaled
projection of the final state. The score of class $c$ is

$$
z(c)=4\sqrt{32}\,r\langle e(c),H\rangle .
$$

At the input $h_0=(E_a+R E_b)/\sqrt2$ the quarter turn $R$ puts the
right token in odd channels. The left token stays in even channels.
Thus $Ph_0/4=r x$. Our task is to add approximately $s-x$.

## How do we get the products?

For $\phi(z)=6\tanh(z/6)\sigma(z)$ with $\sigma(z)=1/(1+e^{-z})$,
put $A(z)=6\tanh(z/6)$ and
$L(z)=A(z)\tanh(z/2)$. Pairing the two signs gives

$$
\begin{aligned}
\phi(z)-\phi(-z)&=A(z),\\
\phi(z)+\phi(-z)&=L(z),\\
\phi(z)^2+\phi(-z)^2&=\tfrac12 A(z)^2(1+\tanh^2(z/2)).
\end{aligned}
$$

These follow from $2\sigma(z)=1+\tanh(z/2)$. For real $w$,
$|\tanh w|\le |w|$ by its derivative. For $w\ge0$ we also have
$w-\tanh w=\int_0^w\tanh^2(t)\,dt\le w^3/3$. Oddness handles negative
arguments. In particular, for $|z|\le0.08$,

$$
\begin{aligned}
|A(z)-z|&\le |z|^3/108,\\
0\le z^2/2-L(z)&\le (5/108) z^4,\\
(1-z^2/54)z^2/2&\le \phi(z)^2+\phi(-z)^2
                    \le (1+z^2/4)z^2/2 .
\end{aligned}
$$

For the second bound the two relative errors are at most $z^2/108$
and $z^2/12$, whose sum is $5z^2/54$. For the third, square the bound
$|A(z)|\ge |z|(1-z^2/108)$ and use $|\tanh(z/2)|\le |z|/2$.

Use $\lambda=1/25$. The first matrix produces these preactivations.
Channels are numbered from zero. Unspecified entries throughout are zero.

| Channels | Preactivations |
| --- | --- |
| Four starting at $8+4(2i+j)$ for $i,j\in\{0,1\}$ | $\lambda(x_i+y_j),-\lambda(x_i+y_j),\lambda(x_i-y_j),-\lambda(x_i-y_j)$ |
| Two starting at $24+2i$ | $\lambda x_i,-\lambda x_i$ |

Both operands are linear functions of the input. Recover $x_i$ by
dividing $h_{0,4i}-h_{0,4i+2}$ by $4\sqrt2\,r$. Use channels $4i+1$
and $4i+3$ for $y_i$. The preactivation sum of squares is $18\lambda^2$.
The product channels contribute $4\lambda^2\sum_{i,j}(x_i^2+y_j^2)
=16\lambda^2$ and the copy contributes $2\lambda^2$.

Let $D_1$ be the actual RMS denominator after activation, and put
$D_*^2=\epsilon+9\lambda^2/64$. This is the squared denominator for
the linearized activation $z/2$. The paired square bounds above give

$$
0.99988 D_*^2\le D_1^2\le1.0016D_*^2,\qquad
|D_*/D_1-1|<0.001 .
$$

The state in each of these 20 channels is now $\phi(z)/(2D_1)$.
Write $h$ for these channels of the state. For a product group starting at
$\ell=8+4(2i+j)$, take the linear combination

$$
\begin{aligned}
B_{ij}&=\frac{D_*}{\lambda^2}(h_\ell+h_{\ell+1}-h_{\ell+2}-h_{\ell+3})\\
&=\frac{D_*}{D_1}
\frac{L(\lambda(x_i+y_j))-L(\lambda(x_i-y_j))}{2\lambda^2}.
\end{aligned}
$$

Replacing $L(z)$ by $z^2/2$ inside the fraction gives $x_i y_j$.
The error in that fraction is bounded by
$5\lambda^2((x_i+y_j)^4+(x_i-y_j)^4)/216$.
The sum of fourth powers is $2(x_i^4+6x_i^2y_j^2+y_j^4)\le16$.
Thus the error per product before the common factor is below 0.000593.

## Why do the last three blocks write the same thing?

Define two linear functions of those 20 channels,

$$
u_i=\frac{2D_*}{\lambda}(h_{24+2i}-h_{25+2i}),\qquad
v=(B_{00}-B_{11},B_{01}+B_{10}).
$$

Before the common factor $D_*/D_1$, the copy of $x$ differs by at most
$\lambda^2/108<0.000015$ in norm, since $|x_i|^3\le |x_i|$.
The product vector differs from $s$ by at most
$2\sqrt2\cdot0.000593<0.0017$. Including the common factor yields

$$
\|u-x\|<0.0011,\qquad \|v-s\|<0.0028 .
$$

Use $\mu=\sqrt{128\epsilon}$. In each remaining block use
$\pm\mu(v_i-u_i)$ on channels $4i,4i+2$ and
$\pm\mu(v_i+u_i)$ on channels $28+2i,29+2i$, positive sign first.
These writes leave channels 8 through 27 unchanged. The three blocks
therefore have exactly the same preactivations and RMS denominator $D_2$.
The last four channels are invisible to the readout. They make the
squared preactivation norm independent of the cross term between $u$
and $v$, since the two signs of the cross term cancel.

The squared norm is $4\mu^2(\|u\|^2+\|v\|^2)$. The ideal denominator
has $D_{**}^2=\epsilon+\mu^2/16=9\mu^2/128$. Each preactivation
has magnitude below $0.072$, since $\|u\|+\|v\|<2.004$.
The norm bounds give
$0.996<(\|u\|^2+\|v\|^2)/2<1.004$. Multiply these endpoints by
$1-0.072^2/54$ and $1+0.072^2/4$, respectively, and apply the paired
square estimate. Adding the common positive epsilon only brings the
ratio closer to one. We get
$|D_2^2/D_{**}^2-1|<0.0054$ and $|D_{**}/D_2-1|<0.003$.

The projection takes the difference of each pair. Since
$3\mu/(8\sqrt2)=D_{**}$, the three writes give exactly

$$
H=r x+\frac{D_{**}}{D_2}\frac{A(\mu(v-u))}{\mu},
$$

with $A$ applied coordinatewise. The last vector differs from $v-u$
by at most $0.072^2\cdot 2.004/108<0.0001$ and has norm below 2.004.
Since $1-r\le\epsilon$, the final error is bounded by

$$
\|H-s\|<0.00001+0.0011+0.0028+0.0001+0.003\cdot2.004<0.011.
$$

## Do the normalized matrices allow these coefficients?

For any desired effective column $w$ with $\|w\|<1$, the raw column
$\sqrt{\epsilon/(1-\|w\|^2)}\,w$ gives exactly $w$ after normalization.
In the first matrix each column has at most ten nonzero entries, each
of magnitude $\lambda/(4\sqrt2\,r)$, so its squared norm is below 0.001.
In the later matrices each used column has four signed entries.
For a product channel their squared sum is $4\mu^2D_*^2/\lambda^4=0.47$.
For a copy channel it is $16\mu^2D_*^2/\lambda^2=0.003008$.
All four matrices therefore have finite raw realizations.

## Is the direction accurate enough?

For a rival $c$ let $d=\|s-e(c)\|$. Since $k$ is invertible modulo 97,
$d\ge2\sin(\pi/97)>0.064$. For the numerical inequality use
$\sin t\ge t-t^3/6$ for $0\le t\le\pi/97$ and $3.14<\pi<4$.
The identity $\langle s-e(c),s\rangle=d^2/2$ and Cauchy–Schwarz give

$$
z(a+b)-z(c)
\ge 4\sqrt{32}\,r\,d(d/2-\|H-s\|)
>22\cdot0.064(0.032-0.011)>0.029 .
$$

The bound is uniform over inputs, rivals and frequencies. The proof
also explains why a width-32 tied readout can solve a 97-class task
without carrying the flat spectrum of the one-hot target.
