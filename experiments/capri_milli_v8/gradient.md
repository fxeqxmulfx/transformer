# Which gradients does Capri-Milli v8 bound?

A projection column close to zero can magnify a gradient by a factor of
$1/\sqrt{10^{-5}}\approx316$ even before its scale and gain. The new
[controls](../capri_milli_v7/src/kernels/controls.kernite) each have
Jacobian norm at most one. How much of that property survives composition?

We use Euclidean norms, real arithmetic, a fixed finite batch, a fixed mask
and a finite pass count. The loss is mean cross-entropy before [rotary
gradient clipping and AdamW](../capri_milli_v7/src/kernels/objective.kernite).
The claims concern this differentiable function. Floating-point and
stochastic rounding are tested separately in the [experiment](README.md).

## Why two for attention and one for gates?

Consider the map from already scaled head scores $z$ to
$p=\operatorname{softmax}(gz)$ on visible positions. The Jacobian with
respect to $z$ is $g(\operatorname{diag}(p)-pp^\top)$. Without $g$, row
$i$ has absolute sum $2p_i(1-p_i)\le1/2$. Symmetry gives the same column
bound and thus spectral norm at most $1/2$. Two tied scores attain it in
the direction $(1,-1)$. The analogous scalar derivative of $\tanh(gz)$
is $g(1-\tanh^2(gz))$, with maximum absolute value $|g|$ at zero.
The largest uniform gain magnitudes for these two maps to have norm at
most one are therefore 2 and 1.

This calculation leaves out the query-key product, position scale,
value mixing and the controller matrices. Even the gate merge multiplies
its input by $1-\tanh(\mathrm{forget})$, which can approach two.
The bound concerns a specified input of each nonlinearity.

For the gain itself use $g=c+\tanh(r-c)$, centered at $c=1$ for heads
and $c=0$ for gates. Each map is increasing with slope at most one and
has unit slope at its center. The head gain stays positive. Flipping
the signs of the corresponding query projection rows reverses every
score in that head while preserving column lengths. Head normalization
is odd and the subsequent rotation is linear.

For a read query let $d=\sqrt{1+q^\top q/128}$ and $u=q/d$. Then
$\lVert u\rVert<\sqrt{128}$ and

$$
D u=\frac{I-uu^\top/128}{d}.
$$

The eigenvalues are $1/d$ in transverse directions and $1/d^3$ along
$q$. At zero the derivative is the identity. Around the initial raw
parameters the two expansions are

$$
g(c+t)=c+t-\tfrac13 t^3+O(t^5), \qquad
u(q)=q-\tfrac1{256} q\lVert q\rVert^2+O(\lVert q\rVert^5).
$$

Let $T$ transform all queries and gains and leave the other coordinates
alone. At initialization $T$ fixes the raw weights, $DT=I$ and
$D^2T=0$. For the first v8 loss $F$, the new loss is $F\circ T$.
Its second derivative on directions $v,w$ is

$$
D^2F(T)[DTv,DTw]+DF(T)[D^2T[v,w]].
$$

Thus both the gradient and the Hessian at initialization agree with the
first v8 revision for any seed. The two losses can differ after a step.

## Where did six come from?

[Capri-Milli v3](../capri_milli_v3/README.md) used $c=6.07676355567$
in commit `2cc2e1cfc`. Commit `6c5a72d26` rounded it to 6. We can recover
the former value by asking how far the [feed-forward activation](../capri_milli_v7/src/kernels/rows.kernite)
can approach SiLU while keeping its largest absolute slope at most one.

For $c>0$ write $s=\sigma(x)$, $t=\tanh(x/c)$, $A=1-t^2$. Then
$\phi_c(x)=cts$ and $\phi'_c(x)=s[A+ct(1-s)]$. For $x\ge0$,
$\phi'_c(-x)=(1-s)A-cts(1-s)$, so $|\phi'_c(-x)|\le\phi'_c(x)$.
Differentiating once more gives

$$
\frac{\phi''_c(x)}{s(1-s)A}
=2-\frac{2t}{c(1-s)}-\frac{ct(2s-1)}{A}.
$$

On $x\ge0$ the subtracted terms increase from zero to infinity.
The unique zero therefore locates the maximum slope. For fixed $x>0$
both $A$ and $ct$ strictly increase with $c$. Indeed, with $u=x/c$,
$\partial_c(ct)=\tanh u-u(1-\tanh^2u)$ vanishes at $u=0$ and has
positive derivative $2u(1-\tanh^2u)\tanh u$ for $u>0$.
Consequently the maximum slope increases strictly with $c$.

The [numerical check](src/lib.rs) bisects the curvature zero on $[0,8]$ and then the unit-slope threshold on
$[6,7]$. At $c=6$ the maximum is about $0.998160692$ at $x=1.776513227$.
It reaches one at $c\approx6.07676355567$, $x\approx1.784724898$.
At zero the slope is $1/2$ for every $c$. The bound limits amplification
through this activation and still permits attenuation.

## When does the whole loss have a Lipschitz gradient?

**With fixed rotary offsets, the gradient in all other raw parameters
is globally bounded and globally Lipschitz.** This holds uniformly over the
choice of fixed offsets. Here is the argument for `v8-bounded-controls`.

All raw embeddings, projection columns and read queries enter the model
through maps of the form $N(x)=x/r$ where $r=\sqrt{a+b\lVert x\rVert^2}$
with $a,b>0$. The column scales and gains are applied afterwards.
Since $\sqrt b\lVert x\rVert\le r$, we have
$\lVert N\rVert\le1/\sqrt b$ and
$\lVert DN\rVert=\lVert I-bxx^\top/r^2\rVert/r\le1/\sqrt a$.
For unit directions $v,w$,

$$
D^2N(x)[v,w]=-\frac b{r^3}
\big(v\langle x,w\rangle+w\langle x,v\rangle+x\langle v,w\rangle\big)
+\frac{3b^2x}{r^5}\langle x,v\rangle\langle x,w\rangle.
$$

Each of the three terms in parentheses contributes at most $\sqrt b/r^2$,
and the final term contributes at most $3\sqrt b/r^2$.
Thus $\lVert D^2N\rVert\le6\sqrt b/a$. The two centered gains have
bounded values, slopes at most one and absolute second derivatives at most
two by differentiating $\tanh$.

Collect these effective parameters into a map $P$. Its image has compact
closure in finite dimensions and its first two derivatives are uniformly
bounded. Include the sine and cosine entries of the fixed rotations as
extra inputs in $[-1,1]$. For any finite unrolling the remaining computation
$H$ consists of smooth operations, including positive-epsilon norms and
softmax over nonempty visible sets. Tied weights only repeat arguments.
The first and second derivatives of $H$ are bounded on that compact set.
The chain rule above bounds the loss gradient by
$\sup\lVert DH\rVert\sup\lVert DP\rVert$ and the Hessian norm by

$$
\sup\lVert D^2H\rVert\,(\sup\lVert DP\rVert)^2
+\sup\lVert DH\rVert\,\sup\lVert D^2P\rVert.
$$

Integrating the Hessian on line segments proves the Lipschitz claim.
This proves finiteness without giving a practical step size for training.
The same reasoning includes derivatives in the rotary offsets on any
domain where each offset has a fixed upper bound. With angle
$\theta=p\,\omega_0 e^r$ at position $p$, both its first and second
derivatives in $r$ equal $\theta$ and hence are bounded on that domain.

## What fails with unrestricted LeRoPE?

The [unchanged head kernel](../capri_milli_v7/src/kernels/attention.kernite)
pairs channels $i$ and $i+16$ at one integer position. In the first plane
the frequency is $\omega=e^r$. Fix every other parameter. The real loss
as a function $f(\omega)$ has period $2\pi$ because every occurrence
uses $\sin(p\omega)$ or $\cos(p\omega)$ at integer $p$.

If $f$ is nonconstant, pick $\alpha>0$ with $f'(\alpha)\ne0$ and set
$r_n=\log(\alpha+2\pi n)$. For $L(r)=f(e^r)$,

$$
L'(r_n)=(\alpha+2\pi n) f'(\alpha), \qquad
L'(r_{n+1})-L'(r_n)=2\pi f'(\alpha).
$$

The derivative is unbounded. Its successive differences stay nonzero
while $r_{n+1}-r_n\to0$. Hence no global Lipschitz constant for the full
gradient exists even along this coordinate line. Clipping the offset
gradient after differentiation leaves the loss unchanged.

### Can a valid N-Hop batch give a nonconstant function?

Take any nonempty batch of questions from the [generator](../capri_milli_v7/src/lookup.rs).
Use three orthogonal embedding axes. All names use $e_1$, the question
marker uses $e_2$, and one chosen output letter $j$ uses $e_3$. All other
token rows are zero. Leave read queries and gate gains at zero and head
gains at one. Set all projections to zero except in the first attention
layer, where each of the following maps has a single raw entry one.

| Projection | Action before normalization |
| --- | --- |
| Query | Send the name axis to the first channel of the first head |
| Key and value | Send the marker axis to that same channel |
| Output | Send that channel to $e_3$ |

At a scored name, the visible question markers are at positive odd
distances $1,3,5,\ldots$ because the questions are marker-name pairs.
Only markers have nonzero keys and values. At position $p$ their scores
are $a_p\cos(k\omega)$ for distance $k$ and some $a_p>0$. All other
scores are zero. With $m$ markers and $n$ other visible tokens, both
positive, the attention mass on markers is

$$
\frac{m\exp(-a_p)}{n+m\exp(-a_p)}\quad\text{at }\pi,\qquad
\frac{m\exp(a_p)}{n+m\exp(a_p)}\quad\text{at }2\pi.
$$

The second mass is strictly larger. The output projection and the
positive-epsilon row norm preserve that strict ordering on the positive
$e_3$ axis. Every other write is zero. The final depth read adds the
scaled first write to the name embedding, orthogonal to $e_3$. Thus the
only nonzero logit is $z>0$ for $j$, with $z(2\pi)>z(\pi)$. Its value
is independent of which letter we chose.

Average the loss over the five choices of $j$. Exactly one choice
matches each target, giving $\log(4+\exp z)-z/5$ per question. Its
derivative is $\exp(z)/(4+\exp z)-1/5>0$ for $z>0$. The batch average
strictly increases, so at least one fixed choice of $j$ gives a
nonconstant loss. This completes the counterexample at every pass count.

The [CUDA check](../capri_milli_v7/src/tests/bounded_controls.rs) at three
passes gave mean losses 1.60944 and 36.18000 on 640 questions for those
two frequencies. The argument uses the exact real model and makes no
prediction about the frequencies reached during training.
