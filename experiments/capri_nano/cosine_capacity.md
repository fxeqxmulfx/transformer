# When must a third frequency contribute?

One cosine can [classify all 9,409 sums](character_construction.md).
How much confidence can it give? With seed 421's split, the answer
changes between the first hit and epoch 100,000. The mean training
cross-entropy falls from 0.02660055 to 0.00037369. We will show that
**any** weights of the specified architecture reaching the latter loss
need at least three positive cosine coefficients in the mean training
profile. A large sine coefficient cannot substitute for one of them.

## A bound from the mask alone

Write $p=97$, $n=4704$ and $S$ for the training set, with arithmetic
on token indices modulo $p$. Let $e_c$ be the normalized tied embedding,
$h_{ab}$ the final state, and $s=a+b$. Define

$$
m_s=\#\{(a,b)\in S:a+b=s\},\qquad
V_s=\frac pn\sum_{(a,b)\in S,\ a+b=s}h_{ab},\qquad
H(d)=\frac1p\sum_s\langle V_s,e_{s+d}\rangle .
$$

Each training pair has weight $1/n$ in $H$. Subtracting a constant
from each row of logits would change only the constant coefficient.
Use $\widehat e_k=p^{-1}\sum_c e_c\exp(-2\pi i kc/p)$ and the same
convention for $V,H$. In the transform of $H$, substituting $c=s+d$
gives $\widehat H_k=\sum_j\overline{\widehat V_{k,j}}\widehat e_{k,j}$
where $j$ indexes channels. Set $w_k=2\operatorname{Re}\widehat H_k$
for $1\le k\le48$. With $x^+=\max(x,0)$ and $\bar V$ the row mean,

$$
\sum_{k=1}^{48}w_k^+
\le\sum_{k=1}^{96}|\widehat H_k|
\le\left(\frac1p\sum_s\|V_s-\bar V\|^2\right)^{1/2}
    \left(\frac1p\sum_c\|e_c\|^2\right)^{1/2}.
$$

The first inequality pairs conjugate frequencies. The second uses
Cauchy–Schwarz over channels and frequencies, then Parseval. Removing
the mean of $V$ discards precisely the zero frequency.

Table normalization gives $\|e_c\|\le\sqrt{32}$. Each of the four
residual writes has norm at most $\sqrt{32}/2$. By the triangle
inequality the writes contribute at most
$2\sqrt{32}\sqrt{p\sum_s m_s^2}/n$ to the first factor. Centering
cannot increase this root mean square.

What about the input $(e_a+R e_b)/\sqrt2$ with $R$ the quarter turn?
Form two signed matrices

$$
L_{s,a}=2\mathbf1_{(a,s-a)\in S}-1,\qquad
D_{s,b}=2\mathbf1_{(s-b,b)\in S}-1 .
$$

Let $E$ have rows $e_c^\top$. Up to a term constant across sums, the
input contribution to $V$ is $p(LE+DE R^\top)/(2\sqrt2 n)$. The
constant comes from the all-ones matrices added back to the masks.
It vanishes upon centering. Since $R$ is orthogonal and
$\|LE\|_F\le\|L\|_{\rm op}\|E\|_F$, multiplying by the second factor
gives the full bound

$$
\sum_k w_k^+\le B,\qquad
B=\frac{64\sqrt{p\sum_s m_s^2}}n+
  \frac{8\sqrt2\,p}n(\|L\|_{\rm op}+\|D\|_{\rm op}).
$$

The [integer checker](src/additive_spectrum/capacity.rs) bounds each
operator norm by the sixteenth root of
$\operatorname{tr}((LL^\top)^8)=\|(LL^\top)^4\|_F^2$, the sum of the
sixteenth powers of the singular values. The same computation applies
to $D$. It rounds each root up to a multiple of $1/2$, the first
square root up to an integer, uses $\sqrt2\le99/70$, then rounds the
result up to a tenth. This gives $B\le74.1$ on seed 421.

## Two rivals that stay close

Put $G(k,d)=1-\cos(2\pi kd/p)$ and
$\Delta_d=H(0)-(H(d)+H(-d))/2$. Fourier inversion gives

$$
\Delta_d=\sum_{k=1}^{48}w_k G(k,d).
$$

The constant and all sine terms cancel. Write $|x|_p$ for the
distance from an integer to the nearest multiple of $p$. By
$1-\cos t=2\sin^2(t/2)\le t^2/2$ and $\pi<22/7$,

$$
0\le G(k,d)\le\frac{21}{10000}|kd|_p^2 .
$$

For a single positive frequency $k$, choose $d=k^{-1}$, so
$\Delta_d\le0.0021 B$. With two frequencies $k,l$, let
$r=|lk^{-1}|_p\in\{2,\ldots,48\}$. In each of these 47 cases there
are $1\le i<j\le48$ and $5\le h\le20$ such that both $f=1,r$ satisfy

$$
h|fi|_p^2+(25-h)|fj|_p^2\le25\cdot53.
$$

These are small integer inequalities. The checker searches all
allowed triples until it finds a witness for each ratio. For example,
at $r=10$, $(i,j,h)=(1,10,12)$ gives $12+13\cdot100=1312$ and
$12\cdot100+13\cdot9=1317$, both at most 1325.

The [Lean proof of the two rival bounds](../../src/Transformer/Rotate90/CapriNanoVersionTwo/RivalOffsets.lean)
provides explicit witnesses. It checks the inequalities by reduction
and bounds the trigonometric terms using $|\sin x|\le|x|$.

Take $d=i/k$, $e=j/k$ in the field, $\alpha=h/25$. The four rivals
$\pm d,\pm e$ are distinct and nonzero. Both frequencies have
weighted gap at most $0.0021\cdot53=0.1113$. Every other gap is at
most two. If $\sigma$ is the sum of the positive parts outside
$\{k,l\}$, then

$$
\alpha\Delta_d+(1-\alpha)\Delta_e
\le0.1113 B + (2-0.1113)\sigma.
$$

Negative cosine coefficients can only lower the left side. With
fewer than two positive coefficients we can complete the pair by
choosing arbitrary distinct remaining frequencies.

## From two even gaps to the loss

Write $\ell(z)=\log\sum_d\exp(z_d-z_0)$ for cross-entropy on one
aligned row. Its Hessian has quadratic form
$\sum_d p_d u_d^2-(\sum_d p_d u_d)^2\ge0$, the variance under the
row's softmax probabilities. Thus the training loss $F\ge\ell(H)$
by convexity. For each opposite pair of offsets, the arithmetic mean
of their exponentials is at least the geometric mean
$\exp(-\Delta_d)$. Consequently the one-pair floor is
$\log(1+2\exp(-0.0021 B))$. For two pairs of rivals we obtain

$$
\begin{aligned}
F &\ge\log(1+2e^{-\Delta_d}+2e^{-\Delta_e})\\
  &\ge\log\left(1+\tfrac52(\alpha e^{-\Delta_d}
                         +(1-\alpha)e^{-\Delta_e})\right)\\
  &\ge\log\left(1+\tfrac52\exp(-0.1113 B-1.8887\sigma)\right).
\end{aligned}
$$

The middle inequality uses $\max(\alpha,1-\alpha)\le4/5$ and the
last uses convexity of the exponential. In particular, if $\sigma=0$
then $F$ cannot fall below the two-pair floor. More generally,

$$
\sigma\ge\frac{\log(2.5/(\exp F-1))-0.1113 B}{1.8887}
$$

for the complement of **any** two pairs. This constrains the aligned
training profile. It does not bound a held-out margin.

The [Lean training loss theorem](../../src/Transformer/Rotate90/CapriNanoVersionTwo/ProfileCapacity.lean)
accepts arbitrary nonnegative row weights summing to one. It proves
the averaging step by subtracting each row's loss, using convexity of
the exponential and summing over offsets. It applies after reindexing
by the first frequency. Its hypothesis bounds each even gap by two
nonnegative cosine terms plus a common cost. Taking the cost to be
$2\sigma$ and the sum of the two amplitudes at most $B-\sigma$ gives
the displayed bound. The Fourier reduction, the estimate for $B$ and
the integer rounding argument are separate from that Lean theorem.

To obtain conservative decimal floors the checker uses
$\exp(-x)\ge(1-x/2^{18})^{2^{18}}$ for $0\le x\le2^{18}$, starting
from $\exp(-u)\ge1-u$. It rounds down to multiples of $10^{-18}$
before the first squaring and after each squaring. It then uses
$\log(1+y)\ge2y/(2+y)$ for $y\ge0$, with one final downward rounding.
The two sides agree at zero and the difference has derivative
$y^2/((1+y)(2+y)^2)\ge0$. The bounds concern real weights and logits.
Comparing a binary64 trace with them is a numerical application.
