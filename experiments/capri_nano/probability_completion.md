# Can training labels and unlabeled predictions certify every sum?

At epoch 100,000 on seed 421 the model makes a confident prediction on
all 9,409 inputs. Suppose we can see its predictions but only the 4,704
training answers. Can we bound the worst error on the other 4,705?

Here is a quantitative version of the [flat-spectrum idea](additive_spectrum.md).
The global information is one number, an upper bound on the mean nuclear
norm of character matrices extracted from the predicted distributions.
Training labels enter separately, through three averages of wrong mass.
The [integer check](src/additive_spectrum/completion.rs) is sufficient
to certify the strict logit maximum of every row of this checkpoint.

## Why does the correct-class matrix have a spectral bound?

Use $p=97$, $J=\mathbf1\mathbf1^\top$, and an arbitrary predicted
distribution $f_{ab}$ on each sum. Write

$$
C_{ab}=f_{ab}(a+b),\qquad Q=J-C.
$$

The entries of $Q$ are nonnegative. A bound below $1/2$ on every entry
implies strict classification, since all rivals combined have mass
less than the correct class. We will use $C$ in the proof without
evaluating it on the missing entries.

Let $\chi_k(x)=\exp(2\pi i kx/p)$ and
$Z_k(a,b)=\sum_c f_{ab}(c)\overline{\chi_k(c)}$. Let $D_k$ be diagonal
with entries $\chi_k(a)$. Then

$$
C=\frac1p\sum_{k=0}^{p-1}D_k Z_k D_k,\qquad
\|C\|_*\le N:=\frac1p\sum_{k=0}^{p-1}\|Z_k\|_*.
$$

Indeed, the coefficient of $f_{ab}(c)$ in this sum is the mean of
$\chi_k(a+b-c)$, equal to one for the sum and zero otherwise. The
nuclear norm $\|\cdot\|_*$ is the sum of singular values. Multiplying
by unitary matrices on the left and right preserves singular values,
so the triangle inequality gives the bound. In particular **$N$ needs
no labels**. We may replace it by any upper bound. The last section
gives an integer version which avoids exact complex roots of unity.

## How does the training mask enter?

Choose any nonnegative matrix $D$ supported on training pairs. Let $r_i$
and $c_j$ be its row and column sums, and set $m=\sum_i r_i/p$.
Write $H=I-J/p$, the orthogonal projector that subtracts the mean.
Find numbers $\alpha,\nu$ with

$$
\alpha\le\min_i r_i+\min_j c_j-m,\qquad
\|HDH\|_{\rm op}\le\nu<\alpha.
$$

An exactly doubly stochastic mask has $\alpha=1$ available. Small errors
in balancing are allowed. The proof uses only the displayed inequalities.

Write $\langle A,B\rangle=\sum_{ij} A_{ij}B_{ij}$ for real matrices,
$E=\langle D,Q\rangle$, $U=\langle J/p,Q\rangle$, $R=\|HCH\|_*$.
First, $H Q H=-H C H$ and

$$
E = \langle HDH,HQH\rangle+
    \sum_{ij}\frac{r_i+c_j-m}{p} Q_{ij}
  \ge -\nu R+\alpha U .
$$

The second term uses $Q_{ij}\ge0$. To see the first bound, decompose
$HQH$ into singular values times outer products of unit vectors. Pairing
each outer product with $HDH$ costs at most $\nu$ in absolute value.

Next, the reflection $I-2H$ is orthogonal. Average $C$ with its
conjugate by this reflection. The cross terms between the constant
direction and its complement cancel, leaving the two diagonal blocks.
The nuclear norm of the average is at most $\|C\|_*$ by convexity,
and equals the sum of the two block norms. The constant block is
nonnegative with scalar value $p-U$. Consequently

$$
p-U+R\le\|C\|_*\le N,\qquad
R\le\frac{\alpha(N-p)+E}{\alpha-\nu}.
$$

The second inequality follows by substituting
$U\ge p+R-N$ into $E\ge\alpha U-\nu R$.

## From centered interactions to the worst row

Let $d_L,d_R>0$ be the smallest left and right training counts.
Let $L$ be the largest mean of $Q$ among training pairs sharing a
left operand. Define $B$ the same way for a shared right operand.
For any input $(a,b)$ take $v$ uniform on the observed partners of
$a$ and $u$ uniform on the observed left partners of $b$. For coordinate
unit vectors $e_a,e_b$, expand

$$
Q_{ab} = e_a^\top Qv + u^\top Qe_b - u^\top Qv
       +(e_a-u)^\top Q(e_b-v).
$$

The first terms are bounded by $L+B$. The subtracted term is
nonnegative even if none of its entries were observed. The last
term is unchanged by replacing $Q$ with $HQH$, since the two
differences sum to zero. It is bounded by
$\|e_a-u\|\|e_b-v\|\|HQH\|_{\rm op}$. Now
$\|e_a-u\|^2=1-2u_a+\|u\|^2\le1+1/d_R$, and similarly for $v$.
The operator norm is at most the nuclear norm. Thus for **every**
pair, including observed pairs,

$$
Q_{ab}\le L+B+
 \left(1+\frac1{\min(d_L,d_R)}\right)
 \frac{\alpha(N-p)+E}{\alpha-\nu}. \tag{1}
$$

No rank-one assumption on a learned matrix is needed. A poor spectral
estimate can make (1) exceed one, in which case it gives no useful
classification guarantee.

### What would this buy for a convergence proof?

Use actual softmax probabilities in (1). If $F$ is mean cross-entropy
over $n$ training pairs then $\sum_S Q_{ab}\le n F$, by
$1-x\le-\log x$. Thus $L\le nF/d_L$, $B\le nF/d_R$ and
$E\le nF\max_{ij}D_{ij}$. If at the proposed terminal block we have
$N-p\le\kappa F$, a sufficient constant in the
[reciprocal estimate](convergence.md#can-the-required-gradient-shrink-with-the-loss)
is

$$
2\left[\frac n{d_L}+\frac n{d_R}+
\left(1+\frac1{\min(d_L,d_R)}\right)
\frac{\alpha\kappa+n\max_{ij}D_{ij}}{\alpha-\nu}\right].
$$

The factor two covers $Q_{ab}$ plus any rival probability.
This replaces a worst-case held-out comparison by an assumption on
one scalar computed without held-out labels. Uniform control of that
scalar and of the optimization trajectory remains open.

## Factor formulation

The [Lean proof](../../src/Transformer/Rotate90/CapriNanoVersionTwo/ProbabilityCompletion.lean)
uses a finite real factorization $C=\sum_\ell x_\ell y_\ell^\top$.
Define the cost of a pair by $P(x,y)=(\|x\|^2+\|y\|^2)/2$. Take

$$
N\ge\sum_\ell P(x_\ell,y_\ell),\qquad A=\sum_\ell P(Hx_\ell,Hy_\ell).
$$

For instance a singular value $s$ and its two unit vectors give factors
scaled by $\sqrt{s}$, at cost $s$. The bounds in the integer check also
give this type of factorization directly. Each nonzero complex term
$xy^*$ can be rescaled by multiplying $x$ by $\sqrt{\|y\|/\|x\|}$ and
dividing $y$ by the same number. Its cost then equals $\|x\|\|y\|$.
Take real parts, since the final matrix $C$ is real. The two real outer
products from the real and imaginary components have the same total
cost. Drop zero terms. This applies to each row term after multiplication
by the inverse in step 4 below, with both diagonal contractions and the
averaging weight included, and to the single-entry errors in step 3.

[Centering a factor](../../src/Transformer/Rotate90/CapriNanoVersionTwo/CompletionFactors.lean)
subtracts $p\bar x^2$ from its squared norm. The loss of cost on a pair
is $p(\bar x^2+\bar y^2)/2\ge p\bar x\bar y$. The sum of the right sides is
$\sum_{ij}C_{ij}/p=p-U$, so $A+p-U\le N$.

Take $M=HDH$. It has zero total and $M_{ij}+\alpha/p\le D_{ij}$.
Since $M$ annihilates constants on both sides,

$$
x^\top M y=(Hx)^\top M(Hy)\le\nu\|Hx\|\|Hy\|\le\nu P(Hx,Hy).
$$

[The mask argument](../../src/Transformer/Rotate90/CapriNanoVersionTwo/CompletionMask.lean)
uses only this last bilinear bound, zero total and the entrywise lower
bound with $\alpha\ge0$. Pair the lower bound with $Q\ge0$. This gives
$E\ge\alpha U-\langle M,C\rangle\ge\alpha U-\nu A$. Substituting
$U\ge p+A-N$ gives $(\alpha-\nu)A\le\alpha(N-p)+E$.

For partner distributions $u,v$ choose $K$ at least both
$1+\|u\|^2$ and $1+\|v\|^2$. Each contrast
$(e_a-u)^\top x=(e_a-u)^\top Hx$ has square at most $K\|Hx\|^2$.
By $-st\le(s^2+t^2)/2$ the negative product of the two contrasts
is at most $K P(Hx,Hy)$. Summing proves the
[entry estimate](../../src/Transformer/Rotate90/CapriNanoVersionTwo/CompletionEntry.lean)
$Q_{ab}\le L+B+KA$ and hence (1). The theorem `strictFromCompletion`
applies this to all pairs and compares every rival with the correct mass.

A checked example takes $p=3$, $D=J-I$, $M=-H$, $\alpha=2$,
$\nu=1$ and $C=xx^\top$ with $x=(0.99,0.98,0.97)$. The six observed
errors sum to $E=2(0.0298+0.0397+0.0494)=0.2378$. The two partners
per token give $K=1.5$ and $L,B\le0.06$. The cost is $2.8814$,
so $A\le2(2.8814-3)+0.2378=0.0006$. The bound on all nine errors
is $0.12+1.5(0.0006)=0.1209$, including all three missing diagonal pairs.

Lean checks the real factor argument and this example. The construction
of factors from the character matrices, the integer implementation and
the GD trajectory are separate from that formal proof.

## How is the numerical decision checked?

The implementation uses training labels and all input pairs. It passes
a zero label into the forward evaluation of every pair. It computes the
bound and decides whether it is below one half before using the held
answers for an independent check. No change is made to the GD update.

1. **Predictions.** Use $S=2^{36}$ units per row. Round the probabilities
   of all classes except the highest logit down to multiples of $1/S$
   and give the remaining mass to that class. Check nonnegativity,
   total mass and, without labels, that any class of mass above one half
   has a strictly larger binary64 logit than every other class. Thus a
   majority certificate for these rational distributions proves strict
   classification of the evaluated logits. It makes no assertion about
   roundoff in the preceding GD updates.
2. **Mask.** Starting from the training indicator, divide by the row
   sums and then the column sums eight times. Round to multiples of
   $2^{-18}$ on training entries, keeping all other entries zero.
   [Compute](src/additive_spectrum/completion/pattern.rs) the sums,
   round $m$ up for the lower bound $\alpha$, and put $A=pD-J$.
   Since $HDH=HAH/p$, it suffices to bound $\|A\|_{\rm op}/p$.
   The largest absolute row sum of $(AA^\top)^2$ bounds its largest
   eigenvalue, $\|A\|_{\rm op}^4$. Take two upward-rounded square roots.
3. **Characters.** Use integers to check a table of dyadic complex
   numbers $z_x$ with $z_0=1$, $z_{-x}=\overline{z_x}$, $|z_x|\le1$.
   Bound $\delta=\max_{x,y}|z_x z_y-z_{x+y}|$ and
   $\mu=|\sum_x z_x|/p$ from above by using the sum of absolute real
   and imaginary parts. Replace $\overline{\chi_k(c)}$ by $z_{kc}$
   and the two diagonal factors by $z_{-ka},z_{-kb}$. Each coefficient
   of $f_{ab}(c)$ differs from the mean of $z_{k(c-a-b)}$ by at most
   $2\delta$ using the product bound twice. For a nonzero offset the
   mean has magnitude at most $\mu$, since multiplication permutes
   all residues. For offset zero it equals one. The diagonal factors
   are contractions. Hence adding $p^2(2\delta+\mu)$ to the mean
   nuclear bound suffices, by decomposing the error matrix into
   single entries. Frequency zero has norm $p$. The two members of a
   conjugate pair have equal norms.
4. **Nuclear bounds.** Floating-point [row rotations](src/additive_spectrum/completion/nuclear.rs)
   propose a transformation $T$ for each frequency. The [integer check](src/additive_spectrum/completion/fixed.rs)
   rounds its entries to the same dyadic grid. Compute an upper bound
   $\epsilon<1$ on $\|I-TT^*\|_{\rm op}$ by the largest absolute row
   sum. Every singular value of $T$ is at least
   $\sqrt{1-\epsilon}\ge1-\epsilon$. If $Z$ is the exact dyadic character
   matrix, decompose $TZ$ into its rows. Multiplying back by $T^{-1}$
   proves $\|Z\|_*\le\sum_i\|(TZ)_{i,:}\|_2/(1-\epsilon)$. The checker
   rounds component magnitudes and row lengths upward. The alternative
   bound $p^2$ follows by summing the magnitudes of individual entries.
5. **Decision.** All divisions in upper bounds round upward. The
   nonnegative numerator of (1) uses the chosen lower $\alpha$ in
   both terms, with no rounding of the signed difference $N-p$.
   The integer bound in units of $1/S$ must be strictly below $S/2$.

The largest mask row sum used before taking roots is bounded in integer
units by $97^8 2^{72}<2^{125}$, by expanding four products and their
sums. A component of $TZ$ before rounding is bounded by
$4\cdot97\cdot S^3<2^{117}$ since each component of $T$ is at most
two and each component of $Z$ at most one. This leaves room in the
128-bit accumulators. Reproduction includes an overflow-checked build.
