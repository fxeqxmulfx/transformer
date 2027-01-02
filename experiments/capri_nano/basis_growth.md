# Which part of GD builds a Fourier basis in the tied table?

For seed 421 the first correct table uses frequencies 32, 13 and 11
most strongly. The input embedding and the final classifier are the
same weights. Each plays a different role in the gradient. Can we
separate their contributions to the growth of these three frequencies
without changing a single update?

## 1. What would an exact shift symmetry look like?

Use $p=97$, $d=32$ and $\epsilon=10^{-5}$. The raw row $w_c$ gives
the unit-ball coordinate $u_c=w_c/r_c$ with
$r_c^2=\|w_c\|^2+d\epsilon$. The network uses $e_c=\sqrt d\,u_c$.
Center the rows across tokens, $v_c=u_c-\bar u$. Their Gram matrix is
$K_{ij}=\langle v_i,v_j\rangle$. Simultaneously shifting both indices
preserves this matrix exactly if all rows are related by one orthogonal
shift, $v_{i+1}=R v_i$. Conversely, if $K_{i+1,j+1}=K_{ij}$, then
$\sum b_i v_i\mapsto\sum b_i v_{i+1}$ preserves squared norms by
expansion. It maps every zero combination to zero, so it defines a
linear isometry of the span. It is onto since the rows are permuted.
Extend it by the identity on the orthogonal complement.

To test this condition without choosing coordinates, average each
cyclic diagonal of $K$ to obtain $C$. The differences $K-C$ sum to
zero on each such diagonal, so they are orthogonal to every circulant
matrix, including $C$. The reported fraction is

$$
I=\|C\|_F^2/\|K\|_F^2
 =1-\|K-C\|_F^2/\|K\|_F^2. \tag{1}
$$

A constant table has $K=0$ and the diagnostic declines to score it.
For a nonconstant table, define the pair powers

$$
a_k+i b_k=\widehat u_k=\frac1p\sum_c u_c e^{-2\pi i k c/p},
\qquad P_k=2(\|a_k\|^2+\|b_k\|^2),\quad 1\le k\le48.
$$

Averaging the Fourier expansion of $\langle v_i,v_{i+h}\rangle$
over $i$ kills every term except conjugate pairs. Thus
$C_{i,i+h}=\sum_k P_k\cos(2\pi kh/p)$ and
$\|C\|_F^2/p^2=\tfrac12\sum_k P_k^2$. Parseval gives
$\sum_kP_k=p^{-1}\sum_c\|v_c\|^2$. In particular, the leading four
table frequencies are selected by the weights alone.

What remains outside the circulant part? Write
$M_k=2(a_k a_k^\top+b_k b_k^\top)$. Orthogonality gives
$M=p^{-1}\sum_c v_c v_c^\top=\sum_k M_k$. Expanding the trace gives
$\operatorname{tr}(M^2)=\|K\|_F^2/p^2$. The defect in (1), multiplied
by this trace, is exactly

$$
\sum_k \left[2(\|a_k\|^2-\|b_k\|^2)^2+8\langle a_k,b_k\rangle^2\right]
 +2\sum_{k<j}\operatorname{tr}(M_kM_j). \tag{2}
$$

Indeed $\operatorname{tr}(M_k^2)-P_k^2/2$ is the bracket, and
$\operatorname{tr}(M_kM_j)$ is four times the sum of the four
squared inner products between their two vectors. Both parts are
nonnegative. At $I=1$ each nonzero pair is a circle in its own
two-dimensional plane, and the planes are mutually orthogonal.
Consequently at most 16 pairs can be present. For $I<1$ the two
terms measure the within-pair distortion and the overlap of different
planes. The diagnostic divides them by $\operatorname{tr}(M^2)$.

There is a quantitative width check too. If $Q$ is the orthogonal
projection onto the range of $K$, then
$\|C\|_F^2=\langle C,K\rangle=\langle QC,K\rangle\le\|QC\|_F\|K\|_F$.
In the Fourier basis each pair gives two eigenvalues $pP_k/2$ of
$C$. Every unit eigenvector has squared projected length at most one.
These lengths sum to $\operatorname{tr} Q\le32$. Allocating their
weight to the largest eigenvalues yields

$$
I\le\frac{\|QC\|_F^2}{\|C\|_F^2}
\le\frac{\sum_{\text{largest 16}}P_k^2}{\sum_kP_k^2}.
$$

The width bound alone permits many tables with small $I$.

## 2. What changes the power of a pair in one update?

Work on one token row and suppress its index. Write $w',r',u'$ for
the values after the actual tied update. The chain rule gives
$w'-w=-\eta(g_{\rm in}+g_{\rm out})$ with both raw gradients evaluated
at the same weights. Put $m=(w+w')/(r+r')$. Then

$$
u'-u=\tfrac12(r^{-1}+r'^{-1})
       (I_{\rm id}-m m^\top)(w'-w). \tag{3}
$$

To see this, split $w'/r'-w/r$ into the mean reciprocal times $w'-w$
plus the reciprocal difference times $(w+w')/2$. The identity
$r'-r=\langle m,w'-w\rangle$ follows by subtracting the squares.
Substitution gives (3). The linear map there is positive definite
since $\|m\|<1$. Its endpoints are fixed by the whole step. Apply
this one map to each of $-\eta g_{\rm in}$ and $-\eta g_{\rm out}$
to obtain tables $D_{\rm in}$ and $D_{\rm out}$ summing to $u'-u$.

For either table $D$, define

$$
B_k(D)=2\operatorname{Re}\langle\widehat u'_k+\widehat u_k,
                                     \widehat D_k\rangle_{\mathbb C}.
$$

The difference of two squared norms now gives exactly

$$
P'_k-P_k=B_k(D_{\rm in})+B_k(D_{\rm out}). \tag{4}
$$

This allocation uses no small-step approximation. It measures the
two contributions along the original path. Training with either use
of the table disabled would change the endpoints in (3).

## 3. Where does convexity enter?

With hidden states fixed, multiply the effective classifier's $k$-th
pair by a real scalar. The logits are affine in the scalar. Twice
differentiating the cross-entropy gives the softmax variance of the
slopes on each row, hence a nonnegative second derivative. Write
$G=\partial F/\partial E$ for the classifier-only gradient with
respect to the effective table before pulling back normalization.
The negative derivative at multiplier one is

$$
T_k=-2p\sqrt d\,\operatorname{Re}\langle\widehat u_k,\widehat G_k\rangle.
$$

This follows by pairing the gradient with the two conjugate terms of
the inverse transform. The zero mode adds the same score to every
class. Its loss derivative is zero. Thus $\sum_k T_k$ also equals
the average correct score minus the average softmax-weighted score.
The implementation checks both expressions on every step. A positive
$T_k$ favors amplifying that classifier pair with hidden states fixed.
The actual change (4) includes the input gradient and normalization,
so it need not have the same sign.

The [basis check](src/additive_spectrum/basis.rs) compares the two
calculations of the circulant energy. The [replay](src/comparison/formation.rs)
checks the original gradient records, the sum of the two raw gradients,
the displacement of every normalized row, (4) at every step, and the
sum of (4) over each reported interval. The classification results and
the seed selection are described in the [experiment](README.md#which-part-of-gd-builds-the-basis).
These finite identities give no monotonicity or eventual classification
theorem for the full GD trajectory.

## 4. Can the strongest frequencies change when the surface is smoothed?

Follow the strongest $r$ pairs of the **current** effective table $U$.
A tie or a change of rank can produce a corner. For a fixed selection
$S\subseteq\{1,\ldots,48\}$, take its absolute power

$$
Q_S(U)=2\sum_{k\in S}\|\widehat U_k\|^2. \tag{5}
$$

The real and imaginary parts of every Fourier component are linear.
Expanding the squares for any table displacement $D$ gives

$$
Q_S(U+D)-Q_S(U)
=\underbrace{4\sum_{k\in S}\operatorname{Re}
\langle\widehat U_k,\widehat D_k\rangle}_{W_S(U,D)}+Q_S(D).
\tag{6}
$$

The same expansion with $a+b=1$ gives the exact gap

$$
aQ_S(U)+bQ_S(V)-Q_S(aU+bV)=abQ_S(U-V). \tag{7}
$$

For nonnegative $a,b$ this is nonnegative. What happens if the two
tables have completely different leading pairs? Take the selection
that maximizes the power at their mixture. Apply (7) with **this same
selection** at both endpoints. Each endpoint's own selection can only
increase its power. This proves convexity of

$$
Q_r(U)=\max_{|S|=r}Q_S(U),\qquad 0\le r\le48. \tag{8}
$$

Translating both endpoints by $H_j$ also translates their mixture
by $H_j$. Adding these inequalities with fixed nonnegative weights
proves convexity of the finite sum

$$
U\longmapsto\sum_j\mu_j Q_r(U+H_j),\qquad \mu_j\ge0. \tag{9}
$$

Weights summing to one give an average. The shifts must be fixed as
$U$ varies. Data-dependent GD paths generally violate this condition.

For a block of any length $h$, set $U=U_t$, $D=U_{t+h}-U_t$ and
choose $S$ among the maximizers at the **start**. Adding and subtracting
$Q_S(U+D)$ in (6) yields

$$
Q_r(U+D)-Q_r(U)
=W_S(U,D)+Q_S(D)+[Q_r(U+D)-Q_S(U+D)]. \tag{10}
$$

Both terms after the linear work are nonnegative. In particular,
$W_S(U,D)>0$ suffices for an increase. The work can be negative.
Convexity alone gives no sign for it. A loss gradient points downhill
for the loss to first order, and its action on this different function
requires a separate estimate.

The Lean development checks [the secant of the tied normalization](../../src/Transformer/Rotate90/CapriNanoVersionTwo/TableDisplacement.lean),
[fixed selections](../../src/Transformer/Rotate90/CapriNanoVersionTwo/BasisEnergy.lean)
and [the maximum and its translations](../../src/Transformer/Rotate90/CapriNanoVersionTwo/BasisSelection.lean).
Frequency index zero in Lean denotes the pair $k=1$. The final bound
also instantiates (10) for one actual full-gradient step. The convexity
variable throughout (5)–(10) is the effective table. The normalized
fraction $Q_r/\sum_kP_k$, the loss in the raw weights and the time
series $t\mapsto Q_r(U_t)$ require separate analysis.
