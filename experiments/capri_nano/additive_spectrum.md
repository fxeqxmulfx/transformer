# How does a width-32 network represent 97 sums?

At the first solution on seed 421, keeping three frequency pairs in the
**actual logits** preserves 9,407 of 9,409 predictions. Removing them
leaves 28 correct. The same number of pairs suffices to solve every row
on seed 0. The selected frequencies differ across seeds.

## One character already separates the sums

Write $\chi_k(x)=e^{2\pi i kx/97}$. For the addition target $s=a+b$
modulo 97 we have

$$
\chi_k(s)=\chi_k(a)\chi_k(b).
$$

Thus the table of one complex character is an outer product of two
vectors. Its rank is one. This is the addition case of Proposition 2
in the [flat-spectrum note](../../review/flat_spectrum.md).
The [spectrum of an arbitrary readout](../../src/Transformer/Grokking/FlatSpectrum/AddReadoutSpectrum.lean)
is already formalized in Lean.

A real score $z_{a,b}(c)=\cos(2\pi k(c-s)/97)$ has a strict maximum at
$s$ for every $1\le k\le48$. Indeed, equality with its value 1 at $s$
would require $97\mid k(c-s)$. Since 97 is prime this forces $c=s$.
For nonnegative weights $w_k$, at least one positive, the margin against
a rival $s+d$ with $d\ne0$ becomes

$$
\sum_{k=1}^{48}w_k(1-\cos(2\pi kd/97))>0.
$$

The worst margin for a unit-weight single pair is only
$1-\cos(2\pi/97)\approx0.00210$. A mixture can separate a rival that is
close in one phase but far away in another. Any perturbation whose
range across classes in each row is below the smallest ideal margin
preserves every prediction.

The exact target in one-hot coordinates uses a different readout. For
$d=c-s$, the centered target $\mathbf1_{d=0}-1/97$ equals
$\sum_{k=1}^{96}\chi_k(d)/97$ by summing a geometric progression.
All 96 nonconstant Fourier coefficients are equal. This flatness is a
property of the full one-hot representation. Strict classification only
asks which logit is largest.

## Which fraction can be shift aligned?

Center the model logits across classes in each row and put
$v_{ab}(d)=z_{ab}(s+d)$. Write $H$ for the average of $v_{ab}$ over all
$97^2$ pairs. The orthogonal projection of the score matrix $Z$ onto
matrices of the form $C_{ab,c}=H(c-a-b)$ is given by exactly this mean,
since the best common value in squared error at each offset is its
average. Thus $\langle Z,C\rangle=\|C\|_F^2$. The reported coherent
fraction is $\rho=\|C\|_F^2/\|Z\|_F^2$.

Set $\lambda_k=97^{-1}\sum_d H(d)\overline{\chi_k(d)}$. The Fourier
coefficient of the corresponding unshifted row of $C$ is
$\lambda_k\overline{\chi_k(a)}\overline{\chi_k(b)}$.
The conjugation follows from using a negative exponent in the transform.
For the real matrix, frequencies $k$ and $97-k$ form one pair.

Here is a width constraint even in the presence of residual errors. The
rows of $Z$ belong to the centered readout space $V$ of dimension at
most 32. Let $P_V$ project onto this space and $f_k=\chi_k/\sqrt{97}$.
Put $h_k=\|P_V f_k\|^2$. Then $0\le h_k\le1$ and
$\sum_k h_k=\dim V\le32$ by taking the trace in an orthonormal basis.
Assume $\|C\|_F>0$. Cauchy–Schwarz gives

$$
\|C\|_F^4=\langle Z,CP_V\rangle^2\le\|Z\|_F^2\|CP_V\|_F^2 .
$$

Every shift occurs 97 times. Expanding the squared norm of the
projected shifts cancels the cross terms between different frequencies
because $\sum_s\chi_{k-j}(s)=0$ for $k\ne j$. Consequently

$$
\rho\le\frac{\|CP_V\|_F^2}{\|C\|_F^2}
=\frac{\sum_k h_k|\lambda_k|^2}{\sum_k|\lambda_k|^2}
\le\frac{\sum_{k\text{ in the largest 16 pairs}}|\lambda_k|^2}
         {\sum_k|\lambda_k|^2}.
$$

The last inequality allocates the available 32 units of weight to the
largest 32 terms, which can be chosen in conjugate pairs. Thus a flat
nonconstant profile would imply $\rho\le32/96=1/3$. A perfectly aligned
profile must use at most 16 pairs. Conversely, high coherent energy
alone gives no uniform bound on the worst row.

## What does the intervention measure?

The [probe](src/additive_spectrum.rs) ranks pairs by the squared Fourier
amplitude of the mean **training** profile. It projects each row's own
scores onto the leading pairs, then separately onto their complement.
Projection commutes with cyclic shifts. Using the true sum to align a row
and undoing that shift gives exactly the projection of the unaligned
logits. A regression test compares the two for all 97 shifts.
The mean profile is never substituted for a row's logits.

For one pair, let $u_{ab,k}$ be the coefficient of the aligned row.
Its coherence is $|\lambda_k|^2/\operatorname{mean}_{ab}|u_{ab,k}|^2$.
This is the energy fraction of that mode explained by the corresponding
rank-one character table. The readout share is computed independently
by transforming the 97 normalized embeddings along the token axis and
summing over the 32 channels, excluding the constant frequency.
For pair power fractions $p_k=2|\lambda_k|^2/\sum_j|\lambda_j|^2$,
the reported effective pair count is $1/\sum_{k=1}^{48}p_k^2$.
A uniform distribution over $m$ pairs gives $m$.

Two sufficient margin tests accompany the exact score counts. The
first subtracts the largest within-row range of the residual from the
minimum margin of the mean training profile. For the second, define

$$
E_{ab}(d)=v_{ab}(0)-(v_{ab}(d)+v_{ab}(-d))/2,\qquad
O_{ab}(d)=(v_{ab}(d)-v_{ab}(-d))/2.
$$

The smaller of the two margins at $\pm d$ is $E_{ab}(d)-|O_{ab}(d)|$.
So $\min_d(\min_{ab} E_{ab}(d)-\max_{ab}|O_{ab}(d)|)$ is a lower
bound on the worst margin. A nonpositive bound is inconclusive. The
probe checks both inequalities, the width constraint, Fourier inversion
and Parseval's identity against the recorded binary64 scores.

## What remains to prove for training?

[Theorem E](../../src/Transformer/Grokking/FlatSpectrum/ConnectedRecovery.lean)
says that for a unit-modulus rank-one target, unique minimum-nuclear-norm
recovery from the observed entries is equivalent to connectivity of the
row–column graph and the presence of a perfect matching. The specialization
`forall_isMinOn_addKernel_iff_connected` applies to every additive character
above. Both tests passed for the [first 1,048,576 training graphs](README.md#can-the-observed-pairs-determine-every-additive-character).

Nano v2 uses gradient descent (GD) on cross-entropy with a tied readout
and no weight decay. Showing that its trajectory learns the needed phases
and controls the residuals is a separate problem.
The [descent criteria](convergence.md) describe what must also be
controlled to establish the gradient limit.
